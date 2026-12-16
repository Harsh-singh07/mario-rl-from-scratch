"""Train Anti-Overfitting Dueling Double DQN + AdamW on i5 Multi-Core + RTX 4050 (CuPy)."""

import argparse
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Auto-detect RTX 4050 via CuPy with safe kernel test
try:
    import cupy as xp
    _ = (xp.ones((2, 2), dtype=xp.float32) @ xp.ones((2, 2), dtype=xp.float32)) + 1.0
    ON_GPU = True
    DEVICE_NAME = xp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8")
except Exception:
    xp = np
    ON_GPU = False
    DEVICE_NAME = "CPU (Single-Thread NumPy)"

from src.utils.readme_updater import log_metrics
from src.week08_generalist_mario.generalist_env import GeneralistMarioEnv, MultiStageVecEnv

OUT_DIR = Path("artifacts/week08")
BEST_CKPT = OUT_DIR / "mario_generalist_best.npz"
LATEST_CKPT = OUT_DIR / "mario_generalist_latest.npz"
PLOT_PATH = OUT_DIR / "generalist_mario_training.png"
PARAM_KEYS = ("W1", "b1", "W2", "b2", "W_val", "b_val", "W_adv", "b_adv")


def init_dueling_params(state_dim=839, h1=256, h2=128, num_actions=7, seed=42):
    """Dueling Q-Network: separates State Value V(s) from Action Advantage A(s, a)."""
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((state_dim, h1)) * np.sqrt(2.0 / state_dim)).astype(np.float32),
        "b1": np.zeros((1, h1), dtype=np.float32),
        "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
        "b2": np.zeros((1, h2), dtype=np.float32),
        "W_val": (rng.standard_normal((h2, 1)) * np.sqrt(2.0 / h2)).astype(np.float32),
        "b_val": np.zeros((1, 1), dtype=np.float32),
        "W_adv": (rng.standard_normal((h2, num_actions)) * np.sqrt(2.0 / h2)).astype(np.float32),
        "b_adv": np.zeros((1, num_actions), dtype=np.float32),
    }


def forward_dueling(x, p, lib=xp):
    z1 = x @ p["W1"] + p["b1"]
    a1 = lib.maximum(lib.float32(0.0), z1)
    z2 = a1 @ p["W2"] + p["b2"]
    a2 = lib.maximum(lib.float32(0.0), z2)

    val = a2 @ p["W_val"] + p["b_val"]                     # Shape: (B, 1)
    adv = a2 @ p["W_adv"] + p["b_adv"]                     # Shape: (B, 7)
    q = val + (adv - lib.mean(adv, axis=1, keepdims=True)) # Dueling aggregation
    return q, (z1, a1, z2, a2, q)


def train_dueling_step(s, a, r, ns, term, online, target, m_opt, v_opt, t_step, lr=0.00025, wd=1e-4, gamma=0.95):
    bs = s.shape[0]
    idx = xp.arange(bs)

    # Double DQN target
    nq_on, _ = forward_dueling(ns, online, lib=xp)
    best_a = xp.argmax(nq_on, axis=1)
    nq_tgt, _ = forward_dueling(ns, target, lib=xp)
    target_q = r + xp.float32(gamma) * (xp.float32(1.0) - term) * nq_tgt[idx, best_a]

    # Forward & Huber gradient
    _, (z1, a1, z2, a2, q) = forward_dueling(s, online, lib=xp)
    dq = xp.zeros_like(q)
    dq[idx, a] = xp.clip(q[idx, a] - target_q, -1.0, 1.0) / bs

    # Backprop through Dueling Value & Advantage streams
    dval = xp.sum(dq, axis=1, keepdims=True)
    dadv = dq - xp.mean(dq, axis=1, keepdims=True)

    grads = {
        "W_val": a2.T @ dval,
        "b_val": xp.sum(dval, axis=0, keepdims=True),
        "W_adv": a2.T @ dadv,
        "b_adv": xp.sum(dadv, axis=0, keepdims=True),
    }

    # Rescale combined stream by 1/sqrt(2) (Wang et al. Dueling DQN paper)
    da2 = ((dval @ online["W_val"].T) + (dadv @ online["W_adv"].T)) * xp.float32(0.70710678)
    dz2 = da2 * (z2 > 0.0)
    grads["W2"] = a1.T @ dz2
    grads["b2"] = xp.sum(dz2, axis=0, keepdims=True)

    da1 = dz2 @ online["W2"].T
    dz1 = da1 * (z1 > 0.0)
    grads["W1"] = s.T @ dz1
    grads["b1"] = xp.sum(dz1, axis=0, keepdims=True)

    # AdamW update (Decoupled L2 Weight Decay on W* prevents overfitting!)
    for k in PARAM_KEYS:
        g = xp.clip(grads[k], -1.0, 1.0)
        m_opt[k] = 0.9 * m_opt[k] + 0.1 * g
        v_opt[k] = 0.999 * v_opt[k] + 0.001 * (g * g)
        m_hat = m_opt[k] / (1.0 - 0.9 ** t_step)
        v_hat = v_opt[k] / (1.0 - 0.999 ** t_step)

        if k.startswith("W"):
            online[k] *= (1.0 - lr * wd)
        online[k] -= lr * m_hat / (xp.sqrt(v_hat) + 1e-8)


def to_cpu(gpu_params):
    return {k: (xp.asnumpy(v) if ON_GPU else v.copy()) for k, v in gpu_params.items()}


def save_ckpt(path, cpu_params, best_eval_x, ep, eps):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **cpu_params, meta=np.array([best_eval_x, ep, eps], dtype=np.float32))


def load_ckpt(path):
    data = np.load(path)
    params = {k: data[k].astype(np.float32) for k in PARAM_KEYS}
    best_eval_x, ep, eps = data["meta"]
    return params, float(best_eval_x), int(ep), float(eps)


def evaluate_pure_autonomous(eval_env_1_1, eval_env_1_2, cpu_params):
    """
    STRICT ZERO-RANDOMNESS TEST (epsilon = 0.0, zero unlatch hacks!).
    Tests 4 different start delays (0, 8, 16, 24 frames) on 1-1 + unseen enemy timing on 1-2.
    """
    delays = (0, 8, 16, 24)
    xs_1_1 = []
    flag_hit = False

    for d in delays:
        s, info = eval_env_1_1.reset(fixed_noop=d)
        max_x = 0
        while True:
            q, _ = forward_dueling(s[None, :], cpu_params, lib=np)
            act = int(np.argmax(q[0]))
            s, _, term, trunc, info = eval_env_1_1.step(act)
            max_x = max(max_x, int(info.get("x_pos", 0)))
            if info.get("flag_get", False):
                flag_hit = True
            if term or trunc:
                break
        xs_1_1.append(max_x)

    # Also check generalization on Underground Stage 1-2!
    s, info = eval_env_1_2.reset(fixed_noop=6)
    x_1_2 = 0
    while True:
        q, _ = forward_dueling(s[None, :], cpu_params, lib=np)
        act = int(np.argmax(q[0]))
        s, _, term, trunc, info = eval_env_1_2.step(act)
        x_1_2 = max(x_1_2, int(info.get("x_pos", 0)))
        if term or trunc:
            break

    return float(np.mean(xs_1_1)), int(np.max(xs_1_1)), x_1_2, flag_hit


def save_plot(eval_eps, eval_mean_1_1, eval_max_1_1, eval_1_2):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9.5, 5))
    plt.plot(eval_eps, eval_mean_1_1, "o-", color="crimson", linewidth=2.2, label="1-1 Mean Autonomous X (4 Shifted Starts, ε=0)")
    plt.plot(eval_eps, eval_max_1_1, "--", color="royalblue", alpha=0.8, label="1-1 Peak Autonomous X (ε=0)")
    plt.plot(eval_eps, eval_1_2, "s-", color="darkorange", alpha=0.85, label="1-2 Underground Autonomous X (ε=0)")
    plt.axhline(3161, color="forestgreen", linestyle="-.", label="World 1-1 Flagpole (3161 px)")
    plt.title("Week 08: Zero-Randomness (ε=0.0) Generalization Across Shifted Starts & Stages")
    plt.xlabel("Training Episode")
    plt.ylabel("Pure-Autonomous X Distance (px)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()


def train_generalist(target_episodes=1_800, batch_size=256, capacity=50_000, resume=False):
    print(f"=== Week 08 Generalist Dueling DDQN + AdamW on [{DEVICE_NAME}] ===")
    rng = np.random.default_rng()

    if resume and LATEST_CKPT.exists():
        cpu_p, best_eval_mean, start_ep, eps = load_ckpt(LATEST_CKPT)
        print(f"Resumed from Ep {start_ep} | Best Pure-Autonomous Mean X: {best_eval_mean:.1f} px")
    else:
        cpu_p, best_eval_mean, start_ep, eps = init_dueling_params(), 0.0, 0, 1.0

    online = {k: xp.asarray(v) for k, v in cpu_p.items()}
    target = {k: v.copy() for k, v in online.items()}
    m_opt = {k: xp.zeros_like(v) for k, v in online.items()}
    v_opt = {k: xp.zeros_like(v) for k, v in online.items()}

    buf_s = xp.zeros((capacity, 839), dtype=xp.float32)
    buf_ns = xp.zeros((capacity, 839), dtype=xp.float32)
    buf_a = xp.zeros(capacity, dtype=xp.int64)
    buf_r = xp.zeros(capacity, dtype=xp.float32)
    buf_t = xp.zeros(capacity, dtype=xp.float32)
    ptr, size, t_step, env_steps = 0, 0, 0, 0

    vec_env = MultiStageVecEnv()
    eval_1_1 = GeneralistMarioEnv("SuperMarioBros-1-1-v0")
    eval_1_2 = GeneralistMarioEnv("SuperMarioBros-1-2-v0")

    states = vec_env.reset()
    ep_done = 0
    eval_eps, eval_means, eval_peaks, eval_1_2_hist = [], [], [], []
    best_peak_1_1, best_1_2, any_flag = 0, 0, False
    t0 = time.perf_counter()

    try:
        while ep_done < target_episodes:
            q_batch, _ = forward_dueling(xp.asarray(states), online, lib=xp)
            greedy = xp.asnumpy(xp.argmax(q_batch, axis=1)) if ON_GPU else np.argmax(q_batch, axis=1)

            actions = [
                (int(rng.choice((1, 2, 3, 4))) if rng.random() < 0.6 else int(rng.integers(0, 7)))
                if rng.random() < eps else int(greedy[i])
                for i in range(vec_env.num_envs)
            ]

            next_s, rews, terms, dones, xs, flags, _ = vec_env.step(actions)

            n = vec_env.num_envs
            if ptr + n <= capacity:
                buf_s[ptr:ptr + n] = xp.asarray(states)
                buf_ns[ptr:ptr + n] = xp.asarray(next_s)
                buf_a[ptr:ptr + n] = xp.asarray(actions)
                buf_r[ptr:ptr + n] = xp.asarray(rews)
                buf_t[ptr:ptr + n] = xp.asarray(terms)
            ptr = (ptr + n) % capacity
            size = min(size + n, capacity)
            env_steps += n
            states = next_s

            if size >= 2_000:
                t_step += 1
                b_idx = xp.asarray(rng.integers(0, size, size=batch_size))
                train_dueling_step(
                    buf_s[b_idx], buf_a[b_idx], buf_r[b_idx], buf_ns[b_idx], buf_t[b_idx],
                    online, target, m_opt, v_opt, t_step
                )
                if t_step % 400 == 0:
                    target = {k: v.copy() for k, v in online.items()}

            for i in range(n):
                if dones[i]:
                    ep_done += 1
                    cur_ep = start_ep + ep_done
                    eps = max(0.05, eps * 0.998)

                    # Validate 100% autonomously (epsilon=0.0!) every 120 episodes
                    if ep_done % 120 == 0 or ep_done == target_episodes:
                        snap_cpu = to_cpu(online)
                        mean_1_1, peak_1_1, x_1_2, flag_ok = evaluate_pure_autonomous(eval_1_1, eval_1_2, snap_cpu)
                        sps = env_steps / max(time.perf_counter() - t0, 1e-6)

                        eval_eps.append(cur_ep)
                        eval_means.append(mean_1_1)
                        eval_peaks.append(peak_1_1)
                        eval_1_2_hist.append(x_1_2)
                        best_peak_1_1 = max(best_peak_1_1, peak_1_1)
                        best_1_2 = max(best_1_2, x_1_2)
                        any_flag = any_flag or flag_ok

                        marker = ""
                        if mean_1_1 > best_eval_mean:
                            best_eval_mean = mean_1_1
                            save_ckpt(BEST_CKPT, snap_cpu, best_eval_mean, cur_ep, eps)
                            marker = " <-- NEW AUTONOMOUS BEST!"

                        save_ckpt(LATEST_CKPT, snap_cpu, best_eval_mean, cur_ep, eps)
                        print(
                            f"Ep {cur_ep:4d} | Pure-Solo 1-1 Avg X: {mean_1_1:6.1f} (Peak {peak_1_1:4d}) "
                            f"| 1-2 X: {x_1_2:4d} | Eps: {eps:.2f} | {sps:5.0f} st/s{marker}"
                        )
    finally:
        vec_env.close()
        eval_1_1.close()
        eval_1_2.close()

    if eval_eps:
        save_plot(eval_eps, eval_means, eval_peaks, eval_1_2_hist)

    log_metrics(
        week_key="week08",
        title="Generalist Dueling DDQN + AdamW (Zero-Randomness)",
        status="Completed",
        key_metric=f"Solo 1-1 Avg X: {best_eval_mean:.0f} px (Peak {best_peak_1_1}) • 1-2 X: {best_1_2} px",
        artifact_path="artifacts/week08/generalist_mario_training.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1800)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_generalist(target_episodes=args.episodes, resume=args.resume)
