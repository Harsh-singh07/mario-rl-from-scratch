"""Train Pure-NumPy Double DQN on Super Mario Bros World 1-1."""

import argparse
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.utils.readme_updater import log_metrics
from src.week06_mario_env.mario_wrappers import MarioEnv
from src.week07_mario_dqn.mario_agent import MarioDDQNAgent
from src.week07_mario_dqn.mario_network import (
    copy_parameters,
    load_checkpoint,
    save_checkpoint,
)

OUT_DIR = Path("artifacts/week07")
BEST_CKPT = OUT_DIR / "mario_best.npz"
LATEST_CKPT = OUT_DIR / "mario_latest.npz"
PLOT_PATH = OUT_DIR / "mario_ddqn_training.png"


def save_mario_plot(x_history, reward_history, window=25):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    episodes = np.arange(1, len(x_history) + 1)

    fig, (ax_x, ax_rew) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)

    # Panel 1: Max X-Position vs World 1-1 Landmarks
    ax_x.plot(episodes, x_history, alpha=0.25, color="royalblue", label="Episode Max X")
    if len(x_history) >= window:
        smooth_x = np.convolve(x_history, np.ones(window) / window, mode="valid")
        ax_x.plot(episodes[window - 1:], smooth_x, color="crimson", linewidth=2.2, label=f"{window}-ep Moving Avg")

    # World 1-1 obstacle landmarks
    ax_x.axhline(448, color="gray", linestyle=":", alpha=0.7, label="Pipe 1 (x=448)")
    ax_x.axhline(736, color="darkorange", linestyle="--", alpha=0.8, label="Tall Pipe 3 (x=736)")
    ax_x.axhline(1580, color="purple", linestyle="--", alpha=0.7, label="Mid-Level (x=1580)")
    ax_x.axhline(3161, color="forestgreen", linestyle="-.", alpha=0.9, label="Flagpole! (x=3161)")
    ax_x.set_title("Week 07: Pure-NumPy Double DQN Learning World 1-1")
    ax_x.set_ylabel("Farthest X Position (px)")
    ax_x.grid(True, alpha=0.3)
    ax_x.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Scaled Episode Reward
    ax_rew.plot(episodes, reward_history, alpha=0.25, color="seagreen", label="Episode Reward")
    if len(reward_history) >= window:
        smooth_r = np.convolve(reward_history, np.ones(window) / window, mode="valid")
        ax_rew.plot(episodes[window - 1:], smooth_r, color="darkgreen", linewidth=2.2, label=f"{window}-ep Moving Avg")
    ax_rew.set_xlabel("Episode")
    ax_rew.set_ylabel("Scaled Total Reward")
    ax_rew.grid(True, alpha=0.3)
    ax_rew.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training graph saved to: {PLOT_PATH}")


def evaluate_best_checkpoint(env, best_params, num_runs=3):
    """Evaluates best saved network with low exploration (epsilon=0.02)."""
    rng = np.random.default_rng(0)
    eval_agent = MarioDDQNAgent(state_dim=env.state_dim, num_actions=env.num_actions)
    eval_agent.online_params = copy_parameters(best_params)

    best_eval_x = 0
    cleared = False
    for _ in range(num_runs):
        state, info = env.reset()
        while True:
            # Tiny 2% jitter breaks any deterministic NES frame alignment ties
            if rng.random() < 0.02:
                action = int(rng.choice((1, 2, 4)))
            else:
                action = eval_agent.best_action(state)
            state, _, term, trunc, info = env.step(action)
            best_eval_x = max(best_eval_x, int(info.get("x_pos", 0)))
            if info.get("flag_get", False):
                cleared = True
            if term or trunc:
                break
    return best_eval_x, cleared


def train_mario(num_episodes=600, resume=False):
    env = MarioEnv(stage_id="SuperMarioBros-1-1-v0", skip_frames=4, num_stack=4)
    agent = MarioDDQNAgent(state_dim=env.state_dim, num_actions=env.num_actions)

    start_ep = 1
    all_time_best_x = 0
    flag_captures = 0

    if resume and LATEST_CKPT.exists():
        params, saved_best_x, last_ep, saved_eps = load_checkpoint(LATEST_CKPT)
        agent.online_params = copy_parameters(params)
        agent.target_params = copy_parameters(params)
        agent.epsilon = saved_eps
        all_time_best_x = saved_best_x
        start_ep = last_ep + 1
        print(f"Resumed from {LATEST_CKPT} (Episode {last_ep}, Best X={all_time_best_x}, Eps={saved_eps:.3f})")

    best_params = copy_parameters(agent.online_params)
    if resume and BEST_CKPT.exists():
        best_params, _, _, _ = load_checkpoint(BEST_CKPT)

    x_history, reward_history = [], []
    t0 = time.perf_counter()

    print(f"=== Training Pure-NumPy Mario DDQN for {num_episodes} Episodes ===")
    for ep in range(start_ep, start_ep + num_episodes):
        state, info = env.reset()
        ep_reward = 0.0
        ep_max_x = int(info.get("x_pos", 40))

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)

            agent.step(state, action, reward, next_state, terminated)

            state = next_state
            ep_reward += reward
            ep_max_x = max(ep_max_x, int(info.get("x_pos", 0)))

            if terminated or truncated:
                if info.get("flag_get", False):
                    flag_captures += 1
                break

        agent.decay_epsilon()
        x_history.append(ep_max_x)
        reward_history.append(ep_reward)

        # Save a new best brain checkpoint whenever Mario pushes farther right!
        if ep_max_x > all_time_best_x or info.get("flag_get", False):
            all_time_best_x = max(all_time_best_x, ep_max_x)
            best_params = copy_parameters(agent.online_params)
            save_checkpoint(BEST_CKPT, best_params, all_time_best_x, ep, agent.epsilon)
            print(f"  [NEW RECORD!] Ep {ep:4d} -> Max X: {ep_max_x:4d} px | Flag: {bool(info.get('flag_get'))}")

        if ep % 25 == 0:
            elapsed = time.perf_counter() - t0
            avg_x = float(np.mean(x_history[-25:]))
            avg_r = float(np.mean(reward_history[-25:]))
            sps = agent.env_steps / max(elapsed, 1e-6)
            print(
                f"Ep {ep:4d} | 25-ep Avg X: {avg_x:6.1f} | Best X: {all_time_best_x:4d} "
                f"| Avg Rew: {avg_r:6.2f} | Eps: {agent.epsilon:.3f} | Speed: {sps:5.0f} st/s"
            )
            save_checkpoint(LATEST_CKPT, agent.online_params, all_time_best_x, ep, agent.epsilon)

    save_checkpoint(LATEST_CKPT, agent.online_params, all_time_best_x, start_ep + num_episodes - 1, agent.epsilon)
    save_mario_plot(x_history, reward_history)

    eval_x, eval_flag = evaluate_best_checkpoint(env, best_params)
    env.close()

    peak_x = max(all_time_best_x, eval_x)
    flag_str = "YES! Flagpole!" if (flag_captures > 0 or eval_flag) else f"{peak_x / 3161 * 100:.1f}% of 1-1"
    print(f"\n--- Week 07 Complete | Peak X: {peak_x} px ({flag_str}) | Eval X: {eval_x} px ---")

    log_metrics(
        week_key="week07",
        title="Mario World 1-1 Pure-NumPy DDQN",
        status="Completed",
        key_metric=f"Best X: {peak_x} px ({flag_str}) • Eval X: {eval_x} px",
        artifact_path="artifacts/week07/mario_ddqn_training.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_mario(num_episodes=args.episodes, resume=args.resume)
