"""100% Autonomous Mario Player: ZERO random moves, ZERO hard-coded button rules!"""

import argparse
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import matplotlib.pyplot as plt
import numpy as np

from src.week08_generalist_mario.generalist_env import GeneralistMarioEnv
from src.week08_generalist_mario.train_generalist import BEST_CKPT, forward_dueling, load_ckpt


def play_autonomous(stage_id="SuperMarioBros-1-1-v0", episodes=5):
    if not BEST_CKPT.exists():
        raise FileNotFoundError(f"Run train_generalist.py first to create {BEST_CKPT}!")

    params, best_mean_x, saved_ep, _ = load_ckpt(BEST_CKPT)
    print(f"Loaded Generalist Brain (Ep {saved_ep} | Verified Solo Mean X = {best_mean_x:.1f} px)")

    # Uses random start delays on every live run to prove Mario isn't memorizing!
    env = GeneralistMarioEnv(stage_id=stage_id, max_noop_frames=28, seed=None)

    plt.ion()
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    fig.canvas.manager.set_window_title(f"100% Autonomous Generalist Mario — {stage_id}")
    state, info = env.reset()
    img = ax.imshow(env.last_rgb)
    ax.axis("off")
    title = ax.set_title("", fontsize=10.5, fontweight="bold")
    fig.tight_layout()

    try:
        for ep in range(1, episodes + 1):
            if ep > 1:
                state, info = env.reset()  # Fresh random start delay every life!
            max_x = 0

            while True:
                if not plt.fignum_exists(fig.number):
                    return

                # 100% PURE NEURAL NETWORK DECISION (0% randomness, 0 manual overrides!)
                q_vals, _ = forward_dueling(state[None, :], params, lib=np)
                action = int(np.argmax(q_vals[0]))

                state, _, term, trunc, info = env.step(action)
                cur_x = int(info.get("x_pos", 0))
                max_x = max(max_x, cur_x)

                img.set_data(env.last_rgb)
                title.set_text(
                    f"{stage_id} | Run {ep}/{episodes} (Random Start Timing)\n"
                    f"X: {cur_x} px | Pure Neural Action: {env.ACTION_MEANINGS[action]}"
                )
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                time.sleep(0.055)

                if term or trunc:
                    print(f"Solo Run {ep} ({stage_id}) -> Max X: {max_x:4d} px | Flag: {bool(info.get('flag_get'))}")
                    time.sleep(0.8)
                    break

        print("\nPlayback finished! Close the window whenever you're ready.")
        plt.ioff()
        plt.show(block=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, default="SuperMarioBros-1-1-v0")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()
    play_autonomous(stage_id=args.stage, episodes=args.episodes)
