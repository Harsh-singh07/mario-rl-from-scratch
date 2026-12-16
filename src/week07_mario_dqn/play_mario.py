"""Watch your saved Pure-NumPy Mario neural network play World 1-1 live!"""

import os

# Keep single-step NumPy inference fast on 13th Gen Intel hybrid cores
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import matplotlib.pyplot as plt
import numpy as np

from src.week06_mario_env.mario_wrappers import MarioEnv
from src.week07_mario_dqn.mario_network import forward_mario, load_checkpoint
from src.week07_mario_dqn.train_mario import BEST_CKPT


def watch_mario(episodes=3):
    if not BEST_CKPT.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {BEST_CKPT}. Run train_mario.py first!"
        )

    params, saved_best_x, saved_ep, _ = load_checkpoint(BEST_CKPT)
    print(f"Loaded Pure-NumPy Brain from Episode {saved_ep} (Record X = {saved_best_x} px)")

    # Run emulator in fast mode and stream frames to a reliable live window
    env = MarioEnv(
        stage_id="SuperMarioBros-1-1-v0",
        skip_frames=4,
        num_stack=4,
        render_mode=None,
    )
    rng = np.random.default_rng(7)

    plt.ion()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    fig.canvas.manager.set_window_title("Pure-NumPy Mario AI — Live Gameplay")
    state, info = env.reset()
    img_display = ax.imshow(env.last_rgb)
    ax.axis("off")
    title_text = ax.set_title("Starting Mario...", fontsize=11, fontweight="bold")
    fig.tight_layout()

    try:
        for ep in range(1, episodes + 1):
            if ep > 1:
                state, info = env.reset()

            total_reward = 0.0
            prev_x = int(info.get("x_pos", 40))
            stalled_steps = 0
            max_ep_x = prev_x

            while True:
                # Stop cleanly if you close the game window
                if not plt.fignum_exists(fig.number):
                    print("\nGame window closed by user.")
                    return

                # 1. Pure-NumPy forward pass
                q_vals, _ = forward_mario(state[None, :], params)
                greedy_action = int(np.argmax(q_vals[0]))

                # 2. NES 'A'-Button Unlatch Fix:
                # If Mario's X hasn't increased for 2 steps (pressed against a pipe
                # or landing from a jump), tap 'Right' (action 1) once to release 'A'!
                if stalled_steps >= 2:
                    action = 1
                    stalled_steps = 0
                elif rng.random() < 0.03:
                    action = int(rng.choice((1, 2, 4)))
                else:
                    action = greedy_action

                # 3. Step the NES emulator
                state, reward, terminated, truncated, info = env.step(action)
                total_reward += reward

                cur_x = int(info.get("x_pos", 0))
                max_ep_x = max(max_ep_x, cur_x)

                if cur_x <= prev_x:
                    stalled_steps += 1
                else:
                    stalled_steps = 0
                prev_x = cur_x

                # 4. Update live gameplay window (~30 agent steps/s = real-time NES speed)
                btn_name = env.ACTION_MEANINGS[action]
                img_display.set_data(env.last_rgb)
                title_text.set_text(
                    f"Run {ep}/{episodes} | X: {cur_x} / 3161 px ({cur_x / 3161 * 100:.0f}%)\n"
                    f"Controller: {btn_name}"
                )
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                time.sleep(0.03)

                if terminated or truncated:
                    print(
                        f"Live Run {ep} -> Max X: {max_ep_x:4d} px "
                        f"| Flagpole: {bool(info.get('flag_get'))} "
                        f"| Reward: {total_reward:6.2f}"
                    )
                    time.sleep(0.8)
                    break
    finally:
        plt.ioff()
        plt.close(fig)
        env.close()


if __name__ == "__main__":
    watch_mario(episodes=3)
