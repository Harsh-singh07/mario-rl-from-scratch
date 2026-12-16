"""Week 06 Benchmark: Headless FPS test, ASCII view, and 3-panel visual diagnostic."""

import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.utils.readme_updater import log_metrics
from src.week06_mario_env.mario_wrappers import MarioEnv
from src.week06_mario_env.state_extractor import grid_to_ascii


def save_state_preview(rgb_frame, current_grid, prev_grid, x_pos, steps_per_sec):
    output_dir = Path("artifacts/week06")
    output_dir.mkdir(parents=True, exist_ok=True)

    motion_delta = current_grid - prev_grid

    fig, (ax_raw, ax_grid, ax_motion) = plt.subplots(1, 3, figsize=(13, 4.2))

    ax_raw.imshow(rgb_frame)
    ax_raw.set_title(f"1. Raw NES Frame (240x256x3)\nWorld 1-1 | x_pos = {x_pos}")
    ax_raw.axis("off")

    im1 = ax_grid.imshow(current_grid, cmap="viridis", vmin=0.0, vmax=1.0)
    ax_grid.set_title("2. NumPy Agent View (13x16 Grid)\n888x Smaller Input!")
    ax_grid.set_xlabel("16 Tile Columns")
    ax_grid.set_ylabel("13 Tile Rows")
    plt.colorbar(im1, ax=ax_grid, fraction=0.046, pad=0.04)

    im2 = ax_motion.imshow(motion_delta, cmap="coolwarm", vmin=-0.4, vmax=0.4)
    ax_motion.set_title("3. Frame-Stack Motion (t - t_prev)\nCaptures Jump & Enemy Velocity")
    ax_motion.axis("off")
    plt.colorbar(im2, ax=ax_motion, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Week 06 Mario Vision Pipeline — Headless Speed: {steps_per_sec:.0f} Agent Steps/s "
        f"({steps_per_sec * 4:.0f} NES FPS)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()

    plot_path = output_dir / "mario_state_preview.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nVisual diagnostic saved to: {plot_path}")


def run_week06_benchmark(num_episodes=5):
    env = MarioEnv(stage_id="SuperMarioBros-1-1-v0", skip_frames=4, num_stack=4)
    rng = np.random.default_rng(42)
    candidate_actions = (1, 2, 4, 3, 5)
    action_probs = (0.25, 0.30, 0.30, 0.10, 0.05)

    total_agent_steps = 0
    max_distance = 0
    snapshot = None

    print("=== Running Week 06 Headless Mario Benchmark ===")
    start_time = time.perf_counter()

    for ep in range(1, num_episodes + 1):
        state, info = env.reset()
        ep_reward = 0.0
        ep_steps = 0
        prev_grid = env.last_grid.copy()

        while True:
            action = int(rng.choice(candidate_actions, p=action_probs))
            next_state, reward, terminated, truncated, info = env.step(action)

            ep_steps += 1
            total_agent_steps += 1
            ep_reward += reward
            x_pos = int(info.get("x_pos", 0))
            max_distance = max(max_distance, x_pos)

            # Capture an action-packed mid-air snapshot past the first Goomba/pipe
            if snapshot is None and x_pos > 280 and np.abs(env.last_grid - prev_grid).max() > 0.12:
                snapshot = (
                    env.last_rgb.copy(),
                    env.last_grid.copy(),
                    prev_grid.copy(),
                    x_pos,
                )

            prev_grid = env.last_grid.copy()
            state = next_state

            if terminated or truncated:
                print(
                    f"Episode {ep} | Steps: {ep_steps:3d} | Max X: {info.get('x_pos', 0):4d} "
                    f"| Scaled Reward: {ep_reward:6.2f} | State shape: {state.shape}"
                )
                break

    elapsed = time.perf_counter() - start_time
    steps_per_sec = total_agent_steps / max(elapsed, 1e-6)
    nes_fps = steps_per_sec * env.skip_frames

    if snapshot is None:
        snapshot = (env.last_rgb.copy(), env.last_grid.copy(), prev_grid.copy(), max_distance)

    rgb_snap, grid_snap, prev_snap, snap_x = snapshot

    print(f"\n--- Pure-NumPy ASCII View at x_pos = {snap_x} ---")
    print(grid_to_ascii(grid_snap))

    print("\n--- Benchmark Summary ---")
    print(f"State Vector Shape:  ({env.state_dim},)  (4 stacked 13x16 grids)")
    print(f"Agent Steps / Sec:   {steps_per_sec:.1f} steps/s")
    print(f"Effective NES Speed: {nes_fps:.1f} FPS ({nes_fps / 60.0:.1f}x real-time!)")
    print(f"Farthest Random X:   {max_distance} px")

    save_state_preview(rgb_snap, grid_snap, prev_snap, snap_x, steps_per_sec)
    env.close()

    log_metrics(
        week_key="week06",
        title="Mario NES Env + 13x16 State Extractor",
        status="Completed",
        key_metric=f"Speed: {nes_fps:.0f} NES FPS • Max Random X: {max_distance}",
        artifact_path="artifacts/week06/mario_state_preview.png",
    )


if __name__ == "__main__":
    run_week06_benchmark()
