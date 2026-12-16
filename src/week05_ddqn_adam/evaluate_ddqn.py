"""Benchmark Week 05 (Double DQN + Adam + Huber) vs Week 04 (DQN + SGD) on 10x10 Lava GridWorld."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.utils.readme_updater import log_metrics
from src.week04_dqn.dqn_agent import DQNAgent
from src.week05_ddqn_adam.ddqn_agent import DoubleDQNAgent
from src.week05_ddqn_adam.hard_gridworld import HardGridWorld


def run_training(agent, label, num_episodes=1_200):
    env = HardGridWorld(max_steps=100)
    rewards_history = []
    goal_hits = 0

    print(f"\n=== Training {label} on 10x10 Lava GridWorld ===")
    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        ep_reward = 0.0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)

            agent.remember(state, action, reward, next_state, terminated)
            agent.train_step()

            state = next_state
            ep_reward += reward

            if terminated or truncated:
                if terminated and not info["died"]:
                    goal_hits += 1
                break

        agent.decay_epsilon()
        rewards_history.append(ep_reward)

        if episode % 300 == 0:
            avg_recent = float(np.mean(rewards_history[-200:]))
            print(
                f"Episode {episode:4d} | Goal hits: {goal_hits:4d} "
                f"| Recent avg reward: {avg_recent:6.3f} | Epsilon: {agent.epsilon:.3f}"
            )

    return rewards_history


def save_comparison_plot(dqn_rewards, ddqn_rewards, window=50):
    output_dir = Path("artifacts/week05")
    output_dir.mkdir(parents=True, exist_ok=True)

    dqn_smooth = np.convolve(dqn_rewards, np.ones(window) / window, mode="valid")
    ddqn_smooth = np.convolve(ddqn_rewards, np.ones(window) / window, mode="valid")
    x_axis = np.arange(window, len(ddqn_rewards) + 1)

    plt.figure(figsize=(9, 5))
    plt.plot(x_axis, dqn_smooth, color="slategray", linewidth=2, linestyle="--", label="Week 04: Vanilla DQN + SGD")
    plt.plot(x_axis, ddqn_smooth, color="crimson", linewidth=2.5, label="Week 05: Double DQN + Adam + Huber")
    plt.axhline(0.83, color="forestgreen", linestyle=":", alpha=0.8, label="Optimal Reward (+0.83 / 18 steps)")
    plt.title("Week 05 Benchmark: Double DQN + Adam vs. Vanilla DQN (10x10 Lava Maze)")
    plt.xlabel("Episode")
    plt.ylabel(f"Moving Average Reward ({window} eps)")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plot_path = output_dir / "ddqn_vs_dqn_lava.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nComparison graph saved to: {plot_path}")


def evaluate_agent(agent, num_episodes=100):
    env = HardGridWorld(max_steps=100)
    steps_list, goals, deaths = [], 0, 0

    for _ in range(num_episodes):
        state, _ = env.reset()
        steps = 0
        while True:
            action = agent.best_action(state)
            state, _, terminated, truncated, info = env.step(action)
            steps += 1
            if terminated or truncated:
                if terminated and not info["died"]:
                    goals += 1
                elif info.get("died"):
                    deaths += 1
                break
        steps_list.append(steps)

    success_rate = (goals / num_episodes) * 100
    avg_steps = float(np.mean(steps_list))
    return success_rate, avg_steps, deaths


if __name__ == "__main__":
    # 1. Baseline: Week 04 Vanilla DQN + SGD on 10x10 Lava GridWorld
    vanilla_dqn = DQNAgent(
        rows=10, cols=10, hidden_dim=128, learning_rate=0.02,
        discount_factor=0.97, epsilon_decay=0.995, batch_size=64, target_update_freq=200
    )
    dqn_rewards = run_training(vanilla_dqn, "Week 04 Vanilla DQN (SGD)", num_episodes=1_200)

    # 2. Upgrade: Week 05 Double DQN + Adam + Huber
    ddqn_agent = DoubleDQNAgent(rows=10, cols=10, hidden_dim=128)
    ddqn_rewards = run_training(ddqn_agent, "Week 05 Double DQN (Adam + Huber)", num_episodes=1_200)

    save_comparison_plot(dqn_rewards, ddqn_rewards)

    dqn_sr, dqn_steps, _ = evaluate_agent(vanilla_dqn)
    ddqn_sr, ddqn_steps, ddqn_deaths = evaluate_agent(ddqn_agent)

    print("\n--- Final Greedy Evaluation (10x10 Lava Maze) ---")
    print(f"Vanilla DQN + SGD       -> Success: {dqn_sr:6.2f}% | Avg Steps: {dqn_steps:5.2f}")
    print(f"Double DQN + Adam+Huber -> Success: {ddqn_sr:6.2f}% | Avg Steps: {ddqn_steps:5.2f} | Lava Deaths: {ddqn_deaths}")

    log_metrics(
        week_key="week05",
        title="Double DQN + Adam + Huber (10x10 Lava Maze)",
        status="Completed",
        key_metric=f"Success: {ddqn_sr:.1f}% • Avg Steps: {ddqn_steps:.2f}",
        artifact_path="artifacts/week05/ddqn_vs_dqn_lava.png",
    )
