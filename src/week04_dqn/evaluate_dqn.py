"""Train and evaluate Pure-NumPy DQN on 5x5 GridWorld."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.utils.readme_updater import log_metrics
from src.week02_gridworld.environment import GridWorld
from src.week04_dqn.dqn_agent import DQNAgent
from src.week04_dqn.q_network import encode_state, forward


def save_dqn_plot(episode_rewards, window=50):
    output_dir = Path("artifacts/week04")
    output_dir.mkdir(parents=True, exist_ok=True)

    episodes = np.arange(1, len(episode_rewards) + 1)
    moving_avg = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")

    plt.figure(figsize=(9, 5))
    plt.plot(episodes, episode_rewards, alpha=0.25, color="royalblue", label="Episode reward")
    plt.plot(episodes[window - 1:], moving_avg, color="darkorange", linewidth=2, label=f"{window}-ep moving avg")
    plt.title("Week 04: Pure-NumPy DQN Training Rewards (GridWorld)")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plot_path = output_dir / "dqn_rewards.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nTraining graph saved to: {plot_path}")


def train_dqn(num_episodes=800):
    env = GridWorld(max_steps=50)
    agent = DQNAgent(rows=env.rows, cols=env.cols, num_actions=4)

    episode_rewards = []
    successes = 0

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        total_reward = 0.0

        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)

            agent.remember(state, action, reward, next_state, terminated)
            agent.train_step()

            state = next_state
            total_reward += reward

            if terminated or truncated:
                break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)
        if terminated:
            successes += 1

        if episode % 100 == 0:
            avg_recent = np.mean(episode_rewards[-100:])
            print(
                f"Episode {episode:4d} | Successes: {successes:3d} "
                f"| Recent avg reward: {avg_recent:6.3f} | Epsilon: {agent.epsilon:.3f}"
            )

    q_near_goal, _ = forward(encode_state((4, 3))[None, :], agent.online_params)
    print("\nPredicted Q-values at (4, 3) [up, down, left, right]:")
    print(np.round(q_near_goal[0], 3))

    save_dqn_plot(episode_rewards)
    return agent


def evaluate_dqn(agent, num_episodes=100):
    env = GridWorld(max_steps=50)
    rewards, steps_list, successes = [], [], 0

    for _ in range(num_episodes):
        state, _ = env.reset()
        ep_reward, steps = 0.0, 0

        while True:
            action = agent.best_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            steps += 1
            if terminated or truncated:
                break

        rewards.append(ep_reward)
        steps_list.append(steps)
        if terminated:
            successes += 1

    success_rate = (successes / num_episodes) * 100
    avg_steps = float(np.mean(steps_list))

    print("\n--- DQN Greedy Evaluation ---")
    print(f"Success rate:  {success_rate:.2f}%")
    print(f"Average steps: {avg_steps:.2f}")

    log_metrics(
        week_key="week04",
        title="Pure-NumPy DQN (Replay + Target Net)",
        status="Completed",
        key_metric=f"Success: {success_rate:.1f}% | Avg Steps: {avg_steps:.2f}",
        artifact_path="artifacts/week04/dqn_rewards.png",
    )


if __name__ == "__main__":
    trained_agent = train_dqn(num_episodes=800)
    evaluate_dqn(trained_agent, num_episodes=100)
