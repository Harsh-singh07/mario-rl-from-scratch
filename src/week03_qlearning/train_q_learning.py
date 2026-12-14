from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.week02_gridworld.environment import GridWorld
from src.week03_qlearning.q_learning_agent import QLearningAgent


def save_training_plot(episode_rewards, window=50):
    output_dir = Path("artifacts/week03")
    output_dir.mkdir(parents=True, exist_ok=True)

    episodes = np.arange(1, len(episode_rewards) + 1)
    moving_avg = np.convolve(
        episode_rewards, np.ones(window) / window, mode="valid"
    )

    plt.figure(figsize=(9, 5))
    plt.plot(episodes, episode_rewards, alpha=0.25, color="steelblue", label="Episode reward")
    plt.plot(
        episodes[window - 1:],
        moving_avg,
        color="crimson",
        linewidth=2,
        label=f"{window}-episode moving avg",
    )
    plt.title("Week 03: Tabular Q-Learning Training Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plot_path = output_dir / "q_learning_rewards.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nTraining graph saved to: {plot_path}")


def train_q_learning(num_episodes=2_000):
    env = GridWorld(max_steps=50)

    agent = QLearningAgent(
        rows=env.rows,
        cols=env.cols,
        num_actions=4,
        learning_rate=0.1,
        discount_factor=0.95,
    )

    episode_rewards = []
    successes = 0

    for episode in range(1, num_episodes + 1):
        state, info = env.reset()
        total_reward = 0.0

        while True:
            # Epsilon-greedy action selection
            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = env.step(action)

            agent.update(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                terminated=terminated,
                truncated=truncated,
            )

            state = next_state
            total_reward += reward

            if terminated or truncated:
                break

        # Decay exploration rate once per episode
        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        if terminated:
            successes += 1

        if episode % 200 == 0:
            recent_rewards = episode_rewards[-200:]
            average_recent_reward = sum(recent_rewards) / len(recent_rewards)

            print(
                f"Episode {episode:4d}"
                f" | Successes: {successes:4d}"
                f" | Recent avg reward: {average_recent_reward:6.3f}"
                f" | Epsilon: {agent.epsilon:.3f}"
            )

    print("\n--- Training Complete ---")
    print(f"Episodes: {num_episodes}")
    print(f"Successful training episodes: {successes}")
    print(f"Non-zero Q-values: {np.count_nonzero(agent.q_table)}")

    print("\nQ-values at state (4, 3) [up, down, left, right]:")
    print(agent.q_table[4, 3])

    save_training_plot(episode_rewards)
    return agent, episode_rewards


if __name__ == "__main__":
    train_q_learning()
