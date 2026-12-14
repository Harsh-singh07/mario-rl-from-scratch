from src.utils.readme_updater import log_metrics
from src.week02_gridworld.environment import GridWorld
from src.week03_qlearning.train_q_learning import train_q_learning


def evaluate_q_learning(agent, num_episodes=100):
    env = GridWorld(max_steps=50)

    total_rewards = []
    steps_per_episode = []
    successes = 0

    for _ in range(num_episodes):
        state, info = env.reset()
        episode_reward = 0.0
        steps = 0

        while True:
            # Pure greedy action during evaluation (no random exploration)
            action = agent.best_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)

            state = next_state
            episode_reward += reward
            steps += 1

            if terminated or truncated:
                break

        total_rewards.append(episode_reward)
        steps_per_episode.append(steps)

        if terminated:
            successes += 1

    success_rate = (successes / num_episodes) * 100
    average_reward = sum(total_rewards) / num_episodes
    average_steps = sum(steps_per_episode) / num_episodes

    print("\n--- Greedy Policy Evaluation ---")
    print(f"Evaluation episodes: {num_episodes}")
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Average reward: {average_reward:.3f}")
    print(f"Average steps: {average_steps:.2f}")

    # Log metrics inside the function where success_rate & average_steps exist!
    log_metrics(
        week_key="week03",
        title="Tabular Q-Learning",
        status="Completed",
        key_metric=f"Success: {success_rate:.1f}% | Avg Steps: {average_steps:.2f}",
        artifact_path="artifacts/week03/q_learning_rewards.png",
    )

    return success_rate, average_reward, average_steps


if __name__ == "__main__":
    trained_agent, _ = train_q_learning(num_episodes=2_000)
    evaluate_q_learning(trained_agent, num_episodes=100)
