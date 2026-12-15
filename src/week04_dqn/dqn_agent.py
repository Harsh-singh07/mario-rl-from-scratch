"""Deep Q-Network (DQN) Agent in pure NumPy."""

import numpy as np

from src.week04_dqn.q_network import (
    backward,
    copy_parameters,
    encode_state,
    forward,
    initialize_parameters,
    update_parameters,
)
from src.week04_dqn.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        rows=5,
        cols=5,
        num_actions=4,
        hidden_dim=64,
        learning_rate=0.05,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.992,
        batch_size=32,
        target_update_freq=100,
        seed=42,
    ):
        self.rows = rows
        self.cols = cols
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.rng = np.random.default_rng(seed)

        state_dim = rows * cols
        self.online_params = initialize_parameters(state_dim, hidden_dim, num_actions, seed)
        self.target_params = copy_parameters(self.online_params)
        self.memory = ReplayBuffer(capacity=10_000, seed=seed)
        self.train_steps = 0

    def best_action(self, state):
        state_vec = encode_state(state, self.rows, self.cols)[None, :]
        q_values, _ = forward(state_vec, self.online_params)
        return int(np.argmax(q_values[0]))

    def select_action(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.num_actions))
        return self.best_action(state)

    def remember(self, state, action, reward, next_state, terminated):
        s_vec = encode_state(state, self.rows, self.cols)
        ns_vec = encode_state(next_state, self.rows, self.cols)
        self.memory.push(s_vec, action, reward, ns_vec, terminated)

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, terminateds = self.memory.sample(self.batch_size)

        # 1. Compute Bellman targets using the FROZEN target network
        next_q_target, _ = forward(next_states, self.target_params)
        max_next_q = np.max(next_q_target, axis=1)
        target_q = rewards + self.discount_factor * (1.0 - terminateds) * max_next_q

        # 2. Forward & backward pass on the ONLINE network
        q_pred, cache = forward(states, self.online_params)
        grads = backward(states, actions, target_q, self.online_params, cache)
        self.online_params = update_parameters(self.online_params, grads, self.learning_rate)

        # 3. Periodically sync target network with online network
        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.target_params = copy_parameters(self.online_params)

        td_loss = float(np.mean((q_pred[np.arange(self.batch_size), actions] - target_q) ** 2))
        return td_loss

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
