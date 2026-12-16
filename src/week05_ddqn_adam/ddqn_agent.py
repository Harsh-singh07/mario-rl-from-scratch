"""Double Deep Q-Network (DDQN) Agent powered by Adam and Huber Loss."""

import numpy as np

from src.week04_dqn.q_network import (
    copy_parameters,
    encode_state,
    forward,
    initialize_parameters,
)
from src.week04_dqn.replay_buffer import ReplayBuffer
from src.week05_ddqn_adam.losses import backward_huber
from src.week05_ddqn_adam.optimizers import AdamOptimizer


class DoubleDQNAgent:
    def __init__(
        self,
        rows=10,
        cols=10,
        num_actions=4,
        hidden_dim=128,
        learning_rate=0.002,
        discount_factor=0.97,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        batch_size=64,
        target_update_freq=200,
        seed=42,
    ):
        self.rows = rows
        self.cols = cols
        self.num_actions = num_actions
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
        self.optimizer = AdamOptimizer(self.online_params, lr=learning_rate)
        self.memory = ReplayBuffer(capacity=20_000, seed=seed)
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

        # --- DOUBLE DQN TARGET ---
        # 1. Online network SELECTS the best next action
        next_q_online, _ = forward(next_states, self.online_params)
        best_next_actions = np.argmax(next_q_online, axis=1)

        # 2. Frozen target network EVALUATES that chosen action
        next_q_target, _ = forward(next_states, self.target_params)
        double_q_next = next_q_target[np.arange(self.batch_size), best_next_actions]

        target_q = rewards + self.discount_factor * (1.0 - terminateds) * double_q_next

        # 3. Huber Loss + Adam update on Online network
        _, cache = forward(states, self.online_params)
        loss, grads = backward_huber(states, actions, target_q, self.online_params, cache)
        self.online_params = self.optimizer.step(self.online_params, grads)

        self.train_steps += 1
        if self.train_steps % self.target_update_freq == 0:
            self.target_params = copy_parameters(self.online_params)

        return loss

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
