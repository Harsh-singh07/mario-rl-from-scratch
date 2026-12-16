"""Pure-NumPy Double DQN Agent for Super Mario Bros."""

import numpy as np

from src.week05_ddqn_adam.optimizers import AdamOptimizer
from src.week07_mario_dqn.fast_replay_buffer import FastReplayBuffer
from src.week07_mario_dqn.mario_network import (
    backward_mario_huber,
    copy_parameters,
    forward_mario,
    initialize_mario_params,
)


class MarioDDQNAgent:
    def __init__(
        self,
        state_dim=832,
        num_actions=7,
        learning_rate=0.00025,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.996,
        batch_size=64,
        warmup_steps=1_000,
        train_freq=4,
        target_update_freq=500,
        buffer_capacity=40_000,
        seed=42,
    ):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.discount_factor = np.float32(discount_factor)
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.warmup_steps = warmup_steps
        self.train_freq = train_freq
        self.target_update_freq = target_update_freq
        self.rng = np.random.default_rng(seed)

        self.online_params = initialize_mario_params(
            state_dim=state_dim, h1=256, h2=128, num_actions=num_actions, seed=seed
        )
        self.target_params = copy_parameters(self.online_params)
        self.optimizer = AdamOptimizer(self.online_params, lr=learning_rate)
        self.memory = FastReplayBuffer(state_dim=state_dim, capacity=buffer_capacity, seed=seed)

        self.env_steps = 0
        self.grad_steps = 0

    def best_action(self, state):
        q_values, _ = forward_mario(state[None, :], self.online_params)
        return int(np.argmax(q_values[0]))

    def select_action(self, state):
        if self.rng.random() < self.epsilon:
            # Slight forward-bias during random exploration helps Mario discover pipes early!
            if self.rng.random() < 0.65:
                return int(self.rng.choice((1, 2, 3, 4)))
            return int(self.rng.integers(0, self.num_actions))
        return self.best_action(state)

    def step(self, state, action, reward, next_state, terminated):
        self.memory.push(state, action, reward, next_state, terminated)
        self.env_steps += 1

        if len(self.memory) < self.warmup_steps or (self.env_steps % self.train_freq != 0):
            return None

        return self._learn()

    def _learn(self):
        states, actions, rewards, next_states, terminateds = self.memory.sample(self.batch_size)

        # Double DQN: Online picks best next action, Target evaluates it
        next_q_online, _ = forward_mario(next_states, self.online_params)
        best_next_actions = np.argmax(next_q_online, axis=1)

        next_q_target, _ = forward_mario(next_states, self.target_params)
        double_q = next_q_target[np.arange(self.batch_size), best_next_actions]

        target_q = rewards + self.discount_factor * (1.0 - terminateds) * double_q

        _, cache = forward_mario(states, self.online_params)
        loss, grads = backward_mario_huber(states, actions, target_q, self.online_params, cache)
        self.online_params = self.optimizer.step(self.online_params, grads)

        self.grad_steps += 1
        if self.grad_steps % self.target_update_freq == 0:
            self.target_params = copy_parameters(self.online_params)

        return loss

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
