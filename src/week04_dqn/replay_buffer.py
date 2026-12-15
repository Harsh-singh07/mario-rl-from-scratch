"""Experience Replay Buffer using Python's built-in deque."""

from collections import deque
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity=10_000, seed=42):
        self.buffer = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def push(self, state_vec, action, reward, next_state_vec, terminated):
        self.buffer.append((state_vec, action, reward, next_state_vec, terminated))

    def sample(self, batch_size=32):
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, terminateds = zip(*batch)

        return (
            np.array(states, dtype=float),
            np.array(actions, dtype=int),
            np.array(rewards, dtype=float),
            np.array(next_states, dtype=float),
            np.array(terminateds, dtype=float),
        )

    def __len__(self):
        return len(self.buffer)
