"""Pure-NumPy Q-Network for Deep Q-Learning."""

import numpy as np


def encode_state(state, rows=5, cols=5):
    """Converts (row, col) into a 25-element one-hot vector."""
    one_hot = np.zeros(rows * cols, dtype=float)
    row, col = state
    one_hot[row * cols + col] = 1.0
    return one_hot


def relu(z):
    return np.maximum(0.0, z)


def initialize_parameters(state_dim=25, hidden_dim=64, num_actions=4, seed=42):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.standard_normal((state_dim, hidden_dim)) * np.sqrt(2.0 / state_dim),
        "b1": np.zeros((1, hidden_dim)),
        "W2": rng.standard_normal((hidden_dim, num_actions)) * np.sqrt(2.0 / hidden_dim),
        "b2": np.zeros((1, num_actions)),
    }


def copy_parameters(parameters):
    """Deep-copies weight matrices for the frozen Target Network."""
    return {key: value.copy() for key, value in parameters.items()}


def forward(x, parameters):
    z1 = x @ parameters["W1"] + parameters["b1"]
    a1 = relu(z1)
    q_values = a1 @ parameters["W2"] + parameters["b2"]  # Linear output!
    cache = {"z1": z1, "a1": a1, "q_values": q_values}
    return q_values, cache


def backward(x, actions, target_q_values, parameters, cache):
    batch_size = x.shape[0]
    a1 = cache["a1"]
    q_values = cache["q_values"]
    z1 = cache["z1"]

    # Masked Bellman error: non-zero ONLY on the action actually taken
    dz2 = np.zeros_like(q_values)
    dz2[np.arange(batch_size), actions] = (
        q_values[np.arange(batch_size), actions] - target_q_values
    )

    dw2 = (a1.T @ dz2) / batch_size
    db2 = np.sum(dz2, axis=0, keepdims=True) / batch_size

    da1 = dz2 @ parameters["W2"].T
    dz1 = da1 * (z1 > 0.0)

    dw1 = (x.T @ dz1) / batch_size
    db1 = np.sum(dz1, axis=0, keepdims=True) / batch_size

    return {
        "dW1": np.clip(dw1, -1.0, 1.0),
        "db1": np.clip(db1, -1.0, 1.0),
        "dW2": np.clip(dw2, -1.0, 1.0),
        "db2": np.clip(db2, -1.0, 1.0),
    }


def update_parameters(parameters, gradients, learning_rate):
    for key in ("W1", "b1", "W2", "b2"):
        parameters[key] -= learning_rate * gradients[f"d{key}"]
    return parameters
