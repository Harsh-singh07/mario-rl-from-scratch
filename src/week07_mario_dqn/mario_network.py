"""3-Layer Pure-NumPy Q-Network (832 -> 256 -> 128 -> 7) in float32."""

from pathlib import Path
import numpy as np


def initialize_mario_params(state_dim=832, h1=256, h2=128, num_actions=7, seed=42):
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((state_dim, h1)) * np.sqrt(2.0 / state_dim)).astype(np.float32),
        "b1": np.zeros((1, h1), dtype=np.float32),
        "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
        "b2": np.zeros((1, h2), dtype=np.float32),
        "W3": (rng.standard_normal((h2, num_actions)) * np.sqrt(2.0 / h2)).astype(np.float32),
        "b3": np.zeros((1, num_actions), dtype=np.float32),
    }


def copy_parameters(params):
    return {k: v.copy() for k, v in params.items()}


def forward_mario(x, params):
    z1 = x @ params["W1"] + params["b1"]
    a1 = np.maximum(np.float32(0.0), z1)

    z2 = a1 @ params["W2"] + params["b2"]
    a2 = np.maximum(np.float32(0.0), z2)

    q_values = a2 @ params["W3"] + params["b3"]
    cache = {"z1": z1, "a1": a1, "z2": z2, "a2": a2, "q_values": q_values}
    return q_values, cache


def backward_mario_huber(x, actions, target_q, params, cache, delta=1.0):
    batch_size = x.shape[0]
    batch_idx = np.arange(batch_size)

    q_values = cache["q_values"]
    a2, z2 = cache["a2"], cache["z2"]
    a1, z1 = cache["a1"], cache["z1"]

    # Huber (Smooth L1) loss and gradient on chosen actions only
    error = q_values[batch_idx, actions] - target_q
    abs_err = np.abs(error)
    quad = np.minimum(abs_err, delta)
    loss = float(np.mean(0.5 * (quad ** 2) + delta * (abs_err - quad)))

    dz3 = np.zeros_like(q_values)
    dz3[batch_idx, actions] = np.clip(error, -delta, delta) / batch_size

    # Layer 3 gradients (note: already divided by batch_size above for speed!)
    dw3 = a2.T @ dz3
    db3 = np.sum(dz3, axis=0, keepdims=True)

    # Layer 2 gradients
    da2 = dz3 @ params["W3"].T
    dz2 = da2 * (z2 > 0.0)
    dw2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)

    # Layer 1 gradients
    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (z1 > 0.0)
    dw1 = x.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)

    grads = {
        "dW1": np.clip(dw1, -1.0, 1.0),
        "db1": np.clip(db1, -1.0, 1.0),
        "dW2": np.clip(dw2, -1.0, 1.0),
        "db2": np.clip(db2, -1.0, 1.0),
        "dW3": np.clip(dw3, -1.0, 1.0),
        "db3": np.clip(db3, -1.0, 1.0),
    }
    return loss, grads


def save_checkpoint(filepath, params, best_x, episode, epsilon):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **params,
        meta=np.array([best_x, episode, epsilon], dtype=np.float32),
    )


def load_checkpoint(filepath):
    data = np.load(filepath)
    params = {k: data[k].astype(np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    best_x, episode, epsilon = data["meta"]
    return params, int(best_x), int(episode), float(epsilon)
