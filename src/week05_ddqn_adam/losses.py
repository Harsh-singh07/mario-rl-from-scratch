"""Huber (Smooth L1) loss and backpropagation for Q-Networks."""

import numpy as np


def huber_loss_and_grad(q_pred_taken, target_q, delta=1.0):
    """
    Computes Huber loss and its exact derivative w.r.t. q_pred_taken.
    Notice the mathematical beauty: the derivative of Huber loss is simply
    the TD error clipped to [-delta, +delta]!
    """
    error = q_pred_taken - target_q
    abs_error = np.abs(error)

    quadratic = np.minimum(abs_error, delta)
    linear = abs_error - quadratic
    loss = float(np.mean(0.5 * (quadratic ** 2) + delta * linear))

    grad = np.clip(error, -delta, delta)
    return loss, grad


def backward_huber(x, actions, target_q_values, parameters, cache, delta=1.0):
    batch_size = x.shape[0]
    a1 = cache["a1"]
    q_values = cache["q_values"]
    z1 = cache["z1"]

    q_taken = q_values[np.arange(batch_size), actions]
    loss, grad_taken = huber_loss_and_grad(q_taken, target_q_values, delta=delta)

    dz2 = np.zeros_like(q_values)
    dz2[np.arange(batch_size), actions] = grad_taken

    dw2 = (a1.T @ dz2) / batch_size
    db2 = np.sum(dz2, axis=0, keepdims=True) / batch_size

    da1 = dz2 @ parameters["W2"].T
    dz1 = da1 * (z1 > 0.0)

    dw1 = (x.T @ dz1) / batch_size
    db1 = np.sum(dz1, axis=0, keepdims=True) / batch_size

    gradients = {
        "dW1": np.clip(dw1, -1.0, 1.0),
        "db1": np.clip(db1, -1.0, 1.0),
        "dW2": np.clip(dw2, -1.0, 1.0),
        "db2": np.clip(db2, -1.0, 1.0),
    }
    return loss, gradients
