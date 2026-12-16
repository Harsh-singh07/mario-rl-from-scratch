"""Pure-NumPy Adam Optimizer from scratch."""

import numpy as np


class AdamOptimizer:
    def __init__(self, parameters, lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

        # 1st moment (momentum) and 2nd moment (adaptive variance)
        self.m = {key: np.zeros_like(val) for key, val in parameters.items()}
        self.v = {key: np.zeros_like(val) for key, val in parameters.items()}

    def step(self, parameters, gradients):
        self.t += 1
        for key in parameters:
            grad = gradients[f"d{key}"]

            # Update biased 1st and 2nd moment estimates
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (grad ** 2)

            # Bias correction (crucial during early steps when m and v start at 0)
            m_hat = self.m[key] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1.0 - self.beta2 ** self.t)

            parameters[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        return parameters
