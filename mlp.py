"""
mlp.py
======
A minimal feedforward neural network with manual forward/backward passes
and an Adam optimizer, implemented from scratch in NumPy.

WHY hand-rolled instead of PyTorch: the network here is tiny (an 8-dim
input, two small hidden layers, 3 outputs), so there's no performance
reason to need a deep learning framework. Writing it by hand means every
line of the DQN's learning process is visible and explainable, which
matters more for a project you need to defend than a framework import
would. It also means nobody grading this needs to install PyTorch to run
it, only NumPy, which is already a dependency.
"""

import numpy as np


class SimpleMLP:
    """A fully-connected network: Linear -> ReLU -> ... -> Linear (no
    activation on the final layer, since DQN outputs raw Q-values, not
    probabilities)."""

    def __init__(self, sizes, rng: np.random.Generator):
        self.sizes = sizes
        self.weights = []
        self.biases = []
        for i in range(len(sizes) - 1):
            # Xavier/Glorot-style initialization, keeps early activations
            # from exploding or vanishing regardless of layer width.
            limit = np.sqrt(6.0 / (sizes[i] + sizes[i + 1]))
            W = rng.uniform(-limit, limit, size=(sizes[i], sizes[i + 1])).astype(np.float32)
            b = np.zeros(sizes[i + 1], dtype=np.float32)
            self.weights.append(W)
            self.biases.append(b)

        # Adam optimizer state, one moment pair per weight/bias tensor.
        self.m_w = [np.zeros_like(W) for W in self.weights]
        self.v_w = [np.zeros_like(W) for W in self.weights]
        self.m_b = [np.zeros_like(b) for b in self.biases]
        self.v_b = [np.zeros_like(b) for b in self.biases]
        self.t = 0

    def forward(self, x, cache=False):
        """x: (batch, in_dim). Returns (batch, out_dim) Q-values."""
        activations = [x]
        zs = []
        a = x
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            zs.append(z)
            a = np.maximum(z, 0.0) if i < len(self.weights) - 1 else z  # ReLU except final layer
            activations.append(a)
        return (a, activations, zs) if cache else a

    def backward(self, activations, zs, grad_output, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        """
        grad_output: dLoss/d(network output), shape (batch, out_dim).
        Standard backprop through the ReLU MLP, followed by one Adam step
        per parameter tensor.
        """
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)
        delta = grad_output
        for i in reversed(range(len(self.weights))):
            a_prev = activations[i]
            grads_w[i] = a_prev.T @ delta / delta.shape[0]
            grads_b[i] = np.mean(delta, axis=0)
            if i > 0:
                delta = delta @ self.weights[i].T
                delta = delta * (zs[i - 1] > 0)  # ReLU derivative

        self.t += 1
        for i in range(len(self.weights)):
            self.m_w[i] = beta1 * self.m_w[i] + (1 - beta1) * grads_w[i]
            self.v_w[i] = beta2 * self.v_w[i] + (1 - beta2) * (grads_w[i] ** 2)
            m_hat = self.m_w[i] / (1 - beta1 ** self.t)
            v_hat = self.v_w[i] / (1 - beta2 ** self.t)
            self.weights[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)

            self.m_b[i] = beta1 * self.m_b[i] + (1 - beta1) * grads_b[i]
            self.v_b[i] = beta2 * self.v_b[i] + (1 - beta2) * (grads_b[i] ** 2)
            m_hat_b = self.m_b[i] / (1 - beta1 ** self.t)
            v_hat_b = self.v_b[i] / (1 - beta2 ** self.t)
            self.biases[i] -= lr * m_hat_b / (np.sqrt(v_hat_b) + eps)

    def copy(self):
        """Deep copy, used to create the DQN's target network."""
        new = SimpleMLP.__new__(SimpleMLP)
        new.sizes = self.sizes
        new.weights = [w.copy() for w in self.weights]
        new.biases = [b.copy() for b in self.biases]
        new.m_w = [m.copy() for m in self.m_w]
        new.v_w = [v.copy() for v in self.v_w]
        new.m_b = [m.copy() for m in self.m_b]
        new.v_b = [v.copy() for v in self.v_b]
        new.t = self.t
        return new

    def load_from(self, other):
        """Copy weights from another network (used to sync the target net)."""
        self.weights = [w.copy() for w in other.weights]
        self.biases = [b.copy() for b in other.biases]