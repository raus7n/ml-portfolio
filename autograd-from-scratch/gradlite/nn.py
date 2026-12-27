from __future__ import annotations

import numpy as np

from . import functional as F
from .tensor import Tensor


class Module:
    training = True

    def __call__(self, x):
        return self.forward(x)

    def children(self):
        for value in vars(self).values():
            for item in value if isinstance(value, (list, tuple)) else (value,):
                if isinstance(item, Module):
                    yield item

    def parameters(self) -> list[Tensor]:
        own = [v for v in vars(self).values() if isinstance(v, Tensor) and v.requires_grad]
        return own + [p for child in self.children() for p in child.parameters()]

    def train(self, mode: bool = True):
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self):
        return self.train(False)


def _he_normal(rng, shape, fan_in):
    return Tensor((rng.normal(size=shape) * np.sqrt(2 / fan_in)).astype(np.float32), True)


def _zeros(n):
    return Tensor(np.zeros(n, np.float32), True)


class Linear(Module):
    def __init__(self, n_in, n_out, rng):
        self.weight, self.bias = _he_normal(rng, (n_in, n_out), n_in), _zeros(n_out)

    def forward(self, x):
        return x @ self.weight + self.bias


class Conv2d(Module):
    def __init__(self, c_in, c_out, kernel, rng, stride=1, padding=0):
        self.weight = _he_normal(rng, (c_out, c_in, kernel, kernel), c_in * kernel * kernel)
        self.bias, self.stride, self.padding = _zeros(c_out), stride, padding

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding)


class BatchNorm(Module):
    """Batch normalisation for (N, C) or (N, C, H, W) input."""

    def __init__(self, channels, momentum=0.1, eps=1e-5):
        self.gamma, self.beta = Tensor(np.ones(channels, np.float32), True), _zeros(channels)
        self.running_mean = np.zeros(channels, np.float32)
        self.running_var = np.ones(channels, np.float32)
        self.momentum, self.eps = momentum, eps

    def forward(self, x):
        shape = (1, -1) + (1,) * (x.ndim - 2)
        if self.training:
            axes = (0,) + tuple(range(2, x.ndim))
            mean, var = x.mean(axes, keepdims=True), x.var(axes, keepdims=True)
            n = x.size // x.shape[1]
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mean.data.ravel()
            # Running variance is unbiased, as in PyTorch.
            self.running_var = (1 - m) * self.running_var + m * var.data.ravel() * n / (n - 1)
        else:
            mean = Tensor(self.running_mean.reshape(shape))
            var = Tensor(self.running_var.reshape(shape))
        normed = (x - mean) / (var + self.eps) ** 0.5
        return normed * self.gamma.reshape(shape) + self.beta.reshape(shape)


class Dropout(Module):
    def __init__(self, p, rng):
        self.p, self.rng = p, rng

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = self.rng.random(x.shape) >= self.p
        return x * (keep / (1 - self.p)).astype(x.dtype)


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class MaxPool2d(Module):
    def __init__(self, size=2):
        self.size = size

    def forward(self, x):
        return F.max_pool2d(x, self.size)


class Flatten(Module):
    def forward(self, x):
        return x.reshape(x.shape[0], -1)


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
