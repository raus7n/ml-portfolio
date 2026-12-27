"""Reverse-mode automatic differentiation over NumPy arrays.

Each operation records its parents and a closure mapping the output gradient to
one gradient per parent. ``backward`` walks that graph in reverse topological
order, so a node is processed only after every consumer has contributed.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

_grad_enabled = True


@contextmanager
def no_grad():
    """Disable graph recording, for evaluation and optimizer updates."""
    global _grad_enabled
    previous, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = previous


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` over the axes NumPy broadcasting added or stretched."""
    if grad.shape == shape:
        return grad
    grad = grad.sum(axis=tuple(range(grad.ndim - len(shape))))
    stretched = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    return grad.sum(axis=stretched, keepdims=True) if stretched else grad


class Tensor:
    __array_priority__ = 100  # make ndarray <op> Tensor dispatch to Tensor

    def __init__(self, data, requires_grad: bool = False):
        data = np.asarray(data)
        self.data = data if data.dtype.kind == "f" else data.astype(np.float32)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._parents: tuple[Tensor, ...] = ()
        self._backward = None

    @classmethod
    def from_op(cls, data, parents, backward) -> "Tensor":
        """Create an op result; ``backward(g)`` returns one gradient per parent."""
        out = cls(data)
        if _grad_enabled and any(p.requires_grad for p in parents):
            out.requires_grad = True
            out._parents = tuple(parents)
            out._backward = backward
        return out

    shape = property(lambda self: self.data.shape)
    ndim = property(lambda self: self.data.ndim)
    size = property(lambda self: self.data.size)
    dtype = property(lambda self: self.data.dtype)

    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    def item(self) -> float:
        return self.data.item()

    def detach(self) -> "Tensor":
        return Tensor(self.data)

    def _topological_order(self) -> list["Tensor"]:
        # Iterative, because deep graphs overflow Python's recursion limit.
        order, visited, stack = [], set(), [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif id(node) not in visited:
                visited.add(id(node))
                stack.append((node, True))
                stack.extend((p, False) for p in node._parents if p.requires_grad)
        return order

    def backward(self, grad=None) -> None:
        """Accumulate gradients into every leaf, then release the graph."""
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            if self.size != 1:
                raise RuntimeError("backward() without a gradient needs a scalar output")
            grad = np.ones_like(self.data)
        grads = {id(self): np.asarray(grad, dtype=self.dtype)}
        for node in reversed(self._topological_order()):
            g = grads.pop(id(node))
            if node._backward is None:
                if node._parents == ():
                    node.grad = g.copy() if node.grad is None else node.grad + g
                continue
            for parent, pg in zip(node._parents, node._backward(g)):
                if parent.requires_grad:
                    key = id(parent)
                    grads[key] = grads[key] + pg if key in grads else pg
            node._backward = _released

    # Arithmetic

    def _wrap(self, other) -> "Tensor":
        return other if isinstance(other, Tensor) else Tensor(np.asarray(other, self.dtype))

    def __add__(self, other):
        a, b = self, self._wrap(other)
        return Tensor.from_op(a.data + b.data, (a, b),
                              lambda g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)))

    def __mul__(self, other):
        a, b = self, self._wrap(other)
        x, y = a.data, b.data
        return Tensor.from_op(x * y, (a, b),
                              lambda g: (unbroadcast(g * y, x.shape), unbroadcast(g * x, y.shape)))

    def __truediv__(self, other):
        a, b = self, self._wrap(other)
        x, y = a.data, b.data
        return Tensor.from_op(x / y, (a, b), lambda g: (
            unbroadcast(g / y, x.shape), unbroadcast(-g * x / (y * y), y.shape)))

    def __pow__(self, exponent: float):
        x = self.data
        return Tensor.from_op(x ** exponent, (self,),
                              lambda g: (g * exponent * x ** (exponent - 1),))

    def __matmul__(self, other):
        a, b = self, self._wrap(other)
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError("matmul needs tensors with at least 2 dimensions")
        x, y = a.data, b.data
        return Tensor.from_op(x @ y, (a, b), lambda g: (
            unbroadcast(g @ y.swapaxes(-1, -2), x.shape),
            unbroadcast(x.swapaxes(-1, -2) @ g, y.shape)))

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __rsub__(self, other):
        return self._wrap(other) - self

    def __rtruediv__(self, other):
        return self._wrap(other) / self

    __radd__ = __add__
    __rmul__ = __mul__

    # Elementwise functions

    def exp(self):
        y = np.exp(self.data)
        return Tensor.from_op(y, (self,), lambda g: (g * y,))

    def log(self):
        x = self.data
        return Tensor.from_op(np.log(x), (self,), lambda g: (g / x,))

    def tanh(self):
        y = np.tanh(self.data)
        return Tensor.from_op(y, (self,), lambda g: (g * (1 - y * y),))

    def relu(self):
        mask = self.data > 0
        return Tensor.from_op(self.data * mask, (self,), lambda g: (g * mask,))

    # Reductions

    def sum(self, axis=None, keepdims=False):
        x = self.data

        def backward(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, x.shape),)

        return Tensor.from_op(x.sum(axis=axis, keepdims=keepdims), (self,), backward)

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis, keepdims)
        return total * (total.size / self.size)

    def var(self, axis=None, keepdims=False):
        centred = self - self.mean(axis, keepdims=True)
        return (centred * centred).mean(axis, keepdims)

    # Shape

    def reshape(self, *shape):
        old = self.shape
        return Tensor.from_op(self.data.reshape(*shape), (self,), lambda g: (g.reshape(old),))

    def transpose(self, *axes):
        axes = axes or tuple(reversed(range(self.ndim)))
        inverse = np.argsort(axes)
        return Tensor.from_op(self.data.transpose(axes), (self,),
                              lambda g: (g.transpose(inverse),))

    def __getitem__(self, index):
        x = self.data

        def backward(g):
            full = np.zeros_like(x)
            np.add.at(full, index, g)  # add.at accumulates repeated indices
            return (full,)

        return Tensor.from_op(x[index], (self,), backward)


def _released(_):
    raise RuntimeError("graph already released: backward() was called twice")
