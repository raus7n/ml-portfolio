"""Operations with hand-derived gradients, for numerical stability or speed."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .tensor import Tensor


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    out = shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
    return Tensor.from_op(out, (x,), lambda g: (
        g - np.exp(out) * g.sum(axis=axis, keepdims=True),))


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean negative log-likelihood of integer ``targets`` under ``logits``."""
    n = len(targets)
    return -log_softmax(logits)[np.arange(n), targets].sum() * (1.0 / n)


def conv2d(x: Tensor, weight: Tensor, bias: Tensor | None = None,
           stride: int = 1, padding: int = 0) -> Tensor:
    """Cross-correlate NCHW ``x`` with an (out, in, kh, kw) ``weight``."""
    w = weight.data
    kh, kw = w.shape[2:]
    padded = np.pad(x.data, ((0, 0), (0, 0), (padding,) * 2, (padding,) * 2))
    windows = sliding_window_view(padded, (kh, kw), axis=(2, 3))[:, :, ::stride, ::stride]
    out = np.tensordot(windows, w, axes=((1, 4, 5), (1, 2, 3))).transpose(0, 3, 1, 2)
    if bias is not None:
        out = out + bias.data[None, :, None, None]

    def backward(g):
        gw = np.tensordot(g, windows, axes=((0, 2, 3), (0, 2, 3)))
        # Scatter each output gradient back over the input window that produced it.
        spread = np.tensordot(g, w, axes=((1,), (0,)))  # N, oh, ow, C, kh, kw
        gx = np.zeros_like(padded)
        oh, ow = g.shape[2:]
        for i in range(kh):
            for j in range(kw):
                gx[:, :, i:i + oh * stride:stride, j:j + ow * stride:stride] += (
                    spread[..., i, j].transpose(0, 3, 1, 2))
        h, wd = x.shape[2:]
        gx = gx[:, :, padding:padding + h, padding:padding + wd]
        return (gx, gw) if bias is None else (gx, gw, g.sum(axis=(0, 2, 3)))

    return Tensor.from_op(out, (x, weight) if bias is None else (x, weight, bias), backward)


def max_pool2d(x: Tensor, size: int = 2) -> Tensor:
    """Non-overlapping max pooling. Ties send the gradient to the first maximum."""
    n, c, h, w = x.shape
    if h % size or w % size:
        raise ValueError(f"spatial size {(h, w)} is not divisible by {size}")
    blocks = x.data.reshape(n, c, h // size, size, w // size, size)
    flat = blocks.transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // size, w // size, -1)
    winner = flat.argmax(axis=-1)[..., None]

    def backward(g):
        out = np.zeros_like(flat)
        np.put_along_axis(out, winner, g[..., None], axis=-1)
        out = out.reshape(n, c, h // size, w // size, size, size)
        return (out.transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w),)

    return Tensor.from_op(np.take_along_axis(flat, winner, axis=-1)[..., 0], (x,), backward)
