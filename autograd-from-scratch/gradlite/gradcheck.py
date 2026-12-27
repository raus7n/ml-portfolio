from __future__ import annotations

import numpy as np

from .tensor import Tensor


def gradcheck(fn, *arrays, eps: float = 1e-6, tol: float = 1e-5) -> float:
    """Compare analytic gradients of ``fn`` with central differences.

    The output is projected onto a random vector so that one backward pass covers
    every output element. Returns the worst error, or raises AssertionError.
    """
    arrays = [np.array(a, dtype=np.float64) for a in arrays]
    inputs = [Tensor(a, requires_grad=True) for a in arrays]
    out = fn(*inputs)
    projection = np.random.default_rng(0).normal(size=out.shape)
    out.backward(projection)

    worst = 0.0
    for k, (a, t) in enumerate(zip(arrays, inputs)):
        numeric = np.zeros_like(a)
        for i in np.ndindex(a.shape):
            original, values = a[i], []
            for step in (eps, -eps):
                a[i] = original + step
                values.append((fn(*map(Tensor, arrays)).data * projection).sum())
            a[i] = original
            numeric[i] = (values[0] - values[1]) / (2 * eps)
        error = np.max(np.abs(numeric - t.grad) / np.maximum(1.0, np.abs(numeric)))
        assert error < tol, f"input {k}: gradient error {error:.2e} exceeds {tol:.0e}"
        worst = max(worst, float(error))
    return worst
