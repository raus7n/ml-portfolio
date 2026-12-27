"""Every differentiable op, checked against finite differences."""
import numpy as np
import pytest

from gradlite import Tensor, functional as F, gradcheck, no_grad

rng = np.random.default_rng(0)
A, B = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
POS = np.abs(A) + 0.5
IMG = rng.normal(size=(2, 3, 6, 6))

CASES = {
    "add_broadcast": (lambda a, b: a + b, A, B[0]),
    "mul_broadcast": (lambda a, b: a * b, A, B[:, :1]),
    "sub": (lambda a, b: a - b, A, B),
    "div": (lambda a, b: a / b, A, POS),
    "rdiv": (lambda a: 2.0 / a, POS),
    "pow": (lambda a: a ** 2.5, POS),
    "matmul": (lambda a, b: a @ b, A, B.T),
    "matmul_batched": (lambda a, b: a @ b, rng.normal(size=(2, 3, 4)), B.T),
    "exp": (lambda a: a.exp(), A),
    "log": (lambda a: a.log(), POS),
    "tanh": (lambda a: a.tanh(), A),
    "relu": (lambda a: a.relu(), A),
    "sum_axis": (lambda a: a.sum(1), A),
    "mean_keepdims": (lambda a: a.mean(0, keepdims=True), A),
    "var": (lambda a: a.var(0), A),
    "reshape_transpose": (lambda a: a.reshape(2, 6).transpose(1, 0), A),
    "repeated_index": (lambda a: a[np.array([0, 0, 2])], A),
    "log_softmax": (lambda a: F.log_softmax(a), A),
    "cross_entropy": (lambda a: F.cross_entropy(a, np.array([0, 3, 1])), A),
    "max_pool": (lambda a: F.max_pool2d(a), IMG),
    "reused_node": (lambda a: a * a + a.tanh() * a, A),
}


@pytest.mark.parametrize("name", CASES)
def test_op(name):
    fn, *inputs = CASES[name]
    gradcheck(fn, *inputs)


@pytest.mark.parametrize("stride,padding", [(1, 0), (1, 1), (2, 0), (2, 1), (3, 2)])
def test_conv2d(stride, padding):
    gradcheck(lambda x, w, b: F.conv2d(x, w, b, stride, padding),
              IMG, rng.normal(size=(2, 3, 3, 3)), rng.normal(size=2))


def test_gradcheck_catches_a_wrong_gradient():
    broken = lambda a: Tensor.from_op(a.data ** 2, (a,), lambda g: (g * a.data,))
    with pytest.raises(AssertionError):
        gradcheck(broken, A)


def test_deep_graph_does_not_hit_recursion_limit():
    x = Tensor(np.ones(1), requires_grad=True)
    y = x
    for _ in range(5000):
        y = y + 1.0
    y.backward()
    assert x.grad.item() == 1.0


def test_grad_accumulates_and_double_backward_raises():
    x = Tensor(np.ones(3), requires_grad=True)
    (x * 2).sum().backward()
    loss = (x * 3).sum()
    loss.backward()
    np.testing.assert_allclose(x.grad, 5)
    with pytest.raises(RuntimeError, match="twice"):
        loss.backward()


def test_no_grad_records_nothing():
    x = Tensor(np.ones(3), requires_grad=True)
    with no_grad():
        assert not (x * 2).requires_grad


def test_cross_entropy_is_finite_for_huge_logits():
    x = Tensor(np.array([[1e4, -1e4]]), requires_grad=True)
    loss = F.cross_entropy(x, np.array([1]))
    loss.backward()
    assert np.isfinite(loss.item()) and np.isfinite(x.grad).all()
