"""Identical weights and data must give the same training run as PyTorch."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gradlite import Tensor, functional as F, nn, optim


def build_pair():
    rng = np.random.default_rng(1)
    ours = nn.Sequential(nn.Conv2d(1, 4, 3, rng, padding=1), nn.BatchNorm(4), nn.ReLU(),
                         nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64, 5, rng))
    theirs = torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.BatchNorm2d(4), torch.nn.ReLU(),
        torch.nn.MaxPool2d(2), torch.nn.Flatten(), torch.nn.Linear(64, 5)).double()
    for p in ours.parameters():
        p.data = p.data.astype(np.float64)
    with torch.no_grad():
        for p, q in zip(ours.parameters(), theirs.parameters()):
            # Linear stores (in, out) here and (out, in) in PyTorch.
            q.copy_(torch.tensor(p.data.T if p.ndim == 2 else p.data))
    return ours, theirs


OPTIMIZERS = {
    "sgd": (lambda p: optim.SGD(p, 0.05, 0.9, 1e-3),
            lambda p: torch.optim.SGD(p, 0.05, 0.9, weight_decay=1e-3)),
    "adamw": (lambda p: optim.AdamW(p, 0.01, weight_decay=0.1),
              lambda p: torch.optim.AdamW(p, 0.01, weight_decay=0.1)),
}


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_training_matches_torch(name):
    ours, theirs = build_pair()
    make_ours, make_theirs = OPTIMIZERS[name]
    opt, topt = make_ours(ours.parameters()), make_theirs(theirs.parameters())
    rng = np.random.default_rng(2)
    for _ in range(20):
        x, y = rng.normal(size=(16, 1, 8, 8)), rng.integers(0, 5, 16)
        loss = F.cross_entropy(ours(Tensor(x)), y)
        tloss = torch.nn.functional.cross_entropy(theirs(torch.tensor(x)), torch.tensor(y))
        assert loss.item() == pytest.approx(tloss.item(), rel=1e-8)
        for o, l in ((opt, loss), (topt, tloss)):
            o.zero_grad(); l.backward(); o.step()
    ours.eval(); theirs.eval()
    np.testing.assert_allclose(ours(Tensor(x)).data, theirs(torch.tensor(x)).detach().numpy(),
                               rtol=1e-6, atol=1e-8)


def test_clip_grad_norm_matches_torch():
    g = np.random.default_rng(3).normal(size=(4, 4))
    p, q = Tensor(np.zeros((4, 4)), True), torch.zeros(4, 4, dtype=torch.double)
    p.grad, q.grad = g.copy(), torch.tensor(g)
    assert optim.clip_grad_norm([p], 1.0) == pytest.approx(
        torch.nn.utils.clip_grad_norm_([q], 1.0).item())
    np.testing.assert_allclose(p.grad, q.grad.numpy(), rtol=1e-5)
