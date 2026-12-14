"""NODE building blocks (src/node.py): entmax-1.5 is a sparse probability map with finite
gradients, entmoid-1.5 is a 0..1 step that saturates, and the net trains on a toy split."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import node  # noqa: E402


def test_entmax15_is_sparse_simplex_with_finite_grad():
    x = torch.tensor([[3.0, 1.0, -2.0, -5.0], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    y = node.entmax15(x, dim=1)
    assert torch.allclose(y.sum(1), torch.ones(2), atol=1e-6)
    assert (y >= 0).all() and y[0, 3] == 0                  # sparse: far-below entries are exactly 0
    assert torch.allclose(y[1], torch.full((4,), 0.25))
    (y * torch.arange(4.0)).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_entmax15_grad_matches_finite_difference():
    torch.manual_seed(0)
    x = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: node.entmax15(t, 1), (x,), eps=1e-6, atol=1e-4)


def test_entmoid15_saturates_and_is_symmetric():
    x = torch.tensor([-10.0, -1.0, 0.0, 1.0, 10.0], requires_grad=True)
    y = node.entmoid15(x)
    assert y[0] == 0 and y[-1] == 1 and abs(y[2] - 0.5) < 1e-6
    assert torch.allclose(y[1] + y[3], torch.tensor(1.0))
    y.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[0] == 0


def test_node_learns_a_threshold_rule():
    torch.manual_seed(0)
    np.random.seed(0)
    X = torch.randn(4000, 6)
    y = ((X[:, 2] > 0.3) ^ (X[:, 4] < -0.2)).float()
    p = {"n_layers": 1, "n_trees": 32, "depth": 3, "tree_dim": 2, "input_dropout": 0.0}
    net = node.build_net(6, p)
    with torch.no_grad():
        net(X[:1024], init=True)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X), y)
        loss.backward()
        opt.step()
    acc = ((net(X) > 0).float() == y).float().mean().item()
    assert acc > 0.9
