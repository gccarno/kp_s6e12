"""fogen (src/fogen.py): tokens round-trip exactly, each step sees only earlier fields, and the
per-field log-probabilities are normalised, so the Bayes score is a real likelihood ratio."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import fogen  # noqa: E402
from dataset import DEC_COLS, RAW_CAT, RAW_NUM  # noqa: E402

P = {"d_model": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0, "label_everywhere": False}


def frame(n=50):
    r = np.random.default_rng(0)
    d = {c: r.integers(0, 60, n) / 10 if c in DEC_COLS else r.integers(0, 4, n) for c in RAW_NUM}
    d["monthly_income"] = r.integers(1500, 21000, n)
    d.update({c: r.choice(["a", "b"], n) for c in RAW_CAT})
    return pd.DataFrame(d)


def test_tokens_are_exact():
    X = frame()
    t = fogen.raw_tokens(X)
    inc = t["monthly_income.k"] * 1000 + t["monthly_income.h"] * 100 + t["monthly_income.r"]
    assert (inc == X["monthly_income"]).all()
    for c in DEC_COLS:
        assert np.allclose(t[f"{c}.int"] + t[f"{c}.dec"] / 10, X[c])


def net_and_tokens():
    names, (A,), ranges, V = fogen.encode([frame()])
    orders = fogen.make_orders(["csv", "rev", "driver", "perm"], len(names), np.arange(len(names)), 0)
    assert all(sorted(o) == list(range(len(names))) for o in orders)
    torch.manual_seed(0)
    return fogen.build(P, V, ranges, orders).eval(), torch.as_tensor(A), ranges, orders


def test_causal():
    net, t, ranges, orders = net_and_tokens()
    y = torch.ones(len(t), dtype=torch.long)
    for o in range(4):
        oo = torch.full((len(t),), o)
        a = net(t, y, oo)
        t2 = t.clone()
        for f in orders[o][20:]:                 # change every field from step 20 on
            lo, hi = ranges[f]
            t2[:, f] = lo + (t2[:, f] - lo + 1) % (hi - lo)
        b = net(t2, y, oo)
        assert torch.allclose(a[:, :20], b[:, :20], atol=1e-6)
        assert not torch.allclose(a[:, 20:], b[:, 20:], atol=1e-3)


def test_first_step_is_normalised():
    net, t, ranges, orders = net_and_tokens()
    f = orders[1][0]
    lo, hi = ranges[f]
    t2 = t[:1].repeat(hi - lo, 1)
    t2[:, f] = torch.arange(lo, hi)
    lp = net(t2, torch.zeros(len(t2), dtype=torch.long), torch.ones(len(t2), dtype=torch.long))
    assert abs(lp[:, 0].exp().sum().item() - 1) < 1e-5
