"""faiss_torch (the torch stand-in for TabR's faiss calls) returns exact nearest neighbours."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import faiss_torch  # noqa: E402


def test_flat_l2_matches_brute_force():
    rng = np.random.default_rng(0)
    xb = rng.normal(size=(1000, 8)).astype(np.float32)
    q = rng.normal(size=(300, 8)).astype(np.float32)
    idx = faiss_torch.GpuIndexFlatL2(faiss_torch.StandardGpuResources(), 8, faiss_torch.GpuIndexFlatConfig())
    idx.reset()
    idx.add(torch.from_numpy(xb))
    D, I = idx.search(torch.from_numpy(q), 5)
    full = ((q[:, None, :] - xb[None]) ** 2).sum(-1)
    ref = np.argsort(full, 1)[:, :5]
    assert (I.numpy() == ref).mean() > 0.999
    assert np.allclose(D.numpy(), np.take_along_axis(full, ref, 1), atol=1e-4)
