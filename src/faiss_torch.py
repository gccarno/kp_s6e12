"""A pure-torch stand-in for the few faiss calls pytabkit's TabR makes (IndexFlatL2 /
GpuIndexFlatL2: reset, add, search), installed as `faiss` only when real faiss is missing.

Why: TabR finds each row's nearest training rows with faiss. On a GPU it builds a
GpuIndexFlatL2, which needs faiss-gpu-cu12, and that wheel pulls its own CUDA 12.9 runtime
packages into the Kaggle image next to the ones torch was built against. A flat L2 index
is exact brute force: squared distance = |q|^2 - 2 q.c + |c|^2, then top-k. That is one
matmul per query chunk on whatever device the tensors live on, so torch does it as well
as faiss's flat index does, with nothing to install. Results match faiss up to float
rounding in near-ties.
"""
import sys
import types

import torch


class IndexFlatL2:
    def __init__(self, d, *args, chunk=256):
        self.d, self.chunk, self.xb, self.nb = d, chunk, None, None

    def reset(self):
        self.xb, self.nb = None, None

    def add(self, x):
        x = torch.as_tensor(x)
        self.xb = x if self.xb is None else torch.cat([self.xb, x])
        self.nb = (self.xb.float() ** 2).sum(1)

    def search(self, q, k):
        q = torch.as_tensor(q)
        xb = self.xb.to(q.device).float()
        nb = self.nb.to(q.device)
        D, I = [], []
        for s in range(0, len(q), self.chunk):
            qq = q[s:s + self.chunk].float()
            dist = (qq ** 2).sum(1, keepdim=True) - 2 * qq @ xb.T + nb[None]
            d, i = torch.topk(dist, k, dim=1, largest=False)
            D.append(d.clamp_min_(0))
            I.append(i)
        return torch.cat(D), torch.cat(I)


class GpuIndexFlatL2(IndexFlatL2):
    def __init__(self, resources, d, cfg=None):
        super().__init__(d)


class GpuIndexFlatConfig:
    device = 0


class StandardGpuResources:
    pass


def install():
    """Register this module as `faiss` (and faiss.contrib.torch_utils) unless real faiss
    imports. Returns True when the stand-in is in use."""
    try:
        import faiss  # noqa: F401
        return False
    except ImportError:
        pass
    mod = sys.modules[__name__]
    contrib = types.ModuleType("faiss.contrib")
    tu = types.ModuleType("faiss.contrib.torch_utils")
    contrib.torch_utils = tu
    mod.contrib = contrib
    sys.modules["faiss"] = mod
    sys.modules["faiss.contrib"] = contrib
    sys.modules["faiss.contrib.torch_utils"] = tu
    return True
