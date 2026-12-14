"""NODE: Neural Oblivious Decision Ensembles (Popov, Morozov & Babenko, ICLR 2020), in
plain torch so it runs on the oci-free CPU (pytabkit has no NODE).

A NODE layer is a bank of differentiable oblivious trees. Each tree has `depth` levels;
every level picks ONE feature (a sparse entmax-1.5 mix over the inputs, so it is learned
but ends up near one-hot) and ONE threshold, and every row in the level is split on that
same feature and threshold (that is what "oblivious" means: CatBoost's tree shape). The
hard split is replaced by entmoid-1.5, a sigmoid that reaches exactly 0 and 1, so a row
lands softly in the 2**depth leaves and the tree's output is the leaf responses weighted
by that soft path. Layers are stacked DenseNet-style (each sees the inputs plus every
earlier layer's tree outputs) and the prediction is the mean over all trees.

Why here (Phase 3 b): Gate 2 only rewards models that make *different* errors from the
pool {TE1, TF1, RM5}. NODE is a tree ensemble trained end-to-end by gradient descent: it
splits on thresholds like the GBDT legs but learns them jointly, like the NN legs. That
is a new error pattern, at a cost a 2-core VM can pay (a few hundred trees, depth 6).

Data-aware init follows the paper: thresholds are random percentiles of each tree-level's
projected feature on a first batch, temperatures the matching spread, so no split starts
outside the data.
"""
import time

import numpy as np


def _torch():
    import torch
    return torch


class _Entmax15:
    """Exact entmax-1.5 along `dim` (Peters, Niculae & Martins 2019), sort-based. The
    custom backward avoids the NaN that autograd produces through sqrt(0) outside the
    support."""
    _fn = None

    @classmethod
    def fn(cls):
        if cls._fn is None:
            torch = _torch()

            class F(torch.autograd.Function):
                @staticmethod
                def forward(ctx, X, dim):
                    ctx.dim = dim
                    X = X / 2
                    X = X - X.max(dim=dim, keepdim=True).values
                    Xs, _ = torch.sort(X, dim=dim, descending=True)
                    d = X.shape[dim]
                    shape = [1] * X.dim()
                    shape[dim] = d
                    rho = torch.arange(1, d + 1, device=X.device, dtype=X.dtype).view(shape)
                    mean = Xs.cumsum(dim) / rho
                    mean_sq = (Xs ** 2).cumsum(dim) / rho
                    ss = rho * (mean_sq - mean ** 2)
                    delta = torch.clamp((1 - ss) / rho, min=0)
                    tau = mean - torch.sqrt(delta)
                    support = (tau <= Xs).sum(dim=dim, keepdim=True)
                    tau_star = tau.gather(dim, support - 1)
                    Y = torch.clamp(X - tau_star, min=0) ** 2
                    ctx.save_for_backward(Y)
                    return Y

                @staticmethod
                def backward(ctx, dY):
                    Y, = ctx.saved_tensors
                    g = Y.sqrt()
                    dX = dY * g
                    q = dX.sum(ctx.dim, keepdim=True) / g.sum(ctx.dim, keepdim=True)
                    return dX - q * g, None
            cls._fn = F
        return cls._fn


def entmax15(X, dim=-1):
    return _Entmax15.fn().apply(X, dim)


class _Entmoid15:
    _fn = None

    @classmethod
    def fn(cls):
        if cls._fn is None:
            torch = _torch()

            class F(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x):
                    pos = x >= 0
                    a = x.abs()
                    tau = (a + torch.sqrt(torch.clamp(8 - a ** 2, min=0))) / 2
                    tau = torch.where(tau <= a, torch.full_like(tau, 2.0), tau)
                    y_neg = 0.25 * torch.clamp(tau - a, min=0) ** 2
                    y = torch.where(pos, 1 - y_neg, y_neg)
                    ctx.save_for_backward(y)
                    return y

                @staticmethod
                def backward(ctx, dy):
                    y, = ctx.saved_tensors
                    g0, g1 = y.sqrt(), (1 - y).sqrt()
                    dx = dy * g0
                    q = dx / (g0 + g1)
                    return dx - q * g0
            cls._fn = F
        return cls._fn


def entmoid15(x):
    return _Entmoid15.fn().apply(x)


def build_net(n_in, p):
    torch = _torch()
    from torch import nn

    class ODST(nn.Module):
        def __init__(self, n_in, n_trees, depth, tree_dim):
            super().__init__()
            self.depth, self.n_trees, self.tree_dim = depth, n_trees, tree_dim
            self.response = nn.Parameter(torch.randn(n_trees, tree_dim, 2 ** depth))
            self.feature_logits = nn.Parameter(torch.rand(n_in, n_trees, depth))
            self.thresholds = nn.Parameter(torch.zeros(n_trees, depth))
            self.log_temps = nn.Parameter(torch.zeros(n_trees, depth))
            self.ready = False

        def projected(self, x):
            sel = entmax15(self.feature_logits, dim=0)                     # (in, trees, depth)
            return torch.einsum("bi,ind->bnd", x, sel)

        @torch.no_grad()
        def init_from(self, x):
            fv = self.projected(x)                                         # (B, trees, depth)
            flat = fv.flatten(1).T.cpu().numpy()                           # (trees*depth, B)
            q = 100 * np.random.rand(flat.shape[0])
            thr = np.array([np.percentile(r, qq) for r, qq in zip(flat, q)], np.float32)
            temp = np.percentile(np.abs(flat - thr[:, None]), 100, axis=1)
            self.thresholds.data[...] = torch.from_numpy(thr).view_as(self.thresholds)
            self.log_temps.data[...] = torch.log(torch.from_numpy(temp + 1e-6)
                                                 .float()).view_as(self.log_temps)
            self.ready = True

        def forward(self, x):
            fv = self.projected(x)
            t = (fv - self.thresholds) * torch.exp(-self.log_temps)       # (B, trees, depth)
            bins = entmoid15(torch.stack([-t, t], -1))                    # (B, trees, depth, 2)
            # Leaf weights = product of the soft left/right choices along each path, built
            # level by level (2 + 4 + ... + 2**depth products, not depth * 2**depth).
            w = bins[:, :, 0, :]
            for d in range(1, self.depth):
                w = (w.unsqueeze(-1) * bins[:, :, d, None, :]).flatten(-2)   # (B, trees, 2**(d+1))
            return torch.einsum("bnc,nkc->bnk", w, self.response)        # (B, trees, tree_dim)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList()
            width = n_in
            for _ in range(p["n_layers"]):
                self.layers.append(ODST(width, p["n_trees"], p["depth"], p["tree_dim"]))
                width += p["n_trees"] * p["tree_dim"]
            self.drop = p["input_dropout"]

        def forward(self, x, init=False):
            feats, outs = x, []
            for layer in self.layers:
                h = feats
                if self.training and self.drop > 0:
                    h = nn.functional.dropout(h, self.drop)
                if init and not layer.ready:
                    layer.init_from(h)
                o = layer(h)                                              # (B, trees, tree_dim)
                outs.append(o)
                feats = torch.cat([feats, o.flatten(1)], 1)
            # NODE's head: the mean over every tree of the first response component.
            return torch.cat(outs, 1)[..., 0].mean(1)

    return Net()


def fit_predict_node(cfg, Xtr, ytr, Xva, yva, Xte, feats_cat):
    """Learner `node`. Inputs: every non-categorical column (numerics, TE rates, int flags),
    median-filled then rank-gauss (QuantileTransformer fit on the training fold only), plus
    one-hots of categoricals with at most `max_onehot` levels; wider categoricals are left
    out (on RM5's view their information is in the fold-safe TE columns). Adam, constant
    lr; the epoch is picked by validation AUC with `patience`, the same use of the
    validation fold as GBDT early stopping."""
    torch = _torch()
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import QuantileTransformer
    p = cfg["node_params"]
    seed = cfg["model_seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    if p["threads"]:
        torch.set_num_threads(p["threads"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cats = [c for c in feats_cat if c in Xtr.columns]
    nums = [c for c in Xtr.columns if c not in cats]
    oh = [c for c in cats if len(Xtr[c].cat.categories) <= p["max_onehot"]]
    left = [c for c in cats if c not in oh]
    if left:
        print(f"node: {len(left)} categoricals over {p['max_onehot']} levels left out: {left}", flush=True)
    med = Xtr[nums].median()
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                             subsample=200_000, random_state=seed)
    qt.fit(Xtr[nums].fillna(med).to_numpy(np.float64))

    def tensor(X):
        parts = [qt.transform(X[nums].fillna(med).to_numpy(np.float64)).astype(np.float32)]
        for c in oh:
            codes = X[c].cat.codes.to_numpy()
            parts.append(np.eye(len(Xtr[c].cat.categories), dtype=np.float32)[codes] * (codes >= 0)[:, None])
        return torch.from_numpy(np.concatenate(parts, 1))

    xtr, xva, xte = tensor(Xtr), tensor(Xva), tensor(Xte)
    yt = torch.from_numpy(np.asarray(ytr, np.float32))
    net = build_net(xtr.shape[1], p).to(dev)
    print(f"node: {xtr.shape[1]} inputs, {p['n_layers']}x{p['n_trees']} trees, depth {p['depth']}, "
          f"{sum(t.numel() for t in net.parameters()):,} params", flush=True)
    gen = torch.Generator().manual_seed(seed)
    net.train()
    with torch.no_grad():
        init_idx = torch.randperm(len(yt), generator=gen)[:p["init_rows"]]
        net(xtr[init_idx].to(dev), init=True)
    opt = torch.optim.Adam(net.parameters(), lr=p["lr"])
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def predict(x):
        net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(x), 8192):
                out.append(torch.sigmoid(net(x[s:s + 8192].to(dev))).cpu())
        net.train()
        return torch.cat(out).numpy().astype(np.float64)

    best, best_ep, best_va, best_te, bad = -1.0, 0, None, None, 0
    for ep in range(p["epochs"]):
        t0 = time.time()
        perm = torch.randperm(len(yt), generator=gen)
        for s in range(0, len(perm), p["batch_size"]):
            idx = perm[s:s + p["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(net(xtr[idx].to(dev)), yt[idx].to(dev))
            loss.backward()
            opt.step()
        pv = predict(xva)
        auc = roc_auc_score(yva, pv)
        print(f"    node epoch {ep + 1}: val auc {auc:.6f} ({time.time() - t0:.0f}s)", flush=True)
        if auc > best:
            best, best_ep, best_va, best_te, bad = auc, ep + 1, pv, predict(xte), 0
        else:
            bad += 1
            if bad >= p["patience"]:
                break
    return best_va, best_te, best_ep
