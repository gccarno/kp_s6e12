"""Fixed-order generative field-token transformer (README 2026-12-27 b).

A row becomes ~40 discrete tokens (one per small-integer or categorical column; integer part
and tenth for the 1-decimal columns; thousands / hundreds digit / last two digits for income).
A small causal transformer learns P(tokens | attrition) one token at a time, given the label.
Rows are scored with Bayes' rule:
    logit P(yes | row) = log P(row | yes) - log P(row | no) + logit(prior).

ONE network is trained on a few FIXED field orders (csv, reversed, strongest field first, one
random permutation), told which by an order embedding. The orders give different factorisations
of the same joint, so their errors differ and averaging helps; and each score is exact, with no
Monte Carlo noise from sampling orders (TF1 shuffles).

The idea is public (S6E12: jindata's generative token transformer; fixed orders from Tsiakoulias,
Maslennikova and sametsssx). This is our own implementation, trained on our 5 frozen folds.

The held-out fold is scored once, after the last epoch: nothing is selected on it.
Extras, one file per fold, KOUT/fo_f<k>.npz:
    va_index, va_order / te_order  (rows x orders)  log-likelihood ratio of each order
    va_field / te_field            (rows x tokens)  per-token LLR, mean over orders (float16)
    names                          token names
"""
import math
import os
import time

import numpy as np

from dataset import DEC_COLS, FLAGS, INT_COLS, RAW_CAT, RAW_NUM

_CALLS = {"n": 0}


# ------------------------------------------------------------------ tokens
def raw_tokens(X):
    """name -> int array (or str array for categoricals), exact decimal arithmetic."""
    out = {}
    for c in RAW_NUM + RAW_CAT:
        if c in RAW_CAT:
            out[c] = X[c].astype(str).to_numpy()
            continue
        v = X[c].to_numpy(np.float64)
        if np.isnan(v).any():
            raise ValueError(f"fogen: NaN in {c}")
        if c in DEC_COLS:
            t = np.rint(v * 10).astype(np.int64)
            out[f"{c}.int"], out[f"{c}.dec"] = t // 10, t % 10
        elif c == "monthly_income":
            t = np.rint(v).astype(np.int64)
            out[f"{c}.k"], out[f"{c}.h"], out[f"{c}.r"] = t // 1000, t // 100 % 10, t % 100
        else:
            assert c in INT_COLS or c in FLAGS, c
            out[c] = np.rint(v).astype(np.int64)
    return out


def encode(frames):
    """Token matrices (rows x fields, ids into one shared vocabulary) for each frame. The
    vocabulary is the set of values seen in any frame: unsupervised, no label is read."""
    raw = [raw_tokens(X) for X in frames]
    names = list(raw[0])
    mats = [np.empty((len(X), len(names)), dtype=np.int64) for X in frames]
    ranges, off = [], 0
    for j, n in enumerate(names):
        vocab, inv = np.unique(np.concatenate([r[n] for r in raw]), return_inverse=True)
        at = 0
        for m in mats:
            m[:, j] = inv[at:at + len(m)] + off
            at += len(m)
        ranges.append((off, off + len(vocab)))
        off += len(vocab)
    return names, mats, ranges, off


def field_strength(tok, y, V):
    """Mutual information of each token field with the label (training fold only)."""
    p1, out = y.mean(), []
    for j in range(tok.shape[1]):
        n = np.bincount(tok[:, j], minlength=V).astype(float)
        k = np.bincount(tok[:, j], weights=y, minlength=V)
        ok = n > 0
        r = np.clip(k[ok] / n[ok], 1e-9, 1 - 1e-9)
        out.append(((n[ok] / len(y)) * (r * np.log(r / p1) + (1 - r) * np.log((1 - r) / (1 - p1)))).sum())
    return np.array(out)


def make_orders(kinds, L, strength, seed):
    o = {"csv": np.arange(L), "rev": np.arange(L)[::-1].copy(),
         "driver": np.argsort(-strength, kind="stable"),
         "perm": np.random.default_rng(seed + 12).permutation(L)}
    return np.stack([o[k] for k in kinds])


# ------------------------------------------------------------------ model
def build(p, V, ranges, orders):
    import torch
    from torch import nn
    import torch.nn.functional as F
    O, L = orders.shape
    d, H = p["d_model"], p["n_heads"]

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            self.drop = nn.Dropout(p["dropout"])

        def forward(self, x):
            B, T, _ = x.shape
            q, k, v = self.qkv(self.n1(x)).view(B, T, 3, H, d // H).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, d)))
            return x + self.drop(self.ff(self.n2(x)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok, self.lab = nn.Embedding(V, d), nn.Embedding(2, d)
            self.query = nn.Embedding(L, d)      # which field this position must predict
            self.order = nn.Embedding(O, d)
            self.blocks = nn.ModuleList(Block() for _ in range(p["n_layers"]))
            self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V)
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(m.weight, std=0.02)
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.bias)
            self.register_buffer("orders", torch.as_tensor(orders))
            bad = torch.ones(L, V, dtype=torch.bool)
            for j, (a, b) in enumerate(ranges):
                bad[j, a:b] = False
            self.register_buffer("bad", bad)     # values that do not belong to the field

        def forward(self, t, y, o):
            """Log-prob of each token (rows x L, in order o's sequence); t is in csv field order."""
            f = self.orders[o]                               # B x L: field at each step
            s = t.gather(1, f)
            lab = self.lab(y)[:, None]
            x = torch.cat([lab, self.tok(s[:, :-1])], 1) + self.query(f) + self.order(o)[:, None]
            if p["label_everywhere"]:
                x = x + lab
            for b in self.blocks:
                x = b(x)
            z = self.head(self.norm(x)).float().masked_fill(self.bad[f], float("-inf"))
            return -F.cross_entropy(z.transpose(1, 2), s, reduction="none")

    return Net()


def score(net, t, dev, orders, batch):
    """(rows x orders LLR, rows x fields LLR averaged over orders)."""
    import torch
    O, L = orders.shape
    S, Fd = np.zeros((len(t), O), np.float32), np.zeros((len(t), L), np.float32)
    net.eval()
    with torch.no_grad():
        for a in range(0, len(t), batch):
            tb = t[a:a + batch]
            for o in range(O):
                oo = torch.full((len(tb),), o, device=dev)
                lp = []
                for lab in (1, 0):
                    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                        lp.append(net(tb, torch.full((len(tb),), lab, device=dev), oo))
                d = (lp[0] - lp[1]).cpu().numpy()
                S[a:a + batch, o] = d.sum(1)
                Fd[a:a + batch, orders[o]] += d / O          # back to csv field order
    return S, Fd


def fit_predict_fogen(cfg, Xtr, ytr, Xva, yva, Xte, feats_cat):
    import torch
    from sklearn.metrics import roc_auc_score
    p, seed = cfg["fogen_params"], int(cfg["model_seed"])
    if int(cfg["seed_bag"]) != 1:
        raise SystemExit("fogen: use separate runs for seeds, not seed_bag")
    folds = [int(f) for f in cfg["only_folds"]] or list(range(cfg["n_folds"]))
    fold = folds[_CALLS["n"]]
    _CALLS["n"] += 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed + 1000 * fold)
    ytr = np.asarray(ytr).astype(np.int64)

    names, (A, B, C), ranges, V = encode([Xtr, Xva, Xte])
    strength = field_strength(A, ytr, V)
    orders = make_orders(p["orders"], len(names), strength, seed)
    print(f"    fogen fold {fold}: {len(names)} tokens, vocab {V}, dev {dev}; strongest "
          + ", ".join(names[j] for j in np.argsort(-strength)[:6]), flush=True)
    ta, ya = torch.as_tensor(A, device=dev), torch.as_tensor(ytr, device=dev)
    net = build(p, V, ranges, orders).to(dev)
    decay = [w for w in net.parameters() if w.ndim > 1]
    rest = [w for w in net.parameters() if w.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": p["weight_decay"]},
                             {"params": rest, "weight_decay": 0.0}], lr=p["lr"], betas=(0.9, 0.98))
    bs, n = int(p["batch"]), len(ta)
    per = n // bs
    total = max(1, int(per * p["epochs"]))
    warm = max(1, int(total * p["warmup"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total - warm)))))
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    gen = torch.Generator(device=dev).manual_seed(seed + 1000 * fold + 1)
    O, t0, run, cnt = len(orders), time.time(), 0.0, 0
    net.train()
    for step in range(total):
        k = step % per
        if k == 0:
            idx = torch.randperm(n, generator=gen, device=dev)
        b = idx[k * bs:(k + 1) * bs]
        o = torch.randint(0, O, (len(b),), generator=gen, device=dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            loss = -net(ta[b], ya[b], o).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run, cnt = run + loss.detach(), cnt + 1
        if step + 1 in (100, total) or (step + 1) % per == 0:
            el = time.time() - t0
            print(f"    ep {(step + 1) / per:5.2f}  nats/token {float(run) / cnt:.5f}  {el / 60:.1f} min, "
                  f"fold ~{el / (step + 1) * total / 60:.0f} min", flush=True)
            run, cnt = 0.0, 0

    Sv, Fv = score(net, torch.as_tensor(B, device=dev), dev, orders, 4096)
    Se, Fe = score(net, torch.as_tensor(C, device=dev), dev, orders, 4096)
    if not (np.isfinite(Sv).all() and np.isfinite(Se).all()):
        raise RuntimeError("fogen: non-finite scores")
    for o, kind in enumerate(p["orders"]):
        print(f"    order {kind:7s} AUC {roc_auc_score(yva, Sv[:, o]):.6f}", flush=True)
    print(f"    mean of {O}      AUC {roc_auc_score(yva, Sv.mean(1)):.6f}  "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    np.savez_compressed(os.path.join(os.environ.get("KOUT", "."), f"fo_f{fold}.npz"),
                        va_index=np.asarray(Xva.index), va_order=Sv, te_order=Se,
                        va_field=Fv.astype(np.float16), te_field=Fe.astype(np.float16),
                        names=np.array(names), orders=np.array(p["orders"]))
    prior = math.log(ytr.mean() / (1 - ytr.mean()))
    sig = lambda s: 1 / (1 + np.exp(-np.clip(s.mean(1).astype(np.float64) + prior, -30, 30)))
    return sig(Sv), sig(Se), int(p["epochs"])
