#!/usr/bin/env python3
"""Nested L2 logit stack on a packed pool (scripts/pack_pool.py) plus row-level meta features.

The plain stack (blend.py stack) gives each leg one weight everywhere. Meta features let the
linear stacker react to the pool's state on each row:
  sd     = standard deviation of the pool's logits on the row (how much the members disagree)
  sd_x_m = sd * mean logit (lets confidence shrink where members disagree)
Both are computed without the label, from train and test alike, then standardised.

Same recipe as blend.cmd_stack: LogisticRegression(C, lbfgs, max_iter 1000), fit on 4 folds of
the frozen fold column and scored on the 5th; test = full-data fit. The plain stack on the same
packed matrix is printed too, as the twin (it should reproduce the archived stack's OOF).

    python scripts/meta_feats_stack.py POOLDIR OUTDIR TAG [--C 0.01]
    -> OUTDIR/TAG.npz (oof, test), OUTDIR/TAG.json (for blend.py adopt)
"""
import argparse, json, time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression


def auc(s, y):
    r = rankdata(s)
    n1 = int(y.sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def meta(X):
    m = X.mean(axis=1, dtype=np.float64)
    sd = X.std(axis=1, dtype=np.float64)
    return np.column_stack([sd, sd * m])


def nested(X, T, y, fold, C):
    oof = np.zeros(len(y))
    for f in np.unique(fold):
        tr, va = fold != f, fold == f
        oof[va] = LogisticRegression(C=C, max_iter=1000).fit(X[tr], y[tr]).decision_function(X[va])
    full = LogisticRegression(C=C, max_iter=1000).fit(X, y)
    return oof, full.decision_function(T), full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pool"); ap.add_argument("out"); ap.add_argument("tag")
    ap.add_argument("--C", type=float, default=0.01)
    a = ap.parse_args()
    pool, out = Path(a.pool), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    O = np.load(pool / "oof.npy").astype(np.float64)
    T = np.load(pool / "test.npy").astype(np.float64)
    t = np.load(pool / "truth.npz")
    y, fold = t["y"].astype(int), t["fold"]
    tags = json.loads((pool / "meta.json").read_text())["tags"]

    base_oof, _, _ = nested(O, T, y, fold, a.C)
    print(f"plain stack (twin)  {auc(base_oof, y):.6f}", flush=True)

    Mo, Mt = meta(O), meta(T)
    both = np.vstack([Mo, Mt])
    mu, sg = both.mean(0), both.std(0)
    Mo, Mt = (Mo - mu) / sg, (Mt - mu) / sg
    oof, test, full = nested(np.hstack([O, Mo]), np.hstack([T, Mt]), y, fold, a.C)
    w = full.coef_[0][-2:]
    print(f"meta-feature stack  {auc(oof, y):.6f}  (sd {w[0]:+.4f}, sd_x_m {w[1]:+.4f})", flush=True)

    res = {"tag": a.tag, "method": "nested_logit_stack+meta[sd,sd_x_m]",
           "nested_oof": auc(oof, y), "plain_twin_oof": auc(base_oof, y), "pool": tags,
           "C": a.C, "meta_weights": {"sd": float(w[0]), "sd_x_m": float(w[1])},
           "minutes": (time.time() - t0) / 60}
    np.savez(out / f"{a.tag}.npz", oof=1 / (1 + np.exp(-oof)), test=1 / (1 + np.exp(-test)))
    (out / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    print(f"DONE {a.tag} nested {res['nested_oof']:.6f} ({res['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
