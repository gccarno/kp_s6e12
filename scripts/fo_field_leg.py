#!/usr/bin/env python3
"""Second view of a merged fogen run: an L2 logistic regression on its per-token LLRs.

The row score adds every token's log-likelihood ratio with weight 1. Letting a regression
weight them corrects tokens the network over- or under-counts (public: sametsssx fieldllr_lr,
+0.0002 over the plain mean). Inputs: 40 per-token LLRs (mean over orders) + the order scores,
all out-of-fold; fitted on 4 folds and scored on the 5th, C pinned at 0.01, like our stacks.

    python scripts/fo_field_leg.py FO1 --write FO1L --description "..." --notes "..."
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blend  # noqa: E402


def load(tag):
    """(train matrix, test matrix, names) from the parts' fo_f<k>.npz files."""
    _, y = blend.truth()
    fold = blend.leg(tag)[3]
    d = blend.REPO_ROOT / blend.resolve(tag)["preds_dir"]
    parts = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["parts"].values()
    files = [f for p in parts for f in sorted((blend.PREDS_DIR / p).glob("fo_f*.npz"))]
    assert len(files) == len(np.unique(fold)), f"{len(files)} fold files"
    X, T, seen = None, 0.0, np.zeros(len(y), int)
    for f in files:
        z = np.load(f, allow_pickle=False)
        va = np.column_stack([z["va_field"], z["va_order"]]).astype(np.float64)
        X = np.empty((len(y), va.shape[1])) if X is None else X
        i, k = z["va_index"], int(f.stem.removeprefix("fo_f"))
        assert (fold[i] == k).all(), f"{f}: rows are not fold {k}"
        X[i], seen[i] = va, seen[i] + 1
        T = T + np.column_stack([z["te_field"], z["te_order"]]).astype(np.float64) / len(files)
        names = [str(n) for n in z["names"]] + [f"order_{o}" for o in z["orders"]]
    assert (seen == 1).all()
    return X, T, names, fold, y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag"); ap.add_argument("--write", required=True)
    ap.add_argument("--description", required=True); ap.add_argument("--notes", default="")
    ap.add_argument("--C", type=float, default=0.01)
    a = ap.parse_args()
    X, T, names, fold, y = load(a.tag)
    n = len(names) - 4
    for j in range(n, len(names)):
        print(f"{names[j]:14s} {blend.auc(X[:, j]):.6f}")
    LR = lambda: LogisticRegression(C=a.C, max_iter=2000)
    out = np.zeros(len(y))
    for f in np.unique(fold):
        tr, va = fold != f, fold == f
        out[va] = LR().fit(X[tr], y[tr]).decision_function(X[va])
    full = LR().fit(X, y)
    w = dict(zip(names, full.coef_[0].round(4).tolist()))
    print(f"nested field LR {blend.auc(out):.6f}  vs {a.tag} {blend.auc(blend.leg(a.tag)[2]):.6f}")
    sig = lambda s: 1 / (1 + np.exp(-s))
    blend.archive([a.tag], a.write, a.description, a.notes, oof=sig(out),
                  test=sig(full.decision_function(T)), method="field_llr_lr", extra={"weights": w, "C": a.C})


if __name__ == "__main__":
    main()
