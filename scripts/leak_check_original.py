#!/usr/bin/env python3
"""Leak check against the original dataset (standing decision 4; S6E11 README 2026-11-28 (b)).

Do train/test rows copy rows of the original (or each other), do single high-precision values
copy, and does a copied row's ORIGINAL label carry information (label AUC on the hits, and
beyond our OOF)? Read-only; prints a report. Generic over config.py / dataset.py.

    python scripts/leak_check_original.py [run_tag_for_add_test]   (default A0)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from config import ORIGIN_FILE, TARGET, target_to_int  # noqa: E402
from residual_lookup import HICARD  # noqa: E402

T = TARGET


def key(df, cols):
    return pd.util.hash_pandas_object(df[cols].astype(str), index=False)


def report(tr, te, og, name, cols):
    ko, kt, ks = key(og, cols), key(tr, cols), key(te, cols)
    lab = pd.Series(og[T].values, index=ko).groupby(level=0).mean()      # original label per key
    m_tr = kt.isin(lab.index); m_te = ks.isin(lab.index)
    line = (f"[{name}] keys {len(cols)} cols | train hits {m_tr.sum():7d} ({m_tr.mean():.4%})"
            f" | test hits {m_te.sum():7d} ({m_te.mean():.4%})")
    if m_tr.sum() > 50:
        ol = kt[m_tr].map(lab).values; y = tr.loc[m_tr.values, T].values
        agree = ((ol >= 0.5) == y).mean()
        auc = roc_auc_score(y, ol) if 0 < y.sum() < len(y) and len(np.unique(ol)) > 1 else float("nan")
        line += f" | on hits: pos {y.mean():.4f}, original-label AUC {auc:.4f}, agree {agree:.4f}"
    print(line)
    return m_tr.values, kt.map(lab).values


def main():
    D = ROOT / "data"
    tr = pd.read_csv(D / "train.csv"); te = pd.read_csv(D / "test.csv")
    og = pd.read_csv(D / "original" / ORIGIN_FILE)
    tr[T] = target_to_int(tr[T]); og[T] = target_to_int(og[T])
    feats = [c for c in tr.columns if c not in ("id", T) and c in og.columns]
    print("shared feature columns:", len(feats), "| original-only:", [c for c in og.columns if c not in tr.columns])
    print("rows: train", len(tr), "test", len(te), "original", len(og),
          "| positive rate train %.4f original %.4f" % (tr[T].mean(), og[T].mean()))
    # 1) exact copies of an original row (all shared features)
    report(tr, te, og, "original exact", feats)
    # 2) exact copies within the competition data
    kt, ks = key(tr, feats), key(te, feats)
    dup_tt = ks.isin(set(kt))
    print(f"[train<->test exact] test rows identical to a train row: {dup_tt.sum()} ({dup_tt.mean():.4%})")
    g = pd.Series(tr[T].values, index=kt).groupby(level=0).agg(["mean", "size"]); g = g[g["size"] > 1]
    print(f"[train<->train exact] duplicate keys {len(g)}, rows {int(g['size'].sum())}, "
          f"label-pure share {((g['mean'] == 0) | (g['mean'] == 1)).mean():.4f}")
    # 3) high-precision continuous columns, singly and in pairs
    num = [c for c in HICARD if c in feats]
    for c in num:
        report(tr, te, og, f"original {c}", [c])
    for i in range(len(num)):
        for j in range(i + 1, len(num)):
            report(tr, te, og, f"original {num[i]}+{num[j]}", [num[i], num[j]])
    # 4) does the original label add to our OOF on the rows that hit the two most precise columns?
    best = sys.argv[1] if len(sys.argv) > 1 else "A0"
    import blend
    _, _, oof, _, _, _ = blend.leg(best)
    ids, y = blend.truth()
    assert (tr["id"].values == ids).all()
    m, ol = report(tr, te, og, f"original {num[0]}+{num[1]} (for the add test)", num[:2])
    if m.sum() > 50:
        r = pd.Series(oof).rank(pct=True).values
        base = roc_auc_score(y, r)
        for w in (0.01, 0.05, 0.2):
            s = r.copy(); s[m] = s[m] + w * (ol[m] - 0.5)
            print(f"  {best} OOF {base:.6f} -> with original-label nudge w={w}: {roc_auc_score(y, s):.6f}")
        print(f"  {best} AUC on hit rows only: {roc_auc_score(y[m], r[m]):.6f}"
              f"  vs original label on them: {roc_auc_score(y[m], ol[m]):.6f}")


if __name__ == "__main__":
    main()
