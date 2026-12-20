#!/usr/bin/env python3
"""Rewrite public banks whose layout public_lib.py does not read into one it does.

Dec 20 (Phase 4, wave 1): five banks ship wide parquet / CSV files or npy subfolders. For each,
the raw download moves to data/public_raw/<dir>/ and data/public/<dir>/ gets, per member,
    oof_<name>.npy   (float32, our train id order)
    test_<name>.npy  (float32, our test id order)
plus fold_ids.npy (their per-row fold labels in our id order), which public_lib's audit checks
partition-for-partition against our frozen folds.

Untrusted data: parquet/CSV are read as data, .npy with allow_pickle=False, and nothing shipped
(load_bank.py, stack133_rebuild.py, check_stack.py, ...) is run. Shuffled-label controls and
shipped stacks are skipped here: they are not members.

    python scripts/public_normalize.py            # all adapters whose raw dir is present
"""
import re, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from config import N_TEST, N_TRAIN  # noqa: E402

PUB = REPO_ROOT / "data" / "public"
RAW = REPO_ROOT / "data" / "public_raw"
SKIP_COLS = {"id", "fold", "attrition", "target"}


def our_ids():
    tr = pd.read_csv(REPO_ROOT / "data" / "train.csv", usecols=["id"])["id"].to_numpy()
    te = pd.read_csv(REPO_ROOT / "data" / "test.csv", usecols=["id"])["id"].to_numpy()
    return tr, te


TR_IDS, TE_IDS = our_ids()


def reorder(df, ids):
    """Rows of df (with an id column) in our id order, or None if the id sets differ."""
    if len(df) != len(ids):
        return None
    s = df.set_index("id")
    if not s.index.is_unique or not s.index.isin(ids).all():
        return None
    return s.loc[ids]


def clean(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_")


def emit(out, name, oof, test):
    oof = np.asarray(oof, dtype=np.float32)
    test = np.asarray(test, dtype=np.float32)
    assert oof.shape == (N_TRAIN,) and test.shape == (N_TEST,), (name, oof.shape, test.shape)
    np.save(out / f"oof_{clean(name)}.npy", oof)
    np.save(out / f"test_{clean(name)}.npy", test)


def wide(out, oof_df, test_df, label):
    """Wide id/fold/... tables: one member per column present in both."""
    o = reorder(oof_df, TR_IDS)
    t = reorder(test_df, TE_IDS)
    if o is None or t is None:
        print(f"  {label}: id order/set mismatch, skipped")
        return None
    cols = [c for c in o.columns if c.lower() not in SKIP_COLS and c in t.columns]
    for c in cols:
        emit(out, c, o[c].to_numpy(), t[c].to_numpy())
    print(f"  {label}: {len(cols)} members")
    return o["fold"].to_numpy() if "fold" in o.columns else None


def georgymamarin(raw, out):
    folds = wide(out, pd.read_parquet(raw / "oof.parquet"), pd.read_parquet(raw / "test.parquet"), "oof/test")
    wide(out, pd.read_parquet(raw / "lab_oof.parquet"), pd.read_parquet(raw / "lab_test.parquet"), "lab")
    return folds          # controls_* (shuffled labels) and stack133_* (a stack) are not members


def dimitriostsiakoulias(raw, out):
    return wide(out, pd.read_parquet(raw / "oof_predictions.parquet"),
                pd.read_parquet(raw / "test_predictions.parquet"), "oof/test")


def noir1112(raw, out):
    folds = None
    for f in sorted(raw.glob("oof_*.csv")):
        n = f.stem[4:]
        tf = raw / f"test_{n}.csv"
        if not tf.exists():
            continue
        o = reorder(pd.read_csv(f), TR_IDS)
        t = reorder(pd.read_csv(tf), TE_IDS)
        if o is None or t is None:
            print(f"  {n}: id mismatch, skipped")
            continue
        tc = [c for c in t.columns if c.lower() not in SKIP_COLS]
        emit(out, n, o["pred"].to_numpy(), t[tc[0]].to_numpy())
        folds = o["fold"].to_numpy()
        print(f"  {n}: test column {tc[0]}")
    return folds


def masayakawamata(raw, out):
    o = reorder(pd.read_csv(raw / "oof_predictions.csv"), TR_IDS)
    t = reorder(pd.read_csv(raw / "test_predictions.csv"), TE_IDS)
    emit(out, "gpt2_small", o["attrition"].to_numpy(), t["attrition"].to_numpy())
    print("  gpt2_small: 1 member (test = mean of the 5 fold models)")
    return o["fold"].to_numpy()


def dariushafshar(raw, out):
    """oof/<n>.npy + test/<n>.npy in row order, folds_skf5_seed42.npy. stack/ is a stack and
    other_folds/ is on another split: neither enters here (other_folds is FB3 material)."""
    n = 0
    for o in sorted((raw / "oof").glob("*.npy")):
        t = raw / "test" / o.name
        if not t.exists():
            continue
        a = np.load(o, allow_pickle=False).reshape(-1)
        b = np.load(t, allow_pickle=False).reshape(-1)
        if a.size != N_TRAIN or b.size != N_TEST:
            print(f"  {o.stem}: shape {a.size}/{b.size}, skipped")
            continue
        emit(out, o.stem, a, b)
        n += 1
    print(f"  {n} members (row order; the fold file check confirms it)")
    return np.load(raw / "folds_skf5_seed42.npy", allow_pickle=False).reshape(-1)


ADAPTERS = {
    "georgymamarin__s6e12-oof-test-predictions-16-models-one-split": georgymamarin,
    "dimitriostsiakoulias__s6e12-attrition-oof-test-predictions": dimitriostsiakoulias,
    "noir1112__s6e12-attrition-oof-and-test-prediction-bank": noir1112,
    "masayakawamata__s6e12-gpt2-small-five-fold-predictions": masayakawamata,
    "dariushafshar__s6e12-oof-super-bank": dariushafshar,
}


def main():
    RAW.mkdir(exist_ok=True)
    for d, fn in ADAPTERS.items():
        src, raw, out = PUB / d, RAW / d, PUB / d
        if not raw.exists():
            if not src.exists():
                continue
            shutil.move(str(src), str(raw))
        if out.exists():
            shutil.rmtree(out)
        out.mkdir()
        print(d)
        folds = fn(raw, out)
        if folds is not None:
            np.save(out / "fold_ids.npy", np.asarray(folds, dtype=np.int8))


if __name__ == "__main__":
    main()
