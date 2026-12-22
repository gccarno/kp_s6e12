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


# ------------------------------------------------------------------ wave 2 (Dec 22)
def mapped(out, oof_df, test_df, pairs, label, by_row=False):
    """Members from explicit (name, oof column, test column) pairs. by_row: the tables carry no
    id column and are taken in our row order (the audit's AUC check catches a wrong order)."""
    if by_row:
        o, t = oof_df.reset_index(drop=True), test_df.reset_index(drop=True)
        if len(o) != N_TRAIN or len(t) != N_TEST:
            print(f"  {label}: row counts differ, skipped"); return None
    else:
        o, t = reorder(oof_df, TR_IDS), reorder(test_df, TE_IDS)
        if o is None or t is None:
            print(f"  {label}: id order/set mismatch, skipped"); return None
    n = 0
    for name, oc, tc in pairs:
        if oc in o.columns and tc in t.columns:
            emit(out, name, o[oc].to_numpy(), t[tc].to_numpy()); n += 1
    print(f"  {label}: {n} members")
    return o["fold"].to_numpy() if "fold" in o.columns else None


def same_cols(oof_df, test_df, skip=()):
    return [(c, c, c) for c in oof_df.columns
            if c.lower() not in SKIP_COLS and c in test_df.columns and c not in skip]


def aphoristicartist(raw, out):
    o = pd.read_parquet(raw / "oof.parquet").rename(columns={"fold_id": "fold"})
    t = pd.read_parquet(raw / "test.parquet")
    return mapped(out, o, t, same_cols(o, t), "oof/test")


def qiuqiuh(raw, out):
    """oof/test_predictions are the members; bayes_llr28_* and gentf_unsupervised_nll_* are
    per-feature inputs, not predictions."""
    o, t = pd.read_parquet(raw / "oof_predictions.parquet"), pd.read_parquet(raw / "test_predictions.parquet")
    folds = mapped(out, o, t, same_cols(o, t), "oof/test")
    f = reorder(pd.read_parquet(raw / "folds_5_seed42.parquet"), TR_IDS)
    return f["fold"].to_numpy() if f is not None else folds


def ramprasadatluri(raw, out):
    """oof_<m> pairs with test_<m>; test_stack (their stack) has no OOF and is not a member."""
    o, t = pd.read_parquet(raw / "s6e12_v4_oof.parquet"), pd.read_parquet(raw / "s6e12_v4_test.parquet")
    pairs = [(c[4:], c, "test_" + c[4:]) for c in o.columns if c.startswith("oof_")]
    pairs.append(("orig_lr_prior", "orig_lr_prior", "orig_lr_prior"))
    return mapped(out, o, t, pairs, "v4")


def subodhdahal(raw, out):
    o, t = pd.read_parquet(raw / "oof.parquet"), pd.read_parquet(raw / "test.parquet")
    return mapped(out, o, t, same_cols(o, t), "oof/test")


def zhurunda(raw, out):
    o, t = pd.read_parquet(raw / "oof_predictions.parquet"), pd.read_parquet(raw / "test_predictions.parquet")
    return mapped(out, o, t, same_cols(o, t), "oof/test (row order)", by_row=True)


def next2060_judge(raw, out):
    """base_oof/base_test: members re-hosted from other banks (members.csv), so the fold column is
    the host's; public_tiers keeps this bank out of the verified list."""
    o, t = pd.read_csv(raw / "base_oof.csv"), pd.read_csv(raw / "base_test.csv")
    folds = mapped(out, o, t, same_cols(o, t), "base")
    mapped(out, pd.read_csv(raw / "yekenot_realmlp_oof.csv"), pd.read_csv(raw / "yekenot_realmlp_test.csv"),
           [("yekenot_realmlp", "attrition", "attrition")], "yekenot")
    return folds


def sanikamal(raw, out):
    """logit_<k>_<name> columns are the members; oof_prob/oof_logit is their blend."""
    o, t = pd.read_csv(raw / "oof_predictions_v2.csv"), pd.read_csv(raw / "test_logits_v2.csv")
    pairs = [(c[6:], c, c) for c in o.columns if c.startswith("logit_")]
    return mapped(out, o, t, pairs, "v2")


def sirrajnish(raw, out):
    o, t = pd.read_csv(raw / "oof_predictions.csv"), pd.read_csv(raw / "test_predictions.csv")
    return mapped(out, o, t, [("lgb_deep", "oof_lgb_deep", "pred_lgb_deep"),
                              ("lgb_shallow", "oof_lgb_shallow", "pred_lgb_shallow")], "lgb")


def megayak(raw, out):
    """oof_<m>.npy pairs with foldavg_<m>.npy (mean of the 5 fold models: the test analogue of the
    OOF). refit_<m> (a full-data refit) is on a different scale and is not used."""
    n = 0
    for f in sorted(raw.glob("oof_*.npy")):
        t = raw / f"foldavg_{f.stem[4:]}.npy"
        if t.exists():
            emit(out, f.stem[4:], np.load(f, allow_pickle=False).reshape(-1),
                 np.load(t, allow_pickle=False).reshape(-1)); n += 1
    print(f"  {n} members (row order)")
    return None


ADAPTERS = {
    "aphoristicartist__s6e12-oof-library": aphoristicartist,
    "aphoristicartist__s6e12-tabm-realmlp-oof": aphoristicartist,
    "qiuqiuh__s6e12-gentf-surprise-oof-audit-bank": qiuqiuh,
    "ramprasadatluri__s6e12-catboost-xgb-lgbm-oof-bank": ramprasadatluri,
    "subodhdahal__s6e12-oof-18-models": subodhdahal,
    "zhurunda__s6e12-attrition-oof-bank": zhurunda,
    "next2060__s6e12-oof-judge": next2060_judge,
    "sanikamal__s6e12-employee-attrition-oof-and-test-logits": sanikamal,
    "sirrajnish__s6e12-lightgbm-oof-and-test-predictions": sirrajnish,
    "megayak__s6e12-own-member-predictions": megayak,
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
