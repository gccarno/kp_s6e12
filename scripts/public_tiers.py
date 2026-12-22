#!/usr/bin/env python3
"""Fold-alignment tiers for the audited public members (Phase 4, README 2026-12-20 c).

public_lib.py audit checks a bank's fold file, but a re-hosting bank's fold file says nothing
about each member inside it: dariushafshar's super-bank marks 280 members "exact", 167 only
"assumed" and 46 on 10-fold / mismatched splits. A per-fold intercept test could not tell
aligned from misaligned members (Dec 20: 1.0-4.3 for both), so alignment comes from provenance:

  A  verified: the member sits in a bank whose own fold file matches ours partition-for-partition
     and is not a re-host (georgymamarin, dimitriostsiakoulias, noir1112, masayakawamata), or the
     super-bank marks it "exact"; or a near-copy (rho > 0.999) of such a member exists.
  B  unverified: kept by the audit, alignment not shown (no fold file, "assumed", 10-fold, ...).
  X  excluded: LEAK / META from the audit, or stack-like by name or score: a solo OOF above
     STACK_AUC (best verified single ~0.8370) or a name saying nested / nonneg / glm<NN>.

FB1 takes tier A only; FB3 adds tier B (the alignment twin). Adds `tier` and `tier_why` to
experiments/public_manifest.csv in place.
"""
import re, sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "experiments" / "public_manifest.csv"
RAW_SUPER = REPO_ROOT / "data" / "public_raw" / "dariushafshar__s6e12-oof-super-bank" / "members.csv"
OWN_FOLD_BANKS = {
    "georgymamarin/s6e12-oof-test-predictions-16-models-one-split",
    "dimitriostsiakoulias/s6e12-attrition-oof-test-predictions",
    "noir1112/s6e12-attrition-oof-and-test-prediction-bank",
    "masayakawamata/s6e12-gpt2-small-five-fold-predictions",
    # wave 2 (Dec 22): own models, own fold file matching ours. Re-hosting banks
    # (asteriospanoras starter-assets, next2060 oof-judge, lucifer19) stay out: their fold file is the host's.
    "sametsssx/s6e12-oof-bank-glmboost-token-te",
    "qiuqiuh/s6e12-gentf-surprise-oof-audit-bank",
    "aphoristicartist/s6e12-oof-library",
    "aphoristicartist/s6e12-tabm-realmlp-oof",
    "ramprasadatluri/s6e12-catboost-xgb-lgbm-oof-bank",
    "zhurunda/s6e12-attrition-oof-bank",
}
SUPER = "dariushafshar/s6e12-oof-super-bank"
STACK_AUC = 0.8372
STACK_NAME = re.compile(r"nested|nonneg|glm\d{2,}", re.I)


def main():
    m = pd.read_csv(MANIFEST)
    flags = m["flags"].fillna("").astype(str)
    exact = set()
    if RAW_SUPER.exists():
        s = pd.read_csv(RAW_SUPER)
        exact = set(s.loc[s["folds_check"] == "exact", "name"])
    key = m["name"].astype(str) + "@" + m["dataset"].astype(str)

    def verified(r):
        if r.dataset in OWN_FOLD_BANKS and str(r.folds).startswith("aligned"):
            return True
        return r.dataset == SUPER and r.name in exact

    ver = {k for k, r in zip(key, m.itertuples()) if verified(r)}
    # a kept member is verified if any of its near-copies is
    for f, r in zip(flags, m.itertuples()):
        if f.startswith("DUP of ") and verified(r):
            ver.add(f[len("DUP of "):].strip())

    tier, why = [], []
    for k, f, r in zip(key, flags, m.itertuples()):
        if not r.keep:
            tier.append("X"); why.append(f or "not kept")
        elif STACK_NAME.search(str(r.name)) or (pd.notna(r.oof_auc) and r.oof_auc > STACK_AUC):
            tier.append("X"); why.append(f"stack-like (name or OOF > {STACK_AUC})")
        elif k in ver:
            tier.append("A"); why.append("fold-verified")
        else:
            tier.append("B"); why.append(f"unverified ({r.folds})")
    m["tier"], m["tier_why"] = tier, why
    m.to_csv(MANIFEST, index=False)
    print(m["tier"].value_counts().to_string())
    print(m[m.tier != "X"].groupby(["dataset", "tier"]).size().to_string())
    a = m[m.tier == "A"].sort_values("oof_auc", ascending=False)
    print(a[["tag", "oof_auc"]].head(10).to_string())


if __name__ == "__main__":
    main()
