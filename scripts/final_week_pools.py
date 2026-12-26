#!/usr/bin/env python3
"""Leg lists for the Dec 28-31 batch (README 2026-12-26 b), one tag per call.

    python scripts/final_week_pools.py FAam      # prints the legs, space separated
    python scripts/final_week_pools.py --check   # sizes of every pool + sanity checks

Groups come from member names, with the rules used by vm_dec24/26/27 (names, not verified
feature lists). ours = B13's 15 legs, in every pool.
"""
import csv, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ("genfo", "gen", "glm", "glmb", "nn", "amatree", "amaother", "treetok", "treeraw")


def fam(t):
    s = t.lower()
    if not s.startswith("p_"): return "ours"
    if any(k in s for k in ("r1b_", "fo10")): return "genfo"
    if any(k in s for k in ("gentf", "gen_tf", "fieldllr", "token_tf", "tok_trans", "gpt2", "bayes_llr")): return "gen"
    if any(k in s for k in ("glm_boost", "glmboost", "lrstart", "lr_init", "glm_init", "gam_boost", "_te_glm", "bestglm", "offset_ham")): return "glmb"
    if any(k in s for k in ("glm", "gam", "ebm", "ga2m", "linear", "lr_step", "lr_prior", "splines", "_ham")): return "glm"
    if any(k in s for k in ("realmlp", "rmlp", "tabm", "mlp", "resnet", "dcnv2", "fm_", "nn_")): return "nn"
    if any(k in s for k in ("_te", "te_", "tok", "pair", "val", "bpe", "pvte", "nll", "hier", "mste", "allcat", "bin4096", "_ct", "flag")): return "treetok"
    return "treeraw"


def group(t):
    g = fam(t)
    if t.lower().startswith("p_amanatar_"):
        return "amatree" if g in ("treeraw", "treetok") else "amaother"
    return g


def legs_of(tag):
    row = [r for r in csv.DictReader(open(ROOT / "experiments/runs.csv", encoding="utf-8")) if r["run_tag"] == tag][-1]
    return list(json.loads((ROOT / row["preds_dir"].replace("\\", "/") / "manifest.json").read_text(encoding="utf-8"))["legs"])


def pools():
    full = legs_of("FB1p")
    pick = lambda *gs: [t for t in full if group(t) in gs]
    P = {
        # Dec 28 (with FBw2): does the lean pool hold, and does the amanatar gain appear on other pools?
        "FBln": pick("ours", "genfo", "gen", "glm", "amatree"),
        "FBlx": pick("ours", "genfo", "gen", "glm"),
        "FAam": pick("ours", "amatree"),
        "FAot": pick("ours", "treeraw"),
        # Dec 29 (FAnn: Dec 31): one public family added to B13
        "FAfo": pick("ours", "genfo"),
        "FAro": pick("ours", "gen"),
        "FAgn": pick("ours", "genfo", "gen"),
        "FAgl": pick("ours", "glm"),
        "FAgb": pick("ours", "glmb"),
        "FAnn": pick("ours", "nn"),
        # Dec 30 (with the halves below): recipe twins of FB1p
        "FBc3": list(full),
        "FBc30": list(full),
        # Dec 31: neighbours of the finals
        "FBtf": [t for t in full if t != "TF1"],
        "FBor": [t for t in full if not (group(t) == "ours" and t[:2] in ("RM", "TM"))],
        "FBw2": [t for t in legs_of("FB6") if not t.startswith(("P_areebbb_", "P_noir1112_"))],
        "FBcl": pick("ours", "genfo", "gen", "glm", "amatree"),
    }
    # random halves of the public legs, stratified by group; ours in both
    rng, half = random.Random(20261228), {1: set(), 2: set()}
    flip = 0
    for g in PUBLIC:
        m = sorted(pick(g)); rng.shuffle(m)
        for i, t in enumerate(m):
            half[1 + (i + flip) % 2].add(t)
        flip += len(m)
    for h in (1, 2):
        P[f"FBh{h}"] = [t for t in full if group(t) == "ours" or t in half[h]]
    return full, P


def main():
    full, P = pools()
    if sys.argv[1] != "--check":
        print(" ".join(P[sys.argv[1]])); return
    ours = [t for t in full if group(t) == "ours"]
    for tag, legs in P.items():
        assert len(legs) == len(set(legs)), tag
        print(f"{tag:6s} {len(legs):4d} legs, {sum(t in ours for t in legs)} ours")
    h1, h2 = set(P["FBh1"]), set(P["FBh2"])
    assert h1 | h2 == set(full) and h1 & h2 == set(ours)
    print("new in FBw2:", sorted(set(P["FBw2"]) - set(full)))
    print("gone in FBw2:", sorted(set(full) - set(P["FBw2"])))
    print("FBor drops:", sorted(set(full) - set(P["FBor"])))


if __name__ == "__main__":
    main()
