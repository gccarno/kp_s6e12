#!/usr/bin/env bash
# Dec 26 slots, Phase 4 (README 2026-12-24 b): which public *techniques* inside the families carry FB1p.
#   FBnfo = FB1p minus fixed-order / sequence generative members (r1b_*, fo10_*)
#   FBnte = FB1p minus public trees on token / TE / pair features
#   FBnrt = FB1p minus public trees with no token/TE/pair in their name (46)
#   FBngb = FB1p minus GLM-started boosters (GLM-boost, lr-start, glm-init)
#   FBb25 = FB1p + TM1s1 as its own leg (B25's change on the Final B pool)
# One enqueue per run, leak line B13 + 0.0015.
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh || exit 1
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
oof() { python -c "import csv; print([r['final_oof_auc'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
cmp() { say "$2 vs $1"; python scripts/compare_oof.py "$(pdir "$1")"/oof_proba_*.csv "$(pdir "$2")"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|SE"; }
q() {
  local o; o=$(oof "$1" 2>/dev/null) || { say "$1 missing: not queued"; return; }
  if python -c "import sys; sys.exit(0 if float('$o') < 0.83876 else 1)"; then
    python scripts/submit_scheduler.py enqueue "$1" 2>&1 | grep -v outdated
  else say "$1 OOF $o over the leak line: NOT queued"; fi
}
N="Phase 4 (README 2026-12-24 b)."
FB1P=$(python -c "import json,csv; d=[r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='FB1p'][-1]; print(' '.join(json.load(open(d+'/manifest.json'))['legs']))")
FAM=$(python - "$FB1P" <<'EOF'
import sys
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
from collections import Counter
legs = sys.argv[1].split()
f = {t: fam(t) for t in legs}
print(" ".join(f"{t}:{f[t]}" for t in legs))
print(dict(Counter(f.values())), file=sys.stderr)
for g in ("genfo", "glmb", "treetok", "treeraw"):
    print(g, [t[3:40] for t in legs if f[t] == g], file=sys.stderr)
EOF
)
pick() { for x in $FAM; do t=${x%%:*}; g=${x##*:}; [[ " $* " == *" $g "* ]] && echo -n "$t "; done; }
st() {
  local tag=$1 what=$2 notes=$3; shift 3
  say "$tag: $# legs"
  python scripts/blend.py stack "$@" --C 0.01 --write "$tag" \
    --description "$tag: $what, nested L2 logit stack C 0.01" --notes "$N $notes" \
    2>&1 | grep -E "nested|->|Error|error"
  cmp FB1p "$tag"; q "$tag"
}
st FBnfo "FB1p minus fixed-order/sequence generative members" \
  "HYPOTHESIS fixed field orders carry signal random-order gen-TF lacks (sametsssx, Tsiakoulias). PREDICT -0.00002..-0.00008 vs FB1p (FBng lost -0.000178 for all 35 gen)." \
  $(pick ours gen glmb glm nn treetok treeraw)
st FBnte "FB1p minus public token/TE/pair trees" \
  "HYPOTHESIS the tree family's value (FBnt -0.000077) sits in token/TE feature sets, not raw trees. PREDICT -0.00002..-0.00006 vs FB1p." \
  $(pick ours genfo gen glmb glm nn treeraw)
st FBnrt "FB1p minus public trees whose names show no token/TE/pair features" \
  "HYPOTHESIS plain-named trees (46; some may use TE internally) duplicate our CB/TD legs. PREDICT -0.00002..+0.00001 vs FB1p." \
  $(pick ours genfo gen glmb glm nn treetok)
st FBngb "FB1p minus GLM-started boosters" \
  "HYPOTHESIS GLM-boost is the strongest public GBDT recipe but plain GLMs + trees cover it jointly. PREDICT -0.00001..-0.00005 vs FB1p." \
  $(pick ours genfo gen glm nn treetok treeraw)
st FBb25 "FB1p + TM1s1 as its own leg" \
  "HYPOTHESIS B25's change (+0.000019 over B13, tie) on the Final B pool. PREDICT -0.00001..+0.00002 vs FB1p (tie)." \
  $FB1P TM1s1
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | sed -n 1,20p
say SUBFAM_DONE
