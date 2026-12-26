#!/usr/bin/env bash
# Dec 27 slots, Phase 4 (README 2026-12-26): is the plain-tree effect (FBnrt -0.000076) one bank?
# 11 of those 46 trees are amanatar's, and FB1a already lost -0.000101 without that bank.
#   FBnat = FB1p minus amanatar's 11 trees        FBnot = FB1p minus the other 35 plain-named trees
#   FBnam = FB1p minus the whole amanatar bank    FBnan = FB1p minus amanatar's non-tree members
#   FBnro = FB1p minus the 16 generative members outside FBnfo and amanatar (complement of FBnfo)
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
N="Phase 4 (README 2026-12-26)."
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
def sub(t):
    g = fam(t)
    if t.lower().startswith("p_amanatar_"): return "amatree" if g in ("treeraw", "treetok") else "amaother"
    return g
f = {t: sub(t) for t in legs}
print(" ".join(f"{t}:{f[t]}" for t in legs))
print(dict(Counter(f.values())), file=sys.stderr)
for g in ("amatree", "amaother", "gen", "treeraw"):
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
st FBnat "FB1p minus amanatar's trees" \
  "HYPOTHESIS the plain-tree effect (FBnrt -0.000076) is mostly one bank. PREDICT -0.00004..-0.00009 vs FB1p." \
  $(pick ours genfo gen glmb glm nn treetok treeraw amaother)
st FBnot "FB1p minus the other plain-named public trees" \
  "HYPOTHESIS complement of FBnat: the other plain trees are redundant. PREDICT -0.00002..+0.00001 vs FB1p." \
  $(pick ours genfo gen glmb glm nn treetok amatree amaother)
st FBnam "FB1p minus the whole amanatar bank" \
  "HYPOTHESIS repeats FB1a (-0.000101 on FB1) on the FB1p pool. PREDICT -0.00007..-0.00013 vs FB1p." \
  $(pick ours genfo gen glmb glm nn treetok treeraw)
st FBnan "FB1p minus amanatar's non-tree members" \
  "HYPOTHESIS amanatar's value is in its trees. PREDICT -0.00001..-0.00004 vs FB1p." \
  $(pick ours genfo gen glmb glm nn treetok treeraw amatree)
st FBnro "FB1p minus the generative members outside FBnfo" \
  "HYPOTHESIS complement of FBnfo (-0.000079 of FBng's -0.000178). PREDICT -0.00003..-0.0001 vs FB1p." \
  $(pick ours genfo glmb glm nn treetok treeraw amatree amaother)
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | sed -n 1,20p
say AMANATAR_DONE
