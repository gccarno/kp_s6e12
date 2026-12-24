#!/usr/bin/env bash
# Dec 24, Phase 4 (README 2026-12-24): meta tests on FB1p for tonight, family ablations for Dec 25.
#   FM3  = FB1p's 186 legs: L2 stack + LightGBM on its residual from the logits and raw columns (M2's method)
#   FB1m = FB1p's stack + row meta features (member disagreement sd, sd x mean logit)
#   Dec 25: FB1p minus one public model family each (trees / generative / GLM-additive / nets),
#           and FBgl = ours + public generative + GLM-additive only.
# Each run is enqueued right after it builds (one enqueue per run), only if it passes the leak line.
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh || exit 1
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
oof() { python -c "import csv; print([r['final_oof_auc'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
cmp() { say "$2 vs $1"; python scripts/compare_oof.py "$(pdir "$1")"/oof_proba_*.csv "$(pdir "$2")"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|SE"; }
q() {  # enqueue one run if it exists and is under the leak line (B13 + 0.0015)
  local o; o=$(oof "$1" 2>/dev/null) || { say "$1 missing: not queued"; return; }
  if python -c "import sys; sys.exit(0 if float('$o') < 0.83876 else 1)"; then
    python scripts/submit_scheduler.py enqueue "$1" 2>&1 | grep -v outdated
  else say "$1 OOF $o over the leak line: NOT queued"; fi
}
N="Phase 4 (README 2026-12-24)."
free -g | head -2
FB1P=$(python -c "import json,csv; d=[r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='FB1p'][-1]; print(' '.join(json.load(open(d+'/manifest.json'))['legs']))")
say "FB1p legs: $(echo $FB1P | wc -w)"
P=/data/kp_s6e12/.pack; mkdir -p $P

say "pack FB1p"
python scripts/pack_pool.py $P/FB1p $FB1P 2>&1 | grep -v outdated | tail -1

say "FM3: residual meta-stack on FB1p"
META_THREADS=2 python scripts/burst_meta.py $P/FB1p $P/FM3_out FM3 resid+raw data/train.csv data/test.csv 2>&1 | grep -v outdated | tail -7
python scripts/blend.py adopt FM3 --result $P/FM3_out \
  --description "FM3: M2's method on FB1p's 186 legs (L2 stack + LightGBM residual on logits and raw columns, nested)" \
  --notes "$N HYPOTHESIS a 186-leg diverse pool may leave a residual the linear stack can't express (where each member is trustworthy). MECHANISM M1/M2 found nothing on 3 and 15 legs; S6E11 meta-stackers lost. PREDICT -0.00003..+0.00003 vs FB1p. GATE > 2 SE and >= 0.000044 over FB1p = Final B candidate (needs user OK post-CP4)." \
  2>&1 | grep -v outdated | tail -1
cmp FB1p FM3; q FM3

say "FB1m: FB1p + disagreement meta features"
python scripts/meta_feats_stack.py $P/FB1p $P/FB1m_out FB1m 2>&1 | grep -v outdated
python scripts/blend.py adopt FB1m --result $P/FB1m_out \
  --description "FB1m: FB1p's stack + row meta features (member logit sd, sd x mean), nested L2 logit stack C 0.01" \
  --notes "$N HYPOTHESIS members disagree most on rows where the stack is least reliable; sd and sd x mean let the stacker shrink there. PREDICT 0..+0.00003 vs FB1p (tie). GATE > 2 SE and >= 0.000044 over FB1p = Final B candidate (needs user OK post-CP4)." \
  2>&1 | grep -v outdated | tail -1
cmp FB1p FB1m; q FB1m
q RM5e4s1   # tonight's 5th slot, explicit

# ---- Dec 25: family ablations of FB1p (public members only; our 15 legs stay in all)
FAM=$(python - "$FB1P" <<'EOF'
import sys
def fam(t):
    s = t.lower()
    if not s.startswith("p_"): return "ours"
    if any(k in s for k in ("gentf", "gen_tf", "fo10", "fieldllr", "r1b_", "token_tf", "tok_trans", "gpt2", "bayes_llr")): return "gen"
    if any(k in s for k in ("glm", "gam", "ebm", "ga2m", "linear", "lr_step", "lr_prior", "lrstart", "lr_init", "splines", "_ham")): return "glm"
    if any(k in s for k in ("realmlp", "rmlp", "tabm", "mlp", "resnet", "dcnv2", "fm_", "nn_")): return "nn"
    return "tree"
from collections import Counter
legs = sys.argv[1].split()
f = {t: fam(t) for t in legs}
print(" ".join(f"{t}:{f[t]}" for t in legs))
print(dict(Counter(f.values())), file=sys.stderr)
EOF
)
pick() { for x in $FAM; do t=${x%%:*}; g=${x##*:}; [[ " $* " == *" $g "* ]] && echo -n "$t "; done; }
st() {  # tag "what" notes legs...
  local tag=$1 what=$2 notes=$3; shift 3
  say "$tag: $# legs"
  python scripts/blend.py stack "$@" --C 0.01 --write "$tag" \
    --description "$tag: $what, nested L2 logit stack C 0.01" --notes "$N $notes" \
    2>&1 | grep -E "nested|->|Error|error"
  cmp FB1p "$tag"; q "$tag"
}
st FBnt "FB1p minus public tree models" \
  "HYPOTHESIS the ~90 public GBDTs net to negative stack weight: they mostly cancel each other. PREDICT -0.00003..+0.00002 vs FB1p (tie). A tie makes a ~95-leg pool the simpler Final B option (raised at CP5, not switched)." \
  $(pick ours gen glm nn)
st FBng "FB1p minus public generative/sequence token models" \
  "HYPOTHESIS gen-TF scoring by Bayes rule is a view nothing else has (largest net weight, +0.32). PREDICT -0.00005..-0.00015 vs FB1p." \
  $(pick ours tree glm nn)
st FBnl "FB1p minus public GLM / GAM / GLM-boost models" \
  "HYPOTHESIS additive models on staircase encodings carry +0.30 net weight. PREDICT -0.00003..-0.0001 vs FB1p." \
  $(pick ours tree gen nn)
st FBnn "FB1p minus public neural nets (RealMLP, TabM, MLPs)" \
  "HYPOTHESIS our own 9 RealMLP/TabM legs cover this view. PREDICT -0.00001..-0.00005 vs FB1p." \
  $(pick ours tree gen glm)
st FBgl "ours + public generative + GLM-additive only" \
  "HYPOTHESIS the two highest-weight families plus ours recover most of FB1p. PREDICT -0.00005..-0.00015 vs FB1p." \
  $(pick ours gen glm)
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | sed -n 1,16p
say META_FAM_DONE
