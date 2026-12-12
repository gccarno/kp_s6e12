#!/usr/bin/env bash
# Phase 3 (a) GPU part (README 2026-12-12, pre-registered): RealMLP diversity legs on Kaggle T4.
# Then Gate 2 vs {TE1, TF1, RM5} (the B6 pool). Adopted runs are auto-filled by tonight's scheduler.
#   tmux new -d -s gpu5 'bash scripts/vm_dec12_p3a_gpu.sh 2>&1 | tee -a logs/vm_dec12_p3a_gpu.log'
# Sha hazard: pushes the code dataset once at start. Nothing else pushes code until GPU5_DONE.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/p3acfg; mkdir -p "$C"
ts() { date -u +%H:%MZ; }
say() { echo "[$(ts)] $*"; }
status() { kaggle kernels status "gcarno/s6e12-$1" 2>&1 | grep -oE 'Status\.[A-Z_]+' | cut -d. -f2; }
wait_done() {
  for k in "$@"; do
    while :; do
      s=$(status "$k")
      case "$s" in RUNNING|QUEUED|"") sleep 180 ;; *) say "$k finished: $s"; break ;; esac
    done
  done
}
launch() {  # tag, description, notes, diff-vs file
  python scripts/collect_run.py --cfg "$C/$1.json" --diff-vs "$4" --launch-only \
    --accelerator NvidiaTeslaT4 --projected-hours 1.5 --description "$2" --notes "$3" 2>&1 | grep -v outdated | tail -2
}
have() { python -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$1' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)"; }
adopt() {   # tag, description, notes, diff-vs file; retried: the output can lag COMPLETE
  for i in 1 2 3 4 5 6; do
    have "$1" && { say "$1 adopted"; return 0; }
    python scripts/collect_run.py --adopt --cfg "$C/$1.json" --diff-vs "$4" \
      --description "$2" --notes "$3" 2>&1 | grep -v outdated | grep -E "OOF|Appended|Error" | cut -c1-200
    have "$1" && { say "$1 adopted"; return 0; }
    say "$1 adopt try $i failed; retry in 5 min"; sleep 300
  done
  say "$1 ADOPT FAILED"; return 1
}

python - <<'P'
import json, sys
sys.path.insert(0, "src")
from pipeline import DEFAULTS
rm5 = json.load(open(".kaggle_output/p2bcfg/RM5.json"))
rp = DEFAULTS["realmlp_params"]
cfgs = {"RM5": rm5,
        "RMNT": {**rm5, "run_tag": "RMNT", "te_cols": []},
        "RM5e2": {**rm5, "run_tag": "RM5e2", "realmlp_params": {**rp, "n_epochs": 2}}}
for k, v in cfgs.items():
    json.dump(v, open(f".kaggle_output/p3acfg/{k}.json", "w"))
P

say "gpu5 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
N="PRE-REGISTERED README 2026-12-12."
DNT="RMNT: RM5 with te_cols [] (no target encoding: raw + floor categoricals + int flags), Kaggle T4"
NNT="$N HYPOTHESIS every leg in the pool sees the label through TE or the LM; a RealMLP that never sees a TE rate errs differently. PREDICT solo 0.8355-0.8363 (below RM5), Gate 2 ADD +0.00002 to +0.00008. GATE Gate 2 vs {TE1, TF1, RM5}."
De2="RM5e2: RM5 with n_epochs 2 (was 3), Kaggle T4"
Ne2="$N HYPOTHESIS RM5e4 (4 epochs) was worse solo but added (ADD +0.000035); training length moves the error pattern. 2 epochs is the other side. PREDICT solo -0.0001 to -0.0003 vs RM5, ADD +0.00002 to +0.00005. GATE Gate 2 vs {TE1, TF1, RM5}."
launch RMNT "$DNT" "$NNT" "$C/RM5.json"
launch RM5e2 "$De2" "$Ne2" "$C/RM5.json"
sleep 300; wait_done rmnt rm5e2
adopt RMNT "$DNT" "$NNT" "$C/RM5.json"
adopt RM5e2 "$De2" "$Ne2" "$C/RM5.json"

CANDS=""; for t in RMNT RM5e2; do have $t && CANDS="$CANDS $t"; done
say "Gate 2:$CANDS"
python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand $CANDS 2>&1 | grep -v outdated | tail -8
say "GPU5_DONE"
