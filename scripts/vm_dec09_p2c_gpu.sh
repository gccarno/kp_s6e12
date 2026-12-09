#!/usr/bin/env bash
# Phase 2 (c) GPU part (README 2026-12-09 d, pre-registered): RM5 follow-ups on Kaggle T4.
# Then Gate 2 vs {TE1, TF1, RM5} (the B6 pool), and B7 if any leg passes.
#   tmux new -d -s gpu4 'bash scripts/vm_dec09_p2c_gpu.sh 2>&1 | tee -a logs/vm_dec09_p2c_gpu.log'
# Sha hazard: pushes the code dataset once at start. Nothing else pushes code until GPU4_DONE.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/p2ccfg; mkdir -p "$C"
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
        "RM7": {**rm5, "run_tag": "RM7", "realmlp_params": {**rp, "n_ens": 16}},
        "RM5e4": {**rm5, "run_tag": "RM5e4", "realmlp_params": {**rp, "n_epochs": 4}},
        "RM5s1": {**rm5, "run_tag": "RM5s1", "model_seed": 1}}
for k, v in cfgs.items():
    json.dump(v, open(f".kaggle_output/p2ccfg/{k}.json", "w"))
P

say "gpu4 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
N="PRE-REGISTERED README 2026-12-09 (d)."
D7="RM7: RM5 with n_ens 16 (was 8), Kaggle T4"
N7="$N HYPOTHESIS RM5 (int flags) and RM6 (n_ens 16) moved different keys from RM3, so they add. PREDICT +0.00005-0.0001 over RM5. GATE Gate 1 vs RM5; Gate 2 vs {TE1, TF1, RM5}."
De4="RM5e4: RM5 with n_epochs 4 (was 3), Kaggle T4"
Ne4="$N HYPOTHESIS 3 epochs under-trains at 560k rows (best epoch is picked on the val fold). PREDICT null to +0.0001. GATE Gate 1 vs RM5."
Ds1="RM5s1: RM5 at model_seed 1, Kaggle T4"
Ns1="$N HYPOTHESIS none: the second RM seed pair (RM1s gave 0.000001). PREDICT |diff| <= 0.0001. Also a bag member for the stack."
launch RM7 "$D7" "$N7" "$C/RM5.json"
launch RM5e4 "$De4" "$Ne4" "$C/RM5.json"
sleep 300; wait_done rm7 rm5e4
adopt RM7 "$D7" "$N7" "$C/RM5.json"
adopt RM5e4 "$De4" "$Ne4" "$C/RM5.json"
launch RM5s1 "$Ds1" "$Ns1" "$C/RM5.json"
sleep 300; wait_done rm5s1
adopt RM5s1 "$Ds1" "$Ns1" "$C/RM5.json"

CANDS=""; for t in RM7 RM5e4 RM5s1; do have $t && CANDS="$CANDS $t"; done
say "Gate 2:$CANDS"
python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand $CANDS 2>&1 | grep -v outdated | tee /tmp/p2c_gate2.txt | tail -8
LEGS=$(CANDS="$CANDS" python - <<'Q'
import os
cands = os.environ["CANDS"].split()
best = None
for line in open("/tmp/p2c_gate2.txt"):
    f = line.split()
    if len(f) == 7 and f[0] in cands and float(f[2]) > 2 * float(f[3]):
        if best is None or float(f[2]) > best[1]:
            best = (f[0], float(f[2]))
print(best[0] if best else "")
Q
)
if [ -n "$LEGS" ]; then
  say "B7: TE1 TF1 RM5 + $LEGS (largest passing ADD)"
  python scripts/blend.py stack TE1 TF1 RM5 $LEGS --C 0.01 --write B7 \
    --description "B7: nested L2 logit stack of TE1 + TF1 + RM5 + $LEGS (Gate 2 vs the B6 pool), C 0.01" 2>&1 | grep -v outdated | tail -4
else
  say "no leg passed Gate 2 vs the B6 pool: B7 not built"
fi
say "GPU4_DONE"
