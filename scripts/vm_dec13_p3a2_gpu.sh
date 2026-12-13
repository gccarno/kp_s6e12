#!/usr/bin/env bash
# Phase 3 (a2) GPU part (README 2026-12-13, pre-registered): TabM-D on RM5's view on Kaggle T4.
# Then Gate 2 vs {TE1, TF1, RM5} (the B6 pool), and B12 if TM1 passes. Auto-filled at 23:15Z.
#   tmux new -d -s gpu6 'bash scripts/vm_dec13_p3a2_gpu.sh 2>&1 | tee -a logs/vm_dec13_p3a2_gpu.log'
# Sha hazard: pushes the code dataset once at start. Nothing else pushes code until GPU6_DONE.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/p3a2cfg; mkdir -p "$C"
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
    --accelerator NvidiaTeslaT4 --projected-hours 4 --description "$2" --notes "$3" 2>&1 | grep -v outdated | tail -2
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
rm5 = json.load(open(".kaggle_output/p2bcfg/RM5.json"))
cfgs = {"RM5": rm5, "TM1": {**rm5, "run_tag": "TM1", "learner": "tabm"}}
for k, v in cfgs.items():
    json.dump(v, open(f".kaggle_output/p3a2cfg/{k}.json", "w"))
P

say "gpu6 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
N="PRE-REGISTERED README 2026-12-13."
D1="TM1: TabM-D (tabm-mini, k 32, PWL embeddings) on RM5's input view, Kaggle T4"
N1="$N HYPOTHESIS TabM is a second smooth family: 32 BatchEnsemble members with piecewise-linear embeddings, where RealMLP has 8 jointly trained MLPs with PLR embeddings. On the same lookup view it should err differently from RM5. MECHANISM Gate 2 has only rewarded smooth models on lookup views, and RealMLP variants are exhausted (RMNT, RM5e2 failed). PREDICT solo 0.8360-0.8368; Gate 2 ADD +0.00003 to +0.00012 vs {TE1, TF1, RM5}. GATE Gate 2 (ADD > 2 SD, SWAP > 0); B12 if it passes."
launch TM1 "$D1" "$N1" "$C/RM5.json"
sleep 300; wait_done tm1
adopt TM1 "$D1" "$N1" "$C/RM5.json"

if have TM1; then
  say "Gate 2: TM1"
  python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand TM1 2>&1 | grep -v outdated | tee /tmp/p3a2_gate2.txt | tail -8
  PASS=$(python - <<'Q'
for line in open("/tmp/p3a2_gate2.txt"):
    f = line.split()
    if len(f) == 7 and f[0] == "TM1" and float(f[2]) > 2 * float(f[3]) and float(f[4]) > 0:
        print("TM1")
Q
)
  if [ -n "$PASS" ]; then
    say "B12: TE1 TF1 RM5 TM1"
    python scripts/blend.py stack TE1 TF1 RM5 TM1 --C 0.01 --write B12 \
      --description "B12: nested L2 logit stack of TE1 + TF1 + RM5 + TM1 (TabM passed Gate 2 vs the B6 pool), C 0.01" \
      --notes "$N HYPOTHESIS TabM adds what Gate 2 measured. PREDICT +0.00003 to +0.00012 over B6 (0.837183). GATE vs B6; shipping gate 0.00025." 2>&1 | grep -v outdated | tail -4
  else
    say "TM1 failed Gate 2 vs the B6 pool: B12 not built"
  fi
fi
say "GPU6_DONE"
