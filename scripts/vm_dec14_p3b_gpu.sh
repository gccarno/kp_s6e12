#!/usr/bin/env bash
# Phase 3 (b) GPU part (README 2026-12-14, pre-registered): two new smooth families on RM5's
# view, on two Kaggle T4s at once: FT1 (FT-Transformer) and TR1 (RealTabR, retrieval).
# Then Gate 2 of each vs {TE1, TF1, RM5}; the passing tags go to logs/p3b_gate2_pass.txt for
# the CPU chain (cpu6), which builds B14 when NODE is done too. Auto-filled at 23:15Z.
#   tmux new -d -s gpu7 'bash scripts/vm_dec14_p3b_gpu.sh 2>&1 | tee -a logs/vm_dec14_p3b_gpu.log'
# Sha hazard: pushes the code dataset once at start. Nothing else pushes code until GPU7_DONE.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/p3bcfg; mkdir -p "$C"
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
launch() {  # tag, description, notes, diff-vs file, projected hours
  python scripts/collect_run.py --cfg "$C/$1.json" --diff-vs "$4" --launch-only \
    --accelerator NvidiaTeslaT4 --projected-hours "$5" --description "$2" --notes "$3" 2>&1 | grep -v outdated | tail -2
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
gate() {    # tag -> appends it to logs/p3b_gate2_pass.txt if ADD > 2 SD and SWAP > 0
  python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand "$1" 2>&1 | grep -v outdated | tee "/tmp/p3b_$1.txt" | tail -4
  python - "$1" <<'Q'
import sys
t = sys.argv[1]
for line in open(f"/tmp/p3b_{t}.txt"):
    f = line.split()
    if len(f) == 7 and f[0] == t and float(f[2]) > 2 * float(f[3]) and float(f[4]) > 0:
        open("logs/p3b_gate2_pass.txt", "a").write(t + "\n")
        print(f"{t} PASSES Gate 2")
Q
}

python - <<'P'
import json
rm5 = json.load(open(".kaggle_output/p2bcfg/RM5.json"))
cfgs = {"RM5": rm5, "FT1": {**rm5, "run_tag": "FT1", "learner": "ftt"},
        "TR1": {**rm5, "run_tag": "TR1", "learner": "tabr"}}
for k, v in cfgs.items():
    json.dump(v, open(f".kaggle_output/p3bcfg/{k}.json", "w"))
P

: > logs/p3b_gate2_pass.txt
say "gpu7 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
N="PRE-REGISTERED README 2026-12-14."
D1="FT1: FT-Transformer (pytabkit FTT_D: d_token 192, 3 layers, 8 heads) on RM5's input view, Kaggle T4"
N1="$N HYPOTHESIS attention over column tokens learns row-specific interactions, where RealMLP and TabM learn fixed ones; on the same lookup view it should err differently from RM5. MECHANISM TabM (TM1) failed Gate 2 by being an MLP like RM5 (ADD +0.000025); FTT's mixing is structurally different. PREDICT solo 0.8358-0.8368; Gate 2 ADD 0 to +0.00010 vs {TE1, TF1, RM5}. GATE Gate 2 (ADD > 2 SD, SWAP > 0)."
D2="TR1: RealTabR (pytabkit RealTabR_D, retrieval of 96 nearest training rows) on RM5's input view, Kaggle T4"
N2="$N HYPOTHESIS a model that retrieves its nearest training rows and reads their labels is an explicit learned lookup, the structure this dataset rewards (TE1, RM5 on floor categoricals); it should err differently from both trees and MLPs. MECHANISM kNN-style label reading is a new inductive bias in the pool. PREDICT solo 0.8350-0.8368; Gate 2 ADD +0.00003 to +0.00015. GATE Gate 2 (ADD > 2 SD, SWAP > 0)."
launch FT1 "$D1" "$N1" "$C/RM5.json" 4
launch TR1 "$D2" "$N2" "$C/RM5.json" 6
sleep 300; wait_done ft1 tr1
adopt FT1 "$D1" "$N1" "$C/RM5.json"
adopt TR1 "$D2" "$N2" "$C/RM5.json"
for t in FT1 TR1; do have "$t" && { say "Gate 2: $t"; gate "$t"; }; done
say "GPU7_DONE"
