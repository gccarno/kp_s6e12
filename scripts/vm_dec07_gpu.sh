#!/usr/bin/env bash
# Dec 7 (b) GPU part (README 2026-12-07 b): M0 (MLP raw) and MTE (M0 + income TE) on Kaggle T4, both at once.
# Runs on oci-free in tmux; vm_dec07_cpu.sh waits for both rows before B5.
#   tmux new -d -s gpu 'bash scripts/vm_dec07_gpu.sh 2>&1 | tee -a logs/vm_dec07_gpu.log'
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/dec07cfg; mkdir -p "$C"
ts() { date -u +%H:%MZ; }
say() { echo "[$(ts)] $*"; }
status() { kaggle kernels status "gcarno/s6e12-$1" 2>&1 | grep -oE 'Status\.[A-Z_]+' | cut -d. -f2; }
wait_done() {
  for k in "$@"; do
    while :; do
      s=$(status "$k")
      case "$s" in RUNNING|QUEUED|"") sleep 300 ;; *) say "$k finished: $s"; break ;; esac
    done
  done
}
launch() {  # tag, projected hours, description, notes, diff-vs file
  python scripts/collect_run.py --cfg "$C/$1.json" --diff-vs "$5" --launch-only \
    --accelerator NvidiaTeslaT4 --projected-hours "$2" --description "$3" --notes "$4" 2>&1 | grep -v outdated | tail -3
}
have() { python -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$1' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)"; }
adopt() {   # tag, description, notes, diff-vs file; retried: the output can lag COMPLETE (TD1f0-f4)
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
import json
C = ".kaggle_output/dec07cfg"
json.dump({"run_tag": "A0"}, open(f"{C}/A0.json", "w"))
json.dump({"run_tag": "M0", "learner": "mlp"}, open(f"{C}/M0.json", "w"))
json.dump({"run_tag": "MTE", "learner": "mlp", "te_cols": ["monthly_income"]}, open(f"{C}/MTE.json", "w"))
P

say "gpu start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
N="PRE-REGISTERED README 2026-12-07 (b)."
M0D="M0: MLP (PLR embeddings, 3x256) on the raw columns, Kaggle T4"
M0N="$N HYPOTHESIS a network builds its own representation; a new family for the stack. PREDICT solo 0.833-0.836. GATE Gate 2 ADD to {TE1, TF1}."
MTED="MTE: M0 + per-fold TE of monthly_income"
MTEN="$N HYPOTHESIS the income lookup gain is family-independent (lgb, xgb so far). PREDICT +0.0002-0.0004 over M0. GATE Gate 1 vs M0, Gate 2 ADD to {TE1, TF1}."
launch M0 1.0 "$M0D" "$M0N" "$C/A0.json"
launch MTE 1.0 "$MTED" "$MTEN" "$C/M0.json"
sleep 300; wait_done m0 mte
adopt M0 "$M0D" "$M0N" "$C/A0.json"
adopt MTE "$MTED" "$MTEN" "$C/M0.json"
say "GPU_DONE"
