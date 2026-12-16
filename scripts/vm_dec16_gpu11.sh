#!/usr/bin/env bash
# gpu11 (README 2026-12-16 (d), pre-registered): TM1s1 = TM1 (TabM, RM5's lookup view) with
# model_seed 1, then TMb = rank-mean of TM1 + TM1s1. Gate 2 of both vs {TE1, TF1, RM5}.
#   tmux new -d -s gpu11 'bash scripts/vm_dec16_gpu11.sh 2>&1 | tee -a logs/vm_dec16_gpu11.log'
# Sha hazard: pushes the code dataset once at start. Nothing else pushes code until GPU11_DONE.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/p3dcfg; mkdir -p "$C"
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
have() { python -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$1' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)"; }

python - <<'PY'
import json
c = json.load(open("experiments/preds/e3c92749/cfg.json"))
json.dump(c, open(".kaggle_output/p3dcfg/TM1.json", "w"))
c["run_tag"] = "TM1s1"; c["model_seed"] = 1
json.dump(c, open(".kaggle_output/p3dcfg/TM1s1.json", "w"))
PY

D="TM1s1: TM1 (TabM tabm-mini k=32, RM5's lookup view) with model_seed 1, Kaggle T4"
N="PRE-REGISTERED README 2026-12-16 (d). HYPOTHESIS TM1 nearly passed Gate 2 (ADD +0.000025, 1.9 SD) and carries the largest weight in B16 (+0.206); part of its error is seed noise that a second seed averages out. MECHANISM NN fits vary with init and batch order far more than GBDT fits; averaging two seeds keeps the shared signal and halves the seed-specific variance. PREDICT TM1s1 solo within +/-0.0002 of 0.836610; TMb (rank-mean TM1+TM1s1) solo +0.00005 to +0.00015 over TM1, Gate 2 ADD +0.00003 to +0.00006. GATE TMb Gate 2 (ADD > 2 SD, SWAP > 0) -> TMb replaces TM1 in the Final-A stack."

say "gpu11 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
python scripts/collect_run.py --cfg "$C/TM1s1.json" --diff-vs "$C/TM1.json" --launch-only \
  --accelerator NvidiaTeslaT4 --description "$D" --notes "$N" 2>&1 | grep -v outdated | tail -2
sleep 300; wait_done tm1s1
for i in 1 2 3 4 5 6; do
  have TM1s1 && break
  python scripts/collect_run.py --adopt --cfg "$C/TM1s1.json" --diff-vs "$C/TM1.json" \
    --description "$D" --notes "$N" 2>&1 | grep -v outdated | grep -E "OOF|Appended|Error" | cut -c1-200
  have TM1s1 && break
  say "TM1s1 adopt try $i failed; retry in 5 min"; sleep 300
done
if have TM1s1; then
  say "TM1s1 adopted; TMb rank-mean; Gate 2"
  python scripts/blend.py write TM1 TM1s1 --tag TMb \
    --description "TMb: rank-mean of TM1 + TM1s1 (TabM 2-seed bag)" --notes "$N" 2>&1 | grep -v outdated | tail -3
  python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand TM1s1 TMb 2>&1 | grep -v outdated | tail -4
else
  say "TM1s1 ADOPT FAILED"
fi
say "GPU11_DONE"
