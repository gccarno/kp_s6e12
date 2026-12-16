#!/usr/bin/env bash
# gpu9 (README 2026-12-16): TR1c = TR1 (RealTabR on RM5's view, pre-registered 2026-12-14) with
# tabr memory_efficient: TR1 died on a missing skorch install, TR1b on T4 memory (TabR
# encoded all candidates with gradients). Gate 2 vs {TE1, TF1, RM5}; cpu7 waits for GPU9_DONE.
#   tmux new -d -s gpu9 'bash scripts/vm_dec16_gpu9.sh 2>&1 | tee -a logs/vm_dec16_gpu9.log'
# Sha hazard: pushes the code dataset once at start. Nothing else pushes code until GPU9_DONE.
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
have() { python -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$1' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)"; }

python - <<'PY'
import json
rm5 = json.load(open(".kaggle_output/p2bcfg/RM5.json"))
json.dump(rm5, open(".kaggle_output/p3bcfg/RM5.json", "w"))
json.dump({**rm5, "run_tag": "TR1c", "learner": "tabr"}, open(".kaggle_output/p3bcfg/TR1c.json", "w"))
PY

D="TR1c: RealTabR (pytabkit RealTabR_D, retrieval of 96 nearest training rows) on RM5's input view, Kaggle T4 (TR1 rerun: skorch + memory_efficient)"
N="PRE-REGISTERED README 2026-12-14 (TR1). HYPOTHESIS a model that retrieves its nearest training rows and reads their labels is an explicit learned lookup, the structure this dataset rewards (TE1, RM5 on floor categoricals); it should err differently from both trees and MLPs. MECHANISM kNN-style label reading is a new inductive bias in the pool. PREDICT solo 0.8350-0.8368; Gate 2 ADD +0.00003 to +0.00015. GATE Gate 2 (ADD > 2 SD, SWAP > 0)."

say "gpu9 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
python scripts/collect_run.py --cfg "$C/TR1c.json" --diff-vs "$C/RM5.json" --launch-only \
  --accelerator NvidiaTeslaT4 --projected-hours 6 --description "$D" --notes "$N" 2>&1 | grep -v outdated | tail -2
sleep 300; wait_done tr1c
for i in 1 2 3 4 5 6; do
  have TR1c && break
  python scripts/collect_run.py --adopt --cfg "$C/TR1c.json" --diff-vs "$C/RM5.json" \
    --description "$D" --notes "$N" 2>&1 | grep -v outdated | grep -E "OOF|Appended|Error" | cut -c1-200
  have TR1c && break
  say "TR1c adopt try $i failed; retry in 5 min"; sleep 300
done
if have TR1c; then
  say "TR1c adopted; Gate 2"
  python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand TR1c 2>&1 | grep -v outdated | tail -4
else
  say "TR1c ADOPT FAILED"
fi
say "GPU9_DONE"
