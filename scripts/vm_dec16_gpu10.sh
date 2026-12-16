#!/usr/bin/env bash
# gpu10 (README 2026-12-16 (b), pre-registered): TP2 = TP1 (TabPFN 3.5, full fold context) on
# TE1's view: TP1 + te_cols [monthly_income, overtime_hours_per_week]. Gate 2 vs {TE1, TF1, RM5}.
#   tmux new -d -s gpu10 'bash scripts/vm_dec16_gpu10.sh 2>&1 | tee -a logs/vm_dec16_gpu10.log'
# Sha hazard: pushes the code dataset once at start. Nothing else pushes code until GPU10_DONE.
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

echo '{"run_tag": "TP1", "learner": "tabpfn"}' > "$C/TP1.json"
echo '{"run_tag": "TP2", "learner": "tabpfn", "te_cols": ["monthly_income", "overtime_hours_per_week"]}' > "$C/TP2.json"

D="TP2: TabPFN 3.5 (full fold context) on TE1's view: raw columns + target encodings of monthly_income and overtime_hours_per_week, Kaggle T4"
N="PRE-REGISTERED README 2026-12-16 (b). HYPOTHESIS TP1 (raw columns) failed Gate 2 because it lacked the income lookup every passing leg has; given the TE columns, an in-context learner is a different model of the same lookup. MECHANISM TE1 and RM5 carry the pool through per-value rates; TabPFN reads them by attention over the fold's context rows, not by splits or MLP layers. PREDICT solo 0.8355-0.8366; Gate 2 ADD -0.00010 to +0.00005 (likely fail; the last open tfm variant). GATE Gate 2 (ADD > 2 SD, SWAP > 0)."

say "gpu10 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
python scripts/collect_run.py --cfg "$C/TP2.json" --diff-vs "$C/TP1.json" --launch-only \
  --accelerator NvidiaTeslaT4 --projected-hours 9.5 --description "$D" --notes "$N" 2>&1 | grep -v outdated | tail -2
sleep 300; wait_done tp2
for i in 1 2 3 4 5 6; do
  have TP2 && break
  python scripts/collect_run.py --adopt --cfg "$C/TP2.json" --diff-vs "$C/TP1.json" \
    --description "$D" --notes "$N" 2>&1 | grep -v outdated | grep -E "OOF|Appended|Error" | cut -c1-200
  have TP2 && break
  say "TP2 adopt try $i failed; retry in 5 min"; sleep 300
done
if have TP2; then
  say "TP2 adopted; Gate 2"
  python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand TP2 2>&1 | grep -v outdated | tail -3
  python scripts/submit_scheduler.py enqueue TP2 2>&1 | grep -v outdated
else
  say "TP2 ADOPT FAILED"
fi
say "GPU10_DONE"
