#!/usr/bin/env bash
# Safety net for vm_dec05_gpu.sh (README 2026-12-05 c). That chain's adopt step failed on TD1f0/f1 with a
# JSONDecodeError: kernel output was not readable yet right after COMPLETE. A manual adopt minutes later worked.
# A running bash script must not be edited, so this waits for the chain's tmux session to end, then
# adopts whatever is still missing (with retries), merges TD1 and banks TP1 + TD1.
#   tmux new -d -s fin 'bash /tmp/vm_td1_finish.sh 2>&1 | tee -a logs/vm_td1_finish.log'
set -u
cd /data/kp_s6e12
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/td1cfg
N="PRE-REGISTERED README 2026-12-05 (c) (GPU week Dec 5-11)."
have() { python -c "import pandas as pd,sys; sys.exit(0 if '$1' in set(pd.read_csv('experiments/runs.csv').run_tag) else 1)"; }
say() { echo "[$(date -u +%H:%MZ)] $*"; }
while tmux has-session -t gpu 2>/dev/null; do sleep 300; done
say "chain ended; checking parts"
adopt() {  # tag description notes [diff-vs]
  local dv=(); [ -n "${4:-}" ] && dv=(--diff-vs "$4")
  for i in 1 2 3 4 5; do
    have "$1" && return 0
    python scripts/collect_run.py --adopt --cfg "$C/$1.json" "${dv[@]}" --description "$2" --notes "$3" 2>&1 \
      | grep -v outdated | grep -E "Appended|Error|refus" | tail -2
    have "$1" && return 0
    sleep 300
  done
  say "$1 still not adopted"; return 1
}
for k in 2 3 4; do
  adopt TD1f$k "TD1f$k: target-first compact distilgpt2 (TF1 recipe, init TDR, pos_oversample 2), fold $k" \
    "PART of TD1 (merge_folds). $N GATE fold AUC >= 0.80 (health). NOSUBMIT" "$C/TD1f0.json"
done
adopt TP1 "TP1: TabPFN 3.5 on the raw columns, full fold context" \
  "$N HYPOTHESIS in-context learning is a different inductive bias from trees and from the LM. PREDICT solo 0.832-0.836. GATE Gate 2 ADD to {TE1, TF1}; solo reported, not gated." "$C/A0.json"
if ! have TD1; then
  python scripts/merge_folds.py --tag TD1 --parts TD1f0 TD1f1 TD1f2 TD1f3 TD1f4 \
    --description "TD1: target-first compact distilgpt2 LM, 5 folds merged" \
    --notes "$N HYPOTHESIS a second LM backbone reads the rows differently from TF1. PREDICT OOF 0.834-0.8365 solo (below TF1). GATE Gate 2 ADD to {TE1, TF1}." 2>&1 | tail -4
fi
python scripts/submit_scheduler.py list 2>&1 | grep -qE " TP1 " || python scripts/submit_scheduler.py enqueue TP1 2>&1 | grep -v outdated
python scripts/submit_scheduler.py list 2>&1 | grep -qE " TD1 " || python scripts/submit_scheduler.py enqueue TD1 2>&1 | grep -v outdated
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | head -14
say "FINISH_DONE"
