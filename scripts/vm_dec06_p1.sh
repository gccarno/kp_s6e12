#!/usr/bin/env bash
# Dec 6 batch (README 2026-12-05 b). Strict twins.
# None is adopted before CP1 freezes the gate (Dec 6). Run on oci-free in tmux.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
PY=.venv/bin/python
L7='{"run_tag":"L7","lgb_params":{"num_leaves":7}}'
run() {  # tag cfg twin description notes
  echo "=================== $1 $(date -u +%H:%M:%S)"
  $PY scripts/run_local.py --cfg "$2" --diff-vs "$3" --description "$4" --notes "$5" 2>&1 \
    | grep -E "strict-twin|^fold|OOF AUC =|Appended|Error|error|Traceback|NOT A STRICT|refus"
}
P="PRE-REGISTERED README 2026-12-05 (b). Early read before CP1; not adoptable until the gate is frozen."
run PK1 '{"run_tag":"PK1","lgb_params":{"num_leaves":7},"profile_keys":["monthly_income"]}' "$L7" "PK1: L7 + unsupervised profile keyed on monthly_income" \
  "$P HYPOTHESIS income values identify the original parent row; the profile describes it. PREDICT +0.0001-0.0004 over L7."
run T0 '{"run_tag":"T0","teacher":true}' '{"run_tag":"A0"}' "T0: A0 + teacher (lgb on the original rows, logit as feature)" \
  "$P (pre-registered in the Phase 1 log) HYPOTHESIS a model of the original adds signal A0 cannot recover. PREDICT +0.0000-0.0005 over A0."
run NC1 '{"run_tag":"NC1","lgb_params":{"num_leaves":7},"num_as_cat":["monthly_income"]}' "$L7" "NC1: L7 + monthly_income as native categorical" \
  "$P HYPOTHESIS the lookup read natively; unsmoothed. PREDICT +0.0000-0.0003 over L7, below TE1."
run DG1 '{"run_tag":"DG1","lgb_params":{"num_leaves":7},"fe_digit_cols":["monthly_income"]}' "$L7" "DG1: L7 + digit features of monthly_income" \
  "$P HYPOTHESIS GReaT token-count shift carries label signal. PREDICT +0.0000-0.0002 over L7; null likely."
echo "=================== B3 $(date -u +%H:%M:%S)"
$PY scripts/blend.py stack L3TE TF1 --C 0.01 --write B3 \
  --description "B3: nested L2 logit stack of L3TE + TF1, C 0.01 (pinned, README 5.2)" 2>&1 | grep -v outdated | tail -4
$PY scripts/submit_scheduler.py enqueue B3 PK1 T0 NC1 DG1 2>&1 | grep -v outdated
$PY scripts/submit_scheduler.py list 2>&1 | grep -v outdated
echo "=================== batch done $(date -u +%H:%M:%S)"
