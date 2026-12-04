#!/usr/bin/env bash
# Dec 4 batch (README 2026-12-04): 5 pre-registered early reads for tonight's slots. Strict twins.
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
P="PRE-REGISTERED README 2026-12-04. Early read before CP1; not adoptable until the gate is frozen."
run L3   '{"run_tag":"L3","lgb_params":{"num_leaves":3}}' '{"run_tag":"A0"}' "L3: A0 with num_leaves=3" \
  "$P HYPOTHESIS the signal is near-additive, so capacity below L7 still helps. PREDICT 0.8355-0.8362."
run L7LR '{"run_tag":"L7LR","lgb_params":{"num_leaves":7,"learning_rate":0.02}}' "$L7" "L7LR: L7 with learning_rate=0.02" \
  "$P HYPOTHESIS L7's and LR02's gains stack. PREDICT +0.0001-0.0003 over L7."
run GB1  '{"run_tag":"GB1","lgb_params":{"num_leaves":7},"lgb_init_glm":true}' "$L7" "GB1: L7 with lgb_init_glm (trees boost from a GLM offset)" \
  "$P HYPOTHESIS GLM is 0.004 behind lgb, so the additive part is most of the signal; starting the trees from it spends splits on interactions. PREDICT +0.0000-0.0004 over L7."
run TE1  '{"run_tag":"TE1","lgb_params":{"num_leaves":7},"te_cols":["monthly_income","overtime_hours_per_week"]}' "$L7" "TE1: L7 + per-fold target encoding of monthly_income and overtime_hours_per_week" \
  "$P HYPOTHESIS residual lookup z 16 / z 5 on these keys; a per-value rate reads them directly. PREDICT +0.0001-0.0004 over L7."
echo "=================== B1st $(date -u +%H:%M:%S)"
$PY scripts/blend.py stack L7 TF1 --C 0.01 --write B1st \
  --description "B1st: nested L2 logit stack of L7 + TF1, C 0.01 (pinned, README 5.2)" 2>&1 | grep -v outdated | tail -4
$PY scripts/submit_scheduler.py remove TF1 2>&1 | grep -v outdated
$PY scripts/submit_scheduler.py enqueue L3 L7LR GB1 TE1 B1st TF1 2>&1 | grep -v outdated
$PY scripts/submit_scheduler.py list 2>&1 | grep -v outdated
echo "=================== batch done $(date -u +%H:%M:%S)"
