#!/usr/bin/env bash
# Dec 5 batch (README 2026-12-05). Strict twins.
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
X1='{"run_tag":"X1","learner":"xgb"}'
L3='{"run_tag":"L3","lgb_params":{"num_leaves":3}}'
TE='"te_cols":["monthly_income","overtime_hours_per_week"]'
P="PRE-REGISTERED README 2026-12-05. Early read before CP1; not adoptable until the gate is frozen."
run L3TE '{"run_tag":"L3TE","lgb_params":{"num_leaves":3},'"$TE"'}' "$L3" "L3TE: L3 + per-fold TE of monthly_income and overtime_hours_per_week" \
  "$P HYPOTHESIS capacity and lookup gains are separate mechanisms and add. PREDICT +0.0002-0.0004 over L3."
run TEI '{"run_tag":"TEI","lgb_params":{"num_leaves":7},"te_cols":["monthly_income"]}' "$L7" "TEI: L7 + per-fold TE of monthly_income only" \
  "$P HYPOTHESIS income (lookup z 16) carries most of TE1's gain. PREDICT +0.0002-0.0003 over L7."
run X1TE '{"run_tag":"X1TE","learner":"xgb",'"$TE"'}' "$X1" "X1TE: X1 (xgb) + per-fold TE of monthly_income and overtime_hours_per_week" \
  "$P HYPOTHESIS the lookup gain is family-independent. PREDICT +0.0002-0.0004 over X1."
run TEN '{"run_tag":"TEN","lgb_params":{"num_leaves":7},"te_cols":["age","commute_minutes"]}' "$L7" "TEN: L7 + per-fold TE of age and commute_minutes (negative control)" \
  "$P NEGATIVE CONTROL: no residual-lookup signal on these keys. PREDICT null, |d| < 0.0001 vs L7."
echo "=================== B2 $(date -u +%H:%M:%S)"
$PY scripts/blend.py stack TE1 TF1 --C 0.01 --write B2 \
  --description "B2: nested L2 logit stack of TE1 + TF1, C 0.01 (pinned, README 5.2)" 2>&1 | grep -v outdated | tail -4
$PY scripts/submit_scheduler.py enqueue B2 L3TE TEI X1TE TEN 2>&1 | grep -v outdated
$PY scripts/submit_scheduler.py list 2>&1 | grep -v outdated
echo "=================== batch done $(date -u +%H:%M:%S)"
