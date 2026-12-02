#!/usr/bin/env bash
# Phase 1 calibration batch (README 2026-12-02). Strict twins of A0, BANKED for the scheduler.
# Purpose: spread OOF so oof_lb_fit.py can fit the OOF->public slope and residual sigma.
# None of these is a shipping candidate; there is no gate. Run on oci-free in tmux.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
PY=.venv/bin/python; [ -x "$PY" ] || PY=python
NOTE="CALIBRATION point (README 2026-12-02): buys OOF<->LB spread for oof_lb_fit.py; not a shipping candidate, no gate."
run() {  # tag cfg description
  echo "=================== $1 $(date -u +%H:%M:%S)"
  $PY scripts/run_local.py --cfg "$2" --diff-vs '{"run_tag":"A0"}' \
      --description "$3" --notes "$NOTE" 2>&1 \
    | grep -E "strict-twin|^fold|OOF AUC =|Appended|Error|error|Traceback|NOT A STRICT|refus"
}
# Tonight's 4 (with A0s5): the widest spread first.
run G1    '{"run_tag":"G1","learner":"glm"}'                                  "G1: logistic regression on raw features (non-GBDT family point)"
run D2    '{"run_tag":"D2","drop_cols":["engagement_score","burnout_score","manager_support_score","work_life_balance_score"]}' "D2: A0 minus the 4 survey scores (heavily degraded)"
run D1    '{"run_tag":"D1","drop_cols":["engagement_score","burnout_score"]}'  "D1: A0 minus engagement_score and burnout_score (degraded)"
run X1    '{"run_tag":"X1","learner":"xgb"}'                                  "X1: XGBoost on raw features (family point)"
$PY scripts/submit_scheduler.py enqueue G1 D2 D1 X1
# Dec 3's 5.
run D3    '{"run_tag":"D3","drop_cols":["gender","marital_status","education_level","department","job_role","work_mode"]}' "D3: A0 minus the 6 categoricals (mildly degraded)"
run L7    '{"run_tag":"L7","lgb_params":{"num_leaves":7}}'                    "L7: A0 with num_leaves=7"
run L255  '{"run_tag":"L255","lgb_params":{"num_leaves":255}}'                "L255: A0 with num_leaves=255"
run LR02  '{"run_tag":"LR02","lgb_params":{"learning_rate":0.02}}'            "LR02: A0 with learning_rate=0.02"
run MC500 '{"run_tag":"MC500","lgb_params":{"min_child_samples":500}}'        "MC500: A0 with min_child_samples=500"
$PY scripts/submit_scheduler.py enqueue D3 L7 L255 LR02 MC500
$PY scripts/submit_scheduler.py list
echo "=================== batch done $(date -u +%H:%M:%S)"
