#!/usr/bin/env bash
# Phase 2 (c) CPU part (README 2026-12-09 d, pre-registered): the RealMLP-winning TE view on other
# learners, strict twins, sequential on oci-free. Gate 2 vs {TE1, TF1, RM5} (the B6 pool).
#   tmux new -d -s cpu4 'bash scripts/vm_dec09_p2c_cpu.sh 2>&1 | tee -a logs/vm_dec09_p2c_cpu.log'
# Starts 3 min late so its vm_sync never races the GPU chain's (Dec 9 lesson).
set -u
cd "$(dirname "$0")/.."
sleep 180
bash scripts/vm_sync.sh || exit 1
PY=.venv/bin/python
run() {  # tag cfg twin description notes
  echo "=================== $1 $(date -u +%H:%M:%S)"
  $PY scripts/run_local.py --cfg "$2" --diff-vs "$3" --description "$4" --notes "$5" 2>&1 \
    | grep -E "strict-twin|OOF AUC =|Appended|Error|error|Traceback|NOT A STRICT|refus"
}
P="PRE-REGISTERED README 2026-12-09 (d)."
ALL='["age","job_level","monthly_income","stock_option_level","salary_hike_pct","years_at_company","total_working_years","years_since_promotion","num_prior_companies","commute_minutes","overtime_hours_per_week","business_travel_days_per_year","training_hours","manager_support_score","burnout_score","engagement_score","work_life_balance_score","performance_rating","last_review_score","perceived_ai_job_risk","uses_ai_tools_at_work","gender","marital_status","education_level","department","job_role","work_mode"]'
DEC='["salary_hike_pct","years_at_company","total_working_years","years_since_promotion","overtime_hours_per_week","manager_support_score","burnout_score","engagement_score","work_life_balance_score","last_review_score","perceived_ai_job_risk"]'
TEP='["age","job_level","monthly_income","stock_option_level","fl_salary_hike_pct","fl_years_at_company","fl_total_working_years","fl_years_since_promotion","num_prior_companies","commute_minutes","overtime_hours_per_week","fl_overtime_hours_per_week","business_travel_days_per_year","training_hours","manager_support_score","fl_manager_support_score","burnout_score","fl_burnout_score","engagement_score","fl_engagement_score","work_life_balance_score","fl_work_life_balance_score","performance_rating","last_review_score","fl_last_review_score","perceived_ai_job_risk","fl_perceived_ai_job_risk","gender","marital_status","education_level","department","job_role","work_mode","uses_ai_tools_at_work"]'
L3='{"run_tag":"L3TEI","lgb_params":{"num_leaves":3},"te_cols":["monthly_income"]}'
L3FL="{\"run_tag\":\"L3FL\",\"lgb_params\":{\"num_leaves\":3},\"te_cols\":[\"monthly_income\"],\"fe_floor_cat_cols\":$DEC}"
G1TE='{"run_tag":"G1TE","learner":"glm","te_cols":["monthly_income"],"glm_logit_te":true}'
run L3TA "{\"run_tag\":\"L3TA\",\"lgb_params\":{\"num_leaves\":3},\"te_cols\":$ALL}" "$L3" \
  "L3TA: L3TEI with te_cols = all 27 raw columns (RM1's TE view on trees)" \
  "$P HYPOTHESIS per-value TE of every column is the view that made RealMLP pass; trees have never had it beyond income/overtime. PREDICT -0.0001 to +0.0002 (trees split values themselves). GATE Gate 1 vs L3TEI; Gate 2 vs {TE1, TF1, RM5}."
run L3TP "{\"run_tag\":\"L3TP\",\"lgb_params\":{\"num_leaves\":3},\"te_cols\":$TEP,\"fe_floor_cat_cols\":$DEC}" "$L3FL" \
  "L3TP: L3FL with the public RealMLP te_cols (floor categoricals target-encoded)" \
  "$P HYPOTHESIS the floor categoricals hurt trees as raw categories (L3FL -0.000167) but as TE rates are a staircase lookup. PREDICT +0.0001-0.0003 over L3FL, about L3TEI. GATE Gate 1 vs L3FL; Gate 2."
run GTA "{\"run_tag\":\"GTA\",\"learner\":\"glm\",\"te_cols\":$ALL,\"glm_logit_te\":true}" "$G1TE" \
  "GTA: G1TE with te_cols = all 27 raw columns (an additive model on every column's per-value logit)" \
  "$P HYPOTHESIS an additive GLM on 27 per-value logits is a naive-Bayes-like view, smooth like RealMLP and unlike trees. PREDICT 0.834-0.836 (G1TE 0.831408). GATE Gate 1 vs G1TE; Gate 2 (a weak-but-different leg)."
CANDS=""; for t in L3TA L3TP GTA; do $PY -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$t' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)" && CANDS="$CANDS $t"; done
echo "=================== Gate 2 $(date -u +%H:%M:%S):$CANDS"
$PY scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand $CANDS 2>&1 | grep -v outdated | tail -8
echo "CPU4_DONE $(date -u +%H:%M:%S)"
