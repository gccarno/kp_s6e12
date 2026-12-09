#!/usr/bin/env bash
# Phase 2 (b) CPU part (README 2026-12-09 b, pre-registered): GReaT-fingerprint feature blocks,
# strict twins of L3TEI, sequential on oci-free. First a bit-check: the dataset_features /
# fe_floor_cat_cols code must leave L3TEI's archived cfg bit-identical.
#   tmux new -d -s cpu3 'bash scripts/vm_dec09_p2b_cpu.sh 2>&1 | tee -a logs/vm_dec09_p2b_cpu.log'
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
PY=.venv/bin/python
echo "=================== bit-check L3TEI $(date -u +%H:%M:%S)"
KCFG="$(cat experiments/preds/7fd9d5cc/cfg.json)" KOUT=.kaggle_output/bitcheck_l3tei $PY src/pipeline.py 2>&1 | grep "OOF AUC ="
$PY scripts/compare_oof.py experiments/preds/7fd9d5cc/oof_proba_lgb.csv .kaggle_output/bitcheck_l3tei/oof_proba_lgb.csv 2>&1 | tail -3
run() {  # tag cfg twin description notes
  echo "=================== $1 $(date -u +%H:%M:%S)"
  $PY scripts/run_local.py --cfg "$2" --diff-vs "$3" --description "$4" --notes "$5" 2>&1 \
    | grep -E "strict-twin|OOF AUC =|Appended|Error|error|Traceback|NOT A STRICT|refus"
}
P="PRE-REGISTERED README 2026-12-09 (b)."
B='"lgb_params":{"num_leaves":3},"te_cols":["monthly_income"]'
L3="{\"run_tag\":\"L3TEI\",$B}"
run L3NI "{\"run_tag\":\"L3NI\",$B,\"fe_int_flags\":true}" "$L3" \
  "L3NI: L3TEI + fe_int_flags (11 is-whole-number flags + n_int, the row count)" \
  "$P HYPOTHESIS the generator's whole-number tokens are a row-level trace a magnitude split can't see (residual z 6.7 on L3TEI, 3.0 on B2). PREDICT +0.00005-0.0002 (detectable is not worth: commute). GATE Gate 1 vs L3TEI, Gate 2."
run L3SG "{\"run_tag\":\"L3SG\",$B,\"fe_score_gaps\":true}" "$L3" \
  "L3SG: L3TEI + fe_score_gaps (10 pairwise differences of the five 1-decimal scores, in tenths)" \
  "$P HYPOTHESIS 3-leaf trees need two splits per score difference; the gap is one (support - engagement z 3.1). PREDICT +0.0000-0.0002. GATE Gate 1 vs L3TEI."
run L3RI "{\"run_tag\":\"L3RI\",$B,\"fe_rel_income\":true}" "$L3" \
  "L3RI: L3TEI + fe_rel_income (income rank within job level, level x experience band, job role; income / level median)" \
  "$P HYPOTHESIS pay relative to peers, not pay, drives attrition (public EDA: Q1 > Q4 in every career group; z 2.5 after B2). PREDICT +0.0000-0.0002. GATE Gate 1 vs L3TEI."
run L3CD "{\"run_tag\":\"L3CD\",$B,\"fe_career_diffs\":true}" "$L3" \
  "L3CD: L3TEI + fe_career_diffs (age - experience, experience - tenure, tenure - promotion, entry clock)" \
  "$P HYPOTHESIS the career timeline as differences. Residual z <= 2.2, so PREDICT null (an exploration point). GATE Gate 1 vs L3TEI."
run L3FL "{\"run_tag\":\"L3FL\",$B,\"fe_floor_cat_cols\":[\"salary_hike_pct\",\"years_at_company\",\"total_working_years\",\"years_since_promotion\",\"overtime_hours_per_week\",\"manager_support_score\",\"burnout_score\",\"engagement_score\",\"work_life_balance_score\",\"last_review_score\",\"perceived_ai_job_risk\"]}" "$L3" \
  "L3FL: L3TEI + floor(v) of the 11 one-decimal columns as lgb categoricals" \
  "$P HYPOTHESIS the staircase step as a category. Trees already have the staircase (burnout residual ~1.1), so PREDICT null. GATE Gate 1 vs L3TEI. Twin of RM2's change on trees."
CANDS=""; for t in L3NI L3SG L3RI L3CD L3FL; do $PY -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$t' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)" && CANDS="$CANDS $t"; done
echo "=================== Gate 2 $(date -u +%H:%M:%S):$CANDS"
$PY scripts/blend.py gate2 --pool TE1 TF1 --cand $CANDS 2>&1 | grep -v outdated | tail -8
echo "CPU3_DONE $(date -u +%H:%M:%S)"
