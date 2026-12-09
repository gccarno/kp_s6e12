#!/usr/bin/env bash
# Phase 2 (b) GPU part (README 2026-12-09 b, pre-registered): the RealMLP ladder on Kaggle T4,
# two kernels at a time. Then Gate 2 vs {TE1, TF1} over every RM leg, and B6 if any passes.
#   tmux new -d -s gpu3 'bash scripts/vm_dec09_p2b_gpu.sh 2>&1 | tee -a logs/vm_dec09_p2b_gpu.log'
# Sha hazard: pushes the code dataset once at start. Nothing else pushes code until GPU3_DONE.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/p2bcfg; mkdir -p "$C"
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
launch() {  # tag, description, notes, diff-vs file
  python scripts/collect_run.py --cfg "$C/$1.json" --diff-vs "$4" --launch-only \
    --accelerator NvidiaTeslaT4 --projected-hours 1.5 --description "$2" --notes "$3" 2>&1 | grep -v outdated | tail -2
}
have() { python -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$1' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)"; }
adopt() {   # tag, description, notes, diff-vs file; retried: the output can lag COMPLETE
  for i in 1 2 3 4 5 6; do
    have "$1" && { say "$1 adopted"; return 0; }
    python scripts/collect_run.py --adopt --cfg "$C/$1.json" --diff-vs "$4" \
      --description "$2" --notes "$3" 2>&1 | grep -v outdated | grep -E "OOF|Appended|Error" | cut -c1-200
    have "$1" && { say "$1 adopted"; return 0; }
    say "$1 adopt try $i failed; retry in 5 min"; sleep 300
  done
  say "$1 ADOPT FAILED"; return 1
}

python - <<'P'
import json
C = ".kaggle_output/p2bcfg"
NUM = ["age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct", "years_at_company",
       "total_working_years", "years_since_promotion", "num_prior_companies", "commute_minutes",
       "overtime_hours_per_week", "business_travel_days_per_year", "training_hours", "manager_support_score",
       "burnout_score", "engagement_score", "work_life_balance_score", "performance_rating", "last_review_score",
       "perceived_ai_job_risk"]
TE1 = NUM + ["uses_ai_tools_at_work", "gender", "marital_status", "education_level", "department", "job_role",
             "work_mode"]
# The public notebook's te_cols (yekenot), in its order, minus its monthly_income 400-quantile bin.
TEP = ["age", "job_level", "monthly_income", "stock_option_level", "fl_salary_hike_pct", "fl_years_at_company",
       "fl_total_working_years", "fl_years_since_promotion", "num_prior_companies", "commute_minutes",
       "overtime_hours_per_week", "fl_overtime_hours_per_week", "business_travel_days_per_year", "training_hours",
       "manager_support_score", "fl_manager_support_score", "burnout_score", "fl_burnout_score",
       "engagement_score", "fl_engagement_score", "work_life_balance_score", "fl_work_life_balance_score",
       "performance_rating", "last_review_score", "fl_last_review_score", "perceived_ai_job_risk",
       "fl_perceived_ai_job_risk", "gender", "marital_status", "education_level", "department", "job_role",
       "work_mode", "uses_ai_tools_at_work"]
rm1 = {"run_tag": "RM1", "learner": "realmlp", "te_cols": TE1}
rm2 = {**rm1, "run_tag": "RM2", "fe_floor_cat_cols": NUM}
rm3 = {**rm2, "run_tag": "RM3", "te_cols": TEP}
cfgs = {"RM1": rm1, "RM1s": {**rm1, "run_tag": "RM1s", "model_seed": 1}, "RM2": rm2, "RM3": rm3,
        "RM5": {**rm3, "run_tag": "RM5", "fe_int_flags": True}}
import sys; sys.path.insert(0, "src")
from pipeline import DEFAULTS
cfgs["RM6"] = {**rm3, "run_tag": "RM6", "realmlp_params": {**DEFAULTS["realmlp_params"], "n_ens": 16}}
for k, v in cfgs.items():
    json.dump(v, open(f"{C}/{k}.json", "w"))
P

say "gpu3 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
N="PRE-REGISTERED README 2026-12-09 (b)."
D1s="RM1s: RM1 at model_seed 1 (RealMLP seed noise), Kaggle T4"
N1s="$N HYPOTHESIS none: the yardstick. RM1s - RM1 is RealMLP's seed noise; every RM ladder step is read against it. PREDICT |diff| <= 0.0001."
D2="RM2: RM1 + floor(v) of the 20 numerics as categoricals (public RealMLP's _cat_ columns), Kaggle T4"
N2="$N HYPOTHESIS the integer part as a category gives a smooth net the GReaT staircase step directly. PREDICT +0.0001-0.0003 over RM1. GATE Gate 1 vs RM1, then Gate 2."
D3="RM3: RM2 with the public notebook's te_cols (floor categoricals TE'd, raw TE dropped for 4 tenure/hike columns), Kaggle T4"
N3="$N HYPOTHESIS RM3 = the public RealMLP minus its income 400-bin, so it should reach its 0.836801. PREDICT 0.8366-0.8369. GATE Gate 2 ADD > 2 SD (the public OOF's ADD +0.000176)."
D5="RM5: RM3 + fe_int_flags (11 is-whole-number flags + n_int), Kaggle T4"
N5="$N HYPOTHESIS the row-level integer count (residual z 6.7 on L3TEI) is a generator trace RealMLP can't build. PREDICT +0.0000-0.0002 over RM3. GATE Gate 1 vs RM3, Gate 2."
D6="RM6: RM3 with n_ens 16 (was 8), Kaggle T4"
N6="$N HYPOTHESIS RealMLP's internal ensemble is under-sized at 8. PREDICT +0.0000-0.0001 over RM3 (null likely). GATE Gate 1 vs RM3."
launch RM1s "$D1s" "$N1s" "$C/RM1.json"
launch RM2 "$D2" "$N2" "$C/RM1.json"
sleep 300; wait_done rm1s rm2
adopt RM1s "$D1s" "$N1s" "$C/RM1.json"
adopt RM2 "$D2" "$N2" "$C/RM1.json"
launch RM3 "$D3" "$N3" "$C/RM2.json"
launch RM5 "$D5" "$N5" "$C/RM3.json"
sleep 300; wait_done rm3 rm5
adopt RM3 "$D3" "$N3" "$C/RM2.json"
adopt RM5 "$D5" "$N5" "$C/RM3.json"
launch RM6 "$D6" "$N6" "$C/RM3.json"
sleep 300; wait_done rm6
adopt RM6 "$D6" "$N6" "$C/RM3.json"

CANDS=""; for t in RM1s RM2 RM3 RM5 RM6; do have $t && CANDS="$CANDS $t"; done
say "Gate 2:$CANDS"
python scripts/blend.py gate2 --pool TE1 TF1 --cand $CANDS 2>&1 | grep -v outdated | tee /tmp/p2b_gate2.txt | tail -8
LEGS=$(CANDS="$CANDS" python - <<'Q'
import os
cands = os.environ["CANDS"].split()
best = None
for line in open("/tmp/p2b_gate2.txt"):
    f = line.split()
    if len(f) == 7 and f[0] in cands and float(f[2]) > 2 * float(f[3]):
        if best is None or float(f[2]) > best[1]:
            best = (f[0], float(f[2]))
print(best[0] if best else "")
Q
)
if [ -n "$LEGS" ]; then
  say "B6: TE1 TF1 + $LEGS (the RM leg with the largest passing ADD; RM legs are near-copies, so one)"
  python scripts/blend.py stack TE1 TF1 $LEGS --C 0.01 --write B6 \
    --description "B6: nested L2 logit stack of TE1 + TF1 + $LEGS (best Gate-2 RM leg), C 0.01" 2>&1 | grep -v outdated | tail -4
else
  say "no RM leg passed Gate 2: B6 not built"
fi
say "GPU3_DONE"
