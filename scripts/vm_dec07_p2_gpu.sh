#!/usr/bin/env bash
# Phase 2 (a) GPU part (README Phase 2, pre-registered): RM1 + TF4f0 at once on Kaggle T4, then RM0.
# Runs on oci-free in tmux; vm_dec07_p2_cpu.sh waits for RM1/RM0 before B6.
#   tmux new -d -s gpu2 'bash scripts/vm_dec07_p2_gpu.sh 2>&1 | tee -a logs/vm_dec07_p2_gpu.log'
# Sha hazard: this script pushes the code dataset once at start. Nothing else pushes code until GPU2_DONE.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/p2acfg; mkdir -p "$C"
ts() { date -u +%H:%MZ; }
say() { echo "[$(ts)] $*"; }
status() { kaggle kernels status "gcarno/s6e12-$1" 2>&1 | grep -oE 'Status\.[A-Z_]+' | cut -d. -f2; }
wait_done() {
  for k in "$@"; do
    while :; do
      s=$(status "$k")
      case "$s" in RUNNING|QUEUED|"") sleep 300 ;; *) say "$k finished: $s"; break ;; esac
    done
  done
}
launch() {  # tag, projected hours, description, notes, diff-vs file
  python scripts/collect_run.py --cfg "$C/$1.json" --diff-vs "$5" --launch-only \
    --accelerator NvidiaTeslaT4 --projected-hours "$2" --description "$3" --notes "$4" 2>&1 | grep -v outdated | tail -3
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
C = ".kaggle_output/p2acfg"
TE = ["age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct", "years_at_company",
      "total_working_years", "years_since_promotion", "num_prior_companies", "commute_minutes",
      "overtime_hours_per_week", "business_travel_days_per_year", "training_hours", "manager_support_score",
      "burnout_score", "engagement_score", "work_life_balance_score", "performance_rating", "last_review_score",
      "perceived_ai_job_risk", "uses_ai_tools_at_work", "gender", "marital_status", "education_level",
      "department", "job_role", "work_mode"]
json.dump({"run_tag": "M0", "learner": "mlp"}, open(f"{C}/M0.json", "w"))
json.dump({"run_tag": "RM0", "learner": "realmlp"}, open(f"{C}/RM0.json", "w"))
json.dump({"run_tag": "RM1", "learner": "realmlp", "te_cols": TE}, open(f"{C}/RM1.json", "w"))
# TF1f0's archived llm_params (f881e1e6), verbatim; TF4f0 changes epochs (+ save_weights, output-neutral).
llm = {"mode": "text_first", "backbone": "gpt2", "epochs": 3, "lr": 1e-4, "batch": 128, "pred_batch": 512,
       "n_orders": 10, "init_from": "s6e12-tfr", "test_orders": 4, "pos_oversample": 2, "compact": True}
json.dump({"run_tag": "TF1f0", "learner": "llm", "only_folds": [0], "llm_params": llm}, open(f"{C}/TF1f0.json", "w"))
json.dump({"run_tag": "TF4f0", "learner": "llm", "only_folds": [0],
           "llm_params": {**llm, "epochs": 4, "save_weights": True}}, open(f"{C}/TF4f0.json", "w"))
P

say "gpu2 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
N="PRE-REGISTERED README Phase 2 (a)."
RM1D="RM1: RealMLP-TD (pytabkit, public recipe) + per-fold TE of all 27 columns, Kaggle T4"
RM1N="$N HYPOTHESIS the all-column TE view is what the public RealMLP adds (its OOF: ADD +0.000176, 7 SD). PREDICT solo 0.8360-0.8370, +0.0003-0.0010 over RM0. GATE Gate 2 ADD to {TE1, TF1} > 2 SD."
RM0D="RM0: RealMLP-TD (pytabkit, public recipe) on the raw columns, Kaggle T4"
RM0N="$N HYPOTHESIS RealMLP's input pipeline beats our MLP's. PREDICT 0.834-0.836 (M0 0.832705). GATE Gate 1 vs M0, Gate 2."
TF4D="TF4f0: TF1f0 recipe at 4 epochs (weights saved), fold 0, Kaggle T4"
TF4N="$N HYPOTHESIS TF1 stopped before converging. PREDICT fold-0 AUC >= TF1f0 0.836789 + 0.0003. GATE pass -> folds 1-4 in GPU week Dec 12-18."
launch RM1 1.5 "$RM1D" "$RM1N" "$C/RM0.json"
launch TF4f0 6.0 "$TF4D" "$TF4N" "$C/TF1f0.json"
sleep 300; wait_done rm1
adopt RM1 "$RM1D" "$RM1N" "$C/RM0.json"
launch RM0 1.5 "$RM0D" "$RM0N" "$C/M0.json"
sleep 300; wait_done rm0
adopt RM0 "$RM0D" "$RM0N" "$C/M0.json"
wait_done tf4f0
adopt TF4f0 "$TF4D" "$TF4N" "$C/TF1f0.json"
say "GPU2_DONE"
