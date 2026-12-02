#!/usr/bin/env bash
# GPU W1 chain (README 2026-12-02, Phase 1 GPU track): the target-first LM, S6E11's TF2 recipe.
#   TFR  compact replica on the 5,000 original rows (30 epochs)   -> its output seeds every fold
#   TF1f0..f4  text_first compact GPT-2, init from TFR, 3 epochs, pos_oversample 2, one fold per kernel
#   merge -> TF1 (5-fold OOF/test pair). Two T4 kernels at a time.
# Runs on oci-free in tmux. Pushes the code dataset from the VM at the VM's HEAD, so DO NOT run
# push_code.py anywhere else until CHAIN_DONE (queued kernels assert the sha at start).
#   tmux new -d -s gpu 'bash scripts/vm_dec02_gpu.sh 2>&1 | tee -a logs/vm_dec02_gpu.log'
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/tf1cfg; mkdir -p "$C"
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
launch() {  # tag, projected hours, description, notes, [diff-vs tag]
  local dv=(); [ -n "${5:-}" ] && dv=(--diff-vs "$C/$5.json")
  python scripts/collect_run.py --cfg "$C/$1.json" "${dv[@]}" --launch-only \
    --accelerator NvidiaTeslaT4 --projected-hours "$2" --description "$3" --notes "$4" 2>&1 | grep -v outdated | tail -3
}
adopt() {   # tag, description, notes, [diff-vs tag]
  local dv=(); [ -n "${4:-}" ] && dv=(--diff-vs "$C/$4.json")
  python scripts/collect_run.py --adopt --cfg "$C/$1.json" "${dv[@]}" \
    --description "$2" --notes "$3" 2>&1 | grep -v outdated | cut -c1-300 | tail -4
}

python - <<'P'
import json
C = ".kaggle_output/tf1cfg"
base = {"mode": "text_first", "backbone": "gpt2", "compact": True, "replica_mode": "anywhere"}
tfr = {"run_tag": "TFR", "learner": "llm", "only_folds": [0],
       "llm_params": {**base, "epochs": 1.0, "lr": 5e-5, "batch": 16, "pred_batch": 64, "n_orders": 8,
                      "replica_epochs": 30, "replica_rows": 20000, "replica_only": True,
                      "replica_save_epochs": 5}}
json.dump(tfr, open(f"{C}/TFR.json", "w"))
for k in range(5):
    f = {"run_tag": f"TF1f{k}", "learner": "llm", "only_folds": [k],
         "llm_params": {**base, "epochs": 3, "lr": 1e-4, "batch": 128, "pred_batch": 512,
                        "n_orders": 10, "test_orders": 4, "init_from": "s6e12-tfr",
                        "pos_oversample": 2}}
    json.dump(f, open(f"{C}/TF1f{k}.json", "w"))
print("configs written")
P

say "chain start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
N="PRE-REGISTERED README 2026-12-02 (GPU W1)."
FN="PART of TF1 (merge_folds). $N GATE fold AUC >= 0.80 (health). NOSUBMIT"
fd() { echo "TF1f$1: target-first compact GPT-2 (TF2 recipe, init TFR, pos_oversample 2), fold $1"; }

launch TFR 1.0 "TFR: compact GPT-2 replica on the 5,000 original rows, 30 epochs" "$N Seeds TF1's folds. NOSUBMIT"
sleep 120; wait_done tfr
adopt TFR "TFR: compact GPT-2 replica on the 5,000 original rows, 30 epochs" "$N Seeds TF1's folds. NOSUBMIT"

launch TF1f0 4.5 "$(fd 0)" "$FN"
launch TF1f1 4.5 "$(fd 1)" "$FN" TF1f0
sleep 120; wait_done tf1f0 tf1f1
launch TF1f2 4.5 "$(fd 2)" "$FN" TF1f0
launch TF1f3 4.5 "$(fd 3)" "$FN" TF1f0
adopt TF1f0 "$(fd 0)" "$FN"
adopt TF1f1 "$(fd 1)" "$FN" TF1f0
sleep 120; wait_done tf1f2
launch TF1f4 4.5 "$(fd 4)" "$FN" TF1f0
wait_done tf1f3
adopt TF1f2 "$(fd 2)" "$FN" TF1f0
adopt TF1f3 "$(fd 3)" "$FN" TF1f0
sleep 120; wait_done tf1f4
adopt TF1f4 "$(fd 4)" "$FN" TF1f0

python scripts/merge_folds.py --tag TF1 --parts TF1f0 TF1f1 TF1f2 TF1f3 TF1f4 \
  --description "TF1: target-first compact GPT-2 LM, 5 folds merged" \
  --notes "$N PREDICT OOF 0.828-0.836 solo; rank corr with A0 <= 0.97. Banked as a calibration/family point." 2>&1 | tail -6
python scripts/submit_scheduler.py enqueue TF1 2>&1 | grep -v outdated
say "CHAIN_DONE"
