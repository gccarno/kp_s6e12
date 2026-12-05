#!/usr/bin/env bash
# GPU week Dec 5-11 (README 2026-12-05 c). Quota reset Sat Dec 5 (settings page 0:00 / 30 h at 18:45Z).
#   slot A: TP1  TabPFN on the raw columns, all 5 folds in one kernel (~8.5 T4-h; S6E11 Z1 7.5 h at 700k rows)
#   slot B: TDR  compact distilgpt2 replica on the original rows, then TD1f0..f4 one at a time (~2.5 h each),
#           merged -> TD1. Same recipe as TF1 with backbone distilgpt2.
# Runs on oci-free in tmux. Pushes the code dataset from the VM at the VM's HEAD; the sha keeper
# re-pushes after the nightly vm_sync only when none of these kernels is QUEUED.
#   tmux new -d -s gpu 'bash scripts/vm_dec05_gpu.sh 2>&1 | tee -a logs/vm_dec05_gpu.log'
#   tmux new -d -s sha 'bash scripts/vm_sha_keeper.sh gpu "tp1 tdr td1f0 td1f1 td1f2 td1f3 td1f4" 2>&1 | tee -a logs/sha_keeper.log'
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/td1cfg; mkdir -p "$C"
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
launch() {  # tag, projected hours, description, notes, [diff-vs file]
  local dv=(); [ -n "${5:-}" ] && dv=(--diff-vs "$5")
  python scripts/collect_run.py --cfg "$C/$1.json" "${dv[@]}" --launch-only \
    --accelerator NvidiaTeslaT4 --projected-hours "$2" --description "$3" --notes "$4" 2>&1 | grep -v outdated | tail -3
}
adopt() {   # tag, description, notes, [diff-vs file]
  local dv=(); [ -n "${4:-}" ] && dv=(--diff-vs "$4")
  python scripts/collect_run.py --adopt --cfg "$C/$1.json" "${dv[@]}" \
    --description "$2" --notes "$3" 2>&1 | grep -v outdated | cut -c1-300 | tail -4
}

python - <<'P'
import json
C = ".kaggle_output/td1cfg"
json.dump({"run_tag": "TP1", "learner": "tabpfn"}, open(f"{C}/TP1.json", "w"))
json.dump({"run_tag": "A0"}, open(f"{C}/A0.json", "w"))
base = {"mode": "text_first", "backbone": "distilgpt2", "compact": True, "replica_mode": "anywhere"}
tdr = {"run_tag": "TDR", "learner": "llm", "only_folds": [0],
       "llm_params": {**base, "epochs": 1.0, "lr": 5e-5, "batch": 16, "pred_batch": 64, "n_orders": 8,
                      "replica_epochs": 30, "replica_rows": 20000, "replica_only": True,
                      "replica_save_epochs": 5}}
json.dump(tdr, open(f"{C}/TDR.json", "w"))
for k in range(5):
    f = {"run_tag": f"TD1f{k}", "learner": "llm", "only_folds": [k],
         "llm_params": {**base, "epochs": 3, "lr": 1e-4, "batch": 128, "pred_batch": 512,
                        "n_orders": 10, "test_orders": 4, "init_from": "s6e12-tdr",
                        "pos_oversample": 2}}
    json.dump(f, open(f"{C}/TD1f{k}.json", "w"))
print("configs written")
P

say "chain start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
N="PRE-REGISTERED README 2026-12-05 (c) (GPU week Dec 5-11)."
FN="PART of TD1 (merge_folds). $N GATE fold AUC >= 0.80 (health). NOSUBMIT"
fd() { echo "TD1f$1: target-first compact distilgpt2 (TF1 recipe, init TDR, pos_oversample 2), fold $1"; }
TPD="TP1: TabPFN 3.5 on the raw columns, full fold context"
TPN="$N HYPOTHESIS in-context learning is a different inductive bias from trees and from the LM. PREDICT solo 0.832-0.836. GATE Gate 2 ADD to {TE1, TF1}; solo reported, not gated."

launch TP1 8.5 "$TPD" "$TPN" "$C/A0.json"
launch TDR 1.0 "TDR: compact distilgpt2 replica on the 5,000 original rows, 30 epochs" "$N Seeds TD1's folds. NOSUBMIT"
sleep 120; wait_done tdr
adopt TDR "TDR: compact distilgpt2 replica on the 5,000 original rows, 30 epochs" "$N Seeds TD1's folds. NOSUBMIT"
for k in 0 1 2 3 4; do
  dv=""; [ "$k" != 0 ] && dv="$C/TD1f0.json"
  launch TD1f$k 3.0 "$(fd $k)" "$FN" $dv
  sleep 120; wait_done td1f$k
  adopt TD1f$k "$(fd $k)" "$FN" $dv
  if [ "$k" = 1 ] && [ "$(status tp1)" != RUNNING ] && [ "$(status tp1)" != QUEUED ] && [ ! -f .kaggle_output/tp1_adopted ]; then
    adopt TP1 "$TPD" "$TPN" "$C/A0.json" && touch .kaggle_output/tp1_adopted
  fi
done
if [ ! -f .kaggle_output/tp1_adopted ]; then
  wait_done tp1; adopt TP1 "$TPD" "$TPN" "$C/A0.json" && touch .kaggle_output/tp1_adopted
fi
python scripts/merge_folds.py --tag TD1 --parts TD1f0 TD1f1 TD1f2 TD1f3 TD1f4 \
  --description "TD1: target-first compact distilgpt2 LM, 5 folds merged" \
  --notes "$N HYPOTHESIS a second LM backbone reads the rows differently from TF1. PREDICT OOF 0.834-0.8365 solo (below TF1). GATE Gate 2 ADD to {TE1, TF1}." 2>&1 | tail -6
python scripts/submit_scheduler.py enqueue TP1 TD1 2>&1 | grep -v outdated
say "CHAIN_DONE"
