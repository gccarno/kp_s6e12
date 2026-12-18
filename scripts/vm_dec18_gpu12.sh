#!/usr/bin/env bash
# gpu12 (README 2026-12-18 (c), pre-registered): Saturday's slots.
#   wave 1 (now, this GPU week's last ~12.5 h): RM5e4s1 (~11 min) + TF1s1f0, then TF1s1f1
#     -> RM5e4b (rank-mean), B23 (B13 with RM5e4b) as early insurance
#   wave 2 (after the Dec 19 00:00 UTC GPU reset): re-push code, TF1s1f2 + f3, then f4
#     -> merge TF1s1, TF1b (rank-mean TF1+TF1s1), B20 (B13 with TF1b), B21 (B13 with TF1b + RM5e4b)
#   then paired SE vs B13 and the Saturday queue: B20 B21 TF1b TF1s1 B23.
# Run from an untracked copy so the 23:15Z vm_sync can't rewrite this file mid-run:
#   cp scripts/vm_dec18_gpu12.sh .kaggle_output/ && tmux new -d -s gpu12 'bash .kaggle_output/vm_dec18_gpu12.sh 2>&1 | tee -a logs/vm_dec18_gpu12.log'
# Sha hazard: code is pushed at start and again before wave 2, when none of our kernels is QUEUED.
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/gpu12cfg; mkdir -p "$C"
say() { echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
status() { kaggle kernels status "gcarno/s6e12-$1" 2>&1 | grep -oE 'Status\.[A-Z_]+' | cut -d. -f2; }
wait_done() {
  for k in "$@"; do
    while :; do
      s=$(status "$k")
      case "$s" in RUNNING|QUEUED|"") sleep 300 ;; *) say "$k finished: $s"; break ;; esac
    done
  done
}
have() { python -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$1' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)"; }
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
launch() {  # tag desc notes
  python scripts/collect_run.py --cfg "$C/$1.json" --diff-vs "$C/$1.base.json" --launch-only \
    --accelerator NvidiaTeslaT4 --projected-hours 5 --description "$2" --notes "$3" 2>&1 | grep -v outdated | tail -2
}
adopt() {   # tag desc notes
  for i in 1 2 3 4 5 6; do
    have "$1" && return 0
    python scripts/collect_run.py --adopt --cfg "$C/$1.json" --diff-vs "$C/$1.base.json" \
      --description "$2" --notes "$3" 2>&1 | grep -v outdated | grep -E "OOF|Appended|Error|mismatch" | cut -c1-200
    have "$1" && return 0
    say "$1 adopt try $i failed; retry in 5 min"; sleep 300
  done
  say "$1 ADOPT FAILED"; return 1
}
se() {  # paired SE of each tag vs B13
  local a; a=$(pdir B13)
  for t in "$@"; do
    have "$t" || continue
    say "$t vs B13"
    python scripts/compare_oof.py "$a"/oof_proba_*.csv "$(pdir "$t")"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|SE"
  done
}

python - <<'PY'
import csv, json
rows = {r["run_tag"]: r for r in csv.DictReader(open("experiments/runs.csv"))}
C = ".kaggle_output/gpu12cfg"
def mk(src, tag):
    c = json.load(open(rows[src]["preds_dir"] + "/cfg.json"))
    json.dump(c, open(f"{C}/{tag}.base.json", "w"))
    c = dict(c, run_tag=tag, model_seed=1)
    json.dump(c, open(f"{C}/{tag}.json", "w"))
mk("RM5e4", "RM5e4s1")
for k in range(5):
    mk(f"TF1f{k}", f"TF1s1f{k}")
print("configs written")
PY

L13="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"
N="PRE-REGISTERED README 2026-12-18 (c) (gpu12)."
NRM="$N HYPOTHESIS RM5e4 (stack weight +0.189) carries some seed noise. PREDICT RM5e4s1 within +-0.0002 of 0.836704; RM5e4b +0.00002..+0.00010 over RM5e4; B23 +0..+0.00003 vs B13 (tie). Extra / Saturday insurance."
NTF="$N HYPOTHESIS TF1's fold spread (0.0012) is fit noise; as the stack's largest-weight leg (+0.297), halving it should show in the stack. MECHANISM averaging two independently seeded fine-tunes keeps the shared signal and halves seed-specific variance. PREDICT TF1s1 within +-0.0003 of 0.836653; TF1b +0.0002..+0.0005 over TF1; B20 +0.00003..+0.00010 vs B13. GATE B20/B21 delta > 2 paired SE and >= 0.000044 -> replaces B13 as Final A; else tie, B13 stays."
NP="PART of TF1s1 (merge_folds). $N GATE fold AUC >= 0.80 (health). NOSUBMIT"
fd() { echo "TF1s1f$1: TF1f$1 (target-first compact GPT-2, init TFR) at model_seed 1, fold $1, Kaggle T4"; }
DRM="RM5e4s1: RM5e4 (RealMLP, 4 epochs) at model_seed 1, Kaggle T4"

say "gpu12 start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
launch RM5e4s1 "$DRM" "$NRM"
launch TF1s1f0 "$(fd 0)" "$NP"
sleep 300; wait_done rm5e4s1
adopt RM5e4s1 "$DRM" "$NRM"
launch TF1s1f1 "$(fd 1)" "$NP"
if have RM5e4s1; then
  python scripts/blend.py write RM5e4 RM5e4s1 --tag RM5e4b \
    --description "RM5e4b: rank-mean of RM5e4 + RM5e4s1 (RealMLP 4-epoch 2-seed bag)" --notes "$NRM" 2>&1 | grep -v outdated | tail -2
  python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand RM5e4s1 RM5e4b 2>&1 | grep -v outdated | tail -4
  python scripts/blend.py stack ${L13/RM5e4 /RM5e4b } --C 0.01 --write B23 \
    --description "B23: B13 with RM5e4b (2-seed bag) in place of RM5e4; nested L2 logit, C 0.01" \
    --notes "$NRM" 2>&1 | grep -v outdated | tail -3
  se B23
fi
say "WAVE1_LAUNCHED (TF1s1f0, TF1s1f1 running)"
wait_done tf1s1f0 tf1s1f1
adopt TF1s1f0 "$(fd 0)" "$NP"
adopt TF1s1f1 "$(fd 1)" "$NP"

# wave 2: this week's quota is spent; start after the 00:00 UTC reset
until [ "$(date -u +%Y%m%d%H%M)" -ge 202612190005 ]; do sleep 300; done
bash scripts/vm_sync.sh || say "vm_sync failed; continuing at $(git rev-parse --short HEAD)"
say "wave 2 at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
launch TF1s1f2 "$(fd 2)" "$NP"
launch TF1s1f3 "$(fd 3)" "$NP"
sleep 300; wait_done tf1s1f2
launch TF1s1f4 "$(fd 4)" "$NP"
adopt TF1s1f2 "$(fd 2)" "$NP"
wait_done tf1s1f3; adopt TF1s1f3 "$(fd 3)" "$NP"
wait_done tf1s1f4; adopt TF1s1f4 "$(fd 4)" "$NP"

if have TF1s1f0 && have TF1s1f1 && have TF1s1f2 && have TF1s1f3 && have TF1s1f4; then
  python scripts/merge_folds.py --tag TF1s1 --parts TF1s1f0 TF1s1f1 TF1s1f2 TF1s1f3 TF1s1f4 \
    --description "TF1s1: TF1 (target-first compact GPT-2) at model_seed 1, 5 folds merged" \
    --notes "$NTF" 2>&1 | grep -v outdated | tail -3
  python scripts/blend.py write TF1 TF1s1 --tag TF1b \
    --description "TF1b: rank-mean of TF1 + TF1s1 (GPT-2 LM 2-seed bag)" --notes "$NTF" 2>&1 | grep -v outdated | tail -2
  python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand TF1s1 TF1b 2>&1 | grep -v outdated | tail -4
  python scripts/blend.py stack ${L13/TF1 /TF1b } --C 0.01 --write B20 \
    --description "B20: B13 with TF1b (2-seed bag) in place of TF1; nested L2 logit, C 0.01" \
    --notes "$NTF" 2>&1 | grep -v outdated | tail -3
  L21=${L13/TF1 /TF1b }
  python scripts/blend.py stack ${L21/RM5e4 /RM5e4b } --C 0.01 --write B21 \
    --description "B21: B13 with TF1b and RM5e4b in place of TF1 and RM5e4; nested L2 logit, C 0.01" \
    --notes "$NTF" 2>&1 | grep -v outdated | tail -3
  se B20 B21
  python scripts/submit_scheduler.py enqueue B20 B21 TF1b TF1s1 B23 2>&1 | grep -v outdated
else
  say "TF1s1 INCOMPLETE: Saturday falls back to RM5e4s1 RM5e4b B23 (+ cheap stacks at the fill guard)"
fi
python scripts/slot_lanes.py 2>&1 | grep -v outdated
say "GPU12_DONE"
