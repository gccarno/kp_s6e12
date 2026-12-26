#!/usr/bin/env bash
# The last 20 slots, Dec 28-31 (README 2026-12-26 b). Leg lists: scripts/final_week_pools.py.
# Built and queued in slot order; re-runnable (a tag already in runs.csv is only re-queued).
# None of these replaces a final without > 2 SE, >= 0.000044 over FB1p AND the user's OK.
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh > /dev/null || { echo "VM_SYNC FAILED"; exit 1; }
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
col() { python -c "import csv; print([r['$2'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])" 2>/dev/null; }
cmp() { say "$2 vs $1"; python scripts/compare_oof.py "$(col "$1" preds_dir)"/oof_proba_*.csv "$(col "$2" preds_dir)"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|paired SE"; }
q() {
  local o; o=$(col "$1" final_oof_auc)
  [ -n "$o" ] || { say "FAILED $1: no run, not queued"; return; }
  if python -c "import sys; sys.exit(0 if float('$o') < 0.83876 else 1)"; then
    python scripts/submit_scheduler.py enqueue "$1" 2>&1 | grep -v outdated
  else say "$1 OOF $o over the leak line: NOT queued"; fi
}
N="Phase 4 (README 2026-12-26 b)."
# run KIND TAG TWIN C WHAT PREDICT [legs for mean]
run() {
  local kind=$1 tag=$2 twin=$3 C=$4 what=$5 pred=$6; shift 6
  if [ -z "$(col "$tag" run_id)" ]; then
    local legs="$*"; [ "$kind" = mean ] || legs=$(python scripts/final_week_pools.py "$tag")
    say "$tag: $kind of $(echo $legs | wc -w) legs"
    case $kind in
      stack) python scripts/blend.py stack $legs --C "$C" --write "$tag" \
               --description "$tag: $what, nested L2 logit stack C $C" --notes "$N PREDICT $pred vs $twin." ;;
      climb) python scripts/blend.py climb $legs --max-steps 40 --write "$tag" \
               --description "$tag: $what" --notes "$N PREDICT $pred vs $twin." ;;
      mean)  python scripts/blend.py write $legs --tag "$tag" \
               --description "$tag: $what" --notes "$N PREDICT $pred vs $twin." ;;
    esac 2>&1 | grep -E "^nested|->|rror|fold [0-9]:"
  fi
  [ -n "$(col "$tag" run_id)" ] && cmp "$twin" "$tag"
  q "$tag"
}
# Dec 28
run stack FBln FB1p 0.01 "lean pool: ours + generative + GLM + amanatar trees" "-0.00002..-0.00008"
run stack FBlx FBln 0.01 "lean pool without amanatar's trees" "-0.00005..-0.00013"
run stack FAam B13 0.01 "B13 legs + amanatar's 11 trees" "+0.00005..+0.0002"
run stack FAot B13 0.01 "B13 legs + the other 35 plain-named trees" "+0.00003..+0.00015"
run stack FBw2 FB1p 0.01 "FB1p + 10 wave-2 verified members" "0..+0.00004"
# Dec 29
run stack FAgn B13 0.01 "B13 legs + 31 public generative models" "+0.0002..+0.0004"
run stack FAfo B13 0.01 "B13 legs + 15 fixed-order generative models" "+0.00015..+0.0003"
run stack FAro B13 0.01 "B13 legs + the 16 other generative models" "+0.0001..+0.0003"
run stack FAgl B13 0.01 "B13 legs + 16 public GLM/GAM models" "+0.0001..+0.00025"
run stack FAgb B13 0.01 "B13 legs + 20 GLM-started boosters" "+0.0001..+0.00025"
# Dec 30
run stack FBc3 FB1p 0.003 "FB1p at stronger L2" "-0.00004..+0.00001"
run stack FBc30 FB1p 0.03 "FB1p at weaker L2" "-0.00001..+0.00003"
run stack FBh1 FB1p 0.01 "ours + random half 1 of the public legs" "-0.00004..-0.00015"
run stack FBh2 FB1p 0.01 "ours + random half 2 of the public legs" "-0.00004..-0.00015"
run mean FBhm FB1p - "rank-mean of the two half-pool stacks" "-0.00002..-0.00008" FBh1 FBh2
# Dec 31
run stack FAnn B13 0.01 "B13 legs + 24 public nets" "+0.00003..+0.00012"
run stack FBtf FB1p 0.01 "FB1p minus our TF1" "-0.00001..-0.00005"
run stack FBor FB1p 0.01 "FB1p minus our RealMLP and TabM legs" "-0.00003..+0.00001"
run mean FBav FB1p - "rank-mean of the two finals (B13, FB1p)" "-0.00005..-0.00015" B13 FB1p
run climb FBcl FBln - "Caruana selection on the lean pool" "-0.00002..-0.0001"
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | sed -n 1,32p
say FINAL_WEEK_DONE
