#!/usr/bin/env bash
# Dec 19: two cheap CPU stacks to bank Saturday's 2 open auto-fill slots (not enqueued, so the
# gpu12 explicit queue B20 B21 TF1b TF1s1 B23 still goes first). No vm_sync: gpu12 wave 2 must
# keep launching TF1s1f4 at the HEAD its code dataset was pushed at (kernel sha hazard).
set -u
cd /data/kp_s6e12
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
L13="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"
L17="${L13/TM1/TMb}"
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
se() { python scripts/compare_oof.py "$(pdir B13)"/oof_proba_*.csv "$(pdir "$1")"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|SE"; }

say "B24: B17 with RM5e4b in place of RM5e4 (both seed bags)"
python scripts/blend.py stack ${L17/RM5e4 /RM5e4b } --C 0.01 --write B24 \
  --description "B24: B13 with both seed bags (TMb for TM1, RM5e4b for RM5e4); nested L2 logit stack C 0.01" \
  --notes "HYPOTHESIS both bags together tie B13 (B17 +0.000002, B23 -0.000023). MECHANISM bags of interchangeable legs reshuffle weight. GATE replaces B13 only if delta > 2 paired SE and >= 0.000044. Twin B17 (one leg: RM5e4->RM5e4b). Saturday auto-fill bank" 2>&1 | grep -E "nested|->"
say "B24 vs B13"; se B24

say "B25: B13 plus TM1s1 as a 16th leg"
python scripts/blend.py stack $L13 TM1s1 --C 0.01 --write B25 \
  --description "B25: B13 plus TM1s1 as a separate 16th leg (stack weighs the TabM seeds itself); nested L2 logit stack C 0.01" \
  --notes "HYPOTHESIS tie with B13 (pred within +-0.00003). MECHANISM TM1s1 passed Gate 2 alone (2.8 SD) but as a seed of TM1 it should only split TM1's weight. GATE replaces B13 only if delta > 2 paired SE and >= 0.000044. Twin B13 (one leg added). Saturday auto-fill bank" 2>&1 | grep -E "nested|->"
say "B25 vs B13"; se B25
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | tail -8
say B24B25_DONE
