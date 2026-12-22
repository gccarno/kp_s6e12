#!/usr/bin/env bash
# Dec 22, Phase 4 wave 2 (README 2026-12-22 b): normalise -> audit -> tiers -> import, then
#   FB6 = B13's 15 legs + tier A of waves 1+2 (the FB1 recipe on the wider pool)
#   FB9 = FB6 + tier B of waves 1+2 (the alignment twin, as FB3 was for FB1)
# Queued for Dec 23 only if FB6 passes the leak line (OOF < B13 + 0.0015 = 0.83876).
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh || exit 1
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
cmp() { say "$2 vs $1"; python scripts/compare_oof.py "$(pdir "$1")"/oof_proba_*.csv "$(pdir "$2")"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|SE"; }
L13="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"
free -g | head -2

say "normalise"
python scripts/public_normalize.py 2>&1 | grep -v outdated
cp experiments/public_manifest.csv logs/public_manifest_wave1.csv
say "audit (waves 1+2)"
python scripts/public_lib.py audit 2>&1 | grep -v outdated | tail -3
say "tiers"
python scripts/public_tiers.py 2>&1 | grep -v outdated
say "import"
python scripts/public_lib.py import --no-ledger 2>&1 | grep -v outdated | tail -3
git checkout -q -- experiments/ledger.csv 2>/dev/null || true
tier() { python -c "import pandas as pd; m=pd.read_csv('experiments/public_manifest.csv'); print(' '.join(m[m.tier.isin(list('$1'))].tag))"; }
TA=$(tier A); TAB=$(tier AB)
say "tier A $(echo $TA | wc -w), tier A+B $(echo $TAB | wc -w)"

st() {  # tag "what" notes legs...
  local tag=$1 what=$2 notes=$3; shift 3
  say "$tag: $# legs"
  python scripts/blend.py stack "$@" --C 0.01 --write "$tag" \
    --description "$tag: $what, nested L2 logit stack C 0.01" --notes "$notes Phase 4 (README 2026-12-22 b)" \
    2>&1 | grep -E "nested|->|Error|error"
  cmp FB1 "$tag"; cmp B13 "$tag"
}
st FB6 "B13's 15 legs + tier A of public waves 1+2" \
  "HYPOTHESIS wave 2 adds breadth: +0.00005..+0.0002 vs FB1. GATE Final B cand. if > 2 SE and >= 0.000044 over FB1; FB6 - B13 > 0.0015 = suspected leak, held." \
  $L13 $TA
st FB9 "FB6 + tier B of public waves 1+2" \
  "ALIGNMENT TWIN of FB6. Pred within +-0.0001 of FB6; a gain above 0.000044 reads as fold leakage, not signal." \
  $L13 $TAB

OOF6=$(python -c "import csv; print([r['final_oof_auc'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='FB6'][-1])")
if python -c "import sys; sys.exit(0 if float('$OOF6') < 0.83876 else 1)"; then
  python scripts/submit_scheduler.py remove B24 RM5e4b 2>&1 | grep -v outdated
  python scripts/submit_scheduler.py enqueue FB6 FB9 B24 RM5e4b 2>&1 | grep -v outdated
else
  say "FB6 OOF $OOF6 is over the leak line: NOT queued; audit first"
fi
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | sed -n 1,14p
say WAVE2_FB_DONE
