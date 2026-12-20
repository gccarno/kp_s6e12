#!/usr/bin/env bash
# Dec 20, Phase 4: import the audited public members (tiers A + B, public_tiers.py) and build the
# pre-registered Final B candidates (README 2026-12-20 b):
#   FB1 = B13's 15 legs + tier A (fold-verified) members, nested L2 logit stack C 0.01
#   FB2 = tier A members only (what our legs add = FB1 - FB2)
#   FB3 = FB1 + tier B (unverified alignment): the alignment twin
# Not enqueued here: the laptop reads the deltas (leak check: FB1 - B13 > 0.0015) first.
set -u
cd /data/kp_s6e12
rm -f scripts/public_tiers.py          # untracked copy from Dec 20; the tracked one arrives by pull
bash scripts/vm_sync.sh || exit 1
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
se() { say "$1 vs B13"; python scripts/compare_oof.py "$(pdir B13)"/oof_proba_*.csv "$(pdir "$1")"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|SE"; }
L13="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"

say "import tiers A+B"
python scripts/public_lib.py import --no-ledger 2>&1 | grep -v outdated | tail -3
git checkout -q -- experiments/ledger.csv 2>/dev/null || true
TA=$(python -c "import pandas as pd; m=pd.read_csv('experiments/public_manifest.csv'); print(' '.join(m[m.tier=='A'].tag))")
TB=$(python -c "import pandas as pd; m=pd.read_csv('experiments/public_manifest.csv'); print(' '.join(m[m.tier=='B'].tag))")
say "tier A $(echo $TA | wc -w), tier B $(echo $TB | wc -w)"

st() {  # tag legs... ; description/notes via env D/N
  local tag=$1; shift
  say "$tag: $# legs"
  python scripts/blend.py stack "$@" --C 0.01 --write "$tag" \
    --description "$D" --notes "$N" 2>&1 | grep -E "nested|->"
  se "$tag"
}
D="FB1: B13's 15 legs + fold-verified public members (tier A), nested L2 logit stack C 0.01" \
N="NOSUBMIT until the laptop reads the leak check. HYPOTHESIS public breadth adds +0.0003..+0.0008 OOF over B13. MECHANISM the public top is pool breadth (Step 1b). GATE Final B if > 2 paired SE and >= 0.000044; > 0.0015 = suspected leak, audit first. Phase 4" \
st FB1 $L13 $TA
D="FB2: fold-verified public members only (tier A), nested L2 logit stack C 0.01" \
N="NOSUBMIT until read. DIAGNOSTIC: FB1 - FB2 = what our 15 legs add on top of the public pool. Phase 4" \
st FB2 $TA
D="FB3: FB1 + unverified-alignment public members (tier B), nested L2 logit stack C 0.01" \
N="NOSUBMIT until read. ALIGNMENT TWIN of FB1. Pred within +-0.0001 of FB1; a gain above the 0.000044 floor reads as fold leakage, not signal. Phase 4" \
st FB3 $L13 $TA $TB
python scripts/submit_scheduler.py list 2>&1 | grep -A6 "run order" | tail -6
say FB_DONE
