#!/usr/bin/env bash
# Dec 20: FB3 (alignment twin) with blend.py's no-cache path for wide pools, then the FB1 checks:
# FB1 vs FB2 (what our 15 legs add), FB3 vs FB1 (alignment), and FB1 test vs B13 test rank corr.
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh || exit 1
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
cmp() { say "$2 vs $1"; python scripts/compare_oof.py "$(pdir $1)"/oof_proba_*.csv "$(pdir $2)"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|SE"; }
L13="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"
TA=$(python -c "import pandas as pd; m=pd.read_csv('experiments/public_manifest.csv'); print(' '.join(m[m.tier=='A'].tag))")
TB=$(python -c "import pandas as pd; m=pd.read_csv('experiments/public_manifest.csv'); print(' '.join(m[m.tier=='B'].tag))")
cmp FB1 FB2
say "FB3: 320 legs"
python scripts/blend.py stack $L13 $TA $TB --C 0.01 --write FB3 \
  --description "FB3: FB1 + unverified-alignment public members (tier B), nested L2 logit stack C 0.01" \
  --notes "NOSUBMIT until read. ALIGNMENT TWIN of FB1. Pred within +-0.0001 of FB1; a gain above the 0.000044 floor reads as fold leakage, not signal. Phase 4" \
  2>&1 | grep -E "nested|->|rror"
cmp FB1 FB3
cmp B13 FB3
say "test-side sanity: rank corr of test predictions"
python - <<EOF
import pandas as pd, glob
from scipy.stats import spearmanr
def t(tag):
    import csv
    d=[r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']==tag][-1]
    return pd.read_csv(glob.glob(d+'/test_proba_*.csv')[0])['proba'].to_numpy(), pd.read_csv(glob.glob(d+'/oof_proba_*.csv')[0])['proba'].to_numpy()
b=t('B13')
for tag in ['FB1','FB2','FB3']:
    try: x=t(tag)
    except Exception as e: print(tag,'missing'); continue
    print(f"{tag}: rank corr with B13  test {spearmanr(x[0],b[0])[0]:.5f}  oof {spearmanr(x[1],b[1])[0]:.5f}")
EOF
say FB3_DONE
