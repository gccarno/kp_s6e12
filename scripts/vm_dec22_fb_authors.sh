#!/usr/bin/env bash
# Dec 21 build for the Dec 22 + Dec 23 slots (README 2026-12-21):
#   Dec 22: FB1g/FB1t/FB1q/FB1s/FB1o = FB1 minus one author group inside the dariushafshar super-bank
#   Dec 23: FB7 (rank-logit twin), FB8 (FB1 + all our other full-data singles), FB1p (FB1 minus
#           areebbb + noir1112), then B24 RM5e4b as fillers
# Queue order = slot order: the first 5 go Dec 22, the next 5 roll to Dec 23.
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh || exit 1
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
cmp() { say "$2 vs $1"; python scripts/compare_oof.py "$(pdir "$1")"/oof_proba_*.csv "$(pdir "$2")"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|SE"; }
L13="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"
# tier-A tags with a pandas filter on the manifest (a = tier-A frame, au = super-bank author)
tA() {
  python -c "
import pandas as pd, sys
m = pd.read_csv('experiments/public_manifest.csv'); a = m[m.tier == 'A'].copy()
sb = a.dataset.str.contains('dariushafshar')
au = a.tag.str.replace('P_dariushafs_', '', regex=False).str.split('_').str[0].where(sb, '')
top = ['georgymamarin', 'dimitriostsiakoulias', 'qiuqiuh', 'sametsssx']
drop = {'all': a.tag == '', 'others': sb & ~au.isin(top),
        'prune': a.dataset.str.contains('areebbb|noir1112')}.get(sys.argv[1], au == sys.argv[1])
print(' '.join(a[~drop].tag))" "$1"
}
st() {  # tag "what" extra-args... ; legs come after "--"
  local tag=$1 what=$2; shift 2
  local extra=(); while [ "$1" != "--" ]; do extra+=("$1"); shift; done; shift
  say "$tag: $# legs ${extra[*]}"
  python scripts/blend.py stack "$@" --C 0.01 "${extra[@]}" --write "$tag" \
    --description "$tag: $what, nested L2 logit stack C 0.01" \
    --notes "$N Phase 4 (README 2026-12-21)" 2>&1 | grep -E "nested|->"
  cmp FB1 "$tag"; cmp B13 "$tag"
}
N="ABLATION of FB1: one super-bank author group removed; decomposes FB1d's -0.000311."
st FB1g "FB1 minus super-bank georgymamarin members" -- $L13 $(tA georgymamarin)
st FB1t "FB1 minus super-bank dimitriostsiakoulias members" -- $L13 $(tA dimitriostsiakoulias)
st FB1q "FB1 minus super-bank qiuqiuh members" -- $L13 $(tA qiuqiuh)
st FB1s "FB1 minus super-bank sametsssx members" -- $L13 $(tA sametsssx)
st FB1o "FB1 minus the other 67 super-bank members" -- $L13 $(tA others)
N="ROBUSTNESS TWIN of FB1: rank-logit inputs. Pred +-0.00003."
st FB7 "FB1 with rank-logit inputs" --rank-logit -- $L13 $(tA all)
OURS=$(python -c "
import pandas as pd
r = pd.read_csv('experiments/runs.csv'); L13 = set('$L13'.split())
s = r[(r.learner != 'blend') & (r.sample_frac == 1.0) & (r.final_oof_auc >= 0.835)
      & ~r.notes.fillna('').str.contains('PUBLIC') & ~r.run_tag.str.match(r'.*f\d$')
      & ~r.run_tag.isin(L13)]
print(' '.join(s.drop_duplicates('run_tag').run_tag))")
N="FB1 + all our other full-data singles. Final B cand. only if > 2 SE and >= 0.000044 over FB1."
st FB8 "FB1 + $(echo $OURS | wc -w) more singles of ours" -- $L13 $OURS $(tA all)
N="SIMPLER TWIN of FB1: drops the two zero-contributor banks. Pred +-0.00002."
st FB1p "FB1 minus areebbb + noir1112 banks" -- $L13 $(tA prune)
say BUILD_DONE
python scripts/submit_scheduler.py enqueue FB1g FB1t FB1q FB1s FB1o FB7 FB8 FB1p B24 RM5e4b 2>&1 | grep -v outdated
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | tail -12
say ENQUEUED_DONE
