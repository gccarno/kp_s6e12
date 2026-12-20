#!/usr/bin/env bash
# Dec 20 build, Monday Dec 21 slots (README 2026-12-20 d): FB1 source ablations + FB5 rank-mean twin.
#   FB1d/FB1a/FB1r/FB1n = FB1 minus one tier-A source dataset; FB5 = B13 15 legs + FPA (rank-mean of tier A).
# All carry NOSUBMIT so tonight's auto-fill skips them; the chain enqueues them at 00:05Z Dec 21.
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh || exit 1
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }
cmp() { say "$2 vs $1"; python scripts/compare_oof.py "$(pdir "$1")"/oof_proba_*.csv "$(pdir "$2")"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|SE"; }
L13="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"
tA() {  # tier-A tags, minus datasets whose name contains $1 (empty = all)
  python -c "import pandas as pd,sys; m=pd.read_csv('experiments/public_manifest.csv'); a=m[m.tier=='A']; x=sys.argv[1]; a=a[~a.dataset.str.contains(x)] if x else a; print(' '.join(a.tag))" "${1:-}"
}
st() {  # tag "what" legs...
  local tag=$1 what=$2; shift 2
  say "$tag: $# legs"
  python scripts/blend.py stack "$@" --C 0.01 --write "$tag" \
    --description "$tag: $what, nested L2 logit stack C 0.01" \
    --notes "NOSUBMIT (enqueued for Dec 21 by chain). $N Phase 4" 2>&1 | grep -E "nested|->"
  cmp FB1 "$tag"; cmp B13 "$tag"
}
N="ABLATION of FB1: marginal value of one source at fixed C (README 2026-12-20 d)."
st FB1d "FB1 minus dariushafshar super-bank" $L13 $(tA dariushafshar)
st FB1a "FB1 minus amanatar bank" $L13 $(tA amanatar)
st FB1r "FB1 minus areebbb bank" $L13 $(tA areebbb)
st FB1n "FB1 minus noir1112 bank" $L13 $(tA noir1112)

say "FPA: rank-mean of tier A"
python scripts/blend.py write $(tA) --tag FPA \
  --description "FPA: rank-mean of the 191 tier-A public members (component of FB5)" \
  --notes "NOSUBMIT PUBLIC component. Phase 4" 2>&1 | grep -E "\->"
N="TWIN of FB1: one rank-mean public leg instead of 191 weighted ones. Within 2 SE of FB1 = prefer FB5 (simpler)."
st FB5 "B13 15 legs + FPA (rank-mean of tier A)" $L13 FPA
say BUILD_DONE

# wait for tonight's 23:15Z scheduler, then queue Monday's five
sleep $(( $(date -ud "2026-12-21 00:05" +%s) - $(date +%s) ))
python scripts/submit_scheduler.py enqueue FB1d FB5 FB1r FB1a FB1n 2>&1 | grep -v outdated
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | tail -8
say ENQUEUED_DONE
