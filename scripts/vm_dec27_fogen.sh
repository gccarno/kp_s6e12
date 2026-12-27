#!/usr/bin/env bash
# Our own fixed-order generative transformer (README 2026-12-27 b, pre-registered; user OK Dec 27).
#   1. fold 0 of FO1 (reference) and FO2 (label embedding at every step) on T4s: timing + health
#   2. winner's folds 1-4 in two kernels; merge -> FO1; per-token LLR regression -> FO1L
#   3. B26 = B13+FO1, B27 = B13+FO1+FO1L, FBfo = FB1p+FO1+FO1L; queue them after FAfo FAgn
# Stops itself if fold 0 is unhealthy (< 0.834) or a fold takes > 2.5 h.
set -u
cd /data/kp_s6e12
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/fogencfg; mkdir -p "$C"
say() { echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
status() { kaggle kernels status "gcarno/s6e12-$1" 2>&1 | grep -oE 'Status\.[A-Z_]+' | cut -d. -f2; }
wait_done() { local k s; for k in "$@"; do while :; do s=$(status "$k"); case "$s" in RUNNING|QUEUED|"") sleep 120 ;; *) say "$k finished: $s"; break ;; esac; done; done; }
col() { python -c "import csv; print([r['$2'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])" 2>/dev/null; }
N="PRE-REGISTERED README 2026-12-27 (b)."
NP="PART of FO1 (merge_folds). $N NOSUBMIT"
launch() { # tag hours desc
  [ -n "$(col "$1" run_id)" ] && return 0
  python scripts/collect_run.py --cfg "$C/$1.json" --launch-only --accelerator NvidiaTeslaT4 \
    --projected-hours "$2" --description "$3" --notes "$NP" 2>&1 | grep -v outdated | tail -2; }
adopt() { # tag desc
  local i
  for i in 1 2 3 4; do
    [ -n "$(col "$1" run_id)" ] && return 0
    python scripts/collect_run.py --adopt --cfg "$C/$1.json" --description "$2" --notes "$NP" 2>&1 | grep -v outdated | tail -25 | cut -c1-300
    [ -n "$(col "$1" run_id)" ] && return 0
    say "$1 adopt try $i failed"; sleep 120
  done
  say "FAILED: $1 not adopted"; return 1; }
cmp() { say "$2 vs $1"; python scripts/compare_oof.py "$(col "$1" preds_dir)"/oof_proba_*.csv "$(col "$2" preds_dir)"/oof_proba_*.csv --n-boot 200 2>&1 | grep -E "delta \(|paired SE"; }

python - "$C" <<'PY'
import json, sys
C = sys.argv[1]
w = lambda t, **k: json.dump({"run_tag": t, "learner": "fogen", **k}, open(f"{C}/{t}.json", "w"))
w("FO1f0", only_folds=[0])
w("FO2f0", only_folds=[0], fogen_params={"label_everywhere": True})
PY
say "fogen start at $(git rev-parse --short HEAD)"
python scripts/push_code.py 2>&1 | grep -v outdated | tail -2
launch FO1f0 3 "FO1f0: fixed-order generative transformer (4 orders, d192 x 4, 20 ep), fold 0, T4"
launch FO2f0 3 "FO2f0: FO1f0 with the label embedding at every step, fold 0, T4"
sleep 120; wait_done fo1f0 fo2f0
adopt FO1f0 "FO1f0: fixed-order generative transformer (4 orders, d192 x 4, 20 ep), fold 0, T4" || exit 1
adopt FO2f0 "FO2f0: FO1f0 with the label embedding at every step, fold 0, T4"
A1=$(col FO1f0 final_oof_auc); A2=$(col FO2f0 final_oof_auc); S=$(col FO1f0 notebook_runtime_sec)
say "FOLD0_READ FO1 $A1  FO2 ${A2:-none}  (TF1 fold 0 0.836789, fo10_mean 0.83677)  runtime ${S}s"
W=$(python - "$C" "$A1" "${A2:-0}" "$S" <<'PY'
import json, sys
C, a1, a2, s = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
if max(a1, a2) < 0.834: print("UNHEALTHY"); sys.exit()
if s > 2.5 * 3600: print("TOO_SLOW"); sys.exit()
v = 2 if a2 - a1 >= 0.0003 else 1
p = {"fogen_params": {"label_everywhere": True}} if v == 2 else {}
for t, f in (("FO1a", [1, 2]), ("FO1b", [3, 4])):
    json.dump({"run_tag": t, "learner": "fogen", "only_folds": f, **p}, open(f"{C}/{t}.json", "w"))
print(f"FO{v}f0")
PY
)
case "$W" in FO*) say "recipe: $W" ;; *) say "FAILED: stop rule $W"; exit 1 ;; esac
H=$(python -c "print(round(2.2*$S/3600, 1))")
launch FO1a "$H" "FO1a: $W recipe, folds 1-2, T4"
launch FO1b "$H" "FO1b: $W recipe, folds 3-4, T4"
sleep 120; wait_done fo1a fo1b
adopt FO1a "FO1a: $W recipe, folds 1-2, T4" || exit 1
adopt FO1b "FO1b: $W recipe, folds 3-4, T4" || exit 1

[ -n "$(col FO1 run_id)" ] || python scripts/merge_folds.py --tag FO1 --parts "$W" FO1a FO1b \
  --description "FO1: our fixed-order generative field-token transformer (4 orders), 5 folds" \
  --notes "$N PREDICT solo 0.8360..0.8370." 2>&1 | tail -2
[ -n "$(col FO1L run_id)" ] || python scripts/fo_field_leg.py FO1 --write FO1L \
  --description "FO1L: L2 logistic on FO1's 40 per-token LLRs + 4 order scores, nested, C 0.01" \
  --notes "$N PREDICT +0.0001..+0.0004 over FO1." 2>&1 | tail -8
L13="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"
FB1P=$(python -c "import sys; sys.path.insert(0,'scripts'); import final_week_pools as f; print(' '.join(f.legs_of('FB1p')))")
st() { local tag=$1 twin=$2 what=$3 pred=$4; shift 4
  [ -n "$(col "$tag" run_id)" ] || python scripts/blend.py stack "$@" --C 0.01 --write "$tag" \
    --description "$tag: $what, nested L2 logit stack C 0.01" --notes "$N PREDICT $pred vs $twin." 2>&1 | grep -E "^nested|->|rror"
  cmp "$twin" "$tag"; }
st B26 B13 "B13 + our FO1" "+0.0001..+0.0003" $L13 FO1
st B27 B13 "B13 + our FO1 and FO1L" "+0.0001..+0.00035" $L13 FO1 FO1L
st FBfo FB1p "FB1p + our FO1 and FO1L" "0..+0.00004" $FB1P FO1 FO1L
cmp B26 B27
# queue: the new five after FAfo FAgn; the five fillers (user OK) leave
python - <<'PY'
import csv
R = {r["run_tag"]: r for r in csv.DictReader(open("experiments/runs.csv"))}
new = [t for t in ("B27", "B26", "FO1", "FBfo", "FO1L") if t in R and float(R[t]["final_oof_auc"]) < 0.83876]
q = [x for x in open("experiments/submit_queue.txt").read().split() if x]
ids = lambda ts: [R[t]["run_id"] for t in ts]
q = [x for x in q if x not in ids(new)]
for x in ids(["FBc3", "FBc30", "FBtf", "FBor", "FBnan"])[:len(new)]:
    if x in q: q.remove(x)
at = 1 + max([q.index(x) for x in ids(["FAfo", "FAgn"]) if x in q], default=-1)
q[at:at] = ids(new)
open("experiments/submit_queue.txt", "w").write("\n".join(q) + "\n")
print("queued", new, "total", len(q))
PY
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | sed -n 1,30p
say FOGEN_DONE
