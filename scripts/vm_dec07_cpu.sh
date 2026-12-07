#!/usr/bin/env bash
# Dec 7 (b) CPU part (README 2026-12-07 b). Strict twins, sequential on oci-free's 2 cores.
#   tmux new -d -s cpu 'bash scripts/vm_dec07_cpu.sh 2>&1 | tee -a logs/vm_dec07_cpu.log'
# Order: CB0 -> CB1 -> B4 (enqueued for tonight with CB1), then L3TEI, CBTE, G1TE,
# then wait for M0/MTE (vm_dec07_gpu.sh) -> B5 -> enqueue Dec 8 and Dec 9.
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
PY=.venv/bin/python
run() {  # tag cfg twin description notes
  echo "=================== $1 $(date -u +%H:%M:%S)"
  $PY scripts/run_local.py --cfg "$2" --diff-vs "$3" --description "$4" --notes "$5" 2>&1 \
    | grep -E "strict-twin|OOF AUC =|Appended|Error|error|Traceback|NOT A STRICT|refus"
}
have() { $PY -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$1' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)"; }
P="PRE-REGISTERED README 2026-12-07 (b)."
CB0='{"run_tag":"CB0","learner":"cat"}'
run CB0 "$CB0" '{"run_tag":"A0"}' "CB0: CatBoost defaults on the raw columns" \
  "$P HYPOTHESIS a differently built tree family. PREDICT within 0.0005 of A0; baseline for CB1/CBTE."
run CB1 '{"run_tag":"CB1","learner":"cat","num_as_cat":["monthly_income"]}' "$CB0" \
  "CB1: CB0 + monthly_income also as a CatBoost categorical (ordered CTR)" \
  "$P HYPOTHESIS CatBoost smooths a categorical itself, so the lookup helps where NC1 overfit. PREDICT +0.0002-0.0004 over CB0."
echo "=================== B4 $(date -u +%H:%M:%S)"
$PY scripts/blend.py stack TE1 TF1 CB1 --C 0.01 --write B4 \
  --description "B4: nested L2 logit stack of TE1 + TF1 + CB1, C 0.01 (pinned, README 5.2)" 2>&1 | grep -v outdated | tail -4
$PY scripts/submit_scheduler.py enqueue CB1 B4 2>&1 | grep -v outdated | head -3

run L3TEI '{"run_tag":"L3TEI","lgb_params":{"num_leaves":3},"te_cols":["monthly_income"]}' \
  '{"run_tag":"L3TE","lgb_params":{"num_leaves":3},"te_cols":["monthly_income","overtime_hours_per_week"]}' \
  "L3TEI: L3 + per-fold TE of monthly_income only" \
  "$P HYPOTHESIS income carried 94% of the TE gain. PREDICT |d| < 0.0001 vs L3TE; a tie makes L3TEI the simpler base."
run CBTE '{"run_tag":"CBTE","learner":"cat","te_cols":["monthly_income"]}' "$CB0" \
  "CBTE: CB0 + our per-fold smoothed TE of monthly_income" \
  "$P HYPOTHESIS our TE and CatBoost's CTR read the same lookup. PREDICT = CB1 +-0.0001, above CB0."
run G1TE '{"run_tag":"G1TE","learner":"glm","glm_logit_te":true,"te_cols":["monthly_income"]}' \
  '{"run_tag":"G1","learner":"glm","glm_logit_te":true}' \
  "G1TE: GLM + per-fold TE of monthly_income as logit(rate)" \
  "$P glm_logit_te is a no-op without te_cols, so G1 is the twin. HYPOTHESIS a linear model cannot build a 5,446-key lookup from a magnitude. PREDICT +0.0005-0.0015 over G1."

echo "=================== waiting for M0, MTE $(date -u +%H:%M:%S)"
for i in $(seq 1 72); do have M0 && have MTE && break; sleep 300; done
echo "=================== B5 $(date -u +%H:%M:%S)"
CANDS=""; for t in CB1 CBTE G1TE M0 MTE; do have $t && CANDS="$CANDS $t"; done
$PY scripts/blend.py gate2 --pool TE1 TF1 --cand $CANDS 2>&1 | grep -v outdated | tee /tmp/dec07_gate2.txt | tail -8
LEGS=$(CANDS="$CANDS" $PY - <<'Q'
import os
cands = os.environ["CANDS"].split()
rows = []
for line in open("/tmp/dec07_gate2.txt"):
    f = line.split()
    if len(f) == 7 and f[0] in cands:      # cand solo ADD sd SWAP sd verdict
        rows.append((f[0], float(f[2])))
pos = [t for t, a in rows if a > 0]
print(" ".join(pos) if pos else max(rows, key=lambda r: r[1])[0])
Q
)
echo "B5 legs beyond TE1 TF1: $LEGS"
$PY scripts/blend.py stack TE1 TF1 $LEGS --C 0.01 --write B5 \
  --description "B5: nested L2 logit stack of TE1 + TF1 + $LEGS (Gate-2 ADD > 0), C 0.01" 2>&1 | grep -v outdated | tail -4
Q8=""; for t in CBTE G1TE M0 MTE B5 CB0 L3TEI; do have $t && Q8="$Q8 $t"; done
$PY scripts/submit_scheduler.py enqueue $Q8 2>&1 | grep -v outdated
$PY scripts/submit_scheduler.py list 2>&1 | grep -v outdated
echo "=================== batch done $(date -u +%H:%M:%S)"
