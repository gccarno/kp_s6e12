#!/usr/bin/env bash
# Phase 2 (a) CPU part (README Phase 2, pre-registered). Strict twins of L3TEI, sequential on oci-free.
#   tmux new -d -s cpu2 'bash scripts/vm_dec07_p2_cpu.sh 2>&1 | tee -a logs/vm_dec07_p2_cpu.log'
# Then waits for RM1/RM0 (vm_dec07_p2_gpu.sh) -> Gate 2 -> B6 if any leg passes (ADD > 2 SD).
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
P="PRE-REGISTERED README Phase 2 (a)."
L3='{"run_tag":"L3TEI","lgb_params":{"num_leaves":3},"te_cols":["monthly_income"]}'
run L3OX '{"run_tag":"L3OX","lgb_params":{"num_leaves":3},"te_cols":["monthly_income"],"use_origin_extra":true}' "$L3" \
  "L3OX: L3TEI + the 5,000 original rows in every training fold" \
  "$P HYPOTHESIS the source rows are clean labels the generator learned from. PREDICT +0.0000-0.0002 (null likely). GATE Gate 1 vs L3TEI."
run L3T0 '{"run_tag":"L3T0","lgb_params":{"num_leaves":3},"te_cols":["monthly_income"],"teacher":true}' "$L3" \
  "L3T0: L3TEI + teacher logit (lgb on the original only)" \
  "$P HYPOTHESIS 3-leaf trees use the teacher logit additively, unlike T0's 63 leaves. PREDICT null to +0.0002. Closes the teacher axis."

echo "=================== waiting for RM1, RM0 $(date -u +%H:%M:%S)"
for i in $(seq 1 96); do have RM1 && have RM0 && break; sleep 300; done
CANDS=""; for t in RM1 RM0 L3OX L3T0; do have $t && CANDS="$CANDS $t"; done
echo "=================== Gate 2 $(date -u +%H:%M:%S):$CANDS"
$PY scripts/blend.py gate2 --pool TE1 TF1 --cand $CANDS 2>&1 | grep -v outdated | tee /tmp/p2a_gate2.txt | tail -8
LEGS=$(CANDS="$CANDS" $PY - <<'Q'
import os
cands = os.environ["CANDS"].split()
legs = []
for line in open("/tmp/p2a_gate2.txt"):
    f = line.split()
    if len(f) == 7 and f[0] in cands:      # cand solo ADD sd SWAP sd verdict
        if float(f[2]) > 2 * float(f[3]):
            legs.append(f[0])
print(" ".join(legs))
Q
)
if [ -n "$LEGS" ]; then
  echo "B6 legs beyond TE1 TF1: $LEGS"
  $PY scripts/blend.py stack TE1 TF1 $LEGS --C 0.01 --write B6 \
    --description "B6: nested L2 logit stack of TE1 + TF1 + $LEGS (Gate-2 ADD > 2 SD), C 0.01" 2>&1 | grep -v outdated | tail -4
else
  echo "no Phase 2 (a) leg passed Gate 2: B6 not built"
fi
echo "CPU2_DONE $(date -u +%H:%M:%S)"
