#!/usr/bin/env bash
# Dec 1 VM batch (README 2026-12-01): A0 parity on oci-free + 5 seed twins of A0, banked
# for the Dec 2 slots. Run on oci-free in tmux:
#   tmux new -d -s p0 'bash scripts/vm_dec01_p0.sh > logs/vm_dec01_p0.log 2>&1'
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
run() {  # tag cfg description notes [diff-vs]
  echo "=================== $1 $(date -u +%H:%M:%S)"
  local extra=()
  [ -n "${5:-}" ] && extra=(--diff-vs "$5")
  $PY scripts/run_local.py --cfg "$2" "${extra[@]}" --description "$3" --notes "$4" 2>&1 \
    | grep -E "strict-twin|^fold|OOF AUC =|Appended|Error|error|Traceback|NOT A STRICT|refus"
}
run A0v '{"run_tag":"A0v"}' "A0v: A0 on oci-free (parity check)" \
  "PARITY (README 2026-12-01). GATE: OOF and test probabilities equal to A0's to <=1e-9. NOSUBMIT"
CAL="CALIBRATION (README 2026-12-01): seed-noise floor + paired public SD + OOF<->LB pair; strict twin of A0, no gate."
for s in 1 2 3 4 5; do
  run "A0s$s" "{\"run_tag\":\"A0s$s\",\"model_seed\":$s}" "A0s$s: A0 with model_seed=$s" "$CAL" '{"run_tag":"A0"}'
done
$PY scripts/submit_scheduler.py enqueue A0s1 A0s2 A0s3 A0s4 A0s5
$PY scripts/submit_scheduler.py list
echo "=================== batch done $(date -u +%H:%M:%S)"
