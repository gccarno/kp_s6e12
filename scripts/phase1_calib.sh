#!/usr/bin/env bash
# Phase 1 calibration batch TEMPLATE (S6E12). The runs are written and pre-registered in
# README Phase 1 when Phase 1 starts; the S6E11 runs were removed at bootstrap.
# Every run is a strict twin of A0 and is BANKED (no --submit): the nightly scheduler on
# oci-free submits them (5 slots/day in S6E12). Run on oci-free in tmux.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python; [ -x "$PY" ] || PY=python
NOTE="CALIBRATION point (README Phase 1): buys OOF<->LB spread for oof_lb_fit.py; not a shipping candidate, no gate."
run() {  # tag cfg description [extra notes]
  echo "=================== $1"
  $PY scripts/run_local.py --cfg "$2" --diff-vs '{"run_tag":"A0"}' \
      --description "$3" --notes "$NOTE ${4:-}" 2>&1 \
    | grep -E "strict-twin|^fold|OOF AUC =|Appended|Error|error|Traceback|NOT A STRICT|refus"
}
# run TAG '{"run_tag":"TAG",...}' "TAG: description" "extra notes"
echo "=================== batch done"
