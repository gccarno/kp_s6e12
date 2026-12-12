#!/usr/bin/env bash
# Phase 3 (a) CPU part (README 2026-12-12, pre-registered): stacks over archived OOFs, no new
# training, sequential on oci-free. Everything written here is auto-filled by tonight's scheduler.
#   tmux new -d -s cpu5 'bash scripts/vm_dec12_p3a_cpu.sh 2>&1 | tee -a logs/vm_dec12_p3a_cpu.log'
# Starts 3 min late so its vm_sync never races the GPU chain's (Dec 9 lesson).
set -u
cd "$(dirname "$0")/.."
sleep 180
bash scripts/vm_sync.sh || exit 1
PY=.venv/bin/python
ts() { date -u +%H:%MZ; }
say() { echo "[$(ts)] $*"; }
P="PRE-REGISTERED README 2026-12-12."
RM="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1"
ALL="$RM TD1 CB0 CB1 L3TEI GTA"

say "cpu5 start at $(git rev-parse --short HEAD)"
say "curve (B6 legs first, then each RealMLP run)"
$PY scripts/blend.py curve TE1 TF1 RM5 RM5e4 RM6 RM2 RM3 RM7 RM5s1 2>&1 | grep -v outdated | tail -12

say "B9 wide RealMLP stack"
$PY scripts/blend.py stack $RM --C 0.01 --write B9 \
  --description "B9: nested L2 logit stack TE1 + TF1 + all 7 RealMLP runs (RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1), C 0.01" \
  --notes "$P HYPOTHESIS RealMLP runs that differ in input/epochs/seed carry partly independent errors (RM5e4 ADD +0.000035, 2.7 SD). PREDICT +0.00002 to +0.00008 over B7 (0.837223). GATE vs B7 (tie under 0.00025: informative, not shipping)." \
  2>&1 | grep -v outdated | tail -4

say "B10 Caruana climb on B9's legs (method twin)"
$PY scripts/blend.py climb $RM --write B10 \
  --description "B10: nested Caruana hill-climb over B9's 9 legs (method twin of B9)" \
  --notes "$P HYPOTHESIS none: the logit stack and the hill-climb should agree on correlated legs. PREDICT |B10 - B9| <= 0.00003. GATE method check." \
  2>&1 | grep -v outdated | tail -4

say "B11 kitchen sink"
$PY scripts/blend.py stack $ALL --C 0.01 --write B11 \
  --description "B11: nested L2 logit stack of B9's legs + every Gate-2 failure (TD1 CB0 CB1 L3TEI GTA), C 0.01" \
  --notes "$P HYPOTHESIS legs that each failed Gate 2 alone may add jointly. PREDICT tie with B9 (+-0.00003): Gate 2 is right one leg at a time. GATE vs B9." \
  2>&1 | grep -v outdated | tail -4
say "CPU5_DONE"
