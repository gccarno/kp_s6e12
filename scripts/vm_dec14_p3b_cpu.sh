#!/usr/bin/env bash
# Phase 3 (b) CPU part (README 2026-12-14, pre-registered), sequential on oci-free (2 cores):
#   1. combinations over archived OOFs: B13 (B11's legs + TM1), M1 / M2 (LightGBM residual
#      meta-stackers with the raw columns, on the B6 pool and on B13's pool);
#   2. NO1: NODE (src/node.py) on RM5's view, trained here on the CPU (needs `uv sync --group nn`);
#   3. after GPU7_DONE: Gate 2 of NO1, then B14 = B6 pool + every Phase 3 (b) leg that passed,
#      and B15 = B13's legs + FT1 + TR1 + NO1 (the everything stack).
# Every run written here is auto-filled by the 23:15Z scheduler, newest first.
#   tmux new -d -s cpu6 'bash scripts/vm_dec14_p3b_cpu.sh 2>&1 | tee -a logs/vm_dec14_p3b_cpu.log'
# Starts 3 min late so its vm_sync never races gpu7's (Dec 9 lesson). Pushes no code.
set -u
cd "$(dirname "$0")/.."
sleep 180
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
export META_THREADS=2
C=.kaggle_output/p3bcfg; mkdir -p "$C"
P=.kaggle_output/p3bpool
ts() { date -u +%H:%MZ; }
say() { echo "[$(ts)] $*"; }
have() { python -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$1' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)"; }
N="PRE-REGISTERED README 2026-12-14."
B6="TE1 TF1 RM5"
B13L="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"

say "cpu6 start at $(git rev-parse --short HEAD)"
python -c "import torch, pytabkit; print('torch', torch.__version__)" || { say "no torch: run uv sync --group nn --inexact"; exit 1; }

say "B13: B11's legs + TM1"
python scripts/blend.py stack $B13L --C 0.01 --write B13 \
  --description "B13: nested L2 logit stack of B11's 14 legs + TM1 (TabM), C 0.01" \
  --notes "$N HYPOTHESIS TabM's small Gate-2 ADD (+0.000025, 1.9 SD) adds jointly like B11's failures. PREDICT +0.00000 to +0.00003 over B11 (0.837247). GATE vs B11 (informative; shipping gate 0.00025)." \
  2>&1 | grep -v outdated | tail -3

for spec in "M1:$B6" "M2:$B13L"; do
  tag=${spec%%:*}; legs=${spec#*:}
  say "$tag: pack + LightGBM resid+raw meta"
  python scripts/pack_pool.py "$P/$tag" $legs 2>&1 | grep -v outdated | tail -1
  python scripts/burst_meta.py "$P/$tag" "$P/${tag}_out" "$tag" resid+raw data/train.csv data/test.csv 2>&1 | grep -v outdated | tail -2
done
python scripts/blend.py adopt M1 --result "$P/M1_out" \
  --description "M1: L2 stack of TE1 TF1 RM5 (C 0.01) + LightGBM on its residual from the logits and raw columns (nested)" \
  --notes "$N HYPOTHESIS the linear stack gives each leg one weight everywhere; trees on the stack's residual, with the raw columns, can learn where each leg is trustworthy (e.g. by income band). MECHANISM S6E11 meta-stackers lost to the L2 stack, but that pool had 180 public legs; on 3 legs with raw columns the residual may be learnable. PREDICT -0.00005 to +0.00008 vs B6 (0.837183). GATE vs B6 (0.00025)." \
  2>&1 | grep -v outdated | tail -2
python scripts/blend.py adopt M2 --result "$P/M2_out" \
  --description "M2: M1's method on B13's 15 legs (L2 stack + LightGBM residual on logits and raw columns, nested)" \
  --notes "$N HYPOTHESIS as M1, on the wide pool. PREDICT -0.00005 to +0.00008 vs B13. GATE vs B13 (0.00025)." \
  2>&1 | grep -v outdated | tail -2

say "NO1: NODE on RM5's view (CPU)"
python - <<'PY'
import json
rm5 = json.load(open(".kaggle_output/p2bcfg/RM5.json"))
json.dump(rm5, open(".kaggle_output/p3bcfg/RM5.json", "w"))
json.dump({**rm5, "run_tag": "NO1", "learner": "node"}, open(".kaggle_output/p3bcfg/NO1.json", "w"))
PY
python scripts/run_local.py --cfg "$C/NO1.json" --diff-vs "$C/RM5.json" \
  --description "NO1: NODE (2 dense layers x 256 oblivious trees, depth 6, entmax feature choice) on RM5's input view, oci-free CPU" \
  --notes "$N HYPOTHESIS NODE is a tree ensemble trained by gradient descent: threshold splits like the GBDT legs, learned jointly like the NN legs, so its errors should differ from both. MECHANISM Gate 2 rewards new inductive biases on the lookup view; no differentiable-tree model is in the pool. PREDICT solo 0.8340-0.8365; Gate 2 ADD 0 to +0.00010 vs {TE1, TF1, RM5}. GATE Gate 2 (ADD > 2 SD, SWAP > 0)." \
  2>&1 | grep -E "epoch|OOF AUC|Appended|Error|Traceback" | tail -60

say "waiting for GPU7_DONE"
until grep -q GPU7_DONE logs/vm_dec14_p3b_gpu.log 2>/dev/null; do sleep 300; done
if have NO1; then
  say "Gate 2: NO1"
  python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand NO1 2>&1 | grep -v outdated | tee /tmp/p3b_NO1.txt | tail -4
  python - <<'Q'
for line in open("/tmp/p3b_NO1.txt"):
    f = line.split()
    if len(f) == 7 and f[0] == "NO1" and float(f[2]) > 2 * float(f[3]) and float(f[4]) > 0:
        open("logs/p3b_gate2_pass.txt", "a").write("NO1\n")
        print("NO1 PASSES Gate 2")
Q
fi
PASS=$(sort -u logs/p3b_gate2_pass.txt | tr '\n' ' ')
if [ -n "${PASS// /}" ]; then
  say "B14: $B6 + $PASS"
  python scripts/blend.py stack $B6 $PASS --C 0.01 --write B14 \
    --description "B14: nested L2 logit stack of TE1 + TF1 + RM5 + Phase 3 (b) legs that passed Gate 2 ($PASS), C 0.01" \
    --notes "$N HYPOTHESIS the legs that pass Gate 2 add what it measured. PREDICT +0.00003 to +0.00015 over B6 (0.837183). GATE vs B6; shipping gate 0.00025." \
    2>&1 | grep -v outdated | tail -3
else
  say "no Phase 3 (b) leg passed Gate 2: B14 not built"
fi
NEW=""; for t in FT1 TR1 NO1; do have "$t" && NEW="$NEW $t"; done
say "B15: B13's legs +$NEW"
python scripts/blend.py stack $B13L $NEW --C 0.01 --write B15 \
  --description "B15: nested L2 logit stack of B13's 15 legs +$NEW (every own leg with a smooth-family or failed-gate claim), C 0.01" \
  --notes "$N HYPOTHESIS the new families add jointly even where they fail Gate 2 alone (B11 pattern). PREDICT +0.00000 to +0.00008 over B13. GATE vs B13 (informative; shipping gate 0.00025)." \
  2>&1 | grep -v outdated | tail -3
say "CPU6_DONE"
