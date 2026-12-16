#!/usr/bin/env bash
# cpu7 (README 2026-12-16, pre-registered): Phase 3 (c) GAMs on oci-free's CPU, strict twins
# of A0 on the raw columns: GA0 (LightGBM, one feature per tree) and GA1 (EBM, GA2M). Gate 2
# of each vs {TE1, TF1, RM5}; then, after gpu9's GPU9_DONE, B16 = B13's legs + whichever of
# TR1c GA0 GA1 exist; then tonight's queue.
#   tmux new -d -s cpu7 'bash scripts/vm_dec16_cpu7.sh 2>&1 | tee -a logs/vm_dec16_cpu7.log'
# Never pushes code (gpu9 owns the code dataset until GPU9_DONE).
set -u
cd "$(dirname "$0")/.."
sleep 180                       # stagger vm_sync after gpu9's
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/p3ccfg; mkdir -p "$C"
ts() { date -u +%H:%MZ; }
say() { echo "[$(ts)] $*"; }
have() { python -c "import csv,sys; sys.exit(0 if any(r['run_tag']=='$1' for r in csv.DictReader(open('experiments/runs.csv'))) else 1)"; }
N="PRE-REGISTERED README 2026-12-16."
B13L="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"
echo '{"run_tag": "A0"}' > "$C/A0.json"
echo '{"run_tag": "GA0", "additive_only": true}' > "$C/GA0.json"
echo '{"run_tag": "GA1", "learner": "ebm"}' > "$C/GA1.json"

say "cpu7 start at $(git rev-parse --short HEAD)"
python -c "import interpret" || { say "no interpret: run uv sync --group nn --inexact"; exit 1; }

say "GA0: LightGBM GAM (additive_only)"
python scripts/run_local.py --cfg "$C/GA0.json" --diff-vs "$C/A0.json" \
  --description "GA0: LightGBM with one feature per tree (additive_only), a boosted GAM, on the 27 raw columns" \
  --notes "$N HYPOTHESIS if the generator wrote each field given the label, the log-odds are a sum over fields and an additive model is the right shape, erring differently from the trees. MECHANISM L3 (3 leaves) beat A0 (63) by +0.0010: the structure is low-order. PREDICT solo 0.8350-0.8362; Gate 2 ADD 0 to +0.00008 vs {TE1, TF1, RM5}. GATE Gate 2 (ADD > 2 SD, SWAP > 0)." \
  2>&1 | grep -E "OOF AUC|Appended|Error|Traceback" | tail -5

say "GA1: EBM (GA2M) on CPU"
python scripts/run_local.py --cfg "$C/GA1.json" --diff-vs "$C/A0.json" \
  --description "GA1: EBM (interpret GA2M: per-feature curves + 10 detected pairs, 8 bags, max_bins 1024) on the 27 raw columns, oci-free CPU" \
  --notes "$N HYPOTHESIS as GA0, plus the few pairwise terms the data asks for (EBM's FAST detection), bagged; a cyclic-boosting GAM with its own early stopping. MECHANISM additive structure (GA0's) with explicit pair selection. PREDICT solo 0.8350-0.8365; Gate 2 ADD 0 to +0.00010 vs {TE1, TF1, RM5}. GATE Gate 2 (ADD > 2 SD, SWAP > 0)." \
  2>&1 | grep -E "OOF AUC|Appended|Error|Traceback" | tail -5

for t in GA0 GA1; do
  have "$t" && { say "Gate 2: $t"; python scripts/blend.py gate2 --pool TE1 TF1 RM5 --cand "$t" 2>&1 | grep -v outdated | tail -4; }
done

say "waiting for GPU9_DONE"
until grep -q GPU9_DONE logs/vm_dec16_gpu9.log 2>/dev/null; do sleep 300; done
NEW=""; for t in TR1c GA0 GA1; do have "$t" && NEW="$NEW $t"; done
say "B16: B13's legs +$NEW"
python scripts/blend.py stack $B13L $NEW --C 0.01 --write B16 \
  --description "B16: nested L2 logit stack of B13's 15 legs +$NEW (Phase 3 c: retrieval and GAM legs), C 0.01" \
  --notes "$N HYPOTHESIS GAM and retrieval legs add jointly even if they fail Gate 2 alone (B11 pattern). PREDICT +0.00000 to +0.00008 over B13. GATE vs B13 (informative; shipping gate 0.00025)." \
  2>&1 | grep -v outdated | tail -3

say "tonight's queue"
python scripts/submit_scheduler.py enqueue B16 TR1c GA1 GA0 L3OX 2>&1 | grep -v outdated
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | tail -7
say "CPU7_DONE"
