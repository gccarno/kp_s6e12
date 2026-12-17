#!/usr/bin/env bash
# B18/B19 (README 2026-12-17 (c), pre-registered): leg ablations of the B13 stack, C 0.01,
# banked for the Dec 18 slots. Numpy only, ~30 s each on oci-free; no Kaggle kernels, no code push.
#   bash scripts/vm_dec17_b18b19.sh 2>&1 | tee -a logs/vm_dec17_b18b19.log
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
say() { echo "[$(date -u +%H:%MZ)] $*"; }
pdir() { python -c "import csv; print([r['preds_dir'] for r in csv.DictReader(open('experiments/runs.csv')) if r['run_tag']=='$1'][-1])"; }

N18="PRE-REGISTERED README 2026-12-17 (c). HYPOTHESIS TF1 (GPT-2 serialised rows) is load-bearing in B13: largest stack weight +0.297 and the only text view. MECHANISM its errors are least correlated with the tree/MLP legs, so the stack cannot rebuild its signal. PREDICT OOF -0.0001..-0.0003 vs B13. GATE drop > 2 paired SD -> Final A depends on TF1 (protect its 5 fold kernels); within 2 SD -> TF1 replaceable."
N19="PRE-REGISTERED README 2026-12-17 (c). HYPOTHESIS the 6 extra RealMLP variants and CB0 are near-duplicates the stack weights in offsetting pairs (RM2 -0.044, RM3 -0.030, CB0 -0.072). MECHANISM duplicates add weight variance, not signal. PREDICT within -0.00008 of B13. GATE within 2 paired SD -> simpler 8-leg recipe is the CP3 Final-A candidate; larger drop -> RealMLP variants carry real signal."

say "B18: B13 minus TF1"
python scripts/blend.py stack TE1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1 --C 0.01 \
  --write B18 --description "B18: B13's stack without TF1 (14 legs, ablation), nested L2 logit, C 0.01" \
  --notes "$N18" 2>&1 | grep -v outdated | tail -4
say "B19: one leg per family"
python scripts/blend.py stack TE1 TF1 RM5 TD1 CB1 L3TEI GTA TM1 --C 0.01 \
  --write B19 --description "B19: one leg per family (TE1 TF1 RM5 TD1 CB1 L3TEI GTA TM1), nested L2 logit, C 0.01" \
  --notes "$N19" 2>&1 | grep -v outdated | tail -4

B13=$(pdir B13)
for t in B18 B19; do
  d=$(pdir "$t")
  say "$t vs B13 (paired bootstrap)"
  python scripts/compare_oof.py "$B13"/oof_proba_*.csv "$d"/oof_proba_*.csv 2>&1 | grep -v outdated | tail -6
done
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | tail -12
say "B18B19_DONE"
