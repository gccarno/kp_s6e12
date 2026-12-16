#!/usr/bin/env bash
# cpu8 (README 2026-12-16 (c), pre-registered): bank Dec 17's slots on the idle VM CPU with runs
# that inform CP3 (Final A recipe) and the instrument:
#   R6, R13   unfitted rank-means of B6's and B13's legs (playbook Final A = rank-mean own legs)
#   L3TEIs1   L3TEI at model_seed 1 (LightGBM public seed floor)
#   GA1s1     GA1 (EBM) at model_seed 1 (EBM seed floor; bagging should make it tiny)
#   tmux new -d -s cpu8 'bash scripts/vm_dec16_cpu8.sh 2>&1 | tee -a logs/vm_dec16_cpu8.log'
# Never pushes code (gpu10 owns the code dataset until GPU10_DONE).
set -u
cd "$(dirname "$0")/.."
bash scripts/vm_sync.sh || exit 1
export PATH="$PWD/.venv/bin:$PATH"
C=.kaggle_output/p3ccfg; mkdir -p "$C"
ts() { date -u +%H:%MZ; }
say() { echo "[$(ts)] $*"; }
N="PRE-REGISTERED README 2026-12-16 (c)."
B6L="TE1 TF1 RM5"
B13L="TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1"
say "cpu8 start at $(git rev-parse --short HEAD)"

python scripts/blend.py write $B6L --tag R6 \
  --description "R6: unfitted rank-mean of B6's legs (TE1 TF1 RM5)" \
  --notes "$N HYPOTHESIS an unfitted rank-mean of the Final-A legs is within noise of the C 0.01 stack (B6 0.837183) and carries no fitting risk on private. PREDICT -0.00010 to 0.00000 vs B6. GATE informative for CP3 (stack vs rank-mean); NOSUBMIT not set: public read wanted." \
  2>&1 | grep -v outdated | tail -2
python scripts/blend.py write $B13L --tag R13 \
  --description "R13: unfitted rank-mean of B13's 15 legs" \
  --notes "$N HYPOTHESIS with 15 legs of mixed strength, equal weights let weak legs dilute; the stack (B13 0.837259) should win by more than in R6. PREDICT -0.00030 to -0.00005 vs B13. GATE informative for CP3." \
  2>&1 | grep -v outdated | tail -2

python -c "import json; c=json.load(open('experiments/preds/7fd9d5cc/cfg.json')); json.dump(c, open('$C/L3TEI.json','w')); c.update(run_tag='L3TEIs1', model_seed=1); json.dump(c, open('$C/L3TEIs1.json','w'))"
say "L3TEIs1"
python scripts/run_local.py --cfg "$C/L3TEIs1.json" --diff-vs "$C/L3TEI.json" \
  --description "L3TEIs1: L3TEI at model_seed 1 (LightGBM seed noise on public), oci-free CPU" \
  --notes "$N HYPOTHESIS seed only; OOF within the lgb seed floor (0.000044) of L3TEI 0.836357, public within the paired SD of 0.83760. PURPOSE instrument (seed floor on public) and a Dec 17 slot. GATE none (seed twin)." \
  2>&1 | grep -E "OOF AUC|Appended|Error|Traceback" | tail -3

echo '{"run_tag": "GA1", "learner": "ebm"}' > "$C/GA1.json"
echo '{"run_tag": "GA1s1", "learner": "ebm", "model_seed": 1}' > "$C/GA1s1.json"
say "GA1s1"
python scripts/run_local.py --cfg "$C/GA1s1.json" --diff-vs "$C/GA1.json" \
  --description "GA1s1: GA1 (EBM GA2M) at model_seed 1, oci-free CPU" \
  --notes "$N HYPOTHESIS seed only; 8 outer bags make EBM nearly seed-stable: OOF within 0.00002 of GA1 0.836299. PURPOSE instrument and a Dec 17 slot. GATE none (seed twin)." \
  2>&1 | grep -E "OOF AUC|Appended|Error|Traceback" | tail -3

say "Dec 17 queue (TP2 is enqueued by gpu10 when it lands)"
python scripts/submit_scheduler.py list 2>&1 | grep -v outdated | tail -9
say "CPU8_DONE"
