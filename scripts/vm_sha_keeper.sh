#!/usr/bin/env bash
# Keeps the Kaggle code dataset at the VM's HEAD while a kernel chain runs (README 2026-12-02).
# The 23:15Z cron's vm_sync moves HEAD; collect_run --launch-only then refuses (pushed != HEAD).
# Every 10 min: if they differ, src/ is clean and no s6e12 kernel is QUEUED (queued kernels
# assert the sha at start), re-push. RUNNING kernels already mounted their version.
#   tmux new -d -s sha 'bash scripts/vm_sha_keeper.sh gpu "tp1 tdr td1f0 ..." 2>&1 | tee -a logs/sha_keeper.log'
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
WATCH=${1:-gpu}   # stop when this tmux session ends
KERNELS=${2:-"tfr tf1f0 tf1f1 tf1f2 tf1f3 tf1f4"}   # the chain's kernel tags (lowercase)
while tmux has-session -t "$WATCH" 2>/dev/null; do
  head=$(git rev-parse HEAD)
  pushed=$(python -c "import sys; sys.path.insert(0,'scripts'); from push_code import pushed_sha; print(pushed_sha())")
  if [ "$head" != "$pushed" ]; then
    queued=0
    for k in $KERNELS; do
      kaggle kernels status "gcarno/s6e12-$k" 2>&1 | grep -q "Status.QUEUED" && queued=1
    done
    if [ "$queued" = 0 ]; then
      echo "[$(date -u +%H:%MZ)] HEAD ${head:0:7} != pushed ${pushed:0:7}: re-pushing"
      python scripts/push_code.py 2>&1 | grep -v outdated | tail -1
    fi
  fi
  sleep 600
done
echo "[$(date -u +%H:%MZ)] $WATCH ended; keeper exits"
