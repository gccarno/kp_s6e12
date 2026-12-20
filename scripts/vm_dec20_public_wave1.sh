#!/usr/bin/env bash
# Dec 20, Phase 4: download the 8 wave-1 public OOF/test banks (user-approved) to data/public/
# and audit them (public_lib.py audit -> experiments/public_manifest.csv). Untrusted data:
# nothing in data/public is executed; .npy loads with allow_pickle=False.
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh || exit 1
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
say "fetch wave 1"
python scripts/public_lib.py fetch \
  lucifer19/golden-signal-s6e12-members \
  masayakawamata/s6e12-gpt2-small-five-fold-predictions \
  noir1112/s6e12-attrition-oof-and-test-prediction-bank \
  dimitriostsiakoulias/s6e12-attrition-oof-test-predictions \
  amanatar/s6e12-5fold-canonical-oof-bank \
  areebbb/s6e12-screened-ga2m-token-realmlp-oof \
  georgymamarin/s6e12-oof-test-predictions-16-models-one-split \
  dariushafshar/s6e12-oof-super-bank 2>&1 | grep -v outdated
du -sh data/public/* 2>/dev/null
say "audit"
python scripts/public_lib.py audit 2>&1 | grep -v outdated | tail -60
say WAVE1_DONE
