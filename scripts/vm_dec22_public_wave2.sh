#!/usr/bin/env bash
# Dec 22, Phase 4: download the wave-2 public OOF/test banks (user-approved Dec 22) to data/public/.
# Untrusted data: nothing in data/public is executed; .npy loads with allow_pickle=False.
# Skipped on purpose: realvisheshbhardawaj rank-blend / residual-fusion assets (blends of other
# members), asteriospanoras notebook-style-kit (no predictions).
set -u
cd /data/kp_s6e12
bash scripts/vm_sync.sh || exit 1
source .venv/bin/activate
say(){ echo "[$(date -u "+%m-%d %H:%MZ")] $*"; }
df -h /data | tail -1
say "fetch wave 2"
python scripts/public_lib.py fetch \
  adrianmcmahon/s6e12-lightgbm-baseline-oof-test-predictions \
  aphoristicartist/s6e12-oof-library \
  aphoristicartist/s6e12-tabm-realmlp-oof \
  asteriospanoras/s6e12-starter-assets \
  dhananjayk2609/s6e12-attrition-own-members \
  goodpjw2008/s6e12-attrition-series-artifacts \
  jinusun/s6e12-catboost-value-token-oof \
  jinusun/s6e12-generative-field-token-oof \
  jinusun/s6e12-pair-token-members-oof \
  megayak/s6e12-own-member-predictions \
  monya1/s6e12-diverse-members-oof-bank \
  monya1/s6e12-hpvte-own-v4-oof \
  najiama/s6e12-oof-and-test-predictions \
  next2060/s6e12-next2060-oof \
  next2060/s6e12-oof-judge \
  qiuqiuh/s6e12-gentf-surprise-oof-audit-bank \
  ramprasadatluri/s6e12-catboost-xgb-lgbm-oof-bank \
  sametsssx/s6e12-oof-bank-glmboost-token-te \
  sanikamal/s6e12-employee-attrition-oof-and-test-logits \
  shahriarahmedseam/s6e12-10f-genar-hier-glm-oofs \
  sirrajnish/s6e12-lightgbm-baseline-artifacts \
  sirrajnish/s6e12-lightgbm-oof-and-test-predictions \
  subodhdahal/s6e12-oof-18-models \
  superduperspacezebra/s6e12-giraffe-pure-oof-bank \
  superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof \
  superduperspacezebra/s6e12-k32-fixed-order-gentf-oof \
  superduperspacezebra/s6e12-k34-hpvte-nll-surprise-10f-oof \
  superduperspacezebra/s6e12-k40-k42-exact-gentf-cat-oof \
  superduperspacezebra/s6e12-k50-k52-parzen-knn-bpe-nll-oof \
  zhurunda/s6e12-attrition-oof-bank 2>&1 | grep -v outdated
du -sh data/public/* 2>/dev/null | sort -h | tail -40
df -h /data | tail -1
say WAVE2_FETCHED
