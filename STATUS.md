# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-07 08:50 UTC · CHECKPOINT 1 (README 2026-12-07 c) · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **B2** stack TE1+TF1, C 0.01 | 0.837006 | **0.83807** | standing best |
| B4 stack TE1+TF1+CB1 | **0.837034** | tonight | +0.00003 vs B2: null |
| **TF1** target-first GPT-2 LM | 0.836653 | 0.83760 | best single; carries the stack |
| L3TE / **L3TEI** (income TE only) | 0.836385 / 0.836357 | 0.83760 / Dec 9 | tie → L3TEI is the Phase 2 base |
| CB1 / CBTE / CB0 CatBoost | 0.836119 / 0.836052 / 0.835767 | tonight / Dec 8 / Dec 9 | lookup +0.00035 in CatBoost too |
| TD1 distilgpt2 / TP1 TabPFN | 0.836278 / 0.834878 | tonight | Gate 2 fail |
| G1TE GLM + logit TE | 0.831408 | Dec 8 | +0.00035 vs G1 |
| A0 raw LightGBM | 0.835054 | 0.83657 | baseline |

**Wall:** every new leg since B2 fails Gate 2 next to {TE1, TF1}. New families on the same inputs add nothing.
**Instrument:** seed floor 0.000044 · public paired SD 0.000219 · fit without degraded anchors: σ/slope **0.000242**
(σ 0.000205 = the public split's own noise) → **gate 0.00025**.
**GPU week Dec 5–11:** **19:47 / 30 h** (Kaggle meter, 03:35Z), ~10 h left, resets **Sat Dec 12 00:00 UTC**.
M0 and MTE (MLP, <1 h each) **queued on Kaggle's T4 queue since 01:31Z**.
**Public rank:** 380 / 955 (top 40%), B2 0.83807 · #1 0.83945 · #100 0.83889.
**Submissions:** tonight (Dec 7) B3 TP1 TD1 CB1 B4 (full) · Dec 8: CBTE G1TE M0 MTE B5 (B5 dropped if it equals B4; then CB0) ·
Dec 9: CB0 L3TEI.

**Decision at CP1:** gate **0.00025**, base **L3TEI**, Phase 2 = pair keys, residual lookup on L3TEI, TF1 variants after the GPU reset.
*Default if unanswered by Dec 7 12:00 UTC: all three as stated; Phase 2 starts.*
