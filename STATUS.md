# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-04 · Phase 1 (instrument + leak audit) · CP1 Dec 6 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **A0** raw LightGBM (`e8df0116`) | **0.835054** | **0.83657** | baseline / champion |
| A0s1–A0s5 seeds | 0.834972 – 0.835096 | 0.83662 – 0.83678 | seed floor |
| **TF1** target-first LM (GPU, 5 folds) | **0.836653** | Dec 5 | best single model |
| B1st stack L7+TF1, C 0.01 | 0.836828 | tonight | |
| L3 / TE1 (L7 + income/overtime TE) | 0.836058 / 0.836210 | tonight | capacity + lookup leads |
| L7LR / GB1 | 0.835919 / 0.835912 | tonight | nulls vs L7 |
| **L7** num_leaves 7 (calibration) | 0.835850 | **0.83732** | best public |
| X1 xgb / G1 GLM | 0.835139 / 0.831056 | 0.83661 / 0.83268 | signal mostly additive |
| D1 / D2 / D3 degraded | 0.8050 / 0.7564 / 0.8337 | 0.8091 / 0.7598 / 0.8351 | low anchors for the fit |

**Instrument:** seed floor **0.000044** · paired public SD **0.000219** (S6E11 0.000787) · OOF→LB fit (15 pairs): slope 0.97,
σ/slope 0.000506 (inflated by D1/D2).
**Week-1 audits:** leak check **none** (axis closed). Residual lookup: monthly_income z 16, overtime z 5 (modest).
GReaT fingerprint: same GPT-2 generator as S6E11.

**GPU W1:** TFR + TF1 done (~21 T4-h). **OOF→LB fit:** 15 pairs, slope 0.97, σ/slope 0.000506 (inflated by D1/D2).
**Submissions:** tonight (Dec 4) L3 L7LR GB1 TE1 B1st · Dec 5: TF1 first.

**Decision at CP1 (Dec 6):** freeze the gate. *Default by Dec 7 12:00 UTC: gate = max(σ/slope, 4× seed SD =
0.000176); Phase 2 starts.*
