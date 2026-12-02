# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-02 · Phase 1 (instrument + leak audit) · CP1 Dec 6 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **A0** raw LightGBM (`e8df0116`) | **0.835054** | **0.83657** | baseline / champion |
| A0s1–A0s5 seeds | 0.834972 – 0.835096 | 0.83662 – 0.83678 | seed floor |
| **L7** num_leaves 7 (calibration) | **0.835850** | Dec 3 | +0.0008: simpler trees win → Phase 2 lead |
| X1 xgb / G1 GLM | 0.835139 / 0.831056 | tonight | signal mostly additive |
| D1 / D2 / D3 degraded | 0.8050 / 0.7564 / 0.8337 | tonight / Dec 3 | low anchors for the fit |

**Instrument:** seed floor **0.000044** · paired public SD **0.000219** (S6E11 0.000787) · OOF→LB fit: 5 pairs,
needs ~20 (by Dec 4).
**Week-1 audits:** leak check **none** (axis closed). Residual lookup: monthly_income z 16, overtime z 5 (modest).
GReaT fingerprint: same GPT-2 generator as S6E11.

**Running:** GPU W1 chain on oci-free: TFR replica (T4, launched 16:10Z) → TF1 folds 0–4, two at a time
(~21 T4-h, done ~Dec 3 evening).
**Submissions:** tonight A0s5 G1 D2 D1 X1 · Dec 3: D3 L7 L255 LR02 MC500 (all banked).

**Decision at CP1 (Dec 6):** freeze the gate. *Default by Dec 7 12:00 UTC: gate = max(σ/slope, 4× seed SD =
0.000176); Phase 2 starts.*
