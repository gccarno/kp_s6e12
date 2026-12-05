# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-05 · Phase 1 (instrument + leak audit) · CP1 Dec 6 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **A0** raw LightGBM (`e8df0116`) | **0.835054** | **0.83657** | baseline / champion |
| A0s1–A0s5 seeds | 0.834972 – 0.835096 | 0.83662 – 0.83678 | seed floor |
| **B2** stack TE1+TF1, C 0.01 | **0.837006** | tonight | best OOF (B3 with L3TE: 0.836997, null) |
| **B1st** stack L7+TF1, C 0.01 | 0.836828 | **0.83788** | best public |
| **TF1** target-first LM (GPU, 5 folds) | 0.836653 | tonight | best single model |
| L3TE (L3 + income/overtime TE) | 0.836385 | tonight | capacity + lookup add |
| TE1 / TEI (L7 + TE; income only) | 0.836210 / 0.836189 | 0.83763 / tonight | income carries the lookup |
| L3 / L7LR / GB1 | 0.836058 / 0.835919 / 0.835912 | 0.83719 / 0.83725 / 0.83708 | capacity; nulls vs L7 |
| L7 num_leaves 7 / TEN (TE control) | 0.835850 / 0.835848 | 0.83732 / Dec 6 | control null as predicted |
| PK1 (L7 + income profile) / DG1 (digits) | 0.836018 / 0.835935 | Dec 6 | profile half of TE; digits null |
| T0 teacher / NC1 (income as categorical) | 0.834817 / 0.833139 | Dec 6 | both hurt (−0.00024 vs A0, −0.0027 vs L7) |
| X1TE / X1 xgb / G1 GLM | 0.835499 / 0.835139 / 0.831056 | tonight / 0.83661 / 0.83268 | lookup gain same in xgb |
| D1 / D2 / D3 degraded | 0.8050 / 0.7564 / 0.8337 | 0.8091 / 0.7598 / 0.8351 | low anchors for the fit |

**Instrument:** seed floor **0.000044** · paired public SD **0.000219** · OOF→LB fit (20 pairs):
σ/slope **0.000477** (was 0.000506 at 15; still inflated by D1/D2).
**Week-1 audits:** leak check **none**. Lookup: monthly_income is a real key (TE +0.00034, family-independent;
negative control null). Smoothing matters: as a raw categorical it overfits. Teacher hurts. GReaT fingerprint: same GPT-2 generator as S6E11.

**GPU (week Dec 5–11, resets Sat Dec 12 00:00 UTC):** 0 / 30 h at reset. Running: TP1 TabPFN (~8.5 h) and the
TDR → TD1 distilgpt2 LM chain (~14 h), ~23 h planned. Last week used 21.2 h.
**Public rank:** 342 / 777 (B1st 0.83788).
**Submissions:** tonight (Dec 5) TF1 B2 L3TE TEI X1TE · Dec 6 TEN PK1 T0 NC1 DG1 · Dec 7 slot 1: B3.

**Decision at CP1 (Dec 6):** freeze the gate. *Default by Dec 7 12:00 UTC: gate = max(σ/slope, 4× seed SD =
0.000176); Phase 2 starts.*
