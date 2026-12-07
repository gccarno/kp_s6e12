# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-07 00:55 UTC · Phase 1 (instrument + leak audit) · CP1 write-up due · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **A0** raw LightGBM (`e8df0116`) | **0.835054** | **0.83657** | baseline |
| A0s1–A0s5 seeds | 0.834972 – 0.835096 | 0.83662 – 0.83678 | seed floor |
| **B2** stack TE1+TF1, C 0.01 | **0.837006** | **0.83807** | best OOF and best public |
| B1st stack L7+TF1, C 0.01 | 0.836828 | 0.83788 | previous best |
| B3 stack L3TE+TF1 | 0.836997 | tonight | null vs B2 |
| **TF1** target-first GPT-2 LM (GPU) | 0.836653 | 0.83760 | best single model |
| TD1 distilgpt2 LM (GPU) | 0.836278 | tonight | Gate 2 null next to TF1 |
| TP1 TabPFN raw cols (GPU) | 0.834878 | tonight | Gate 2 fail (ADD −0.00021) |
| L3TE / TE1 / TEI | 0.836385 / 0.836210 / 0.836189 | 0.83760 / 0.83763 / 0.83761 | lookup (income TE) |
| PK1 / DG1 / TEN | 0.836018 / 0.835935 / 0.835848 | 0.83741 / 0.83727 / 0.83732 | profile half of TE; digits, control null |
| X1TE xgb / T0 teacher / NC1 | 0.835499 / 0.834817 / 0.833139 | 0.83733 / 0.83638 / 0.83503 | teacher and raw-categorical hurt |

**Instrument:** seed floor **0.000044** · paired public SD **0.000219** · OOF→LB fit (30 runs): slope 0.967,
σ/slope **0.000418** (Spearman 0.95).
**GPU week Dec 5–11:** ~**19.7 / 30 h** used (TP1 8.5 h, TD1 + replica 11.2 h), **~10 h left**, resets **Sat Dec 12 00:00 UTC**.
Nothing running on GPU now.
**Public rank:** 358 / 909 (top 39%) with B2 0.83807 · #1 0.83945 · #100 0.83888.
**Submissions tonight (Dec 7 23:15 UTC):** B3, TP1, TD1 queued, **2 slots still open** (nothing else eligible).

**Decision at CP1:** freeze the gate. *Default by Dec 7 12:00 UTC: gate = max(σ/slope, 4× seed SD) = 0.000418; Phase 2 starts.*
**Waiting on you:** "go" for CPU runs CB0, CB1, L3TEI, B4 (would fill tonight's 2 open slots); a use for the ~10 GPU hours left.
