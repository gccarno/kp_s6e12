# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-09 04:00 UTC · PHASE 2 between batches ((a)–(c) done) · CP2 Dec 12 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **B6** stack TE1+TF1+RM5, C 0.01 | **0.837183** | tonight | +0.000177 over B2 (8 paired SD), below the 0.00025 shipping gate |
| B8 stack TF1+RM5 | 0.837148 | Dec 10 | B6 minus TE1: near-tie, a CP2/CP3 pool question |
| B2 stack TE1+TF1 | 0.837006 | **0.83807** | champion on record until CP2 |
| **RM5** RealMLP (public TE view + floor cats + int flags) | 0.836811 | tonight | best single of ours; recipe saturated (n_ens, epochs, seeds null) |
| TF1 target-first GPT-2 LM | 0.836653 | 0.83760 | |
| L3TEI (3 leaves + income TE) | 0.836357 | tonight | tree base: every feature probe since is null |

**Phase 2 so far:**
- The win: RealMLP + floor(v) categoricals + the public TE view → RM5, which passes Gate 2 (+0.000165) and gives B6.
- Closed on trees: lookup pairs, original rows, teacher, int flags, score gaps, relative income, career diffs, floor cats, all-column TE. Trees are saturated on these inputs.
- LM capacity closed (TF4f0). RealMLP recipe saturated (RM7, RM5e4, RM5s1). RealMLP seed SD ~0.00002.

**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219.
**GPU week Dec 5–11:** ~26 / 30 h used (meter lags the RM kernels); resets **Sat Dec 12 00:00 UTC**.
**Public rank:** 466 / 1173 · B2 0.83807 · #100 0.83892.
**Submissions:** tonight (Dec 9) B6 RM5 RM2 L3TEI RM1 · Dec 10 RM6 RM3 B8 RM5s1 GTA · Dec 11–12 auto-fill.

**Next decision: CP2, Dec 12.** Adopted base, the pool (B6 vs B8), and whether to bring Phase 4 (public pool) forward.
*Default if unanswered by Dec 13 12:00 UTC: tree base L3TEI; pool = B6's legs {TE1, TF1, RM5}; Phase 4 on its calendar date.*
