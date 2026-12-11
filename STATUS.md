# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-11 01:20 UTC · PHASE 2 between batches ((a)–(c) done; Dec 9–10 public read) · CP2 Dec 12 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **B6** stack TE1+TF1+RM5, C 0.01 | **0.837183** | **0.83829** | +0.000177 OOF / +0.00022 public over B2: signs agree, public is 1 SD |
| B8 stack TF1+RM5 | 0.837148 | 0.83827 | B6 minus TE1: tie on OOF and public; a CP2/CP3 pool question |
| B2 stack TE1+TF1 | 0.837006 | **0.83807** | champion on record until CP2 |
| **RM5** RealMLP (public TE view + floor cats + int flags) | 0.836811 | 0.83816 | best single of ours; recipe saturated (n_ens, epochs, seeds null) |
| TF1 target-first GPT-2 LM | 0.836653 | 0.83760 | |
| L3TEI (3 leaves + income TE) | 0.836357 | 0.83760 | tree base: every feature probe since is null |

**Phase 2 so far:**
- The win: RealMLP + floor(v) categoricals + the public TE view → RM5, which passes Gate 2 (+0.000165) and gives B6.
- Closed on trees: lookup pairs, original rows, teacher, int flags, score gaps, relative income, career diffs, floor cats, all-column TE. Trees are saturated on these inputs.
- LM capacity closed (TF4f0). RealMLP recipe saturated (RM7, RM5e4, RM5s1). RealMLP seed SD ~0.00002.

**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219.
**GPU week Dec 5–11:** ~24.6 / 30 h used, ~5.4 h left, **nothing planned** (proposal: TabM on RM5's view); resets **Sat Dec 12 00:00 UTC**.
**Public rank:** 477 / 1390 (field growing; our best unchanged) · B6 0.83829 · #100 0.83897 · #1 0.83945.
**Submissions:** Dec 10 done (RM6 0.83812, RM3 0.83810, B8 0.83827, RM5s1 0.83815, GTA 0.83654) · tonight (Dec 11) auto-fill L3TP B7 L3TA RM5e4 RM7 · **Dec 12: nothing banked (5 idle slots unless a batch lands)**.

**Next decision: CP2, Dec 12.** Adopted base, the pool (B6 vs B8), and whether to bring Phase 4 (public pool) forward.
*Default if unanswered by Dec 13 12:00 UTC: tree base L3TEI; pool = B6's legs {TE1, TF1, RM5}; Phase 4 on its calendar date.*
