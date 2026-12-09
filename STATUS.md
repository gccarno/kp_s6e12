# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-09 01:30 UTC · PHASE 2 between batches (a) done, (b) to plan · CP2 Dec 12 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **B2** stack TE1+TF1, C 0.01 | 0.837006 | **0.83807** | champion; B4 tie |
| **TF1** target-first GPT-2 LM | 0.836653 | 0.83760 | best single of ours |
| RM1 RealMLP + all-column TE | 0.836417 | Dec 9 | Gate 1 +0.00115 over RM0; **Gate 2 fail** (ADD +0.000017) |
| L3TEI (3 leaves + income TE) | 0.836357 | Dec 9 | Phase 2 base, unchanged |
| *public RealMLP (diagnostic only)* | *0.836801* | — | same ranks as RM1 (corr 0.998), 0.0004 stronger → passes Gate 2 |

**Phase 2 (a) results (README 2026-12-09):** no Gate-2 pass, no B6.
- Closed: teacher (L3T0 −0.000066), origin_extra (L3OX +0.000038), LM capacity (TF4f0 +0.000232 < 0.0003 pilot gate).
- Open: why the public RealMLP is 0.0004 stronger than ours. That's a recipe diff, the one lead that clears Gate 2.

**Instrument:** gate **0.00025** OOF · seed floor 0.000044 · public paired SD 0.000219.
**GPU week Dec 5–11:** ~24.6 / 30 h used, ~5.4 h left; resets **Sat Dec 12 00:00 UTC**.
**Public rank:** 462 / 1170 · B2 0.83807 · #1 0.83945 · #100 0.83891.
**Submissions:** Dec 8 scored (CB0 CBTE G1TE M0 MTE, all on the fit; MLP offset high, provisional). Dec 9 queued: L3TEI RM1 L3OX L3T0 RM0. **Dec 10–12: nothing banked yet.**

**Next decision: CP2, Dec 12.** Adopted base (L3TEI), the Gate-2 pool, and whether to bring the public pool (Phase 4) forward.
*Default if unanswered by Dec 13 12:00 UTC: base L3TEI; pool {TE1, TF1}; Phase 4 on its calendar date.*
