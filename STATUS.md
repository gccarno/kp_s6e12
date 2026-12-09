# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-09 03:30 UTC · PHASE 2 batch (c) running · CP2 Dec 12 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **B6** stack TE1+TF1+RM5, C 0.01 | **0.837183** | tonight | +0.000177 over B2 (8 paired SD), below the 0.00025 shipping gate |
| B2 stack TE1+TF1, C 0.01 | 0.837006 | **0.83807** | champion on record until CP2 |
| **RM5** RealMLP + public TE view + floor cats + int flags | 0.836811 | tonight | best single of ours; Gate 2 ADD +0.000165 (8 SD) |
| TF1 target-first GPT-2 LM | 0.836653 | 0.83760 | |
| L3TEI (3 leaves + income TE) | 0.836357 | tonight | tree base, unchanged |

**Phase 2 (b) results (README 2026-12-09 c):**
- RealMLP ladder: floor(v) as a categorical is the missing input (RM2 +0.000264). RM2–RM6 all pass Gate 2; RM5 matches the public RealMLP.
- Fingerprint features on trees: all null (int flags +0.000013, gaps, relative income, career diffs; floor cats −0.000167). Axis closed on trees.

**Running (oci-free tmux `gpu4` / `cpu4`):** RM7 (n_ens 16), RM5e4 (4 epochs), RM5s1 (seed) on T4; L3TA, L3TP, GTA (all-column TE on trees and GLM) on the VM. Gate 2 vs {TE1, TF1, RM5} → B7 if any passes.

**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), RealMLP seed pair 0.000001 · public paired SD 0.000219.
**GPU week Dec 5–11:** ~26 / 30 h used; resets **Sat Dec 12 00:00 UTC**.
**Public rank:** 466 / 1173 · B2 0.83807 · #100 0.83892.
**Submissions:** tonight (Dec 9) B6 RM5 RM2 L3TEI RM1. Dec 10–12 auto-fill from 20+ banked probes.

**Next decision: CP2, Dec 12.** Adopted base, the pool (B6's {TE1, TF1, RM5} + whatever (c) adds), and whether to bring Phase 4 (public pool) forward.
*Default if unanswered by Dec 13 12:00 UTC: tree base L3TEI; pool = B6's legs + Gate-2 passers; Phase 4 on its calendar date.*
