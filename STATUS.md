# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-12 02:50 UTC · PHASE 3 (a) running (fill the Dec 12 slots) · CP2 today · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **B6** stack TE1+TF1+RM5, C 0.01 | 0.837183 | 0.83829 | Final-A pool candidate (CP2 default) |
| B7 B6 + RM5e4 | 0.837223 | **0.83833** | public best; tie with B6 (0.2 SD) |
| B11 B9 + every Gate-2 failure | **0.837247** | tonight | best OOF; +0.000024 over B7, under the 0.00025 gate |
| B9 TE1+TF1+all 7 RealMLP | 0.837214 | tonight | more RealMLP runs past RM5e4 add nothing |
| B10 Caruana climb on B9's legs | 0.837224 | tonight | picks 4 legs; same as B7 |
| **RM5** RealMLP | 0.836811 | 0.83816 | best single |

**Phase 3 (a):** stacks done in 2 min on oci-free. All three are OOF ties (0.83721–0.83725). GPU: RMNT (RealMLP without TE) and RM5e2 (2 epochs) are on Kaggle T4, watched by oci-free `gpu5`, then Gate 2 vs {TE1, TF1, RM5}.
**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219.
**GPU week Dec 12–18:** ~1 h in flight / 30 h; resets Sat Dec 19 00:00 UTC. ~5.4 h of last week went unused.
**Public rank:** 506 / 1491 · B7 0.83833 · #100 0.83898 · #1 0.83945.
**Submissions:** Dec 11 done (B7 0.83833, RM7 0.83815, RM5e4 0.83811, L3TA 0.83789, L3TP 0.83778) · **tonight (Dec 12): B11 B10 B9 + RMNT RM5e2 if they land** (fallback L3FL, L3CD) · Dec 13: nothing banked yet.

**Next:** TabM learner on RM5's view (GPU, Dec 13), then B12 = B6 pool + Gate-2 passers.
**Decision: CP2 today.** *Default if unanswered by Dec 13 12:00 UTC: tree base L3TEI; pool = B6's legs {TE1, TF1, RM5}; Phase 4 on its calendar date.*
