# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-13 01:20 UTC · PHASE 3 (a2): TabM running · CP2 default applies Dec 13 12:00 UTC · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ (new: "Slots today" tile + "Daily submissions" section)

| | OOF | Public | Note |
|---|---|---|---|
| **B6** stack TE1+TF1+RM5, C 0.01 | 0.837183 | 0.83829 | Final-A pool candidate (CP2 default) |
| B7 B6 + RM5e4 | 0.837223 | **0.83833** | public best |
| B11 B9 + every Gate-2 failure | **0.837247** | 0.83832 | best OOF; all stacks B7–B11 tie on public too |
| B9 / B10 | 0.837214 / 0.837224 | 0.83832 / 0.83832 | |
| **RM5** RealMLP | 0.836811 | 0.83816 | best single; RealMLP variants closed (RMNT 0.83787, RM5e2 0.83802) |

**In flight:** **TM1** = TabM-D on RM5's view, Kaggle T4 (queued 01:12Z), watched by oci-free `gpu6` → Gate 2 vs {TE1, TF1, RM5} → **B12** if it passes. Pre-registered: solo 0.8360–0.8368, ADD +0.00003 to +0.00012.
**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219.
**GPU week Dec 12–18:** ~0.2 h counted / 30 h (RealMLP kernels now counted too); resets Sat Dec 19 00:00 UTC.
**Public rank:** 557 / 1591 · B7 0.83833 · #100 0.83898 · #1 0.83945.
**Submissions:** 60 / 60 slots used so far, none idle · **tonight (Dec 13): 5/5 banked.** TM1 (and B12) go first if they land; the rest are never-submitted tree probes L3FL L3CD L3RI (L3SG L3NI if TabM misses) · Dec 14: nothing new banked yet.

**Next:** after TM1, decide the next family (FT-Transformer, or TabM variants if TM1 passes).
**Decision: CP2.** *Default if unanswered by Dec 13 12:00 UTC: tree base L3TEI; pool = B6's legs {TE1, TF1, RM5}; Phase 4 on its calendar date.*
