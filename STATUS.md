# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-16 15:10 UTC · PHASE 3 (c): GAMs + TabR read (all fail Gate 2); TP2 running; Phase 3 at the wall · CP3 Dec 19 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ (new: "Schedule and check-ins" panel)

| | OOF | Public | Note |
|---|---|---|---|
| **B13** B11 + TM1 | **0.837259** | **0.83835** | best OOF and best public (tied with B15, M2) |
| B15 B13 + FT1 + NO1 | 0.837252 | 0.83835 | tie; the stack gives the new families negative weight |
| **B6** stack TE1+TF1+RM5, C 0.01 | 0.837183 | 0.83829 | Final-A pool (CP2 default) |
| **RM5** RealMLP | 0.836811 | 0.83816 | best single |
| FT1 FT-Transformer / NO1 NODE | 0.835186 / 0.834966 | 0.83761 / 0.83660 | Gate 2 fail; ftt, node closed |
| **GA1** EBM (GA2M) on raw columns | 0.836299 | tonight | beats 3-leaf LightGBM with no TE; Gate 2 fail (ADD −0.000065) |
| GA0 LightGBM GAM / TR1c RealTabR | 0.835235 / 0.835832 | tonight | Gate 2 fail; gam, tabr closed |
| B16 B13 + GA0 GA1 TR1c | 0.837253 | tonight | = B13; new legs get negative weights |

**A lost day (Dec 15):** TR1 died on a missing `skorch`, then TR1b ran out of T4 memory 20 min after launch. Nothing looked until Dec 16. The GPU was idle ~24 h, and tonight had 1 eligible run for 5 slots. Fixes: TabR `memory_efficient` (VM smoke OK), and a **VM cron check-in every 2 h** (`scripts/vm_checkin.py`). It records whether the GPU is busy, which chains are alive, tonight's fill count and any failed chains, and the dashboard shows it. Its first run flagged all four problems.

**In flight:** Kaggle T4 (gpu10): **TP2** TabPFN 3.5 on TE1's view, RUNNING since 09:10Z, ~9 h; Gate 2 then queued for Dec 17. This is the last open family variant.
oci-free CPU (cpu8) banks Dec 17: **R6** rank-mean of B6's legs 0.837148 (−0.000035 vs the stack) and **R13** rank-mean of B13's legs 0.837071 (−0.000188) are done. These are the Final-A recipe question for CP3. **L3TEIs1** and **GA1s1** seed twins are running.

**What Phase 3 (c) taught:** the signal is nearly additive. EBM's per-feature curves plus 10 pairs on raw columns (0.8363) match LightGBM *with* the income TE. But the pool already has that structure: 7 families in a row fail Gate 2 by about −0.0001. Phase 3 is at the wall on our own legs, and Phase 4 (public pool) is where the gap to #100 (0.83906) lies. CP3 is Dec 19; it can come earlier if you want.

**Tonight (Dec 16 23:15Z):** 5/5 queued: B16 TR1c GA1 GA0 L3OX (check-ins 09:12–15:10Z: no alerts).
**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219 (RM1s vs RM1: 0.00004).
**GPU week Dec 12–18:** ~7.9 / 30 h (+ TP2 ~9 h); resets Sat Dec 19 00:00 UTC.
**Public rank:** 698 / 1914 · B13 0.83835 · #100 0.83906 · #1 0.84164.
**Submissions:** 75 used, none idle on past days.

**Next check-ins (UTC):** 20:00 fill guard (tonight 5/5; confirm cpu8 banked Dec 17) · Dec 17 00:30 public backfill · TP2 lands ~18:30Z.
