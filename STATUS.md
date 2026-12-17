# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-17 01:50 UTC · PHASE 3: every new family fails Gate 2; the TabM seed bag passes Gate 2 but ties in the stack · CP3 Dec 19 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ (top of Experiments: 5-day submission slots; hover a slot for its model card)

| | OOF | Public | Note |
|---|---|---|---|
| **B13** B11 + TM1 | **0.837259** | **0.83835** | best OOF and best public (tied with B15, M2) |
| **B6** stack TE1+TF1+RM5, C 0.01 | 0.837183 | 0.83829 | Final-A pool (CP2 default) |
| R6 / R13 rank-means of B6 / B13 legs | 0.837148 / 0.837071 | Dec 17 | stack beats rank-mean by 0.00004 (3 legs) / 0.00019 (15 legs) |
| **RM5** RealMLP | 0.836811 | 0.83816 | best single |
| **TP2** TabPFN on TE1's view | 0.835014 | Dec 17 | Gate 2 fail (ADD −0.000136); tfm closed |
| GA1 EBM / GA0 LGB-GAM / TR1c RealTabR | 0.836299 / 0.835235 / 0.835832 | 0.83753 / 0.83683 / 0.83753 | Gate 2 fail; gam, tabr closed |
| B16 B13 + GA0 GA1 TR1c | 0.837253 | 0.83835 | = B13 on OOF and public |
| L3TEIs1 L3TEI at seed 1 | 0.836341 | Dec 17 | −0.000016 vs L3TEI: public seed floor read |
| **TMb** TabM 2-seed rank-mean | 0.836826 | Dec 17 | Gate 2 **pass** (3.5 SD); TM1s1 alone passes (2.8 SD) where TM1 got 1.9 SD |
| B17 B13 with TMb for TM1 | 0.837261 | Dec 18 | +0.000002 vs B13: tie; the 15-leg stack already averages seed noise |
| B18 B13 without TF1 | 0.837186 | Dec 18 | −0.000072 (5.5 SD): TF1 is load-bearing |
| B19 one leg per family (8) | 0.837217 | Dec 18 | −0.000042 (5 SD): the RealMLP variants earn their place |

**In flight:** nothing, deliberately. The only Final-A seed work left is a TF1 twin (5 fold kernels), and B17 showed seed bags don't move the stack. The ~12.5 GPU-h left this week wait for your CP3 call.

**What gpu11 taught:** TM1's near-miss (1.9 SD) was seed noise: its seed-1 twin passes at 2.8 SD and the 2-seed bag at 3.5 SD. But putting the bag into the 15-leg stack moves nothing (B17 = B13), because the stack's other 14 legs already average that noise away. A Gate-2 pass in the 3-leg test pool does not guarantee a gain in the full stack. Final A stays the B13 recipe, and the B18/B19 ablations show every one of its 15 legs is needed.

**Dec 16 (done):** 5/5 submitted, 0 unfilled.
**Tonight (Dec 17 23:15Z):** 5/5 queued: TP2 TMb R6 R13 L3TEIs1. **Dec 18:** 5/5 banked: B19 B18 B17 TM1s1 GA1s1.
**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219.
**GPU week Dec 12–18:** ~17.5 / 30 h; ~12.5 h left; resets Sat Dec 19 00:00 UTC.
**Public rank:** 726 / 1985 · B13 0.83835 · #100 0.83906 · #1 0.84164.

**Phase 3 verdict so far:** 8 families have failed Gate 2 by about −0.0001: FT, NODE, TabR, two GAMs, and TabPFN twice. The pool already carries the nearly additive structure plus the income lookup. Remaining gains are in Final-A hardening (seed bags, stack vs rank-mean) and Phase 4 (public pool). CP3 is Dec 19 and can come earlier.

**Next check-ins (UTC):** VM cron every 2 h · Dec 17 20:00 fill guard (Dec 18 already 5/5) · Dec 18 00:30 public read of R6/R13/TMb/L3TEIs1.
