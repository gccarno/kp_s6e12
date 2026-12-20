# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-20 20:05 UTC · PHASE 4: public pool + Final B (CP3 approved; Final A = B13 frozen) · CP4 Dec 23 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ (top of Experiments: 5-day submission slots; hover a slot for its model card)

| | OOF | Public | Note |
|---|---|---|---|
| **B13** B11 + TM1 | **0.837259** | **0.83835** | best OOF and best public (tied with B15, M2) |
| **B6** stack TE1+TF1+RM5, C 0.01 | 0.837183 | 0.83829 | Final-A pool (CP2 default) |
| R6 / R13 rank-means of B6 / B13 legs | 0.837148 / 0.837071 | 0.83828 / 0.83829 | stack beats rank-mean by 0.00004 (3 legs) / 0.00019 (15 legs) |
| **RM5** RealMLP | 0.836811 | 0.83816 | best single |
| **TP2** TabPFN on TE1's view | 0.835014 | 0.83657 | Gate 2 fail (ADD −0.000136); tfm closed |
| GA1 EBM / GA0 LGB-GAM / TR1c RealTabR | 0.836299 / 0.835235 / 0.835832 | 0.83753 / 0.83683 / 0.83753 | Gate 2 fail; gam, tabr closed |
| B16 B13 + GA0 GA1 TR1c | 0.837253 | 0.83835 | = B13 on OOF and public |
| L3TEIs1 L3TEI at seed 1 | 0.836341 | Dec 17 | −0.000016 vs L3TEI: public seed floor read |
| **TMb** TabM 2-seed rank-mean | 0.836826 | Dec 17 | Gate 2 **pass** (3.5 SD); TM1s1 alone passes (2.8 SD) where TM1 got 1.9 SD |
| B17 B13 with TMb for TM1 | 0.837261 | Dec 18 | +0.000002 vs B13: tie; the 15-leg stack already averages seed noise |
| B18 B13 without TF1 | 0.837186 | Dec 18 | −0.000072 (5.5 SD): TF1 is load-bearing |
| B19 one leg per family (8) | 0.837217 | Dec 18 | −0.000042 (5 SD): the RealMLP variants earn their place |

**gpu12 done (user: 5 runs for Saturday):** TF1s1 0.836680 (+0.000027 vs TF1) and TF1b 0.836806 (+0.000153) both **fail Gate 2**. B20 (B13 with TF1b) −0.000033 and B21 −0.000066 vs B13: **Final A stays B13**. Why: TF1s1 reproduces TF1 fold for fold, so TF1's 0.0012 fold spread is fold difficulty, not seed noise. The averaged leg is smoother and the stack gives it a quarter of TF1's weight. Earlier: RM5e4s1/RM5e4b pass Gate 2 alone, B23/B24/B25 tie.

**What gpu11 taught:** TM1's near-miss (1.9 SD) was seed noise: its seed-1 twin passes at 2.8 SD and the 2-seed bag at 3.5 SD. But putting the bag into the 15-leg stack moves nothing (B17 = B13), because the stack's other 14 legs already average that noise away. A Gate-2 pass in the 3-leg test pool does not guarantee a gain in the full stack. Final A stays the B13 recipe, and the B18/B19 ablations show every one of its 15 legs is needed.

**Dec 16 (done):** 5/5 submitted, 0 unfilled.
**Dec 19 public:** B20 **0.83839** (our best public) · B21 0.83834 · B23 0.83832 (B13 0.83835) · TF1b 0.83780 · TF1s1 0.83776 (TF1 0.83760). B20 is +0.00004 on public but −0.000033 (3.3 SE) on OOF. That gap is a fifth of the public noise (paired SD 0.00022), so it is a public-only effect and Final A stays B13 (playbook rule: public never breaks an OOF tie; in S6E11 two such tie-breaks cost ~0.0003 private each).

**Phase 4 so far (README 2026-12-20 c, d).** 8 public banks are on the VM; 305 of their 555 models pass the audit.
- **FB1** (B13's 15 legs + 191 fold-verified public models): **OOF 0.837815, +0.000556 vs B13 (11 SE)**. This is the Final B candidate: inside the +0.0003..+0.0008 prediction and under the 0.0015 leak line.
- **FB2** (public only): 0.837796. Our 15 legs add just +0.00002 on top of the public pool.
- **FB3** (FB1 + 114 models whose fold split I couldn't verify): +0.000025 vs FB1 (under 1 SE). Alignment doesn't measurably matter, and there's no leak signal. FB1 stays the candidate because it's the smaller, verified pool.

**Tonight (Dec 20 23:15Z):** FB1 FB2 FB3 GA1b B25 (5/5).
**Monday (Dec 21 23:15Z): 5/5, built; a VM chain queues them at 00:05Z.** The ablations (README 2026-12-20 e), each measured against FB1:
- **FB1d** (without the super-bank) −0.000311: that one bank carries 56% of FB1's gain. Concentration is the risk to name at CP4.
- **FB1a** (without amanatar) −0.000101: amanatar is load-bearing.
- **FB1r / FB1n** (without areebbb / noir1112) ≈ 0: neither adds anything.
- **FB5** (B13 + one averaged public leg) −0.000540: only +0.000017 over B13. FB1's gain needs the stack to weight each public model separately, so **FB1 stays the Final B candidate**.
**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219.
**GPU week Dec 19–25:** ~12.3 / 30 h used; resets Dec 26 00:00 UTC. Phase 4 needs no GPU.
**Public rank:** 867 / 2361 (top 37%) · best 0.83839 (B20) · #100 0.83924 · #1 0.84256.

**Phase 3 verdict so far:** 8 families have failed Gate 2 by about −0.0001: FT, NODE, TabR, two GAMs, and TabPFN twice. The pool already carries the nearly additive structure plus the income lookup. Remaining gains are in Final-A hardening (seed bags, stack vs rank-mean) and Phase 4 (public pool). CP3 is Dec 19 and can come earlier.

**Next check-ins (UTC):** VM cron every 2 h · Dec 20 20:00 fill guard (reads the ablations) · Dec 21 00:30 public read of FB1/FB2/FB3 · Dec 23 CP4 (freeze Final B).
