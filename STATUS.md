# STATUS: S6E12 (employee attrition, ROC AUC)

**2027-01-01 · CONTEST OVER · private rank 327 / 3525 (top 9.3%, preliminary), up from public 912 · FB1p counted at 0.83884 · B26 0.83847**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ (top of Experiments: 5-day submission slots; hover a slot for its model card)

| | OOF | Public | Note |
|---|---|---|---|
| **FB1p** B13 legs + public pool (186) | **0.837809** | **0.83880** | **Final A** (you approved Dec 27) |
| **B26** B13 + FO1 | **0.837386** | **0.83851** | **Final B**, ours only, the safety pick: +0.000128 vs B13 (6.7 SE, all 5 folds) |
| **B13** B11 + TM1 | **0.837259** | **0.83835** | the ours-only pick until Dec 27, replaced by B26 |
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

*(In the notes below, dated before Dec 27, "Final A" was the ours-only pick and "Final B" the public blend. The labels are now swapped.)*

**Phase 4: the public blend (README 2026-12-20 c/d/e, 2026-12-21, 2026-12-22).**
- **FB1** (B13's 15 legs + 191 fold-verified public models): OOF **0.837815** (+0.000556 vs B13), public **0.83880**, our best by 0.00045. The large OOF gaps reproduce on public at almost the same size: FB1d −0.00031 OOF vs −0.00028 public, FB5 = B13 on both. So no leak.
- **Concentration answered.** Dropping the whole super-bank costs 56% of the gain. Dropping any one of its authors costs at most 15%, and the five author groups together cost 30%. The bank's value is redundant breadth, not one person's models.
- **Robustness.** Rank-logit inputs (FB7) are −0.000068 worse, so the plain logit stays. **FB1p** (FB1 minus two banks that add nothing) ties FB1 with 20 fewer legs, which makes it the default Final B. FB8 (FB1 + 44 more of ours) fails (−0.000011).
- **Wave 2** (you approved Dec 22): 30 banks, but only 8 new fold-verified members survive the audit; most were copies of super-bank members. **FB6** (B13 + all 199 verified) ties FB1 at +0.000023 (under the 0.000044 floor). **FB9** (+ unverified) gains +0.000082 over FB6, above the alignment gate, so it reads as fold leakage: never a final.

**Public Dec 22–23:** all 10 FB variants 0.83874–0.83882, inside noise; FB1p 0.83880 = FB1. **CP4 passed in silence: Final A = B13, Final B = FB1p.**
- **Meta and families (Dec 24):** the residual meta-stack FM3 fails (−0.000038; third null, closed); disagreement features FB1m tie (+0.000016). Removing a public family from FB1p costs: generative −0.000178, trees −0.000077, GLMs −0.000069, nets −0.000006. Trees carry negative net stack weight yet help, so weights aren't contributions.
- **Inside the families:** fixed-order generative models −0.000079 and 46 plain-named trees −0.000076 when removed. **All of that tree effect is one bank's 11 trees** (amanatar: −0.000090; the other 35 tie at +0.000017); token/TE trees, GLM-boost and a 2nd TabM seed all tie. The strongest solo techniques are redundant.

**Public Dec 24–25:** FB runs 0.83874–0.83884, inside noise. **Dec 26:** 0.83880–0.83884, inside noise. **Dec 27:** FAfo 0.83868, FAgn 0.83866, B26 0.83851, B27 0.83851, FO1 0.83836; the blends move the same way as on OOF. **Dec 28:** FBfo 0.83881, FBnat 0.83883, FBnot 0.83881, FBnam 0.83884, FO1L 0.83840: all inside noise. **Dec 29:** FBnro 0.83880, FBln 0.83878, FBlx 0.83874, FAam 0.83839, FAot 0.83850: nothing contradicts OOF, and amanatar's trees now lean positive on public in two pools. **Dec 30:** FBw2 0.83882, FAro 0.83864, FAgl 0.83872, FAgb 0.83874, FBh1 0.83878: every sign matches OOF. **Dec 31:** FBh2 0.83879, FBhm 0.83882, FAnn 0.83870, FBav 0.83871, FBcl 0.83872: no surprises.
- **Last 20, main reads:** 15 fixed-order generative models added to B13 give 75% of FB1p's gain (+0.000413). A 73-leg lean pool is within 0.00004 of the 186-leg one. C from 0.003 to 0.03 changes nothing. FBw2 (+10 wave-2 members) +0.000020: tie. **Finals unchanged.**
**Our own generative model is done** (README 2026-12-27 b). FO1 scores 0.836819 alone, level with our best single model. Added to B13 (B26) it gains +0.000128 and passes the gate. It adds nothing to FB1p (FBfo +0.000009), so the public blend is unchanged.
**Risk in FB1p (settled Jan 1: harmless, its OOF gain did not carry over):** FB1p gets 0.00009 OOF from amanatar's trees, while FB1a (without that bank) scored higher on public (2.5 SD, partly selection). New: those trees add only +0.000034 to B13 and carry negative net weight, so they act as corrections, which leans against a simple leak. Not settled, and public can't settle it. You chose FB1p; B26 uses no public files, so it covers this risk.
**Private (Jan 1, README 2027-01-01):** FB1p 0.83884 (predicted 0.83903), B26 0.83847 (0.83860), B13 0.83837 (0.83848). Our best file in hindsight was only 0.00003 better. OOF predicted private gaps better than public did. First place 0.83952.
**Post-mortem:** WRITEUP.md, and the playbook is updated. Main lesson: our GPT-2 was trained for 3 epochs and closed after a missed gate; teams that ran 16–24 epochs got 0.8374–0.8375 from it alone and placed 17th to 101st.
**Closed out (Jan 1):** the four VM cron lines are removed and the GitHub repo is public. Nothing is scheduled.

**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219.
**GPU week Dec 26–Jan 1:** ~2.1 / 30 h used.
**Public rank:** **912 / 3525 (top 26%)** · best **0.83886 (FB1a)** · #100 0.84630 · #1 0.84810. 148 teams sit at 0.844+ using a public method that reconstructs the public labels from ~900 scored files; its author reports losing 0.002–0.006 on private in simulation. Not used here.

**Phase 3 verdict so far:** 8 families have failed Gate 2 by about −0.0001: FT, NODE, TabR, two GAMs, and TabPFN twice. The pool already carries the nearly additive structure plus the income lookup. Remaining gains are in Final-A hardening (seed bags, stack vs rank-mean) and Phase 4 (public pool). CP3 is Dec 19 and can come earlier.

**Next check-ins (UTC):** none; contest closed.
