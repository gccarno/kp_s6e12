# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-16 20:10 UTC · PHASE 3: every new family fails Gate 2 (tfm now closed too); GPU on a TabM seed bag for Final A · CP3 Dec 19 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **B13** B11 + TM1 | **0.837259** | **0.83835** | best OOF and best public (tied with B15, M2) |
| **B6** stack TE1+TF1+RM5, C 0.01 | 0.837183 | 0.83829 | Final-A pool (CP2 default) |
| R6 / R13 rank-means of B6 / B13 legs | 0.837148 / 0.837071 | Dec 17 | stack beats rank-mean by 0.00004 (3 legs) / 0.00019 (15 legs) |
| **RM5** RealMLP | 0.836811 | 0.83816 | best single |
| **TP2** TabPFN on TE1's view | 0.835014 | Dec 17 | Gate 2 fail (ADD −0.000136); tfm closed |
| GA1 EBM / GA0 LGB-GAM / TR1c RealTabR | 0.836299 / 0.835235 / 0.835832 | tonight | Gate 2 fail; gam, tabr closed |
| B16 B13 + GA0 GA1 TR1c | 0.837253 | tonight | = B13 |
| L3TEIs1 L3TEI at seed 1 | 0.836341 | Dec 17 | −0.000016 vs L3TEI: public seed floor read |

**In flight:**
- Kaggle T4 (gpu11, launched 20:04Z): **TM1s1**, TabM at seed 1, ~1.2 h. It is followed by **TMb**, the 2-seed rank-mean.
  - Why this run: TM1 is the largest weight in the B16 stack and nearly passed Gate 2 (1.9 SD). Averaging two seeds should remove some of its seed noise.
  - Gate: if TMb passes Gate 2, it replaces TM1 in Final A.
- oci-free CPU (cpu8): **GA1s1**, the EBM seed twin, is the last Dec 17 bank. It is due ~20:30Z.

**Tonight (Dec 16 23:15Z):** 5/5 queued: B16 TR1c GA1 GA0 L3OX. The 20:02Z check-in raised one alert, "GPU idle", and gpu11 fixed it.
**Dec 17:** TP2 (queued) + R6 R13 L3TEIs1 GA1s1 (auto-fill) = 5/5.
**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219.
**GPU week Dec 12–18:** ~16.2 / 30 h; ~13.8 h left; resets Sat Dec 19 00:00 UTC.
**Public rank:** 698 / 1914 · B13 0.83835 · #100 0.83906 · #1 0.84164.

**Phase 3 verdict so far:** 8 families have failed Gate 2 by about −0.0001: FT, NODE, TabR, two GAMs, and TabPFN twice. The pool already carries the nearly additive structure plus the income lookup. Remaining gains are in Final-A hardening (seed bags, stack vs rank-mean) and Phase 4 (public pool). CP3 is Dec 19 and can come earlier.

**Next check-ins (UTC):** ~22:30 gpu11 result · Dec 17 00:30 scheduler log + public backfill.
