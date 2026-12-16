# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-16 02:00 UTC · PHASE 3 (c): GAMs + TabR retry running · CP3 Dec 19 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ (new: "Schedule and check-ins" panel)

| | OOF | Public | Note |
|---|---|---|---|
| **B13** B11 + TM1 | **0.837259** | **0.83835** | best OOF and best public (tied with B15, M2) |
| B15 B13 + FT1 + NO1 | 0.837252 | 0.83835 | tie; the stack gives the new families negative weight |
| **B6** stack TE1+TF1+RM5, C 0.01 | 0.837183 | 0.83829 | Final-A pool (CP2 default) |
| **RM5** RealMLP | 0.836811 | 0.83816 | best single |
| FT1 FT-Transformer / NO1 NODE | 0.835186 / 0.834966 | 0.83761 / 0.83660 | Gate 2 fail; ftt, node closed |

**A lost day (Dec 15):** TR1 died on a missing `skorch`, then TR1b ran out of T4 memory 20 min after launch. Nothing looked until Dec 16. The GPU was idle ~24 h, and tonight had 1 eligible run for 5 slots. Fixes: TabR `memory_efficient` (VM smoke OK), and a **VM cron check-in every 2 h** (`scripts/vm_checkin.py`). It records whether the GPU is busy, which chains are alive, tonight's fill count and any failed chains, and the dashboard shows it. Its first run flagged all four problems.

**In flight (Phase 3 c, pre-registered README 2026-12-16):**
- Kaggle T4 (gpu9): **TR1c** RealTabR (retrieval), RUNNING since 01:55Z, ~5 h. Gate 2 vs {TE1, TF1, RM5}.
- oci-free CPU (cpu7): **GA0** LightGBM GAM (one feature per tree), then **GA1** EBM (GA2M). Gate 2 each, then **B16** (B13 + whatever landed), then tonight's queue.
- Why GAMs: 3-leaf trees beat 63-leaf trees by +0.001, so the signal is low-order. An additive model may be the right shape and err differently.

**Tonight (Dec 16 23:15Z):** queue B16 TR1c GA1 GA0 L3OX → 5/5 once cpu7 finishes. Fill-guard check-in at 20:00Z.
**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219 (RM1s vs RM1: 0.00004).
**GPU week Dec 12–18:** ~2.7 / 30 h; resets Sat Dec 19 00:00 UTC.
**Public rank:** 683 / 1887 · B13 0.83835 · #100 0.83906 · #1 0.84164.
**Submissions:** 75 used, none idle on past days.

**Next check-ins (UTC):** 09:00 read TR1c + GA1 and launch the next GPU job · 15:00 B16 + ritual · 20:00 fill guard · Dec 17 00:30 public backfill.
