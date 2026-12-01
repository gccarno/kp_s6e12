# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-01 · Phase 0 (bootstrap) · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Where |
|---|---|---|---|
| **A0** raw LightGBM, 27 cols (`e8df0116`) | **0.835054** | **0.83657** | laptop |

**Phase 0 checklist**

| Item | State |
|---|---|
| Repo private, harness ported, 24 tests green, smoke test OK | done |
| Data + original (CC0, 5,000 rows) downloaded | done |
| A0 run, submitted and logged | done |
| Dashboard artifact, memories | done |
| S6E11 cron removed on oci-free (backup `~/crontab.bak.2026-12-01`) | done |
| `git push` → VM clone → S6E12 scheduler cron + dry-run | **blocked**: push needs your permission |
| `push_code.py` (private `gcarno/s6e12-code`) → A0k kernel: **laptop = kernel, max diff 2.2e-16** | done (VM leg waits on the push) |
| Tomorrow's 5 slots banked | waiting on the VM |

**Data facts:** train 699,689 / test 299,867; 17.79% leave (original 17.9%); 20 numerics + 1 flag + 6 categoricals; no missing values.

**Next checkpoint:** CP0 Dec 2. *Default if unanswered by Dec 3 12:00 UTC: Phase 1 starts.*
**GPU this week (W1 Dec 1–7):** 0 of ~30 h used.
