# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-08 03:40 UTC · PHASE 2 running (README Phase 2) · CP2 Dec 12 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **B2** stack TE1+TF1, C 0.01 | 0.837006 | **0.83807** | champion; B4 (+CB1) 0.83807 = tie |
| **TF1** target-first GPT-2 LM | 0.836653 | 0.83760 | best single of ours |
| L3TEI (3 leaves + income TE) | 0.836357 | Dec 9 | Phase 2 base |
| *public RealMLP (diagnostic only)* | *0.836801* | — | **ADD +0.000176 (7 SD) to {TE1, TF1}: the first Gate-2 pass since B2** |

**Phase 2 step 1 (done):**
- Income is used up on L3TEI: income and every income pair at noise (z ≤ 0.6), so the pair-key probes are skipped. commute_minutes is a real lookup (z 7.8) worth 0 AUC (TEN).
- Wall: Spearman(strength, disagreement) **−0.971** over 39 legs. The public RealMLP is the one point off the curve.
- Top public scores = stacks of 240–270 public OOFs (nested ~0.8377 vs our 0.8370). The gap to #100 is pool breadth: Phase 4 material.

**Running (launched 03:20Z, oci-free tmux `gpu2` / `cpu2`):**
- GPU: **RM1** (RealMLP, all-column TE) and **TF4f0** (TF1 fold 0 at 4 epochs), then **RM0** (RealMLP raw).
- CPU: **L3OX** (+original rows), **L3T0** (+teacher on 3 leaves), then Gate 2 → **B6** if a leg passes.

**Instrument:** gate **0.00025** OOF · seed floor 0.000044 · public paired SD 0.000219.
**GPU week Dec 5–11:** ~19.9 / 30 h before this batch (~8.5 h planned), resets **Sat Dec 12 00:00 UTC**.
**Public rank:** 423 / 1065 · B2 0.83807 · #1 0.83945 · #100 0.83890.
**Submissions:** tonight (Dec 8) CBTE G1TE M0 MTE CB0 · Dec 9 L3TEI + 4 open (Phase 2 results).

**Next decision: CP2, Dec 12.** Adopted base, the Gate-2 pool, whether TF4 continues, and whether to bring the public pool (Phase 4) forward.
*Default if unanswered by Dec 13 12:00 UTC: the base passing both gates (ties to the simpler); TF4 folds 1–4 only if the pilot passed.*
