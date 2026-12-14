# STATUS: S6E12 (employee attrition, ROC AUC)

**2026-12-14 04:15 UTC · PHASE 3 (b): three new families + combinations running · CP3 Dec 19 · deadline Dec 31 23:59 UTC · 5 submissions/day**
Dashboard: https://claude.ai/artifact/9eyCVicAmJNz5YBEcp8nwZ

| | OOF | Public | Note |
|---|---|---|---|
| **B6** stack TE1+TF1+RM5, C 0.01 | 0.837183 | 0.83829 | Final-A pool (CP2 default applied Dec 13) |
| B7 B6 + RM5e4 | 0.837223 | **0.83833** | public best |
| **B13** B11 + TM1 | **0.837259** | Dec 14 slot | best OOF; a tie with B11 (+0.000012) |
| M1 / M2 residual meta-stacks | 0.837182 / 0.837253 | Dec 14 slots | null: = B6 / = B13; meta axis closed |
| **RM5** RealMLP | 0.836811 | 0.83816 | best single |
| TM1 TabM | 0.836610 | 0.83813 | Gate 2 fail (ADD +0.000025); tabm closed |

**In flight (Phase 3 b, pre-registered README 2026-12-14):**
- Kaggle T4 (gpu7): **FT1** FT-Transformer RUNNING, **TR1** RealTabR (retrieval = learned lookup) QUEUED behind it. Each gets Gate 2 vs {TE1, TF1, RM5}.
- oci-free CPU (cpu6): **NO1** NODE (our torch code, differentiable oblivious trees), ~8 h from 04:03Z. Then Gate 2 of NO1, **B14** (B6 legs + whatever passes), **B15** (everything).
**Instrument:** gate **0.00025** OOF · seed floor 0.000044 (lgb), ~0.00002 (RealMLP) · public paired SD 0.000219.
**GPU week Dec 12–18:** ~1.5 / 30 h; resets Sat Dec 19 00:00 UTC.
**Public rank:** 604 / 1706 · B7 0.83833 · #100 0.83900 · #1 0.83945.
**Submissions:** 65 used, none idle · **tonight (Dec 14): 5/5 banked:** M2 M1 B13 L3NI RM1s · Dec 15: FT1 TR1 NO1 B14 B15 as they land.

**Next:** read FT1 / TR1 / NO1 at Gate 2. A family that passes gets a second seed or a second view on the remaining GPU hours; if none pass, Phase 3 has hit the wall on our own legs and Phase 4 (public pool) is where the gap to #100 is.
