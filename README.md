# kp_s6e12

Kaggle Playground Series S6E12, **Predicting employee attrition**:
https://www.kaggle.com/competitions/playground-series-s6e12

This README is **the contract**: data facts, the frozen split, the instrument numbers, the
standing decisions, the plan and the phase log. Where it disagrees with FINDINGS.md, this file wins.
The method is the user-level `kaggle-playbook` skill (S6E7–S6E11); read its §10–§14 first.
The harness was ported from `../kp_s6e11` (see the `kaggle-contest-bootstrap` skill). The repo
stays private until the close, then goes public.

---

## 1. Competition and data facts

| | |
|---|---|
| Target | `attrition`, the string "Yes"/"No" in both train.csv and the original. Submit a **probability**. |
| Metric | ROC AUC |
| Rows | train 699,689 (ids 0–699,688) · test 299,867 (ids 699,689–999,555) · original 5,000 |
| Positive rate | train 0.177918 (124,487 leavers) · original 0.1790 (895) |
| Features | 20 numerics (6 small-integer ordinals: `job_level` 5, `stock_option_level` 4, `performance_rating` 4, `num_prior_companies` 9 …; 1-decimal scores with ~90 values each; `monthly_income` 5,446 values) · 1 boolean `uses_ai_tools_at_work` (read as 0/1) · 6 categoricals (`gender` 4, `marital_status` 3, `education_level` 4, `department` 8, `job_role` 25, `work_mode` 3) |
| Missing | none in train, test or original |
| Source | Synthetic, generated from `uditjain13/employee-attrition-and-hr-analytics-2026`, licence **CC0-1.0**. External data is allowed (rules §6a: public and free to all). Same author as S6E11's source. The original's description says a plain GBM reaches ~0.78 AUC on it. |
| Limits | **5 submissions/day** (rules §B.2a; S6E11 had 10). Reset at 00:00 UTC, no rollover. 2 final selections. |
| Deadline | **2026-12-31 23:59 UTC** |
| Public/private split | Not stated. Assume 20/80, the Playground default. |

**Implication of the 5/day limit:** half S6E11's paired OOF/LB points. The OOF→LB fit needs ~20 pairs, so
about 4 days at full use, and every slot needs a stated purpose. Priority each night: instrument pairs →
Gate-2 candidates → hedges; near-duplicate blends last.

**Implication of the 17.8% positive rate:** ~25,000 leavers per validation fold, against S6E11's ~2,340
frauds. Fold AUCs and the seed floor should be much tighter than S6E11's (0.00013 OOF SD). The instrument
in §4 is re-measured, not copied.

## 2. Frozen CV (never change)

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` over train.csv in file order (`src/config.py`).
Every OOF file is aligned to this split. `compare_oof.py` refuses to compare files whose fold assignments differ.

## 3. Leakage rules

- Anything that reads the target is fitted **inside the fold, on training-fold rows only**. Target-encoded
  training rows get their values from an inner K-fold.
- Unsupervised transforms (frequency counts, category vocabularies, quantisation, profiles) may see train + test together.
- Original-dataset rows only ever go into **training** folds. The teacher is fit on the original only.

## 4. The instrument (the three numbers)

| Number | Value | Source |
|---|---|---|
| Seed-noise floor | **OOF SD 0.000044** over 6 A0 seeds (range 0.000124, mean 0.835039). S6E11: 0.000133 | `vm_dec01_p0.sh` |
| Paired dAUC SD (A0 vs A0s1) | **public 0.000219**, private 0.000112, full OOF 0.000061 (S6E11 public 0.000787) | `split_resolution.py` |
| OOF→public fit | 27 runs (D1–D3 excluded): slope 0.850, residual σ 0.000205 LB, **σ/slope 0.000242**. All 30: σ/slope 0.000418 | `oof_lb_fit.py`, CP1 Dec 7 |
| **SHIPPING GATE** | **0.00025 OOF** = max(σ/slope 0.000242, 4× seed SD 0.000176), frozen at Checkpoint 1 (Dec 7). Gate 1 = OOF over the strict twin; Gate 2 = ADD > 2 SD and SWAP > 0 | CP1 |

## 5. Standing decisions (2026-12-01)

From S6E11's post-mortem (`../kp_s6e11/WRITEUP.md`), in force from day 1:

1. **When OOF can't separate two choices, take the simpler, more regularised one. Public never breaks a tie.**
   (S6E11: two public-led tie-breaks cost ~0.0003 private each.)
2. **Pin the stacker's regularisation strong (C ≤ 0.03 for L2 logit stacks) and freeze the stack recipe once
   it's built.** Don't keep tuning it on OOF. Default C = 0.01.
3. **Public-only effects are provisional and never become rules.** Offsets measured on public get their sign
   trusted and their size halved.
4. **Week 1: run a leak check against the original** (row copies, value copies, and the label AUC on hits) and
   the residual lookup test on A0. **Build the teacher early.**
5. **Prefer new inputs or model families over seeds.** Before closing a family, check the input scale
   (probabilities vs logits). **Try the target-first LM early** (the data is synthetic).
6. **End-game calendar, dated now:**
   - shortlist frozen **Dec 27**;
   - predicted private score (and rank band) written **when the shortlist freezes**, Dec 27;
   - **both finals selected on Kaggle by Dec 30**, verified as "2 of 2 selected";
   - the queue **banked explicitly every night from Dec 28**, because auto-fill is off
     (`AUTOFILL_DAYS_BEFORE_DEADLINE = 4`).
7. **Every checkpoint decision gets a recommended default and a date.** If the user hasn't answered by then,
   the default applies. No re-asking.

Carried from earlier contests:

8. **Code reaches Kaggle as a private dataset** (`gcarno/s6e12-code`, via `scripts/push_code.py`).
9. **Artifact policy:** public notebooks are read for ideas from day 1. Public OOF/test pairs enter **Final B
   only**, fold-aligned and with a manifest, from Phase 4 (Dec 19). Final A is ours-only. (Labels swapped at CP5, Dec 27: A = FB1p, the public blend; B = B26, ours-only.)
10. **AUC is invariant to monotone transforms**: calibration, temperature and clipping are not knobs.
11. **Compute is free-tier only**: Kaggle kernels (CPU; ~30 T4-hours/week of GPU, used from week 1), oci-free
    (2 ARM cores, 12 GB) for chains, blends and the scheduler, and the laptop for analysis only. Waits run on
    the VM in tmux, not as laptop watchers.
12. **Phase checkpoints.** Each phase ends with a write-up; the next phase starts on approval or on the
    checkpoint's default date (decision 7).
13. **Bank tomorrow's 5 submissions before any pause.** The user may be less responsive Dec 24–26: bank those
    three nights (15 runs) by Dec 23.

## 6. Data model notes

TBD (Phase 1/2).

## 7. Plan

Plan of record: `C:\Users\gccar\.claude\plans\pasted-content-id-d121-i-m-st-gentle-nautilus-of-8abc24ea-8585-4617-a313-4439826594a2.md`.

| Phase | Dates | Checkpoint (default if unanswered) |
|---|---|---|
| 0 Bootstrap | Dec 1–2 | **CP0 Dec 2**: A0 laptop = VM = kernel, first submission, dashboard. *Default by Dec 3 12:00 UTC: Phase 1 starts.* |
| 1 Instrument + leak audit + teacher | Dec 2–6 | **CP1 Dec 6**: frozen gate. *Default by Dec 7 12:00: gate = max(σ/slope, 4× seed SD); Phase 2 starts.* |
| 2 Lookup hunt + representation | Dec 7–12 | **CP2 Dec 12**: adopted base. *Default by Dec 13: the base passing both gates; ties go to the simpler.* |
| 3 Families + Final A | Dec 12–19 | **CP3 Dec 19**: Final A recipe frozen. *Default by Dec 20: C 0.01, pool rule as built.* |
| 4 Public pool + Final B | Dec 19–23 | **CP4 Dec 23**: Final B frozen, Dec 24–26 banked. *Default by Dec 24: C 0.01, audited fold-aligned members.* |
| Holidays | Dec 24–26 | pre-launched VM chains + scheduler only |
| 5 End-game | Dec 27–31 | **CP5 Dec 27**: shortlist + predicted private. Nightly banking Dec 28–30. **Finals selected Dec 30** ("2 of 2 selected"). *Default by Dec 29 12:00: Final A = frozen ours-only stack, Final B = frozen public-pool stack.* |

GPU track (separate from the CPU checkpoints): W1 Dec 1–7 target-first LM (GPT-2, label token first,
positives oversampled); W2 Dec 8–14 second backbone (distilgpt2) + TabPFN; W3 Dec 15–21 extend what Gate 2
rewards; W4–W5 as needed. Hours used per week are tracked in STATUS.

## 8. Phase log

### Phase 0: bootstrap (2026-12-01)

- GitHub repo `gccarno/kp_s6e12` already existed and was **public**; switched to private before the first push.
- Harness ported from `../kp_s6e11`: `src/`, `tests/`, the generic scripts, `pyproject.toml`/`uv.lock`,
  CLAUDE.md, the dashboard template. Left out: experiments, preds, reports, the old log, and the dated batch
  and chain scripts (`vm_tf2_chain.sh` kept as `vm_chain_template.sh`).
- Hand edits: `config.py` (slug, target "Yes"/"No", origin, row counts, deadline, `DAILY_LIMIT = 5` moved out of
  `submit_run.py`, auto-fill off from Dec 28), `dataset.py` (columns; no dataset features yet), `residual_lookup.py`
  HICARD (`monthly_income`, `overtime_hours_per_week`, `total_working_years`, `salary_hike_pct`, `years_at_company`),
  instrument constants reset to None, `leak_check_original.py` and `great_fingerprint.py` made generic over config.
- Verified: 24 tests pass; 5% smoke OOF 0.8252 (2 folds); `eda_report.py` OK.
- The daily limit is confirmed at 5 by the Kaggle API (`max_daily_submissions`), not only by the rules text.
- **A0** (`e8df0116`, raw LightGBM, 27 columns, laptop): **OOF 0.835054**, folds 0.83506 ± 0.00042, best
  iterations 220–276; **public 0.83657**. The fold SD is about 1/3 of S6E11's A0, as expected with ~25k positives
  per fold. That's the first OOF↔LB pair.
- `dashboard.py`: the embedded JSON is now escaped (`<`, `>`, `&`), so names from public libraries can't close the
  `<script>` block. Before any CHAMPION exists, the board falls back to the BASELINE row.
- oci-free: crontab backed up to `~/crontab.bak.2026-12-01`, and the S6E11 scheduler line removed.
- **A0k** (Kaggle CPU kernel, code dataset `gcarno/s6e12-code` @ `151888a`): OOF 0.835054, identical folds and fold
  AUCs; OOF and test probabilities match the laptop's A0 to 2.2e-16. Laptop = kernel.
- Pushed to GitHub (private). oci-free cloned at `/data/kp_s6e12`, `uv sync` done, data copied across.

### 2026-12-01: VM batch pre-registered (`scripts/vm_dec01_p0.sh`, oci-free)

| Tag | Config | Role | Gate / use |
|---|---|---|---|
| A0v | A0 on oci-free | PARITY (NOSUBMIT) | OOF and test probabilities equal to A0's to ≤1e-9 (S6E11: ARM vs x86 4e-16) |
| A0s1–A0s5 | A0 with `model_seed` 1–5 (strict twins) | CALIBRATION, banked as Dec 2's 5 slots | no gate. They give the **seed-noise floor** (SD of OOF over 6 seeds with A0), the first **paired public SD** (A0 vs A0s1, `split_resolution.py`), and 5 more OOF↔LB pairs |

*Why seeds first:* every later gate is a multiple of the noise you get from changing nothing but the seed. These
five slots buy that number on both the OOF and the public side before any probe is judged. The calibration was
the default offered at Phase 0 for tonight; it starts Phase 1's instrument early, without starting any probe.
*Expectation:* with ~25k positives per fold, the OOF seed SD should be well below S6E11's 0.000133. A guess:
0.00003–0.00008.

### 2026-12-01: VM batch results; Checkpoint 0

- **A0v** (oci-free, ARM): OOF 0.835054; OOF and test probabilities equal to the laptop's A0 to 2.2e-16, with
  identical folds. **Laptop = VM = kernel.** The parity axis is closed.
- **Seed floor:** A0, A0s1–A0s5 OOF = 0.835054 / 0.835096 / 0.835068 / 0.835008 / 0.834972 / 0.835033.
  **SD 0.000044**, range 0.000124. That's inside the 0.00003–0.00008 predicted, and a third of S6E11's 0.000133,
  as expected from ~11× more positives per fold. *Meaning:* an OOF change below ~0.0001 between two single runs
  could be seed noise; a single-run probe needs more than that before it means anything.
- Scheduler cron installed on oci-free (23:15 UTC, `vm_sync.sh` first). The dry-run saw today's 1 submission.
  A0s1–A0s5 are queued. **Tonight's 4 free Dec 1 slots take A0s1–A0s4. A0s5 is the first of Dec 2's 5; the other 4
  are banked from Phase 1's first runs on Dec 2.**
- **Checkpoint 0: Phase 0 complete.** *Default if unanswered by Dec 3 12:00 UTC: Phase 1 starts.*

### Phase 1: instrument + leak audit (started 2026-12-02, user approved)

**Seed public scores** (scheduler, Dec 1 23:15 UTC): A0s1–A0s4 = 0.83662 / 0.83678 / 0.83667 / 0.83677 (A0 0.83657).

**Calibration batch, pre-registered** (`scripts/vm_dec02_p1.sh`, oci-free; strict twins of A0, banked):

| Tag | Change vs A0 | Why it's in the fit |
|---|---|---|
| G1 | `learner: glm` | non-GBDT family point, far below A0 |
| D2 | drop the 4 survey scores (univariate AUC 0.68–0.78) | heavy degradation, the low end of the fit |
| D1 | drop engagement + burnout (the top 2, AUC 0.78 each) | moderate degradation; tests how redundant the scores are |
| X1 | `learner: xgb` | family point near A0 |
| D3 | drop the 6 categoricals (univariate AUC ≤ 0.58) | mild degradation |
| L7 / L255 | `num_leaves` 7 / 255 | capacity points near A0 |
| LR02 | `learning_rate` 0.02 | likely slightly above A0 |
| MC500 | `min_child_samples` 500 | regularisation point |

*Why degrade on purpose:* the slope of public on OOF needs OOF spread. Seeds span only 0.000124, which can't
fix a slope. Degraded runs are cheap points at the low end, and they're never candidates. *Slots:* G1, D2, D1, X1
join A0s5 tonight (Dec 2); D3, L7, L255, LR02, MC500 fill Dec 3. With A0 and its 5 seeds that's 16 pairs by Dec 3
and ~20 by Dec 4. No gate: these are measurements.

**Laptop analyses** (light, `reports/phase1/`): `split_resolution.py` A0 vs A0s1 (paired public SD),
`residual_lookup.py` on A0, and `leak_check_original.py`.

**GReaT fingerprint** (`scripts/great_fingerprint.py`, `reports/phase1/great_fingerprint.txt`): the same generator
family as S6E11. monthly_income's GPT-2 token count shifts from the original to train (3-token values 3.0% → 7.6%),
and the positive rate differs by token count (z 44). The leave rate by *first token* beats a same-size
value-quantile control on overtime (z 6184 vs 4895), salary_hike (3609 vs 3276) and burnout (27577 vs 25403).
*Meaning:* rows were written by GPT-2 as text, so a model that reads them as text can learn the generator's quirks.
That is the case for the target-first LM.

**GPU W1, pre-registered** (`scripts/vm_dec02_gpu.sh`, a tmux chain on oci-free, Kaggle T4; S6E11's TF2 recipe):
- **TFR:** a compact GPT-2 replica fit on the 5,000 original rows for 30 epochs (label at a random position). ~0.5 h.
  It seeds every fold.
- **TF1f0–f4:** text_first, compact, init TFR, 3 epochs, lr 1e-4, batch 128, 10 val / 4 test orders, one fold per
  kernel, two at a time. `merge_folds.py` → **TF1**. ~4 h per fold, ~21 T4-h in total of W1's ~30.
- **`pos_oversample` 2, not S6E11's 3 or "balanced":** S6E11 oversampled because frauds were 2% (~9k per fold).
  Here positives are 17.8% (~100k per fold), so p(row | leave) already has plenty of rows. ×2 lifts exposure to ~30%
  for +18% compute; full balance (×4.6) would cost +64%. A deviation from the plan's wording, recorded here.
- **PREDICT:** TF1 OOF 0.828–0.836 solo, rank corr with A0 ≤ 0.97. Health gate per fold: AUC ≥ 0.80. Its blend value
  (Gate 2) is read in Phase 2/3 against the adopted base, not now.
- **Sha hazard:** the chain pushes the code dataset from the VM. Nothing else runs `push_code.py` until CHAIN_DONE.

**Teacher T0, pre-registered (runs at the start of Phase 2, Dec 7):** `{"teacher": true}` on A0, a strict twin.
- **HYPOTHESIS:** an lgb fit on the 5,000 original rows only, with its logit as a feature, adds signal A0 can't
  recover.
- **MECHANISM:** the generator learned the original's joint distribution. A model of the original sees the
  relationships without the synthetic noise. In S6E11 it was one of the reliable additions.
- **GATE:** Gate 1, OOF ≥ A0 + the gate frozen at CP1. Then Gate 2 against the CP2 pool.

**Laptop analyses, results (2026-12-02)** (`reports/phase1/`):
- **Paired public SD** (A0 vs A0s1, 400 bootstraps, public = 20% of test): **0.000219** (private 0.000112). Two
  submissions that differ by less than ~0.0004 public (2 SD) haven't been separated by the board. That's a
  quarter of S6E11's 0.000787: more positives give a sharper board. The 6 seed public scores span 0.83657–0.83678
  (range 0.00021), as expected.
- **Leak check: none.** No exact row copies (original→train/test, train↔test, train↔train). Single values recur,
  because the generator reuses the original's vocabulary, but the original's label on those rows has AUC ~0.50–0.52
  beyond what the column already says. Nudging A0 toward it *lowers* OOF (w 0.05: −0.00003; w 0.2: −0.00037).
  **Axis closed:** the original is a teacher's training set, not a lookup.
- **Residual lookup on A0:** a modest lookup in **monthly_income** (2,805 groups, chi²/df 1.43, z 16; its crosses
  with the categoricals z 12–13), and weaker in **overtime_hours_per_week** (chi²/df 1.48, z 5). Nothing else
  clears z 3.5 *(correction, Dec 7: wrong — commute_minutes z 11.5, work_life_balance z 5.7, training_hours
  z 4.2 also clear it; see Phase 2 step 1a)*. Far weaker than S6E11's age key (chi²/df 6.5). *Phase 2 candidates:* per-value TE/profiles of
  monthly_income and overtime. Expect +0.0001–0.0005, not S6E11-sized.

**Calibration batch, results (2026-12-02, oci-free, all banked):** OOF G1 0.831056 · D2 0.756372 · D1 0.804969 ·
X1 0.835139 · D3 0.833679 · **L7 0.835850** · L255 0.834119 · LR02 0.835412 · MC500 0.835228.
- **The signal is mostly additive.** Logistic regression is only 0.004 below lgb. Capacity runs in order:
  L7 (+0.0008, 18 seed SD) > LR02 > MC500 > A0 (63 leaves) > L255 (−0.0009). *Phase 2 lead:* low-capacity trees
  (num_leaves ≤ 7, smaller lr), and GLM-offset boosting as in S6E11's GB1. These are calibration points, so L7
  isn't adopted; the lead gets re-run as a pre-registered strict twin in Phase 2.
- The four survey scores carry most of the signal: without them OOF falls 0.079 (D2). Without the top two it
  falls 0.030 (D1). The six categoricals jointly add 0.0014 (D3).
- **GPU W1 chain launched** 16:10Z on oci-free (code dataset pushed from the VM @ `6424f0a`; TFR `5660483a`).

### 2026-12-04: GPU W1 done (TF1 0.836653); Dec 3 scored; the fit at 15 pairs; Dec 4 batch pre-registered

- **TF1** (target-first compact GPT-2, 5 folds; `b0fc6d40`): **OOF 0.836653**, folds 0.836789 / 0.837006 /
  0.835902 / 0.837144 / 0.836483. That beats its predicted 0.828–0.836 band, A0 by +0.0016 and L7 by +0.0008.
  **The best single model so far.** TFR + 5 folds finished at 07:18Z Dec 3, no failures. But it overlaps the trees:
  rank mean L7+TF1 0.836750 (+0.0001); nested stack C 1.0 0.836828 (weights L7 0.30, TF1 0.68).
- **Dec 3 public:** D3 0.83509 · **L7 0.83732** · L255 0.83616 · LR02 0.83683 · MC500 0.83671. The capacity order
  on public matches OOF.
- **OOF→LB fit (15 pairs):** Spearman 0.80, slope 0.970, residual σ 0.000491 → σ/slope 0.000506. *Caveat:* σ is
  inflated by the degraded D1/D2, whose offsets (+0.0035/+0.0041) sit far from the rest (+0.0014–0.0020). The CP1
  write-up will show the fit with and without them. The gate isn't frozen until Dec 6.
- **Dec 4 batch, pre-registered** (`scripts/vm_dec04_p1.sh`; strict twins; tonight's 5 slots, at the user's
  request; TF1 solo moves to Dec 5 slot 1). These are early reads, not adoptable before CP1:

  | Tag | Change | Twin | PREDICT |
  |---|---|---|---|
  | L3 | num_leaves 3 | A0 | 0.8355–0.8362 |
  | L7LR | L7 + lr 0.02 | L7 | +0.0001–0.0003 |
  | GB1 | L7 + `lgb_init_glm` | L7 | +0.0000–0.0004 |
  | TE1 | L7 + `te_cols` monthly_income, overtime | L7 | +0.0001–0.0004 (residual lookup z 16 / 5) |
  | B1st | nested L2 logit stack L7 + TF1, **C 0.01** (README §5.2) | TF1 | OOF ≈ 0.8368; the first public read of TF1's content |

**Dec 4 batch, results** (oci-free 01:49–02:25Z; all banked for tonight):

| Tag | OOF | Δ vs twin | vs PREDICT |
|---|---|---|---|
| L3 | 0.836058 | +0.00101 vs A0 (+0.00021 vs L7) | ✓ in 0.8355–0.8362 |
| L7LR | 0.835919 | +0.00007 vs L7 | ✗ null (pred. +0.0001–0.0003) |
| GB1 | 0.835912 | +0.00006 vs L7 | null (bottom of pred. range) |
| TE1 | 0.836210 | **+0.00036 vs L7** | ✓ in +0.0001–0.0004 |
| B1st | 0.836828 | +0.00018 vs TF1 | ✓ ≈ 0.8368 (weights L7 0.32 / TF1 0.67) |

*Reading (provisional until the CP1 gate):* capacity keeps paying down to 3 leaves. The lr and GLM-offset gains
don't stack on top of low capacity: once the trees are shallow they already behave near-additively. The
income/overtime lookup is real at about +0.0004, which makes it the first representation lead for Phase 2.
Tonight: L3 L7LR GB1 TE1 B1st. Dec 5 slot 1: TF1 solo.

### 2026-12-05 — Dec 4 public reads; Dec 5 batch pre-registered

**Public (submitted Dec 4 23:15Z):** L3 0.83719 · L7LR 0.83725 · GB1 0.83708 · **TE1 0.83763** (+0.00031 vs L7's
0.83732; OOF said +0.00036) · **B1st 0.83788** (best public; +0.00056 vs L7). TF1's OOF gain transfers to public
through the stack. L3's −0.00013 vs L7 on public is inside the paired SD (0.000219): public does not break the
L3/L7 tie (§5.1).

**Dec 5 batch (pre-registered before running; strict twins; none adoptable before CP1):**

| Tag | Change | Twin | Hypothesis → PREDICT |
|---|---|---|---|
| B2 | nested L2 logit stack **TE1** + TF1, C 0.01 | B1st | The lookup gain is information TF1 lacks → +0.0001–0.0003 over B1st |
| L3TE | L3 + `te_cols` income, overtime | L3 | Capacity and lookup gains are separate mechanisms and add → +0.0002–0.0004 over L3 |
| TEI | L7 + `te_cols` monthly_income only | L7 | Income (z 16) carries most of TE1's gain → +0.0002–0.0003 over L7 (≥ 2/3 of TE1's) |
| X1TE | X1 (xgb) + `te_cols` income, overtime | X1 | The lookup gain is family-independent → +0.0002–0.0004 over X1 |
| TEN | L7 + `te_cols` age, commute_minutes (**negative control**) | L7 | No residual-lookup signal on these keys → null, \|Δ\| < 0.0001. A gain here would mean TE helps for a generic reason and weaken the lookup reading |

Queue: TF1, B2, L3TE, TEI, X1TE tonight (Dec 5); TEN Dec 6 slot 1 (its OOF answers the question; the public read is least needed).

**Dec 5 batch, results** (oci-free 01:06–01:32Z; all banked):

| Tag | OOF | Δ vs twin | vs PREDICT |
|---|---|---|---|
| B2 | **0.837006** | +0.00018 vs B1st | ✓ in +0.0001–0.0003; best OOF (TE1 0.41 / TF1 0.58) |
| L3TE | 0.836385 | +0.00033 vs L3 | ✓ in +0.0002–0.0004 |
| TEI | 0.836189 | +0.00034 vs L7 (94% of TE1's +0.00036) | ✓ direction; just above the +0.0003 top |
| X1TE | 0.835499 | +0.00036 vs X1 | ✓ in +0.0002–0.0004 |
| TEN | 0.835848 | −0.000002 vs L7 | ✓ null (negative control) |

*Reading (provisional until CP1):* the lookup is specific to monthly_income (overtime adds little).
It's the same size in lgb and xgb and adds on top of low capacity. TE on columns the residual test didn't flag
does nothing, so the gain comes from the lookup and not from TE in general. TE1's lookup information is not
in TF1: stacking them gains another +0.00018 over B1st.
Queue: tonight (Dec 5) TF1, B2, L3TE, TEI, X1TE; Dec 6 slot 1 TEN.

### 2026-12-05 (b) — Dec 6 batch pre-registered

Every run is a strict twin. None is adoptable before CP1. Teacher **T0 runs two days early**, exactly as pre-registered above
(only the date changes). monthly_income has 5,446 distinct values (median 32 rows per value), so it can be read as a key.

| Tag | Change | Twin | Hypothesis → PREDICT |
|---|---|---|---|
| B3 | nested L2 logit stack **L3TE** + TF1, C 0.01 | B2 | L3TE's extra capacity gain is still information TF1 lacks → +0.00005–0.0002 over B2 |
| PK1 | L7 + `profile_keys` monthly_income (per-value means of the other numerics + log count) | L7 | If income values identify the original row they were copied from, the other columns' means over rows sharing a value describe that parent row → +0.0001–0.0004 over L7 |
| T0 | A0 + `teacher` (lgb fit on the 5,000 original rows; its logit as a feature) | A0 | As pre-registered (Phase 1 log) → Gate 1 vs A0; expect +0.0000–0.0005 |
| NC1 | L7 + `num_as_cat` monthly_income (native lgb categorical) | L7 | The same lookup read by another route. Unsmoothed, 5,446 levels → +0.0000–0.0003, below TE1's +0.00036 |
| DG1 | L7 + `fe_digit_cols` monthly_income | L7 | GReaT token-count shift (z 44; 3-token values 16.5% positive vs 17.9%) → +0.0000–0.0002; a null is likely and fine |

Queue: Dec 6 TEN, B3, PK1, T0, NC1; Dec 7 slot 1 DG1.

**Dec 6 batch, results** (oci-free 11:52–12:25Z; all banked):

| Tag | OOF | Δ vs twin | vs PREDICT |
|---|---|---|---|
| PK1 | 0.836018 | +0.00017 vs L7 | ✓ in +0.0001–0.0004 (bottom half) |
| T0 | 0.834817 | **−0.00024 vs A0** | ✗ below 0 (teacher alone AUC 0.788) |
| NC1 | 0.833139 | **−0.0027 vs L7** | ✗ far below |
| DG1 | 0.835935 | +0.00009 vs L7 | ✓ in +0.0000–0.0002 (null-ish) |
| B3 | 0.836997 | −0.00001 vs B2 | ✗ null (pred. +0.00005–0.0002) |

T0 first crashed on a diagnostic print: `astype(int)` on the "Yes"/"No" labels. It was fixed in bb55af6 (outputs unchanged)
and re-run.

*Reading (provisional until CP1):*
- **Encoding vs categorical vs profile.** The income lookup is best read as a *smoothed label rate* (TE +0.00036). Profile means of the other columns
recover about half of that, so rows sharing an income value are similar but not copies. A native categorical over
5,446 levels overfits badly (−0.0027): the smoothing is what makes TE work.
- **Digits.** The GReaT token-count shift carries almost no label signal.
- **The teacher hurts.** A model of 5,000 original rows is a weaker, differently-calibrated view of the same signal that 700k rows
already teach, and the 63-leaf trees fit its noise.
- **Stacking.** Once TE1 is in the stack beside TF1, L3TE's capacity gain doesn't add.

Queue: tonight (Dec 5) TF1 B2 L3TE TEI X1TE · Dec 6 TEN PK1 T0 NC1 DG1 · Dec 7 slot 1 B3. NC1 is a useful mid-range anchor for the fit.

### 2026-12-05 (c) — GPU week Dec 5–11 pre-registered

**Quota fact (checked on kaggle.com/settings, Dec 5 18:45Z):** Kaggle GPU **0:00 / 30 h**. The weekly reset falls on **Saturday**,
the same as S6E11's weeks (Nov 7, 14, 28). The plan's "W1 Dec 1–7" calendar was wrong. Last week (Nov 28–Dec 4) used ≈ 21.2 T4-h
(TFR + TF1 folds), and this week's 30 h are untouched. The next reset is **Sat Dec 12**. The GPU calendar becomes Sat-to-Fri weeks:
Dec 5–11, 12–18, 19–25, 26–31.

| Tag | Change | Twin | Hypothesis → PREDICT | Budget |
|---|---|---|---|---|
| TP1 | `learner: tabpfn` on the raw columns, all 5 folds, one kernel | A0 | In-context learning is a different inductive bias from the trees and the LM → solo 0.832–0.836. **Gate 2** ADD to {TE1, TF1}; solo reported, not gated | ~8.5 T4-h (S6E11 Z1: 7.5 h at 700k rows) |
| TDR | compact distilgpt2 replica on the 5,000 original rows (30 epochs) | — | Seeds TD1, like TFR seeds TF1 | ~0.5 h |
| TD1 | TF1's recipe with `backbone: distilgpt2` (init TDR, 5 fold kernels, merged) | TF1 | A second LM backbone reads the rows differently → solo 0.834–0.8365 (below TF1). **Gate 2** ADD to {TE1, TF1} | ~13–15 h |

Total ≈ 23 of 30 h. Chain: `scripts/vm_dec05_gpu.sh` (TP1 in one slot, TDR → TD1f0..f4 in the other), with the sha keeper.
Both legs are banked when collected, so their slots depend on when they land.

**GPU chain status (Dec 6 01:40Z):**
- **TP1** waited in Kaggle's queue for over an hour (the page said only "Queued…"; TD1's later kernels started first, so it wasn't our two-GPU limit). It is now RUNNING.
- **TD1:** TDR is done. TD1f0 is **0.836417** (TF1f0 0.836789) and TD1f1 **0.836779** (TF1f1 0.837006), ~2.1–2.2 T4-h each. TD1f2 is running.
- **Chain bug:** its adopt step failed on f0/f1 with a JSONDecodeError (the kernel output wasn't readable yet right after COMPLETE).
  Manual adopts minutes later worked. `scripts/vm_td1_finish.sh` runs in tmux `fin` (copied to /tmp so the VM's HEAD doesn't move mid-chain).
  When the chain ends, it adopts any missing parts with retries, merges TD1 and banks TP1 + TD1.

### 2026-12-07 — GPU week results (TP1, TD1); Dec 5–6 public reads; fit at 30 runs
- **GPU chain** finished Dec 6 08:46Z. The adopt step's transient JSONDecodeError hit f3/f4 too; `vm_td1_finish.sh` collected TD1f2–4, merged **TD1 0.836278** (folds 0.836417 0.836779 0.835606 0.836699 0.835935) and banked TP1 + TD1.
- **TP1 TabPFN raw cols: 0.834878** (in pre-reg band 0.832–0.836). **Gate 2 vs {TE1, TF1}: fail** (ADD −0.000208, SWAP −0.000523). Stack +TP1 0.837003.
- **TD1 distilgpt2 LM: 0.836278** (in band; −0.00038 vs TF1). **Gate 2: fail** (ADD −0.000009 ± 0.000020). Stack +TD1 0.837005 = B2 0.837006. Why: a second LM backbone trained on the same text sees the same generator signal TF1 already gives the stack; variety has to come from inputs, not backbones. 5-leg stack (L3TE TE1 TF1 TD1 TP1) 0.837027, +0.00002: noise.
- **Public:** B2 **0.83807** (new best), TF1 0.83760, L3TE 0.83760, TEI 0.83761, X1TE 0.83733, TEN 0.83732, PK1 0.83741, DG1 0.83727, T0 0.83638, NC1 0.83503. All signs agree with OOF.
- **Fit, 30 runs:** slope 0.967, σ 0.000405 LB, σ/slope **0.000418** OOF, Spearman 0.948.
- **GPU used this week ~19.7 / 30 h** (estimate from runtimes); ~10 h left until Sat Dec 12.
- **Rank** 358 / 909.
- **Queue Dec 7:** B3, TP1, TD1; 2 slots open.

### 2026-12-07 (b) — Dec 7–9 batch pre-registered (user: "go on the cpu runs", plus 5 more)
Gate (CP1 default, Dec 7 12:00 UTC unless changed): **0.000418 OOF** for adoption. Gate 2 pool {TE1, TF1}.
**CPU, approved Dec 6 (oci-free, one tmux script):**
| Tag | Change | Twin | Prediction |
|---|---|---|---|
| CB0 | CatBoost, defaults | A0 | within ±0.0005 of A0; baseline for CB1 |
| CB1 | CB0 + monthly_income as categorical (CatBoost's ordered CTR) | CB0 | +0.0002–0.0004 over CB0. CatBoost smooths categoricals itself, so NC1's −0.0027 overfit should not recur |
| L3TEI | L3TE with only income encoded | L3TE | \|Δ\| < 0.0001 (income carried 94% of TE1's gain). A tie makes L3TEI the simpler Phase 2 base |
| B4 | stack TE1 + TF1 + CB1, C 0.01 (TP1 already failed Gate 2, so CB1 is the third leg) | B2 | +0.0001–0.0003 over B2 |

**New 5 (for Dec 8):**
| Tag | Change | Twin | Where | Hypothesis → prediction |
|---|---|---|---|---|
| CBTE | CB0 + our smoothed TE of income | CB0 | VM | Our TE vs CatBoost's own CTR on the same key → CBTE ≈ CB1 (±0.0001), both above CB0 |
| G1TE | G1 GLM + TE of income, entered as logit (`glm_logit_te`, a no-op without te_cols, so G1's OOF is the twin's) | G1 | VM | A linear model can't build a 5,446-key lookup from a magnitude; the TE hands it one → +0.0005–0.0015 over G1. Value is as a different family for Gate 2 |
| M0 | MLP (PLR embeddings) on the raw columns | A0 | Kaggle T4, <1 h | New family. Solo 0.833–0.836; the question is Gate 2 ADD |
| MTE | M0 + TE of income | M0 | Kaggle T4, <1 h | Lookup gain is family-independent so far (lgb, xgb) → +0.0002–0.0004 over M0 |
| B5 | stack TE1 + TF1 + every leg of {CB1, CBTE, G1TE, M0, MTE} with Gate-2 ADD > 0 (if none, the best-ADD one), C 0.01 | B2 | VM | The batch's best stack read. +0.0000–0.0003 over B2 |

Not done: TabPFN + TE on GPU. It would need ~8.5 h against ~10 h left this week by our estimate (Kaggle's meter runs higher), so a cut-off would waste the whole run.
**Queue order:** tonight (Dec 7) after B3, TP1, TD1: **CB1, B4**. Dec 8: **CBTE, G1TE, M0, MTE, B5**. Dec 9: CB0, L3TEI.

### 2026-12-07 (c) — CHECKPOINT 1 (instrument + leak audit), with Dec 7 (b) CPU results
**Dec 7 (b) results** (pre-registered above):
| Run | OOF | vs twin | Pred | Gate 2 ADD vs {TE1, TF1} |
|---|---|---|---|---|
| CB0 | 0.835767 | +0.00071 vs A0 | ±0.0005 (above) | −0.00011 fail |
| CB1 | 0.836119 | +0.00035 vs CB0 | +0.0002–0.0004 hit | −0.00002 fail |
| B4 (TE1 TF1 CB1) | 0.837034 | +0.00003 vs B2 | +0.0001–0.0003 miss | — |
| L3TEI | 0.836357 | −0.00003 vs L3TE | \|Δ\|<0.0001 hit | −0.00006 fail |
| CBTE | 0.836052 | −0.00007 vs CB1 | = CB1 hit | −0.00003 fail |
| G1TE | 0.831408 | +0.00035 vs G1 | +0.0005–0.0015 miss | −0.00076 fail |
M0 and MTE: Kaggle T4 queue, still QUEUED 7 h after launch (Kaggle meter 19:47 / 30 h, so not the quota). B5 waits for them; if no MLP passes Gate 2, B5's rule picks CB1 and B5 = B4, so B5 is then dropped from the queue rather than submitted twice.

**1. The gate.** The fit with every scored run (30) gives σ/slope 0.000418. Without the three deliberately degraded anchors D1–D3 (27 runs, all OOF ≥ 0.831): slope 0.850, residual σ 0.000205 LB, **σ/slope 0.000242**. That residual equals the public split's own paired SD (0.000219): inside the range we actually work in, OOF predicts public as well as the public split can measure. D1–D3 sit 0.03–0.08 below everything else, where the OOF→LB curve is not a straight line, and they inflate σ. **Recommendation and default: gate = max(0.000242, 4× seed SD 0.000176) = 0.00025 OOF**, used for adoption (Gate 1 over the twin). Seed floor 0.000044 stays the noise floor for "null".
**2. Leak audit:** no row copies or value copies of the original carry labels. Verdict: no leak.
**3. Lookup:** monthly_income is a key (5,446 values). Smoothed TE gains ~+0.00035 in every family tried (lgb, xgb, CatBoost CTR, GLM); income alone carries it (L3TEI = L3TE). Unsmoothed (lgb native categorical) overfits −0.0027. Profile recovers half. Digits null. **Adopted base for Phase 2: L3TEI** (L3 + income TE; passes the gate over L3 by +0.00030, and is the simpler of the tie).
**4. LM:** TF1 (target-first GPT-2) is the best single model (0.836653) and the leg the stack leans on (leave-one-out +0.00077). A second backbone (TD1) is redundant with it.
**5. Teacher:** hurts (−0.00024). Closed.
**6. The wall, already:** every new leg since B2 fails Gate 2 next to {TE1, TF1} (TD1, TP1, CB0, CB1, CBTE, G1TE, L3TEI). New families on the *same inputs* add nothing. B2 (0.837006 OOF / 0.83807 public) is the standing best.

**Phase 2 plan (Dec 7–12), aimed at new information rather than new families:**
- Residual lookup (`residual_lookup.py`) on L3TEI: is any key left after income?
- Pair keys: TE of income × job_level / × job_role (`tep_`): if the generator copied parent rows, combinations may identify them better than income alone.
- TF1 variants on GPU after the Dec 12 reset (longer training, more orders), since TF1 is the leg that carries the stack.
- Each probe: strict twin vs L3TEI, Gate 1 at 0.00025, Gate 2 vs {TE1, TF1}.
*Default if unanswered by Dec 7 12:00 UTC: gate 0.00025, base L3TEI, Phase 2 starts with this plan.*
- **GPU part (09:05Z):** M0 and MTE waited 7.4 h in Kaggle's T4 queue and then ran in 7 minutes. **M0 MLP 0.832705** (below the predicted 0.833–0.836); **MTE 0.832759**, +0.00005 vs M0, miss: the MLP gets nothing from the income TE. Both fail Gate 2 (ADD −0.00050 / −0.00043). No leg passed, so B5's rule took CB1 and B5 (c901f44d) = B4: removed from the queue and marked NOSUBMIT.
- **Queue:** Dec 7 B3 TP1 TD1 CB1 B4 · Dec 8 CBTE G1TE M0 MTE CB0 · Dec 9 L3TEI.

### Phase 2: lookup hunt + representation (started 2026-12-07, user approved the plan; README 2026-12-07 d)
Plan: `C:\Users\gccar\.claude\plans\review-current-progress-review-curious-ripple-of-d94183a2-98fe-4c22-aa9e-9b353f27dbfd.md`.
Base **L3TEI**, gate **0.00025**, Gate 2 pool {TE1, TF1}. CP2 Dec 12 (default by Dec 13 12:00 UTC).
Housekeeping: README §4 filled with the frozen numbers; `dashboard.py` GATE1 = 0.00025; the Phase 1 residual line corrected;
Kaggle-touching scripts run under `uv run` (bare `python` has no `kaggle` module).

**Step 1a: residual lookup on L3TEI and B2** (`reports/phase2/residual_*.txt`):
- **Income is used up.** On L3TEI, monthly_income and every income pair (× each categorical, × job_level,
  × stock_option_level, × num_prior_companies, × performance_rating, × overtime) sit at noise, z ≤ 0.6.
  *Pair-key TE is therefore predicted null and is not run* (`te_combo_cols` was written, smoke-tested and reverted
  unused). On B2, income keeps z 3.7 and its pairs z 3–5: the C 0.01 stack doesn't pass all of TE1's lookup
  through. That's a stack question, not a feature one.
- **commute_minutes is a real lookup worth nothing.** z 7.8 on L3TEI (value 10: rate 0.053 vs predicted 0.088,
  z −7.1; 39 and 60 off too), commute × work_mode z 6.7. But TEN (TE of age + commute on L7) **removes it
  entirely** (z 8.1 → 0.1) and moved OOF by −0.000002. *Lesson:* the residual z measures how *detectable* a
  value effect is, not what it's *worth* in AUC. Value 10 is 0.4% of rows. A flagged key needs a size
  estimate before a probe.
- **Lookup axis: exhausted at the representation level.** Nothing left over z 3.5 on L3TEI except commute.

**Step 1b: public notebooks, read for ideas only** (no artifacts enter a final before Phase 4):
- The top public scores (0.83897) are **nested stacks of 240–270 public OOF banks**. Public nested OOF is ~0.83773
  (lucifer19), against our B2 0.83701. **The gap to #100 is pool breadth, not a missing feature.** It is
  Phase 4 (Final B) material.
- Single models, on the same split as ours (StratifiedKFold 5, seed 42), from evgendvorkin: RealMLP 0.836801,
  XGBoost (depth 2, 126 features incl. 22 "fingerprint" features) 0.836777, CatBoost 0.836690,
  LightGBM 0.836606. Our best tree is L3TEI at 0.836357.
- "The staircase" (goodpjw2008, lucifer19): the 1-decimal scores' label rate is flat within each whole number and
  jumps at the boundaries (burnout 4.9 → 5.0: 0.237 → 0.333). It's a GReaT trace (the integer token comes
  first). Our residual test says the trees already have it (burnout chi²/df ≈ 1.1). No probe.
- **Diagnostic (not a member):** the public RealMLP OOF (yekenot/ps-s6-e12-realmlp-pytabkit, pytabkit
  RealMLP-TD, sklearn TargetEncoder on *every* column plus floor-value categoricals) added to the {TE1, TF1}
  nested stack at C 0.01: **ADD +0.000176 ± 0.000024 (7 SD)**, rank corr 0.995 with each leg. **The first leg
  to pass Gate 2 since B2.** Our MLP (M0) failed at 0.8327. *Mechanism:* RealMLP's input pipeline (robust
  scale, smooth clip, PLR embeddings) and an all-column TE representation give a smooth model a lookup view
  of every column. It's a different view from trees on raw values and from the LM on text.

**Step 1c: the wall as a number** (`blend.py disagree --ref B2 --all`, `reports/phase2/disagree_B2.txt`):
Spearman(solo AUC, disagreement with B2) = **−0.971** over 39 of our legs (S6E7: −0.84). Every leg we own sits on
one strength-for-diversity curve. The public RealMLP sits **off** it: solo 0.836801 (above TF1) with disagreement
0.0033 (TF1 0.0012, L3TEI 0.0027). That's the useful quadrant, which is why it passes Gate 2.

**Public, Dec 7 slots** (scheduler 23:15Z): B3 0.83802 · TP1 0.83605 · TD1 0.83751 · CB1 0.83747 · B4 0.83807 (= B2).
All signs agree with OOF; B4's +0.00003 OOF over B2 reads as a public tie, as expected. Rank 423 / 1065.

**Pre-registered batch Phase 2 (a)** (before running):

| Tag | Change | Twin | Where | Hypothesis → PREDICT | Gate |
|---|---|---|---|---|---|
| RM1 | `learner: realmlp` (public recipe as `realmlp_params`) + `te_cols` = all 27 raw columns | RM0 | Kaggle T4 | The all-column TE view is what the public RealMLP adds → solo 0.8360–0.8370; +0.0003–0.0010 over RM0 | Gate 2 ADD to {TE1, TF1} > 2 SD (diagnostic said +0.00018) |
| RM0 | `learner: realmlp` on the raw columns | M0 | Kaggle T4 | RealMLP's input pipeline beats our MLP's → 0.834–0.836 (M0 0.832705) | Gate 1 vs M0; Gate 2 |
| TF4f0 | TF1f0 with `llm_params.epochs` 4 (and `save_weights`, which doesn't change outputs) | TF1f0 | Kaggle T4 | TF1 stopped before converging → fold-0 AUC ≥ TF1f0 0.836789 + 0.0003 | Pass → folds 1–4 in GPU week Dec 12–18 (~21 h) |
| L3OX | L3TEI + `use_origin_extra` (5,000 original rows in every training fold) | L3TEI | oci-free | Never tested; the source rows are clean labels → +0.0000–0.0002 (null likely) | Gate 1 |
| L3T0 | L3TEI + `teacher` | L3TEI | oci-free | T0 hurt on 63 leaves; 3-leaf trees use the logit additively → null to +0.0002. Closes the teacher axis either way | Gate 1 |
| B6 | nested stack TE1 + TF1 + every Phase 2 (a) leg with Gate-2 ADD > 2 SD, C 0.01 | B2 | oci-free | +0.0001–0.0002 over B2 if RM1 passes | — |

GPU: ~9.9 h left this week (meter 19:47 at 03:35Z + M0/MTE). RM1 and TF4f0 launch together, RM0 after RM1.
Projected ~1 h each for RM0/RM1 (unmeasured; the first fold's time is the check) and ~5.5 h for TF4f0 (TF1f0 took 4.1 h).
`realmlp` pip-installs `pytabkit==1.8.0` in the kernel behind the pinned-stack guard. It wasn't smoke-tested on the
laptop (an ad hoc package install there is against the `uv add` rule), so RM1's fold 0 is the smoke test.
**Launched Dec 8 03:20Z** (`aded566`, oci-free tmux `gpu2` and `cpu2`): RM1 and TF4f0 running on Kaggle T4; L3OX running on the VM.

### 2026-12-09 — Phase 2 (a) results; Dec 8 public reads

All six legs finished by Dec 8 08:12Z (RM1 and RM0 took ~10 min each on T4; TF4f0 4.7 h). They were collected at Dec 9 01:00Z, ~17 h late: the chains finished, but nobody read the logs.

| Tag | OOF | vs twin | Gate 1 | Gate 2 ADD vs {TE1, TF1} | Verdict |
|---|---|---|---|---|---|
| RM1 (RealMLP + all-column TE) | 0.836417 | +0.001152 vs RM0 | pass | +0.000017 ± 0.000020 | fail |
| RM0 (RealMLP raw) | 0.835265 | +0.00256 vs M0 | pass | −0.000223 | fail |
| L3OX (+original rows) | 0.836395 | +0.000038 vs L3TEI | null | −0.000042 | origin_extra closed |
| L3T0 (+teacher, 3 leaves) | 0.836291 | −0.000066 vs L3TEI | fail | −0.000045 | teacher closed |
| TF4f0 (TF1 fold 0, 4 epochs) | 0.837021 (fold 0) | +0.000232 vs TF1f0 | < 0.0003 pilot gate | — | lm capacity closed |

B6 not built (no leg passed Gate 2). The base stays **L3TEI**.

What it means:
- **RealMLP is a real family gain, not a pool gain.** All-column TE is worth +0.00115 to RealMLP (4.6× the gate), and RM0 beats our own MLP by +0.0026. But RM1 lands on the strength/disagreement wall like everything else.
- **The public RealMLP passes Gate 2 through strength, not diversity.** Rank corr RM1↔public 0.998, and both correlate with TE1 alike (0.9955 vs 0.9953). The public one is just 0.0004 stronger (0.836801). So the open question is a recipe diff (its TE scheme, epochs/ensembling, the original data?), not a new representation.
- **TF4:** +0.000232 sits between the seed floor and the gate. Pre-registered rule applies: folds 1–4 are not run.

Dec 8 public: CB0 0.83713, CBTE 0.83746, G1TE 0.83316, M0 0.83469, MTE 0.83542. Trees sit on the usual offset (~0.0014). The MLPs sit high (M0 +0.0020, MTE +0.0027): MTE−M0 is +0.00073 public vs +0.000054 OOF, 3.3 public SD. That's a public-only effect with no OOF movement, so it's **provisional** (§5) and changes nothing.

Harness fix: `eligible()` now keeps fold parts (`only_folds` non-empty) out of auto-fill. Tonight's auto-fill would have sent TF4f0, whose "OOF" is one fold's AUC, into the OOF→LB fit. Dec 9 queue: L3TEI, RM1, L3OX, L3T0, RM0.

GPU week Dec 5–11: ~25 h of 30 used (TF4f0 4.7 h, RM1+RM0 ~0.4 h); ~5 h left before Sat Dec 12 00:00 UTC.

### 2026-12-09 (b) — Phase 2 (b) pre-registered (user: "go ahead with that batch… feature exploration can continue on the oracle vm while we use the gpu for real MLP runs")

**Why the public RealMLP is stronger (source diff, `yekenot/ps-s6-e12-realmlp-pytabkit`).** The RealMLP params are identical to ours key for key, and its TE (sklearn `TargetEncoder`, cv 5, smooth auto) is the same kind as ours (per value, cross-fitted). The inputs differ:
1. every numeric's `floor(v)` enters as a **categorical** (`_cat_`), and 11 of those are also TE'd;
2. its TE list drops the raw TE of 4 tenure/hike columns in favour of their floor versions;
3. a 400-quantile income bin is TE'd (not replicated: income already has an exact-value TE).

**Fingerprint screen** (conditioned residual test on L3TEI and B2 OOFs, 30-row groups; `scripts/fingerprint_screen.py`):

| Key | L3TEI z | B2 z |
|---|---|---|
| n_int (row count of whole-number values among the 11 one-decimal columns) | **6.7** | 3.0 |
| work_life_balance is a whole number | **6.0** | **5.3** |
| support − engagement (tenths) | 3.1 | 2.2 |
| income rank in job level × experience band | 1.4 | 2.5 |
| entry clock (tenure ≤ 3, no prior employer, promoted ≤ 0.5 y) | 0.6 | 3.1 |
| age − experience, experience − tenure, tenure − promotion | ≤ 2.2 | ≤ 1.9 |

total_working_years is a whole number in 49% of rows (other 1-decimal columns 9–24%): the fingerprint the public EDA (evgendvorkin) names. *Mechanism:* GReaT writes a number as tokens, so a whole number is a different token path; whether a row took it is a row-level trace, a comb pattern that a magnitude split can't see. The commute lesson applies: z says detectable, not worth.

**New code** (default off; L3TEI bit-check first in the CPU chain): `fe_floor_cat_cols` (pipeline), and four `dataset.py` blocks `fe_int_flags`, `fe_score_gaps`, `fe_rel_income`, `fe_career_diffs`.

**GPU (Kaggle T4, `scripts/vm_dec09_p2b_gpu.sh`), RealMLP ladder, ~10 min each, ~1.2 GPU-h of the ~5.4 left:**

| Tag | Change (one key) | Twin | Prediction | Gate |
|---|---|---|---|---|
| RM1s | model_seed 1 | RM1 | \|Δ\| ≤ 0.0001: the RM noise yardstick | — |
| RM2 | `fe_floor_cat_cols` = 20 numerics | RM1 | +0.0001–0.0003 | Gate 1, Gate 2 |
| RM3 | te_cols = the public list | RM2 | 0.8366–0.8369 (≈ public 0.836801) | Gate 2 ADD > 2 SD |
| RM5 | `fe_int_flags` | RM3 | +0.0000–0.0002 | Gate 1, Gate 2 |
| RM6 | n_ens 16 | RM3 | null | Gate 1 |

Then Gate 2 vs {TE1, TF1} for every RM leg. **B6** = TE1 + TF1 + the single RM leg with the largest passing ADD (RM legs are near-copies, so only one), C 0.01.

**CPU (oci-free, `scripts/vm_dec09_p2b_cpu.sh`), strict twins of L3TEI, ~10 min each:**

| Tag | Change | Prediction |
|---|---|---|
| L3NI | `fe_int_flags` | +0.00005–0.0002 |
| L3SG | `fe_score_gaps` | +0.0000–0.0002 |
| L3RI | `fe_rel_income` | +0.0000–0.0002 |
| L3CD | `fe_career_diffs` | null (exploration point) |
| L3FL | `fe_floor_cat_cols` = 11 one-decimal columns | null (trees have the staircase) |

Gate 1: OOF ≥ L3TEI + 0.00025. Then Gate 2 vs {TE1, TF1}. Gate-1 passers get combined in a follow-up (a combination isn't a strict twin, so it's pre-registered separately).

### 2026-12-09 (c) — Phase 2 (b) results: RealMLP ladder passes Gate 2; B6 0.837183; fingerprints null on trees

Both chains ran 01:42–03:01Z. L3TEI bit-check after the new code: OOF and test max diff 0.0.

**GPU, RealMLP ladder** (Gate 2 vs {TE1, TF1}, C 0.01):

| Tag | OOF | Step vs twin | ADD ± sd | Gate 2 |
|---|---|---|---|---|
| RM1s (seed 1) | 0.836418 | +0.000001 vs RM1 | +0.000017 ± 0.000019 | fail |
| RM2 (+floor categoricals) | 0.836681 | **+0.000264** vs RM1 (Gate 1) | +0.000127 ± 0.000020 | pass |
| RM3 (public te_cols) | 0.836730 | +0.000049 vs RM2 | +0.000137 ± 0.000019 | pass |
| RM5 (+int flags) | 0.836811 | +0.000081 vs RM3 | **+0.000165 ± 0.000020** | pass |
| RM6 (n_ens 16) | 0.836828 | +0.000098 vs RM3 | +0.000164 ± 0.000019 | pass |

**B6 = TE1 + TF1 + RM5 (nested L2 logit, C 0.01): OOF 0.837183, +0.000177 over B2.** That's 8 paired SD in OOF, but under the 0.00025 shipping gate, so public can neither confirm nor deny it. Its public read is provisional; the finals choose by OOF.

What it means:
- **The floor categorical was the missing input.** RealMLP gets the integer part as a category (one-hot or embedding) and moves +0.000264. That step alone takes RM1 from fail to pass. The remaining steps each sit below the gate but add up: RM5 (0.836811) matches the public 0.836801.
- **The same input hurts trees** (L3FL −0.000167). Trees read the staircase from magnitude splits already; a smooth net can't put a step at every integer, so the category helps it. A representation's value depends on the learner's inductive bias (playbook §7).
- **RealMLP seed noise is tiny** (one pair, 0.000001), so each RM step of 0.00005–0.0001 is likely real but below the gate. RM5 and RM6 changed different keys from RM3, so a combination is the next probe.

**CPU, fingerprint blocks on L3TEI:** L3NI +0.000013, L3SG −0.000115, L3RI −0.000023, L3CD +0.000004, L3FL −0.000167. All fail Gate 2. The fingerprint axis is closed on trees: n_int's z 6.7 was detectable, not worth (the commute lesson, a second time).

### 2026-12-09 (d) — Phase 2 (c) pre-registered (user: "run more experiments")

New Gate-2 pool: **{TE1, TF1, RM5}** (B6's legs). A new leg has to add to B6, not to B2. Ledger rows are RUNNING.

**GPU (`scripts/vm_dec09_p2c_gpu.sh`), ~0.6 GPU-h:**

| Tag | Change vs RM5 | Prediction |
|---|---|---|
| RM7 | n_ens 16 | +0.00005–0.0001 (RM5 and RM6 moved different keys) |
| RM5e4 | n_epochs 4 | null to +0.0001 |
| RM5s1 | model_seed 1 | \|Δ\| ≤ 0.0001: second RM seed pair, and a bag member |

B7 = B6's legs + the best passing leg.

**CPU (`scripts/vm_dec09_p2c_cpu.sh`): the view that made RealMLP pass, tried on other learners.**

| Tag | Change | Twin | Prediction |
|---|---|---|---|
| L3TA | te_cols = all 27 raw | L3TEI | −0.0001 to +0.0002 |
| L3TP | te_cols = the public list (floor categoricals TE'd) | L3FL | +0.0001–0.0003 over L3FL |
| GTA | te_cols = all 27 raw (GLM on per-value logits) | G1TE | 0.834–0.836: weak but different, so Gate 2 is the test |

Ops note: the CPU chain sleeps 3 min before its `vm_sync`. In batch (b), the two chains' simultaneous `git pull`s collided and the CPU chain exited ("Cannot fast-forward to multiple branches"); it was relaunched by hand.

### 2026-12-09 (e) — Phase 2 (c) results: the RealMLP recipe is saturated; all-column TE doesn't help trees

Ran 03:07–03:40Z. Gate 2 vs {TE1, TF1, RM5}:

| Tag | OOF | vs twin | ADD ± sd | Verdict |
|---|---|---|---|---|
| RM7 (RM5 + n_ens 16) | 0.836838 | +0.000027 | +0.000009 ± 0.000010 | null |
| RM5e4 (4 epochs) | 0.836704 | −0.000107 | +0.000035 ± 0.000013 | marginal pass → B7 |
| RM5s1 (seed 1) | 0.836782 | −0.000029 | −0.000001 | seed pair |
| L3TA (trees, TE of all 27) | 0.836369 | +0.000012 vs L3TEI | −0.000057 | null |
| L3TP (trees, public TE list) | 0.836278 | +0.000088 vs L3FL | −0.000064 | null |
| GTA (GLM, TE logits of all 27) | 0.834825 | +0.0034 vs G1TE | −0.000228 | Gate 1 only |

- **RealMLP seed SD ≈ 0.00002** (pairs 0.000001, 0.000029). So RM5's +0.000081 and RM6's +0.000098 were ~4–5 seed SD: real, just below the shipping gate. More ensembling or epochs on top of RM5 adds nothing. The recipe is saturated.
- **B7** (B6 + RM5e4) 0.837223 = +0.00004 over B6: a tie, so B6 stays.
- **Pool pruning:** in {TE1, TF1, RM5}, TE1's rank-mean leave-one-out is −0.000001. In the nested stack, **B8 = TF1 + RM5 is 0.837148, 0.000035 below B6**. TE1 still earns a little at the stack level. B6 vs B8 is a near-tie, left to CP2/CP3 (Final A's pool rule).
- **All-column TE is a RealMLP thing, not a tree thing:** trees +0.000012, GLM a big Gate-1 gain but no Gate-2 value. Same lesson as L3FL: the value of a view depends on the learner.

### 2026-12-10 — Dec 9 public reads

The Dec 9 slots were spent by the nightly scheduler; scores were backfilled at 01:37Z. Public paired SD is 0.000219.

| Tag | OOF | Public | vs B2 public (0.83807) |
|---|---|---|---|
| B6 (stack TE1+TF1+RM5) | 0.837183 | **0.83829** | +0.00022 (1.0 SD) |
| RM5 (RealMLP) | 0.836811 | 0.83816 | +0.00009 |
| RM2 | 0.836681 | 0.83807 | 0 |
| RM1 | 0.836417 | 0.83769 | −0.00038 |
| L3TEI | 0.836357 | 0.83760 | −0.00047 |

- The public order matches the OOF order across the five runs. B6's public gain agrees in sign with its OOF gain of +0.000177, but at 1 paired SD it proves nothing (§5: trust the sign, halve the size). B2 stays champion on record until CP2.
- RM5 is the first single model of ours to beat the B2 stack on public. That fits RealMLP, not trees, being where this contest's movement is.
- Rank 438 / 1286 (B6). The #100 line is 0.83897, 0.00068 above us.
- The Dec 10 queue is unchanged: RM6 RM3 B8 RM5s1 GTA.

### 2026-12-11 — Dec 10 public reads; next steps on the dashboard

Scheduler 23:15Z Dec 10: RM6 0.83812 · RM3 0.83810 · **B8 0.83827** · RM5s1 0.83815 · GTA 0.83654.
- B8 (TF1 + RM5) vs B6 (+TE1): 0.83827 vs 0.83829, a public tie, matching the OOF gap of −0.000035. It stays a CP2/CP3 pool question.
- RM5 vs RM5s1 on public: 0.83816 vs 0.83815. The seed noise is as small on public as on OOF.
- Rank 477 / 1390: the field grew, and our best is still 0.83829.
- **Banked backlog:** tonight's auto-fill (L3TP B7 L3TA RM5e4 RM7) uses the last 5 banked runs. Dec 12 has nothing yet.
- **GPU:** ~5.4 h are left this week, reset Dec 12 00:00Z, and nothing is planned. Proposed but not pre-registered: TabM on RM5's input view.
- Dashboard: the "In flight and next" panel now also lists `experiments/next_steps.csv` (when / track / status / item), which is updated at every ritual.

### 2026-12-12 — Dec 11 public reads; Phase 3 (a) pre-registered (fill the Dec 12 slots)

Scheduler 23:15Z Dec 11: **B7 0.83833** (new public best) · RM7 0.83815 · RM5e4 0.83811 · L3TA 0.83789 · L3TP 0.83778.
- B7 vs B6: +0.00004 on public (0.2 paired SD), +0.00004 on OOF. A tie on both, so B6 stays (ties go to the simpler).
- RM7/RM5e4 sit at RM5's level, and L3TA/L3TP below L3TEI, all as OOF said. Rank 506 / 1491.
- GPU: about 5.4 h of the Dec 5–11 week went unused (the TabM proposal was never approved). The new week has 30 h and resets Dec 19.

**Phase 3 (a), pre-registered** (the user asked for more models to fill the idle slots). The aim is to put every slot to use while testing the one thing Gate 2 has rewarded: diversity among smooth models.

| Tag | Where | What | Twin | Prediction | Gate |
|---|---|---|---|---|---|
| B9 | oci-free CPU | stack TE1 TF1 + all 7 RealMLP runs, C 0.01 | B7 | +0.00002 to +0.00008 over B7 | vs B7 (informative) |
| B10 | oci-free CPU | Caruana climb on B9's legs | B9 | \|diff\| ≤ 0.00003 | method check |
| B11 | oci-free CPU | B9 + every Gate-2 failure (TD1 CB0 CB1 L3TEI GTA) | B9 | tie ±0.00003 | vs B9 |
| RMNT | Kaggle T4 | RM5 with te_cols [] | RM5 | solo 0.8355–0.8363; ADD +0.00002 to +0.00008 | Gate 2 vs {TE1, TF1, RM5} |
| RM5e2 | Kaggle T4 | RM5 at 2 epochs | RM5 | solo −0.0001 to −0.0003; ADD +0.00002 to +0.00005 | Gate 2 |

Mechanisms: (B9) RM5e4 added despite a worse solo score, so RealMLP runs carry partly independent errors. (B11) Gate 2 tests one leg at a time, and joint addition is untested. (RMNT) every pool leg sees the label through TE or the LM; a RealMLP that never sees a TE rate should err differently. (RM5e2) training length moved the error pattern in RM5e4.
Why not more tree models on the VM: every tree feature probe in Phase 2 was null, and the 2-core VM is too slow for neural nets. The VM therefore does the stacks and the watching, and the GPU does the models.
Scripts: `scripts/vm_dec12_p3a_cpu.sh` (cpu5) and `scripts/vm_dec12_p3a_gpu.sh` (gpu5). All five are auto-filled at 23:15Z. Next (Dec 13): a TabM learner on RM5's view, then B12.

**Phase 3 (a) CPU results** (02:42Z, oci-free): B9 **0.837214** (−0.000009 vs B7; prediction missed) · B10 **0.837224** (climb keeps TF1×2, TE1, RM7, RM5e4; method check passed) · B11 **0.837247** (+0.000033 vs B9, at the edge of the predicted tie). All are under the 0.00025 gate. The rank-mean curve peaks at 4 legs (TE1 TF1 RM5 RM5e4) and falls after that. More RealMLP runs carry nothing new, and the failed legs add only jointly and only a little. All three go out tonight as OOF→LB fit points. GPU legs RMNT and RM5e2 launched 02:40Z.

**Phase 3 (a) GPU results** (02:50Z, Kaggle T4): RMNT **0.836556** (solo prediction hit) and RM5e2 **0.836688** (−0.000123 vs RM5, prediction hit). **Both fail Gate 2** vs {TE1, TF1, RM5} (ADD −0.000022 / −0.000035). Taking TE away makes RealMLP weaker without making it different enough, and a shorter training run adds nothing (RM5e4's marginal pass looks like noise at 2.7 SD). The realmlp axis is closed for input and length variants. The next diversity has to come from a new model type (TabM). All five Phase 3 (a) runs go out tonight.

### 2026-12-13 — Dec 12 public reads; slot panel on the dashboard; TabM pre-registered (Phase 3 a2)

Scheduler 23:15Z Dec 12: B9 **0.83832** · B10 **0.83832** · B11 **0.83832** · RM5e2 0.83802 · RMNT 0.83787. The three stacks tie B7 (0.83833) on public, as their OOF said (all within 0.000033). RMNT and RM5e2 sit below RM5 (0.83816), in the same order as OOF.

**Dashboard:** new `scripts/subs_snapshot.py` (a ritual step, before dashboard.py) writes `reports/subs_latest.json`. It holds slots used and left per UTC day, taken from the Kaggle submissions table, and tonight's run order, read from the oci-free scheduler (`submit_scheduler.py list`) with a laptop estimate as fallback. The dashboard shows a "Slots today" tile (it turns amber when tonight's banked runs don't fill the slots that are left) and a "Daily submissions" section with the per-day chart and tonight's list. Contest so far: 60 of 60 slots used, none idle.
**Fix:** `GPU_LEARNERS` lacked `realmlp`, so gpu_snapshot never counted RealMLP kernels. Added `realmlp` and `tabm`.

**TM1, pre-registered.** TabM-D (pytabkit 1.8.0, the package the RealMLP kernels already install), on RM5's exact input view. Strict twin of RM5: `learner` is the only key that changes.
- HYPOTHESIS: TabM is a second smooth family. It has 32 BatchEnsemble members sharing one backbone, with piecewise-linear numeric embeddings; RealMLP has 8 jointly trained MLPs with PLR embeddings. On the same lookup view, TabM should err differently from RM5.
- MECHANISM: Gate 2 has only rewarded smooth models on lookup views, and the RealMLP variants are exhausted (RM7, RM5e4, RM5s1, RMNT, RM5e2). New diversity has to come from a new family.
- PREDICT: solo 0.8360–0.8368; Gate 2 ADD +0.00003 to +0.00012 vs {TE1, TF1, RM5}.
- GATE: Gate 2 (ADD > 2 SD, SWAP > 0). **B12** = TE1 + TF1 + RM5 + TM1 (C 0.01) is built only if it passes; its prediction is +0.00003 to +0.00012 over B6.
- Settings (`tabm_params`): tabm-mini, k 32, PWL embeddings (48 bins, d 16), 3×512 blocks, dropout 0.1, lr 2e-3, batch 1024, at most 20 epochs with patience 4, AMP. The best epoch is chosen on the validation fold by 1−AUC. TabM one-hots categoricals, so categoricals over 128 levels are dropped: on this view that is only `fl_monthly_income` (5,446 levels), and `monthly_income` stays in as a numeric and through its TE.
- Smoke test (laptop CPU, 5%, 2 folds, 2 epochs): OOF 0.830778, end to end. Chain: `scripts/vm_dec13_p3a2_gpu.sh` (gpu6). TM1 and B12 are auto-filled tonight ahead of the old L3 probes.

**TM1 result** (02:41Z Dec 13, Kaggle T4): **0.836610** solo (prediction hit). **Gate 2 fail** vs {TE1, TF1, RM5}: ADD +0.000025 ± 0.000013 (1.9 SD), SWAP +0.000026. B12 not built. A second MLP family on RM5's view is too close to RM5; the tabm axis is closed. The CP2 default applied at Dec 13 12:00Z (tree base L3TEI; Final-A pool = B6's legs).

### 2026-12-14 — Dec 13 public reads; Phase 3 (b) pre-registered (user: "run more jobs… start the next model family… keep running things on the oracle VM… NODE… model combinations on the VM")

Scheduler 23:15Z Dec 13: TM1 · L3RI **0.83758** · L3CD 0.83756 · L3FL 0.83752 · L3SG 0.83734. Rank 601 / 1702 (B7 0.83833; #100 0.83900).
Nothing ran from 02:41Z Dec 13 to now, and only ~2 of the week's 30 GPU hours are used (resets Dec 19).

**Environment:** a new optional dependency group `nn` (`torch==2.15.0`, `pytabkit==1.8.0`, `skorch==1.4.0`). The lock only adds packages; the pinned stack (numpy, pandas, sklearn, lightgbm…) is unchanged. On oci-free (aarch64, 2 cores): `uv sync --group nn --inexact`. Kernels pip-install the same packages behind the pinned-stack guard (multi-package `PIP_SPEC` now splits).

**Phase 3 (b), pre-registered.** Three new families on RM5's exact view (strict twins of RM5: only `learner` changes), plus combinations on the VM.

| Tag | Where | What | Twin | Prediction | Gate |
|---|---|---|---|---|---|
| FT1 | Kaggle T4 | FT-Transformer (pytabkit FTT_D, d 192, 3 layers, 8 heads) | RM5 | solo 0.8358–0.8368; ADD 0 to +0.00010 | Gate 2 vs {TE1, TF1, RM5} |
| TR1 | Kaggle T4 | RealTabR (retrieval of 96 nearest rows) | RM5 | solo 0.8350–0.8368; ADD +0.00003 to +0.00015 | Gate 2 |
| NO1 | oci-free CPU | NODE (our torch code, 2 × 256 oblivious trees, depth 6) | RM5 | solo 0.8340–0.8365; ADD 0 to +0.00010 | Gate 2 |
| B13 | oci-free | stack B11's 14 legs + TM1, C 0.01 | B11 | +0 to +0.00003 | informative |
| M1 | oci-free | L2 stack TE1 TF1 RM5 + LightGBM on its residual (logits + raw columns), nested | B6 | −0.00005 to +0.00008 | 0.00025 |
| M2 | oci-free | M1's method on B13's 15 legs | B13 | −0.00005 to +0.00008 | 0.00025 |
| B14 | oci-free | B6 legs + every Phase 3 (b) leg passing Gate 2 (only if one passes) | B6 | +0.00003 to +0.00015 | 0.00025 |
| B15 | oci-free | B13's legs + FT1 TR1 NO1 | B13 | +0 to +0.00008 | informative |

Mechanisms:
- (FT1) Attention mixes column tokens per row, so the interactions it learns are row-specific; RealMLP and TabM learn fixed ones. TM1 failed for being an MLP like RM5, and FTT's mixing is structurally different.
- (TR1) Retrieval: each row finds its nearest training rows and reads their labels. That is an explicit learned lookup, the structure this dataset keeps rewarding (TE1, the floor categoricals in RM2+).
- (NO1) NODE is a tree ensemble trained by gradient descent. It splits on thresholds like the GBDT legs, but learns them jointly like the NN legs. No differentiable-tree model is in the pool. Our own implementation (`src/node.py`, unit-tested in `tests/test_node.py`, including a gradient check of entmax-1.5).
- (M1/M2) The L2 stack gives each leg one weight everywhere. Trees fit on the stack's residual, from the logits plus the raw columns, could learn where each leg is trustworthy. The prior is weak: S6E11's meta-stackers lost to the L2 stack (playbook §14), but that pool was 180 public legs and this one is 3 (M1) or 15 (M2) of our own.
- (B13/B15) B11 showed that Gate-2 failures add a little jointly; these test whether TabM and the new families do too.

Settings: `ftt_params` batch 1024, lr 3e-4, ≤ 12 epochs, patience 3. `tabr_params` batch 1024, ≤ 12 epochs, patience 3, contexts frozen after 4 epochs, categoricals ≤ 16 levels one-hot by us (pytabkit 1.8.0's TabR drops every native categorical under sklearn 1.9: its `SimpleImputer(fill_value=nan)` empties the block), wider ones dropped (their information is in the TE columns). `node_params` 2 layers × 256 trees, depth 6, tree_dim 2, Adam lr 1e-3, batch 256, ≤ 8 epochs, patience 2 (VM smoke at 10%, 2 folds: batch 1024 × 3 epochs 0.7212, batch 256 × 4 epochs **0.8260** and still rising; NODE is step-bound, and batch 256 costs 45 s vs 39 s per 10% epoch, so ~12 min per full-fold epoch and ~8 h for NO1); numerics rank-gauss, categoricals ≤ 16 levels one-hot. The epoch is picked on the validation fold by AUC, except FT1 and TR1 (validation log-loss: pytabkit's FTT and TabR interfaces offer only class_error and cross_entropy; found by the VM smoke tests).
TabR's neighbour search: pytabkit calls faiss (a GPU flat index on CUDA). Rather than install faiss-gpu-cu12, which brings its own CUDA 12.9 runtime wheels into the Kaggle image, `src/faiss_torch.py` stands in for the four calls it makes: exact brute-force L2 top-k by torch matmul, tested against numpy (`tests/test_faiss_torch.py`). It is used only when real faiss does not import.
Scripts: `scripts/vm_dec14_p3b_gpu.sh` (gpu7: FT1 and TR1 on two T4s at once, then Gate 2) and `scripts/vm_dec14_p3b_cpu.sh` (cpu6: B13, M1, M2, NO1, then Gate 2 of NO1, B14, B15 after GPU7_DONE). Everything is auto-filled by the scheduler, newest first.

**Phase 3 (b) combinations** (04:01–04:03Z, oci-free): TM1 public **0.83813** (= RM5 0.83816, as OOF said).
- B13 **0.837259**: +0.000012 over B11 (prediction +0 to +0.00003 hit). TabM adds a hair jointly; a tie.
- M1 **0.837182** (= B6 0.837183) and M2 **0.837253** (= B13). Both LightGBM residual stages early-stopped within a minute: past the L2 logit stack, the raw columns carry nothing learnable about where each leg is right. The meta axis is closed; S6E11's lesson holds on our own legs too.
- Smoke tests (VM CPU): TabR 5% × 2 epochs **0.830076**; NODE 10% (see settings). FT1 and TR1 launched 03:58Z on two T4s; NO1 started 04:03Z on the VM CPU (~8 h).

### 2026-12-16 — Phase 3 (b) results; Dec 14–15 public reads; a lost GPU day; Phase 3 (c) GAMs pre-registered; schedule and check-ins

**Phase 3 (b) results.** None of the new families passes Gate 2 against {TE1, TF1, RM5}.

| Tag | OOF | Gate 2 ADD / SWAP | Public | Verdict |
|---|---|---|---|---|
| FT1 (FT-Transformer) | 0.835186 | −0.000155 (SD 0.000021) / −0.000235 | 0.83761 | fail |
| NO1 (NODE, VM CPU) | 0.834966 | −0.000182 / −0.000284 | 0.83660 | fail |
| B15 (B13's legs + FT1 + NO1) | 0.837252 | — | 0.83835 | tie with B13; weights FT1 −0.038, NO1 −0.048 |
| B14 | not built | (no leg passed) | | |

TabM, FTT and NODE all saw RM5's exact input view and learned the same smooth function, only worse. On this dataset a new architecture on the same inputs doesn't add a new error pattern.

**Public reads.**
- B13 **0.83835** is our best public, tied with B15 and M2.
- RM1s 0.83765 vs RM1 0.83769: a pure seed change moves public by 0.00004, inside the paired public SD.
- L3NI 0.83766 and L3T0 0.83754 vs L3TEI 0.83760: both noise, as OOF said.

**What went wrong, Dec 15.** TR1 died at import: pytabkit's RealTabR also needs `skorch`, which was missing from the tabr pip spec. TR1b, with that fixed, launched at 01:15Z Dec 15 and ran out of T4 memory in the first epoch. By default, pytabkit's TabR encodes all ~560k candidate rows with gradients at every training step. The chain logged `TR1b ADOPT FAILED` within the hour, and nothing looked at it until a person asked on Dec 16.
- Cost: the GPU sat idle for about 24 h, and the Dec 16 scheduler had 1 eligible run for 5 slots.
- Fix 1, code: `tabr_params` now sets `memory_efficient: True`, which encodes candidates without gradients and back-propagates only through each row's retrieved context, as the TabR paper does. `candidate_encoding_batch_size` is 8192. VM smoke test: 2% × 1 epoch, 0.818505.
- Fix 2, process: see the check-ins below.

**Schedule and check-ins (new).**
- `scripts/vm_checkin.py` runs on oci-free by cron every 2 h (`0 */2 * * *`) and appends a row to `logs/checkins.csv`. Each row records whether a Kaggle kernel is running, which tmux chains are alive, how many runs tonight's scheduler would send against the free slots, and any chain log from the last 24 h containing FAILED, Traceback or OutOfMemoryError.
- `scripts/checkin.py` (laptop) runs one check-in now and copies the log to `experiments/checkins.csv`.
- `experiments/schedule.csv` holds the timed plan, each row with what its check-in must verify.
- The dashboard shows all three under "Schedule and check-ins".
- The first check-in (01:50Z Dec 16) flagged exactly this failure: `GPU idle; CPU idle; 4 unfilled; vm_dec15_tr1b FAILED`.

**Phase 3 (c), pre-registered (user: "what about GAMs?").**
- Motivation: the capacity curve says the structure is low-order. L3 (3 leaves, at most 2-way interactions per tree) beat A0 (63 leaves) by +0.0010. If the generator wrote each field given the label (Phase 5's hypothesis), the log-odds are a sum over fields. An additive model is then the right shape, and its errors would differ from the trees'.
- Both GAMs are strict twins of A0 on the raw columns.

| Tag | Where | What | Twin | Prediction | Gate |
|---|---|---|---|---|---|
| GA0 | oci-free CPU | LightGBM, one feature per tree (`additive_only`): a boosted GAM | A0 | solo 0.8350–0.8362; ADD 0 to +0.00008 | Gate 2 vs {TE1, TF1, RM5} |
| GA1 | oci-free CPU | EBM (`interpret-core` 0.7.3; GA2M: per-feature curves + 10 detected pairs, 8 bags, max_bins 1024) | A0 | solo 0.8350–0.8365; ADD 0 to +0.00010 | Gate 2 |
| TR1c | Kaggle T4 | TR1's pre-registration, memory_efficient | RM5 | as TR1 | Gate 2 |
| B16 | oci-free | stack B13's legs + whichever of TR1c, GA0, GA1 exist | B13 | +0 to +0.00008 | informative |

- Environment: `uv add interpret-core==0.7.3`; the lock adds only that package. VM smoke test: EBM at 5% × 2 folds × 2 bags, 0.830392 in 22 s, 0.46 GB.
- Scripts: `scripts/vm_dec16_gpu9.sh` (TR1c) and `scripts/vm_dec16_cpu7.sh` (GA0, GA1, Gate 2, then B16 after GPU9_DONE).
- Tonight's queue, in order: B16, TR1c, GA1, GA0, L3OX.

### 2026-12-16 (b) — Phase 3 (c) results: GAMs and retrieval fail Gate 2; TP2 pre-registered

| Tag | OOF | Gate 2 ADD / SWAP vs {TE1, TF1, RM5} | Verdict |
|---|---|---|---|
| GA0 (LightGBM, one feature per tree) | 0.835235 | −0.000153 (SD 0.000022) / −0.000215 | fail |
| GA1 (EBM, GA2M) | 0.836299 | −0.000065 (SD 0.000013) / −0.000072 | fail |
| TR1c (RealTabR, memory_efficient; 5.2 T4-h) | 0.835832 | −0.000099 (SD 0.000016) / −0.000153 | fail |
| B16 (B13's legs + all three) | 0.837253 | = B13 (−0.000006); weights −0.015 to −0.025 | tie |

**What was learned.**
- **The signal is nearly additive.** EBM on the 27 raw columns, with per-feature curves plus 10 pairs and no target encoding, scores 0.836299. That beats 3-leaf LightGBM (0.836058) and matches L3TEI (0.836357), which needs the income TE. EBM's 1024-bin per-feature curves *are* a per-value lookup, learned inside the model. Main effects alone (GA0) reach 0.835235; the gap to GA1 is what about 10 pairs add.
- **That structure is already in the pool.** Every family since Phase 3 (a) (TabM, FTT, NODE, RealTabR, GAM, EBM) fails Gate 2 by about −0.0001. The stack gives each a small negative weight. Phase 3 has hit the wall on our own legs.
- **The fixes worked.** TR1c ran to completion, and the check-ins caught the idle state early.

**Phase 3 (c2), pre-registered: TP2.** This is the plan's fallback for a TR1c failure, and the last open tfm variant. The weekly GPU quota is use-it-or-lose-it (about 22 h left before the Dec 19 reset).

| Tag | Where | What | Twin | Prediction | Gate |
|---|---|---|---|---|---|
| TP2 | Kaggle T4, ~9 h | TabPFN 3.5, full fold context, on TE1's view (TP1 + `te_cols` [monthly_income, overtime_hours_per_week]) | TP1 | solo 0.8355–0.8366; ADD −0.00010 to +0.00005 (likely fail) | Gate 2 |

- Mechanism: TP1 lacked the income lookup that every passing leg has. Given the TE columns, an in-context learner reads the per-value rates by attention, not by splits or MLP layers.
- Script: `scripts/vm_dec16_gpu10.sh`. It enqueues TP2 for Dec 17 if it lands.

### 2026-12-16 (c) — Dec 17 slots banked on the idle VM CPU (pre-registered)

Phase 3 has hit the wall, so the CPU banks runs that inform CP3 and the instrument, not new families:
- **R6**: an unfitted rank-mean of B6's legs. Predict −0.00010 to 0 vs B6.
- **R13**: the same over B13's 15 legs. Predict −0.00030 to −0.00005 vs B13, because equal weights let weak legs dilute.
- These two are the playbook's "rank-mean own legs" Final-A recipe against the C 0.01 stack. Their public reads go to the Final A decision at CP3.
- **L3TEIs1** and **GA1s1** are seed twins (model_seed 1). They measure the public seed floor for LightGBM and for EBM (with 8 bags, EBM should be within 0.00002 OOF).
- Script: `scripts/vm_dec16_cpu8.sh`.
- Dec 17's 5: TP2 R6 R13 L3TEIs1 GA1s1.

### 2026-12-16 (d) — TP2 fails; GPU refilled with a TabM seed bag (pre-registered)

**TP2** (TabPFN 3.5 on TE1's view) landed at 0.835014: Gate 2 ADD −0.000136 ± 0.000023, SWAP −0.000191. Fail. Giving TabPFN the income and overtime target encodings did not rescue it, so the tfm axis is closed. It is queued for Dec 17 (slot 1) so its public score is recorded.
**L3TEIs1** (L3TEI at seed 1) 0.836341, −0.000016 vs L3TEI: the LightGBM seed floor in OOF is about 0.00002.

**gpu11 (pre-registered):** the 20:00Z check-in flagged the GPU idle since 17:36Z, with about 14 h of this week's quota left before the Dec 19 reset.
- **TM1s1** = TM1 (TabM, the largest weight in B16 at +0.206, and the near-pass at ADD 1.9 SD) with model_seed 1.
- **TMb** = the rank-mean of TM1 and TM1s1.
- *Hypothesis:* part of TM1's error is seed noise. *Mechanism:* neural fits vary with initialisation and batch order much more than GBDT fits, so two seeds keep the shared signal and halve the seed-specific variance.
- *Predict:* TM1s1 within ±0.0002 of 0.836610; TMb +0.00005 to +0.00015 over TM1, ADD +0.00003 to +0.00006.
- *Gate:* TMb passes Gate 2 → TMb replaces TM1 in the Final-A stack. This is a Final-A hardening step, not a new family.

### 2026-12-16 (e) — gpu11 read: the TabM seed bag passes Gate 2 but does not move the stack

- **TM1s1** 0.836689: +0.000079 vs TM1. Gate 2 ADD +0.000037 ± 0.000013 (2.8 SD), SWAP +0.000048: **pass**, where TM1 itself was 1.9 SD. One seed of the same model sits on each side of the gate. This is a lesson about the gate: a near miss on a neural leg can be seed noise, so a 2-seed read is the honest verdict.
- **TMb** (rank-mean of TM1 and TM1s1) 0.836826: +0.000216 vs TM1, above the predicted +0.00005 to +0.00015. Gate 2 ADD +0.000042 (3.5 SD): **pass**.
- **B17** = B13 with TMb in TM1's place (built under the (d) gate): 0.837261, **+0.000002 vs B13: a tie**. The stack gives TMb +0.053 where B16 gave TM1 +0.206. With 15 legs, including 6 RealMLP fits, the stack already averages out the seed noise that the 3-leg Gate-2 pool exposes. B13 stays the Final-A stack recipe, and B17 is not queued because public can't break an OOF tie.
- **GA1s1** 0.836309: +0.000010 vs GA1, as predicted. EBM's 8 outer bags already make it seed-stable.
- Dec 17 queue: TP2, TMb, R6, R13, L3TEIs1. TM1s1, GA1s1 and B17 go to Dec 18 by auto-fill.

### 2026-12-17 — Dec 16 public read

The scheduler submitted 5 and left 0 unfilled.
- **B16** scored 0.83835, the same as B13, matching its OOF tie.
- **L3OX** 0.83756 (L3TEI 0.83760), **GA1** EBM 0.83753, **TR1c** RealTabR 0.83753, **GA0** LightGBM-GAM 0.83683. These public scores order the same way as their OOF scores; none is a public-only surprise.
- **Rank** 724 / 1979: the field grew by 65 and we didn't move. #100 is 0.83906, +0.00071 above us.

The GPU and CPU are idle. That is intentional: the only Final-A seed work left is a TF1 twin, which needs 5 fold kernels, and B17 just showed that seed bags don't move the 15-leg stack. The remaining ~12.5 GPU-h this week are better left for the user's CP3 decision than spent on a null.

### 2026-12-17 (b) — Dashboard: 5-day submission lanes

The user couldn't tell from the dashboard which runs were queued. The experiments tab now opens with **Submission slots, 5-day window**: two days back, today and two days ahead, with 5 slots per UTC day and a hover/focus model card on each slot (description, run_id, learner, OOF, public, phase/axis, twin, ledger verdict and one-liner, and who picked it).
- **Past days and today's used slots** come from the Kaggle submissions table, matched by the `[run_id]` prefix.
- **Today's free slots** show what the 23:15Z scheduler would send.
- **The next two days** continue that same pick order, as if nothing new were banked. Any slot left over shows as OPEN, meaning a run still needs banking.

`scripts/slot_lanes.py` runs **on oci-free by cron**, hourly at :20 plus 23:35 after the scheduler, and writes `logs/slot_lanes.json`. It is idempotent: the file is a pure function of the submissions table, the queue and runs.csv, rebuilt whole rather than appended to. It is rewritten atomically, and only when its content changes. `checkin.py` copies it to `reports/slot_lanes.json`, and `dashboard.py` overlays the laptop's ledger onto the cards. The cron job deliberately skips `vm_sync`, because a git pull mid-chain can change a running bash script; the VM's ledger copy may therefore lag. The crontab was backed up to `logs/crontab.bak.20261217`.

### 2026-12-17 (c) — Two leg ablations of the B13 stack, banked for Fri Dec 18 (pre-registered)

The user asked for 2 more runs banked for Friday. Nothing eligible was left: the unsubmitted runs are fold parts, parity copies or NOSUBMIT. So the 2 runs are ablations that CP3 needs anyway. Both are nested L2 logit stacks at C 0.01, as strict twins of B13 (same recipe, a leg set chosen *a priori*). Both are judged on OOF with paired bootstrap SD against B13. Public is only an extra paired OOF→LB point and never breaks a tie.

- **B18 = B13 without TF1** (14 legs).
  - HYPOTHESIS: TF1, the GPT-2 serialised-row learner, is load-bearing. It carries the largest stack weight (+0.297), and no other leg reads the rows as text.
  - MECHANISM: TF1's errors are the least correlated with the tree and MLP legs, so the stack cannot rebuild its signal from the others.
  - PREDICT: OOF drops by 0.0001 to 0.0003 vs B13.
  - GATE: a drop larger than 2 paired SD means Final A depends on TF1, and TF1's 5 fold kernels are a single point of failure to protect. A drop within 2 SD means TF1 is replaceable.
- **B19 = one leg per family**: TE1, TF1, RM5, TD1, CB1, L3TEI, GTA, TM1 (8 legs). It drops RM2, RM3, RM6, RM7, RM5e4, RM5s1 and CB0.
  - HYPOTHESIS: the six extra RealMLP variants and CB0 are near-duplicates; the stack spends weight on them in offsetting pairs (RM2 −0.044, RM3 −0.030, CB0 −0.072).
  - MECHANISM: duplicates add variance to the weights, not new signal.
  - PREDICT: within −0.00008 of B13.
  - GATE: within 2 paired SD of B13 means the simpler 8-leg recipe is the CP3 candidate for Final A (playbook: take the simpler option when OOF can't separate two). A larger drop means the RealMLP variants carry real signal (RM5e4 has weight +0.189).

**Result (01:45Z).** Both ablations are below B13 by more than 2 paired SD, so the full 15-leg B13 recipe stays Final A.
- **B18** (no TF1): 0.837186, −0.000072 (paired SE 0.000013, 5.5 SD). **TF1 is load-bearing**, so its 5 fold kernels are the part of Final A to protect. The prediction (−0.0001 to −0.0003) missed on the small side because the premise that TF1 is "the only text view" was wrong: TD1, the distilgpt2 serialised-row learner, also reads the rows as text and takes over much of TF1's role (its weight goes from +0.107 to +0.311).
- **B19** (one leg per family): 0.837217, −0.000042 (paired SE 0.000008, 5 SD). The size was within the prediction, but it fails the 2-SD gate. The RealMLP variants are not just duplicates: each is a different fit, and together they carry signal the stack uses. The 8-leg recipe is rejected.

Both are banked for Dec 18, which makes 5/5 with B17, TM1s1 and GA1s1. Their public scores give two more paired OOF→LB points.

### 2026-12-18 — Dec 17 public read

The scheduler submitted 5 and left 0 unfilled. Every public difference below is under one paired public SD (0.000219), so these are readings of sign only (§5).

| Pair | OOF Δ | Public Δ | Reading |
|---|---|---|---|
| R6 vs B6 (rank-mean vs stack, 3 legs) | −0.000035 | −0.00001 (0.83828 vs 0.83829) | sign agrees |
| R13 vs B13 (rank-mean vs stack, 15 legs) | −0.000188 | −0.00006 (0.83829 vs 0.83835) | sign agrees; the fitted stack stays |
| TMb vs TM1 (TabM 2-seed bag) | +0.000216 | −0.00001 (0.83812 vs 0.83813) | invisible on public, as expected |
| L3TEIs1 vs L3TEI (seed only) | −0.000016 | +0.00005 (0.83765 vs 0.83760) | public seed noise ≈ 0.00005 |

TP2 scored 0.83657, in line with its OOF. With every scored run in the fit, the OOF→LB fit now gives σ/slope 0.000350; at CP1 it was 0.000242. The gate stays frozen at 0.00025 and is not re-tuned mid-contest. Rank is 773 / 2077: the field grew by 92, and #100 is at 0.83907 (+0.00072 above us).

### 2026-12-18 (b) — CHECKPOINT 3 draft (Phase 3: families + Final A)

**What was done (Dec 12–18).** Eleven new learners were tried on the frozen split, each a strict twin with Gate 2 run against {TE1, TF1, RM5}:
- RealMLP (RM2–RM7, RM5e4, RM5s1);
- TabM (TM1, TM1s1, TMb);
- FT-Transformer (FT1) and NODE (NO1);
- RealTabR (TR1c);
- two GAMs (GA0 LightGBM-GAM, GA1 EBM);
- TabPFN on the target-encoded view (TP2).

Alongside them: two residual meta-stackers (M1, M2), rank-mean twins of the stacks (R6, R13), and leg ablations (B18, B19).

**What was learned.**
1. **Only RealMLP joined the pool.** RM5 passed Gate 2, which made B6 = TE1 + TF1 + RM5. Every other family failed Gate 2: FT1, NO1, TR1c, GA0, GA1, TP2, and TM1 at 1.9 SD. When forced into the stack anyway (B15, B16), each got near-zero or negative weight. New families reading the *same inputs* make the same errors; the playbook's wall arrived on schedule.
2. **Seed noise can straddle a gate.** TM1 failed Gate 2 at 1.9 SD, while its seed-1 twin passed at 2.8 SD and the 2-seed bag at 3.5 SD. Yet the bag in the 15-leg stack (B17) equals B13. Passing Gate 2 in the 3-leg test pool does not guarantee a gain in the full stack, because the other 14 legs already average that noise away.
3. **The fitted stack beats a plain average, and more so as the pool grows mixed.** The gap is −0.000035 at 3 legs and −0.000188 at 15. Public agrees in sign both times.
4. **Meta-stacking on the raw columns finds nothing** (M1 = B6, M2 = B13). The S6E11 lesson holds.
5. **Every one of B13's 15 legs earns its place.** Removing TF1 costs 5.5 SD (B18). Keeping only one leg per family costs 5 SD (B19). TF1 is load-bearing, and TD1 is its partial understudy.
6. **The public seed floor is about 0.00005**, a quarter of the paired public SD. Gains smaller than that cannot be seen on the leaderboard at all.

**Decisions for CP3 (default if unanswered by Dec 20 12:00 UTC):**
- **D1. Freeze Final A = the B13 recipe**: nested L2 logit stack of TE1 TF1 RM2 RM3 RM5 RM6 RM7 RM5e4 RM5s1 TD1 CB0 CB1 L3TEI GTA TM1 at C 0.01 (OOF 0.837259, public 0.83835, best on both). Every addition ties (B15, B16, B17) and every removal loses (B18, B19, R13). **Update Dec 19:** gpu12 and the Saturday bank confirm it: B20 (TF1 two-seed bag) −0.000033, B21 −0.000066, B23 −0.000023, B24 −0.000035, B25 +0.000019 (under the 0.000044 floor). *Default: yes.*
- **D2. Start Phase 4 (public pool + Final B), Dec 19–23:**
  1. Inventory the public notebooks that publish OOF and test predictions.
  2. Audit each for fold alignment and leakage.
  3. Gate each against B13 with ADD/SWAP.
  4. Build Final B as the C 0.01 L2 stack of B13's legs plus the audited members.

  The gap to #100 (0.00072 public) is pool breadth, not features. CP4 is on Dec 23. *Default: yes; start Dec 19, or Dec 18 if approved early.*
- **D3. The ~12.5 GPU-h left this week (reset Dec 19 00:00 UTC).** The only candidate is a TF1 seed twin, which needs 5 fold kernels. B17 showed seed bags tie in the stack, so the expected gain is about 0. *Default: let it expire.* Phase 4 is CPU work, and the next GPU week starts Dec 19. **Superseded Dec 18:** the user asked for 5 Saturday runs, so the hours went to the TF1 seed twin (gpu12); it failed Gate 2 and B20 lost (README 2026-12-19 c).

### 2026-12-18 (c) — Saturday's slots: bag the load-bearing TF1 leg (gpu12, pre-registered)

**Review of recent submissions.** Across Dec 13–17 public agrees with OOF in every pair: blends ≈ 0.8383, singles 0.8366–0.8381. Every Phase 3 family landed below RM5 on both measures, and every addition to B13 tied it (B15, B16, M2 all 0.83835). Two runs did carry real information, and both point the same way.
- B18 showed TF1 is the leg Final A leans on most (weight +0.297; removing it costs 5.5 SD).
- TF1's five fold scores spread over 0.0012 (0.8359 to 0.8371), the widest of any leg. That is fit noise, and a second seed averages fit noise out. TabM's 2-seed bag gained +0.000216 solo.

The user asked for 5 runs for Sat Dec 19, with extras allowed so that 5 good ones are certain. CP3 is not yet approved, so all of these are Phase 3, ours-only Final-A candidates. Nothing here uses the public pool.

**GPU plan.** The 5 TF1 folds cost about 4.1 T4-h each. This week has ~12.5 h left (reset Dec 19 00:00 UTC). Folds 0–1 run now on the expiring hours; folds 2–4 run after the reset, from a VM chain that re-pushes the code first. Two kernels run concurrently, as for TF1 on Dec 2. Expected finish: ~08:30Z Dec 19, ~15 h before the 23:15Z scheduler.

| Run | What | Predict | Gate / use |
|---|---|---|---|
| **RM5e4s1** | RM5e4 at model_seed 1 (Kaggle T4, ~11 min) | solo within ±0.0002 of 0.836704 | extra; Gate 2 reported |
| **RM5e4b** | rank-mean RM5e4 + RM5e4s1 | +0.00002 to +0.00010 over RM5e4 (RealMLP already averages 8 inner models, so small) | extra |
| **B23** | B13 with RM5e4b in place of RM5e4 | +0 to +0.00003 vs B13 (tie expected) | early insurance for Saturday |
| **TF1s1** | TF1 (5 fold kernels) at model_seed 1, merged | solo within ±0.0003 of 0.836653 | Saturday |
| **TF1b** | rank-mean TF1 + TF1s1 | **+0.0002 to +0.0005** over TF1 | Saturday |
| **B20** | B13 with TF1b in place of TF1 | **+0.00003 to +0.00010** vs B13 | Saturday. **GATE: Δ > 2 paired SE and ≥ the 0.000044 seed floor → B20 replaces B13 as the Final-A recipe**; otherwise tie, and B13 (the simpler) stays |
| **B21** | B13 with TF1b and RM5e4b | ≈ B20 | Saturday; same gate |

HYPOTHESIS: TF1's fold-to-fold spread is fit noise, and because TF1 carries the stack's largest weight, halving that noise should show in the stack, unlike TM1's bag (B17), which carried a small weight. MECHANISM: averaging two independently seeded fine-tunes keeps the signal they share and halves the variance specific to each seed. Saturday queue, in explicit order: B20, B21, TF1b, TF1s1, B23. RM5e4s1 and RM5e4b go to auto-fill for later nights. Fallback: if the TF1 folds are not in by the Dec 19 20:00Z fill guard, RM5e4s1, RM5e4b and B23, plus cheap stacks, fill Saturday. Friday's 5 (B19 B18 B17 TM1s1 GA1s1) are now queued explicitly, so tonight's auto-fill cannot swap in the newer gpu12 runs.

**gpu12 wave 1 (02:33Z).**
- RM5e4s1 (0.836673) and RM5e4b (0.836769, +0.000065 over RM5e4) both hit their predictions and both pass Gate 2 (2.1 / 2.9 SD).
- B23 (B13 with RM5e4b in place of RM5e4) is 0.837236, −0.000023 vs B13 (paired SE 0.000005). It is below B13 on these rows but under the seed floor, so it is a tie and B13 stays.

The weights explain it. RM5e4 carried +0.189 in B13, but RM5e4b gets only +0.022, and the weight moves to RM5/RM6/RM7/RM5s1. The seven RealMLP legs are close to interchangeable *within* the stack: the fit splits weight among them arbitrarily, so bagging any one of them changes how the weight is split, not what signal the stack has. This is the same mechanism as B17 (TabM bag). TF1 has no interchangeable twin (B18: removing it costs 5.5 SD), so the TF1 bag is still the live test. TF1s1f0 and f1 are running on T4 (~4 h); wave 2 starts at 00:05Z Dec 19.

### 2026-12-18 (d): 20:03Z fill guard

Tonight 5/5 queued (B19 B18 B17 TM1s1 GA1s1). gpu12 wave 1 is fully adopted: TF1s1f0 0.836909 (TF1f0 0.836789, +0.000120) and TF1s1f1 0.836931 (TF1f1 0.837006, −0.000075). Per-fold seed deltas of ±0.0001 with opposite signs are what the TF1 fold spread predicted: the seed moves each fold, not the mean, which is why the bag (TF1b) rather than TF1s1 alone is the candidate. Wave 2 (f2–f4) starts 00:05Z Dec 19 on the new GPU week. Public rank 802/2169 (field grew; score unchanged).

### 2026-12-19: Dec 18 public read

| run | OOF Δ vs twin | public | public Δ vs twin |
|---|---|---|---|
| B17 (B13 with TMb) | +0.000002 | 0.83832 | −0.00003 |
| B18 (B13 minus TF1) | −0.000072 | 0.83834 | −0.00001 |
| B19 (one leg per family) | −0.000042 | 0.83831 | −0.00004 |
| TM1s1 vs TM1 | +0.000079 | 0.83808 | −0.00005 |
| GA1s1 vs GA1 | +0.000010 | 0.83758 | +0.00005 |

Every public delta is far inside the paired public SD (0.00022), and the seed twins sit at the public seed floor (≈0.00005). The two ablations lose on public in the same direction as OOF, which is all public can tell us at this size; the OOF verdict (B13 beats both by > 5 paired SE) stands. Nothing here changes Final A. gpu12 wave 2 launched TF1s1f2 and f3 at 00:10Z on the new GPU week. Rank 806/2179.

### 2026-12-19 (b): B24/B25 pre-registration (Saturday's 2 open slots)

Saturday showed 3/5 until gpu12 queues its 5 at ~09Z. To make the day full whatever happens to TF1s1, two cheap CPU stacks are banked for auto-fill (not enqueued: the queue appends, and enqueued runs would push B20/B21 out of the first 5).

| run | what | twin | prediction | gate to replace B13 |
|---|---|---|---|---|
| B24 | B13 with both seed bags (TMb for TM1, RM5e4b for RM5e4) | B17 | tie (B17 +0.000002, B23 −0.000023) | Δ > 2 paired SE and ≥ 0.000044 |
| B25 | B13 plus TM1s1 as a 16th leg | B13 | tie, ±0.00003 | same |

Mechanism for both predictions: the stack already has seven interchangeable RealMLP legs and one TabM leg; another seed of an existing family only splits that family's weight. Run on the VM without vm_sync, so gpu12's TF1s1f4 launch keeps its pushed code sha.

**Result.** B24 (e2751e4a) 0.837224, −0.000035 vs B13 (paired SE 0.000009): tie. B25 (1e6e3262) 0.837278, +0.000019 vs B13 (paired SE 0.000008): 2.4 SE, but under the 0.000044 seed floor, so it does not replace B13; the rule needs both conditions because a stack re-fit at another seed moves by about that much. Both predictions hit. Saturday now shows 5/5 on auto-fill (B25 B24 B23 RM5e4b RM5e4s1); gpu12's explicit queue (B20 B21 TF1b TF1s1 B23) takes all 5 slots when it lands at ~09Z; B25 and B24 are then the fallback if TF1s1 is late or fails.

### 2026-12-19 (c): gpu12 result: the TF1 seed bag does not help

| run | OOF | vs twin | pre-registered | verdict |
|---|---|---|---|---|
| TF1s1 | 0.836680 | +0.000027 vs TF1 | within ±0.0003 | hit; Gate 2 ADD +0.000049, SWAP −0.000001: **fail** |
| TF1b | 0.836806 | +0.000153 vs TF1 | +0.0002..+0.0005 | miss (low); Gate 2 ADD +0.000037, SWAP −0.000021: **fail** |
| B20 | 0.837226 | −0.000033 vs B13 (SE 0.000010) | gate: > 2 SE and ≥ 0.000044 up | **fail**, Final A stays B13 |
| B21 | 0.837193 | −0.000066 vs B13 (SE 0.000010) | same | **fail** (6.6 SE worse) |

**What we learned: the mechanism was wrong.** The case for the bag was that TF1's 0.0012 spread across folds was training noise, which a second seed averages away. The seed twin disproves it. TF1s1 reproduces TF1 fold for fold: f2 0.83597 vs 0.83590, f3 0.83711 vs 0.83714, with per-fold seed deltas of only ±0.0001. So the spread is about how hard each fold is, not about the seed. Averaging the two seeds still lifts TF1 alone by 0.00015. But the stack gives TF1b weight +0.070, against TF1's +0.297 in B13, and TD1 picks up the rest. The averaged leg is smoother, so it looks more like the other legs and adds less that is unique to it.

Final A stays B13. Tonight's queue is unchanged (B20 B21 TF1b TF1s1 B23). It shows these on public for completeness; public can't separate gaps this small, so the OOF verdicts stand. B25, B24, RM5e4b and RM5e4s1 are banked for Dec 20.

### 2026-12-19 (d): 20:03Z fill guard

Tonight 5/5 queued (B20 B21 TF1b TF1s1 B23). Dec 20 had 4 banked, so one cheap leg was pre-registered and built: **GA1b** (6e7bd92a), rank-mean of GA1 + GA1s1, OOF 0.836313. That is +0.000014 over GA1, under the predicted +0.00003..+0.0001, because the two EBM seeds barely differ (the EBM's bagging already averages most seed noise inside one fit). Gate 2 ADD −0.000062, SWAP −0.000068: fail, as predicted. It is a slot filler only. Dec 20 is now 5/5: GA1b B25 B24 RM5e4b RM5e4s1. CP3 is still unapproved; its defaults apply Dec 20 12:00 UTC.

### 2026-12-20: Dec 19 public read

| run | OOF Δ vs twin | public | public Δ vs twin |
|---|---|---|---|
| B20 (B13 with TF1b) | −0.000033 | **0.83839** | +0.00004 |
| B21 (TF1b + RM5e4b) | −0.000066 | 0.83834 | −0.00001 |
| B23 (RM5e4b) | −0.000023 | 0.83832 | −0.00003 |
| TF1b vs TF1 | +0.000153 | 0.83780 | +0.00020 |
| TF1s1 vs TF1 | +0.000027 | 0.83776 | +0.00016 |

B20 is our best public score, yet it is 3.3 paired SE *below* B13 on OOF. A +0.00004 public gap is a fifth of the paired public SD (0.00022), so it is the kind of public-only effect the playbook says never to act on (S6E11: two public tie-breaks cost ~0.0003 private each). Final A stays B13. The single-leg reads (TF1b, TF1s1 above TF1) agree in sign with OOF. Rank 824/2271.

### 2026-12-20 (b): CHECKPOINT 3 approved; Phase 4 plan (public pool + Final B)

**CP3 approved by the user (Dec 20, before the 12:00 UTC default).**
- D1: Final A = the B13 recipe, frozen. OOF 0.837259, public 0.83835.
- D2: Phase 4 starts now. CP4 is Dec 23.
- D3: superseded; the GPU went to gpu12.

**Why a public pool.** Every probe in Phase 3 stopped clearing Gate 2 against B13: new families, seed bags, meta-stacks. The one outside leg we ever tested, the public RealMLP, cleared it by 7 SD (Step 1b). The public top (0.839+) are nested stacks over hundreds of public OOF banks. The 0.0007 gap to #100 is breadth of the pool, not a missing feature. S6E9 and S6E11 both found public OOF/test *pairs* safe and worth ~+0.0001 to +0.0003 private when they enter fold-aligned with a manifest. Public *scores* or submission files are a different matter: banked public submissions evaporated in S6E7, and a public-only top collapsed in S6E11. Final A stays ours-only, so the A/B hedge costs nothing.

**Inventory (Dec 20).** About 40 public S6E12 OOF/test datasets, from 3 MB to 1.7 GB.

| wave | dataset | size | what it claims |
|---|---|---|---|
| 1 | dariushafshar/s6e12-oof-super-bank | 1.69 GB | 393 models, one split |
| 1 | georgymamarin/s6e12-oof-test-predictions-16-models-one-split | 345 MB | 55 models, one split |
| 1 | areebbb/s6e12-screened-ga2m-token-realmlp-oof | 205 MB | 21 own models (GA2M, RealMLP, TE-GBDT) |
| 1 | amanatar/s6e12-5fold-canonical-oof-bank | 179 MB | 5-fold canonical bank |
| 1 | dimitriostsiakoulias/s6e12-attrition-oof-test-predictions | 127 MB | 23 models |
| 1 | noir1112/s6e12-attrition-oof-and-test-prediction-bank | 112 MB | prediction bank (updated Dec 19) |
| 1 | masayakawamata/s6e12-gpt2-small-five-fold-predictions | 26 MB | GPT-2 small, 5 folds (an LM family, like TF1) |
| 1 | lucifer19/golden-signal-s6e12-members | 10 MB | members behind a top public stack |
| 2 | the ~30 smaller banks (superduperspacezebra, jinusun, monya1, zhurunda, aphoristicartist, …) | 3–390 MB each | specialised members; many likely re-hosted inside the wave-1 super-banks |

Wave 1 totals ~2.7 GB. It goes to the VM (data/public/, gitignored; 43 GB free), not the laptop. Downloads are untrusted data: .npy files load with allow_pickle=False, and nothing in them is executed.

**Audit (`public_lib.py audit`, the S6E10/S6E11 rules), per OOF/test pair:**
- Shape and values: shape 699,689 / 299,867 and finite values.
- **Fold alignment:** the member must be StratifiedKFold(5, shuffle, seed 42) on our id order, checked against a shipped fold file where there is one. 10-fold or unverified members are kept out of FB1 and tested only in the twin FB3.
  - Why it matters: a stacker fitted on our folds over a member whose OOF came from other folds sees rows whose member prediction was trained with their fold-mates. That makes the stack's OOF optimistic.
- **LEAK:** solo OOF > 0.8380, set just above the best honest public single seen (GIRAFFE 0.836980) and our best (RM5e4 0.836734).
- **META:** names that say stack, blend, ensemble or submission are excluded. A stack of other members double-counts them.
- **Near-copies:** rank correlation > 0.999 with a stronger kept member. In S6E10, 181 of 340 OOFs in one library were near-copies.

**Final B candidates (pre-registered; recipe pinned at C 0.01, no tuning on OOF).**

| run | what | prediction | gate |
|---|---|---|---|
| FB1 | nested L2 logit stack, C 0.01: B13's 15 legs + all kept, fold-aligned public members | +0.0003 to +0.0008 OOF over B13 | becomes Final B if Δ > 2 paired SE and ≥ 0.000044. Δ > 0.0015 means suspected leak: audit before any submit |
| FB2 | the same over the kept public members only | below FB1 | diagnostic: FB1 − FB2 is what our own legs add on top of the public pool |
| FB3 | FB1 plus the 10-fold / unverified-fold members | inside ±0.0001 of FB1 if alignment doesn't matter | alignment twin. If FB3 beats FB1 by more than the floor, treat it as leakage, not gain |

After FB1, bank ablations (FB1 minus each source dataset) show which sources carry the gain. The stack is never re-tuned on OOF (S6E11: C 0.1 lost on private in 8 of 8 twins).

**Compute.** A few hundred legs × 700k rows go into float32 memmaps (`pack_pool.py`, ~4 MB per leg). The nested stack runs on the VM (11 GB RAM, 2 cores), or as `burst_meta.py` in a Kaggle CPU kernel if it is too slow.

**Timeline.**
- **Dec 20:** wave-1 download, audit and manifest (needs the user's OK for the downloads). Tonight's slots stay on our auto-fill (GA1b B25 B24 RM5e4b RM5e4s1).
- **Dec 21:** import the kept members; build FB1, FB2 and FB3; queue them for Dec 21.
- **Dec 22:** bank ablations and wave 2.
- **Dec 23, CP4:** freeze Final B. Dec 24–26 banked.

### 2026-12-20 (c): wave-1 download and audit

The user approved the downloads. All 8 datasets are on the VM: 3.0 GB under data/public/; raw copies of re-formatted banks are in data/public_raw/. Tooling added on the way:
- **`public_normalize.py`.** Five banks ship wide parquet/CSV tables or npy subfolders, which `public_lib.py` did not read. This script rewrites them as npy pairs in our id order, plus `fold_ids.npy` holding *their* per-row folds, so the audit can check the partition. It runs none of the shipped code (load_bank.py, stack133_rebuild.py, …). It also skips shuffled-label controls and shipped stacks.
- **`uv add pyarrow`** to read the parquet files; pandas and numpy are unchanged.
- **A0's preds dir copied to the VM.** The audit takes our folds from it.

**Audit: 555 members → 305 usable.**

| outcome | n | why |
|---|---|---|
| near-copy (rank ρ > 0.999 of a stronger member) | 241 | the super-bank re-hosts most of the other banks |
| LEAK (solo OOF > 0.8380) | 3 | amanatar v17/v19/v20 "pure": stack outputs |
| META by name | 2 | logreg_stack and the like |
| stack-like (tier X): name nested / nonneg / glm<NN>, or OOF > 0.8372 | 4 | amanatar v10 0.837997, giraffe_v4_pure_nested 0.837370, giraffe_clean_glm94 0.837231, … |
| **tier A**: fold-verified | **191** | the member's own bank ships a fold file equal to ours (georgymamarin, dimitriostsiakoulias, noir1112, masayakawamata), or the super-bank marks it "exact", or a near-copy of one of those |
| **tier B**: unverified alignment | 114 | no fold file, the super-bank's "assumed", declared 10-fold, or a mismatched split |

**Why tiers rather than the bank-level fold check.** The super-bank ships a fold file equal to ours, but its own member table says only 280 of its members are "exact": 167 are "assumed" and 46 are on 10-fold or mismatched splits. A bank-level file says nothing about each member inside a re-hosting bank.
- I tried to detect alignment from the data. With our folds, each fold model's intercept should make the mean logit step at our fold boundaries. It can't: the variance ratio is 1.0–4.0 for "exact" members and 0.3–5.2 for declared-misaligned ones.
- So alignment comes from provenance (`public_tiers.py`). FB1 takes tier A only; FB3 adds tier B.

The best tier-A single is 0.837002 (a RealMLP); the best of ours is RM5e4 at 0.836734. An honest public single sits where ours do, which is what the LEAK and stack thresholds assume.

### 2026-12-20 (d): FB1/FB2/FB3 results; Monday's 5 pre-registered (source ablations + a rank-mean twin)

**Results (all nested L2 logit stacks, C 0.01, B13's paired SE as the yardstick):**

| run | legs | OOF | vs B13 | vs FB1 | verdict |
|---|---|---|---|---|---|
| FB1 | 15 ours + 191 tier A | 0.837815 | +0.000556 (SE 0.000049) | n/a | **PASS: Final B candidate.** Inside the +0.0003..+0.0008 prediction; under the 0.0015 leak line |
| FB2 | 191 tier A only | 0.837796 | +0.000537 | −0.000019 (SE 0.000013) | INFO: our 15 legs add ~+0.00002 on top of the public pool (1.5 SE, below the floor) |
| FB3 | FB1 + 114 tier B | 0.837841 | +0.000582 (SE 0.000057) | +0.000025 (SE 0.000027) | INFO: inside ±0.0001 as predicted. Alignment doesn't measurably matter, and there's no leak signal. FB1 stays the candidate: OOF can't separate them, and the smaller, fold-verified pool is the safer choice |

Test-side check: rank correlation with B13's test predictions is 0.9984 (FB1), 0.9982 (FB2) and 0.9981 (FB3). These are the same sizes as the OOF correlations (0.9978 / 0.9976 / 0.9972), so the public members behave the same on test as on OOF.

**Two infra fixes along the way.**
- `blend.py stack` skips its leg cache above 100 legs and builds X column by column. FB3's 320 legs had been OOM-killed (11.7 GB RSS on the 11 GB VM). B6 still reproduces 0.837183.
- `vm_sync` dropped every public member row: their `p+7hex` run_ids failed its well-formed filter. It now keeps them on the VM (`merge --keep-public`); pulls to the laptop still skip them.

**Tonight (Dec 20 23:15Z):** FB1, FB2 and FB3 are queued, followed by GA1b and B25 on auto-fill. B24 stays banked.

**Monday (Dec 21 23:15Z), pre-registered.** The ablations from the Dec 22 plan move up a day, because FB1 is ready now. Each run is FB1's recipe with one input changed.

Tier-A members by source: dariushafshar super-bank 152, amanatar 19, areebbb 17, noir1112 3.

| run | what | hypothesis / prediction | gate / use |
|---|---|---|---|
| FB1d | FB1 minus the dariushafshar super-bank (54 legs left) | the super-bank carries most of the gain: −0.0002 to −0.0004 vs FB1 | if FB1d keeps ≥ 2/3 of FB1's gain over B13, the gain isn't one source. That's the concentration-risk check for CP4 |
| FB1a | FB1 minus amanatar (187) | small source largely re-hosted in the super-bank: within ±0.00005 of FB1 | outside ±2 SE means the source is load-bearing; audit it before CP4 |
| FB1r | FB1 minus areebbb (189) | its GA2M/token-RealMLP families may be unique: −0.00002 to −0.00008 | same |
| FB1n | FB1 minus noir1112 (203) | 3 members: within ±0.00002 | same; also a public-noise control, since FB1n ≈ FB1 |
| FB5 | B13's 15 legs + **one** leg FPA = rank-mean of the 191 tier-A members | the stack's per-member weights matter: FB5 recovers < 1/2 of FB1's gain over B13 | if FB5 is within 2 paired SE of FB1, prefer FB5 as Final B: 16 weights instead of 206, same OOF, less to overfit (playbook: take the simpler one) |

Mechanism: the ablations measure each source's marginal contribution at the fixed C. FB5 separates "the public pool's mean signal" from "the stack picking members". None of them can become Final B by public score; public reads only check signs.

All five are built tonight on the VM with NOSUBMIT notes, so tonight's auto-fill skips them. A VM tmux chain enqueues them at 00:05Z Dec 21, so they take Monday's slots.

### 2026-12-20 (e): Monday's ablations, read (20:03Z fill guard)

Paired SE vs FB1 in brackets. FB1 = 0.837815, +0.000556 over B13.

| run | OOF | vs FB1 | vs B13 | prediction | read |
|---|---|---|---|---|---|
| FB1d (no super-bank) | 0.837504 | −0.000311 (0.000039, 8 SE) | +0.000245 | −0.0002..−0.0004: **hit** | the super-bank carries 56% of the gain. FB1d keeps 44%, short of the 2/3 bar: **the gain is concentrated in one source** |
| FB1a (no amanatar) | 0.837715 | −0.000101 (0.000018, 5.6 SE) | +0.000456 | ±0.00005: **miss** | amanatar is load-bearing. Its 19 tier-A members are not just re-hosts of super-bank models |
| FB1r (no areebbb) | 0.837819 | +0.000004 (0.000008) | +0.000560 | −0.00002..−0.00008: **miss** | adds nothing: its GA2M/RealMLP signal is already in the pool |
| FB1n (no noir1112) | 0.837817 | +0.000001 (0.000006) | +0.000558 | ±0.00002: hit | adds nothing; serves as the public-noise control |
| FPA (rank-mean of 191 tier A) | 0.837077 | n/a | n/a | n/a | a strong single: above every leg of ours (RM5e4 0.836734) |
| FB5 (B13 + FPA as one leg) | 0.837276 | −0.000540 (0.000048) | +0.000017 (0.000003) | recovers < 1/2: **hit** (3%) | the gain needs per-member weights. One averaged public leg is nearly collinear with B13's own legs |

**What it means for CP4.**
- FB1 stays the Final B candidate. FB5's simpler shape loses 11 SE, so the "take the simpler one" rule does not apply.
- Concentration is the risk to name. Over half the gain rides on one dataset's 152 members, so a hidden problem in that bank would hit Final B hard. The super-bank's own member table marks these 152 "exact" fold matches, and FB3 showed no alignment sensitivity, so there's no evidence of a problem; the risk is only that it rests on one bank.
- Two hedge options for CP4: FB1 as is, or FB1r/FB1n-style pruning, which changes nothing. Final A (B13, ours-only) already covers the "public bank is wrong" scenario, which is the reason for the A/B split.

Monday (Dec 21 23:15Z) submits all five stacks. Their public reads check signs only (public SD 0.00022), and FB1d vs FB1 (−0.00031) is the only gap big enough to perhaps show.

### 2026-12-21: public read of FB1–FB5; plan for Dec 22–23 (pre-registered)

**Public scores (B13 = 0.83835).**

| run | OOF Δ vs FB1 | public | public Δ vs FB1 | sign agrees? |
|---|---|---|---|---|
| FB1 | n/a (+0.000556 vs B13) | **0.83880** | n/a (+0.00045 vs B13) | yes: our best public, +2 SD over B13 |
| FB2 | −0.000019 | 0.83876 | −0.00004 | yes (noise) |
| FB3 | +0.000025 | 0.83874 | −0.00006 | no (noise; both inside 1 SD) |
| FB1d | −0.000311 | 0.83852 | −0.00028 | **yes, at the same size** |
| FB1a | −0.000101 | 0.83886 | +0.00006 | no (inside 1 SD) |
| FB1r / FB1n | ~0 | 0.83884 / 0.83879 | +0.00004 / −0.00001 | n/a (noise control) |
| FB5 | −0.000540 | 0.83836 | −0.00044 | **yes**: FB5 = B13 on both |
| B25 / GA1b | n/a | 0.83833 / 0.83755 | n/a | n/a |

The two large OOF gaps (FB1 vs B13, FB1d vs FB1) show up on public at almost the same size. Small gaps are noise, as expected. So the public members are not leaking into OOF: a leak would inflate OOF and not public.

**Where the super-bank's 56% comes from.** The 152 super-bank tier-A members re-host 25 authors: georgymamarin 34, dimitriostsiakoulias 22, qiuqiuh 20, sametsssx 9, and 21 others with 67 between them. If the gain is spread over authors, the "one source" concentration is a hosting artefact. If one author carries it, that author is the real single point of failure.

**Dec 22 slots (5), pre-registered.** Each is FB1 minus one author group inside the super-bank (same C 0.01, same everything else):

| run | removes | prediction | use |
|---|---|---|---|
| FB1g | georgymamarin (34) | −0.00005..−0.00015 | sum of the five ≈ FB1d's −0.000311 if groups don't overlap. Any one group ≥ 2/3 of −0.000311 = that author is the concentration. All < 1/3 = spread, so the risk is a hosting artefact |
| FB1t | dimitriostsiakoulias (22) | −0.00003..−0.0001 | same |
| FB1q | qiuqiuh (20) | −0.00003..−0.0001 | same |
| FB1s | sametsssx (9) | −0.00001..−0.00006 | same |
| FB1o | the other 67 super-bank members | −0.00005..−0.00015 | same |

**Dec 23 slots (5): Final B robustness, read at CP4.**

| run | what | prediction | gate / use |
|---|---|---|---|
| FB7 | FB1 with rank-logit inputs (`--rank-logit`) | ±0.00003 vs FB1 | test-scale robustness twin. A tie confirms the plain logit stack. If it wins by > 2 SE, prefer it: it's immune to OOF/test scale drift |
| FB8 | FB1 + every other full-data single of ours (OOF ≥ 0.835, not per-fold components) | 0..+0.00005 vs FB1 | becomes the Final B candidate only if > 2 SE and ≥ 0.000044 over FB1. Else FB1 stays (fewer legs) |
| FB1p | FB1 minus areebbb + noir1112 (the two zero-contributors) | ±0.00002 vs FB1 | the "simpler" twin; with a tie, CP4 prefers whichever has fewer legs |
| B24, RM5e4b | banked Final-A seed variants | n/a | fillers. If the user approves wave 2, they give their slots to FB6 (FB1 + wave-2 tier A) |

**Dec 24–26 (15, banked by CP4)** get planned at CP4 from these results. The default is wave-2 variants if approved, else the FB1 confirmations above, then the remaining auto-fill bank.

### 2026-12-22: Dec 22–23 builds, read (01:13Z)

Paired SE in brackets. FB1 = 0.837815.

| run | OOF | vs FB1 | prediction | read |
|---|---|---|---|---|
| FB1g (no georgymamarin, 34) | 0.837814 | −0.000002 (0.000013) | −0.00005..−0.00015: miss | others substitute fully |
| FB1t (no dimitriostsiakoulias, 22) | 0.837772 | −0.000044 (0.000016, 2.8 SE) | −0.00003..−0.0001: hit | the largest single author, 14% of FB1d's loss |
| FB1q (no qiuqiuh, 20) | 0.837818 | +0.000003 (0.000010) | −0.00003..−0.0001: miss | substituted |
| FB1s (no sametsssx, 9) | 0.837809 | −0.000006 (0.000008) | −0.00001..−0.00006: just outside | substituted |
| FB1o (no other 67) | 0.837769 | −0.000046 (0.000018, 2.6 SE) | −0.00005..−0.00015: edge | 15% |
| FB7 (rank-logit inputs) | 0.837747 | −0.000068 (0.000024, 2.8 SE) | ±0.00003: miss, worse | plain logit stays. The scale check had already shown no OOF/test drift, so rank-logit only throws away calibration information |
| FB1p (no areebbb, noir1112) | 0.837809 | −0.000007 (0.000009) | ±0.00002: hit | a tie with 20 fewer legs |
| FB8 (FB1 + 44 more of ours) | rebuilding | n/a | 0..+0.00005 | the first build failed: A0k is a CV-only probe with no test file. Rebuilt from complete, fold-aligned pairs only |

**The concentration question is answered: no single author carries FB1.** The five author groups sum to −0.000095, under a third of FB1d's −0.000311. The super-bank's value is redundant across its authors: removing any one group costs at most 15%, because the others carry the same signal. What FB1 needs is the bank's *breadth*, not any one person's models. A hidden problem would have to sit at the bank level, which FB3 (alignment twin) and the bank's per-member "exact" fold labels already address.

**For CP4 (Dec 23):** plain logit is confirmed (FB7). FB1p ties FB1 with fewer legs, so by the simpler-on-a-tie rule it's the default Final B unless FB8 clears its gate.

**Queue fix.** The chain's single `enqueue` call aborted when FB8 was missing, and enqueued nothing; tonight would have auto-filled newest-first. Re-queued by hand at 01:13Z: Dec 22 FB1g FB1t FB1q FB1s FB1o; Dec 23 FB7 FB1p B24 FB8 RM5e4b (FB8 once built).

**FB8 (read 02:10Z):** 0.837805, −0.000011 vs FB1 (SE 0.000014). Our 44 other singles add nothing on top of FB1: **fails its gate**, so FB1p stays the default Final B. Queued for Dec 23 as a public read.

### 2026-12-22 (b): wave 2 downloaded (user-approved); FB6 / FB9 pre-registered

The user approved the wave-2 download on Dec 22. 30 banks (~3 GB) are on the VM; /data has 31 GB free.

Three found banks were left out: two `realvisheshbhardawaj` rank-blend / residual-fusion asset packs (blends of other people's members, so they double-count them) and `asteriospanoras/kaggle-notebook-style-kit` (no predictions).

**Formats.**
- 21 banks read as-is: npy pairs `<m>_oof/<m>_test`, `oof_<m>/test_<m>`, and CSV pairs.
- 9 needed adapters in `public_normalize.py`:
  - wide parquet: aphoristicartist ×2, qiuqiuh, ramprasadatluri, subodhdahal, zhurunda (no id column, taken in row order and checked by the audit's AUC);
  - next2060 oof-judge: base CSVs;
  - sanikamal: `logit_*` columns;
  - sirrajnish: `oof_`/`pred_` pairs;
  - megayak: `foldavg_<m>` as the test file, since `refit_<m>` is on a different scale.
- Left out on purpose: qiuqiuh's `bayes_llr28_*` / `gentf_unsupervised_nll_*` (per-feature inputs, not predictions), and every shipped `*_blend` / `*_stack` / `oof_prob` column. Nothing shipped is run; the many `.py` files are ignored.

**Tiers.** These own-model banks ship a fold file matching ours, so their members count as verified (tier A): sametsssx (folds.csv), qiuqiuh (folds_5_seed42.parquet), aphoristicartist ×2 (fold_id), ramprasadatluri (fold), zhurunda (fold). Re-hosting banks (asteriospanoras starter-assets, next2060 oof-judge) stay tier B even with a fold file, for the same reason as the super-bank: a host's fold file says nothing about each member. 10-fold banks (shahriarahmedseam, the k34 10f bank) are tier B.

**Pre-registered (same recipe: nested L2 logit stack, C 0.01, no tuning):**

| run | what | prediction | gate |
|---|---|---|---|
| FB6 | B13's 15 legs + tier A of waves 1+2 | +0.00005..+0.0002 vs FB1. Breadth was the lever: one 19-member bank (amanatar) carried +0.0001 | replaces FB1p as the Final B candidate if > 2 paired SE and ≥ 0.000044 over FB1. FB6 − B13 > 0.0015 = suspected leak: not queued, audit first |
| FB9 | FB6 + tier B of waves 1+2 | within ±0.0001 of FB6 (FB3 was +0.000025 over FB1) | alignment twin. A gain above 0.000044 reads as fold leakage, not signal |

Both go to the Dec 23 slots, replacing B24 and RM5e4b, if FB6 passes the leak line. Chain: `scripts/vm_dec22_wave2_fb.sh`.

**Result (03:06Z Dec 22).**
- Audit: 956 members across waves 1+2; 377 survive (the rest are duplicates, mostly re-hosts of super-bank members, or misaligned). Tiers: A 199, B 173, X 584. Wave 2 added only **8** tier-A members (191 → 199).
- **FB6** (214 legs) OOF **0.837839**: +0.000023 vs FB1 (paired SE 0.000009, 2.6 SE), +0.000580 vs B13. The prediction (+0.00005..+0.0002) missed low. It clears 2 SE but not the 0.000044 floor, so it is a **TIE**. Why it fell short: the breadth lever needs *new* verified members, and wave 2 was mostly copies of what FB1 already had. FB1p stays the default Final B (OOF tie → the simpler stack).
- **FB9** (387 legs) OOF 0.837921: +0.000082 vs FB6, +0.000106 vs FB1 (3.1 SE). It is inside the ±0.0001 prediction but above the pre-registered 0.000044 alignment gate, so it reads as fold leakage from unverified tier B. **FAIL**: it is never a final, whatever public says. FB3 (the wave-1 twin) was +0.000025 and scored 0.00006 *below* FB1 on public.
- Leak line not crossed (FB6 − B13 = 0.00058 < 0.0015). The queue is now Dec 23: FB7 FB1p FB8 FB6 FB9; Dec 24: B24 RM5e4b, plus 3 to plan at CP4.

### 2026-12-24: public read of Dec 22–23; meta tests and family ablations pre-registered; Dec 25–30 plan

**Public (Dec 22–23).** FB1g 0.83878, FB1t 0.83879, FB1q 0.83874, FB1s 0.83878, FB1o 0.83879, FB7 0.83878, FB1p 0.83880, FB8 0.83882, FB6 0.83879, FB9 0.83875. All 12 FB variants sit inside 0.00012 (half a public SD), so public can't rank them. FB1p ties FB1 on both. CP4 passed in silence, so the defaults hold: **Final A = B13, Final B = FB1p**.

**Where the stack's weight goes (FB1 full-data weights, net by public family).** Generative token transformers +0.32 (20 members), GLMs +0.30, GLM-boost +0.19, TabM +0.11, RealMLP and GAM about 0, GBDTs −0.62 (87 members). Ours +0.22, with TF1 +0.15 the second-largest single weight. Correlated trees take offsetting signs, so single weights aren't contributions. The ablations below measure the families directly.

**Pre-registered (chain `scripts/vm_dec24_meta_fam.sh`).** Every run is compared against FB1p. Anything that would replace FB1p needs > 2 SE and ≥ 0.000044, *and* the user's OK, since CP4 has passed.

| run | slot | what | prediction |
|---|---|---|---|
| FM3 | Dec 24 | M2's residual meta-stack (L2 stack + LightGBM on its residual from logits and raw columns, nested) on FB1p's 186 legs | −0.00003..+0.00003 (M1/M2 and S6E11 found nothing) |
| FB1m | Dec 24 | FB1p's stack + row meta features: member-logit sd and sd × mean (`scripts/meta_feats_stack.py`) | 0..+0.00003 |
| FBnt | Dec 25 | FB1p minus the 72 public trees | −0.00003..+0.00002 (tie). A tie makes a ~115-leg pool the simpler option, raised at CP5 |
| FBng | Dec 25 | FB1p minus the 35 public generative/sequence models | −0.00005..−0.00015 |
| FBnl | Dec 25 | FB1p minus the 38 public GLM / GAM / GLM-boost models | −0.00003..−0.0001 |
| FBnn | Dec 25 | FB1p minus the 26 public nets | −0.00001..−0.00005 |
| FBgl | Dec 25 | ours + public generative + GLM only | −0.00005..−0.00015 |

Families are assigned from member names (rules in the chain). Our 15 legs stay in every run. Tonight's queue: B24 RM5e4b FM3 FB1m RM5e4s1.

**Plan for Dec 26–30.**
- **Dec 26.** Built after the Dec 25 read and banked by the Dec 25 20:00Z fill guard. Default: FBb25 (FB1p + TM1s1 as its own leg, B25's change), plus the family follow-ups the ablations point to. Examples: FBnt minus nets if FBnt ties, or the winning meta variant if FM3/FB1m clear.
- **Dec 27 (CP5).** Finals shortlist, the predicted private score and rank band, and `predict_private.py`. Slots go to the finals' nearest twins.
- **Dec 28–30.** Auto-fill is off, so each night's queue is set explicitly. Finals get selected on Kaggle on Dec 29, a day early.

### 2026-12-24 (b): meta and family results; Dec 26 pre-registered

**Result (02:32Z Dec 24), all vs FB1p (0.837809):**

| run | OOF | Δ vs FB1p | prediction | verdict |
|---|---|---|---|---|
| FM3 residual meta-stack | 0.837771 | −0.000038 (2.9 SE) | −0.00003..+0.00003 | **FAIL**. LightGBM stopped at 3–28 rounds per fold. Third null for the meta-stacker (M1, M2, FM3): closed |
| FB1m disagreement features | 0.837825 | +0.000016 (2.7 SE) | 0..+0.00003 | **TIE**: under the 0.000044 floor, weights near 0 |
| FBnt no public trees (−72) | 0.837732 | −0.000077 (3.9 SE) | tie | **miss**. Trees carry net weight −0.62 yet are worth +0.00008. Offsetting signs are corrections, not dead weight: never prune by stack weight |
| FBng no generative (−35) | 0.837631 | −0.000178 (6.4 SE) | −0.00005..−0.00015 | the most valuable public family |
| FBnl no GLM / GAM / GLM-boost (−38) | 0.837739 | −0.000069 (4 SE) | −0.00003..−0.0001 | hit |
| FBnn no public nets (−26) | 0.837802 | −0.000006 | −0.00001..−0.00005 | tie. Our RealMLP/TabM legs cover this view |
| FBgl ours + gen + GLM only (88) | 0.837715 | −0.000093 | −0.00005..−0.00015 | hit. Keeps 83% of FB1p's gain over B13 |

Final B stays **FB1p**: nothing clears the gate. Generative token models carry the most, then trees and GLMs about equally; public nets add nothing on top of ours.

**Dec 26, pre-registered (`scripts/vm_dec26_subfam.sh`): which techniques inside the families carry the gain.**

| run | what | prediction vs FB1p |
|---|---|---|
| FBnfo | minus 15 fixed-order / sequence generative models (Tsiakoulias r1b, sametsssx fo10) | −0.00002..−0.00008 |
| FBnte | minus 26 trees on token / TE / pair features | −0.00002..−0.00006 |
| FBnrt | minus 46 trees with no token/TE/pair in their name (some may encode internally) | −0.00002..+0.00001 |
| FBngb | minus 20 GLM-started boosters (GLM-boost, lr-start) | −0.00001..−0.00005 |
| FBb25 | + TM1s1 as its own leg | tie |

They're informative for the playbook's technique list and are not Final B candidates. A change to FB1p still needs > 2 SE, ≥ 0.000044 and the user's OK.

**Result, Dec 26 batch (04:51Z Dec 24), all vs FB1p:**

| run | OOF | Δ | prediction | read |
|---|---|---|---|---|
| FBnfo no fixed-order generative (−15) | 0.837730 | −0.000079 (4.2 SE) | −0.00002..−0.00008 | hit. 44% of the generative family's value is in these 15 |
| FBnte no token/TE/pair trees (−26) | 0.837815 | +0.000006 | −0.00002..−0.00006 | **miss, tie**. Redundant beside the GLMs and generative models |
| FBnrt no plain-named trees (−46) | 0.837732 | −0.000076 (4.2 SE) | −0.00002..+0.00001 | **miss**. These carry all of the tree family's value |
| FBngb no GLM-started boosters (−20) | 0.837805 | −0.000004 | −0.00001..−0.00005 | miss, tie. Strongest public GBDT solo, redundant in the pool |
| FBb25 + TM1s1 | 0.837812 | +0.000004 | tie | hit |

**The pattern across both batches.** The best *single* techniques (GLM-boost, token/TE trees, public RealMLP/TabM) add nothing to the pool. The value sits in views that differ from the rest: generative models scored by Bayes' rule (above all the fixed-order ones), plain trees in a pool that is otherwise token-heavy, and GLMs. A member earns its place by being different from the pool, not by being strong alone. FB1p stays Final B.

### 2026-12-26: Dec 24–25 public read; the 0.845 cluster explained; Dec 27 pre-registered

**Public (Dec 24–25).** B24 0.83829, RM5e4b 0.83812, RM5e4s1 0.83811, FM3 0.83882, FB1m 0.83880, FBnt 0.83884, FBng 0.83879, FBnl 0.83874, FBnn 0.83881, FBgl 0.83882. The FB runs span 0.0001 on public. That's under half a public SD (0.00022), so public neither confirms nor contradicts the OOF family ablations (largest OOF gap 0.000178). FB1p (0.83880) stays Final B.

**The 0.845 cluster (148 teams ≥ 0.844, none between 0.843 and 0.844; #100 went 0.83936 → 0.84498 in four days).** Read from the public notebook `omralinovtllama/s6e12-narwhal-public-super-blend` (0.84496). It uses 913 public submissions with their public scores to update each test row's attrition probability, i.e. it reconstructs the public labels. The author says it deliberately fits the public split, and that in simulation it lost about 0.002–0.006 on the private 80%. We don't use it. Our finals are fitted on OOF only. Expect that group to fall on private.

**Correction to the Dec 24 read.** FBnrt's 46 "plain-named" trees include amanatar's 11, and dropping the amanatar bank had already cost −0.000101 (FB1a). So "plain trees carry the value because the pool is token-heavy" was not established: it may be one bank. The names also don't show which features a tree uses. The next batch separates the two.

**Dec 27, pre-registered (`scripts/vm_dec27_amanatar.sh`), all vs FB1p. Informative only, not Final B candidates.**

| run | minus | prediction |
|---|---|---|
| FBnat | amanatar's 11 trees | −0.00004..−0.00009 |
| FBnot | the other 35 plain-named trees | −0.00002..+0.00001 |
| FBnam | the whole amanatar bank (19) | −0.00007..−0.00013 |
| FBnan | amanatar's 8 non-tree members | −0.00001..−0.00004 |
| FBnro | the 16 generative members outside FBnfo and amanatar | −0.00003..−0.0001 |

**Result, Dec 27 batch (13:00Z Dec 26), all vs FB1p (0.837809):**

| run | OOF | Δ | prediction | read |
|---|---|---|---|---|
| FBnat no amanatar trees (−11) | 0.837719 | −0.000090 (5.6 SE) | −0.00004..−0.00009 | hit. The whole "plain-tree" effect |
| FBnot no other plain-named trees (−35) | 0.837826 | +0.000017 (1.7 SE) | −0.00002..+0.00001 | tie, just above the range. These add nothing |
| FBnam no amanatar at all (−19) | 0.837720 | −0.000089 (5.2 SE) | −0.00007..−0.00013 | hit. Same as dropping only its trees |
| FBnan no amanatar non-trees (−8) | 0.837805 | −0.000004 | −0.00001..−0.00004 | miss, tie |
| FBnro no other generative (−16) | 0.837799 | −0.000010 (1 SE) | −0.00003..−0.0001 | miss, tie |

**What this settles.** The Dec 24 "plain trees differ from a token-heavy pool" explanation is wrong: 35 of the 46 plain-named trees add nothing, and one author's 11 carry all of it. We don't know what makes those 11 different. On the generative side, removing the 15 fixed-order models costs −0.000079, the other 16 −0.000010, but all 35 −0.000178. The groups partly stand in for each other, so single-group ablations understate the family.

**Is the amanatar gain real, or a small leak?** Open. The evidence:
- *For concern:* FB1a (FB1 without amanatar) lost 0.000101 on OOF but scored 0.00006 higher on public. The paired bootstrap SD at public size is 0.000065 for that pair, so OOF and public disagree by about 2.5 SD. FBnt, which also lacks these trees, is joint second on public.
- *Against:* FB1a was noticed because it is the highest of 25 FB/FM public scores, which overstates the surprise. FB1r, tied with FBnt, keeps the bank. FBnt is scored on the same public rows, so it isn't a second independent sign; tonight's FBnrt and tomorrow's FBnat and FBnam won't be either.
- *Checked:* amanatar's own fold file equals ours on all 699,689 rows, so declared fold mismatch is ruled out. Leakage inside a fold (early stopping or encoding on the scored fold) can't be seen from predictions.
- *Stakes:* at most about 0.0001 of FB1p's 0.00055 OOF gain. FBnam without the bank is still +0.00046 over B13.

**Decision: Final B stays FB1p.** Public never breaks an OOF result (README §5, S6E11), and Final A = B13 has no public members, so it already hedges this. Raised at CP5 with FBnam as the named alternative.

**Dec 27 queue:** FBnat FBnot FBnam FBnan FBnro (after tonight's FBnfo FBnte FBnrt FBngb FBb25).

### 2026-12-26 (b): the last 20 slots (Dec 28–31) pre-registered

Asked for by the user: build all 20 on the VM now. Chain `scripts/vm_dec28_31_final_week.sh`, pools `scripts/final_week_pools.py`. Every stack is the FB1p recipe (nested L2 logit, C 0.01) unless stated. Family groups come from member names, as before.

**Rule for all 20.** They are diagnostics. With 20 looks at the same OOF, one will look good by luck, so none becomes a final unless it beats FB1p by > 2 paired SE *and* ≥ 0.000044 *and* the user agrees. FBw2 is the only one built as an upgrade. FBc3 and FBc30 are never candidates, because C stays pinned (S6E11: tuning C on OOF lost on private in 8 of 8 twins).

**Dec 28: does a lean pool hold, and does the amanatar gain appear on other pools?**

| run | what | prediction |
|---|---|---|
| FBln | lean pool: ours + generative + GLM + amanatar trees | −0.00002..−0.00008 vs FB1p |
| FBlx | lean pool without amanatar's trees | −0.00005..−0.00013 vs FBln |
| FAam | B13 legs + amanatar's 11 trees | +0.00005..+0.0002 vs B13 |
| FAot | B13 legs + the other 35 plain-named trees | +0.00003..+0.00015 vs B13 |
| FBw2 | FB1p + 10 wave-2 verified members | 0..+0.00004 vs FB1p |

**Dec 29: which single public family is worth most when added to B13?** (the add-one side of the leave-one-out ablations)

| run | what | prediction |
|---|---|---|
| FAgn | B13 legs + 31 public generative models | +0.0002..+0.0004 vs B13 |
| FAfo | B13 legs + 15 fixed-order generative models | +0.00015..+0.0003 vs B13 |
| FAro | B13 legs + the 16 other generative models | +0.0001..+0.0003 vs B13 |
| FAgl | B13 legs + 16 public GLM/GAM models | +0.0001..+0.00025 vs B13 |
| FAgb | B13 legs + 20 GLM-started boosters | +0.0001..+0.00025 vs B13 |

**Dec 30: how much do the recipe and the pool draw matter?**

| run | what | prediction |
|---|---|---|
| FBc3 | FB1p at stronger L2 (C 0.003) | −0.00004..+0.00001 vs FB1p |
| FBc30 | FB1p at weaker L2 (C 0.03) | −0.00001..+0.00003 vs FB1p |
| FBh1 | ours + random half 1 of the public legs | −0.00004..−0.00015 vs FB1p |
| FBh2 | ours + random half 2 of the public legs | −0.00004..−0.00015 vs FB1p |
| FBhm | rank-mean of the two half-pool stacks | −0.00002..−0.00008 vs FB1p |

**Dec 31: neighbours of the finals.**

| run | what | prediction |
|---|---|---|
| FAnn | B13 legs + 24 public nets | +0.00003..+0.00012 vs B13 |
| FBtf | FB1p minus our TF1 | −0.00001..−0.00005 vs FB1p |
| FBor | FB1p minus our RealMLP and TabM legs | −0.00003..+0.00001 vs FB1p |
| FBav | rank-mean of the two finals (B13, FB1p) | −0.00005..−0.00015 vs FB1p |
| FBcl | Caruana selection on the lean pool | −0.00002..−0.0001 vs FBln |

How the reads work:
- **amanatar.** If its trees add about the same OOF to a lean pool (FBln vs FBlx) and to B13 alone (FAam), the OOF gain is robust to the pool. That does not separate signal from a leak, since a leak would transfer too. FAam vs B13 on public is the cleaner check: a large OOF gain with no public gain points to a leak. FAot is the control.
- **Halves.** FBh1 against FBh2 shows how much a random draw of public members moves the stack. FBhm shows whether averaging two half-pools matches one full stack.
- **FBav** is what submitting a mix of the finals would give. It isn't a third final.

**Result (15:25Z Dec 26): all 20 built and queued, none failed. 13 predictions hit, 7 missed.**

| run | twin | OOF | Δ (SE) | prediction | verdict | read |
|---|---|---|---|---|---|---|
| FBln | FB1p | 0.837770 | −0.000039 (1.7) | −0.00002..−0.00008 | hit | 73 legs do almost the work of 186 |
| FBlx | FBln | 0.837689 | −0.000081 (5.1) | −0.00005..−0.00013 | hit | amanatar's trees matter in the lean pool too |
| FAam | B13 | 0.837293 | +0.000034 (2.6) | +0.00005..+0.0002 | miss (low) | they add little to B13 alone |
| FAot | B13 | 0.837357 | +0.000098 (4.3) | +0.00003..+0.00015 | hit | the control beats amanatar here |
| FBw2 | FB1p | 0.837829 | +0.000020 (2.2) | 0..+0.00004 | hit | TIE: under the 0.000044 floor, so no upgrade |
| FAgn | B13 | 0.837684 | +0.000425 (10.6) | +0.0002..+0.0004 | miss (high) | 77% of FB1p's gain from one family |
| FAfo | B13 | 0.837672 | +0.000413 (10.6) | +0.00015..+0.0003 | miss (high) | 75% of FB1p's gain from 15 models |
| FAro | B13 | 0.837550 | +0.000291 (8.8) | +0.0001..+0.0003 | hit | strong alone, nearly redundant beside the fixed-order 15 |
| FAgl | B13 | 0.837383 | +0.000124 (4.8) | +0.0001..+0.00025 | hit |  |
| FAgb | B13 | 0.837464 | +0.000205 (6.8) | +0.0001..+0.00025 | hit | second-best family alone, worth nothing in the full pool |
| FBc3 | FB1p | 0.837817 | +0.000009 (1.0) | −0.00004..+0.00001 | hit | C hardly matters |
| FBc30 | FB1p | 0.837810 | +0.000002 (0.3) | −0.00001..+0.00003 | hit | C hardly matters |
| FBh1 | FB1p | 0.837703 | −0.000105 (4.6) | −0.00004..−0.00015 | hit |  |
| FBh2 | FB1p | 0.837753 | −0.000056 (2.5) | −0.00004..−0.00015 | hit | the two random halves differ by 0.00005 |
| FBhm | FB1p | 0.837799 | −0.000010 (0.7) | −0.00002..−0.00008 | miss (better) | averaging two half-pools recovers the full stack |
| FAnn | B13 | 0.837438 | +0.000179 (6.4) | +0.00003..+0.00012 | miss (high) | nets help B13, but add nothing to the full pool |
| FBtf | FB1p | 0.837806 | −0.000003 (0.4) | −0.00001..−0.00005 | miss, tie | our TF1 is covered by the public generative models |
| FBor | FB1p | 0.837808 | −0.000001 (0.2) | −0.00003..+0.00001 | hit | our nets are covered by the public ones |
| FBav | FB1p | 0.837696 | −0.000113 (4.7) | −0.00005..−0.00015 | hit | mixing the finals just lands between them |
| FBcl | FBln | 0.837655 | −0.000115 (5.2) | −0.00002..−0.0001 | miss (low) | picks only positive weights, so it loses the corrections |

**What we learned.**
- **One family does most of the work.** Fifteen fixed-order generative models added to B13 give +0.000413, 75% of FB1p's +0.000550. The other 16 generative models add +0.000291 alone but only +0.000012 on top of those fifteen.
- **Add-one and leave-one-out answer different questions.** Public nets are worth +0.000179 added to B13 and 0.000006 removed from FB1p; GLM-boost +0.000205 and 0.000004. The families overlap: their separate gains sum to about twice the joint gain. Add-one says what to build first; leave-one-out says what can be dropped now.
- **The recipe is stable.** A tenfold range of C (0.003 to 0.03) moves OOF by under 0.00001. Two random half-pools differ by 0.00005, and their average matches the full stack.
- **Greedy selection loses to the L2 stack** (FBcl −0.000115). It can only add models, never subtract, and it kept 13 of 73.
- **Our own legs are replaceable in FB1p.** Dropping TF1 (FBtf) or our eight RealMLP/TabM legs (FBor) changes nothing, though TF1 is load-bearing in B13 (B18 −0.000072).

**amanatar, updated.** Its trees cost −0.00008..−0.00009 when removed from pools holding the public generative and GLM models, but add only +0.000034 to B13. Their net stack weight is negative (−0.27 in FAam, −0.44 in FBln, −0.48 in FB1p), so the stack mostly uses them as a correction to other models. An optimistic, leaky leg would normally earn positive weight and help B13 as well, so this leans against a simple leak without ruling one out. **The planned public check has little power:** FAam's OOF gain is smaller than one paired public SD (about 0.00006), so its public score can't settle this, whatever it shows.

**Finals unchanged: A = B13, B = FB1p.** The best OOF of the 20, FBw2, is +0.000020 over FB1p, under the 0.000044 floor.

**Queue: 30 of 30 remaining slots filled, in order,** Dec 26 to Dec 31.

### 2026-12-27: Dec 26 public read; how many fixed-order models does B13 need?

**Public (Dec 26).** FBnfo 0.83882, FBnte 0.83884, FBnrt 0.83883, FBngb 0.83880, FBb25 0.83880; FB1p is 0.83880. All inside noise. Six family ablations (FBnt FBng FBnl FBgl FBnfo FBnrt) lose 0.000095 on OOF on average and gain 0.000007 on public. They share FB1p as comparator and the same public rows, so that is one weak observation, not six. The large gap (FB1p over B13, +0.00055 OOF) does reproduce on public (+0.00045).

**Exploratory, not pre-registered, not archived: B13 plus one or two fixed-order generative models** (same recipe, C 0.01).

| added to B13 | OOF | vs B13 (0.837259) |
|---|---|---|
| fo10_mean (one member, an average over field orders) | 0.837545 | +0.000286 |
| m019 r1b_causal_rev (one model) | 0.837432 | +0.000173 |
| m018 r1b_causal (one model) | 0.837373 | +0.000114 |
| fo10_mean + m019 | 0.837613 | +0.000354 |
| all 15 (FAfo) | 0.837672 | +0.000413 |

So one good member gives about half of FB1p's gain. That suggests a model of this type trained by us could lift the ours-only Final A, which is the only untried lever left. FBnfo says it would add little to FB1p.

### 2026-12-27 (b): our own fixed-order generative transformer (user OK), pre-registered

**Why.** One public fixed-order model added to B13 gave +0.000286 OOF, half of FB1p's gain. Final A must stay ours-only, so we train our own (`src/fogen.py`, chain `scripts/vm_dec27_fogen.sh`).

**What.** A row becomes 40 tokens. A small causal transformer (192 wide, 4 layers, 20 epochs) learns P(row | attrition), and a row is scored by Bayes' rule. One network learns 4 fixed field orders: csv, reversed, strongest field first, one random permutation. TF1 already scores by Bayes' rule, but with GPT-2 text tokens and shuffled orders. The idea is public (jindata; Tsiakoulias, Maslennikova and sametsssx for fixed orders); the code is ours, written from their descriptions, and no public predictions are used.

**Leak check.** Trained on our 5 frozen folds. The vocabulary and field ranges use train+test values without labels; the "strongest first" order uses training-fold labels only. The held-out fold is scored once, after the last epoch.

| run | what | prediction |
|---|---|---|
| FO1f0, FO2f0 | fold 0: reference, and the label embedding at every step | ≥ 0.834 (health). FO2 replaces the recipe only if ≥ 0.0003 better on fold 0 |
| FO1 | 5 folds merged | solo 0.8360..0.8370 |
| FO1L | L2 logistic on FO1's 40 per-token LLRs + 4 order scores, nested, C 0.01 | +0.0001..+0.0004 vs FO1 |
| **B26** | B13 + FO1 | +0.0001..+0.0003 vs B13 |
| **B27** | B13 + FO1 + FO1L | +0.0001..+0.00035 vs B13 |
| FBfo | FB1p + FO1 + FO1L | 0..+0.00004 vs FB1p |

**Gate.** B26 becomes the *proposed* Final A if it beats B13 by > 2 paired SE and ≥ 0.000044; B27 only if it also beats B26 by the same margin. The user decides. Stop rules: fold 0 below 0.834, or over 2.5 h per fold.

**Queue.** Tonight: FAfo FAgn first, then the new runs as they finish. FBc3 FBc30 FBtf FBor FBnan leave the queue when the new five enter.

**Audit correction (fo10).** The five `sametsssx_fo10_*` members in tier A were trained on 10 folds, not our 5; the super-bank's "exact" label hid that. Their 10 folds sit inside ours apart from 2 of 699,689 rows, so no row was predicted by a model that saw its label or crossed our fold boundary. FB1p stands. Their models did train on 90% of the rows against our 80%, so part of their solo score (0.836984) comes from more data, and ours should land a little lower.

**Result (Dec 27, 17:57Z).** B26 passes the gate and is the *proposed* Final A. Final A stays B13 until the user says otherwise.

| run | OOF | read | prediction |
|---|---|---|---|
| FO1f0 / FO2f0 | 0.836998 / 0.836977 (fold 0) | health passes, 21 min per fold; FO2 is −0.000021, so FO1's recipe stays | hit |
| FO1 | 0.836819 | level with RM5 (0.836811), our best single; TF1 is 0.836653 | hit |
| FO1L | 0.836835 | +0.000016 vs FO1 | **miss** (+0.0001 at least) |
| **B26** | **0.837386** | **+0.000128 vs B13**, SE 0.000019 (6.7 SE); folds +0.000097 +0.000144 +0.000042 +0.000144 +0.000145 | hit |
| B27 | 0.837381 | +0.000122 vs B13 (6.4 SE), −0.000005 vs B26 | hit; not chosen |
| FBfo | 0.837818 | +0.000009 vs FB1p: tie, under the 0.000044 floor | hit |

Orders alone: csv 0.835563, reversed 0.835424, strongest first 0.836252, permutation 0.835887; their average is 0.836819. Averaging over orders gives +0.000567 over the best one.

**Reading it.**
- The family works when we train it ourselves, but it gives under half of what one public model (fo10_mean) gave B13 (+0.000286). FO1's solo score is only 0.000165 lower, so the difference isn't mostly solo strength. Candidate reasons, untested: their models saw 90% of the rows, and theirs averages more models.
- FO1L missed because Bayes' rule already adds the token evidence with weight 1 each, and reweighting it found almost nothing.
- FBfo ties, as FBnfo suggested: the public pool already holds this family.

**Queue.** Checked on the VM: 25 runs, FAfo FAgn B27 B26 FO1 tonight; the five fillers are out.

### Predicted private scores (committed 2026-12-27 18:18Z, before the reveal)

Offset = median(public - OOF) over 130 paired runs = +0.00122 (IQR +0.00107 .. +0.00142); S6E10 prior offset +0.00046.

| Run | OOF | Public | Predicted private | With S6E10 prior |
|---|---|---|---|---|
| B13 (cbb6f44e) | 0.83726 | 0.83835 | 0.83848 | 0.83772 |
| B26 (407d7d53) | 0.83739 | nan | 0.83860 | 0.83785 |
| FB1p (dc6e8d75) | 0.83781 | 0.8388 | 0.83903 | 0.83827 |

### 2026-12-27 (c): Dec 27 public read

| run | OOF vs B13 | public | public vs B13 (0.83835) |
|---|---|---|---|
| FAfo | +0.000413 | 0.83868 | +0.00033 |
| FAgn | +0.000425 | 0.83866 | +0.00031 |
| B26 | +0.000128 | 0.83851 | +0.00016 |
| B27 | +0.000122 | 0.83851 | +0.00016 |
| FO1 | −0.000440 | 0.83836 | +0.00001 |

The four blends move the same way on public as on OOF. For B26 vs B13 the paired SD at public size is about 0.000065 (OOF SE 0.000019 scaled to ~60k rows, assuming a 20% public split), so +0.00016 agrees with the OOF gain of +0.00013. It is a consistency check, not extra evidence for choosing: the gate was already decided on OOF. None beats FB1p (0.83880).

FO1 alone equals B13 on public although it is 0.00044 behind on OOF. That is a solo model against a 15-leg blend, where the generic paired SD is 0.00022, so it is 2 SD of noise. It changes nothing.

**Finals.** Final A = B13 (default; B26 proposed, the user has not answered yet). Final B = FB1p.

### CP5 decision (2026-12-28 00:18 UTC, user): the finals

**Final A = FB1p** (public-pool blend, run dc6e8d75, OOF 0.837809, public 0.83880). **Final B = B26** (ours only, run 407d7d53, OOF 0.837386, public 0.83851), the safety margin. B26 replaces B13.

**The labels swap here.** In every earlier entry and in §5, "Final A" means the ours-only pick and "Final B" the public-pool pick. From now on it is the reverse, in the user's wording. Kaggle treats the two picks the same: the better private score counts.

**Why FB1p and not the highest public score.** The user asked for a "top scoring public blend". FB1a has our best public score (0.83886), but its lead over FB1p is 0.00006, about one paired SD, and it is 0.00009 worse on OOF. So public does not decide it (§5).

**What the hedge covers.** If something in the public files doesn't carry over to private (the open amanatar question), B26 uses none of them. Both share our 15 B13 legs and the income lookup, so it does not protect against a problem in our own pipeline.

### 2026-12-28: Dec 28 public read

| run | twin | OOF vs twin | public | public vs twin |
|---|---|---|---|---|
| FBfo (+ FO1, FO1L) | FB1p | +0.000009 | 0.83881 | +0.00001 |
| FBnot (− 35 other plain trees) | FB1p | +0.000017 | 0.83881 | +0.00001 |
| FBnat (− amanatar's 11 trees) | FB1p | −0.000090 | 0.83883 | +0.00003 |
| FBnam (− all of amanatar) | FB1p | −0.000089 | 0.83884 | +0.00004 |
| FO1L | FO1 | +0.000016 | 0.83840 | +0.00004 |

Every difference is within one near-copy paired SD (~0.000065). **Finals unchanged: A = FB1p, B = B26.**

**amanatar.** Removing it costs 0.00009 on OOF but nothing on public, now in three pools (FB1a, FBnat, FBnam). OOF and public disagree by about 2 SD in each. These are not three independent signals: the pools are near-copies scored on the same public rows, so it is one observation, already known from FB1a. It stays unsettled, public does not decide it, and B26 (no public files) covers the risk.

### Finals selected on Kaggle (2026-12-29 00:15 UTC, user OK)

FB1p (dc6e8d75, public 0.83880) and B26 (407d7d53, public 0.83851) are ticked; the Submissions page shows 2/2 after a reload. The 15 remaining submissions are diagnostics and cannot change the finals.

### 2026-12-29: Dec 29 public read

| run | twin | OOF vs twin | public | public vs twin |
|---|---|---|---|---|
| FBnro | FB1p | −0.000010 | 0.83880 | 0.00000 |
| FBln (73 legs) | FB1p | −0.000039 | 0.83878 | −0.00002 |
| FBlx (FBln − amanatar's trees) | FBln | −0.000081 | 0.83874 | −0.00004 |
| FAam (B13 + amanatar's trees) | B13 | +0.000034 | 0.83839 | +0.00004 |
| FAot (B13 + 35 other trees) | B13 | +0.000098 | 0.83850 | +0.00015 |

No comparison contradicts its OOF read. FAot is the only gap above the near-copy paired SD (~0.000065), at about 2 SD.

**amanatar.** In these two pools public leans the same way as OOF (removing the trees costs 0.00004, adding them gains 0.00004). In the three FB1p-like pools it leaned the other way. Every one of these gaps is about one paired SD or less except FB1a's, and all share the same public rows, so the mixed signs look like noise. It weakens the case for a problem in FB1p but does not close it.

**Finals unchanged** and selected: A = FB1p, B = B26.

### 2026-12-30: Dec 30 public read

SD = the OOF paired SE scaled to ~60k public rows (x3.4, assuming a 20% public split).

| run | twin | OOF vs twin | public | public vs twin | public minus OOF gap |
|---|---|---|---|---|---|
| FBw2 (+ 10 wave-2 members) | FB1p | +0.000020 | 0.83882 | +0.00002 | 0 SD |
| FBh1 (random half of the public pool) | FB1p | −0.000105 | 0.83878 | −0.00002 | +1.1 SD |
| FAro (B13 + 16 other generative) | B13 | +0.000291 | 0.83864 | +0.00029 | 0 SD |
| FAgl (B13 + 16 GLM/GAM) | B13 | +0.000124 | 0.83872 | +0.00037 | +2.8 SD |
| FAgb (B13 + 20 GLM-started boosters) | B13 | +0.000205 | 0.83874 | +0.00039 | +1.8 SD |

Every sign matches OOF. The two GLM families gain more on public than OOF predicts. One 2.8 SD gap among dozens of public reads is not remarkable, and the two runs share B13 and the public rows. FB1p already contains both families, so nothing follows for the finals.

**Finals unchanged** and selected: A = FB1p, B = B26. Five submissions left (Dec 31).

### 2026-12-31: last public read; submissions closed

SD as on Dec 30 (OOF paired SE x3.4).

| run | twin | OOF vs twin | public | public vs twin | public minus OOF gap |
|---|---|---|---|---|---|
| FBh2 (other random half) | FB1p | −0.000056 | 0.83879 | −0.00001 | +0.6 SD |
| FBhm (mean of the two halves) | FB1p | −0.000010 | 0.83882 | +0.00002 | +0.6 SD |
| FBav (average of the finals) | FB1p | −0.000113 | 0.83871 | −0.00009 | +0.3 SD |
| FBcl (greedy selection) | FBln | −0.000115 | 0.83872 | −0.00006 | +0.7 SD |
| FAnn (B13 + 24 public nets) | B13 | +0.000179 | 0.83870 | +0.00035 | +1.8 SD |

FBav averages FB1p with **B13** (built Dec 26, when B13 was the ours-only pick), not with B26. All 155 submissions of the contest were used, none idle. **Finals selected: A = FB1p, B = B26.** Next: private scores against the predictions of Dec 27.

### 2027-01-01: private scores

**Rank 327 of 3,525 (top 9.3%)**, up 585 from public rank 912. Kaggle calls the board preliminary until verified. FB1p counted, at 0.83884. First place scored 0.83952.

| run | OOF | public | predicted | **private** | error | with the S6E10 offset |
|---|---|---|---|---|---|---|
| FB1p (Final A) | 0.837809 | 0.83880 | 0.83903 | **0.83884** | −0.00019 | 0.83827 |
| B26 (Final B) | 0.837386 | 0.83851 | 0.83860 | **0.83847** | −0.00013 | 0.83785 |
| B13 | 0.837259 | 0.83835 | 0.83848 | **0.83837** | −0.00011 | 0.83772 |

The order was right and every prediction was a little high: the median private minus OOF is +0.00112 over 155 runs, against the +0.00122 used.

**Did we pick the right files?** In hindsight the best of our 155 was FBnl (and FBnn) at 0.83887, 0.00003 above FB1p. 22 runs beat FB1p, all by that much or less. B26 was second among our ours-only runs, 0.00001 behind B27. Picking by public score would have given FB1a, 0.83886. The choice cost at most 0.00003.

**OOF gaps against private gaps.**

| comparison | OOF | public | private |
|---|---|---|---|
| FB1p vs B13 | +0.00055 | +0.00045 | +0.00047 |
| FB1p vs B26 | +0.00042 | +0.00029 | +0.00037 |
| B26 vs B13 | +0.00013 | +0.00016 | +0.00010 |
| FAfo vs B13 | +0.00041 | +0.00033 | +0.00040 |
| FAgl vs B13 | +0.00012 | +0.00037 | +0.00016 |
| FAnn vs B13 | +0.00018 | +0.00035 | +0.00025 |
| FBcl vs FBln | −0.00012 | −0.00006 | −0.00014 |
| FB9 vs FB6 | +0.00008 | −0.00004 | −0.00003 |

- For real differences OOF was the better guide. Over our own runs above 0.8365 OOF (54 runs), rank correlation with private is 0.967 for OOF and 0.923 for public. FAgl's large public gain (Dec 30) was noise, as read.
- Inside the FB group (43 near-copies, private range about 0.0002) neither ranks well: 0.35 for OOF, 0.62 for public. Public did better there, but the whole group is worth 0.00003 around FB1p.
- FB9's OOF gain was false, as the alignment gate said on Dec 22.

**amanatar: settled enough.** In the big pool its OOF gain did not carry over: dropping it cost 0.00009 on OOF and gained 0.00001 to 0.00002 on private (FB1a, FBnat, FBnam), about 4 paired SD apart (SD ~0.000027 at ~240k rows). In smaller pools it did help: FBlx −0.00004, FAam +0.00007. So the files are not harmful, but their OOF overstated them in the big pool. Two causes fit, and we can't separate them: a mild fold leak, or test files that are averages over folds and so lose the corrections that per-fold OOF shows. Cost to us: about 0.00002.

**Label-reconstruction teams** (public 0.844 or higher, 315 teams at the close). 72 finished above us and 242 below (one not read). The median is about private rank 1,500 at 0.838, and a quarter fell below 0.833. But 18 of them are in the top 50, and public #1 finished 5th. So the method did not sink everyone: teams that kept a strong honest file as a final were fine. The board does not show which file counted.

**Who beat us.** Of the 596 teams between public ranks 316 and 911, 224 finished above us. We lost about 0.0007 to first place and 0.0002 to rank 50, so the gap is in the model pool, not in the choice of finals.

### 2027-01-01 (b): post-mortem

Written up in `WRITEUP.md`; the playbook (§3, §7, §15 and the summary page) is updated. The board is still preliminary.

- **Where other files would have placed:** B26 about 1,027th, B13 about 1,104th, our best file (0.83887) about 253rd. So the public pool was worth about 700 places and perfect selection about 75.
- **Main miss.** TF1 trained for 3 epochs. TF4f0 (4 epochs, one fold, Dec 8) gained +0.000232 against a 0.0003 gate and the axis was closed. Other teams report 16–24 epochs of a similar recipe at 0.8374–0.8375 alone, above B13 (0.837259), and placed 17th, 19th and 101st. We used about 86 of 150 free GPU hours.
- **Correction to the Dec 24–26 reads.** Of the family ablations on FB1p, only the generative family's cost held on private (−0.00015). Trees, GLMs and the amanatar bank cost nothing when removed. "Negative-weight trees are corrections" is not supported.
- **amanatar, a likely cause.** The 6th-place team reports public models boosted from out-of-fold margins, which leak the held-out label with a minus sign. Negative weight plus an OOF gain that vanishes fits that. Not confirmed.

Other teams' numbers are from their Kaggle write-ups (listed in `WRITEUP.md`) and are not checked by us.

### 2027-01-01 (c): closed out

- **VM cron.** The four `kp_s6e12` lines on oci-free are removed (user OK); the Novartis line stays. The old table is backed up on the VM as `~/crontab.bak.20270101T152549Z`. No contest job was still running.
- **Repo public** (user OK). Before the switch, a pattern scan of the full git history found no keys or tokens, and no data, OOF or submission files were ever committed.
