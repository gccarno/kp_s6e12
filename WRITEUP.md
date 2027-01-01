# S6E12 write-up: Predicting Employee Attrition

Kaggle Playground Series, Season 6 Episode 12. The contest ran Dec 1–31, 2026, scored by ROC AUC, with about 3,525 teams.

*Kaggle still marked the private leaderboard "preliminary" when this was written (Jan 1, 2027).*

## Result

| | Score | Rank |
|---|---|---|
| **Private: FB1p, Final A, the file that counted** | **0.83884** | **327 / 3,525 (top 9.3%)** |
| Private: B26, Final B, our own models only | 0.83847 | would have been about 1,027 |
| Best of our 155 submissions (FBnl, FBnn) | 0.83887 | would have been about 253 |
| Public | 0.83886 | 912 |
| First place | 0.83952 | 1 |
| 10th / 50th / 100th place | 0.83913 / 0.83903 / 0.83895 | |
| Previous contests: S6E11 / S6E10 | | 552 / 3,769 and 458 / 3,735 |

**In short:**
1. **The process worked.** We chose the finals well, used all 155 submissions, and predicted private to within 0.0002.
2. **Our models weren't strong enough.** Public models were worth about 700 places. Teams above us had much stronger GPT-2 models.
3. **We nearly had that model.** Ours used almost the same recipe as the 19th-place team's, but trained for 3 epochs where theirs trained for 16. We tested one extra epoch, it helped, and we closed the line because the gain just missed our gate.

## The data
- Binary `attrition`, 17.8% positive. 699,689 train rows and 299,867 test rows, generated from a public 5,000-row dataset.
- The signal is nearly additive: small trees beat large ones, and a few column pairs carry the rest.
- `monthly_income` is a lookup key, not just a quantity. Target-encoding its exact values gained about 0.00035 OOF in LightGBM, XGBoost, CatBoost and the GLM, and 0.0003–0.0005 on private each time.
- No leak from the original rows.

## Score progression

| Date | Milestone | Run | OOF | Public | Private |
|---|---|---|---|---|---|
| Dec 1 | Baseline LightGBM | A0 | 0.835054 | 0.83657 | 0.83652 |
| Dec 4 | Income lookup | TE1 | 0.836210 | 0.83763 | 0.83751 |
| Dec 5 | GPT-2, label first | TF1 | 0.836653 | 0.83760 | 0.83773 |
| Dec 5 | TE1 + TF1 stack | B2 | 0.837006 | 0.83807 | 0.83808 |
| Dec 9 | + RealMLP | B6 | 0.837183 | 0.83829 | 0.83824 |
| Dec 15 | 15-leg stack | B13 | 0.837259 | 0.83835 | 0.83837 |
| Dec 20 | + 191 public models | FB1 | 0.837815 | 0.83880 | 0.83884 |
| Dec 23 | Same, 20 fewer legs | **FB1p** | 0.837809 | 0.83880 | **0.83884** |
| Dec 27 | B13 + our own generative model | **B26** | 0.837386 | 0.83851 | 0.83847 |

Dates are submission dates. Two flat stretches stand out. Our own stack gained 0.00013 private between Dec 9 and Dec 15 and then nothing until Dec 27. After FB1 on Dec 20, 55 more submissions raised our best private score by only 0.00003.

## What worked

1. **The public pool (+0.00047 private).** It was the largest gain after the basics, and OOF had predicted +0.00055. Each public model had to enter as its own leg: averaging them into one leg gave almost nothing (FB5 +0.00001).
2. **Generative models.** These learn P(row | label) and score a row by Bayes' rule. Adding 31 public ones to B13 gave +0.00043 private, **91% of the full pool's gain**. The 15 that use fixed column orders gave +0.00040.
3. **Our own version, built in a day (B26, +0.00010 private).** It cost about 2 GPU hours on Dec 27. It should have been built in week 1.
4. **Trusting OOF over public.** Three cases where they disagreed:

   | Comparison | OOF | Public | Private |
   |---|---|---|---|
   | FAgl vs B13 (GLMs added) | +0.00012 | +0.00037 | +0.00016 |
   | FB9 vs FB6 (unverified folds added) | +0.00008 | −0.00004 | −0.00003 |
   | TF1 vs RM5 | −0.00016 | −0.00056 | −0.00022 |

   FB9 is the one where OOF was wrong. Our rule that unverified folds count as leakage until shown otherwise caught it.
5. **L2 logit stack at C 0.01, never tuned.** Private confirmed it over a rank mean (+0.00023), greedy selection (+0.00014) and rank inputs (+0.00010).
6. **The operational fixes from S6E11 all held:** finals selected almost three days early and checked, the private prediction written down before the reveal, every slot used, and a default and date on every decision.

## What went wrong

### 1. We stopped the GPT-2 line too early
This is the main lesson of the contest.

| | Our TF1 | 19th place | 17th place | 101st place |
|---|---|---|---|---|
| Model | GPT-2 small | GPT-2 small | GPT-2 small | GPT-2 small |
| Label first, scored by Bayes' rule | yes | yes | yes | label at a random position |
| Trained on the 5,000 original rows first | yes | no | yes (60 epochs) | yes |
| **Training epochs on contest data** | **3** | **16** | not stated | **24** |
| **Column orders averaged** | **10 (test: 4)** | **8–16** | **6** | **30** |
| **OOF alone** | **0.83665** | **0.8374–0.8375** | **0.8375** | **0.8374** |
| Private rank | 327 | 19 | 17 | 101 |

One of their models, alone, beat our whole 15-leg stack (0.83726). The 19th-place team reached 0.83784 without any public predictions, as good as our 186-leg blend.

**How we missed it:**
- On Dec 8 we trained one fold for 4 epochs instead of 3 (TF4f0). It gained **+0.000232**. The gate was 0.0003, so we wrote "capacity axis closed".
- That gate suited a finished model deciding whether to ship. We used it to decide whether to keep exploring. A 33% longer run that gains that much says the curve is still rising. The right next step was 8 or 16 epochs on that one fold.
- Later "the LM is saturated" tests (a distilgpt2 version, a second seed, a seed bag) all varied an undertrained recipe, so they couldn't show this.
- **The GPU time existed.** We used roughly 86 of about 150 free hours, and only about 14 of the last 60. The 19th-place team reports about 70 T4 hours for five folds.

*Caveats:* the recipes differ in other ways too, and we haven't run ours for longer. The size of the gain for us is an inference from other teams' results.

### 2. We saw how the data was made and didn't use it
On Dec 2 our fingerprint test showed the rows were written by a GPT-2-style text generator. We used that as a reason to train GPT-2, and stopped there. Two top-10 teams asked *which* generator and *which settings*:
- Both identified distilgpt2, trained on the 5,000 original rows, sampling with the label first at temperature 0.7 from the 50 likeliest tokens.
- They trained copies of it and used the copies' label evidence as a prior, which the contest labels then corrected.
- 6th place reports the step gained 0.00026 nested CV and 0.00020 private over their best stack. 9th place reports about 0.00006 CV from a related method.

### 3. We froze the public pool too early
Our last public download was Dec 22. Useful new models appeared from Dec 28 to 30, and the 6th, 17th, 19th, 22nd and 26th-place teams all used some of them. Freezing the *recipe* was right; freezing the *inputs* ten days out wasn't.

### 4. We over-read small OOF differences inside the big pool
From Dec 24 we ran a long series of ablations on FB1p and explained differences of 0.00007–0.0001 OOF. Most didn't carry over:

| Removed from FB1p | OOF | Private |
|---|---|---|
| All 35 generative models | −0.00018 | **−0.00015** |
| 15 fixed-order generative models | −0.00008 | −0.00004 |
| All 72 public trees | −0.00008 | +0.00001 |
| amanatar's 11 trees | −0.00009 | +0.00002 |
| All GLMs | −0.00007 | +0.00003 |
| A random half of the public models | −0.00011 | −0.00001 |
| Down to 73 legs (FBln) | −0.00004 | +0.00002 |

Only the generative models mattered. Differences of 0.00003 or less on private are noise.

**A likely cause for amanatar's trees.** 6th place warns that some public models were boosted from out-of-fold predictions, which leaks the held-out label with a *minus* sign that a stack then exploits. Those trees had negative weight in our stack and an OOF gain that vanished on private, which fits. We can't confirm it from the files.

### 5. Smaller misses
- **Seven attempts at new model families failed Gate 2:** FT-Transformer, NODE, TabR, two GAMs, and TabPFN twice. They mostly read the same inputs as models we already had. TabPFN alone cost about 17 GPU hours.
- **GPU work stalled** for about 24 hours on Dec 15 (two failed launches), and finished jobs sat unread for 17 hours on Dec 8.
- **The predicted private score had no rank band**, which our own rule asked for.
- **FINDINGS.md was never filled in.** The explanations went into the README log instead.

## How good were the predictions?

| Run | Predicted | Actual | Error |
|---|---|---|---|
| FB1p | 0.83903 | 0.83884 | −0.00019 |
| B26 | 0.83860 | 0.83847 | −0.00013 |
| B13 | 0.83848 | 0.83837 | −0.00011 |

The order was right. Private minus OOF had a median of +0.00112 over 155 runs; we used +0.00122, taken from public.

Across our own stronger runs (OOF above 0.8365, 54 runs), rank correlation with private was 0.97 for OOF and 0.92 for public. Among the 43 near-identical big blends it was about 0.35 for OOF and 0.6 for public, but that whole group spans only 0.0002.

## Reconstructing the public labels
By the end, 315 teams were at 0.844 or higher on public using files fitted to the public labels. 242 of them finished below us and 72 above. Two top-50 teams published the scores of such files: 0.846 public became **0.832–0.833 private**. Those who placed well had chosen an honest file as a final. We never used these files.

## What to do next time
1. **Train the label-first GPT-2 properly in week 1:** dropout on, 16 or more epochs, 8–16 column orders, label early. Follow one fold until the curve turns over, *then* run five folds.
2. **Use two gates.** A strict one decides what ships. A loose one decides what to keep exploring: if a one-step increase gains more than twice the seed noise, take a bigger step.
3. **Identify the generator.** Train copies on the original rows, compare token statistics, and use their label evidence as a feature or prior.
4. **Spend the GPU quota on the strongest family,** not on new learners reading the same inputs.
5. **Build the public pool by mid-month, and refresh it once 1–2 days before the deadline** with the same frozen recipe and checks.
6. **Stop ablating once differences fall below 0.0001.** Use that time on item 1.

## Sources
Other teams' numbers are their own and we haven't checked them. All are on Kaggle under `competitions/playground-series-s6e12/writeups/`:
- 6th: `my-first-top-10-6th-place-s6e12`
- 9th: `a-gradient-kernel-for-a-synthetic-table`
- 17th: `17th-place-understanding-the-generator-gpt-2-as`
- 19th: `19th-place-gpt-2-with-dropout-and-trusting-cv`
- 22nd: `22nd-3524-place-solution-pure-5-fold-cv-zero`
- 26th: `26th-place-how-i-built-my-best-private-leaderboa`
- 47th: `47th-place-solution-preliminary-and-our-rank-awa`
- 101st: `where-you-put-the-label-matters-in-a-gpt-2-classif`

The top five hadn't posted solutions when we looked on Jan 1.

Our final blend uses predictions shared publicly by dariushafshar, amanatar and others; the sources are listed in the README (2026-12-20).

## Repository map
| Path | What |
|---|---|
| `README.md` | the contract and the dated log of every pre-registration and result |
| `STATUS.md` | the one-screen final state |
| `src/` | pipeline; `llm_tab.py` is the GPT-2 model, `fogen.py` our generative transformer |
| `scripts/` | run, submit, collect, blend and dashboard tooling; `vm_*.sh` are the VM batches |
| `experiments/runs.csv`, `ledger.csv` | every run, with its hypothesis and verdict |
| `experiments/private_scores.csv` | all 155 submissions with public and private scores |
| `reports/dashboard.html` | the experiment board |
