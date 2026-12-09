"""Everything specific to the S6E12 DATA lives here, and only here.

Employee attrition. Column names are already snake_case in train, test and the original
(the original orders them differently and names its id `employee_id`; everything below
selects by name, so order does not matter). The target is the string "Yes"/"No" in both.
The one boolean column, `uses_ai_tools_at_work`, is read as 0/1.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import ID, ORIGIN_FILE, REPO_ROOT, TARGET, target_to_int

ON_KAGGLE = Path("/kaggle/input").exists()

RENAME = {"employee_id": "orig_id"}

FLAGS = ["uses_ai_tools_at_work"]
RAW_NUM = ["age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
           "years_at_company", "total_working_years", "years_since_promotion",
           "num_prior_companies", "commute_minutes", "overtime_hours_per_week",
           "business_travel_days_per_year", "training_hours", "manager_support_score",
           "burnout_score", "engagement_score", "work_life_balance_score",
           "performance_rating", "last_review_score", "perceived_ai_job_risk"] + FLAGS
RAW_CAT = ["gender", "marital_status", "education_level", "department", "job_role",
           "work_mode"]
# Integer-valued columns (the csv writes them without a decimal point); used by llm_tab to
# write values exactly as the generator saw them.
INT_COLS = ["age", "job_level", "monthly_income", "stock_option_level",
            "num_prior_companies", "commute_minutes", "business_travel_days_per_year",
            "training_hours", "performance_rating"]


def _find(name, kaggle_glob):
    """Locally, files live under data/. On Kaggle, mount paths have changed between
    contests (S6E9's P0 smoke test hit a FileNotFoundError on the guessed path), so search
    /kaggle/input instead of hard-coding it."""
    if not ON_KAGGLE:
        return REPO_ROOT / "data" / name
    hits = sorted(Path("/kaggle/input").glob(kaggle_glob))
    if not hits:
        raise FileNotFoundError(f"{kaggle_glob} not found under /kaggle/input")
    return hits[0]


def _clean(df):
    df = df.rename(columns=RENAME)
    for c in FLAGS:
        df[c] = df[c].astype(str).str.lower().eq("true").astype(np.int8)
    return df


def load_competition():
    """Return (train, test, sample, y) with clean column names."""
    train = _clean(pd.read_csv(_find("train.csv", "**/train.csv")))
    test = _clean(pd.read_csv(_find("test.csv", "**/test.csv")))
    sample = pd.read_csv(_find("sample_submission.csv", "**/sample_submission.csv"))
    y = target_to_int(train[TARGET])
    return train, test, sample, y


def load_origin():
    """The 5,000-row source dataset (id renamed orig_id), clean names, plus its labels."""
    og = _clean(pd.read_csv(_find(f"original/{ORIGIN_FILE}", f"**/{ORIGIN_FILE}")))
    return og, target_to_int(og[TARGET])


# The 1-decimal columns: the generator writes these as "<int>.<tenth>" tokens.
DEC_COLS = ["salary_hike_pct", "years_at_company", "total_working_years",
            "years_since_promotion", "overtime_hours_per_week", "manager_support_score",
            "burnout_score", "engagement_score", "work_life_balance_score",
            "last_review_score", "perceived_ai_job_risk"]
SCORES = ["manager_support_score", "burnout_score", "engagement_score",
          "work_life_balance_score", "perceived_ai_job_risk"]


def _is_int(s):
    v = s.to_numpy(np.float64)
    return (np.abs(v - np.round(v)) < 1e-9).astype(np.float64)


def dataset_features(tr, te, cfg, feats_num, feats_cat):
    """Dataset-specific UNSUPERVISED features (no target read; safe over train + test).
    Every block is a separate default-off config key so it can be strict-twin tested.
    Phase 2 (b) blocks, from the GReaT fingerprint screen (README 2026-12-09 b)."""
    both = pd.concat([tr, te], ignore_index=True)
    n_tr = len(tr)

    def put(name, values):
        values = np.asarray(values, dtype=np.float64)
        tr[name] = values[:n_tr]
        te[name] = values[n_tr:]
        feats_num.append(name)

    # fe_int_flags: per 1-decimal column "value is a whole number", plus the row count of
    # them. A row-level trace of the generator's token choice that a magnitude split can't
    # see (a comb). Residual screen on L3TEI: n_int z 6.7, int_work_life_balance z 6.0.
    if cfg["fe_int_flags"]:
        flags = {c: _is_int(both[c]) for c in DEC_COLS}
        for c, f in flags.items():
            put(f"int_{c}", f)
        put("n_int", sum(flags.values()))

    # fe_score_gaps: pairwise differences of the five 1-decimal scores, in tenths (exact
    # integers). Shallow trees need two splits per difference; the gap is one. Screen z 3.1.
    if cfg["fe_score_gaps"]:
        t = {c: np.rint(both[c].to_numpy(np.float64) * 10) for c in SCORES}
        for i, a in enumerate(SCORES):
            for b in SCORES[i + 1:]:
                put(f"gap_{a[:6]}_{b[:6]}", t[a] - t[b])

    # fe_rel_income: income's percentile rank within job_level, within (job_level,
    # experience band), within job_role, and income / median of its job_level. Over
    # train + test. Screen after B2: z 2.5 (level x band).
    if cfg["fe_rel_income"]:
        inc = both["monthly_income"]
        band = pd.cut(both["total_working_years"], [-np.inf, 5, 10, 20, np.inf], labels=False)
        put("rinc_lvl", inc.groupby(both["job_level"]).rank(pct=True))
        put("rinc_lvl_band", inc.groupby([both["job_level"], band]).rank(pct=True))
        put("rinc_role", inc.groupby(both["job_role"]).rank(pct=True))
        put("rinc_lvl_ratio", inc / inc.groupby(both["job_level"]).transform("median"))

    # fe_career_diffs: the career timeline as differences (age at first job, years before
    # this company, years at company before the last promotion) and the entry clock
    # (tenure <= 3, no prior employer, promoted <= 0.5 y ago). Screen: z <= 2.2 (expected null).
    if cfg["fe_career_diffs"]:
        age, twy = both["age"], both["total_working_years"]
        yac, ysp = both["years_at_company"], both["years_since_promotion"]
        put("cd_age_twy", np.round(age - twy, 1))
        put("cd_twy_yac", np.round(twy - yac, 1))
        put("cd_yac_ysp", np.round(yac - ysp, 1))
        put("cd_entry", ((yac <= 3) & (both["num_prior_companies"] == 0) & (ysp <= 0.5)))
    return tr, te, feats_num, feats_cat


__all__ = ["ID", "TARGET", "RAW_NUM", "RAW_CAT", "FLAGS", "INT_COLS", "DEC_COLS", "ON_KAGGLE",
           "load_competition", "load_origin", "dataset_features"]
