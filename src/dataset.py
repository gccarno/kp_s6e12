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


def dataset_features(tr, te, cfg, feats_num, feats_cat):
    """Dataset-specific UNSUPERVISED features (no target read; safe over train + test).
    Every block is a separate default-off config key so it can be strict-twin tested.
    Empty at bootstrap; Phase 2 adds blocks here (each with its key in pipeline.DEFAULTS)."""
    return tr, te, feats_num, feats_cat


__all__ = ["ID", "TARGET", "RAW_NUM", "RAW_CAT", "FLAGS", "INT_COLS", "ON_KAGGLE",
           "load_competition", "load_origin", "dataset_features"]
