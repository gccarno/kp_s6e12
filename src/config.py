"""Competition-wide constants -- the one place a new contest's names get changed.

Every script and src/ module imports from here rather than hard-coding the slug, target,
user, row counts, VM path or dates (S6E10 still had ~10 of these hard-coded in scripts;
S6E11 moved them all here; S6E12 added DAILY_LIMIT -- see the kaggle-contest-bootstrap skill).
"""
from pathlib import Path

COMPETITION = "playground-series-s6e12"
SHORT = "s6e12"                      # slug prefix for kernels / code dataset
TARGET = "attrition"
ID = "id"
KAGGLE_USER = "gcarno"

# The code reaches Kaggle kernels as a PRIVATE dataset (scripts/push_code.py), not a git
# clone of a public repo: it keeps the code private during the contest and pins every
# kernel to an exact, recorded code version.
CODE_DATASET = f"{KAGGLE_USER}/{SHORT}-code"
# The 5,000-row source dataset the competition's generator was fit to (public, CC0-1.0).
ORIGIN_DATASET = "uditjain13/employee-attrition-and-hr-analytics-2026"
ORIGIN_FILE = "employee_attrition_hr_2026.csv"      # local: data/original/<ORIGIN_FILE>

# Shapes of the competition files -- public-library audits and split_resolution use these.
N_TRAIN = 699_689
N_TEST = 299_867

# Frozen CV -- README section 2. Never change these after Phase 1.
SEED = 42
CV_SEED = 42
N_FOLDS = 5

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_CSV = REPO_ROOT / "experiments" / "runs.csv"
PREDS_DIR = REPO_ROOT / "experiments" / "preds"
VM_REPO = f"/data/kp_{SHORT}"        # repo checkout on oci-free


def target_to_int(s):
    """train.csv and the original both store attrition as the string "Yes"/"No"."""
    if s.dtype == bool:
        return s.astype(int).to_numpy()
    if s.dtype == object or str(s.dtype) in ("str", "string"):
        return s.astype(str).str.strip().str.lower().isin(["yes", "true", "1", "1.0"]).astype(int).to_numpy()
    return (s.astype(float) > 0.5).astype(int).to_numpy()


# Kaggle's final-submission deadline. The slot scheduler stops auto-filling AUTOFILL_DAYS
# before it (the final days' slots are for hand-picked finals).
DEADLINE_UTC = "2026-12-31T23:59:00+00:00"
# 4 days: auto-fill stops at the start of Dec 28, the night explicit banking starts
# (README section 5; S6E11 lost 10 slots on an unbanked night with auto-fill off).
AUTOFILL_DAYS_BEFORE_DEADLINE = 4

# Kaggle daily submission limit. S6E12's rules say FIVE (S6E11 had 10, hard-coded in
# submit_run.py). Reset at 00:00 UTC, no rollover.
DAILY_LIMIT = 5

# Kaggle GPU quota (kaggle.com/settings): 30 T4-hours a week, resetting on Saturday (weekday 5).
# Confirmed Dec 5 2026: the settings page read 0:00 / 30 h at 18:45Z after 21 h used Dec 2-3.
GPU_WEEKLY_HOURS = 30
GPU_RESET_WEEKDAY = 5          # Monday = 0; the reset is taken as 00:00 UTC that day
GPU_LEARNERS = ("llm", "tabpfn", "tabicl", "mlp", "realmlp", "tabm", "ftt", "tabr", "fogen")
