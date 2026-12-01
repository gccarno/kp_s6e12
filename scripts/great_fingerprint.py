# Run: uv run --no-project --with transformers --with pandas python -I scripts/great_fingerprint.py .
"""Step 0: GReaT fingerprint check (CPU, analysis only).
Q: was S6E12 generated (S6E11 was) by GPT-2 writing "column is value" text (GReaT)? Tests:
 1. number formats: trailing '.0' / decimal-count distribution, train vs original
 2. GPT-2 token structure of each value string: token-count distribution, train vs original,
    and positive rate by token count (z of chi2/df, same convention as residual_lookup)
 3. label rate: original vs train
"""
import sys, collections, numpy as np, pandas as pd
from transformers import AutoTokenizer

root = sys.argv[1] if len(sys.argv) > 1 else "."
orig = pd.read_csv(f"{root}/data/original/employee_attrition_hr_2026.csv", dtype=str)
tr = pd.read_csv(f"{root}/data/train.csv", dtype=str)
tok = AutoTokenizer.from_pretrained("gpt2")
y = tr["attrition"].eq("Yes").astype(float).to_numpy()
print(f"label rate: original {orig['attrition'].eq('Yes').mean():.5f}  train {y.mean():.5f}  (n {len(orig)} / {len(tr)})")
print("train target strings:", tr['attrition'].value_counts().to_dict(), " original:", orig['attrition'].value_counts().to_dict())

num = ["monthly_income", "overtime_hours_per_week", "total_working_years", "salary_hike_pct", "years_at_company",
       "burnout_score", "engagement_score", "age", "commute_minutes"]

def ndec(s):
    return s.fillna("").str.partition(".")[2].str.len()

def ztest(groups, yy):
    df = pd.DataFrame({"g": groups, "y": yy})
    g = df.groupby("g")["y"].agg(["sum", "count"])
    g = g[g["count"] >= 200]
    p = yy.mean()
    exp = g["count"] * p
    chi2 = (((g["sum"] - exp) ** 2) / (exp * (1 - p))).sum()
    dfree = max(len(g) - 1, 1)
    return (chi2 / dfree - 1) / np.sqrt(2 / dfree), g.assign(rate=g["sum"] / g["count"])

for c in num:
    o, t = orig[c], tr[c]
    print(f"\n=== {c}")
    print("  decimals  orig:", (ndec(o).value_counts(normalize=True).round(4).sort_index().to_dict()),
          " train:", (ndec(t).value_counts(normalize=True).round(4).sort_index().to_dict()))
    print(f"  ends '.0'  orig {o.str.endswith('.0').mean():.4f}  train {t.str.endswith('.0').mean():.4f}")
    # GPT-2 tokenization as it appears in GReaT text: " is <value>" -> tokens of " <value>"
    uniq = pd.unique(pd.concat([o, t]))
    ntok = {v: len(tok(" " + v).input_ids) for v in uniq}
    no, nt = o.map(ntok), t.map(ntok)
    print("  n_tokens  orig:", no.value_counts(normalize=True).round(4).sort_index().to_dict(),
          " train:", nt.value_counts(normalize=True).round(4).sort_index().to_dict())
    z, g = ztest(nt.to_numpy(), y)
    print(f"  positive rate by n_tokens: z={z:.1f}  ", {k: (int(r['count']), round(r['rate'], 4)) for k, r in g.iterrows()})
    # first-token identity (the prefix GPT-2 emits first) vs label, after binning on the value
    first = t.map({v: tok.convert_ids_to_tokens(tok(" " + v).input_ids)[0] for v in uniq})
    z1, _ = ztest(first.to_numpy(), y)
    k = max(2, min(first.nunique(), 200))
    zc, _ = ztest(pd.qcut(t.astype(float), k, duplicates="drop").astype(str).to_numpy(), y)
    print(f"  positive rate by first token: z={z1:.1f}  ({first.nunique()} distinct)  control: value quantiles x{k} z={zc:.1f}")
    # within a value-quantile bin, does n_tokens still move the label? (token structure beyond magnitude)
    q = pd.qcut(t.astype(float), 50, duplicates="drop").astype(str)
    zw, _ = ztest((q + "|" + nt.astype(str)).to_numpy(), y)
    zq, _ = ztest(q.to_numpy(), y)
    print(f"  q50 bins z={zq:.1f}   q50 x n_tokens z={zw:.1f}")
