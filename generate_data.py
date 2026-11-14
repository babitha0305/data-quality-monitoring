"""Generate a synthetic engineering test-log dataset with KNOWN injected faults.

Real production data rarely comes with ground truth, so faults are injected at known
rates and recorded in data/truth.csv. This lets us measure how well the quality
checks detect them. All findings from this dataset are validation results, not
findings about real-world data.
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
N = 20000
days = pd.date_range("2026-10-01", periods=30)

df = pd.DataFrame({
    "test_id": np.arange(1, N + 1),
    "test_date": rng.choice(days, N),
    "line": rng.choice(["L1", "L2", "L3"], N, p=[0.40, 0.35, 0.25]),
    "tester": rng.choice(["T1", "T2", "T3", "T4"], N),
    "part_type": rng.choice(["A", "B", "C"], N),
    "measured_value": rng.normal(3.3, 0.05, N).round(4),   # volts
    "unit": "V",
    "status": rng.choice(["PASS", "FAIL"], N, p=[0.93, 0.07]),
    "duration_s": rng.normal(12, 2, N).clip(1).round(2),
})
df = df.sort_values("test_date").reset_index(drop=True)
truth = pd.DataFrame(0, index=df.index, columns=["missing", "duplicate", "invalid_status", "scale_error", "outlier"])

# 1. Missing values, concentrated on tester T3 (12% vs 1.5% elsewhere)
p = np.where(df.tester == "T3", 0.12, 0.015)
m = rng.random(N) < p
df.loc[m, "measured_value"] = np.nan
truth.loc[m, "missing"] = 1

# 2. Scale (unit) error: line L2 from 20 Oct onward, 25% of rows reported x1000 (mV logged as V)
m = (df.line == "L2") & (df.test_date >= "2026-10-20") & (rng.random(N) < 0.25) & df.measured_value.notna()
df.loc[m, "measured_value"] *= 1000
truth.loc[m, "scale_error"] = 1

# 3. Random outliers (0.4%)
m = (rng.random(N) < 0.004) & df.measured_value.notna() & (truth.scale_error == 0)
df.loc[m, "measured_value"] = (3.3 + rng.choice([-1, 1], m.sum()) * rng.uniform(0.6, 1.5, m.sum())).round(4)
truth.loc[m, "outlier"] = 1

# 4. Invalid status labels (1%)
m = rng.random(N) < 0.01
df.loc[m, "status"] = rng.choice(["P", "Fail ", "pass", "N/A"], m.sum())
truth.loc[m, "invalid_status"] = 1

# 5. Duplicate rows (2%), appended as exact copies
dup = df.sample(frac=0.02, random_state=1)
dup_truth = truth.loc[dup.index].copy()   # a copy inherits any fault its original had
dup_truth["duplicate"] = 1
df = pd.concat([df, dup]).reset_index(drop=True)
truth = pd.concat([truth, dup_truth]).reset_index(drop=True)

# shuffle, then assign row_id
order = rng.permutation(len(df))
df, truth = df.iloc[order].reset_index(drop=True), truth.iloc[order].reset_index(drop=True)
df.insert(0, "row_id", np.arange(1, len(df) + 1)); truth.insert(0, "row_id", df.row_id)
# the redundant record of each injected pair is whichever copy appears second
truth["duplicate"] = df.duplicated(subset=["test_id"], keep="first").astype(int)

df.to_csv("data/test_log_raw.csv", index=False)
truth.to_csv("data/truth.csv", index=False)
print(f"rows: {len(df)} | injected faults: {truth.drop(columns='row_id').sum().to_dict()}")
