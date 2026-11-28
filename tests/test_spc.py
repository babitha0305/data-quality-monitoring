import numpy as np
import pandas as pd
import pytest

from dq.spc import capability, p_chart, sigma_level


def _daily(rates, n=1000):
    return pd.DataFrame({"test_date": pd.date_range("2026-10-01", periods=len(rates)).strftime("%Y-%m-%d"),
                         "n": n, "defectives": (np.array(rates) * n).astype(int)})


def test_limits_come_from_baseline_only():
    c = p_chart(_daily([0.05] * 10 + [0.5] * 5), baseline_days=10)
    assert c.center.iloc[0] == pytest.approx(0.05)
    expected_ucl = 0.05 + 3 * np.sqrt(0.05 * 0.95 / 1000)
    assert c.ucl.iloc[0] == pytest.approx(expected_ucl)


def test_shift_is_detected_beyond_limits():
    c = p_chart(_daily([0.05] * 10 + [0.12] * 3), baseline_days=10)
    assert c.beyond_limits.tolist() == [0] * 10 + [1] * 3


def test_run_rule_detects_small_sustained_shift():
    # alternating baseline, then 8 points slightly above centre but inside the limits
    base = [0.052, 0.048] * 5          # ends below the centre line, so the run starts after it
    c = p_chart(_daily(base + [0.055] * 8), baseline_days=10, run_length=8)
    assert c.beyond_limits.sum() == 0
    assert c.run_rule.tolist()[-1] == 1 and c.run_rule.iloc[:-1].sum() == 0


def test_sigma_level_reference_points():
    assert sigma_level(3.4) == pytest.approx(6.0, abs=0.01)       # Six Sigma definition
    assert sigma_level(66_807) == pytest.approx(3.0, abs=0.01)


def test_capability_of_centred_process():
    rng = np.random.default_rng(0)
    c = capability(pd.Series(rng.normal(3.3, 0.05, 50_000)), 3.15, 3.45)
    assert c["cp"] == pytest.approx(1.0, abs=0.02)
    assert c["cpk"] == pytest.approx(1.0, abs=0.03)
