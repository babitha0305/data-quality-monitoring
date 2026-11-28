import numpy as np
import pandas as pd
import pytest

from dq.evaluate import anomaly_metrics, binary_metrics, check_metrics, spc_metrics
from dq.ml import best_f1_threshold, classification_metrics


def test_binary_metrics_formulas():
    m = binary_metrics(tp=8, fp=2, fn=4, tn=86)
    assert m["precision"] == 0.8
    assert m["recall"] == pytest.approx(0.667, abs=1e-3)
    assert m["f1"] == pytest.approx(2 * 0.8 * 0.667 / (0.8 + 0.667), abs=1e-3)
    assert m["accuracy"] == 0.94
    assert m["false_alarm_rate"] == pytest.approx(2 / 88, abs=1e-3)


def test_binary_metrics_undefined_when_nothing_predicted():
    m = binary_metrics(tp=0, fp=0, fn=0, tn=10)
    assert np.isnan(m["precision"]) and np.isnan(m["f1"]) and m["false_alarm_rate"] == 0


def test_check_metrics_counts_misses_and_false_alarms():
    flags = pd.DataFrame({"row_id": [1, 2, 3, 4], "missing": [1, 1, 0, 0], "duplicate": 0, "invalid_status": 0,
                          "scale_error": 0, "outlier": 0})
    truth = flags.copy()
    truth["missing"] = [1, 0, 1, 0]            # row 2 = false alarm, row 3 = missed
    m = check_metrics(flags, truth).set_index("check")
    assert (m.loc["missing", "tp"], m.loc["missing", "fp"], m.loc["missing", "fn"]) == (1, 1, 1)
    assert m.loc["missing", "f1"] == 0.5
    assert m.loc["micro average", "tp"] == 1


def _days(scope, flags, causes):
    dates = pd.date_range("2026-10-15", periods=len(flags)).strftime("%Y-%m-%d")
    spc = pd.DataFrame({"scope": scope, "test_date": dates, "phase": "monitoring", "out_of_control": flags})
    truth = pd.DataFrame({"scope": scope, "test_date": dates, "special_cause": causes})
    return spc, truth


def test_spc_detection_delay():
    spc, truth = _days("L2", [0, 0, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1])   # fault day 2, first signal day 4
    overall, per_scope = spc_metrics(spc, truth)
    assert per_scope.detection_delay_days.iloc[0] == 2
    assert overall["recall"] == 0.6 and overall["precision"] == 1.0


def test_spc_false_alarm_on_healthy_line():
    spc, truth = _days("L1", [0, 1, 0, 0], [0, 0, 0, 0])
    overall, _ = spc_metrics(spc, truth)
    assert overall["false_alarm_rate"] == 0.25


def test_anomaly_metrics_include_ranking_auc():
    a = pd.DataFrame({"test_date": ["d1", "d2", "d3", "d4"], "line": "L2", "is_anomaly": [1, 0, 0, 1],
                      "anomaly_score": [0.9, 0.2, 0.8, 0.7]})
    causes = pd.DataFrame({"test_date": ["d1", "d3"], "scope": "L2", "special_cause": [1, 1]})
    m = anomaly_metrics(a, causes)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["roc_auc"] == 1.0                 # both true anomalies have the highest scores


def test_threshold_and_lift():
    y = np.array([0] * 90 + [1] * 10)
    proba = np.r_[np.linspace(0, 0.4, 90), np.linspace(0.6, 1, 10)]    # perfectly separable
    t = best_f1_threshold(y, proba)
    m = classification_metrics(y, proba, t)
    assert m["f1"] == 1.0 and m["lift_at_top_10pct"] == 10.0
