import numpy as np
import pandas as pd

from dq.checks import run_checks
from tests.conftest import make_rows


def _with(clean_df, **row):
    extra = make_rows(row_id=999, test_id=row.pop("test_id", 999), **row)
    return pd.concat([clean_df, pd.DataFrame([extra])], ignore_index=True)


def test_clean_data_has_no_failures(clean_df, cfg):
    assert run_checks(clean_df, cfg).to_numpy().sum() == 0


def test_missing_value_is_flagged(clean_df, cfg):
    flags = run_checks(_with(clean_df, measured_value=np.nan), cfg)
    assert flags.iloc[-1].tolist() == [1, 0, 0, 0, 0]


def test_only_second_copy_of_duplicate_is_flagged(clean_df, cfg):
    flags = run_checks(_with(clean_df, test_id=5), cfg)
    assert flags.duplicate.iloc[-1] == 1
    assert flags.duplicate.iloc[4] == 0          # the original is kept


def test_invalid_status_labels(clean_df, cfg):
    for label in ["pass", "Fail ", "N/A", "P"]:
        assert run_checks(_with(clean_df, status=label), cfg).invalid_status.iloc[-1] == 1


def test_scale_error_is_not_also_counted_as_outlier(clean_df, cfg):
    flags = run_checks(_with(clean_df, measured_value=3300.0), cfg)
    assert flags.scale_error.iloc[-1] == 1
    assert flags.outlier.iloc[-1] == 0


def test_outlier_uses_robust_z_score(clean_df, cfg):
    flags = run_checks(_with(clean_df, measured_value=4.5), cfg)
    assert flags.outlier.iloc[-1] == 1
    # a value at the edge of normal variation is not an outlier
    assert run_checks(_with(clean_df, measured_value=3.33), cfg).outlier.iloc[-1] == 0
