import pandas as pd
import pytest

from dq.config import load_config


@pytest.fixture
def cfg(tmp_path):
    """Project config with every path redirected to a temporary folder."""
    data = tmp_path / "data"
    return load_config(overrides={"paths": {
        "landing_dir": str(data / "landing"),
        "maintenance_log": str(data / "maintenance_events.csv"),
        "truth": str(data / "truth.csv"),
        "database": str(tmp_path / "output" / "quality.db"),
        "output_dir": str(tmp_path / "output"),
        "log_dir": str(tmp_path / "logs"),
    }, "ci": {"paths": {
        "landing_dir": str(data / "ci" / "landing"),
        "jobs_dir": str(data / "ci" / "jobs"),
        "database": str(tmp_path / "output" / "ci" / "ci_quality.db"),
        "output_dir": str(tmp_path / "output" / "ci"),
    }}})


def make_rows(**overrides) -> dict:
    row = dict(row_id=1, test_id=1, test_date="2026-10-01", line="L1", tester="T1", part_type="A",
               measured_value=3.3, unit="V", status="PASS", duration_s=12.0)
    row.update(overrides)
    return row


@pytest.fixture
def clean_df():
    """60 valid rows with small natural variation."""
    rows = [make_rows(row_id=i, test_id=i, measured_value=round(3.3 + 0.01 * ((i % 7) - 3), 4)) for i in range(1, 61)]
    return pd.DataFrame(rows)
