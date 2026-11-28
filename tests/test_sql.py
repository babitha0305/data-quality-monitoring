import pandas as pd
import pytest

from dq.analysis import run_sql
from dq.config import connect, read_table


@pytest.fixture
def con(cfg):
    """Warehouse with 2 days x 10 rows of known flags and one maintenance event."""
    rows = []
    for day in ["2026-10-01", "2026-10-02"]:
        for i in range(10):
            line = "L1" if i < 5 else "L2"
            rows.append(dict(row_id=len(rows) + 1, test_id=len(rows) + 1, test_date=day, line=line,
                             tester="T1", part_type="A", missing=int(i == 0),
                             duplicate=0, invalid_status=0,
                             scale_error=int(day == "2026-10-02" and line == "L2"),   # 5 on day 2, all L2
                             outlier=0))
    df = pd.DataFrame(rows)
    checks = ["missing", "duplicate", "invalid_status", "scale_error", "outlier"]
    df["any_fail"] = (df[checks].sum(axis=1) > 0).astype(int)
    with connect(cfg) as c:
        df.to_sql("row_flags", c, index=False)
        pd.DataFrame([dict(event_date="2026-10-02", line="L2", event_type="firmware_update", description="x")]
                     ).to_sql("maintenance_events", c, index=False)
        run_sql(c, cfg)
        yield c


def test_daily_quality_score_and_window_functions(con):
    d = read_table(con, "daily_quality")
    assert d.quality_score.tolist() == [90.0, 40.0]           # 1/10 failed, then 6/10 failed
    assert d.quality_score_7d_avg.tolist() == [90.0, 65.0]
    assert pd.isna(d.change_vs_prev_day[0]) and d.change_vs_prev_day[1] == -50.0


def test_pareto_shares_and_cumulative(con):
    p = read_table(con, "pareto")
    assert p.check.iloc[0] == "scale_error" and p.failures.iloc[0] == 5
    assert p.cumulative_pct.iloc[-1] == pytest.approx(100.0, abs=0.2)
    assert p.cumulative_pct.is_monotonic_increasing


def test_root_cause_lift(con):
    s = read_table(con, "root_cause_segments")
    l2 = s[(s.check == "scale_error") & (s.segment == "L2")].iloc[0]
    assert l2.fail_rate_pct == 50.0 and l2.lift_vs_overall == 2.0   # 50% vs 25% overall
    assert s[s.check == "outlier"].lift_vs_overall.isna().all()       # no failures -> no lift


def test_event_impact_joins_maintenance_log(con):
    e = read_table(con, "event_impact")
    row = e[e.check == "scale_error"].iloc[0]
    assert (row.before_fail_pct, row.after_fail_pct, row.change_pp) == (0.0, 100.0, 100.0)
