-- Maintenance event impact: joins the second data source (maintenance log) to the
-- quality results. For every event, compares each check's failure rate on that line in
-- the :window_days days BEFORE the event with the :window_days days FROM the event onward.
WITH long AS (
    SELECT test_date, line, 'missing'        AS "check", missing        AS failed FROM row_flags UNION ALL
    SELECT test_date, line, 'duplicate',                 duplicate             FROM row_flags UNION ALL
    SELECT test_date, line, 'invalid_status',            invalid_status        FROM row_flags UNION ALL
    SELECT test_date, line, 'scale_error',               scale_error           FROM row_flags UNION ALL
    SELECT test_date, line, 'outlier',                   outlier               FROM row_flags
),
windows AS (
    SELECT e.event_date, e.line, e.event_type, e.description, l."check", l.failed,
           CASE WHEN l.test_date < e.event_date THEN 'before' ELSE 'after' END AS period
    FROM maintenance_events e
    JOIN long l
      ON l.line = e.line
     AND l.test_date >= date(e.event_date, '-' || :window_days || ' days')
     AND l.test_date <  date(e.event_date, '+' || :window_days || ' days')
),
rates AS (
    SELECT event_date, line, event_type, description, "check",
           AVG(CASE WHEN period = 'before' THEN failed END) AS before_rate,
           AVG(CASE WHEN period = 'after'  THEN failed END) AS after_rate,
           SUM(period = 'before')                           AS before_rows,
           SUM(period = 'after')                            AS after_rows
    FROM windows
    GROUP BY event_date, line, event_type, description, "check"
)
SELECT event_date, line, event_type, description, "check",
       before_rows, after_rows,
       ROUND(100.0 * before_rate, 2)                AS before_fail_pct,
       ROUND(100.0 * after_rate, 2)                 AS after_fail_pct,
       ROUND(100.0 * (after_rate - before_rate), 2) AS change_pp,
       RANK() OVER (PARTITION BY line, "check" ORDER BY after_rate - before_rate DESC) AS rank_for_line_check
FROM rates
ORDER BY change_pp DESC
