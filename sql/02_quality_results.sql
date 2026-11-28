-- Long table: one row per day x check, for Power BI slicers.
WITH long AS (
    SELECT test_date, 'missing'        AS "check", missing        AS failed FROM row_flags UNION ALL
    SELECT test_date, 'duplicate',                 duplicate             FROM row_flags UNION ALL
    SELECT test_date, 'invalid_status',            invalid_status        FROM row_flags UNION ALL
    SELECT test_date, 'scale_error',               scale_error           FROM row_flags UNION ALL
    SELECT test_date, 'outlier',                   outlier               FROM row_flags
)
SELECT test_date,
       COUNT(*)                              AS "rows",
       "check",
       SUM(failed)                           AS check_failures,
       ROUND(100.0 * SUM(failed) / COUNT(*), 3) AS fail_rate_pct
FROM long
GROUP BY test_date, "check"
ORDER BY "check", test_date
