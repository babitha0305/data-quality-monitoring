-- Daily data quality score (% of rows passing every check),
-- with a 7-day rolling average and the change versus the previous day.
WITH daily AS (
    SELECT test_date,
           COUNT(*)            AS "rows",
           SUM(any_fail)       AS failed_rows,
           SUM(missing)        AS missing,
           SUM(duplicate)      AS duplicate,
           SUM(invalid_status) AS invalid_status,
           SUM(scale_error)    AS scale_error,
           SUM(outlier)        AS outlier
    FROM row_flags
    GROUP BY test_date
),
scored AS (
    SELECT *, 100.0 * (1 - 1.0 * failed_rows / "rows") AS score
    FROM daily
)
SELECT test_date, "rows", failed_rows, missing, duplicate, invalid_status, scale_error, outlier,
       ROUND(score, 2) AS quality_score,
       ROUND(AVG(score) OVER (ORDER BY test_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS quality_score_7d_avg,
       ROUND(score - LAG(score) OVER (ORDER BY test_date), 2) AS change_vs_prev_day
FROM scored
ORDER BY test_date
