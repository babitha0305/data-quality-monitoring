-- Pareto of failures by cause: share of all failures and running cumulative %.
WITH totals AS (
    SELECT 'missing'        AS "check", SUM(missing)        AS failures FROM row_flags UNION ALL
    SELECT 'duplicate',                 SUM(duplicate)                  FROM row_flags UNION ALL
    SELECT 'invalid_status',            SUM(invalid_status)             FROM row_flags UNION ALL
    SELECT 'scale_error',               SUM(scale_error)                FROM row_flags UNION ALL
    SELECT 'outlier',                   SUM(outlier)                    FROM row_flags
),
shares AS (
    SELECT "check", failures,
           ROUND(100.0 * failures / SUM(failures) OVER (), 1) AS share_pct
    FROM totals
)
SELECT "check", failures, share_pct,
       ROUND(SUM(share_pct) OVER (ORDER BY failures DESC ROWS UNBOUNDED PRECEDING), 1) AS cumulative_pct
FROM shares
ORDER BY failures DESC
