-- Root cause segments: failure rate of each check by production line and by tester,
-- and its "lift" = segment rate / overall rate (lift >= 2 means twice as likely to fail).
WITH long AS (
    SELECT line, tester, 'missing'        AS "check", missing        AS failed FROM row_flags UNION ALL
    SELECT line, tester, 'duplicate',                 duplicate             FROM row_flags UNION ALL
    SELECT line, tester, 'invalid_status',            invalid_status        FROM row_flags UNION ALL
    SELECT line, tester, 'scale_error',               scale_error           FROM row_flags UNION ALL
    SELECT line, tester, 'outlier',                   outlier               FROM row_flags
),
overall AS (
    SELECT "check", AVG(failed) AS rate FROM long GROUP BY "check"
),
segments AS (
    SELECT "check", 'line'   AS dimension, line   AS segment, SUM(failed) AS failures, AVG(failed) AS rate
    FROM long GROUP BY "check", line
    UNION ALL
    SELECT "check", 'tester' AS dimension, tester AS segment, SUM(failed) AS failures, AVG(failed) AS rate
    FROM long GROUP BY "check", tester
)
SELECT s."check", s.dimension, s.segment, s.failures,
       ROUND(100.0 * s.rate, 2)                                AS fail_rate_pct,
       CASE WHEN o.rate > 0 THEN ROUND(s.rate / o.rate, 2) END AS lift_vs_overall,
       RANK() OVER (PARTITION BY s."check", s.dimension ORDER BY s.rate DESC) AS rank_in_dimension
FROM segments s
JOIN overall o ON o."check" = s."check"
ORDER BY lift_vs_overall DESC, s."check", s.dimension, s.segment
