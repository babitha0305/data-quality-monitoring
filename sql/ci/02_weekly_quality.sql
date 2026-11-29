-- Weekly CI quality per repository and overall: failure rate, 4-week rolling average,
-- change versus the previous week, re-runs and typical run duration.
WITH weekly AS (
    SELECT repo AS scope, week_start, COUNT(*) AS runs, SUM(outcome <> 'not_rated') AS rated_runs,
           COALESCE(SUM(failed), 0) AS failures, SUM(run_attempt > 1) AS reruns, AVG(duration_min) AS avg_duration
    FROM ci_runs GROUP BY repo, week_start
    UNION ALL
    SELECT 'ALL', week_start, COUNT(*), SUM(outcome <> 'not_rated'),
           COALESCE(SUM(failed), 0), SUM(run_attempt > 1), AVG(duration_min)
    FROM ci_runs GROUP BY week_start
),
rates AS (
    SELECT *, 100.0 * failures / NULLIF(rated_runs, 0) AS fail_rate FROM weekly
)
SELECT scope, week_start, runs, rated_runs, failures, reruns,
       ROUND(avg_duration, 2)        AS avg_duration_min,
       ROUND(fail_rate, 2)           AS failure_rate_pct,
       ROUND(100 - fail_rate, 2)     AS pass_rate_pct,
       ROUND(AVG(fail_rate) OVER (PARTITION BY scope ORDER BY week_start
                                  ROWS BETWEEN 3 PRECEDING AND CURRENT ROW), 2) AS failure_rate_4wk_avg,
       ROUND(fail_rate - LAG(fail_rate) OVER (PARTITION BY scope ORDER BY week_start), 2) AS change_vs_prev_week
FROM rates
ORDER BY scope, week_start
