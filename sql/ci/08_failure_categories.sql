-- Tests vs infrastructure: share of failed runs by what broke, per repository and overall.
-- Only runs whose step details still exist (GitHub deletes them after a retention period).
WITH analysed AS (
    SELECT * FROM failure_causes WHERE has_step_detail = 1
)
SELECT repo AS scope, failure_category, COUNT(*) AS failed_runs,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY repo), 1) AS share_pct
FROM analysed GROUP BY repo, failure_category
UNION ALL
SELECT 'ALL', failure_category, COUNT(*), ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)
FROM analysed GROUP BY failure_category
ORDER BY scope, failed_runs DESC
