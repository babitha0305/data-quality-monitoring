-- Root cause segments inside each repository: failure rate by workflow, trigger event and
-- branch type, and lift = segment rate / repository rate. Small segments are left out.
WITH rated AS (
    SELECT * FROM ci_runs WHERE failed IS NOT NULL
),
repo_rate AS (
    SELECT repo, AVG(failed) AS rate FROM rated GROUP BY repo
),
segments AS (
    SELECT repo, 'workflow' AS dimension, workflow AS segment, COUNT(*) AS runs, SUM(failed) AS failures,
           AVG(failed) AS rate
    FROM rated GROUP BY repo, workflow
    UNION ALL
    SELECT repo, 'event', event, COUNT(*), SUM(failed), AVG(failed) FROM rated GROUP BY repo, event
    UNION ALL
    SELECT repo, 'branch_type', branch_type, COUNT(*), SUM(failed), AVG(failed) FROM rated GROUP BY repo, branch_type
)
SELECT s.repo, s.dimension, s.segment, s.runs, s.failures,
       ROUND(100.0 * s.rate, 2)                                AS fail_rate_pct,
       ROUND(100.0 * r.rate, 2)                                AS repo_fail_rate_pct,
       CASE WHEN r.rate > 0 THEN ROUND(s.rate / r.rate, 2) END AS lift_vs_repo,
       RANK() OVER (PARTITION BY s.repo, s.dimension ORDER BY s.rate DESC) AS rank_in_dimension
FROM segments s
JOIN repo_rate r ON r.repo = s.repo
WHERE s.runs >= :min_runs
ORDER BY lift_vs_repo DESC, s.repo, s.dimension, s.segment
