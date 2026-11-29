-- Flakiness signals per workflow:
--   passed_on_retry : run needed a re-run and then succeeded (GitHub keeps only the latest attempt)
--   flaky_commits   : the same commit both failed and passed in the same workflow
WITH rated AS (
    SELECT * FROM ci_runs WHERE failed IS NOT NULL
),
commits AS (
    SELECT repo, workflow, head_sha, MAX(failed) AS any_fail, MIN(failed) AS min_failed
    FROM rated GROUP BY repo, workflow, head_sha
),
flaky AS (
    SELECT repo, workflow, SUM(any_fail = 1 AND min_failed = 0) AS flaky_commits, COUNT(*) AS commits
    FROM commits GROUP BY repo, workflow
)
SELECT r.repo, r.workflow,
       COUNT(*)                                     AS rated_runs,
       SUM(r.run_attempt > 1)                       AS reruns,
       SUM(r.run_attempt > 1 AND r.failed = 0)      AS passed_on_retry,
       ROUND(100.0 * SUM(r.run_attempt > 1 AND r.failed = 0) / COUNT(*), 2) AS passed_on_retry_pct,
       f.flaky_commits, f.commits
FROM rated r
JOIN flaky f ON f.repo = r.repo AND f.workflow = r.workflow
GROUP BY r.repo, r.workflow
HAVING COUNT(*) >= 5
ORDER BY passed_on_retry DESC, flaky_commits DESC
