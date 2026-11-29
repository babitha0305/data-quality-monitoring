-- Pareto of failing steps: the exact step where failed runs stopped. Matrix jobs (the same
-- step on many compiler / CPU combinations) are grouped, with the number of distinct jobs.
SELECT repo, workflow, failed_step, failure_category,
       COUNT(*)                                            AS failed_runs,
       COUNT(DISTINCT failed_job)                          AS distinct_jobs,
       MIN(failed_job)                                     AS example_job,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)  AS share_pct
FROM failure_causes
WHERE has_step_detail = 1 AND failed_step IS NOT NULL
GROUP BY repo, workflow, failed_step, failure_category
ORDER BY failed_runs DESC, repo, workflow
