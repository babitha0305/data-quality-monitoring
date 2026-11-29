-- What broke in each failed run: the first failing job and its failing step (step-level data).
-- Runs whose jobs have not been downloaded yet are kept, marked has_job_data = 0.
WITH jobs AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY job_id ORDER BY fetched_at DESC) AS version_rank
    FROM raw_ci_jobs
),
fetched AS (
    SELECT DISTINCT run_id FROM raw_ci_jobs
),
failed_jobs AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY started_at, job_id) AS job_rank
    FROM jobs
    WHERE (version_rank = 1 AND job_conclusion IN ('failure', 'timed_out', 'startup_failure'))
       OR job_id IS NULL                        -- marker row: run fetched but it had no jobs
)
SELECT r.run_id, r.repo, r.workflow, r.event, r.branch_type, r.created_at, r.week_start,
       CASE WHEN f.run_id IS NOT NULL THEN f.failure_category
            WHEN r.run_id IN (SELECT run_id FROM fetched) THEN 'no failing job recorded'
            ELSE 'not fetched yet' END                           AS failure_category,
       f.job_name                                                AS failed_job,
       f.failed_step,
       f.runner_os,
       CASE WHEN r.run_id IN (SELECT run_id FROM fetched) THEN 1 ELSE 0 END AS has_job_data,
       -- GitHub deletes step details after a retention period, so older runs have jobs but no steps
       CASE WHEN f.failed_step IS NOT NULL OR f.failure_category = 'job failed outside a step (timeout / runner)'
            THEN 1 ELSE 0 END                                    AS has_step_detail
FROM ci_runs r
LEFT JOIN failed_jobs f ON f.run_id = r.run_id AND f.job_rank = 1
WHERE r.failed = 1
