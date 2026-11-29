-- Clean CI runs: latest downloaded version of each run (a run can appear in several daily
-- downloads, and twice in one download), completed runs only, with a pass/fail outcome.
WITH latest AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY fetched_at DESC, source_file DESC) AS version_rank
    FROM ci_run_flags
    WHERE missing_conclusion = 0 AND unknown_conclusion = 0
)
SELECT run_id, repo, project_group, workflow, event, branch_type, is_default_branch, head_sha, run_number, run_attempt,
       conclusion, created_at,
       date(created_at)                          AS day,
       date(created_at, '-6 days', 'weekday 1')  AS week_start,     -- Monday of the run's week
       CASE WHEN conclusion IN ('failure', 'timed_out', 'startup_failure') THEN 'fail'
            WHEN conclusion = 'success' THEN 'pass'
            ELSE 'not_rated' END                 AS outcome,
       CASE WHEN conclusion IN ('failure', 'timed_out', 'startup_failure') THEN 1
            WHEN conclusion = 'success' THEN 0 END AS failed,
       CASE WHEN invalid_duration = 0 THEN duration_min END AS duration_min   -- untrustworthy timings removed
FROM latest
WHERE version_rank = 1 AND status = 'completed'
