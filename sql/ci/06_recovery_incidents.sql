-- Recovery time on the default branch (main): an incident starts when a workflow fails after
-- passing, and ends at its next successful run. Mean time to recovery is a core DORA metric.
WITH seq AS (
    SELECT repo, workflow, created_at, failed,
           LAG(failed) OVER (PARTITION BY repo, workflow ORDER BY created_at) AS prev_failed
    FROM ci_runs
    WHERE failed IS NOT NULL AND is_default_branch = 1
),
starts AS (
    SELECT * FROM seq WHERE failed = 1 AND (prev_failed IS NULL OR prev_failed = 0)
),
incidents AS (
    SELECT s.repo, s.workflow, s.created_at AS broke_at,
           (SELECT MIN(q.created_at) FROM seq q
             WHERE q.repo = s.repo AND q.workflow = s.workflow AND q.failed = 0 AND q.created_at > s.created_at
           ) AS fixed_at
    FROM starts s
)
SELECT repo, workflow, broke_at, fixed_at,
       ROUND((julianday(fixed_at) - julianday(broke_at)) * 24, 2) AS hours_to_recover,
       (SELECT COUNT(*) FROM seq q
         WHERE q.repo = i.repo AND q.workflow = i.workflow AND q.failed = 1
           AND q.created_at >= i.broke_at AND (i.fixed_at IS NULL OR q.created_at < i.fixed_at)
       ) AS failed_runs_in_incident,
       CASE WHEN fixed_at IS NULL THEN 1 ELSE 0 END AS still_broken
FROM incidents i
ORDER BY hours_to_recover DESC
