-- Pareto of CI failures by workflow: which workflows cause most of the failed runs.
WITH wf AS (
    SELECT repo, workflow, SUM(outcome <> 'not_rated') AS rated_runs, COALESCE(SUM(failed), 0) AS failures
    FROM ci_runs
    GROUP BY repo, workflow
),
shares AS (
    SELECT *, 100.0 * failures / SUM(failures) OVER () AS share FROM wf WHERE failures > 0
)
SELECT repo, workflow, rated_runs, failures,
       ROUND(100.0 * failures / rated_runs, 1) AS failure_rate_pct,
       ROUND(share, 1)                         AS share_pct,
       ROUND(SUM(share) OVER (ORDER BY failures DESC, repo, workflow ROWS UNBOUNDED PRECEDING), 1) AS cumulative_pct
FROM shares
ORDER BY failures DESC, repo, workflow
