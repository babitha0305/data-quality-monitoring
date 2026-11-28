"""Real-data pipeline: quality analytics on CI runs from Arm's open-source GitHub repositories."""

FAIL = ("failure", "timed_out", "startup_failure")      # the run's tests or build broke
PASS = ("success",)
NOT_RATED = ("cancelled", "skipped", "action_required", "neutral", "stale")   # no pass/fail verdict
KNOWN_CONCLUSIONS = set(FAIL) | set(PASS) | set(NOT_RATED)

CI_CHECKS = ["duplicate_in_fetch", "missing_conclusion", "unknown_conclusion", "stuck_run", "invalid_duration"]
