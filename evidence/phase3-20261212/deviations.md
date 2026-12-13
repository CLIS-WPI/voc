# Phase 3 deviations log

Every departure from `VOC_Cursor_Phase3.md`, in the order it happened.

1. **Host Python invoked three times (no-ops).** `python3 -c 1`, `python3 - <<EOF` (empty heredoc) and `python3 --version`
   were run on the host while chaining shell commands. None read or wrote project data and none contributed to any
   result (the last printed the host interpreter version, 3.10.12, which is unrelated to the Docker runtime
   Python 3.12.16). The instruction forbids even no-op host Python calls; this is recorded as a process
   violation. From this point every Python call goes through `make` / `docker compose -p voc-glrt`.
2. **Smoke cohort generated before the protocol commit.** Four worlds (seeds 50000-50003, role `smoke`) were generated to
   check that the Gate P builder runs. They are never used in training, tuning, screening or evaluation.
3. **Seed plan revised before any commit.** The first manifest (train 51000-51599, tune 52000-52399, screen 53000-53599)
   was replaced by larger cohorts (train 2000, tune 600, screen 900 worlds) because Gate P needs more
   timing-conditional decisions than the historical yield implies. No outcome from any of those cohorts existed
   when the plan changed; the superseded manifest was never committed.
