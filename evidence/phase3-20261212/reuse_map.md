# Reuse map

| need | reused code | Phase 3 addition |
|---|---|---|
| world generation, provenance | `events.generate_world`, `World.packet_meta/event_meta`, `lead_audit._associated`, `eligible_indices` | option `robot.task_lattice_shift_ms` (default 0) |
| features, forecast, cue rule | `traffic.window_features`, `engine.forecast_series`, `scheduler.fused_theta/ttl` | cue age and burst features (derived from the same visible packets) |
| scheduling, GLRT, ledger, alarms | `integration_study.run_cohort`, `policies.GlrtGeometryPolicy`, `engine.run_episode`, `metrics.score_episode` | arms only (horizon, sensing grid, sham, diagnostic) |
| calibration and thresholds | `phase2_grid.calibrate/freeze` pattern, `integration_study.fit_threshold`, `phase2.fa_stats` | fresh Phase 3 cohorts |
| paired statistics | `phase2_grid.per_world/v_samples/boot_index/frontier_gap`, `phase2.rescore` | Gate P Brier bootstrap (`phase3_gate`) |
| Docker, make, CLI | `Makefile` targets, `compose*.yaml`, `cli.py` | `p3` target and stage dispatch |
