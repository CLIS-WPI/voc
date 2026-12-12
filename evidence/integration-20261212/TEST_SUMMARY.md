# Test summary (all run in the VOC Docker image)

Commit `689d371` source tree (`2e16dfda...`); clean checkout of the pushed branch at `b093ccc`
(same tree hash) reproduced every count below.

| Target | Result |
|---|---|
| `make test-cpu` | 95 passed, 1 skipped (acceptance record blocked / packaged table absent), 2 deselected (GPU/failure markers) |
| `make test-gpu` (GPU 0) | 2 passed |
| `make test-failure` | 2 passed |
| `make detector-check` | pass; audit parity max relative difference 5.9e-8 over 120 worlds |
| `make verify-dev` | 0 problems on controlled_cue_50pm, controlled_cue_25pm, task_driven_50pm (and pilot) |
| `make phy-check GPU=0` | delays PASS, Doppler PASS, fixture PASS; Aerial replay and NeuralMTI BLOCKED |
| `scripts/regress_history.sh` | 6 of 6 scripts ok; two explained diffs (`historical_regression.md`) |

Required-test coverage (file::test):

| Required case | Test |
|---|---|
| incorrect timestamps | `test_glrt_kernel::test_duplicate_timestamps_abstain`, `::test_nanoseconds_convert_to_the_same_score_and_wrong_units_do_not` |
| duplicate completion | `test_scheduler_ledger::test_completely_denied_look_still_completes_once` and the `duplicate_alarms` counter in `verify-dev` |
| stale source / source-hash mismatch | `test_integration_study::test_a_wrong_source_hash_is_reported_not_ignored` |
| partial masks | `test_glrt_kernel::test_blocked_sample_cannot_change_the_score`, `::test_matches_independent_regression_reference_on_irregular_masked_looks`, `::test_empty_and_short_masks_abstain_with_a_reason` |
| window rank | `test_glrt_kernel::test_zero_doppler_template_is_rank_deficient`, `::test_zero_doppler_bin_is_dropped_and_the_rest_are_usable` |
| warm-up / censoring | `test_integration_study::test_reference_scorer_censors_warmup_and_drops_events_cut_by_the_episode_end` |
| invalid token use | `test_glrt_kernel::test_replay_rejects_double_spend_and_episode_cap`, `::test_strict_order_denies_a_retroactive_slot_and_legacy_does_not_inflate` |
| inactive cue | `test_integration_study::test_an_inactive_cue_changes_nothing_and_an_active_one_places_looks` |
| repeated priors | `test_prior_sequential.py`, `test_prior_detector.py` |
| interrupted writes | `test_study_atomicity::test_run_write_is_atomic_and_resume_is_deterministic` |
| resume | `test_integration_study::test_resume_reuses_complete_worlds_and_recomputes_interrupted_or_stale_ones` |
| stale report numbers | `test_integration_study::test_report_numbers_go_stale_when_the_data_change`, `::test_verify_catches_a_tampered_summary` |
| seed hygiene | `test_integration_study::test_seed_plan_is_disjoint_from_every_excluded_range_and_config`, `::test_seed_collision_is_rejected` |
| aliasing fix | `test_integration_study::test_fallback_phase_is_random_per_world_shared_by_paired_arms_and_can_be_disabled`, `::test_aliasing_diagnostic_flags_a_locked_cadence_and_not_a_random_one` |

Independent recomputation is `verify_dev.verify_run` (separate reference scorer, alarm replay,
ledger and counter invariants, independent bootstrap with the point estimate exact).
