# Exact commands (Docker project `voc-glrt`, service `isac`, GPU 0 only; run from `/home/tanglab/Desktop/TheVOC-integration`)

Each `make` call prints project, service, image id, source sha and tree hash, and runs `docker compose -p voc-glrt -f compose.yaml -f compose.integration.yaml run --rm -T isac ...`.

```
make test-cpu; make test-gpu; make test-failure                 # before (at 771d8f83) and after
make p4 P4_ARGS="manifest"        # seed registry
make p4 P4_ARGS="baseline"        # historical recount
make p4 P4_ARGS="gen_audit"; make p4 P4_ARGS="gen_intensity"; make p4 P4_ARGS="gen_modes"
make p4 P4_ARGS="clock_trace"
make p4 P4_ARGS="pilot"           # falsification pilot, seeds 60500-60699
make p4 P4_ARGS="tune"            # tuning worlds 61000-61599, writes eval/comparison_lock.json
make p4 P4_ARGS="eval_final"      # one use, worlds 62000-62699
make p4 P4_ARGS="eval_secondary"  # worlds 64000-64399
make p4 P4_ARGS="recon"; make p4 P4_ARGS="report"; make p4 P4_ARGS="verify_replay"
make p4 P4_ARGS="hashes"
```

Replay from empty output: fresh `git clone` of the final source commit, four saved final records copied in as reference, `make p4 P4_ARGS="verify_replay"` (all four worlds identical; `eval/replay_check.json`). The temporary clone was removed afterwards.
