#!/bin/bash
# Re-run the historical recovery checks inside the VOC container and diff their
# outputs against the committed evidence. Host side: Docker, cp and diff only.
#   usage: scripts/regress_history.sh [script ...]
set -euo pipefail
cd "$(dirname "$0")/.."
# Always recompute provenance. Never trust values inherited from the caller.
export COMPOSE_PROJECT_NAME="voc-glrt"
export ISAC_IMAGE="${IMAGE:-isaclab:1.0.0}"
export ISAC_SOURCE_SHA="$(git rev-parse HEAD)"
export ISAC_TREE_HASH="$(bash scripts/source_tree_hash.sh)"
export ISAC_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$ISAC_IMAGE")"
export HIST_STUDY_DIR="${HIST_STUDY_DIR:-$(cd .. && pwd)/TheVOC/artifacts/study-0ba4f0ea665f4eb300d1}"
test -d "$HIST_STUDY_DIR" || { echo "frozen study not found: $HIST_STUDY_DIR"; exit 2; }

stamp="$(date +%Y%m%dT%H%M%S)"
export REGRESS_OUT="$PWD/artifacts/regress/$stamp/recovery-20261212"
mkdir -p "$PWD/artifacts/study-0ba4f0ea665f4eb300d1" "$(dirname "$REGRESS_OUT")"
cp -a evidence/recovery-20261212 "$REGRESS_OUT"

scripts=("$@")
[ ${#scripts[@]} -gt 0 ] || scripts=(historical_reconciliation manipulation_checks \
  scheduler_semantics production_manipulation negative_value_analysis detector_mask_analysis)

C="docker compose -f compose.yaml -f compose.integration.yaml -f compose.regress.yaml"
for s in "${scripts[@]}"; do
  echo "== $s  (image=$ISAC_IMAGE id=$ISAC_IMAGE_ID sha=$ISAC_SOURCE_SHA)"
  start=$(date +%s)
  $C run --rm -T --entrypoint python isac "/workspace/scripts/$s.py" > "$REGRESS_OUT/../$s.log" 2>&1 \
    && echo "ok $s $(( $(date +%s) - start ))s" || { echo "FAILED $s"; tail -20 "$REGRESS_OUT/../$s.log"; }
done

echo "== diff of regenerated outputs against committed evidence (names only)"
diff -rq evidence/recovery-20261212 "$REGRESS_OUT" | tee "$REGRESS_OUT/../diff.txt" || true
echo "scratch: $REGRESS_OUT"
