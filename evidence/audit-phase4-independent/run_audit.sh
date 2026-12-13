#!/usr/bin/env bash
# Run one audit stage inside the project image: bash evidence/audit-phase4-independent/run_audit.sh <script.py> [args]
# Start from the audit worktree root. ARTIFACTS_DIR defaults to the integration worktree's git-ignored artifacts
# (raw per-world ledgers of Phases 2-4); everything is mounted read-only.
set -euo pipefail
export ARTIFACTS_DIR="${ARTIFACTS_DIR:-$(cd .. && pwd)/TheVOC-integration/artifacts}"
export RAW_DIR="${RAW_DIR:-$ARTIFACTS_DIR/phase4-20261213}"
export INTEG_EVIDENCE_DIR="${INTEG_EVIDENCE_DIR:-$(cd .. && pwd)/TheVOC-integration/evidence/phase4-20261213}"
export AUDIT_SOURCE_SHA="$(git rev-parse HEAD)"
export AUDIT_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "${ISAC_IMAGE:-isaclab:1.0.0}")"
COMPOSE=(docker compose -p voc-glrt --project-directory . -f evidence/audit-phase4-independent/compose.audit.yaml run --rm -T audit)
if [[ "$1" == "-m" ]]; then exec "${COMPOSE[@]}" "$@"; fi          # e.g. -m pytest /audit_code/test_audit.py
exec "${COMPOSE[@]}" "/audit_code/$1" "${@:2}"
