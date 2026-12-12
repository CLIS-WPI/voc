#!/usr/bin/env bash
set -euo pipefail
# Default to offline execution.  The only network-enabled job is `fetch`.
if [[ "${1:-}" == "fetch" ]]; then
  exec python -m isaclab.cli --root "${ISAC_ROOT:-/workspace}" "$@"
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec python -m isaclab.cli --root "${ISAC_ROOT:-/workspace}" "$@"
