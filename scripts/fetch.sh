#!/usr/bin/env bash
set -euo pipefail
SOURCE="${1:-nvidia}"; RUNS="${2:-002,008}"
python3 -m isaclab.cli --root "$(pwd)" fetch --source "$SOURCE" --runs "$RUNS"
