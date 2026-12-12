#!/usr/bin/env bash
set -euo pipefail
python3 -m isaclab.cli --root "$(pwd)" reproduce --run-id "$1"
