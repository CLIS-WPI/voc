#!/usr/bin/env bash
set -euo pipefail
python3 -m isaclab.cli --root "$(pwd)" verify --study-id "$1"
