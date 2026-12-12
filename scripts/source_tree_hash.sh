#!/bin/bash
# Hash of the mounted source the container is expected to execute.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
find src tests scripts configs -type f ! -path '*/__pycache__/*' -print0 \
  | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
