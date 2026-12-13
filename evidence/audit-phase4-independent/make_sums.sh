#!/usr/bin/env bash
# Write SHA256SUMS for every file in the audit directory except SHA256SUMS and replay_log.txt (host: hashing of the audit's own outputs only).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)/evidence/audit-phase4-independent"
find . -type f ! -name SHA256SUMS ! -name replay_log.txt -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS
wc -l SHA256SUMS
