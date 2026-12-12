#!/usr/bin/env bash
set -euo pipefail
DEST="${1:-/tmp/isaclab-backup-$(date +%Y%m%dT%H%M%SZ)}"
mkdir -p "$DEST"
cp -a artifacts "$DEST/"
cp -a locks "$DEST/"
echo "$DEST"
