#!/bin/bash
# Inventory only. Does not delete.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
echo "cleanup preview for $root"
echo "pycache:"
find . -type d -name __pycache__ -not -path './.git/*' -printf '%p\n' 2>/dev/null || true
echo "byte counts of disposable candidates:"
du -sh artifacts/smoke artifacts/tmp .pytest_cache 2>/dev/null || true
echo "skipped: historical evidence, Docker images, vendor wheels, other worktrees, untracked user files"
echo "deletion: none"
