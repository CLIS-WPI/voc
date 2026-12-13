#!/usr/bin/env bash
# Regenerate every computed audit output inside the project image (Compose project voc-glrt), from the audit worktree root:
#   bash evidence/audit-phase4-independent/run_all.sh
# git_lineage.csv is produced once by git_lineage.sh (git objects only) and is treated as a committed input here.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
R=evidence/audit-phase4-independent/run_audit.sh
for s in extract integrity contrasts selection mechanism diagnostics cost_fa pilot_check horizon_profile figure assemble env_record; do
  echo "== $s"; bash "$R" "$s.py"
done
