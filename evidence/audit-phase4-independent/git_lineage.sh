#!/usr/bin/env bash
# Git-only lineage checks (no evidence data is read). Run from the audit worktree root:
#   bash evidence/audit-phase4-independent/git_lineage.sh > evidence/audit-phase4-independent/git_lineage.csv
set -u
SNAP=c90c6b8f4cac75d8b6f695593f29b3ec20b0b813
BASE=771d8f83c4fee9f8e1bf7acdd198164fbc29c559
LOCK=5a1588ea0d0bf1986e8d121cf4f3dc2dacb467a6
FINALC=06dd5f0df2ae90d903f614a022e3d16a47e76d5c
EV=evidence/phase4-20261213
q() { printf '"%s"' "${1//\"/\'}"; }
row() { printf '%s,%s,%s,%s\n' "$1" "$(q "$2")" "$3" "$(q "$4")"; }
echo "id,check,status,detail"
git cat-file -e "$SNAP^{commit}" 2>/dev/null && row G01 "snapshot commit resolves" PASS "$(git rev-parse "$SNAP")" || row G01 "snapshot commit resolves" FAIL "missing"
git merge-base --is-ancestor "$BASE" "$SNAP" && row G02 "snapshot descends from 771d8f83" PASS "$BASE is an ancestor" || row G02 "snapshot descends from 771d8f83" FAIL ""
git merge-base --is-ancestor "$LOCK" "$FINALC" && row G03 "lock commit 5a1588e precedes the commit holding the final results (06dd5f0)" PASS "ancestry verified; commit times $(git log -1 --format=%ci "$LOCK") and $(git log -1 --format=%ci "$FINALC")" || row G03 "lock commit ancestry" FAIL ""
SRC_DIFF=$(git diff --stat "$LOCK" "$FINALC" -- src configs scripts tests locks docker | tr '\n' ' ')
row G04 "source, configs, scripts, tests, locks and docker files unchanged between lock commit and results commit" "$([ -z "$SRC_DIFF" ] && echo PASS || echo FAIL)" "diff: ${SRC_DIFF:-none}"
T1=$(git rev-parse "$LOCK^{tree}":src); T2=$(git rev-parse 48fa994f19738ca9b7af3c4bf34c5abd33648b8c^{tree}:src); T3=$(git rev-parse "$FINALC^{tree}":src)
row G05 "src tree id at tuning-run commit 48fa994, lock commit and results commit" "$([ "$T1" = "$T2" ] && [ "$T1" = "$T3" ] && echo PASS || echo FAIL)" "$T2 / $T1 / $T3"
LATER=$(git diff --stat "$FINALC" "$SNAP" -- src | tr '\n' ' ')
row G06 "source changes after the results commit (reporting only expected)" INFO "${LATER:-none}"
for f in eval/comparison_lock.json eval/tuning_sensing.csv eval/tuning_fixed_jitter.csv eval/tuning_fixed_zero.csv eval/tuning_fixed_const100.csv eval/tuning_fixed_two_state.csv eval/tuning_age_jitter.csv protocol.md; do
  a=$(git rev-parse "$LOCK:$EV/$f" 2>/dev/null); b=$(git rev-parse "$SNAP:$EV/$f" 2>/dev/null)
  n=$(git log --format=%h "$LOCK..$SNAP" -- "$EV/$f" | tr '\n' ' ')
  row "G07_$(basename "$f")" "blob at lock commit equals blob at snapshot: $f" "$([ "$a" = "$b" ] && echo PASS || echo CHANGED)" "lock-commit blob ${a:0:12}, snapshot blob ${b:0:12}, later commits touching it: ${n:-none}"
done
FIRST=$(git log --diff-filter=A --format='%h %ci' -- "$EV/protocol.md" | tr '\n' ' ')
row G08 "protocol.md first added" INFO "$FIRST (the protocol file was added in the same commit as the lock; it did not exist before the tuning results)"
row G09 "commits 5a1588e and 06dd5f0 carry the same message; 06dd5f0 holds the final results" INFO "$(git log --format='%h %ci %s' "$LOCK" -1 | tr '\n' ' ') | $(git log --format='%h %ci %s' "$FINALC" -1 | tr '\n' ' ')"
row G10 "files first committed in the results commit 06dd5f0" INFO "$(git show --stat --format= "$FINALC" | tail -1)"
row G11 "Phase 3 calibration freeze commit (thresholds used by Phase 4)" INFO "$(git log --format='%h %ci %s' -n1 -- evidence/phase3-20261212/eval/calibration_freeze.json | tr '\n' ' ')"
row G12 "Phase 3 evidence directory unchanged between snapshot and its last Phase 3 commit" INFO "$(git diff --stat 771d8f8 "$SNAP" -- evidence/phase3-20261212 | tail -1)"
row G13 "tracked changes in the integration worktree after the snapshot" INFO "branch tip $(git rev-parse integration/voc-glrt-docker) (snapshot $SNAP)"
row G14 "full commit list 771d8f8..snapshot" INFO "$(git log --format='%h %ci %s' 771d8f8.."$SNAP" | tr '\n' '|')"
