#!/usr/bin/env bash
# test-guide-docs-pinned-paths.sh - Regression suite for issue #13897
#
# Guide's Document Maintenance phase had two structural blind spots that
# combined into a silent, indefinite stall on any repo that keeps its own
# machine-verified evidence records:
#
#   1. create_docs_pr() (Step 5) staged a FIXED file set
#      (`git add WORK_LOG.md WORK_PLAN.md README.md`). A repo that pins a
#      tracked file's content hash into a committed evidence record — CI
#      re-derives the hash and fails if it drifts — could never accept a docs
#      PR editing that file, so the first README-staleness edit authored a PR
#      whose CI could never pass.
#   2. Step 1's open-docs-PR skip was unconditional on that PR's
#      mergeability, so the red PR from (1) then suppressed the ENTIRE phase
#      for hours with nothing but a one-line "still open" echo — while
#      WORK_LOG.md/WORK_PLAN.md went stale behind it.
#
# The #13897 fix, verified here:
#   - guide.docsMaintenance.pinnedPaths (JSON array, default []) is read in
#     the same env > config > default shape as the poolPressure knobs (Step
#     4b); LOOM_GUIDE_DOCS_PINNED_PATHS is the test seam.
#   - The Step 5 verb (`loom-daemon guide create-docs-pr` since #15851) stages
#     the three fixed doc paths MINUS pinned ones, announces each skipped
#     pinned path loudly (naming the path and the repo's own regeneration
#     duty), and skips pinned archive paths too. A pinned-only diff stages
#     nothing and reaches the verb's "No document changes to commit." path
#     — no PR. This half is pinned by the verb's Rust tests
#     (loom-daemon/src/cli/guide_docs_pr_tests.rs); Tests 2 and 3 below say
#     which case went where.
#   - Step 1, on finding an open docs/guide-update* PR, reads its
#     mergeable/mergeStateStatus and prints a loud WARNING when it cannot
#     land (CONFLICTING/DIRTY/mergeable=false/UNSTABLE). The skip itself
#     stays unconditional — UNKNOWN, BLOCKED-but-mergeable, or a failed read
#     yield the plain skip, NEVER a second PR.
#
# Hermetic: no forge, no network, no gh calls that leave the machine. The
# Step 1 scenarios run the extracted block verbatim against a stub `gh` and a
# stub docs-guide-lock.sh, following test-guide-pool-pressure-defer.sh's awk
# pattern so the suite can never silently drift from the actual prompt text.
# The staging half has no prompt text left to extract: it is retired in place
# below with the tests that now prove each property.
#
# Usage:
#   ./.loom/scripts/tests/test-guide-docs-pinned-paths.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
# guide.md is shipped (installed at .claude/commands/loom/guide-documents.md), so
# resolve it the way each layout actually lays it out: the installed path
# first (consumer repos, and Loom's own dogfooded checkout), falling back
# to the defaults/ source-tree path (a bare source checkout with no
# .claude/commands/loom/ copy yet). See issue #6194 / #6241.
if [[ -f "$REPO_ROOT/.claude/commands/loom/guide-documents.md" ]]; then
    GUIDE_MD="$REPO_ROOT/.claude/commands/loom/guide-documents.md"
else
    GUIDE_MD="$REPO_ROOT/defaults/.claude/commands/loom/guide-documents.md"
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# Local assert_eq kept: takes (actual, expected, msg); shared assert_eq is (expected, actual, msg).
assert_eq() {
    local actual="$1" expected="$2" msg="$3"
    if [[ "$actual" == "$expected" ]]; then pass "$msg"; else fail "$msg (got '$actual', expected '$expected')"; fi
}

if [[ ! -f "$GUIDE_MD" ]]; then
    echo -e "${RED}FATAL${NC}: guide.md not found at $GUIDE_MD"
    exit 1
fi

if ! command -v jq >/dev/null 2>&1; then
    echo -e "${RED}FATAL${NC}: jq is required for this suite"
    exit 2
fi

# ---------------------------------------------------------------------------
# Test 1: guide.md defines and wires the #13897 fix (structure).
# ---------------------------------------------------------------------------
echo "Test 1: guide.md defines and wires the #13897 fix"

assert_grep 'guide\.docsMaintenance\.pinnedPaths' "$GUIDE_MD" \
    "the pinned set is documented where it is read: Step 5"
assert_grep 'LOOM_GUIDE_DOCS_PINNED_PATHS' "$GUIDE_MD" \
    "the LOOM_GUIDE_DOCS_PINNED_PATHS test seam is documented"
assert_doc_contains "$GUIDE_MD" 'loom-daemon guide create-docs-pr --docs-worktree "$DOCS_WT"' \
    "Step 5 stages through the verb (#15851)"
# The pre-#13897 hardcoded staging line must be gone entirely — a pinned path
# must never be reachable through a leftover literal `git add` list.
if grep -qF 'git -C "$DOCS_WT" add WORK_LOG.md WORK_PLAN.md README.md' "$GUIDE_MD"; then
    fail "(1) the hardcoded three-path git add line is still present (#13897 replaces it with pinned-aware staging)"
else
    pass "(1) the hardcoded three-path git add line is gone (staging is the verb's, pinned-aware)"
fi
retired "(1) the greps for docs_pinned_paths(), stage_docs_paths(), their jq default and the archive loop's pinned-path skip" \
    "the three fixed doc paths and the work_log/ archives are staged minus whatever guide.docsMaintenance.pinnedPaths lists, in the same env > config > default shape as the poolPressure knobs" \
    "both helpers and the archive loop are no longer text in guide.md; the pinned set is read and applied inside the Step 5 verb" \
    "pinned_paths_fail_safe_and_the_knobs_fall_back_to_their_defaults (the env > config > default resolution and its fail-safe shapes) and a_pinned_path_is_never_staged_and_its_edits_are_announced, both in loom-daemon/src/cli/guide_docs_pr_tests.rs"
# Step 1 wiring: mergeability read + WARNING + unconditional skip.
assert_grep 'OPEN_DOCS_PR_STATE=\$\("\$GH_READ" pr view "\$OPEN_DOCS_PR" --json mergeable,mergeStateStatus' "$GUIDE_MD" \
    "Step 1 reads the open docs PR's mergeable/mergeStateStatus"
assert_grep '\*CONFLICTING\*\|\*DIRTY\*' "$GUIDE_MD" \
    "the WARNING case matches CONFLICTING and DIRTY states"
assert_grep '\*UNSTABLE\*' "$GUIDE_MD" \
    "the WARNING case matches UNSTABLE (checks failing)"
assert_grep 'false/\*' "$GUIDE_MD" \
    "the WARNING case matches mergeable=false (GitHub boolean conflict)"
# Step 1's read goes through find_open_docs_pr() -- the one PAGED open-docs-PR
# check both Guide steps share (#15841), replacing the page-one-only
# `--limit 100` list read. #13897 only adds the state read on the PR it
# returns; Test 4 below executes this `if [ -n ... ]` skip block verbatim.
assert_grep '^if ! OPEN_DOCS_PR="\$\(find_open_docs_pr "\$GH_READ"\)"; then' "$GUIDE_MD" \
    "Step 1's open-docs-PR list check reads through find_open_docs_pr with \$GH_READ (race-suite compatibility)"

# ---------------------------------------------------------------------------
# Test 2 and Test 3 used to execute docs_pinned_paths() and stage_docs_paths()
# verbatim: the config fixtures (default, missing config, single and multiple
# entries, env override, a non-array failing safe) and the scratch-repo staging
# scenarios (pinned path excluded and announced, a pinned path with a space,
# the empty set, a pinned-only diff, a README-only diff on a pinned README,
# config-sourced pinning). Both functions are the Step 5 verb's since #15851.
# ---------------------------------------------------------------------------
echo ""
echo "Test 2: the pinned set is resolved and applied by the Step 5 verb (#15851)"
retired "Test 2: docs_pinned_paths(), executed against config fixtures" \
    "a missing .loom/config.json, an absent key, a single or several entries, the env override and a non-array value resolve to the documented pinned set, a non-array failing safe to empty" \
    "docs_pinned_paths() is no longer text in guide.md; the verb reads guide.docsMaintenance.pinnedPaths itself, with the same env > config > default precedence" \
    "pinned_paths_fail_safe_and_the_knobs_fall_back_to_their_defaults (guide_docs_pr_tests.rs), case for case, plus an_invalid_environment_override_is_an_error"
retired "Test 3: stage_docs_paths(), executed in a scratch repo (3a-3f)" \
    "a pinned path is never staged and its edits are announced; a pinned path containing a space excludes nothing; an empty set stages everything without a WARNING; a pinned-only diff and a README-only diff on a pinned README open no PR; config-sourced pinning reaches staging" \
    "stage_docs_paths() is no longer text in guide.md; staging is a step of the verb, which is pinned-aware or not at all" \
    "a_pinned_path_is_never_staged_and_its_edits_are_announced (3a, 3f), a_pinned_only_diff_stages_nothing_and_opens_no_pr (3d), a_readme_only_diff_on_a_pinned_readme_opens_no_pr (3e), an_empty_pinned_set_stages_all_three_without_a_warning (3c) and only_pattern_matching_archives_are_staged_and_a_pinned_archive_is_skipped (the archive half), all in loom-daemon/src/cli/guide_docs_pr_tests.rs and each run through the verb with real git"

# ---------------------------------------------------------------------------

# Test 4: Step 1's skip block, extracted verbatim and executed against a stub
# `gh` (mergeability fixtures) and a stub docs-guide-lock.sh.
# ---------------------------------------------------------------------------
echo ""
echo "Test 4: Step 1's mergeability-aware skip, executed"

# Extract the whole `if [ -n "$OPEN_DOCS_PR" ]; then ... fi` block: from the
# first line matching the open-PR guard through the next line that is exactly
# `fi` at column 0. The block contains no nested if/fi, so the first ^fi ends
# it.
STEP1_BLOCK="$(awk '/^if \[ -n "\$OPEN_DOCS_PR" \]; then$/{flag=1} flag{print} flag && /^fi$/{exit}' "$GUIDE_MD")"
if [[ -z "$STEP1_BLOCK" || "$STEP1_BLOCK" != *fi ]]; then
    echo -e "${RED}FATAL${NC}: could not extract Step 1's skip block from guide.md"
    exit 2
fi
# Sanity: the extracted block still skips unconditionally (release + return).
assert_contains "$STEP1_BLOCK" "docs-guide-lock.sh release" "(4) the skip block still releases the docs-guide lock"
assert_contains "$STEP1_BLOCK" "  return" "(4) the skip block still returns (skips the phase) in every branch"

STUB_DIR="$(mktemp -d)"
trap 'rm -rf "$STUB_DIR" 2>/dev/null || true' EXIT

# Stub gh: answers exactly the `pr view <n> --json mergeable,mergeStateStatus
# --jq FILTER` shape Step 1 issues, applying the REAL jq filter from the
# prompt's command line to $LOOM_TEST_PR_VIEW_JSON. LOOM_TEST_PR_VIEW_FAIL=1
# models a failed read (gh erroring).
cat > "$STUB_DIR/gh" <<'STUB'
#!/usr/bin/env bash
if [[ "$1" == "pr" && "$2" == "view" ]]; then
  if [[ "${LOOM_TEST_PR_VIEW_FAIL:-0}" == "1" ]]; then exit 3; fi
  shift 2
  filter=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --jq) filter="$2"; shift 2 ;;
      *) shift ;;
    esac
  done
  jq -r "$filter" <<<"${LOOM_TEST_PR_VIEW_JSON:?stub gh: LOOM_TEST_PR_VIEW_JSON not set}"
  exit 0
fi
echo "stub gh: unhandled args: $*" >&2
exit 3
STUB
chmod +x "$STUB_DIR/gh"

# Stub docs-guide-lock.sh: the block calls ./.loom/scripts/docs-guide-lock.sh
# relative to cwd, so the scratch cwd carries a stub that records releases.
RUN_DIR="$STUB_DIR/run"
mkdir -p "$RUN_DIR/.loom/scripts"
cat > "$RUN_DIR/.loom/scripts/docs-guide-lock.sh" <<'STUB'
#!/usr/bin/env bash
echo "release:$PWD" >> "${LOOM_TEST_LOCK_LOG:?stub lock: LOOM_TEST_LOCK_LOG not set}"
STUB
chmod +x "$RUN_DIR/.loom/scripts/docs-guide-lock.sh"

export LOOM_TEST_LOCK_LOG="$STUB_DIR/lock.log"
export PATH="$STUB_DIR:$PATH"
export GH_READ="gh"

# run_step1 <state-fixture-json|-> : eval the extracted block verbatim inside
# a function (it `return`s), with OPEN_DOCS_PR preset; captures the block's
# output and proves the phase was skipped (the post-eval line is unreachable
# while the return fires).
run_step1() {
    # Both "unused" locals are consumed by the eval'd Step 1 block below.
    # shellcheck disable=SC2034
    local OPEN_DOCS_PR="123" OPEN_DOCS_PR_STATE=""
    (
        cd "$RUN_DIR" || exit 1
        eval "$STEP1_BLOCK"
        echo "FELL_THROUGH_TO_PR_CREATION"
    )
}

: > "$LOOM_TEST_LOCK_LOG"

# 4a. GitHub conflict: mergeable=false, mergeStateStatus=DIRTY → WARNING
# naming the PR and the state, and still a skip.
export LOOM_TEST_PR_VIEW_JSON='{"mergeable": false, "mergeStateStatus": "DIRTY"}'
unset LOOM_TEST_PR_VIEW_FAIL
OUT="$(run_step1)"
assert_contains "$OUT" "WARNING" "(4a) mergeable=false/DIRTY emits the loud WARNING"
assert_contains "$OUT" "#123" "(4a) the WARNING names the PR number"
assert_contains "$OUT" "false/DIRTY" "(4a) the WARNING names the merge state"
assert_not_contains "$OUT" "FELL_THROUGH_TO_PR_CREATION" "(4a) the skip still happens (no path to a second PR)"
assert_eq "$(wc -l < "$LOOM_TEST_LOCK_LOG" | tr -d '[:space:]')" "1" "(4a) the lock was released exactly once"

# 4b. Gitea conflict: mergeable="CONFLICTING" (enum), no mergeStateStatus.
export LOOM_TEST_PR_VIEW_JSON='{"mergeable": "CONFLICTING", "mergeStateStatus": null}'
OUT="$(run_step1)"
assert_contains "$OUT" "WARNING" "(4b) Gitea mergeable=CONFLICTING emits the WARNING"
assert_not_contains "$OUT" "FELL_THROUGH_TO_PR_CREATION" "(4b) the skip still happens"

# 4c. Checks failing: mergeable=true, mergeStateStatus=UNSTABLE → WARNING.
export LOOM_TEST_PR_VIEW_JSON='{"mergeable": true, "mergeStateStatus": "UNSTABLE"}'
OUT="$(run_step1)"
assert_contains "$OUT" "WARNING" "(4c) UNSTABLE (checks failing) emits the WARNING"
assert_not_contains "$OUT" "FELL_THROUGH_TO_PR_CREATION" "(4c) the skip still happens"

# 4d. BLOCKED but mergeable (the normal awaiting-Judge-review state): plain
# one-line skip, NO warning.
export LOOM_TEST_PR_VIEW_JSON='{"mergeable": true, "mergeStateStatus": "BLOCKED"}'
OUT="$(run_step1)"
assert_contains "$OUT" "still open. Skipping document maintenance" "(4d) a mergeable BLOCKED PR gets the plain skip"
assert_not_contains "$OUT" "WARNING" "(4d) no WARNING for the normal review-gated state"
assert_not_contains "$OUT" "FELL_THROUGH_TO_PR_CREATION" "(4d) the skip still happens"

# 4e. UNKNOWN (GitHub computing mergeability asynchronously: null): plain
# skip, no warning, never a second PR.
export LOOM_TEST_PR_VIEW_JSON='{"mergeable": null, "mergeStateStatus": "CLEAN"}'
OUT="$(run_step1)"
assert_contains "$OUT" "still open. Skipping document maintenance" "(4e) an UNKNOWN reading yields the plain skip"
assert_not_contains "$OUT" "WARNING" "(4e) no WARNING on UNKNOWN data"
assert_not_contains "$OUT" "FELL_THROUGH_TO_PR_CREATION" "(4e) never 'go ahead and open a second PR'"

# 4f. Failed read (gh errors, state unreadable): plain skip, no warning.
export LOOM_TEST_PR_VIEW_JSON='{}'
export LOOM_TEST_PR_VIEW_FAIL=1
OUT="$(run_step1)"
assert_contains "$OUT" "still open. Skipping document maintenance" "(4f) a failed state read yields the plain skip"
assert_not_contains "$OUT" "WARNING" "(4f) no WARNING on a failed read"
assert_not_contains "$OUT" "FELL_THROUGH_TO_PR_CREATION" "(4f) the skip still happens — no second PR"
unset LOOM_TEST_PR_VIEW_FAIL

# ---------------------------------------------------------------------------
echo ""
if [[ "$TESTS_FAILED" -eq 0 ]]; then
    echo -e "${GREEN}All $TESTS_RUN tests passed${NC}"
    exit 0
else
    echo -e "${RED}$TESTS_FAILED of $TESTS_RUN tests failed${NC}"
    exit 1
fi
