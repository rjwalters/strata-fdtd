#!/usr/bin/env bash
# test-gitignore-guard.sh - Unit tests for the gitignore-guard block in
# scripts/install-loom.sh (issue #3326).
#
# The guard runs after install metadata has been written and checks that
# none of the just-installed .loom/scripts/lib/*.sh files are matched by
# a .gitignore rule. When any are matched, the guard must:
#
#   1. Decide with plain `git check-ignore` (no `-v`: a path re-included by a
#      `!` negation rule is also printed under `-v`, see #17481), then use
#      `git check-ignore -v` to print the offending file along with the
#      originating `<gitignore-file>:<line>:<pattern>` triple.
#   2. Emit a context-aware "Suggested fix" message:
#        - unanchored single-segment dir (e.g. `lib/`) -> anchor it (`/lib/`)
#        - .loom-shaped pattern (e.g. `.loom/`, `.loom*`) -> remove it
#        - anything else -> generic "remove or narrow" guidance
#   3. Exit non-zero so the installer refuses to proceed.
#
# Test strategy: create a temp git repo, drop the relevant fake files,
# write a .gitignore with the pattern under test, then run *only* the
# guard block (extracted from install-loom.sh via sed) against the temp
# repo. Assert on stderr content and the resulting exit code.
#
# Source-tree-only by design (#6194): scripts/install-loom.sh lives at the
# repo root, not under defaults/, so it is never shipped into an installed
# consumer repo. This suite SKIPs (exit 0) rather than errors when run
# outside Loom's own checkout.
#
# Usage:
#   bash .loom/scripts/tests/test-gitignore-guard.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
INSTALL_SCRIPT="$REPO_ROOT/scripts/install-loom.sh"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

assert_contains() {
    local haystack="$1"
    local needle="$2"
    local msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" == *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg"
        echo "    Looking for: '$needle'"
        echo "    In output:"
        echo "$haystack" | sed 's/^/      /'
    fi
}

assert_not_contains() {
    local haystack="$1"
    local needle="$2"
    local msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" != *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg"
        echo "    Not expected: '$needle'"
        echo "    In output:"
        echo "$haystack" | sed 's/^/      /'
    fi
}

assert_nonzero_exit() {
    local actual="$1"
    local msg="$2"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$actual" -ne 0 ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg (exit=$actual)"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (expected non-zero, got $actual)"
    fi
}

if [[ ! -f "$INSTALL_SCRIPT" ]]; then
    echo "SKIP: source-tree-only test, $INSTALL_SCRIPT not found (not shipped into an installed repo)" >&2
    exit 0
fi

# Build a runnable harness once: helper functions + the gitignore-guard
# block, extracted verbatim from install-loom.sh so the test exercises the
# real production code path (not a re-implementation).
HARNESS_FILE=$(mktemp /tmp/loom-gitignore-guard-harness.XXXXXX.sh)
trap 'rm -f "$HARNESS_FILE"' EXIT

# Extract the guard block (the conditional starting at the lib-dir check).
# Markers: `if [[ -d ".loom/scripts/lib" ]]; then` ... matching `fi` (we
# capture until the line that reads `success "lib/*.sh files are not
# gitignored"` followed by `echo ""` and `fi`).
GUARD_BLOCK=$(awk '
    /^if \[\[ -d "\.loom\/scripts\/lib" \]\]; then$/ { capture=1 }
    capture { print }
    capture && /^fi$/ { exit }
' "$INSTALL_SCRIPT")

if [[ -z "$GUARD_BLOCK" ]]; then
    echo "ERROR: could not extract gitignore-guard block from $INSTALL_SCRIPT" >&2
    exit 1
fi

cat >"$HARNESS_FILE" <<'PROLOGUE'
#!/usr/bin/env bash
# Same shell flags as install-loom.sh, so an errexit regression in the block
# is caught here.
set -euo pipefail
# Stub helpers so the extracted block runs standalone.
RED=''; GREEN=''; BLUE=''; YELLOW=''; CYAN=''; NC=''
error() { echo "Error: $*" >&2; exit 1; }
info()    { echo "$*"; }
success() { echo "$*"; }
warning() { echo "Warning: $*" >&2; }
PROLOGUE

printf '%s\n' "$GUARD_BLOCK" >>"$HARNESS_FILE"

# Helper: run the harness inside a fresh git repo and capture stderr + exit.
# Optional $2: a command run afterwards in the same repo; its output is
# prefixed with `__POST__ ` (used to check what `git add -A` really stages).
# Optional $3: basename of the second lib file.
run_guard_in_repo() {
    local gitignore_content="$1"
    local post_cmd="${2:-}"
    local second_lib_name="${3:-forge-helpers.sh}"
    local tmp
    tmp=$(mktemp -d /tmp/loom-gitignore-guard-test.XXXXXX)
    (
        cd "$tmp" || exit 1
        git init -q .
        git config user.email "test@example.com"
        git config user.name "Test"
        git config core.quotePath true
        mkdir -p .loom/scripts/lib
        : > .loom/scripts/lib/classify-error.sh
        : > ".loom/scripts/lib/$second_lib_name"
        printf '%s\n' "$gitignore_content" > .gitignore
        bash "$HARNESS_FILE" 2>&1
        echo "__EXIT__=$?"
        if [[ -n "$post_cmd" ]]; then
            eval "$post_cmd" 2>&1 | sed 's/^/__POST__ /'
        fi
    )
    rm -rf "$tmp"
}

# ---------------------------------------------------------------------------
# Case 1: unanchored single-segment dir `lib/` should suggest `/lib/`.
# ---------------------------------------------------------------------------
echo "Case 1: unanchored 'lib/' -> anchor suggestion"
OUTPUT=$(run_guard_in_repo $'# pad line 1\nlib/\n')
EXIT_CODE=$(printf '%s' "$OUTPUT" | grep -oE '__EXIT__=[0-9]+' | tail -1 | cut -d= -f2)
OUTPUT_CLEAN=$(printf '%s' "$OUTPUT" | grep -v '^__EXIT__=')

assert_contains "$OUTPUT_CLEAN" ".loom/scripts/lib/classify-error.sh" "Case 1: lists offending file"
assert_contains "$OUTPUT_CLEAN" ".gitignore:2 pattern 'lib/'" "Case 1: shows gitignore:line pattern"
assert_contains "$OUTPUT_CLEAN" "Suggested fix: anchor the pattern" "Case 1: suggests anchoring"
assert_contains "$OUTPUT_CLEAN" "Change line 2 of .gitignore from:  lib/" "Case 1: shows before line"
assert_contains "$OUTPUT_CLEAN" "/lib/" "Case 1: shows after pattern with leading slash"
assert_nonzero_exit "$EXIT_CODE" "Case 1: exits non-zero"
echo ""

# ---------------------------------------------------------------------------
# Case 2: `.loom/` pattern -> suggest deletion, not anchoring.
# ---------------------------------------------------------------------------
echo "Case 2: '.loom/' -> remove suggestion"
OUTPUT=$(run_guard_in_repo $'.loom/\n')
EXIT_CODE=$(printf '%s' "$OUTPUT" | grep -oE '__EXIT__=[0-9]+' | tail -1 | cut -d= -f2)
OUTPUT_CLEAN=$(printf '%s' "$OUTPUT" | grep -v '^__EXIT__=')

assert_contains "$OUTPUT_CLEAN" ".gitignore:1 pattern '.loom/'" "Case 2: shows gitignore:line pattern"
assert_contains "$OUTPUT_CLEAN" "Suggested fix: remove this pattern" "Case 2: suggests removal"
assert_contains "$OUTPUT_CLEAN" "Loom's working directory" "Case 2: explains why removal is needed"
# Must NOT suggest anchoring `.loom/` to `/.loom/` — that would still hide files.
if [[ "$OUTPUT_CLEAN" == *"anchor the pattern"* ]]; then
    echo -e "  ${RED}FAIL${NC}: Case 2: should not suggest anchoring for .loom/"
    TESTS_FAILED=$((TESTS_FAILED + 1))
else
    echo -e "  ${GREEN}PASS${NC}: Case 2: does not suggest anchoring for .loom/"
    TESTS_PASSED=$((TESTS_PASSED + 1))
fi
TESTS_RUN=$((TESTS_RUN + 1))
assert_nonzero_exit "$EXIT_CODE" "Case 2: exits non-zero"
echo ""

# ---------------------------------------------------------------------------
# Case 3: exotic pattern (e.g. `**/lib/`) -> generic remove/narrow guidance.
# ---------------------------------------------------------------------------
echo "Case 3: exotic '**/lib/' -> generic suggestion"
OUTPUT=$(run_guard_in_repo $'**/lib/\n')
EXIT_CODE=$(printf '%s' "$OUTPUT" | grep -oE '__EXIT__=[0-9]+' | tail -1 | cut -d= -f2)
OUTPUT_CLEAN=$(printf '%s' "$OUTPUT" | grep -v '^__EXIT__=')

assert_contains "$OUTPUT_CLEAN" "pattern '**/lib/'" "Case 3: shows pattern in match line"
assert_contains "$OUTPUT_CLEAN" "Suggested fix: remove or narrow the pattern '**/lib/'" "Case 3: generic narrow guidance"
assert_nonzero_exit "$EXIT_CODE" "Case 3: exits non-zero"
echo ""

# ---------------------------------------------------------------------------
# Case 4: no offending pattern -> success path, exit 0.
# ---------------------------------------------------------------------------
echo "Case 4: benign .gitignore -> success path"
OUTPUT=$(run_guard_in_repo $'# nothing to see here\nbuild/\n')
EXIT_CODE=$(printf '%s' "$OUTPUT" | grep -oE '__EXIT__=[0-9]+' | tail -1 | cut -d= -f2)
OUTPUT_CLEAN=$(printf '%s' "$OUTPUT" | grep -v '^__EXIT__=')

assert_contains "$OUTPUT_CLEAN" "lib/*.sh files are not gitignored" "Case 4: success message printed"
TESTS_RUN=$((TESTS_RUN + 1))
if [[ "$EXIT_CODE" == "0" ]]; then
    echo -e "  ${GREEN}PASS${NC}: Case 4: exits 0 when no conflict"
    TESTS_PASSED=$((TESTS_PASSED + 1))
else
    echo -e "  ${RED}FAIL${NC}: Case 4: expected exit 0, got $EXIT_CODE"
    TESTS_FAILED=$((TESTS_FAILED + 1))
fi
echo ""

# ---------------------------------------------------------------------------
# Case 5: multiple lib files matched -> each is listed with its triple.
# ---------------------------------------------------------------------------
echo "Case 5: multiple matched lib files all listed"
OUTPUT=$(run_guard_in_repo $'# pad\nlib/\n')
OUTPUT_CLEAN=$(printf '%s' "$OUTPUT" | grep -v '^__EXIT__=')

assert_contains "$OUTPUT_CLEAN" "classify-error.sh" "Case 5: first lib file listed"
assert_contains "$OUTPUT_CLEAN" "forge-helpers.sh" "Case 5: second lib file listed"
echo ""

# ---------------------------------------------------------------------------
# Case 6 (#17481): `lib/` plus `!` negation rules that re-include Loom's lib
# files. `git check-ignore -v` still prints the re-included paths (last
# matching pattern is the `!` rule), but they are not ignored: the guard must
# pass and `git add -A` must stage them.
# ---------------------------------------------------------------------------
echo "Case 6: negation re-include -> success path"
OUTPUT=$(run_guard_in_repo $'lib/\n!.loom/scripts/lib/\n!.loom/scripts/lib/*.sh\n' 'git add -A && git ls-files .loom/scripts/lib')
EXIT_CODE=$(printf '%s' "$OUTPUT" | grep -oE '__EXIT__=[0-9]+' | tail -1 | cut -d= -f2)
OUTPUT_CLEAN=$(printf '%s' "$OUTPUT" | grep -v -e '^__EXIT__=' -e '^__POST__ ')
POST_OUTPUT=$(printf '%s' "$OUTPUT" | grep '^__POST__ ')

assert_contains "$OUTPUT_CLEAN" $'\nlib/*.sh files are not gitignored' "Case 6: success message printed"
assert_not_contains "$OUTPUT_CLEAN" "gitignored —" "Case 6: no gitignored error"
TESTS_RUN=$((TESTS_RUN + 1))
if [[ "$EXIT_CODE" == "0" ]]; then
    echo -e "  ${GREEN}PASS${NC}: Case 6: exits 0 when negation re-includes lib files"
    TESTS_PASSED=$((TESTS_PASSED + 1))
else
    echo -e "  ${RED}FAIL${NC}: Case 6: expected exit 0, got $EXIT_CODE"
    TESTS_FAILED=$((TESTS_FAILED + 1))
fi
assert_contains "$POST_OUTPUT" "__POST__ .loom/scripts/lib/classify-error.sh" "Case 6: git add -A stages re-included classify-error.sh"
assert_contains "$POST_OUTPUT" "__POST__ .loom/scripts/lib/forge-helpers.sh" "Case 6: git add -A stages re-included forge-helpers.sh"
echo ""

# ---------------------------------------------------------------------------
# Case 7 (#17481): mixed. `*.sh` ignores every lib file except the one a `!`
# rule re-includes. Git quotes the ignored filename, and the guard must still
# report it with its rule and suggest fixing that rule.
# ---------------------------------------------------------------------------
echo "Case 7: mixed ignore + negation -> Git-quoted ignored file reported"
OUTPUT=$(run_guard_in_repo $'# pad\n*.sh\n!.loom/scripts/lib/classify-error.sh\n' \
    'git add -A && git ls-files .loom/scripts/lib' 'café.sh')
EXIT_CODE=$(printf '%s' "$OUTPUT" | grep -oE '__EXIT__=[0-9]+' | tail -1 | cut -d= -f2)
OUTPUT_CLEAN=$(printf '%s' "$OUTPUT" | grep -v -e '^__EXIT__=' -e '^__POST__ ')
POST_OUTPUT=$(printf '%s' "$OUTPUT" | grep '^__POST__ ')

QUOTED_PATH='".loom/scripts/lib/caf\303\251.sh"'
assert_contains "$OUTPUT_CLEAN" "$QUOTED_PATH" "Case 7: lists Git-quoted ignored file"
assert_contains "$OUTPUT_CLEAN" ".gitignore:2 pattern '*.sh'" "Case 7: shows gitignore:line pattern"
assert_contains "$OUTPUT_CLEAN" "Suggested fix: remove or narrow the pattern '*.sh' at .gitignore:2." "Case 7: generic narrow guidance"
assert_not_contains "$OUTPUT_CLEAN" "classify-error.sh" "Case 7: re-included file not reported"
assert_not_contains "$OUTPUT_CLEAN" "pattern '!." "Case 7: never names a '!' pattern"
assert_contains "$POST_OUTPUT" "__POST__ .loom/scripts/lib/classify-error.sh" "Case 7: fixture is mixed (git add -A stages classify-error.sh)"
assert_not_contains "$POST_OUTPUT" "__POST__ $QUOTED_PATH" "Case 7: fixture is mixed (git add -A skips café.sh)"
assert_nonzero_exit "$EXIT_CODE" "Case 7: exits non-zero"
echo ""

# --- Summary ---
echo "Tests run: $TESTS_RUN, Passed: $TESTS_PASSED, Failed: $TESTS_FAILED"

if [[ $TESTS_FAILED -gt 0 ]]; then
    exit 1
fi
