#!/usr/bin/env bash
# test-install-verify-tree-links.sh - the installer reports a link checker that
# did not finish as a failure, never as dangling links (issue #17482).
#
# install-loom.sh Step 3 runs `verify-install.sh check-links` on the fresh
# install (_verify_installed_tree in scripts/install/manifest.sh) and used to
# report every non-zero status as "Some intra-repo links in installed files
# are dangling". On stock macOS bash 3.2.57 the checker crashed with SIGTRAP
# (exit 133) part-way through a large install (#17482); the installer called
# that dangling links and rolled the tree back, hiding the crash.
#
# Only exit 6 (EXIT_DANGLING_LINKS) is a link verdict. This suite drives
# _verify_installed_tree against a stub checker and pins:
#   1. Exit 0 reports success.
#   2. Exit 6 keeps the dangling-links message, with the checker's output
#      (#8270) still in the log.
#   3. Every other status tried, including explicit exits from 128 to 255,
#      reports "Link checker failed (exit N)" and preserves both streams.
#   4. The checker runs without --quiet, and `generate` before it is unchanged.
#   5. The status manifest.sh treats as the dangling-links verdict is the
#      EXIT_DANGLING_LINKS that verify-install.sh defines (it is mirrored as
#      a literal, since the installer cannot source that script).
#
# Source-tree-only by design (#6194): the subject is scripts/install/manifest.sh,
# which does not ship into an installed consumer repo as itself, so the suite
# SKIPs (exit 0) outside Loom's own checkout.
#
# Usage:
#   bash defaults/scripts/tests/test-install-verify-tree-links.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MANIFEST_SH="$REPO_ROOT/scripts/install/manifest.sh"
if [[ -f "$REPO_ROOT/.loom/scripts/verify-install.sh" ]]; then
    VERIFY_SCRIPT="$REPO_ROOT/.loom/scripts/verify-install.sh"
else
    VERIFY_SCRIPT="$REPO_ROOT/defaults/scripts/verify-install.sh"
fi

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

assert_eq() {
    local expected="$1" actual="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$expected" == "$actual" ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (expected '$expected', got '$actual')"
    fi
}

assert_contains() {
    local haystack="$1" needle="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" == *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (missing '$needle')"
        printf '%s\n' "$haystack" | sed 's/^/      /'
    fi
}

assert_not_contains() {
    local haystack="$1" needle="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" != *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (found unexpected '$needle')"
        printf '%s\n' "$haystack" | sed 's/^/      /'
    fi
}

if [[ ! -f "$MANIFEST_SH" ]]; then
    echo "SKIP: source-tree-only test, $MANIFEST_SH not found (not shipped into an installed repo)" >&2
    exit 0
fi
if [[ ! -f "$VERIFY_SCRIPT" ]]; then
    echo "SKIP: source-tree-only test, $VERIFY_SCRIPT not found" >&2
    exit 0
fi

FIXTURE_ROOT=""
cleanup() {
    if [[ -n "$FIXTURE_ROOT" ]]; then
        rm -rf -- "$FIXTURE_ROOT"
    fi
}
trap cleanup EXIT

FIXTURE_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/loom-vlinks-suite.XXXXXX") || exit 1
if [[ ! -d "$FIXTURE_ROOT" || ! -w "$FIXTURE_ROOT" || ! -x "$FIXTURE_ROOT" ]]; then
    printf 'ERROR: could not allocate the fixture root directory (%s)\n' "${TMPDIR:-/tmp}" >&2
    exit 1
fi

allocate_fixture() {
    local template="$FIXTURE_ROOT/$1.XXXXXX" dir
    if ! dir=$(mktemp -d "$template") || [[ ! -d "$dir" || ! -w "$dir" || ! -x "$dir" ]]; then
        printf 'ERROR: could not allocate fixture directory (%s)\n' "$template" >&2
        return 1
    fi
    printf '%s\n' "$dir"
}

# The install-loom.sh reporters _verify_installed_tree reports through, as
# test-dry-run-preview-manifest.sh stubs them: they still echo, so the text
# under test can be inspected. error() aborts like the real one does.
info()    { echo "info: $*"; }
success() { echo "success: $*"; }
warning() { echo "warning: $*"; }
error()   { echo "error: $*" >&2; exit 1; }
# shellcheck disable=SC1090
source "$MANIFEST_SH"

# run_verify <status>: _verify_installed_tree on a tree whose installed checker
# exits with <status>. RC and OUT hold the step's exit status and merged
# output; CALLS names the file the checker logged its command lines to.
run_verify() {
    local tree
    tree=$(allocate_fixture loom-vlinks) || exit 1
    CALLS="$tree/calls"
    : > "$CALLS"
    mkdir -p "$tree/.loom/scripts"
    # The stub checker: logs how it was invoked, talks on both streams like the
    # real one (#8270: the dangling list on stderr, a crash on stderr too),
    # and exits as told. `generate` succeeds quietly, as it normally does.
    cat > "$tree/.loom/scripts/verify-install.sh" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$VLINKS_CALLS"
if [[ "${1:-}" == "generate" ]]; then
    exit 0
fi
echo "checker stdout: the checker spoke on stdout"
echo "checker stderr: malloc: *** error for object 0x1: pointer being freed was not allocated" >&2
exit "$VLINKS_RC"
EOF
    chmod +x "$tree/.loom/scripts/verify-install.sh"
    OUT=$(cd "$tree" && VLINKS_RC="$1" VLINKS_CALLS="$CALLS" _verify_installed_tree 2>&1)
    RC=$?
}

THE_DANGLING_MESSAGE="error: Some intra-repo links in installed files are dangling (listed above, as '<installed file> -> <unresolvable target>'). Re-run with LOOM_INSTALL_KEEP_WORKTREE=1 to keep the install worktree for inspection."

# ---------------------------------------------------------------------------
echo "checker exit 0: the step passes"
run_verify 0
assert_eq "0" "$RC" "the step exits 0"
assert_contains "$OUT" "info: Generating installation manifest..." "generate is still announced"
assert_contains "$OUT" "success: Installation manifest generated (.loom/manifest.json)" "generate is still reported as a success"
assert_contains "$OUT" "info: Checking intra-repo links in installed files..." "the link check is still announced"
assert_contains "$OUT" "success: All intra-repo links resolve" "the clean result is reported as a success"
assert_not_contains "$OUT" "error:" "nothing is reported as an error"
assert_eq "generate --quiet
check-links" "$(cat "$CALLS")" "generate runs with --quiet, check-links without it"
echo ""

# ---------------------------------------------------------------------------
echo "checker exit 6: the dangling-links verdict keeps its message"
run_verify 6
assert_eq "1" "$RC" "the step fails"
assert_contains "$OUT" "$THE_DANGLING_MESSAGE" "the dangling-links message is unchanged"
assert_contains "$OUT" "checker stderr:" "the checker's own list (#8270) is still in the log"
assert_not_contains "$OUT" "Link checker failed" "a dangling-links verdict is not reported as a checker failure"
assert_not_contains "$OUT" "All intra-repo links resolve" "no success is reported"
echo ""

# ---------------------------------------------------------------------------
echo "any other checker exit: a failure to check, not a verdict on the links"
# A checker can explicitly return even the values shells use for signals.
for status in 1 2 3 4 5 7 42 128 130 133 255; do
    run_verify "$status"
    assert_eq "1" "$RC" "exit $status: the step fails"
    assert_contains "$OUT" "error: Link checker failed (exit $status):" "exit $status: named as a checker failure with its status"
    assert_not_contains "$OUT" "dangling" "exit $status: no claim that any link is dangling"
    assert_not_contains "$OUT" "All intra-repo links resolve" "exit $status: no success is reported"
    assert_contains "$OUT" "checker stdout:" "exit $status: the checker's stdout is still in the log"
    assert_contains "$OUT" "checker stderr:" "exit $status: the checker's stderr is still in the log"
    assert_contains "$OUT" "LOOM_INSTALL_KEEP_WORKTREE=1" "exit $status: still says how to keep the tree for inspection"
    assert_not_contains "$OUT" "killed by signal" "exit $status: the checker explicitly exited"
    assert_eq "generate --quiet
check-links" "$(cat "$CALLS")" "exit $status: the checker was called the same way"
done
echo ""

# ---------------------------------------------------------------------------
echo "the verdict status in manifest.sh is verify-install.sh's EXIT_DANGLING_LINKS"
verify_exit=$(sed -n 's/^EXIT_DANGLING_LINKS=\([0-9]\{1,\}\)$/\1/p' "$VERIFY_SCRIPT")
manifest_exit=$(awk -F' -eq ' '/links_status" -eq [1-9]/ { print $2; exit }' "$MANIFEST_SH" | tr -dc '0-9')
assert_eq "6" "$verify_exit" "verify-install.sh defines EXIT_DANGLING_LINKS as 6"
assert_eq "$verify_exit" "$manifest_exit" "manifest.sh treats exactly that status as the dangling-links verdict"
echo ""

# ---------------------------------------------------------------------------
echo "==============================="
echo "Tests run:    $TESTS_RUN"
echo -e "Tests passed: ${GREEN}$TESTS_PASSED${NC}"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "Tests failed: ${RED}$TESTS_FAILED${NC}"
    exit 1
fi
echo "All tests passed."
exit 0
