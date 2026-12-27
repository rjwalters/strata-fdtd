#!/usr/bin/env bash
# test-guide-post-stage-hook.sh - Regression test for issue #13892
# (Guide docs tick's fixed staging set cannot satisfy a consuming repo's CI
# integrity check on a staged file).
#
# Drives the prompt's OWN Step 5 — since #15851 the verb
# `loom-daemon guide create-docs-pr` — against a throwaway git repo, a stub
# gh and a stub docs-guide-lock.sh. Verifies the post-stage hook:
#   1. no hook present -> staging is exactly the fixed set (behaviour
#      identical to a repo without the hook);
#   2. hook that creates a file and prints it -> staged by exact path;
#   3. hook that modifies a tracked file and prints it -> staged;
#   4. hook that writes a file but prints NOTHING -> the file is NOT staged
#      (nothing unprinted is swept in);
#   5. blank lines among the printed paths are ignored;
#   6. hook runs with cwd = $DOCS_WT and $DOCS_WT exported;
#   7. hook that exits non-zero -> fail-closed: non-zero exit, staged diff
#      discarded, lock released;
#   8. hook that exists but is not an executable regular file -> fail-closed;
#   9. hook that prints an absolute path -> fail-closed, not staged;
#  10. hook that prints a `..` path -> fail-closed, nothing outside staged;
#  11. hook that prints a path that cannot be staged -> fail-closed;
#  12. invalid pressure overrides release the real docs-guide lock.
#
# #15851 moved the block this suite used to extract from guide.md into the
# verb. The eleven cases and their fixtures are unchanged; what changed is
# how the result is read. The verb stages, commits and opens the PR in one
# command, so "what was staged" is the file list of the commit it makes,
# read back from the throwaway clone. Assertions about the OLD block's
# source text that cannot hold for a binary are retired in place with
# `retired()`, each naming the test that now proves the property
# (loom-daemon/src/cli/guide_docs_pr_tests.rs, the `a_hook_*` cases).
#
# Needs a BUILT loom-daemon (lib/require-daemon-bin.sh): wired in the
# "Native Port Suites" CI job. FAILS, never skips, without a binary.
# Hermetic apart from that binary: no forge or network.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# shellcheck source=lib/assert.sh
source "$SCRIPT_DIR/lib/assert.sh"
# shellcheck source=lib/require-daemon-bin.sh
source "$SCRIPT_DIR/lib/require-daemon-bin.sh"
# shellcheck source=lib/guide-docs-pr-fixture.sh
source "$SCRIPT_DIR/lib/guide-docs-pr-fixture.sh"
loom_test_guide_docs_pr_daemon "$SCRIPTS_DIR"

SANDBOX="$(mktemp -d)"
trap 'rm -rf "$SANDBOX"' EXIT

guide_docs_pr_fixture "$SANDBOX"
DOCS_WT="$GDP_WT"
export DOCS_WT

# Re-arm one tick's worth of state, as docs-worktree.sh does on the reused
# slot: back on the base commit, untracked files swept, the sentinel kept,
# then a dirty WORK_LOG.md and an empty call log. The verb stages the fixed
# set itself, so unlike the extracted block nothing is added by hand first.
rearm() {
    git -C "$DOCS_WT" reset --hard --quiet "$(base_commit)"
    git -C "$DOCS_WT" clean -qfd -e .loom-managed
    # A successful tick pushes the docs branch; drop it so the next one can.
    git -C "$GDP_SANDBOX/origin.git" update-ref -d "refs/heads/$GDP_BRANCH"
    printf '# Work Log\n\n### 2026-10-01\n\n- **PR #9**: recent\n\n- **PR #10**: newer\n' > "$DOCS_WT/WORK_LOG.md"
    : > "$GDP_CALLS"
}
base_commit() { git -C "$DOCS_WT" rev-list --max-parents=0 HEAD; }
# What the tick staged: the file list of the commit the verb made, in byte
# order (git's own), comma-joined. Empty when no commit was made.
staged() { git -C "$DOCS_WT" diff --name-only "$(base_commit)" HEAD 2>/dev/null | paste -sd, -; }
index_clean() { git -C "$DOCS_WT" diff --cached --quiet && git -C "$DOCS_WT" diff --quiet && echo yes || echo no; }
# How many times the stub lock script was asked to release.
releases() { grep -c '^lock:release' "$GDP_CALLS"; }

echo "Test 1: no hook present -> fixed staging set, the lock goes at the end"
rearm
guide_docs_pr_run
assert_eq "0" "$GDP_RC" "no hook: the tick succeeds"
assert_eq "WORK_LOG.md" "$(staged)" "no hook: exactly the fixed set's changed file is committed"
assert_eq "1" "$(releases)" "no hook: the lock is released once, by the verb's exit"
assert_not_contains "$GDP_OUT" 'docs-post-stage' "no hook: nothing about the hook is printed"
retired "Test 1's 'the lock is never released by this path' (#13892)" \
    "a tick that does not reach gh pr create must not leave the docs-guide lock held" \
    "the extracted block never owned the lock; the verb releases it on every exit, so a path that used to release nothing now releases exactly once" \
    "the assertion above (one release), and a_failed_push_is_an_error_and_releases_the_lock in guide_docs_pr_tests.rs"

echo "Test 2: hook creates a file and prints it -> staged by exact path"
rearm
guide_docs_pr_hook "printf '{\"hashes\": {}}' > envelope.json
echo envelope.json"
guide_docs_pr_run
assert_eq "0" "$GDP_RC" "hook writing a printed file succeeds"
assert_eq "WORK_LOG.md,envelope.json" "$(staged)" "the printed file is committed alongside the fixed set"

echo "Test 3: hook modifies a tracked file and prints it -> staged"
rearm
guide_docs_pr_hook "echo refreshed >> README.md
echo README.md"
guide_docs_pr_run
assert_eq "0" "$GDP_RC" "hook modifying a tracked file succeeds"
assert_eq "README.md,WORK_LOG.md" "$(staged)" "the modified tracked file is committed"

echo "Test 4: hook writes a file but prints nothing -> NOT staged"
rearm
guide_docs_pr_hook "printf '{\"hashes\": {}}' > envelope.json"
guide_docs_pr_run
assert_eq "0" "$GDP_RC" "silent hook succeeds (exit 0, no paths)"
assert_eq "WORK_LOG.md" "$(staged)" "an unprinted file is never swept in"

echo "Test 5: blank lines among printed paths are ignored"
rearm
guide_docs_pr_hook "printf '{\"hashes\": {}}' > envelope.json
echo \"\"
echo envelope.json
echo \"\""
guide_docs_pr_run
assert_eq "0" "$GDP_RC" "blank lines do not fail the staging loop"
assert_eq "WORK_LOG.md,envelope.json" "$(staged)" "the real path still lands"

echo "Test 6: hook runs with cwd = \$DOCS_WT and \$DOCS_WT exported"
ln -s "$GDP_WT" "$GDP_ROOT/docs" || exit 1
for worktree in "$GDP_WT" docs; do
    rearm
    guide_docs_pr_hook '[[ "$DOCS_WT" == "$(pwd -P)" && "$PWD" == "$DOCS_WT" && -f "$DOCS_WT/.git" ]] || exit 7
printf "{\"ok\": true}" > contract.json
echo contract.json'
    guide_docs_pr_run "$worktree"
    assert_eq "0" "$GDP_RC" "hook sees its resolved working directory with --docs-worktree $worktree"
    assert_eq "WORK_LOG.md,contract.json" "$(staged)" "document and hook output committed with --docs-worktree $worktree"
done

echo "Test 7: hook exits non-zero -> fail-closed"
rearm
guide_docs_pr_hook "printf '{\"partial\": true}' > envelope.json
echo envelope.json
exit 3"
guide_docs_pr_run
assert_eq "1" "$GDP_RC" "a failing hook aborts with exit 1"
assert_eq "yes" "$(index_clean)" "staged diff discarded on hook failure"
assert_eq "1" "$(releases)" "lock released on hook failure"
assert_contains "$GDP_OUT" "exited 3" "tick output names the failure"
assert_eq "" "$(staged)" "no commit was made"

echo "Test 8: non-executable hook -> fail-closed"
rearm
mkdir -p "$DOCS_WT/.loom"
printf '#!/usr/bin/env bash\necho WORK_LOG.md\n' > "$DOCS_WT/.loom/docs-post-stage.sh"
chmod 644 "$DOCS_WT/.loom/docs-post-stage.sh"
guide_docs_pr_run
assert_eq "1" "$GDP_RC" "a non-executable hook aborts with exit 1"
assert_eq "yes" "$(index_clean)" "staged diff discarded"
assert_eq "1" "$(releases)" "lock released"
assert_contains "$GDP_OUT" "not an executable regular file" "tick output says chmod +x or remove"

echo "Test 9: absolute path printed -> fail-closed"
rearm
guide_docs_pr_hook "echo \"$SANDBOX/outside-target\"
printf '{\"escape\": true}' > \"$SANDBOX/outside-target\""
guide_docs_pr_run
assert_eq "1" "$GDP_RC" "an absolute path aborts with exit 1"
assert_eq "yes" "$(index_clean)" "staged diff discarded"
assert_eq "1" "$(releases)" "lock released"
assert_eq "" "$(staged)" "nothing is committed"
assert_contains "$GDP_OUT" "unsafe path" "tick output names the unsafe path"

echo "Test 10: '..' path printed -> fail-closed, nothing outside staged"
rearm
guide_docs_pr_hook "printf '{\"escape\": true}' > ../outside-staged
echo ../outside-staged"
guide_docs_pr_run
assert_eq "1" "$GDP_RC" "a '..' path aborts with exit 1"
assert_eq "yes" "$(index_clean)" "staged diff discarded"
assert_eq "1" "$(releases)" "lock released"
assert_eq "" "$(staged)" "nothing is committed, so nothing outside the worktree either"
assert_contains "$GDP_OUT" "unsafe path" "tick output names the unsafe path"

echo "Test 11: printed path cannot be staged -> fail-closed"
rearm
guide_docs_pr_hook "echo missing.json"
guide_docs_pr_run
assert_eq "1" "$GDP_RC" "an unstagedable path aborts with exit 1"
assert_eq "yes" "$(index_clean)" "staged diff discarded"
assert_eq "1" "$(releases)" "lock released"
assert_contains "$GDP_OUT" "could not be staged" "tick output names the unstagedable path"

echo "A sibling managed worktree is refused before staging or running its hook"
sibling="$(dirname "$GDP_WT")/issue-123"
git -C "$GDP_ROOT" worktree add -q -b feature/issue-123 "$sibling" || exit 1
touch "$sibling/.loom-managed"
echo "pending sibling edit" >> "$sibling/README.md"
mkdir -p "$sibling/.loom"
printf '#!/usr/bin/env bash\ntouch hook-ran\n' > "$sibling/.loom/docs-post-stage.sh"
chmod +x "$sibling/.loom/docs-post-stage.sh"
: > "$GDP_CALLS"
guide_docs_pr_run "$sibling"
assert_eq "1" "$GDP_RC" "a marked issue worktree is refused"
assert_contains "$GDP_OUT" "expected the registered Guide worktree" "the refusal identifies the Guide slot"
assert_eq " M README.md" "$(git -C "$sibling" status --porcelain --untracked-files=no)" "the sibling edit stays unstaged"
[[ ! -e "$sibling/hook-ran" ]] && pass "the sibling hook stayed idle" || fail "the sibling hook ran"
assert_eq "1" "$(releases)" "the slot refusal releases the Guide lock"

echo "A custom branch name is valid in the Guide slot"
rearm
git -C "$GDP_WT" branch -m custom-docs || exit 1
guide_docs_pr_run
assert_eq "0" "$GDP_RC" "the Guide slot accepts a custom branch"
assert_eq "WORK_LOG.md" "$(staged)" "the custom branch contains the document edit"
git -C "$GDP_WT" branch -m "$GDP_BRANCH" || exit 1

echo "Missing or null closing references warn, while an empty array is clean"
for closing in '{}' '{"closingIssuesReferences":null}' '{"closingIssuesReferences":[]}'; do
    rearm
    guide_docs_pr_gh '[]' '[]' "$closing"
    guide_docs_pr_run
    assert_eq "0" "$GDP_RC" "closing reference check completes for $closing"
    if [[ "$closing" == '{"closingIssuesReferences":[]}' ]]; then expected=0; else expected=1; fi
    assert_eq "$expected" "$(grep -c 'closing-link check inconclusive' <<< "$GDP_OUT")" "inconclusive warnings for $closing"
    assert_eq "1" "$(releases)" "the closing reference check releases the lock for $closing"
done

echo "Test 12: invalid pressure settings release the Step 1 lock before the next tick"
mkdir -p "$GDP_ROOT/.loom/scripts/lib"
cp "$SCRIPTS_DIR/lib/atomic-mkdir.sh" "$GDP_ROOT/.loom/scripts/lib/" || exit 1
cp "$SCRIPTS_DIR/docs-guide-lock.sh" "$GDP_ROOT/.loom/scripts/" || exit 1
lock() { (cd "$GDP_ROOT" && ./.loom/scripts/docs-guide-lock.sh "$1"); }
for knob in LOOM_GUIDE_POOL_PRESSURE_THRESHOLD LOOM_GUIDE_POOL_PRESSURE_MAX_DEFER_SECS LOOM_GUIDE_POOL_PRESSURE_NOW; do
    lock acquire || exit 1
    export "$knob=invalid"
    guide_docs_pr_run
    unset "$knob"
    assert_eq "1" "$GDP_RC" "$knob fails the tick"
    assert_contains "$GDP_OUT" "$knob" "the error names the invalid setting"
    if lock acquire; then
        pass "another tick can acquire the lock after invalid $knob"
    else
        fail "another tick could not acquire the lock after invalid $knob"
    fi
    lock release || exit 1
done

echo "Test 13: Step 5 uses the owning workspace from a subdirectory"
rearm
git -C "$GDP_WT" restore WORK_LOG.md || exit 1
mkdir -p "$GDP_ROOT/notes"
echo '{"guide":{"docsMaintenance":{"pinnedPaths":["README.md"]}}}' > "$GDP_ROOT/.loom/config.json"
echo "pending evidence change" >> "$GDP_WT/README.md"
lock acquire || exit 1
guide_docs_pr_run "../.loom/worktrees/docs-guide" "$GDP_ROOT/notes"
assert_eq "0" "$GDP_RC" "a relative Guide worktree path resolves from the caller"
assert_contains "$GDP_OUT" "No document changes to commit." "a pinned edit alone leaves the tick empty"
assert_eq "" "$(staged)" "the pinned README stays out of the commit"
assert_eq " M README.md" "$(git -C "$GDP_WT" status --porcelain --untracked-files=no)" "the pinned edit stays in the worktree"
assert_eq "0" "$(grep -c '^gh:pr create' "$GDP_CALLS")" "no PR is opened for a pinned edit"
if lock acquire; then
    pass "the next tick can acquire the workspace lock"
else
    fail "the workspace lock is still held after the empty tick"
fi
echo "publish this update" >> "$GDP_WT/WORK_PLAN.md"
guide_docs_pr_run "$GDP_WT" "$GDP_ROOT/notes"
assert_eq "0" "$GDP_RC" "an absolute Guide worktree path also works from the subdirectory"
assert_eq "WORK_PLAN.md" "$(staged)" "the tick publishes only the unpinned document"
assert_contains "$(cat "$GDP_CALLS")" "telemetry:record --pr 123" "the workspace telemetry script records the PR"
if lock acquire; then
    pass "the publishing tick released the workspace lock"
else
    fail "the workspace lock is still held after publishing"
fi
lock release || exit 1

echo ""
echo "Tests run: $TESTS_RUN, failed: $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]]
