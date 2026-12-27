#!/usr/bin/env bash
# test-worktree-lease-co-occupancy.sh - Tests for worktree.sh's shared-lease
# guard on the "existing worktree has uncommitted changes -> preserve" fast
# path (rjwalters/kicad-tools#5783).
#
# kicad-tools issue #5781 was claimed by several same-host sweeps at once; two
# Builders edited the same uncommitted file in the shared
# .loom/worktrees/issue-5781 concurrently, because this fast path handed the
# directory back unconditionally. worktree.sh now asks `loom-daemon lease
# co-occupancy` first, and refuses when the issue carries 2+ simultaneously
# fresh sweep leases.
#
# Verifies, through the real worktree.sh + the real subcommand, with the
# forge read served by a fake gh (LOOM_GH_BIN):
#   1. Two fresh leases + uncommitted changes: refuses (nonzero), names the
#      override, and leaves the uncommitted work untouched.
#   1a. Two fresh leases after a full page of ordinary comments: also refuses.
#   2. The same with WORKTREE_ALLOW_SHARED_LEASE=1: proceeds (preserves).
#   3. Exactly one fresh lease: proceeds.
#   4. A failing forge read: fails OPEN, proceeds.
#   5. --json refusal: a parseable success=false document on stdout.
#   6. Two fresh leases but NO uncommitted changes: not consulted, proceeds.
#   7. A refused strict Builder leaves the owner's in-progress commit usable.
#   8. Strict fresh creation still recovers an interrupted add.
#   9. Owned reuse refuses a locked checkout and explains how to retry.
#  10. Owned reuse preserves a live commit through a symlinked root.
#  11. Same-basename worktrees keep their locks on refused reuse.
#  12. A Git commit starting after lock inspection finishes with its index intact.
#
# Needs a BUILT loom-daemon (wired in the "Native Port Suites" CI job, which
# downloads the shared build first); FAILS rather than skips without one.
#
# Usage:
#   cargo build --package loom-daemon
#   bash defaults/scripts/tests/test-worktree-lease-co-occupancy.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# shellcheck source=lib/require-daemon-bin.sh
source "$SCRIPT_DIR/lib/require-daemon-bin.sh"
loom_test_require_daemon_bin "$SCRIPTS_DIR" lease worktree-cleanup

WORKTREE_SH="$SCRIPTS_DIR/worktree.sh"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/loom-lease-cooc-test.XXXXXX")
export TMP
trap 'rm -rf "$TMP"; cd "$SCRIPTS_DIR" 2>/dev/null || true' EXIT

git init -q -b main "$TMP/origin.git" --bare
git init -q -b main "$TMP/repo"
cd "$TMP/repo"
git config user.email t@t
git config user.name t
git commit --allow-empty -q -m init
git remote add origin "$TMP/origin.git"
git push -q origin main
# A real install gitignores the worktree sentinel (the loom-managed .gitignore
# block, init/post_init.rs); without that, `.loom-managed` alone would read as
# uncommitted work and Test 6 could not tell "clean" from "dirty".
echo ".loom-managed" >> .git/info/exclude

mkdir -p .loom/scripts/lib
cp "$WORKTREE_SH" .loom/scripts/worktree.sh
cp -R "$SCRIPTS_DIR"/lib/* .loom/scripts/lib/ 2>/dev/null || true
chmod +x .loom/scripts/worktree.sh

# The fake gh serves unfiltered REST comment pages from the fixture, with
# no Link header, or fails when $TMP/gh-fail exists. Reached only via
# LOOM_GH_BIN, so nothing else in worktree.sh sees it.
: > "$TMP/comments.ndjson"
cat > "$TMP/gh" <<'EOF'
#!/usr/bin/env bash
[[ -e "$TMP/gh-fail" ]] && { echo "HTTP 502" >&2; exit 1; }
if [[ $# -eq 2 && "$1" == api && "$2" =~ ^repos/[^/]+/[^/]+/issues/[0-9]+/comments\?per_page=100\&page=([1-9][0-9]*)$ ]]; then
    jq -s --argjson page "${BASH_REMATCH[1]}" '.[(($page - 1) * 100):($page * 100)]' "$TMP/comments.ndjson"
else
    echo "unexpected fake gh request: $*" >&2
    exit 1
fi
EOF
chmod +x "$TMP/gh"
export LOOM_GH_BIN="$TMP/gh"
unset WORKTREE_ALLOW_SHARED_LEASE

NOW_ISO="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
# Authored by the fleet's default App: the reader drops untrusted or
# unattributed comment objects (#9631).
lease_line() {
    printf '{"updated_at":"%s","body":"<!-- loom:lease host=%s sweep=%s -->\\nprose","user":{"login":"loom-fleet-dispatch[bot]","type":"Bot"},"author_association":"NONE"}\n' "$NOW_ISO" "$1" "$2"
}
two_leases() { { lease_line host-x sweep-a; lease_line host-x sweep-b; } > "$TMP/comments.ndjson"; }

# A worktree for issue 401 with uncommitted work in it.
./.loom/scripts/worktree.sh 401 >/dev/null 2>&1
echo "in-progress edit" > .loom/worktrees/issue-401/wip.txt

echo "Test 1: two fresh leases + uncommitted changes -> refuse"
two_leases
if ./.loom/scripts/worktree.sh 401 >"$TMP/out1" 2>&1; then
    fail "worktree.sh handed back a co-occupied worktree (see $(cat "$TMP/out1"))"
elif grep -q "WORKTREE_ALLOW_SHARED_LEASE" "$TMP/out1" && grep -q "sweep=sweep-b" "$TMP/out1" \
    && [[ -f .loom/worktrees/issue-401/wip.txt ]]; then
    pass "refused, named the live leases and the override, left the uncommitted work alone"
else
    fail "refused but output or worktree state unexpected: $(cat "$TMP/out1")"
fi

echo ""
echo "Test 1a: two fresh leases on a second page -> refuse"
{
    for ((i = 1; i <= 100; i++)); do
        printf '{"id":%d,"body":"ordinary comment","updated_at":"%s","user":{"login":"reviewer","type":"User"},"author_association":"MEMBER"}\n' "$i" "$NOW_ISO"
    done
    lease_line host-x sweep-a
    lease_line host-x sweep-b
} > "$TMP/comments.ndjson"
if ./.loom/scripts/worktree.sh 401 >"$TMP/out1a" 2>&1; then
    fail "worktree.sh missed the co-occupancy on page 2: $(cat "$TMP/out1a")"
elif grep -q "WORKTREE_ALLOW_SHARED_LEASE" "$TMP/out1a" \
    && grep -q "sweep=sweep-a" "$TMP/out1a" && grep -q "sweep=sweep-b" "$TMP/out1a" \
    && grep -qx "in-progress edit" .loom/worktrees/issue-401/wip.txt; then
    pass "refused after a full page without lease records, preserving the uncommitted work"
else
    fail "page 2 refusal output or worktree state unexpected: $(cat "$TMP/out1a")"
fi

echo ""
echo "Test 2: WORKTREE_ALLOW_SHARED_LEASE=1 overrides the refusal"
two_leases
if WORKTREE_ALLOW_SHARED_LEASE=1 ./.loom/scripts/worktree.sh 401 >"$TMP/out2" 2>&1 \
    && grep -q "proceeding despite" "$TMP/out2"; then
    pass "override proceeds and says so"
else
    fail "override did not proceed with a warning: $(cat "$TMP/out2")"
fi

echo ""
echo "Test 3: exactly one fresh lease -> proceed"
lease_line host-x sweep-a > "$TMP/comments.ndjson"
if ./.loom/scripts/worktree.sh 401 >"$TMP/out3" 2>&1; then
    pass "a single live lease (the sweep resuming its own tree) proceeds"
else
    fail "refused with only one live lease: $(cat "$TMP/out3")"
fi

echo ""
echo "Test 4: a failing forge read fails open"
two_leases
touch "$TMP/gh-fail"
if ./.loom/scripts/worktree.sh 401 >"$TMP/out4" 2>&1; then
    pass "read failure is not evidence of a peer"
else
    fail "a gh read failure blocked the worktree: $(cat "$TMP/out4")"
fi
rm -f "$TMP/gh-fail"

echo ""
echo "Test 5: --json refusal is a success=false document on stdout"
if ./.loom/scripts/worktree.sh --json 401 >"$TMP/out5" 2>"$TMP/err5"; then
    fail "--json exited 0 despite two live leases"
elif grep -q '"success":false' "$TMP/out5" && grep -q "WORKTREE_ALLOW_SHARED_LEASE" "$TMP/out5"; then
    pass "--json refusal carries the documented shape"
else
    fail "--json refusal missing expected fields: stdout=$(cat "$TMP/out5") stderr=$(cat "$TMP/err5")"
fi

echo ""
echo "Test 6: no uncommitted changes -> the guard is not consulted"
./.loom/scripts/worktree.sh 402 >/dev/null 2>&1
git -C .loom/worktrees/issue-402 commit -q --allow-empty -m "local work"
if ./.loom/scripts/worktree.sh 402 >"$TMP/out6" 2>&1; then
    pass "a committed-only worktree is preserved without the lease read"
else
    fail "a worktree with no uncommitted changes was refused: $(cat "$TMP/out6")"
fi

echo "Test 7: strict reuse while the owner's git commit holds index.lock"
# Only lease arbitration is synthetic. Both cleanup calls go through the
# production binary if reached. Run the competing request from pre-commit so
# Git itself holds the index lock throughout, without sleeps or polling.
cat > "$TMP/peer-lease" <<'EOF'
#!/usr/bin/env bash
if [[ "$1 $2" == "lease ensure" ]]; then
    if [[ "$3" == 403 ]]; then
        echo OWNED
        exit 0
    fi
    echo PEER_OWNED
    exit 4
fi
exec "$LOOM_DAEMON_BIN" "$@"
EOF
mkdir "$TMP/hooks"
cat > "$TMP/hooks/pre-commit" <<'EOF'
#!/usr/bin/env bash
set -eu
[[ -f "$(git rev-parse --absolute-git-dir)/index.lock" ]]
# Clear the committing worktree's Git environment before entering the primary.
while read -r var; do unset "$var"; done < <(git rev-parse --local-env-vars)
cd "$TEST_REPO"
case "$REUSE_MODE" in
    sparse) set -- --sparse docs ;;
    full) set -- --full ;;
    *) set -- ;;
esac
rc=0
./.loom/scripts/worktree.sh --json 401 --require-ownership "$@" >refusal.json || rc=$?
[[ "$rc" == 1 ]]
EOF
chmod +x "$TMP/peer-lease" "$TMP/hooks/pre-commit"
export TEST_REPO="$PWD" LOOM_DAEMON_SELF_BIN="$TMP/peer-lease"
wt=.loom/worktrees/issue-401
git -C "$wt" add wip.txt
for mode in ordinary sparse full co-occupied; do
    if [[ "$mode" == co-occupied ]]; then
        two_leases
        error=WORKTREE_ALLOW_SHARED_LEASE
    else
        lease_line host-x sweep-a > "$TMP/comments.ndjson"
        error=PEER_OWNED
    fi
    echo "$mode" >> "$wt/wip.txt"
    rm -f refusal.json
    if REUSE_MODE="$mode" git -C "$wt" -c core.hooksPath="$TMP/hooks" commit -qam "$mode" \
        && jq -e --arg error "$error" '.success == false and (.error | contains($error))' refusal.json >/dev/null \
        && [[ "$(git -C "$wt" show HEAD:wip.txt | tail -1)" == "$mode" ]]; then
        pass "$mode reuse refused while the owner's commit completed"
    else
        fail "$mode reuse interrupted the owner's commit or returned the wrong refusal"
    fi
done

echo "Test 8: strict creation recovers an unregistered directory and stale index lock"
wt=.loom/worktrees/issue-403
mkdir -p "$wt" .git/worktrees/issue-403
touch "$wt/interrupted-add" .git/worktrees/issue-403/index.lock
git branch feature/issue-403 feature/issue-401
if ./.loom/scripts/worktree.sh 403 --require-ownership >"$TMP/out8" 2>&1 \
    && [[ -f "$wt/.loom-managed" && ! -e "$wt/interrupted-add" && ! -e .git/worktrees/issue-403/index.lock ]]; then
    pass "owned Builder recovered crash debris and created a managed checkout"
else
    fail "strict creation failed to recover the interrupted add: $(cat "$TMP/out8")"
fi

echo "Test 9: owned reuse refuses even an abandoned lock until its owner clears it"
cat > "$TMP/owner-lease" <<'EOF'
#!/usr/bin/env bash
if [[ "$1 $2" == "lease ensure" ]]; then echo OWNED; exit 0; fi
exec "$LOOM_DAEMON_BIN" "$@"
EOF
chmod +x "$TMP/owner-lease"
export LOOM_DAEMON_SELF_BIN="$TMP/owner-lease"
# One fresh lease only: the co-occupancy probe is not what this test is about.
lease_line host-x sweep-a > "$TMP/comments.ndjson"
./.loom/scripts/worktree.sh 404 >/dev/null 2>&1
wt=.loom/worktrees/issue-404
lock="$(git -C "$wt" rev-parse --absolute-git-dir)/index.lock"
for mode in ordinary sparse full; do
    touch "$lock"
    case "$mode" in sparse) margs=(--sparse docs) ;; full) margs=(--full) ;; *) margs=() ;; esac
    echo "$mode" > "$wt/lock-$mode.txt"
    rc=0
    ./.loom/scripts/worktree.sh --json 404 --require-ownership ${margs[@]+"${margs[@]}"} \
        >"$TMP/out9" 2>"$TMP/err9" || rc=$?
    if [[ "$rc" == 1 && -f "$lock" ]] \
        && jq -e '.success == false and .error == "WORKTREE_LOCK_HELD"' "$TMP/out9" >/dev/null \
        && grep -Fq "$lock" "$TMP/err9" && grep -q 'retry' "$TMP/err9"; then
        pass "$mode reuse preserved the lock and explained how to retry"
    else
        fail "$mode reuse failed to refuse or identify the lock (rc=$rc): $(cat "$TMP/out9" "$TMP/err9")"
    fi
    rm -f -- "$lock"
    if ./.loom/scripts/worktree.sh --json 404 --require-ownership ${margs[@]+"${margs[@]}"} >"$TMP/retry9" \
        && jq -e '.success == true' "$TMP/retry9" >/dev/null && git -C "$wt" add "lock-$mode.txt"; then
        pass "$mode reuse and git add succeeded once the abandoned lock was cleared"
    else
        fail "$mode reuse or git add failed after the lock was cleared"
    fi
done
# A live writer: a process holding the lock file open.
touch "$lock"
exec 9<"$lock"
rc=0; ./.loom/scripts/worktree.sh --json 404 --require-ownership >"$TMP/out9" 2>/dev/null || rc=$?
exec 9<&-
if [[ "$rc" == 1 && -e "$lock" ]] && jq -e '.success == false and .error == "WORKTREE_LOCK_HELD"' "$TMP/out9" >/dev/null; then
    pass "a live writer's lock is preserved with an actionable refusal"
else
    fail "live-writer lock was removed or not refused (rc=$rc): $(cat "$TMP/out9")"
fi
rm -f -- "$lock"

echo "Test 10: owned reuse keeps a live git commit's index.lock through a symlinked root"
# Same pre-commit trick as Test 7: Git holds index.lock (fd closed) while the
# hook runs reuse via a symlink to the repository.
lease_line host-x sweep-a > "$TMP/comments.ndjson"
./.loom/scripts/worktree.sh 405 >/dev/null 2>&1
wt=.loom/worktrees/issue-405
ln -sfn "$PWD" "$TMP/link-repo"
mkdir -p "$TMP/hooks10"
cat > "$TMP/hooks10/pre-commit" <<'EOF2'
#!/usr/bin/env bash
set -eu
while read -r var; do unset "$var"; done < <(git rev-parse --local-env-vars)
cd "$LINK_REPO"
rc=0
./.loom/scripts/worktree.sh --json 405 --require-ownership >"$TMP/out10" 2>/dev/null || rc=$?
[[ "$rc" == 1 ]]
EOF2
chmod +x "$TMP/hooks10/pre-commit"
echo live > "$wt/live.txt"
git -C "$wt" add live.txt
export LINK_REPO="$TMP/link-repo"
if git -C "$wt" -c core.hooksPath="$TMP/hooks10" commit -qam live \
    && jq -e '.success == false and .error == "WORKTREE_LOCK_HELD"' "$TMP/out10" >/dev/null; then
    pass "symlinked-root reuse refused with WORKTREE_LOCK_HELD; git commit finished"
else
    fail "symlinked-root reuse removed a live writer's lock: $(cat "$TMP/out10" 2>/dev/null)"
fi

echo "Test 11: owned reuse preserves both worktrees' locks when their basenames match"
# Register the sibling first so Git gives the managed checkout a suffixed
# administrative name. The issue-number cleanup would act on the sibling.
git worktree add -q --detach "$TMP/sibling/issue-406" main
./.loom/scripts/worktree.sh 406 >/dev/null 2>&1
wt=.loom/worktrees/issue-406
sibling_admin="$(git -C "$TMP/sibling/issue-406" rev-parse --absolute-git-dir)"
target_admin="$(git -C "$wt" rev-parse --absolute-git-dir)"
[[ "$sibling_admin" -ef .git/worktrees/issue-406 && ! "$target_admin" -ef "$sibling_admin" ]]
for mode in ordinary sparse full; do
    for lock in index.lock HEAD.lock gitdir.lock; do
        echo sibling > "$sibling_admin/$lock"
        echo target > "$target_admin/$lock"
    done
    case "$mode" in sparse) margs=(--sparse docs) ;; full) margs=(--full) ;; *) margs=() ;; esac
    rc=0
    ./.loom/scripts/worktree.sh --json 406 --require-ownership ${margs[@]+"${margs[@]}"} \
        >"$TMP/out11" 2>"$TMP/err11" || rc=$?
    intact=true
    for lock in index.lock HEAD.lock gitdir.lock; do
        grep -qx sibling "$sibling_admin/$lock" && grep -qx target "$target_admin/$lock" || intact=false
    done
    if [[ "$rc" == 1 && "$intact" == true ]] \
        && jq -e '.success == false and .error == "WORKTREE_LOCK_HELD"' "$TMP/out11" >/dev/null \
        && grep -Fq "$target_admin" "$TMP/err11"; then
        pass "$mode reuse identified the locked target and preserved both sets of locks"
    else
        fail "$mode reuse mishandled locks in same-basename worktrees (rc=$rc): $(cat "$TMP/out11" "$TMP/err11")"
    fi
done

echo "Test 12: a commit taking index.lock after inspection keeps its index"
./.loom/scripts/worktree.sh 407 >/dev/null 2>&1
export LATE_WORKTREE="$PWD/.loom/worktrees/issue-407"
admin="$(git -C "$LATE_WORKTREE" rev-parse --absolute-git-dir)"
echo initial > "$LATE_WORKTREE/late.txt"
git -C "$LATE_WORKTREE" add late.txt
git -C "$LATE_WORKTREE" commit -qm initial

# Interleave a commit at the first native cleanup or lock release after
# inspection. Run that exact native call in pre-commit while Git owns
# index.lock. On refusal this is just Loom releasing its own worktree lock.
mkdir "$TMP/late-hooks"
cat > "$TMP/late-lease" <<'EOF'
#!/usr/bin/env bash
set -eu
case "$1 ${2:-}" in
    'worktree-cleanup 407'|'worktree-lock release')
        if [[ ! -e "$TMP/late-call" ]]; then
            printf '%s\0' "$@" > "$TMP/late-call"
            # In the replacement case the previous holder releases its lock
            # just before the new commit takes the same name.
            if [[ "$LATE_LOCK" == index.lock ]]; then rm -- "$LATE_ADMIN/$LATE_LOCK"; fi
            git -C "$LATE_WORKTREE" -c core.hooksPath="$TMP/late-hooks" commit -qam "$LATE_MODE" >"$TMP/late-log" 2>&1
            touch "$TMP/commit-succeeded"
            exit 0
        fi
        ;;
esac
exec "$TMP/owner-lease" "$@"
EOF
cat > "$TMP/late-hooks/pre-commit" <<'EOF'
#!/usr/bin/env bash
set -eu
[[ -f "$LATE_ADMIN/index.lock" ]]
while read -r var; do unset "$var"; done < <(git rev-parse --local-env-vars)
cd "$TEST_REPO"
xargs -0 "$LOOM_DAEMON_BIN" < "$TMP/late-call"
EOF
chmod +x "$TMP/late-lease" "$TMP/late-hooks/pre-commit"
for mode in ordinary sparse full; do
    case "$mode" in sparse) margs=(--sparse docs) ;; full) margs=(--full) ;; *) margs=() ;; esac
    # Exercise a different lock appearing, and the inspected name changing hands.
    observed=gitdir.lock
    [[ "$mode" != full ]] || observed=index.lock
    touch "$admin/$observed"
    echo "$mode" > "$LATE_WORKTREE/late.txt"
    rm -f "$TMP/late-call" "$TMP/commit-succeeded" "$TMP/late-log"
    rc=0
    LOOM_DAEMON_SELF_BIN="$TMP/late-lease" LATE_ADMIN="$admin" LATE_LOCK="$observed" LATE_MODE="$mode" \
        ./.loom/scripts/worktree.sh --json 407 --require-ownership ${margs[@]+"${margs[@]}"} \
        >"$TMP/out12" 2>"$TMP/err12" || rc=$?
    if [[ "$rc" == 1 && -f "$TMP/commit-succeeded" ]] \
        && jq -e '.success == false and .error == "WORKTREE_LOCK_HELD"' "$TMP/out12" >/dev/null \
        && [[ "$(git -C "$LATE_WORKTREE" show HEAD:late.txt)" == "$mode" ]] \
        && git -C "$LATE_WORKTREE" diff --cached --quiet HEAD --; then
        pass "$mode reuse preserved the later commit and its index"
    else
        fail "$mode reuse or concurrent commit failed (rc=$rc): $(cat "$TMP/out12" "$TMP/err12" "$TMP/late-log")"
    fi
    rm -f -- "$admin/$observed"
done

echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
[[ "$TESTS_FAILED" -eq 0 ]] || exit 1
