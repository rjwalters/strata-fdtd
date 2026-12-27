#!/usr/bin/env bash
# test-worktree-unclaimed-recovery.sh — Tests for #14438.
#
# `worktree.sh`'s `_wt_discard_unclaimed` writes a `.loom-unclaimed` marker
# into a refused Builder checkout it could not discard (#14376). Both Builder
# entry points -- the shell helper and the daemon's native prelaunch -- refuse
# a marked or sentinel-less checkout, and no cleanup path removes one, so the
# issue stays unbuildable on that host until an operator recovers the checkout.
# The marker therefore records a failed handoff (never removal authorization),
# and the one documented way out is the troubleshooting procedure both
# refusals name. This suite pins:
#   1. the marker text: failed handoff, no removal authorization, the section
#   2. the shell refusal names the checkout path, the shape it found and that
#      section, and leaves the checkout exactly as found
#   3. the procedure, followed as documented on a real Git worktree carrying
#      staged, unstaged and untracked work: the ownership-checked retry
#      reopens the original path and branch at the prior tip, and the saved
#      checkout keeps all three kinds of work
#   4. static: the shell refusal names the shipped troubleshooting section,
#      and the native refusal names it too in the Loom source tree
#
# Driven by a stub `loom-daemon` (LOOM_DAEMON_SELF_BIN) that logs every
# invocation; `lease ensure --require-ownership` answers from
# STUB_OWNERSHIP_RC / STUB_OWNERSHIP_TOKEN (default: rc 0, OWNED).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$SCRIPTS_DIR/../.." && pwd)"
WORKTREE_SH="$SCRIPTS_DIR/worktree.sh"
TROUBLESHOOTING="$SCRIPTS_DIR/../docs/troubleshooting.md"
PHASE_RUN="$REPO_ROOT/loom-daemon/src/worker_spawn/phase_run.rs"

RED='\033[0;31m'; GREEN='\033[0;32m'; NC='\033[0m'
TESTS_RUN=0; TESTS_FAILED=0
pass() { TESTS_RUN=$((TESTS_RUN + 1)); echo -e "  ${GREEN}PASS${NC}: $1"; }
fail() { TESTS_RUN=$((TESTS_RUN + 1)); TESTS_FAILED=$((TESTS_FAILED + 1)); echo -e "  ${RED}FAIL${NC}: $1"; }

# Always create worktrees inside the fixture, including on fleet hosts.
unset LOOM_WORKTREE_ROOT LOOM_SWEEP_CLAIM_OWNED LOOM_BUILDER_CLAIM
export LOOM_CONFIG_DEFAULTS_FILE=""
TMP=$(mktemp -d "${TMPDIR:-/tmp}/loom-unclaimed-recovery.XXXXXX")
trap 'rm -rf "$TMP"; cd "$SCRIPT_DIR" 2>/dev/null || true' EXIT

git init -q -b main "$TMP/origin.git" --bare
git init -q -b main "$TMP/repo"
cd "$TMP/repo"
REPO="$PWD"
git config user.email t@t
git config user.name t
git commit --allow-empty -q -m init
git remote add origin "$TMP/origin.git"
git push -q origin main
mkdir -p .loom/scripts/lib .loom/hooks
cp "$WORKTREE_SH" .loom/scripts/worktree.sh
[[ -d "$SCRIPTS_DIR/lib" ]] && cp -R "$SCRIPTS_DIR"/lib/* .loom/scripts/lib/ 2>/dev/null || true
chmod +x .loom/scripts/worktree.sh

STUB="$TMP/loom-daemon"
LOG="$TMP/daemon.log"
cat > "$STUB" <<'STUBEOF'
#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
# opt_in <rc-var-value>: a subcommand whose STUB_* var is set answers --help
# with 0 (so the script takes the daemon path) and the real call with the value.
opt_in() { [[ -n "$1" ]] || exit 2; [[ "$2" == "--help" ]] && exit 0; }
case "$1" in
    --version)    [[ -n "${STUB_VERSION:-}" ]] && echo "loom-daemon $STUB_VERSION" && exit 0 ;;
    forge)        [[ "$2" == "check-claim" ]] && exit "${STUB_CHECK_CLAIM_RC:-1}" ;;
    worktree-lock) exit "${STUB_CHECK_ISSUE_RC:-2}" ;;
    lease)
        if [[ "$2" == "ensure" ]]; then
            case " $* " in
                *" --require-ownership "*) printf '%s\n' "${STUB_OWNERSHIP_TOKEN-OWNED}"; exit "${STUB_OWNERSHIP_RC:-0}" ;;
            esac
            exit 0
        fi ;;
    worktree-branch-reuse) opt_in "${STUB_BRANCH_REUSE_RC:-}" "$2"; exit "$STUB_BRANCH_REUSE_RC" ;;
    worktree-sparse) opt_in "${STUB_SPARSE_RC:-}" "$2"; exit "$STUB_SPARSE_RC" ;;
    worktree-open-pr)
        opt_in "${STUB_OPEN_PR_CROSS:-}" "$2"
        printf 'STATUS\tfound\nNUMBER\t9\nCROSS_REPO\ttrue\nHEAD_REPO\tfork/loom\nHEAD_REF\t%s\n' "feature/x"
        exit 0 ;;
esac
exit 2
STUBEOF
chmod +x "$STUB"
export LOOM_DAEMON_SELF_BIN="$STUB" STUB_LOG="$LOG"

# A git shim that fails `git worktree remove` (only when GIT_SHIM_FAIL_REMOVE=1)
# and delegates everything else to the real git.
REAL_GIT="$(command -v git)"
mkdir -p "$TMP/shim"
cat > "$TMP/shim/git" <<SHIMEOF
#!/usr/bin/env bash
if [[ "\${GIT_SHIM_FAIL_REMOVE:-}" == "1" && "\${1:-}" == "worktree" && "\${2:-}" == "remove" ]]; then
    echo "fatal: simulated worktree remove failure" >&2; exit 1
fi
exec "$REAL_GIT" "\$@"
SHIMEOF
chmod +x "$TMP/shim/git"

run_wt() { # <args...> -> sets RC, resets log; the Builder's ownership-checked entry
    : > "$LOG"; RC=0
    ./.loom/scripts/worktree.sh "$@" --require-ownership >"$TMP/out.log" 2>&1 || RC=$?
}
lease_calls() { grep -c '^lease ensure' "$LOG" || true; }
# The pointer both refusal sites and the marker carry.
DOC_POINTER='section "Builder worktree ownership is not ready" (#14438)'

echo "Test 1: a refused Builder checkout that cannot be discarded is marked as a failed handoff, never as safe to remove"
GIT_SHIM_FAIL_REMOVE=1 PATH="$TMP/shim:$PATH" STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 601
wt="$REPO/.loom/worktrees/issue-601"
if [[ "$RC" -ne 0 && -f "$wt/.loom-unclaimed" ]]; then pass "peer-owned claim refused; marker written once the discard failed"; else fail "rc=$RC marker=$([[ -f "$wt/.loom-unclaimed" ]] && echo present || echo absent)"; cat "$LOG" "$TMP/out.log"; fi
if [[ -e "$wt/.git" ]]; then pass "failed-discard checkout left in place"; else fail "checkout removed despite the failed discard"; fi
if grep -qF "Builder handoff failed" "$wt/.loom-unclaimed" \
    && grep -qF "not removal authorization" "$wt/.loom-unclaimed" \
    && grep -qF "$DOC_POINTER" "$wt/.loom-unclaimed" \
    && ! grep -qiF "safe to remove" "$wt/.loom-unclaimed"; then
    pass "marker records the failed handoff, denies removal authorization, names the recovery section"
else fail "marker text wrong"; cat "$wt/.loom-unclaimed"; fi
run_wt 601
if [[ "$RC" -ne 0 && "$(lease_calls)" -eq 0 ]] \
    && grep -qF "ownership is not ready: $wt carries a .loom-unclaimed marker" "$TMP/out.log" \
    && grep -qF "$DOC_POINTER" "$TMP/out.log" \
    && ! grep -qF "has no .loom-managed sentinel" "$TMP/out.log"; then
    pass "a later Builder is refused with the path, the marker shape and the recovery section"
else fail "rc=$RC leases=$(lease_calls)"; cat "$LOG" "$TMP/out.log"; fi

echo "Test 2: the documented recovery frees the path and branch, keeps the work, and lets the ownership-checked retry through"
# An abandoned refused checkout: registered, on the issue branch, carrying work
# of every kind, marked and without the sentinel -- the shape _wt_discard_unclaimed leaves.
git worktree add -q "$REPO/.loom/worktrees/issue-602" -b feature/issue-602
(
    cd "$REPO/.loom/worktrees/issue-602"
    echo work > b.txt; git add b.txt; git commit -q -m work
    echo staged > s.txt; git add s.txt
    echo "unstaged edit" >> b.txt
    echo untracked > u.txt
    touch .loom-unclaimed
)
wt="$REPO/.loom/worktrees/issue-602"
tip=$(git rev-parse feature/issue-602)
run_wt 602
if [[ "$RC" -ne 0 && "$(lease_calls)" -eq 0 ]] \
    && grep -qF "ownership is not ready: $wt carries a .loom-unclaimed marker" "$TMP/out.log" \
    && grep -qF "$DOC_POINTER" "$TMP/out.log"; then
    pass "marked checkout refused with the path, the marker shape and the recovery section"
else fail "rc=$RC leases=$(lease_calls)"; cat "$LOG" "$TMP/out.log"; fi
if [[ -f "$wt/.loom-unclaimed" && ! -e "$wt/.loom-managed" && "$(git -C "$wt" rev-parse HEAD)" == "$tip" ]]; then
    pass "refused checkout left exactly as found"
else fail "refusal altered the checkout"; git -C "$wt" status --short --branch; fi

# Steps 2-3 of the troubleshooting section: inspect, then move aside and
# switch branch -- no force flags.
if git worktree list --porcelain | grep -qFx "worktree $(cd "$wt" && pwd -P)" \
    && git worktree list --porcelain | grep -qFx "branch refs/heads/feature/issue-602"; then
    pass "step 2: a registered linked worktree on the expected issue branch"
else fail "step 2: not registered as expected"; git worktree list --porcelain; fi
saved="$TMP/saved/issue-602"
recovery_branch=recovery/issue-602-unclaimed
mkdir -p "$(dirname "$saved")"
git worktree move "$wt" "$saved"
git -C "$saved" switch -c "$recovery_branch"
if [[ ! -e "$wt" ]]; then pass "step 3: original path freed"; else fail "step 3: original path still present"; fi
if [[ "$(git rev-parse feature/issue-602)" == "$tip" ]] \
    && ! git worktree list --porcelain | grep -qFx "branch refs/heads/feature/issue-602"; then
    pass "step 3: issue branch freed at its prior tip"
else fail "step 3: issue branch not freed at its prior tip"; git worktree list --porcelain; fi

# Step 4: verify the saved checkout, then retry the normal ownership-checked claim.
status=$(git -C "$saved" status --short --branch)
if grep -qFx "## $recovery_branch" <<<"$status" && grep -qFx "A  s.txt" <<<"$status" \
    && grep -qFx " M b.txt" <<<"$status" && grep -qFx "?? u.txt" <<<"$status"; then
    pass "step 4: saved checkout retains staged, unstaged and untracked work"
else fail "step 4: saved checkout lost work"; echo "$status"; fi
run_wt 602
if [[ "$RC" -eq 0 && -f "$wt/.loom-managed" && ! -e "$wt/.loom-unclaimed" ]] \
    && [[ "$(git -C "$wt" rev-parse --abbrev-ref HEAD)" == "feature/issue-602" ]] \
    && [[ "$(git -C "$wt" rev-parse HEAD)" == "$tip" ]]; then
    pass "step 4: ownership-checked retry reopened the original path and branch at the prior tip"
else fail "step 4: retry rc=$RC"; cat "$LOG" "$TMP/out.log"; fi
if [[ "$(lease_calls)" -eq 1 ]] && grep -q '^lease ensure 602 --require-ownership' "$LOG"; then
    pass "retry took ownership exactly once"
else fail "retry lease calls: $(lease_calls)"; cat "$LOG"; fi
status=$(git -C "$saved" status --short --branch)
if grep -qFx "A  s.txt" <<<"$status" && grep -qFx " M b.txt" <<<"$status" && grep -qFx "?? u.txt" <<<"$status"; then
    pass "saved checkout still holds its work after the retry"
else fail "saved checkout lost work after the retry"; echo "$status"; fi

echo "Test 3: both refusal sites name the same documented procedure, and it exists"
if grep -qF '### Builder worktree ownership is not ready' "$TROUBLESHOOTING"; then
    pass "troubleshooting has the section"
else fail "section missing from $TROUBLESHOOTING"; fi
if grep -qF "grep -Fx \"worktree \$(cd \"\$wt\" && pwd -P)\"" "$TROUBLESHOOTING"; then
    pass "documented registration check resolves the physical path, the one step 2 ran"
else fail "documented registration check does not resolve the physical path"; fi
# Both sources escape the quotes (bash and Rust string literals).
ESCAPED_POINTER='section \"Builder worktree ownership is not ready\" (#14438)'
if grep -qF "$ESCAPED_POINTER" "$WORKTREE_SH"; then
    pass "shell refusal and marker name it"
else fail "worktree.sh does not name the section"; fi
# An installed copy ships no loom-daemon/ source (#16780): the native refusal is Loom-source-only.
if [[ ! -d "$REPO_ROOT/loom-daemon/src" ]]; then
    echo "  SKIP: native refusal is Loom-source-only; $REPO_ROOT ships no loom-daemon/src"
elif grep -qF "$ESCAPED_POINTER" "$PHASE_RUN"; then
    pass "native refusal names it"
else fail "phase_run.rs does not name the section"; fi

echo
echo "Tests run: $TESTS_RUN, failed: $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]]
