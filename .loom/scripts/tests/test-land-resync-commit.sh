#!/usr/bin/env bash
# test-land-resync-commit.sh - Smoke tests for land-resync-commit.sh (#6646)
#
# Constructs throwaway git repos (a bare "origin" + a primary checkout clone,
# plus a "third-party" clone standing in for another merged PR) to exercise
# the load-bearing cases. `gh` is a file-driven stub for the whole run (see
# below), so no test ever reaches a real forge.
#   (a) clean tree, nothing ahead           -> no-op, exit 0
#   (b) resync-only dirt, no divergence,    -> committed + pushed directly,
#       forge reports NO branch rules          exit 0 (the pre-check negative)
#   (c) resync dirt + a NON-Loom-authored   -> commits the resync, refuses to
#       commit already ahead of origin         push or rebase, exit 3; the
#                                               operator's commit SHA is
#                                               untouched (never recreated)
#   (d) resync dirt, direct push rejected   -> falls back to the STABLE
#       (origin advanced, no foreign            `chore/resync-installed`
#       commits locally)                        branch + PR (labeled
#                                               loom:review-requested), never
#                                               a forced/bypass push;
#                                               origin/<default> itself is
#                                               left untouched; the primary
#                                               checkout resets back to
#                                               origin's tip afterward with
#                                               the documented reflog
#                                               signature; no local side
#                                               branch is left behind
#   (d2) the fallback again, later          -> the same side branch is
#       (tree re-dirtied after the reset)      force-with-lease-updated and
#                                               the existing PR is ADOPTED --
#                                               no second branch, no second
#                                               `gh pr create`
#   (e) resync dirt + unrelated dirt        -> refuses to commit ANYTHING
#   (f) --dry-run                           -> preview only, no mutation
#   (g) invoked from a linked worktree      -> refuses (mirrors #4563)
#   (h) --allow-worktree                    -> permitted, warns
#   (i) untracked, unignored path matching a pure-copy-surface pattern but
#       with no defaults/ counterpart (the Loom source repo itself only)
#                                          -> excluded from the commit
#       (#6613/#7336 parity), left dirty in the tree; a legitimate resync
#       path alongside it still lands normally
#   (j) forge reports a `pull_request` rule -> direct push SKIPPED even though
#       on the default branch, no divergence   the bare origin would have
#                                               accepted it (a bypass-capable
#                                               identity would have been let
#                                               through); branch + PR instead
#   (k) forge reports no rules but the push -> exit 4, loud BYPASS error; the
#       is accepted with a `Bypassed rule        commit is on origin (never
#       violations` warning on stderr            undone: no force push)
#   (l) re-run idempotency: fetch fails     -> exit 1, commit stays local;
#       after the commit; remote restored;     re-run on the now-CLEAN tree
#       run again                               lands it (never "nothing to
#                                               land" with a stranded commit)
#   (l2) clean tree, only an operator commit-> exit 0, nothing pushed, the
#       ahead of origin                          operator's commit untouched
#   (m) the rules API call FAILS (non-zero  -> treated as PROTECTED (fail
#       exit), bare origin would accept the     closed): direct push SKIPPED,
#       plain push                              branch + PR instead; origin/
#                                               <default> untouched
#   (n) untracked .loom/gh-config/ +        -> both excluded from the commit
#       .loom/gh-config-by-owner/ dirt          UNCONDITIONALLY (#7818), never
#       alongside a legitimate resync change     staged and never treated as
#                                                 blocking foreign dirt; the
#                                                 legitimate change still lands
#   (o) a TRACKED .loom/gh-config/ path with -> hard stop, exit 1 (#8004): the
#       local modifications                      one state #7818 left behind;
#                                                 nothing is committed or
#                                                 pushed, and the message names
#                                                 `git rm --cached` + rotating
#                                                 the credential
#   (o2) the same path after `git rm --cached` -> back to the (n) behaviour:
#                                                 excluded, non-blocking, the
#                                                 legitimate resync change lands
#   (p) NO .gitignore at all + untracked    -> every one excluded, never
#       dirt in EVERY non-gh-config member     committed, never blocking; the
#       of the credential class (#8005):       legitimate change still lands
#       .loom/tokens/, .loom/accounts.env,
#       .loom/api-keys/, .loom/claude-config/
#   (p2) a TRACKED .loom/tokens/ path       -> hard stop, exit 1 (the #8004
#                                              rule now applies class-wide)
#   (p3) NO .gitignore + untracked          -> never staged either: outside the
#       .loom/account-health.{json,lock}       credential class by design, so
#                                              refused as foreign dirt (nothing
#                                              committed at all)
#   (q)  resync output under .agents/skills/ -> lands normally; neither surface
#        and in .gitignore (#9345)              is "non-resync dirt" any more
#   (q2) the a9da48c2 footprint (#9141): a  -> every pool path excluded, none
#        whole `.loom/tokens.shadow-           reaches origin; the legitimate
#        disabled-<ts>/` pool copy beside     resync surface beside it lands
#        a real resync surface, no .gitignore
#   (r)  the rate card (.loom/pricing.json) -> both land in one commit on
#        modified, plus tracked scripts      origin; neither is "non-resync
#        a release retired (deleted)         dirt" any more (#15519)
#   (s)  .loom/README.md modified alone     -> lands on origin; not "non-resync
#                                              dirt" (#15718)
#   (t)  a .agents/hooks.json a real resync  -> --dry-run accepts it and lists
#        wrote, alone in the tree (#17432)     it as the path it would stage;
#                                              the real run lands exactly it
#   (t2) an unrelated dirty sibling under     -> named as non-resync dirt and
#        .agents/ beside that registration     in no staging recipe; nothing is
#        (untracked, or modified tracked)      committed or pushed
#   (u)  a .loom/AGENTS.md a real resync      -> --dry-run accepts it and lists
#        backfilled, alone in the tree           it as the path it would stage;
#        (#17435)                                the real run lands exactly it,
#                                              byte for byte
#   (u2) an untracked neighbour under .loom/   -> named as non-resync dirt and
#        beside that backfilled guide            in no staging recipe; nothing is
#                                                committed or pushed
#   (u3) edited, deleted or wrong-release guide -> index and both tips preserved
#   (u4) unstamped guide addition               -> requires the explicit resync source
#   (v)  generated skill pages a real resync  -> they land, both beside a skill
#        retired (#18031)                        that still ships and with a
#                                              whole retired skill
#   (v2) deleting a page the installer keeps -> each is refused as non-resync
#                                              dirt: unproven, a symlink,
#                                              pinned, still shipped, a nested
#                                              SKILL.md, a file outside any
#                                              skill directory
#
# Usage:
#   ./.loom/scripts/tests/test-land-resync-commit.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPERS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPT="$HELPERS_DIR/land-resync-commit.sh"
# shellcheck source=lib/write-scope-fixture.sh
source "$SCRIPT_DIR/lib/write-scope-fixture.sh"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-land-resync.XXXXXX")"
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT

LOOM_EMAIL="ci@loom.test"
LOOM_NAME="Loom CI"

# ---------- the `gh` stub (file-driven, shared by every test) ----------
#
# The script calls gh for exactly three things, all routed through here:
#   gh api repos/{owner}/{repo}/rules/branches/<default> --jq '.[].type'
#       -> answers with the contents of $GH_RULES_FILE (one rule type per
#          line, as gh's --jq would print; empty/missing file = no rules);
#          if $GH_RULES_FAIL_FILE exists the call FAILS instead (exit 1 with
#          an HTTP-style error on stderr, nothing on stdout) -- the
#          transient-REST-failure case of test (m)
#   gh api repos/{owner}/{repo}/branches/<default>/protection ...
#       -> always "Branch not protected" (exit 1), the legacy-API negative
#   gh pr list --head <branch> ...  (create-pr.sh's adopt-first lookup)
#       -> answers with $GH_EXISTING_PR_FILE's contents, or `null`
#   gh pr create ...                (create-pr.sh)
#       -> a fixed URL
# Every call is appended to $GH_CALLS_LOG so tests can assert what was (not)
# invoked. Putting the stub on PATH for the WHOLE run (plus LOOM_FORGE_TYPE)
# keeps every test hermetic -- a real gh reaching the network from a test
# repo whose origin is a local path is never wanted, and CI has no forge.
STUB_BIN="$WORKDIR/stub-bin"
mkdir -p "$STUB_BIN"
GH_RULES_FILE="$WORKDIR/gh-rules"
GH_RULES_FAIL_FILE="$WORKDIR/gh-rules-fail"
GH_EXISTING_PR_FILE="$WORKDIR/gh-existing-pr"
GH_CALLS_LOG="$WORKDIR/gh-calls.log"
cat > "$STUB_BIN/gh" <<'STUB'
#!/usr/bin/env bash
D="$(cd "$(dirname "$0")/.." && pwd)"
printf '%s\n' "gh $*" | tr '\n' ' ' >> "$D/gh-calls.log"; echo >> "$D/gh-calls.log"   # one line per call (bodies contain newlines)
case "$1 $2" in
    "pr list") cat "$D/gh-existing-pr" 2>/dev/null || echo null ;;
    "pr create") echo "https://example.invalid/pr/999" ;;
    api\ */rules/branches/*)
        if [[ -e "$D/gh-rules-fail" ]]; then echo 'gh: HTTP 503: Service Unavailable' >&2; exit 1; fi
        cat "$D/gh-rules" 2>/dev/null; exit 0 ;;
    api\ */protection) echo '{"message":"Branch not protected"}' >&2; exit 1 ;;
    *) echo "stub gh: unhandled args: $*" >&2; exit 3 ;;
esac
STUB
chmod +x "$STUB_BIN/gh"
export PATH="$STUB_BIN:$PATH"
export LOOM_FORGE_TYPE=github

# gh_stub_reset [rule types...] -> clears the call log, the adopted-PR
# answer and the rules-call-fails switch, and sets the rules answer to the
# given types (none = unprotected).
gh_stub_reset() {
    : > "$GH_CALLS_LOG"
    rm -f "$GH_EXISTING_PR_FILE" "$GH_RULES_FAIL_FILE"
    : > "$GH_RULES_FILE"
    local t
    for t in "$@"; do printf '%s\n' "$t" >> "$GH_RULES_FILE"; done
}

# make_origin <name> -> creates $WORKDIR/<name>.git, a bare repo with its HEAD
# symref pointed at refs/heads/main (so a from-empty clone can check out and
# commit into "main" directly, rather than landing detached).
make_origin() {
    local name="$1"
    git init --bare -q "$WORKDIR/$name.git"
    git --git-dir="$WORKDIR/$name.git" symbolic-ref HEAD refs/heads/main
}

# make_primary <origin-name> <clone-name> -> clones <origin-name>.git into
# $WORKDIR/<clone-name>, configures the Loom automation identity, seeds one
# resync-managed file, commits, and pushes it as the initial "main".
make_primary() {
    local origin_name="$1" clone_name="$2"
    git clone -q "$WORKDIR/$origin_name.git" "$WORKDIR/$clone_name"
    git -C "$WORKDIR/$clone_name" config user.email "$LOOM_EMAIL"
    git -C "$WORKDIR/$clone_name" config user.name "$LOOM_NAME"
    mkdir -p "$WORKDIR/$clone_name/.loom/hooks"
    printf 'initial\n' > "$WORKDIR/$clone_name/.loom/hooks/foo.sh"
    git -C "$WORKDIR/$clone_name" checkout -q -b main
    git -C "$WORKDIR/$clone_name" add -A
    git -C "$WORKDIR/$clone_name" commit -q -m init
    git -C "$WORKDIR/$clone_name" push -q -u origin main
    register_fixture "$origin_name" "$clone_name"
}

# register_fixture <origin-name> <clone-name> -> makes the checkout a repository
# the real #9548 write-scope gate admits (create-pr.sh asks it, and on a host
# with an installed loom-daemon a local-path origin is refused), then routes
# git traffic for that GitHub URL back to the local bare origin so the suite
# still fetches and pushes for real. Nothing is stubbed: the gate decides.
register_fixture() {
    local origin_name="$1" clone_name="$2"
    write_scope_register "$WORKDIR/$clone_name" example/land-resync-fixture
    git -C "$WORKDIR/$clone_name" config \
        "url.$WORKDIR/$origin_name.git.insteadOf" \
        "https://github.com/example/land-resync-fixture.git"
}

# advance_origin <origin-name> <clone-name> -> a third party lands an
# unrelated commit on origin/main that the primary hasn't fetched.
advance_origin() {
    local origin_name="$1" clone_name="$2"
    git clone -q "$WORKDIR/$origin_name.git" "$WORKDIR/$clone_name"
    git -C "$WORKDIR/$clone_name" config user.email "someone@example.com"
    git -C "$WORKDIR/$clone_name" config user.name "Someone Else"
    printf 'other change %s\n' "$RANDOM" > "$WORKDIR/$clone_name/other-file-$RANDOM.txt"
    git -C "$WORKDIR/$clone_name" add -A
    git -C "$WORKDIR/$clone_name" commit -q -m "unrelated merged PR"
    git -C "$WORKDIR/$clone_name" push -q origin main
}

echo ""
echo "=== (a) clean tree -> no-op ==="
gh_stub_reset
make_origin origin-a
make_primary origin-a primary-a
OUT="$(cd "$WORKDIR/primary-a" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "nothing to land" <<< "$OUT"; then
    pass "clean tree exits 0 with a 'nothing to land' message"
else
    fail "clean tree exits 0 with a 'nothing to land' message (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (b) resync-only dirt, no divergence, no branch rules -> committed + pushed directly ==="
gh_stub_reset
make_origin origin-b
make_primary origin-b primary-b
printf 'updated\n' > "$WORKDIR/primary-b/.loom/hooks/foo.sh"
OUT="$(cd "$WORKDIR/primary-b" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_LOG="$(git --git-dir="$WORKDIR/origin-b.git" log --oneline main)"
if [[ $RC -eq 0 ]] && grep -q "pushed" <<< "$OUT" && grep -q "resync installed Loom surfaces" <<< "$ORIGIN_LOG"; then
    pass "resync-only dirt with no divergence is committed and pushed directly"
else
    fail "resync-only dirt with no divergence is committed and pushed directly (rc=$RC, out=$OUT, origin_log=$ORIGIN_LOG)"
fi
if [[ -z "$(git -C "$WORKDIR/primary-b" status --porcelain)" ]]; then
    pass "primary checkout is clean after a direct push"
else
    fail "primary checkout is clean after a direct push"
fi
if grep -q "rules/branches/main" "$GH_CALLS_LOG" && ! grep -q "^gh pr create" "$GH_CALLS_LOG"; then
    pass "the branch-rules pre-check was consulted and, with no rules, no PR was opened (pre-check negative)"
else
    fail "the branch-rules pre-check was consulted and, with no rules, no PR was opened (calls=$(cat "$GH_CALLS_LOG"))"
fi

echo ""
echo "=== (c) resync dirt + a non-Loom commit already ahead -> commit, refuse to push/rebase ==="
gh_stub_reset
make_origin origin-c
make_primary origin-c primary-c
git -C "$WORKDIR/primary-c" config user.email "operator@example.com"
git -C "$WORKDIR/primary-c" config user.name "An Operator"
printf 'operator change\n' > "$WORKDIR/primary-c/operator-file.txt"
git -C "$WORKDIR/primary-c" add -A
git -C "$WORKDIR/primary-c" commit -q -m "operator: local tooling commit"
OPERATOR_SHA="$(git -C "$WORKDIR/primary-c" rev-parse HEAD)"
git -C "$WORKDIR/primary-c" config user.email "$LOOM_EMAIL"
git -C "$WORKDIR/primary-c" config user.name "$LOOM_NAME"
printf 'updated\n' > "$WORKDIR/primary-c/.loom/hooks/foo.sh"
OUT="$(cd "$WORKDIR/primary-c" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_LOG="$(git --git-dir="$WORKDIR/origin-c.git" log --oneline main)"
if [[ $RC -eq 3 ]] && grep -q "NOT pushed" <<< "$OUT" && grep -q "operator commit" <<< "$OUT"; then
    pass "operator commit ahead -> stops with exit 3 and names it"
else
    fail "operator commit ahead -> stops with exit 3 and names it (rc=$RC, out=$OUT)"
fi
if ! grep -q "resync installed Loom surfaces" <<< "$ORIGIN_LOG"; then
    pass "origin is untouched when stopping for an operator commit ahead"
else
    fail "origin is untouched when stopping for an operator commit ahead (origin_log=$ORIGIN_LOG)"
fi
if git -C "$WORKDIR/primary-c" cat-file -e "$OPERATOR_SHA" 2>/dev/null && \
   [[ "$(git -C "$WORKDIR/primary-c" log --format='%H' | sed -n '2p')" == "$OPERATOR_SHA" ]]; then
    pass "the operator's commit SHA is preserved verbatim (never rebased/recreated)"
else
    fail "the operator's commit SHA is preserved verbatim (never rebased/recreated)"
fi
if git -C "$WORKDIR/primary-c" log -1 --format='%s' | grep -q "resync installed Loom surfaces"; then
    pass "the resync commit itself was still made locally (just not pushed)"
else
    fail "the resync commit itself was still made locally (just not pushed)"
fi

echo ""
echo "=== (d) direct push rejected (origin advanced, no foreign local commits) -> branch + PR fallback ==="
gh_stub_reset
make_origin origin-d
make_primary origin-d primary-d
advance_origin origin-d other-d
printf 'updated\n' > "$WORKDIR/primary-d/.loom/hooks/foo.sh"
OUT="$(cd "$WORKDIR/primary-d" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_MAIN_LOG="$(git --git-dir="$WORKDIR/origin-d.git" log --oneline main)"
if [[ $RC -eq 0 ]] && grep -q "opened https://example.invalid/pr/999" <<< "$OUT"; then
    pass "rejected push falls back to a branch + PR and exits 0"
else
    fail "rejected push falls back to a branch + PR and exits 0 (rc=$RC, out=$OUT)"
fi
if ! grep -q "resync installed Loom surfaces" <<< "$ORIGIN_MAIN_LOG"; then
    pass "origin/<default> itself is never bypass-pushed — only the fallback branch carries the commit"
else
    fail "origin/<default> itself is never bypass-pushed (origin_main_log=$ORIGIN_MAIN_LOG)"
fi
SIDE_BRANCHES="$(git --git-dir="$WORKDIR/origin-d.git" for-each-ref --format='%(refname:short)' 'refs/heads/chore/*')"
if [[ "$SIDE_BRANCHES" == "chore/resync-installed" ]]; then
    pass "the STABLE chore/resync-installed branch (no timestamp suffix) was pushed to origin"
else
    fail "the STABLE chore/resync-installed branch (no timestamp suffix) was pushed to origin (got: $SIDE_BRANCHES)"
fi
FIRST_FALLBACK_SHA="$(git --git-dir="$WORKDIR/origin-d.git" rev-parse refs/heads/chore/resync-installed)"
if git --git-dir="$WORKDIR/origin-d.git" log -1 --format='%s' refs/heads/chore/resync-installed | grep -q "resync installed Loom surfaces"; then
    pass "the side branch on origin carries the resync commit"
else
    fail "the side branch on origin carries the resync commit"
fi
if grep -q "^gh pr create" "$GH_CALLS_LOG" 2>/dev/null; then
    pass "create-pr.sh's gh pr create was invoked for the fallback branch"
else
    fail "create-pr.sh's gh pr create was invoked for the fallback branch"
fi
if grep "^gh pr create" "$GH_CALLS_LOG" 2>/dev/null | grep -q -- "--label loom:review-requested"; then
    pass "the fallback PR is created with loom:review-requested so it enters the Judge queue"
else
    fail "the fallback PR is created with loom:review-requested (calls=$(cat "$GH_CALLS_LOG"))"
fi
if [[ -z "$(git -C "$WORKDIR/primary-d" status --porcelain)" ]] && \
   [[ "$(git -C "$WORKDIR/primary-d" rev-parse HEAD)" == "$(git -C "$WORKDIR/primary-d" rev-parse origin/main)" ]]; then
    pass "primary checkout resets back to origin's tip after the branch+PR fallback (never sits diverged)"
else
    fail "primary checkout resets back to origin's tip after the branch+PR fallback"
fi
if ! git -C "$WORKDIR/primary-d" show-ref --verify --quiet refs/heads/chore/resync-installed; then
    pass "no local chore/resync-installed branch is left behind in the primary checkout"
else
    fail "no local chore/resync-installed branch is left behind in the primary checkout"
fi
# The documented forensic signature (troubleshooting.md): the fallback writes
# exactly `loom:resync: chore: resync…` immediately followed by the reset,
# `loom:resync: updating HEAD`, on the default branch's reflog -- and
# never a `rebase`. Both are `loom:`-tagged (GIT_REFLOG_ACTION, #11566) so the
# daemon's out-of-band checkout detector does not report Loom's own landing
# as a `checkout.external_change`.
REFLOG="$(git -C "$WORKDIR/primary-d" reflog show --format='%gs' main)"
if [[ "$(sed -n '1p' <<< "$REFLOG")" == "loom:resync: updating HEAD" ]] && \
   [[ "$(sed -n '2p' <<< "$REFLOG")" == "loom:resync: chore: resync installed Loom surfaces" ]] && \
   ! grep -q "rebase" <<< "$REFLOG"; then
    pass "the default branch's reflog shows the documented loom:-tagged fallback signature (commit, then reset to origin) and no rebase"
else
    fail "the default branch's reflog shows the documented fallback signature (got: $(tr '\n' '|' <<< "$REFLOG"))"
fi

echo ""
echo "=== (d2) fallback again after the reset -> same side branch updated, existing PR adopted ==="
: > "$GH_CALLS_LOG"
printf 'https://example.invalid/pr/999\n' > "$GH_EXISTING_PR_FILE"   # the PR from (d) is still open
advance_origin origin-d other-d2                                       # origin moves on again
printf 'updated once more\n' > "$WORKDIR/primary-d/.loom/hooks/foo.sh"  # resync re-dirties the tree
OUT="$(cd "$WORKDIR/primary-d" && "$SCRIPT" 2>&1)"; RC=$?
SIDE_BRANCHES="$(git --git-dir="$WORKDIR/origin-d.git" for-each-ref --format='%(refname:short)' 'refs/heads/chore/*')"
SECOND_FALLBACK_SHA="$(git --git-dir="$WORKDIR/origin-d.git" rev-parse refs/heads/chore/resync-installed)"
if [[ $RC -eq 0 ]] && grep -q "opened https://example.invalid/pr/999" <<< "$OUT"; then
    pass "a repeated fallback exits 0 and reports the (adopted) PR"
else
    fail "a repeated fallback exits 0 and reports the (adopted) PR (rc=$RC, out=$OUT)"
fi
if [[ "$SIDE_BRANCHES" == "chore/resync-installed" ]] && [[ "$SECOND_FALLBACK_SHA" != "$FIRST_FALLBACK_SHA" ]] && \
   git --git-dir="$WORKDIR/origin-d.git" show "refs/heads/chore/resync-installed:.loom/hooks/foo.sh" | grep -q "updated once more"; then
    pass "the single side branch was force-with-lease-updated to the fresh commit (no second branch)"
else
    fail "the single side branch was force-with-lease-updated to the fresh commit (branches=$SIDE_BRANCHES, first=$FIRST_FALLBACK_SHA, second=$SECOND_FALLBACK_SHA)"
fi
if grep -q "^gh pr list" "$GH_CALLS_LOG" && ! grep -q "^gh pr create" "$GH_CALLS_LOG"; then
    pass "create-pr.sh adopted the existing open PR instead of opening a duplicate"
else
    fail "create-pr.sh adopted the existing open PR instead of opening a duplicate (calls=$(cat "$GH_CALLS_LOG"))"
fi
if ! grep -q "resync installed Loom surfaces" "$(git --git-dir="$WORKDIR/origin-d.git" log --oneline main | head -50 > "$WORKDIR/d2-main.log"; echo "$WORKDIR/d2-main.log")"; then
    pass "origin/<default> is still untouched after the repeated fallback"
else
    fail "origin/<default> is still untouched after the repeated fallback"
fi

echo ""
echo "=== (e) resync dirt + unrelated dirt -> refuses to commit ANYTHING ==="
gh_stub_reset
make_origin origin-e
make_primary origin-e primary-e
printf 'updated\n' > "$WORKDIR/primary-e/.loom/hooks/foo.sh"
printf 'unrelated\n' > "$WORKDIR/primary-e/scratch.txt"
BEFORE_SHA="$(git -C "$WORKDIR/primary-e" rev-parse HEAD)"
OUT="$(cd "$WORKDIR/primary-e" && "$SCRIPT" 2>&1)"; RC=$?
AFTER_SHA="$(git -C "$WORKDIR/primary-e" rev-parse HEAD)"
if [[ $RC -ne 0 ]] && grep -q "non-resync dirt" <<< "$OUT" && [[ "$BEFORE_SHA" == "$AFTER_SHA" ]]; then
    pass "unrelated dirt alongside resync output refuses to commit anything"
else
    fail "unrelated dirt alongside resync output refuses to commit anything (rc=$RC, out=$OUT)"
fi
if [[ -n "$(git -C "$WORKDIR/primary-e" status --porcelain)" ]]; then
    pass "the tree is left exactly as dirty as before (both files still uncommitted)"
else
    fail "the tree is left exactly as dirty as before"
fi

echo ""
echo "=== (f) --dry-run previews only, no mutation ==="
gh_stub_reset
make_origin origin-f
make_primary origin-f primary-f
printf 'updated\n' > "$WORKDIR/primary-f/.loom/hooks/foo.sh"
BEFORE_STATUS="$(git -C "$WORKDIR/primary-f" status --porcelain)"
BEFORE_SHA="$(git -C "$WORKDIR/primary-f" rev-parse HEAD)"
OUT="$(cd "$WORKDIR/primary-f" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
AFTER_STATUS="$(git -C "$WORKDIR/primary-f" status --porcelain)"
AFTER_SHA="$(git -C "$WORKDIR/primary-f" rev-parse HEAD)"
if [[ $RC -eq 0 ]] && grep -q "\[dry-run\]" <<< "$OUT" && \
   [[ "$BEFORE_STATUS" == "$AFTER_STATUS" ]] && [[ "$BEFORE_SHA" == "$AFTER_SHA" ]]; then
    pass "--dry-run previews without committing or pushing"
else
    fail "--dry-run previews without committing or pushing (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (g) invoked from a linked worktree -> refuses (mirrors #4563) ==="
gh_stub_reset
make_origin origin-g
make_primary origin-g primary-g
git -C "$WORKDIR/primary-g" worktree add -q -b feature/issue-1 "$WORKDIR/primary-g-wt" main
printf 'updated\n' > "$WORKDIR/primary-g/.loom/hooks/foo.sh"
OUT="$(cd "$WORKDIR/primary-g-wt" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -ne 0 ]] && grep -qi "linked git worktree" <<< "$OUT"; then
    pass "refuses to run from a linked worktree"
else
    fail "refuses to run from a linked worktree (rc=$RC, out=$OUT)"
fi
if [[ -n "$(git -C "$WORKDIR/primary-g" status --porcelain)" ]] && \
   [[ "$(git -C "$WORKDIR/primary-g" rev-parse HEAD)" != "" ]] && \
   ! git -C "$WORKDIR/primary-g" log -1 --format='%s' | grep -q "resync installed Loom surfaces"; then
    pass "the primary checkout's dirt is untouched by the refused worktree invocation"
else
    fail "the primary checkout's dirt is untouched by the refused worktree invocation"
fi

echo ""
echo "=== (h) --allow-worktree permits operating on the main checkout from a worktree ==="
OUT="$(cd "$WORKDIR/primary-g-wt" && "$SCRIPT" --allow-worktree 2>&1)"; RC=$?
ORIGIN_LOG="$(git --git-dir="$WORKDIR/origin-g.git" log --oneline main)"
if [[ $RC -eq 0 ]] && grep -qi "allow-worktree" <<< "$OUT" && grep -q "resync installed Loom surfaces" <<< "$ORIGIN_LOG"; then
    pass "--allow-worktree permits landing the commit from a linked worktree, warning loudly"
else
    fail "--allow-worktree permits landing the commit from a linked worktree, warning loudly (rc=$RC, out=$OUT)"
fi
git -C "$WORKDIR/primary-g" worktree remove --force "$WORKDIR/primary-g-wt" 2>/dev/null || true

echo ""
echo "=== (i) retired-but-unlisted pure-copy-surface path is excluded from the commit (#6613/#7336 parity) ==="
gh_stub_reset
make_origin origin-i
make_primary origin-i primary-i
# Only IS_LOOM_SOURCE_REPO=1 (a local defaults/ tree) activates this check.
# Committed as scaffolding FIRST so it isn't itself flagged as unrelated dirt
# when the actual test scenario below runs.
mkdir -p "$WORKDIR/primary-i/defaults/hooks" "$WORKDIR/primary-i/defaults/scripts"
printf 'placeholder\n' > "$WORKDIR/primary-i/defaults/hooks/placeholder.sh"
git -C "$WORKDIR/primary-i" add -A
git -C "$WORKDIR/primary-i" commit -q -m "scaffold: defaults/ tree"
git -C "$WORKDIR/primary-i" push -q origin main
# A legitimate resync change: tracked-and-modified, always included.
printf 'updated\n' > "$WORKDIR/primary-i/.loom/hooks/foo.sh"
# An untracked file matching the pure-copy-surface pattern with NO defaults/
# counterpart -- presumed retired-but-unlisted, must be excluded.
mkdir -p "$WORKDIR/primary-i/.loom/scripts"
printf 'ORPHAN\n' > "$WORKDIR/primary-i/.loom/scripts/some-retired-tool.sh"
OUT="$(cd "$WORKDIR/primary-i" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Excluded from the commit" <<< "$OUT" && grep -q "some-retired-tool.sh" <<< "$OUT"; then
    pass "retired-but-unlisted path is flagged and excluded, run still lands the legitimate change"
else
    fail "retired-but-unlisted path is flagged and excluded, run still lands the legitimate change (rc=$RC, out=$OUT)"
fi
ORIGIN_LOG_TREE="$(git --git-dir="$WORKDIR/origin-i.git" log -1 --format='%H' main | xargs -I{} git --git-dir="$WORKDIR/origin-i.git" ls-tree -r --name-only {})"
if ! grep -q "some-retired-tool.sh" <<< "$ORIGIN_LOG_TREE"; then
    pass "the retired-but-unlisted file was never actually committed"
else
    fail "the retired-but-unlisted file was never actually committed"
fi
# #8006/#8045: assert on CONTENT and HISTORY, never on path presence. Both
# make_primary (as `initial`) and the `scaffold: defaults/ tree` commit above
# push .loom/hooks/foo.sh to origin BEFORE the script under test runs, so the
# path is in origin's tree whether or not this run landed anything -- a
# presence grep here is vacuous.
ORIGIN_SUBJECT_I="$(git --git-dir="$WORKDIR/origin-i.git" log -1 --format='%s' main)"
ORIGIN_FOO_I="$(git --git-dir="$WORKDIR/origin-i.git" show "main:.loom/hooks/foo.sh" 2>/dev/null)"
if [[ "$ORIGIN_SUBJECT_I" == "chore: resync installed Loom surfaces" ]] && \
   [[ "$ORIGIN_FOO_I" == "updated" ]]; then
    pass "the legitimate resync-managed change was still committed and pushed (origin's tip IS the resync commit and carries the updated content)"
else
    fail "the legitimate resync-managed change was still committed and pushed (origin tip subject=$ORIGIN_SUBJECT_I, foo.sh=$ORIGIN_FOO_I)"
fi
if [[ -f "$WORKDIR/primary-i/.loom/scripts/some-retired-tool.sh" ]] && \
   [[ -n "$(git -C "$WORKDIR/primary-i" status --porcelain -- .loom/scripts/some-retired-tool.sh)" ]]; then
    pass "the excluded file is left untouched (still present, still untracked) for a human to reconcile"
else
    fail "the excluded file is left untouched (still present, still untracked) for a human to reconcile"
fi

echo ""
echo "=== (j) forge reports a pull_request rule on the default branch -> direct push skipped, branch + PR ==="
gh_stub_reset pull_request required_status_checks
make_origin origin-j
make_primary origin-j primary-j
# NO divergence: the bare origin WOULD accept a plain push -- exactly the case
# where a bypass-capable identity gets let through on a real forge.
printf 'updated\n' > "$WORKDIR/primary-j/.loom/hooks/foo.sh"
OUT="$(cd "$WORKDIR/primary-j" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_MAIN_LOG="$(git --git-dir="$WORKDIR/origin-j.git" log --oneline main)"
if [[ $RC -eq 0 ]] && grep -q "is protected" <<< "$OUT" && grep -q "opened https://example.invalid/pr/999" <<< "$OUT"; then
    pass "a protected default branch routes to the branch + PR path without attempting the direct push"
else
    fail "a protected default branch routes to the branch + PR path without attempting the direct push (rc=$RC, out=$OUT)"
fi
if ! grep -q "resync installed Loom surfaces" <<< "$ORIGIN_MAIN_LOG"; then
    pass "origin/<default> did NOT receive the commit even though it would have accepted the plain push"
else
    fail "origin/<default> did NOT receive the commit even though it would have accepted the plain push (origin_main_log=$ORIGIN_MAIN_LOG)"
fi
if git --git-dir="$WORKDIR/origin-j.git" show-ref --verify --quiet refs/heads/chore/resync-installed && \
   grep -q "^gh pr create" "$GH_CALLS_LOG"; then
    pass "the side branch was pushed and a PR opened for it"
else
    fail "the side branch was pushed and a PR opened for it (calls=$(cat "$GH_CALLS_LOG"))"
fi

echo ""
echo "=== (k) forge reports no rules but the push is accepted with a 'Bypassed rule violations' warning -> exit 4 ==="
gh_stub_reset
make_origin origin-k
make_primary origin-k primary-k
# Stand in for GitHub letting a bypass-capable identity through: a
# pre-receive hook (installed AFTER the seed push) that accepts the push but
# prints the warning GitHub prints. Git relays hook stderr to the client as
# `remote: ...` lines.
cat > "$WORKDIR/origin-k.git/hooks/pre-receive" <<'HOOK'
#!/usr/bin/env bash
echo "Bypassed rule violations for refs/heads/main:" >&2
echo "" >&2
echo "- Changes must be made through a pull request." >&2
exit 0
HOOK
chmod +x "$WORKDIR/origin-k.git/hooks/pre-receive"
printf 'updated\n' > "$WORKDIR/primary-k/.loom/hooks/foo.sh"
OUT="$(cd "$WORKDIR/primary-k" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_MAIN_LOG="$(git --git-dir="$WORKDIR/origin-k.git" log --oneline main)"
if [[ $RC -eq 4 ]] && grep -q "BYPASS PUSH DETECTED" <<< "$OUT" && grep -q "Bypassed rule violations" <<< "$OUT"; then
    pass "an accepted-but-bypassed push is reported as a loud failure (exit 4) quoting the forge's warning"
else
    fail "an accepted-but-bypassed push is reported as a loud failure (exit 4) quoting the forge's warning (rc=$RC, out=$OUT)"
fi
if grep -q "resync installed Loom surfaces" <<< "$ORIGIN_MAIN_LOG"; then
    pass "the bypassed commit is left on origin (never force-pushed away) and the failure says so"
else
    fail "the bypassed commit is left on origin (never force-pushed away) (origin_main_log=$ORIGIN_MAIN_LOG)"
fi

echo ""
echo "=== (l) re-run idempotency: fetch fails after the commit, then a clean-tree re-run lands it ==="
gh_stub_reset
make_origin origin-l
make_primary origin-l primary-l
printf 'updated\n' > "$WORKDIR/primary-l/.loom/hooks/foo.sh"
git -C "$WORKDIR/primary-l" remote set-url origin "$WORKDIR/does-not-exist.git"
OUT="$(cd "$WORKDIR/primary-l" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 1 ]] && grep -q "Could not fetch" <<< "$OUT" && \
   git -C "$WORKDIR/primary-l" log -1 --format='%s' | grep -q "resync installed Loom surfaces" && \
   [[ -z "$(git -C "$WORKDIR/primary-l" status --porcelain)" ]]; then
    pass "a fetch failure after the commit exits 1 with the resync commit left local (tree now clean)"
else
    fail "a fetch failure after the commit exits 1 with the resync commit left local (rc=$RC, out=$OUT)"
fi
STRANDED_SHA="$(git -C "$WORKDIR/primary-l" rev-parse HEAD)"
git -C "$WORKDIR/primary-l" remote set-url origin "https://github.com/example/land-resync-fixture.git"
OUT="$(cd "$WORKDIR/primary-l" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_LOG="$(git --git-dir="$WORKDIR/origin-l.git" log --format='%H %s' main)"
if [[ $RC -eq 0 ]] && grep -q "from an earlier run" <<< "$OUT" && grep -q "pushed" <<< "$OUT" && \
   grep -q "^$STRANDED_SHA chore: resync installed Loom surfaces" <<< "$ORIGIN_LOG"; then
    pass "the clean-tree re-run lands the stranded commit (same SHA, no rebase) instead of reporting 'nothing to land'"
else
    fail "the clean-tree re-run lands the stranded commit (rc=$RC, out=$OUT, origin_log=$ORIGIN_LOG)"
fi
OUT="$(cd "$WORKDIR/primary-l" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "nothing to land" <<< "$OUT"; then
    pass "a third run, with everything landed, is a clean no-op"
else
    fail "a third run, with everything landed, is a clean no-op (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (l2) clean tree, only an operator commit ahead of origin -> no-op, untouched ==="
gh_stub_reset
make_origin origin-l2
make_primary origin-l2 primary-l2
git -C "$WORKDIR/primary-l2" config user.email "operator@example.com"
printf 'operator change\n' > "$WORKDIR/primary-l2/operator-file.txt"
git -C "$WORKDIR/primary-l2" add -A
git -C "$WORKDIR/primary-l2" commit -q -m "operator: local tooling commit"
git -C "$WORKDIR/primary-l2" config user.email "$LOOM_EMAIL"
OPERATOR_SHA="$(git -C "$WORKDIR/primary-l2" rev-parse HEAD)"
OUT="$(cd "$WORKDIR/primary-l2" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_LOG="$(git --git-dir="$WORKDIR/origin-l2.git" log --format='%H' main)"
if [[ $RC -eq 0 ]] && grep -q "nothing to land" <<< "$OUT" && grep -q "operator work" <<< "$OUT" && \
   ! grep -q "$OPERATOR_SHA" <<< "$ORIGIN_LOG" && \
   [[ "$(git -C "$WORKDIR/primary-l2" rev-parse HEAD)" == "$OPERATOR_SHA" ]]; then
    pass "an operator's unpushed commit on a clean tree is neither pushed nor touched"
else
    fail "an operator's unpushed commit on a clean tree is neither pushed nor touched (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (m) the rules API call FAILS (non-zero exit) -> treated as protected: direct push skipped, branch + PR ==="
gh_stub_reset
touch "$GH_RULES_FAIL_FILE"
make_origin origin-m
make_primary origin-m primary-m
# NO divergence and NO rules answer at all: the bare origin WOULD accept a
# plain push. Before the fail-closed narrowing, "the rules call failed" and
# "the forge reported no rules" were indistinguishable, so a transient REST
# failure with a bypass-capable identity still bypass-pushed (#6646).
printf 'updated\n' > "$WORKDIR/primary-m/.loom/hooks/foo.sh"
OUT="$(cd "$WORKDIR/primary-m" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_MAIN_LOG="$(git --git-dir="$WORKDIR/origin-m.git" log --oneline main)"
if [[ $RC -eq 0 ]] && grep -q "fail closed" <<< "$OUT" && grep -q "opened https://example.invalid/pr/999" <<< "$OUT"; then
    pass "a FAILED rules lookup is treated as protected and routes to the branch + PR path (fail closed)"
else
    fail "a FAILED rules lookup is treated as protected and routes to the branch + PR path (fail closed) (rc=$RC, out=$OUT)"
fi
if ! grep -q "resync installed Loom surfaces" <<< "$ORIGIN_MAIN_LOG" && \
   git --git-dir="$WORKDIR/origin-m.git" show-ref --verify --quiet refs/heads/chore/resync-installed; then
    pass "origin/<default> did NOT receive the commit (no direct push was attempted); the side branch was pushed instead"
else
    fail "origin/<default> did NOT receive the commit (no direct push was attempted); the side branch was pushed instead (origin_main_log=$ORIGIN_MAIN_LOG)"
fi
if grep -q "rules/branches/main" "$GH_CALLS_LOG" && ! grep -q "branches/main/protection" "$GH_CALLS_LOG"; then
    pass "the rules endpoint was consulted and its failure short-circuited (no legacy /protection lookup could downgrade it to 'unprotected')"
else
    fail "the rules endpoint was consulted and its failure short-circuited (calls=$(cat "$GH_CALLS_LOG"))"
fi

echo ""
echo "=== (n) untracked .loom/gh-config/ + .loom/gh-config-by-owner/ dirt is excluded, unconditionally (#7818) ==="
gh_stub_reset
make_origin origin-n
make_primary origin-n primary-n
printf 'updated\n' > "$WORKDIR/primary-n/.loom/hooks/foo.sh"
# Simulate a host whose .gitignore is missing the corresponding entries: both
# credential trees show up as ordinary untracked dirt.
mkdir -p "$WORKDIR/primary-n/.loom/gh-config" "$WORKDIR/primary-n/.loom/gh-config-by-owner/some-owner"
printf 'oauth_token: ghs_live_dummy\n' > "$WORKDIR/primary-n/.loom/gh-config/hosts.yml"
printf 'oauth_token: ghs_live_dummy2\n' > "$WORKDIR/primary-n/.loom/gh-config-by-owner/some-owner/hosts.yml"
OUT="$(cd "$WORKDIR/primary-n" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Excluded from the commit" <<< "$OUT" && \
   grep -q "gh-config" <<< "$OUT" && ! grep -qi "refusing to land" <<< "$OUT"; then
    pass "credential dirt is reported as excluded, not as blocking foreign dirt"
else
    fail "credential dirt is reported as excluded, not as blocking foreign dirt (rc=$RC, out=$OUT)"
fi
ORIGIN_TREE_N="$(git --git-dir="$WORKDIR/origin-n.git" log -1 --format='%H' main | xargs -I{} git --git-dir="$WORKDIR/origin-n.git" ls-tree -r --name-only {})"
if ! grep -q "gh-config" <<< "$ORIGIN_TREE_N"; then
    pass "neither credential tree was ever committed to origin"
else
    fail "neither credential tree was ever committed to origin (tree=$ORIGIN_TREE_N)"
fi
# #8006: assert on CONTENT and HISTORY, never on path presence. make_primary
# commits .loom/hooks/foo.sh (as `initial`) and pushes it BEFORE this case
# modifies it, so the path is in origin's tree whether or not this run landed
# anything -- a presence grep here passed even against the pre-#7818 script,
# which treated the credential dirt as blocking foreign dirt and committed
# nothing at all.
ORIGIN_SUBJECT_N="$(git --git-dir="$WORKDIR/origin-n.git" log -1 --format='%s' main)"
ORIGIN_FOO_N="$(git --git-dir="$WORKDIR/origin-n.git" show "main:.loom/hooks/foo.sh" 2>/dev/null)"
if [[ "$ORIGIN_SUBJECT_N" == "chore: resync installed Loom surfaces" ]] && \
   [[ "$ORIGIN_FOO_N" == "updated" ]]; then
    pass "the legitimate resync-managed change still landed (origin's tip IS the resync commit and carries the updated content)"
else
    fail "the legitimate resync-managed change still landed (origin tip subject=$ORIGIN_SUBJECT_N, foo.sh=$ORIGIN_FOO_N)"
fi
if [[ -f "$WORKDIR/primary-n/.loom/gh-config/hosts.yml" ]] && \
   [[ -f "$WORKDIR/primary-n/.loom/gh-config-by-owner/some-owner/hosts.yml" ]] && \
   [[ -n "$(git -C "$WORKDIR/primary-n" status --porcelain -- .loom/gh-config .loom/gh-config-by-owner)" ]]; then
    pass "the credential files are left on disk, still untracked (never touched by git add)"
else
    fail "the credential files are left on disk, still untracked (never touched by git add)"
fi

echo ""
echo "=== (o) a TRACKED .loom/gh-config/ path is a HARD STOP, not a warning (#8004) ==="
gh_stub_reset
make_origin origin-o
make_primary origin-o primary-o
# The state the #7818 incident left behind: the credential file is already in
# the index (and on origin), so no .gitignore entry can ever apply to it.
mkdir -p "$WORKDIR/primary-o/.loom/gh-config"
printf 'oauth_token: ghs_live_dummy\n' > "$WORKDIR/primary-o/.loom/gh-config/hosts.yml"
git -C "$WORKDIR/primary-o" add -f .loom/gh-config/hosts.yml
git -C "$WORKDIR/primary-o" commit -q -m "oops: committed the GH_CONFIG_DIR tree"
git -C "$WORKDIR/primary-o" push -q origin main
# The daemon re-mints the token, so the tracked file goes dirty alongside an
# ordinary resync change.
printf 'oauth_token: ghs_live_dummy_rotated\n' > "$WORKDIR/primary-o/.loom/gh-config/hosts.yml"
printf 'updated\n' > "$WORKDIR/primary-o/.loom/hooks/foo.sh"
OUT="$(cd "$WORKDIR/primary-o" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 1 ]] && grep -qi "refusing to land" <<< "$OUT" && grep -q "TRACKED" <<< "$OUT" && \
   grep -q "\.loom/gh-config/hosts\.yml" <<< "$OUT"; then
    pass "a tracked credential path stops the run (exit 1) instead of being warned about"
else
    fail "a tracked credential path stops the run (exit 1) instead of being warned about (rc=$RC, out=$OUT)"
fi
if grep -q "rm --cached" <<< "$OUT" && grep -qi "rotate" <<< "$OUT"; then
    pass "the refusal names both remediation steps (git rm --cached, rotate the credential)"
else
    fail "the refusal names both remediation steps (git rm --cached, rotate the credential) (out=$OUT)"
fi
ORIGIN_LOG_O="$(git --git-dir="$WORKDIR/origin-o.git" log --oneline main)"
if ! grep -q "resync installed Loom surfaces" <<< "$ORIGIN_LOG_O" && \
   [[ -z "$(git -C "$WORKDIR/primary-o" log --oneline "origin/main..main" 2>/dev/null)" ]]; then
    pass "nothing was committed or pushed while a tracked credential path is present"
else
    fail "nothing was committed or pushed while a tracked credential path is present (origin_log=$ORIGIN_LOG_O)"
fi
if [[ "$(< "$WORKDIR/primary-o/.loom/gh-config/hosts.yml")" == "oauth_token: ghs_live_dummy_rotated" ]]; then
    pass "the credential file itself is left untouched on disk (the script only refuses)"
else
    fail "the credential file itself is left untouched on disk (the script only refuses)"
fi

echo ""
echo "=== (o2) after 'git rm --cached' the same path is back to the untracked, non-blocking case (#8004) ==="
gh_stub_reset
# Remediation step 1 from the refusal message, applied to the (o) fixture.
git -C "$WORKDIR/primary-o" rm -q --cached -r -- .loom/gh-config
OUT="$(cd "$WORKDIR/primary-o" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Excluded from the commit" <<< "$OUT" && ! grep -qi "refusing to land" <<< "$OUT"; then
    pass "an untracked-again credential path is excluded, not blocking"
else
    fail "an untracked-again credential path is excluded, not blocking (rc=$RC, out=$OUT)"
fi
ORIGIN_TREE_O="$(git --git-dir="$WORKDIR/origin-o.git" log -1 --format='%H' main | xargs -I{} git --git-dir="$WORKDIR/origin-o.git" ls-tree -r --name-only {})"
# #8006/#8045: the ABSENCE half below is a genuine check, but "the legitimate
# change landed" must be read off CONTENT and HISTORY: the `oops: committed the
# GH_CONFIG_DIR tree` commit already pushed .loom/hooks/foo.sh to origin, so a
# presence grep passes even when this run commits nothing at all.
ORIGIN_SUBJECT_O="$(git --git-dir="$WORKDIR/origin-o.git" log -1 --format='%s' main)"
ORIGIN_FOO_O="$(git --git-dir="$WORKDIR/origin-o.git" show "main:.loom/hooks/foo.sh" 2>/dev/null)"
if [[ "$ORIGIN_SUBJECT_O" == "chore: resync installed Loom surfaces" ]] && \
   [[ "$ORIGIN_FOO_O" == "updated" ]] && ! grep -q "gh-config" <<< "$ORIGIN_TREE_O"; then
    pass "the legitimate resync change landed and the credential path is no longer tracked on origin"
else
    fail "the legitimate resync change landed and the credential path is no longer tracked on origin (origin tip subject=$ORIGIN_SUBJECT_O, foo.sh=$ORIGIN_FOO_O, tree=$ORIGIN_TREE_O)"
fi
if [[ -f "$WORKDIR/primary-o/.loom/gh-config/hosts.yml" ]]; then
    pass "the credential file is still on disk after the untracking (git rm --cached keeps it)"
else
    fail "the credential file is still on disk after the untracking (git rm --cached keeps it)"
fi

echo ""
echo "=== (p) with NO .gitignore, every credential-class path is excluded, not just gh-config (#8005) ==="
gh_stub_reset
make_origin origin-p
make_primary origin-p primary-p
P="$WORKDIR/primary-p"
# The acceptance state #8005 names: .gitignore absent ENTIRELY, so the
# script's own class check is the only thing between these files and a commit.
rm -f "$P/.gitignore"
mkdir -p "$P/.loom/tokens" "$P/.loom/api-keys/zai" "$P/.loom/claude-config/builder-1"
printf 'sk-ant-oat-dummy\n' > "$P/.loom/tokens/acct-1.token"
printf 'ACCOUNT_1_TOKEN=sk-ant-oat-dummy\n' > "$P/.loom/accounts.env"
printf 'API_KEY=dummy\n' > "$P/.loom/api-keys/zai/acct.env"
printf '{"claudeAiOauth":"dummy"}\n' > "$P/.loom/claude-config/builder-1/.credentials.json"
printf 'updated\n' > "$P/.loom/hooks/foo.sh"
if [[ ! -e "$P/.gitignore" ]] && ! git -C "$P" check-ignore -q .loom/tokens/acct-1.token; then
    pass "fixture has no .gitignore: the credential files are plain untracked dirt"
else
    fail "fixture still ignores the credential files — this case would pass regardless of the script"
fi
OUT="$(cd "$P" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Excluded from the commit" <<< "$OUT" && ! grep -qi "refusing to land" <<< "$OUT"; then
    pass "all four credential stores are excluded as credential dirt, not refused as foreign dirt"
else
    fail "all four credential stores are excluded as credential dirt, not refused as foreign dirt (rc=$RC, out=$OUT)"
fi
for cred in .loom/tokens/acct-1.token .loom/accounts.env .loom/api-keys/zai/acct.env \
    .loom/claude-config/builder-1/.credentials.json; do
    if grep -qF "$cred" <<< "$OUT"; then
        pass "$cred is named in the exclusion report"
    else
        fail "$cred is named in the exclusion report (out=$OUT)"
    fi
done
ORIGIN_TREE_P="$(git --git-dir="$WORKDIR/origin-p.git" ls-tree -r --name-only main)"
if ! grep -qE '\.loom/(tokens|accounts\.env|api-keys|claude-config)' <<< "$ORIGIN_TREE_P"; then
    pass "no credential-class path was committed to origin"
else
    fail "no credential-class path was committed to origin (tree=$ORIGIN_TREE_P)"
fi
if [[ "$(git --git-dir="$WORKDIR/origin-p.git" log -1 --format='%s' main)" == "chore: resync installed Loom surfaces" ]] && \
   [[ "$(git --git-dir="$WORKDIR/origin-p.git" show main:.loom/hooks/foo.sh 2>/dev/null)" == "updated" ]]; then
    pass "the legitimate resync change still landed alongside the excluded credentials"
else
    fail "the legitimate resync change still landed alongside the excluded credentials"
fi

echo ""
echo "=== (p2) a TRACKED .loom/tokens/ path is a hard stop, like tracked gh-config (#8004/#8005) ==="
gh_stub_reset
make_origin origin-p2
make_primary origin-p2 primary-p2
P2="$WORKDIR/primary-p2"
mkdir -p "$P2/.loom/tokens"
printf 'sk-ant-oat-dummy\n' > "$P2/.loom/tokens/acct-1.token"
git -C "$P2" add -f .loom/tokens/acct-1.token
git -C "$P2" commit -q -m "oops: committed the token pool"
git -C "$P2" push -q origin main
printf 'sk-ant-oat-rotated\n' > "$P2/.loom/tokens/acct-1.token"
printf 'updated\n' > "$P2/.loom/hooks/foo.sh"
OUT="$(cd "$P2" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 1 ]] && grep -q "TRACKED" <<< "$OUT" && grep -qF ".loom/tokens/acct-1.token" <<< "$OUT" && \
   ! grep -q "resync installed Loom surfaces" <<< "$(git --git-dir="$WORKDIR/origin-p2.git" log --oneline main)"; then
    pass "a tracked token-pool file stops the run and nothing is committed or pushed"
else
    fail "a tracked token-pool file stops the run and nothing is committed or pushed (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (p3) with NO .gitignore, .loom/account-health.{json,lock} is never staged either (#8005) ==="
gh_stub_reset
make_origin origin-p3
make_primary origin-p3 primary-p3
P3="$WORKDIR/primary-p3"
rm -f "$P3/.gitignore"
printf '{"acct-1":"rate_limited"}\n' > "$P3/.loom/account-health.json"
: > "$P3/.loom/account-health.lock"
printf 'updated\n' > "$P3/.loom/hooks/foo.sh"
OUT="$(cd "$P3" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 1 ]] && grep -qi "refusing to land" <<< "$OUT" && \
   ! grep -q "account-health" <<< "$(git --git-dir="$WORKDIR/origin-p3.git" ls-tree -r --name-only main)" && \
   [[ -z "$(git -C "$P3" diff --cached --name-only)" ]]; then
    pass "account-health files are refused as foreign dirt: nothing staged, nothing committed"
else
    fail "account-health files are refused as foreign dirt: nothing staged, nothing committed (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (p4) a sibling-renamed credential dir (.loom/tokens.disabled-<ts>/) is excluded when untracked, hard-stop when tracked (#9134) ==="
gh_stub_reset
make_origin origin-p4
make_primary origin-p4 primary-p4
P4="$WORKDIR/primary-p4"
mkdir -p "$P4/.loom/tokens.disabled-20260101T000000Z"
printf 'sk-ant-oat-dummy\n' > "$P4/.loom/tokens.disabled-20260101T000000Z/acct-1.token"
printf 'updated\n' > "$P4/.loom/hooks/foo.sh"
if ! git -C "$P4" check-ignore -q .loom/tokens.disabled-20260101T000000Z/acct-1.token; then
    pass "fixture's sibling-renamed pool dir is plain untracked dirt (not caught by .gitignore alone)"
else
    fail "fixture's sibling-renamed pool dir is already gitignored — this case would pass regardless of the script"
fi
OUT="$(cd "$P4" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Excluded from the commit" <<< "$OUT" && \
   grep -qF ".loom/tokens.disabled-20260101T000000Z/acct-1.token" <<< "$OUT"; then
    pass "the sibling-renamed pool dir is excluded as credential dirt, not staged as foreign dirt"
else
    fail "the sibling-renamed pool dir is excluded as credential dirt, not staged as foreign dirt (rc=$RC, out=$OUT)"
fi
ORIGIN_TREE_P4="$(git --git-dir="$WORKDIR/origin-p4.git" ls-tree -r --name-only main)"
if ! grep -q "tokens.disabled-20260101T000000Z" <<< "$ORIGIN_TREE_P4"; then
    pass "no sibling-renamed pool path was committed to origin"
else
    fail "no sibling-renamed pool path was committed to origin (tree=$ORIGIN_TREE_P4)"
fi

echo ""
echo "=== (p5) a TRACKED sibling-renamed credential dir is a hard stop too (#9134) ==="
gh_stub_reset
make_origin origin-p5
make_primary origin-p5 primary-p5
P5="$WORKDIR/primary-p5"
mkdir -p "$P5/.loom/tokens.disabled-20260101T000000Z"
printf 'sk-ant-oat-dummy\n' > "$P5/.loom/tokens.disabled-20260101T000000Z/acct-1.token"
git -C "$P5" add -f .loom/tokens.disabled-20260101T000000Z/acct-1.token
git -C "$P5" commit -q -m "oops: committed the renamed token pool"
git -C "$P5" push -q origin main
printf 'sk-ant-oat-rotated\n' > "$P5/.loom/tokens.disabled-20260101T000000Z/acct-1.token"
printf 'updated\n' > "$P5/.loom/hooks/foo.sh"
OUT="$(cd "$P5" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 1 ]] && grep -q "TRACKED" <<< "$OUT" && \
   grep -qF ".loom/tokens.disabled-20260101T000000Z/acct-1.token" <<< "$OUT" && \
   ! grep -q "resync installed Loom surfaces" <<< "$(git --git-dir="$WORKDIR/origin-p5.git" log --oneline main)"; then
    pass "a tracked sibling-renamed pool file stops the run and nothing is committed or pushed"
else
    fail "a tracked sibling-renamed pool file stops the run and nothing is committed or pushed (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (q) resync output under .agents/skills/ and in .gitignore lands, not refused as dirt (#9345) ==="
gh_stub_reset
make_origin origin-q
make_primary origin-q primary-q
Q="$WORKDIR/primary-q"
# The exact reproduce case from #9345: a plain `resync-installed.sh` run on a
# current defaults/ touches `.agents/skills/*` (resync_agent_skills(), #8673)
# and regenerates the loom-daemon-managed `.gitignore` block (#4280). Before
# the allowlist fix those were classified as "non-resync dirt" and this script
# refused to land its own sibling's ordinary output.
Q_SKILL=.agents/skills/loom-builder-pr/SKILL.md
Q_SOURCE="$WORKDIR/skill-source"
mkdir -p "$Q_SOURCE/defaults/hooks" "$Q_SOURCE/defaults/${Q_SKILL%/*}" "$Q/${Q_SKILL%/*}"
printf '.loom/loom-source-path\n' >> "$Q/.git/info/exclude"
printf '%s\n' "$Q_SOURCE" > "$Q/.loom/loom-source-path"
# The generator's real shape (#17962): a closed frontmatter, then the marker.
printf -- '---\nname: loom-builder-pr\n---\n<!-- loom-managed-skill -->\nbuilder skill\n' > "$Q_SOURCE/defaults/$Q_SKILL"
Q_GUIDE="${Q_SKILL%/*}/"'guide\notes.md'
printf 'shipped reference\n' > "$Q_SOURCE/defaults/$Q_GUIDE"
git -C "$Q_SOURCE" init -q -b main
git -C "$Q_SOURCE" config user.name "$LOOM_NAME"
git -C "$Q_SOURCE" config user.email "$LOOM_EMAIL"
git -C "$Q_SOURCE" add -- defaults
git -C "$Q_SOURCE" commit -qm 'Ship the skill and its reference'
printf '{"loom_commit":"%s"}\n' "$(git -C "$Q_SOURCE" rev-parse HEAD)" > "$Q/.loom/install-metadata.json"
cp "$Q_SOURCE/defaults/$Q_GUIDE" "$Q/$Q_GUIDE"
cp "$Q_SOURCE/defaults/$Q_SKILL" "$Q/$Q_SKILL"
printf '# BEGIN LOOM-MANAGED\n.loom/tokens*\n# END LOOM-MANAGED\n' > "$Q/.gitignore"
printf 'updated\n' > "$Q/.loom/hooks/foo.sh"
OUT="$(cd "$Q" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -Fxq "[dry-run]     $(printf '%q' "$Q_GUIDE")" <<< "$OUT"; then
    pass "the dry run lists a literal backslash in one shell-quoted filename"
else
    fail "the reference was refused or misprinted (rc=$RC, out=$OUT)"
fi
git --literal-pathspecs -C "$Q" add -N -- "$Q_GUIDE"
OUT="$(cd "$Q" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && ! grep -qi "refusing to land" <<< "$OUT"; then
    pass "a run touching .agents/skills/* and .gitignore is not refused as non-resync dirt"
else
    fail "a run touching .agents/skills/* and .gitignore is not refused as non-resync dirt (rc=$RC, out=$OUT)"
fi
ORIGIN_TREE_Q="$(git --git-dir="$WORKDIR/origin-q.git" ls-tree -r --name-only main)"
if grep -qF ".agents/skills/loom-builder-pr/SKILL.md" <<< "$ORIGIN_TREE_Q" && \
   grep -qxF ".gitignore" <<< "$ORIGIN_TREE_Q" && \
   cmp -s <(git --git-dir="$WORKDIR/origin-q.git" show "main:$Q_GUIDE") "$Q_SOURCE/defaults/$Q_GUIDE"; then
    pass "the skill, intent-to-add reference and .gitignore landed in the resync commit"
else
    fail "the landed tree differs from the released files (tree=$ORIGIN_TREE_Q)"
fi
if [[ "$(git --git-dir="$WORKDIR/origin-q.git" log -1 --format='%s' main)" == "chore: resync installed Loom surfaces" ]]; then
    pass "they landed under the resync subject, not a hand-made commit"
else
    fail "they landed under the resync subject, not a hand-made commit"
fi

echo ""
# Retaining the marker does not make a local edit part of the release.
printf 'local edit\n' >> "$Q/$Q_SKILL"
Q_HEAD="$(git -C "$Q" rev-parse HEAD)"
OUT="$(cd "$Q" && "$SCRIPT" --source "$Q_SOURCE" 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$Q_SKILL"* \
    && "$(git -C "$Q" rev-parse HEAD)" == "$Q_HEAD" \
    && "$(git --git-dir="$WORKDIR/origin-q.git" rev-parse main)" == "$Q_HEAD" ]]; then
    pass "a marker-bearing local skill edit differs from the shipped content and is refused"
else
    fail "accepted local changes to a generated skill (rc=$RC, out=$OUT)"
fi

git -C "$Q" add -- "$Q_SKILL"
git -C "$Q" update-index --assume-unchanged -- "$Q_SKILL"
cp "$Q_SOURCE/defaults/$Q_SKILL" "$Q/$Q_SKILL"
Q_INDEX="$(git -C "$Q" write-tree)"
OUT="$(cd "$Q" && "$SCRIPT" --source "$Q_SOURCE" 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$Q_SKILL"* \
    && "$(git -C "$Q" write-tree)" == "$Q_INDEX" && "$(git -C "$Q" rev-parse HEAD)" == "$Q_HEAD" ]]; then
    pass "release bytes in the working copy cannot publish a hidden staged skill edit"
else
    fail "accepted a different staged version of the skill (rc=$RC, out=$OUT)"
fi
git -C "$Q" update-index --no-assume-unchanged -- "$Q_SKILL"
git -C "$Q" restore --staged -- "$Q_SKILL"
chmod +x "$Q/$Q_SKILL"
OUT="$(cd "$Q" && "$SCRIPT" --source "$Q_SOURCE" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$Q_SKILL"* ]]; then
    pass "a mode-only skill edit is refused even when its bytes match the release"
else
    fail "accepted a local executable-bit change to a generated skill (rc=$RC, out=$OUT)"
fi
rm "$Q/$Q_SKILL"
OUT="$(cd "$Q" && "$SCRIPT" --source "$Q_SOURCE" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$Q_SKILL"* ]]; then
    pass "deleting a still-shipped skill is refused"
else
    fail "accepted the deletion of a still-shipped skill (rc=$RC, out=$OUT)"
fi
mv "$Q_SOURCE/defaults/${Q_SKILL%/*}" "$Q_SOURCE/defaults/.agents/skills/loom-survivor"
git -C "$Q_SOURCE" add -A
git -C "$Q_SOURCE" commit -qm 'Retire the old skill'
OUT="$(cd "$Q" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$Q_SKILL"* ]]; then
    pass "a newer checkout cannot authorize retirement before that release is installed"
else
    fail "landing used the checkout tip instead of the recorded release (rc=$RC, out=$OUT)"
fi
printf '{"loom_commit":"%s"}\n' "$(git -C "$Q_SOURCE" rev-parse HEAD)" > "$Q/.loom/install-metadata.json"
git -C "$Q" add -- .loom/install-metadata.json
git -C "$Q" commit -qm 'Scaffold the new release stamp'
OUT="$(cd "$Q" && "$SCRIPT" --source "$Q_SOURCE" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$OUT" == *"Would commit 1 resync-managed path(s)"* && "$OUT" == *"$Q_SKILL"* ]]; then
    pass "the deletion of a marked skill retired from a populated release is accepted"
else
    fail "refused a released skill retirement (rc=$RC, out=$OUT)"
fi

# (#17962) The same predicate, both ways. A skill whose HEAD copy only QUOTES
# the marker is not the installer's retirement, so its deletion is never
# resync output -- here beside a genuine one, which it takes down with it.
# A genuine one checked out with CRLF still is.
git -C "$Q" restore -- "$Q_SKILL"
Q_NOTE=.agents/skills/loom-notes/SKILL.md
Q_CRLF=.agents/skills/loom-crlf/SKILL.md
mkdir -p "$Q/${Q_NOTE%/*}" "$Q/${Q_CRLF%/*}"
printf '%s\n' '---' 'name: loom-notes' '---' '# My notes' '' '```' '<!-- loom-managed-skill -->' '```' > "$Q/$Q_NOTE"
printf '%s\r\n' '---' 'name: loom-crlf' '---' '<!-- loom-managed-skill -->' 'crlf skill' > "$Q/$Q_CRLF"
git -C "$Q" add -- "$Q_NOTE" "$Q_CRLF"
git -C "$Q" commit -qm 'a consumer note quoting the marker, and a CRLF copy of a generated skill'
rm "$Q/$Q_NOTE"
OUT="$(cd "$Q" && "$SCRIPT" --source "$Q_SOURCE" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$Q_NOTE"* ]]; then
    pass "a deleted skill whose HEAD copy only quotes the marker is refused as non-resync dirt"
else
    fail "accepted the deletion of a skill that only quotes the marker (rc=$RC, out=$OUT)"
fi
git -C "$Q" restore -- "$Q_NOTE"
rm "$Q/$Q_CRLF"
OUT="$(cd "$Q" && "$SCRIPT" --source "$Q_SOURCE" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$OUT" == *"Would commit 1 resync-managed path(s)"* && "$OUT" == *"$Q_CRLF"* ]]; then
    pass "a deleted skill whose HEAD copy is a CRLF generated file is accepted as the installer's retirement"
else
    fail "refused a CRLF generated skill retirement (rc=$RC, out=$OUT)"
fi
git -C "$Q" restore -- "$Q_CRLF"
# A tracked link whose target text has the generated shape. Its blob reads
# like a generated file, but the installer never unlinks a symlink.
Q_LINK=.agents/skills/loom-link/SKILL.md
mkdir -p "$Q/${Q_LINK%/*}"
ln -s -- "$(printf '%s\n' '---' 'name: loom-link' '---' '<!-- loom-managed-skill -->')" "$Q/$Q_LINK"
git -C "$Q" add -- "$Q_LINK"
git -C "$Q" commit -qm 'a consumer link whose target reads as a generated skill'
assert_link="$(git -C "$Q" ls-tree HEAD -- "$Q_LINK")"
[[ "$assert_link" == '120000 blob '* ]] || fail "fixture: $Q_LINK is not tracked as a symlink ($assert_link)"
rm "$Q/$Q_LINK"
OUT="$(cd "$Q" && "$SCRIPT" --source "$Q_SOURCE" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$Q_LINK"* ]]; then
    pass "a deleted symlink is refused, whatever its target text reads as"
else
    fail "accepted the deletion of a tracked symlink (rc=$RC, out=$OUT)"
fi
git -C "$Q" restore -- "$Q_LINK"
rm "$Q/$Q_SKILL"

git -C "$Q" add -u -- "$Q_SKILL"
OUT="$(cd "$Q" && "$SCRIPT" --source "$Q_SOURCE" 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$OUT" == *"pushed"* ]] \
    && [[ "$(git --git-dir="$WORKDIR/origin-q.git" diff-tree --no-commit-id --name-status -r main)" == $'D\t'"$Q_SKILL" ]]; then
    pass "an already staged retirement lands without re-adding the deleted path"
else
    fail "could not land an already staged retirement (rc=$RC, out=$OUT)"
fi

echo "=== (q2) the a9da48c2 footprint: a whole token-pool COPY beside real resync output (#9141) ==="
gh_stub_reset
make_origin origin-q2
make_primary origin-q2 primary-q2
Q2="$WORKDIR/primary-q2"
# Reconstructs the leak commit's actual shape: a legitimate resync surface
# (.loom/install-metadata.json) plus the ENTIRE sibling token-pool directory
# `.loom/tokens.shadow-disabled-<ts>/` -- .token files AND the pool's
# bookkeeping files, none of which is the exact path `.loom/tokens`. No
# .gitignore at all, so the script's own credential class is the only thing
# between these files and a public commit.
rm -f "$Q2/.gitignore"
POOL="$Q2/.loom/tokens.shadow-disabled-20260926T021559Z"
mkdir -p "$POOL"
printf 'sk-ant-oat01-dummy\n' > "$POOL/acct-1.token"
printf 'sk-ant-oat01-dummy\n' > "$POOL/acct-2.token"
printf 'acct-1\nacct-2\n'     > "$POOL/.ranking"
printf '{}\n'                 > "$POOL/.ranking.classes.json"
printf '1\n'                  > "$POOL/.rotation_cursor"
: > "$POOL/.bad_tokens"
printf '{"loom_version":"0.19.556"}\n' > "$Q2/.loom/install-metadata.json"
OUT="$(cd "$Q2" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Excluded from the commit" <<< "$OUT" && ! grep -qi "refusing to land" <<< "$OUT"; then
    pass "the token-pool copy is excluded as credential dirt, never staged"
else
    fail "the token-pool copy is excluded as credential dirt, never staged (rc=$RC, out=$OUT)"
fi
ORIGIN_TREE_Q2="$(git --git-dir="$WORKDIR/origin-q2.git" ls-tree -r --name-only main)"
if ! grep -q "tokens.shadow-disabled" <<< "$ORIGIN_TREE_Q2"; then
    pass "not one path of the pool copy reached origin (the a9da48c2 regression)"
else
    fail "a pool-copy path reached origin (tree=$ORIGIN_TREE_Q2)"
fi
if grep -qxF ".loom/install-metadata.json" <<< "$ORIGIN_TREE_Q2" && \
   [[ "$(git --git-dir="$WORKDIR/origin-q2.git" show main:.loom/install-metadata.json)" == '{"loom_version":"0.19.556"}' ]]; then
    pass "the legitimate resync surface beside it still landed"
else
    fail "the legitimate resync surface beside it still landed (tree=$ORIGIN_TREE_Q2)"
fi

echo ""
echo "=== (r) the rate card alongside tracked retirements lands; neither is non-resync dirt (#15519) ==="
gh_stub_reset
make_origin origin-r
make_primary origin-r primary-r
R="$WORKDIR/primary-r"
# A local defaults/ tree keeps IS_LOOM_SOURCE_REPO=1, so the script's
# missing-counterpart filter (#6613) is live: it must still tell a tracked
# retirement apart from the untracked stray of case (i).
mkdir -p "$R/defaults/hooks" "$R/defaults/scripts" "$R/.loom/scripts/tests"
printf 'placeholder\n' > "$R/defaults/hooks/placeholder.sh"
# What an earlier release installed: a rate card and two scripts that a later
# release changes and retires.
printf 'OLD CARD\n' > "$R/.loom/pricing.json"
printf 'retired tool\n' > "$R/.loom/scripts/generate-agents-md.sh"
printf 'retired test\n' > "$R/.loom/scripts/tests/test-guide-unblock-merged-blocker.sh"
git -C "$R" add -A
git -C "$R" commit -q -m "scaffold: defaults/ tree, an old rate card, two scripts later retired"
git -C "$R" push -q origin main
# What resync-installed.sh leaves behind when only the rate card changed:
# before #15519 this alone was refused, the card named as non-resync dirt.
printf 'NEW CARD\n' > "$R/.loom/pricing.json"
OUT="$(cd "$R" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Would commit 1 resync-managed path(s)" <<< "$OUT" && \
   ! grep -qi "non-resync dirt" <<< "$OUT"; then
    pass "a tracked rate-card update alone is resync dirt, not a refusal"
else
    fail "a tracked rate-card update alone is resync dirt, not a refusal (rc=$RC, out=$OUT)"
fi
# The same run once the release also retired both scripts: tracked deletions.
rm "$R/.loom/scripts/generate-agents-md.sh" "$R/.loom/scripts/tests/test-guide-unblock-merged-blocker.sh"
OUT="$(cd "$R" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Would commit 3 resync-managed path(s)" <<< "$OUT" && \
   ! grep -qi "non-resync dirt" <<< "$OUT" && \
   [[ -z "$(git -C "$R" diff --cached --name-only)" ]]; then
    pass "--dry-run accepts the rate card alongside both tracked retirements, and stages nothing"
else
    fail "--dry-run accepts the rate card alongside both tracked retirements, and stages nothing (rc=$RC, out=$OUT)"
fi
OUT="$(cd "$R" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_R="$WORKDIR/origin-r.git"
LANDED_R="$(git --git-dir="$ORIGIN_R" show --format= --name-status main | tr '\t' ' ')"
if [[ $RC -eq 0 ]] && grep -q "pushed" <<< "$OUT" && \
   [[ "$(git --git-dir="$ORIGIN_R" log -1 --format='%s' main)" == "chore: resync installed Loom surfaces" ]]; then
    pass "the resync lands on origin under the resync subject"
else
    fail "the resync lands on origin under the resync subject (rc=$RC, out=$OUT)"
fi
EXPECTED_R=$'M .loom/pricing.json\nD .loom/scripts/generate-agents-md.sh\nD .loom/scripts/tests/test-guide-unblock-merged-blocker.sh'
if [[ "$LANDED_R" == "$EXPECTED_R" ]]; then
    pass "the landed commit is exactly the rate card and the two retirements"
else
    fail "the landed commit is exactly the rate card and the two retirements (got='$LANDED_R')"
fi
if [[ "$(git --git-dir="$ORIGIN_R" show main:.loom/pricing.json)" == "NEW CARD" ]] && \
   ! git --git-dir="$ORIGIN_R" cat-file -e main:.loom/scripts/generate-agents-md.sh 2>/dev/null && \
   ! git --git-dir="$ORIGIN_R" cat-file -e main:.loom/scripts/tests/test-guide-unblock-merged-blocker.sh 2>/dev/null; then
    pass "origin carries the new rate card and no longer carries either retired script"
else
    fail "origin does not carry the new rate card and both retirements"
fi
if [[ -z "$(git -C "$R" status --porcelain)" ]]; then
    pass "the primary checkout is clean afterwards (nothing was left behind as dirt)"
else
    fail "the primary checkout is clean afterwards (status=$(git -C "$R" status --porcelain))"
fi

echo ""
echo "=== (s) .loom/README.md modified alone lands; it is not \"non-resync dirt\" (#15718) ==="
gh_stub_reset
make_origin origin-s
make_primary origin-s primary-s
S="$WORKDIR/primary-s"
# What an install leaves behind: a .loom/README.md a later release changes.
printf 'OLD README\n' > "$S/.loom/README.md"
git -C "$S" add -A
git -C "$S" commit -q -m "scaffold: an installed .loom/README.md"
git -C "$S" push -q origin main
# What resync-installed.sh leaves behind when only that file changed: before
# #15718 the path was on neither surface list, so this script refused its own
# sibling's output as non-resync dirt.
printf 'NEW README\n' > "$S/.loom/README.md"
OUT="$(cd "$S" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Would commit 1 resync-managed path(s)" <<< "$OUT" && \
   ! grep -qi "non-resync dirt" <<< "$OUT"; then
    pass "a modified .loom/README.md alone is resync dirt, not a refusal"
else
    fail "a modified .loom/README.md alone is resync dirt, not a refusal (rc=$RC, out=$OUT)"
fi
OUT="$(cd "$S" && "$SCRIPT" 2>&1)"; RC=$?
ORIGIN_S="$WORKDIR/origin-s.git"
if [[ $RC -eq 0 ]] && grep -q "pushed" <<< "$OUT" && \
   [[ "$(git --git-dir="$ORIGIN_S" log -1 --format='%s' main)" == "chore: resync installed Loom surfaces" ]] && \
   [[ "$(git --git-dir="$ORIGIN_S" show main:.loom/README.md)" == "NEW README" ]]; then
    pass "the .loom/README.md update lands on origin under the resync subject"
else
    fail "the .loom/README.md update lands on origin under the resync subject (rc=$RC, out=$OUT)"
fi
if [[ -z "$(git -C "$S" status --porcelain)" ]]; then
    pass "the primary checkout is clean afterwards (nothing was left behind as dirt)"
else
    fail "the primary checkout is clean afterwards (status=$(git -C "$S" status --porcelain))"
fi

echo ""
echo "=== (t) a resync-generated .agents/hooks.json alone is resync dirt: --dry-run names it, and it lands (#17432) ==="
# What resync-installed.sh leaves behind when it registers the Antigravity
# bridge (#17277): before #17432 the path was on no surface list, so this
# script refused the registration its own sibling had just written as
# "non-resync dirt". The registration here is the real writer's output: a
# minimal --source that ships only the bridge is resynced into the primary,
# and everything that run wrote but .agents/hooks.json is committed first.
RESYNC="$HELPERS_DIR/resync-installed.sh"
AGY_SRC="$WORKDIR/agy-source"
FAKE_DAEMON="$WORKDIR/fake-loom-daemon"
mkdir -p "$AGY_SRC/defaults/hooks"
printf '{\n  "version": "9.9.9"\n}\n' > "$AGY_SRC/package.json"
printf '#!/usr/bin/env bash\necho agy guard\n' > "$AGY_SRC/defaults/hooks/guard-agy-bridge.sh"
chmod +x "$AGY_SRC/defaults/hooks/guard-agy-bridge.sh"
printf '#!/usr/bin/env bash\nexit 0\n' > "$FAKE_DAEMON"
chmod +x "$FAKE_DAEMON"

# agy_leave_registration <clone-name> -> resync $AGY_SRC into the primary
# checkout $WORKDIR/<clone-name>, then commit and push all of that run's
# output but .agents/hooks.json: the resync-generated registration is left as
# the checkout's only dirt.
agy_leave_registration() {
    local clone_name="$1" R="$WORKDIR/$1"
    shift
    # The fixture is the cwd: resync-installed.sh resolves the repo it writes
    # from where it is invoked, never from a checkout the suite was launched
    # from.
    ( cd "$R" && LOOM_RESYNC_SKIP_USER_SCOPE=1 LOOM_DAEMON_BIN="$FAKE_DAEMON" \
        bash "$RESYNC" --source "$AGY_SRC" >"$WORKDIR/agy-resync-$clone_name.out" 2>&1 )
    if [[ ! -f "$R/.agents/hooks.json" ]]; then
        fail "fixture: resync-installed.sh did not generate .agents/hooks.json in $clone_name (is jq installed?); out=$(sed 's/\x1b\[[0-9;]*m//g' "$WORKDIR/agy-resync-$clone_name.out" | tr '\n' ' ')"
        return 1
    fi
    git -C "$R" add -A -- . ':(exclude).agents/hooks.json' "$@"
    if ! git -C "$R" diff --cached --quiet; then
        git -C "$R" commit -q -m "scaffold: the rest of the resync output"
        git -C "$R" push -q origin main
    fi
}
# staged_list <output> -- the paths a --dry-run listed as the ones it would
# stage, one per line (empty when it refused before printing any).
staged_list() { sed 's/\x1b\[[0-9;]*m//g' | sed -n 's/^\[dry-run\]     //p'; }

check_registration_refused() {
    local description="$1" head origin index out rc
    shift
    head="$(git -C "$T" rev-parse HEAD)"
    origin="$(git --git-dir="$ORIGIN_T" rev-parse main)"
    index="$(git -C "$T" write-tree)"
    out="$(cd "$T" && "$SCRIPT" "$@" 2>&1)"; rc=$?
    if [[ $rc -eq 1 && "$out" == *"non-resync dirt"* && "$out" == *".agents/hooks.json"* \
        && "$(git -C "$T" rev-parse HEAD)" == "$head" \
        && "$(git --git-dir="$ORIGIN_T" rev-parse main)" == "$origin" \
        && "$(git -C "$T" write-tree)" == "$index" ]]; then
        pass "$description is refused before staging, committing or pushing"
    else
        fail "$description was not refused cleanly (rc=$rc, out=$out)"
    fi
}

gh_stub_reset
make_origin origin-t
make_primary origin-t primary-t
T="$WORKDIR/primary-t"
ORIGIN_T="$WORKDIR/origin-t.git"
agy_leave_registration primary-t
if [[ "$(git -C "$T" status --porcelain --untracked-files=all)" == "?? .agents/hooks.json" ]]; then
    pass "fixture: the resync-generated registration is the primary checkout's only dirt"
else
    fail "fixture: expected .agents/hooks.json as the only dirt (status=$(git -C "$T" status --porcelain --untracked-files=all))"
fi
# A newly added registration can also have a distinct index-only version.
cp "$T/.agents/hooks.json" "$WORKDIR/new-registration.json"
printf '%s\n' '{"operator":"staged only"}' > "$T/.agents/hooks.json"
git -C "$T" add -- .agents/hooks.json
cp "$WORKDIR/new-registration.json" "$T/.agents/hooks.json"
check_registration_refused "a staged new registration underneath the writer output (AM)" --dry-run
check_registration_refused "a staged new registration underneath the writer output (AM)"
git -C "$T" restore --staged -- .agents/hooks.json
T_HEAD_BEFORE="$(git -C "$T" rev-parse HEAD)"
OUT="$(cd "$T" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Would commit 1 resync-managed path(s)" <<< "$OUT" && \
   ! grep -qi "non-resync dirt" <<< "$OUT"; then
    pass "--dry-run accepts a resync-generated .agents/hooks.json as resync dirt, not a refusal"
else
    fail "--dry-run accepts a resync-generated .agents/hooks.json as resync dirt, not a refusal (rc=$RC, out=$OUT)"
fi
if [[ "$(staged_list <<< "$OUT")" == ".agents/hooks.json" ]]; then
    pass "--dry-run lists exactly .agents/hooks.json as the path it would stage"
else
    fail "--dry-run did not list .agents/hooks.json as the path it would stage (list='$(staged_list <<< "$OUT")')"
fi
if [[ -z "$(git -C "$T" diff --cached --name-only)" && "$(git -C "$T" rev-parse HEAD)" == "$T_HEAD_BEFORE" ]]; then
    pass "the dry run staged nothing and moved nothing"
else
    fail "the dry run mutated the index or HEAD"
fi
git -C "$T" add -N -- .agents/hooks.json
OUT="$(cd "$T" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$(staged_list <<< "$OUT")" == ".agents/hooks.json" \
    && "$(git -C "$T" status --porcelain)" == " A .agents/hooks.json" ]] && git -C "$T" diff --cached --quiet; then
    pass "an intent-to-add registration is accepted and its index entry is preserved"
else
    fail "intent-to-add registration preview failed (rc=$RC, out=$OUT)"
fi
OUT="$(cd "$T" && "$SCRIPT" 2>&1)"; RC=$?
LANDED_T="$(git --git-dir="$ORIGIN_T" show --format= --name-status main | tr '\t' ' ')"
if [[ $RC -eq 0 ]] && grep -q "pushed" <<< "$OUT" && [[ "$LANDED_T" == "A .agents/hooks.json" ]]; then
    pass "the landed commit is exactly the registration, under the resync subject"
else
    fail "the landed commit is exactly the registration, under the resync subject (rc=$RC, landed='$LANDED_T', out=$OUT)"
fi
if [[ "$(git --git-dir="$ORIGIN_T" log -1 --format='%s' main)" == "chore: resync installed Loom surfaces" ]] \
   && cmp -s <(git --git-dir="$ORIGIN_T" show main:.agents/hooks.json) "$T/.agents/hooks.json"; then
    pass "origin carries the registration byte for byte as the run wrote it"
else
    fail "origin's registration differs from the one the run wrote"
fi
if [[ -z "$(git -C "$T" status --porcelain)" ]]; then
    pass "the primary checkout is clean afterwards (nothing was left behind as dirt)"
else
    fail "the primary checkout is clean afterwards (status=$(git -C "$T" status --porcelain))"
fi

echo ""
echo "=== (t1) only a writer-shaped change to loom-guards lands (#17432) ==="
rm "$T/.agents/hooks.json"
check_registration_refused "deleting the registration"
git -C "$T" show HEAD:.agents/hooks.json | jq '. + {"repo-bundle": {"Stop": []}}' > "$T/.agents/hooks.json"
check_registration_refused "editing only a repo-owned bundle"

# Commit a stale registration with a repo-owned bundle, then let the real
# writer refresh it. A simultaneous repo edit must prevent landing even when
# the new loom-guards bundle is correct.
printf '%s\n' '{"repo-bundle":{"Stop":[]},"loom-guards":{"stale":true}}' > "$T/.agents/hooks.json"
git -C "$T" add -- .agents/hooks.json
git -C "$T" commit -qm "scaffold: a stale registration with a repo-owned bundle"
git -C "$T" push -q origin main
agy_leave_registration primary-t
cp "$T/.agents/hooks.json" "$WORKDIR/writer-registration.json"
jq '.["repo-bundle"] = {"changed":true}' "$WORKDIR/writer-registration.json" > "$T/.agents/hooks.json"
git -C "$T" add -- .agents/hooks.json
check_registration_refused "mixing an indexed repo-owned edit with the wiring refresh"
cp "$WORKDIR/writer-registration.json" "$T/.agents/hooks.json"
check_registration_refused "a staged repo edit underneath a writer-shaped working copy (MM)" --dry-run
check_registration_refused "a staged repo edit underneath a writer-shaped working copy (MM)"
git -C "$T" update-index --assume-unchanged -- .agents/hooks.json
check_registration_refused "an index-only repo edit hidden by assume-unchanged"
git -C "$T" update-index --no-assume-unchanged -- .agents/hooks.json
git -C "$T" add -- .agents/hooks.json
OUT="$(cd "$T" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$OUT" == *"pushed"* \
    && "$(git --git-dir="$ORIGIN_T" show --format= --name-status main)" == $'M\t.agents/hooks.json' ]] \
    && cmp -s <(git --git-dir="$ORIGIN_T" show main:.agents/hooks.json) "$WORKDIR/writer-registration.json"; then
    pass "the real writer's tracked update lands with the repo bundle preserved"
else
    fail "the real writer's tracked update did not land as written (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (t2) an unrelated dirty sibling under .agents/ stays out of the staging recipe and is refused as non-resync dirt (#17432) ==="
# .agents/ is a directory other tools write too. Admitting .agents/hooks.json
# must not admit its neighbours: dirty or not, tracked or not, a sibling the
# resync did not write is foreign dirt, and nothing at all is committed.
gh_stub_reset
make_origin origin-t2
make_primary origin-t2 primary-t2
T2="$WORKDIR/primary-t2"
mkdir -p "$T2/.agents"
printf 'team notes\n' > "$T2/.agents/notes.md"
git -C "$T2" add -A
git -C "$T2" commit -q -m "scaffold: a tracked sibling under .agents/"
git -C "$T2" push -q origin main
agy_leave_registration primary-t2
ORIGIN_T2="$WORKDIR/origin-t2.git"
T2_HEAD_BEFORE="$(git -C "$T2" rev-parse HEAD)"
T2_ORIGIN_BEFORE="$(git --git-dir="$ORIGIN_T2" rev-parse main)"
# (t2a) an UNTRACKED sibling beside the registration.
mkdir -p "$T2/.agents/skills/team"
printf 'scratch\n' > "$T2/.agents/skills/team/notes.md"
OUT="$(cd "$T2" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -ne 0 ]] && grep -qi "non-resync dirt" <<< "$OUT" && grep -qF ".agents/skills/team/notes.md" <<< "$OUT"; then
    pass "--dry-run refuses an untracked sibling under .agents/ and names it as non-resync dirt"
else
    fail "--dry-run refuses an untracked sibling under .agents/ and names it as non-resync dirt (rc=$RC, out=$OUT)"
fi
if [[ -z "$(staged_list <<< "$OUT")" ]] && ! grep -q "Would commit" <<< "$OUT"; then
    pass "no staging recipe is printed for a tree that holds the untracked sibling"
else
    fail "a staging recipe was printed beside the untracked sibling (list='$(staged_list <<< "$OUT")')"
fi
if [[ -z "$(git -C "$T2" diff --cached --name-only)" ]]; then
    pass "the refused dry run staged nothing"
else
    fail "the refused dry run staged something (staged=$(git -C "$T2" diff --cached --name-only))"
fi
# (t2b) a MODIFIED TRACKED sibling: the shape a neighbour tool's config file
# takes once it is committed.
rm -f "$T2/.agents/skills/team/notes.md"
printf 'edited notes\n' > "$T2/.agents/notes.md"
OUT="$(cd "$T2" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -ne 0 ]] && grep -qi "non-resync dirt" <<< "$OUT" && grep -qF ".agents/notes.md" <<< "$OUT"; then
    pass "--dry-run refuses a modified tracked sibling under .agents/ and names it as non-resync dirt"
else
    fail "--dry-run refuses a modified tracked sibling under .agents/ and names it as non-resync dirt (rc=$RC, out=$OUT)"
fi
if [[ -z "$(staged_list <<< "$OUT")" ]]; then
    pass "the modified sibling appears in no staging recipe"
else
    fail "the modified sibling appeared in a staging recipe (list='$(staged_list <<< "$OUT")')"
fi
# And the real run on that tree: nothing committed, nothing pushed.
OUT="$(cd "$T2" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -ne 0 ]] && grep -qi "non-resync dirt" <<< "$OUT" && ! grep -q "pushed" <<< "$OUT" \
   && [[ "$(git -C "$T2" rev-parse HEAD)" == "$T2_HEAD_BEFORE" ]] \
   && [[ "$(git --git-dir="$ORIGIN_T2" rev-parse main)" == "$T2_ORIGIN_BEFORE" ]] \
   && ! git --git-dir="$ORIGIN_T2" cat-file -e main:.agents/hooks.json 2>/dev/null; then
    pass "the real run commits and pushes nothing while the sibling is dirty"
else
    fail "the real run committed or pushed beside the dirty sibling (rc=$RC, out=$OUT)"
fi
if [[ "$(git -C "$T2" status --porcelain --untracked-files=all)" == $' M .agents/notes.md\n?? .agents/hooks.json' ]]; then
    pass "the tree is left exactly as dirty as before (both paths, nothing staged)"
else
    fail "the refused run altered the working tree (status=$(git -C "$T2" status --porcelain --untracked-files=all | tr '\n' ';'))"
fi

echo ""
echo "=== (t3) a pinned skill stays consumer-owned beside a real wiring update ==="
gh_stub_reset
make_origin origin-t3
make_primary origin-t3 primary-t3
T3="$WORKDIR/primary-t3"
SKILL=.agents/skills/loom-judge/SKILL.md
mkdir -p "$T3/${SKILL%/*}" "$AGY_SRC/defaults/${SKILL%/*}"
printf '%s\n' '<!-- loom-managed-skill -->' 'old skill' > "$T3/$SKILL"
printf '%s\n' '<!-- loom-managed-skill -->' 'new skill' > "$AGY_SRC/defaults/$SKILL"
printf 'agents-skills/loom-judge/SKILL.md  # consumer copy\n' > "$T3/.loom/resync-ignore"
git -C "$T3" add -- "$SKILL" .loom/resync-ignore
git -C "$T3" commit -qm "scaffold: pin the tracked generated skill"
# Make the consumer edit before resync. Match the shipped bytes so the pin
# itself must prevent admission. Leave both the skill and registration dirty.
cp "$AGY_SRC/defaults/$SKILL" "$T3/$SKILL"
agy_leave_registration primary-t3 ":(exclude)$SKILL"
T3_HEAD="$(git -C "$T3" rev-parse HEAD)"
if grep -qF 'skipped   agents-skills/loom-judge/SKILL.md (pinned' "$WORKDIR/agy-resync-primary-t3.out" \
    && [[ "$(git -C "$T3" status --porcelain -uall)" == " M $SKILL"$'\n?? .agents/hooks.json' ]]; then
    pass "the resync skipped the pinned skill and generated the registration"
else
    fail "the pinned-skill fixture did not produce the expected changes"
fi
for mode in dry-run apply; do
    args=(--source "$AGY_SRC")
    [[ "$mode" == apply ]] || args+=(--dry-run)
    OUT="$(cd "$T3" && "$SCRIPT" "${args[@]}" 2>&1)"; RC=$?
    if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$SKILL"* \
        && "$(git -C "$T3" rev-parse HEAD)" == "$T3_HEAD" \
        && "$(git --git-dir="$WORKDIR/origin-t3.git" rev-parse main)" == "$T3_HEAD" \
        && -z "$(git -C "$T3" diff --cached --name-only)" ]]; then
        pass "$mode refuses a pinned skill even when it matches the release"
    else
        fail "$mode did not preserve the pinned edit (rc=$RC, out=$OUT)"
    fi
done

echo ""
echo "=== (t4) Git mode and line-ending conversions preserve valid hook and skill updates ==="
gh_stub_reset
make_origin origin-t4
make_primary origin-t4 primary-t4
T4="$WORKDIR/primary-t4"
HOOK=.agents/hooks.json
mkdir -p "$T4/${SKILL%/*}"
git -C "$T4" config core.fileMode false
printf '%s\n' '*.md text eol=crlf' "$HOOK text eol=crlf" > "$T4/.gitattributes"
printf '%s\r\n' '<!-- loom-managed-skill -->' 'old skill' > "$T4/$SKILL"
printf '%s\r\n' '{"repo-bundle":{},"loom-guards":{}}' > "$T4/$HOOK"
git -C "$T4" add -- .gitattributes "$SKILL" "$HOOK"
git -C "$T4" commit -qm 'Track the skill and registration as 100644 with CRLF attributes'
chmod +x "$T4/$SKILL" "$T4/$HOOK"
printf '%s\r\n' '<!-- loom-managed-skill -->' 'old skill' 'release addition' > "$AGY_SRC/defaults/$SKILL"
agy_leave_registration primary-t4 ":(exclude)$SKILL"

for state in unstaged staged checked-out index-bytes; do
    case "$state" in
        unstaged)
            if [[ -x "$T4/$SKILL" && -x "$T4/$HOOK" ]] && ! git -C "$T4" diff --quiet; then
                pass "the writer preserved both ignored executable bits"
            else
                fail "the fixture did not exercise the on-disk mode difference"
            fi
            ;;
        staged)
            git -C "$T4" add -- "$SKILL" "$HOOK"
            expected_tree="$(git -C "$T4" write-tree)"
            ;;
        checked-out)
            rm -- "$T4/$SKILL" "$T4/$HOOK"
            git -C "$T4" checkout-index --force -- "$SKILL" "$HOOK"
            if grep -q $'\r$' "$T4/$SKILL" && grep -q $'\r$' "$T4/$HOOK" && git -C "$T4" diff --quiet; then
                pass "checkout produced CRLF for both files with the index intact"
            else
                fail "the fixture did not exercise Git's EOL conversion"
            fi
            ;;
        index-bytes)
            # The same release can be represented by LF index bytes on disk.
            git -C "$T4" show ":$SKILL" > "$T4/$SKILL"
            if cmp -s "$T4/$SKILL" "$AGY_SRC/defaults/$SKILL" || ! git -C "$T4" diff --quiet -- "$SKILL"; then
                fail "the skill should differ from release bytes only before Git's clean conversion"
            fi
            ;;
    esac
    OUT="$(cd "$T4" && "$SCRIPT" --source "$AGY_SRC" --dry-run 2>&1)"; RC=$?
    if [[ $RC -eq 0 && "$(staged_list <<< "$OUT")" == "$HOOK"$'\n'"$SKILL" ]]; then
        pass "landing accepts both writer outputs in the $state state"
    else
        fail "landing refused Git-equivalent $state output (rc=$RC, out=$OUT)"
    fi
done
# Ignoring the disk's x bit still must not admit an explicit index mode edit.
git -C "$T4" update-index --chmod=+x -- "$HOOK"
mode_edit_tree="$(git -C "$T4" write-tree)"
OUT="$(cd "$T4" && "$SCRIPT" --source "$AGY_SRC" 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$HOOK"* \
    && "$(git -C "$T4" write-tree)" == "$mode_edit_tree" ]]; then
    pass "an index-only mode edit is refused and preserved with core.fileMode=false"
else
    fail "an explicit staged mode change was lost or admitted (rc=$RC, out=$OUT)"
fi
git -C "$T4" update-index --chmod=-x -- "$HOOK"
OUT="$(cd "$T4" && "$SCRIPT" --source "$AGY_SRC" 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$OUT" == *"pushed"* && "$(git --git-dir="$WORKDIR/origin-t4.git" rev-parse 'main^{tree}')" == "$expected_tree" ]]; then
    pass "the landed commit contains the blobs and modes Git staged for the real writer"
else
    fail "the checked-out writer output did not land with the expected tree (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (t5) skills and a guide backfill can be verified from the installed daemon release ==="
gh_stub_reset
make_origin origin-t5
make_primary origin-t5 primary-t5
T5="$WORKDIR/primary-t5"
EMBEDDED_DAEMON="$WORKDIR/embedded-loom-daemon"
cat > "$EMBEDDED_DAEMON" <<'DAEMON'
#!/usr/bin/env bash
set -eu
[[ "$1" == resync-payload ]]
[[ "$2" != --help ]] || exit 0
[[ "$2" == --workspace ]]
release_commit="${FIXTURE_EMBEDDED_COMMIT:-1111111111111111111111111111111111111111}"
mkdir -p "$3/.loom" "$3/.agents/skills/loom-judge"
printf '{"loom_version":"1.2.3","loom_commit":"%s"}\n' "$release_commit" > "$3/.loom/install-metadata.json"
printf '%s\n' '<!-- loom-managed-skill -->' 'embedded release skill' > "$3/.agents/skills/loom-judge/SKILL.md"
if [[ -f "$3/.loom/AGENTS.md" ]]; then
    printf 'embedded release guide\n' > "$3/.loom/AGENTS.md"
fi
DAEMON
chmod +x "$EMBEDDED_DAEMON"
OUT="$(cd "$T5" && LOOM_DAEMON_BIN="$EMBEDDED_DAEMON" bash "$RESYNC" 2>&1)"; RC=$?
if [[ $RC -eq 0 && -f "$T5/$SKILL" && ! -e "$T5/.loom/loom-source-path" ]]; then
    pass "resync with no source uses the embedded skill writer"
else
    fail "the embedded skill fixture did not resync (rc=$RC, out=$OUT)"
fi
# A prior shell backfill can still be verified after its source checkout goes away.
printf 'See .loom/AGENTS.md\n' > "$T5/AGENTS.md"
printf 'embedded release guide\n' > "$T5/.loom/AGENTS.md"
git -C "$T5" add -- AGENTS.md .loom/install-metadata.json
git -C "$T5" commit -qm 'Scaffold the release stamp'
OUT="$(cd "$T5" && LOOM_DAEMON_BIN="$EMBEDDED_DAEMON" "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$(staged_list <<< "$OUT")" == "$SKILL"$'\n.loom/AGENTS.md' ]]; then
    pass "the matching embedded release proves both the skill and the guide"
else
    fail "landing refused output from the matching embedded release (rc=$RC, out=$OUT)"
fi
OUT="$(cd "$T5" && FIXTURE_EMBEDDED_COMMIT=2222222222222222222222222222222222222222 \
    LOOM_DAEMON_BIN="$EMBEDDED_DAEMON" "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"Cannot verify $SKILL against the release"* \
    && "$OUT" == *"Cannot verify .loom/AGENTS.md against the release"* && -z "$(staged_list <<< "$OUT")" ]]; then
    pass "a different embedded release refuses both paths even with identical bytes"
else
    fail "landing did not reject a mismatched embedded release (rc=$RC, out=$OUT)"
fi

echo "=== (t6) the source sidecar points to an older release than --source installed ==="
gh_stub_reset
make_origin origin-t6
make_primary origin-t6 primary-t6
T6="$WORKDIR/primary-t6"
FEATURE=.agents/skills/loom-feature/SKILL.md
OLD_SOURCE="$WORKDIR/older-loom-source"
git -C "$AGY_SRC" init -q -b main
git -C "$AGY_SRC" config user.name "$LOOM_NAME"
git -C "$AGY_SRC" config user.email "$LOOM_EMAIL"
# A's checkout attributes differ from B's for the new reference.
printf 'reference.md text eol=crlf\n' > "$AGY_SRC/.gitattributes"
git -C "$AGY_SRC" add -A
git -C "$AGY_SRC" commit -qm 'Release A'
git clone -q "$AGY_SRC" "$OLD_SOURCE"
git -C "$AGY_SRC" rm -q -- .gitattributes
mkdir -p "$AGY_SRC/defaults/${FEATURE%/*}"
printf '%s\n' '<!-- loom-managed-skill -->' 'release B feature' > "$AGY_SRC/defaults/$FEATURE"
FEATURE_REF="${FEATURE%/*}/reference.md"
printf 'B reference\n' > "$AGY_SRC/defaults/$FEATURE_REF"
git -C "$AGY_SRC" add -- "defaults/$FEATURE" "defaults/$FEATURE_REF"
git -C "$AGY_SRC" commit -qm 'Release B adds a skill'
printf '.loom/loom-source-path\n' >> "$T6/.git/info/exclude"
printf '%s\n' "$OLD_SOURCE" > "$T6/.loom/loom-source-path"
printf '{}\n' > "$T6/.loom/install-metadata.json"
agy_leave_registration primary-t6 ":(exclude)$FEATURE_REF"
t6_head="$(git -C "$T6" rev-parse HEAD)"
if [[ "$(jq -r .loom_commit "$T6/.loom/install-metadata.json")" == "$(git -C "$AGY_SRC" rev-parse HEAD)" ]] \
    && cmp -s "$T6/$FEATURE" "$AGY_SRC/defaults/$FEATURE"; then
    pass "the actual writer installed and stamped release B while the sidecar still names A"
else
    fail "the fixture did not install release B"
fi
# Set the generated reference aside for the positive case. The deletion
# must cause refusal even when every other change is the genuine wiring.
mv -- "$T6/$FEATURE_REF" "$WORKDIR/installed-feature-reference"
rm -- "$T6/$FEATURE"
if [[ "$(git -C "$T6" status --porcelain -uall)" == " D $FEATURE"$'\n?? .agents/hooks.json' ]]; then
    pass "only the deleted tracked skill and generated registration are dirty"
else
    fail "another path could mask the stale-source deletion"
fi
for source_state in missing-object object-available; do
    if [[ "$source_state" == object-available ]]; then
        # The old worktree and index still show A, but its object store now has B.
        git -C "$OLD_SOURCE" fetch -q origin main
    fi
    OUT="$(cd "$T6" && LOOM_DAEMON_BIN="$FAKE_DAEMON" "$SCRIPT" 2>&1)"; RC=$?
    if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$FEATURE"* \
        && "$(git -C "$T6" rev-parse HEAD)" == "$t6_head" \
        && "$(git --git-dir="$WORKDIR/origin-t6.git" rev-parse main)" == "$t6_head" ]] \
        && git -C "$T6" diff --cached --quiet; then
        pass "automatic discovery preserves the still-shipped deletion and index ($source_state)"
    else
        fail "stale source authorized a deletion or mutated the checkout ($source_state, rc=$RC, out=$OUT)"
    fi
done
# Use the same stale checkout to prove a genuine B addition from its object store.
git -C "$T6" restore -- "$FEATURE"
mv -- "$WORKDIR/installed-feature-reference" "$T6/$FEATURE_REF"
OUT="$(cd "$T6" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$(staged_list <<< "$OUT")" == ".agents/hooks.json"$'\n'"$FEATURE_REF" \
    && ! -e "$OLD_SOURCE/defaults/$FEATURE" && -z "$(git -C "$OLD_SOURCE" status --porcelain)" ]]; then
    pass "the recorded release proves a new reference without checking it out in the source clone"
else
    fail "could not verify a real update from the recorded commit (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (u) a resync-backfilled .loom/AGENTS.md alone is resync dirt: --dry-run names it, and it lands (#17435) ==="
# What resync-installed.sh leaves behind when it backfills the guide an older
# install never had (#13576): before #17435 the path was on no surface list,
# so this script refused the file its own sibling had just written as
# "non-resync dirt". The guide here is the real writer's output: a --source
# that ships the template is resynced into a primary that has a root AGENTS.md
# (the backfill's precondition), and everything that run wrote but
# .loom/AGENTS.md is committed first.
GUIDE_TEMPLATE="$AGY_SRC/defaults/.loom/AGENTS.md"
mkdir -p "${GUIDE_TEMPLATE%/*}"
printf '# Loom guide\nSynthetic template.\n' > "$GUIDE_TEMPLATE"
git -C "$AGY_SRC" add -- defaults/.loom/AGENTS.md
git -C "$AGY_SRC" commit -qm 'Ship the guide template'

# guide_leave_backfill <clone-name> -> resync $AGY_SRC into the primary
# checkout $WORKDIR/<clone-name>, then commit and push all of that run's
# output but .loom/AGENTS.md: the backfilled guide is left as the checkout's
# only dirt.
guide_leave_backfill() {
    local clone_name="$1" R="$WORKDIR/$1"
    ( cd "$R" && LOOM_RESYNC_SKIP_USER_SCOPE=1 LOOM_DAEMON_BIN="$FAKE_DAEMON" \
        bash "$RESYNC" --source "$AGY_SRC" >"$WORKDIR/guide-resync-$clone_name.out" 2>&1 )
    if [[ ! -f "$R/.loom/AGENTS.md" ]]; then
        fail "fixture: resync-installed.sh did not backfill .loom/AGENTS.md in $clone_name; out=$(sed 's/\x1b\[[0-9;]*m//g' "$WORKDIR/guide-resync-$clone_name.out" | tr '\n' ' ')"
        return 1
    fi
    git -C "$R" add -A -- . ':(exclude).loom/AGENTS.md'
    if ! git -C "$R" diff --cached --quiet; then
        git -C "$R" commit -q -m "scaffold: the rest of the resync output"
        git -C "$R" push -q origin main
    fi
}
# guide_primary <suffix> [unstamped] -> a primary checkout with a root AGENTS.md committed
# and pushed on top of make_primary's seed.
guide_primary() {
    local suffix="$1" R="$WORKDIR/primary-$1"
    make_origin "origin-$suffix"
    make_primary "origin-$suffix" "primary-$suffix"
    printf '# Agents\nSee .loom/AGENTS.md\n' > "$R/AGENTS.md"
    if [[ "${2:-stamped}" == stamped ]]; then
        printf '{}\n' > "$R/.loom/install-metadata.json"
    fi
    printf '.loom/loom-source-path\n' >> "$R/.git/info/exclude"
    printf '%s\n' "$AGY_SRC" > "$R/.loom/loom-source-path"
    git -C "$R" add -A
    git -C "$R" commit -q -m "scaffold: a root AGENTS.md pointing at the guide"
    git -C "$R" push -q origin main
}

gh_stub_reset
guide_primary u
U="$WORKDIR/primary-u"
ORIGIN_U="$WORKDIR/origin-u.git"
guide_leave_backfill primary-u
if [[ "$(git -C "$U" status --porcelain --untracked-files=all)" == "?? .loom/AGENTS.md" ]]; then
    pass "fixture: the backfilled guide is the primary checkout's only dirt"
else
    fail "fixture: expected .loom/AGENTS.md as the only dirt (status=$(git -C "$U" status --porcelain --untracked-files=all))"
fi
U_HEAD_BEFORE="$(git -C "$U" rev-parse HEAD)"
OUT="$(cd "$U" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && grep -q "Would commit 1 resync-managed path(s)" <<< "$OUT" && \
   ! grep -qi "non-resync dirt" <<< "$OUT"; then
    pass "--dry-run accepts a resync-backfilled .loom/AGENTS.md as resync dirt, not a refusal"
else
    fail "--dry-run accepts a resync-backfilled .loom/AGENTS.md as resync dirt, not a refusal (rc=$RC, out=$OUT)"
fi
if [[ "$(staged_list <<< "$OUT")" == ".loom/AGENTS.md" ]]; then
    pass "--dry-run lists exactly .loom/AGENTS.md as the path it would stage"
else
    fail "--dry-run did not list .loom/AGENTS.md as the path it would stage (list='$(staged_list <<< "$OUT")')"
fi
if [[ -z "$(git -C "$U" diff --cached --name-only)" && "$(git -C "$U" rev-parse HEAD)" == "$U_HEAD_BEFORE" ]]; then
    pass "the dry run staged nothing and moved nothing"
else
    fail "the dry run mutated the index or HEAD"
fi
OUT="$(cd "$U" && "$SCRIPT" 2>&1)"; RC=$?
LANDED_U="$(git --git-dir="$ORIGIN_U" show --format= --name-status main | tr '\t' ' ')"
if [[ $RC -eq 0 ]] && grep -q "pushed" <<< "$OUT" && [[ "$LANDED_U" == "A .loom/AGENTS.md" ]]; then
    pass "the landed commit is exactly the backfilled guide, under the resync subject"
else
    fail "the landed commit is exactly the backfilled guide, under the resync subject (rc=$RC, landed='$LANDED_U', out=$OUT)"
fi
if [[ "$(git --git-dir="$ORIGIN_U" log -1 --format='%s' main)" == "chore: resync installed Loom surfaces" ]] \
   && cmp -s <(git --git-dir="$ORIGIN_U" show main:.loom/AGENTS.md) "$GUIDE_TEMPLATE"; then
    pass "origin carries the guide byte for byte as the run wrote it, under the resync subject"
else
    fail "origin's guide differs from the template the run copied, or carries another subject"
fi
if [[ -z "$(git -C "$U" status --porcelain)" ]]; then
    pass "the primary checkout is clean afterwards (nothing was left behind as dirt)"
else
    fail "the primary checkout is clean afterwards (status=$(git -C "$U" status --porcelain))"
fi

echo ""
echo "=== (u5) a save after verification is not committed: the guide lands as verified (#17440) ==="
gh_stub_reset
guide_primary u5
U5="$WORKDIR/primary-u5"
ORIGIN_U5="$WORKDIR/origin-u5.git"
guide_leave_backfill primary-u5
# A pre-commit hook runs after staging: it models an editor saving in between.
mkdir -p "$U5/.git/hooks"
printf '#!/bin/sh\nprintf "late operator edit\\n" >> .loom/AGENTS.md\n' > "$U5/.git/hooks/pre-commit"
chmod +x "$U5/.git/hooks/pre-commit"
OUT="$(cd "$U5" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -eq 0 ]] && cmp -s <(git --git-dir="$ORIGIN_U5" show main:.loom/AGENTS.md) "$GUIDE_TEMPLATE"; then
    pass "the landed guide is the verified template, not the late save"
else
    fail "the landed guide differs from the verified template (rc=$RC, out=$OUT)"
fi
if grep -q "late operator edit" "$U5/.loom/AGENTS.md"; then
    pass "the late save stays in the working tree"
else
    fail "the late save was lost from the working tree"
fi

echo ""
echo "=== (u2) an untracked neighbour under .loom/ beside the backfilled guide is refused as non-resync dirt (#17435) ==="
# .loom/ holds runtime state and operator notes too. Admitting the guide's
# exact path must not admit its neighbours: an untracked sibling beside the
# backfilled guide is foreign dirt, and nothing at all is committed.
gh_stub_reset
guide_primary u2
U2="$WORKDIR/primary-u2"
ORIGIN_U2="$WORKDIR/origin-u2.git"
guide_leave_backfill primary-u2
U2_HEAD_BEFORE="$(git -C "$U2" rev-parse HEAD)"
U2_ORIGIN_BEFORE="$(git --git-dir="$ORIGIN_U2" rev-parse main)"
printf 'team notes\n' > "$U2/.loom/AGENTS.local.md"
OUT="$(cd "$U2" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -ne 0 ]] && grep -qi "non-resync dirt" <<< "$OUT" && grep -qF ".loom/AGENTS.local.md" <<< "$OUT"; then
    pass "--dry-run refuses an untracked neighbour of the guide and names it as non-resync dirt"
else
    fail "--dry-run refuses an untracked neighbour of the guide and names it as non-resync dirt (rc=$RC, out=$OUT)"
fi
if [[ -z "$(staged_list <<< "$OUT")" ]] && ! grep -q "Would commit" <<< "$OUT"; then
    pass "no staging recipe is printed for a tree that holds the neighbour"
else
    fail "a staging recipe was printed beside the neighbour (list='$(staged_list <<< "$OUT")')"
fi
OUT="$(cd "$U2" && "$SCRIPT" 2>&1)"; RC=$?
if [[ $RC -ne 0 ]] && grep -qi "non-resync dirt" <<< "$OUT" && ! grep -q "pushed" <<< "$OUT" \
   && [[ "$(git -C "$U2" rev-parse HEAD)" == "$U2_HEAD_BEFORE" ]] \
   && [[ "$(git --git-dir="$ORIGIN_U2" rev-parse main)" == "$U2_ORIGIN_BEFORE" ]] \
   && ! git --git-dir="$ORIGIN_U2" cat-file -e main:.loom/AGENTS.md 2>/dev/null; then
    pass "the real run commits and pushes nothing while the neighbour is dirty"
else
    fail "the real run committed or pushed beside the dirty neighbour (rc=$RC, out=$OUT)"
fi
if [[ "$(git -C "$U2" status --porcelain --untracked-files=all)" == $'?? .loom/AGENTS.local.md\n?? .loom/AGENTS.md' ]] \
   && [[ -z "$(git -C "$U2" diff --cached --name-only)" ]]; then
    pass "the tree is left exactly as dirty as before (both paths, nothing staged)"
else
    fail "the refused run altered the working tree (status=$(git -C "$U2" status --porcelain --untracked-files=all | tr '\n' ';'))"
fi

echo ""
echo "=== (u3) the guide must be a new copy from the installed release ==="
guide_refused() {
    local repo="$1" origin="$2" description="$3" head index remote out rc flag
    head="$(git -C "$repo" rev-parse HEAD)"
    index="$(git -C "$repo" write-tree)"
    remote="$(git --git-dir="$origin" rev-parse main)"
    for flag in --dry-run ''; do
        out="$(cd "$repo" && "$SCRIPT" ${flag:+"$flag"} 2>&1)"; rc=$?
        if [[ $rc -eq 1 && "$out" == *"non-resync dirt"* && "$out" == *".loom/AGENTS.md"* \
            && -z "$(staged_list <<< "$out")" && "$(git -C "$repo" rev-parse HEAD)" == "$head" \
            && "$(git -C "$repo" write-tree)" == "$index" && "$(git --git-dir="$origin" rev-parse main)" == "$remote" ]]; then
            pass "${flag:-land} refuses $description and preserves the index and both tips"
        else
            fail "${flag:-land} accepted $description or changed Git state (rc=$rc, out=$out)"
        fi
    done
}

printf 'operator edit\n' >> "$U/.loom/AGENTS.md"
guide_refused "$U" "$ORIGIN_U" "a tracked guide edit"
git -C "$U" rm -qf -- .loom/AGENTS.md
guide_refused "$U" "$ORIGIN_U" "a staged guide deletion"

# U2 still holds the genuine untracked backfill. Advance the source checkout
# after its resync. Only the recorded release can prove the addition.
rm -- "$U2/.loom/AGENTS.local.md"
printf 'next release\n' >> "$GUIDE_TEMPLATE"
git -C "$AGY_SRC" add -- defaults/.loom/AGENTS.md
git -C "$AGY_SRC" commit -qm 'Change the guide after installation'
OUT="$(cd "$U2" && "$SCRIPT" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$(staged_list <<< "$OUT")" == ".loom/AGENTS.md" ]]; then
    pass "the recorded release proves its guide even after the source checkout advances"
else
    fail "the recorded guide should still land (rc=$RC, out=$OUT)"
fi
cp "$GUIDE_TEMPLATE" "$U2/.loom/AGENTS.md"
guide_refused "$U2" "$ORIGIN_U2" "an untracked guide matching only the newer source"
git -C "$U2" add -- .loom/AGENTS.md
git -C "$AGY_SRC" show HEAD^:defaults/.loom/AGENTS.md > "$U2/.loom/AGENTS.md"
guide_refused "$U2" "$ORIGIN_U2" "a foreign staged guide behind a genuine working copy"

echo "=== (u4) an unstamped install can identify its source explicitly ==="
guide_primary u4 unstamped
U4="$WORKDIR/primary-u4"
ORIGIN_U4="$WORKDIR/origin-u4.git"
guide_leave_backfill primary-u4
guide_refused "$U4" "$ORIGIN_U4" "a guide with no recorded release or explicit source"
git -C "$U4" add -- .loom/AGENTS.md
OUT="$(cd "$U4" && "$SCRIPT" --source "$AGY_SRC" 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$(git --git-dir="$ORIGIN_U4" diff-tree --no-commit-id --name-only -r main)" == ".loom/AGENTS.md" ]] \
    && cmp -s <(git --git-dir="$ORIGIN_U4" show main:.loom/AGENTS.md) "$GUIDE_TEMPLATE"; then
    pass "the named source verifies an already-staged backfill and lands its exact bytes"
else
    fail "could not land the genuine backfill from the named source (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (v) generated skill pages a real resync retired land with the rest of the resync (#18031) ==="
gh_stub_reset
make_origin origin-v
make_primary origin-v primary-v
V="$WORKDIR/primary-v"
ORIGIN_V="$WORKDIR/origin-v.git"
V_SRC="$WORKDIR/page-source"
V_MARKER='<!-- loom-managed-skill -->'
KEEP=.agents/skills/loom-keep
GONE=.agents/skills/loom-gone
# v_ship <path under defaults/> [line...]
v_ship() {
    local file="$V_SRC/defaults/$1"
    shift
    mkdir -p "${file%/*}"
    printf '%s\n' "$@" > "$file"
}
v_release() {
    git -C "$V_SRC" add -A
    git -C "$V_SRC" commit -qm "$1"
}
v_resync() {
    local out
    if ! out="$(cd "$V" && LOOM_RESYNC_SKIP_USER_SCOPE=1 LOOM_DAEMON_BIN="$FAKE_DAEMON" \
        bash "$RESYNC" --source "$V_SRC" 2>&1)"; then
        fail "fixture: resync-installed.sh failed (out=$out)"
    fi
}

# Release A ships two skills, each with a page.
mkdir -p "$V_SRC"
git -C "$V_SRC" init -q -b main
git -C "$V_SRC" config user.name "$LOOM_NAME"
git -C "$V_SRC" config user.email "$LOOM_EMAIL"
printf '{\n  "version": "9.9.9"\n}\n' > "$V_SRC/package.json"
v_ship hooks/guard-agy-bridge.sh '#!/usr/bin/env bash' 'echo agy guard'
# The release's writer declares page retirement, as the real one does.
v_ship scripts/resync-installed.sh '#!/usr/bin/env bash' 'retire_agent_skill_file() {' '    :' '}'
for skill in "$KEEP" "$GONE"; do
    v_ship "$skill/SKILL.md" '---' "name: ${skill##*/}" '---' "$V_MARKER" 'skill'
done
v_ship "$KEEP/references/kept.md" "$V_MARKER" 'kept page'
v_ship "$KEEP/references/old.md" "$V_MARKER" 'old page'
v_ship "$GONE/references/page.md" "$V_MARKER" 'page of a retired skill'
v_release 'Release A'
printf '.loom/loom-source-path\n' >> "$V/.git/info/exclude"
printf '{}\n' > "$V/.loom/install-metadata.json"
v_resync

# Files the installer never removes, tracked beside what it installed. Every
# one but the unmarked and quoting pages would pass the page's marker proof.
UNMARKED="$KEEP/notes/unmarked.md"
QUOTED="$KEEP/notes/quoted.md"
LINKED="$KEEP/notes/link.md"
PINNED="$KEEP/notes/pinned.md"
NESTED="$KEEP/notes/SKILL.md"
UNDER_LINK="$KEEP/moved/page.md"
STRAY=".agents/skills/loom-stray.md"
mkdir -p "$V/$KEEP/notes" "$V/$KEEP/moved"
printf '%s\n' '# My notes' > "$V/$UNMARKED"
printf '%s\n' '# My notes' '```' "$V_MARKER" '```' > "$V/$QUOTED"
ln -s -- "$V_MARKER" "$V/$LINKED"
for page in "$PINNED" "$NESTED" "$UNDER_LINK" "$STRAY"; do
    printf '%s\n' "$V_MARKER" 'mine' > "$V/$page"
done
printf 'agents-skills/%s\n' "${PINNED#.agents/skills/}" > "$V/.loom/resync-ignore"
git -C "$V" add -A
git -C "$V" commit -qm 'scaffold: release A installed, with some files of our own'
git -C "$V" push -q origin main

# Release B retires one page, and the other skill whole. A tracked link now
# sits where the `moved/` directory would be.
git -C "$V_SRC" rm -rq -- "defaults/$GONE" "defaults/$KEEP/references/old.md"
ln -s references "$V_SRC/defaults/$KEEP/moved"
v_release 'Release B'
v_resync

V_RETIRED="$GONE/SKILL.md"$'\n'"$GONE/references/page.md"$'\n'"$KEEP/references/old.md"
V_KEPT=1
for page in "$UNMARKED" "$QUOTED" "$LINKED" "$PINNED" "$NESTED" "$UNDER_LINK" "$STRAY" "$KEEP/references/kept.md"; do
    [[ -e "$V/$page" || -L "$V/$page" ]] || V_KEPT=0
done
if [[ "$(git -C "$V" ls-files --deleted)" == "$V_RETIRED" && $V_KEPT -eq 1 ]]; then
    pass "the installer retired exactly the two generated pages and the retired SKILL.md"
else
    fail "fixture: unexpected installer removals (deleted=$(git -C "$V" ls-files --deleted), kept=$V_KEPT)"
fi
OUT="$(cd "$V" && "$SCRIPT" --source "$V_SRC" 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$OUT" == *"pushed"* ]] \
    && [[ "$(git --git-dir="$ORIGIN_V" diff-tree --no-commit-id --name-status -r main -- .agents)" \
        == "$(printf 'D\t%s\n' "$GONE/SKILL.md" "$GONE/references/page.md" "$KEEP/references/old.md")" ]]; then
    pass "the retired pages land, beside a skill that still ships and with a retired skill"
else
    fail "landing refused or dropped the installer's page retirements (rc=$RC, out=$OUT)"
fi

echo ""
echo "=== (v2) deleting a page the installer keeps is refused as non-resync dirt (#18031) ==="
V_HEAD="$(git -C "$V" rev-parse HEAD)"
# v_refused <path> <description>: delete it, expect a refusal naming it, restore.
v_refused() {
    local path="$1" out rc
    rm -- "$V/$path"
    out="$(cd "$V" && "$SCRIPT" --source "$V_SRC" --dry-run 2>&1)"; rc=$?
    if [[ $rc -eq 1 && "$out" == *"non-resync dirt"* && "$out" == *"$path"* \
        && "$(git -C "$V" rev-parse HEAD)" == "$V_HEAD" ]]; then
        pass "a deleted $2 is refused"
    else
        fail "accepted the deletion of a $2 (rc=$rc, out=$out)"
    fi
    git -C "$V" checkout -q -- "$path"
}
v_refused "$UNMARKED" "page with no ownership marker"
v_refused "$QUOTED" "page that only quotes the marker"
v_refused "$LINKED" "tracked symlink whose target reads as a generated page"
v_refused "$PINNED" "page pinned in .loom/resync-ignore"
v_refused "$KEEP/references/kept.md" "page the release still ships"
v_refused "$NESTED" "nested SKILL.md below the skill directory"
v_refused "$UNDER_LINK" "page whose directory the release replaced with a link"
v_refused "$STRAY" "marked file directly in .agents/skills, outside any skill directory"
# The skill's SKILL.md path holds a directory: nothing under it is retired.
printf '%s\n' "$V_MARKER" 'mine' > "$V/$KEEP/notes/genuine.md"
git -C "$V" add -- "$KEEP/notes/genuine.md"
git -C "$V" commit -qm 'scaffold: a generated page the release does not ship'
V_HEAD="$(git -C "$V" rev-parse HEAD)"
rm -- "$V/$KEEP/SKILL.md"
mkdir "$V/$KEEP/SKILL.md"
rm -- "$V/$KEEP/notes/genuine.md"
OUT="$(cd "$V" && "$SCRIPT" --source "$V_SRC" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"$KEEP/notes/genuine.md"* ]]; then
    pass "a deleted page of a skill whose SKILL.md is a directory is refused"
else
    fail "accepted a page deletion the installer would not make (rc=$RC, out=$OUT)"
fi
rmdir "$V/$KEEP/SKILL.md"
git -C "$V" checkout -q -- "$KEEP/SKILL.md"
# The same directory, tracked: removing its last file removes it too, so only
# HEAD still shows that the installer skipped the skill.
git -C "$V" checkout -q -- "$KEEP/notes/genuine.md"
V_SKIP_BASE="$(git -C "$V" rev-parse HEAD)"
git -C "$V" rm -q -- "$KEEP/SKILL.md"
mkdir -p "$V/$KEEP/SKILL.md"
printf '%s\n' "$V_MARKER" 'mine' > "$V/$KEEP/SKILL.md/notes.md"
git -C "$V" add -- "$KEEP/SKILL.md/notes.md"
git -C "$V" commit -qm 'scaffold: a directory at the SKILL.md path'
v_resync
V_HEAD="$(git -C "$V" rev-parse HEAD)"
for page in "$KEEP/SKILL.md/notes.md" "$KEEP/notes/genuine.md"; do
    [[ -f "$V/$page" ]] || fail "fixture: the installer removed $page from a skipped skill"
done
git -C "$V" rm -q -- "$KEEP/SKILL.md/notes.md"
# The installer's staged copy of the skill it could not write lands inside the
# directory; drop it so the directory goes, as in a checkout without one.
rm -f -- "$V/$KEEP/SKILL.md"/.resync-stage.*
[[ ! -d "$V/$KEEP/SKILL.md" ]] || rmdir "$V/$KEEP/SKILL.md" || fail "fixture: the directory at SKILL.md survived"
rm -- "$V/$KEEP/notes/genuine.md"
OUT="$(cd "$V" && "$SCRIPT" --source "$V_SRC" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 1 && "$OUT" == *"non-resync dirt"* && "$OUT" == *"$KEEP/notes/genuine.md"* ]]; then
    pass "a removed directory at SKILL.md still refuses the skill's page deletions"
else
    fail "accepted page deletions of a skipped skill (rc=$RC, out=$OUT)"
fi
git -C "$V" reset -q --hard "$V_SKIP_BASE"
V_HEAD="$V_SKIP_BASE"
rm -- "$V/$KEEP/notes/genuine.md"
# The control for the refusals above: the same page alone is accepted.
OUT="$(cd "$V" && "$SCRIPT" --source "$V_SRC" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$(staged_list <<< "$OUT")" == "$KEEP/notes/genuine.md" ]]; then
    pass "a deleted generated page the release does not ship is accepted"
else
    fail "refused a retired generated page (rc=$RC, out=$OUT)"
fi

# An unstamped --source whose tracked page, or whole skill, is not on disk
# still ships it: the installer reads the index, and so must the landing.
rm -- "$V/.loom/install-metadata.json"
V_META_DIRT="$(git -C "$V" status --porcelain -- .loom/install-metadata.json)"
[[ -z "$V_META_DIRT" ]] || git -C "$V" commit -qm 'scaffold: an unstamped install' -- .loom/install-metadata.json
git -C "$V_SRC" update-index --skip-worktree -- "defaults/$KEEP/references/kept.md"
rm -- "$V_SRC/defaults/$KEEP/references/kept.md"
v_resync
[[ -f "$V/$KEEP/references/kept.md" ]] || fail "fixture: the installer removed a tracked, absent page"
git -C "$V" add -A
git -C "$V" diff --cached --quiet || git -C "$V" commit -qm 'scaffold: resynced unstamped'
V_HEAD="$(git -C "$V" rev-parse HEAD)"
v_refused "$KEEP/references/kept.md" "page an unstamped source tracks but lacks on disk"
git -C "$V_SRC" update-index --no-skip-worktree -- "defaults/$KEEP/references/kept.md"
git -C "$V_SRC" checkout -q -- "defaults/$KEEP/references/kept.md"

# A release whose writer predates page retirement keeps every page. The
# resync above retired our extra page, so track it again.
printf '%s\n' "$V_MARKER" 'mine' > "$V/$KEEP/notes/genuine.md"
git -C "$V" add -- "$KEEP/notes/genuine.md"
git -C "$V" commit -qm 'scaffold: the generated page again'
V_HEAD="$(git -C "$V" rev-parse HEAD)"
printf '%s\n' '#!/usr/bin/env bash' > "$V_SRC/defaults/scripts/resync-installed.sh"
v_refused "$KEEP/notes/genuine.md" "page under a release whose writer retires no pages"
git -C "$V_SRC" checkout -q -- defaults/scripts/resync-installed.sh

echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "${RED}$TESTS_FAILED test(s) failed${NC}"
    exit 1
fi
echo -e "${GREEN}All tests passed${NC}"
exit 0
