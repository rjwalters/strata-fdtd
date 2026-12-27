#!/usr/bin/env bash
# test-worktree-refused-claim-no-lease.sh — Tests for #10204.
#
# `worktree.sh N` used to run `loom-daemon lease ensure` at pre-flight, BEFORE
# its refusal gates. Every refusal therefore left a published lease comment and
# a running renewer behind for a claim the caller was told it did not hold. The
# call now runs only once each arm's own operation has succeeded:
# `_worktree_sparse reconfigure`, `_worktree_existing`, `git worktree add`.
#
# Driven by a stub `loom-daemon` (LOOM_DAEMON_SELF_BIN) that logs every
# invocation. Each subcommand answers from a STUB_* env var; anything unset
# exits 2 (unrecognized -> the script's fail-open / no-daemon path).
#   1. forge check-claim exits 0 (open linked PR)        -> refused, no lease
#   2. safe claim                                        -> created, leased once
#   3. reuse arm (worktree already exists)               -> leased
#   4. claim-lock check-issue exits 1                    -> refused, no lease
#   5. reuse arm, dir is not a git worktree              -> refused, no lease
#   6. #8280 worktree-branch-reuse refusal (local branch) -> refused, no lease
#   7. #7765 fork/cross-repo open PR owns the branch      -> refused, no lease
#   8. `git worktree add` itself fails                   -> no worktree, no lease
#   9. --sparse on an existing worktree, reconfigure fails -> no lease
#  10. --sparse on an existing worktree, reconfigure ok    -> leased
#         (9 and 10 run without a Builder claim: #16759's strict reuse lease is 30-39)
#  11-13. #9828: OPEN_PR refuses only a fresh branch, not origin/local reuse
#  14-19. #14376: a Builder is admitted only on native ownership --
#         14 peer lease already observable at the probe     -> refused, nothing created
#         15 peer wins after the probe, before lease publish -> refused before setup, no deferred publisher
#         16 dispatcher-owned claim (LOOM_SWEEP_CLAIM_OWNED) -> admitted, no flag, lease ensure once
#         17 attended uncontested claim                      -> admitted, ownership established
#         18 explicit --force-claim                          -> the only way the flag is sent
#         19 daemon predating --require-ownership (exit 2)   -> refused (ownership unverified)
#         21 INDETERMINATE ownership token                   -> refused
#         22 same-host sibling lease at the attended probe   -> refused before allocation
#  30-39. #16759: a Builder REOPENING a managed checkout (#14376 gated the
#         creation arms only) is admitted on the same positive ownership --
#         30/31/32 ordinary, --sparse and --full reuse, a peer owns -> refused
#            before _worktree_existing / the reconfigure, checkout untouched
#         33 an unverifiable answer on reuse               -> refused
#         34/35 ordinary and --sparse reuse, OWNED         -> handed over, asked once, first
#         36 --sparse reuse, OWNED, reconfigure fails      -> non-zero, no fail-open lease
#         37 dispatcher-owned claim (LOOM_SWEEP_CLAIM_OWNED) gets the same gate on reuse
#         38/39 a non-strict caller's ordinary and --sparse reuse keep the fail-open lease

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKTREE_SH="$SCRIPTS_DIR/worktree.sh"

RED='\033[0;31m'; GREEN='\033[0;32m'; NC='\033[0m'
TESTS_RUN=0; TESTS_FAILED=0
pass() { TESTS_RUN=$((TESTS_RUN + 1)); echo -e "  ${GREEN}PASS${NC}: $1"; }
fail() { TESTS_RUN=$((TESTS_RUN + 1)); TESTS_FAILED=$((TESTS_FAILED + 1)); echo -e "  ${RED}FAIL${NC}: $1"; }

# Always create worktrees inside the fixture, including on fleet hosts.
unset LOOM_WORKTREE_ROOT LOOM_SWEEP_CLAIM_OWNED LOOM_BUILDER_CLAIM
export LOOM_CONFIG_DEFAULTS_FILE=""
TMP=$(mktemp -d "${TMPDIR:-/tmp}/loom-refused-lease.XXXXXX")
trap 'rm -rf "$TMP"; cd "$SCRIPTS_DIR" 2>/dev/null || true' EXIT

git init -q -b main "$TMP/origin.git" --bare
git init -q -b main "$TMP/repo"
cd "$TMP/repo"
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

# A git shim that fails `git worktree add` (only when GIT_SHIM_FAIL_ADD=1) and
# delegates everything else to the real git.
REAL_GIT="$(command -v git)"
mkdir -p "$TMP/shim"
cat > "$TMP/shim/git" <<SHIMEOF
#!/usr/bin/env bash
if [[ "\${GIT_SHIM_FAIL_ADD:-}" == "1" && "\${1:-}" == "worktree" && "\${2:-}" == "add" ]]; then
    echo "fatal: simulated worktree add failure" >&2; exit 1
fi
[[ "\${1:-}" == "worktree" && "\${2:-}" == "add" ]] && echo "\$*" >> "$TMP/git-add.log"
exec "$REAL_GIT" "\$@"
SHIMEOF
chmod +x "$TMP/shim/git"

run_wt() { # <args...> -> sets RC, resets log
    : > "$LOG"; RC=0
    local flags=()
    [[ "${STUB_STANDALONE:-}" == 1 ]] || flags+=(--require-ownership)
    ./.loom/scripts/worktree.sh "$@" ${flags[@]+"${flags[@]}"} >"$TMP/out.log" 2>&1 || RC=$?
}
lease_calls() { grep -c '^lease ensure' "$LOG" || true; }
expect_refused_no_lease() { # <issue> <label>
    if [[ "$RC" -ne 0 && "$(lease_calls)" -eq 0 && ! -e ".loom/worktrees/issue-$1/.git" ]]; then
        pass "$2: refused, no worktree, no lease"
    else
        fail "$2: rc=$RC leases=$(lease_calls)"; cat "$TMP/out.log"
    fi
}

echo "Test 1: open linked PR (check-claim exit 0), fresh branch -> refused, no lease"
STUB_CHECK_CLAIM_RC=0 run_wt 501
expect_refused_no_lease 501 "check-claim"

echo "Test 2: safe claim (check-claim exit 1) -> worktree created, lease ensured once"
run_wt 502
if [[ "$RC" -eq 0 && -d .loom/worktrees/issue-502 ]]; then pass "worktree created"; else fail "expected success (rc=$RC)"; cat "$TMP/out.log"; fi
if grep -q '^lease ensure 502 ' "$LOG" && [[ "$(lease_calls)" -eq 1 ]]; then pass "lease ensure called once"; else fail "lease ensure calls: $(lease_calls)"; fi

echo "Test 3: reuse arm (worktree exists) -> lease still ensured"
run_wt 502
if [[ "$RC" -eq 0 ]] && grep -q '^lease ensure 502 ' "$LOG"; then pass "reuse arm leases"; else fail "reuse arm did not lease (rc=$RC)"; cat "$TMP/out.log"; fi

echo "Test 4: claim-lock conflict (check-issue exit 1) -> refused, no lease"
STUB_CHECK_ISSUE_RC=1 run_wt 503
expect_refused_no_lease 503 "claim-lock"

echo "Test 5: reuse arm on a directory that is not a git worktree -> refused, no lease"
mkdir -p .loom/worktrees/issue-504
run_wt 504
expect_refused_no_lease 504 "worktree-existing"

echo "Test 6: #8280 branch-reuse refusal on an existing local branch -> refused, no lease"
git branch feature/issue-506
STUB_BRANCH_REUSE_RC=1 run_wt 506
expect_refused_no_lease 506 "branch-reuse"

echo "Test 7: #7765 fork PR owns the branch name -> refused, no lease"
STUB_OPEN_PR_CROSS=1 run_wt 507
expect_refused_no_lease 507 "cross-repo open PR"
if grep -q "FORK" "$TMP/out.log"; then pass "refused by the cross-repo arm"; else fail "not refused by the cross-repo arm"; cat "$TMP/out.log"; fi

echo "Test 8: git worktree add fails -> no worktree, no lease"
GIT_SHIM_FAIL_ADD=1 PATH="$TMP/shim:$PATH" run_wt 508
expect_refused_no_lease 508 "worktree add failure"

echo "Test 9: --sparse on existing worktree (no Builder claim), reconfigure fails -> no lease"
STUB_STANDALONE=1 STUB_SPARSE_RC=1 run_wt 502 --sparse docs
if [[ "$RC" -ne 0 && "$(lease_calls)" -eq 0 ]]; then pass "failed reconfigure, no lease"; else fail "rc=$RC leases=$(lease_calls)"; cat "$TMP/out.log"; fi

echo "Test 10: --sparse on existing worktree, reconfigure succeeds -> leased"
STUB_SPARSE_RC=0 run_wt 502 --sparse docs
if [[ "$RC" -eq 0 ]] && grep -q '^lease ensure 502 ' "$LOG"; then pass "reconfigure leases"; else fail "rc=$RC leases=$(lease_calls)"; cat "$TMP/out.log"; fi

# #9828: the check-claim probe guards fresh-branch creation ONLY. A caller
# reusing an existing feature/issue-<N> branch (a Doctor continuing the open
# PR) must not be refused with OPEN_PR.
echo "Test 11: OPEN_PR + only origin/feature/issue-511 -> created, tracks origin"
# The branch needs its own commit: one that is an ancestor of main counts as
# already landed (#5657), as does a tree-equal one, and correctly falls through to a fresh branch.
git checkout -q -b feature/issue-511 && echo w > pr-work.txt && git add pr-work.txt && git commit -q -m pr-work
git push -q origin feature/issue-511 && git checkout -q main && git branch -D -q feature/issue-511
git fetch -q origin
STUB_CHECK_CLAIM_RC=0 run_wt 511
upstream=$(git -C .loom/worktrees/issue-511 rev-parse --abbrev-ref '@{upstream}' 2>/dev/null || true)
if [[ "$RC" -eq 0 && "$upstream" == "origin/feature/issue-511" ]]; then pass "origin reuse not refused, tracks origin"; else fail "rc=$RC upstream=$upstream"; cat "$TMP/out.log"; fi
if grep -q '^forge check-claim 511' "$LOG"; then fail "probe ran on the origin-reuse path"; else pass "probe skipped on origin reuse"; fi

echo "Test 12: OPEN_PR + only local feature/issue-512 -> created"
git branch feature/issue-512
STUB_CHECK_CLAIM_RC=0 run_wt 512
if [[ "$RC" -eq 0 && -e .loom/worktrees/issue-512/.git ]]; then pass "local reuse not refused"; else fail "rc=$RC"; cat "$TMP/out.log"; fi
if grep -q '^forge check-claim 512' "$LOG"; then fail "probe ran on the local-reuse path"; else pass "probe skipped on local reuse"; fi

echo "Test 13: OPEN_PR + no local or origin branch -> still refused on the fresh-branch path"
STUB_CHECK_CLAIM_RC=0 run_wt 513
expect_refused_no_lease 513 "fresh-branch OPEN_PR"
if grep -q '^forge check-claim 513 --attended-claim$' "$LOG"; then pass "probe ran on the fresh-branch path"; else fail "probe did not run"; cat "$LOG"; fi
if grep -q -- '--force-claim' "$LOG"; then fail "an unauthorized caller got an implicit --force-claim"; else pass "no implicit --force-claim"; fi
if git show-ref --verify --quiet refs/heads/feature/issue-513; then fail "branch created despite refusal"; else pass "no branch created"; fi

# --- #14376: ownership at Builder admission ------------------------------------
# A hook that proves whether project setup ran.
cat > .loom/hooks/post-worktree.sh <<'HOOKEOF'
#!/usr/bin/env bash
touch "$STUB_HOOK_MARK"
HOOKEOF
chmod +x .loom/hooks/post-worktree.sh
export STUB_HOOK_MARK="$TMP/hook-ran"
rm -f "$STUB_HOOK_MARK"
checkout_ready() { grep -q 'Worktree created successfully' "$TMP/out.log"; }
no_peer_side_effects() { # <issue> -- nothing created locally, no setup, no ready output
    local n="$1"
    if [[ ! -e ".loom/worktrees/issue-$n" ]]; then pass "$n: no worktree left"; else fail "$n: worktree left behind"; fi
    if git show-ref --verify --quiet "refs/heads/feature/issue-$n"; then fail "$n: branch left behind"; else pass "$n: no branch left behind"; fi
    if [[ ! -e "$STUB_HOOK_MARK" ]]; then pass "$n: project hook did not run"; else fail "$n: project hook ran"; fi
    if checkout_ready; then fail "$n: checkout-ready output printed"; else pass "$n: no checkout-ready output"; fi
}

echo "Test 14: a peer lease is already observable at the probe (check-claim exit 0) -> refused, nothing created"
STUB_CHECK_CLAIM_RC=0 run_wt 514
expect_refused_no_lease 514 "peer visible at probe"
no_peer_side_effects 514
if grep -q '^lease ensure' "$LOG"; then fail "lease ensure ran for a refused claim"; else pass "no lease attempted"; fi

echo "Test 15: peer wins after the probe, before lease publication -> refused before setup"
rm -f "$STUB_HOOK_MARK"
STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 515
if [[ "$RC" -ne 0 ]]; then pass "nonzero ownership refusal (rc=$RC)"; else fail "peer-owned claim was admitted"; cat "$TMP/out.log"; fi
no_peer_side_effects 515
if [[ "$(lease_calls)" -eq 1 ]] && grep -q '^lease ensure 515 --require-ownership ' "$LOG"; then pass "ownership asked once, no deferred/legacy retry"; else fail "lease calls: $(lease_calls)"; cat "$LOG"; fi
if grep -q "owned by a peer" "$TMP/out.log"; then pass "refusal names the peer"; else fail "refusal not explained"; cat "$TMP/out.log"; fi
STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt --json 515
if grep -q '"error": "PEER_OWNED"' "$TMP/out.log"; then pass "--json carries the PEER_OWNED refusal"; else fail "--json refusal missing"; cat "$TMP/out.log"; fi

echo "Test 16: dispatcher-owned claim -> admitted, probe sent without a bypass flag"
rm -f "$STUB_HOOK_MARK"
LOOM_SWEEP_CLAIM_OWNED=516 run_wt 516
if [[ "$RC" -eq 0 && -e .loom/worktrees/issue-516/.git ]]; then pass "owned claim opens its worktree"; else fail "rc=$RC"; cat "$TMP/out.log"; fi
if grep -q '^forge check-claim 516$' "$LOG"; then pass "probe relies on the daemon's owned-claim exception"; else fail "unexpected probe args"; cat "$LOG"; fi
if [[ -e "$STUB_HOOK_MARK" ]]; then pass "project hook ran"; else fail "project hook did not run"; fi
if [[ -f .loom/worktrees/issue-516/.loom-managed ]]; then pass "managed sentinel written"; else fail "no sentinel"; fi
if [[ "$(lease_calls)" -eq 1 ]]; then pass "ownership asked once"; else fail "lease calls: $(lease_calls)"; fi

echo "Test 17: attended uncontested claim -> admitted, ownership established"
rm -f "$STUB_HOOK_MARK"
run_wt 517
if [[ "$RC" -eq 0 && -f .loom/worktrees/issue-517/.loom-managed ]]; then pass "attended claim admitted"; else fail "rc=$RC"; cat "$TMP/out.log"; fi
if grep -q '^forge check-claim 517 --attended-claim$' "$LOG" && grep -q '^lease ensure 517 --require-ownership ' "$LOG"; then pass "attended probe + ownership arbitration"; else fail "wrong calls"; cat "$LOG"; fi

echo "Test 18: --force-claim is sent only when the caller asks for it"
STUB_CHECK_CLAIM_RC=1 run_wt 518 --force-claim
if [[ "$RC" -eq 0 ]] && grep -q '^forge check-claim 518 --force-claim$' "$LOG"; then pass "explicit force is explicit"; else fail "rc=$RC"; cat "$LOG"; fi

echo "Test 19: daemon predating --require-ownership (exit 2) -> ownership unverified, refused"
rm -f "$STUB_HOOK_MARK"
STUB_VERSION=99.0.0 STUB_OWNERSHIP_RC=2 STUB_OWNERSHIP_TOKEN='' run_wt --json 519
if [[ "$RC" -ne 0 ]]; then pass "old daemon cannot prove ownership: refused (rc=$RC)"; else fail "unverified ownership admitted"; cat "$TMP/out.log"; fi
no_peer_side_effects 519
if grep -q '"error": "DAEMON_INCOMPATIBLE"' "$TMP/out.log" && grep -q 'loom-daemon-update.sh --fetch' "$TMP/out.log"; then pass "unsupported strict argument reports an actionable refusal despite a high version"; else fail "unsupported argument diagnosis missing"; cat "$TMP/out.log"; fi

echo "Test 25: a CLI silently ignoring the strict argument cannot admit a Builder"
STUB_OWNERSHIP_TOKEN='' run_wt --json 525
no_peer_side_effects 525
if [[ "$RC" -ne 0 ]] && grep -q '"error": "OWNERSHIP_UNVERIFIED"' "$TMP/out.log"; then pass "empty success refused"; else fail "empty success admitted"; cat "$TMP/out.log"; fi

echo "Test 26: a backported strict capability admits only a positive ownership result"
STUB_VERSION=0.1.0 run_wt 526
if [[ "$RC" -eq 0 && -f .loom/worktrees/issue-526/.loom-managed ]] && grep -q '^lease ensure 526 --require-ownership ' "$LOG"; then pass "backported capability admits exact OWNED"; else fail "backported admission failed"; cat "$LOG" "$TMP/out.log"; fi
rm -f "$STUB_HOOK_MARK"
STUB_VERSION=0.1.0 STUB_OWNERSHIP_TOKEN=INDETERMINATE STUB_OWNERSHIP_RC=2 run_wt --json 527
no_peer_side_effects 527
if [[ "$RC" -ne 0 ]] && grep -q '"error": "OWNERSHIP_UNVERIFIED"' "$TMP/out.log"; then pass "recognized argument without positive ownership refused"; else fail "unverifiable ownership admitted or mislabeled"; cat "$TMP/out.log"; fi

echo "Test 21: INDETERMINATE ownership (exit 0) -> refused, nothing created"
rm -f "$STUB_HOOK_MARK"
STUB_OWNERSHIP_RC=0 STUB_OWNERSHIP_TOKEN=INDETERMINATE run_wt 521
if [[ "$RC" -ne 0 ]]; then pass "indeterminate ownership refused (rc=$RC)"; else fail "indeterminate ownership admitted"; cat "$TMP/out.log"; fi
no_peer_side_effects 521
STUB_OWNERSHIP_RC=0 STUB_OWNERSHIP_TOKEN=INDETERMINATE run_wt --json 521
if grep -q '"error": "OWNERSHIP_UNVERIFIED"' "$TMP/out.log"; then pass "--json carries OWNERSHIP_UNVERIFIED"; else fail "--json refusal missing"; cat "$TMP/out.log"; fi

echo "Test 22: same-host sibling lease visible at the attended probe (check-claim exit 0) -> refused before allocation"
rm -f "$STUB_HOOK_MARK"
STUB_CHECK_CLAIM_RC=0 run_wt 522
expect_refused_no_lease 522 "same-host sibling lease"
no_peer_side_effects 522
if grep -q '^forge check-claim 522 --attended-claim$' "$LOG"; then pass "attended probe asked (no lease passes it)"; else fail "wrong probe"; cat "$LOG"; fi

echo "Test 20: indeterminate ownership (exit 0) and Doctor origin reuse keep the fail-open lease"
git checkout -q -b feature/issue-520 && echo w > w520.txt && git add w520.txt && git commit -q -m w520
git push -q origin feature/issue-520 && git checkout -q main && git branch -D -q feature/issue-520
git fetch -q origin
STUB_OWNERSHIP_RC=4 STUB_STANDALONE=1 run_wt 520
if [[ "$RC" -eq 0 ]] && grep -q '^lease ensure 520 --watch-pid' "$LOG" && ! grep -q -- '--require-ownership' "$LOG"; then pass "authorized branch reuse unaffected"; else fail "rc=$RC"; cat "$LOG" "$TMP/out.log"; fi

echo "Test 23: standalone (non-Builder) fresh creation keeps the fail-open lease even when ownership is unverifiable"
STUB_CHECK_CLAIM_RC=1 STUB_OWNERSHIP_RC=2 STUB_OWNERSHIP_TOKEN='' STUB_STANDALONE=1 run_wt 523
if [[ "$RC" -eq 0 && -e ".loom/worktrees/issue-523/.git" ]] && ! grep -q -- '--require-ownership' "$LOG"; then pass "standalone not refused"; else fail "rc=$RC"; cat "$LOG" "$TMP/out.log"; fi

echo "Test 24: another creator's partial directory cannot be reused by a Builder"
git worktree add -q .loom/worktrees/issue-524 -b feature/issue-524
run_wt 524
if [[ "$RC" -ne 0 && "$(lease_calls)" -eq 0 && ! -f .loom/worktrees/issue-524/.loom-managed ]]; then pass "partial Builder reuse refused without a lease or sentinel"; else fail "partial checkout admitted"; cat "$LOG" "$TMP/out.log"; fi
if [[ -f .loom/worktrees/issue-524/.git ]]; then pass "other creator's checkout left untouched"; else fail "partial checkout removed"; fi
# #14438: the refusal names the checkout, the shape it found, and the one
# documented operator procedure.
if grep -qF "ownership is not ready: $PWD/.loom/worktrees/issue-524 has no .loom-managed sentinel" "$TMP/out.log" \
    && grep -qF 'section "Builder worktree ownership is not ready" (#14438)' "$TMP/out.log" \
    && ! grep -qF ".loom-unclaimed marker" "$TMP/out.log"; then
    pass "partial refusal names path, missing sentinel and the recovery section"
else fail "partial refusal lacks the path, shape or recovery section"; cat "$TMP/out.log"; fi
touch .loom/worktrees/issue-524/.loom-managed .loom/worktrees/issue-524/.loom-unclaimed
run_wt 524 --sparse docs
if [[ "$RC" -ne 0 && "$(lease_calls)" -eq 0 ]]; then pass "unclaimed Builder reuse refused before sparse reconfigure"; else fail "unclaimed checkout admitted"; cat "$LOG" "$TMP/out.log"; fi
run_wt 524
if [[ "$RC" -ne 0 && "$(lease_calls)" -eq 0 ]] \
    && grep -qF "ownership is not ready: $PWD/.loom/worktrees/issue-524 carries a .loom-unclaimed marker" "$TMP/out.log" \
    && grep -qF 'section "Builder worktree ownership is not ready" (#14438)' "$TMP/out.log" \
    && ! grep -qF "has no .loom-managed sentinel" "$TMP/out.log"; then
    pass "unclaimed refusal names path, marker and the recovery section"
else fail "unclaimed refusal lacks the path, shape or recovery section"; cat "$TMP/out.log"; fi
rm .loom/worktrees/issue-524/.loom-unclaimed
run_wt 524
if [[ "$RC" -eq 0 ]]; then pass "ready managed checkout remains reusable"; else fail "ready checkout refused"; cat "$TMP/out.log"; fi

echo "Test 27: Builder on an existing LOCAL branch, peer owns -> refused, branch kept, no lease/hook"
git branch feature/issue-527
rm -f "$STUB_HOOK_MARK"
STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 527
if [[ "$RC" -ne 0 && ! -e .loom/worktrees/issue-527/.git && ! -e "$STUB_HOOK_MARK" ]] && grep -q '^lease ensure 527 --require-ownership' "$LOG"; then pass "local-branch Builder refused by strict ownership"; else fail "rc=$RC"; cat "$LOG" "$TMP/out.log"; fi
if git show-ref --verify --quiet refs/heads/feature/issue-527; then pass "pre-existing local branch preserved"; else fail "pre-existing branch deleted"; fi

echo "Test 28: Builder on an existing ORIGIN branch, peer owns -> refused, origin branch kept, no hook"
git checkout -q -b feature/issue-528 && echo w > w528.txt && git add w528.txt && git commit -q -m w528
git push -q origin feature/issue-528 && git checkout -q main && git branch -D -q feature/issue-528
git fetch -q origin
STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 528
if [[ "$RC" -ne 0 && ! -e .loom/worktrees/issue-528/.git && ! -e "$STUB_HOOK_MARK" ]] && grep -q '^lease ensure 528 --require-ownership' "$LOG"; then pass "origin-branch Builder refused by strict ownership"; else fail "rc=$RC"; cat "$LOG" "$TMP/out.log"; fi
if git ls-remote --exit-code --heads origin feature/issue-528 >/dev/null; then pass "origin branch untouched"; else fail "origin branch lost"; fi

echo "Test 29: Gitea (check-claim declined, exit 3) with a visible peer lease -> refused BEFORE git worktree add"
: > "$TMP/git-add.log"
STUB_CHECK_CLAIM_RC=3 STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 529
if [[ "$RC" -ne 0 && ! -s "$TMP/git-add.log" ]]; then pass "no git worktree add on a declined probe with a peer lease"; else fail "rc=$RC adds=$(cat "$TMP/git-add.log")"; cat "$LOG" "$TMP/out.log"; fi
if git show-ref --verify --quiet refs/heads/feature/issue-529; then fail "branch allocated"; else pass "no branch allocated"; fi

# --- #16759: a Builder REOPENING a managed checkout ------------------------------------
# #14376 gated the two creation arms on positive native ownership; both
# existing-directory exits still ended in the fail-open `_wt_lease_claim`, after
# `_worktree_sparse reconfigure` / `_worktree_existing` had already run for
# whoever asked. The checkout below carries a commit, uncommitted work of every
# kind and a real sparse cone, so "untouched" is compared, not assumed.
run_wt 530
if [[ "$RC" -eq 0 && -f .loom/worktrees/issue-530/.loom-managed ]]; then pass "fixture: managed checkout opened for issue 530"; else fail "fixture setup failed (rc=$RC)"; cat "$LOG" "$TMP/out.log"; fi
wt530=.loom/worktrees/issue-530
(
    cd "$wt530"
    echo tracked > w530.txt; git add w530.txt; git commit -q -m w530
    git sparse-checkout set docs
    echo staged > s530.txt; git add s530.txt
    echo "unstaged edit" >> w530.txt
    echo untracked > u530.txt
)
tip530=$(git rev-parse feature/issue-530)
head530=$(git -C "$wt530" rev-parse HEAD)
status530=$(git -C "$wt530" status --porcelain)
cone530=$(git -C "$wt530" sparse-checkout list)
untouched_530() { # <label>: the refusal changed nothing a Builder could feel
    if [[ -f "$wt530/.loom-managed" && ! -e "$wt530/.loom-unclaimed" && ! -e "$STUB_HOOK_MARK" ]] \
        && [[ "$(git rev-parse feature/issue-530)" == "$tip530" && "$(git -C "$wt530" rev-parse HEAD)" == "$head530" ]] \
        && [[ "$(git -C "$wt530" status --porcelain)" == "$status530" ]] \
        && [[ "$(git -C "$wt530" sparse-checkout list)" == "$cone530" ]]; then
        pass "$1: branch, checkout, uncommitted work and sparse cone untouched, no project hook"
    else
        fail "$1: refusal altered the checkout"
        git -C "$wt530" status --short --branch; git -C "$wt530" sparse-checkout list
    fi
}
asked_strict_once() { # <issue>: exactly one lease call, the ownership one
    [[ "$(lease_calls)" -eq 1 ]] && grep -q "^lease ensure $1 --require-ownership " "$LOG"
}
logged_before() { # < BRE a> < BRE b>: a's first log line precedes b's
    local _a _b
    _a=$(grep -n -- "$1" "$LOG" | head -1 | cut -d: -f1); _b=$(grep -n -- "$2" "$LOG" | head -1 | cut -d: -f1)
    [[ -n "$_a" && -n "$_b" && "$_a" -lt "$_b" ]]
}
refused_reuse() { # <label> <verb-log-pattern that must NOT have run>
    if [[ "$RC" -eq 1 ]] && grep -qF "refusing to hand over a worktree" "$TMP/out.log" \
        && asked_strict_once 530 && ! grep -q -- "$2" "$LOG"; then
        pass "$1: refused (exit 1) by the one strict ownership call, before any checkout change"
    else
        fail "$1: rc=$RC leases=$(lease_calls)"; cat "$LOG" "$TMP/out.log"
    fi
    untouched_530 "$1"
    if checkout_ready; then fail "$1: checkout-ready output printed"; else pass "$1: no checkout-ready output"; fi
}

echo "Test 30: #16759 ordinary reuse, a peer holds the lease -> refused BEFORE _worktree_existing, nothing touched"
rm -f "$STUB_HOOK_MARK"
STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 530
if grep -qF "Issue #530 is owned by a peer" "$TMP/out.log"; then pass "ordinary reuse names the peer"; else fail "peer refusal not explained"; cat "$TMP/out.log"; fi
refused_reuse "ordinary reuse" '^worktree-existing'
STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt --json 530
if [[ "$RC" -eq 1 ]] && grep -q '"error": "PEER_OWNED"' "$TMP/out.log" && ! grep -q '"success": true' "$TMP/out.log"; then
    pass "--json reuse carries the PEER_OWNED refusal and no success document"
else fail "--json reuse refusal missing"; cat "$TMP/out.log"; fi

echo "Test 31: #16759 --sparse reuse, a peer holds the lease -> refused BEFORE the reconfigure, cone unchanged"
STUB_SPARSE_RC=0 STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 530 --sparse src
refused_reuse "--sparse reuse" '^worktree-sparse --arm reconfigure'

echo "Test 32: #16759 --full reuse, a peer holds the lease -> refused BEFORE the reconfigure"
STUB_SPARSE_RC=0 STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt --json 530 --full
if [[ "$RC" -eq 1 ]] && grep -q '"error": "PEER_OWNED"' "$TMP/out.log"; then pass "--full reuse carries the PEER_OWNED refusal"; else fail "rc=$RC"; cat "$TMP/out.log"; fi
refused_reuse "--full reuse" '^worktree-sparse --arm reconfigure'

echo "Test 33: #16759 --sparse reuse, ownership unverifiable -> refused BEFORE the reconfigure"
STUB_SPARSE_RC=0 STUB_OWNERSHIP_RC=0 STUB_OWNERSHIP_TOKEN=INDETERMINATE run_wt --json 530 --sparse src
if [[ "$RC" -eq 1 ]] && grep -q '"error": "OWNERSHIP_UNVERIFIED"' "$TMP/out.log"; then pass "unverifiable ownership refused on reuse"; else fail "rc=$RC"; cat "$TMP/out.log"; fi
refused_reuse "unverifiable reuse" '^worktree-sparse --arm reconfigure'

echo "Test 34: #16759 ordinary reuse, OWNED -> handed over; ownership asked once, before _worktree_existing"
STUB_OWNERSHIP_RC=0 STUB_OWNERSHIP_TOKEN=OWNED run_wt --json 530
if [[ "$RC" -eq 0 ]] && grep -q '"success": true' "$TMP/out.log" && grep -qF '"worktreePath": "'"$(cd "$wt530" && pwd)"'"' "$TMP/out.log"; then
    pass "owned ordinary reuse hands over the checkout"
else fail "rc=$RC"; cat "$LOG" "$TMP/out.log"; fi
if asked_strict_once 530 && logged_before '^lease ensure 530 --require-ownership' '^worktree-existing'; then
    pass "ownership precedes _worktree_existing; no fail-open second call"
else fail "wrong order or calls"; cat "$LOG"; fi

echo "Test 35: #16759 --sparse reuse, OWNED -> reconfigured after ownership; ownership asked once"
STUB_SPARSE_RC=0 STUB_OWNERSHIP_RC=0 STUB_OWNERSHIP_TOKEN=OWNED run_wt 530 --sparse src
if [[ "$RC" -eq 0 ]] && asked_strict_once 530 && logged_before '^lease ensure 530 --require-ownership' '^worktree-sparse --arm reconfigure'; then
    pass "ownership precedes the reconfigure; no fail-open second call"
else fail "rc=$RC"; cat "$LOG" "$TMP/out.log"; fi

echo "Test 36: #16759 --sparse reuse, OWNED, reconfigure fails -> non-zero, no fail-open lease"
STUB_SPARSE_RC=1 run_wt 530 --sparse src
if [[ "$RC" -ne 0 ]] && asked_strict_once 530 && grep -q '^worktree-sparse --arm reconfigure' "$LOG"; then
    pass "failed reconfigure after ownership: non-zero, the owner's one lease call, no fail-open lease"
else fail "rc=$RC leases=$(lease_calls)"; cat "$LOG" "$TMP/out.log"; fi

echo "Test 37: #16759 a dispatcher-owned claim reopening its checkout gets the same gate"
rm -f "$STUB_HOOK_MARK"
LOOM_SWEEP_CLAIM_OWNED=530 STUB_STANDALONE=1 STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 530
refused_reuse "displaced dispatched reuse" '^worktree-existing'
LOOM_SWEEP_CLAIM_OWNED=530 STUB_STANDALONE=1 run_wt 530
if [[ "$RC" -eq 0 ]] && asked_strict_once 530; then pass "dispatched claim admitted on a positive result"; else fail "rc=$RC"; cat "$LOG" "$TMP/out.log"; fi

echo "Test 38: #16759 a non-strict caller's ordinary reuse keeps the fail-open lease, whatever ownership would say"
STUB_STANDALONE=1 STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 530
if [[ "$RC" -eq 0 ]] && [[ "$(lease_calls)" -eq 1 ]] && grep -q '^lease ensure 530 --watch-pid' "$LOG"; then
    pass "non-strict reuse: one fail-open lease, ownership never asked"
else fail "rc=$RC"; cat "$LOG" "$TMP/out.log"; fi

echo "Test 39: #16759 a non-strict caller's --sparse reuse reconfigures first, then takes the fail-open lease"
STUB_STANDALONE=1 STUB_SPARSE_RC=0 STUB_OWNERSHIP_RC=4 STUB_OWNERSHIP_TOKEN=PEER_OWNED run_wt 530 --sparse src
if [[ "$RC" -eq 0 ]] && [[ "$(lease_calls)" -eq 1 ]] && grep -q '^lease ensure 530 --watch-pid' "$LOG" \
    && logged_before '^worktree-sparse --arm reconfigure' '^lease ensure 530'; then
    pass "non-strict --sparse reuse unchanged"
else fail "rc=$RC"; cat "$LOG" "$TMP/out.log"; fi

echo "Test 40: #16759 strict reuse of an unregistered managed directory -> refused BEFORE any lease call, directory kept"
wt531=".loom/worktrees/issue-531"
mkdir -p "$wt531"; touch "$wt531/.loom-managed" "$wt531/keep.txt"
for mode in ordinary sparse full; do
    case "$mode" in sparse) margs=(--sparse src) ;; full) margs=(--full) ;; *) margs=() ;; esac
    STUB_SPARSE_RC=0 run_wt --json 531 ${margs[@]+"${margs[@]}"}
    if [[ "$RC" -eq 1 && "$(lease_calls)" -eq 0 && -e "$wt531/keep.txt" ]] \
        && grep -q '"error": "WORKTREE_UNREGISTERED"' "$TMP/out.log" && ! grep -qE '^(worktree-sparse --arm|worktree-existing [^-]|worktree-cleanup)' "$LOG"; then
        pass "$mode reuse: refused, zero lease calls, no checkout verb, directory survives"
    else fail "$mode: rc=$RC leases=$(lease_calls)"; cat "$LOG" "$TMP/out.log"; fi
done

echo "Test 41: #17345 minimal Builder worktree.sh --json <N> --require-ownership pipeline works against real helper with spaced LOOM_WORKTREE_ROOT"
MIN_BUILDER_MD="$SCRIPTS_DIR/../roles/minimal/builder.md"
# shellcheck disable=SC2016
BUILDER_WT_CMD="$(sed -n 's/.*`\(WORKTREE=".*&& cd "\$WORKTREE"\)`.*/\1/p' "$MIN_BUILDER_MD" | sed 's/<N>/532/g')"
if [[ -z "$BUILDER_WT_CMD" ]]; then
    fail "could not extract WORKTREE pipeline from $MIN_BUILDER_MD"
else
    : > "$LOG"; RC=0
    (
        export LOOM_WORKTREE_ROOT="$TMP/wt root with spaces"
        WORKTREE=""
        eval "$BUILDER_WT_CMD"
        printf 'verified no-op\n' > "$WORKTREE/.no-changes-needed"
        [[ "$(pwd -P)" == "$(cd "$WORKTREE" && pwd -P)" ]]
        [[ "$WORKTREE" == "$TMP/wt root with spaces/"*"/issue-532" ]]
        [[ "$(git rev-parse --abbrev-ref HEAD)" == "feature/issue-532" ]]
    ) >"$TMP/out532.log" 2>&1 || RC=$?
    if [[ "$RC" -eq 0 ]] && compgen -G "$TMP/wt root with spaces/*/issue-532/.no-changes-needed" >/dev/null && asked_strict_once 532; then
        pass "minimal Builder pipeline enters spaced worktree and writes .no-changes-needed"
    else
        fail "minimal Builder pipeline failed (rc=$RC)"; cat "$LOG" "$TMP/out532.log"
    fi
fi

echo
echo "Tests run: $TESTS_RUN, failed: $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]]
