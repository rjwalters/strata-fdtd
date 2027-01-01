#!/usr/bin/env bash
# Loom PR Merge - Worktree-safe merge using forge API (GitHub or Gitea)
# Usage: ./.loom/scripts/merge-pr.sh <pr-number> [options]
#
# Merges a PR via the forge API (not `gh pr merge`) to avoid
# "already used by worktree" errors when merging from inside a worktree.
#
# Supports both GitHub and Gitea forges. Forge detection is automatic
# (see forge-helpers.sh for details).
#
# Options:
#   --no-cleanup-worktree  Skip local worktree AND local branch cleanup after
#                          merge. It has no effect on the default GitHub path
#                          (no --worktree-path, no --remove-ignored) WHILE a
#                          loom-daemon that watches this workspace is running:
#                          the daemon's merge-observation pass owns cleanup
#                          there (#14905) and cannot see this flag. With no
#                          such daemon the script cleans up inline and the
#                          flag applies (#15714). On a non-GitHub forge, or
#                          alongside --worktree-path or --remove-ignored, it
#                          skips only this script's own inline cleanup; on
#                          GitHub the daemon's pass can still clean up when it
#                          observes the merge.
#                          LOOM_PRESERVE_WORKTREE=1 in the daemon's environment
#                          makes that merge-observation pass skip cleanup (the
#                          periodic reapers have their own settings).
#   --cleanup-worktree     (no-op, worktree cleanup is now the default)
#   --worktree-path <dir>  Explicit worktree path to clean up (bypasses
#                          .loom-managed sentinel guard — caller asserts
#                          responsibility). Also deletes the matching local
#                          branch via `git branch -d` (refuses on unmerged
#                          commits — Git's own safety check).
#   --remove-ignored       With --worktree-path: also remove the worktree when it
#                          holds gitignored files that are not regenerable build
#                          artifacts (#13599). Without it such a worktree is kept.
#   --dry-run              Show what would happen without merging
#   --auto                 No-op (#12063 slice 2): merge-pr no longer waits for checks;
#                          GitHub's required checks gate the merge call itself.
#   --allow-stacked-children
#                          Bypass the pre-merge merge-ordering guard's hard-block
#                          path. That guard's DEFAULT behavior, when the parent
#                          branch (feature/issue-N) still has open stacked child
#                          PRs targeting it, is now to pin the parent's tip to
#                          refs/loom/parent/<branch> and proceed with a WARNING
#                          (see #7982) — it only still hard-blocks when the tip
#                          could not be pinned (a detached/unreadable parent).
#                          This flag skips straight past that remaining block
#                          (operator asserts responsibility, mirroring
#                          --worktree-path). See #3747 item 2.
#   --allow-red-tree       Proceed past a failing repo `merge.treeChecks` gate (warns +
#                          audit comment). See #10026.
#   --allow-red-required <context>
#                          Repeatable. Merge over a red REQUIRED status-check
#                          context, for exactly the named context(s). Without
#                          it a merge refuses (exit 1) when any required
#                          context concluded red, and holds (exit 5) when one
#                          is missing or pending — even with a token that
#                          could bypass branch protection. Warns and, on a
#                          real merge, posts a PR audit comment, like
#                          --allow-unapproved. See #10688.
#   --allow-missing-required <context>
#                          Repeatable. Merge over a missing (`not reported`)
#                          or pending REQUIRED status-check context, for
#                          exactly the named context(s) — e.g. during a GitHub
#                          Actions outage when required workflows never start.
#                          Does NOT override red/failing contexts (use
#                          --allow-red-required for those); any other missing
#                          or pending context still holds (exit 5). Warns and,
#                          on a real merge, posts a PR audit comment. Attended
#                          operator escape hatch only (never used by
#                          unattended Champion). See #17273.
#   --release-hold         Release Champion's human-merge hold (loom:pr +
#                          loom:blocked) and merge, as the operator it waits
#                          for (#13517). Refuses unless the head is both
#                          Champion's hold-state head and the Judge-approved
#                          head, or was reached from them only by merging the
#                          base branch — what `gh pr update-branch` does
#                          (#16907). That is proven from git objects and the
#                          forge, never a marker: any other commit, a rebase,
#                          a hand-resolved merge, or an ancestry that cannot
#                          be read refuses. Posts an audit comment naming the
#                          operator;
#                          --dry-run reports without writing. The release is
#                          written only after the required-context gate passes:
#                          exit 5 there leaves the hold in place (#14101).
#                          Also refuses (exit 1, #16144) when the newest
#                          successful REQUIRED check at the head completed
#                          before the base branch's tip commit: a held PR's
#                          green checks can predate a checker, baseline or pin
#                          that landed on main since, and two consumer mains
#                          went red that way on 2026-11-30. The refusal names
#                          the check and the tip and prints the refresh command
#                          (`gh pr update-branch <N>`, or re-run CI); it never
#                          refreshes, waits or retries — the one narrow
#                          exception to #12063, on this path only. Skipped when
#                          a merge queue gates the base (it re-tests the merged
#                          result), and fail-closed on an unreadable forge.
#   --allow-stale-checks   With --release-hold only (#16144): release past the
#                          stale-check refusal above, for a release the
#                          operator has judged safe; the audit comment records
#                          that it was used. An error without --release-hold —
#                          the normal merge flow gains no such guard (#12063).
#   --allow-unapproved     Bypass the pre-merge loom:pr review-signal guard,
#                          which otherwise hard-blocks merging a PR whose
#                          current head carries no loom:pr label (no
#                          forge-visible signal Judge reviewed it — e.g. a
#                          Doctor rebase cleared it via the staleness guard).
#                          The bypass is recorded as a warning and, on a real
#                          (non-dry-run) merge, best-effort as a PR comment
#                          audit trail. Operator asserts responsibility,
#                          mirroring --allow-stacked-children. See #7419.
#   --no-cleanup-primary   Skip the automatic primary-checkout branch cleanup
#                          (#5015): when the merged branch is checked out in
#                          the PRIMARY repo checkout (not a worktree) and it
#                          is provably safe (clean tree, no stash entries,
#                          tip matches the merged PR head SHA), the script
#                          normally checks out the default branch there and
#                          deletes the merged branch automatically instead of
#                          just printing manual instructions. Pass this to
#                          always print the manual instructions instead.
#                          Like --no-cleanup-worktree it has no effect on the
#                          default GitHub path (no --worktree-path, no
#                          --remove-ignored) while a loom-daemon that watches
#                          this workspace is running: the daemon's
#                          merge-observation pass owns primary-checkout cleanup
#                          there (#14905) and cannot see the flag. With no such
#                          daemon the script cleans up inline and the flag
#                          applies (#15714). On a
#                          non-GitHub forge, or alongside --worktree-path or
#                          --remove-ignored, it skips only this script's own
#                          inline cleanup; on GitHub the daemon's pass can
#                          still clean up when it observes the merge.
#                          LOOM_PRESERVE_WORKTREE=1 in the daemon's environment
#                          makes that merge-observation pass skip cleanup (the
#                          periodic reapers have their own settings).
#   --cleanup-primary      (no-op, primary-checkout cleanup is the default)
#   --expected-head <sha>  Fail-closed head pin (#11859): refuse (exit 8) unless
#                          the PR's head is exactly this full SHA, checked on
#                          the first uncached PR read and again on the merge
#                          precondition read, which then gates the forge merge
#                          call on the CALLER's SHA instead of its own read. A
#                          targeted Champion (`/loom:champion --pr N`) passes
#                          the head it evaluated, so a push after its
#                          evaluation can never be merged under its verdict.
#                          Any later head move exits 3: under the pin the #8164
#                          self-sync retry is declined (its check reads only the
#                          merge commit's parents, never its tree), so a fresh
#                          evaluation of the new head always comes first.
#
# By default, the local worktree AND the local branch it held are cleaned up
# after a successful merge (#4100). Pass --no-cleanup-worktree to skip both
# (e.g., when other terminals may have their CWD inside the worktree, or the
# branch has unpushed commits you want to keep) wherever this script runs the
# cleanup itself: a non-GitHub forge, --worktree-path / --remove-ignored, or
# a GitHub checkout that no running loom-daemon watches (#15714). On the
# default GitHub path with such a daemon the flag has no effect (see "Cleanup
# ownership" below).
#
# Cleanup is restricted to Loom-managed worktrees (those containing the
# .loom-managed sentinel written by worktree.sh). Worktrees lacking the
# sentinel are treated as user-owned and never removed. Set
# LOOM_PRESERVE_WORKTREE=1 in the script's environment to skip its inline cleanup.
#
# Cleanup ownership on GitHub (#14905): while a loom-daemon that watches this
# workspace is running, and unless --worktree-path or --remove-ignored is
# passed, this script runs no cleanup itself. The daemon's merge-observation
# pass removes the worktree, deletes its local branch and auto-cleans the
# primary checkout on its own later tick, under the same safety gates. It
# cannot see --no-cleanup-worktree or --no-cleanup-primary, so both flags have
# no effect there, and neither does a LOOM_PRESERVE_WORKTREE=1 set only for
# this script: the pass reads that variable from the daemon's own
# environment, which is that pass's one opt-out. It does not control the
# periodic worktree and primary-checkout reapers, which have their own enable
# settings and eligibility checks and can still reap an eligible merged
# worktree after its grace period. With no such daemon the script runs the
# cleanup itself, and both flags and a LOOM_PRESERVE_WORKTREE=1 in its own
# environment apply (#15714).
#
# Local branch deletion (#4100): every cleanup path — the default
# .loom/worktrees/issue-N convention, a discovered Loom-managed worktree at a
# non-standard path, and even the case where no worktree exists at all —
# attempts to delete the merged PR's local branch. Safety is determined by
# whether the local branch tip equals the merged PR's head SHA (not by `git
# branch --merged`, which is always false for a squash merge): a matching tip
# uses `git branch -D` (every commit on the branch was part of the merged PR);
# a non-matching tip (unpushed local work) falls back to `git branch -d`,
# which keeps the branch and reports it instead of force-deleting. A branch
# checked out as the current HEAD (or in another worktree) is never deleted —
# git itself refuses, and the refusal is reported with a specific message
# rather than the generic "unmerged commits" warning. The repo's default
# branch is never a delete target.
#
# Primary-checkout auto-cleanup (#5015): the one case above that is "checked
# out as the current HEAD" AND is specifically the repo's PRIMARY checkout
# (not a linked worktree) gets one extra step: if the tip-matches-head safety
# check already passed AND the primary checkout's working tree is clean with
# no stash entries (re-checked immediately before the mutating step, not
# cached), the script checks out the default branch there and force-deletes
# the branch automatically. A dirty tree, a stash entry, a tip mismatch, or
# --no-cleanup-primary all fall back to printing the manual two-step
# instructions unchanged. On the default GitHub path (no --worktree-path, no
# --remove-ignored) --no-cleanup-primary has no effect only while a
# loom-daemon that watches this workspace is running: there the daemon's
# merge-observation pass owns primary-checkout cleanup (#14905) and cannot
# see the flag (see "Cleanup ownership" above). With no such daemon the
# script cleans up inline and the flag applies (#15714).
#
# Override: pass --worktree-path <dir> to opt into removing a non-Loom
# worktree (the sentinel guard is bypassed only when this flag is supplied).
# Discovery: if neither the default issue-N nor pr-N worktree exists, the
# script walks `git worktree list --porcelain` looking for a worktree whose
# branch matches the merged PR's head branch. It emits a hint (not an
# auto-remove) so the operator can re-run with --worktree-path.
#
# Exit codes (caller table: defaults/docs/merge-pr-exit-code-exceptions.md
# §"Exit-code table"). 3-7 are all "nothing merged, nothing failed": re-queue
# for a later pass, NEVER a failure comment; only exit 1 is a failure.
#   0 = merged
#   1 = failed / refused (a real rejection; see the refusal text).
#   3 = PR head moved past the SHA this attempt gated on (#5579): still
#       Judge-approved, its diff just changed underneath it. See "Merge-ancestry
#       detection trap" in the doc above for why ancestry can't verify this.
#   4 = retired (#12063 slice 1): the #8248 freshness guard and its #8508
#       re-date remedy are gone; never emitted.
#   5 = held: a required context is missing or pending on this head (#10688),
#       or the forge refused the merge call because a required status check is
#       pending or red (#12063 slice 2). On a strict base, merge-exec may
#       update a BEHIND head once before this hold so CI runs on the new head
#       (#17231). The shell fallback leaves the branch update to its owner.
#   7 = held by a sequencing order (#11330): the PR carries loom:pr +
#       loom:sequenced and no other blocker. Prints `LOOM-SEQUENCED-HOLD
#       pr=<N> after=<M>`; the predecessor landing clears it (#9378). Re-queue
#       later; it has no cap of its own (sequence-eval owns release).
#   8 = --expected-head refused (#11859): the PR head is not the SHA the
#       caller evaluated. Prints `LOOM-EXPECTED-HEAD-MISMATCH pr=<N>
#       expected=<sha> actual=<sha|unknown>`. Nothing written; the caller's
#       evaluation is stale, so re-evaluate the new head, never retry blind.

set -euo pipefail; export LOOM_GH_SANCTIONED_SCRIPT=1

# ANSI color codes (one line).
RED='\033[0;31m'; GREEN='\033[0;32m'; BLUE='\033[0;34m'; YELLOW='\033[1;33m'; NC='\033[0m'

error() { echo -e "${RED}Error: $*${NC}" >&2; exit 1; }
# info/success/warning joined onto one line.
info() { echo -e "${BLUE}$*${NC}"; }; success() { echo -e "${GREEN}$*${NC}"; }; warning() { echo -e "${YELLOW}$*${NC}"; }
# #5579: distinct from error() (exit 1) — see "Exit codes" above. Emits to
# stderr like error() so it is visible in logs, but exits 3 so the caller can
# tell "re-queue" from "genuinely failed" without parsing message text.
# Parameters: $1 = error message (may include forge API text), $2 = stale SHA (optional),
# $3 = current head SHA (optional). If both SHAs provided, includes them in output.
error_head_moved() {
  local msg="$1" stale_sha="${2:-}" current_sha="${3:-}"
  if [[ -n "$stale_sha" && -n "$current_sha" ]]; then
    echo -e "${YELLOW}PR head moved during merge attempt (stale approval, not a failure):${NC}" >&2
    echo -e "${YELLOW}  Merge gated on (stale):    $stale_sha${NC}" >&2
    echo -e "${YELLOW}  Current head SHA:         $current_sha${NC}" >&2
    echo -e "${YELLOW}  Details: $msg${NC}" >&2
  else
    echo -e "${YELLOW}PR head moved during merge attempt (stale approval, not a failure): $msg${NC}" >&2
  fi
  exit 3
}

# #11859: --expected-head's fail-closed pin. Distinct exit 8: unlike 3 (a race
# lost mid-merge, re-queue) the caller's evaluation itself is of another tree.
_check_expected_head() { [[ -z "$EXPECTED_HEAD_SHA" || "$1" == "$EXPECTED_HEAD_SHA" ]] && return 0; echo "LOOM-EXPECTED-HEAD-MISMATCH pr=$PR_NUMBER expected=$EXPECTED_HEAD_SHA actual=${1:-unknown}"; echo -e "${RED}Error: Merge refused: PR #$PR_NUMBER head is ${1:-unreadable}, not the --expected-head $EXPECTED_HEAD_SHA the caller evaluated (#11859). Nothing was merged or written; re-evaluate the current head.${NC}" >&2; exit 8; }

# Which route a FAILED merge's forge error TEXT sends the retry loop below down
# (#8191 slice). Prints one of: merge-in-progress (HTTP 405), head-mismatch
# (#5579 — the PR's OWN head moved past the SHA we gated on, so retrying would
# either fail again or silently merge a diff Judge never approved),
# base-modified (the PR's BASE fell behind; rebase-and-retry is correct), other
# (stop). String provenance stays documented on forge_merge_pr in
# lib/forge-helpers.sh — GitHub REST and Gitea verified against each forge's own
# source/spec, the GitHub GraphQL `expectedHeadOid` spelling best-effort from the
# retired server-side arm (#8427).
#
# This replaces three separate `grep` matchers in three separate `if` blocks
# whose relative ORDER was the entire safety property: a head-mismatch reaching
# the base-modified arm answers a moved head with a sleep and another merge
# attempt. Nothing asserted that order except an `awk` scan over THIS
# FILE's source text looking for which `grep` appeared first. It is now one
# ordered `match` in loom-daemon/src/merge_pr/response.rs, pinned by a
# differential against the frozen retired ladder
# (loom-daemon/tests/merge_pr_response_differential.rs) and by the precedence
# unit tests beside the module. Asymmetric case-sensitivity is preserved
# verbatim: the head-mismatch alternation was `grep -Ei`, its two siblings bare
# `grep -q`.
#
# Returns 3 when no route could be OBTAINED — which the caller must never
# collapse into the `other` route. Fails CLOSED there, deliberately: the routes
# are not interchangeable, so an unresolvable binary leaves only "guess a route"
# or "refuse and say which happened", and only the second is distinguishable
# from a merge verdict afterwards. It cannot stop a healthy merge — a merge that
# SUCCEEDS never reaches this function; only one that already failed does.
#
# `printf '%s'`, not the retired `echo "$1"`: bash's `echo` silently swallows an
# argument that is exactly -n/-e/-E, and the response is arbitrary forge bytes.
# The differential's corpus includes those three inputs, so that substitution is
# checked to change no answer rather than assumed equivalent.
_classify_merge_response() { local _k; _k="$(printf '%s' "$1" | "${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr classify-response 2>/dev/null)" || _k=""; [[ "$_k" == "LOOM-MERGE-RESPONSE "* ]] || return 3; printf '%s' "${_k#LOOM-MERGE-RESPONSE }"; }

# _mr_say KEY -- the KEY<TAB>text line of the current `merge-pr merge-route`
# answer ($_MR), or a generic line when the route was synthesized without one.
_mr_say() { local l="${_MR#*$'\n'"$1"$'\t'}"; [[ "$l" != "$_MR" ]] || l="PR #$PR_NUMBER: merge retry, step $1 (no wording: 'merge-pr merge-route' unavailable)"; printf '%s' "${l%%$'\n'*}"; }

# Early help check — runs before any git/forge initialization so --help works
# in any directory and without forge authentication. The text (option list,
# cleanup semantics, exit-code table) is `loom-daemon merge-pr usage`
# (loom-daemon/src/merge_pr/usage.rs + usage.txt, #8191 slice), printed only
# behind its LOOM-MERGE-PR-USAGE sentinel so no other binary's output can pass
# for it. Resolved like _mp_worktree (LOOM_DAEMON_SELF_BIN first, #8134), so
# a suite can pin the implementing binary without touching LOOM_DAEMON_BIN.
# Fails OPEN toward exit 0: a missing/older daemon gets a one-line
# usage plus a pointer on stderr. Help gates nothing, and exit 1 would read as
# a failed merge to a caller probing the script. $_MP_NL, not an inline $'\n'
# pattern: bash 3.2 reads the latter literally (see #8191's partial-comment slice).
if [[ $# -gt 0 ]] && { [[ "$1" == "--help" ]] || [[ "$1" == "-h" ]]; }; then
  _MP_NL=$'\n'; _MP_USAGE="$("${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}" merge-pr usage 2>/dev/null)" || _MP_USAGE=""
  if [[ "$_MP_USAGE" == "LOOM-MERGE-PR-USAGE$_MP_NL"* ]]; then printf '%s\n' "${_MP_USAGE#*"$_MP_NL"}"; exit 0; fi
  echo "Usage: ./.loom/scripts/merge-pr.sh <pr-number> [--dry-run] [--auto] [--no-cleanup-worktree] [--worktree-path <dir>] [options]"
  echo "Full help is 'loom-daemon merge-pr usage', which '${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}' could not print (missing, or predates it). Roll this host: ${BASH_SOURCE[0]%/*}/cli/loom-daemon-update.sh --fetch" >&2
  exit 0
fi

# Find the main repository root (works from worktrees too)
# When run from a worktree, git rev-parse --show-toplevel returns the worktree path,
# not the main repository. This function navigates via the gitdir to find the actual root.
find_main_repo_root() {
  local dir
  dir="$(git rev-parse --show-toplevel 2>/dev/null)" || return 1

  # Check if this is a worktree (has .git file, not directory)
  if [[ -f "$dir/.git" ]]; then
    local gitdir
    gitdir=$(cat "$dir/.git" | sed 's/^gitdir: //')
    # gitdir is like /path/to/repo/.git/worktrees/issue-123
    # main repo is 3 levels up from there
    local main_repo
    main_repo=$(dirname "$(dirname "$(dirname "$gitdir")")")
    if [[ -d "$main_repo/.loom" ]]; then
      echo "$main_repo"
      return 0
    fi
  fi

  # Not a worktree or fallback - return the git root
  echo "$dir"
}

REPO_ROOT="$(find_main_repo_root)" || \
  error "Not in a git repository"

# Source forge helpers for multi-forge support
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/lib/forge-helpers.sh"
# lib/worktree-root.sh is NOT sourced any more (#8191 slice): the overridden-root
# resolution (#3530) that post-merge cleanup needs is `loom-daemon merge-pr
# cleanup-paths`, which resolves it through loom-daemon's own port of that helper
# (loom-daemon/src/worktree_root.rs, `worktree_root_readable`) rather than a
# second copy reached through a sourced lib. See the cleanup block at the bottom.
# Cargo target-dir reclaim (#7239). Post-merge cleanup is the removal path most
# worktrees actually take, so a redirected CARGO_TARGET_DIR/build.target-dir
# would leak its per-worktree build output here more than anywhere else. The
# resolve/reclaim pair runs in-process inside `merge-pr post-merge-cleanup`
# (#9153, #8191): the same Rust decision `worktree.sh remove`, `loom-daemon
# clean` and the reaper share. See the `requires-daemon:` block below.
# Shared "has this branch landed?" primitive (#7812) — the one implementation
# of the question the branch-delete and worktree-preserve guards below ask.
# Required, like forge-helpers.sh above: every branch-delete decision in this
# script depends on it, and a missing lib must fail loudly at startup rather
# than silently degrade a destructive decision to a guess.
# shellcheck source=lib/branch-landed.sh
source "$SCRIPT_DIR/lib/branch-landed.sh"
# Default-branch resolver (#4100) — the local-branch delete guard must never
# target the repo's default branch. Sourced defensively: a repo where this
# fails to resolve (e.g. no network + no origin/HEAD symref) still falls back
# to the literal "main"/"master" check in the local-branch delete (`merge-pr delete-branch`).
DEFAULT_BRANCH_NAME=""
# Sourced UNCONDITIONALLY (#9106). This lib carries check_branch_name, the
# ref-operand validator every forge-derived branch name below must pass before
# it reaches a git argv, and a fail-closed security guard must not be optional:
# the old `if [[ -f ... ]]` guard let a partially-resynced .loom/ drop the
# validator silently. A missing lib now aborts here instead.
# shellcheck source=lib/default-branch.sh
source "$SCRIPT_DIR/lib/default-branch.sh"
DEFAULT_BRANCH_NAME="$(cd "$REPO_ROOT" && loom_default_branch 2>/dev/null || true)"
# "Is a loom-daemon running, and does it visit this checkout?" (#15714): the
# shared pid-file probe
# run-ci-suites.sh and nextest-daemon-guard.sh already use (#6386, #6420).
# Sourced GUARDED, unlike the two libs above: a partially resynced .loom/
# that lacks it must not stop a merge, and its one consumer
# (_daemon_follows_up, below) reads "no lib" as "no daemon" — the direction
# that runs the post-merge work inline rather than skipping it.
if [[ -f "$SCRIPT_DIR/lib/live-daemon-guard.sh" ]]; then
  # shellcheck source=lib/live-daemon-guard.sh
  source "$SCRIPT_DIR/lib/live-daemon-guard.sh"
fi
forge_detect

# Use gh-cached for read-only queries to reduce API calls (see issue #1609)
# Verify the Python interpreter works too — a broken runtime (e.g. unaccepted
# Xcode license) would make every subsequent gh call fail with a misleading error.
GH_CACHED="$REPO_ROOT/.loom/scripts/gh-cached"
if [[ "$FORGE_TYPE" == "github" ]] && [[ -x "$GH_CACHED" ]] && "$GH_CACHED" --version &>/dev/null; then
    GH="$GH_CACHED"
else
    GH="gh"
fi

# #9548: the repo is vetted, not merely resolved. forge_get_repo_nwo asked
# `gh repo view`, which prefers an `upstream` remote over `origin`, and nothing
# checked that the answer was a repo this installation manages or can write.
# loom_write_repo (lib/forge-helpers.sh, sourced above) returns origin only
# when gh resolves there too, the repo is managed here, and the credential has
# WRITE; otherwise the merge is refused before any read or write.
REPO_NWO="$(loom_write_repo "${LOOM_REPO:-}")" || error "Merge refused (#9548): this checkout's repository is not one this installation may write to (reason above)."
# Detect which merge strategy the target repo actually allows (#7754) --
# previously every call site below hardcoded "squash", which fails outright
# ("Squash merges are not allowed on this repository") on any repo that has
# squash-merge disabled. Read once per invocation; fails open to "squash"
# (this script's pre-#7754 behavior) on any probe failure.
REPO_MERGE_METHOD="$(forge_detect_merge_method "$REPO_NWO" "$GH" 2>/dev/null || echo squash)"

# Parse arguments
PR_NUMBER=""; CLEANUP_WORKTREE=true
# CLEANUP_PRIMARY_CHECKOUT (#5015): gates the automatic primary-checkout
# branch cleanup performed by `merge-pr post-merge-cleanup`. Defaults on
# (mirrors CLEANUP_WORKTREE's default); --no-cleanup-primary opts out.
CLEANUP_PRIMARY_CHECKOUT=true; DRY_RUN=false; WORKTREE_PATH_OVERRIDE=""; REMOVE_IGNORED=false; ALLOW_STACKED_CHILDREN=false
# ALLOW_UNAPPROVED (#7419): bypasses the loom:pr review-signal guard
# (_check_loom_pr_label below). Off by default — a missing loom:pr label
# hard-blocks the merge unless the operator explicitly opts in here.
# ALLOW_RED_TREE (#10026): bypasses _check_tree_checks. ALLOW_RED_REQUIRED (#10688): contexts
# _check_required_checks may merge over red. ALLOW_MISSING_REQUIRED (#17273): contexts
# _check_required_checks may merge over missing/pending (never red). MERGE_METHOD_REQUESTED (#8845): explicit
# --merge-method override, resolved against REPO_MERGE_METHOD once parsing is done.
# ALLOW_STALE_CHECKS (#16144): --release-hold only; skips its stale-check guard.
RELEASE_HOLD=false; ALLOW_STALE_CHECKS=false; ALLOW_UNAPPROVED=false; ALLOW_RED_TREE=false; ALLOW_RED_REQUIRED=(); ALLOW_MISSING_REQUIRED=(); MERGE_METHOD_REQUESTED=""; EXPECTED_HEAD_SHA=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cleanup-worktree|--cleanup-primary) shift ;;  # no-ops, both cleanups are now the default (one arm: #11859 offset)
    --no-cleanup-worktree) CLEANUP_WORKTREE=false; shift ;;
    --expected-head) [[ $# -ge 2 && "$2" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]] || error "--expected-head requires a full lowercase hex commit SHA (40 or 64 chars)"; EXPECTED_HEAD_SHA="$2"; shift 2 ;;
    --no-cleanup-primary) CLEANUP_PRIMARY_CHECKOUT=false; shift ;;
    # The two --worktree-path arms are joined onto one line each.
    --worktree-path) [[ $# -lt 2 ]] && error "--worktree-path requires a value"; WORKTREE_PATH_OVERRIDE="$2"; shift 2 ;;
    --worktree-path=*) WORKTREE_PATH_OVERRIDE="${1#--worktree-path=}"; [[ -z "$WORKTREE_PATH_OVERRIDE" ]] && error "--worktree-path= requires a value"; shift ;;
    --remove-ignored) REMOVE_IGNORED=true; shift ;;
    --dry-run) DRY_RUN=true; shift ;;
    --auto) warning "--auto is a no-op (#12063 slice 2): merge-pr no longer waits for checks"; shift ;;
    --allow-stacked-children) ALLOW_STACKED_CHILDREN=true; shift ;;
    --allow-unapproved) ALLOW_UNAPPROVED=true; shift ;;
    --release-hold) RELEASE_HOLD=true; shift ;;
    --allow-stale-checks) ALLOW_STALE_CHECKS=true; shift ;;
    --allow-red-tree) ALLOW_RED_TREE=true; shift ;;
    --allow-red-required) [[ $# -lt 2 || -z "$2" ]] && error "--allow-red-required requires a context name"; ALLOW_RED_REQUIRED+=("$2"); shift 2 ;;
    --allow-missing-required) [[ $# -lt 2 || -z "$2" ]] && error "--allow-missing-required requires a context name"; ALLOW_MISSING_REQUIRED+=("$2"); shift 2 ;;
    # #8845's --merge-method arm; the `*)` positional arm below is flattened
    # onto one line, as --worktree-path is above. Validation here is vocabulary-only (mirrors PR_NUMBER's own
    # ^[0-9]+$ check below); which methods the REPO actually allows is decided
    # in loom-daemon (loom-daemon/src/forge_cmd.rs), not here.
    --merge-method) [[ $# -lt 2 ]] && error "--merge-method requires a value"; case "$2" in squash|merge|rebase) ;; *) error "--merge-method must be one of: squash, merge, rebase (got: $2)" ;; esac; MERGE_METHOD_REQUESTED="$2"; shift 2 ;;
    -*)  error "Unknown option: $1" ;;
    *) if [[ -z "$PR_NUMBER" ]]; then PR_NUMBER="$1"; else error "Unexpected argument: $1"; fi; shift ;;
  esac
done

[[ -z "$PR_NUMBER" ]] && error "Usage: merge-pr.sh <pr-number> [--no-cleanup-worktree] [--no-cleanup-primary] [--worktree-path <dir>] [--remove-ignored] [--dry-run] [--auto] [--allow-stacked-children] [--allow-unapproved] [--allow-red-tree] [--allow-red-required <context>]... [--allow-missing-required <context>]... [--release-hold] [--allow-stale-checks] [--merge-method squash|merge|rebase] [--expected-head <sha>]"
[[ "$PR_NUMBER" =~ ^[0-9]+$ ]] || error "PR number must be numeric: $PR_NUMBER"
# #16144: the stale-check override exists only for --release-hold. On its own it is an error, not a silent no-op: the normal merge flow has no such guard to override (#12063), and a flag accepted-and-ignored would tell an operator a guard ran.
[[ "$ALLOW_STALE_CHECKS" != "true" || "$RELEASE_HOLD" == "true" ]] || error "--allow-stale-checks is valid only together with --release-hold (#16144): the normal merge flow has no stale-check guard to override (#12063). Nothing was done."

# #8845: an explicit --merge-method overrides REPO_MERGE_METHOD's auto-detect
# above, but only after loom-daemon VALIDATES it against the repo's actually
# allowed strategies (loom-daemon/src/forge_cmd.rs, `forge merge-method`) --
# exit 0 = allowed (its stdout is the method, unchanged); exit 1 = requested
# but disallowed, a hard refusal naming the allowed set (never a silent
# fallback to squash, the #8845 bug); any other exit (no daemon, or a Gitea
# decline -- gitea repo-settings probing isn't native yet) degrades to the
# unvalidated request as-is, same as this script's pre-#8845 posture toward
# an unverifiable input, with a warning so the gap is visible rather than silent.
# #8878: the binary probed and invoked is LOOM_DAEMON_BIN when set (as
# every daemon-backed guard here does) -- that override is exactly what
# _mp_daemon_roll_hint tells operators to export when no released daemon carries
# `forge merge-method` yet, so probing PATH's older binary instead threw away the
# validation they had just built and degraded to the unvalidated path anyway.
# The expansion is repeated inline rather than hoisted into a variable on this
# same line: check-daemon-subcommand-versions.sh only registers a binary-holding
# variable from a LINE-LEADING assignment, so a mid-line one would make the
# requires-daemon marker below read as stale (verified -- it fires).
if [[ -n "$MERGE_METHOD_REQUESTED" ]]; then if command -v "${LOOM_DAEMON_BIN:-loom-daemon}" &>/dev/null; then _MPM_RC=0; _MPM_OUT="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge merge-method --repo "$REPO_NWO" --requested "$MERGE_METHOD_REQUESTED" 2>&1)" || _MPM_RC=$?; if [[ $_MPM_RC -eq 0 ]]; then REPO_MERGE_METHOD="$_MPM_OUT"; elif [[ $_MPM_RC -eq 1 ]]; then error "Merge blocked: $_MPM_OUT"; else warning "'${LOOM_DAEMON_BIN:-loom-daemon}' forge merge-method could not validate --merge-method $MERGE_METHOD_REQUESTED (exit $_MPM_RC: $_MPM_OUT); using it unvalidated"; REPO_MERGE_METHOD="$MERGE_METHOD_REQUESTED"; fi; else warning "loom-daemon not found ('${LOOM_DAEMON_BIN:-loom-daemon}'); using --merge-method $MERGE_METHOD_REQUESTED unvalidated"; REPO_MERGE_METHOD="$MERGE_METHOD_REQUESTED"; fi; fi

# Validate --worktree-path early (before any network calls) so bad input
# fails fast. The path must be a real directory and must appear in the
# repository's worktree list. We resolve to an absolute path via cd so
# downstream comparisons against the porcelain output work cleanly.
if [[ -n "$WORKTREE_PATH_OVERRIDE" ]]; then
  if [[ ! -d "$WORKTREE_PATH_OVERRIDE" ]]; then
    error "--worktree-path does not exist or is not a directory: $WORKTREE_PATH_OVERRIDE"
  fi
  _WT_ABS="$(cd "$WORKTREE_PATH_OVERRIDE" 2>/dev/null && pwd -P)" || \
    error "--worktree-path could not be resolved: $WORKTREE_PATH_OVERRIDE"
  # Verify the path is actually a worktree of this repo (#8191 slice):
  # `loom-daemon merge-pr worktree-contains` shares the porcelain parser
  # worktree-primary/worktree-branch-for/worktree-find-by-branch already use
  # (loom-daemon/src/merge_pr/worktrees.rs), which fixed this same family's
  # #3717 space-in-path truncation. Exit 0 = registered, 1 = parsed and NOT
  # registered, anything else = the check did not run at all (missing/older
  # daemon) -- WARN and still merge, but DECLINE the override cleanup and keep
  # the worktree: a guard that did not run must refuse the removal rather than
  # wave it through (the #3710 rule; never lean on `git worktree remove` to
  # refuse an unverified path). Skipped cleanup is always recoverable.
  _WTC_RC=0; git -C "$REPO_ROOT" worktree list --porcelain 2>/dev/null | "${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr worktree-contains --path "$_WT_ABS" 2>/dev/null || _WTC_RC=$?
  if [[ $_WTC_RC -eq 1 ]]; then error "--worktree-path is not a registered worktree of this repository: $WORKTREE_PATH_OVERRIDE (resolved: $_WT_ABS)"; elif [[ $_WTC_RC -ne 0 ]]; then warning "--worktree-path's registered-worktree check (#8191 slice) did not run — 'merge-pr worktree-contains' exited $_WTC_RC (a loom-daemon predating this slice has no such verb). The merge still proceeds, but $_WT_ABS is left untouched and worktree cleanup is skipped: an unverified path is never removed. $(! declare -F _mp_daemon_roll_hint >/dev/null || _mp_daemon_roll_hint merge-pr "$(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" 2>/dev/null || true)")"; elif [[ "$CLEANUP_WORKTREE" == "false" ]]; then warning "--worktree-path was supplied but --no-cleanup-worktree wins; no cleanup will occur"; fi
  if [[ $_WTC_RC -eq 0 ]]; then WORKTREE_PATH_OVERRIDE="$_WT_ABS"; else WORKTREE_PATH_OVERRIDE=""; CLEANUP_WORKTREE=false; fi
  unset _WTC_RC _WT_ABS
fi

# Fetch PR state — UNCACHED (#8550). $GH may be the `gh-cached` wrapper, whose
# short TTL made this read return the PR's PRE-change label set for anything
# started inside the cache window. That is exactly the window an operator hold
# release lands in (remove `loom:operator`, merge immediately), and the #8112
# verdict-contradiction guard below — whose ONLY input is $PR_LABELS derived
# from this fetch — then correctly refused a merge on labels that no longer
# existed. Labels here are verdict-gating/merge-gating data, i.e. the
# deliberately-uncached class in docs/gh-cached.md, the same class the 15+
# `forge_get_pr_nocache` rechecks further down already belong to.
# A failed fetch names its cause -- status, meaning, forge message (#9192).
_PRF_ERR="$(mktemp)"
PR_JSON=$(forge_get_pr_nocache "$REPO_NWO" "$PR_NUMBER" "$GH" 2>"$_PRF_ERR") || error "Could not fetch PR #$PR_NUMBER -- $(forge_fetch_error_cause "$(cat "$_PRF_ERR"; rm -f "$_PRF_ERR")" "$PR_JSON")"; rm -f "$_PRF_ERR"; unset _PRF_ERR

PR_STATE=$(echo "$PR_JSON" | jq -r '.state'); PR_MERGED=$(echo "$PR_JSON" | jq -r '.merged'); PR_BRANCH=$(echo "$PR_JSON" | jq -r '.head.ref')
PR_TITLE=$(echo "$PR_JSON" | jq -r '.title')
# Head SHA (#4100): the safety criterion for local-branch deletion. A local
# branch whose tip equals this SHA carries no commits absent from the merged
# PR, so it is safe to force-delete even though it will never satisfy
# `git branch --merged` after a squash merge.
PR_HEAD_SHA=$(echo "$PR_JSON" | jq -r '.head.sha // empty')
# Labels (#7419): the loom:pr review-signal guard's only input. Both forges'
# forge_get_pr responses already carry a `labels` array in this shape, so no
# extra API call is needed beyond the fetch above.
PR_LABELS=$(echo "$PR_JSON" | jq -r '.labels[]?.name // empty' 2>/dev/null || true)
# #9106: $PR_BRANCH is `.head.ref` — chosen by whoever opened the PR. Everything
# downstream (branch_landed, update-ref refs/loom/parent/<branch>, the local
# `git branch -D`) puts it in a
# git argv, so it is validated ONCE here and the merge is denied outright if it
# is not a safe ref operand. The reason names the offending ref, so the refusal
# is greppable in the run log.
check_branch_name "$PR_BRANCH" "head branch of PR #$PR_NUMBER" || error "Merge blocked: PR #$PR_NUMBER's head branch is not a safe git ref operand (see the check_branch_name refusal above, #9106). Refusing before any git command runs on '$PR_BRANCH'. Rename the branch on the PR and re-run."

# Terminal-state gate: `loom-daemon merge-pr pr-state` (#8191 slice) — merged wins over
# closed. No verdict (missing/older daemon) falls back to the retired PR_MERGED/PR_STATE predicate, like revalidate-head.
case "$("${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr pr-state --state "$PR_STATE" --merged "$PR_MERGED" 2>/dev/null)" in
  "LOOM-PR-STATE MERGED") warning "PR #$PR_NUMBER is already merged"; exit 0 ;;
  "LOOM-PR-STATE CLOSED") error "PR #$PR_NUMBER is closed (not merged)" ;; "LOOM-PR-STATE OPEN") ;;
  *) [[ "$PR_MERGED" != "true" ]] || { warning "PR #$PR_NUMBER is already merged"; exit 0; }; [[ "$PR_STATE" != "closed" ]] || error "PR #$PR_NUMBER is closed (not merged)" ;; esac
# #11859: pin the caller's evaluated head BEFORE any gate below can write (a
# parent-ref pin, a label) on behalf of a tree it never saw.
_check_expected_head "$PR_HEAD_SHA"

# ---------------------------------------------------------------------------
# Pre-merge merge-ordering guard (#3747, stacked-PR v2 item 2; reshaped by
# #7982 into pin-and-warn).
#
# Runs BEFORE both the auto-merge and synchronous-merge paths (that is why it is
# invoked here, above the "Merging PR" line — not next to item 1's POST-merge
# stacked reconcile that the daemon now runs after the merge, #14905).
#
# The decision is `loom-daemon merge-pr stacked-children` (Rust,
# loom-daemon/src/merge_pr/stacked_children.rs — #8191 slice): discover open
# CHILD PRs still targeting this parent branch via a LIVE forge query (never the
# daemon registry), then ESTABLISH the postcondition reconcile-stack.sh needs by
# pinning the parent tip to refs/loom/parent/<branch> rather than merely
# asserting it — GitHub deletes the branch synchronously inside the merge call,
# so item 1's post-merge rebase would otherwise race the repo's own
# delete_branch_on_merge setting and lose. It hard-blocks on exactly one case:
# the tip could not be pinned at all. --allow-stacked-children skips past that
# block; --dry-run reports the would-be outcome and writes no ref.
#
# Replay WARNING and BLOCK records for the operator. Only PIN-WRITTEN permits
# a later re-pin. The daemon discovers children again after merge (#14905).
#
# Exit 1 WITH a BLOCK record refuses; any other non-zero is a guard FAULT and
# warns-and-proceeds. Unlike every gate below this one, that is fail-OPEN, and
# deliberately: this guard protects a best-effort POST-merge cleanup step, not
# the question of whether this tree may merge, so a skip costs one manual
# reconcile against a SHA the warning prints — while failing closed would stop
# every merge on a host whose daemon lags one release, nearly all of which have
# no stacked children at all. It is also safe by construction: the fail-CLOSED
# `verdict-contradiction` gate runs on this same binary further down, so a
# daemon too old for this verb cannot reach the merge anyway. Full argument:
# the module docs on loom-daemon/src/merge_pr/stacked_children.rs.
#
# _mp_daemon_roll_hint is not yet defined this early in the script (it lands
# with the version-floor block below), hence the `declare -F` probe and the
# inline roll command — a best-effort diagnostic must never be able to abort
# the warning it decorates.
_check_no_open_stacked_children() {
  # Only GitHub can have Loom-style stacked children; the parent-branch shape
  # gate is the Rust side's (it returns before any forge call).
  [[ "$FORGE_TYPE" == "github" ]] || return 0
  local out rc=0 level text warn="" blk="" flags=()
  [[ "${DRY_RUN:-false}" != "true" ]] || flags+=(--dry-run)
  [[ "${ALLOW_STACKED_CHILDREN:-false}" != "true" ]] || flags+=(--allow-stacked-children)
  out="$("${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr stacked-children --repo "$REPO_NWO" --repo-root "$REPO_ROOT" --branch "$PR_BRANCH" --head-sha "$PR_HEAD_SHA" --pr "$PR_NUMBER" ${flags[@]+"${flags[@]}"})" || rc=$?
  while IFS=$'\t' read -r level text; do case "$level" in
    PIN-WRITTEN) STACKED_CHILDREN_PIN_WRITTEN=true ;;
    WARNING) warn+="${warn:+$'\n'}$text" ;;
    BLOCK) blk+="${blk:+$'\n'}$text" ;;
  esac; done <<< "$out"
  [[ -z "$warn" ]] || warning "$warn"
  [[ $rc -ne 1 || -z "$blk" ]] || error "$blk"
  [[ $rc -eq 0 ]] || warning "The merge-ordering guard (#3747 item 2) did not run — '${LOOM_DAEMON_BIN:-loom-daemon} merge-pr stacked-children' exited $rc (a loom-daemon predating #8191's slice has no such verb). Proceeding, because this guard establishes a postcondition for the POST-merge stacked reconcile rather than judging this tree: a skip costs at most one manual './.loom/scripts/reconcile-stack.sh <child-pr> $PR_BRANCH' against tip $PR_HEAD_SHA, never a wrong merge. Restore it by rolling this host: ${SCRIPT_DIR:-.loom/scripts}/cli/loom-daemon-update.sh --fetch. $(! declare -F _mp_daemon_roll_hint >/dev/null || _mp_daemon_roll_hint merge-pr "$(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" 2>/dev/null || true)")"
  return 0
}

# Invoke the guard before either merge path attempts the actual merge API call.
# (#8191 orchestrator slice) The invocation itself now hangs on the dispatch
# after `_check_workflow_scope` below: `_run_pre_merge_guards` runs all three
# guards in one process, and this function is the fallback a daemon predating
# `merge-pr pre-merge-guards` takes.
#
# ---------------------------------------------------------------------------
# Pre-merge version policy guard (#7827): feature PRs must not hand-edit a
# version-bearing value — the merge workflow owns bumps (#7743). The guard is
# `loom-daemon merge-pr version-policy` (Rust, loom-daemon/src/merge_pr/
# version_policy.rs — #8191 slice): it runs the canonical
# check-defaults-version-bump.sh --forbid-bump against the merge base, from the
# PR head's copy when the PR's own commits change the version-policy machinery
# (#8284), and classifies pass / skip / block. It prints `WARNING`/`BLOCK<TAB>
# line` records, replayed here through warning/error; exit 1 = confirmed edit.
# Any other exit (a missing or older daemon) is a guard fault, and guard faults
# have always skipped with a warning here, never blocked: CI's
# defaults-version-bump-check job is the policy's primary enforcement (see the
# CLI module docs for why this gate alone does not fail closed).
_check_defaults_version_bump_collision() {
  local out rc=0 level text blk="" dry=(); [[ "${DRY_RUN:-false}" != "true" ]] || dry=(--dry-run)
  out="$("${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr version-policy --repo-root "$REPO_ROOT" --default-branch "${DEFAULT_BRANCH_NAME:-}" --branch "${PR_BRANCH:-}" --head-sha "${PR_HEAD_SHA:-}" --pr "${PR_NUMBER:-}" ${dry[@]+"${dry[@]}"})" || rc=$?
  while IFS=$'\t' read -r level text; do case "$level" in WARNING) warning "$text" ;; BLOCK) blk+="${blk:+$'\n'}$text" ;; esac; done <<< "$out"
  [[ $rc -ne 1 || -z "$blk" ]] || error "$blk"
  [[ $rc -eq 0 ]] || warning "Version policy guard (#7827) did not run — '${LOOM_DAEMON_BIN:-loom-daemon} merge-pr version-policy' exited $rc (a loom-daemon predating #8191's slice has no such verb). Skipping, as for any guard fault: CI's defaults-version-bump-check job still enforces the policy. $(! declare -F _mp_daemon_roll_hint >/dev/null || _mp_daemon_roll_hint merge-pr "$(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" 2>/dev/null || true)")"
  return 0
}

# Invoke this guard too, before either merge path attempts the actual merge
# API call — same reasoning as _check_no_open_stacked_children above.
# (#8191 orchestrator slice) Invoked from the dispatch after
# `_check_workflow_scope`, alongside that one.

# Pre-merge workflow-scope guard (#10539): `loom-daemon merge-pr workflow-scope`.
# Exit 1 = PR touches .github/workflows/ and the token lacks `workflow`; anything else proceeds (fail open, so an older daemon is a skip).
_check_workflow_scope() { local out rc=0; [[ "${FORGE_TYPE:-github}" == "github" ]] || return 0; out="$("${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr workflow-scope --repo "$REPO_NWO" --pr "$PR_NUMBER" 2>/dev/null)" || rc=$?; [[ $rc -eq 1 ]] || return 0; [[ "${DRY_RUN:-false}" != "true" ]] || { warning "[dry-run] Would BLOCK: $out"; return 0; }; error "$out"; }

# ---------------------------------------------------------------------------
# Pre-merge guard sequence (#8191 orchestrator slice;
# loom-daemon/src/merge_pr/pre_merge_guards.rs): the three guards above, in
# this order, in one process — `loom-daemon merge-pr pre-merge-guards`. Their
# order is the sequence in Rust rather than whichever call appeared first in
# this file, and the per-guard `$(...)` captures that bash's `set -e` never
# saw into (#8191 slice 1's review) are gone with them.
#
# Records come back one per line and are replayed through this script's own
# warning(): `WARNING<TAB>text` is one call; `WARNING-LINES<TAB>n` announces
# n verbatim lines that are ONE call, because the merge-ordering guard's
# command block was always printed inside a single color frame. The run ends
# in `LOOM-PRE-MERGE-GUARDS DONE`, or in `LOOM-PRE-MERGE-GUARDS BLOCK` and
# the refusal, which error prints (exit 1). A forge- or checker-controlled
# line can imitate neither: a terminator counts only before any record has
# announced the lines that follow it.
#
# Fallback: a daemon whose `merge-pr --help` does not list the verb, or a run
# that ends without a terminator, takes the three retained functions above in
# the same order. All three are read-only or idempotent (the pin names the
# same SHA), so re-running them settles what an interrupted run left open —
# unlike a merge request, that is safe to repeat. Every guard here already
# failed open on a fault of its own, so the verb raises no version floor.
_run_pre_merge_guards() {
  local bin="${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}" tab=$'\t'
  local base=(merge-pr pre-merge-guards --repo "$REPO_NWO" --pr "$PR_NUMBER" --branch "$PR_BRANCH" --head-sha "$PR_HEAD_SHA" --repo-root "$REPO_ROOT" --default-branch "${DEFAULT_BRANCH_NAME:-}" --forge-type "${FORGE_TYPE:-github}")
  [[ "$DRY_RUN" != "true" ]] || base+=(--dry-run)
  [[ "$ALLOW_STACKED_CHILDREN" != "true" ]] || base+=(--allow-stacked-children)
  local help out="" rc=0 line level text n i entry verdict="" payload="" payload_started=false
  if ! help="$("$bin" merge-pr --help 2>/dev/null)" || ! grep -Eq '^[[:blank:]]+pre-merge-guards([[:blank:]]|$)' <<<"$help"; then
    return 1
  fi
  out="$("$bin" "${base[@]}")" || rc=$?
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ -n "$verdict" ]]; then
      if [[ "$payload_started" == "true" ]]; then payload+=$'\n'"$line"; else payload="$line"; payload_started=true; fi
      continue
    fi
    case "$line" in
      "LOOM-PRE-MERGE-GUARDS DONE") verdict="DONE" ;;
      "LOOM-PRE-MERGE-GUARDS BLOCK") verdict="BLOCK" ;;
      PIN-WRITTEN) STACKED_CHILDREN_PIN_WRITTEN=true ;;
      "WARNING-LINES${tab}"*|"WARNING${tab}"*)
        IFS="$tab" read -r level text <<<"$line"
        if [[ "$level" == "WARNING-LINES" ]]; then
          [[ "$text" =~ ^[0-9]+$ ]] || break
          n="$text"; text=""
          for (( i = 0; i < n; i++ )); do
            IFS= read -r entry || break
            [[ "$i" == 0 ]] || text+=$'\n'
            text+="$entry"
          done
        fi
        warning "$text" ;;
      *) break ;;
    esac
  done <<<"$out"
  case "$rc:$verdict" in
    0:DONE) [[ "$payload_started" == "false" ]] || return 2 ;;
    1:BLOCK) [[ "$payload_started" == "true" ]] || return 2 ;;
    *) return 2 ;;
  esac
  [[ "$verdict" != "BLOCK" ]] || error "$payload"
  return 0
}
# 1 = the daemon predates the verb (the same guards run in shell, as before);
# 2 = it started and gave no result (said out loud, then the same).
_PRE_MERGE_GUARDS_RC=0
_run_pre_merge_guards || _PRE_MERGE_GUARDS_RC=$?
if [[ "$_PRE_MERGE_GUARDS_RC" -ne 0 ]]; then
  [[ "$_PRE_MERGE_GUARDS_RC" -ne 2 ]] || warning "The pre-merge guard sequence (#8191) gave no result — '${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}' merge-pr pre-merge-guards' ended without its LOOM-PRE-MERGE-GUARDS terminator (exit $_PRE_MERGE_GUARDS_RC). Re-running the merge-ordering, version-policy and workflow-scope guards in shell; each is read-only or idempotent, so nothing is done twice."
  _check_no_open_stacked_children
  _check_defaults_version_bump_collision
  _check_workflow_scope
fi
unset _PRE_MERGE_GUARDS_RC

# _trusted_pr_comments <nwo> <pr> -- emit the bodies of `<nwo>`'s PR <pr>`
# comments whose authors Loom trusts as control-signal sources (#9548): a repo
# insider by author_association, one of THIS fleet's Apps, this daemon's own
# identity, or forge.trustedCommenters. The listing is fetched via the REST
# API (which carries user.login + author_association);
# forge_get_pr_comments's bodies-only shape drops authorship -- the exact
# hazard #9548 names -- so every control-phrase reader over PR comments must
# go through here instead (that helper is retired from lib/forge-helpers.sh,
# so no new reader can reach for it). An untrusted or unattributed marker
# counts as ABSENT. Gitea listings carry no author_association and filter to absence
# until a trust mapping exists (said on stderr, never swallowed silently).
# Always exits 0: a filter that cannot run yields nothing, and the CALLER
# decides whether that is fail-open advisory or fail-closed for its signal.
_trusted_pr_comments() {
  local nwo="$1" pr="$2" comments
  if [[ "${FORGE_TYPE:-github}" == "gitea" ]]; then
    echo "trusted-comments: comment authorship cannot be authenticated on Gitea yet (#9548) — comments read as absent" >&2
    return 0
  fi
  comments="$(gh api "repos/$nwo/issues/$pr/comments" --paginate 2>/dev/null || true)"
  [[ -n "$comments" ]] || return 0
  local filtered
  filtered="$(printf '%s\n' "$comments" | "${LOOM_DAEMON_BIN:-loom-daemon}" forge trusted-comments 2>/dev/null)" || {
    echo "trusted-comments: could not authenticate comment authors ('loom-daemon forge trusted-comments' failed); comments read as absent (#9548)" >&2
    return 0
  }
  [[ -n "$filtered" ]] || return 0
  printf '%s\n' "$filtered" | jq -r '.[].body' 2>/dev/null || true
}

# ---------------------------------------------------------------------------
# Pre-merge loom:pr review-signal guard (#7419).
#
# `loom:pr` is the only forge-visible statement that the CURRENT head passed
# Judge review. Champion's auto-merge path (champion-pr-merge.md) already
# refuses to merge without it, but this shared script — driven directly by
# humans and in-session agents, not just Champion — previously merged
# whatever PR it was pointed at regardless of label state. That gap let a
# real incident through: a Doctor rebase cleared `loom:pr` via the staleness
# guard, and a human running this script directly moments later squash-merged
# a head no Judge had reviewed, with zero friction at the one point it was
# cheap (#7419).
#
# Default is a hard block (error, exit 1) — the same shape as
# _check_no_open_stacked_children / _check_defaults_version_bump_collision
# above — printing the CURRENT label set and head SHA so the operator can see
# exactly what they are about to merge. --allow-unapproved bypasses the
# block (operator asserts responsibility, mirroring --allow-stacked-children
# and --worktree-path); the bypass is always recorded as a loud warning
# (mirrors --allow-stacked-children's own override warning) and, on a REAL
# run only (never --dry-run — a preview must have zero forge side effects),
# best-effort recorded as a PR comment audit trail too, mirroring the
# retired _post_premature_close_comment / partial-increment comment pattern already
# used elsewhere in this file. --dry-run reports the would-be block without
# exiting 1 or merging, same dry-run contract as both guards above.
#
# A present `loom:pr` is the overwhelmingly common case and must add zero
# overhead on that path: labels were already extracted from the initial
# $PR_JSON fetch into $PR_LABELS above, so this needs no extra API call to
# pass through.
#
# AC #3: when `loom:pr` IS present, also WARN (never hard-block — presence of
# loom:pr already means Judge approved SOME head, just possibly not the
# current one, which is a softer signal than the missing-label case above) if
# a Champion `<!-- champion:hold-state head=<sha> -->` marker (see
# champion-pr-merge.md's own hold-state tracking) names a SHA that differs
# from the current head. forge_get_pr's response has no `.comments` (unlike
# champion-pr-merge.md's own `gh pr view --json comments,...` fetch), so this
# reads them via _trusted_pr_comments (above), which keeps only
# trusted-authored comments (#9548).
#
# The marker extraction and the staleness comparison are
# `loom-daemon merge-pr hold-state` (Rust, loom-daemon/src/merge_pr/
# hold_state.rs -- #8191 slice). Only the forge READ stays here, so this
# script keeps owning the GitHub/Gitea split _trusted_pr_comments encodes.
# The retired `grep -o '...head=[0-9a-f]*' | tail -1 | sed` pipeline lost this
# warning silently in two ways the port fixes: `[0-9a-f]*` also matched the
# documentation line `head=<sha>` (quoted in champion-pr-merge.md and in this
# file), and `tail -1` then let that empty capture erase a real hold's SHA;
# and a bare substring anywhere -- prose, backticks, an example -- counted as
# recorded state, the hazard Champion's own reader answered with `startswith`
# (#5371). See the module docs for both, and for the fence-stripping
# divergence deliberately NOT taken.
#
# Advisory, so it fails OPEN, unlike every gate around it: a binary that
# cannot run this check has not found a reason to stop the merge, and turning
# "could not warn" into a refusal would make an advisory note more fatal than
# the gates. The fault is still said out loud rather than swallowed.
_check_champion_hold_state_staleness() {
  local comments msg rc=0
  # #9548: the champion:hold-state marker is a control phrase (it records
  # which tree Champion's hold/approval state was recorded against) and counts
  # only from a trusted author. _trusted_pr_comments emits bodies of
  # trusted-authored comments only; an untrusted or unattributed marker counts
  # as ABSENT -- it can neither raise a stale-hold warning nor mask a real
  # one. Gitea listings filter to absence (the helper says so on stderr).
  #
  # Advisory, so it fails OPEN, unchanged from #8191: a filter that cannot run
  # has not found a reason to stop the merge, and turning "could not warn"
  # into a refusal would make an advisory note more fatal than the gates. The
  # fault is still said out loud rather than swallowed.
  comments="$(_trusted_pr_comments "$REPO_NWO" "$PR_NUMBER")"
  [[ -n "$comments" ]] || return 0
  msg="$(printf '%s\n' "$comments" | "${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr hold-state --pr "$PR_NUMBER" --head-sha "$PR_HEAD_SHA" 2>/dev/null)" || rc=$?
  [[ $rc -eq 0 ]] || { warning "The champion:hold-state staleness check (#7419) did not run — '${LOOM_DAEMON_BIN:-loom-daemon} merge-pr hold-state' exited $rc (a loom-daemon predating #8191's slice has no such verb). Advisory only: the merge is NOT blocked by this, but nothing verified that Champion's recorded hold head matches the head being merged. Build or install loom-daemon (cargo build --release -p loom-daemon, or re-run the Loom installer) to restore it."; return 0; }
  [[ "$msg" == "LOOM-HOLD-STATE-CLEAN" || -z "$msg" ]] || warning "$msg"
}

# The decision itself (loom:pr present? overridden? blocked, and the exact
# message) is `loom-daemon merge-pr loom-pr-guard` (Rust,
# loom-daemon/src/merge_pr/loom_pr_guard.rs -- #7419, a slice of #8191). No
# requires-daemon floor of its own: an older binary that does not know this
# verb exits non-zero without the CLEAN sentinel like any other guard fault,
# and the fail-closed branch below refuses the merge exactly as if `loom:pr`
# were genuinely absent with no override -- the safe direction, never a
# silent pass. --allow-unapproved is threaded through as a flag because it
# changes the VERDICT (override vs. block), not just how a verdict is
# displayed -- unlike --dry-run, which stays entirely shell-side, wrapping
# the same "would block" text in a warning instead of an error, same shape as
# every other guard in this file.
_check_loom_pr_label() {
  local msg rc=0 flags=()
  [[ "$ALLOW_UNAPPROVED" == "true" ]] && flags+=(--allow-unapproved)
  msg="$(printf '%s\n' "$PR_LABELS" | "${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr loom-pr-guard --pr "$PR_NUMBER" --head-sha "$PR_HEAD_SHA" ${flags[@]+"${flags[@]}"} 2>/dev/null)" || rc=$?
  if [[ $rc -eq 0 && "$msg" == "LOOM-PR-GUARD-CLEAN" ]]; then
    _check_champion_hold_state_staleness
    return 0
  fi
  if [[ $rc -eq 0 && "$ALLOW_UNAPPROVED" == "true" && "$msg" == "loom:pr guard:"* ]]; then
    warning "$msg"
    # #8896: the audit comment is posted AT MOST ONCE per merge-pr.sh run. On
    # the --auto path this guard runs twice against the same merge — once at
    # queue time, once from _revalidate_merge_guards() after the settle-wait —
    # and an --allow-unapproved run with no loom:pr posted the identical
    # "Merge Proceeded Without loom:pr" comment both times. The warning above
    # is unconditional (it is the log record, and the second evaluation is a
    # real re-check worth logging); only the durable forge comment is deduped.
    # The flag is set only once the comment actually LANDS, so a failed first
    # post still leaves the post-wait re-check free to record the override.
    if [[ "$DRY_RUN" != "true" && "${_LOOM_PR_OVERRIDE_COMMENTED:-false}" != "true" ]]; then
      # The body is `loom-daemon merge-pr loom-pr-override-comment` (Rust,
      # loom-daemon/src/merge_pr/loom_pr_guard.rs, `override_comment` -- #8191
      # slice), byte-frozen from this shell. Same LOOM-MERGE-PR-COMMENT
      # sentinel protocol the retired `_mp_post_partial_comment` used, inlined here rather
      # than reused because this comment posts on $PR_NUMBER itself, not an
      # issue. Fails OPEN with a warning naming the gap: the merge and the
      # override both already happened, so a missing body costs only the note.
      local _lpoc_out _lpoc_rc=0 nl=$'\n'
      _lpoc_out="$(printf '%s\n' "$PR_LABELS" | "${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr loom-pr-override-comment --pr "$PR_NUMBER" --head-sha "$PR_HEAD_SHA" 2>/dev/null)" || _lpoc_rc=$?
      if [[ $_lpoc_rc -eq 0 && "$_lpoc_out" == "LOOM-MERGE-PR-COMMENT$nl"* ]]; then
        if forge_gh_comment_rl_safe "$REPO_NWO" "$PR_NUMBER" "${_lpoc_out#LOOM-MERGE-PR-COMMENT"$nl"}" 2>/dev/null; then _LOOM_PR_OVERRIDE_COMMENTED=true; else warning "Could not post loom:pr override audit comment on PR #$PR_NUMBER (merge proceeds anyway; the warning above is still the log record)"; fi
      else
        warning "The loom:pr override audit comment for PR #$PR_NUMBER (#7419) was NOT posted — 'merge-pr loom-pr-override-comment' exited $_lpoc_rc without the LOOM-MERGE-PR-COMMENT sentinel (a loom-daemon predating #8191's slice has no such verb). Advisory only: the merge and the override both already happened — only this explanatory note is missing, and an empty comment is never posted in its place. $(! declare -F _mp_daemon_roll_hint >/dev/null || _mp_daemon_roll_hint merge-pr "$(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" 2>/dev/null || true)")"
      fi
    fi
    return 0
  fi
  [[ $rc -eq 1 && "$msg" == "Merge blocked:"* ]] || msg="Merge blocked: PR #$PR_NUMBER's loom:pr review-signal guard (#7419) could not run — '${LOOM_DAEMON_BIN:-loom-daemon} merge-pr loom-pr-guard' exited $rc without a recognized verdict. A guard that cannot run refuses the merge rather than passing it: a caller cannot tell 'reviewed' from 'never checked', so only a positive signal is accepted. $(_mp_daemon_roll_hint merge-pr "$(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" 2>/dev/null || true)")"
  if [[ "$DRY_RUN" == "true" ]]; then
    warning "[dry-run] Would BLOCK merge of PR #$PR_NUMBER: $msg"
    return 0
  fi
  error "$msg"
}

#
# _mp_daemon_roll_hint <subcommand> [resolved-bin] [verb] -- the concrete,
# host-local remediation for "your loom-daemon is too old for <subcommand>":
# the declared floor, what the resolved binary actually reports, the
# artifact-first roll command for THIS host, and the two fallbacks when no
# artifact carries the floor yet. [verb] is the sub-subcommand that actually
# failed: when it has a `daemon-verb-hint:` above, the message names
# '<subcommand> <verb>' and that verb's own version; otherwise the family
# floor.
#
# Both reads carry `|| true` deliberately. merge-pr.sh runs under `set -euo
# pipefail`, and a bare `x="$(cmd)"` assignment adopts cmd's status — so an
# unreadable ${BASH_SOURCE[0]} or a `--version` that exits non-zero would abort
# THIS function partway, and the caller (an `error "… $(…)"` argument) would
# print a refusal with the remediation silently truncated off the end. A
# best-effort diagnostic must never be able to degrade the message it is
# decorating. (The `if` over a `[[ … ]] && { … }` is for the same reason stated
# defensively; bash exempts AND-lists from `set -e`, so that one is style.)
_mp_daemon_roll_hint() { local sub="${1:-}" bin="${2:-}" verb="${3:-}" min="" have=""; [[ -z "$verb" ]] || min="$(sed -n "/^# daemon-verb-hint: ${sub} ${verb} >= /{s|^# daemon-verb-hint: ${sub} ${verb} >= \\([0-9][0-9.]*\\).*|\\1|p;q;}" "${BASH_SOURCE[0]}" 2>/dev/null || true)"; if [[ -n "$min" ]]; then sub="$sub $verb"; else min="$(sed -n "/^# requires-daemon: ${sub} >= /{s|^# requires-daemon: ${sub} >= \\([0-9][0-9.]*\\).*|\\1|p;q;}" "${BASH_SOURCE[0]}" 2>/dev/null || true)"; fi; if [[ -n "$bin" && -x "$bin" ]]; then have="$("$bin" --version 2>/dev/null || true)"; have="${have%%$'\n'*}"; fi; local hv iv; hv="$(sed -n 's/^[^0-9]*\([0-9][0-9]*\.[0-9][0-9.]*\).*/\1/p;q' <<<"$have" 2>/dev/null || true)"; iv="$(jq -r '.loom_version // empty' "${REPO_ROOT:-.}/.loom/install-metadata.json" 2>/dev/null || true)"; if [[ -n "$hv" && -n "$iv" && "$hv" != "$iv" && "$(printf '%s\n%s\n' "$hv" "$iv" | sort -V | tail -n 1)" == "$hv" ]]; then printf "REMEDIATION: the resolved loom-daemon (%s) is NEWER than the installed Loom surfaces (%s), so these installed scripts are stale relative to the daemon — a verb they call may have been removed. Rolling or rebuilding loom-daemon will NOT help. Refresh the installed scripts: %s/resync-installed.sh, then re-run this merge." "$hv" "$iv" "${SCRIPT_DIR:-.loom/scripts}"; return 0; fi; printf "REMEDIATION: this script requires loom-daemon >= %s for '%s'%s. Roll THIS host, artifact-first: %s/cli/loom-daemon-update.sh --fetch — it resolves the newest published release >= the installed version, verifies its checksum (and signature when present), provisions it and restarts the daemon under its supervisor; then re-run this merge. If no release artifact carries %s yet (releases are cut at fleet-rollable boundaries, not on every VERSION bump — see .loom/docs/release-cadence.md), either build it yourself — cargo build --release -p loom-daemon — and export LOOM_DAEMON_BIN=<repo>/target/release/loom-daemon, or pin LOOM_DAEMON_BIN to an existing build that already has '%s'. Confirm before re-running: %s --version && %s %s --help" "${min:-<undeclared>}" "$sub" "${have:+ (the resolved binary reports: $have)}" "${SCRIPT_DIR:-.loom/scripts}" "${min:-that version}" "$sub" "${bin:-loom-daemon}" "${bin:-loom-daemon}" "$sub"; }
# Invoke the guard before either merge path attempts the actual merge API
# call — same reasoning as the policy guards above. (#8191 orchestrator
# slice) No longer from HERE: `_run_review_signal_guards` below dispatches
# this guard, `--release-hold` and the contradiction guard in one process,
# in that order, and this function is the fallback a daemon predating that
# verb takes. The first line of this comment is an extraction anchor for
# test-merge-pr-loom-pr-label-guard.sh; keep it.

# #8191: prove the closing-reference analysis can actually RUN, here, while
# `set -e` is live and before anything has been mutated.
#
# _mp_refs()'s own `error` exit cannot do this. Every consumer calls it inside
# `$(...)` inside _check_partial_increment_close_conflict /
# the (now daemon-side) partial-reset, and the guard is invoked as `... ||
# true`. Bash suppresses `set -e` in that context, so the exit only kills the
# subshell: the caller receives an EMPTY string and reads it as "no references
# found" — the reading that closes an unfinished issue or reopens a correctly
# closed one. Review reproduced all five skew shapes reaching the merge that
# way, including the default rollout state (a resynced script against an
# installed binary that predates this subcommand and answers exit 2).
#
# Verifying in isolation, as the original fix did, tested the function and not
# the call shape. This is the call shape.

# ---------------------------------------------------------------------------
# Pre-merge verdict-label contradiction guard (#8112).
#
# A PR can carry BOTH `loom:pr` (approved) and a blocking verdict/hold label
# simultaneously — two concurrent Judge passes reaching different verdicts on
# the same head ~45s apart is a real, observed incident (PR #8076), not a
# hypothetical. `_check_loom_pr_label` above only checks loom:pr's ABSENCE; it
# has no way to see a contradicting label standing beside a PRESENT loom:pr.
#
# Judge/Doctor's Verdict-Time CAS Recheck (judge.md / doctor.md) and
# Champion's Verdict-State Janitor Part 1 (champion-pr-merge.md) already exist
# to prevent and auto-resolve exactly this contradiction — but both live in
# markdown-orchestrated agent steps, not in this script, so a human or agent
# invoking merge-pr.sh directly (the documented, canonical way to merge —
# never `gh pr merge`, see CLAUDE.md) bypasses them entirely. This guard is
# the backstop at the one point every merge path actually funnels through.
#
# Deliberately no bypass flag: --allow-unapproved overrides "nobody reviewed
# this head" (an absence of signal); this guard blocks "a reviewer explicitly
# said no" (a present, contradicting signal). Those are different acts, and
# only the first has a documented override. The fix for a real block here is
# a fresh Judge verdict, not a flag.
#
# ---------------------------------------------------------------------------
# DAEMON VERSION FLOOR (#8285)
# ---------------------------------------------------------------------------
# This script hard-requires two loom-daemon subcommands and fails CLOSED when
# the resolved binary predates either. Failing closed is right — an empty
# answer from the closing-reference analysis is indistinguishable from "no
# closing refs", which would silently close an unfinished issue — but the
# version floor has to be SAYABLE, or the refusal cannot tell an operator what
# to roll to. These two markers are that declaration. They are the single
# source of truth: `_mp_daemon_roll_hint` below reads them back out of
# ${BASH_SOURCE[0]} at refusal time, and
# scripts/check-daemon-subcommand-versions.sh enforces that no NEW daemon
# dependency lands here (or in any other shell script) without one.
#
# On 2026-09-18 a host running 0.19.161 against a `main` that carried 0.19.170+
# stopped every merge outright — `.loom/scripts` is a symlink into
# `defaults/scripts` in the primary checkout, so the floor moved the instant
# `main` was pulled, while the auto-update loop deferred ~4.5h behind the
# build-stampede guard (#8252). The refusal named neither the version nor the
# roll command. That is what these markers and the hint below fix.
#
# requires-daemon: merge-pr >= 0.19.464   the NEWEST fail-closed verb in this family, not the oldest (#8967): partial-conflict (#9246); the other fail-closed verbs are classify-response >= 0.19.456 (#9228), loom-pr-guard >= 0.19.375 (#7419/#8926) and verdict-contradiction >= 0.19.172 (#8112/#8124). #12063 slice 1 LOWERED it from 0.19.763 by deleting ci-result (#10444) and stale-checks (#8248), and slice 2 from 0.19.465 by deleting checks-failure: removing a verb never makes an older binary refuse. One marker covers the whole `merge-pr` family, so it MUST name the highest of them — a host that satisfied an older floor but not the newest fail-closed verb had every merge refused while the hint quoted a floor it already met. Fail-open verbs (required-checks — a binary without it warns and leaves branch protection as the guard (#10688); tree-checks — opt-in, called only when merge.treeChecks is declared, then refusing on an older binary (#10026); hold-state, delete-branch, stacked-children, retarget-children — any non-0 exit keeps the merged parent's remote branch rather than deleting it (#9372), pr-state — no verdict falls back to the retired PR_MERGED/PR_STATE predicate (#8191 slice), merge-exec — an unavailable verb on the read-only capability probe falls back to the retired shell merge loop during rollout (#8191 orchestrator slice), review-signal-guards — the capability probe again: a daemon lacking the verb, or a run that ends without its terminator, runs the same three retained functions, each through its own verb and its own floor, so the verb raises none (#8191 orchestrator slice), version-policy, post-merge-bookkeeping (the attended no-daemon one-shot, #15714: a binary without the verb changes no issue and warns), partial-reset, partial-comment, loom-pr-override-comment, closed-building, issue-close-gate, dirty-guard, worktree-preserve, worktree-contains, cleanup-paths — partial-comment and loom-pr-override-comment each render a POST-merge audit comment and skip the note rather than posting an empty one; the last four decline only the post-merge worktree removal, never the merge; worktree-preserve preserves the worktree when the verb is missing, worktree-contains declines --worktree-path's override cleanup and keeps that path when it is missing, and cleanup-paths leaves the cleanup targets unnamed so nothing is removed; post-merge-cleanup (#8191 orchestrator slice 1) folds all of those into one in-process verb and fails the same way: a binary lacking it, or exiting without its DONE terminator, removes no worktree and deletes no local branch and warns, because the merge itself already succeeded) deliberately do NOT raise it; the fail-direction table in tests/test-merge-pr-daemon-version-floor.sh enforces both halves.
# requires-daemon: merge-pr-refs >= 0.19.170   closing-reference analysis (#8191, landed in #8199)
# requires-daemon: forge optional   --merge-method validation (#8845); command -v probes first, and any non-0/1 exit (older daemon lacking the subcommand, or a Gitea decline) falls back to the unvalidated request with a warning
# The `merge-pr >=` floor above covers the whole subcommand group, including
# #8191's post-merge porcelain lookups (`merge-pr worktree-primary` /
# `worktree-branch-for` / `worktree-find-by-branch`, see _mp_worktree, plus the
# --worktree-path parse-time `worktree-contains` check and the `remove-gate`
# primary/sentinel guard, which fails CLOSED to a refused removal), and it is
# deliberately NOT raised to their landing version. Raising it refuses the MERGE
# on every host one release behind — the 2026-09-18 incident above — whereas a
# daemon missing only those leaf verbs declines post-merge CLEANUP: the two
# branch lookups degrade to "delete nothing" and the #3710 primary-worktree guard
# refuses the removal rather than force-removing on no evidence. Skipped cleanup
# is recoverable (`loom-clean`, the daemon's reaper, `worktree.sh remove`);
# removing the primary checkout is not. Leaving the floor where it is also keeps
# _mp_daemon_roll_hint's `${sub} >= ` lookup resolving to the merge-gate version,
# which is the one a refused MERGE should name.
# requires-daemon: notify-cleared-blockers optional   #9102 — the post-merge close-triggered loom:blocked re-check; a daemon lacking the verb exits non-zero, `_notify_cleared_blockers` prints one warning and the merge proceeds. A delayed notice, never a failed merge: the next sweep's `check-stale-blocked` pre-wave pass reports the same stale block.
#
# Per-verb landing versions for FAIL-OPEN verbs (#9377, via #11167). MESSAGE
# TEXT ONLY, never gating: check-daemon-subcommand-versions.sh does not read
# this prefix, and nothing refuses on it. A fail-open verb deliberately does not
# raise the family `requires-daemon:` floor above, so without these the hint
# for its failure quoted that (unrelated, fail-closed) floor — which a host can
# already exceed while still lacking the verb (rjwalters/repo#494: told to roll
# to 0.19.172 while running 0.19.461, which predated a fail-open verb). Each
# version is `git show <landing commit>:VERSION` + 1. An unannotated verb falls
# back to the family floor, which is exactly the pre-#9377 message.
# daemon-verb-hint: merge-pr-refs loom-issue-trailer-warnings >= 0.19.512   d8fafb19a (merge of #9501, #9465), first released in v0.19.512
_check_verdict_label_contradiction() { local msg rc=0; msg="$(printf '%s\n' "$PR_LABELS" | LOOM_SEQUENCED_HOLD_REPO="${REPO_NWO:-}" "${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr verdict-contradiction --pr "$PR_NUMBER" --head-sha "$PR_HEAD_SHA" 2>/dev/null)" || rc=$?; [[ $rc -eq 0 && "$msg" == "LOOM-VERDICT-CLEAN" ]] && return 0; if [[ $rc -eq 7 && "$msg" == "LOOM-SEQUENCED-HOLD "* ]]; then [[ "$DRY_RUN" != "true" ]] || { warning "[dry-run] Would HOLD merge of PR #$PR_NUMBER (exit 7): $msg"; return 0; }; echo "${msg%%$'\n'*}"; warning "${msg#*$'\n'}" >&2; warning "Exiting 7: held by a sequencing order (#11330); nothing was written. Re-queue — never a failure comment." >&2; exit 7; fi; [[ $rc -eq 1 && "$msg" == "Merge blocked:"* ]] || msg="Merge blocked: PR #$PR_NUMBER's verdict-label contradiction guard (#8112) could not run — '${LOOM_DAEMON_BIN:-loom-daemon} merge-pr verdict-contradiction' exited $rc without the LOOM-VERDICT-CLEAN signal. A guard that cannot run refuses the merge rather than passing it: a caller cannot tell 'found nothing' from 'never ran', so only a positive clean signal is accepted. $(_mp_daemon_roll_hint merge-pr "$(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" 2>/dev/null || true)")"; if [[ "$DRY_RUN" == "true" ]]; then warning "[dry-run] Would BLOCK merge of PR #$PR_NUMBER: $msg"; return 0; fi; error "$msg"; }
# #13517: --release-hold. `loom-daemon merge-pr release-hold` decides (labels, trusted hold-state + verdict markers, head); this only does the forge IO. Fails closed: any non-OK answer refuses and writes nothing.
# #16907: a head that differs from a marker's is not refused outright. The verb proves, from the git objects in the clone it runs in (this script's cwd) and from the forge, that only the base branch was merged in between — the shape `gh pr update-branch` leaves — and carries the record across. Anything else, or an ancestry it cannot read, refuses as before.
# #14101: the forge WRITES (audit comment, loom:blocked removal) are deferred to _apply_champion_hold_release, called right after _check_required_checks passes: that gate can exit 5 (required context not yet reported, e.g. loom/merge-authorization in a merge-queue repo), and a hold stripped before it leaves the PR half-done (hold gone, nothing merged). The in-memory $PR_LABELS strip stays here so the guards in between see the released shape.
_HOLD_RELEASE_PENDING=false; _HOLD_RELEASE_OP=""; _HOLD_RELEASE_COMMENT=""
# #16144: the verb also runs the stale-check guard over --repo/--base-ref (its own forge reads); --allow-stale-checks is passed through and the verb records the override in the audit body. Read ${ALLOW_STALE_CHECKS:-false}: a harness that sources this function alone (test-merge-pr-required-checks.sh) never sources the init line.
_release_champion_hold() { [[ "$RELEASE_HOLD" == "true" ]] || return 0; local op out rc=0 cm base_ref sg=(); op="$(gh api user --jq '.login // empty' 2>/dev/null)" || op=""; cm="$(_trusted_pr_comments "$REPO_NWO" "$PR_NUMBER")"; base_ref="$(echo "$PR_JSON" | jq -r '.base.ref // empty')"; [[ "${ALLOW_STALE_CHECKS:-false}" != "true" ]] || sg=(--allow-stale-checks); out="$(printf '%s\n' "$cm" | "${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr release-hold --pr "$PR_NUMBER" --head-sha "$PR_HEAD_SHA" --operator "$op" --labels "$PR_LABELS" --repo "$REPO_NWO" --base-ref "${base_ref:-${DEFAULT_BRANCH_NAME:-main}}" ${sg[@]+"${sg[@]}"} 2>/dev/null)" || rc=$?; if [[ $rc -ne 0 || "${out%%$'\n'*}" != "LOOM-HOLD-RELEASE-OK" ]]; then [[ $rc -eq 1 && "$out" == "Merge blocked:"* ]] || out="Merge blocked: --release-hold refused for PR #$PR_NUMBER: '${LOOM_DAEMON_BIN:-loom-daemon} merge-pr release-hold' exited $rc without the LOOM-HOLD-RELEASE-OK signal (a loom-daemon predating #13517 has no such verb, or predating #16144 its --repo/--base-ref). Nothing was written. $(_mp_daemon_roll_hint merge-pr "$(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" 2>/dev/null || true)" release-hold)"; if [[ "$DRY_RUN" == "true" ]]; then warning "[dry-run] Would BLOCK merge of PR #$PR_NUMBER: $out"; return 0; fi; error "$out"; fi; [[ "${ALLOW_STALE_CHECKS:-false}" != "true" ]] || warning "--allow-stale-checks: PR #$PR_NUMBER is being released WITHOUT the stale-check guard (#16144); the audit comment records the override."; if [[ "$DRY_RUN" == "true" ]]; then warning "[dry-run] Would release the Champion hold on PR #$PR_NUMBER as @$op (comment + remove loom:blocked), then merge"; else _HOLD_RELEASE_PENDING=true; _HOLD_RELEASE_OP="$op"; _HOLD_RELEASE_COMMENT="${out#*$'\n'}"; fi; PR_LABELS="$(printf '%s\n' "$PR_LABELS" | grep -vx 'loom:blocked' || true)"; }
# ---------------------------------------------------------------------------
# Review-signal guard sequence (#8191 orchestrator slice;
# loom-daemon/src/merge_pr/review_signal_guards.rs): _check_loom_pr_label
# (with its hold-state warning and override comment), _release_champion_hold
# and _check_verdict_label_contradiction, in this order, in one process —
# `loom-daemon merge-pr review-signal-guards`. --release-hold strips
# loom:blocked from the label set the contradiction guard reads, so its
# decision, that strip and the contradiction read move together. The three
# functions above are unchanged and are the fallback.
#
# Records come back one per line. `WARNING<TAB>text` is one warning() call;
# `WARNING-LINES<TAB>n` announces n verbatim lines that are ONE call;
# `STDERR-WARNING-LINES<TAB>n` is the same, redirected to stderr (the exit-7
# path printed there); `PLAIN<TAB>text` is a bare echo (the
# LOOM-SEQUENCED-HOLD line); `OVERRIDE-COMMENT` means the daemon took this
# run's --allow-unapproved audit comment, so the shell must not post another
# (#8896: at most once per run, from either side); `HOLD-RELEASE-LINES<TAB>n
# <TAB>operator` and `LABELS-LINES<TAB>n` announce the deferred release's
# operator and audit body (#14101: _apply_champion_hold_release still writes
# them, after the required-context gate) and the label set after the strip.
# A count, not a delimiter: a line a count covers is never parsed, so no
# forge-controlled label or comment can spell a record or a terminator. The
# run ends in `LOOM-REVIEW-SIGNAL-GUARDS DONE` (exit 0), `... BLOCK` and the
# refusal, which error prints (exit 1), or `... SEQUENCED-HOLD` (exit 7).
#
# Fallback: a daemon whose `merge-pr --help` does not list the verb takes the
# three retained functions, silently. A run that ends without a terminator is
# said out loud and takes them too: every read is repeatable, the strip is
# recomputed from the label set as first read, and the one write — the
# override comment — was claimed by its record before it was sent, so a
# re-run cannot post a second. A crash between that claim and the post can
# lose the note, never duplicate it; the warning above it is still the log
# record, which is the fail-open direction that comment always had.
_run_review_signal_guards() {
  local bin="${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}" tab=$'\t'
  local base_ref; base_ref="$(echo "$PR_JSON" | jq -r '.base.ref // empty')"
  local base=(merge-pr review-signal-guards --repo "$REPO_NWO" --pr "$PR_NUMBER" --head-sha "$PR_HEAD_SHA" --base-ref "${base_ref:-${DEFAULT_BRANCH_NAME:-main}}" --forge-type "${FORGE_TYPE:-github}" --forge-helpers "$_LOOM_FORGE_HELPERS_LIB_DIR/forge-helpers.sh")
  [[ "${DRY_RUN:-false}" != "true" ]] || base+=(--dry-run)
  [[ "${ALLOW_UNAPPROVED:-false}" != "true" ]] || base+=(--allow-unapproved)
  [[ "${RELEASE_HOLD:-false}" != "true" ]] || base+=(--release-hold)
  [[ "${ALLOW_STALE_CHECKS:-false}" != "true" ]] || base+=(--allow-stale-checks)
  [[ "${_LOOM_PR_OVERRIDE_COMMENTED:-false}" != "true" ]] || base+=(--override-commented)
  local help out="" rc=0 line level text op entry n i verdict="" payload="" payload_started=false
  if ! help="$("$bin" merge-pr --help 2>/dev/null)" || ! grep -Eq '^[[:blank:]]+review-signal-guards([[:blank:]]|$)' <<<"$help"; then
    return 1
  fi
  out="$(printf '%s\n' "$PR_LABELS" | "$bin" "${base[@]}")" || rc=$?
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ -n "$verdict" ]]; then
      if [[ "$payload_started" == "true" ]]; then payload+=$'\n'"$line"; else payload="$line"; payload_started=true; fi
      continue
    fi
    case "$line" in
      "LOOM-REVIEW-SIGNAL-GUARDS DONE") verdict="DONE" ;;
      "LOOM-REVIEW-SIGNAL-GUARDS BLOCK") verdict="BLOCK" ;;
      "LOOM-REVIEW-SIGNAL-GUARDS SEQUENCED-HOLD") verdict="HOLD" ;;
      "OVERRIDE-COMMENT") _LOOM_PR_OVERRIDE_COMMENTED=true ;;
      "PLAIN${tab}"*) echo "${line#*${tab}}" ;;
      "WARNING-LINES${tab}"*|"STDERR-WARNING-LINES${tab}"*|"LABELS-LINES${tab}"*|"HOLD-RELEASE-LINES${tab}"*)
        IFS="$tab" read -r level text op <<<"$line"
        [[ "$text" =~ ^[0-9]+$ ]] || break
        n="$text"; text=""
        for (( i = 0; i < n; i++ )); do
          IFS= read -r entry || break
          [[ "$i" == 0 ]] || text+=$'\n'
          text+="$entry"
        done
        case "$level" in
          WARNING-LINES) warning "$text" ;;
          STDERR-WARNING-LINES) warning "$text" >&2 ;;
          LABELS-LINES) PR_LABELS="$text" ;;
          HOLD-RELEASE-LINES) _HOLD_RELEASE_PENDING=true; _HOLD_RELEASE_OP="$op"; _HOLD_RELEASE_COMMENT="$text" ;;
        esac ;;
      "WARNING${tab}"*) warning "${line#*${tab}}" ;;
      *) break ;;
    esac
  done <<<"$out"
  case "$rc:$verdict" in
    0:DONE|7:HOLD) [[ "$payload_started" == "false" ]] || return 2 ;;
    1:BLOCK) [[ "$payload_started" == "true" ]] || return 2 ;;
    *) return 2 ;;
  esac
  [[ "$verdict" != "BLOCK" ]] || error "$payload"
  [[ "$verdict" != "HOLD" ]] || exit 7
  return 0
}
# 1 = the daemon predates the verb (the same guards run in shell, as before);
# 2 = it started and gave no result (said out loud, then the same).
_RSG_LABELS_BEFORE="$PR_LABELS"; _REVIEW_SIGNAL_GUARDS_RC=0
_run_review_signal_guards || _REVIEW_SIGNAL_GUARDS_RC=$?
if [[ "$_REVIEW_SIGNAL_GUARDS_RC" -ne 0 ]]; then
  [[ "$_REVIEW_SIGNAL_GUARDS_RC" -ne 2 ]] || warning "The review-signal guard sequence (#8191) gave no result — '${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}' merge-pr review-signal-guards' ended without its LOOM-REVIEW-SIGNAL-GUARDS terminator (exit $_REVIEW_SIGNAL_GUARDS_RC). Re-running the loom:pr, release-hold and verdict-contradiction guards in shell: every read is repeatable and the label strip is recomputed, and an --allow-unapproved audit comment the daemon already took is not posted twice."
  PR_LABELS="$_RSG_LABELS_BEFORE"; _HOLD_RELEASE_PENDING=false; _HOLD_RELEASE_OP=""; _HOLD_RELEASE_COMMENT=""
  _check_loom_pr_label
  _release_champion_hold
  _check_verdict_label_contradiction
fi
unset _REVIEW_SIGNAL_GUARDS_RC _RSG_LABELS_BEFORE
# #14101: the deferred forge writes of _release_champion_hold; a no-op unless it decided to release (never in --dry-run).
_apply_champion_hold_release() { [[ "$_HOLD_RELEASE_PENDING" == "true" ]] || return 0; forge_gh_comment_rl_safe "$REPO_NWO" "$PR_NUMBER" "$_HOLD_RELEASE_COMMENT" 1 || error "--release-hold: could not post the audit comment on PR #$PR_NUMBER; loom:blocked was NOT removed."; forge_gh_remove_label_rl_safe "$REPO_NWO" "$PR_NUMBER" "loom:blocked" || error "--release-hold: audit comment posted but could not remove loom:blocked from PR #$PR_NUMBER; remove it and re-run."; success "Released Champion hold on PR #$PR_NUMBER as @$_HOLD_RELEASE_OP"; _HOLD_RELEASE_PENDING=false; }

# The #8248 required-check freshness guard, its #8508 re-date remedy (exit 4),
# the #10388 merge-tree re-verification and the #10444/#10567 CI-run
# conclusion gate were deleted by #12063 slice 1: required checks at the head
# are GitHub's to enforce (the ruleset's required contexts, strict=false), and
# a semantic conflict that lands is main CI's to catch and revert.
# #10026: repo-declared merge.treeChecks run on the merge tree (base + PR head) by `loom-daemon merge-pr tree-checks`. Strict no-op (no daemon call) unless .loom/config.json declares checks; once declared it fails CLOSED, so a missing/older daemon refuses (deliberately no requires-daemon floor: repos that do not opt in are unaffected). --allow-red-tree warns; the daemon records the audit comment. See defaults/docs/merge-tree-checks.md.
_check_tree_checks() {
  local config="${REPO_ROOT:-.}/.loom/config.json" snapshot msg rc=0 base_ref flags=()
  TREE_CHECKS_DECLARED=false; unset LOOM_MERGE_RETRY_GUARD
  [[ -f "$config" ]] || return 0
  if ! snapshot="$(_forge_tree_checks_config "$config" 2>/dev/null)"; then
    msg="could not read merge.treeChecks from $config"
    rc=2
  else
    [[ -n "$snapshot" ]] || return 0
    TREE_CHECKS_DECLARED=true
    base_ref="$(echo "$PR_JSON" | jq -r '.base.ref // empty')"
    base_ref="${base_ref:-${DEFAULT_BRANCH_NAME:-main}}"
    [[ "$DRY_RUN" != "true" ]] || flags+=(--dry-run)
    [[ "$ALLOW_RED_TREE" != "true" ]] || flags+=(--allow-red-tree)
    local cmd=("${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr tree-checks --pr "$PR_NUMBER" --repo "$REPO_NWO" --base-ref "$base_ref" --config /dev/stdin ${flags[@]+"${flags[@]}"})
    # The initial check and any credential retry run from the same config snapshot.
    LOOM_MERGE_RETRY_GUARD="$(printf '%q ' _forge_tree_checks_retry_guard "$config" "$snapshot" "$REPO_NWO" "$PR_NUMBER" "$base_ref" "${cmd[@]}")"
    export LOOM_MERGE_RETRY_GUARD
    exec 9>&2 # the retry guard reports here; merge-exec's own stderr is discarded
    msg="$("${cmd[@]}" --head-sha "$PR_HEAD_SHA" <<<"$snapshot")" || rc=$?
  fi
  [[ $rc -eq 0 && "$msg" == "LOOM-TREE-CHECKS-CLEAN" ]] && return 0
  [[ $rc -eq 0 && "$msg" == "LOOM-TREE-CHECKS-BYPASSED"* ]] && { warning "$msg"; return 0; }
  [[ $rc -eq 1 ]] || msg="Merge blocked: PR #$PR_NUMBER's merge.treeChecks gate (#10026) could not run (exit $rc): $msg. A gate that cannot run refuses the merge; fix the cause (build/roll loom-daemon, config, fetch); --allow-red-tree overrides only a failing check, not a gate that cannot run."
  [[ "$DRY_RUN" != "true" ]] || { warning "[dry-run] Would BLOCK merge of PR #$PR_NUMBER: $msg"; return 0; }
  error "$msg"
}
_check_tree_checks
# #10688: no required context may be red, missing or pending on the PLAIN path (called below, after the
# merge-precondition read; --auto's wait loop already refuses red required checks via checks-failure),
# where branch protection is the only other guard and a bypass-capable (admin) token walks through it.
# Logic: `loom-daemon merge-pr required-checks` (merge_pr/checks_failure/required.rs); GitHub-only like
# the forge read. Red -> exit 1 unless every red context is named by --allow-red-required (the daemon
# posts the audit comment); missing/pending -> HOLD exit 5 unless every missing/pending context is named
# by --allow-missing-required (#17273, also audited, never overrides red); unreadable forge -> exit 1.
# FAIL-OPEN on a daemon predating the verb when --allow-missing-required is unused (warns; branch
# protection stays the guard, no requires-daemon floor raise), and FAIL-CLOSED when --allow-missing-required
# IS passed to an older daemon that rejects the flag (never skip the gate + audit comment).
_check_required_checks() { [[ "$FORGE_TYPE" == "github" ]] || return 0; local msg rc=0 a f=() has_am=0 base_ref; base_ref="$(echo "$PR_JSON" | jq -r '.base.ref // empty')"; for a in ${ALLOW_RED_REQUIRED[@]+"${ALLOW_RED_REQUIRED[@]}"}; do f+=(--allow-red-required "$a"); done; for a in ${ALLOW_MISSING_REQUIRED[@]+"${ALLOW_MISSING_REQUIRED[@]}"}; do f+=(--allow-missing-required "$a"); has_am=1; done; [[ "$DRY_RUN" != "true" ]] || f+=(--dry-run); msg="$("${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr required-checks --pr "$PR_NUMBER" --repo "$REPO_NWO" --head-sha "${MERGE_PRECONDITION_SHA:-$PR_HEAD_SHA}" --base-ref "${base_ref:-${DEFAULT_BRANCH_NAME:-main}}" ${f[@]+"${f[@]}"})" || rc=$?; case "$rc:$msg" in "0:LOOM-REQUIRED-CHECKS-CLEAN") return 0 ;; "0:LOOM-REQUIRED-CHECKS-BYPASSED "*) warning "${msg#LOOM-REQUIRED-CHECKS-BYPASSED }"; return 0 ;; "3:LOOM-REQUIRED-CHECKS-HOLD "*) msg="Merge held: PR #$PR_NUMBER — ${msg#LOOM-REQUIRED-CHECKS-HOLD }"; [[ "$DRY_RUN" != "true" ]] || { warning "[dry-run] Would HOLD merge of PR #$PR_NUMBER (exit 5): $msg"; return 0; }; warning "$msg" >&2; warning "Exiting 5: not merged this pass (#10688). Re-attempt on a later pass." >&2; [[ "${RELEASE_HOLD:-}" != "true" ]] || warning "--release-hold: the Champion hold on PR #$PR_NUMBER was NOT released (loom:blocked left in place, no audit comment). The hold stands, so nothing merges on its own: clear it with a 'clear the hold — <why>' comment or apply loom:auto-merge-ok, then re-run --release-hold once the required context reports." >&2; exit 5 ;; "1:Merge blocked:"*) ;; "2:LOOM-REQUIRED-CHECKS-UNREADABLE "*) msg="Merge blocked: PR #$PR_NUMBER's required-context conclusion gate (#10688) could not read the forge: ${msg#LOOM-REQUIRED-CHECKS-UNREADABLE }. An unreadable gate is not permission to merge; re-run once the forge API is healthy." ;; *) if [[ $has_am -eq 1 ]]; then msg="Merge blocked: PR #$PR_NUMBER passed --allow-missing-required, but '${LOOM_DAEMON_BIN:-loom-daemon} merge-pr required-checks' did not recognize it (exit $rc${msg:+: $msg}). Refusing rather than skipping the gate and audit comment (#17273); roll loom-daemon to a build carrying --allow-missing-required."; else warning "Required-context conclusion gate (#10688) did not run ('merge-pr required-checks' exited $rc${msg:+: $msg}); proceeding with branch protection as the only check. Roll loom-daemon to a build carrying 'merge-pr required-checks' to restore it."; return 0; fi ;; esac; [[ "$DRY_RUN" != "true" ]] || { warning "[dry-run] Would BLOCK merge of PR #$PR_NUMBER: $msg"; return 0; }; error "$msg"; }

# ---------------------------------------------------------------------------
# Partial-increment closing-keyword conflict detection (#4569, extended by
# #4595 to cover commit messages).
#
# ROOT CAUSE (established from the rjwalters/censusapi#5 -> censusapi#2 incident,
# NOT from the branch-name theory the report floated):
#
#   GitHub's closing-reference parser scans the ENTIRE PR body and honors ANY
#   `close|closes|closed|fix|fixes|fixed|resolve|resolves|resolved` that is
#   IMMEDIATELY followed by `#N` — wherever it appears, including buried in
#   prose, inside a list item, or mid-sentence. It is NOT limited to a
#   line-leading trailer.
#
#   censusapi PR #5 ended with the deliberate non-closing trailer
#   `Contributes to #2`, but an earlier "Operator follow-up (after merge)" step
#   read "...then close #2". GitHub honored that `close #2` as a real closing
#   reference and closed issue #2 on squash-merge, silently defeating the #3599
#   partial-increment convention. The evidence:
#     - issue #2's timeline has NO `connected` event, so there was no
#       Development-sidebar / branch-name link -> the `feature/issue-N`
#       branch-name auto-link hypothesis is RULED OUT;
#     - the squash commit message contained only `Contributes to #2` (no closing
#       keyword), so the close did not come from the commit message either;
#     - the `closed` event has `commit_id: null` with the merger as actor at the
#       merge instant — the signature of a PR-body closing-reference close.
#
# SECOND SOURCE (#4595): the same parser also runs over the SQUASH COMMIT
#   MESSAGE. forge_merge_pr() squash-merges with no commit_title/commit_message
#   override, so GitHub composes that message from the PR's own commit messages —
#   a stray `close #N` in any commit message closes #N on merge even when the PR
#   body only ever says `Part of #N`. That close is fully attributable (the
#   `closed` event carries the merge `commit_id`), it is just invisible to both
#   the body regex and `closingIssuesReferences`, so the commit messages are
#   consulted as a third signal below.
#
# Fix shape: DETECT (here, pre-merge, with a loud actionable warning) plus
# SELF-HEAL (post-merge reopen in `merge-pr post-merge-bookkeeping`). Prevention by
# rewriting the PR body at merge time was rejected — mutating a body the Judge
# already reviewed is a worse failure mode than a seconds-long close/reopen.
#
# Two globals are published by the guard below. The daemon's post-merge pass
# cannot read script globals and re-derives both facts from the issue's close
# events plus the PR's closing references (#14905: merge_observation.rs,
# `closed_by_merge`); on a host with no live daemon the inline one-shot
# (`_post_merge_follow_up`, #15714) consumes them from here, as the shell
# always did. The guard itself still BLOCKS/warns pre-merge. Their meaning:
#   PARTIAL_OPEN_BEFORE_MERGE - partial-increment refs that were OPEN right
#       before the merge (so "closed afterwards" is attributable to this merge).
#   PARTIAL_CONFLICT_ISSUES   - the subset that ALSO carries a closing reference
#       from this PR, i.e. the ones GitHub is about to close against the
#       declared intent. Only these are auto-reopened; that keeps a deliberate
#       human close inside the merge window (which carries no closing reference)
#       from being reverted.
# Kept deliberately (#14905): this is the pre-merge evidence the guard's own
# suite asserts through.
PARTIAL_OPEN_BEFORE_MERGE=""; PARTIAL_CONFLICT_ISSUES=""

# Closing-reference / partial-increment analysis, ported to Rust (#8191).
#
# These predicates decide whether merging would close an issue this PR
# only declared itself a PART OF. Their whole bug history is about what a
# stacked grep/sed/awk pipeline accidentally matched -- #5234 (a backticked
# hypothetical mention read as a declaration, reopening a correctly closed
# issue) and the numbered-list ordinal trap (`3. Part of #789` read as
# referencing both 3 and 789). Both are ordering bugs inside a pipeline.
#
# The body goes over STDIN, never argv: it is untrusted external content and
# routinely tens of kilobytes.
#
# A missing binary is FATAL here rather than degrading. Every one of these
# feeds a merge-or-refuse decision, and an empty answer is not "no references
# found" -- it is "no answer", which would silently close an unfinished issue
# or reopen a correctly closed one. Failing loudly is the safe direction.
_mp_refs() {
  # Resolved inline, not via lib/locate-daemon-bin.sh: the retained suites
  # extract these functions and source them alone, with no libs present.
  # LOOM_DAEMON_SELF_BIN first, per #8134 — it means "the binary that
  # IMPLEMENTS this entry point", which is exactly what this is.
  local bin out rc=0
  bin="${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-}}"
  if [[ -n "$bin" ]]; then
    # A PINNED path that is unusable must refuse, not quietly resolve a
    # different binary off PATH — that substitutes an unknown version for the
    # one an operator deliberately selected.
    [[ -x "$bin" ]] || error "merge-pr.sh: LOOM_DAEMON_SELF_BIN/LOOM_DAEMON_BIN is set to '$bin', which is not executable. Refusing rather than silently falling back to a different loom-daemon."
  else
    bin="$(command -v loom-daemon 2>/dev/null || printf '%s' "$HOME/.local/bin/loom-daemon")"
    [[ -x "$bin" ]] || error "merge-pr.sh needs loom-daemon for its closing-reference analysis (#8191) and could not resolve one. Refusing rather than proceeding with no answer: an empty result is indistinguishable from 'no references', which would close an unfinished issue or reopen a correctly closed one. $(_mp_daemon_roll_hint merge-pr-refs)"
  fi
  # `|| rc=$?`, not `; rc=$?`: under `set -e` a failing command substitution in
  # a bare assignment aborts the script AT THAT LINE, so the check below never
  # ran and the refusal was silent — fail-closed, but with nothing said.
  out="$("$bin" merge-pr-refs "$@" 2>/dev/null)" || rc=$?
  [[ "$rc" -eq 0 ]] || error "merge-pr.sh's closing-reference analysis failed: '$bin merge-pr-refs $*' exited $rc. A loom-daemon predating #8191 has no such subcommand. Refusing rather than treating an empty result as 'no references'. $(_mp_daemon_roll_hint merge-pr-refs "$bin")"
  printf '%s' "$out"
}

# Issue numbers referenced with a NON-closing partial-increment keyword
# (`Part of #N` / `Contributes to #N`, case-insensitive) as a DECLARATION, one
# per line, deduped.
#
# "Declaration" is deliberately narrower than "appears anywhere in the body"
# (#5234): a bare `grep` over the whole text also matched a mid-sentence,
# backticked, conditional mention like "...say so and I will switch the
# reference to `Part of #4574`" — prose describing a hypothetical, not a
# declared intent — and treated it as authoritative, reopening a correctly
# closed issue. To count as a declaration here the keyword must be
# line-leading, optionally preceded by a list marker (`-`/`*`/`+`/numbered
# `1.`/blockquote `>`) and/or whitespace — matching the actual shape this
# convention produces (a one-line `Part of #123` / `Contributes to #456`
# trailer, per builder-pr.md), not prose that merely references the pattern.
#
# Fenced code blocks are stripped first, then inline code spans (`` `...` ``)
# are blanked so a backticked mention cannot itself satisfy the line-leading
# anchor (the #5234 repro used backticks specifically to mark the reference as
# hypothetical, not live).
#
# The second stage extracts `#N` tokens FIRST and only then strips the `#`.
# Scanning the whole matched span for any digit run would also pick up the
# numbered-list marker's own ordinal (`3. Part of #789` -> `3` and `789`),
# which is exactly the false-positive-reopen class this guard exists to
# prevent: a body carrying both `3. Part of #789` and a genuine `Closes #3`
# would see #3 registered as a declared partial increment AND a closing
# reference, and get reopened right after a correct close.
_partial_increment_refs() {
  printf '%s\n' "$1" | _mp_refs partial-increment-refs
}

# Every commit message of this PR, concatenated (#4595). merge-pr.sh squash-
# merges without overriding the commit message (forge_merge_pr passes no
# commit_title/commit_message), so GitHub composes the squash message from these
# commits — a `close #N` in any of them is a real closing reference that neither
# the PR body regex nor `closingIssuesReferences` reveals.
#
# REST (not GraphQL), so it survives the same quota exhaustion the body regex
# exists for, and `--paginate` so a >30-commit PR is not silently truncated.
# Plain `gh api` (not $GH) for freshness, `--jq` deliberately avoided in favor of
# a jq pipe (jq is already a hard dependency). Best-effort: any failure yields an
# empty string, which degrades to the pre-#4595 behavior (no attribution).
_pr_commit_messages() {
  { gh api "repos/$REPO_NWO/pulls/$PR_NUMBER/commits" --paginate 2>/dev/null \
      | jq -r '.[].commit.message' 2>/dev/null; } || true
}

# Populate the two globals and warn about each detected conflict. Best-effort:
# never fails the merge, and a lookup failure simply yields a smaller set.
_check_partial_increment_close_conflict() {
  [[ "$FORGE_TYPE" == "github" ]] || return 0

  local pr_body
  pr_body="$(echo "$PR_JSON" | jq -r '.body // ""')"
  [[ -n "$pr_body" ]] || return 0

  # bt_warn/bt_rc are declared here, not next to their own assignment below,
  # purely so that assignment can own a line: see the SC2046 note below.
  local partial_refs bt_warn bt_rc=0 lt_warn lt_rc=0
  partial_refs="$(_partial_increment_refs "$pr_body")"

  # Backticked-trailer warning (#5690, ported to Rust #8831 —
  # cli/merge_pr_refs.rs's `backticks-partial-increment-warnings`, which
  # recomputes both declaration sets from $pr_body itself and diffs them, so
  # this call passes nothing but the PR number and dry-run state). Runs BEFORE
  # the early return below because the case it exists for is precisely the one
  # where $partial_refs is EMPTY — a trailer the author backticked, which
  # parses as no declaration at all. Pure text analysis, no forge calls, so
  # the common (non-partial-increment) path still costs zero extra requests.
  # (The statements below share one line deliberately (#8831). The unquoted $(...) is intentional: it
  # expands to a single `--dry-run` token or nothing, never anything word
  # splitting could mis-tokenize — hence the SC2046 disable directly below.
  # That directive covers only the ONE statement that follows it, which is why
  # bt_warn/bt_rc are declared up with `local partial_refs` instead of leading
  # this line: as `local bt_warn bt_rc=0; bt_warn="$(...)"` the disable landed
  # on the declaration and the real finding leaked into CI (#8985). Moving the
  # declaration rather than adding a line keeps the budget at net zero too.)
  #
  # #8897: a BARE assignment (not `local var=$(...)`) with `2>/dev/null` and
  # `|| bt_rc=$?`, mirroring _mp_refs's own `out="$(...)" || rc=$?` pattern
  # above — so a daemon that answers `closing-refs` (checked already) but
  # rejects this newer MODE (unrecognized-subcommand exit) is detected here
  # instead of only printing _mp_refs's hardcoded closing-ref "Refusing..."
  # wording to the terminal (wrong mode, wrong PR, wrong version) while the
  # merge proceeds anyway (the `local var=$(...)` exit-status swallow that made
  # this call fail-open in practice all along). This call stays advisory-only:
  # a mode failure is reported as a skipped check, never as a refusal.
  #
  # #9502 (via #11167): the `Loom-Issue: owner/repo#N` trailer's own detector
  # (`loom-issue-trailer-warnings`, #9465 — backticked or slug-less trailers)
  # rides the SAME line, after the #5690 call, with the identical posture: a
  # bare assignment + `|| lt_rc=$?`, a warning naming a too-old daemon (and
  # that verb's own landing version, via its `daemon-verb-hint:`) on a
  # non-zero exit, never a refusal. Before the early return for the same
  # reason: a PR declaring only a Loom-Issue link has no partial refs at all.
  # The `{ …; }` group exists only so the SC2046 disable covers both calls.
  # shellcheck disable=SC2046
  { bt_warn="$(printf '%s\n' "$pr_body" | _mp_refs backticks-partial-increment-warnings --pr "$PR_NUMBER" $([[ "${DRY_RUN:-false}" == "true" ]] && echo --dry-run) 2>/dev/null)" || bt_rc=$?; if [[ $bt_rc -eq 0 ]]; then [[ -z "$bt_warn" ]] || warning "$bt_warn"; else warning "Skipped backticked-trailer advisory warning check: loom-daemon rejected 'merge-pr-refs backticks-partial-increment-warnings' (exit $bt_rc) -- most likely a daemon predating this mode. Not refusing; this check is advisory-only."; fi; lt_warn="$(printf '%s\n' "$pr_body" | _mp_refs loom-issue-trailer-warnings --pr "$PR_NUMBER" $([[ "${DRY_RUN:-false}" == "true" ]] && echo --dry-run) 2>/dev/null)" || lt_rc=$?; if [[ $lt_rc -eq 0 ]]; then [[ -z "$lt_warn" ]] || warning "$lt_warn"; else warning "Skipped Loom-Issue trailer advisory warning check (#9465): loom-daemon rejected 'merge-pr-refs loom-issue-trailer-warnings' (exit $lt_rc) -- most likely a daemon predating this mode. Not refusing; this check is advisory-only. $(_mp_daemon_roll_hint merge-pr-refs "$(command -v "${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}" 2>/dev/null || true)" loom-issue-trailer-warnings)"; fi; }; [[ -n "$partial_refs" ]] || return 0

  # Which declared issues are open now, and which a closing reference will
  # close anyway (#4569), from three unioned signals: the body's own closing
  # keywords (quota-free regex); this PR's COMMIT MESSAGES (#4595) — quota-free
  # REST, and the source of the squash message this script does not override;
  # and GitHub's closingIssuesReferences (best-effort — empty under GraphQL
  # exhaustion, but it alone surfaces a Development-sidebar link). The commit
  # fetch happens only past the partial_refs early-return above, so the common
  # path costs zero extra API calls.
  #
  # The decision — the union, each issue's PR/open read, the membership test
  # and the source-attributed warning — is `loom-daemon merge-pr
  # partial-conflict` (Rust, loom-daemon/src/merge_pr/partial_conflict.rs —
  # #8191 slice). Only the forge reads stay here: fresh (uncached) plain
  # `gh api`, not $GH, per issue, mirroring `merge-pr post-merge-bookkeeping`. They go
  # over stdin NUL-framed (a bash string cannot hold NUL, so the framing is
  # lossless and has no argv size limit). The plan's OPEN/CONFLICT<TAB>n lines
  # fill the two sets the post-merge pass reads; WARNING<TAB>text is replayed.
  # Fail CLOSED without the DONE terminator: an unread plan is not an empty
  # one, and read as empty it would leave a partial increment this merge
  # closes with nothing recorded to revert it.
  local frame=() issue_num plan rc=0 kind val dr=()
  frame=("$pr_body" "$(_pr_commit_messages)" "$(forge_pr_close_targets "$PR_NUMBER" "$GH" 2>/dev/null || true)")
  while IFS= read -r issue_num; do [[ -n "$issue_num" ]] || continue; frame+=("$issue_num" "$(gh api "repos/$REPO_NWO/issues/$issue_num" 2>/dev/null || echo '{}')"); done <<< "$partial_refs"
  [[ "${DRY_RUN:-false}" != "true" ]] || dr=(--dry-run)
  plan="$(printf '%s\0' "${frame[@]}" | "${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr partial-conflict --pr "$PR_NUMBER" ${dr[@]+"${dr[@]}"} 2>/dev/null)" || rc=$?
  if [[ $rc -ne 0 || "$plan" != *"LOOM-PARTIAL-CONFLICT-DONE" ]]; then
    plan="Merge blocked: PR #$PR_NUMBER's partial-increment close-conflict guard (#4569) could not run — '${LOOM_DAEMON_BIN:-loom-daemon} merge-pr partial-conflict' exited $rc without the LOOM-PARTIAL-CONFLICT-DONE terminator (a loom-daemon predating #8191's slice has no such verb). Refusing rather than reading silence as 'no conflict': this plan records which declared partial increments a stray closing reference will close, which is what the post-merge pass reverts. $(! declare -F _mp_daemon_roll_hint >/dev/null || _mp_daemon_roll_hint merge-pr "$(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" 2>/dev/null || true)")"
    [[ "${DRY_RUN:-false}" == "true" ]] || error "$plan"; warning "[dry-run] Would BLOCK merge of PR #$PR_NUMBER: $plan"; return 0
  fi
  while IFS=$'\t' read -r kind val; do
    case "$kind" in
      OPEN) PARTIAL_OPEN_BEFORE_MERGE="${PARTIAL_OPEN_BEFORE_MERGE:+$PARTIAL_OPEN_BEFORE_MERGE }$val" ;;
      CONFLICT) PARTIAL_CONFLICT_ISSUES="${PARTIAL_CONFLICT_ISSUES:+$PARTIAL_CONFLICT_ISSUES }$val" ;;
      WARNING) warning "$val" ;;
    esac
  done <<< "$plan"
  return 0
}

# Runs before either merge path so the operator sees the conflict BEFORE the
# close happens, and so --dry-run reports it without merging. Best-effort.
# #8191 preflight. One call, at top level: NOT inside `$(...)`, NOT behind
# `|| true`, and AFTER the definitions (_mp_refs lives inside the span the
# retained suite extracts, so it cannot be defined any earlier). _mp_refs's own
# `error` therefore exits the script here, which it cannot do from inside a
# command substitution in a `|| true` caller — the shape review proved lets all
# five version-skew cases reach the merge with an empty "no references" answer.
_mp_refs closing-refs </dev/null >/dev/null

_check_partial_increment_close_conflict || true

info "Merging PR #$PR_NUMBER: $PR_TITLE"
info "Branch: $PR_BRANCH"

# ---------------------------------------------------------------------------
# Partial-increment label reset (#3667).
#
# A PR that implements only a slice of a family/epic issue references it with a
# NON-closing keyword — `Part of #N` / `Contributes to #N` (convention in
# builder-pr.md) — deliberately so the issue survives the merge for further
# work. GitHub never auto-closes such an issue, and the merge path otherwise
# leaves `loom:building` orphaned on it: the #2838 "skip label cleanup on close"
# decision only reasoned about the `Closes #N` auto-close case, where GitHub
# closes the issue and stale labels on closed items are harmless. Nothing else
# reclaims the label until a time-gated `/sweep all` stale-claim pass (>=2h),
# and non-aggressive sweeps hard-skip the still-`loom:building` issue
# indefinitely (issue #3667).
#
# Here — at the deterministic merge choke point — we swap each such still-open,
# still-`loom:building` referenced issue back to `loom:issue`, mirroring
# orphan_recovery.py's recover_issue() label-reset semantics (loom:building ->
# loom:issue, i.e. return to the ready queue). No liveness check is needed: a
# merge just happened on the PR that necessarily came from whoever held the
# claim, so the current increment's work is provably done — a deterministic,
# not heuristic, signal. Closing keywords (`Closes`/`Fixes`/`Resolves`) are NOT
# matched — GitHub auto-closes those and the #2838 no-cleanup path stays
# untouched.
#
# GitHub-only for v1 (guarded on FORGE_TYPE); merge-pr.sh already branches on
# forge type elsewhere. Every step is best-effort and must never fail the merge.

# The three post-merge issue passes -- the partial-increment reset (#3667, with
# the #4569 premature-auto-close revert), the closed-issue `loom:building` /
# `loom:issue` strip (#6199, #11517) and the branch-derived issue close (#12615)
# -- belong to the daemon's merge-observation pass (`loom-daemon`,
# claim_reconciliation/pass_loop/merge_observation.rs), which runs them, plus
# Champion's out-of-band AC gate, in the same load-bearing order (reset, close
# check, branch close, strip) for ANY observed merge, from a record pinned
# under .loom/state/merge-bookkeeping/ (#14905, cutover of #14900/#14902). It
# needs a RUNNING daemon watching this workspace: with none running that
# visits it
# nothing observes the merge, so `_post_merge_follow_up` below runs the three
# passes inline (#15714). A daemon older than v0.20.29 has no such pass:
# `_warn_if_daemon_lacks_merge_observation` says so after the merge.

# ---------------------------------------------------------------------------
# Close-triggered `loom:blocked` re-check (#9102; item 2 of #8927's deferred
# fix list). `loom-daemon check-stale-blocked` (#8927) finds a stale block at
# the next sweep pre-wave; this finds it the moment the blocker closes: every
# open `loom:blocked` issue/PR citing this merged PR, or an issue it closed, as
# a blocker gets a comment now (never a label edit). Resolving the closed set,
# the decision and the comment all live in `loom-daemon notify-cleared-blockers`
# (reusing the advisory's enumeration and the `dep_recheck` parsers — no second
# parser, .loom/docs/shell-language-policy.md); it always exits 0. Best-effort
# and GitHub-only, like every step in this section.
_notify_cleared_blockers() { [[ "$FORGE_TYPE" == "github" ]] || return 0; "${LOOM_DAEMON_BIN:-loom-daemon}" notify-cleared-blockers --pr "$PR_NUMBER" --repo "$REPO_NWO" --repo-root "${REPO_ROOT:-.}" --quiet || warning "Close-triggered loom:blocked re-check (#9102) did not run; the next sweep's check-stale-blocked pass still covers it."; }

# After a GitHub merge, explain when the daemon handles follow-up (#14905,
# #15259). The resolved binary's version determines the message level. The
# daemon watching this workspace may use a different binary or run elsewhere.
# This advisory is independent of the fail-closed pre-merge version floor.
_warn_if_daemon_lacks_merge_observation() {
  [[ "${FORGE_TYPE:-github}" == "github" ]] || return 0
  local min="0.20.29" bin="${LOOM_DAEMON_BIN:-loom-daemon}" have=""
  local prerequisite="Post-merge follow-up runs on a reconciliation tick of a running loom-daemon watching this workspace with reconciliation enabled. That daemon may be on another host."
  have="$("$bin" --version 2>/dev/null | sed -n 's/^[^0-9]*\([0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\).*/\1/p;q' || true)"
  if [[ -z "$have" ]]; then
    warning "Could not read '$bin --version' to verify support for the merge-observation pass (loom-daemon >= $min). $prerequisite If bookkeeping, stacked-child restack or worktree cleanup looks missing, check the version of the daemon watching this workspace."
  elif [[ "$(printf '%s\n%s\n' "$min" "$have" | sort -V | head -n 1)" != "$min" ]]; then
    warning "loom-daemon $have predates the merge-observation pass (>= $min). PR #$PR_NUMBER merged. $prerequisite If follow-up is missing, do by hand what applies — partial increment still loom:building: gh issue edit <N> --repo $REPO_NWO --remove-label loom:building --add-label loom:issue; closed issue still labelled: --remove-label loom:building --remove-label loom:issue; stacked child: ./.loom/scripts/reconcile-stack.sh <child-pr> $PR_BRANCH; worktree: ${SCRIPT_DIR:-.loom/scripts}/worktree.sh remove <issue> or loom-clean. Fix: roll this host — ${SCRIPT_DIR:-.loom/scripts}/cli/loom-daemon-update.sh --fetch"
  else
    info "$prerequisite"
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Attended merges: the follow-up nobody else will run (#15714).
#
# The merge-observation pass exists only inside a RUNNING loom-daemon that
# visits this workspace on its reconciliation tick, and the label-state-machine
# doc also supports hand-run roles with no daemon. There #14905 left a gap:
# this script merged, said the follow-up was the daemon's, and a `Part of #N`
# issue stayed `loom:building` with no Builder and nothing re-queuing it.
#
# `_daemon_follows_up` answers "will that pass do this merge's follow-up?"
# from three cheap LOCAL facts. Not `loom-daemon health`: on a loaded host it
# does not answer for tens of seconds, and its exit 1 means both "degraded"
# and "could not determine".
#
#   1. lib/live-daemon-guard.sh verifies that a pid file names a running,
#      non-zombie loom-daemon dispatcher invoked without a subcommand;
#   2. the pass's own kill switch (LOOM_STALE_CLAIM_RECONCILE, read by
#      `reconciliation_enabled`) is not off in the environment this session
#      inherited;
#   3. that daemon visits THIS checkout: a pid file inside it is its own
#      (repo-mode) daemon, and a machine-level daemon visits the roots in
#      `loom-daemon workspace list`'s registry, on every tick.
#
# Anything unknown -- no pid file, a stale or unreadable one, no lib, a
# missing or EMPTY registry (the daemon then falls back to its own cwd, which
# no other process can see) -- means NO, and NO runs the work here. That is
# the fail-closed direction for this question: a pass run twice is harmless
# (each pass re-reads the issue and skips what is already done --
# `partial_reset::plan` emits no Swap for an issue that is not loom:building,
# `closed_building::plan` answers Skip(NotBuilding), and the branch close
# needs the issue open), a pass run never is the bug. A daemon on ANOTHER host
# is invisible to the probe, so its tick replays these passes later: that is
# the double run above, and it converges.
_daemon_follows_up() {
  [[ "${FORGE_TYPE:-github}" == "github" ]] || return 1
  declare -F live_daemon_pidfiles_present >/dev/null || return 1
  local reconcile line
  reconcile="$(printf '%s' "${LOOM_STALE_CLAIM_RECONCILE:-}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
  case "$reconcile" in 0|false|no|off) return 1 ;; esac
  while IFS= read -r line; do
    [[ "$line" == *"ALIVE)"* ]] || continue
    _daemon_watches_this_workspace "${line%% (pid *}" && return 0
  done < <(live_daemon_pidfiles_present 2>/dev/null || true)
  return 1
}

# _daemon_watches_this_workspace <pid-file> -- 0 when the live daemon recorded
# in <pid-file> visits THIS checkout ($REPO_ROOT, compared canonical form to
# canonical form, as the registry stores its roots).
_daemon_watches_this_workspace() {
  local pidfile="$1" mine="" home_dir="" registry="" roots="" root=""
  mine="$(cd "$REPO_ROOT" 2>/dev/null && pwd -P)" || return 1
  case "$pidfile" in
    */.loom/.daemon.pid)
      home_dir="$(cd "${pidfile%/.loom/.daemon.pid}" 2>/dev/null && pwd -P)" || home_dir=""
      [[ -n "$home_dir" && "$home_dir" == "$mine" ]] && return 0
      ;;
  esac
  registry="${LOOM_WORKSPACES_PATH:-${HOME:-}/.loom/workspaces.json}"
  [[ -f "$registry" ]] || return 1
  roots="$(jq -r '.workspaces[]?.root // empty' "$registry" 2>/dev/null)" || return 1
  while IFS= read -r root; do
    [[ -n "$root" ]] || continue
    [[ "$root" == "$mine" ]] && return 0
    [[ "$(cd "$root" 2>/dev/null && pwd -P || true)" == "$mine" ]] && return 0
  done <<<"$roots"
  return 1
}

# The three post-merge issue passes -- the partial-increment reset (#3667,
# with the #4569 premature-auto-close revert), the branch-derived issue close
# (#12615) and the closed-issue `loom:building` / `loom:issue` strip (#6199,
# #11517) -- through `loom-daemon merge-pr post-merge-bookkeeping --step
# <pass>`: the same passes, in the daemon's order, that its merge-observation
# tick replays. The verb reads each issue fresh, decides, and writes through
# THIS library's forge_gh_*_rl_safe helpers (--forge-helpers), so the
# write-scope vet, the permission ladder and the GraphQL-exhaustion REST
# fallback stay in one place; the wrapper supplies what the verb asks for
# (`LOOM-NEED close-targets`: forge_pr_close_targets also serves Gitea) and
# replays its `LEVEL<TAB>message` records. The order the call sites keep is
# load-bearing: reset (so a reopened issue is no longer closed), branch close
# (so the strip sees the issue it closed), then strip.
#
# Every pass is best-effort and never fails the merge. A verb that did not run
# (missing or older loom-daemon: no `LOOM-POST-MERGE-BOOKKEEPING DONE`
# terminator) changes NO issue and names the manual remedy; silence is never
# read as "nothing to do".
_post_merge_bookkeeping() {
  [[ "$FORGE_TYPE" == "github" ]] || return 0
  local step="$1" bin="${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}" body out="" rc=0 level text
  local base=(merge-pr post-merge-bookkeeping --step "$step" --repo "$REPO_NWO" --pr "$PR_NUMBER" --branch "${PR_BRANCH:-}" --conflicted "${PARTIAL_CONFLICT_ISSUES:-}" --open-before-merge "${PARTIAL_OPEN_BEFORE_MERGE:-}" --forge-helpers "$_LOOM_FORGE_HELPERS_LIB_DIR/forge-helpers.sh")
  body="$(echo "$PR_JSON" | jq -r '.body // ""')"
  for _ in 1 2; do
    rc=0; out="$(printf '%s' "$body" | "$bin" "${base[@]}")" || rc=$?
    [[ $rc -eq 3 && "$out" == "LOOM-NEED close-targets" ]] || break
    base+=(--close-targets "$(forge_pr_close_targets "$PR_NUMBER" "$GH" 2>/dev/null || true)")
  done
  [[ $rc -ne 0 || "${out##*$'\n'}" == "LOOM-POST-MERGE-BOOKKEEPING DONE" ]] || rc=4
  if [[ $rc -ne 0 ]]; then
    warning "Post-merge issue bookkeeping ($step) for PR #$PR_NUMBER did not run — '$bin merge-pr post-merge-bookkeeping' exited $rc without finishing (no LOOM-POST-MERGE-BOOKKEEPING DONE terminator; a loom-daemon predating #8191's bookkeeping slice has no such verb). The merge itself already succeeded and no issue was touched; do by hand what applies — partial-increment issue still loom:building: gh issue edit <N> --repo $REPO_NWO --remove-label loom:building --add-label loom:issue; issue this merge closed still labelled: gh issue edit <N> --repo $REPO_NWO --remove-label loom:building --remove-label loom:issue; feature/issue-N still open with no closing keyword: gh issue close <N> --repo $REPO_NWO. $(! declare -F _mp_daemon_roll_hint >/dev/null || _mp_daemon_roll_hint merge-pr "$(command -v "$bin" 2>/dev/null || true)")"
    return 0
  fi
  while IFS=$'\t' read -r level text; do
    case "$level" in
      INFO) info "$text" ;;
      WARNING) warning "$text" ;;
      SUCCESS) success "$text" ;;
    esac
  done <<<"$out"
}

# The post-merge follow-up, once, at the confirmed-merge choke point. Also
# sets DAEMON_FOLLOWS_UP for the cleanup gate at the bottom of this script:
# the default GitHub worktree cleanup is the daemon's too, and with no daemon
# it is this script's again (--no-cleanup-worktree included). Best-effort,
# like every step past a confirmed merge: the call site is `|| true`, so no
# failure in here can give a merge that succeeded a non-zero exit.
_post_merge_follow_up() {
  if _daemon_follows_up; then
    DAEMON_FOLLOWS_UP=true
    _warn_if_daemon_lacks_merge_observation
    return 0
  fi
  DAEMON_FOLLOWS_UP=false
  [[ "${FORGE_TYPE:-github}" == "github" ]] || return 0
  info "No running loom-daemon watches this workspace, so its merge-observation pass will not do this merge's follow-up: running the post-merge issue bookkeeping here (#15714)."
  _post_merge_bookkeeping partial-reset || true
  _post_merge_bookkeeping branch-close || true
  _post_merge_bookkeeping strip || true
  if [[ "${STACKED_CHILDREN_PIN_WRITTEN:-}" == "true" ]]; then
    warning "Stacked children of '$PR_BRANCH' were not restacked: that is the daemon's merge-observation pass (#14905) and no running loom-daemon watches this workspace. Reconcile each child by hand: ./.loom/scripts/reconcile-stack.sh <child-pr> $PR_BRANCH"
  else
    info "Stacked-child restack is the daemon's too (#14905) and did not run here; if '$PR_BRANCH' has a stacked child, reconcile it by hand: ./.loom/scripts/reconcile-stack.sh <child-pr> $PR_BRANCH"
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Post-merge stacked-child reconciliation is NOT done here (#14905, cutover of
# #14900/#14903). `loom-daemon`'s merge-observation tick (claim_reconciliation/merged_stack.rs, on by default)
# rebases/retargets the children of any observed merged parent, whoever merged it.
# With no daemon visiting this workspace it does not run at all; `_post_merge_follow_up`
# names the manual command there.
# What stays in this script is the PRE-merge evidence that tick relies on: the
# merge-ordering guard above pins refs/loom/parent/<branch> (re-pinned before the
# merge call below), and the `retarget-children` pre-delete guard further down
# still runs before any remote ref is deleted.

# Handle auto-merge mode
#
# Landmark that several merge-pr test suites anchor their source-span extractions on; keep it.
# `--auto` is a no-op since #12063 slice 2: there is no settle-wait, only the one merge call below.

# Freshest possible head-SHA read for the merge's optimistic-concurrency
# precondition (#5579). $PR_HEAD_SHA (set above from the initial $PR_JSON
# fetch) may have gone through the gh-cached wrapper via $GH — fine for the
# branch-cleanup safety check it also feeds, but a merge-gating precondition
# must observe current state as closely as possible: a stale value here only
# ever produces a spurious "head moved" re-queue (fail-safe — it can never
# cause a stale-but-accepted merge, since the forge itself does the real
# comparison against its own current head), but staleness still costs an
# unneeded round trip, so read it live via the uncached helper immediately
# before either merge path runs. A lookup failure falls back to the
# already-known $PR_HEAD_SHA rather than merging with no precondition at all.
#
# (#8191 orchestrator slice) No longer from HERE: `_run_merge_precondition`
# below dispatches this read, the `--expected-head` pin, the
# required-context gate (_check_required_checks), the deferred --release-hold
# write (_apply_champion_hold_release), the parent re-pin and the --dry-run
# exit, in this order, in one process — `loom-daemon merge-pr
# merge-precondition` (loom-daemon/src/merge_pr/merge_precondition.rs). The
# steps after the dispatch are unchanged and are the fallback. Several suites
# extract them by their exact text (test-merge-pr-expected-head.sh Part 3,
# test-merge-pr-required-checks.sh wiring); keep that text.
#
# Records come back one per line, replayed through this script's own logging:
# `WARNING<TAB>text`, `STDERR-WARNING<TAB>text`, `INFO<TAB>text`,
# `SUCCESS<TAB>text`, `PLAIN<TAB>text` (a bare echo, the
# LOOM-EXPECTED-HEAD-MISMATCH line), `STDERR-ERROR<TAB>text` (the exit-8
# error line) and `PRECONDITION<TAB>text` (MERGE_PRECONDITION_SHA). A text
# with a newline in it is announced instead: `LEVEL-LINES<TAB>n` followed by
# n verbatim lines that are ONE call. A count, not a delimiter: a line a count
# covers is never parsed, so no forge-controlled check name or SHA can spell
# a record or a terminator. `BYPASS-COMMENT` and `HOLD-RELEASE` are write
# claims, written and flushed BEFORE the write they name is sent. The run ends
# in `LOOM-MERGE-PRECONDITION DONE` (exit 0, the merge goes on),
# `... DRY-RUN` (exit 0), `... BLOCK` and the refusal, which error prints
# (exit 1), `... HOLD` (exit 5) or `... HEAD-MISMATCH` (exit 8).
#
# Fallback: a daemon whose `merge-pr --help` does not list the verb takes the
# retained steps, silently. A run that ends without a terminator is said out
# loud and takes them too: every read is repeatable and nothing was written.
# UNLESS the run claimed a forge write: the daemon may then have posted the
# required-context audit comment or half-applied the hold release, and
# re-running would either duplicate the comment or merge past the
# half-applied release. That run stops (exit 1) without a second write;
# re-running the merge is the operator's call, as it was for a shell that
# died in the same place.
_run_merge_precondition() {
  local bin="${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}" tab=$'\t'
  local base_ref; base_ref="$(echo "$PR_JSON" | jq -r '.base.ref // empty')"
  local base=(merge-pr merge-precondition --repo="$REPO_NWO" --pr="$PR_NUMBER" --head-sha="$PR_HEAD_SHA" --expected-head-sha="$EXPECTED_HEAD_SHA" --base-ref="${base_ref:-${DEFAULT_BRANCH_NAME:-main}}" --forge-type="${FORGE_TYPE:-github}" --forge-helpers="$_LOOM_FORGE_HELPERS_LIB_DIR/forge-helpers.sh" --gh-cmd="${GH:-gh}" --repo-root="$REPO_ROOT" --branch="$PR_BRANCH" --merge-method="$REPO_MERGE_METHOD")
  local a
  for a in ${ALLOW_RED_REQUIRED[@]+"${ALLOW_RED_REQUIRED[@]}"}; do base+=(--allow-red-required="$a"); done
  for a in ${ALLOW_MISSING_REQUIRED[@]+"${ALLOW_MISSING_REQUIRED[@]}"}; do base+=(--allow-missing-required="$a"); done
  [[ "$DRY_RUN" != "true" ]] || base+=(--dry-run)
  [[ "$RELEASE_HOLD" != "true" ]] || base+=(--release-hold)
  [[ "${STACKED_CHILDREN_PIN_WRITTEN:-}" != "true" ]] || base+=(--pin-written)
  [[ "$CLEANUP_WORKTREE" == "true" ]] || base+=(--no-cleanup-worktree)
  local help out="" rc=0 line level text entry n i verdict="" payload="" payload_started=false
  if ! help="$("$bin" merge-pr --help 2>/dev/null)" || ! grep -Eq '^[[:blank:]]+merge-precondition([[:blank:]]|$)' <<<"$help"; then
    return 1
  fi
  if [[ "${_HOLD_RELEASE_PENDING:-}" == "true" ]]; then
    out="$(printf '%s' "$_HOLD_RELEASE_COMMENT" | "$bin" "${base[@]}" --release-hold-pending --release-operator="$_HOLD_RELEASE_OP")" || rc=$?
  else
    out="$("$bin" "${base[@]}")" || rc=$?
  fi
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ -n "$verdict" ]]; then
      if [[ "$payload_started" == "true" ]]; then payload+=$'\n'"$line"; else payload="$line"; payload_started=true; fi
      continue
    fi
    case "$line" in
      "LOOM-MERGE-PRECONDITION DONE") verdict="DONE" ;;
      "LOOM-MERGE-PRECONDITION DRY-RUN") verdict="DRY-RUN" ;;
      "LOOM-MERGE-PRECONDITION BLOCK") verdict="BLOCK" ;;
      "LOOM-MERGE-PRECONDITION HOLD") verdict="HOLD" ;;
      "LOOM-MERGE-PRECONDITION HEAD-MISMATCH") verdict="HEAD-MISMATCH" ;;
      BYPASS-COMMENT) _MP_WRITE_CLAIMED=true ;;
      HOLD-RELEASE) _MP_WRITE_CLAIMED=true; _HOLD_RELEASE_PENDING=false ;;
      *"$tab"*)
        level="${line%%"$tab"*}"; text="${line#*"$tab"}"
        if [[ "$level" == *-LINES ]]; then
          [[ "$text" =~ ^[0-9]+$ ]] || break
          n="$text"; text=""
          for (( i = 0; i < n; i++ )); do
            IFS= read -r entry || break
            [[ "$i" == 0 ]] || text+=$'\n'
            text+="$entry"
          done
          level="${level%-LINES}"
        fi
        case "$level" in
          WARNING) warning "$text" ;;
          STDERR-WARNING) warning "$text" >&2 ;;
          INFO) info "$text" ;;
          SUCCESS) success "$text" ;;
          PLAIN) echo "$text" ;;
          STDERR-ERROR) echo -e "${RED}Error: $text${NC}" >&2 ;;
          PRECONDITION) MERGE_PRECONDITION_SHA="$text" ;;
          *) break ;;
        esac ;;
      *) break ;;
    esac
  done <<<"$out"
  case "$rc:$verdict" in
    0:DONE|0:DRY-RUN|5:HOLD|8:HEAD-MISMATCH) [[ "$payload_started" == "false" ]] || return 2 ;;
    1:BLOCK) [[ "$payload_started" == "true" ]] || return 2 ;;
    *) return 2 ;;
  esac
  [[ "$verdict" != "BLOCK" ]] || error "$payload"
  [[ "$verdict" != "HOLD" ]] || exit 5
  [[ "$verdict" != "HEAD-MISMATCH" ]] || exit 8
  [[ "$verdict" != "DRY-RUN" ]] || exit 0
  return 0
}
# 1 = the daemon predates the verb (the same steps run in shell, as before);
# 2 = it started and gave no result (said out loud, then the same -- unless it
# claimed a forge write, which stops the merge instead).
_MP_WRITE_CLAIMED=false; _MP_RC=0
_run_merge_precondition || _MP_RC=$?
if [[ "$_MP_RC" -eq 2 && "$_MP_WRITE_CLAIMED" == "true" ]]; then
  error "The merge-precondition gate (#8191) stopped after '${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}' claimed a forge write and ended without its LOOM-MERGE-PRECONDITION terminator. Nothing was merged, and whether that write landed is unknown, so no step is re-run: a second attempt could post the audit comment twice or merge past a half-applied --release-hold. Re-run this merge."
fi
if [[ "$_MP_RC" -ne 0 ]]; then
  [[ "$_MP_RC" -ne 2 ]] || warning "The merge-precondition gate (#8191) gave no result — '${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}' merge-pr merge-precondition' ended without its LOOM-MERGE-PRECONDITION terminator. Re-running the head re-read, the required-context gate and the hold release in shell: every read is repeatable and no forge write was claimed, so nothing is done twice."
MERGE_PRECONDITION_SHA="$PR_HEAD_SHA"
_MPS_JSON="$(forge_get_pr_nocache "$REPO_NWO" "$PR_NUMBER" "$GH" 2>/dev/null || echo '{}')"
_MPS_FRESH_SHA="$(echo "$_MPS_JSON" | jq -r '.head.sha // empty' 2>/dev/null || echo '')"
# #11859: under --expected-head the fresh read must equal the caller's SHA, and the caller's SHA is what the forge merge call is gated on.
[[ -n "$_MPS_FRESH_SHA" ]] && MERGE_PRECONDITION_SHA="$_MPS_FRESH_SHA"; _check_expected_head "$MERGE_PRECONDITION_SHA"; MERGE_PRECONDITION_SHA="${EXPECTED_HEAD_SHA:-$MERGE_PRECONDITION_SHA}"
unset _MPS_JSON _MPS_FRESH_SHA; _check_required_checks
_apply_champion_hold_release  # #14101: release writes only once the required-context gate passed

# Re-pin refs/loom/parent/<branch> to the SHA actually being merged (#8010
# item 3), when the merge-ordering guard above pinned one. That guard pinned
# $PR_HEAD_SHA — read once, at the top of the script, from the initial
# (possibly gh-cached) $PR_JSON — but the merge itself uses the
# $MERGE_PRECONDITION_SHA just refreshed above, live, ~1100 lines and one
# CI-wait later. If the parent branch was pushed in between, the two SHAs
# differ and the pin would otherwise still point at a tip that is NOT what
# gets merged. Re-pointing it here keeps reconcile-stack.sh's fallback
# rebasing from the tip that was ACTUALLY merged. Best-effort and silent: a
# failure here leaves the existing (already-correct-when-written) pin in
# place, and reconcile-stack.sh's #8010-item-4 ancestry check refuses any pin
# that is not an ancestor of the child rather than silently replaying the
# wrong commit range. Gated on `$DRY_RUN != true` — this runs unconditionally
# ahead of both merge paths' own dry-run checks below, and the guard's pin
# path honors the "dry-run never mutates local refs" contract, so this must
# too. A bypass can find children without writing a pin. Re-pin only after
# the guard has reported a successful write.
[[ "$DRY_RUN" != "true" && "${STACKED_CHILDREN_PIN_WRITTEN:-}" == "true" && "$MERGE_PRECONDITION_SHA" != "$PR_HEAD_SHA" ]] && { git -C "$REPO_ROOT" update-ref "refs/loom/parent/$PR_BRANCH" "$MERGE_PRECONDITION_SHA" 2>/dev/null || true; }

# The --auto settle-wait, the head/label re-validation after it, the SYNC branch update and the
# stale-mergeable pre-read were deleted by #12063 slice 2: this script makes one merge call (plus a
# bounded retry on a transient forge response); GitHub enforces required checks and mergeability.

if [[ "$DRY_RUN" == "true" ]]; then
  info "[dry-run] Would merge PR #$PR_NUMBER ($REPO_MERGE_METHOD) and delete remote branch '$PR_BRANCH'"
  if [[ "$CLEANUP_WORKTREE" == "true" ]]; then
    info "[dry-run] Would clean up local worktree"
    if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$PR_BRANCH"; then
      info "[dry-run] Would delete local branch '$PR_BRANCH'"
    fi
  else
    info "[dry-run] --no-cleanup-worktree: would leave local worktree and local branch '$PR_BRANCH' in place"
  fi
  exit 0
fi
fi
unset _MP_RC _MP_WRITE_CLAIMED

# Synchronous merge-retry loop and post-merge verification, ported to Rust
# (#8191 orchestrator slice; loom-daemon/src/merge_pr/merge_exec.rs): executes
# `forge_merge_pr`, checks for race-condition merges, classifies failures
# in-process (`merge_pr::response`), routes retries in-process
# (`merge_pr::merge_route`), handles #5579/#5714 head moves (exit 3) and #12063
# required-status-check holds (exit 5), and runs the #3547 two-attempt
# verification in one process. Choose the fallback before the first write.
# Once merge-exec starts, a lost result cannot establish whether the PR merged.
_execute_merge_and_verify() {
  local bin="${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}"
  local base=(merge-pr merge-exec --repo "$REPO_NWO" --pr "$PR_NUMBER" --precondition-sha "$MERGE_PRECONDITION_SHA" --merge-method "$REPO_MERGE_METHOD" --forge-helpers "$_LOOM_FORGE_HELPERS_LIB_DIR/forge-helpers.sh" --forge-type "${FORGE_TYPE:-github}" --gh-cmd "${GH:-gh}" --repo-root "$REPO_ROOT")
  local out="" rc=0 nl=$'\n' seen=false sentinel="" payload="" payload_started=false line level text
  local pre_lines=() help valid=true legacy_single_attempt=false
  if ! help="$("$bin" merge-pr --help 2>/dev/null)" || ! grep -Eq '^[[:blank:]]+merge-exec([[:blank:]]|$)' <<<"$help"; then
    warning "PR #$PR_NUMBER: 'merge-pr merge-exec' unavailable on '$bin'; falling back to the shell merge loop. $(_mp_daemon_roll_hint merge-pr "$(command -v "$bin" 2>/dev/null || true)")"
    return 0
  fi
  if [[ "$TREE_CHECKS_DECLARED" == true ]]; then
    # Every released merge-exec supports this bound. Keep its write permit
    # and strict-base handling, including on hosts with an older daemon.
    base+=(--max-retries 1)
    if help="$("$bin" merge-pr merge-exec --help 2>/dev/null)" && grep -Eq '^[[:blank:]]+--tree-checks-declared([[:blank:]]|$)' <<<"$help"; then
      base+=(--tree-checks-declared)
    else
      legacy_single_attempt=true
    fi
  fi
  out="$("$bin" "${base[@]}" 2>/dev/null)" || rc=$?
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ "$seen" == "true" ]]; then
      if [[ "$payload_started" == "true" ]]; then
        payload+="$nl$line"
      else
        payload="$line"
        payload_started=true
      fi
      continue
    fi
    case "$line" in
      "LOOM-MERGE-EXEC DONE") seen=true; sentinel="DONE" ;;
      "LOOM-MERGE-EXEC HELPER-ERROR|$rc") seen=true; sentinel="HELPER-ERROR" ;;
      "LOOM-MERGE-EXEC FAIL") seen=true; sentinel="FAIL" ;;
      "LOOM-MERGE-EXEC HOLD") seen=true; sentinel="HOLD" ;;
      "LOOM-MERGE-EXEC HEAD-MOVED|"*) seen=true; sentinel="$line" ;;
      INFO$'\t'*|WARNING$'\t'*|SUCCESS$'\t'*|MERGED_AT$'\t'*) pre_lines+=("$line") ;;
      *) valid=false ;;
    esac
  done <<<"$out"

  case "$rc:$sentinel" in
    0:DONE) [[ "$payload_started" == false ]] || valid=false ;;
    1:FAIL|5:HOLD|3:"LOOM-MERGE-EXEC HEAD-MOVED|"*) [[ -n "$payload" ]] || valid=false ;;
    *:HELPER-ERROR) [[ "$rc" != 0 && -n "$payload" ]] || valid=false ;;
    *) valid=false ;;
  esac
  if [[ "$valid" != true ]]; then
    error "PR #$PR_NUMBER: merge outcome is unknown ('$bin merge-pr merge-exec' exited $rc without a matching result). Check the PR's merge state before another attempt."
  fi

  local record=""
  for record in ${pre_lines[@]+"${pre_lines[@]}"}; do
    [[ -n "$record" ]] || continue
    IFS=$'\t' read -r level text <<<"$record"
    case "$level" in
      INFO) info "$text" ;;
      WARNING) warning "$text" ;;
      SUCCESS) success "$text" ;;
      MERGED_AT) MERGED_AT="$text" ;;
    esac
  done

  if [[ "$sentinel" == "DONE" ]]; then
    _MERGE_EXEC_HANDLED=true
    return 0
  elif [[ "$sentinel" == "HELPER-ERROR" ]]; then
    printf '%s\n' "$payload" >&2
    exit "$rc"
  elif [[ "$sentinel" == "FAIL" ]]; then
    # Older executors report exhausted retries as FAIL. For a 405, the
    # last pre-sentinel record distinguishes it from a failed verification.
    if [[ "$legacy_single_attempt" == true ]]; then
      case "$payload" in
        "Failed to merge PR #$PR_NUMBER after 1 attempts: Branch remains behind base branch")
          _hold_tree_check_retry ;;
        "Merge API call returned but PR #$PR_NUMBER is not merged")
          [[ "$record" != $'WARNING\tConcurrent merge not yet complete, retrying...' ]] || _hold_tree_check_retry ;;
      esac
    fi
    error "$payload"
  elif [[ "$sentinel" == "HOLD" ]]; then
    warning "$payload"
    warning "Exiting 5: not merged this pass. Re-attempt on a later pass." >&2
    exit 5
  else
    local _stale_sha="" _curr_sha=""
    IFS='|' read -r _ _stale_sha _curr_sha <<<"$sentinel"
    error_head_moved "$payload" "$_stale_sha" "$_curr_sha"
  fi
}

_hold_tree_check_retry() {
  warning "PR #$PR_NUMBER: Re-run merge-pr.sh to check the current merge tree before retrying." >&2
  exit 5
}

# Merge via API (using the repo's detected/allowed merge method, #7754) with
# retry for stale branch
MERGED_AT=""
_MERGE_EXEC_HANDLED=false
_execute_merge_and_verify
if [[ "$_MERGE_EXEC_HANDLED" != "true" ]]; then
MAX_MERGE_RETRIES=3; MERGE_RETRY_DELAY=5
[[ "$TREE_CHECKS_DECLARED" != true ]] || MAX_MERGE_RETRIES=1

for MERGE_ATTEMPT in $(seq 1 $MAX_MERGE_RETRIES); do
  MERGE_RESPONSE=$(forge_merge_pr "$REPO_NWO" "$PR_NUMBER" "$MERGE_PRECONDITION_SHA" "$REPO_MERGE_METHOD" 2>&1) && break  # Success, exit loop

  # Check if it merged despite error (race condition)
  RECHECK_JSON=$(forge_get_pr_nocache "$REPO_NWO" "$PR_NUMBER" "$GH" 2>/dev/null || echo '{}')
  RECHECK=$(echo "$RECHECK_JSON" | jq -r '.merged // false')
  if [[ "$RECHECK" == "true" ]]; then
    warning "Merge reported error but PR is merged (race condition)"
    break
  fi

  # Classify the response ONCE, before any of the three routes below (#8191
  # slice). Placed after the merged-despite-error recheck above deliberately: that
  # one is a forge round-trip rather than a string test, and a PR that merged
  # underneath us has no route to choose. A helper failure here is reported as a
  # HELPER failure — never folded into the terminal "other" route, which would
  # make "could not classify" indistinguishable from "no marker matched".
  MERGE_RESPONSE_KIND="$(_classify_merge_response "$MERGE_RESPONSE")" || error "Merge blocked: PR #$PR_NUMBER's merge-response classifier could not run — '${LOOM_DAEMON_BIN:-loom-daemon} merge-pr classify-response' returned no LOOM-MERGE-RESPONSE verdict (missing binary, or one predating the subcommand). The routes it chooses between are not interchangeable: one retries after syncing the base, and one must NEVER retry a head that moved past the approved SHA (#5579). An unobtainable classification therefore refuses rather than guesses. This is a helper failure, NOT a merge verdict — nothing about this PR was rejected. The forge reported: $MERGE_RESPONSE. $(_mp_daemon_roll_hint merge-pr "$(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" 2>/dev/null || true)")"

  # Head-SHA-mismatch (#5579): the PR's OWN head branch moved past
  # $MERGE_PRECONDITION_SHA — distinct from "Base branch was modified" below
  # (that means the BASE fell behind; this means the branch we're trying to
  # merge changed, most commonly a session pushing new commits mid-merge). Do
  # NOT retry-and-merge: retrying would either fail again (session still
  # pushing) or silently squash a different diff than the one Judge approved.
  # Exit 3 so the caller (Champion) re-queues instead of treating this as a
  # failure. See error_head_moved()/_classify_merge_response() above.
  # No self-sync exists any more (#12063 slice 2), so every mismatch is a foreign move.
  # Head-vs-base precedence lives in the classifier's own ordered match (#8191),
  # not in statement order; and `merge-route` below refuses a head-mismatch
  # rather than syncing it, so even a reorder here could never retry a moved head.
  if [[ "$MERGE_RESPONSE_KIND" == "head-mismatch" ]]; then
    _CURRENT_HEAD_SHA=""; _CHR_JSON="$(forge_get_pr_nocache "$REPO_NWO" "$PR_NUMBER" "$GH" 2>/dev/null || echo '{}')"; _CURRENT_HEAD_SHA="$(echo "$_CHR_JSON" | jq -r '.head.sha // empty' 2>/dev/null || echo '')"
    error_head_moved "PR #$PR_NUMBER: $MERGE_RESPONSE" "$MERGE_PRECONDITION_SHA" "$_CURRENT_HEAD_SHA"
  fi

  # A required check the forge still waits on (pending or red) is a hold, not a failure (#12063 slice 2):
  # this script no longer waits for checks, GitHub is the gate. Exit 5, re-queue later.
  if [[ "$MERGE_RESPONSE" =~ [Rr]equired\ status\ check ]]; then
    warning "Merge held: PR #$PR_NUMBER has a required status check the forge has not accepted: ${MERGE_RESPONSE:0:300}"; warning "Exiting 5: not merged this pass. Re-attempt on a later pass." >&2; exit 5
  fi

  if [[ "$TREE_CHECKS_DECLARED" == true && "$MERGE_RESPONSE_KIND" == base-modified ]]; then
    _hold_tree_check_retry
  fi

  # Every other route — 405 merge-in-progress, a stale base within the retry
  # budget, and the terminal refusals — is `loom-daemon merge-pr merge-route`
  # (#8191 slice, loom-daemon/src/merge_pr/merge_route.rs): the attempt budget,
  # the doubling backoff and every line narrated on the way. This loop keeps
  # only the I/O between those lines. Fail-OPEN onto the retired behaviour: a
  # binary that cannot answer is routed here on the classified kind and the
  # same `attempt < max` budget, so a moved head is still never retried and
  # everything else still refuses; only the wording degrades (_mr_say).
  _MR="$(printf '%s' "$MERGE_RESPONSE" | "${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr merge-route --kind "$MERGE_RESPONSE_KIND" --attempt "$MERGE_ATTEMPT" --max "$MAX_MERGE_RETRIES" --delay "$MERGE_RETRY_DELAY" --pr "$PR_NUMBER" 2>/dev/null)" || _MR=""
  [[ "$_MR" == "LOOM-MERGE-ROUTE "* ]] || { warning "PR #$PR_NUMBER: 'merge-pr merge-route' gave no route (missing/older loom-daemon); routing on the classified kind '$MERGE_RESPONSE_KIND' alone. Roll this host: $SCRIPT_DIR/cli/loom-daemon-update.sh --fetch"; _MR="FAIL"; [[ "$MERGE_RESPONSE_KIND" != merge-in-progress ]] || _MR="AWAIT 5"; [[ "$MERGE_RESPONSE_KIND" != base-modified || $MERGE_ATTEMPT -ge $MAX_MERGE_RETRIES ]] || _MR="SYNC $MERGE_RETRY_DELAY $((MERGE_RETRY_DELAY * 2))"; [[ "$_MR" != FAIL ]] || _MR+=$'\n'"Failed to merge PR #$PR_NUMBER: $MERGE_RESPONSE"; _MR="LOOM-MERGE-ROUTE $_MR"; }
  read -r _ _MR_ROUTE _MR_SLEEP _MR_NEXT_DELAY <<<"${_MR%%$'\n'*}"
  case "$_MR_ROUTE" in
    AWAIT)
      info "$(_mr_say BEFORE)"; sleep "$_MR_SLEEP"
      RECHECK_JSON=$(forge_get_pr_nocache "$REPO_NWO" "$PR_NUMBER" "$GH" 2>/dev/null || echo '{}')
      RECHECK=$(echo "$RECHECK_JSON" | jq -r '.merged // false')
      if [[ "$RECHECK" == "true" ]]; then success "$(_mr_say MERGED)"; break; fi
      [[ "$TREE_CHECKS_DECLARED" != true ]] || _hold_tree_check_retry
      warning "$(_mr_say PENDING)"; continue ;;
    SYNC)
      # A moved base is a plain retry now (#12063 slice 2): no branch update, no head push.
      info "$(_mr_say BEFORE)"; sleep "$_MR_SLEEP"
      MERGE_RETRY_DELAY="$_MR_NEXT_DELAY"; continue ;;
  esac
  # FAIL (or a route word this script does not know): refuse, quoting the reason.
  error "${_MR#*$'\n'}"
done

# Verify merge
VERIFY_JSON=$(forge_get_pr_nocache "$REPO_NWO" "$PR_NUMBER" "$GH" 2>/dev/null || echo '{}')
VERIFY_MERGED=$(echo "$VERIFY_JSON" | jq -r '.merged // false')
if [[ "$VERIFY_MERGED" != "true" ]]; then
  # Defense-in-depth: a transient API error (empty/{} response) must not turn a
  # successful merge into a hard failure. Retry the verify once before failing
  # (issue #3547).
  sleep 2
  VERIFY_JSON=$(forge_get_pr_nocache "$REPO_NWO" "$PR_NUMBER" "$GH" 2>/dev/null || echo '{}')
  VERIFY_MERGED=$(echo "$VERIFY_JSON" | jq -r '.merged // false')
  if [[ "$VERIFY_MERGED" != "true" ]]; then
    error "Merge API call returned but PR #$PR_NUMBER is not merged"
  fi
fi

success "PR #$PR_NUMBER merged successfully"
fi


# Post-merge issue bookkeeping and stacked-child reconciliation are the
# daemon's (#14905, cutover of #14900): the per-workspace merge-observation
# tick runs the partial-increment reset (#3667), Champion's AC gate / close
# check, the branch-derived close (#12615) and the closed-issue strip (#6199),
# then the stacked-child restack (#3747) -- for this merge and for merges made
# outside this script alike. With no daemon visiting this workspace nothing
# observes the merge, and `_post_merge_follow_up` runs the three issue passes
# here (#15714). The script also owns what must happen BEFORE the merge or
# BEFORE a ref is deleted (the stacked-children guard and parent pin, the
# partial-increment close-conflict guard, `retarget-children` below), and the
# cleared-blocker advisory (#9102, #10150).
_post_merge_follow_up || true

# Close-triggered loom:blocked re-check (#9102). Same confirmed-merge choke
# point, same scope as before the cutover (#10150).
# Best-effort — never fails the merge. See the function's own header above.
_notify_cleared_blockers || true

# NOTE: Full label cleanup on linked issues remains intentionally skipped for
# the `Closes #N` / `Fixes #N` / `Resolves #N` auto-close case — MOST labels
# on a closed issue are harmless, since every queue-driving agent filters on
# open state. See: https://github.com/2AMLogic/loom/issues/2838
#
# EXCEPTIONS (#3667 partial-increment reset: loom:building -> loom:issue on a
# still-open `Part of #N` issue; #6199 strip of loom:building / loom:issue from
# an issue THIS merge closed): both are now performed by the daemon's
# merge-observation pass, not by this script. #2838's core reasoning — "don't
# bother cleaning up labels on close" — still holds for every other label, and
# for issues closed by means other than a merge.
#
# NOTE: This script does NOT close linked issues. Issue auto-close is GitHub's
# responsibility — GitHub's PR parser closes issues referenced via `Closes #N`,
# `Fixes #N`, `Resolves #N` (and the case/tense variants) on merge. The daemon's
# merge-observation pass carries Champion's former "Verify Issue Auto-Close"
# step (out-of-band AC gate, negated-reference reopen, belt-and-suspenders
# close). If you are debugging why an unintended issue was closed, look at the
# PR body and the daemon's merge-observation log, not at this script. See:
# https://github.com/2AMLogic/loom/issues/3267

# Delete remote branch (skip if forge auto-deletes on merge)
DELETE_BRANCH_ON_MERGE=$(forge_check_auto_delete "$REPO_NWO" "$GH")
if [[ "$DELETE_BRANCH_ON_MERGE" == "true" ]]; then
  info "Skipping remote branch deletion (auto-delete is enabled)"
else
  # #9372: a bare ref delete makes GitHub CLOSE (unrecoverably) every open PR
  # based on this branch. Retarget open stacked children onto this PR's base
  # first; keep the branch on ANY uncertainty. Only exit 0 authorizes the delete
  # (a binary predating the verb exits 2 => keep). Independent of the #9259
  # reconcile defer and of --allow-stacked-children. GitHub-only: the verb
  # drives `gh pr list/edit`, so on FORGE_TYPE=gitea (the same test
  # forge_delete_branch dispatches on) it is skipped and the delete below runs
  # exactly as before #9372; otherwise a Gitea merge would consult a same-named
  # GitHub repo, or keep every branch when none exists.
  _RC_RC=0; _RC_OUT=""; [[ "${FORGE_TYPE:-}" == "gitea" ]] || _RC_OUT="$("${LOOM_DAEMON_BIN:-loom-daemon}" merge-pr retarget-children --repo "$REPO_NWO" --parent-branch "$PR_BRANCH" --base "$(echo "$PR_JSON" | jq -r '.base.ref // empty' 2>/dev/null)" --script-dir "$SCRIPT_DIR" 2>/dev/null)" || _RC_RC=$?
  while IFS=$'\t' read -r _RC_LVL _RC_MSG; do
    case "$_RC_LVL" in INFO) info "$_RC_MSG" ;; WARNING) warning "$_RC_MSG" ;; esac
  done <<< "$_RC_OUT"
  if [[ $_RC_RC -ne 0 ]]; then
    warning "Skipping remote branch deletion of '$PR_BRANCH' (stacked-child safety, #9372; retarget-children exit $_RC_RC)"
  else
    info "Deleting remote branch: $PR_BRANCH"
    forge_delete_branch "$REPO_NWO" "$PR_BRANCH" && \
      success "Remote branch '$PR_BRANCH' deleted" || \
      warning "Could not delete remote branch '$PR_BRANCH' (may already be deleted)"
  fi
  unset _RC_OUT _RC_RC _RC_LVL _RC_MSG
fi

# Cleanup worktree if requested.
#
# Ownership model (see issue #3334): Loom owns worktrees it created under
# .loom/worktrees/ (marked with a .loom-managed sentinel file by worktree.sh
# or pr-worktree.sh). Any worktree lacking the sentinel is treated as
# user-owned and is never removed by this script. Operators can also set
# LOOM_PRESERVE_WORKTREE=1 in the script's environment to skip its inline cleanup.
#
# Two worktree-path conventions are recognized:
#   - .loom/worktrees/issue-<N>/  (Loom-issue branches: feature/issue-<N>;
#     the Builder's worktree)
#   - .loom/worktrees/pr-<N>/     (external-fork / ad-hoc branches, #3358;
#     OR a Judge/Doctor review worktree for an ordinary feature/issue-<N>
#     branch created via pr-worktree.sh when no builder issue-<N> worktree
#     was present at review time, #6264)
#
# A pr-<N> worktree of the LATTER shape can exist ALONGSIDE an issue-<N>
# worktree for the same PR (the builder worktree is created/reused after the
# Judge's pr-<N> review worktree, or vice versa) — the merge-time cleanup
# below checks for both when PR_BRANCH matches feature/issue-<N>, not just
# the issue-<N> path (#6264: previously only the external-fork branch ever
# considered a pr-<N> path, so a co-existing Judge review worktree on an
# ordinary issue branch was never cleaned up and survived the merge).
#
# Branch-to-issue regex is the strict `^feature/issue-([0-9]+)$` pattern so
# branches like `release-1` or `fix-bug-42` correctly classify as PR-style
# (not issue-style) and clean up the right worktree.
# Post-merge worktree/branch cleanup, ported to Rust (#8191 orchestrator slice
# 1; docs/migration/merge-pr-orchestrator-port.md): `loom-daemon merge-pr
# post-merge-cleanup` names the targets (cleanup-paths), makes the
# remove-vs-preserve decision (worktree-preserve, discovered-worktree), runs
# the primary/sentinel/uncommitted-work guards (remove-gate, dirty-guard), does
# the removal (worktree-teardown) and its ledger entry, deletes the local branch
# (delete-branch) and reclaims a redirected cargo target dir — in that order, in
# one process, instead of this script sequencing nine verbs through `$(...)`
# captures. What stays HERE is what is shared with Gitea or other callers: the
# forge reads and `branch_has_landed`. The verb is LAZY about them — it prints
# `LOOM-NEED close-targets|issue-state <N>|landed` and exits 3 having done
# nothing, and is called again with the fact (`--close-targets`,
# `--issue-state`, `--landed-result`). Every fact is demanded before the first
# mutation, so the retry is replay-safe. One input it does not ask for is the
# merge instant (`--merged-at`, #15959): the orchestrator dates a convention
# worktree's `.loom-managed` sentinel against it, and a worktree some later
# Builder created at the same path AFTER this merge is not this PR's, however
# landed the branch reads. The forge's post-merge read carries it (`VERIFY_JSON`
# below); a binary predating the flag keeps the cleanup it had.
#
# Fails CLOSED toward removing nothing: a verb that did not run (missing or
# older binary, any exit but 0/3) removes no worktree and deletes no branch. The
# merge already succeeded, and a skipped cleanup is recoverable (`loom-clean`,
# the daemon's reaper, `worktree.sh remove`). Output is `LEVEL<TAB>message`
# records replayed through this script's own logging; `PLAIN` is a bare `echo`
# (a remediation command an operator pastes) and `CD` leaves a removed cwd.
_post_merge_cleanup() {
  local bin="${LOOM_DAEMON_SELF_BIN:-${LOOM_DAEMON_BIN:-loom-daemon}}"
  local base=(merge-pr post-merge-cleanup --repo-root "$REPO_ROOT" --pr "$PR_NUMBER" --branch "$PR_BRANCH" --head-sha "${PR_HEAD_SHA:-}")
  [[ -z "${DEFAULT_BRANCH_NAME:-}" ]] || base+=(--default-branch "$DEFAULT_BRANCH_NAME")
  [[ "$CLEANUP_WORKTREE" == "true" ]] || base+=(--no-cleanup-worktree)
  [[ "${CLEANUP_PRIMARY_CHECKOUT:-true}" == "true" ]] || base+=(--no-cleanup-primary)
  [[ "${LOOM_PRESERVE_WORKTREE:-0}" != "1" ]] || base+=(--preserve-env)
  [[ -z "$WORKTREE_PATH_OVERRIDE" ]] || base+=(--worktree-path "$WORKTREE_PATH_OVERRIDE")
  [[ "${REMOVE_IGNORED:-false}" != "true" ]] || base+=(--remove-ignored)
  # #15959: the merge instant arms the orchestrator's created-after-merge
  # gate. Optional by capability probe, not by a version floor: an older
  # binary rejects the unknown flag, and this verb fails closed (removes
  # nothing) — so only a binary that lists the flag is given it.
  local merged_at=""
  merged_at="${MERGED_AT:-$(echo "${VERIFY_JSON:-{\}}" | jq -r '.merged_at // empty' 2>/dev/null || true)}"
  if [[ -n "$merged_at" && "$("$bin" merge-pr post-merge-cleanup --help 2>/dev/null)" == *"--merged-at"* ]]; then
    base+=(--merged-at "$merged_at")
  fi
  local facts=() out="" rc=0 level text need
  for _ in 1 2 3 4; do
    rc=0; out="$("$bin" "${base[@]}" ${facts[@]+"${facts[@]}"})" || rc=$?
    [[ $rc -eq 3 && "$out" == "LOOM-NEED "* ]] || break
    need="${out#LOOM-NEED }"
    case "$need" in
      close-targets) facts+=(--close-targets "$(forge_pr_close_targets "$PR_NUMBER" "$GH" 2>/dev/null || true)") ;;
      "issue-state "*) facts+=(--issue-state "$(forge_get_issue_state "$REPO_NWO" "${need#issue-state }" "$GH" 2>/dev/null || true)") ;;
      landed)
        if branch_has_landed "$PR_BRANCH" "${DEFAULT_BRANCH_NAME:-}" "${PR_HEAD_SHA:-}"; then facts+=(--landed-result landed); else facts+=(--landed-result not-landed); fi
        facts+=(--landed-verdict "${BRANCH_LANDED_VERDICT:-}" --landed-evidence "${BRANCH_LANDED_EVIDENCE:-}") ;;
      *) rc=2; break ;;
    esac
  done
  # Exit 0 without the terminator is a stale or muted binary, not a clean run.
  [[ $rc -ne 0 || "${out##*$'\n'}" == "LOOM-POST-MERGE-CLEANUP DONE" ]] || rc=4
  if [[ $rc -ne 0 ]]; then
    warning "Post-merge worktree cleanup for PR #$PR_NUMBER did not run — '$bin merge-pr post-merge-cleanup' exited $rc without finishing (no LOOM-POST-MERGE-CLEANUP DONE terminator; a loom-daemon predating #8191's orchestrator slice has no such verb). Nothing is removed and no local branch is deleted rather than guessed — the merge itself already succeeded and is unaffected. Clean up by hand: ${SCRIPT_DIR:-.loom/scripts}/worktree.sh remove <issue>, or loom-clean; then roll this host's loom-daemon to a build that has 'merge-pr post-merge-cleanup' (see .loom/docs/release-cadence.md) or pin LOOM_DAEMON_BIN to one."
    return 0
  fi
  while IFS=$'\t' read -r level text; do
    [[ -n "$level" ]] || continue
    case "$level" in
      SUCCESS) success "$text" ;;
      WARNING) warning "$text" ;;
      PLAIN) echo "$text" ;;
      CD) cd "$text" 2>/dev/null || true ;;
      LOOM-POST-MERGE-CLEANUP*) ;;
      *) info "$text" ;;
    esac
  done <<<"$out"
}
# Cutover (#14905, #14900/#14904): the daemon's merge-observation pass replays
# this very orchestrator (`post_merge_cleanup::run`, same gates, same order) for
# the DEFAULT managed targets of ANY observed merge -- issue and Judge `pr-<N>`
# worktrees, a branch-discovered Loom-managed worktree, their local branch and
# per-worktree target dir. So, while a loom-daemon that watches this
# workspace is running, the default call is retired here. What the daemon
# deliberately cannot supply stays in the script: an external merge conveys no
# authorization to remove a user-named path, so an explicit `--worktree-path`
# (and `--remove-ignored`, which only modifies it) is still honored inline.
# A bare `--no-cleanup-worktree` is NOT something the daemon can see; see the
# PR for #14905 (known gap, unchanged from the overlap release).
# The daemon pass is GitHub-only (it reads through `GhForge`; on another forge
# the pass stays idle), so on a non-GitHub forge (Gitea) the default cleanup
# has no replacement and stays inline. The same holds on GitHub when no
# loom-daemon watches this workspace (#15714): `_post_merge_follow_up` recorded
# that in DAEMON_FOLLOWS_UP (unset reads as "not the daemon's"), and the
# inline call honors --no-cleanup-worktree and --no-cleanup-primary as it did
# before the cutover.
if [[ "${FORGE_TYPE:-github}" != "github" || -n "$WORKTREE_PATH_OVERRIDE" || "${REMOVE_IGNORED:-false}" == "true" || "${DAEMON_FOLLOWS_UP:-false}" != "true" ]]; then
  _post_merge_cleanup
elif [[ "$CLEANUP_WORKTREE" == "true" ]]; then
  info "Worktree/branch cleanup is handled by the daemon's merge-observation pass (#14905); pass --worktree-path <dir> to clean a specific path now."
fi

success "Done"
