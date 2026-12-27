#!/usr/bin/env bash
# sweep-lease-fence.sh - Sweep-side lease fencing check, run immediately
# before push / PR-open (Issue #6309, Phase 3 of Epic #6165: "give the forge
# claim a liveness dimension").
#
# ## Why this exists
#
# Epic #6165's Phase 1 (#6179/#6180) writes and renews a
# `<!-- loom:lease host=<host> sweep=<sweep-id> -->` marker comment for the
# life of a sweep (`defaults/docs/lease-record.md`,
# `defaults/docs/lease-renewal.md`). Phase 2 (#6286/#6287/#6288) made the
# DAEMON's reclamation path consult that lease's forge-assigned `updated_at`
# before reclaiming a peer's claim (`loom-daemon/src/claim_reconciliation.rs`
# — `lease_is_fresh` / `fetch_freshest_lease_updated_at`).
#
# Phase 3 (this script) is the sweep's OWN, symmetric check: fencing, not
# reclamation. A sweep about to do the one irreversible, externally-visible
# action -- push a branch / open a PR -- first confirms, against the forge's
# own clock, that its lease is still the one in force for the issue it is
# about to act on. This does not prevent an acquisition race (#4028) -- it
# stops an overlap from *costing* anything by capping waste at one build
# rather than N.
#
# **The sweep checks its own lease -- never the daemon.** Same rationale as
# Phase 1's renewal: role agents run as transient scopes that routinely
# outlive the daemon that spawned them (#6129), so only the sweep itself, at
# the moment of action, knows whether it is still the intended owner.
#
# ## What this checks
#
# Reads the FRESHEST comment on the target issue whose body starts with the
# lease marker (mirroring `loom-daemon`'s
# `claim_reconciliation::forge::fetch_freshest_lease_updated_at` /
# `sweep_registry::guards::read_lease_comments` read path -- REST comments
# endpoint, `--paginate`, NDJSON output to survive Issue #4637's per-page
# `--jq` re-invocation), then confirms BOTH:
#
#   1. FRESH: `now - updated_at <= ttl_minutes` (default 15, the same TTL
#      Phase 2 uses -- `LEASE_TTL_MINUTES_ENV` in claim_reconciliation.rs --
#      overridable here via `--ttl-minutes` or `LOOM_LEASE_TTL_MINUTES`).
#   2. OWNED: the freshest lease's `host=` field equals this sweep's own
#      host identity (no other host's lease has superseded this one via a
#      reclaim or a race). With the optional `--sweep-id ID` (Issue
#      #15043), "own" additionally requires the lease's `sweep=` to equal
#      `ID` -- a shared worker runs several dispatches under one `host=`,
#      which host-only matching cannot tell apart; callers that omit the
#      flag (or pass an empty ID) keep the host-only predicate and
#      messages unchanged.
#
# On failure of EITHER condition, `check` exits non-zero (distinct codes for
# each failure reason, see below) and logs which condition failed plus the
# observed lease state, so a post-incident read can tell "expired" apart
# from "superseded by another host". It does NOT attempt to clean up or
# contest the peer's claim -- the label/claim is left alone; that is out of
# scope for this phase.
#
# ## Yielded leases are excluded from "freshest" (Issue #6485)
#
# A lease comment whose own `(host, sweep)` pair has a LATER
# `<!-- loom:lease-yield host=... sweep=... earliest_host=... -->` comment on
# the same issue (Issue #6287's claim-then-verify-order tie-break standdown)
# is never eligible to be picked as "the freshest lease" -- it is dropped
# from the candidate pool entirely before the freshest-by-`updated_at`
# selection runs. Without this, a stood-down dispatcher whose renewal loop
# keeps PATCHing its own (abandoned) lease record -- or, per #6485's own
# incident, ANOTHER host's renewal loop that mistakenly targets it under
# "newest wins" (see `sweep-lease-renew.sh`) -- can look artificially
# fresher than the tie-break WINNER's own, correctly-owned, but less
# frequently renewed lease, fencing the winner out of its own push/PR-open.
# This is matched by exact `(host, sweep)` pair, not by host alone, so a
# host that legitimately re-claims the SAME issue later (a brand new lease
# comment, a different `sweep=`) is never excluded by an unrelated, older
# yield from a past claim episode on that same host. A genuinely abandoned
# lease that was never yielded (no `loom:lease-yield` record at all) is
# NEVER excluded by this rule -- it still ages out purely via the ordinary
# TTL-based path below (EXPIRED aborts only when it is THIS sweep's own
# host's lease; an expired lease owned by a different host now PASSes as
# stale, no-longer-live evidence instead, Issue #6783), so this does not
# weaken TTL-based reclamation.
#
# On success (or when there is simply no evidence to fence against -- see
# "Fail-open cases" below), `check` exits 0 and the caller proceeds exactly
# as it would have before this script existed.
#
# ## Where this is wired in
#
# `defaults/.claude/commands/loom/sweep.md`'s Builder phase, immediately
# before `git push` + `./.loom/scripts/create-pr.sh` (see "Creating the PR"
# in `defaults/roles/builder-pr.md`). Meaningful for BOTH dispatch paths
# since #6320: a daemon-dispatched sweep's lease is written at dispatch
# (Step 1a's self-claim signal, #6179), and an in-session sweep (manual
# `/loom:sweep`, GH Actions cron, `--no-daemon`) publishes its own at
# pre-flight Step 1b (`sweep-lease-publish.sh`). Only a run that predates
# those writers -- or one whose lease write failed -- has nothing to fence
# against, and this check fails open for it (see "Fail-open cases").
#
# ## Fail-open cases (never block on unverifiable evidence)
#
# Per `defaults/docs/lease-record.md`'s own reader contract, the ABSENCE of a
# lease record is "no evidence", never "not fresh" -- and every other forge
# probe in this lease subsystem (`fetch_freshest_lease_updated_at`,
# `read_lease_comments`) fails open on a `gh`/network error rather than
# blocking. This script mirrors that posture exactly:
#
#   - No lease comment found at all on the issue -> PASS (exit 0).
#   - The freshest lease comment fails to parse (malformed marker) -> PASS.
#   - The `gh api` call itself fails (network, rate limit, auth) -> PASS.
#   - The freshest lease comment is EXPIRED (older than ttl-minutes) AND
#     is not this sweep's own (a host OTHER THAN this sweep's own, or --
#     with `--sweep-id` -- another dispatch on this same host) -> PASS
#     (Issue #6783, see below).
#   - The freshest lease comment is EXPIRED and IS this sweep's own, but this
#     host's renewal loop for that exact (host, sweep) is alive and reporting
#     that it could not renew (a forge write outage) -> PASS with a WARN
#     (Issue #16969, see "Write-outage tolerance" below).
#
# Only a lease that is either (a) expired AND owned by THIS sweep's own host
# while no live renewer reports an outage for it, or (b) fresh but held by a
# DIFFERENT host, causes an abort. With
# `--sweep-id` (Issue #15043) "owned by this sweep" means the (host,
# sweep) pair: an expired or fresh lease of a same-host peer dispatch is
# then an abandoned/superseded PEER's, never "own". This is
# deliberate: a false abort (blocking a legitimately-owned sweep on a
# transient `gh` hiccup, or on a dead peer's abandoned record) is a strictly
# worse failure mode here than an occasional missed fence -- the fence is a
# cost-bounding backstop for a rare race, not a correctness-critical lock.
#
# ### Expired lease, different host (Issue #6783)
#
# Prior to #6783, ANY expired freshest lease -- regardless of which host
# wrote it -- aborted with exit `3` (EXPIRED). But EXPIRED is an abort, not a
# pass: if the lease's own sweep died without ever renewing OR yielding it,
# the record never stops being the freshest lease comment on the issue (it is
# never superseded unless a successor sweep writes a lease of its own), so it
# permanently fenced out every future dispatch -- observed on issue #6694 /
# PR #6773, where a dead sweep's lease from a different, dead host blocked a
# legitimate successor with zero live competitors.
#
# An expired lease is, by definition, not evidence of a LIVE peer -- it is
# exactly the state `loom-daemon`'s own `claim_reconciliation.rs` treats as
# reclaimable, and closer to "no evidence" (per this doc's own reader
# contract, `defaults/docs/lease-record.md`) than to "a peer owns this". So:
#
#   - Expired AND owned by THIS sweep's own host -> still ABORT (exit `3`).
#     A sweep whose own renewal loop died should not trust its own claim --
#     it may have been legitimately reclaimed out from under it.
#   - Expired AND owned by a DIFFERENT host -> now PASS (exit `0`). Nobody
#     live holds the claim; the abandoned record is no longer treated as
#     fencing evidence.
#
# With `--sweep-id` (Issue #15043) "own" in both bullets means the (host,
# sweep) pair: an expired same-host lease from a DIFFERENT dispatch of this
# shared host is an abandoned peer's record and PASSes, exactly as a
# different host's does -- the pre-#15043 host-only comparison read it as
# "own" and aborted exit `3` forever.
#
# Exit `4` (SUPERSEDED -- a different, FRESH lease from a live peer) is
# unaffected by this change: that case still means a live peer genuinely
# holds the claim, and aborting there remains unambiguously correct. With
# `--sweep-id`, a FRESH lease from a same-host peer dispatch is also exit
# `4` (#15043): a live co-tenant genuinely holds the claim, and host-only
# matching would have let this sweep push into it.
#
# ## Write-outage tolerance: a live renewer that cannot write (Issue #16969)
#
# An expired OWN lease means "this sweep's renewal loop died" only when the
# loop is in fact gone. During a forge write outage -- an exhausted
# installation REST quota refusing every PATCH for longer than the TTL, as in
# the incidents #16969 recorded -- the loop stays up, logs each refused cycle
# and keeps going, yet the lease comment's `updated_at` ages past the TTL all
# the same, and this fence aborted a live step's completed work at its last
# step before the push.
#
# `sweep-lease-renew.sh start` therefore refreshes one local heartbeat file
# per cycle, saying when the cycle ran and whether it renewed the lease:
#
#   <LOOM_LEASE_RENEW_STATE_DIR or ~/.loom/lease-renew>/heartbeat/
#     issue-<N>-<sha256("<host>|<sweep>")[:16]>.heartbeat
#     cycle_at=<epoch> interval=<secs> renewal=<ok|failed> detail=<token>
#
# When the freshest lease is EXPIRED and this sweep's own, `check` reads the
# heartbeat of THAT lease's (host, sweep) -- the key its own renewer writes
# under -- and PASSes (exit `0`) with a `WARN:` line instead of aborting when
# BOTH hold: the heartbeat was written within two renew intervals, and its
# cycle did not renew the lease (`renewal=failed`: `renew-once` failed, or
# the cycle skipped its PATCH because the issue state was unreadable). A
# missing, stale, unreadable or `ok` heartbeat keeps the EXPIRED abort, so a
# dead owner is caught exactly as before -- and so is a sweep whose loop was
# started with no --host/--sweep-id pair ("newest wins"), which writes none.
# Nothing else changes: a lease this sweep does not own never consults a
# heartbeat, exit `4` and the branch leg are untouched, and no forge call is
# added. The heartbeat costs nothing to read here and is the one signal the
# forge itself cannot carry: a write outage is exactly when nothing can be
# written to it.
#
# This is fail-open with eyes open. The lease IS stale on the forge's clock,
# so a peer whose own writes the outage does not block can still reclaim the
# claim under Phase 2 while this sweep proceeds; that is the accepted
# trade-off against discarding every live step's work for the length of an
# outage. And the heartbeat is local to a host: a fence that cannot see the
# host's filesystem (a session container) finds none and aborts as before.
#
# ## Branch-collision hard stop (Issue #9453 Phase 4, #10027)
#
# `check` also answers a SECOND, independent question: does the branch the
# caller is about to push (`--branch`, default `feature/issue-<N>`) already
# exist on `origin`? This is the #9447 incident's other failure mode -- a
# worker that found the branch already pushed by a racing claimant, and
# improvised a SUFFIX branch (`feature/issue-9447-install-merge`) rather than
# stopping, opening a second, competing PR. There is no scripted fallback
# here: a collision is always a hard abort, never a rename-and-push.
#
# The check delegates to `loom-daemon forge check-branch <issue> [--branch
# B]` (`loom-daemon/src/forge_check_branch.rs`) -- a single `git ls-remote`,
# zero forge-API calls. Its own exit contract is `0` = branch exists, `1` =
# verified absent, `5` = the probe itself failed (fail CLOSED, not a verified
# absence). Unlike the lease checks above, which fail OPEN on an unreadable
# answer, this leg fails CLOSED: an unverifiable BRANCH question is cheap to
# check by hand and expensive to get wrong (a second competing PR), while an
# unverifiable LEASE comment is common (predates the lease feature, a
# transient `gh` hiccup) and blocking on it would strand legitimate sweeps.
#
# A dead PR's preserved head is NOT a collision (#10027, #16198). The harm is
# a second, *competing* PR, which a branch whose only PRs are dead cannot
# produce -- yet such a branch is often deliberately kept on `origin` (a
# closed-unmerged one holds the only copy of something; a merged one is left
# behind when auto-delete-head-branches is off), which used to make every
# fence on its issue exit 5 forever. So on an existing branch the check is
# asked with `--closed-pr-head`: the daemon exits `6` instead of `0` only on
# POSITIVE evidence -- the tip is exactly the head of a PR closed without
# merging (#10027), or of a PR MERGED whose head it has proven an ancestor of
# the default branch with `git merge-base --is-ancestor` (#16198: a squash or
# rebase merge leaves the head OFF the default branch, and a push over that
# tip would still need a force) -- no open PR heads the branch, AND the issue
# has no open linked PR on any branch (`forge check-open-pr`'s own union,
# asked in-process). Everything short of that stays a collision: a racing
# claimant's fresh push (no PR at all yet), an open PR, a tip moved past the
# PR head, an ancestry check that could not be answered, an unreachable forge.
# The two shapes share exit `6` on purpose: this fence only needs "not a
# competing PR"; the daemon's stderr (`CLOSED_PR_HEAD:` / `MERGED_PR_HEAD:`)
# tells them apart for the caller. Builders should pass `--branch` with the
# branch they will actually push, so the question is about that branch.
#
# A `loom-daemon` that cannot answer at all -- missing binary (126/127), or a
# usage error (2: clap's "unrecognized subcommand"/"unexpected argument" from
# a binary predating `check-branch --branch --closed-pr-head`, or the
# daemon's own refusal of an unsafe `--branch` name) -- exits `6`
# BRANCH_PROBE_UNAVAILABLE, not `5`: that is a fleet-version (or invocation)
# problem to fix, not a branch on `origin` to investigate.
# Rollout compatibility: when the probed branch is the default
# `feature/issue-<N>` (always a safe name, so a usage error can only mean an
# older daemon), a usage error is first retried as the pre-#10027
# `forge check-branch <N>` -- the old existence question, without the
# closed-head exemption -- so a host whose daemon has not rolled yet keeps
# its old fail-closed behaviour instead of refusing every push.
#
# Before asking the daemon, the check first looks at THIS worktree's own
# push-tracking state: if the current branch's upstream is already
# `origin/<branch>` (this exact worktree already ran `git push -u` for it --
# e.g. a resumed session pushing a follow-up commit within the same claim),
# the branch's existence on `origin` is expected and is NOT a collision --
# this claim created it. Only a branch this worktree has never itself pushed
# counts as foreign.
#
# The branch leg NEVER suppresses the lease legs (#10027): both always run,
# both verdicts are printed (plus a final `VERDICT:` line), and only then
# does `check` exit, with the precedence given under "Exit codes" below.
#
# ## Native fence (#17630)
#
# When the binary `loom_select_lease_bin` selected serves `lease fence`,
# `check` execs it unchanged and nothing below this header runs: the Rust
# verb (loom-daemon/src/cli/lease_fence.rs) owns the whole decision under
# this script's contract -- the exit codes, the diagnostics and the final
# `VERDICT:` line. The shell fence that follows is the compatibility path
# for a checkout with no compatible binary; the comment at the exec names
# the condition for deleting it.
#
# ## Commands
#
#   sweep-lease-fence.sh check <issue> [--branch B] [--host HOST] [--ttl-minutes N] [--sweep-id ID]
#     Perform the fencing check for <issue>. --branch names the branch about
#     to be pushed (default `feature/issue-<issue>`; validated by the daemon,
#     `loom-daemon/src/refname.rs`). --host defaults to the PUBLISHED
#     form of this host's own identity (Issue #6322): the opaque id
#     (`opaque_host_id`, mirroring `sweep_registry::opaque_host_id` byte for
#     byte) of the raw identity `sweep_registry::host_identity()` resolves
#     (`LOOM_LEASE_HOST_ID` env > `LOOM_HOST_ID` env > `$HOSTNAME` > the
#     `hostname` binary > `unknown-host`) -- unless `LOOM_LEASE_PUBLISH_HOSTNAME` opts into raw
#     publishing, in which case the raw identity is used directly, matching
#     `write_lease_comment`'s own opt-in. An explicit --host is used verbatim
#     (no transform applied) -- it is the caller's job to pass whatever value
#     was actually published. --ttl-minutes defaults to
#     `LOOM_LEASE_TTL_MINUTES` or 15 (Phase 2's default,
#     `DEFAULT_LEASE_TTL_MINUTES` in claim_reconciliation.rs). --sweep-id
#     (Issue #15043) optionally narrows the OWNED predicate: with it, "own
#     lease" additionally requires the lease's `sweep=` to equal ID, so two
#     dispatches sharing one host= (a shared worker running several sweeps)
#     are told apart. An EMPTY --sweep-id is treated as omitted (host-only),
#     never as "match nothing"; callers without a dispatch id (a manual /
#     `--no-daemon` run) simply omit the flag.
#
#     Exit codes (precedence when several apply: 5, then 3/4, then 6, then 0;
#     the lease and branch verdicts are both printed regardless):
#       0  PASS -- proceed with push / PR-open. Covers: fresh lease owned by
#          this host; no lease comment found; a lease comment that failed to
#          parse; a `gh` fetch failure; or an EXPIRED lease owned by a
#          DIFFERENT host (all fail-open, see above and Issue #6783) -- AND
#          the branch is absent, this worktree's own push, or a dead PR's
#          preserved head -- closed without merging (#10027), or merged with
#          its head on the default branch (#16198). Also an EXPIRED lease
#          owned by THIS sweep whose live renewer reports it could not renew
#          (Issue #16969): a PASS with a `WARN:` line, not a silent one.
#       1  Usage error (bad issue number, unknown flag, non-numeric
#          --ttl-minutes).
#       3  ABORT: EXPIRED -- the freshest lease comment is older than
#          ttl-minutes AND belongs to THIS sweep's own host (Issue #6783: an
#          expired lease owned by a different host now PASSes instead, see
#          above; with --sweep-id, "own" means the (host, sweep) pair, Issue
#          #15043 -- an expired same-host PEER lease PASSes as abandoned) --
#          UNLESS this host's renewal loop for that (host, sweep) reports a
#          fresh cycle that could not renew, which is exit `0` with a WARN
#          instead (Issue #16969, see "Write-outage tolerance" below).
#       4  ABORT: SUPERSEDED -- the freshest lease comment is still FRESH but
#          its host= differs from this sweep's own host (with --sweep-id, a
#          fresh lease of a same-host peer dispatch too, Issue #15043).
#       5  ABORT: BRANCH_COLLISION -- the branch already exists on `origin`,
#          this worktree never pushed it, and it is not a dead PR's preserved
#          head with no open PR (Issue #9453 Phase 4, #10027, #16198; see
#          "Branch-collision hard stop" above). Also the fail-closed answer
#          when the branch probe itself failed. Takes precedence over 0/3/4/6.
#          NEVER retry with a suffix branch -- adopt the existing branch (if
#          it is genuinely this claim's own from an earlier session) via
#          `create-pr.sh`'s adopt-first path, or stand down.
#       6  ABORT: BRANCH_PROBE_UNAVAILABLE -- `loom-daemon` is missing, too
#          old to answer `forge check-branch --branch --closed-pr-head`, or
#          refused the --branch name (its exit 2, or 126/127). Do not push;
#          upgrade the daemon / fix the name (#10027).
#
# Usage:
#   .loom/scripts/sweep-lease-fence.sh check 6309
#   .loom/scripts/sweep-lease-fence.sh check 6309 --host studio-host --ttl-minutes 15
#   .loom/scripts/sweep-lease-fence.sh check 6309 --branch "$(git rev-parse --abbrev-ref HEAD)"
#   .loom/scripts/sweep-lease-fence.sh check 6309 --sweep-id "$LOOM_SWEEP_ID"   # #15043

set -euo pipefail

# #14488: one binary for the whole lease chain (see loom_select_lease_bin).
# Fail-open: a tree without the locator keeps `${LOOM_DAEMON_BIN:-loom-daemon}`.
# shellcheck source=lib/locate-daemon-bin.sh
_lease_lib="$(dirname "${BASH_SOURCE[0]}")/lib/locate-daemon-bin.sh"
LEASE_READ_API=(gh api)
if [[ -r "$_lease_lib" ]]; then
    source "$_lease_lib" && loom_select_lease_bin "$PWD" && loom_select_lease_read || true
fi
unset _lease_lib

# --- Native fence (#17630) ---------------------------------------------------
# requires-daemon: lease optional   `lease fence --help` is probed on the selected binary; with no binary, or one predating the verb, the shell fence below answers exactly as it did before the verb existed.
# When the binary chosen above serves `lease fence`, this script is only
# its name: the invocation is handed over unchanged and `exec` makes the
# verb's exit status final, so no result -- 1, 3, 4, 5 or 6 -- ever falls
# back to a second fence that could answer differently. The Rust verb owns
# marker parsing, host resolution, the heartbeat read, the branch probe and
# the verdict (loom-daemon/src/cli/lease_fence.rs); no shell fence logic runs
# after the exec. The binary is `$LOOM_DAEMON_BIN` as exported by
# loom_select_lease_bin above; a tree without the locator probes
# `loom-daemon` on PATH.
#
# RETIREMENT CONDITION for the shell fence below (also recorded in
# docs/design/loom-tools-cli-boundary.md §15.1.2): it may be deleted, leaving
# the exec above as a plain stub, only when BOTH hold --
#   1. REQUIRES_DAEMON (loom-daemon/src/install_compat.rs) is at least the
#      first release that ships `lease fence`, so an install cannot pair
#      this script with an older binary; and
#   2. every supported install mode that receives sweep-lease-fence.sh
#      also provisions a fence-capable loom-daemon or loom-tools (a
#      version floor alone does not cover a host with neither).
# Until then a checkout with no compatible binary keeps fencing through
# `gh`, `forge trusted-comments` and `forge check-branch` exactly as before
# (its documented no-binary answers: exit 6 on a branch never pushed, 0 on
# this worktree's own upstream), and the behaviour the fallback implements
# stays tested in test-sweep-lease-fence.sh, its race and convergence
# suites, whose stand-in daemon has no fence verb.
if [[ "${1:-}" == check ]] \
    && "${LOOM_DAEMON_BIN:-loom-daemon}" lease fence --help > /dev/null 2>&1; then
    shift
    exec "${LOOM_DAEMON_BIN:-loom-daemon}" lease fence "$@"
fi

LEASE_MARKER_PREFIX="<!-- loom:lease host="
YIELD_MARKER_PREFIX="<!-- loom:lease-yield host="
DEFAULT_TTL_MINUTES="${LOOM_LEASE_TTL_MINUTES:-15}"

# --- Opaque host id (Issue #6322) -------------------------------------------
# `write_lease_comment` (`loom-daemon/src/sweep_registry/guards.rs`) publishes
# an OPAQUE id for `host=`, not the raw hostname `resolve_host` below
# resolves, so a public forge comment never carries a machine name (which
# commonly embeds a person's name). `opaque_host_id` here is a byte-for-byte
# bash port of `sweep_registry::opaque_host_id` — same salt, same "host-" +
# first 8 lowercase hex chars of sha256(salt+host) shape — so this script's
# own default `--host` resolution matches whatever the daemon actually
# published, and `check`'s OWNED comparison keeps working unmodified.
LEASE_HOST_SALT="loom-lease-host-id-v1:"

# --- sha256 hex digest of stdin, tolerating either common tool -------------
sha256_hex_stdin() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 | awk '{print $1}'
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum | awk '{print $1}'
    else
        return 1
    fi
}

# opaque_host_id <host> -- prints "host-" + the first 8 hex chars of
# sha256(LEASE_HOST_SALT + host), mirroring
# `sweep_registry::opaque_host_id` exactly. Prints nothing and returns
# non-zero if neither `shasum` nor `sha256sum` is available (see
# `lease_publish_raw_hostname`'s caller for the fail-open handling of that
# case -- an extremely rare environment, not expected in practice).
opaque_host_id() {
    local host="$1" hash
    hash="$(printf '%s%s' "$LEASE_HOST_SALT" "$host" | sha256_hex_stdin)" || return 1
    [[ -n "$hash" ]] || return 1
    printf 'host-%s' "${hash:0:8}"
}

# lease_publish_raw_hostname -- true (exit 0) when `LOOM_LEASE_PUBLISH_HOSTNAME`
# opts into publishing the raw hostname, mirroring
# `SweepRegistry::lease_publish_raw_hostname`'s exact truthy-token set and
# env-only precedence (no per-repo config key -- see that function's Rust
# doc comment for why: this script has no access to `loom-daemon`'s own
# config resolution, so env is the only source both sides can agree on).
lease_publish_raw_hostname() {
    case "$(printf '%s' "${LOOM_LEASE_PUBLISH_HOSTNAME:-}" | tr '[:upper:]' '[:lower:]' | xargs)" in
        1 | true | yes | on) return 0 ;;
        *) return 1 ;;
    esac
}

# resolve_published_host -- the host identity this check compares against by
# default (no explicit --host): the opaque id of resolve_host()'s raw value,
# or the raw value itself when lease_publish_raw_hostname opts in. Falls back
# to the raw value if the opaque transform is unavailable (no sha256 tool) --
# a degraded-but-non-blocking outcome consistent with this script's fail-open
# posture (see the fail-open discussion below `resolve_host`).
resolve_published_host() {
    local raw
    raw="$(resolve_host)"
    if lease_publish_raw_hostname; then
        printf '%s' "$raw"
        return 0
    fi
    opaque_host_id "$raw" || printf '%s' "$raw"
}

usage() {
    awk 'NR < 3 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
    exit 1
}

# --- Repo-relative `gh` targeting (mirrors sweep-lease-renew.sh) -----------
# `gh api` has no -R flag (#9552), so the repo goes in the endpoint path.
gh_repo_path() {
    local placeholder='{owner}/{repo}'
    printf '%s' "${LOOM_REPO:-$placeholder}"
}

# --- Host identity, mirroring sweep_registry::host_identity()'s precedence -
# `LOOM_LEASE_HOST_ID` is first, as in `host_identity::lease_host_identity`:
# a dispatcher exports its own lease host id to the session it spawns, so a
# session whose hostname differs (a Codex session container) still names the
# host its lease was published under, not its container. Every value is
# trimmed and a whitespace-only one counts as unset, matching Rust's
# `non_blank` (#13998) -- " " must fall through to the next link, and
# "worker-4 " must hash to the same opaque id as `worker-4`, or the two
# sides of the publish/compare contract disagree on a hand-set variable.
trim() {
    local s="${1-}"
    s="${s#"${s%%[![:space:]]*}"}" # ltrim
    s="${s%"${s##*[![:space:]]}"}" # rtrim
    printf '%s' "$s"
}

resolve_host() {
    local v h
    for v in "${LOOM_LEASE_HOST_ID-}" "${LOOM_HOST_ID-}" "${HOSTNAME-}"; do
        h="$(trim "$v")"
        if [[ -n "$h" ]]; then
            printf '%s' "$h"
            return 0
        fi
    done
    h="$(trim "$(hostname 2>/dev/null || true)")"
    if [[ -n "$h" ]]; then
        printf '%s' "$h"
        return 0
    fi
    printf 'unknown-host'
}

# --- ISO-8601 -> epoch (portable across GNU date and BSD/macOS date, same
# dual-path idiom as check-evaluating-staleness.sh) --------------------------
iso_to_epoch() {
    local ts="$1" out
    out="$(date -u -d "$ts" +%s 2>/dev/null)" && [[ "$out" =~ ^[0-9]+$ ]] && {
        echo "$out"
        return 0
    }
    out="$(date -u -j -f '%Y-%m-%dT%H:%M:%SZ' "$ts" +%s 2>/dev/null)" && [[ "$out" =~ ^[0-9]+$ ]] && {
        echo "$out"
        return 0
    }
    return 1
}

# --- ISO-8601 <- epoch (the same dual-path idiom, reversed) ------------------
# Prints nothing when neither `date` dialect can format the value.
epoch_to_iso() {
    local epoch="$1" out
    out="$(date -u -d "@${epoch}" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null)" || out=""
    [[ -n "$out" ]] || { out="$(date -u -r "$epoch" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null)" || out=""; }
    printf '%s' "$out"
}

# --- Parse `host=`/`sweep=` out of a lease marker's literal first line
# (mirrors SweepRegistry::parse_lease_marker_line in guards.rs). Prints
# "host<TAB>sweep" on success, nothing on a malformed marker. ---------------
parse_lease_marker_line() {
    local first_line="$1" rest host sweep_id
    rest="${first_line#"$LEASE_MARKER_PREFIX"}"
    [[ "$rest" == "$first_line" ]] && return 1 # prefix did not match
    [[ "$rest" == *" -->" ]] || return 1
    rest="${rest% -->}"
    case "$rest" in
        *" sweep="*)
            host="${rest%% sweep=*}"
            sweep_id="${rest#* sweep=}"
            ;;
        *)
            return 1
            ;;
    esac
    [[ -n "$host" && -n "$sweep_id" ]] || return 1
    printf '%s\t%s' "$host" "$sweep_id"
}

# --- Parse `host=`/`sweep=` out of a lease-YIELD marker's literal first line
# (Issue #6485): "host=<H> sweep=<S> earliest_host=<EH> earliest_sweep=<ES>
# -->". The earliest_host/earliest_sweep fields identify who WON the
# tie-break, not who is yielding, so they are parsed off and discarded here.
# Prints "host<TAB>sweep" on success, nothing on a malformed marker.
parse_lease_yield_marker_line() {
    local first_line="$1" rest host sweep_id
    rest="${first_line#"$YIELD_MARKER_PREFIX"}"
    [[ "$rest" == "$first_line" ]] && return 1 # prefix did not match
    case "$rest" in
        *" sweep="*)
            host="${rest%% sweep=*}"
            sweep_id="${rest#* sweep=}"
            sweep_id="${sweep_id%% earliest_host=*}"
            sweep_id="${sweep_id% }"
            ;;
        *)
            return 1
            ;;
    esac
    [[ -n "$host" && -n "$sweep_id" ]] || return 1
    printf '%s\t%s' "$host" "$sweep_id"
}

# --- Lease heartbeat (Issue #16969) -----------------------------------------
# Where `sweep-lease-renew.sh start`'s loop records, once per cycle, that it
# is alive and whether it could renew the lease. Same path and format as that
# writer (no shared library, ADR-0018); test-sweep-lease-renew-lifecycle.sh
# runs the two against each other. Read here, never written.
LEASE_HEARTBEAT_DIR="${LOOM_LEASE_RENEW_STATE_DIR:-${HOME:-/tmp}/.loom/lease-renew}/heartbeat"

lease_heartbeat_path() {
    local hash
    hash="$(printf '%s|%s' "$2" "$3" | sha256_hex_stdin)" || return 1
    [[ -n "$hash" ]] || return 1
    printf '%s/issue-%s-%s.heartbeat' "$LEASE_HEARTBEAT_DIR" "$1" "${hash:0:16}"
}

# lease_outage_heartbeat <issue> <host> <sweep> <now-epoch> -- does a LIVE
# renewer for exactly this (issue, host, sweep) report that it could not renew
# the lease? Prints "<cycle-epoch> <interval-secs> <detail-token>" and returns
# 0 only when the heartbeat was written within two renew intervals of
# <now-epoch> AND its cycle did not renew (`renewal=failed`). Returns 1 for a
# missing, stale, unreadable or `ok` heartbeat, and with no sha256 tool: the
# caller then keeps its EXPIRED abort.
lease_outage_heartbeat() {
    local path line cycle_at="" interval="" renewal="" detail="" age
    path="$(lease_heartbeat_path "$1" "$2" "$3")" || return 1
    [[ -f "$path" && -r "$path" ]] || return 1
    while IFS= read -r line; do
        case "$line" in
            cycle_at=*) cycle_at="${line#cycle_at=}" ;;
            interval=*) interval="${line#interval=}" ;;
            renewal=*) renewal="${line#renewal=}" ;;
            detail=*) detail="${line#detail=}" ;;
        esac
    done < "$path"
    [[ "$renewal" == failed && "$cycle_at" =~ ^[0-9]+$ && "$interval" =~ ^[0-9]+$ ]] || return 1
    ((interval > 0)) || return 1
    age=$(($4 - cycle_at))
    ((age >= 0 && age <= 2 * interval)) || return 1
    printf '%s %s %s' "$cycle_at" "$interval" "$detail"
}

# check_branch_collision <issue> <branch> -- the #9453 Phase 4 hard stop.
# RETURNS (never exits) 0 = not a collision, 5 = BRANCH_COLLISION (incl. a
# failed probe, fail CLOSED), 6 = BRANCH_PROBE_UNAVAILABLE (daemon missing or
# too old, or it refused the --branch name). The caller runs the lease legs
# regardless (#10027). Every decision beyond "which exit code" lives in
# `loom-daemon forge check-branch --closed-pr-head` -- see the header doc's
# "Branch-collision hard stop" -- including which retained heads count as
# dead: a PR closed without merging (#10027) or merged with its head on the
# default branch (#16198). Both answer `6`, so this arm needs no change; the
# daemon's own `CLOSED_PR_HEAD:` / `MERGED_PR_HEAD:` diagnostic is relayed.
check_branch_collision() {
    local issue="$1" branch="$2" out rc
    # This worktree already has push-tracking configured for <branch> -- a
    # prior `git push -u` from THIS exact worktree (e.g. a resumed session
    # pushing a follow-up commit within the same claim). Its existence on
    # origin is then expected, not a foreign collision.
    [[ "$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2> /dev/null || true)" == "origin/${branch}" ]] && return 0
    out="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge check-branch "$issue" --branch "$branch" --closed-pr-head 2>&1)" && rc=0 || rc=$?
    # A loom-daemon predating --branch/--closed-pr-head refuses them (clap exit 2). For the default
    # branch that is the only possible cause, so re-ask the pre-#10027 question (no dead-head
    # exemption, same fail-closed mapping) instead of stalling every push until the daemon rolls.
    [[ "$rc" == 2 && "$branch" == "feature/issue-${issue}" ]] && { out="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge check-branch "$issue" 2>&1)" && rc=0 || rc=$?; }
    case "$rc" in
        1) return 0 ;;
        6) echo "BRANCH OK: ${out}" >&2 && return 0 ;;
        2 | 126 | 127) echo "ABORT: BRANCH_PROBE_UNAVAILABLE -- loom-daemon forge check-branch exited ${rc} (missing binary, a loom-daemon too old for check-branch --branch/--closed-pr-head, or a refused --branch name: ${out}). NOT a branch collision and NOT an all-clear -- do not push; upgrade loom-daemon and re-run (#10027)." >&2 && return 6 ;;
    esac
    echo "ABORT: BRANCH_COLLISION -- remote branch ${branch} may already exist on origin and this worktree has not pushed it (loom-daemon forge check-branch exit ${rc}: ${out}). Aborting BEFORE push/PR-open (Issue #9447, #9453 Phase 4). NEVER create a suffix branch past it (e.g. ${branch}-*) -- if it is genuinely this claim's own branch from an earlier session, adopt it via create-pr.sh's adopt-first path instead; otherwise comment on the issue and stand down." >&2
    return 5
}

cmd_check() {
    local issue="${1:-}"
    shift || true
    [[ "$issue" =~ ^[0-9]+$ ]] || {
        echo "ERROR: check requires a positive integer issue number (got: '${issue:-}')" >&2
        exit 1
    }

    local host="" ttl_minutes="$DEFAULT_TTL_MINUTES" branch="feature/issue-${issue}" sweep_id=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --branch)
                branch="${2:-}"
                shift 2
                ;;
            --host)
                host="${2:-}"
                shift 2
                ;;
            --sweep-id)
                # Issue #15043: optional narrowing of the OWNED predicate to
                # this dispatch's sweep id. An EMPTY value is treated as
                # omitted (host-only), never as "match nothing" -- callers
                # pass "$LOOM_SWEEP_ID" unconditionally guarded only by
                # non-emptiness, and a manual / --no-daemon run has none.
                sweep_id="${2:-}"
                shift 2
                ;;
            --ttl-minutes)
                ttl_minutes="${2:-}"
                shift 2
                ;;
            *)
                echo "ERROR: check: unknown flag '$1'" >&2
                exit 1
                ;;
        esac
    done

    if [[ -z "$host" ]]; then
        # Issue #6322: default resolution must match what was actually
        # PUBLISHED (opaque by default), not the raw hostname -- an explicit
        # --host is a caller-supplied literal and is compared verbatim,
        # unmodified by this transform.
        host="$(resolve_published_host)"
    fi
    if ! [[ "$ttl_minutes" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "ERROR: check: --ttl-minutes must be a non-negative number (got: '$ttl_minutes')" >&2
        exit 1
    fi

    # Issue #9453 Phase 4 / #10027: the branch leg and the lease legs BOTH
    # always run -- a branch answer never suppresses the liveness answer.
    # Precedence: 5, then a lease abort (3/4), then 6, then 0.
    local rc=0 lease_rc=0
    check_branch_collision "$issue" "$branch" || rc=$?
    check_lease "$issue" "$host" "$ttl_minutes" "$sweep_id" || lease_rc=$?
    echo "VERDICT: issue #${issue} branch-exit=${rc} (${branch}) lease-exit=${lease_rc}" >&2
    ((rc == 5 || lease_rc == 0)) && exit "$rc"
    exit "$lease_rc"
}

# check_lease <issue> <host> <ttl_minutes> [sweep_id] -- the lease legs
# (FRESH/OWNED). RETURNS 0 (PASS, incl. every fail-open case), 3 (EXPIRED)
# or 4 (SUPERSEDED); prints its own PASS/ABORT line. See the header doc.
# A non-empty <sweep_id> (Issue #15043) narrows "own lease" to leases whose
# sweep= also matches it; an empty one keeps the host-only predicate.
check_lease() {
    local issue="$1" host="$2" ttl_minutes="$3" sweep_id="${4:-}"
    local repo_path
    repo_path="$(gh_repo_path)"

    # NDJSON, one lease-marker comment per line (id, updated_at, body) --
    # deliberately NOT a `[...]`-wrapped array: `gh api --paginate --jq`
    # re-invokes the `--jq` filter once per response page (#4637), so an
    # array-literal filter would emit `[...][...]` across a multi-page
    # result -- not valid JSON. NDJSON has no wrapper to corrupt.
    # NDJSON of BOTH marker shapes (lease AND lease-yield, Issue #6485) --
    # fetched together in ONE round trip so the yield-exclusion filter below
    # never needs a second `gh api` call.
    local comments_ndjson
    if ! comments_ndjson="$("${LEASE_READ_API[@]}" "repos/${repo_path}/issues/${issue}/comments" \
        --paginate --jq \
        ".[] | select(.body != null and ((.body | startswith(\"${LEASE_MARKER_PREFIX}\")) or (.body | startswith(\"${YIELD_MARKER_PREFIX}\")))) | {updated_at: .updated_at, body: .body, user: {login: .user.login, type: .user.type}, author_association: .author_association}")"; then
        echo "PASS: could not fetch comments for issue #${issue} -- unverifiable, failing open (proceeding with push/PR-open)" >&2
        return 0
    fi
    # #9548: lease/yield markers count only from a TRUSTED author; an outsider's
    # is prose and can neither fence this push nor yield our lease.
    # requires-daemon: forge optional   Without the `trusted-comments` verb the markers are unverifiable, and this fence fails open exactly as it does on an unreadable listing (its documented direction: never block a push on unverifiable evidence).
    comments_ndjson="$(jq -s -c '.' <<< "$comments_ndjson" | "${LOOM_DAEMON_BIN:-loom-daemon}" forge trusted-comments 2> /dev/null | jq -c '.[]')" \
        || { echo "PASS: lease comments on issue #${issue} could not be authenticated (loom-daemon forge trusted-comments unavailable) -- unverifiable, failing open (proceeding with push/PR-open)" >&2; return 0; }

    # Split into lease-marker and lease-yield-marker candidates. Neither jq
    # call goes through `gh --paginate --jq` (that already happened above),
    # so the #4637 per-page re-invocation hazard does not apply here -- each
    # call sees the full, already-concatenated NDJSON as one input.
    local lease_ndjson yield_ndjson
    lease_ndjson="$(jq -c --arg p "$LEASE_MARKER_PREFIX" 'select(.body | startswith($p))' <<< "$comments_ndjson" 2> /dev/null || true)"
    yield_ndjson="$(jq -c --arg p "$YIELD_MARKER_PREFIX" 'select(.body | startswith($p))' <<< "$comments_ndjson" 2> /dev/null || true)"

    if [[ -z "$(printf '%s' "$lease_ndjson" | tr -d '[:space:]')" ]]; then
        echo "PASS: no lease comment found on issue #${issue} (predates the lease feature, a manually-launched sweep, or a lease write that failed) -- no evidence to fence against; proceeding with push/PR-open" >&2
        return 0
    fi

    # Yield-exclusion (Issue #6485): drop any lease comment whose OWN
    # (host, sweep) -- parsed from its own first line -- has a matching
    # `loom:lease-yield` record on this issue. See the "Yielded leases are
    # excluded" section in this script's header comment for why.
    local yield_first_lines=""
    if [[ -n "$(printf '%s' "$yield_ndjson" | tr -d '[:space:]')" ]]; then
        yield_first_lines="$(jq -r '.body | split("\n")[0]' <<< "$yield_ndjson" 2> /dev/null || true)"
    fi

    local filtered_ndjson=""
    while IFS= read -r lease_line; do
        [[ -z "$lease_line" ]] && continue
        local lbody lfirst lparsed lhost lsweep lyielded="0"
        lbody="$(jq -r '.body // empty' <<< "$lease_line" 2> /dev/null || true)"
        [[ -z "$lbody" ]] && continue
        lfirst="${lbody%%$'\n'*}"
        lparsed="$(parse_lease_marker_line "$lfirst" || true)"
        if [[ -n "$lparsed" && -n "$yield_first_lines" ]]; then
            lhost="${lparsed%%$'\t'*}"
            lsweep="${lparsed#*$'\t'}"
            while IFS= read -r yield_first_line; do
                [[ -z "$yield_first_line" ]] && continue
                local yparsed
                yparsed="$(parse_lease_yield_marker_line "$yield_first_line" || true)"
                [[ -z "$yparsed" ]] && continue
                if [[ "${yparsed%%$'\t'*}" == "$lhost" && "${yparsed#*$'\t'}" == "$lsweep" ]]; then
                    lyielded="1"
                    break
                fi
            done <<< "$yield_first_lines"
        fi
        if [[ "$lyielded" == "0" ]]; then
            filtered_ndjson+="${lease_line}"$'\n'
        fi
    done <<< "$lease_ndjson"

    if [[ -z "$(printf '%s' "$filtered_ndjson" | tr -d '[:space:]')" ]]; then
        echo "PASS: every lease comment found on issue #${issue} belongs to a (host, sweep) that has since posted its own loom:lease-yield standdown record for this issue (#6485) -- no non-yielded evidence to fence against; proceeding with push/PR-open" >&2
        return 0
    fi

    # Pick the freshest by `updated_at` among the non-yielded candidates.
    local freshest_json
    freshest_json="$(jq -s -c 'sort_by(.updated_at) | last' <<< "$filtered_ndjson" 2> /dev/null || true)"
    if [[ -z "$freshest_json" || "$freshest_json" == "null" ]]; then
        echo "PASS: lease comments on issue #${issue} failed to parse -- no evidence to fence against; proceeding with push/PR-open" >&2
        return 0
    fi

    local updated_at body first_line
    updated_at="$(jq -r '.updated_at // empty' <<< "$freshest_json" 2>/dev/null || true)"
    body="$(jq -r '.body // empty' <<< "$freshest_json" 2>/dev/null || true)"
    if [[ -z "$updated_at" || -z "$body" ]]; then
        echo "PASS: freshest lease comment on issue #${issue} is missing updated_at/body -- no evidence to fence against; proceeding with push/PR-open" >&2
        return 0
    fi
    first_line="${body%%$'\n'*}"

    local parsed lease_host lease_sweep
    if ! parsed="$(parse_lease_marker_line "$first_line")"; then
        echo "PASS: freshest lease comment on issue #${issue} has a malformed marker ('${first_line}') -- no evidence to fence against; proceeding with push/PR-open" >&2
        return 0
    fi
    lease_host="${parsed%%$'\t'*}"
    lease_sweep="${parsed#*$'\t'}"

    # Ownership predicate (Issue #15043): "own lease" always requires the
    # host to match; with a non-empty --sweep-id it additionally requires
    # the sweep id to match, so two dispatches sharing one host= (a shared
    # worker running several sweeps) are told apart. Without the flag this
    # is exactly the pre-#15043 host-only comparison, and every message
    # below stays byte-identical for that case.
    local owned="0"
    if [[ "$lease_host" == "$host" && ( -z "$sweep_id" || "$lease_sweep" == "$sweep_id" ) ]]; then
        owned="1"
    fi

    local updated_epoch now_epoch
    if ! updated_epoch="$(iso_to_epoch "$updated_at")"; then
        echo "PASS: freshest lease comment on issue #${issue} has an unparseable updated_at ('${updated_at}') -- no evidence to fence against; proceeding with push/PR-open" >&2
        return 0
    fi
    now_epoch="${LOOM_LEASE_FENCE_NOW:-$(date -u +%s)}"

    local age_seconds age_minutes ttl_seconds
    age_seconds=$((now_epoch - updated_epoch))
    ((age_seconds < 0)) && age_seconds=0
    age_minutes="$(awk -v s="$age_seconds" 'BEGIN { printf "%.2f", s / 60 }')"
    ttl_seconds="$(awk -v m="$ttl_minutes" 'BEGIN { printf "%d", m * 60 }')"

    # Issue #16969: an expired lease of THIS sweep means a dead owner only if
    # its renewer is gone. Read once, and only for an expired OWN lease: a
    # peer's lease never consults this host's heartbeats.
    local heartbeat="" cycle_at cycle_interval cycle_detail cycle_when
    if ((age_seconds > ttl_seconds)) && [[ "$owned" == "1" ]]; then
        heartbeat="$(lease_outage_heartbeat "$issue" "$lease_host" "$lease_sweep" "$now_epoch")" || heartbeat=""
    fi

    if ((age_seconds > ttl_seconds)); then
        if [[ "$owned" == "1" ]]; then
            if [[ -n "$heartbeat" ]]; then
                read -r cycle_at cycle_interval cycle_detail <<< "$heartbeat"
                cycle_when="$(epoch_to_iso "$cycle_at")"
                # A live renewer that could not renew: the lease is stale
                # because nothing could be written, not because nobody is
                # left to write it. Fail open, and say so.
                echo "WARN: lease fence for issue #${issue} is PASSING an EXPIRED own lease -- the freshest lease comment (host=${lease_host} sweep=${lease_sweep}) was last renewed at ${updated_at}, age ${age_minutes} min > ttl ${ttl_minutes} min, but this host's renewal loop for that (host, sweep) ran at ${cycle_when:-epoch ${cycle_at}} (interval ${cycle_interval}s) and its last cycle did not renew it (${cycle_detail:-renewal failed}): a live owner in a forge write outage, not a dead one (#16969). Proceeding with push/PR-open; the lease is stale on the forge's clock, so a peer whose own writes the outage does not block may meanwhile have reclaimed the claim." >&2
                return 0
            fi
            echo "ABORT: EXPIRED -- lease fence failed for issue #${issue}. Freshest lease comment (host=${lease_host} sweep=${lease_sweep}) was last renewed at ${updated_at}, age ${age_minutes} min > ttl ${ttl_minutes} min. This sweep (host=${host}) is aborting BEFORE push/PR-open (Epic #6165 Phase 3, #6309) rather than proceed on a stale claim it can no longer trust as its own. Not contesting or cleaning up the peer/lease -- the loom:building label and claim are left alone." >&2
            return 3
        fi
        # Issue #6783: an expired lease owned by a DIFFERENT host is an
        # abandoned record, not a live peer -- it is exactly the state
        # `loom-daemon`'s own claim_reconciliation.rs treats as reclaimable,
        # and closer to "no evidence" than to "a peer owns this" (see this
        # script's header doc, "Fail-open cases"). Treating it as a fencing
        # ABORT would permanently fence out every future dispatch on this
        # issue that does not itself write a lease record, since a dead
        # sweep's never-renewed, never-yielded record can never stop being
        # the freshest lease comment on its own (the #6694/PR #6773
        # incident). PASS instead -- this is fail-open, not fail-safe: it
        # does not contest or clean up the abandoned record.
        if [[ -n "$sweep_id" && "$lease_host" == "$host" ]]; then
            # Issue #15043: same HOST, a different DISPATCH -- on a shared
            # worker host-only matching could not tell an abandoned
            # predecessor apart from this sweep's own record.
            echo "PASS: freshest lease comment on issue #${issue} (host=${lease_host} sweep=${lease_sweep}) is EXPIRED (last renewed at ${updated_at}, age ${age_minutes} min > ttl ${ttl_minutes} min) and belongs to a DIFFERENT dispatch on this SAME host than this sweep (host=${host} sweep=${sweep_id}) -- an abandoned same-host peer's lease (#15043) is no longer live evidence of a peer's claim; proceeding with push/PR-open" >&2
            return 0
        fi
        echo "PASS: freshest lease comment on issue #${issue} (host=${lease_host} sweep=${lease_sweep}) is EXPIRED (last renewed at ${updated_at}, age ${age_minutes} min > ttl ${ttl_minutes} min) and belongs to a DIFFERENT host than this sweep (${host}) -- an abandoned peer lease is no longer live evidence of a peer's claim; proceeding with push/PR-open" >&2
        return 0
    fi

    if [[ "$owned" != "1" ]]; then
        if [[ -n "$sweep_id" && "$lease_host" == "$host" ]]; then
            # Issue #15043: a FRESH lease from a live same-host peer -- with
            # host-only matching this sweep would have read its co-tenant's
            # lease as its own and pushed into a superseded claim.
            echo "ABORT: SUPERSEDED -- lease fence failed for issue #${issue}. The freshest lease comment (updated_at=${updated_at}, age ${age_minutes} min <= ttl ${ttl_minutes} min) is held by host=${lease_host} sweep=${lease_sweep} -- the SAME host as this sweep (host=${host} sweep=${sweep_id}) but a DIFFERENT dispatch. Another dispatch on this shared host has superseded this sweep's claim (#15043). Aborting BEFORE push/PR-open (Epic #6165 Phase 3, #6309). Not contesting or cleaning up the peer's claim -- the loom:building label is left alone." >&2
            return 4
        fi
        echo "ABORT: SUPERSEDED -- lease fence failed for issue #${issue}. The freshest lease comment (updated_at=${updated_at}, age ${age_minutes} min <= ttl ${ttl_minutes} min) is held by host=${lease_host} sweep=${lease_sweep}, not this sweep's own host=${host}. Another host's dispatch or reclaim has superseded this sweep's claim. Aborting BEFORE push/PR-open (Epic #6165 Phase 3, #6309). Not contesting or cleaning up the peer's claim -- the loom:building label is left alone." >&2
        return 4
    fi

    if [[ -n "$sweep_id" ]]; then
        echo "PASS: lease fence OK for issue #${issue} -- freshest lease (host=${lease_host} sweep=${lease_sweep}) updated_at=${updated_at}, age ${age_minutes} min <= ttl ${ttl_minutes} min, host and sweep both match this sweep (host=${host} sweep=${sweep_id}). Proceeding with push/PR-open." >&2
    else
        echo "PASS: lease fence OK for issue #${issue} -- freshest lease (host=${lease_host} sweep=${lease_sweep}) updated_at=${updated_at}, age ${age_minutes} min <= ttl ${ttl_minutes} min, host matches this sweep (${host}). Proceeding with push/PR-open." >&2
    fi
    return 0
}

main() {
    local cmd="${1:-}"
    shift || true
    case "$cmd" in
        check) cmd_check "$@" ;;
        -h | --help | "") usage ;;
        *)
            echo "ERROR: unknown command '$cmd'" >&2
            usage
            ;;
    esac
}

main "$@"
