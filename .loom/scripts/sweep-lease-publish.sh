#!/usr/bin/env bash
# sweep-lease-publish.sh - Publish a lease record from an IN-SESSION
# `/loom:sweep` run (Issue #6320, Epic #6165).
#
# ## Why this exists
#
# Epic #6165 gives the `loom:building` claim a liveness dimension: a
# `<!-- loom:lease host=<host> sweep=<sweep-id> -->` marker comment whose
# forge-assigned `updated_at` is the freshness signal every host reads
# (`defaults/docs/lease-record.md`). Until this script, exactly ONE dispatch
# path ever wrote that record: `loom-daemon`'s
# `SweepRegistry::write_lease_comment`, called right after its own
# `flip_label_to_building` (#6179).
#
# An in-session `/loom:sweep` (an operator running `/loom:sweep N`, a
# `--no-daemon` run, a GH Actions cron invocation) dispatches its Builder
# through the Task tool one level deep -- there is no `SweepRegistry` entry
# and, before this script, no lease record either. That is a **hole exactly
# the shape of the in-session path**: a live in-session claim was
# indistinguishable from an abandoned one, so any daemon -- local or remote --
# consulting lease records to answer "is anyone still working this?" saw a
# bare `loom:building` label with no lease and reclaimed it. Observed
# consequence (#6320): a fleet-dispatch bot stripped a 9-minute-old in-session
# claim, re-claimed it, and dispatched a second Builder into the SAME
# `.loom/worktrees/issue-<N>` the first was still working in; the second ran
# `git reset --hard HEAD` and discarded the first's uncommitted edits.
#
# This script closes the writer-side hole: the in-session path publishes the
# same signal the daemon path does, in the same format, so both are read
# identically by every existing reader.
#
# ## What reads what this writes
#
#   - `loom-daemon`'s reclamation gate (#6286, Phase 2): a lease fresh within
#     `LOOM_LEASE_TTL_MINUTES` (default 15) REFUSES the reclaim of that
#     claim, whatever the host-scoped evidence concluded. This is the gate
#     that would have prevented #6320's data loss.
#   - `loom-daemon`'s dispatch-time claim-then-verify-order dedup (#6287,
#     Phase 2): a dispatcher that finds a peer's lease comment with an
#     EARLIER forge comment `id` inside its lookback window yields before
#     spawning a builder or touching a worktree. An in-session lease
#     published at pre-flight therefore makes a racing daemon dispatch stand
#     down rather than co-occupy the worktree.
#   - `sweep-lease-fence.sh check` (#6309, Phase 3): the sweep's own
#     pre-push/pre-PR fence.
#   - `sweep-lease-renew.sh` (#6180): keeps the record fresh for the sweep's
#     lifetime. **Pass this script's `--host`/`--sweep-id` through to
#     `renew-once`/`start`** so renewal targets THIS sweep's own lease
#     exactly, rather than "newest wins" -- otherwise a peer's later lease
#     comment would be the one this sweep keeps alive.
#
# ## Publish-at-pre-flight, not publish-at-claim
#
# The daemon writes its lease immediately AFTER flipping the label, because
# the daemon itself performs the flip. In-session, the label flip is done by
# the Builder subagent later, so the orchestrator publishes the lease at
# per-issue pre-flight -- the moment it decides this sweep will work `N`.
# That is deliberate and is the useful semantics: the question a reader asks
# is "is a live worker on this issue right now?", and the pre-flight instant
# is when that becomes true. It also puts the lease comment's `id` EARLIER
# than a racing daemon dispatch's, which is precisely what #6287's ordering
# check needs to make the daemon yield.
#
# ## Idempotency and peer safety
#
#   - A yielded host+sweep-id cannot be reused (exit 4). Start a new sweep
#     identity: fence and renewal readers permanently exclude yielded IDs.
#   - If THIS host+sweep-id already has a FRESH (within-TTL) lease comment on
#     the issue, this is a no-op (exit 0) -- a resumed sweep re-running
#     pre-flight never accumulates duplicate lease comments. This is
#     TTL-bounded, not unconditional: once that lease ages past the TTL, the
#     next pre-flight publishes a fresh duplicate rather than treating the
#     stale one as still covering this sweep.
#   - If a DIFFERENT sweep-id holds a lease on THIS issue that is still
#     fresh -- whether on a different host, or on THIS SAME host -- this
#     script does NOT publish (exit 4). Publishing would supersede a live
#     peer's liveness signal for every freshest-wins reader
#     (`sweep-lease-fence.sh`, `fetch_freshest_lease_updated_at`) and hand
#     this sweep a claim a live worker still holds. The caller should skip
#     the issue. Issue kicad-tools#5783: a same-host peer is exactly as live a
#     co-occupant as a different-host one -- both can independently reach
#     `worktree.sh` and edit the SAME shared `.loom/worktrees/issue-<N>`
#     directory at once, which is precisely what happened on issue kicad-tools#5781
#     (5 lease records from one host within ~40 minutes, 2 Builders editing
#     the same uncommitted file concurrently). This host routinely runs many
#     concurrent sweeps -- but never two on the *same issue*: this check
#     reads only comments on <issue>, so it can never serialize sweeps
#     working *different* issues on the same host.
#   - A stale (past-TTL) lease -- this host's or a peer's -- does not block
#     publication: it is exactly the abandoned-claim case a new lease should
#     supersede.
#
# ## Fail-open, like every other forge probe in this subsystem
#
# A `gh` read failure means "no evidence", never "a peer owns it": the script
# publishes anyway (a duplicate lease comment is harmless -- readers take the
# freshest). A `gh` WRITE failure exits 2 and the caller proceeds without a
# lease, exactly as it did before this script existed. This mirrors
# `write_lease_comment`'s fail-open contract (#6179) -- the `loom:building`
# label remains the authoritative claim; a lease only improves the evidence.
# Fresh Builder admission opts into --require-ownership: an unreadable or
# unauthenticated prestate refuses publication (exit 2), never claims success,
# and so does a published lease that a bounded re-read cannot find in the
# trusted listing under this sweep's own host, sweep and comment id (#16758).
#
# ## Native publisher (#17628)
#
# When the binary `loom_select_lease_bin` selected serves `lease publish`,
# `publish` execs it unchanged and nothing below this header runs: the Rust
# verb (loom-daemon/src/cli/lease_publish.rs) owns the whole decision under
# this script's contract. The shell publisher that follows is the
# compatibility path for a checkout with no compatible binary; the comment at
# the exec names the condition for deleting it.
#
# ## Commands
#
#   sweep-lease-publish.sh publish <issue> [--host HOST] [--sweep-id ID]
#                                          [--ttl-minutes N] [--require-ownership]
#     Publish a lease record for <issue>. --host defaults to the PUBLISHED
#     form of this host's own identity (Issue #6322): the opaque id
#     (`opaque_host_id`, mirroring `sweep_registry::opaque_host_id` byte for
#     byte) of the raw identity `sweep_registry::host_identity()` resolves
#     (`LOOM_LEASE_HOST_ID` > `LOOM_HOST_ID` > `$HOSTNAME` > the `hostname`
#     binary > `unknown-host`)
#     -- unless `LOOM_LEASE_PUBLISH_HOSTNAME` opts into raw publishing, in
#     which case the raw identity is used directly. An explicit --host is
#     used verbatim (no transform applied). This is the same identity
#     `sweep-lease-fence.sh check`'s default `--host` resolves, so a publish
#     followed by an unqualified fence check on the same host always agrees
#     on which record is "this sweep's own" (#6333).
#     --sweep-id defaults to `$LOOM_SWEEP_RUN_ID`, else a generated
#     `sweep-insession-<UTC>-<pid>`; callers inside `/loom:sweep` should pass
#     their `$RUN_ID` (`sweep-run-registry.sh new`) so the lease, the run
#     registry, and the checkpoints all key on one identity. --ttl-minutes
#     defaults to `LOOM_LEASE_TTL_MINUTES` or 15 (Phase 2's default).
#
#     Exit codes:
#       0  Published, or a live lease for this host+sweep-id already exists.
#          Proceed.
#       1  Usage error (bad issue number, unknown flag, bad --ttl-minutes).
#       2  Publication failed, strict ownership prestate was unreadable, or
#          the strict publisher could not find its own claim in the trusted
#          listing. Strict Builder admission stops; ordinary callers remain
#          best-effort.
#       4  A different host holds a fresh lease, or this identity yielded.
#          Nothing published. Skip this claim; a yielded ID needs a new run.
#
#     On exit 0 (published or already-held), the resolved identity is printed
#     to stdout as a single line: `<host> <sweep-id>` -- thread it into
#     `sweep-lease-renew.sh start <issue> --host <host> --sweep-id <id>`.
#
# Usage:
#   .loom/scripts/sweep-lease-publish.sh publish 6320
#   .loom/scripts/sweep-lease-publish.sh publish 6320 --sweep-id "$RUN_ID"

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

# --- Native publish (#17628) ------------------------------------------------
# requires-daemon: lease optional   `lease publish --help` is probed on the selected binary; with no binary, or one predating the verb, the shell publisher below answers exactly as it did before the verb existed.
# When the binary chosen above serves `lease publish`, this script is only
# its name: the invocation is handed over unchanged and `exec` makes the
# verb's exit status final, so a refused or failed publish never falls back
# to a second POST. The Rust verb owns marker parsing, host resolution, forge
# access and the publish decision (loom-daemon/src/cli/lease_publish.rs);
# no shell publish logic runs after the exec. The binary is `$LOOM_DAEMON_BIN`
# as exported by loom_select_lease_bin above; a tree without the locator
# probes `loom-daemon` on PATH.
#
# RETIREMENT CONDITION for the shell publisher below (also recorded in
# docs/design/loom-tools-cli-boundary.md §15.1.1): it may be deleted, leaving
# the exec above as a plain stub, only when BOTH hold --
#   1. REQUIRES_DAEMON (loom-daemon/src/install_compat.rs) is at least the
#      first release that ships `lease publish`, so an install cannot pair
#      this script with an older binary; and
#   2. every supported install mode that receives sweep-lease-publish.sh
#      also provisions a publish-capable loom-daemon or loom-tools (a
#      version floor alone does not cover a host with neither).
# Until then a checkout with no compatible binary keeps publishing through
# `gh` alone (the single-origin write-scope fallback), and the behaviour the
# fallback implements stays tested in test-sweep-lease-publish.sh.
if [[ "${1:-}" == publish ]] \
    && "${LOOM_DAEMON_BIN:-loom-daemon}" lease publish --help > /dev/null 2>&1; then
    shift
    exec "${LOOM_DAEMON_BIN:-loom-daemon}" lease publish "$@"
fi

LEASE_MARKER_PREFIX="<!-- loom:lease host="
YIELD_MARKER_PREFIX="<!-- loom:lease-yield host="
DEFAULT_TTL_MINUTES="${LOOM_LEASE_TTL_MINUTES:-15}"

# --- Post-publication confirmation (Issue #16758) --------------------------
# A forge's comment listing can lag an acknowledged write, so the first read
# after the POST may not yet carry the lease just published. The strict path
# re-reads a bounded number of times before declaring the claim order
# indeterminate, with the daemon's own read-back values for this same
# endpoint (`LEASE_ORDER_OWN_COMMENT_MAX_ATTEMPTS` / `_RETRY_DELAY`, #6816):
# the lag is typically sub-second, and the uncontested first-read-succeeds
# case pays no delay at all.
LEASE_CONFIRM_ATTEMPTS=3
LEASE_CONFIRM_DELAY_SECONDS=0.3

# --- Opaque host id (Issue #6322, ported from sweep-lease-fence.sh) --------
# `write_lease_comment` (`loom-daemon/src/sweep_registry/guards.rs`) publishes
# an OPAQUE id for `host=`, not the raw hostname `resolve_host` below
# resolves, so a public forge comment never carries a machine name (which
# commonly embeds a person's name). `opaque_host_id` here is a byte-for-byte
# bash port of `sweep_registry::opaque_host_id` — same salt, same "host-" +
# first 8 lowercase hex chars of sha256(salt+host) shape — so this script's
# own default `host=` publication matches every other writer of the same
# lease-record contract.
LEASE_HOST_SALT="loom-lease-host-id-v1:"

usage() {
    awk 'NR < 3 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
    exit 1
}

# --- Repo-relative `gh` targeting (mirrors sweep-lease-fence.sh) -----------
# `gh api` has no -R flag (#9552), so the repo goes in the endpoint path.
gh_repo_path() {
    local placeholder='{owner}/{repo}'
    printf '%s' "${LOOM_REPO:-$placeholder}"
}

# --- Gitea checkouts (#14941) ------------------------------------------------
# On a Gitea checkout `gh` cannot reach the forge, so the lease's reads go
# through `gitea_api` (forge-helpers.sh) and its one POST through the shared
# `loom-daemon forge comment` writer (#14940, which vets the write and carries
# the vetted Gitea connection). forge-helpers.sh is sourced in a SUBSHELL per
# call so its function names never shadow this script's own helpers.
lease_forge_lib() {
    printf '%s' "$(dirname "${BASH_SOURCE[0]}")/lib/forge-helpers.sh"
}

# lease_forge_is_gitea -- 0 on a Gitea checkout (forge_detect's own answer:
# LOOM_FORGE_TYPE, then config, then the origin host), 1 otherwise or when
# forge-helpers.sh is unavailable (the GitHub path is then unchanged).
lease_forge_is_gitea() {
    [[ -r "$(lease_forge_lib)" ]] || return 1
    (
        # shellcheck source=lib/forge-helpers.sh
        source "$(lease_forge_lib)" && forge_detect && [[ "$FORGE_TYPE" == gitea ]]
    ) > /dev/null 2>&1
}

# lease_gitea_repo_path -- the owner/repo Gitea reads name (LOOM_REPO, else the
# origin remote; never the GitHub `{owner}/{repo}` placeholder).
lease_gitea_repo_path() {
    (
        # shellcheck source=lib/forge-helpers.sh
        source "$(lease_forge_lib)" && echo "${LOOM_REPO:-$(_forge_nwo_from_remote)}"
    )
}

# lease_gitea_comments <issue> -- the issue's comments as one JSON array.
lease_gitea_comments() {
    local issue="$1" repo
    repo="$(lease_gitea_repo_path)" && [[ -n "$repo" ]] || return 1
    (
        # shellcheck source=lib/forge-helpers.sh
        source "$(lease_forge_lib)" && forge_detect && forge_gitea_issue_comments "$repo" "$issue"
    )
}

# lease_gitea_self_login -- the login this host's Gitea credential acts as.
lease_gitea_self_login() {
    (
        # shellcheck source=lib/forge-helpers.sh
        source "$(lease_forge_lib)" && forge_detect && forge_gitea_self_login
    ) 2> /dev/null
}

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
# sha256(LEASE_HOST_SALT + host), mirroring `sweep_registry::opaque_host_id`
# exactly. Prints nothing and returns non-zero if neither `shasum` nor
# `sha256sum` is available (see `resolve_published_host`'s fallback for the
# fail-open handling of that case -- an extremely rare environment, not
# expected in practice).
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

# --- Host identity, mirroring sweep_registry::host_identity()'s precedence -
# `LOOM_LEASE_HOST_ID` is first, as in `host_identity::lease_host_identity`:
# a dispatcher exports its own lease host id to the session it spawns, so a
# session whose hostname differs (a Codex session container) still names the
# host its lease was published under, not its container. Every value is
# trimmed and a whitespace-only one counts as unset, matching Rust's
# `non_blank` (#13998) -- " " must fall through to the next link, and
# "worker-4 " must hash to the same opaque id as `worker-4`, or what this
# script publishes and what the Rust side compares would disagree on a
# hand-set variable.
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

# resolve_published_host -- the host identity this script publishes and
# compares by default (no explicit --host): the opaque id of resolve_host()'s
# raw value, or the raw value itself when lease_publish_raw_hostname opts in.
# Falls back to the raw value if the opaque transform is unavailable (no
# sha256 tool) -- a degraded-but-non-blocking outcome, matching
# sweep-lease-fence.sh's identical fallback so both sides of the publish/fence
# contract agree even in that rare environment.
resolve_published_host() {
    local raw
    raw="$(resolve_host)"
    if lease_publish_raw_hostname; then
        printf '%s' "$raw"
        return 0
    fi
    opaque_host_id "$raw" || printf '%s' "$raw"
}

# --- ISO-8601 -> epoch (portable across GNU and BSD/macOS date, mirrors
# sweep-lease-fence.sh's `iso_to_epoch`) ------------------------------------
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

# --- Parse `host=`/`sweep=` out of a lease marker's literal first line
# (mirrors SweepRegistry::parse_lease_marker_line and
# sweep-lease-fence.sh's copy). Prints "host<TAB>sweep", nothing if malformed.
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
# (Issue #5331, ported from sweep-lease-fence.sh's #6485 fix): "host=<H>
# sweep=<S> earliest_host=<EH> earliest_sweep=<ES> -->". The earliest_host/
# earliest_sweep fields identify who WON the tie-break, not who is yielding,
# so they are parsed off and discarded here. Prints "host<TAB>sweep" on
# success, nothing on a malformed marker.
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

gen_sweep_id() {
    printf 'sweep-insession-%s-%s' "$(date -u +%Y%m%dT%H%M%SZ)" "$$"
}

# Read this issue's trusted lease + lease-yield comments as NDJSON (with the
# comment `id`) on stdout. Exit 1 = unreadable or unauthenticated (#14376: the
# strict publish and its post-publication claim-order check share this read).
lease_read_trusted() {
    local issue="$1" require_ownership="$2"
    local comments_ndjson read_ok=1 gitea=0 lease_jq repo_path
    repo_path="$(gh_repo_path)"
    lease_forge_is_gitea && gitea=1
    lease_jq=".[] | select(.body != null and ((.body | startswith(\"${LEASE_MARKER_PREFIX}\")) or (.body | startswith(\"${YIELD_MARKER_PREFIX}\")))) | {id: .id, updated_at: .updated_at, body: .body, user: {login: .user.login, type: .user.type}, author_association: .author_association}"
    if ((gitea == 1)); then
        # Gitea has no `gh api --jq`: list the comments, project them with the
        # same filter. Handle listing failures below for both forges.
        local gitea_listing
        if gitea_listing="$(lease_gitea_comments "$issue")" \
            && comments_ndjson="$(jq -c "$lease_jq" <<< "$gitea_listing")"; then
            :
        else
            echo "WARN: could not read existing lease comments for issue #${issue} from Gitea" >&2
            read_ok=0
            comments_ndjson=""
        fi
    elif ! comments_ndjson="$("${LEASE_READ_API[@]}" "repos/${repo_path}/issues/${issue}/comments" \
        --paginate --jq "$lease_jq")"; then
        echo "WARN: could not read existing lease comments for issue #${issue}" >&2
        read_ok=0
        comments_ndjson=""
    fi
    # #9548: only a TRUSTED author's lease/yield marker is a peer or a record.
    # On Gitea (#14941) comments carry no `author_association`, so the
    # credential's own login is the self identity the trust filter believes.
    local -a trust_args=()
    if ((gitea == 1)) && ((read_ok == 1)); then
        local self_login
        self_login="$(lease_gitea_self_login || true)"
        if [[ -n "$self_login" ]]; then
            trust_args=(--self-login "$self_login")
        elif ((require_ownership == 1)); then
            echo "WARN: could not authenticate the Gitea lease identity for issue #${issue}" >&2
            read_ok=0
        fi
    fi
    # requires-daemon: forge optional   Without the `trusted-comments` verb the markers are unverifiable and treated like an unreadable listing.
    ((read_ok == 1)) && ! comments_ndjson="$(jq -s -c '.' <<< "$comments_ndjson" | "${LOOM_DAEMON_BIN:-loom-daemon}" forge trusted-comments ${trust_args[@]+"${trust_args[@]}"} 2> /dev/null | jq -c '.[]')" \
        && { echo "WARN: lease comments on issue #${issue} could not be authenticated" >&2; read_ok=0; comments_ndjson=""; }
    ((read_ok == 1)) || return 1
    printf '%s\n' "$comments_ndjson"
}

# lease_earlier_peer <ndjson> <my-comment-id> <host> <sweep> <now-epoch> <ttl-seconds>
# Prints "host=<H> sweep=<S>" for the first live, non-yielded lease from ANOTHER
# (host, sweep) whose comment id is lower than ours; prints nothing when ours is
# the earliest.
lease_earlier_peer() {
    local ndjson="$1" my_id="$2" host="$3" sweep_id="$4" now_epoch="$5" ttl_seconds="$6"
    local yield_lines line c_id c_updated c_body c_parsed c_host c_sweep y y_parsed c_epoch
    yield_lines="$(jq -r --arg p "$YIELD_MARKER_PREFIX" 'select(.body != null and (.body | startswith($p))) | .body | split("\n")[0]' <<< "$ndjson" 2>/dev/null || true)"
    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        c_id="$(jq -r '.id // empty' <<< "$line" 2>/dev/null || true)"
        c_updated="$(jq -r '.updated_at // empty' <<< "$line" 2>/dev/null || true)"
        c_body="$(jq -r '.body // empty' <<< "$line" 2>/dev/null || true)"
        [[ "$c_id" =~ ^[0-9]+$ && -n "$c_updated" && -n "$c_body" ]] || continue
        ((c_id < my_id)) || continue
        c_parsed="$(parse_lease_marker_line "${c_body%%$'\n'*}" || true)"
        [[ -n "$c_parsed" ]] || continue
        c_host="${c_parsed%%$'\t'*}"
        c_sweep="${c_parsed#*$'\t'}"
        [[ "$c_host" == "$host" && "$c_sweep" == "$sweep_id" ]] && continue
        while IFS= read -r y; do
            [[ -z "$y" ]] && continue
            y_parsed="$(parse_lease_yield_marker_line "$y" || true)"
            [[ "$y_parsed" == "$c_host"$'\t'"$c_sweep" ]] && continue 2
        done <<< "$yield_lines"
        c_epoch="$(iso_to_epoch "$c_updated")" || continue
        ((now_epoch - c_epoch <= ttl_seconds)) || continue
        printf 'host=%s sweep=%s' "$c_host" "$c_sweep"
        return 0
    done <<< "$ndjson"
    return 0
}

# lease_confirm_own_claim <issue> <host> <sweep> <comment-id>
# Prints the first trusted listing that carries the claim this caller just
# published -- the lease whose comment id is the POST's return AND whose
# marker names this (host, sweep) -- for lease_earlier_peer to decide on.
# That row is what makes a listing usable for ordering: a listing lagging
# behind this write may lag behind an earlier peer's too, so "no earlier
# peer" in it proves nothing. Runs in a command substitution, where `set -e`
# is not in force: every failure is handled here. Exit 1, after a SKIP line
# on stderr, when no read within the bound carries that row: the claim order
# is then indeterminate and no identity may be printed.
lease_confirm_own_claim() {
    local issue="$1" host="$2" sweep_id="$3" comment_id="$4"
    local attempt ndjson="" rows row row_body parsed row_host row_sweep read_ok=0 reason
    for ((attempt = 1; attempt <= LEASE_CONFIRM_ATTEMPTS; attempt++)); do
        if ndjson="$(lease_read_trusted "$issue" 1)"; then
            read_ok=1
            rows="$(jq -c --arg id "$comment_id" 'select((.id | tostring) == $id)' <<< "$ndjson" 2>/dev/null || true)"
            while IFS= read -r row; do
                [[ -n "$row" ]] || continue
                row_body="$(jq -r '.body // empty' <<< "$row" 2>/dev/null || true)"
                parsed="$(parse_lease_marker_line "${row_body%%$'\n'*}" || true)"
                [[ -n "$parsed" ]] || continue
                row_host="${parsed%%$'\t'*}"
                row_sweep="${parsed#*$'\t'}"
                if [[ "$row_host" == "$host" && "$row_sweep" == "$sweep_id" ]]; then
                    printf '%s\n' "$ndjson"
                    return 0
                fi
                # A comment id names one immutable comment: another identity
                # under it is a contradiction, not a lag to wait out.
                echo "SKIP: issue #${issue}: comment ${comment_id} carries another identity (host=${row_host} sweep=${row_sweep}), not the lease this sweep published (host=${host} sweep=${sweep_id}). Ownership is indeterminate." >&2
                return 1
            done <<< "$rows"
        fi
        ((attempt < LEASE_CONFIRM_ATTEMPTS)) || break
        sleep "$LEASE_CONFIRM_DELAY_SECONDS"
    done
    if ((read_ok == 0)); then
        reason="the trusted listing was unreadable"
    else
        reason="no lease carried comment ${comment_id} with host=${host} sweep=${sweep_id}"
    fi
    echo "SKIP: issue #${issue}: could not confirm the published lease (comment_id=${comment_id} host=${host} sweep=${sweep_id}) within ${LEASE_CONFIRM_ATTEMPTS} read(s): ${reason}. Ownership is indeterminate." >&2
    return 1
}

cmd_publish() {
    local issue="${1:-}"
    shift || true
    [[ "$issue" =~ ^[0-9]+$ ]] || {
        echo "ERROR: publish requires a positive integer issue number (got: '${issue:-}')" >&2
        exit 1
    }

    local host="" sweep_id="" ttl_minutes="$DEFAULT_TTL_MINUTES" require_ownership=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --host)
                host="${2:-}"
                shift 2
                ;;
            --sweep-id)
                sweep_id="${2:-}"
                shift 2
                ;;
            --ttl-minutes)
                ttl_minutes="${2:-}"
                shift 2
                ;;
            --require-ownership)
                require_ownership=1
                shift
                ;;
            *)
                echo "ERROR: publish: unknown flag '$1'" >&2
                exit 1
                ;;
        esac
    done

    # Issue #6322 / #6333: default resolution must match what every other
    # writer of this contract actually PUBLISHES (opaque by default), not the
    # raw hostname -- an explicit --host is a caller-supplied literal and is
    # used verbatim, unmodified by this transform.
    [[ -n "$host" ]] || host="$(resolve_published_host)"
    [[ -n "$sweep_id" ]] || sweep_id="${LOOM_SWEEP_RUN_ID:-$(gen_sweep_id)}"
    if ! [[ "$ttl_minutes" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "ERROR: publish: --ttl-minutes must be a non-negative number (got: '$ttl_minutes')" >&2
        exit 1
    fi
    # The marker's grammar is flat and space-delimited (`host=<H> sweep=<S>`),
    # so neither field may contain whitespace or the closing `-->`.
    if [[ "$host" == *[[:space:]]* || "$sweep_id" == *[[:space:]]* \
        || "$host" == *"-->"* || "$sweep_id" == *"-->"* ]]; then
        echo "ERROR: publish: --host/--sweep-id must not contain whitespace or '-->' (got host='$host' sweep-id='$sweep_id')" >&2
        exit 1
    fi

    # --- Read existing lease AND lease-yield comments in ONE round trip
    # (NDJSON; see sweep-lease-fence.sh on why this is deliberately NOT an
    # array literal under `--paginate`). Fetching both marker shapes together
    # mirrors sweep-lease-fence.sh's #6485 fix -- see the yield-exclusion
    # scan below for why a publish-side peer check needs the yield records
    # too (Issue #5331).
    local comments_ndjson read_ok=1 gitea=0
    lease_forge_is_gitea && gitea=1
    if ! comments_ndjson="$(lease_read_trusted "$issue" "$require_ownership")"; then
        read_ok=0
        comments_ndjson=""
    fi

    if ((read_ok == 0)); then
        if ((require_ownership == 1)); then
            echo "SKIP: issue #${issue}: ownership indeterminate; nothing published." >&2
            exit 2
        fi
        echo "WARN: publishing anyway (absence of evidence is not evidence of a peer)" >&2
    fi

    if ((read_ok == 1)) && [[ -n "$(printf '%s' "$comments_ndjson" | tr -d '[:space:]')" ]]; then
        # Scan EVERY fresh, NON-YIELDED lease comment for a foreign host --
        # not just the single most-recently-updated one. Looking only at the
        # overall freshest comment misses the case where THIS host also has
        # its own more-recently-updated (but still merely fresh) lease from a
        # restarted sweep-id: that comment sorts last, takes the same-host
        # "NOTE" branch, and an older-but-still-fresh PEER lease from a
        # genuinely different host is never inspected -- letting two hosts
        # hold simultaneously-fresh leases on the same issue, exactly the
        # double-claim state this script exists to prevent (#6333).
        #
        # Issue #5331: a lease comment whose own (host, sweep) has a LATER
        # `<!-- loom:lease-yield host=... sweep=... earliest_host=... -->`
        # record on this same issue (the daemon's dispatch-time
        # claim-then-verify-order tie-break, #6287) has already stood down --
        # its owner lost the race and is not a live peer. Without excluding
        # it here, a still-"fresh" (within-TTL) but already-superseded lease
        # keeps blocking every later publisher's own attempt (exit 4, SKIP)
        # in deference to a claim the tie-break machinery has already
        # resolved away, exactly the phantom-block mechanism that lets a
        # multi-host race on one issue churn indefinitely instead of
        # converging. This mirrors sweep-lease-fence.sh's own #6485
        # yield-exclusion fix, applied here on the write side.
        local yield_ndjson yield_first_lines=""
        yield_ndjson="$(jq -c --arg p "$YIELD_MARKER_PREFIX" 'select(.body != null and (.body | startswith($p)))' <<< "$comments_ndjson" 2>/dev/null || true)"
        if [[ -n "$(printf '%s' "$yield_ndjson" | tr -d '[:space:]')" ]]; then
            yield_first_lines="$(jq -r '.body | split("\n")[0]' <<< "$yield_ndjson" 2>/dev/null || true)"
        fi

        # A successful write under a yielded identity would remain invisible
        # to fence/renew and other publishers. Check the requested identity
        # before scanning lease candidates, including yield-only histories.
        local requested_yield_line requested_yield
        while IFS= read -r requested_yield_line; do
            requested_yield="$(parse_lease_yield_marker_line "$requested_yield_line" || true)"
            if [[ "$requested_yield" == "$host"$'\t'"$sweep_id" ]]; then
                echo "SKIP: issue #${issue}: host=${host} sweep=${sweep_id} already yielded; use a new sweep ID for a new claim. Nothing published." >&2
                return 4
            fi
        done <<< "$yield_first_lines"

        local now_epoch ttl_seconds
        now_epoch="${LOOM_LEASE_PUBLISH_NOW:-$(date -u +%s)}"
        ttl_seconds="$(awk -v m="$ttl_minutes" 'BEGIN { printf "%d", m * 60 }')"

        local own_fresh=0
        local peer_host="" peer_sweep="" peer_updated_at="" peer_same_host=0
        local comment_line
        while IFS= read -r comment_line; do
            [[ -z "$comment_line" ]] && continue
            local c_updated_at c_body c_first_line c_parsed c_host c_sweep
            c_updated_at="$(jq -r '.updated_at // empty' <<< "$comment_line" 2>/dev/null || true)"
            c_body="$(jq -r '.body // empty' <<< "$comment_line" 2>/dev/null || true)"
            [[ -z "$c_updated_at" || -z "$c_body" ]] && continue
            c_first_line="${c_body%%$'\n'*}"
            c_parsed="$(parse_lease_marker_line "$c_first_line" || true)"
            [[ -z "$c_parsed" ]] && continue
            c_host="${c_parsed%%$'\t'*}"
            c_sweep="${c_parsed#*$'\t'}"

            # Yield-exclusion (Issue #5331, mirrors #6485): a candidate lease
            # whose own (host, sweep) has a matching loom:lease-yield record
            # is never eligible to be counted as a live peer, own, or
            # same-host-diff-sweep lease -- it has already stood down.
            if [[ -n "$yield_first_lines" ]]; then
                local c_yielded=0 y_first_line y_parsed
                while IFS= read -r y_first_line; do
                    [[ -z "$y_first_line" ]] && continue
                    y_parsed="$(parse_lease_yield_marker_line "$y_first_line" || true)"
                    [[ -z "$y_parsed" ]] && continue
                    if [[ "${y_parsed%%$'\t'*}" == "$c_host" && "${y_parsed#*$'\t'}" == "$c_sweep" ]]; then
                        c_yielded=1
                        break
                    fi
                done <<< "$yield_first_lines"
                ((c_yielded == 1)) && continue
            fi

            local c_updated_epoch c_age_seconds c_is_fresh=0
            if c_updated_epoch="$(iso_to_epoch "$c_updated_at")"; then
                c_age_seconds=$((now_epoch - c_updated_epoch))
                ((c_age_seconds < 0)) && c_age_seconds=0
                ((c_age_seconds <= ttl_seconds)) && c_is_fresh=1
            fi
            ((c_is_fresh == 0)) && continue

            if [[ "$c_host" == "$host" && "$c_sweep" == "$sweep_id" ]]; then
                own_fresh=1
            else
                # Any OTHER (host, sweep) pair holding a fresh lease on THIS
                # issue is a live peer, whether it shares this host or not
                # (Issue kicad-tools#5783: a same-host, different-sweep-id claim on the
                # same issue is exactly as live a co-occupancy hazard as a
                # different-host one -- see the file header). Remember the
                # first one found -- any single peer is sufficient to block
                # publication below.
                if [[ -z "$peer_host" ]]; then
                    peer_host="$c_host"
                    peer_sweep="$c_sweep"
                    peer_updated_at="$c_updated_at"
                    [[ "$c_host" == "$host" ]] && peer_same_host=1
                fi
            fi
        done <<< "$(jq -c '.' <<< "$comments_ndjson" 2>/dev/null || true)"

        # Check for a live peer FIRST, even if this host also has its own
        # fresh record -- superseding a genuine peer's lease is the failure
        # mode this script exists to prevent, so it takes priority over the
        # idempotent-no-op case below. kicad-tools#5783: a peer sharing THIS host is
        # blocked exactly like a peer on a different host -- see the
        # peer-detection loop above and the file header for why a same-host,
        # different-sweep-id claim on the SAME issue is just as live a
        # co-occupancy hazard.
        if [[ -n "$peer_host" ]]; then
            if ((peer_same_host == 1)); then
                echo "SKIP: issue #${issue} carries a FRESH lease held by a different sweep on THIS SAME host (host=${peer_host} sweep=${peer_sweep}, updated_at=${peer_updated_at}, within the ${ttl_minutes}m TTL). Not publishing -- another live sweep on this host is already working this issue, and superseding its lease would let both sweeps edit the same shared worktree concurrently (kicad-tools#5783). Skip this issue." >&2
            else
                echo "SKIP: issue #${issue} carries a FRESH lease held by a different host (host=${peer_host} sweep=${peer_sweep}, updated_at=${peer_updated_at}, within the ${ttl_minutes}m TTL). Not publishing -- a live peer worker holds this claim, and superseding its lease would hide it from every freshest-wins reader (#6320). Skip this issue." >&2
            fi
            exit 4
        fi
        if ((own_fresh == 1)); then
            echo "OK: issue #${issue} already carries a fresh lease for this sweep (host=${host} sweep=${sweep_id}) -- not publishing a duplicate" >&2
            printf '%s %s\n' "$host" "$sweep_id"
            exit 0
        fi
    fi

    # --- Publish ----------------------------------------------------------
    # Body format is the contract in `defaults/docs/lease-record.md`: the
    # marker is the LITERAL first line; everything after it is free-form
    # prose no reader may parse.
    local now_iso lease_body
    now_iso="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    lease_body="$(printf '%s%s sweep=%s -->\n%s' \
        "$LEASE_MARKER_PREFIX" "$host" "$sweep_id" \
        "This issue is being worked by an **in-session** \`/loom:sweep\` run \`${sweep_id}\` on host \`${host}\`, published at ${now_iso}. This comment is a **lease record** (Issue #6320, Epic #6165) in the identical format \`loom-daemon\`'s dispatch-time write uses (#6179) — its liveness signal is this comment's own forge-assigned \`updated_at\`, never the timestamp in this text. It is renewed by \`sweep-lease-renew.sh\` (#6180) for as long as this sweep's own process is alive, and simply ages out afterwards. Readers: the daemon's reclamation gate (#6286) refuses to reclaim this claim while the lease is fresh, dispatch-time ordering (#6287) yields to it, and \`sweep-lease-fence.sh\` (#6309) fences this sweep's own push/PR-open against it. See \`defaults/docs/lease-record.md\`.")"

    # `-F` (NOT `-f`) — only `-F/--field` applies gh's `@-` read-from-stdin
    # magic; `-f/--raw-field` would post the literal two characters `@-`
    # (#6320, the same trap fixed in sweep-lease-renew.sh).
    # #9548: POST only to a repo this installation manages and can write,
    # named explicitly (loom_write_repo, forge-helpers.sh, sourced in the
    # subshell since it turns on `set -e`), never via `{owner}/{repo}`, which
    # gh expands from an `upstream` remote in preference to `origin`.
    local post_out write_repo post_rc=0
    write_repo="$(source "$(dirname "${BASH_SOURCE[0]}")/lib/forge-helpers.sh" && loom_write_repo "${LOOM_REPO:-}")" || { echo "ERROR: not publishing a lease on issue #${issue}: loom-daemon forge may-write refused the repo (#9548)" >&2; exit 2; }
    if ((gitea == 1)); then
        # #14941: the shared comment writer (#14940) posts through the Gitea
        # API with the connection the write-scope check approved; `gh` is never
        # run. It appends the dashboard footer BELOW the body, so the marker
        # stays the literal first line.
        post_out="$(printf '%s' "$lease_body" \
            | "${LOOM_DAEMON_BIN:-loom-daemon}" forge comment "$issue" --repo "$write_repo" --body-file - 2>&1)" || post_rc=$?
    else
        post_out="$(printf '%s' "$lease_body" \
            | gh api --method POST "repos/${write_repo}/issues/${issue}/comments" -F body=@- 2>&1)" || post_rc=$?
    fi
    if ((post_rc != 0)); then
        echo "ERROR: failed to publish lease comment on issue #${issue}: ${post_out}" >&2
        if ((require_ownership == 1)); then
            echo "Ownership is indeterminate; Builder admission must stop." >&2
        else
            echo "Proceeding without a lease is safe but degrades reclaim evidence (best-effort, mirrors #6179's fail-open dispatch write)." >&2
        fi
        exit 2
    fi

    local comment_id
    if ((gitea == 1)); then
        # `forge comment` prints the new comment's html_url (`…#issuecomment-<id>`).
        comment_id="${post_out##*#issuecomment-}"
        [[ "$comment_id" =~ ^[0-9]+$ ]] || comment_id=""
    else
        comment_id="$(jq -r '.id // empty' <<< "$post_out" 2>/dev/null || true)"
    fi
    # --- Claim-then-verify-order (#14376; the dispatcher's #6287 tie-break) ---
    # The scan above ran BEFORE the POST, so two Builders that both read an empty
    # list both publish. Re-read after publishing: a live lease from another
    # sweep with an EARLIER forge comment id won, and this caller must not report
    # ownership (the caller would start renewal on a claim it lost). The loser
    # removes its own comment (best effort) so it cannot shadow the winner.
    # #16758: that search means something only in a listing that carries this
    # caller's own claim. In one that lags the write it found no earlier peer
    # and passed every publisher as the winner.
    if ((require_ownership == 1)); then
        if [[ ! "$comment_id" =~ ^[0-9]+$ ]]; then
            echo "SKIP: issue #${issue}: published lease has no readable comment id; claim order unverifiable. Ownership is indeterminate." >&2
            exit 2
        fi
        local after_ndjson earlier order_ttl_seconds
        order_ttl_seconds="$(awk -v m="$ttl_minutes" 'BEGIN { printf "%d", m * 60 }')"
        if ! after_ndjson="$(lease_confirm_own_claim "$issue" "$host" "$sweep_id" "$comment_id")"; then
            exit 2
        fi
        earlier="$(lease_earlier_peer "$after_ndjson" "$comment_id" "$host" "$sweep_id" "${LOOM_LEASE_PUBLISH_NOW:-$(date -u +%s)}" "$order_ttl_seconds")" || earlier=""
        if [[ -n "$earlier" ]]; then
            if ((gitea == 0)); then
                gh api --method DELETE "repos/${write_repo}/issues/comments/${comment_id}" > /dev/null 2>&1 \
                    || echo "WARN: could not remove the losing lease comment ${comment_id}" >&2
            fi
            echo "SKIP: issue #${issue}: lost the claim order to an earlier live lease (${earlier}). Not reporting ownership." >&2
            exit 4
        fi
    fi
    echo "OK: published lease record for issue #${issue} (host=${host} sweep=${sweep_id}${comment_id:+ comment_id=${comment_id}}) at ${now_iso}" >&2
    printf '%s %s\n' "$host" "$sweep_id"
}

main() {
    local cmd="${1:-}"
    shift || true
    case "$cmd" in
        publish) cmd_publish "$@" ;;
        -h | --help | "") usage ;;
        *)
            echo "ERROR: unknown command '$cmd'" >&2
            usage
            ;;
    esac
}

main "$@"
