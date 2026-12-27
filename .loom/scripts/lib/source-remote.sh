#!/usr/bin/env bash
# lib/source-remote.sh — the ONE implementation of the corrections every
# writer applies to the `loom_source_remote` stamp (#16118).
#
# `.loom/install-metadata.json` → `loom_source_remote` is a TRACKED field in
# every consumer, so two hosts spelling it differently commit metadata-only
# changes that reverse each other on every resync tick. resync-installed.sh
# already normalized the source clone's origin (#11680) and canonicalized a
# transferred one (#14222), but the install-time stamp
# (scripts/install/loom-source-path.sh) wrote the raw `git remote get-url
# origin`. A host installing from an SSH-cloned or pre-transfer source thereby
# stamped `git@github.com:o/r.git` and a stale owner back into the file, which
# the resync's no-op path then preserved. Every writer now sources this file
# instead of keeping a copy.
#
# It lives under defaults/scripts/lib/ because that directory ships to
# consumers (the recursive defaults/scripts/ -> .loom/scripts/ resync) while
# scripts/install/ does not, so both the installer and an installed resync can
# reach it:
#     source "$(dirname "${BASH_SOURCE[0]}")/lib/source-remote.sh"   # resync
#     # installer: see scripts/install/loom-source-path.sh
#
# Provides:
#   - normalize_source_remote <url>              — #11680, a pure string rewrite
#   - canonicalize_source_remote <url> [clone]   — #14222, one optional lookup
#
# Safe under `set -euo pipefail` (both installers set it) provided callers
# capture canonicalize_source_remote's status 3 ("lookup got no answer", #16127)
# with `|| rc=$?`; the input is still printed unchanged in that case.
#
# Also runs under stock macOS /bin/bash 3.2 (#7749): no `${var,,}`.

# normalize_source_remote <url>
#   Canonical `https://<host>/<owner>/<repo>.git` form of a git remote URL
#   (#11680). Hosts whose Loom checkout was cloned over SSH stamped
#   `git@github.com:o/r.git` while the rest stamped `https://github.com/o/r.git`,
#   so the tracked loom_source_remote flipped whenever consecutive resyncs came
#   from different hosts -- the same per-host-field churn #9174 removed for
#   loom_commit. Handles the scp form (`[user@]host:owner/repo[.git]`),
#   `ssh://[user@]host[:port]/owner/repo[.git]` and `http(s)://` (userinfo is
#   dropped, so a token embedded in an https remote never reaches the file).
#   Anything else -- a local path, `file://` -- is returned unchanged, and an
#   empty remote stays empty. A host-only URL (no repository path, with or
#   without a trailing slash) is returned as is, except that one carrying
#   userinfo yields the empty "unknown remote" value.
normalize_source_remote() {
    local url="$1" rest hostpart host path
    case "$url" in
        "")
            return 0
            ;;
        ssh://*|http://*|https://*)
            rest="${url#*://}"
            hostpart="${rest%%/*}"
            # Userinfo may carry a token and this value lands in a tracked
            # file: a form we cannot rewrite is the empty "unknown remote",
            # never the raw URL (#16118).
            if [[ "$rest" != */* ]]; then
                [[ "$hostpart" == *@* ]] || printf '%s' "$url"
                return 0
            fi
            path="${rest#*/}"
            host="${hostpart##*@}"
            # An ssh:// port is transport detail, not part of the repo identity.
            # A bracketed IPv6 literal keeps its brackets and its inner colons:
            # only what follows the closing `]` is a port.
            if [[ "$url" == ssh://* ]]; then
                if [[ "$host" == \[*\]* ]]; then
                    host="${host%%]*}]"
                else
                    host="${host%%:*}"
                fi
            fi
            ;;
        *://*)
            printf '%s' "$url"
            return 0
            ;;
        *:*)
            # scp form with a bracketed IPv6 host: `[user@][addr]:owner/repo`.
            # The generic split below would cut at the first colon inside it.
            local ipv6_scp='^([^/[]*@)?(\[[0-9A-Fa-f:.]+\]):(.*)$'
            if [[ "$url" =~ $ipv6_scp ]]; then
                hostpart="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
                host="${BASH_REMATCH[2]}"
                path="${BASH_REMATCH[3]}"
            else
                hostpart="${url%%:*}"
                # `./a:b` or `/tmp/x:y` is a path, not scp syntax.
                [[ "$hostpart" == */* ]] && { printf '%s' "$url"; return 0; }
                host="${hostpart##*@}"
                path="${url#*:}"
            fi
            ;;
        *)
            printf '%s' "$url"
            return 0
            ;;
    esac
    path="${path#/}"
    path="${path%/}"
    path="${path%.git}"
    if [[ -z "$host" || -z "$path" ]]; then
        [[ "$hostpart" == *@* ]] || printf '%s' "$url"
        return 0
    fi
    printf 'https://%s/%s.git' "$host" "$path"
}

# _loom_source_remote_warn <message>
#   The stale-origin notice goes through whichever output helper the sourcing
#   script provides: resync-installed.sh's `warn`, an installer's `warning`, or
#   a plain stderr line when neither is defined. Always stderr, never a failure.
_loom_source_remote_warn() {
    if declare -F warn >/dev/null 2>&1; then
        warn "$1" >&2
    elif declare -F warning >/dev/null 2>&1; then
        warning "$1" >&2
    else
        printf 'WARN: %s\n' "$1" >&2
    fi
}

# canonicalize_source_remote <normalized-url> [<clone-path>]
#   After the org transfer (#14170) a clone whose `origin` still names the old
#   owner stamped that stale URL into every consumer's tracked
#   loom_source_remote. Git never rewrites the remote, so only the forge knows
#   the current name: the REST `repos/<o>/<r>` endpoint follows the transfer
#   redirect and reports the canonical `full_name` (#14222).
#   Only `https://github.com/<o>/<r>.git` is looked up. Inputs never looked up
#   (other hosts, local paths, non-slug paths) are returned unchanged with
#   status 0. When a github.com lookup gets no clean answer (`gh` missing,
#   non-zero exit, timeout, malformed `full_name`), the input URL is printed
#   silently with status 3 so callers can avoid overwriting an already-tracked
#   canonical owner while staying fail-open (#16127). When the canonical name
#   differs (case-insensitively) the rebuilt URL is printed, ONE warning goes
#   to stderr, and status is 0. <clone-path> only names the clone in that
#   warning's fix-it hint; it defaults to the resync's $SOURCE_ROOT.
#   Callers under `set -e` must capture status 3 (`|| rc=$?`).
canonicalize_source_remote() {
    local url="$1" clone="${2:-${SOURCE_ROOT:-}}" slug owner repo canonical canonical_lc slug_lc
    if [[ "$url" != https://github.com/*/*.git ]]; then
        printf '%s' "$url"
        return 0
    fi
    slug="${url#https://github.com/}"
    slug="${slug%.git}"
    if [[ ! "$slug" =~ ^[^/]+/[^/]+$ ]]; then
        printf '%s' "$url"
        return 0
    fi
    if ! command -v gh >/dev/null 2>&1; then
        printf '%s' "$url"
        return 3
    fi
    owner="${slug%%/*}"
    repo="${slug#*/}"
    # A non-zero exit discards whatever was printed: only a clean answer counts.
    # bounded-run.sh is a sibling in this lib/ directory.
    canonical="$(
        {
            # shellcheck source=lib/bounded-run.sh
            source "$(dirname "${BASH_SOURCE[0]}")/bounded-run.sh" &&
                bounded_run 10 gh api "repos/$owner/$repo" --jq .full_name
        } 2>/dev/null </dev/null
    )" || canonical=""
    if [[ ! "$canonical" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]]; then
        printf '%s' "$url"
        return 3
    fi
    # Lower-case via tr, not ${var,,}: the script must also run under stock
    # macOS /bin/bash 3.2 (#7749).
    canonical_lc="$(printf '%s' "$canonical" | tr '[:upper:]' '[:lower:]')"
    slug_lc="$(printf '%s' "$slug" | tr '[:upper:]' '[:lower:]')"
    if [[ "$canonical_lc" != "$slug_lc" ]]; then
        local hint="git "
        if [[ -n "$clone" ]]; then
            hint="git -C \"$clone\" "
        fi
        _loom_source_remote_warn "The Loom source clone's origin remote is stale: it names $slug but GitHub now reports $canonical. Stamping the canonical URL into loom_source_remote; update the clone with: ${hint}remote set-url origin https://github.com/$canonical.git"
        printf 'https://github.com/%s.git' "$canonical"
        return 0
    fi
    printf '%s' "$url"
    return 0
}
