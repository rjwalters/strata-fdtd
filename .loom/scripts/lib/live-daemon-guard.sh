#!/usr/bin/env bash
# live-daemon-guard.sh — shared "is there a live loom-daemon on THIS host?"
# detection, extracted from run-ci-suites.sh's #6386 guard so a second caller
# (nextest-daemon-guard.sh, #6528) can reuse the exact same logic instead of
# duplicating it and risking the two definitions drifting apart.
#
# Source this file (do not exec). It sources its sibling lib/repo-root.sh (by
# its own location) for `_find_workspace_root_from`, the lifecycle scripts'
# `.loom`-directory walk, and defines these functions:
#
#   live_daemon_pidfile_candidates
#       Prints every pid-file path a loom-daemon on this host could be
#       recorded in, one per line (duplicates are harmless — consumers
#       `sort -u`). Depends on the CALLER having already set `$SCRIPT_DIR`
#       (that script's own directory, used as one of the
#       _find_workspace_root_from walk origins) and `$REPO_ROOT` (this repo's
#       root) before sourcing — both run-ci-suites.sh and nextest-daemon-guard.sh
#       set these before the `source` line.
#
#   live_daemon_pid_is_daemon <pid>
#       Returns 0 only for a live, non-zombie loom-daemon dispatcher.
#
#   live_daemon_pidfiles_present
#       Prints each existing candidate with its pid and status (ALIVE,
#       not loom-daemon, or not running). The merge helper delegates only
#       on ALIVE. The CI guards protect every existing pid file.
#
# LOOM_CI_DAEMON_PIDFILE_CANDIDATES=<path>[:<path>…]|none
#       TEST-ONLY seam: replace the derived candidate list (`none` = no
#       candidates at all), so a guard's own regression suite can assert BOTH
#       directions regardless of whether its host runs a real daemon. See
#       test-run-ci-suites-daemon-guard.sh and test-nextest-daemon-guard.sh.
#
# Original history / incident context: #6386 (an Auditor's
# run-ci-suites.sh invocation SIGTERM'd the fleet's live dispatcher via this
# exact detection gap, 11h outage) and #6528 (the same detection reused to
# guard the Rust `daemon-integration` nextest group).

# The walk itself lives in lib/repo-root.sh (#17153). Its second branch matters
# in a consumer repo whose worktrees have no tracked `.loom/`: a suite launched
# from a worktree resolves the MAIN checkout's state home (that is what the
# lifecycle scripts do, via $PWD), so the candidate list must include the main
# checkout's pid file too, not just the worktree's own.
#
# Fail CLOSED on the dependency (#6386): the consumers are `set -uo` runners
# that read an empty `$(live_daemon_pidfiles_present)` as "no daemon" and RUN
# the host-mutating suites, so a source that merely failed here — file missing,
# or a stale copy from an interrupted resync that predates the function — would
# silently drop this tier and disarm the guard. The function is what is
# checked, not the file.
# shellcheck source=repo-root.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/repo-root.sh"
if ! declare -F _find_workspace_root_from >/dev/null; then
    echo "live-daemon-guard.sh: the lib/repo-root.sh beside it does not define _find_workspace_root_from (missing or stale install; resync .loom/scripts) — refusing to run the pid-file guard without the workspace walk (#6386, #17153)" >&2
    exit 1
fi

# Every pid file a loom-daemon on THIS host could be recorded in, mirroring the
# resolution tiers the lifecycle scripts and the daemon use: the explicit
# LOOM_PID_FILE, the machine-level state home, the `<repo>/.loom` of the
# workspace / machine checkout / this checkout, and — via
# _find_workspace_root_from (#6420) — whatever the lifecycle scripts' own walk
# resolves from the caller's SCRIPT_DIR and from $PWD, including the
# `.git`-file (worktree -> main checkout) branch.
live_daemon_pidfile_candidates() {
    local root
    if [[ "${LOOM_CI_DAEMON_PIDFILE_CANDIDATES:-}" == "none" ]]; then
        return 0
    fi
    if [[ -n "${LOOM_CI_DAEMON_PIDFILE_CANDIDATES:-}" ]]; then
        printf '%s\n' "${LOOM_CI_DAEMON_PIDFILE_CANDIDATES//:/$'\n'}"
        return 0
    fi
    [[ -n "${LOOM_PID_FILE:-}" ]] && printf '%s\n' "$LOOM_PID_FILE"
    printf '%s\n' "$HOME/.loom/.daemon.pid"
    [[ -n "${LOOM_WORKSPACE:-}" ]] && printf '%s\n' "$LOOM_WORKSPACE/.loom/.daemon.pid"
    [[ -n "${LOOM_MACHINE_CHECKOUT:-}" ]] && printf '%s\n' "$LOOM_MACHINE_CHECKOUT/.loom/.daemon.pid"
    printf '%s\n' "$REPO_ROOT/.loom/.daemon.pid"
    # The workspace walk itself (#6420) — from the caller's own script location
    # and from the cwd the caller inherits, since that is the tier the
    # lifecycle scripts resolve. Duplicates are harmless (the consumer sorts -u).
    if root="$(_find_workspace_root_from "$SCRIPT_DIR")"; then printf '%s\n' "$root/.loom/.daemon.pid"; fi
    if root="$(_find_workspace_root_from "$PWD")"; then printf '%s\n' "$root/.loom/.daemon.pid"; fi
    return 0
}

# Only the bare dispatcher runs the reconciliation tick. A recycled pid
# can belong to another executable or to a loom-daemon CLI subcommand.
live_daemon_pid_is_daemon() (
    set -o pipefail
    local pid="${1:-}" stat comm args trim='s/^[[:space:]]*//; s/[[:space:]]*$//'
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    stat="$(ps -o stat= -p "$pid" 2>/dev/null | sed "$trim")" || return 1
    [[ -n "$stat" && "$stat" != Z* ]] || return 1
    # -ww keeps long paths and trailing arguments visible on both macOS and Linux.
    comm="$(ps -ww -o comm= -p "$pid" 2>/dev/null | sed "$trim")" || return 1
    [[ "${comm##*/}" == loom-daemon ]] || return 1
    args="$(ps -ww -o args= -p "$pid" 2>/dev/null | sed "$trim")" || return 1
    [[ "${args##*/}" == loom-daemon && "$args" != *loom-daemon[[:space:]]* ]]
)

# Print each existing candidate with its pid and dispatcher status.
# Existence alone is the trigger, not liveness: the lifecycle suites `rm -f`
# the pid file they resolve, so even a stale one is state this host owns and
# these suites must not silently delete.
#
# Deliberately NOT a second `pgrep -f '(^|/)loom-daemon$'` tier. It looks like
# free defence-in-depth ("catch a daemon whose pid file was already deleted"),
# but on macOS — the platform this fleet's dispatcher runs on — `pgrep -f`
# could not see the live daemon at all when this was measured (2026-08-17: the
# daemon was up, `ps` showed `/Users/…/.local/bin/loom-daemon`, and every
# `pgrep -f` pattern matching it returned nothing). A safety tier that silently
# matches nothing is worse than no tier: it invites exactly the "the guard has
# it covered" confidence that made the #6386 incident possible. The pid-file
# tiers above were verified to fire on a real fleet host. (The lifecycle
# scripts' own last-resort `pgrep` tier is subject to the same limitation — it
# is a best-effort recovery path there, never a safety guarantee.)
live_daemon_pidfiles_present() {
    local path pid
    while IFS= read -r path; do
        [[ -n "$path" && -f "$path" ]] || continue
        pid="$(tr -dc '0-9' < "$path" 2>/dev/null | head -c 12)" || pid=""
        if live_daemon_pid_is_daemon "$pid"; then
            printf '%s (pid %s, ALIVE)\n' "$path" "$pid"
        elif [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            printf '%s (pid %s, not loom-daemon)\n' "$path" "$pid"
        else
            printf '%s (pid %s, not running)\n' "$path" "${pid:-?}"
        fi
    done < <(live_daemon_pidfile_candidates | awk 'NF' | sort -u)
}
