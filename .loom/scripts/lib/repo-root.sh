#!/bin/bash
# repo-root.sh - repo-root helper + retired-entry-point shim.
#
# Formerly loom-tools.sh in this directory (renamed in #12941 so the name no
# longer collides with the `loom-tools` executable); loom-tools.sh is now a thin
# alias that sources this file until Phase 4 of epic #12708.
#
# ZERO PYTHON as of epic #4081 Phase 4 (#4557).
#
# This library used to locate the Python `loom-tools` package (source checkout,
# `.venv/`, or a pip/pipx-installed console script) and dispatch into it via
# `run_loom_tool <cli> <module>` — an exec of `python3 -m loom_tools.<module>`
# with a PYTHONPATH pointing at `loom-tools/src`, falling back to an
# editable-install instruction when nothing was found.
#
# That Python package (`loom_tools`) is retired. Everything it provided is now either:
#   - a native `loom-daemon` subcommand (tokens, clean, cleanup, forge, claim,
#     checkpoint, agent-spawn, agent-wait, status, stats, usage, resolve-model,
#     validate-phase, recover-orphans, …) — the thin bash stubs for those live
#     in defaults/scripts/ and source lib/script-helper.sh, NOT this file; or
#   - deleted outright as a no-op / unreferenced module.
#
# The last surviving Python module, the opt-in `loom-search` semantic-search
# feature, was itself retired in #4970 (see defaults/docs/semantic-search.md)
# per the operator's RETIRE decision on #4608 — there is no Python left in
# this repo at all now.
#
# What is still live here: `_find_repo_root`, THE project-root resolver every
# shipped script and guard goes through (agent-spawn.sh, agent-wait.sh,
# spawn-worker.sh, lib/script-helper.sh, the guards, the clean/cleanup/…
# stubs), and `_find_workspace_root_from`, the ONE `.loom`-directory walk the
# lifecycle entry points and lib/live-daemon-guard.sh resolve their workspace
# through (#17153). `run_loom_tool` survives only as a loud, non-silent failure
# shim so an out-of-tree script in a repo carrying an older Loom install gets an
# actionable "use loom-daemon <cmd>" message instead of an opaque
# `python3: No module named loom_tools`.
#
# See docs/adr/0013-loom-tools-python-retirement.md.

# _find_repo_root — echo the PROJECT root: the repo the caller is working in.
# Returns 1 with nothing on stdout when neither tier resolves, so the caller
# chooses its own fallback (every caller already has one).
#
# Resolution is independent of where this library, or the script that sourced
# it, lives. In a linked install `.loom/scripts` is a symlink into the
# machine's Loom payload, so a walk up from the script directory lands in the
# INSTALL and answers with it (#16397, parent #16387). One rule, two tiers:
#
#   1. $LOOM_PROJECT_ROOT — the worktree-aware workspace root the hook wiring
#      hands every hook (defaults/hooks/hook-wiring.sh, init/hook_wiring.rs).
#   2. `git rev-parse --show-toplevel` from the cwd — the caller's own git
#      root. Inside a linked worktree that is the worktree itself, which is
#      what a copy-mode install already yielded from `<worktree>/.loom/scripts/..`.
#
# Takes no argument on purpose: a caller that passes its own script directory
# is reintroducing the location-dependence this function exists to remove.
_find_repo_root() {
    if [[ -n "${LOOM_PROJECT_ROOT:-}" ]]; then
        echo "$LOOM_PROJECT_ROOT"
        return 0
    fi
    local root
    root="$(git rev-parse --show-toplevel 2>/dev/null)" || return 1
    [[ -n "$root" ]] || return 1
    echo "$root"
}

# _find_guard_root — echo the root a GUARD HOOK trusts. Same tier 1 as
# _find_repo_root, but tier 2 is the MAIN checkout (`git rev-parse
# --path-format=absolute --git-common-dir`, then its parent — the rule
# hook-wiring.sh uses), never the cwd's worktree. A linked worktree is
# agent-writable, so a guard resolving its replacement
# (`<root>/.claude/skills/repo/hooks/guard-destructive.sh`) or its toggles
# (`<root>/.loom/config.json`) from it would read files planted by the agent
# the guard constrains. Only guards call this; ordinary scripts keep
# _find_repo_root so they still act on the worktree they run in.
_find_guard_root() {
    if [[ -n "${LOOM_PROJECT_ROOT:-}" ]]; then
        echo "$LOOM_PROJECT_ROOT"
        return 0
    fi
    local common root
    common="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" || return 1
    [[ -n "$common" ]] || return 1
    root="$(cd "$common/.." 2>/dev/null && pwd -P)" || return 1
    [[ -n "$root" ]] || return 1
    echo "$root"
}

# _find_workspace_root_from [<dir>] — echo the LOOM WORKSPACE root: walk up
# from <dir> (default $PWD) and stop at the first of
#
#   * a `.loom` DIRECTORY -> that dir is the workspace root, or
#   * a `.git` FILE       -> a linked worktree, whose gitdir names the MAIN
#                           checkout; that checkout is the root when IT has a
#                           `.loom/`.
#
# One body for every entry point that gates on a `.loom` directory —
# .loom/bin/loom, cli/loom-{start,stop,status,logs,help}.sh, start-/stop-
# daemon.sh, cli/loom-daemon-stop.sh, probe-tokens.sh,
# cli/safehoused-service.sh and lib/live-daemon-guard.sh — where eleven
# private copies of this walk used to drift (#17153). The Rust port that
# keeps parity with it is daemon_start::paths::find_repo_root.
#
# NOT _find_repo_root, on purpose (#13421 option (a)): that resolver answers
# the PROJECT root (git toplevel / $LOOM_PROJECT_ROOT) and a `.loom` directory
# is no signal at all there (#16397). Here the `.loom`-only match IS the
# contract — the suites build workspaces from a bare `.loom/` — and the origin
# is $PWD or an explicit <dir>, never this library's own location.
#
# Prints the root and returns 0; returns 1 with nothing on stdout when the
# walk finds neither. Not-found is the caller's to shape: a `set -e` script
# writes `REPO_ROOT="$(_find_workspace_root_from || true)"` and tests -z.
_find_workspace_root_from() {
    local dir="${1:-$PWD}" gitdir main_repo
    while [[ -n "$dir" && "$dir" != "/" ]]; do
        if [[ -d "$dir/.loom" ]]; then printf '%s\n' "$dir"; return 0; fi
        if [[ -f "$dir/.git" ]]; then
            gitdir=$(sed 's/^gitdir: //' "$dir/.git" 2>/dev/null)
            if [[ -n "$gitdir" ]]; then
                main_repo=$(dirname "$(dirname "$(dirname "$gitdir")")")
                if [[ -d "$main_repo/.loom" ]]; then printf '%s\n' "$main_repo"; return 0; fi
            fi
        fi
        dir="$(dirname "$dir")"
    done
    return 1
}

# _find_common_dir_work_tree <common-dir> — the work tree git reports from inside
# <common-dir> (`core.worktree`); returns 1 when it records none. The caller's
# GIT_DIR and GIT_WORK_TREE describe the caller's checkout and override `-C`, so
# they are dropped for this probe.
_find_common_dir_work_tree() {
    (unset GIT_DIR GIT_WORK_TREE; git -C "$1" rev-parse --show-toplevel 2>/dev/null)
}

# _find_linked_worktree_main [<dir>] — echo the MAIN checkout's root when <dir>
# (default $PWD) is inside a LINKED worktree. Returns 1 with nothing on stdout
# for a primary checkout, and when git cannot answer.
#
# The test is git's own: a linked worktree's git dir differs from the common
# git dir (the rule in loom-daemon/src/worktree_cli/check.rs). A `.git` FILE is
# not that test. A submodule and a `git init --separate-git-dir` repo carry one
# in their PRIMARY checkout, and for both the first record of `git worktree
# list` names the metadata directory, not a checkout (#17626).
#
# The main checkout is the common dir's own work tree when it records one
# (`core.worktree`, as a submodule does), else the directory holding `.git`.
# A common dir that is neither (bare, or a separate git dir with no recorded
# work tree) is echoed as it is, which is what `git worktree list` reports.
_find_linked_worktree_main() {
    local dir="${1:-$PWD}" raw git_dir common_dir main
    raw="$(git -C "$dir" rev-parse --git-dir 2>/dev/null)" || return 1
    [[ -n "$raw" ]] || return 1
    git_dir="$(CDPATH='' cd "$dir" 2>/dev/null && CDPATH='' cd "$raw" 2>/dev/null && pwd -P)" || return 1
    raw="$(git -C "$dir" rev-parse --git-common-dir 2>/dev/null)" || return 1
    [[ -n "$raw" ]] || return 1
    common_dir="$(CDPATH='' cd "$dir" 2>/dev/null && CDPATH='' cd "$raw" 2>/dev/null && pwd -P)" || return 1
    [[ -n "$git_dir" && -n "$common_dir" && "$git_dir" != "$common_dir" ]] || return 1
    main="$(_find_common_dir_work_tree "$common_dir")" || main=""
    [[ -n "$main" ]] || main="${common_dir%/.git}"
    printf '%s\n' "$main"
}

# _find_main_checkout_root [<dir>] — echo the root of the MAIN checkout of the
# repository <dir> (default $PWD) is in: the main checkout for a linked
# worktree, and the checkout's own toplevel otherwise, wherever its metadata
# lives. A <dir> inside git metadata (`<checkout>/.git/hooks`) answers with the
# checkout that metadata belongs to. Returns 1 with nothing on stdout when no
# checkout can be identified: outside a repository, and in the metadata of a
# bare repo or of a separate git dir with no recorded work tree.
_find_main_checkout_root() {
    local dir="${1:-$PWD}" root raw common_dir
    if [[ "$(git -C "$dir" rev-parse --is-inside-git-dir 2>/dev/null)" == "true" ]]; then
        raw="$(git -C "$dir" rev-parse --git-common-dir 2>/dev/null)" || return 1
        [[ -n "$raw" ]] || return 1
        common_dir="$(CDPATH='' cd "$dir" 2>/dev/null && CDPATH='' cd "$raw" 2>/dev/null && pwd -P)" || return 1
        if ! root="$(_find_common_dir_work_tree "$common_dir")"; then
            [[ "$common_dir" == */.git ]] || return 1
            [[ "$(git -C "$common_dir" config --bool core.bare 2>/dev/null)" != "true" ]] || return 1
            root="${common_dir%/.git}"
        fi
        [[ -n "$root" ]] || return 1
        printf '%s\n' "$root"
        return 0
    fi
    if root="$(_find_linked_worktree_main "$dir")"; then
        printf '%s\n' "$root"
        return 0
    fi
    root="$(git -C "$dir" rev-parse --show-toplevel 2>/dev/null)" || return 1
    [[ -n "$root" ]] || return 1
    printf '%s\n' "$root"
}

# Retired dispatcher. Prints a migration message and exits 1 — it never looks
# for, or runs, Python.
#
# Arguments (kept for signature compatibility with the pre-#4557 callers):
#   $1 - former CLI suffix (e.g. "tokens" for the old `loom-tokens`)
#   $2 - former Python module path (e.g. "tokens.cli"); unused
run_loom_tool() {
    local cli_name="${1:-}"

    echo "[ERROR] run_loom_tool is retired (epic #4081 Phase 4, #4557)." >&2
    echo "" >&2
    echo "The retired Python package 'loom_tools' no longer exists. Loom's orchestration" >&2
    echo "layer is the native 'loom-daemon' binary plus bash scripts." >&2
    echo "" >&2
    if [[ -n "$cli_name" ]]; then
        echo "  was:  loom-${cli_name} ..." >&2
        echo "  now:  loom-daemon ${cli_name} ...   (see 'loom-daemon --help')" >&2
    else
        echo "  Run 'loom-daemon --help' for the native subcommand list." >&2
    fi
    echo "" >&2
    echo "If stale 'loom-*' console scripts from an old editable install are still" >&2
    echo "on PATH, remove them — they shadow the real binary (incident #4079)." >&2
    echo "'.loom/scripts/cli/loom-daemon-update.sh' warns about them, and" >&2
    echo "'loom-daemon --version' reports which binary you actually have." >&2

    exit 1
}
