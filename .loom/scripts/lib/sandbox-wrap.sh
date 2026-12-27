#!/usr/bin/env bash
# lib/sandbox-wrap.sh — the Landlock launcher prefix for a spawned harness
# (#17187, phase 2 of #17182; the launcher is `loom-daemon sandbox exec`, #17185).
#
# Source this file (do not exec). One call, `loom_sandbox_wrap <workspace>`,
# fills the global array SANDBOX_WRAP; a spawn script puts
# `${SANDBOX_WRAP[@]+"${SANDBOX_WRAP[@]}"}` in front of its terminal harness
# command (after the niceness / sleep-inhibit / CPU-quota wrappers, so the
# kernel rule is applied to the harness and nothing above it).
#
# ## The flag
#
#   LOOM_SWEEP_SANDBOX  >  runtimes.sandbox.enabled  >  off
#
# the same env > config > default shape as `runtimes.containment.*`
# (spawn-claude.sh). Off — the default — leaves SANDBOX_WRAP empty and prints
# nothing, so the harness argv is byte-identical to a build without this file.
#
# ## What the wrap grants
#
# `--worktree`  the session worktree: $LOOM_WORKTREE_PATH, else $PWD. It must be
#               a LINKED worktree (the launcher refuses a primary checkout);
#               anything else — an orchestrator started in the repo root, a
#               directory outside any repository — is not wrapped, and a
#               `# LOOM_SANDBOX status=skipped reason=...` line says why.
# `--cargo-target`  the Cargo target dir the session builds in, when it is set
#               and (after a best-effort mkdir -p) a directory.
# `--scratch`   the session scratch root (`loom-daemon scratch dir`'s root:
#               LOOM_GUARD_SCRATCH_ROOT, else guards.scratchRoot, else
#               $HOME/.cache/loom/session-scratch) and the harness state dir the
#               account selection moved off $HOME (CODEX_HOME, CLAUDE_CONFIG_DIR).
#               The launcher itself already grants $HOME/.claude|.codex|.gemini,
#               /tmp and $TMPDIR.
#
# ## Outcome
#
# Returns 0 and fills SANDBOX_WRAP, or leaves it empty (flag off, or skipped).
# Returns 78 (EX_CONFIG) with the flag ON when no loom-daemon that has
# `sandbox exec` is found: an operator who turned confinement on must not get
# an unconfined session. The launcher itself prints the one
# `# LOOM_SANDBOX status=<enforced|partial|unsupported> ...` line the daemon
# reads back from the sweep log (sweep_registry::containment_signal).

# requires-daemon: sandbox >= 0.20.109   #17185 — `sandbox exec`; needed only with the opt-in flag on, which probes for it and refuses (exit 78) below the floor.

# loom_sandbox_enabled <workspace> -> 0 when the flag resolves on.
loom_sandbox_enabled() {
    local workspace="$1" value="${LOOM_SWEEP_SANDBOX:-}" lib
    if [[ -z "$value" ]]; then
        lib="$(dirname "${BASH_SOURCE[0]}")/config-resolver.sh"
        if [[ -f "$lib" ]]; then
            # shellcheck source=./config-resolver.sh
            source "$lib"
            value="$(loom_config_get "$workspace" "runtimes.sandbox.enabled" "" 2>/dev/null || true)"
        fi
    fi
    case "$value" in
        1 | true | yes) return 0 ;;
    esac
    return 1
}

# loom_sandbox_skip <reason> -> the marker a skipped launch leaves in the log.
loom_sandbox_skip() {
    echo "# LOOM_SANDBOX status=skipped reason=$1" >&2
}

# loom_sandbox_wrap <workspace>
loom_sandbox_wrap() {
    local workspace="$1" worktree dir common gitdir bin scratch_root cfg
    SANDBOX_WRAP=()
    loom_sandbox_enabled "$workspace" || return 0

    worktree="${LOOM_WORKTREE_PATH:-$PWD}"
    if [[ ! -d "$worktree" ]]; then
        loom_sandbox_skip no-worktree
        return 0
    fi
    worktree="$(cd "$worktree" && pwd -P)"
    common="$(git -C "$worktree" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
    gitdir="$(git -C "$worktree" rev-parse --path-format=absolute --git-dir 2>/dev/null || true)"
    if [[ -z "$common" || -z "$gitdir" || "$common" == "$gitdir" ]]; then
        # Outside a repository, or a primary checkout: the launcher refuses
        # the latter, and a session launched there has no worktree to confine to.
        loom_sandbox_skip no-linked-worktree
        return 0
    fi

    if ! declare -F loom_resolve_self_daemon_bin >/dev/null 2>&1; then
        # shellcheck source=./locate-daemon-bin.sh
        source "$(dirname "${BASH_SOURCE[0]}")/locate-daemon-bin.sh"
    fi
    bin="$(loom_resolve_self_daemon_bin 2>/dev/null || true)"
    if [[ -z "$bin" ]] || ! "$bin" sandbox exec --help >/dev/null 2>&1; then
        echo "sandbox-wrap: the Landlock sandbox is enabled (runtimes.sandbox.enabled / LOOM_SWEEP_SANDBOX) but no loom-daemon with 'sandbox exec' was found (#17185). Refusing to start the session unconfined. Update loom-daemon, or disable the sandbox (LOOM_SWEEP_SANDBOX=0)." >&2
        return 78
    fi

    SANDBOX_WRAP=("$bin" sandbox exec --worktree "$worktree")

    dir="${CARGO_TARGET_DIR:-}"
    if [[ -n "$dir" ]]; then
        mkdir -p "$dir" 2>/dev/null || true
        [[ -d "$dir" ]] && SANDBOX_WRAP+=(--cargo-target "$dir")
    fi

    scratch_root="${LOOM_GUARD_SCRATCH_ROOT:-}"
    if [[ -z "$scratch_root" ]]; then
        # The resolver is only sourced by loom_sandbox_enabled when the flag
        # came from config; with LOOM_SWEEP_SANDBOX set it is still absent, and
        # skipping the lookup would silently ignore guards.scratchRoot.
        if ! declare -F loom_config_get >/dev/null 2>&1 && [[ -f "$(dirname "${BASH_SOURCE[0]}")/config-resolver.sh" ]]; then
            # shellcheck source=./config-resolver.sh
            source "$(dirname "${BASH_SOURCE[0]}")/config-resolver.sh"
        fi
    fi
    if [[ -z "$scratch_root" ]] && declare -F loom_config_get >/dev/null 2>&1; then
        cfg="$(loom_config_get "$workspace" "guards.scratchRoot" "" 2>/dev/null || true)"
        scratch_root="$cfg"
    fi
    [[ -n "$scratch_root" ]] || scratch_root="${HOME:-}/.cache/loom/session-scratch"
    for dir in "$scratch_root" "${CODEX_HOME:-}" "${CLAUDE_CONFIG_DIR:-}"; do
        [[ -n "$dir" && "$dir" == /* ]] || continue
        mkdir -p "$dir" 2>/dev/null || true
        [[ -d "$dir" ]] && SANDBOX_WRAP+=(--scratch "$dir")
    done
    SANDBOX_WRAP+=(--)
    return 0
}
