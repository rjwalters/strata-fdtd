#!/usr/bin/env bash
# spawn-generic.sh - Tier-3 "generic passthrough" runtime adapter TEMPLATE
# (issue #4780, epic #4167).
#
# This is NOT a tier-1/tier-2 adapter. It is the shared shape a low-trust,
# unverified CLI is wired through when the operator wants to try it against a
# READ-ONLY role (Judge, Curator, Guide, Auditor) without first writing a full
# guardrail-parity document. It satisfies only TWO of the seven contract
# points in `defaults/docs/runtime-adapters.md`:
#
#   1. Spawn                 — headless prompt execution -> exit code.
#   3. Error classification  — generic-transient FALLTHROUGH only; no
#                               per-provider pattern table is written for a
#                               tier-3 runtime (see classify-error.sh).
#
# Every other contract point (model mapping, usage accounting, instruction
# format, permission/sandbox mapping, capability declaration) is deliberately
# NOT implemented for tier-3 — that is what keeps it "unverified" rather than
# "tier-2, gapped". The mechanism that makes this safe is contract point 7:
# a tier-3 runtime's capability manifest (`defaults/runtimes/<name>.json`)
# declares `worktreeIsolation: "no"` EXPLICITLY (not "partial" — there is no
# ambiguity to record), so `check-runtime-capabilities.sh` fails closed for
# every role whose `runtimeRequirements` includes `worktreeIsolation`
# (Builder, Doctor) by the SAME mechanism that already keeps Codex's
# `partial` out of Builder. No new enforcement code was needed for this: the
# checker already treats anything other than exactly "yes" as unmet.
#
# This script is a TEMPLATE, not a single fixed adapter: it is driven
# entirely by environment variables so one shared implementation backs many
# thin per-CLI wrappers (`spawn-<cli>.sh`, e.g. `spawn-aider.sh`, the worked
# example shipped alongside this file). A wrapper pins the underlying binary
# name and prompt-delivery flag, then `exec`s this script:
#
#   #!/usr/bin/env bash
#   LOOM_GENERIC_RUNTIME_NAME="aider" \
#   LOOM_GENERIC_CLI_BIN="${LOOM_GENERIC_CLI_BIN:-aider}" \
#   LOOM_GENERIC_PROMPT_FLAG="${LOOM_GENERIC_PROMPT_FLAG:---message}" \
#       exec "$(dirname "${BASH_SOURCE[0]}")/spawn-generic.sh" "$@"
#
# `spawn-worker.sh` resolves `spawn-<runtime>.sh` by name and needs no change
# to dispatch a tier-3 runtime — the dispatch seam already generalizes.
#
# Env vars:
#   LOOM_GENERIC_RUNTIME_NAME  Required. The logical runtime name used in log
#                              lines and as the `classify_error` provider
#                              argument (which resolves to NO pattern table,
#                              i.e. the generic-transient fallthrough).
#   LOOM_GENERIC_CLI_BIN       Required. The underlying CLI binary to exec
#                              (looked up on PATH).
#   LOOM_GENERIC_PROMPT_FLAG   Optional. The flag the underlying CLI uses for
#                              non-interactive prompt delivery (e.g.
#                              `--message`). When unset, the prompt is
#                              delivered as the final POSITIONAL argument
#                              instead (no flag emitted).
#   LOOM_GENERIC_MODEL_FLAG    Optional. The flag the underlying CLI uses for
#                              model selection (e.g. `--model`). When unset,
#                              `LOOM_MODEL` is silently NOT forwarded (the
#                              contract's "omit, no error" facet — tier-3 has
#                              no logical-tier mapping).
#   LOOM_GENERIC_NO_EXEC       Test/CI hook: print the argv this script WOULD
#                              run (prefixed `spawn-generic would-exec:`) and
#                              exit 0. Never touches the real CLI.
#   LOOM_SWEEP_NICE / LOOM_SWEEP_NICENESS / LOOM_SWEEP_TASKPOLICY_CLASS
#                              Scheduling priority, applied the same way
#                              spawn-claude.sh / spawn-codex.sh apply it
#                              (issue #4233) — a runner-level re-exec covers
#                              the whole tree with no double-apply.
#   LOOM_AGENT_SCOPE / LOOM_AGENT_SCOPE_UNIT
#                              Per-launch containment scope (issue #16272): the
#                              CLI runs inside a transient `systemd-run --user
#                              --scope` under loom-agents.slice, built by
#                              lib/agent-scope.sh (the one helper
#                              spawn-claude.sh and spawn-codex.sh use too).
#                              `LOOM_AGENT_SCOPE=0` turns it off; with no
#                              reachable systemd --user manager (macOS) the
#                              launch falls back to a plain exec, with a
#                              warning.
#
# Usage:
#   -p "your prompt" / --prompt "your prompt"   Deliver a headless prompt.
#   Every other argument is forwarded to the underlying CLI verbatim.
#
# NOTE: this file's own basename makes `LOOM_RUNTIME=generic` resolve through
# spawn-worker.sh's dispatch seam, same as any other spawn-<runtime>.sh. That
# is expected but not directly useful: with neither env var pinned it exits
# 78 immediately (see below). Always dispatch through a per-CLI wrapper (like
# spawn-aider.sh) that pins both, not through `LOOM_RUNTIME=generic` directly.
#
# NOT implemented (by design — this is the point of tier-3):
#   - No token pool / account rotation (usage accounting, contract point 4).
#   - No transcript (cost fidelity degrades to `none`, per the usage-
#     accounting contract's degraded-fidelity clause).
#   - No sandbox/guard mapping (contract point 6) and therefore NO guardrail-
#     parity document — refused for worktree-mutating roles by construction
#     via the capability manifest instead of by a documented residual gap.
#   - No custom error-classification pattern table (contract point 3 beyond
#     the generic fallthrough) — a tier-3 runtime's failures resolve through
#     `classify_error`'s exit-code-first engine and its unmatched-provider
#     fallthrough (RECOVERABLE), same as any truly unknown provider today.

set -euo pipefail

RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${BLUE}[$(date -u '+%Y-%m-%dT%H:%M:%SZ')]${NC} $*" >&2; }
log_warn() { echo -e "${YELLOW}[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] WARN${NC} $*" >&2; }
log_error() { echo -e "${RED}[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] ERROR${NC} $*" >&2; }

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' | sed '$d'
    exit 0
fi

RUNTIME_NAME="${LOOM_GENERIC_RUNTIME_NAME:-}"
CLI_BIN="${LOOM_GENERIC_CLI_BIN:-}"

if [[ -z "$RUNTIME_NAME" ]]; then
    log_error "LOOM_GENERIC_RUNTIME_NAME is required (a tier-3 wrapper must pin it before exec'ing this template)."
    exit 78  # EX_CONFIG
fi
if [[ -z "$CLI_BIN" ]]; then
    log_error "LOOM_GENERIC_CLI_BIN is required (a tier-3 wrapper must pin the underlying CLI binary name)."
    exit 78  # EX_CONFIG
fi

# --- Sweep/role-runner scheduling priority (issue #4233) ---
if [[ -z "${LOOM_SWEEP_NICED:-}" && "${LOOM_SWEEP_NICE:-1}" != "0" ]]; then
    _sweep_niceness="${LOOM_SWEEP_NICENESS:-10}"
    _sweep_taskpolicy_class="${LOOM_SWEEP_TASKPOLICY_CLASS:-}"
    if [[ -n "$_sweep_taskpolicy_class" ]] && command -v taskpolicy >/dev/null 2>&1; then
        taskpolicy -c "$_sweep_taskpolicy_class" -p $$ >/dev/null 2>&1 \
            && log_info "spawn-generic($RUNTIME_NAME): applied taskpolicy -c $_sweep_taskpolicy_class (issue #4233)" \
            || log_warn "spawn-generic($RUNTIME_NAME): taskpolicy -c $_sweep_taskpolicy_class failed (non-fatal)"
    fi
    if [[ "$_sweep_niceness" != "0" ]] && command -v nice >/dev/null 2>&1; then
        export LOOM_SWEEP_NICED=1
        exec nice -n "$_sweep_niceness" "$0" "$@"
    fi
fi

log_info "spawn-generic: runtime=$RUNTIME_NAME bin=$CLI_BIN tier=3 LOOM_SWEEP_CLAIM_OWNED=${LOOM_SWEEP_CLAIM_OWNED:-unset}"

# --- Argument parsing (contract point 1: args passthrough + prompt delivery) ---
PROMPT=""
HAS_PROMPT=false
PASSTHROUGH_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--prompt)
            if [[ $# -lt 2 ]]; then
                log_error "$1 requires a value"
                exit 78  # EX_CONFIG
            fi
            PROMPT="$2"
            HAS_PROMPT=true
            shift 2
            ;;
        -p=*)
            PROMPT="${1#-p=}"
            HAS_PROMPT=true
            shift
            ;;
        --prompt=*)
            PROMPT="${1#--prompt=}"
            HAS_PROMPT=true
            shift
            ;;
        --dangerously-skip-permissions|--use-wrapper|--effort|--effort=*)
            # Loom's runner-neutral conventions. A tier-3 template has no
            # sandbox/effort mapping to translate them into, so they are
            # CONSUMED (never forwarded) rather than passed through
            # unrecognized to an underlying CLI that does not understand
            # them. --effort takes a value; consume it too.
            case "$1" in
                --effort)
                    if [[ $# -ge 2 ]]; then shift; fi
                    ;;
            esac
            shift
            ;;
        --)
            shift
            PASSTHROUGH_ARGS+=("$@")
            break
            ;;
        *)
            PASSTHROUGH_ARGS+=("$1")
            shift
            ;;
    esac
done

# --- Model mapping (contract point 2: minimalism, matches spawn-codex.sh) ---
if [[ -n "${LOOM_GENERIC_MODEL_FLAG:-}" && -n "${LOOM_MODEL:-}" ]]; then
    PASSTHROUGH_ARGS+=("$LOOM_GENERIC_MODEL_FLAG" "$LOOM_MODEL")
    log_info "spawn-generic($RUNTIME_NAME): model=$LOOM_MODEL (via $LOOM_GENERIC_MODEL_FLAG)"
else
    log_info "spawn-generic($RUNTIME_NAME): model=default (no LOOM_GENERIC_MODEL_FLAG configured; LOOM_MODEL not forwarded)"
fi

# --- Service tier (issue #14141): no equivalent here ---
# LOOM_SERVICE_TIER maps to a Claude/Codex launch setting only. A tier-3
# template has nothing to translate it into, so it is ignored with ONE warning
# (never a failure) rather than silently dropped.
if [[ -n "${LOOM_SERVICE_TIER:-}" ]]; then
    log_warn "spawn-generic($RUNTIME_NAME): LOOM_SERVICE_TIER='$LOOM_SERVICE_TIER' has no equivalent for this runtime; ignoring it"
fi

# --- Non-stock `/loom:<role>` prompt expansion for Tier-3 adapters (`agy`, etc.; #17339) ---
# Under `"stock"` (the default), passthrough argv is untouched byte-for-byte.
# Under `"minimal"`, `"freehand"`, or `"auto"`, `/loom:<role> [args]` expands into
# the `<3.5 KB` minimal role contract + truthful `Time budget:` header from the
# trusted primary checkout (`--git-common-dir` parent, never an untrusted PR worktree).
_resolve_generic_trusted_workspace() {
    if [[ -n "${LOOM_WORKSPACE:-}" && -d "${LOOM_WORKSPACE}" ]]; then
        (cd "$LOOM_WORKSPACE" && pwd -P)
        return 0
    fi
    local _gc=""
    if _gc="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" && [[ -n "$_gc" && -d "$_gc/.." ]]; then
        (cd "$_gc/.." && pwd -P)
        return 0
    fi
    if _gc="$(git rev-parse --show-toplevel 2>/dev/null)" && [[ -n "$_gc" && -d "$_gc" ]]; then
        (cd "$_gc" && pwd -P)
        return 0
    fi
    pwd -P
}

if [[ "$HAS_PROMPT" == "true" && "$PROMPT" == /loom:* && -f "${_SCRIPT_DIR}/lib/expand-role-prompt.sh" ]]; then
    # shellcheck source=./lib/expand-role-prompt.sh
    source "${_SCRIPT_DIR}/lib/expand-role-prompt.sh"
    _gen_ws="$(_resolve_generic_trusted_workspace)"
    _gen_role="$(loom_extract_prompt_role "$PROMPT")"
    _gen_req="$(loom_read_configured_prompt_profile "$_gen_ws" "$_gen_role")"
    _gen_eff="$(loom_resolve_effective_prompt_profile "$_gen_req" "$RUNTIME_NAME" "${LOOM_MODEL:-}" "$PROMPT" "$_gen_ws")"
    if [[ "$_gen_eff" == "minimal" || "$_gen_eff" == "freehand" ]]; then
        _gen_expanded="$(loom_expand_role_prompt "$PROMPT" "$_gen_ws" "$_gen_eff")"
        _gen_max_bytes="${LOOM_GENERIC_MAX_ARGV_PROMPT_BYTES:-100000}"
        _gen_exp_bytes="$(LC_ALL=C printf '%s' "$_gen_expanded" | wc -c | tr -d '[:space:]')"
        if (( _gen_exp_bytes <= _gen_max_bytes )); then
            PROMPT="$_gen_expanded"
            log_info "spawn-generic($RUNTIME_NAME): promptProfile=$_gen_eff role=${_gen_role:-none} expanded_bytes=$_gen_exp_bytes"
        else
            log_warn "spawn-generic($RUNTIME_NAME): expanded prompt for role=${_gen_role:-none} is ${_gen_exp_bytes}B (> ${_gen_max_bytes}B MAX_ARG_STRLEN guard); keeping unexpanded prompt"
        fi
        unset _gen_expanded _gen_max_bytes _gen_exp_bytes
    fi
    unset _gen_ws _gen_role _gen_req _gen_eff
fi

# --- Prompt delivery: configured flag, else positional (last argv element) ---
# The guarded ${arr[@]+"${arr[@]}"} expansion (matches spawn-codex.sh) avoids
# an "unbound variable" error under `set -u` on bash 3.2 (macOS's default
# /bin/bash) when PASSTHROUGH_ARGS is a declared-but-empty array.
CLI_ARGS=(${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})
if [[ "$HAS_PROMPT" == "true" ]]; then
    if [[ -n "${LOOM_GENERIC_PROMPT_FLAG:-}" ]]; then
        CLI_ARGS+=("$LOOM_GENERIC_PROMPT_FLAG" "$PROMPT")
    else
        CLI_ARGS+=("$PROMPT")
    fi
fi

# --- Test/CI hook: surface the resolved argv without touching the real CLI ---
if [[ -n "${LOOM_GENERIC_NO_EXEC:-}" ]]; then
    echo "# LOOM_CLI_START runtime=$RUNTIME_NAME" >&2
    echo "spawn-generic would-exec: $CLI_BIN ${CLI_ARGS[*]}"
    exit 0
fi

# --- Runtime-missing failure (contract point 1) ---
if ! command -v -- "$CLI_BIN" >/dev/null 2>&1 && [[ "$CLI_BIN" != */* || ! -e "$CLI_BIN" ]]; then
    log_error "'$CLI_BIN' command not found in PATH."
    log_error "Tier-3 runtime '$RUNTIME_NAME' has no Loom-managed install step — install it yourself and retry."
    exit 127
fi

# --- Per-launch containment scope (issue #16272) ---
# The CLI runs in a cgroup of its own (loom-agents.slice, loom-agent-*.scope,
# MemoryMax + OOMPolicy=continue) the way spawn-claude.sh runs `claude` in
# one, so a tier-3 run that outgrows its memory dies inside its own scope
# instead of inside the daemon's cgroup (#16270). One shared helper, not a
# copy of the Claude block. Placed after the test hook and the binary check
# so neither creates a scope for a launch that never runs.
LOOM_AGENT_SCOPE_WRAP=()
# An adapter can isolate its CLI's home while the scope policy still reads
# the caller's machine defaults and peak history.
_scope_home="${LOOM_GENERIC_SCOPE_HOME-${HOME:-}}"
_scope_workspace="${LOOM_GENERIC_SCOPE_WORKSPACE:-${LOOM_PROJECT_ROOT:-}}"
unset LOOM_GENERIC_SCOPE_HOME LOOM_GENERIC_SCOPE_WORKSPACE
if [[ -f "$_SCRIPT_DIR/lib/agent-scope.sh" ]]; then
    # shellcheck source=./lib/agent-scope.sh
    source "$_SCRIPT_DIR/lib/agent-scope.sh"
    # Direct template callers have no manifest handoff. Prefer the Loom
    # workspace, with WORKSPACE as a fallback for older callers.
    if [[ -z "$_scope_workspace" ]]; then
        _scope_workspace="$(LOOM_WORKSPACE="${LOOM_WORKSPACE:-${WORKSPACE:-}}" _resolve_generic_trusted_workspace)"
    fi
    HOME="$_scope_home" loom_agent_scope_wrap "spawn-generic($RUNTIME_NAME)" "$CLI_BIN" "$_scope_workspace"
    loom_agent_scope_report "spawn-generic($RUNTIME_NAME)"
    # The unit name is baked into the wrap; left in the environment it would
    # make a nested spawn reuse, and collide with, this launch's unit.
    unset LOOM_AGENT_SCOPE_UNIT
else
    log_warn "spawn-generic($RUNTIME_NAME): lib/agent-scope.sh not found; running with NO scope, so the CLI is not memory-contained (issue #16272)"
fi

# --- Dispatch ---
# Interactive (no prompt): a plain pid-preserving exec, stdin untouched.
if [[ "$HAS_PROMPT" != "true" ]]; then
    echo "# LOOM_CLI_START runtime=$RUNTIME_NAME" >&2
    exec ${LOOM_AGENT_SCOPE_WRAP[@]+"${LOOM_AGENT_SCOPE_WRAP[@]}"} "$CLI_BIN" ${CLI_ARGS[@]+"${CLI_ARGS[@]}"}
fi

# A headless CLI gets EOF on stdin and a single non-terminal output pipe,
# even when the caller is at a terminal. Stream both channels to the caller
# so the launcher never holds the transcript outside the CLI's memory scope.
set +e
echo "# LOOM_CLI_START runtime=$RUNTIME_NAME" >&2
${LOOM_AGENT_SCOPE_WRAP[@]+"${LOOM_AGENT_SCOPE_WRAP[@]}"} "$CLI_BIN" ${CLI_ARGS[@]+"${CLI_ARGS[@]}"} </dev/null 2>&1 | cat
_pipe_status=("${PIPESTATUS[@]}")
_exit_code=${_pipe_status[0]}
set -e
# A CLI that succeeded but whose output could not be delivered (cat failed,
# e.g. ENOSPC or a closed pipe) must not report success: the caller would
# accept an empty or truncated result. The CLI's own non-zero status wins.
if [[ "$_exit_code" -eq 0 && "${_pipe_status[1]:-0}" -ne 0 ]]; then
    log_warn "spawn-generic($RUNTIME_NAME): CLI exited 0 but its output could not be delivered (relay exit ${_pipe_status[1]})"
    _exit_code=1
fi

# Tier-3 runtimes have no provider pattern table. Their SUCCESS, TIMEOUT and
# RECOVERABLE categories depend only on exit status (contract point 3).
_classifier_lib="${_SCRIPT_DIR}/lib/classify-error.sh"
if [[ -f "$_classifier_lib" ]]; then
    # shellcheck source=./lib/classify-error.sh
    source "$_classifier_lib"
    _category="$(classify_error "" "$_exit_code" "$RUNTIME_NAME")"
    # A CLI can end mid-line and the caller can merge stderr into stdout.
    printf '\n# LOOM_TERMINAL_RESULT v=1 provider=%s account=unknown category=%s exit_code=%s\n' \
        "$RUNTIME_NAME" "$_category" "$_exit_code" >&2
fi

exit "$_exit_code"
