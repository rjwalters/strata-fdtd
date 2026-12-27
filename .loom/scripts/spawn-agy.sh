#!/usr/bin/env bash
# spawn-agy.sh - Tier-2 hook-guarded native adapter for Google's Antigravity
# CLI (`agy`, issue #17277; originally #14945).
#
# Launch shape (`cliBin`, `promptFlag`, `modelFlag`, `effortFlag`) lives in
# `defaults/runtimes/agy.json` and is resolved by `spawn-generic-launch.sh`.
# Per-launch containment and credential/environment setup live here:
#
#   1. Isolated per-launch HOME outside every checkout (`mktemp -d`), keeping
#      CLI logs, policy settings, and `hooks.json` isolated per launch, with
#      background self-update disabled by default
#      (`AGY_CLI_DISABLE_AUTO_UPDATE=true`, overridable by non-empty env).
#   2. Mandatory gemini credential pool (`loom-daemon >= 0.20.41`, #15532):
#      checks ONLY `LOOM_SPAWN_WORKER_DAEMON_BIN` before creating `HOME` or
#      running `agy`, failing closed at exit 78 if missing or below floor.
#      When `GEMINI_API_KEY` is unset and OAuth auth exists under the real
#      `$HOME/.gemini/antigravity-cli/antigravity-oauth-token`, copies it read-
#      only into the isolated `HOME` (omitting `"modelProvider": "gemini"`).
#   3. Tier-2 hook-guarded native mode (DEFAULT, issue #17277):
#      - Provisions `$AGY_HOME/.gemini/config/hooks.json` wiring `"loom-guards"`
#        to `guard-agy-bridge.sh --project-root <repo-root>` on `PreToolUse`,
#        `Stop`, and `PreInvocation`. Fails closed (exit 78) if
#        `guard-agy-bridge.sh` is missing/unreadable.
#      - Writes scoped `settings.json` (`--settings` and default CLI path)
#        allowing workspace/worktree `read_file` & `write_file` plus guarded
#        `command(*)`, so all roles — Curator/Guide/Champion/Auditor (`gh`,
#        `loom-daemon`) as well as Builder/Doctor/Judge (with or without
#        `LOOM_WORKTREE_PATH`) — operate under Loom's hook bridge.
#      - Exports `LOOM_AGENT_SESSION_PID="$$"`, forwards non-secret git/forge env
#        (`GIT_CONFIG_GLOBAL`, `GH_CONFIG_DIR`, `LOOM_GH_GATEWAY_DIR`), and
#        prepends `loom-daemon gh-shim path` onto `PATH` when available.
#   4. Legacy `--native-mcp` (`LOOM_AGY_CONTAINMENT=native-mcp`, #16158):
#      opt-in fallback preserving the original Tier-3 MCP containment profile
#      (`write_file(*)` / `command(*)` denied; worker roles routed via
#      `loom-daemon native-mcp` with mandatory `LOOM_WORKTREE_PATH`).
#   5. Usage stream & resolved model-alias forwarding (#16152) plus `--effort`
#      forwarding past `spawn-generic.sh`'s wrapper flag stripping.
#
# Usage:
#   LOOM_RUNTIME=agy .loom/scripts/spawn-worker.sh -p "your prompt"
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Capture the operator's real HOME before switching HOME to the per-launch
# isolated directory, so git config, gh config, and optional OAuth credentials
# can still be referenced cleanly.
_AGY_ORIG_HOME="${HOME:-}"
export LOOM_AGENT_SESSION_PID="$$"

# Refuse the launch: $1 names where the offending token came from, $2 is the
# token, $3 what it would do, $4 what to do instead.
_agy_refuse() {
    printf 'spawn-agy: refusing to launch (exit 78): [%s] %s %s.\n  REMEDIATION: %s\n' \
        "$1" "$2" "$3" "$4" >&2
    exit 78  # EX_CONFIG
}

# Background self-update kill switch, ahead of everything else: nothing this
# script runs may inherit an updater-enabled environment.
export AGY_CLI_DISABLE_AUTO_UPDATE="${AGY_CLI_DISABLE_AUTO_UPDATE:-true}"

# Mandatory-pool daemon floor (#15532): v0.20.41 (`0918138e9`) is the first
# release where `loom-daemon spawn-worker` enforces `agy`'s manifest
# `credentialPool`. Check ONLY the worker executable handed off for this
# launch, fail closed on any missing/unreadable/below-floor binary before
# creating the isolated HOME, and consume the private handoff variable so the
# CLI child never inherits it. Advisory preflight skip switches do not apply.
_AGY_DAEMON_FLOOR="0.20.41"
_AGY_WORKER_BIN="${LOOM_SPAWN_WORKER_DAEMON_BIN:-}"
unset LOOM_SPAWN_WORKER_DAEMON_BIN

_agy_version_ge() {
    local have="$1" floor="$2"
    local hm hn hp fm fn fp
    [[ "$have" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] || return 1
    hm="${BASH_REMATCH[1]}"; hn="${BASH_REMATCH[2]}"; hp="${BASH_REMATCH[3]}"
    [[ "$floor" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] || return 1
    fm="${BASH_REMATCH[1]}"; fn="${BASH_REMATCH[2]}"; fp="${BASH_REMATCH[3]}"
    if (( 10#$hm != 10#$fm )); then (( 10#$hm > 10#$fm )); return $?; fi
    if (( 10#$hn != 10#$fn )); then (( 10#$hn > 10#$fn )); return $?; fi
    (( 10#$hp >= 10#$fp ))
}

_agy_check_worker_floor() {
    local ver_out="" ver_rc=0 ver_line="" have_ver=""
    if [[ -z "$_AGY_WORKER_BIN" ]]; then
        _agy_refuse "daemon floor" "LOOM_SPAWN_WORKER_DAEMON_BIN is unset" \
            "because agy requires loom-daemon >= $_AGY_DAEMON_FLOOR to enforce its mandatory gemini credentialPool and a bare spawn-agy.sh invocation cannot establish which worker ran" \
            "launch via 'LOOM_RUNTIME=agy .loom/scripts/spawn-worker.sh -p ...', or update loom-daemon (>= $_AGY_DAEMON_FLOOR; .loom/scripts/cli/loom-daemon-update.sh --fetch) when invoking 'loom-daemon spawn-worker' directly"
    fi
    if [[ "$_AGY_WORKER_BIN" != /* || ! -f "$_AGY_WORKER_BIN" || ! -x "$_AGY_WORKER_BIN" ]]; then
        _agy_refuse "daemon floor" "'$_AGY_WORKER_BIN'" \
            "is not an executable absolute loom-daemon path (agy requires loom-daemon >= $_AGY_DAEMON_FLOOR)" \
            "launch via 'LOOM_RUNTIME=agy .loom/scripts/spawn-worker.sh -p ...' or roll this host (.loom/scripts/cli/loom-daemon-update.sh --fetch) to loom-daemon >= $_AGY_DAEMON_FLOOR"
    fi
    set +e
    ver_out="$("$_AGY_WORKER_BIN" --version 2>/dev/null </dev/null)"
    ver_rc=$?
    set -e
    if [[ "$ver_rc" -ne 0 ]]; then
        _agy_refuse "daemon floor" "'$_AGY_WORKER_BIN --version'" \
            "exited $ver_rc instead of reporting a usable loom-daemon >= $_AGY_DAEMON_FLOOR" \
            "roll this host (.loom/scripts/cli/loom-daemon-update.sh --fetch) or set LOOM_DAEMON_BIN to a working loom-daemon >= $_AGY_DAEMON_FLOOR, and launch via .loom/scripts/spawn-worker.sh"
    fi
    ver_line="${ver_out%%$'\n'*}"
    ver_line="${ver_line%$'\r'}"
    if [[ ! "$ver_line" =~ ^loom-daemon[[:space:]]+([0-9]+\.[0-9]+\.[0-9]+)([[:space:]]|$) ]]; then
        _agy_refuse "daemon floor" "'$_AGY_WORKER_BIN --version'" \
            "returned an unrecognized version string (expected 'loom-daemon <major.minor.patch>' >= $_AGY_DAEMON_FLOOR)" \
            "roll this host (.loom/scripts/cli/loom-daemon-update.sh --fetch) or set LOOM_DAEMON_BIN to loom-daemon >= $_AGY_DAEMON_FLOOR, and launch via .loom/scripts/spawn-worker.sh"
    fi
    have_ver="${BASH_REMATCH[1]}"
    if ! _agy_version_ge "$have_ver" "$_AGY_DAEMON_FLOOR"; then
        _agy_refuse "daemon floor" "'$_AGY_WORKER_BIN' (loom-daemon $have_ver)" \
            "predates loom-daemon >= $_AGY_DAEMON_FLOOR, the first release that enforces agy's mandatory gemini credentialPool" \
            "roll this host (.loom/scripts/cli/loom-daemon-update.sh --fetch) or build/pin LOOM_DAEMON_BIN to loom-daemon >= $_AGY_DAEMON_FLOOR before launching via .loom/scripts/spawn-worker.sh"
    fi
}

_agy_check_worker_floor

_AGY_CONTAINMENT="${LOOM_AGY_CONTAINMENT:-hooks}"
_AGY_EXPLICIT_EFFORT=""

# Screen one source of CLI-bound tokens against the pinned policy and collect
# surviving tokens, separating wrapper arguments and effort settings cleanly.
_agy_kept=()
_agy_filtered_argv=()
_agy_wrapper_args=()
_agy_passthru_args=()
_agy_in_double_dash=0

_agy_screen() {
    local tag="$1" label="$2"
    shift 2
    local arg name
    while [[ $# -gt 0 ]]; do
        arg="$1"
        if [[ "$tag" == "argv" && "$_agy_in_double_dash" -eq 1 ]]; then
            _agy_filtered_argv+=("$arg")
            _agy_passthru_args+=("$arg")
            shift
            continue
        fi
        if [[ "$tag" == "argv" && "$arg" == "--" ]]; then
            _agy_in_double_dash=1
            _agy_filtered_argv+=("--")
            shift
            continue
        fi
        name="${arg%%=*}"
        case "$name" in
            --native-mcp)
                _AGY_CONTAINMENT="native-mcp"
                shift
                continue
                ;;
            --settings)
                _agy_refuse "$label" "'$arg'" \
                    'names its own settings file, so the per-launch permission policy would not apply' \
                    'take it out; spawn-agy.sh binds --settings to the policy file it writes per launch'
                ;;
            --dangerously-skip-permissions)
                if [[ "$tag" == "argv" && "$arg" == "--dangerously-skip-permissions" ]]; then
                    _agy_filtered_argv+=("$arg")
                    _agy_wrapper_args+=("$arg")
                    shift
                    continue
                fi
                _agy_refuse "$label" "'$arg'" \
                    'auto-approves every tool call, contradicting the per-launch permission policy' \
                    'take it out; use the Tier-2 hooks.json guard bridge or pass the bare runner flag via spawn-worker'
                ;;
            --use-wrapper)
                if [[ "$tag" == "argv" && "$arg" == "--use-wrapper" ]]; then
                    _agy_filtered_argv+=("$arg")
                    _agy_wrapper_args+=("$arg")
                    shift
                    continue
                fi
                ;;
            --mode)
                _agy_refuse "$label" "'$arg'" \
                    'overrides the execution mode the per-launch settings pin' \
                    'take it out; the default mode is part of the pinned policy (issue #15474)'
                ;;
            --output-format)
                _agy_refuse "$label" "'$arg'" \
                    'sets its own output format, while the guarded launch keeps the stream-json its usage is read from' \
                    'take it out; spawn-agy.sh already passes --output-format stream-json'
                ;;
            --sandbox)
                case "$arg" in
                    --sandbox|--sandbox=true)
                        shift
                        continue
                        ;;
                    *)
                        _agy_refuse "$label" "'$arg'" \
                            'sets the terminal sandbox explicitly, while the guarded launch keeps containment as the bare flag' \
                            'take it out, or pass the bare --sandbox'
                        ;;
                esac
                ;;
            --effort)
                if [[ "$arg" == "--effort="* ]]; then
                    _AGY_EXPLICIT_EFFORT="${arg#--effort=}"
                    shift
                    continue
                elif [[ $# -ge 2 ]]; then
                    _AGY_EXPLICIT_EFFORT="$2"
                    shift 2
                    continue
                else
                    shift
                    continue
                fi
                ;;
        esac

        if [[ "$tag" == "extra-args" ]]; then
            _agy_kept+=("$arg")
        else
            case "$arg" in
                -p|--prompt)
                    if [[ $# -ge 2 ]]; then
                        _agy_filtered_argv+=("$arg" "$2")
                        _agy_wrapper_args+=("$arg" "$2")
                        shift 2
                        continue
                    fi
                    _agy_filtered_argv+=("$arg")
                    _agy_wrapper_args+=("$arg")
                    ;;
                -p=*|--prompt=*)
                    _agy_filtered_argv+=("$arg")
                    _agy_wrapper_args+=("$arg")
                    ;;
                *)
                    _agy_filtered_argv+=("$arg")
                    _agy_passthru_args+=("$arg")
                    ;;
            esac
        fi
        shift
    done
}

_agy_screen argv "the worker's arguments" "$@"

_OPERATOR_ARGS=()
if [[ -n "${LOOM_GENERIC_EXTRA_ARGS:-}" ]]; then
    IFS=' ' read -r -a _OPERATOR_ARGS <<<"$LOOM_GENERIC_EXTRA_ARGS" || true
fi
_agy_screen extra-args LOOM_GENERIC_EXTRA_ARGS ${_OPERATOR_ARGS[@]+"${_OPERATOR_ARGS[@]}"}

case "$_AGY_CONTAINMENT" in
    hooks|native-mcp) ;;
    *)
        _agy_refuse "containment mode" "LOOM_AGY_CONTAINMENT='$_AGY_CONTAINMENT'" \
            "is not a supported agy containment mode" \
            "set LOOM_AGY_CONTAINMENT to 'hooks' (Tier-2 default) or 'native-mcp' (legacy Tier-3)"
        ;;
esac

# The workspace directory: canonical physical path so macOS /var -> /private/var
# agrees with git rev-parse / pwd -P and sandbox path checks.
AGY_WORKSPACE="${PWD:-$(pwd)}"
if [[ "$AGY_WORKSPACE" =~ [[:cntrl:]] ]]; then
    _agy_refuse "the workspace path" "'$AGY_WORKSPACE'" \
        'contains a control character and cannot be written into the permission policy' \
        'launch from a workspace whose path has no control characters'
fi
AGY_WORKSPACE="$(pwd -P 2>/dev/null || printf '%s' "$AGY_WORKSPACE")"
if [[ "$AGY_WORKSPACE" =~ [[:cntrl:]] ]]; then
    _agy_refuse "the workspace path" "'$AGY_WORKSPACE'" \
        'contains a control character and cannot be written into the permission policy' \
        'launch from a workspace whose path has no control characters'
fi

# _agy_canonical_role <name> — the role's canonical key on stdout, or status 1
# when the name is not a role. Mirrors `runtime_admission::canonical_role`.
_agy_canonical_role() {
    local role
    role="$(printf '%s' "$1" | tr -d '[:space:]' | tr '[:upper:]_' '[:lower:]-')"
    case "$role" in
        curator|issue-curator) printf 'curator\n' ;;
        judge|code-review-specialist|ratification-ee|ratification-market) printf 'judge\n' ;;
        builder|development-worker) printf 'builder\n' ;;
        doctor|pr-fixer) printf 'doctor\n' ;;
        champion|auditor|guide|architect|hermit|driver) printf '%s\n' "$role" ;;
        loom|sweep-lifecycle|sweep) printf 'sweep-lifecycle\n' ;;
        *) return 1 ;;
    esac
}

# _agy_workspace_root — the root `.loom/` lives under (main checkout for git
# worktrees when LOOM_WORKSPACE is unset).
_agy_workspace_root() {
    if [[ -n "${LOOM_WORKSPACE:-}" ]]; then
        printf '%s\n' "$LOOM_WORKSPACE"
        return 0
    fi
    local common
    common="$(CDPATH='' cd -- "$AGY_WORKSPACE" 2>/dev/null && git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" || true
    if [[ "$common" == /* ]]; then
        common="$(CDPATH='' cd -- "$common" 2>/dev/null && pwd -P)" || true
        if [[ -n "$common" ]]; then
            printf '%s\n' "$(dirname "$common")"
            return 0
        fi
    fi
    printf '%s\n' "$AGY_WORKSPACE"
}

# _agy_role_manifest <canonical> — the role manifest admission reads.
_agy_role_manifest() {
    local lookup="$1"
    if [[ "$lookup" == sweep-lifecycle ]]; then
        lookup=builder
    fi
    local root path
    root="$(_agy_workspace_root)"
    for path in "$root/.loom-project/roles/$lookup.json" "$root/.loom/roles/$lookup.json"; do
        if [[ -e "$path" || -L "$path" ]]; then
            printf '%s\n' "$path"
            return
        fi
    done
    printf '%s\n' "$_SCRIPT_DIR/../roles/$lookup.json"
}

# _agy_has_rule_metachar <path> — status 0 when the path holds a character
# that Antigravity's read_file/write_file rule syntax cannot quote cleanly.
_agy_has_rule_metachar() {
    local path="$1" i char
    for ((i = 0; i < ${#path}; i++)); do
        char="${path:i:1}"
        case "$char" in
            '*'|'?'|'['|']'|'{'|'}'|'('|')') return 0 ;;
        esac
    done
    return 1
}

_AGY_PROFILE=read-only
_AGY_WORKTREE=""
_AGY_ROOT="$(_agy_workspace_root)"
_AGY_BRIDGE=""

if [[ "$_AGY_CONTAINMENT" == "native-mcp" ]]; then
    # Legacy #16158 opt-in path: read-only by default, worker profile via
    # native-mcp for roles declaring non-empty `runtimeRequirements`.
    _AGY_NAMED_ROLE="${LOOM_ROLE:-}"
    if [[ -n "${_AGY_NAMED_ROLE//[[:space:]]/}" ]]; then
        if _AGY_ROLE="$(_agy_canonical_role "$_AGY_NAMED_ROLE")"; then
            if ! command -v jq >/dev/null 2>&1; then
                _agy_refuse "the permission policy" "role '$_AGY_NAMED_ROLE'" \
                    'names a role whose worker or read-only policy is read from its manifest, and jq is not on PATH to read it' \
                    'install jq, or launch without LOOM_ROLE for the read-only policy'
            fi
            _agy_manifest="$(_agy_role_manifest "$_AGY_ROLE")"
            _agy_declares=""
            if ! _agy_declares="$(jq -r '
                    if has("runtimeRequirements") | not then false
                    elif (.runtimeRequirements | type) != "array" then "malformed"
                    elif (.runtimeRequirements | all(.[]; type == "string")) | not then "malformed"
                    else (.runtimeRequirements | length > 0)
                    end' "$_agy_manifest" 2>/dev/null)"; then
                _agy_refuse "the permission policy" "role manifest '$_agy_manifest'" \
                    "could not be read as JSON, so the policy for role '$_AGY_NAMED_ROLE' cannot be determined and a guess could hand a worker a read-only run that still exits 0" \
                    'restore the role manifest (.loom/roles/<role>.json; .loom/scripts/resync-installed.sh), or launch without LOOM_ROLE for the read-only policy'
            fi
            if [[ "$_agy_declares" != true && "$_agy_declares" != false ]]; then
                _agy_refuse "the permission policy" "role manifest '$_agy_manifest'" \
                    "declares runtimeRequirements in a shape the policy cannot be determined from (expected an array of capability names) for role '$_AGY_NAMED_ROLE'" \
                    'repair the role manifest runtimeRequirements, or launch without LOOM_ROLE for the read-only policy'
            fi
            if [[ "$_agy_declares" == true ]]; then
                _AGY_PROFILE=worker
            fi
        fi
    fi

    if [[ "$_AGY_PROFILE" == worker ]]; then
        _AGY_WORKTREE="${LOOM_WORKTREE_PATH:-}"
        if [[ -z "$_AGY_WORKTREE" ]]; then
            _agy_refuse "the worktree path" "LOOM_WORKTREE_PATH is unset" \
                "and a role '$_AGY_NAMED_ROLE' launch under --native-mcp runs its writes and commands through the guarded MCP server in that directory alone" \
                'set LOOM_WORKTREE_PATH to the absolute path of the worktree this worker owns (.loom/scripts/worktree.sh <issue> creates it), or use default Tier-2 hooks mode'
        fi
        if [[ "$_AGY_WORKTREE" != /* ]]; then
            _agy_refuse "the worktree path" "'$_AGY_WORKTREE'" \
                'is relative, so the CLI, the guarded server and the worktree guard would each resolve it against a different directory' \
                'set LOOM_WORKTREE_PATH to the absolute path of the worktree this worker owns'
        fi
        _AGY_WORKTREE="$(CDPATH='' cd -- "$_AGY_WORKTREE" 2>/dev/null && pwd -P)" || true
        if [[ -z "$_AGY_WORKTREE" || ! -d "$_AGY_WORKTREE" ]]; then
            _agy_refuse "the worktree path" "'${LOOM_WORKTREE_PATH:-}'" \
                'is not an existing directory the guarded tools can run in' \
                'create the worktree first (.loom/scripts/worktree.sh <issue>), then set LOOM_WORKTREE_PATH to its absolute path'
        fi
        if [[ "$_AGY_WORKTREE" =~ [[:cntrl:]] ]]; then
            _agy_refuse "the worktree path" "'$_AGY_WORKTREE'" \
                'contains a control character and cannot be written into the permission policy' \
                'use a worktree whose path has no control characters'
        fi
        if _agy_has_rule_metachar "$_AGY_WORKTREE"; then
            _agy_refuse "the worktree path" "'$_AGY_WORKTREE'" \
                'holds a character the read_file(<path>) rule cannot quote (* ? [ ] { } or a parenthesis), so the rule would not name this directory' \
                'use a worktree whose path has none of those characters'
        fi
        if [[ "$_AGY_ROOT" != /* ]]; then
            _agy_refuse "the workspace root" "LOOM_WORKSPACE='$_AGY_ROOT'" \
                'is relative, so the guarded server could not anchor its policy hooks, roles and config' \
                'set LOOM_WORKSPACE to the absolute path of the workspace, or launch from inside it with LOOM_WORKSPACE unset'
        fi
        _AGY_ROOT="$(CDPATH='' cd -- "$_AGY_ROOT" 2>/dev/null && pwd -P)" || true
        if [[ -z "$_AGY_ROOT" || ! -d "$_AGY_ROOT" ]]; then
            _agy_refuse "the workspace root" "'${LOOM_WORKSPACE:-}'" \
                'is not an existing directory the guarded server can be anchored to' \
                'set LOOM_WORKSPACE to the workspace root, or launch from inside it with LOOM_WORKSPACE unset'
        fi
        if [[ "$_AGY_ROOT" =~ [[:cntrl:]] || "$_AGY_WORKER_BIN" =~ [[:cntrl:]] \
            || "${LOOM_NATIVE_GUARD_DIR:-}" =~ [[:cntrl:]] || "${LOOM_DAEMON_SELF_BIN:-}" =~ [[:cntrl:]] ]]; then
            _agy_refuse "the server registration" "the workspace, daemon or guard path of this launch" \
                'contains a control character and cannot be written into mcp_config.json' \
                'launch with paths that have no control characters'
        fi
    fi
else
    # Tier-2 hooks mode (default):
    # All roles (read-only and worker) run native tools behind guard-agy-bridge.sh
    # wired in $AGY_HOME/.gemini/config/hooks.json (plus consumer .agents/hooks.json).
    # Unset LOOM_WORKTREE_PATH is allowed here (so Judge / role ticks / Curator /
    # Guide / Champion / Auditor do not deadlock on exit 78). When explicitly
    # supplied, validate it fails closed if unusable.
    if [[ -n "${LOOM_WORKTREE_PATH:-}" ]]; then
        if [[ "$LOOM_WORKTREE_PATH" != /* ]]; then
            _agy_refuse "the worktree path" "'$LOOM_WORKTREE_PATH'" \
                'is relative, so the CLI and worktree guards would resolve it differently' \
                'set LOOM_WORKTREE_PATH to an absolute path, or leave it unset'
        fi
        _AGY_WORKTREE="$(CDPATH='' cd -- "$LOOM_WORKTREE_PATH" 2>/dev/null && pwd -P)" || true
        if [[ -z "$_AGY_WORKTREE" || ! -d "$_AGY_WORKTREE" ]]; then
            _agy_refuse "the worktree path" "'$LOOM_WORKTREE_PATH'" \
                'is not an existing directory' \
                'create the worktree before setting LOOM_WORKTREE_PATH'
        fi
        if [[ "$_AGY_WORKTREE" =~ [[:cntrl:]] ]]; then
            _agy_refuse "the worktree path" "'$_AGY_WORKTREE'" \
                'contains a control character' \
                'use a worktree whose path has no control characters'
        fi
    fi

    if [[ "$_AGY_ROOT" != /* ]]; then
        _agy_refuse "the workspace root" "LOOM_WORKSPACE='$_AGY_ROOT'" \
            'is relative, so hooks.json cannot anchor --project-root' \
            'set LOOM_WORKSPACE to an absolute path, or launch from inside the workspace'
    fi
    _AGY_ROOT="$(CDPATH='' cd -- "$_AGY_ROOT" 2>/dev/null && pwd -P)" || true
    if [[ -z "$_AGY_ROOT" || ! -d "$_AGY_ROOT" ]]; then
        _agy_refuse "the workspace root" "'${LOOM_WORKSPACE:-}'" \
            'is not an existing directory' \
            'set LOOM_WORKSPACE to the workspace root, or launch from inside it'
    fi
    if [[ "$_AGY_ROOT" =~ [[:cntrl:]] ]]; then
        _agy_refuse "the workspace root" "'$_AGY_ROOT'" \
            'contains a control character and cannot be written into hooks.json' \
            'launch from a workspace whose path has no control characters'
    fi

    # Fail closed before creating AGY_HOME if guard-agy-bridge.sh cannot be found.
    _agy_candidate=""
    for _agy_candidate in \
        "${LOOM_NATIVE_GUARD_DIR:+$LOOM_NATIVE_GUARD_DIR/guard-agy-bridge.sh}" \
        "$_AGY_ROOT/.loom/hooks/guard-agy-bridge.sh" \
        "$_AGY_ROOT/defaults/hooks/guard-agy-bridge.sh" \
        "$_SCRIPT_DIR/../hooks/guard-agy-bridge.sh"; do
        [[ -n "$_agy_candidate" && -f "$_agy_candidate" && -r "$_agy_candidate" ]] || continue
        _AGY_BRIDGE="$(CDPATH='' cd -- "$(dirname "$_agy_candidate")" 2>/dev/null && pwd -P)/$(basename "$_agy_candidate")"
        break
    done
    if [[ -z "$_AGY_BRIDGE" || ! -r "$_AGY_BRIDGE" ]]; then
        _agy_refuse "the guard hook bridge" "guard-agy-bridge.sh not found" \
            "because Tier-2 agy launches fail closed unless guard-agy-bridge.sh can be wired into hooks.json" \
            "install/resync Loom hooks (.loom/hooks/guard-agy-bridge.sh) or pass --native-mcp for legacy containment"
    fi
    if [[ "$_AGY_BRIDGE" =~ [[:cntrl:]] ]]; then
        _agy_refuse "the guard hook bridge" "'$_AGY_BRIDGE'" \
            'contains a control character and cannot be written into hooks.json' \
            'install the hook bridge under a path without control characters'
    fi
fi

# Minutes a per-launch HOME must have been abandoned before the launch-time
# sweep below will reclaim it.
AGY_HOME_MAX_AGE_MIN=1440

_agy_pid_confirmed_gone() {
    local msg
    msg="$(LC_ALL=C kill -0 "$1" 2>&1 >/dev/null)" && return 1
    [[ "$msg" == *"No such process"* ]]
}

_agy_sweep_stale_homes() {
    local root="${TMPDIR:-/tmp}" dir marker pid
    [[ -d "$root" ]] || return 0
    while IFS= read -r -d '' dir; do
        marker="$dir/.loom-pid"
        [[ -f "$marker" && -r "$marker" ]] || continue
        pid="$(head -c 32 "$marker" 2>/dev/null)" || continue
        [[ "$pid" =~ ^[1-9][0-9]*$ ]] || continue
        _agy_pid_confirmed_gone "$pid" || continue
        rm -rf -- "$dir" 2>/dev/null || true
    done < <(find "$root" -mindepth 1 -maxdepth 1 -name 'loom-agy-*' -type d \
        -uid "$EUID" -mmin +"$AGY_HOME_MAX_AGE_MIN" -print0 2>/dev/null)
    return 0
}

_agy_sweep_stale_homes >/dev/null 2>&1 || true
AGY_HOME="$(mktemp -d "${TMPDIR:-/tmp}/loom-agy-XXXXXX")"
chmod 700 "$AGY_HOME"
printf '%s\n' "$$" >"$AGY_HOME/.loom-pid"
chmod 600 "$AGY_HOME/.loom-pid"
AGY_SETTINGS="$AGY_HOME/settings.json"

_agy_json_string() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    printf '%s' "$s"
}

_agy_json_array() {
    local out="[" item
    for item in "$@"; do
        [[ "$out" == "[" ]] || out+=", "
        out+="\"$(_agy_json_string "$item")\""
    done
    printf '%s' "$out]"
}

_agy_json_object() {
    local out="{" pair
    for pair in "$@"; do
        [[ "$out" == "{" ]] || out+=", "
        out+="\"$(_agy_json_string "${pair%%=*}")\": \"$(_agy_json_string "${pair#*=}")\""
    done
    printf '%s' "$out}"
}

_agy_sh_quote() {
    local s="$1"
    s="${s//\'/\'\\\'\'}"
    printf "'%s'" "$s"
}

mkdir -p "$AGY_HOME/.gemini/antigravity-cli" "$AGY_HOME/.gemini/config"
chmod 700 "$AGY_HOME/.gemini" "$AGY_HOME/.gemini/antigravity-cli" "$AGY_HOME/.gemini/config"

# Optional keyless OAuth seeding: when GEMINI_API_KEY is unset and OAuth auth is
# configured in the caller's real HOME, copy the token read-only into AGY_HOME
# and omit "modelProvider": "gemini" so agy authenticates via OAuth.
_AGY_OAUTH_SEEDED=0
if [[ -z "${GEMINI_API_KEY:-}" && -n "$_AGY_ORIG_HOME" ]]; then
    _AGY_ORIG_OAUTH="$_AGY_ORIG_HOME/.gemini/antigravity-cli/antigravity-oauth-token"
    if [[ -f "$_AGY_ORIG_OAUTH" && -r "$_AGY_ORIG_OAUTH" && -s "$_AGY_ORIG_OAUTH" ]]; then
        cp "$_AGY_ORIG_OAUTH" "$AGY_HOME/.gemini/antigravity-cli/antigravity-oauth-token"
        chmod 400 "$AGY_HOME/.gemini/antigravity-cli/antigravity-oauth-token"
        _AGY_OAUTH_SEEDED=1
    fi
fi

_AGY_ALLOW=()
_AGY_DENY=()
_AGY_MCP_SERVER=""

if [[ "$_AGY_CONTAINMENT" == "native-mcp" ]]; then
    if [[ "$_AGY_PROFILE" == worker ]]; then
        _AGY_MCP_SERVER="$(basename "$AGY_HOME")"
        if [[ ! "$_AGY_MCP_SERVER" =~ ^[A-Za-z0-9-]+$ ]]; then
            _agy_refuse "the MCP server name" "'$_AGY_MCP_SERVER'" \
                'is the per-launch HOME directory name, and is not a plain identifier the mcp(<server>/*) rule can name' \
                'launch with a TMPDIR under which mktemp -d gives plain directory names'
        fi
        _AGY_ALLOW=("read_file($_AGY_WORKTREE)" "mcp($_AGY_MCP_SERVER/*)")
        _AGY_DENY=("write_file(*)" "command(*)")
    else
        _AGY_ALLOW=("read_file($AGY_WORKSPACE)")
        _AGY_DENY=("write_file(*)" "command(*)" "mcp(*)")
    fi
else
    # Tier-2 hook-guarded native execution: allow scoped read/write and
    # guarded command(*) for all roles while guard-agy-bridge.sh enforces
    # destructive, workflow, worktree, and MCP policy via PreToolUse/Stop.
    if ! _agy_has_rule_metachar "$AGY_WORKSPACE"; then
        _AGY_ALLOW+=("read_file($AGY_WORKSPACE)")
    fi
    if [[ "$_AGY_ROOT" != "$AGY_WORKSPACE" ]] && ! _agy_has_rule_metachar "$_AGY_ROOT"; then
        _AGY_ALLOW+=("read_file($_AGY_ROOT)")
    fi
    if [[ -n "$_AGY_WORKTREE" ]] && ! _agy_has_rule_metachar "$_AGY_WORKTREE"; then
        if [[ "$_AGY_WORKTREE" != "$AGY_WORKSPACE" && "$_AGY_WORKTREE" != "$_AGY_ROOT" ]]; then
            _AGY_ALLOW+=("read_file($_AGY_WORKTREE)")
        fi
        _AGY_ALLOW+=("write_file($_AGY_WORKTREE)")
    elif ! _agy_has_rule_metachar "$AGY_WORKSPACE"; then
        _AGY_ALLOW+=("write_file($AGY_WORKSPACE)")
    fi
    _AGY_ALLOW+=("command(*)")
    _AGY_DENY=()
fi

if [[ "$_AGY_OAUTH_SEEDED" -eq 1 ]]; then
    printf '{"agentMode": "", "toolPermission": "request-review", "permissions": {"allow": %s, "deny": %s}}\n' \
        "$(_agy_json_array ${_AGY_ALLOW[@]+"${_AGY_ALLOW[@]}"})" \
        "$(_agy_json_array ${_AGY_DENY[@]+"${_AGY_DENY[@]}"})" >"$AGY_SETTINGS"
else
    printf '{"modelProvider": "gemini", "agentMode": "", "toolPermission": "request-review", "permissions": {"allow": %s, "deny": %s}}\n' \
        "$(_agy_json_array ${_AGY_ALLOW[@]+"${_AGY_ALLOW[@]}"})" \
        "$(_agy_json_array ${_AGY_DENY[@]+"${_AGY_DENY[@]}"})" >"$AGY_SETTINGS"
fi
chmod 600 "$AGY_SETTINGS"
cp "$AGY_SETTINGS" "$AGY_HOME/.gemini/antigravity-cli/settings.json"
chmod 600 "$AGY_HOME/.gemini/antigravity-cli/settings.json"

if [[ "$_AGY_CONTAINMENT" == "native-mcp" && "$_AGY_PROFILE" == worker ]]; then
    _AGY_GUARD_DIR="${LOOM_NATIVE_GUARD_DIR:-}"
    if [[ -z "$_AGY_GUARD_DIR" ]]; then
        if [[ -d "$_AGY_ROOT/.loom/hooks" ]]; then
            _AGY_GUARD_DIR="$_AGY_ROOT/.loom/hooks"
        else
            _AGY_GUARD_DIR="$_AGY_ROOT/defaults/hooks"
        fi
    fi
    AGY_MCP_CONFIG="$AGY_HOME/.gemini/config/mcp_config.json"
    printf '{"mcpServers": {"%s": {"command": "%s", "args": %s, "cwd": "%s", "env": %s, "disabled": false}}}\n' \
        "$(_agy_json_string "$_AGY_MCP_SERVER")" \
        "$(_agy_json_string "$_AGY_WORKER_BIN")" \
        "$(_agy_json_array native-mcp --workspace "$_AGY_ROOT" --cwd "$_AGY_WORKTREE")" \
        "$(_agy_json_string "$_AGY_WORKTREE")" \
        "$(_agy_json_object \
            "LOOM_WORKSPACE=$_AGY_ROOT" \
            "LOOM_NATIVE_TOOL_BIN=$_AGY_WORKER_BIN" \
            "LOOM_NATIVE_GUARD_DIR=$_AGY_GUARD_DIR" \
            "LOOM_DAEMON_SELF_BIN=${LOOM_DAEMON_SELF_BIN:-$_AGY_WORKER_BIN}")" >"$AGY_MCP_CONFIG"
    chmod 600 "$AGY_MCP_CONFIG"
elif [[ "$_AGY_CONTAINMENT" == "hooks" ]]; then
    # Provision per-launch hooks.json under $AGY_HOME/.gemini/config/hooks.json
    # wiring "loom-guards" to the resolved guard-agy-bridge.sh. Antigravity runs
    # hooks.json commands with cwd = $AGY_HOME/.gemini/config/, so emit quoted
    # absolute paths for both the bridge script and --project-root.
    _AGY_HOOK_CMD="$(_agy_sh_quote "$_AGY_BRIDGE") --project-root $(_agy_sh_quote "$_AGY_ROOT")"
    _AGY_HOOK_CMD_JSON="$(_agy_json_string "$_AGY_HOOK_CMD")"
    AGY_HOOKS_CONFIG="$AGY_HOME/.gemini/config/hooks.json"
    printf '{"loom-guards": {"PreToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": "%s"}]}], "Stop": [{"type": "command", "command": "%s"}], "PreInvocation": [{"type": "command", "command": "%s"}]}}\n' \
        "$_AGY_HOOK_CMD_JSON" "$_AGY_HOOK_CMD_JSON" "$_AGY_HOOK_CMD_JSON" >"$AGY_HOOKS_CONFIG"
    chmod 600 "$AGY_HOOKS_CONFIG"
fi

# Forward non-secret git and forge configuration into the isolated-HOME run so
# `git commit` keeps user identity and `gh` keeps auth/shim routing.
if [[ -z "${GIT_CONFIG_GLOBAL:-}" && -n "$_AGY_ORIG_HOME" ]]; then
    if [[ -f "$_AGY_ORIG_HOME/.gitconfig" && -r "$_AGY_ORIG_HOME/.gitconfig" ]]; then
        export GIT_CONFIG_GLOBAL="$_AGY_ORIG_HOME/.gitconfig"
    elif [[ -f "$_AGY_ORIG_HOME/.config/git/config" && -r "$_AGY_ORIG_HOME/.config/git/config" ]]; then
        export GIT_CONFIG_GLOBAL="$_AGY_ORIG_HOME/.config/git/config"
    fi
fi
if [[ -z "${GH_CONFIG_DIR:-}" && -n "$_AGY_ORIG_HOME" ]]; then
    if [[ -d "$_AGY_ORIG_HOME/.config/gh" && -r "$_AGY_ORIG_HOME/.config/gh" ]]; then
        export GH_CONFIG_DIR="$_AGY_ORIG_HOME/.config/gh"
    fi
fi
if [[ "${LOOM_GH_SHIM:-1}" != "0" && -x "$_AGY_WORKER_BIN" ]]; then
    _AGY_GH_SHIM_DIR="$("$_AGY_WORKER_BIN" gh-shim path 2>/dev/null </dev/null || true)"
    _AGY_GH_SHIM_DIR="${_AGY_GH_SHIM_DIR%$'\r'}"
    if [[ -n "$_AGY_GH_SHIM_DIR" && "$_AGY_GH_SHIM_DIR" == /* && "$_AGY_GH_SHIM_DIR" != *$'\n'* && -d "$_AGY_GH_SHIM_DIR" ]]; then
        case ":${PATH:-}:" in
            *":$_AGY_GH_SHIM_DIR:"*) ;;
            *) export PATH="${_AGY_GH_SHIM_DIR}${PATH:+:$PATH}" ;;
        esac
    fi
fi

export LOOM_GENERIC_EXTRA_ARGS=""
export LOOM_GENERIC_SCOPE_HOME="$_AGY_ORIG_HOME"
export HOME="$AGY_HOME"

# _agy_has_prompt <arg>... -- status 0 when spawn-generic.sh will treat this
# invocation as headless (`HAS_PROMPT=true`), matching its option loop.
_agy_has_prompt() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -p|--prompt|-p=*|--prompt=*)
                return 0
                ;;
            --effort)
                if [[ $# -ge 2 ]]; then shift 2; else shift; fi
                ;;
            --)
                return 1
                ;;
            *)
                shift
                ;;
        esac
    done
    return 1
}

_agy_is_model_id() {
    local LC_ALL=C
    [[ -n "$1" && "$1" =~ ^[A-Za-z0-9._/-]+$ ]]
}

_agy_emit_resolved_model_alias() {
    local line_limit=8192
    local log_dir log_file line trimmed rest req res oversized found=""
    for log_dir in "$AGY_HOME/.gemini/antigravity-cli/log" "$AGY_HOME/log"; do
        [[ -d "$log_dir" && ! -L "$log_dir" ]] || continue
        for log_file in "$log_dir"/cli-*.log; do
            [[ -f "$log_file" && ! -L "$log_file" && -r "$log_file" ]] || continue
            oversized=0
            # A diagnostic record can be arbitrarily large. Discard all
            # chunks of an oversized record before trying the next line.
            while IFS= read -r -n "$line_limit" line || [[ -n "$line" ]]; do
                if (( ${#line} == line_limit )); then
                    oversized=1
                    continue
                fi
                if (( oversized )); then
                    oversized=0
                    continue
                fi
                line="${line%$'\r'}"
                trimmed="${line#"${line%%[![:space:]]*}"}"
                [[ "$trimmed" != \{* && "$trimmed" == *'model alias "'* ]] || continue
                rest="${trimmed#*model alias \"}"
                [[ "$rest" == *'" resolved to "'* ]] || continue
                req="${rest%%\" resolved to \"*}"
                rest="${rest#*\" resolved to \"}"
                [[ "$rest" == *'"'* ]] || continue
                res="${rest%%\"*}"
                if _agy_is_model_id "$req" && _agy_is_model_id "$res"; then
                    found="model alias \"$req\" resolved to \"$res\""
                    break 3
                fi
            done <"$log_file" 2>/dev/null || continue
        done
    done
    if [[ -n "$found" ]]; then
        printf '%s\n' "$found" >&2 || true
    fi
    return 0
}

_AGY_FINAL_EFFORT="${_AGY_EXPLICIT_EFFORT:-${LOOM_EFFORT:-}}"
_agy_launch_argv=()
if [[ -n "$_AGY_FINAL_EFFORT" ]]; then
    # spawn-generic.sh strips --effort before `--`, so keep wrapper args ahead
    # of `--` and place guarded flags, --effort, kept extras, and remaining args
    # after `--`.
    _agy_launch_argv=(
        ${_agy_wrapper_args[@]+"${_agy_wrapper_args[@]}"}
        --
        --settings "$AGY_SETTINGS" --sandbox --output-format stream-json
        --effort "$_AGY_FINAL_EFFORT"
        ${_agy_kept[@]+"${_agy_kept[@]}"}
        ${_agy_passthru_args[@]+"${_agy_passthru_args[@]}"}
    )
else
    _agy_launch_argv=(
        --settings "$AGY_SETTINGS" --sandbox --output-format stream-json
        ${_agy_kept[@]+"${_agy_kept[@]}"}
        ${_agy_filtered_argv[@]+"${_agy_filtered_argv[@]}"}
    )
fi

if [[ -n "${LOOM_GENERIC_NO_EXEC:-}" ]] || ! _agy_has_prompt ${_agy_kept[@]+"${_agy_kept[@]}"} ${_agy_filtered_argv[@]+"${_agy_filtered_argv[@]}"}; then
    exec "${_SCRIPT_DIR}/spawn-generic-launch.sh" agy "${_agy_launch_argv[@]}"
fi

export LOOM_HEADLESS_SESSION="${LOOM_HEADLESS_SESSION:-1}"

set +e
"${_SCRIPT_DIR}/spawn-generic-launch.sh" agy "${_agy_launch_argv[@]}"
_agy_rc=$?
set -e

_agy_emit_resolved_model_alias || true
exit "$_agy_rc"
