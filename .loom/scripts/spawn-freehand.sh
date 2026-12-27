#!/usr/bin/env bash
# spawn-freehand.sh — Experimental Tier-2 runtime adapter for Microsoft Freehand
# (`freehand-ai >= 0.1.3`, https://github.com/microsoft/FreeHand, arXiv:2612.02442).
#
# Gives frontier models Freehand's minimal runtime (~160-word prompt, single
# self-timed `bash(command, timeout_s)` tool, editable `transcript.json`, and
# 1-line turn/token/cost/elapsed meter) while enforcing Loom's boundaries in the
# environment:
#   1. Isolated per-launch `$FREEHAND_HOME` overlay (symlinking only `auth.json`
#      and `host_id` from a selected ChatGPT subscription profile when
#      `LOOM_FREEHAND_PROFILE` or `LOOM_FREEHAND_AUTH_HOME` is used, so
#      per-launch hooks/trust/settings never mutate shared profile config).
#   2. Fail-closed `pre_bash` guard bridge (`defaults/hooks/guard-freehand-bridge.sh`)
#      wired into `$FREEHAND_HOME/config.json` (which repositories cannot override).
#   3. Subprocess secret scrubbing (`shell_environment_policy.ignore_default_excludes = false`
#      drops `*KEY*`, `*SECRET*`, `*TOKEN*` from model shell commands while
#      preserving `GH_TOKEN` only when `LOOM_FREEHAND_ALLOW_GH_TOKEN=1`).
#   4. Explicit folder-trust control (`LOOM_FREEHAND_TRUST_REPO=0` by default in
#      `LOOM_PROMPT_PROFILE=minimal` so multi-hundred-KB repo CLAUDE.md/skills do
#      not silently bloat Turn 1; set `LOOM_FREEHAND_TRUST_REPO=1` to preload
#      repo `AGENTS.md`/`CLAUDE.md` and skills).
#   5. Fail-closed NDJSON result parsing: `freehand 0.1.3 --json` exits 0 even
#      when its terminal `result` event has `"status": "error"` (e.g., HTTP 401
#      or 429). This adapter parses the terminal `result` event, emits
#      `# LOOM_FREEHAND_USAGE`, classifies errors, and exits non-zero whenever
#      `status != "ok"` or no `result` event was produced.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/repo-root.sh
if [[ -f "$SCRIPT_DIR/lib/repo-root.sh" ]]; then
    source "$SCRIPT_DIR/lib/repo-root.sh"
fi

# Resolve the trusted primary workspace root (NEVER an agent-writable linked worktree,
# mirroring `spawn-claude.sh` / `spawn-codex.sh` so a worktree cannot tamper with
# `.loom/hooks/guard-freehand-bridge.sh` or `.loom/config.json` `guards.*`).
_resolve_trusted_workspace() {
    if [[ -n "${LOOM_WORKSPACE:-}" && -d "${LOOM_WORKSPACE}" ]]; then
        (cd "${LOOM_WORKSPACE}" && pwd -P)
        return 0
    fi
    local git_common=""
    git_common="$(git rev-parse --git-common-dir 2>/dev/null || true)"
    if [[ -n "$git_common" ]]; then
        (cd "$git_common/.." 2>/dev/null && pwd -P) && return 0
    fi
    if declare -F _find_repo_root >/dev/null 2>&1; then
        _find_repo_root 2>/dev/null && return 0
    fi
    pwd -P
}
WORKSPACE="$(_resolve_trusted_workspace)"
# shellcheck source=lib/expand-role-prompt.sh
if [[ -f "$SCRIPT_DIR/lib/expand-role-prompt.sh" ]]; then
    source "$SCRIPT_DIR/lib/expand-role-prompt.sh"
fi

log_info()  { printf '[%s] spawn-freehand: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >&2; }
log_error() { printf '[%s] spawn-freehand ERROR: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >&2; }

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' | sed '$d'
    exit 0
fi

FREEHAND_BIN="${LOOM_FREEHAND_BIN:-freehand}"
if ! command -v "$FREEHAND_BIN" >/dev/null 2>&1 && [[ -x "$HOME/.local/bin/freehand" ]]; then
    FREEHAND_BIN="$HOME/.local/bin/freehand"
fi

PROMPT=""
HAS_PROMPT=false
MODEL="${LOOM_MODEL:-${LOOM_FREEHAND_MODEL:-}}"
EFFORT="${LOOM_EFFORT:-${LOOM_FREEHAND_EFFORT:-}}"
PROVIDER="${LOOM_FREEHAND_PROVIDER:-}"
API_BASE="${LOOM_FREEHAND_API_BASE:-}"
API_KEY_ENV="${LOOM_FREEHAND_API_KEY_ENV:-}"
PASSTHROUGH_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--prompt|--print)
            [[ $# -ge 2 ]] || { log_error "$1 requires a value"; exit 78; }
            PROMPT="$2"
            HAS_PROMPT=true
            shift 2
            ;;
        -p=*|--prompt=*|--print=*)
            PROMPT="${1#*=}"
            HAS_PROMPT=true
            shift
            ;;
        -m|--model)
            [[ $# -ge 2 ]] || { log_error "$1 requires a value"; exit 78; }
            MODEL="$2"
            shift 2
            ;;
        --model=*)
            MODEL="${1#*=}"
            shift
            ;;
        --effort)
            [[ $# -ge 2 ]] || { log_error "$1 requires a value"; exit 78; }
            EFFORT="$2"
            shift 2
            ;;
        --effort=*)
            EFFORT="${1#*=}"
            shift
            ;;
        --provider)
            [[ $# -ge 2 ]] || { log_error "$1 requires a value"; exit 78; }
            PROVIDER="$2"
            shift 2
            ;;
        --provider=*)
            PROVIDER="${1#*=}"
            shift
            ;;
        --api-base)
            [[ $# -ge 2 ]] || { log_error "$1 requires a value"; exit 78; }
            API_BASE="$2"
            shift 2
            ;;
        --api-base=*)
            API_BASE="${1#*=}"
            shift
            ;;
        --api-key-env)
            [[ $# -ge 2 ]] || { log_error "$1 requires a value"; exit 78; }
            API_KEY_ENV="$2"
            shift 2
            ;;
        --api-key-env=*)
            API_KEY_ENV="${1#*=}"
            shift
            ;;
        --dangerously-skip-permissions|--use-wrapper)
            # Runner-neutral Loom flags consumed here (Freehand is headless-auto by design).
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

# Resolve auth profile directory (mirrors spawn-codex.sh tiers, never copying secret bytes).
AUTH_SOURCE_HOME=""
PROFILE_LABEL="ambient"
if [[ -n "${LOOM_FREEHAND_AUTH_HOME:-}" ]]; then
    AUTH_SOURCE_HOME="$LOOM_FREEHAND_AUTH_HOME"
    PROFILE_LABEL="$(basename "$AUTH_SOURCE_HOME")"
elif [[ -n "${LOOM_FREEHAND_PROFILE:-}" ]]; then
    PROFILE_ROOT="${LOOM_FREEHAND_PROFILE_ROOT:-$HOME/.loom/freehand-profiles}"
    AUTH_SOURCE_HOME="$PROFILE_ROOT/$LOOM_FREEHAND_PROFILE"
    PROFILE_LABEL="$LOOM_FREEHAND_PROFILE"
elif [[ -n "${FREEHAND_HOME:-}" ]]; then
    AUTH_SOURCE_HOME="$FREEHAND_HOME"
    PROFILE_LABEL="$(basename "$AUTH_SOURCE_HOME")"
elif [[ -d "$HOME/.freehand" ]]; then
    AUTH_SOURCE_HOME="$HOME/.freehand"
fi

if [[ -n "${LOOM_FREEHAND_AUTH_HOME:-}${LOOM_FREEHAND_PROFILE:-}" ]]; then
    if [[ ! -s "$AUTH_SOURCE_HOME/auth.json" || ! -r "$AUTH_SOURCE_HOME/auth.json" ]]; then
        log_error "requested Freehand profile '$PROFILE_LABEL' has no readable auth.json (run FREEHAND_HOME=<dir> freehand login)."
        exit 78
    fi
fi

# Resolve guard bridge path from the trusted primary workspace or adapter install dir
GUARD_BRIDGE=""
for candidate in \
    "$WORKSPACE/.loom/hooks/guard-freehand-bridge.sh" \
    "$WORKSPACE/defaults/hooks/guard-freehand-bridge.sh" \
    "$SCRIPT_DIR/../hooks/guard-freehand-bridge.sh"; do
    if [[ -f "$candidate" ]]; then
        GUARD_BRIDGE="$(cd "$(dirname "$candidate")" && pwd)/$(basename "$candidate")"
        break
    fi
done
if [[ -z "$GUARD_BRIDGE" ]]; then
    log_error "guard-freehand-bridge.sh not found; refusing unguarded Freehand launch."
    exit 78
fi

# Resolve effective prompt profile (LOOM_PROMPT_PROFILE > runtimes.rolePromptProfiles > runtimes.promptProfile > auto).
# `auto` is `stock` unless PROMPT is a /loom:<role> launch whose role has a minimal contract (#17713).
EFFECTIVE_PROMPT_PROFILE="${LOOM_PROMPT_PROFILE:-auto}"
if declare -F loom_read_configured_prompt_profile >/dev/null 2>&1; then
    _fh_role="$(loom_extract_prompt_role "$PROMPT")"
    _fh_req="$(loom_read_configured_prompt_profile "$WORKSPACE" "$_fh_role")"
    EFFECTIVE_PROMPT_PROFILE="$(loom_resolve_effective_prompt_profile "$_fh_req" "freehand" "$MODEL" "$PROMPT" "$WORKSPACE")"
fi
if [[ "$HAS_PROMPT" == "true" ]] && declare -F loom_expand_role_prompt >/dev/null 2>&1; then
    PROMPT="$(loom_expand_role_prompt "$PROMPT" "$WORKSPACE" "$EFFECTIVE_PROMPT_PROFILE")"
fi

CLI_ARGS=()
[[ -z "$PROVIDER" ]]    || CLI_ARGS+=(--provider "$PROVIDER")
[[ -z "$API_BASE" ]]    || CLI_ARGS+=(--api-base "$API_BASE")
[[ -z "$API_KEY_ENV" ]] || CLI_ARGS+=(--api-key-env "$API_KEY_ENV")
[[ -z "$MODEL" ]]       || CLI_ARGS+=(--model "$MODEL")
[[ -z "$EFFORT" ]]      || CLI_ARGS+=(--effort "$EFFORT")
CLI_ARGS+=(${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})

if [[ -n "${LOOM_FREEHAND_NO_EXEC:-}" ]]; then
    echo "# LOOM_CLI_START runtime=freehand" >&2
    printf 'spawn-freehand would-exec: %s %s\n' "$FREEHAND_BIN" "${CLI_ARGS[*]}"
    exit 0
fi

if ! command -v "$FREEHAND_BIN" >/dev/null 2>&1 && [[ ! -x "$FREEHAND_BIN" ]]; then
    log_error "'$FREEHAND_BIN' not found on PATH (install with: uv tool install freehand-ai)."
    exit 127
fi

# Build per-launch isolated FREEHAND_HOME holding config.json + symlinked auth.json/host_id
LAUNCH_HOME="$(mktemp -d "${TMPDIR:-/tmp}/loom-freehand-XXXXXX")"
chmod 700 "$LAUNCH_HOME"
# shellcheck disable=SC2329
cleanup_launch_home() {
    if [[ "${LOOM_FREEHAND_KEEP_HOME:-0}" != "1" ]]; then
        rm -rf -- "$LAUNCH_HOME" 2>/dev/null || true
    elif [[ "${LOOM_FREEHAND_ALLOW_GH_TOKEN:-0}" == "1" ]]; then
        # Credential hygiene (#17334): config.json carries GH_TOKEN in shell_environment_policy.set
        # when LOOM_FREEHAND_ALLOW_GH_TOKEN=1, so never leave that credential-bearing file on disk
        # even when keeping LAUNCH_HOME for session transcript inspection.
        rm -f -- "$LAUNCH_HOME/config.json" 2>/dev/null || true
    fi
}
trap cleanup_launch_home EXIT
trap 'cleanup_launch_home; exit 130' INT
trap 'cleanup_launch_home; exit 143' TERM

if [[ -n "$AUTH_SOURCE_HOME" && -d "$AUTH_SOURCE_HOME" ]]; then
    for fname in auth.json auth.lock host_id models.json; do
        if [[ -e "$AUTH_SOURCE_HOME/$fname" ]]; then
            ln -s "$AUTH_SOURCE_HOME/$fname" "$LAUNCH_HOME/$fname"
        fi
    done
fi

WORK_CWD="$(pwd -P)"
# Default folder trust: untrusted under LOOM_PROMPT_PROFILE=minimal (avoids
# dumping 22KB+ repo CLAUDE.md + dozens of skills into Turn 1), trusted under stock.
DEFAULT_TRUST="trusted"
[[ "$EFFECTIVE_PROMPT_PROFILE" == "minimal" || "$EFFECTIVE_PROMPT_PROFILE" == "freehand" ]] && DEFAULT_TRUST="untrusted"
TRUST_SETTING="${LOOM_FREEHAND_TRUST_REPO:-}"
if [[ "$TRUST_SETTING" == "1" || "$TRUST_SETTING" == "true" || "$TRUST_SETTING" == "trusted" ]]; then
    FOLDER_TRUST="trusted"
elif [[ "$TRUST_SETTING" == "0" || "$TRUST_SETTING" == "false" || "$TRUST_SETTING" == "untrusted" ]]; then
    FOLDER_TRUST="untrusted"
else
    FOLDER_TRUST="$DEFAULT_TRUST"
fi

BASH_TIMEOUT_S="${LOOM_FREEHAND_BASH_TIMEOUT_S:-3600}"

python3 - "$LAUNCH_HOME/config.json" "$GUARD_BRIDGE" "$WORKSPACE" "$WORK_CWD" "$FOLDER_TRUST" "$BASH_TIMEOUT_S" "${LOOM_FREEHAND_ALLOW_GH_TOKEN:-0}" <<'PY'
import json, os, pathlib, shlex, sys

cfg_path, bridge, workspace, cwd, trust, bash_timeout, allow_gh = sys.argv[1:8]
hook_cmd = f"bash {shlex.quote(bridge)} --project-root {shlex.quote(workspace)}"
env_policy = {
    "inherit": "all",
    "ignore_default_excludes": False,
}
if allow_gh == "1" and os.environ.get("GH_TOKEN"):
    env_policy["set"] = {"GH_TOKEN": os.environ["GH_TOKEN"]}
cfg = {
    "bash_timeout_s": int(bash_timeout),
    "notify": "off",
    "session_titles": "off",
    "model_catalog_url": None,
    "shell_environment_policy": env_policy,
    "hooks": {
        "pre_bash": [{"command": hook_cmd, "timeout_s": 30}]
    },
    "projects": {
        cwd: trust,
        workspace: trust,
    },
}
p = pathlib.Path(cfg_path)
p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
os.chmod(p, 0o600)
PY

export FREEHAND_HOME="$LAUNCH_HOME"
log_info "profile=$PROFILE_LABEL model=${MODEL:-default} effort=${EFFORT:-default} provider=${PROVIDER:-default} folder_trust=$FOLDER_TRUST prompt_profile=$EFFECTIVE_PROMPT_PROFILE"

if [[ "$HAS_PROMPT" != "true" ]]; then
    echo "# LOOM_CLI_START runtime=freehand" >&2
    "$FREEHAND_BIN" ${CLI_ARGS[@]+"${CLI_ARGS[@]}"}
    exit $?
fi

# Headless run: deliver prompt on stdin (`-p -`) with `--json` event stream so
# we can verify positive completion (Fail-Closed: freehand 0.1.3 exits 0 even on
# `{"type":"result","status":"error",...}`).
RAW_STREAM="$(mktemp "${TMPDIR:-/tmp}/loom-fh-stream-XXXXXX")"
RAW_STDERR="$(mktemp "${TMPDIR:-/tmp}/loom-fh-stderr-XXXXXX")"

set +e
# The launcher decodes the result event and prints its summary as plain text.
echo "# LOOM_CLI_START runtime=freehand output_format=text" >&2
printf '%s' "$PROMPT" | "$FREEHAND_BIN" ${CLI_ARGS[@]+"${CLI_ARGS[@]}"} --json -p - >"$RAW_STREAM" 2>"$RAW_STDERR"
CLI_RC=$?
set -e

if [[ -s "$RAW_STDERR" ]]; then
    cat "$RAW_STDERR" >&2
fi

PARSE_OUT="$(python3 - "$RAW_STREAM" <<'PY'
import json, pathlib, sys

lines = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace").splitlines()
result_ev = None
context_edits = 0
for raw in lines:
    raw = raw.strip()
    if not raw.startswith("{"):
        continue
    try:
        ev = json.loads(raw)
    except ValueError:
        continue
    if ev.get("type") == "context_edit":
        context_edits += 1
    elif ev.get("type") == "result":
        result_ev = ev

if result_ev is None:
    print("STATUS=missing")
    print("SUMMARY=Freehand exited without emitting a JSON result event (fail-closed).")
    sys.exit(0)

status = str(result_ev.get("status") or "unknown")
summary = str(result_ev.get("summary") or "")
model = str(result_ev.get("model") or "unknown")
u = result_ev.get("usage") if isinstance(result_ev.get("usage"), dict) else {}
print(f"STATUS={status}")
print(
    f"USAGE=# LOOM_FREEHAND_USAGE model={model} "
    f"model_calls={u.get('model_calls', 0)} tool_calls={u.get('tool_calls', 0)} "
    f"context_edits={context_edits} "
    f"input_tokens={u.get('input_tokens', 0)} cached_tokens={u.get('cached_tokens', 0)} "
    f"cache_write_tokens={u.get('cache_write_tokens', 0)} output_tokens={u.get('output_tokens', 0)} "
    f"cost_usd={u.get('cost_usd', 0.0)}"
)
print("SUMMARY_B64=" + summary.encode("utf-8").hex())
PY
)"

rm -f "$RAW_STREAM" "$RAW_STDERR"

RESULT_STATUS="missing"
USAGE_LINE=""
SUMMARY_HEX=""
while IFS='=' read -r k v; do
    case "$k" in
        STATUS)      RESULT_STATUS="$v" ;;
        USAGE)       USAGE_LINE="$v" ;;
        SUMMARY_B64) SUMMARY_HEX="$v" ;;
    esac
done <<<"$PARSE_OUT"

[[ -z "$USAGE_LINE" ]] || printf '%s\n' "$USAGE_LINE" >&2

SUMMARY_TEXT="$(python3 -c 'import sys; print(bytes.fromhex(sys.argv[1]).decode("utf-8", "replace"), end="")' "${SUMMARY_HEX:-}")"
if [[ -n "$SUMMARY_TEXT" ]]; then
    printf '%s\n' "$SUMMARY_TEXT"
fi

FINAL_RC="$CLI_RC"
if [[ "$RESULT_STATUS" != "ok" && "$FINAL_RC" -eq 0 ]]; then
    log_error "fail-closed: Freehand reported result status='$RESULT_STATUS' despite CLI exit 0."
    FINAL_RC=1
fi

if [[ -f "$SCRIPT_DIR/lib/classify-error.sh" ]]; then
    # shellcheck source=./lib/classify-error.sh
    source "$SCRIPT_DIR/lib/classify-error.sh"
    CATEGORY="$(classify_error "$SUMMARY_TEXT" "$FINAL_RC" "freehand")"
    printf '# LOOM_TERMINAL_RESULT v=1 provider=freehand account=%s category=%s exit_code=%s\n' \
        "$PROFILE_LABEL" "$CATEGORY" "$FINAL_RC" >&2
fi

exit "$FINAL_RC"
