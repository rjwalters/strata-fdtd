#!/usr/bin/env bash
# guard-agy-bridge.sh — Antigravity CLI (`agy`) `PreToolUse` / `Stop` /
# `PreInvocation` → Loom guard bridge (issue #17277).
#
# ============================================================================
# WHAT THIS IS
# ============================================================================
#
# Loom's guards (`guard-destructive.sh`, `guard-worktree-paths.sh`,
# `guard-loom-workflow.sh`, `guard-mcp-tools.sh`, `guard-uncommitted-work.sh`,
# `roll-pause.sh`, `methodology-inject.sh`, `skill-router.sh`) are Claude Code
# hooks. Antigravity (`agy`) has its own hooks engine (`.agents/hooks.json` and
# `$AGY_HOME/.gemini/config/hooks.json`) using camelCase protojson payloads and
# Antigravity-specific tool names (`run_command`, `edit_file`, `write_file`,
# `call_mcp_tool`).
#
# This file is the adapter/normalization layer at the guard boundary:
#
#   1. `PreToolUse` (FAIL-CLOSED):
#      - `run_command` -> wrap as Claude `Bash` (`tool_input.command`) and run
#        through `roll-pause.sh`, `guard-loom-workflow.sh`, and
#        `guard-destructive.sh`.
#      - `edit_file` / `write_file` -> wrap as Claude `Edit`/`Write`
#        (`tool_input.file_path`) and run through `roll-pause.sh` and
#        `guard-worktree-paths.sh`.
#      - `manage_task` (`Action == "send_input"`) -> run `roll-pause.sh` and
#        check `args.Input` through `guard-loom-workflow.sh` +
#        `guard-destructive.sh`.
#      - MCP tools (`loom_*` / `mcp_loom_*` / `mcp__loom__*` / `call_mcp_tool`
#        with `ServerName == "loom"`) -> normalize to `mcp__loom__<name>` and
#        run through `roll-pause.sh` and `guard-mcp-tools.sh`.
#      - All other Antigravity tools -> run `roll-pause.sh` (if daemon item)
#        and emit `{"decision":"allow"}`.
#      - `ask` -> translated to `{"decision":"deny",...}` when
#        `LOOM_HEADLESS_SESSION`, `LOOM_ROLE`, or `LOOM_SWEEP_ID` is set;
#        passed through as `{"decision":"ask","reason":...}` in interactive
#        attended sessions.
#      - Fail-closed `EXIT` trap on `PreToolUse`: Antigravity fails OPEN on
#        non-zero exit codes, missing output, or invalid JSON, so any
#        unexpected crash or trapped signal before a decision emits
#        `{"decision":"deny","reason":"guard-agy-bridge internal error (fail-closed) ..."}`
#        and exits `0`.
#   2. `Stop` (fail-open `{}`):
#      - When `continuationActive` (or `continuation_active`) is not `true`, invoke
#        `guard-uncommitted-work.sh` and translate Claude
#        `{"decision":"block","reason":...}` ->
#        `{"decision":"continue","reason":...}`.
#   3. `PreInvocation` (fail-open `{}`):
#      - When `lastUserInput` is non-empty, optionally invoke
#        `methodology-inject.sh` and `skill-router.sh`, translating
#        `additionalContext` -> `{"injectSteps":[{"systemMessage":{"systemMessage":...}}]}`.
#
# USAGE:
#   guard-agy-bridge.sh [--project-root <abs-path>] [--loom-hook-version N]
#
# Env:
#   LOOM_AGY_BRIDGE_GUARD_DIR   override directory for sibling guards (test seam)
#   LOOM_AGY_BRIDGE_TRACE_FILE  append JSONL trace per decision (test seam)

# Deliberately NOT `set -e`: a non-zero from any probe must fall into the
# explicit handler / fail-closed trap rather than silently aborting.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd 2>/dev/null || echo ".")"
GUARD_DIR="${LOOM_AGY_BRIDGE_GUARD_DIR:-$SCRIPT_DIR}"

PROJECT_ROOT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --project-root)
            PROJECT_ROOT="${2:-}"
            shift 2 || shift
            ;;
        --project-root=*)
            PROJECT_ROOT="${1#--project-root=}"
            shift
            ;;
        --loom-hook-version|--loom-hook-version=*)
            [[ "$1" == "--loom-hook-version" ]] && shift
            shift
            ;;
        *)
            shift
            ;;
    esac
done

if [[ -n "$PROJECT_ROOT" ]]; then
    export LOOM_PROJECT_ROOT="$PROJECT_ROOT"
fi

if [[ -f "$GUARD_DIR/../scripts/lib/canonical-path.sh" ]]; then
    # shellcheck source=../scripts/lib/canonical-path.sh
    source "$GUARD_DIR/../scripts/lib/canonical-path.sh" 2>/dev/null || true
fi

# ---------------------------------------------------------------------------
# Response encoding + fail-closed safety net
# ---------------------------------------------------------------------------

trace() {
    [[ -n "${LOOM_AGY_BRIDGE_TRACE_FILE:-}" ]] || return 0
    { printf '%s\n' "$1" >> "$LOOM_AGY_BRIDGE_TRACE_FILE"; } 2>/dev/null || true
    return 0
}

DECIDED=0
# 1 while event is PreToolUse or unknown/unparsed; 0 for Stop / PreInvocation /
# advisory events where failing open (`{}`) is the contract.
FAIL_CLOSED_ON_TRAP=1

emit_json_and_exit() {
    local json="$1"
    DECIDED=1
    printf '%s\n' "$json"
    exit 0
}

emit_allow() {
    trace "{\"event\":\"${EVENT_NAME:-PreToolUse}\",\"decision\":\"allow\",\"tool\":\"${TOOL_NAME:-}\"}"
    emit_json_and_exit '{"decision":"allow"}'
}

emit_deny() {
    local reason="$1"
    [[ -n "$reason" ]] || reason="Blocked by Loom guard policy (no reason supplied)."
    DECIDED=1
    trace "{\"event\":\"${EVENT_NAME:-PreToolUse}\",\"decision\":\"deny\",\"tool\":\"${TOOL_NAME:-}\"}"
    if command -v jq >/dev/null 2>&1 && jq -nc --arg reason "$reason" \
        '{decision: "deny", reason: $reason}' 2>/dev/null; then
        exit 0
    fi
    local escaped
    escaped=$(printf '%s' "$reason" \
        | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/\t/\\t/g' \
        | awk 'NR>1{printf "\\n"} {printf "%s", $0}')
    printf '{"decision":"deny","reason":"%s"}\n' "$escaped"
    exit 0
}

emit_ask() {
    local reason="$1"
    [[ -n "$reason" ]] || reason="Confirmation required by Loom guard policy."
    DECIDED=1
    trace "{\"event\":\"${EVENT_NAME:-PreToolUse}\",\"decision\":\"ask\",\"tool\":\"${TOOL_NAME:-}\"}"
    if command -v jq >/dev/null 2>&1 && jq -nc --arg reason "$reason" \
        '{decision: "ask", reason: $reason}' 2>/dev/null; then
        exit 0
    fi
    local escaped
    escaped=$(printf '%s' "$reason" \
        | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/\t/\\t/g' \
        | awk 'NR>1{printf "\\n"} {printf "%s", $0}')
    printf '{"decision":"ask","reason":"%s"}\n' "$escaped"
    exit 0
}

FAIL_CLOSED_PREFIX="guard-agy-bridge internal error (fail-closed)"

fail_closed() {
    emit_deny "$FAIL_CLOSED_PREFIX: $1"
}

# Antigravity fails OPEN on non-zero hook exit codes, empty stdout, or invalid
# JSON. Any unexpected exit before a decision on PreToolUse (or before the
# event is parsed) therefore emits a valid exit-0 deny JSON object.
# shellcheck disable=SC2329  # invoked via `trap bridge_safety_net EXIT`
bridge_safety_net() {
    local rc=$?
    [[ "$DECIDED" == "1" ]] && return 0
    DECIDED=1
    if [[ "$FAIL_CLOSED_ON_TRAP" == "1" ]]; then
        printf '{"decision":"deny","reason":"%s (status %s)"}\n' \
            "$FAIL_CLOSED_PREFIX: hook terminated before reaching a decision" "$rc"
    else
        printf '{}\n'
    fi
    exit 0
}
trap bridge_safety_net EXIT
trap 'exit 0' TERM INT HUP

is_headless_session() {
    [[ -n "${LOOM_HEADLESS_SESSION:-}" || -n "${LOOM_ROLE:-}" || -n "${LOOM_SWEEP_ID:-}" ]]
}

# ---------------------------------------------------------------------------
# Read + parse Antigravity hook event
# ---------------------------------------------------------------------------

EVENT_NAME=""
TOOL_NAME=""
INPUT="$(cat 2>/dev/null)" || INPUT=""

if [[ -z "${INPUT//[[:space:]]/}" ]]; then
    fail_closed "hook stdin payload was empty."
fi

if ! command -v jq >/dev/null 2>&1; then
    fail_closed "jq is not on PATH, so the hook payload cannot be parsed."
fi

if ! printf '%s' "$INPUT" | jq -e . >/dev/null 2>&1; then
    fail_closed "hook stdin payload is not valid JSON."
fi

EVENT_NAME="$(printf '%s' "$INPUT" | jq -r '.hookEventName // .hook_event_name // empty' 2>/dev/null)" || EVENT_NAME=""
if [[ -z "$EVENT_NAME" ]]; then
    fail_closed "missing hookEventName in hook payload."
fi

EVENT_CWD="$(printf '%s' "$INPUT" | jq -r '.cwd // empty' 2>/dev/null)" || EVENT_CWD=""
GUARD_CWD="${EVENT_CWD:-$PWD}"

# ---------------------------------------------------------------------------
# Helpers shared across events
# ---------------------------------------------------------------------------

main_root_of() {
    local dir="$1" common root
    [[ -n "$dir" && -d "$dir" ]] || return 0
    common=$(cd "$dir" 2>/dev/null && git rev-parse --git-common-dir 2>/dev/null) || return 0
    [[ -n "$common" ]] || return 0
    root=$(cd "$dir" 2>/dev/null && CDPATH='' cd -- "$common/.." 2>/dev/null && pwd -P) || return 0
    printf '%s' "$root"
}

run_guard() {
    local guard="$1" payload="$2"
    if [[ ! -r "$GUARD_DIR/$guard" ]]; then
        printf 'broken\tguard %s is missing or unreadable at %s' "$guard" "$GUARD_DIR"
        return 0
    fi
    local out rc=0
    out="$(cd "${GUARD_CWD:-$PWD}" 2>/dev/null || true; printf '%s' "$payload" | bash "$GUARD_DIR/$guard" 2>/dev/null)" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        printf 'broken\tguard %s exited %s' "$guard" "$rc"
        return 0
    fi
    if [[ -z "${out//[[:space:]]/}" ]]; then
        printf 'allow\t'
        return 0
    fi
    local decision reason
    decision="$(printf '%s' "$out" | jq -r '.hookSpecificOutput.permissionDecision // empty' 2>/dev/null)" || decision=""
    reason="$(printf '%s' "$out" | jq -r '.hookSpecificOutput.permissionDecisionReason // empty' 2>/dev/null)" || reason=""
    case "$decision" in
        deny|ask)
            printf '%s\t%s' "$decision" "$reason"
            ;;
        allow|"")
            if printf '%s' "$out" | jq -e . >/dev/null 2>&1; then
                printf 'allow\t'
            else
                printf 'broken\tguard %s emitted non-JSON output' "$guard"
            fi
            ;;
        *)
            printf 'broken\tguard %s emitted unknown permissionDecision %s' "$guard" "$decision"
            ;;
    esac
}

PENDING_ASK_REASON=""
apply_result() {
    local result="$1" context="$2"
    local decision="${result%%$'\t'*}"
    local reason="${result#*$'\t'}"
    [[ "$reason" == "$result" ]] && reason=""

    case "$decision" in
        allow)
            return 0
            ;;
        deny)
            emit_deny "$reason"
            ;;
        ask)
            if is_headless_session; then
                emit_deny "BLOCKED (Loom: 'ask' is not answerable in a headless/role agy session, so it is denied): $reason"
            fi
            # Record first ask and keep evaluating remaining guards so a hard
            # deny in a subsequent guard still wins over ask.
            if [[ -z "$PENDING_ASK_REASON" ]]; then
                PENDING_ASK_REASON="$reason"
            fi
            return 0
            ;;
        broken|*)
            fail_closed "$context: ${reason:-the guard produced no usable decision}."
            ;;
    esac
}

run_roll_pause_if_active() {
    [[ -n "${LOOM_DAEMON_ITEM_ID:-}" && -r "$GUARD_DIR/roll-pause.sh" ]] || return 0
    local pause_out pause_reason
    pause_out="$(cd "${GUARD_CWD:-$PWD}" 2>/dev/null || true; printf '%s' "$INPUT" | LOOM_ROLL_PAUSE_LEDGER=0 LOOM_ROLL_PAUSE_RUNTIME=agy \
        LOOM_ROLL_PAUSE_PARK_SECS="${LOOM_ROLL_PAUSE_AGY_PARK_SECS:-20}" \
        bash "$GUARD_DIR/roll-pause.sh" 2>/dev/null)" || pause_out=""
    pause_reason="$(printf '%s' "$pause_out" | jq -r 'select(.hookSpecificOutput.permissionDecision? == "deny") | .hookSpecificOutput.permissionDecisionReason // empty' 2>/dev/null)" || pause_reason=""
    [[ -z "$pause_reason" ]] || emit_deny "$pause_reason"
}

# ---------------------------------------------------------------------------
# Event dispatch: Stop
# ---------------------------------------------------------------------------

if [[ "$EVENT_NAME" == "Stop" ]]; then
    FAIL_CLOSED_ON_TRAP=0
    CONTINUATION_ACTIVE="$(printf '%s' "$INPUT" | jq -r 'if (.continuationActive // .continuation_active) == true then "true" else "false" end' 2>/dev/null)" || CONTINUATION_ACTIVE="false"
    if [[ "$CONTINUATION_ACTIVE" == "true" ]]; then
        trace '{"event":"Stop","decision":"allow","reason":"continuationActive"}'
        emit_json_and_exit '{}'
    fi

    if [[ ! -r "$GUARD_DIR/guard-uncommitted-work.sh" ]]; then
        trace '{"event":"Stop","decision":"allow","reason":"guard-uncommitted-work-missing"}'
        emit_json_and_exit '{}'
    fi

    CONVERSATION_ID="$(printf '%s' "$INPUT" | jq -r '.conversationId // .session_id // empty' 2>/dev/null)" || CONVERSATION_ID=""
    TRANSCRIPT_PATH="$(printf '%s' "$INPUT" | jq -r '.transcriptPath // .transcript_path // empty' 2>/dev/null)" || TRANSCRIPT_PATH=""
    STOP_REQ="$(jq -nc \
        --arg session_id "$CONVERSATION_ID" \
        --arg transcript_path "$TRANSCRIPT_PATH" \
        --arg cwd "$GUARD_CWD" \
        '{
            hook_event_name: "Stop",
            session_id: $session_id,
            transcript_path: $transcript_path,
            cwd: $cwd,
            stop_hook_active: false
        }' 2>/dev/null)" || STOP_REQ=""

    if [[ -z "$STOP_REQ" ]]; then
        emit_json_and_exit '{}'
    fi

    STOP_OUT="$(cd "${GUARD_CWD:-$PWD}" 2>/dev/null || true; printf '%s' "$STOP_REQ" | bash "$GUARD_DIR/guard-uncommitted-work.sh" 2>/dev/null)" || STOP_OUT=""
    if [[ -n "${STOP_OUT//[[:space:]]/}" ]] && printf '%s' "$STOP_OUT" | jq -e '.decision == "block"' >/dev/null 2>&1; then
        STOP_REASON="$(printf '%s' "$STOP_OUT" | jq -r '.reason // "Uncommitted work detected in managed worktree."')"
        STOP_RESP="$(jq -nc --arg reason "$STOP_REASON" '{decision: "continue", reason: $reason}' 2>/dev/null)" || STOP_RESP='{"decision":"continue","reason":"Uncommitted work detected in managed worktree."}'
        trace '{"event":"Stop","decision":"continue"}'
        emit_json_and_exit "$STOP_RESP"
    fi

    trace '{"event":"Stop","decision":"allow"}'
    emit_json_and_exit '{}'
fi

# ---------------------------------------------------------------------------
# Event dispatch: PreInvocation (optional advisory context injection)
# ---------------------------------------------------------------------------

if [[ "$EVENT_NAME" == "PreInvocation" ]]; then
    FAIL_CLOSED_ON_TRAP=0
    LAST_USER_INPUT="$(printf '%s' "$INPUT" | jq -r '.lastUserInput // empty' 2>/dev/null)" || LAST_USER_INPUT=""
    if [[ -z "${LAST_USER_INPUT//[[:space:]]/}" ]]; then
        emit_json_and_exit '{}'
    fi

    CONVERSATION_ID="$(printf '%s' "$INPUT" | jq -r '.conversationId // .session_id // empty' 2>/dev/null)" || CONVERSATION_ID=""
    PROMPT_REQ="$(jq -nc \
        --arg prompt "$LAST_USER_INPUT" \
        --arg session_id "$CONVERSATION_ID" \
        --arg cwd "$GUARD_CWD" \
        '{prompt: $prompt, session_id: $session_id, cwd: $cwd}' 2>/dev/null)" || PROMPT_REQ=""

    [[ -n "$PROMPT_REQ" ]] || emit_json_and_exit '{}'

    COMBINED_CONTEXT=""
    for helper in methodology-inject.sh skill-router.sh; do
        [[ -r "$GUARD_DIR/$helper" ]] || continue
        HELPER_OUT="$(cd "${GUARD_CWD:-$PWD}" 2>/dev/null || true; printf '%s' "$PROMPT_REQ" | bash "$GUARD_DIR/$helper" 2>/dev/null)" || HELPER_OUT=""
        CTX="$(printf '%s' "$HELPER_OUT" | jq -r '.hookSpecificOutput.additionalContext // empty' 2>/dev/null)" || CTX=""
        if [[ -n "$CTX" ]]; then
            if [[ -n "$COMBINED_CONTEXT" ]]; then
                COMBINED_CONTEXT+=$'\n\n'"$CTX"
            else
                COMBINED_CONTEXT="$CTX"
            fi
        fi
    done

    if [[ -z "$COMBINED_CONTEXT" ]]; then
        emit_json_and_exit '{}'
    fi

    INJECT_RESP="$(jq -nc --arg msg "$COMBINED_CONTEXT" \
        '{injectSteps: [{systemMessage: {systemMessage: $msg}}]}' 2>/dev/null)" || INJECT_RESP='{}'
    trace '{"event":"PreInvocation","decision":"inject"}'
    emit_json_and_exit "$INJECT_RESP"
fi

# ---------------------------------------------------------------------------
# Event dispatch: advisory non-PreToolUse events (SessionStart, PostToolUse, PostInvocation)
# ---------------------------------------------------------------------------

case "$EVENT_NAME" in
    SessionStart|PostToolUse|PostInvocation)
        FAIL_CLOSED_ON_TRAP=0
        emit_json_and_exit '{}'
        ;;
    PreToolUse)
        ;;
    *)
        fail_closed "unexpected hookEventName '$EVENT_NAME'."
        ;;
esac

# ---------------------------------------------------------------------------
# PreToolUse
# ---------------------------------------------------------------------------

TOOL_NAME="$(printf '%s' "$INPUT" | jq -r '.toolCall.name // .tool_name // empty' 2>/dev/null)" || TOOL_NAME=""
if [[ -z "$TOOL_NAME" ]]; then
    fail_closed "PreToolUse payload has no toolCall.name."
fi

run_roll_pause_if_active

validate_tool_workdir() {
    local workdir="$1"
    [[ -n "$workdir" ]] || return 0
    if [[ "$workdir" != /* ]]; then
        if [[ -n "$EVENT_CWD" ]]; then
            GUARD_CWD="${EVENT_CWD%/}/$workdir"
        else
            GUARD_CWD="$workdir"
        fi
    else
        GUARD_CWD="$workdir"
    fi
    local guard_main_root anchor_main_root
    guard_main_root="$(main_root_of "$GUARD_CWD")"
    anchor_main_root="$(main_root_of "$EVENT_CWD")"
    [[ -z "$anchor_main_root" ]] && anchor_main_root="$(main_root_of "$PROJECT_ROOT")"
    if [[ -z "$guard_main_root" || -z "$anchor_main_root" || "$guard_main_root" != "$anchor_main_root" ]]; then
        fail_closed "tool '$TOOL_NAME' set cwd/workdir '$workdir', which does not resolve to the acting session's git repository."
    fi
}

check_shell_command() {
    local cmd="$1"
    local req
    req="$(jq -nc --arg command "$cmd" --arg cwd "$GUARD_CWD" \
        '{hook_event_name: "PreToolUse", tool_name: "Bash", tool_input: {command: $command}, cwd: $cwd}' 2>/dev/null)"
    if [[ -z "$req" ]]; then
        fail_closed "the normalized Bash guard request for '$TOOL_NAME' could not be encoded."
    fi
    apply_result "$(run_guard guard-loom-workflow.sh "$req")" "guard-loom-workflow.sh"
    apply_result "$(run_guard guard-destructive.sh "$req")" "guard-destructive.sh"
    if [[ -n "$PENDING_ASK_REASON" ]]; then
        emit_ask "$PENDING_ASK_REASON"
    fi
    emit_allow
}

check_file_write_paths() {
    local claude_tool="$1"
    shift
    local target canonical req
    if [[ $# -eq 0 ]]; then
        fail_closed "tool '$TOOL_NAME' mutates files but no target path could be extracted from toolCall.args."
    fi
    for target in "$@"; do
        canonical="$target"
        if declare -F loom_canonical_path >/dev/null 2>&1; then
            canonical="$(loom_canonical_path "$target" "$GUARD_CWD")"
        fi
        [[ -n "$canonical" ]] || fail_closed "target path '$target' could not be canonicalized."
        req="$(jq -nc --arg tool "$claude_tool" --arg path "$canonical" --arg cwd "$GUARD_CWD" \
            '{hook_event_name: "PreToolUse", tool_name: $tool, tool_input: {file_path: $path}, cwd: $cwd}' 2>/dev/null)"
        if [[ -z "$req" ]]; then
            fail_closed "the normalized $claude_tool guard request for '$target' could not be encoded."
        fi
        apply_result "$(run_guard guard-worktree-paths.sh "$req")" "guard-worktree-paths.sh"
    done
    if [[ -n "$PENDING_ASK_REASON" ]]; then
        emit_ask "$PENDING_ASK_REASON"
    fi
    emit_allow
}

check_mcp_tool() {
    local normalized_name="$1" args_json="$2"
    local req
    req="$(jq -nc --arg tool "$normalized_name" --argjson input "$args_json" --arg cwd "$GUARD_CWD" \
        '{hook_event_name: "PreToolUse", tool_name: $tool, tool_input: $input, cwd: $cwd}' 2>/dev/null)"
    if [[ -z "$req" ]]; then
        fail_closed "the normalized MCP guard request for '$TOOL_NAME' could not be encoded."
    fi
    apply_result "$(run_guard guard-mcp-tools.sh "$req")" "guard-mcp-tools.sh"
    if [[ -n "$PENDING_ASK_REASON" ]]; then
        emit_ask "$PENDING_ASK_REASON"
    fi
    emit_allow
}

case "$TOOL_NAME" in
    run_command|Bash|bash|shell|shell_command|exec_command)
        CMD="$(printf '%s' "$INPUT" | jq -r '
            (.toolCall.args // .tool_input // {}) as $a
            | [ ($a.CommandLine? // empty), ($a.commandLine? // empty),
                ($a.command? // empty), ($a.cmd? // empty) ]
              | map(select(type == "string" and . != "")) | .[0] // empty
        ' 2>/dev/null)" || CMD=""
        if [[ -z "${CMD//[[:space:]]/}" ]]; then
            fail_closed "tool '$TOOL_NAME' is a command-execution tool but no CommandLine could be extracted."
        fi
        ARG_WORKDIR="$(printf '%s' "$INPUT" | jq -r '
            (.toolCall.args // .tool_input // {}) as $a
            | [ ($a.Cwd? // empty), ($a.cwd? // empty), ($a.workdir? // empty) ]
              | map(select(type == "string" and . != "")) | .[0] // empty
        ' 2>/dev/null)" || ARG_WORKDIR=""
        validate_tool_workdir "$ARG_WORKDIR"
        check_shell_command "$CMD"
        ;;
    manage_task)
        TASK_ACTION="$(printf '%s' "$INPUT" | jq -r '(.toolCall.args.Action // .toolCall.args.action // empty)' 2>/dev/null)" || TASK_ACTION=""
        if [[ "$TASK_ACTION" == "send_input" ]]; then
            TASK_INPUT="$(printf '%s' "$INPUT" | jq -r '(.toolCall.args.Input // .toolCall.args.input // empty)' 2>/dev/null)" || TASK_INPUT=""
            if [[ -n "${TASK_INPUT//[[:space:]]/}" ]]; then
                check_shell_command "$TASK_INPUT"
            fi
        fi
        emit_allow
        ;;
    edit_file|write_file|replace_file_content|multi_replace_file_content|write_to_file|Edit|Write|MultiEdit|NotebookEdit)
        CLAUDE_TOOL="Edit"
        [[ "$TOOL_NAME" == "write_file" || "$TOOL_NAME" == "write_to_file" || "$TOOL_NAME" == "Write" ]] && CLAUDE_TOOL="Write"
        TARGETS=()
        while IFS= read -r p; do
            [[ -n "$p" ]] && TARGETS+=("$p")
        done < <(printf '%s' "$INPUT" | jq -r '
            (.toolCall.args // .tool_input // {}) as $a
            | [ ($a.Path? // empty), ($a.path? // empty),
                ($a.TargetFile? // empty), ($a.file_path? // empty),
                ($a.target_file? // empty), ($a.notebook_path? // empty) ]
              | map(select(type == "string" and . != "")) | .[]
        ' 2>/dev/null)
        check_file_write_paths "$CLAUDE_TOOL" ${TARGETS[@]+"${TARGETS[@]}"}
        ;;
    loom_read|mcp__loom__read|mcp_loom_read)
        emit_allow
        ;;
    loom_write|loom_edit)
        CLAUDE_TOOL="Edit"
        [[ "$TOOL_NAME" == "loom_write" ]] && CLAUDE_TOOL="Write"
        TARGETS=()
        while IFS= read -r p; do
            [[ -n "$p" ]] && TARGETS+=("$p")
        done < <(printf '%s' "$INPUT" | jq -r '
            (.toolCall.args // .tool_input // {}) as $a
            | [ ($a.path? // empty), ($a.Path? // empty), ($a.file_path? // empty) ]
              | map(select(type == "string" and . != "")) | .[]
        ' 2>/dev/null)
        check_file_write_paths "$CLAUDE_TOOL" ${TARGETS[@]+"${TARGETS[@]}"}
        ;;
    loom_bash)
        CMD="$(printf '%s' "$INPUT" | jq -r '
            (.toolCall.args // .tool_input // {}) as $a
            | [ ($a.command? // empty), ($a.CommandLine? // empty), ($a.cmd? // empty) ]
              | map(select(type == "string" and . != "")) | .[0] // empty
        ' 2>/dev/null)" || CMD=""
        if [[ -z "${CMD//[[:space:]]/}" ]]; then
            fail_closed "tool '$TOOL_NAME' is a command-execution tool but no command could be extracted."
        fi
        check_shell_command "$CMD"
        ;;
    mcp__loom__*|mcp_loom_*|loom_*)
        SUFFIX="$TOOL_NAME"
        case "$TOOL_NAME" in
            mcp__loom__*) SUFFIX="${TOOL_NAME#mcp__loom__}" ;;
            mcp_loom_*)   SUFFIX="${TOOL_NAME#mcp_loom_}" ;;
            loom_*)       SUFFIX="${TOOL_NAME#loom_}" ;;
        esac
        [[ -n "$SUFFIX" ]] || fail_closed "MCP tool '$TOOL_NAME' has no tool suffix."
        MCP_ARGS="$(printf '%s' "$INPUT" | jq -c '(.toolCall.args // .tool_input // {}) | if type == "object" then . else {} end' 2>/dev/null)" || MCP_ARGS="{}"
        check_mcp_tool "mcp__loom__${SUFFIX}" "$MCP_ARGS"
        ;;
    call_mcp_tool)
        SERVER_NAME="$(printf '%s' "$INPUT" | jq -r '(.toolCall.args.ServerName // .toolCall.args.serverName // empty)' 2>/dev/null)" || SERVER_NAME=""
        if [[ "$SERVER_NAME" == "loom" || "$SERVER_NAME" == "loom-native" ]]; then
            RAW_TOOL="$(printf '%s' "$INPUT" | jq -r '(.toolCall.args.Name // .toolCall.args.name // .toolCall.args.ToolName // .toolCall.args.toolName // empty)' 2>/dev/null)" || RAW_TOOL=""
            [[ -n "$RAW_TOOL" ]] || fail_closed "call_mcp_tool targeting ServerName '$SERVER_NAME' has no tool Name."
            MCP_ARGS="$(printf '%s' "$INPUT" | jq -c '(.toolCall.args.Arguments // .toolCall.args.arguments // .toolCall.args.Args // .toolCall.args.args // {}) | if type == "object" then . else {} end' 2>/dev/null)" || MCP_ARGS="{}"
            case "$RAW_TOOL" in
                loom_read)
                    emit_allow
                    ;;
                loom_write|loom_edit)
                    CLAUDE_TOOL="Edit"
                    [[ "$RAW_TOOL" == "loom_write" ]] && CLAUDE_TOOL="Write"
                    TARGET_PATH="$(printf '%s' "$MCP_ARGS" | jq -r '(.path // .Path // .file_path // empty)' 2>/dev/null)" || TARGET_PATH=""
                    check_file_write_paths "$CLAUDE_TOOL" ${TARGET_PATH:+"$TARGET_PATH"}
                    ;;
                loom_bash)
                    CMD="$(printf '%s' "$MCP_ARGS" | jq -r '(.command // .CommandLine // .cmd // empty)' 2>/dev/null)" || CMD=""
                    [[ -n "${CMD//[[:space:]]/}" ]] || fail_closed "call_mcp_tool '$RAW_TOOL' has no command."
                    check_shell_command "$CMD"
                    ;;
                *)
                    if [[ "$SERVER_NAME" == "loom" ]]; then
                        SUFFIX="$RAW_TOOL"
                        case "$RAW_TOOL" in
                            mcp__loom__*) SUFFIX="${RAW_TOOL#mcp__loom__}" ;;
                            mcp_loom_*)   SUFFIX="${RAW_TOOL#mcp_loom_}" ;;
                            loom_*)       SUFFIX="${RAW_TOOL#loom_}" ;;
                        esac
                        check_mcp_tool "mcp__loom__${SUFFIX}" "$MCP_ARGS"
                    fi
                    ;;
            esac
        fi
        emit_allow
        ;;
    *)
        emit_allow
        ;;
esac
