#!/usr/bin/env bash
# guard-freehand-bridge.sh — Freehand `pre_bash` → Loom guard bridge (#17331).
#
# Freehand (`freehand-ai >= 0.1.3`, freehand/hooks.py) invokes user-only
# `pre_bash` hooks with a JSON event on stdin:
#   {"event": "pre_bash", "session": "<id>", "cwd": "<path>", "command": "<cmd>"}
#
# Wire contract (verified in freehand/hooks.py lines 67-97):
#   - Exit 0            -> allow command execution.
#   - Non-zero exit     -> block command execution; stderr (else stdout, first
#                          1000 chars) is returned to the model as the refusal.
#   - Hook timeout / OS error -> Freehand ITSELF blocks the command (fails closed
#                          natively, unlike Codex's silence-means-allow wire).
#
# This bridge normalizes Freehand's `pre_bash` payload into a Claude-shaped
# `PreToolUse` `Bash` event and runs Loom's existing shared policy scripts:
#   1. `guard-loom-workflow.sh` (blocks raw `gh pr merge`, `gh issue create`, etc.)
#   2. `guard-destructive.sh`   (always; the #4791 ungated denial floor cannot be
#                                skipped by any env var, container seat included —
#                                forge/network/docker-socket effects escape a mount).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd 2>/dev/null || echo ".")"
GUARD_DIR="${LOOM_FREEHAND_BRIDGE_GUARD_DIR:-$SCRIPT_DIR}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --project-root)
            export LOOM_PROJECT_ROOT="${2:-}"
            shift 2 || shift
            ;;
        --project-root=*)
            export LOOM_PROJECT_ROOT="${1#--project-root=}"
            shift
            ;;
        *)
            shift
            ;;
    esac
done

DECIDED=0
deny_cmd() {
    DECIDED=1
    local reason="${1:-Blocked by Loom Freehand pre_bash guard.}"
    printf '%s\n' "$reason" >&2
    exit 1
}

allow_cmd() {
    DECIDED=1
    exit 0
}

# shellcheck disable=SC2329
safety_trap() {
    local rc=$?
    [[ "$DECIDED" == "1" ]] && return 0
    DECIDED=1
    printf 'BLOCKED (Loom Freehand guard bridge, fail-closed): bridge exited unexpectedly (rc=%s) before reaching a decision.\n' "$rc" >&2
    exit 1
}
trap safety_trap EXIT

INPUT="$(cat 2>/dev/null)" || INPUT=""
if [[ -z "${INPUT//[[:space:]]/}" ]]; then
    deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): empty pre_bash payload."
fi

if ! command -v jq >/dev/null 2>&1; then
    deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): jq is required on PATH."
fi

if ! printf '%s' "$INPUT" | jq -e -s 'length == 1 and (.[0] | type == "object")' >/dev/null 2>&1; then
    deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): pre_bash payload is not a single JSON object."
fi

EVENT="$(printf '%s' "$INPUT" | jq -r '.event // empty' 2>/dev/null)" || EVENT=""
if [[ "$EVENT" != "pre_bash" ]]; then
    deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): expected event 'pre_bash', got '${EVENT:-<missing>}'."
fi

HAS_CMD="$(printf '%s' "$INPUT" | jq -r 'if (.command | type) == "string" then "yes" else "no" end' 2>/dev/null)" || HAS_CMD="no"
if [[ "$HAS_CMD" != "yes" ]]; then
    deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): pre_bash payload missing string .command."
fi

CLAUDE_PAYLOAD="$(printf '%s' "$INPUT" | jq -c '{
    hook_event_name: "PreToolUse",
    session_id: (.session // "freehand"),
    cwd: (.cwd // "."),
    tool_name: "Bash",
    tool_input: { command: .command }
}' 2>/dev/null)" || deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): failed to normalize payload."

run_claude_guard() {
    local guard_script="$1"
    [[ -f "$guard_script" ]] || deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): required guard missing: $guard_script"
    local out rc
    out="$(printf '%s\n' "$CLAUDE_PAYLOAD" | bash "$guard_script" 2>/dev/null)"
    rc=$?
    if [[ "$rc" -ne 0 ]]; then
        deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): sub-guard $(basename "$guard_script") exited $rc."
    fi
    [[ -z "${out//[[:space:]]/}" ]] && return 0
    if ! printf '%s' "$out" | jq -e -s 'length == 1 and (.[0] | type == "object")' >/dev/null 2>&1; then
        deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): sub-guard $(basename "$guard_script") emitted malformed JSON."
    fi
    local cont decision reason
    cont="$(printf '%s' "$out" | jq -r 'if .continue == false then "no" else "yes" end' 2>/dev/null)" || cont="no"
    if [[ "$cont" != "yes" ]]; then
        reason="$(printf '%s' "$out" | jq -r '.stopReason // .reason // empty' 2>/dev/null)" || reason=""
        deny_cmd "${reason:-Blocked by $(basename "$guard_script") (continue=false).}"
    fi
    decision="$(printf '%s' "$out" | jq -r '.hookSpecificOutput.permissionDecision // .decision // empty' 2>/dev/null)" || deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): unreadable decision from $(basename "$guard_script")."
    reason="$(printf '%s' "$out" | jq -r '.hookSpecificOutput.permissionDecisionReason // .reason // empty' 2>/dev/null)" || reason=""
    case "$decision" in
        ""|allow|approve)
            return 0
            ;;
        deny|block|ask)
            deny_cmd "${reason:-Blocked by $(basename "$guard_script") ($decision).}"
            ;;
        *)
            deny_cmd "BLOCKED (Loom Freehand guard bridge, fail-closed): unrecognized decision '$decision' from $(basename "$guard_script")."
            ;;
    esac
}

run_claude_guard "$GUARD_DIR/guard-loom-workflow.sh"

run_claude_guard "$GUARD_DIR/guard-destructive.sh"

allow_cmd
