#!/usr/bin/env bash
# Tests headless Claude prompt-cache TTL defaults (5m instead of 1h) and
# capability-gated `--exclude-dynamic-system-prompt-sections` injection
# (issue #17085) across both `spawn-claude.sh` and `claude-wrapper.sh`.
#
# Hermetic: uses stub `claude` binaries under mktemp -d and explicit caller
# credentials (LOOM_SPAWN_NO_EXPORT=1) — no real loom-daemon, token pool, or
# network calls.
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PASS=0
FAIL=0
ok() { PASS=$((PASS + 1)); echo "  ok: $1"; }
bad() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
WS="$T/ws"
mkdir -p "$WS/.loom" "$T/bin-new" "$T/bin-old"
ln -s "$SCRIPTS_DIR" "$WS/.loom/scripts"
echo '{"runtimes": {"containment": {"enabled": false}}}' >"$WS/.loom/config.json"

# Stub claude (new CLI): advertises --exclude-dynamic-system-prompt-sections on --help
cat >"$T/bin-new/claude" <<'STUB'
#!/usr/bin/env bash
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: claude [options]"
    echo "  --exclude-dynamic-system-prompt-sections  Move dynamic sections out of system prompt"
    exit 0
fi
echo "TTL=${CLAUDE_CODE_PROMPT_CACHE_TTL:-<unset>}"
echo "SUB_TTL=${CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL:-<unset>}"
echo "ARGS=$*"
STUB

# Stub claude (older CLI): does NOT advertise --exclude-dynamic-system-prompt-sections
cat >"$T/bin-old/claude" <<'STUB'
#!/usr/bin/env bash
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: claude [options]"
    exit 0
fi
echo "TTL=${CLAUDE_CODE_PROMPT_CACHE_TTL:-<unset>}"
echo "SUB_TTL=${CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL:-<unset>}"
echo "ARGS=$*"
STUB

chmod +x "$T/bin-new/claude" "$T/bin-old/claude"
if [[ ! -x "$T/bin-new/claude" || ! -x "$T/bin-old/claude" ]]; then
    echo "Claude stubs require an executable TMPDIR" >&2
    exit 1
fi
# Once the stubs are ready, collect failures across all cases.
set +e

run_spawn() {
    local bin_dir="$1"
    shift
    env -u CLAUDE_CODE_PROMPT_CACHE_TTL \
        -u CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL \
        -u LOOM_CLAUDE_EXCLUDE_DYNAMIC_SYSTEM_PROMPT \
        -u LOOM_MODEL -u LOOM_EFFORT -u LOOM_SERVICE_TIER \
        -u LOOM_SWEEP_CPU_QUOTA \
        LOOM_WORKSPACE="$WS" \
        LOOM_CONFIG_DEFAULTS_FILE="" \
        LOOM_CLAUDE_SEAT_ROOT="" \
        LOOM_DAEMON_BIN=/bin/false \
        LOOM_SPAWN_NO_EXPORT=1 \
        LOOM_SWEEP_INFLIGHT_SWEEPS=1 \
        LOOM_SWEEP_NICE=0 \
        CLAUDE_CODE_OAUTH_TOKEN=fake-caller-token \
        PATH="$bin_dir:$PATH" \
        "$@" 2>&1
}

echo "spawn-claude + claude-wrapper headless 5m prompt-cache TTL & static system prompt (#17085)"

# 1. Headless -p on new CLI: sets 5m TTLs and appends --exclude-dynamic-system-prompt-sections
OUT="$(run_spawn "$T/bin-new" "$SCRIPTS_DIR/spawn-claude.sh" -p "ping")"
if [[ "$OUT" == *"TTL=5m"* && "$OUT" == *"SUB_TTL=5m"* ]]; then
    ok "headless -p defaults main and subagent prompt-cache TTL to 5m"
else
    bad "headless -p defaults main and subagent prompt-cache TTL to 5m (got: $OUT)"
fi
if [[ "$OUT" == *"ARGS=-p ping --exclude-dynamic-system-prompt-sections"* ]]; then
    ok "headless -p appends --exclude-dynamic-system-prompt-sections when CLI supports it"
else
    bad "headless -p appends --exclude-dynamic-system-prompt-sections when CLI supports it (got: $OUT)"
fi

# 2. Interactive (no -p/--print): leaves TTLs unset and does not inject flag
OUT="$(run_spawn "$T/bin-new" "$SCRIPTS_DIR/spawn-claude.sh" "hello")"
if [[ "$OUT" == *"TTL=<unset>"* && "$OUT" == *"SUB_TTL=<unset>"* ]]; then
    ok "interactive launch leaves prompt-cache TTL env vars unset"
else
    bad "interactive launch leaves prompt-cache TTL env vars unset (got: $OUT)"
fi
if [[ "$OUT" != *"--exclude-dynamic-system-prompt-sections"* ]]; then
    ok "interactive launch does not append --exclude-dynamic-system-prompt-sections"
else
    bad "interactive launch does not append --exclude-dynamic-system-prompt-sections (got: $OUT)"
fi

# 3. Explicit caller override (1h) is preserved
OUT="$(run_spawn "$T/bin-new" env CLAUDE_CODE_PROMPT_CACHE_TTL=1h CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL=1h "$SCRIPTS_DIR/spawn-claude.sh" -p "ping")"
if [[ "$OUT" == *"TTL=1h"* && "$OUT" == *"SUB_TTL=1h"* ]]; then
    ok "explicit caller CLAUDE_CODE_*_PROMPT_CACHE_TTL=1h override is preserved"
else
    bad "explicit caller CLAUDE_CODE_*_PROMPT_CACHE_TTL=1h override is preserved (got: $OUT)"
fi

# 4. Older CLI without --exclude-dynamic-system-prompt-sections: still sets 5m TTL, omits flag
OUT="$(run_spawn "$T/bin-old" "$SCRIPTS_DIR/spawn-claude.sh" -p "ping")"
if [[ "$OUT" == *"TTL=5m"* && "$OUT" == *"SUB_TTL=5m"* && "$OUT" == *"ARGS=-p ping"* && "$OUT" != *"--exclude-dynamic-system-prompt-sections"* ]]; then
    ok "older CLI without flag keeps 5m TTL and omits --exclude-dynamic-system-prompt-sections"
else
    bad "older CLI without flag keeps 5m TTL and omits --exclude-dynamic-system-prompt-sections (got: $OUT)"
fi

# 5. Opt-out via LOOM_CLAUDE_EXCLUDE_DYNAMIC_SYSTEM_PROMPT=0 suppresses the flag
OUT="$(run_spawn "$T/bin-new" env LOOM_CLAUDE_EXCLUDE_DYNAMIC_SYSTEM_PROMPT=0 "$SCRIPTS_DIR/spawn-claude.sh" -p "ping")"
if [[ "$OUT" == *"TTL=5m"* && "$OUT" != *"--exclude-dynamic-system-prompt-sections"* ]]; then
    ok "LOOM_CLAUDE_EXCLUDE_DYNAMIC_SYSTEM_PROMPT=0 suppresses the flag"
else
    bad "LOOM_CLAUDE_EXCLUDE_DYNAMIC_SYSTEM_PROMPT=0 suppresses the flag (got: $OUT)"
fi

# 6. Explicit --system-prompt skips --exclude-dynamic-system-prompt-sections
OUT="$(run_spawn "$T/bin-new" "$SCRIPTS_DIR/spawn-claude.sh" -p "ping" --system-prompt "custom")"
if [[ "$OUT" != *"--exclude-dynamic-system-prompt-sections"* ]]; then
    ok "explicit --system-prompt suppresses --exclude-dynamic-system-prompt-sections"
else
    bad "explicit --system-prompt suppresses --exclude-dynamic-system-prompt-sections (got: $OUT)"
fi

# 7. Already-present --exclude-dynamic-system-prompt-sections is not duplicated
OUT="$(run_spawn "$T/bin-new" "$SCRIPTS_DIR/spawn-claude.sh" -p "ping" --exclude-dynamic-system-prompt-sections)"
COUNT="$(printf '%s\n' "$OUT" | grep '^ARGS=' | grep -o -- '--exclude-dynamic-system-prompt-sections' | wc -l | tr -d ' ')"
if [[ "$COUNT" == "1" ]]; then
    ok "existing --exclude-dynamic-system-prompt-sections is not duplicated"
else
    bad "existing --exclude-dynamic-system-prompt-sections is not duplicated (count=$COUNT, out=$OUT)"
fi

# 8. claude-wrapper.sh export_headless_session_marker sets 5m on -p, preserves 1h, leaves interactive unset
WRAP_OUT="$(env -u CLAUDE_CODE_PROMPT_CACHE_TTL -u CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL bash -c '
    CLAUDE_WRAPPER_SOURCE_ONLY=1 source "$1/claude-wrapper.sh"
    export_headless_session_marker -p "ping" >/dev/null 2>&1
    echo "HEADLESS=${CLAUDE_CODE_PROMPT_CACHE_TTL:-<unset>}:${CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL:-<unset>}"
' _ "$SCRIPTS_DIR")"
if [[ "$WRAP_OUT" == *"HEADLESS=5m:5m"* ]]; then
    ok "claude-wrapper.sh export_headless_session_marker defaults to 5m on -p"
else
    bad "claude-wrapper.sh export_headless_session_marker defaults to 5m on -p (got: $WRAP_OUT)"
fi

WRAP_OVR="$(env CLAUDE_CODE_PROMPT_CACHE_TTL=1h CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL=1h bash -c '
    CLAUDE_WRAPPER_SOURCE_ONLY=1 source "$1/claude-wrapper.sh"
    export_headless_session_marker --print "ping" >/dev/null 2>&1
    echo "OVR=${CLAUDE_CODE_PROMPT_CACHE_TTL:-<unset>}:${CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL:-<unset>}"
' _ "$SCRIPTS_DIR")"
if [[ "$WRAP_OVR" == *"OVR=1h:1h"* ]]; then
    ok "claude-wrapper.sh export_headless_session_marker preserves explicit 1h override"
else
    bad "claude-wrapper.sh export_headless_session_marker preserves explicit 1h override (got: $WRAP_OVR)"
fi

WRAP_INT="$(env -u CLAUDE_CODE_PROMPT_CACHE_TTL -u CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL bash -c '
    CLAUDE_WRAPPER_SOURCE_ONLY=1 source "$1/claude-wrapper.sh"
    export_headless_session_marker "interactive" >/dev/null 2>&1
    echo "INT=${CLAUDE_CODE_PROMPT_CACHE_TTL:-<unset>}:${CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL:-<unset>}"
' _ "$SCRIPTS_DIR")"
if [[ "$WRAP_INT" == *"INT=<unset>:<unset>"* ]]; then
    ok "claude-wrapper.sh export_headless_session_marker leaves interactive launches unset"
else
    bad "claude-wrapper.sh export_headless_session_marker leaves interactive launches unset (got: $WRAP_INT)"
fi

echo "passed=$PASS failed=$FAIL"
[[ $FAIL -eq 0 ]]
