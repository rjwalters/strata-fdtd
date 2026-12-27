#!/usr/bin/env bash
# test-guard-agy-bridge.sh — Hermetic test suite for defaults/hooks/guard-agy-bridge.sh
# (issue #17277).
#
# Covers:
#   1. Syntax and executable bit.
#   2. PreToolUse camelCase normalization:
#      - run_command -> Bash -> guard-loom-workflow.sh + guard-destructive.sh
#      - ask -> deny in headless/role/sweep sessions; ask passthrough interactively
#      - workdir (args.Cwd) validation against acting repo
#      - edit_file / write_file -> Edit/Write -> guard-worktree-paths.sh confinement
#      - manage_task(send_input) shell checks
#      - call_mcp_tool (ServerName=="loom"), mcp_loom_*, mcp__loom__*, and
#        native-mcp tools (loom_read / loom_write / loom_bash)
#      - roll-pause.sh interception when LOOM_DAEMON_ITEM_ID is set
#   3. Fail-closed PreToolUse contract: empty stdin, malformed JSON, missing
#      hookEventName/toolCall.name/CommandLine/Path, crashed/missing sub-guard
#      all emit {"decision":"deny",...} and exit 0.
#   4. Stop event: continuationActive=true skips; block translates to continue.
#   5. PreInvocation event: translates additionalContext to injectSteps; empty -> {}.
#
# Usage: ./defaults/hooks/tests/test-guard-agy-bridge.sh

set -uo pipefail
# These cases test the bash guards; the Rust guard (#17242) would answer first.
export LOOM_GUARD_ENGINE=bash
unset REPO_GUARD_ENGINE

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [[ -r "$REPO_ROOT/defaults/hooks/guard-agy-bridge.sh" ]]; then
    SRC_HOOKS="$REPO_ROOT/defaults/hooks"
else
    SRC_HOOKS="$REPO_ROOT/.loom/hooks"
fi
if [[ -d "$REPO_ROOT/defaults/scripts/lib" ]]; then
    SRC_LIB="$REPO_ROOT/defaults/scripts/lib"
else
    SRC_LIB="$REPO_ROOT/.loom/scripts/lib"
fi

PASS=0
FAIL=0
pass() { PASS=$((PASS + 1)); printf '  PASS: %s\n' "$1"; }
fail() { FAIL=$((FAIL + 1)); printf '  FAIL: %s (%s)\n' "$1" "${2:-}"; }

assert_eq() {
    local label="$1" expected="$2" actual="$3"
    if [[ "$expected" == "$actual" ]]; then pass "$label"; else fail "$label" "expected [$expected], got [$actual]"; fi
}

assert_contains() {
    local label="$1" needle="$2" haystack="$3"
    if [[ "$haystack" == *"$needle"* ]]; then pass "$label"; else fail "$label" "expected to contain [$needle], got [$haystack]"; fi
}

command -v jq >/dev/null 2>&1 || { echo "FATAL: jq is required"; exit 1; }

TMPROOT="$(mktemp -d)"
trap 'rm -rf "$TMPROOT"' EXIT

# Syntax & permissions checks on tracked source when present.
if bash -n "$SRC_HOOKS/guard-agy-bridge.sh" 2>/dev/null; then
    pass "guard-agy-bridge.sh passes bash -n"
else
    fail "guard-agy-bridge.sh fails bash -n"
fi
if [[ -x "$SRC_HOOKS/guard-agy-bridge.sh" ]]; then
    pass "guard-agy-bridge.sh is executable"
else
    fail "guard-agy-bridge.sh is executable"
fi

# Build an isolated git repo with .loom/hooks/ and one managed worktree.
WS="$TMPROOT/repo"
git init -q "$WS"
mkdir -p "$WS/.loom/hooks" "$WS/.loom/scripts/lib" "$WS/.loom/logs"
cp "$SRC_HOOKS"/guard-agy-bridge.sh \
   "$SRC_HOOKS"/guard-destructive.sh \
   "$SRC_HOOKS"/guard-destructive-generic.sh \
   "$SRC_HOOKS"/guard-worktree-paths.sh \
   "$SRC_HOOKS"/guard-loom-workflow.sh \
   "$WS/.loom/hooks/"
chmod +x "$WS/.loom/hooks/"*.sh
cp "$SRC_LIB/config-resolver.sh" "$SRC_LIB/canonical-path.sh" "$WS/.loom/scripts/lib/"

# Hermetic stub guards for MCP tools, roll-pause, uncommitted-work, and PreInvocation.
cat > "$WS/.loom/hooks/guard-mcp-tools.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
payload="$(cat)"
tool="$(printf '%s' "$payload" | jq -r '.tool_name // empty')"
printf '%s\n' "$payload" >> "${AGY_TEST_MCP_LOG:-/dev/null}"
if printf '%s' "$payload" | grep -qE 'bad_arg|;'; then
    jq -nc --arg t "$tool" '{hookSpecificOutput:{hookEventName:"PreToolUse",permissionDecision:"deny",permissionDecisionReason:("stub-mcp-deny:" + $t)}}'
fi
EOF
cat > "$WS/.loom/hooks/roll-pause.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${AGY_TEST_ROLL_PAUSE_DENY:-0}" == "1" ]]; then
    echo '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":"roll-pause parked"}}'
fi
EOF
cat > "$WS/.loom/hooks/guard-uncommitted-work.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cat >/dev/null
if [[ "${AGY_TEST_STOP_BLOCK:-0}" == "1" ]]; then
    echo '{"decision":"block","reason":"uncommitted work in worktree"}'
fi
EOF
cat > "$WS/.loom/hooks/methodology-inject.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
payload="$(cat)"
if printf '%s' "$payload" | jq -e '.prompt | contains("needle")' >/dev/null 2>&1; then
    echo '{"hookSpecificOutput":{"additionalContext":"Methodology reminder"}}'
fi
EOF
cat > "$WS/.loom/hooks/skill-router.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cat >/dev/null
EOF
chmod +x "$WS/.loom/hooks/"*.sh

BRIDGE="$WS/.loom/hooks/guard-agy-bridge.sh"
WT="$WS/.loom/worktrees/issue-42"
SIBLING="$WS/.loom/worktrees/issue-99"
mkdir -p "$WT/src" "$SIBLING/src"
printf '# managed\n' > "$WT/.loom-managed"
printf '# managed\n' > "$SIBLING/.loom-managed"
# Register WT in git worktree layout enough for rev-parse inside WT? git init inside
# worktrees/.git would confuse common-dir; add real linked worktree so git rev-parse works cleanly.
rm -rf "$WT" "$SIBLING"
git -C "$WS" config user.email "test@example.com"
git -C "$WS" config user.name "Test User"
printf 'init\n' > "$WS/README.md"
git -C "$WS" add README.md
git -C "$WS" commit -qm "init"
git -C "$WS" worktree add -q -b feature/issue-42 "$WT"
git -C "$WS" worktree add -q -b feature/issue-99 "$SIBLING"
mkdir -p "$WT/src" "$SIBLING/src"
printf '# managed\n' > "$WT/.loom-managed"
printf '# managed\n' > "$SIBLING/.loom-managed"

run_bridge() {
    local json="$1"
    shift
    OUT="$(cd "$WS" && env -u LOOM_HEADLESS_SESSION -u LOOM_ROLE -u LOOM_SWEEP_ID -u LOOM_DAEMON_ITEM_ID \
        "$@" bash "$BRIDGE" --project-root "$WS" <<<"$json" 2>/dev/null)"
    RC=$?
}

agy_tool_call() {
    local tool="$1" args_json="$2" cwd="${3:-$WT}"
    jq -nc --arg tool "$tool" --argjson args "$args_json" --arg cwd "$cwd" \
        '{cwd: $cwd, conversationId: "conv-1", hookEventName: "PreToolUse", toolCall: {id: "tc-1", name: $tool, args: $args}, continuationActive: false}'
}

echo "1. PreToolUse: run_command"
run_bridge "$(agy_tool_call run_command '{"CommandLine":"git status"}' "$WT")"
assert_eq "safe run_command exits 0" "0" "$RC"
assert_eq "safe run_command allows" "allow" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call run_command '{"CommandLine":"git push --force origin main"}' "$WT")"
assert_eq "destructive git push exits 0" "0" "$RC"
assert_eq "destructive git push denied" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call run_command '{"CommandLine":"gh pr merge 12"}' "$WT")"
assert_eq "workflow gh pr merge exits 0" "0" "$RC"
assert_eq "workflow gh pr merge denied" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

# Worktree bash write containment: writing in main checkout denied, writing in worktree allowed.
run_bridge "$(agy_tool_call run_command "{\"CommandLine\":\"echo hi > '$WS/main-escape.txt'\"}" "$WT")"
assert_eq "bash write to main checkout denied" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call run_command "{\"CommandLine\":\"echo hi > '$WT/src/ok.txt'\"}" "$WT")"
assert_eq "bash write inside worktree allowed" "allow" "$(printf '%s' "$OUT" | jq -r '.decision')"

# ask translation: interactive vs headless
STUB_GUARD_DIR="$TMPROOT/ask-guards"
mkdir -p "$STUB_GUARD_DIR"
cp "$WS/.loom/hooks/"*.sh "$STUB_GUARD_DIR/"
cat > "$STUB_GUARD_DIR/guard-destructive.sh" <<'EOF'
#!/usr/bin/env bash
cat >/dev/null
echo '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"ask","permissionDecisionReason":"Confirm risky git op"}}'
EOF
chmod +x "$STUB_GUARD_DIR/guard-destructive.sh"

run_bridge "$(agy_tool_call run_command '{"CommandLine":"git checkout -- foo"}' "$WT")" LOOM_AGY_BRIDGE_GUARD_DIR="$STUB_GUARD_DIR"
assert_eq "interactive session passes ask through" "ask" "$(printf '%s' "$OUT" | jq -r '.decision')"
assert_contains "interactive ask keeps reason" "Confirm risky git op" "$(printf '%s' "$OUT" | jq -r '.reason')"

for env_var in LOOM_HEADLESS_SESSION=1 LOOM_ROLE=builder LOOM_SWEEP_ID=sweep-1; do
    run_bridge "$(agy_tool_call run_command '{"CommandLine":"git checkout -- foo"}' "$WT")" LOOM_AGY_BRIDGE_GUARD_DIR="$STUB_GUARD_DIR" "$env_var"
    assert_eq "headless ($env_var) turns ask into deny" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"
    assert_contains "headless deny preserves original reason" "Confirm risky git op" "$(printf '%s' "$OUT" | jq -r '.reason')"
done

# Bad args.Cwd outside repo must fail closed.
OUTSIDE_DIR="$TMPROOT/outside-repo"
mkdir -p "$OUTSIDE_DIR"
run_bridge "$(agy_tool_call run_command "{\"CommandLine\":\"git status\",\"Cwd\":\"$OUTSIDE_DIR\"}" "$WT")"
assert_eq "args.Cwd outside repo denied" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

echo "2. PreToolUse: edit_file / write_file worktree confinement"
run_bridge "$(agy_tool_call edit_file "{\"Path\":\"$WT/src/lib.rs\"}" "$WT")"
assert_eq "edit_file inside worktree allowed" "allow" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call write_file "{\"Path\":\"$SIBLING/src/lib.rs\"}" "$WT")" LOOM_WORKTREE_PATH="$WT"
assert_eq "write_file in sibling worktree denied when LOOM_WORKTREE_PATH pins acting worktree" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call write_file "{\"Path\":\"$WS/README.md\"}" "$WT")"
assert_eq "write_file in main checkout denied" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call write_file '{}' "$WT")"
assert_eq "write_file missing Path fails closed" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

echo "3. PreToolUse: manage_task and MCP tools"
run_bridge "$(agy_tool_call manage_task '{"Action":"list"}' "$WT")"
assert_eq "manage_task list allowed" "allow" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call manage_task '{"Action":"send_input","Input":"gh pr merge 1"}' "$WT")"
assert_eq "manage_task send_input destructive/workflow denied" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

MCP_LOG="$TMPROOT/mcp-calls.log"
: > "$MCP_LOG"
run_bridge "$(agy_tool_call call_mcp_tool '{"ServerName":"loom","Name":"create_issue","Arguments":{"title":"ok"}}' "$WT")" AGY_TEST_MCP_LOG="$MCP_LOG"
assert_eq "call_mcp_tool ServerName=loom ok allowed" "allow" "$(printf '%s' "$OUT" | jq -r '.decision')"
assert_contains "call_mcp_tool normalized to mcp__loom__create_issue" '"tool_name":"mcp__loom__create_issue"' "$(cat "$MCP_LOG")"

run_bridge "$(agy_tool_call call_mcp_tool '{"ServerName":"loom","Name":"get_metrics","Arguments":{"arg":"bad_arg"}}' "$WT")" AGY_TEST_MCP_LOG="$MCP_LOG"
assert_eq "call_mcp_tool ServerName=loom rejected by guard-mcp-tools" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call call_mcp_tool '{"ServerName":"unrelated","Name":"foo","Arguments":{"arg":";bad"}}' "$WT")"
assert_eq "call_mcp_tool non-loom ServerName allowed" "allow" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call mcp_loom_get_status '{"item":"bad_arg"}' "$WT")" AGY_TEST_MCP_LOG="$MCP_LOG"
assert_eq "mcp_loom_* routed through guard-mcp-tools and denied" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

# native-mcp loom_bash / loom_write / loom_read checks: semicolon in loom_bash is valid shell,
# NOT rejected by guard-mcp-tools.sh metacharacter scan.
run_bridge "$(agy_tool_call loom_bash '{"command":"echo one; echo two"}' "$WT")"
assert_eq "loom_bash with semicolon allowed via shell guards" "allow" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call loom_bash '{"command":"gh pr merge 5"}' "$WT")"
assert_eq "loom_bash workflow violation denied" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call loom_write "{\"path\":\"$WS/escape.txt\",\"content\":\"x\"}" "$WT")"
assert_eq "loom_write main checkout denied" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

run_bridge "$(agy_tool_call loom_read "{\"path\":\"$WS/README.md\"}" "$WT")"
assert_eq "loom_read allowed" "allow" "$(printf '%s' "$OUT" | jq -r '.decision')"

# roll-pause integration
run_bridge "$(agy_tool_call read_file '{"Path":"README.md"}' "$WT")" LOOM_DAEMON_ITEM_ID="issue-42" AGY_TEST_ROLL_PAUSE_DENY=1
assert_eq "roll-pause deny intercepts even read tools" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

echo "4. PreToolUse: fail-closed error and EXIT trap paths"
for bad_case in \
    "empty|" \
    "malformed|{not json" \
    "missing-event|{\"toolCall\":{\"name\":\"run_command\"}}" \
    "missing-tool|{\"hookEventName\":\"PreToolUse\",\"toolCall\":{}}" \
    "missing-cmd|{\"hookEventName\":\"PreToolUse\",\"toolCall\":{\"name\":\"run_command\",\"args\":{}}}" \
    "unknown-event|{\"hookEventName\":\"WeirdEvent\"}"; do
    label="${bad_case%%|*}"
    payload="${bad_case#*|}"
    run_bridge "$payload"
    assert_eq "fail-closed ($label) exits 0" "0" "$RC"
    assert_eq "fail-closed ($label) denies" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"
done

BROKEN_DIR="$TMPROOT/broken-guards"
mkdir -p "$BROKEN_DIR"
cp "$WS/.loom/hooks/"*.sh "$BROKEN_DIR/"
printf '#!/usr/bin/env bash\nexit 2\n' > "$BROKEN_DIR/guard-destructive.sh"
chmod +x "$BROKEN_DIR/guard-destructive.sh"
run_bridge "$(agy_tool_call run_command '{"CommandLine":"git status"}' "$WT")" LOOM_AGY_BRIDGE_GUARD_DIR="$BROKEN_DIR"
assert_eq "crashed sub-guard exits 0" "0" "$RC"
assert_eq "crashed sub-guard fails closed" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"
assert_contains "crashed sub-guard cites internal error" "fail-closed" "$(printf '%s' "$OUT" | jq -r '.reason')"

rm -f "$BROKEN_DIR/guard-worktree-paths.sh"
run_bridge "$(agy_tool_call edit_file "{\"Path\":\"$WT/src/lib.rs\"}" "$WT")" LOOM_AGY_BRIDGE_GUARD_DIR="$BROKEN_DIR"
assert_eq "missing sub-guard fails closed" "deny" "$(printf '%s' "$OUT" | jq -r '.decision')"

echo "5. Stop and PreInvocation events"
STOP_OFF="$(jq -nc --arg cwd "$WT" '{cwd:$cwd, conversationId:"c-1", hookEventName:"Stop", continuationActive:false}')"
STOP_ON="$(jq -nc --arg cwd "$WT" '{cwd:$cwd, conversationId:"c-1", hookEventName:"Stop", continuationActive:true}')"
# The CLI emits snake_case on the wire (continuation_active); the camelCase
# fixtures above cannot fail on a bridge that reads only one spelling.
STOP_ON_SNAKE="$(jq -nc --arg cwd "$WT" '{cwd:$cwd, conversation_id:"c-1", hook_event_name:"Stop", continuation_active:true}')"

run_bridge "$STOP_OFF" AGY_TEST_STOP_BLOCK=1
assert_eq "Stop blocked exits 0" "0" "$RC"
assert_eq "Stop translates block -> continue" "continue" "$(printf '%s' "$OUT" | jq -r '.decision')"
assert_contains "Stop preserves reason" "uncommitted work" "$(printf '%s' "$OUT" | jq -r '.reason')"

run_bridge "$STOP_ON" AGY_TEST_STOP_BLOCK=1
assert_eq "Stop with continuationActive=true emits {}" "{}" "$(printf '%s' "$OUT" | jq -Sc '.')"

run_bridge "$STOP_ON_SNAKE" AGY_TEST_STOP_BLOCK=1
assert_eq "Stop with continuation_active=true (snake_case) emits {}" "{}" "$(printf '%s' "$OUT" | jq -Sc '.')"

run_bridge "$STOP_OFF" AGY_TEST_STOP_BLOCK=0
assert_eq "Stop clean emits {}" "{}" "$(printf '%s' "$OUT" | jq -Sc '.')"

PRE_MATCH="$(jq -nc --arg cwd "$WT" '{cwd:$cwd, conversationId:"c-1", hookEventName:"PreInvocation", lastUserInput:"find needle please"}')"
PRE_EMPTY="$(jq -nc --arg cwd "$WT" '{cwd:$cwd, conversationId:"c-1", hookEventName:"PreInvocation", lastUserInput:""}')"
run_bridge "$PRE_MATCH"
assert_eq "PreInvocation exits 0" "0" "$RC"
assert_eq "PreInvocation injects systemMessage" "Methodology reminder" "$(printf '%s' "$OUT" | jq -r '.injectSteps[0].systemMessage.systemMessage')"

run_bridge "$PRE_EMPTY"
assert_eq "PreInvocation empty prompt emits {}" "{}" "$(printf '%s' "$OUT" | jq -Sc '.')"

echo ""
echo "Ran $((PASS + FAIL)) checks: $PASS passed, $FAIL failed"
[[ "$FAIL" -eq 0 ]]
