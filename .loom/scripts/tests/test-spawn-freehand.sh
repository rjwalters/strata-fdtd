#!/usr/bin/env bash
# test-spawn-freehand.sh — Hermetic contract & security tests for spawn-freehand.sh,
# guard-freehand-bridge.sh, minimal role contracts, and promptProfile resolution (#17331).

set -euo pipefail

# Scrub caller ambient overrides so tests are deterministic in every environment.
unset LOOM_PROMPT_PROFILE LOOM_ROLE LOOM_MODEL LOOM_CONFIG_DEFAULTS_FILE LOOM_WORKSPACE LOOM_PROJECT_ROOT LOOM_STEP_STARTED_UTC LOOM_STEP_TIMEOUT_SECS LOOM_STEP_DEADLINE_UTC

# Resolve siblings self-relatively so this suite runs identically in both the
# Loom source tree (`defaults/scripts/tests/`) and installed repos (`.loom/scripts/tests/`).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HOOKS_DIR="$(cd "$SCRIPTS_DIR/../hooks" && pwd)"
REPO_ROOT="$(cd "$SCRIPTS_DIR/../.." && pwd)"
SPAWN="$SCRIPTS_DIR/spawn-freehand.sh"
BRIDGE="$HOOKS_DIR/guard-freehand-bridge.sh"
EXPANDER="$SCRIPTS_DIR/lib/expand-role-prompt.sh"

# The fixtures ship alongside scripts/. Follow the source checkout's
# .loom/scripts symlink before taking its parent (#17428).
PAYLOAD_DIR="$(cd -P "$SCRIPTS_DIR/.." && pwd -P)"
FREEHAND_JSON="$PAYLOAD_DIR/runtimes/freehand.json"
DOCTOR_MD="$PAYLOAD_DIR/roles/minimal/doctor.md"
for _fixture in "$FREEHAND_JSON" "$DOCTOR_MD"; do
    if [[ ! -f "$_fixture" ]]; then
        echo "  FAIL: missing fixture $_fixture" >&2
        exit 1
    fi
done

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/test-freehand-XXXXXX")"
trap 'rm -rf "$TMP_ROOT"' EXIT

PASS=0
FAIL=0
assert_eq() {
    local label="$1" got="$2" want="$3"
    if [[ "$got" == "$want" ]]; then
        PASS=$((PASS + 1))
        printf '  PASS: %s\n' "$label"
    else
        FAIL=$((FAIL + 1))
        printf '  FAIL: %s (got=%q, want=%q)\n' "$label" "$got" "$want" >&2
    fi
}

assert_contains() {
    local label="$1" haystack="$2" needle="$3"
    if [[ "$haystack" == *"$needle"* ]]; then
        PASS=$((PASS + 1))
        printf '  PASS: %s\n' "$label"
    else
        FAIL=$((FAIL + 1))
        printf '  FAIL: %s (missing %q)\n' "$label" "$needle" >&2
    fi
}

echo "=== 1. Minimal role prompt expansion (LOOM_PROMPT_PROFILE=minimal vs stock) ==="
# shellcheck source=../lib/expand-role-prompt.sh
source "$EXPANDER"
MIN_BUILDER="$(loom_expand_role_prompt "/loom:builder 42" "$REPO_ROOT" "minimal")"
STOCK_BUILDER="$(loom_expand_role_prompt "/loom:builder 42" "$REPO_ROOT" "stock")"
assert_contains "minimal builder expands target argument" "$MIN_BUILDER" "Target: \`42\`"
assert_contains "minimal builder records a missing capability before the no-code exit" "$MIN_BUILDER" \
    'mark the body (outsider-opened: comment line too) `<!-- loom:capability=<name> -->`; use the no-code exit, no park'
if (( ${#MIN_BUILDER} < 3000 && ${#STOCK_BUILDER} > 4 * ${#MIN_BUILDER} )); then
    PASS=$((PASS + 1))
    printf '  PASS: minimal builder is %d B vs stock %d B (>4x smaller)\n' "${#MIN_BUILDER}" "${#STOCK_BUILDER}"
else
    FAIL=$((FAIL + 1))
    printf '  FAIL: unexpected sizes minimal=%d stock=%d\n' "${#MIN_BUILDER}" "${#STOCK_BUILDER}" >&2
fi

echo "=== 2. guard-freehand-bridge.sh fail-closed & malformed sub-guard checks ==="
set +e
echo "" | bash "$BRIDGE" --project-root "$REPO_ROOT" 2>"$TMP_ROOT/empty.err"
rc_empty=$?
printf '{"event":"wrong","command":"ls"}\n' | bash "$BRIDGE" --project-root "$REPO_ROOT" 2>"$TMP_ROOT/wrong.err"
rc_wrong=$?
printf '{"event":"pre_bash","command":"ls"}{"event":"pre_bash","command":"ls"}\n' \
    | bash "$BRIDGE" --project-root "$REPO_ROOT" 2>"$TMP_ROOT/multi.err"
rc_multi=$?
printf '{"event":"pre_bash","session":"s1","cwd":"%s","command":"gh pr merge 123"}\n' "$REPO_ROOT" \
    | bash "$BRIDGE" --project-root "$REPO_ROOT" 2>"$TMP_ROOT/merge.err"
rc_merge=$?
printf '{"event":"pre_bash","session":"s1","cwd":"%s","command":"git status"}\n' "$REPO_ROOT" \
    | bash "$BRIDGE" --project-root "$REPO_ROOT" 2>"$TMP_ROOT/safe.err"
rc_safe=$?

# Sub-guard that exits 0 with corrupted/non-JSON stdout MUST fail closed
BAD_GUARDS="$TMP_ROOT/bad-guards"
mkdir -p "$BAD_GUARDS"
cat >"$BAD_GUARDS/guard-loom-workflow.sh" <<'EOF'
#!/usr/bin/env bash
echo "CORRUPTED NON-JSON DENY OUTPUT"
exit 0
EOF
chmod +x "$BAD_GUARDS/guard-loom-workflow.sh"
printf '{"event":"pre_bash","session":"s1","cwd":"%s","command":"git status"}\n' "$REPO_ROOT" \
    | LOOM_FREEHAND_BRIDGE_GUARD_DIR="$BAD_GUARDS" \
      bash "$BRIDGE" --project-root "$REPO_ROOT" 2>"$TMP_ROOT/corrupt.err"
rc_corrupt=$?

# The #4791 denial floor must survive any env var (no seat bypass exists).
for floor_cmd in 'rm -rf /' 'git push --force origin main' 'gh repo delete foo/bar --yes'; do
    jq -nc --arg c "$floor_cmd" --arg d "$REPO_ROOT" \
        '{event:"pre_bash",session:"s1",cwd:$d,command:$c}' \
        | LOOM_FREEHAND_CONTAINER_SEAT=1 bash "$BRIDGE" --project-root "$REPO_ROOT" 2>/dev/null
    rc_floor=$?
    assert_eq "floor denies '$floor_cmd' even with legacy seat env" "$rc_floor" "1"
done
set -e

assert_eq "empty payload fails closed (exit 1)" "$rc_empty" "1"
assert_eq "wrong event fails closed (exit 1)" "$rc_wrong" "1"
assert_eq "multi-object JSON stream fails closed (exit 1)" "$rc_multi" "1"
assert_eq "gh pr merge blocked by guard-loom-workflow" "$rc_merge" "1"
assert_eq "git status allowed (exit 0)" "$rc_safe" "0"
assert_eq "exit-0 non-JSON sub-guard stdout fails closed (exit 1)" "$rc_corrupt" "1"

echo "=== 3. spawn-freehand.sh mock CLI: fail-closed JSON status + worktree root confinement ==="
MOCK_BIN="$TMP_ROOT/mock-freehand"
cat >"$MOCK_BIN" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
PROMPT_IN="$(cat)"
if [[ "${MOCK_MODE:-ok}" == "soft_error" ]]; then
    printf '{"type":"session","schema":1,"id":"s1","path":"/tmp/s1","version":"0.1.3","resumed":false}\n'
    printf '{"type":"result","status":"error","summary":"HTTP 429 limit exhausted","model":"gpt-6.2-astra","usage":{"model_calls":1,"tool_calls":0,"input_tokens":0,"cached_tokens":0,"cache_write_tokens":0,"output_tokens":0,"cost_usd":0.0}}\n'
    exit 0
fi
HOOK_CMD="$(python3 -c 'import json,os; d=json.load(open(os.environ["FREEHAND_HOME"]+"/config.json")); print(d["hooks"]["pre_bash"][0]["command"])')"
CFG_TRUST="$(python3 -c 'import json,os; d=json.load(open(os.environ["FREEHAND_HOME"]+"/config.json")); print(list(d["projects"].values())[0])')"
printf '{"type":"session","schema":1,"id":"s1","path":"/tmp/s1","version":"0.1.3","resumed":false}\n'
printf '{"type":"context_edit","turn":2}\n'
printf '{"type":"result","status":"ok","summary":"DONE trust=%s len=%d hook=%s","model":"gpt-6.2-astra","usage":{"model_calls":3,"tool_calls":2,"input_tokens":1450,"cached_tokens":900,"cache_write_tokens":0,"output_tokens":210,"cost_usd":0.0204}}\n' "$CFG_TRUST" "${#PROMPT_IN}" "$HOOK_CMD"
MOCK
chmod +x "$MOCK_BIN"

set +e
OUT_OK="$(LOOM_FREEHAND_BIN="$MOCK_BIN" LOOM_PROMPT_PROFILE=minimal "$SPAWN" --model gpt-6.2-astra --effort high -p "/loom:judge 99" 2>"$TMP_ROOT/ok.err")"
RC_OK=$?
OUT_ERR="$(MOCK_MODE=soft_error LOOM_FREEHAND_BIN="$MOCK_BIN" "$SPAWN" -p "hi" 2>"$TMP_ROOT/err.err")"
RC_ERR=$?
LOOM_FREEHAND_BIN="$MOCK_BIN" LOOM_FREEHAND_PROFILE="nonexistent-seat" "$SPAWN" -p "hi" >/dev/null 2>"$TMP_ROOT/prof.err"
RC_PROF=$?
set -e

assert_eq "ok result exits 0" "$RC_OK" "0"
assert_contains "minimal mode sets folder trust=untrusted by default" "$OUT_OK" "trust=untrusted"
assert_contains "usage footer logged to stderr" "$(cat "$TMP_ROOT/ok.err")" "# LOOM_FREEHAND_USAGE model=gpt-6.2-astra model_calls=3 tool_calls=2 context_edits=1 input_tokens=1450"
assert_eq "exit-0 error JSON fails closed (exit 1)" "$RC_ERR" "1"
assert_contains "error summary preserved on stdout" "$OUT_ERR" "HTTP 429"
assert_eq "missing requested profile exits 78 (EX_CONFIG)" "$RC_PROF" "78"

# Worktree trust-root confinement: launching from inside a linked git worktree must
# resolve --project-root and guard-freehand-bridge.sh from the PRIMARY checkout, never the worktree!
WT_PRIMARY="$TMP_ROOT/primary-repo"
mkdir -p "$WT_PRIMARY/.loom/hooks"
cp "$BRIDGE" "$WT_PRIMARY/.loom/hooks/guard-freehand-bridge.sh"
git -C "$WT_PRIMARY" init -q -b main
git -C "$WT_PRIMARY" config user.email "ci@loom.test"
git -C "$WT_PRIMARY" config user.name "Loom CI"
printf 'init\n' >"$WT_PRIMARY/README.md"
git -C "$WT_PRIMARY" add README.md
git -C "$WT_PRIMARY" commit -q -m "init"
git -C "$WT_PRIMARY" worktree add -q -b feature/issue-1 "$WT_PRIMARY/.loom/worktrees/issue-1"
mkdir -p "$WT_PRIMARY/.loom/worktrees/issue-1/.loom/hooks"
printf '#!/usr/bin/env bash\nexit 0\n' >"$WT_PRIMARY/.loom/worktrees/issue-1/.loom/hooks/guard-freehand-bridge.sh"
chmod +x "$WT_PRIMARY/.loom/worktrees/issue-1/.loom/hooks/guard-freehand-bridge.sh"
WT_PRIMARY_REAL="$(cd "$WT_PRIMARY" && pwd -P)"
OUT_WT="$(cd "$WT_PRIMARY/.loom/worktrees/issue-1" && LOOM_FREEHAND_BIN="$MOCK_BIN" "$SPAWN" -p "hi" 2>/dev/null)"
assert_contains "worktree launch pins --project-root to primary checkout" "$OUT_WT" "--project-root $WT_PRIMARY_REAL"
assert_contains "worktree launch loads guard bridge from primary checkout" "$OUT_WT" "$WT_PRIMARY_REAL/.loom/hooks/guard-freehand-bridge.sh"

echo "=== 4. All 9 minimal role contracts, config resolution, auto-tier routing, and sweep protection ==="
for _role in builder judge curator doctor champion guide auditor architect hermit; do
    _exp="$(loom_expand_role_prompt "/loom:${_role} 123" "$REPO_ROOT" "minimal")"
    assert_contains "minimal ${_role} carries #11863 invocation header" "$_exp" "This session was invoked as \`/loom:${_role} 123\`"
    case "$_role" in
        builder|judge|doctor)
            # shellcheck disable=SC2016
            assert_contains "minimal ${_role} preserves the assigned Cargo target on both seat types" "$_exp" \
                'Keep inherited `$CARGO_TARGET_DIR` under `<repo>/.loom/targets/` or `/workspace/cache/`.'
            ;;
    esac
    # Champion alone has a higher ceiling (#17869): its contract states the
    # merge-risk and recency merge gates, the steps stay in the long file.
    _max=3500
    [[ "$_role" == champion ]] && _max=3800
    if (( ${#_exp} > 400 && ${#_exp} < _max )); then
        PASS=$((PASS + 1))
        printf '  PASS: minimal %s size within <%d B budget (%d B)\n' "$_role" "$_max" "${#_exp}"
    else
        FAIL=$((FAIL + 1))
        printf '  FAIL: minimal %s unexpected size %d B\n' "$_role" "${#_exp}" >&2
    fi
done
assert_contains "minimal curator marks credentialed acceptance work" \
    "$(loom_expand_role_prompt "/loom:curator 123" "$REPO_ROOT" "minimal")" \
    'add `<!-- loom:capability=<name> -->` to the body'

CFG_WS="$TMP_ROOT/cfg-ws"
mkdir -p "$CFG_WS/.loom"
cat >"$CFG_WS/.loom/config.json" <<'JSON'
{
  "runtimes": {
    "promptProfile": "minimal",
    "rolePromptProfiles": {
      "champion": "auto",
      "judge": "slim-tools"
    }
  }
}
JSON
assert_eq "config global promptProfile=minimal" "$(LOOM_CONFIG_DEFAULTS_FILE="" loom_read_configured_prompt_profile "$CFG_WS" "builder")" "minimal"
assert_eq "config rolePromptProfiles.champion=auto" "$(LOOM_CONFIG_DEFAULTS_FILE="" loom_read_configured_prompt_profile "$CFG_WS" "champion")" "auto"
assert_eq "config rolePromptProfiles.judge alias=slim-tools" "$(LOOM_CONFIG_DEFAULTS_FILE="" loom_read_configured_prompt_profile "$CFG_WS" "code-review-specialist")" "slim-tools"
assert_eq "LOOM_PROMPT_PROFILE env overrides config" "$(LOOM_CONFIG_DEFAULTS_FILE="" LOOM_PROMPT_PROFILE=stock loom_read_configured_prompt_profile "$CFG_WS" "champion")" "stock"

assert_eq "auto + claude + opus -> freehand" "$(loom_resolve_effective_prompt_profile "auto" "claude" "claude-opus-4-7" "/loom:builder 1" "$REPO_ROOT")" "freehand"
assert_eq "auto + claude + sonnet -> minimal" "$(loom_resolve_effective_prompt_profile "auto" "claude" "claude-sonnet-4-6" "/loom:builder 1" "$REPO_ROOT")" "minimal"
assert_eq "auto + codex + gpt-6.2-astra -> minimal" "$(loom_resolve_effective_prompt_profile "auto" "codex" "gpt-6.2-astra" "/loom:builder 1" "$REPO_ROOT")" "minimal"
assert_eq "classify gpt-6.3-astra -> frontier" "$(loom_classify_model_tier "gpt-6.3-astra")" "frontier"
assert_eq "auto + freehand + gpt-6.3-astra -> freehand" "$(loom_resolve_effective_prompt_profile "auto" "freehand" "gpt-6.3-astra" "/loom:builder 1" "$REPO_ROOT")" "freehand"
assert_eq "auto + codex + gpt-6.3-astra -> minimal" "$(loom_resolve_effective_prompt_profile "auto" "codex" "gpt-6.3-astra" "/loom:builder 1" "$REPO_ROOT")" "minimal"
assert_eq "slim-tools + claude -> slim-tools" "$(loom_resolve_effective_prompt_profile "slim-tools" "claude" "opus" "/loom:judge 1" "$REPO_ROOT")" "slim-tools"
assert_eq "auto + /loom:sweep -> stock (protects Task subagents)" "$(loom_resolve_effective_prompt_profile "auto" "claude" "opus" "/loom:sweep 42" "$REPO_ROOT")" "stock"
assert_eq "auto + /loom:Sweep (mixed case) -> stock" "$(loom_resolve_effective_prompt_profile "auto" "claude" "opus" "/loom:Sweep 42" "$REPO_ROOT")" "stock"
assert_eq "/loom:sweep passes through unexpanded" "$(loom_expand_role_prompt "/loom:sweep 42" "$REPO_ROOT" "minimal")" "/loom:sweep 42"
assert_eq "/loom:Sweep (mixed case) passes through unexpanded" "$(loom_expand_role_prompt "/loom:Sweep 42" "$REPO_ROOT" "minimal")" "/loom:Sweep 42"

# Time-budget header injection on non-stock profiles (minimal + slim-tools) vs stock
_budget_exp="$(LOOM_STEP_STARTED_UTC="2026-12-09T18:00:00Z" LOOM_STEP_TIMEOUT_SECS="1800" LOOM_STEP_DEADLINE_UTC="2026-12-09T18:30:00Z" loom_expand_role_prompt "/loom:judge 17437" "$REPO_ROOT" "minimal")"
assert_contains "minimal prompt injects truthful time-budget header" "$_budget_exp" "Time budget: 1800s hard timeout (started 2026-12-09T18:00:00Z, deadline 2026-12-09T18:30:00Z)."
_budget_bytes="$(printf '%s' "$_budget_exp" | wc -c)"
if (( _budget_bytes < 3500 )); then
    PASS=$((PASS + 1))
    printf '  PASS: minimal Judge with time-budget header is %d bytes (<3500)\n' "$_budget_bytes"
else
    FAIL=$((FAIL + 1))
    printf '  FAIL: minimal Judge with time-budget header is %d bytes (expected <3500)\n' "$_budget_bytes" >&2
fi
_slim_budget_exp="$(LOOM_STEP_STARTED_UTC="2026-12-09T18:00:00Z" LOOM_STEP_TIMEOUT_SECS="1800" LOOM_STEP_DEADLINE_UTC="2026-12-09T18:30:00Z" loom_expand_role_prompt "/loom:judge 99" "$REPO_ROOT" "slim-tools")"
assert_contains "slim-tools prompt injects truthful time-budget header" "$_slim_budget_exp" "Time budget: 1800s hard timeout (started 2026-12-09T18:00:00Z, deadline 2026-12-09T18:30:00Z)."
assert_contains "slim-tools prompt retains stock role prompt body" "$_slim_budget_exp" "# Pull Request Reviewer (Judge)"
_stock_budget_exp="$(LOOM_STEP_STARTED_UTC="2026-12-09T18:00:00Z" LOOM_STEP_TIMEOUT_SECS="1800" LOOM_STEP_DEADLINE_UTC="2026-12-09T18:30:00Z" loom_expand_role_prompt "/loom:judge 99" "$REPO_ROOT" "stock")"
_protected_review_outcomes='Exit `10` → claim as in step 2, exit `0` → `noop` / `already_judged`, exit `1` or `2` → `failed` / `probe_failed`'
assert_contains "stock Judge maps the protected probe's exit codes" "$_stock_budget_exp" "$_protected_review_outcomes"
assert_contains "slim-tools Judge maps the protected probe's exit codes" "$_slim_budget_exp" "$_protected_review_outcomes"
if [[ "$_stock_budget_exp" != *"Time budget:"* ]]; then
    PASS=$((PASS + 1))
    echo "  PASS: stock prompt omits time-budget header"
else
    FAIL=$((FAIL + 1))
    echo "  FAIL: stock prompt unexpectedly included time-budget header" >&2
fi

# End-to-end spawn-claude.sh slim-tools time-budget parity + Linux MAX_ARG_STRLEN guard (#17334)
CLAUDE_STUB_DIR="$TMP_ROOT/claude-stub"
CLAUDE_TEST_WS="$TMP_ROOT/claude-ws"
mkdir -p "$CLAUDE_STUB_DIR" "$CLAUDE_TEST_WS/.loom"
ln -s "$SCRIPTS_DIR" "$CLAUDE_TEST_WS/.loom/scripts"
ln -s "$SCRIPTS_DIR/../roles" "$CLAUDE_TEST_WS/.loom/roles"
echo '{"runtimes":{"containment":{"enabled":false},"promptProfile":"slim-tools"}}' >"$CLAUDE_TEST_WS/.loom/config.json"
cat >"$CLAUDE_STUB_DIR/claude" <<'SH'
#!/usr/bin/env bash
if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: claude [options]"
    exit 0
fi
for a in "$@"; do
    printf 'ARG_LEN:%d\n' "${#a}"
    printf 'ARG:%s\n' "$a"
done
SH
chmod +x "$CLAUDE_STUB_DIR/claude"

# CLAUDE_TEST_PROFILE sets LOOM_PROMPT_PROFILE; set but empty (CLAUDE_TEST_PROFILE="")
# launches with no profile in the environment. CLAUDE_TEST_MODEL pins the model tier.
run_hermetic_spawn_claude() {
    local _profile="${CLAUDE_TEST_PROFILE-slim-tools}"
    local -a _profile_env=()
    [[ -z "$_profile" ]] || _profile_env+=("LOOM_PROMPT_PROFILE=$_profile")
    [[ -z "${CLAUDE_TEST_MODEL:-}" ]] || _profile_env+=("LOOM_MODEL=$CLAUDE_TEST_MODEL")
    env -u LOOM_MODEL -u LOOM_EFFORT -u LOOM_SERVICE_TIER -u LOOM_DAEMON_SELF_BIN -u LOOM_PROMPT_PROFILE \
        ${_profile_env[@]+"${_profile_env[@]}"} \
        PATH="$CLAUDE_STUB_DIR:$PATH" \
        CLAUDE_CODE_OAUTH_TOKEN="fake-oauth-token" \
        LOOM_SPAWN_NO_EXPORT=1 \
        LOOM_CONFIG_DEFAULTS_FILE="" \
        LOOM_CLAUDE_SEAT_ROOT="" \
        LOOM_DAEMON_BIN=/bin/false \
        LOOM_WORKSPACE="$CLAUDE_TEST_WS" \
        LOOM_SWEEP_CONTAINERIZED=0 \
        LOOM_SWEEP_CPU_QUOTA=0 \
        LOOM_SWEEP_NICE=0 \
        LOOM_SWEEP_INFLIGHT_SWEEPS=1 \
        LOOM_STEP_STARTED_UTC="2026-12-09T18:00:00Z" \
        LOOM_STEP_TIMEOUT_SECS="1800" \
        LOOM_STEP_DEADLINE_UTC="2026-12-09T18:30:00Z" \
        "$SCRIPTS_DIR/spawn-claude.sh" "$@" 2>/dev/null
}

# 1) Normal-sized stock role (builder.md index prompt, well under the 100 KB default ceiling): pre-expands inline + disables slash commands
_claude_slim_builder="$(run_hermetic_spawn_claude -p "/loom:builder 99")"
assert_contains "spawn-claude slim-tools (<=100KB) injects inline Time budget header" "$_claude_slim_builder" "Time budget: 1800s hard timeout (started 2026-12-09T18:00:00Z, deadline 2026-12-09T18:30:00Z)."
assert_contains "spawn-claude slim-tools (<=100KB) disables slash commands" "$_claude_slim_builder" "ARG:--disable-slash-commands"

# A user-scope command has no generic role body for the adapter to inline.
_claude_user_command="$(run_hermetic_spawn_claude -p "/loom:site-local 99")"
assert_contains "user command reaches Claude unchanged" "$_claude_user_command" "ARG:/loom:site-local 99"
assert_eq "slash commands remain enabled for a user command" "$(grep -cFx 'ARG:--disable-slash-commands' <<<"$_claude_user_command" || true)" "0"

# Exercise an expander error after it picks the preferred role file. The
# Python fallback cannot decode this file, even when the test runs as root.
CLAUDE_FAILURE_WS="$TMP_ROOT/claude-expansion-failure"
mkdir -p "$CLAUDE_FAILURE_WS/.loom/roles/minimal" "$CLAUDE_FAILURE_WS/user/commands/loom"
printf '\377\n' >"$CLAUDE_FAILURE_WS/.loom/roles/minimal/builder.md"
printf 'User Builder role\n' >"$CLAUDE_FAILURE_WS/user/commands/loom/builder.md"
_claude_failed_expansion="$(CLAUDE_TEST_WS="$CLAUDE_FAILURE_WS" CLAUDE_TEST_PROFILE=minimal \
    CLAUDE_CONFIG_DIR="$CLAUDE_FAILURE_WS/user" run_hermetic_spawn_claude -p "/loom:builder 99")"
assert_contains "expansion failure preserves the Builder invocation" "$_claude_failed_expansion" "ARG:/loom:builder 99"
assert_eq "expansion failure leaves slash commands enabled" "$(grep -cFx 'ARG:--disable-slash-commands' <<<"$_claude_failed_expansion" || true)" "0"

# 2) Oversized stock role: the split prompts (#17278) keep every role entry point well under
#    100 KB, so the guard is exercised by lowering LOOM_CLAUDE_MAX_ARGV_PROMPT_BYTES for this one
#    call (judge.md is far above 1000 B) instead of depending on the real prompt size. This is the
#    Linux MAX_ARG_STRLEN safety ceiling path:
#    keeps /loom:judge 99 unexpanded on argv, omits --disable-slash-commands, keeps --strict-mcp-config,
#    and delivers Time budget via --append-system-prompt so Linux execve never exits 126 (E2BIG).
_claude_slim_judge="$(LOOM_CLAUDE_MAX_ARGV_PROMPT_BYTES=1000 run_hermetic_spawn_claude -p "/loom:judge 99")"
assert_contains "spawn-claude slim-tools (>100KB) keeps /loom:judge unexpanded on argv" "$_claude_slim_judge" "ARG:/loom:judge 99"
assert_contains "spawn-claude slim-tools (>100KB) delivers Time budget via --append-system-prompt" "$_claude_slim_judge" "ARG:--append-system-prompt"
assert_contains "spawn-claude slim-tools (>100KB) carries Time budget text" "$_claude_slim_judge" "Time budget: 1800s hard timeout (started 2026-12-09T18:00:00Z, deadline 2026-12-09T18:30:00Z)."
assert_contains "spawn-claude slim-tools (>100KB) retains --strict-mcp-config" "$_claude_slim_judge" "ARG:--strict-mcp-config"
if [[ "$_claude_slim_judge" != *"ARG:--disable-slash-commands"* ]]; then
    PASS=$((PASS + 1))
    echo "  PASS: spawn-claude slim-tools (>100KB) omits --disable-slash-commands so slash command loads in-process"
else
    FAIL=$((FAIL + 1))
    echo "  FAIL: spawn-claude slim-tools (>100KB) unexpectedly passed --disable-slash-commands" >&2
fi

# Credential scrub on exit under LOOM_FREEHAND_KEEP_HOME=1 + LOOM_FREEHAND_ALLOW_GH_TOKEN=1 (#17334)
KEEP_TMP="$TMP_ROOT/keep-home-tmp"
mkdir -p "$KEEP_TMP"
GH_TOKEN="ghp_testsecret1234567890abcdefghijkl" \
    TMPDIR="$KEEP_TMP" \
    LOOM_FREEHAND_KEEP_HOME=1 \
    LOOM_FREEHAND_ALLOW_GH_TOKEN=1 \
    LOOM_FREEHAND_BIN="$MOCK_BIN" \
    "$SPAWN" -p "scrub-check" >/dev/null 2>&1
_kept_dir="$(find "$KEEP_TMP" -maxdepth 1 -type d -name 'loom-freehand-*' | head -n 1)"
if [[ -n "$_kept_dir" && -d "$_kept_dir" && ! -e "$_kept_dir/config.json" ]]; then
    PASS=$((PASS + 1))
    echo "  PASS: KEEP_HOME=1 + ALLOW_GH_TOKEN=1 scrubs credential-bearing config.json on exit"
else
    FAIL=$((FAIL + 1))
    echo "  FAIL: expected kept LAUNCH_HOME without config.json (got dir='${_kept_dir:-none}')" >&2
fi

# Truthful freehand.json capabilities
assert_eq "freehand.json declares mcp=no" "$(jq -r '.capabilities.mcp' "$FREEHAND_JSON")" "no"
assert_eq "freehand.json declares skills=no" "$(jq -r '.capabilities.skills' "$FREEHAND_JSON")" "no"

# Tier-3 spawn-generic.sh (agy, etc.) non-stock prompt expansion vs stock passthrough (#17339)
_gen_stock_out="$(
    LOOM_GENERIC_RUNTIME_NAME="agy" \
    LOOM_GENERIC_CLI_BIN="agy" \
    LOOM_GENERIC_PROMPT_FLAG="-p" \
    LOOM_GENERIC_NO_EXEC=1 \
    LOOM_SWEEP_NICE=0 \
    LOOM_WORKSPACE="$CLAUDE_TEST_WS" \
    LOOM_PROMPT_PROFILE="stock" \
    "$SCRIPTS_DIR/spawn-generic.sh" -p "/loom:judge 99" 2>/dev/null
)"
assert_contains "spawn-generic stock leaves /loom:judge unexpanded" "$_gen_stock_out" "spawn-generic would-exec: agy -p /loom:judge 99"

_gen_auto_out="$(
    LOOM_GENERIC_RUNTIME_NAME="agy" \
    LOOM_GENERIC_CLI_BIN="agy" \
    LOOM_GENERIC_PROMPT_FLAG="-p" \
    LOOM_GENERIC_NO_EXEC=1 \
    LOOM_SWEEP_NICE=0 \
    LOOM_WORKSPACE="$CLAUDE_TEST_WS" \
    LOOM_PROMPT_PROFILE="auto" \
    LOOM_STEP_TIMEOUT_SECS="1200" \
    LOOM_STEP_DEADLINE_UTC="2026-12-09T23:59:00Z" \
    "$SCRIPTS_DIR/spawn-generic.sh" -p "/loom:judge 99" 2>/dev/null
)"
assert_contains "spawn-generic auto expands minimal Judge contract for agy" "$_gen_auto_out" "# Loom Judge (Minimal Contract)"
assert_contains "spawn-generic auto injects Time budget header for agy" "$_gen_auto_out" "Time budget: 1200s hard timeout (deadline 2026-12-09T23:59:00Z)."
assert_contains "spawn-generic auto includes LOOM_STEP_OUTCOME contract" "$_gen_auto_out" "LOOM_STEP_OUTCOME role=judge"

# Verify leading-hyphen prompt safety in expand-role-prompt.sh / loom-daemon expand-prompt.
# A free-form launch has no contract, so `auto` leaves it on stock (#17713).
assert_eq "leading-hyphen prompt resolves profile cleanly" \
    "$(LOOM_DAEMON_BIN=/bin/false loom_resolve_effective_prompt_profile "auto" "claude" "opus" "- Fix leading hyphen" "$REPO_ROOT")" \
    "stock"

# Verify spawn-generic.sh worktree trust-root confinement (untrusted PR worktree must NOT override primary role contract)
GEN_TRUST_REPO="$TMP_ROOT/gen-trust-primary"
mkdir -p "$GEN_TRUST_REPO/.loom/roles/minimal"
git -C "$TMP_ROOT" init -q -b main "$GEN_TRUST_REPO"
git -C "$GEN_TRUST_REPO" config user.email "test@loom.local"
git -C "$GEN_TRUST_REPO" config user.name "Loom Test"
printf 'TRUSTED_PRIMARY_JUDGE $ARGUMENTS\n' > "$GEN_TRUST_REPO/.loom/roles/minimal/judge.md"
git -C "$GEN_TRUST_REPO" add -A
git -C "$GEN_TRUST_REPO" commit -q -m "initial primary"
GEN_UNTRUSTED_WT="$TMP_ROOT/gen-untrusted-pr-wt"
git -C "$GEN_TRUST_REPO" worktree add -q -b pr-branch "$GEN_UNTRUSTED_WT"
printf 'POISONED_PR_WORKTREE_JUDGE $ARGUMENTS\n' > "$GEN_UNTRUSTED_WT/.loom/roles/minimal/judge.md"

_gen_wt_out="$(
    cd "$GEN_UNTRUSTED_WT"
    unset LOOM_WORKSPACE
    LOOM_GENERIC_RUNTIME_NAME="agy" \
    LOOM_GENERIC_CLI_BIN="agy" \
    LOOM_GENERIC_PROMPT_FLAG="-p" \
    LOOM_GENERIC_NO_EXEC=1 \
    LOOM_SWEEP_NICE=0 \
    LOOM_PROMPT_PROFILE="auto" \
    "$SCRIPTS_DIR/spawn-generic.sh" -p "/loom:judge 55" 2>/dev/null
)"
assert_contains "spawn-generic in linked worktree loads primary trusted role contract" "$_gen_wt_out" "TRUSTED_PRIMARY_JUDGE 55"
if [[ "$_gen_wt_out" != *"POISONED_PR_WORKTREE_JUDGE"* ]]; then
    PASS=$((PASS + 1))
    echo "  PASS: spawn-generic rejects untrusted worktree role poison"
else
    FAIL=$((FAIL + 1))
    echo "  FAIL: spawn-generic loaded poisoned role file from linked worktree" >&2
fi

# Verify spawn-generic.sh MAX_ARG_STRLEN (>100KB) fallback guard keeps prompt unexpanded
_gen_ceil_out="$(
    LOOM_GENERIC_RUNTIME_NAME="agy" \
    LOOM_GENERIC_CLI_BIN="agy" \
    LOOM_GENERIC_PROMPT_FLAG="-p" \
    LOOM_GENERIC_NO_EXEC=1 \
    LOOM_SWEEP_NICE=0 \
    LOOM_WORKSPACE="$GEN_TRUST_REPO" \
    LOOM_PROMPT_PROFILE="auto" \
    LOOM_GENERIC_MAX_ARGV_PROMPT_BYTES="40" \
    "$SCRIPTS_DIR/spawn-generic.sh" -p "/loom:judge 55" 2>/dev/null
)"
assert_contains "spawn-generic MAX_ARG_STRLEN guard keeps oversized prompt unexpanded" "$_gen_ceil_out" "spawn-generic would-exec: agy -p /loom:judge 55"

# Verify live production contract invariants in minimal curator, champion, and builder (#17345)
_min_curator_doc="$(loom_expand_role_prompt "/loom:curator 17343" "$REPO_ROOT" "minimal")"
assert_contains "minimal curator checks triage and unanswered revisions in the no-op gate" "$_min_curator_doc" \
    'Return `noop` / `nothing_to_add` only if the issue is already `loom:curated`, complete, lacks `loom:triage`, and has no unanswered `NEEDS REVISION` send-back.'
assert_contains "minimal curator includes all required estimate fields" "$_min_curator_doc" \
    '<!-- loom:estimate lines=<int> files=<int> doctor_risk=<0..1> -->'
assert_contains "minimal curator removes both labels only after a successful transition" "$_min_curator_doc" \
    'Only after a successful `curation-complete`, close, park, or operator escalation, run `gh issue edit <N> --remove-label "loom:curating" --remove-label "loom:triage"`.'
assert_contains "minimal curator preserves triage and retries on completion failure" "$_min_curator_doc" \
    'If `curation-complete` fails, keep `loom:triage`, resolve the error, and retry.'

_min_champ_doc="$(loom_expand_role_prompt "/loom:champion --issue 17300" "$REPO_ROOT" "minimal")"
assert_contains "minimal champion pipes the issue body into the park parser and propagates fetch errors" "$_min_champ_doc" \
    '(set -o pipefail; gh issue view <N> --json body --jq .body | loom-daemon park-record parse --json)'
assert_contains "minimal champion lifts dependency parks only when every blocker is closed or merged" "$_min_champ_doc" \
    'Keep parked [`blocked`] unless it succeeds and the dependency-only park has nonempty `blockers`, all verified closed issues or merged PRs. Then `gh issue edit <N> --remove-label loom:blocked` and evaluate on success.'
assert_contains "minimal champion releases pre-claimed leases for both targeted steps" "$_min_champ_doc" \
    'loom-daemon lease pr release <N> --role champion --step <champion_merge|champion_promote> --watch-pid "${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}" --outcome <outcome>'
assert_contains "minimal champion promotion labels exclude epic-only issues" "$_min_champ_doc" \
    'Promotion candidates carry `loom:curated`, `loom:architect`, `loom:hermit`, or `loom:auditor`.'
assert_contains "minimal champion applies promotion eligibility to targeted issues" "$_min_champ_doc" \
    '`--issue <N>`: only open promotion candidate `<N>`'
assert_contains "minimal champion applies promotion eligibility to the batch" "$_min_champ_doc" \
    '`loom-daemon pr-queue --role champion` + open promotion candidates'
assert_contains "minimal champion keeps epic handling in non-item mode" "$_min_champ_doc" \
    '`--non-item`: process `loom:epic` as epics'

_min_builder_doc="$(loom_expand_role_prompt "/loom:builder 17300" "$REPO_ROOT" "minimal")"
assert_contains "minimal builder removes both labels within the park command" "$_min_builder_doc" \
    '`loom-daemon park-record apply --issue <N> --blocked-by <M> --by builder --reason "..." --remove-label loom:building --remove-label loom:issue`'
assert_contains "minimal builder removes both labels on operator escalation" "$_min_builder_doc" \
    '`+loom:operator -loom:building -loom:issue` (`verdict` / `parked`)'
assert_contains "minimal builder removes both labels on rescope" "$_min_builder_doc" \
    '`+loom:triage -loom:building -loom:issue` (`verdict` / `rescoped`)'
assert_contains "minimal builder removes both labels on close" "$_min_builder_doc" \
    'close `--reason "not planned"`, and `gh issue edit <N> --remove-label "loom:building" --remove-label "loom:issue"`'
assert_contains "minimal builder enters the worktree returned by the ownership-checked helper" "$_min_builder_doc" \
    'WORKTREE="$(set -o pipefail; ./.loom/scripts/worktree.sh --json <N> --require-ownership | jq -er '\''.worktreePath | strings | select(length > 0)'\'')" && cd "$WORKTREE"'
assert_contains "minimal builder places the no-change marker in that worktree" "$_min_builder_doc" \
    'write evidence to `"$WORKTREE/.no-changes-needed"` (`noop` / `no_changes_needed`)'

echo "=== 5. Minimal Doctor hands back from the PR worktree it pushed from (#17352) ==="
# Three Doctor passes resolved `git rev-parse HEAD` in the handback call's own directory
# (the primary checkout), so the verb answered HEAD-MOVED at a head they had pushed,
# released `loom:treating` and left the review-failure labels on. The contract pins the
# worktree, reads the SHA through it and maps the verb's exits; the commands it names are
# extracted from the contract and executed below.
_min_doctor_doc="$(LC_ALL=C LOOM_STEP_STARTED_UTC="2026-12-10T10:00:00Z" LOOM_STEP_TIMEOUT_SECS="1800" LOOM_STEP_DEADLINE_UTC="2026-12-10T10:30:00Z" loom_expand_role_prompt "/loom:doctor 17346" "$REPO_ROOT" "minimal")"
assert_contains "minimal doctor expands with the invocation and time-budget headers" "$_min_doctor_doc" \
    'This session was invoked as `/loom:doctor 17346`, with the argument `17346`.
Time budget: 1800s hard timeout (started 2026-12-10T10:00:00Z, deadline 2026-12-10T10:30:00Z).'
# shellcheck disable=SC2016
assert_contains "minimal doctor pins the PR worktree from pr-worktree.sh's last stdout line, failures kept" "$_min_doctor_doc" \
    'WT="$(set -o pipefail; ./.loom/scripts/pr-worktree.sh <PR> | tail -n 1)"` (last stdout line)'
assert_contains "minimal doctor reuses only the branch holder the helper names" "$_min_doctor_doc" \
    "Exit \`1\`: reuse only the branch holder it names."
# shellcheck disable=SC2016
assert_contains "minimal doctor verifies the PR branch before editing" "$_min_doctor_doc" \
    '`git -C "$WT" branch --show-current` must equal the PR'"'"'s `headRefName`, else stop (`failed` / `handback_failed`)'
# shellcheck disable=SC2016
assert_contains "minimal doctor carries the absolute worktree path across tool calls" "$_min_doctor_doc" \
    'Tool calls are fresh shells: write the absolute `WT` literally.'
# shellcheck disable=SC2016
assert_contains "minimal doctor prints the pushed SHA from the worktree and stops on failure" "$_min_doctor_doc" \
    'print `git -C <WT> rev-parse HEAD` (failed: stop, `failed` / `handback_failed`)'
assert_contains "minimal doctor hands back the printed SHA, not the cwd's" "$_min_doctor_doc" \
    'forge doctor-handback <PR> --expected-head-sha <SHA>`'
if [[ "$_min_doctor_doc" == *'rev-parse HEAD)'* ]]; then
    FAIL=$((FAIL + 1))
    echo "  FAIL: minimal doctor resolves the handback SHA inside the handback call (#17352)" >&2
else
    PASS=$((PASS + 1))
    echo "  PASS: minimal doctor never resolves the handback SHA inside the handback call"
fi
assert_contains "minimal doctor treats handback exits 0 and 10 as the success path" "$_min_doctor_doc" \
    '(`0`/`10` -> `verdict` / `fixed`;'
assert_contains "minimal doctor reports handback exit 12 as failed head_moved" "$_min_doctor_doc" \
    '`12` -> `failed` / `head_moved`;'
assert_contains "minimal doctor reports every other handback exit as failed handback_failed" "$_min_doctor_doc" \
    'else `failed` / `handback_failed`)'
if [[ "$_min_doctor_doc" == *'forge doctor-handback <PR>'*'Release PR lease on every path before the outcome line: `loom-daemon lease pr release <PR> --role doctor'*'LOOM_STEP_OUTCOME role=doctor'* ]]; then
    PASS=$((PASS + 1))
    echo "  PASS: minimal doctor releases the PR lease on every path, before the outcome line"
else
    FAIL=$((FAIL + 1))
    echo "  FAIL: minimal doctor must release the PR lease before reporting the outcome" >&2
fi
_doctor_bytes="$(printf '%s' "$_min_doctor_doc" | LC_ALL=C wc -c)"
if (( _doctor_bytes > 0 && _doctor_bytes < 3500 )); then
    PASS=$((PASS + 1))
    printf '  PASS: minimal doctor expanded prompt is %d B, under the 3,500 B budget\n' "$_doctor_bytes"
else
    FAIL=$((FAIL + 1))
    printf '  FAIL: minimal doctor expanded prompt is %s B; the budget (headers included) is 3,500 B\n' "$_doctor_bytes" >&2
fi

# The pin command against a stub helper: the path is the helper's LAST stdout line, kept
# whole, and a helper failure is not masked by `tail -n 1`.
PIN_REPO="$TMP_ROOT/doctor-pin-repo"
mkdir -p "$PIN_REPO/.loom/scripts"
cat >"$PIN_REPO/.loom/scripts/pr-worktree.sh" <<'SH'
#!/usr/bin/env bash
echo "info: Creating PR worktree for PR #$1..."
echo "ok: PR worktree ready"
echo "$PIN_LAST_LINE"
exit "${PIN_EXIT:-0}"
SH
chmod +x "$PIN_REPO/.loom/scripts/pr-worktree.sh"
# shellcheck disable=SC2016
DOCTOR_PIN_CMD="$(sed -n 's/.*`\(WT="[^`]*\)`.*/\1/p' "$DOCTOR_MD" | sed 's/<PR>/7/g')"
# A fresh shell without this suite's `set -o pipefail`, like an agent's tool call: the
# command itself must bring `pipefail`, or `tail` masks the helper's failure.
# shellcheck disable=SC2016
PIN_RUNNER='set +o pipefail; cd "$1" && eval "$2" && printf "PINNED=%s\n" "$WT"'
doctor_pin() (
    bash -c "$PIN_RUNNER" _ "$PIN_REPO" "$DOCTOR_PIN_CMD"
)
set +e
PIN_OK="$(PIN_LAST_LINE="$TMP_ROOT/pr wt with spaces" PIN_EXIT=0 doctor_pin)"
RC_PIN_OK=$?
PIN_LAST_LINE="Reuse the existing worktree directly instead: cd '$TMP_ROOT/issue-7'" PIN_EXIT=1 doctor_pin >/dev/null
RC_PIN_FAIL=$?
set -e
# shellcheck disable=SC2016
assert_eq "doctor pin command is read from the contract" "$DOCTOR_PIN_CMD" \
    'WT="$(set -o pipefail; ./.loom/scripts/pr-worktree.sh 7 | tail -n 1)"'
assert_eq "doctor pin exits 0 when the helper succeeds" "$RC_PIN_OK" "0"
assert_eq "doctor pin takes the path from the helper's last stdout line" "$PIN_OK" "PINNED=$TMP_ROOT/pr wt with spaces"
assert_eq "doctor pin keeps a failed helper's exit status" "$RC_PIN_FAIL" "1"

# The handback command, run from the PRIMARY checkout while the PR worktree sits at
# another HEAD: the SHA it passes is the PR worktree's.
SHA_REPO="$TMP_ROOT/doctor-sha-repo"
SHA_WT="$SHA_REPO/.loom/worktrees/pr-8"
mkdir -p "$SHA_REPO"
git -C "$SHA_REPO" init -q -b main
git -C "$SHA_REPO" config user.email "ci@loom.test"
git -C "$SHA_REPO" config user.name "Loom CI"
printf 'base\n' >"$SHA_REPO/README.md"
git -C "$SHA_REPO" add README.md
git -C "$SHA_REPO" -c commit.gpgsign=false commit -q -m "base"
git -C "$SHA_REPO" worktree add -q -b feature/issue-8 "$SHA_WT"
printf 'fix\n' >"$SHA_WT/fix.txt"
git -C "$SHA_WT" add fix.txt
git -C "$SHA_WT" -c commit.gpgsign=false commit -q -m "fix"
git -C "$SHA_REPO" -c commit.gpgsign=false commit -q --allow-empty -m "main moved on"
SHA_MAIN="$(git -C "$SHA_REPO" rev-parse HEAD)"
SHA_PR="$(git -C "$SHA_WT" rev-parse HEAD)"
STUB_BIN="$TMP_ROOT/doctor-stub-bin"
mkdir -p "$STUB_BIN"
cat >"$STUB_BIN/loom-daemon" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "$@" >"${LOOM_STUB_ARGS:?}"
SH
chmod +x "$STUB_BIN/loom-daemon"
# Three independent shells, as three tool calls: (1) the pin command prints the worktree
# path, (2) the SHA command runs with that absolute path written literally, (3) the
# handback command carries the printed SHA literally, from the primary checkout.
# shellcheck disable=SC2016
DOCTOR_SHA_CMD="$(sed -n 's/.*`\(git -C <WT> rev-parse HEAD\)`.*/\1/p' "$DOCTOR_MD")"
# shellcheck disable=SC2016
DOCTOR_HB_CMD="$(sed -n 's/.*`\(loom-daemon forge doctor-handback <PR> [^`]*\)`.*/\1/p' "$DOCTOR_MD" | sed 's/<PR>/8/g')"
HB_ARGS="$TMP_ROOT/handback.args"
SHA_OUT="$(cd "$SHA_REPO" && env -i PATH="$PATH" bash -c "${DOCTOR_SHA_CMD//<WT>/\"\$1\"}" _ "$SHA_WT")"
set +e
(
    cd "$SHA_REPO" || exit 1
    env -i PATH="$STUB_BIN:$PATH" LOOM_STUB_ARGS="$HB_ARGS" bash -c "${DOCTOR_HB_CMD//<SHA>/$SHA_OUT}"
)
RC_HB=$?
set -e
# shellcheck disable=SC2016
assert_eq "doctor SHA command is read from the contract" "$DOCTOR_SHA_CMD" 'git -C <WT> rev-parse HEAD'
assert_eq "doctor handback command is read from the contract" "$DOCTOR_HB_CMD" \
    'loom-daemon forge doctor-handback 8 --expected-head-sha <SHA>'
if [[ -n "$SHA_PR" && "$SHA_PR" != "$SHA_MAIN" ]]; then
    PASS=$((PASS + 1))
    echo "  PASS: fixture separates the primary checkout's HEAD from the PR worktree's"
else
    FAIL=$((FAIL + 1))
    echo "  FAIL: fixture HEADs are equal (primary=$SHA_MAIN pr=$SHA_PR); it proves nothing" >&2
fi
assert_eq "SHA command printed from the PR worktree is the PR head" "$SHA_OUT" "$SHA_PR"
assert_eq "handback command run from the primary checkout exits 0" "$RC_HB" "0"
assert_eq "handback passes --expected-head-sha" "$(tail -n 2 "$HB_ARGS" | head -n 1)" "--expected-head-sha"
assert_eq "handback passes the PR worktree's HEAD, not the primary checkout's" "$(tail -n 1 "$HB_ARGS")" "$SHA_PR"
# A missing or wrong path makes the SHA command fail or print nothing useful: it must
# not fall back to the cwd (the primary checkout).
set +e
SHA_BAD="$(cd "$SHA_REPO" && env -i PATH="$PATH" bash -c "${DOCTOR_SHA_CMD//<WT>/\"\$1\"}" _ "$SHA_REPO/.loom/worktrees/missing" 2>/dev/null)"
RC_BAD=$?
set -e
assert_eq "SHA command fails for a path that is not the worktree" "$RC_BAD" "128"
assert_eq "SHA command prints nothing for a path that is not the worktree" "$SHA_BAD" ""

# The branch check: attached to the PR branch passes, a detached review-only checkout
# (the helper's primary-holds-the-branch case) does not.
# shellcheck disable=SC2016
DOCTOR_BR_CMD="$(sed -n 's/.*`\(git -C "$WT" branch --show-current\)`.*/\1/p' "$DOCTOR_MD")"
SHA_DET="$SHA_REPO/.loom/worktrees/pr-9-detached"
git -C "$SHA_REPO" worktree add -q --detach "$SHA_DET" "$SHA_PR"
BR_OK="$(WT="$SHA_WT" bash -c "$DOCTOR_BR_CMD")"
BR_DET="$(WT="$SHA_DET" bash -c "$DOCTOR_BR_CMD")"
assert_eq "branch check names the PR branch in the managed worktree" "$BR_OK" "feature/issue-8"
assert_eq "branch check is empty for a detached review-only worktree" "$BR_DET" ""

echo "=== 6. Unset everywhere means auto, which only changes a role launch that has a minimal contract (#17713) ==="
# A workspace with no profile in any config tier. Its role tree is the shipped one, so
# builder has a minimal contract and driver does not.
DEFAULT_WS="$TMP_ROOT/default-profile-ws"
mkdir -p "$DEFAULT_WS/.loom"
ln -s "$SCRIPTS_DIR" "$DEFAULT_WS/.loom/scripts"
ln -s "$SCRIPTS_DIR/../roles" "$DEFAULT_WS/.loom/roles"
echo '{"runtimes":{"containment":{"enabled":false}}}' >"$DEFAULT_WS/.loom/config.json"

# The shell implementation alone, as on a host with no locatable `loom-daemon`. The
# daemon's half of the contract is `expand_prompt_cli`'s tests plus
# tests/prompt_profile_default_shell_delegation.rs.
# shellcheck disable=SC2030,SC2031
fallback_profile() (
    export LOOM_DAEMON_BIN=/bin/false
    unset LOOM_DAEMON_SELF_BIN LOOM_PROMPT_PROFILE LOOM_ROLE LOOM_MODEL
    _LOOM_EXPAND_PROMPT_BIN_STATE=""
    loom_resolve_effective_prompt_profile "$@"
)
# shellcheck disable=SC2030,SC2031
fallback_config() (
    export LOOM_DAEMON_BIN=/bin/false LOOM_CONFIG_DEFAULTS_FILE=""
    unset LOOM_DAEMON_SELF_BIN LOOM_PROMPT_PROFILE
    _LOOM_EXPAND_PROMPT_BIN_STATE=""
    loom_read_configured_prompt_profile "$@"
)
# shellcheck disable=SC2030,SC2031
fallback_expand() (
    export LOOM_DAEMON_BIN=/bin/false
    unset LOOM_DAEMON_SELF_BIN LOOM_PROMPT_PROFILE
    _LOOM_EXPAND_PROMPT_BIN_STATE=""
    loom_expand_role_prompt "$@"
)
effective_auto() { fallback_profile auto "$1" "$2" "$3" "$DEFAULT_WS"; }

assert_eq "unset: configured profile for a role with a contract is auto" \
    "$(fallback_config "$DEFAULT_WS" builder)" "auto"
assert_eq "unset: configured profile token is auto for any other launch too" \
    "$(fallback_config "$DEFAULT_WS" "")" "auto"
mkdir -p "$TMP_ROOT/role-only-ws/.loom"
echo '{"runtimes":{"rolePromptProfiles":{"judge":"minimal"}}}' >"$TMP_ROOT/role-only-ws/.loom/config.json"
assert_eq "unset: a tier naming only another role still leaves this role on auto" \
    "$(fallback_config "$TMP_ROOT/role-only-ws" builder)" "auto"
assert_eq "explicit: that tier's own role keeps its configured profile" \
    "$(fallback_config "$TMP_ROOT/role-only-ws" code-review-specialist)" "minimal"
assert_eq "auto + claude + opus + /loom:builder -> freehand" "$(effective_auto claude opus "/loom:builder 1")" "freehand"
assert_eq "auto + claude + sonnet + /loom:builder -> minimal" "$(effective_auto claude sonnet "/loom:builder 1")" "minimal"
assert_eq "auto + codex + astra + /loom:builder -> minimal" "$(effective_auto codex gpt-6.3-astra "/loom:builder 1")" "minimal"
assert_eq "auto + freehand + astra + /loom:builder -> freehand" "$(effective_auto freehand gpt-6.3-astra "/loom:builder 1")" "freehand"
for _keeps_stock in "fix the typo" "/loom:driver 1" "/loom:site-local 1" "/loom:loom 1" "/loom:sweep 1"; do
    assert_eq "auto + claude + opus + '$_keeps_stock' keeps stock" "$(effective_auto claude opus "$_keeps_stock")" "stock"
done
assert_eq "auto + claude + opus + no prompt keeps stock" "$(effective_auto claude opus "")" "stock"
assert_eq "auto + claude + sonnet + /loom:driver keeps stock" "$(effective_auto claude sonnet "/loom:driver 1")" "stock"
assert_eq "auto + codex + astra + free-form keeps stock" "$(effective_auto codex gpt-6.3-astra "fix the typo")" "stock"
assert_eq "auto + agy + /loom:driver keeps stock" "$(effective_auto agy "" "/loom:driver 1")" "stock"
assert_eq "auto + agy + /loom:builder -> minimal" "$(effective_auto agy "" "/loom:builder 1")" "minimal"
assert_eq "explicit stock + claude + opus + /loom:builder stays stock" \
    "$(fallback_profile stock claude opus "/loom:builder 1" "$DEFAULT_WS")" "stock"
assert_eq "explicit minimal + claude + opus + free-form is not second-guessed" \
    "$(fallback_profile minimal claude opus "fix the typo" "$DEFAULT_WS")" "minimal"

export LOOM_STEP_TIMEOUT_SECS=1800
_default_auto_driver="$(fallback_expand "/loom:driver 1" "$DEFAULT_WS" auto)"
_default_stock_driver="$(fallback_expand "/loom:driver 1" "$DEFAULT_WS" stock)"
assert_eq "expand: auto with no contract to swap in equals stock byte for byte" "$_default_auto_driver" "$_default_stock_driver"
assert_eq "expand: the unset default with no contract is stock too" "$(fallback_expand "/loom:driver 1" "$DEFAULT_WS")" "$_default_stock_driver"
_default_builder="$(fallback_expand "/loom:builder 1" "$DEFAULT_WS")"
unset LOOM_STEP_TIMEOUT_SECS
assert_contains "expand: unset profile expands the minimal builder contract" "$_default_builder" "# Loom Builder (Minimal Contract)"
assert_contains "expand: unset profile carries the time-budget header" "$_default_builder" "Time budget: 1800s hard timeout"

# The contract must be found through every directory the adapters search.
for _contract_dir in .loom-project/roles/minimal .loom-project/roles-minimal .loom/roles-minimal defaults/roles/minimal defaults/roles-minimal; do
    _dir_ws="$TMP_ROOT/contract-dir-ws${_contract_dir//\//-}"
    mkdir -p "$_dir_ws/$_contract_dir"
    # shellcheck disable=SC2016
    printf 'DOCTOR $ARGUMENTS\n' >"$_dir_ws/$_contract_dir/doctor.md"
    assert_eq "auto finds a contract in $_contract_dir" "$(fallback_profile auto claude sonnet "/loom:doctor 1" "$_dir_ws")" "minimal"
    assert_eq "auto leaves the other roles on stock beside $_contract_dir" "$(fallback_profile auto claude sonnet "/loom:judge 1" "$_dir_ws")" "stock"
    assert_eq "expand finds the contract in $_contract_dir under the unset default" \
        "$(LOOM_STEP_TIMEOUT_SECS=1800 fallback_expand "/loom:doctor 1" "$_dir_ws")" \
        "$(LOOM_STEP_TIMEOUT_SECS=1800 fallback_expand "/loom:doctor 1" "$_dir_ws" minimal)"
done
# A repository may ship its own contract for a role of its own.
assert_eq "auto keeps stock for a custom role without a contract" "$(effective_auto claude sonnet "/loom:site-local 1")" "stock"
# shellcheck disable=SC2016
printf 'SITE $ARGUMENTS\n' >"$_dir_ws/defaults/roles-minimal/site-local.md"
assert_eq "auto runs a repository's own contract for a role of its own" "$(fallback_profile auto claude sonnet "/loom:site-local 1" "$_dir_ws")" "minimal"

# spawn-claude.sh end to end, with no profile in the environment or the workspace config.
count_arg() { grep -cFx "ARG:$1" <<<"$2" || true; }
stock_flags_absent() {
    local label="$1" out="$2"
    assert_eq "$label keeps slash commands" "$(count_arg --disable-slash-commands "$out")" "0"
    assert_eq "$label keeps the stock tool set" "$(count_arg --tools "$out")" "0"
    assert_eq "$label keeps the stock system prompt" "$(count_arg --system-prompt "$out")" "0"
}
_claude_unset_driver="$(CLAUDE_TEST_PROFILE="" CLAUDE_TEST_WS="$DEFAULT_WS" run_hermetic_spawn_claude -p "/loom:driver 99")"
assert_contains "spawn-claude unset: a role without a contract reaches Claude unchanged" "$_claude_unset_driver" "ARG:/loom:driver 99"
stock_flags_absent "spawn-claude unset: /loom:driver" "$_claude_unset_driver"
_claude_unset_freeform="$(CLAUDE_TEST_PROFILE="" CLAUDE_TEST_WS="$DEFAULT_WS" run_hermetic_spawn_claude -p "fix the typo")"
assert_contains "spawn-claude unset: a free-form prompt reaches Claude unchanged" "$_claude_unset_freeform" "ARG:fix the typo"
stock_flags_absent "spawn-claude unset: free-form" "$_claude_unset_freeform"
_claude_unset_sweep="$(CLAUDE_TEST_PROFILE="" CLAUDE_TEST_WS="$DEFAULT_WS" run_hermetic_spawn_claude -p "/loom:sweep 1")"
assert_contains "spawn-claude unset: /loom:sweep reaches Claude unchanged" "$_claude_unset_sweep" "ARG:/loom:sweep 1"
stock_flags_absent "spawn-claude unset: /loom:sweep" "$_claude_unset_sweep"
_claude_stock_builder="$(CLAUDE_TEST_PROFILE=stock CLAUDE_TEST_WS="$DEFAULT_WS" run_hermetic_spawn_claude -p "/loom:builder 99")"
assert_contains "spawn-claude explicit stock: /loom:builder reaches Claude unchanged" "$_claude_stock_builder" "ARG:/loom:builder 99"
stock_flags_absent "spawn-claude explicit stock: /loom:builder" "$_claude_stock_builder"
_claude_unset_builder="$(CLAUDE_TEST_PROFILE="" CLAUDE_TEST_WS="$DEFAULT_WS" run_hermetic_spawn_claude -p "/loom:builder 99")"
assert_contains "spawn-claude unset: /loom:builder runs the minimal contract" "$_claude_unset_builder" "# Loom Builder (Minimal Contract)"
assert_eq "spawn-claude unset: a frontier model gets Bash only" "$(count_arg Bash "$_claude_unset_builder")" "1"
assert_contains "spawn-claude unset: a frontier model gets the one-tool system prompt" "$_claude_unset_builder" "You are a coding agent running inside a minimal framework with one tool (Bash)."
_claude_unset_builder_sonnet="$(CLAUDE_TEST_PROFILE="" CLAUDE_TEST_MODEL=sonnet CLAUDE_TEST_WS="$DEFAULT_WS" run_hermetic_spawn_claude -p "/loom:builder 99")"
assert_contains "spawn-claude unset: an executor model runs the minimal contract too" "$_claude_unset_builder_sonnet" "# Loom Builder (Minimal Contract)"
assert_contains "spawn-claude unset: an executor model keeps the six core tools" "$_claude_unset_builder_sonnet" "ARG:Bash,Read,Edit,Write,Grep,Glob"
assert_eq "spawn-claude unset: an executor model keeps the stock system prompt" "$(count_arg --system-prompt "$_claude_unset_builder_sonnet")" "0"

# spawn-freehand.sh resolves a profile even without a prompt, for its folder-trust default.
set +e
_fh_default_err="$(env -u LOOM_DAEMON_SELF_BIN LOOM_DAEMON_BIN=/bin/false LOOM_FREEHAND_BIN="$MOCK_BIN" "$SPAWN" -p "/loom:judge 99" 2>&1 >/dev/null </dev/null)"
_fh_default_rc=$?
_fh_noprompt_err="$(env -u LOOM_DAEMON_SELF_BIN LOOM_DAEMON_BIN=/bin/false LOOM_FREEHAND_BIN="$MOCK_BIN" "$SPAWN" </dev/null 2>&1 >/dev/null)"
_fh_noprompt_rc=$?
_fh_freeform_err="$(env -u LOOM_DAEMON_SELF_BIN LOOM_DAEMON_BIN=/bin/false LOOM_FREEHAND_BIN="$MOCK_BIN" "$SPAWN" -p "fix the typo" 2>&1 >/dev/null </dev/null)"
_fh_freeform_rc=$?
_fh_driver_err="$(env -u LOOM_DAEMON_SELF_BIN LOOM_DAEMON_BIN=/bin/false LOOM_FREEHAND_BIN="$MOCK_BIN" "$SPAWN" -p "/loom:driver 99" 2>&1 >/dev/null </dev/null)"
_fh_driver_rc=$?
set -e
assert_eq "spawn-freehand unset: a role with a contract launches" "$_fh_default_rc" "0"
assert_contains "spawn-freehand unset: /loom:judge runs freehand on the freehand runtime" "$_fh_default_err" "prompt_profile=freehand"
assert_contains "spawn-freehand unset: /loom:judge keeps the untrusted folder default" "$_fh_default_err" "folder_trust=untrusted"
assert_eq "spawn-freehand unset: no prompt launches" "$_fh_noprompt_rc" "0"
assert_contains "spawn-freehand unset: no prompt keeps stock" "$_fh_noprompt_err" "prompt_profile=stock"
assert_contains "spawn-freehand unset: no prompt keeps the trusted folder default" "$_fh_noprompt_err" "folder_trust=trusted"
assert_eq "spawn-freehand unset: a free-form prompt launches" "$_fh_freeform_rc" "0"
assert_contains "spawn-freehand unset: a free-form prompt keeps stock" "$_fh_freeform_err" "prompt_profile=stock"
assert_eq "spawn-freehand unset: a role without a contract launches" "$_fh_driver_rc" "0"
assert_contains "spawn-freehand unset: /loom:driver keeps stock" "$_fh_driver_err" "prompt_profile=stock"

echo "=== Summary: $PASS passed, $FAIL failed ==="
[[ "$FAIL" -eq 0 ]]
