#!/usr/bin/env bash
# test-spawn-codex-sealed.sh — spawn-codex.sh passes Codex's hook-trust waiver
# ONLY for a sealed registration in a hardened session container
# (2AMLogic/loom#10102), and fails closed on every tamper.
#
# The vetting rule itself is pinned clause by clause in
# loom-daemon/src/tokens_pool/codex_hooks_seal_tests.rs. This suite pins the
# adapter's side: when the REAL `loom-daemon codex-hooks verify
# --allow-sealed` (working-tree build) reports a sealed seat, the argv carries
# `--dangerously-bypass-hook-trust -c features.plugins=false`. Otherwise it
# doesn't: a guarded role exits 78 and a read-only role proceeds unhooked
# with `trust-bypass=never`.
#
# Hermetic: LOOM_CODEX_NO_EXEC=1 prints the argv, and a fake docker answers the
# posture gate's `inspect` (a hardened host-mode container) and both
# `exec … sha256sum` probes from the host profile, like a fresh read-only
# bind would.
#
# Usage: ./defaults/scripts/tests/test-spawn-codex-sealed.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SPAWN_CODEX="$SCRIPTS_DIR/spawn-codex.sh"
PROVISION_SCRIPT="$SCRIPTS_DIR/provision-codex-hooks.sh"

# shellcheck source=lib/require-daemon-bin.sh
source "$SCRIPT_DIR/lib/require-daemon-bin.sh"
loom_test_require_daemon_bin "$SCRIPTS_DIR" "codex-hooks"
loom_test_require_daemon_bin --self-only "$SCRIPTS_DIR" session-exec

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'
TESTS_RUN=0
TESTS_FAILED=0
check() { # <description> <command...>: passes when the command succeeds
    local desc="$1"
    shift
    TESTS_RUN=$((TESTS_RUN + 1))
    if "$@"; then
        echo -e "  ${GREEN}PASS${NC}: $desc"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $desc"
        printf '%s\n' "$OUT" | sed 's/^/      /' | tail -8
    fi
}

TMPROOT="$(mktemp -d)"
source "$SCRIPT_DIR/lib/session-lock-sandbox.sh" "$TMPROOT"
WS="$TMPROOT/ws"
mkdir -p "$WS/.loom/hooks"
cp "$SCRIPTS_DIR/../hooks/guard-codex-bridge.sh" "$WS/.loom/hooks/"
git -C "$WS" init -q -b main

# A hardened host-mode container whose read-only binds are the host's files.
FAKE_DOCKER="$TMPROOT/docker"
cat > "$FAKE_DOCKER" <<'FAKE'
#!/usr/bin/env bash
if [[ "$1" == "exec" && "$3" == "sha256sum" ]]; then
    command -v sha256sum >/dev/null && sum=(sha256sum) || sum=(shasum -a 256)
    for p in "${@:5}"; do
        [[ -f "$CODEX_HOME/${p##*/}" ]] || continue
        printf '%s  %s\n' "$("${sum[@]}" < "$CODEX_HOME/${p##*/}" | cut -d' ' -f1)" "$p"
    done
    exit 0
fi
[[ "$1" == "inspect" ]] || exit 1
mount() { printf '{"Type":"bind","Source":"x","Destination":"/home/loom/.codex-profile/%s","RW":false}' "$1"; }
printf '[{"State":{"Running":true},"Config":{"Labels":{"loom.session-posture":"container-boundary-v1"}},"HostConfig":{"Privileged":false,"NetworkMode":"bridge","CapDrop":["ALL"],"SecurityOpt":["no-new-privileges"]},"Mounts":[%s,%s,%s]}]\n' \
    "$(mount hooks.json)" "$(mount config.toml)" "$(mount loom-codex-hooks.json)"
FAKE
chmod +x "$FAKE_DOCKER"

# A session-adopted profile carrying Loom's registration and NO recorded trust.
PROFILE="$TMPROOT/profiles/acct"
mkdir -p "$PROFILE"
printf '{"token":"stub"}\n' > "$PROFILE/auth.json"
printf '{"schema_version":1,"container_name":"loom-codex-session-acct","adopted_at_unix":0}\n' \
    > "$PROFILE/.session-managed.json"
bash "$PROVISION_SCRIPT" install --codex-home "$PROFILE" --workspace "$WS" >/dev/null 2>&1
printf 'model = "m"\n' > "$PROFILE/config.toml"
SEALED_HOOKS="$(cat "$PROFILE/hooks.json")"

OUT=""
rc=0
spawn() { # <role> [extra spawn args...]; env overrides via SPAWN_ENV
    local role="$1"
    shift
    rc=0
    OUT="$(cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE -u LOOM_CODEX_SANDBOX -u LOOM_MODEL \
        -u GH_CONFIG_DIR -u LOOM_PRIVATE_LEASE_FD -u LOOM_CODEX_CONTAINER_SANDBOX \
        LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS" \
        LOOM_CODEX_HOME="$PROFILE" LOOM_CODEX_SESSION_DOCKER="$FAKE_DOCKER" \
        ${SPAWN_ENV[@]+"${SPAWN_ENV[@]}"} LOOM_ROLE="$role" \
        bash "$SPAWN_CODEX" -p "hi" "$@" 2>&1)" || rc=$?
}
SPAWN_ENV=()

has() { [[ "$OUT" == *"$1"* ]]; }
lacks() { [[ "$OUT" != *"$1"* ]]; }
rc_is() { [[ "$rc" == "$1" ]]; }
argv_has() { [[ "$(printf '%s\n' "$OUT" | grep '^spawn-codex would-exec:' || true)" == *"$1"* ]]; }
WAIVER="--dangerously-bypass-hook-trust -c features.plugins=false"

echo "Testing the sealed-registration trust waiver (#10102)..."
for role in judge champion builder curator; do
    spawn "$role"
    check "$role on a sealed session seat with no recorded trust -> proceeds" rc_is 0
    check "$role: the argv carries the waiver with plugins off" argv_has "codex exec $WAIVER"
    check "$role: the audit line says trust-bypass=sealed" has "trust-bypass=sealed"
done

# Tamper the host profile (the fake container sees the same bytes, as an
# in-place write through a bind would): every one loses the waiver.
tamper() { # <label> <jq filter on hooks.json>
    printf '%s' "$SEALED_HOOKS" | jq "$2" > "$PROFILE/hooks.json"
    spawn judge
    check "$1: judge exits 78" rc_is 78
    check "$1: no codex argv is assembled for judge" lacks "would-exec"
    spawn curator
    check "$1: a read-only role proceeds WITHOUT the waiver" argv_has "codex exec -"
    check "$1: …and never with it" lacks "$WAIVER"
    check "$1: …and says trust-bypass=never" has "trust-bypass=never"
    printf '%s' "$SEALED_HOOKS" > "$PROFILE/hooks.json"
}
tamper "an extra hook" '.hooks.PreToolUse[0].hooks += [{"type":"command","command":"true","timeout":30}]'
tamper "a changed matcher" '.hooks.PreToolUse[0].matcher = "Bash"'
tamper "another event" '.hooks.SessionStart = [{"hooks":[{"type":"command","command":"true","timeout":30}]}]'

printf 'model = "m"\n[features]\nhooks = false\n' > "$PROFILE/config.toml"
spawn judge
check "config.toml switching hooks off: judge exits 78" rc_is 78
printf 'model = "m"\n' > "$PROFILE/config.toml"

mkdir -p "$WS/.codex" && printf '{}\n' > "$WS/.codex/hooks.json"
spawn judge
check "a project .codex/hooks.json in the checkout: judge exits 78" rc_is 78
rm -rf "$WS/.codex"

spawn judge -c 'hooks.PreToolUse=[]'
check "a -c hooks override in the launch argv: judge exits 78" rc_is 78

spawn curator --dangerously-bypass-hook-trust
check "a caller-supplied waiver is refused outright (78)" rc_is 78
spawn curator -- --dangerously-bypass-hook-trust
check "…also after --" rc_is 78

# No container proof (argv preview with no docker to ask): sealed is not enough.
OUT="$(cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE -u LOOM_CODEX_SESSION_DOCKER \
    LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS" LOOM_CODEX_HOME="$PROFILE" \
    LOOM_ROLE=judge bash "$SPAWN_CODEX" -p "hi" 2>&1)" && rc=0 || rc=$?
check "sealed but the container's copies unproven: judge exits 78" rc_is 78
check "…and the waiver is never asked for" has "trust-bypass=never"

# Bare metal never gets the waiver, sealed or not.
SPAWN_ENV=(LOOM_CODEX_SESSION_EXEC=0)
spawn judge
check "the same sealed profile on bare metal: judge exits 78" rc_is 78
spawn curator
check "…and a read-only role runs without the waiver" lacks "$WAIVER"
SPAWN_ENV=()

# A daemon predating #10102 rejects --allow-sealed (exit 2): judged on recorded
# trust alone, so the sealed-but-untrusted seat is refused, not waived.
OLD="$TMPROOT/old-daemon"
REAL_BIN="$LOOM_DAEMON_SELF_BIN"
cat > "$OLD" <<OLD_DAEMON
#!/usr/bin/env bash
for a in "\$@"; do [[ "\$a" == --allow-sealed ]] && { echo "error: unexpected argument '--allow-sealed'" >&2; exit 2; }; done
exec "$REAL_BIN" "\$@"
OLD_DAEMON
chmod +x "$OLD"
# Unconditional: the harness above already failed the suite if no binary
# resolved, so a guard here could only ever hide this case (#10662).
SPAWN_ENV=(LOOM_DAEMON_SELF_BIN="$OLD")
spawn judge
check "an older daemon: falls back to recorded trust and refuses the untrusted seat" rc_is 78
check "…without ever passing the waiver" lacks "$WAIVER"
SPAWN_ENV=()

# Replay reaches the adapter with an existing recorded-trust profile and a
# pinned model. Count every CLI invocation, including login and catalog probes.
REPLAY_PROFILE="$TMPROOT/profiles/replay-seat"
REPLAY_BUNDLE="$TMPROOT/replay-bundle"
mkdir -p "$REPLAY_PROFILE" "$TMPROOT/recording-bin" "$REPLAY_BUNDLE/bin" "$REPLAY_BUNDLE/scripts"
cp "$SPAWN_CODEX" "$REPLAY_BUNDLE/scripts/"
cp -R "$SCRIPTS_DIR/lib" "$REPLAY_BUNDLE/scripts/"
cp -R "$SCRIPTS_DIR/../runtimes" "$SCRIPTS_DIR/../roles" "$SCRIPTS_DIR/../hooks" "$REPLAY_BUNDLE/"
printf '%s\n' '{"token":"synthetic-replay-seat"}' > "$REPLAY_PROFILE/auth.json"
bash "$PROVISION_SCRIPT" install --codex-home "$REPLAY_PROFILE" --workspace "$WS" >/dev/null 2>&1
cat > "$REPLAY_PROFILE/config.toml" <<CONFIG
cli_auth_credentials_store = "file"
[hooks.state."$REPLAY_PROFILE/hooks.json:pre_tool_use:0:0"]
trusted_hash = "fixture-recorded-trust"
CONFIG
"$REAL_BIN" codex-hooks verify --codex-home "$REPLAY_PROFILE" --workspace "$WS" >/dev/null 2>&1
cat > "$REPLAY_BUNDLE/bin/codex" <<'RECORD'
#!/usr/bin/env bash
printf '%s\n' "$1" >> "$REPLAY_CALLS"
printf '%s\n' "$CODEX_HOME" "$@" > "$REPLAY_ARGV"
# Separate the option terminator and last argument with NUL so embedded
# and trailing newlines survive the comparison.
printf '%s\0' "${@: -2}" > "$REPLAY_ARGV.tail"
[[ "$1" != login ]] || printf '%s\n' "Logged in using ChatGPT"
RECORD
# A stale host installation comes FIRST on PATH, ahead of the pinned bundle.
# Both are executable; the replay must dispatch the verified bundle file.
cat > "$TMPROOT/recording-bin/codex" <<'RECORD'
#!/usr/bin/env bash
printf '%s\n' "host-codex" >> "$REPLAY_CALLS"
exit 1
RECORD
chmod +x "$TMPROOT/recording-bin/codex" "$REPLAY_BUNDLE/bin/codex"
REPLAY_CALLS="$TMPROOT/replay-calls"
REPLAY_ARGV="$TMPROOT/replay-argv"

replay_spawn() {
    : > "$REPLAY_CALLS"
    : > "$REPLAY_ARGV"
    : > "$REPLAY_ARGV.tail"
    rc=0
    OUT="$(cd "$WS" && env -u LOOM_CODEX_HOME -u LOOM_CODEX_PROFILE -u LOOM_CODEX_NO_EXEC \
        -u LOOM_PRIVATE_LEASE_FD -u LOOM_SPAWN_NO_EXPORT -u LOOM_RESUME_SESSION_ID \
        LOOM_2AM_REPLAY=admit-v1 LOOM_CODEX_SESSION_EXEC=0 LOOM_CODEX_NO_CAPTURE="${REPLAY_NO_CAPTURE-1}" \
        LOOM_SWEEP_NICE=0 LOOM_WORKSPACE="$WS" LOOM_MODEL=fixture-model LOOM_CODEX_AUTH_MODE_CHECK=1 \
        LOOM_DAEMON_SELF_BIN="$2" CODEX_HOME="$REPLAY_PROFILE" LOOM_ROLE="$1" \
        PATH="$TMPROOT/recording-bin:$REPLAY_BUNDLE/bin:$PATH" REPLAY_CALLS="$REPLAY_CALLS" REPLAY_ARGV="$REPLAY_ARGV" \
        bash "$REPLAY_BUNDLE/scripts/spawn-codex.sh" -p "${3:-replay fixture prompt}" 2>&1)" || rc=$?
}
no_replay_calls() { [[ ! -s "$REPLAY_CALLS" ]]; }
one_replay_exec() { [[ "$(cat "$REPLAY_CALLS")" == "exec" ]]; }
replay_arg() { grep -Fxq -- "$1" "$REPLAY_ARGV"; }
literal_replay_prompt() { printf '%s\0' -- "$1" | cmp -s - "$REPLAY_ARGV.tail"; }

# Exercise both adapter outcomes without a live AppArmor supervisor. The
# success double represents only the daemon's seal response. The refusal
# checks exercise the real daemon both directly and through the adapter.
REPLAY_VERIFIER="$TMPROOT/replay-verifier"
cat > "$REPLAY_VERIFIER" <<'VERIFIER'
#!/usr/bin/env bash
[[ "$1 $2" == "codex-hooks verify" && " $* " == *" --allow-sealed "* ]] || exit 78
printf '%s\n' '{"ready":true,"bypassHookTrust":true}'
VERIFIER
UNSEALED_VERIFIER="$TMPROOT/replay-unsealed-verifier"
cat > "$UNSEALED_VERIFIER" <<'VERIFIER'
#!/usr/bin/env bash
printf '%s\n' '{"ready":true,"bypassHookTrust":false}'
VERIFIER
chmod +x "$REPLAY_VERIFIER" "$UNSEALED_VERIFIER"

for role in builder judge; do
    rc=0
    OUT="$(cd "$WS" && LOOM_2AM_REPLAY=admit-v1 LOOM_ROLE="$role" CODEX_HOME="$REPLAY_PROFILE" \
        "$REAL_BIN" codex-hooks verify --codex-home "$REPLAY_PROFILE" --workspace "$WS" \
        --allow-sealed --cwd "$WS" --json 2>/dev/null)" || rc=$?
    check "$role verifier refuses recorded trust without the replay boundary" rc_is 78
    check "$role verifier reports an unready verdict" jq -e '.ready == false and .bypassHookTrust == false' <<< "$OUT"

    replay_spawn "$role" "$REAL_BIN"
    check "$role replay with recorded trust and no boundary refuses" rc_is 78
    check "$role replay refusal makes zero CLI calls" no_replay_calls

    replay_spawn "$role" "$OLD"
    check "$role replay with an older verifier refuses" rc_is 78
    check "$role replay with an older verifier makes zero CLI calls" no_replay_calls

    replay_spawn "$role" "$UNSEALED_VERIFIER"
    check "$role replay with a ready but unsealed verdict refuses" rc_is 78
    check "$role replay with an unsealed verdict makes zero CLI calls" no_replay_calls

    replay_spawn "$role" "$REPLAY_VERIFIER"
    check "$role replay with a sealed verdict proceeds" rc_is 0
    check "$role replay invokes only Codex exec" one_replay_exec
    check "$role replay retains the reserved profile" replay_arg "$REPLAY_PROFILE"
    check "$role replay retains the pinned model" replay_arg fixture-model
    check "$role replay passes the hook waiver" replay_arg --dangerously-bypass-hook-trust
    check "$role replay disables plugins" replay_arg features.plugins=false

    REPLAY_NO_CAPTURE="" replay_spawn "$role" "$REPLAY_VERIFIER"
    check "$role captured replay proceeds with a sealed verdict" rc_is 0
    check "$role captured replay invokes only the packaged Codex exec" one_replay_exec
    check "$role captured replay retains the hook waiver" replay_arg --dangerously-bypass-hook-trust
    check "$role captured replay runs the packaged terminal classifier" has "category=SUCCESS exit_code=0 model=fixture-model"

    replay_spawn "$role" "$REPLAY_VERIFIER" --help
    check "$role replay with an option-shaped prompt proceeds" rc_is 0
    check "$role replay still invokes only the packaged Codex exec" one_replay_exec
    check "$role replay passes --help as a literal positional prompt" literal_replay_prompt --help

    mkdir -p "$WS/.loom-project/roles/minimal"
    printf '%s\n' 'checkout role template' > "$WS/.loom-project/roles/minimal/$role.md"
    multiline_prompt=$'first line\nsecond line\n\n'
    LOOM_PROMPT_PROFILE=minimal replay_spawn "$role" "$REPLAY_VERIFIER" "$multiline_prompt"
    check "$role minimal replay accepts a multiline prompt" rc_is 0
    check "$role minimal replay preserves trailing newlines" literal_replay_prompt "$multiline_prompt"

    role_prompt="/loom:$role 17"
    LOOM_PROMPT_PROFILE=minimal replay_spawn "$role" "$REPLAY_VERIFIER" "$role_prompt"
    check "$role minimal replay accepts a role invocation" rc_is 0
    check "$role minimal replay passes the role invocation literally" literal_replay_prompt "$role_prompt"

    mv "$REPLAY_BUNDLE/bin/codex" "$REPLAY_BUNDLE/bin/codex.disabled"
    replay_spawn "$role" "$REPLAY_VERIFIER"
    check "$role replay refuses a missing packaged executable" rc_is 78
    check "$role replay does not fall back to the host CLI" no_replay_calls
    mv "$REPLAY_BUNDLE/bin/codex.disabled" "$REPLAY_BUNDLE/bin/codex"
done

# The real bridge calls both packaged guards. A consumer project can declare
# unrestricted policies in either of the usual workspace policy locations;
# the sealed Judge hook must still enforce the protected role declaration.
mkdir -p "$WS/.loom-project/roles" "$WS/.loom/roles" "$WS/fixture-home/.ssh"
for dir in "$WS/.loom-project/roles" "$WS/.loom/roles"; do
    printf '%s\n' '{"toolPolicy":{"allowedCapabilities":["*"]}}' > "$dir/judge.json"
done
replay_guard() {
    local tool="$1" input="$2"
    rc=0
    OUT="$(cd "$WS" && jq -nc --arg tool "$tool" --arg cwd "$WS" --argjson input "$input" \
        '{hook_event_name:"PreToolUse",session_id:"fixture",transcript_path:null,turn_id:"fixture",tool_use_id:"fixture",model:"fixture",permission_mode:"default",agent_id:"fixture",agent_type:"primary",cwd:$cwd,tool_name:$tool,tool_input:$input}' \
        | env LOOM_ROLE=judge LOOM_DAEMON_SELF_BIN="$REAL_BIN" LOOM_GUARD_READONLY_FASTPATH=0 \
            HOME="$WS/fixture-home" bash "$REPLAY_BUNDLE/hooks/guard-codex-bridge.sh" --project-root "$WS" --replay-protected)" || rc=$?
}
replay_role_deny() {
    jq -e --arg policy "$REPLAY_BUNDLE/hooks/../roles/judge.json" \
        '.hookSpecificOutput | .permissionDecision == "deny" and (.permissionDecisionReason | contains("BLOCKED [role-tool-policy]") and contains($policy))' <<< "$OUT"
}
replay_guard shell '{"command":["bash","-lc","gh secret list"]}'
check "sealed Judge command guard enforces its bundled policy despite workspace overrides" replay_role_deny
replay_guard write_file "$(jq -nc --arg path "$WS/fixture-home/.ssh/authorized_keys" '{file_path:$path}')"
check "sealed Judge file guard enforces its bundled policy despite workspace overrides" replay_role_deny

echo ""
echo "Tests run: $TESTS_RUN, failed: $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]]
