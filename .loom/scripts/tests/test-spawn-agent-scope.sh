#!/usr/bin/env bash
# Tests the per-launch containment scope lib/agent-scope.sh puts the tier-3
# launcher (including Antigravity) and bare-metal Codex in (#16272): the
# systemd-run argv each one execs the CLI behind, and every
# fallback. The Claude side of the same helper — the refactor that moved
# spawn-claude.sh's own scope block into it — is covered where it always was:
# test-spawn-claude.sh (quota, naming, three-way probe),
# test-spawn-claude-memory-max.sh and test-spawn-claude-oom-policy.sh.
#
# Hermetic: stub systemd-run / loom-daemon / codex under a temp
# PATH, with LOOM_SYSTEMD_FORCE=1 taking the "systemd host" branch on any
# platform (lib/systemd-user.sh's test seam). The unnamed fallback uses the
# built daemon for its MemoryMax decision. No real scope is ever made.
# Pattern: test-spawn-claude-memory-max.sh.
set -uo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PASS=0
FAIL=0
ok() { PASS=$((PASS + 1)); echo "  ok: $1"; }
bad() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

# Never inherit the runner's own cgroup: a suite run from inside a loom-agent
# scope would otherwise take the nested path everywhere.
export LOOM_AGENT_SCOPE_CGROUP_FILE=/dev/null
WS="$T/ws"
git init -q "$WS"
mkdir -p "$WS/.loom" "$WS/src" "$T/bin"
echo '{"runtimes":{"containment":{"enabled":false}},"autonomous":{"agentMemoryMax":192}}' >"$WS/.loom/config.json"
ln -s "$SCRIPTS_DIR" "$WS/.loom/scripts"

source "$SCRIPTS_DIR/tests/lib/require-daemon-bin.sh"
loom_test_require_daemon_bin --self-only "$SCRIPTS_DIR" ram-scope-limit runtime-launch-env spawn-worker
# agent-deadline supervises through /proc and prctl, so it is Linux-only.
if [[ "$(uname -s)" == Linux ]]; then
    loom_test_require_daemon_bin --self-only "$SCRIPTS_DIR" agent-deadline
fi

SYSTEMD_RUN_LOG="$T/systemd-run.log"
DAEMON_LOG="$T/daemon.log"

# Stub systemd-run: records its argv, then either fails on request (a host
# that rejects the probe / the slice) or execs its command like the real
# `--scope` does — in place, same pid, same process group.
export SYSTEMD_RUN_LOG
export CODEX_SCOPE_LOG="$T/codex-scope.log"
cat >"$T/bin/systemd-run" <<'STUB'
#!/usr/bin/env bash
if [[ "$*" == "--expand-environment=no --version" ]]; then
    [[ "${STUB_OLD_SYSTEMD:-0}" == 0 ]]
    exit $?
fi
echo "$*" >>"$SYSTEMD_RUN_LOG"
if [[ "${STUB_REQUIRE_BUS:-0}" == 1 && "${DBUS_SESSION_BUS_ADDRESS:-}" != unix:path=/fixture/bus ]]; then
    echo "Failed to connect to bus" >&2
    exit 1
fi
expand=1
description=
unit=
while [[ $# -gt 0 && "$1" != "--" ]]; do
    case "$1" in
        --description=*) description="${1#--description=}" ;;
        --expand-environment=no)
            [[ "${STUB_OLD_SYSTEMD:-0}" == 0 ]] || exit 1
            expand=0 ;;
        --unit=*) unit=${1#--unit=}; [[ "${STUB_REJECT_UNIT:-0}" == 0 ]] || exit 1 ;;
        --slice=*) [[ "${STUB_REJECT_SLICE:-0}" == 0 ]] || exit 1 ;;
    esac
    shift
done
shift
if [[ "${STUB_FAIL_PROBES:-}" == 1 && "$1" == true ]]; then exit 1; fi
# Model systemd-run's own executable lookup failure before it execs.
target="$1"
if [[ "$target" != */* ]]; then
    target="$(type -P -- "$target")" || exit 1
fi
[[ -f "$target" && -x "$target" ]] || exit 1
# Model v258's default for the one variable used by the literal-argv case.
args=("$@")
if [[ "${STUB_OLD_SYSTEMD:-0}" == 0 && "$expand" == 1 ]]; then
    ref='${SCOPE_EXAMPLE}'
    args=("${args[@]//"$ref"/${SCOPE_EXAMPLE:-}}")
fi
export STUB_SCOPE_DESCRIPTION="$description"
# The optional cgroup fixture follows the exec'd process into its assigned
# unit, without changing the invoking process or its throwaway probes.
if [[ -n "${STUB_SCOPE_CGROUP_DIR:-}" && "$1" != true ]]; then
    actual_unit="${unit:-run-$$.scope}"
    export LOOM_AGENT_SCOPE_CGROUP_FILE="$STUB_SCOPE_CGROUP_DIR/$actual_unit.cgroup"
    printf '0::/app.slice/%s\n' "$actual_unit" >"$LOOM_AGENT_SCOPE_CGROUP_FILE"
    printf 'Description=%s\n' "$description" >"$STUB_SCOPE_CGROUP_DIR/$actual_unit.description"
fi
# Measure both streams crossing a probe's cgroup boundary.
if [[ -n "${STUB_PROBE_IO:-}" && "$unit" == loom-agent-probe-* && "$1" != true ]]; then
    "${args[@]}" >"$STUB_PROBE_IO.out" 2>"$STUB_PROBE_IO.err"
    rc=$?
    wc -c <"$STUB_PROBE_IO.out" >>"$STUB_PROBE_IO"
    wc -c <"$STUB_PROBE_IO.err" >>"$STUB_PROBE_IO"
    cat "$STUB_PROBE_IO.out"
    cat "$STUB_PROBE_IO.err" >&2
    exit "$rc"
fi
exec "${args[@]}"
STUB
cat >"$T/bin/systemctl" <<'STUB'
#!/usr/bin/env bash
if [[ "$1 $2 $3 $4" == "--user show --property=CPUQuotaPerSecUSec --value" ]]; then
    [[ "${STUB_PARENT_CPU_QUOTA:-infinity}" == fail ]] && exit 1
    echo "${STUB_PARENT_CPU_QUOTA:-infinity}"; exit 0
fi
if [[ "$1 $2 $3" == "--user set-property --runtime" ]]; then
    # Like real systemd: RuntimeMaxSec is refused on a running scope, and one
    # refused property fails the whole call.
    [[ "$*" == *RuntimeMaxSec=* ]] && exit 1
    echo "$*" >>"${SET_PROPERTY_LOG:-/dev/null}"; exit 0
fi
[[ $# == 5 && "$1 $2 $3 $4" == "--user show --property=Description --" ]] || exit 1
cat "$STUB_SCOPE_CGROUP_DIR/$5.description"
STUB
# Stub daemon: answers ram-scope-limit per STUB_MEM_RC / STUB_MEM_OUT and
# records its argv; every other subcommand succeeds silently.
cat >"$T/bin/loom-daemon" <<STUB
#!/usr/bin/env bash
if [[ "\$1" == "--version" ]]; then echo "loom-daemon 0.0.0-test"; exit 0; fi
echo "\$*" >>"$DAEMON_LOG"
case "\$1" in
    agent-resume|codex-sandbox-noop) echo "\$1 scope=\${STUB_SCOPE_DESCRIPTION:-unscoped}" >>"$CODEX_SCOPE_LOG" ;;
esac
if [[ "\$1" == agent-deadline ]]; then
    echo "\$*" >>"\${DEADLINE_LOG:-/dev/null}"
    exit "\${STUB_DEADLINE_RC:-0}"
fi
if [[ "\$1" == tasks-scope-limit ]]; then
    [[ -n "\${STUB_TASKS_OUT:-}" ]] && echo "\$STUB_TASKS_OUT"
    exit 0
fi
if [[ "\$1" == ram-scope-limit ]]; then
    [[ -n "\${STUB_MEM_OUT:-}" ]] && echo "\$STUB_MEM_OUT"
    exit "\${STUB_MEM_RC:-0}"
fi
if [[ "\${STUB_REPLAY_SEALED:-0}" == 1 && "\$1 \$2" == "codex-hooks verify" && " \$* " == *" --allow-sealed "* ]]; then
    echo '{"ready":true,"bypassHookTrust":true}'
    exit 0
fi
if [[ "\$1" == session-exec && "\$2" == posture ]]; then
    echo "mode=container sandbox=danger-full-access gh=skip"
fi
if [[ "\$1" == session-exec && "\$2" == capture-codex && "\$3" != --help ]]; then
    echo "monitor scope=\${STUB_SCOPE_DESCRIPTION:-unscoped}" >>"$CODEX_SCOPE_LOG"
    while [[ \$# -gt 0 && "\$1" != -- ]]; do shift; done
    shift || exit 1
    exec "\$@"
fi
exit 0
STUB
# Fake tier-3 CLI: proves it ran, and whether the unit name leaked to it.
cat >"$T/bin/fake-cli" <<'MOCK'
#!/usr/bin/env bash
[[ -z "${LOOM_GENERIC_SCOPE_WORKSPACE+x}" ]] || { echo "scope workspace leaked to CLI"; exit 1; }
echo "fake-cli ran scope-unit=${LOOM_AGENT_SCOPE_UNIT:-unset}"
printf 'arg=<%s>\n' "$@"
printf 'unit description=<%s>\n' "${STUB_SCOPE_DESCRIPTION:-}"
if [[ -n "${STUB_SCOPE_CGROUP_DIR:-}" ]]; then
    printf 'aider cgroup=%s\n' "$(cat "$LOOM_AGENT_SCOPE_CGROUP_FILE")"
fi
MOCK
cat >"$T/bin/opencode" <<'MOCK'
#!/usr/bin/env bash
if [[ "$1" == --version ]]; then echo 1.18.31; exit 0; fi
cat >/dev/null
echo "opencode ran"
if [[ -n "${STUB_SCOPE_CGROUP_DIR:-}" ]]; then
    printf 'opencode cgroup=%s\n' "$(cat "$LOOM_AGENT_SCOPE_CGROUP_FILE")"
fi
MOCK
# Fake codex (test-spawn-codex-sandbox-noop.sh's): final message on stdout,
# exit \$MOCK_RC.
cat >"$T/bin/codex" <<'MOCK'
#!/usr/bin/env bash
cat >/dev/null
echo "codex scope=${STUB_SCOPE_DESCRIPTION:-unscoped}" >>"$CODEX_SCOPE_LOG"
echo "codex-sub $1 $2" >>"$CODEX_SCOPE_LOG"
case "$1 $2" in
    "login status")
        if [[ -n "${STUB_PROBE_IO:-}" ]]; then
            head -c 131072 /dev/zero | tr '\000' x >&2
            echo >&2
        fi
        echo "Logged in using ChatGPT" >&2
        exit 0 ;;
    "debug models")
        printf '{"models":[{"description":"'
        if [[ -n "${STUB_PROBE_IO:-}" ]]; then
            head -c 1100000 /dev/zero | tr '\000' x
        fi
        echo '","slug":"gpt-test"}]}'
        exit 0 ;;
esac
printf 'codex argv %s\n' "$*" >>"$CODEX_SCOPE_LOG"
echo "final message"
exit "${MOCK_RC:-0}"
MOCK
# Record only tools touching the temporary Codex transcript. Their first
# data write and their largest allocations must be charged to this step.
for tool in tee grep tail; do
    real_tool="$(type -P "$tool")"
    cat >"$T/bin/$tool" <<STUB
#!/usr/bin/env bash
case "\${!#}" in
    */loom-spawn-codex.*) echo "$tool scope=\${STUB_SCOPE_DESCRIPTION:-unscoped}" >>"$CODEX_SCOPE_LOG" ;;
esac
exec "$real_tool" "\$@"
STUB
done
chmod +x "$T/bin/"*

SCRUB=(-u LOOM_AGENT_SCOPE -u LOOM_AGENT_SCOPE_UNIT -u LOOM_SWEEP_MEMORY_MAX -u LOOM_SYSTEMD_FORCE
    -u LOOM_PROJECT_ROOT -u LOOM_GENERIC_SCOPE_HOME -u LOOM_GENERIC_SCOPE_WORKSPACE -u XDG_RUNTIME_DIR -u DBUS_SESSION_BUS_ADDRESS)
reset_logs() { : >"$SYSTEMD_RUN_LOG"; : >"$CODEX_SCOPE_LOG"; : >"$DAEMON_LOG"; }
calls() { wc -l <"$SYSTEMD_RUN_LOG" | tr -d ' '; }
last_call() { tail -n1 "$SYSTEMD_RUN_LOG"; }

# generic_headless / generic_interactive [ENV=VALUE ...] -> the launcher's
# combined output. Drives spawn-generic.sh directly: spawn-generic-launch.sh
# only resolves the manifest defaults ahead of it (test-spawn-generic-launch.sh).
generic_headless() (
    reset_logs
    cd "$WS/src" || exit 1
    env -u WORKSPACE -u LOOM_WORKSPACE -u LOOM_DAEMON_WORKSPACE "${SCRUB[@]}" \
        LOOM_DAEMON_SELF_BIN="$T/bin/loom-daemon" LOOM_DAEMON_BIN="$T/bin/loom-daemon" "$@" LOOM_GENERIC_RUNTIME_NAME=aider \
        LOOM_GENERIC_CLI_BIN="${GENERIC_CLI_BIN:-fake-cli}" LOOM_GENERIC_PROMPT_FLAG=--message LOOM_SWEEP_NICE=0 \
        PATH="$T/bin:$PATH" \
        "$SCRIPTS_DIR/spawn-generic.sh" -p "${GENERIC_PROMPT:-hi}" 2>&1
)
generic_interactive() {
    reset_logs
    env "${SCRUB[@]}" "$@" WORKSPACE="$WS" LOOM_GENERIC_RUNTIME_NAME=aider \
        LOOM_GENERIC_CLI_BIN="${GENERIC_CLI_BIN:-fake-cli}" LOOM_SWEEP_NICE=0 \
        LOOM_DAEMON_SELF_BIN="$T/bin/loom-daemon" LOOM_DAEMON_BIN="$T/bin/loom-daemon" PATH="$T/bin:$PATH" \
        "$SCRIPTS_DIR/spawn-generic.sh" --version 2>&1
}

echo "spawn-generic: per-launch containment scope (#16272)"
OUT="$(generic_headless WORKSPACE="$WS" STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_SYSTEMD_FORCE=1)"
FINAL="$(last_call)"
if [[ "$FINAL" == *"-p OOMPolicy=continue"* && "$FINAL" == *"-p MemoryMax=4096M"* \
        && "$FINAL" == *"--unit=loom-agent-"* && "$FINAL" != *"probe"* \
        && "$FINAL" == *"--slice=loom-agents.slice"* && "$FINAL" == *"-- env -- fake-cli --message hi" ]]; then
    ok "headless: the CLI is exec'd behind systemd-run --user --scope, named, in loom-agents.slice, with MemoryMax + OOMPolicy=continue"
else bad "headless wrap: $FINAL"; fi
if [[ "$OUT" == *"fake-cli ran"* ]]; then ok "headless: the CLI still runs"; else bad "headless: the CLI still runs: $OUT"; fi
if [[ "$(calls)" == "3" && "$(head -n1 "$SYSTEMD_RUN_LOG")" == *"-p MemorySwapMax=0 -- true" \
        && "$(sed -n 2p "$SYSTEMD_RUN_LOG")" == *"--unit=loom-agent-probe-"*"-- true" ]]; then
    ok "a MemorySwapMax=0 probe (#16271), then a throwaway probe scope (-- true) under the loom-agent-probe- name, precede the real one"
else bad "probe shape: $(cat "$SYSTEMD_RUN_LOG")"; fi
if [[ "$OUT" == *"spawn-generic(aider): scope enforced via systemd --user scope unit=loom-agent-"* ]]; then
    ok "the outcome is logged under the launcher's name"
else bad "outcome log: $OUT"; fi
if grep -q -- "ram-scope-limit --workspace $WS --probe" "$DAEMON_LOG"; then
    ok "MemoryMax comes from loom-daemon ram-scope-limit, asked for this workspace"
else bad "ram-scope-limit call: $(cat "$DAEMON_LOG")"; fi

# Only the self pin names the launching daemon; LOOM_DAEMON_BIN is a decoy that
# answers ram-scope-limit with nothing (a project fixture CLI). The memory
# policy must come from the pinned executable (#16311).
mkdir -p "$T/decoy"
printf '#!/usr/bin/env bash\nexit 0\n' >"$T/decoy/loom-daemon"
chmod +x "$T/decoy/loom-daemon"
OUT="$(generic_headless WORKSPACE="$WS" STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_SYSTEMD_FORCE=1 \
    LOOM_DAEMON_SELF_BIN="$T/bin/loom-daemon" LOOM_DAEMON_BIN="$T/decoy/loom-daemon")"
if [[ "$(last_call)" == *"-p MemoryMax=4096M"* ]]; then
    ok "MemoryMax is resolved by the self-pinned daemon, not a different LOOM_DAEMON_BIN"
else bad "self pin ignored: $(last_call)"; fi

# The caller's cwd may be below the directory containing .loom/config.json.
OUT="$(generic_headless LOOM_DAEMON_SELF_BIN="$LOOM_DAEMON_SELF_BIN" LOOM_DAEMON_BIN="$LOOM_DAEMON_SELF_BIN" LOOM_SYSTEMD_FORCE=1)"
if [[ "$(last_call)" == *"-p MemoryMax=192M "* && "$OUT" == *"fake-cli ran"* ]]; then
    ok "a launch from src/ without a workspace override uses the repository's 192 MiB ceiling"
else bad "subdirectory launch: $(last_call) / $OUT"; fi

# The project supplies both the Aider manifest and its scope policy. A second
# repository with its limit disabled makes a wrong project visible on the final exec.
OTHER_WS="$T/other-workspace"
git init -q "$OTHER_WS"
mkdir -p "$OTHER_WS/.loom"
echo '{"autonomous":{"agentMemoryMax":"off"}}' >"$OTHER_WS/.loom/config.json"
mkdir -p "$T/outside" "$WS/.loom/runtimes" "$T/caller-home"
cat >"$WS/.loom/runtimes/aider.json" <<'JSON'
{"runtime":"aider","capabilities":{},"launch":{"cliBin":"fake-cli","promptFlag":"--message"}}
JSON
assert_project_scope() {
    local label="$1" cwd="$2" out
    shift 2
    reset_logs
    if out="$(cd "$cwd" && env -i HOME="$T/caller-home" PATH="$T/bin:$PATH" LOOM_AGENT_SCOPE_CGROUP_FILE=/dev/null \
        LOOM_DAEMON_SELF_BIN="$LOOM_DAEMON_SELF_BIN" LOOM_DAEMON_BIN="$LOOM_DAEMON_SELF_BIN" \
        SYSTEMD_RUN_LOG="$SYSTEMD_RUN_LOG" LOOM_SYSTEMD_FORCE=1 LOOM_SWEEP_NICE=0 "$@" -p hi 2>&1)" \
            && [[ "$(last_call)" == *"-p MemoryMax=192M "*"-- env -- fake-cli --message hi" \
            && "$out" == *"fake-cli ran"* ]]; then
        ok "$label"
    else bad "$label: $(last_call) / $out"; fi
}
assert_project_scope "Aider uses the explicit project's manifest and 192 MiB ceiling from outside Git" \
    "$T/outside" LOOM_PROJECT_ROOT="$WS" "$SCRIPTS_DIR/spawn-aider.sh"
assert_project_scope "spawn-worker uses the Aider manifest project's ceiling despite an inherited WORKSPACE" \
    "$WS/src" LOOM_RUNTIME=aider LOOM_WORKSPACE="$WS" WORKSPACE="$OTHER_WS" "$SCRIPTS_DIR/spawn-worker.sh"
# A linked worktree has the tracked policy, but only the primary
# checkout has the host-local override and the repository's peak-history key.
LINKED="$T/linked-wt"
mkdir -p "$WS/.loom-local" "$T/daemon-ws"
printf '%s\n' '{"runtimes":{"containment":{"enabled":false}},"autonomous":{"agentMemoryMax":768}}' >"$WS/.loom/config.json"
printf '%s\n' '{"autonomous":{"agentMemoryMax":192}}' >"$WS/.loom-local/local.json"
git -C "$WS" add .loom/config.json .loom/runtimes/aider.json || exit 1
git -C "$WS" -c user.name=t -c user.email=t@t commit -q -m init || exit 1
git -C "$WS" worktree add -q "$LINKED" -b linked-wt || exit 1
mkdir -p "$LINKED/src"
ln -s "$SCRIPTS_DIR" "$LINKED/.loom/scripts"
assert_project_scope "a linked worktree launch reads the owning checkout's 192 MiB ceiling" \
    "$LINKED/src" LOOM_RUNTIME=aider "$SCRIPTS_DIR/spawn-worker.sh"

# Exercise the real dispatch for all three launch paths with an explicit
# primary or worktree workspace. Under auto, only the primary repo key has
# a recorded 128 MiB peak. OpenCode must use the limit for qualification too.
printf '%s\n' '{"repos":{"ws":[134217728]}}' >"$T/linked-peaks.json"
for memory_max in 192 auto; do
    printf '{"autonomous":{"agentMemoryMax":"%s","agentMemoryMaxPct":200,"agentMemoryMaxMinMb":128}}\n' "$memory_max" >"$WS/.loom-local/local.json"
    expected_mb=192
    [[ "$memory_max" != auto ]] || expected_mb=256
    for checkout in "$WS" "$LINKED"; do
        for runtime in aider codex opencode; do
            # Native systemd scopes are Linux-only; the shell scopes have
            # a portable manager fixture.
            [[ "$runtime" != opencode || "$(uname -s)" == Linux ]] || continue
            reset_logs
            rc=0
            OUT="$(cd "$checkout/src" && env -i HOME="$T/caller-home" PATH="$T/bin:$PATH" \
                LOOM_WORKSPACE="$checkout" LOOM_DAEMON_WORKSPACE="$T/daemon-ws" LOOM_RAM_PEAKS_PATH="$T/linked-peaks.json" \
                LOOM_DAEMON_SELF_BIN="$LOOM_DAEMON_SELF_BIN" LOOM_DAEMON_BIN="$LOOM_DAEMON_SELF_BIN" \
                LOOM_AGENT_SCOPE_CGROUP_FILE=/dev/null LOOM_SYSTEMD_FORCE=1 LOOM_SWEEP_NICE=0 \
                LOOM_SPAWN_NO_EXPORT=1 LOOM_CODEX_NO_CAPTURE=1 LOOM_NATIVE_CONTAINERIZED=0 LOOM_SHARED_API_KEYS_DIR= \
                SYSTEMD_RUN_LOG="$SYSTEMD_RUN_LOG" CODEX_SCOPE_LOG="$CODEX_SCOPE_LOG" \
                LOOM_RUNTIME="$runtime" "$SCRIPTS_DIR/spawn-worker.sh" -p hi 2>&1)" || rc=$?
            real_calls="$(grep -v -- ' -- true$' "$SYSTEMD_RUN_LOG" || true)"
            expected_calls=1
            case "$runtime" in
                aider) marker='fake-cli ran' ;;
                codex) marker='final message' ;;
                opencode) marker='opencode ran'; expected_calls=2 ;;
            esac
            if [[ "$rc" == 0 && "$OUT" == *"$marker"* && "$(wc -l <<<"$real_calls" | tr -d ' ')" == "$expected_calls" ]] \
                && ! grep -vF -- "MemoryMax=${expected_mb}M " <<<"$real_calls" >/dev/null; then
                ok "$runtime in $(basename "$checkout") uses the owning repo's ${expected_mb} MiB ceiling (mode $memory_max)"
            else bad "$runtime in $(basename "$checkout") mode $memory_max: rc=$rc / $real_calls / $OUT"; fi
        done
    done
done
printf '%s\n' '{"autonomous":{"agentMemoryMax":192}}' >"$WS/.loom-local/local.json"

# A real Claude launcher requests a sweep-wide CPU, memory and deadline
# budget. Its fixture CLI launches child workers through spawn-worker.
# The manager fixture places the parent in either a named or assigned unit;
# both children must execute in that exact cgroup, without requesting a sibling.
mkdir -p "$T/cgroups"
cat >"$T/bin/claude" <<'MOCK'
#!/usr/bin/env bash
set -e
# The launcher probes --help before its final dispatch.
[[ "$1" != --help && "$1" != --version ]] || exit 0
printf 'parent cgroup=%s\n' "$(cat "$LOOM_AGENT_SCOPE_CGROUP_FILE")"
LOOM_RUNTIME=aider "$TEST_SCRIPTS/spawn-worker.sh" -p hi
if [[ "$(uname -s)" == Linux ]]; then
    LOOM_RUNTIME=opencode "$TEST_SCRIPTS/spawn-worker.sh" -p hi
fi
MOCK
chmod +x "$T/bin/claude"
for reject_unit in 0 1; do
    reset_logs
    rc=0
    OUT="$(cd "$WS" && env -i HOME="$T/caller-home" PATH="$T/bin:$PATH" \
        LOOM_WORKSPACE="$WS" LOOM_DAEMON_SELF_BIN="$LOOM_DAEMON_SELF_BIN" LOOM_DAEMON_BIN="$LOOM_DAEMON_SELF_BIN" \
        LOOM_AGENT_SCOPE_CGROUP_FILE=/dev/null STUB_SCOPE_CGROUP_DIR="$T/cgroups" STUB_REJECT_UNIT="$reject_unit" \
        LOOM_SYSTEMD_FORCE=1 LOOM_SWEEP_NICE=0 LOOM_SWEEP_RESERVED_CORES=99999 LOOM_SWEEP_SHARED_CPU_BUDGET=0 \
        LOOM_SWEEP_WALLCLOCK_CEILING_SECS=120 LOOM_SPAWN_NO_EXPORT=1 CLAUDE_CODE_OAUTH_TOKEN=fake-caller-token \
        LOOM_NATIVE_CONTAINERIZED=0 LOOM_SHARED_API_KEYS_DIR= SYSTEMD_RUN_LOG="$SYSTEMD_RUN_LOG" \
        TEST_SCRIPTS="$SCRIPTS_DIR" "$SCRIPTS_DIR/spawn-claude.sh" -p hi 2>&1)" || rc=$?
    parent_cgroup="$(sed -n 's/^parent cgroup=//p' <<<"$OUT")"
    real_calls="$(grep -v -- ' -- true$' "$SYSTEMD_RUN_LOG" || true)"
    if [[ "$rc" == 0 && -n "$parent_cgroup" && "$OUT" == *"aider cgroup=$parent_cgroup"* \
        && "$real_calls" == *"CPUQuota=100%"* && "$real_calls" == *"RuntimeMaxSec=120"* \
        && "$real_calls" == *"MemoryMax=192M"* && "$(wc -l <<<"$real_calls" | tr -d ' ')" == 1 ]] \
        && { [[ "$(uname -s)" != Linux ]] || [[ "$OUT" == *"opencode cgroup=$parent_cgroup"* ]]; }; then
        ok "nested workers share the parent's CPU, memory and deadline budget (reject_unit=$reject_unit)"
    else bad "nested workers (reject_unit=$reject_unit): rc=$rc / $real_calls / $OUT"; fi
done

# A non-Claude parent (generic/Codex/native) supplies only a memory scope.
# A Claude child inside it must still get its CPU and task limits, applied to
# that scope, with the parent's MemoryMax left in place. A running scope
# refuses RuntimeMaxSec (the systemctl stub refuses it as systemd does), so
# the wall-clock ceiling becomes an agent-deadline prefix around Claude's tree.
printf '0::/app.slice/loom-agent-1-2.scope\n' >"$T/cgroups/generic-parent.cgroup"
DEADLINE_LOG="$T/deadline.log"
# nested_claude_wrap <parent CPU quota> [ENV=VALUE ...] -- <-p props...>
# -> rc, outcome and the wrap on stdout, the helper's log lines after them.
nested_claude_wrap() {
    local quota="$1"; shift
    local envs=()
    while [[ "$1" != -- ]]; do envs+=("$1"); shift; done
    shift
    : >"$T/set-property.log"; : >"$DEADLINE_LOG"
    ( cd "$WS" && export LOOM_SYSTEMD_FORCE=1 STUB_MEM_OUT=192 STUB_MEM_RC=0 SET_PROPERTY_LOG="$T/set-property.log" \
        STUB_PARENT_CPU_QUOTA="$quota" LOOM_AGENT_SCOPE_CGROUP_FILE="$T/cgroups/generic-parent.cgroup" \
        LOOM_DAEMON_SELF_BIN="$T/bin/loom-daemon" STUB_TASKS_OUT=4096 DEADLINE_LOG="$DEADLINE_LOG" \
        PATH="$T/bin:$PATH" ${envs[@]+"${envs[@]}"}
      log_info() { echo "INFO: $*" >&2; }; log_warn() { echo "WARN: $*" >&2; }; log_error() { echo "ERROR: $*" >&2; }
      source "$SCRIPTS_DIR/lib/agent-scope.sh"
      rc=0; loom_agent_scope_wrap spawn-claude "" "$WS" --claude-limits "$@" || rc=$?
      echo "rc=$rc outcome=$LOOM_AGENT_SCOPE_OUTCOME wrap=${LOOM_AGENT_SCOPE_WRAP[*]:-}" ) 2>&1
}
DEADLINE_WRAP="$T/bin/loom-daemon agent-deadline --secs 120 --grace-secs 90 --"
OUT="$(nested_claude_wrap infinity -- -p CPUQuota=100% -p RuntimeMaxSec=120)"
if [[ "$OUT" == *"rc=0 outcome=nested wrap=$DEADLINE_WRAP"* && "$OUT" != *"NOT bounded"* \
    && "$(cat "$T/set-property.log")" == *"loom-agent-1-2.scope CPUQuota=100% TasksMax=4096" ]] \
    && ! grep -q RuntimeMaxSec "$T/set-property.log"; then
    ok "Claude inside a memory-only parent applies its CPU and task limits to it and gets a 120s whole-tree deadline with 90s grace"
else bad "non-Claude parent with a ceiling: $OUT / $(cat "$T/set-property.log")"; fi
OUT="$(nested_claude_wrap 100% -- -p CPUQuota=100% -p RuntimeMaxSec=120)"
if [[ "$OUT" == *"rc=0 outcome=nested wrap=$DEADLINE_WRAP"* && ! -s "$T/set-property.log" ]]; then
    ok "a parent scope that already has a CPUQuota is left alone, and the child still gets its own deadline"
else bad "claude parent: $OUT / $(cat "$T/set-property.log")"; fi
OUT="$(nested_claude_wrap infinity -- -p CPUQuota=100%)"
if [[ "$OUT" == *"rc=0 outcome=nested wrap=" \
    && "$(cat "$T/set-property.log")" == *"CPUQuota=100% TasksMax=4096" ]] \
    && [[ ! -s "$DEADLINE_LOG" ]]; then
    ok "with no wall-clock ceiling a nested Claude gets no deadline wrapper"
else bad "no ceiling: $OUT / $(cat "$DEADLINE_LOG")"; fi
OUT="$(nested_claude_wrap infinity LOOM_AGENT_SCOPE_DEADLINE_GRACE_SECS=5 -- -p CPUQuota=100% -p RuntimeMaxSec=0120)"
if [[ "$OUT" == *"wrap=$T/bin/loom-daemon agent-deadline --secs 120 --grace-secs 5 --"* ]]; then
    ok "the deadline's grace period and a zero-padded ceiling are passed to agent-deadline as numbers"
else bad "grace override: $OUT"; fi
OUT="$(nested_claude_wrap infinity STUB_DEADLINE_RC=2 -- -p CPUQuota=100% -p RuntimeMaxSec=120)"
if [[ "$OUT" == *"rc=1 outcome=nested wrap="* && "$OUT" != *"wrap=$T"* && "$OUT" == *"ERROR: spawn-claude: refusing to launch"* ]]; then
    ok "a loom-daemon without a working agent-deadline refuses the nested launch"
else bad "agent-deadline unusable: $OUT"; fi
OUT="$(nested_claude_wrap infinity -- -p CPUQuota=100% -p RuntimeMaxSec=2h)"
if [[ "$OUT" == *"rc=1 outcome=nested"* && "$OUT" == *"ERROR: spawn-claude: refusing to launch"* ]]; then
    ok "an invalid ceiling refuses the nested launch"
else bad "invalid ceiling: $OUT"; fi
OUT="$(nested_claude_wrap fail -- -p CPUQuota=100% -p RuntimeMaxSec=120)"
if [[ "$OUT" == *"WARN: spawn-claude: could not read the CPU quota"* && "$OUT" == *"rc=0 outcome=nested wrap=$DEADLINE_WRAP"* ]]; then
    ok "an unreadable parent CPU quota is logged, and the deadline still applies"
else bad "quota read failure: $OUT"; fi

# The real launcher and the real subcommand. The stub daemon keeps answering
# the scope-limit probes; its agent-deadline is replaced by the built one.
# Linux only, like the subcommand and the nested path itself.
if [[ "$(uname -s)" != Linux ]]; then
    echo "  skip: agent-deadline is Linux-only; launcher and process-tree runs not exercised on $(uname -s)"
else
    mkdir -p "$T/cbin"
    # The fake claude reports which process supervises it.
    printf '%s\n' '#!/usr/bin/env bash' '[[ "$1" != --help && "$1" != --version ]] || exit 0' \
        'echo "claude ran under: $(tr "\0" " " </proc/$PPID/cmdline)"' >"$T/cbin/claude"
    chmod +x "$T/cbin/claude"
    nested_spawn_claude() { # <ceiling> <daemon bin>
        (cd "$WS" && env -i HOME="$T/caller-home" PATH="$T/cbin:$T/bin:$PATH" \
            LOOM_WORKSPACE="$WS" LOOM_DAEMON_SELF_BIN="$2" LOOM_DAEMON_BIN="$2" \
            LOOM_AGENT_SCOPE_CGROUP_FILE="$T/cgroups/generic-parent.cgroup" STUB_PARENT_CPU_QUOTA=infinity \
            LOOM_SYSTEMD_FORCE=1 LOOM_SWEEP_NICE=0 LOOM_SWEEP_RESERVED_CORES=99999 LOOM_SWEEP_SHARED_CPU_BUDGET=0 \
            LOOM_SWEEP_WALLCLOCK_CEILING_SECS="$1" LOOM_SPAWN_NO_EXPORT=1 CLAUDE_CODE_OAUTH_TOKEN=fake-caller-token \
            LOOM_NATIVE_CONTAINERIZED=0 LOOM_SHARED_API_KEYS_DIR= SYSTEMD_RUN_LOG="$SYSTEMD_RUN_LOG" \
            "$SCRIPTS_DIR/spawn-claude.sh" -p hi 2>&1)
    }
    rc=0; OUT="$(nested_spawn_claude 120 "$LOOM_DAEMON_SELF_BIN")" || rc=$?
    if [[ "$rc" == 0 && "$OUT" == *"claude ran under: "*"agent-deadline --secs 120 --grace-secs 90 -- "* ]]; then
        ok "spawn-claude nested with a ceiling runs Claude under agent-deadline"
    else bad "spawn-claude nested deadline: rc=$rc / $OUT"; fi
    printf '%s\n' '#!/usr/bin/env bash' '[[ "$1" != agent-deadline ]] || exit 2' \
        "exec \"$T/bin/loom-daemon\" \"\$@\"" >"$T/old-daemon"
    chmod +x "$T/old-daemon"
    rc=0; OUT="$(nested_spawn_claude 120 "$T/old-daemon")" || rc=$?
    if [[ "$rc" == 78 && "$OUT" != *"claude ran"* && "$OUT" == *"refusing to launch"* ]]; then
        ok "spawn-claude refuses (78) a nested launch whose ceiling cannot be enforced"
    else bad "spawn-claude fail closed: rc=$rc / $OUT"; fi
    rc=0; OUT="$(nested_spawn_claude 0 "$LOOM_DAEMON_SELF_BIN")" || rc=$?
    if [[ "$rc" == 0 && "$OUT" == *"claude ran"* && "$OUT" != *"claude ran under: "*agent-deadline* ]]; then
        ok "spawn-claude nested with no ceiling runs Claude without a deadline wrapper"
    else bad "spawn-claude nested without ceiling: rc=$rc / $OUT"; fi

    # Real process trees. The command starts what a tool call does: a child in
    # a process group of its own, one in a session of its own, and one whose
    # parent has already exited. None may survive; a sibling must.
    cat >"$T/tree.sh" <<'TREE'
#!/usr/bin/env bash
d="$1"
[[ "$2" != ignore ]] || trap '' TERM
set -m
sleep 300 &
echo $! >"$d/pgroup"
set +m
setsid sleep 300 &
echo $! >"$d/session"
( setsid sleep 300 & echo $! >"$d/orphan" )
: >"$d/ready"
case "$2" in
    exit7) exit 7 ;;
    usr1) kill -USR1 $$ ;;
esac
wait
TREE
    chmod +x "$T/tree.sh"
    gone() { local n=0; while ((n++ < 25)); do kill -0 "$1" 2>/dev/null || return 0; sleep 0.2; done; return 1; }
    for mode in term ignore exit7 usr1 signalled; do
        d="$T/real-$mode"; mkdir -p "$d"
        secs=2; [[ "$mode" == term || "$mode" == ignore ]] || secs=60
        sleep 300 & sibling=$!
        rc=0
        { "$LOOM_DAEMON_SELF_BIN" agent-deadline --secs "$secs" --grace-secs 1 -- "$T/tree.sh" "$d" "$mode" 2>"$d/err" &
          wrapper=$!
          if [[ "$mode" == signalled ]]; then
              n=0; while [[ ! -e "$d/ready" ]] && ((n++ < 100)); do sleep 0.1; done
              kill -TERM "$wrapper"
          fi
          wait "$wrapper" || rc=$?; } 2>/dev/null
        case "$mode" in
            term | ignore) want=124 ;;
            exit7) want=7 ;;
            usr1) want=$((128 + $(kill -l USR1))) ;;
            signalled) want=143 ;;
        esac
        left=""
        for f in pgroup session orphan; do
            pid="$(cat "$d/$f" 2>/dev/null)"
            if [[ -z "$pid" ]]; then left+=" $f(never started)"
            elif ! gone "$pid"; then left+=" $f"; kill -KILL "$pid" 2>/dev/null; fi
        done
        sibling_alive=0; kill -0 "$sibling" 2>/dev/null && sibling_alive=1
        kill "$sibling" 2>/dev/null; wait "$sibling" 2>/dev/null
        killed=0; grep -q "sending signal KILL" "$d/err" && killed=1
        want_killed=0; [[ "$mode" != ignore ]] || want_killed=1
        if [[ "$rc" == "$want" && -z "$left" && "$sibling_alive" == 1 && "$killed" == "$want_killed" ]]; then
            ok "agent-deadline ($mode): whole tree gone, sibling alive, exit $want"
        else bad "agent-deadline ($mode): rc=$rc want=$want left=$left sibling=$sibling_alive / $(cat "$d/err")"; fi
    done
fi

# A scope with an unrelated description must not be mistaken for a Loom scope.
printf '0::/app.slice/run-unrelated.scope\n' >"$T/cgroups/unrelated.cgroup"
printf 'Description=Unrelated scope\n' >"$T/cgroups/run-unrelated.scope.description"
OUT="$(generic_headless LOOM_SYSTEMD_FORCE=1 STUB_MEM_OUT=4096 STUB_MEM_RC=0 \
    LOOM_AGENT_SCOPE_CGROUP_FILE="$T/cgroups/unrelated.cgroup" STUB_SCOPE_CGROUP_DIR="$T/cgroups")"
if [[ "$(last_call)" == *"MemoryMax=4096M"* && "$OUT" == *"fake-cli ran"* ]]; then
    ok "an unrelated transient scope does not suppress the worker's own scope"
else bad "unrelated scope: $(last_call) / $OUT"; fi

assert_project_scope "the Aider adapter uses the selected manifest even when LOOM_WORKSPACE points elsewhere" \
    "$WS/src" LOOM_WORKSPACE="$OTHER_WS" "$SCRIPTS_DIR/spawn-aider.sh"
assert_project_scope "a direct generic launch prefers LOOM_WORKSPACE to the caller's WORKSPACE" \
    "$OTHER_WS" LOOM_WORKSPACE="$WS" WORKSPACE="$OTHER_WS" LOOM_GENERIC_RUNTIME_NAME=aider \
    LOOM_GENERIC_CLI_BIN=fake-cli LOOM_GENERIC_PROMPT_FLAG=--message "$SCRIPTS_DIR/spawn-generic.sh"

# The real worker selects a fixture pool key. The CLI's home is isolated,
# while the machine defaults and default peak store live in the caller's home.
# The home is made under the step's own TMPDIR, which replaces the caller's
# (#18035).
AGY_WS="$T/agy-ws"
CALLER_HOME="$T/caller-home"
MACHINE_CONFIG="$CALLER_HOME/.local/share/loom/config/defaults.json"
mkdir -p "$AGY_WS/.loom" "$T/agy-homes" "$CALLER_HOME/.local/share/loom/config" \
    "$CALLER_HOME/.loom/api-keys/gemini"
ln -s "$SCRIPTS_DIR" "$AGY_WS/.loom/scripts"
ln -s "$SCRIPTS_DIR/../hooks" "$AGY_WS/.loom/hooks"
printf '%s\n' '{"runtimes":{"containment":{"enabled":false}}}' >"$AGY_WS/.loom/config.json"
( umask 077; printf '%s\n' 'GEMINI_API_KEY=fake-agy-scope-test-key' >"$CALLER_HOME/.loom/api-keys/gemini/test.env" )
cat >"$T/bin/agy" <<'MOCK'
#!/usr/bin/env bash
[[ -r "$HOME/settings.json" && -z "${LOOM_GENERIC_SCOPE_HOME+x}" ]] || exit 1
printf 'agy home=<%s>\n' "$HOME"
MOCK
chmod +x "$T/bin/agy"
# A 128 MiB recorded peak gives a 256 MiB auto limit with a lowered floor.
printf '%s\n' '{"repos":{"agy-ws":[134217728]}}' >"$CALLER_HOME/.loom/ram-peaks.json"
for memory_max in 192 auto; do
    printf '{"autonomous":{"agentMemoryMax":"%s","agentMemoryMaxMinMb":128}}\n' "$memory_max" >"$MACHINE_CONFIG"
    expected_mb=192
    if [[ "$memory_max" == auto ]]; then expected_mb=256; fi
    reset_logs
    if OUT="$(cd "$AGY_WS" && env -i HOME="$CALLER_HOME" LOOM_AGENT_SCOPE_CGROUP_FILE=/dev/null TMPDIR="$T/agy-homes" PATH="$T/bin:$PATH" \
        LOOM_WORKSPACE="$AGY_WS" LOOM_RUNTIME=agy LOOM_DAEMON_SELF_BIN="$LOOM_DAEMON_SELF_BIN" LOOM_DAEMON_BIN="$LOOM_DAEMON_SELF_BIN" \
        SYSTEMD_RUN_LOG="$SYSTEMD_RUN_LOG" LOOM_SYSTEMD_FORCE=1 LOOM_SWEEP_NICE=0 \
        "$LOOM_DAEMON_SELF_BIN" spawn-worker -- -p hi 2>&1)" \
            && [[ "$(last_call)" == *"-p MemoryMax=${expected_mb}M "*"-- agy "* \
            && "$OUT" == *"agy home=</tmp/loom-st/"*"/loom-agy-"* ]]; then
        ok "Antigravity keeps its isolated home and applies ${expected_mb} MiB from the caller's home (mode $memory_max)"
    else bad "Antigravity mode $memory_max: $(last_call) / $OUT"; fi
done

# A prompt containing an environment reference must reach the CLI literally.
# Exercise both scope shapes and a runner too old to accept the opt-out.
for reject_slice in 0 1; do
    for old_systemd in 0 1; do
        prompt='Explain the literal ${SCOPE_EXAMPLE}.'
        OUT="$(GENERIC_PROMPT="$prompt" generic_headless SCOPE_EXAMPLE=expanded LOOM_SYSTEMD_FORCE=1 \
            STUB_REJECT_SLICE="$reject_slice" STUB_OLD_SYSTEMD="$old_systemd")"
        FINAL="$(last_call)"
        if [[ "$FINAL" == *"-- env -- fake-cli --message $prompt" && "$OUT" == *"arg=<$prompt>"* ]]; then
            ok "literal prompt delivered in scope (reject_slice=$reject_slice old_systemd=$old_systemd)"
        else bad "literal prompt (reject_slice=$reject_slice old_systemd=$old_systemd): $FINAL / $OUT"; fi
        if grep -Fxq 'unit description=<Loom agent>' <<<"$OUT"; then
            ok "scope description is fixed (reject_slice=$reject_slice old_systemd=$old_systemd)"
        else bad "scope description (reject_slice=$reject_slice old_systemd=$old_systemd): $OUT"; fi
    done
done

OUT="$(generic_interactive STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_SYSTEMD_FORCE=1)"
FINAL="$(last_call)"
if [[ "$FINAL" == *"--slice=loom-agents.slice"* && "$FINAL" == *"-- env -- fake-cli --version" && "$OUT" == *"fake-cli ran"* ]]; then
    ok "interactive: the pid-preserving exec is wrapped the same way"
else bad "interactive wrap: $FINAL"; fi

# An existing mode-0644 file must get Bash's 126 on both dispatch paths.
blocked_cli='loom-scope-test-non-executable'
printf '#!/usr/bin/env bash\nexit 0\n' >"$T/bin/$blocked_cli"
chmod 644 "$T/bin/$blocked_cli"
for launch in generic_headless generic_interactive; do
    for cli in "$blocked_cli" "$T/bin/$blocked_cli"; do
        rc=0
        OUT="$(GENERIC_CLI_BIN="$cli" "$launch" LOOM_SYSTEMD_FORCE=1)" || rc=$?
        if [[ "$rc" == 126 && "$(calls)" == 0 ]]; then
            ok "$launch: $cli preserves exit 126"
        else bad "$launch: $cli returned $rc with $(calls) scope calls: $OUT"; fi
    done
done
rc=0
OUT="$(GENERIC_CLI_BIN=loom-scope-test-missing generic_headless LOOM_SYSTEMD_FORCE=1)" || rc=$?
if [[ "$rc" == 127 && "$(calls)" == 0 ]]; then
    ok "a missing CLI preserves exit 127"
else bad "missing CLI returned $rc with $(calls) scope calls: $OUT"; fi

OUT="$(generic_headless STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_SYSTEMD_FORCE=1 LOOM_AGENT_SCOPE_UNIT=loom-agent-step-judge-7-abc.scope)"
FINAL="$(last_call)"
if [[ "$FINAL" == *"--unit=loom-agent-step-judge-7-abc.scope"* ]]; then
    ok "LOOM_AGENT_SCOPE_UNIT names the unit (the daemon's per-step / resume naming)"
else bad "LOOM_AGENT_SCOPE_UNIT: $FINAL"; fi
if [[ "$OUT" == *"fake-cli ran scope-unit=unset"* ]]; then
    ok "the unit name does not travel on to the CLI, so a nested spawn cannot collide with it"
else bad "unit name leaked to the CLI: $OUT"; fi

OUT="$(generic_headless STUB_MEM_OUT=4096 STUB_MEM_RC=3 LOOM_SYSTEMD_FORCE=1)"
FINAL="$(last_call)"
if [[ "$FINAL" != *MemoryMax* && "$FINAL" == *"OOMPolicy=continue"* && "$OUT" == *"rejected by systemd"* && "$OUT" == *"fake-cli ran"* ]]; then
    ok "exit 3 (limit rejected by systemd): scope kept, no MemoryMax, a warning"
else bad "exit 3: $FINAL / $OUT"; fi

OUT="$(generic_headless STUB_MEM_OUT=4096 STUB_MEM_RC=1 LOOM_SYSTEMD_FORCE=1)"
if [[ "$(last_call)" != *MemoryMax* ]]; then ok "exit 1 (no limit): no MemoryMax, no warning"; else bad "exit 1: $(last_call)"; fi
OUT="$(generic_headless STUB_MEM_OUT=4096 STUB_MEM_RC=2 LOOM_SYSTEMD_FORCE=1)"
if [[ "$(last_call)" != *MemoryMax* && "$OUT" == *"fake-cli ran"* ]]; then
    ok "any other exit (an older binary): no MemoryMax, the launch proceeds"
else bad "unknown exit: $(last_call)"; fi

# Reject only explicit unit names, including the daemon's own property probe.
OUT="$(generic_headless LOOM_DAEMON_SELF_BIN="$LOOM_DAEMON_SELF_BIN" LOOM_DAEMON_BIN="$LOOM_DAEMON_SELF_BIN" LOOM_SWEEP_MEMORY_MAX=128 LOOM_SYSTEMD_FORCE=1 STUB_REJECT_UNIT=1)"
FINAL="$(last_call)"
if [[ "$FINAL" != *"--unit="* && "$FINAL" != *"--slice="* && "$FINAL" == *"OOMPolicy=continue"* \
        && "$FINAL" == *"-p MemoryMax=128M"* && "$FINAL" == *"-- env -- fake-cli --message hi" \
        && "$OUT" == *"UNNAMED systemd --user scope"* && "$OUT" == *"fake-cli ran"* ]]; then
    ok "a host that rejects --unit=/--slice= keeps the scope (and its MemoryMax) unnamed, with a warning"
else bad "unnamed fallback: $FINAL / $OUT"; fi

OUT="$(generic_headless STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_SYSTEMD_FORCE=1 STUB_FAIL_PROBES=1)"
if [[ "$(calls)" == "3" && "$OUT" == *"probe failed"* && "$OUT" == *"NO scope"* && "$OUT" == *"fake-cli ran scope-unit=unset"* ]]; then
    ok "both probes failing: the CLI runs unwrapped (today's behaviour) with a warning, never a failed spawn"
else bad "probe failure: calls=$(calls) $OUT"; fi

if [[ "$(uname -s)" == Linux ]]; then
    OUT="$(generic_headless STUB_MEM_OUT=4096 STUB_MEM_RC=0 STUB_REQUIRE_BUS=1 DBUS_SESSION_BUS_ADDRESS=unix:path=/fixture/bus)"
    if [[ "$(last_call)" == *"MemoryMax=4096M"* && "$OUT" == *"unit description=<Loom agent>"* ]]; then
        ok "an explicit session bus without XDG_RUNTIME_DIR enforces the memory limit"
    else bad "explicit session bus: $(last_call) $OUT"; fi
fi

OUT="$(generic_headless STUB_MEM_OUT=4096 STUB_MEM_RC=0 STUB_REQUIRE_BUS=1 LOOM_SYSTEMD_FORCE=1)"
if [[ "$OUT" == *"probe failed"* && "$OUT" == *"NO scope"* && "$OUT" == *"unit description=<>"* ]]; then
    ok "no systemd --user manager: the CLI runs unwrapped with a warning"
else bad "no manager: calls=$(calls) $OUT"; fi

OUT="$(generic_headless STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_SYSTEMD_FORCE=1 LOOM_AGENT_SCOPE=0)"
if [[ "$(calls)" == "0" && "$OUT" == *"agent scope disabled (LOOM_AGENT_SCOPE=0"* && "$OUT" == *"fake-cli ran"* ]]; then
    ok "LOOM_AGENT_SCOPE=0: the off switch — no scope, one info line"
else bad "off switch: calls=$(calls) $OUT"; fi

OUT="$(generic_headless STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_SYSTEMD_FORCE=1 LOOM_GENERIC_NO_EXEC=1)"
if [[ "$(calls)" == "0" && "$OUT" == *"spawn-generic would-exec: fake-cli --message hi"* ]]; then
    ok "the LOOM_GENERIC_NO_EXEC test hook still prints the bare CLI argv and makes no scope"
else bad "NO_EXEC hook: calls=$(calls) $OUT"; fi

# A staged copy without the helper (a partially resynced consumer repo):
# the launcher must degrade loudly, not die, and not claim a scope.
STAGE="$T/stage"
mkdir -p "$STAGE/lib"
cp "$SCRIPTS_DIR/spawn-generic.sh" "$STAGE/spawn-generic.sh"
cp "$SCRIPTS_DIR/lib/classify-error.sh" "$STAGE/lib/classify-error.sh"
OUT="$(cd "$STAGE" && env "${SCRUB[@]}" STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_SYSTEMD_FORCE=1 \
    LOOM_GENERIC_RUNTIME_NAME=aider LOOM_GENERIC_CLI_BIN="${GENERIC_CLI_BIN:-fake-cli}" LOOM_GENERIC_PROMPT_FLAG=--message \
    LOOM_SWEEP_NICE=0 PATH="$T/bin:$PATH" bash "$STAGE/spawn-generic.sh" -p hi 2>&1)"
if [[ "$(calls)" == "0" && "$OUT" == *"lib/agent-scope.sh not found"* && "$OUT" == *"fake-cli ran"* ]]; then
    ok "a missing helper: a warning, the CLI runs unwrapped"
else bad "missing helper: calls=$(calls) $OUT"; fi

echo "spawn-codex: per-launch containment scope (#16272)"
# codex_run <mock-rc> <prompt> [ENV=VALUE ...] -> runs the launcher with stdout and
# stderr captured to files, then sets SPAWN_RC / SPAWN_OUT / SPAWN_ERR (an
# exit status cannot cross a command substitution, so nothing is echoed).
codex_run() {
    local rc="$1" prompt="$2"; shift 2
    reset_logs
    # A fake HOME keeps a developer's real ~/.codex (an adopted profile, a
    # login) out of the run; the LOOM_RESUME_* scrub keeps a daemon-dispatched
    # caller's (#15140, #15188) out: a Builder running this suite from inside
    # a step carries its own handle file, which a spawn must never write.
    # LOOM_SPAWN_NO_EXPORT=1 keeps a case on the ambient-login path (the
    # sibling suites' choice); the session-container case overrides it with
    # an empty value, because it must go through LOOM_CODEX_HOME resolution.
    env -u CODEX_HOME -u LOOM_CODEX_HOME -u LOOM_CODEX_PROFILE -u LOOM_ROLE -u LOOM_MODEL \
        -u LOOM_CODEX_AUTH_MODE_CHECK -u LOOM_CODEX_NO_CAPTURE -u LOOM_CODEX_NO_EXEC \
        -u LOOM_RUNTIME -u LOOM_RESUME_HANDLE_FILE \
        -u LOOM_RESUME_SESSION_ID -u LOOM_RESUME_PROMPT "${SCRUB[@]}" \
        LOOM_SPAWN_NO_EXPORT=1 "$@" \
        LOOM_SWEEP_NICE=0 LOOM_WORKSPACE="$WS" HOME="$T/fake-home" \
        LOOM_DAEMON_SELF_BIN="$T/bin/loom-daemon" LOOM_DAEMON_BIN="$T/bin/loom-daemon" MOCK_RC="$rc" \
        PATH="$T/bin:$PATH" bash "$SCRIPTS_DIR/spawn-codex.sh" -p "$prompt" >"$T/codex.out" 2>"$T/codex.err"
    SPAWN_RC=$?
    SPAWN_OUT="$(cat "$T/codex.out")"
    SPAWN_ERR="$(cat "$T/codex.err")"
}

codex_run 0 hi LOOM_SYSTEMD_FORCE=1 STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_RESUME_HANDLE_FILE="$T/handle.json"
OUT="$SPAWN_OUT"
ERR="$SPAWN_ERR"
FINAL="$(last_call)"
if [[ "$OUT" == *"final message"* && "$SPAWN_RC" == "0" ]]; then ok "headless bare-metal: codex ran, exit 0 passes through"; else bad "codex run: rc=$SPAWN_RC out=$OUT err=$ERR"; fi
if [[ "$FINAL" == *"--unit=loom-agent-"* && "$FINAL" != *"probe"* && "$FINAL" == *"--slice=loom-agents.slice"* \
        && "$FINAL" == *"-p OOMPolicy=continue"* && "$FINAL" == *"-p MemoryMax=4096M"* ]] &&
    grep -qx 'codex scope=Loom agent' "$CODEX_SCOPE_LOG"; then
    ok "headless bare-metal: Codex inherits the configured step scope"
else bad "codex wrap: $FINAL"; fi
if [[ "$ERR" == *"spawn-codex: scope enforced via systemd --user scope unit=loom-agent-"* ]]; then
    ok "the outcome is logged under the launcher's name"
else bad "codex outcome log: $ERR"; fi
if grep -q -- "ram-scope-limit --workspace $WS --probe" "$DAEMON_LOG"; then
    ok "MemoryMax comes from loom-daemon ram-scope-limit, asked for this workspace"
else bad "codex ram-scope-limit call: $(cat "$DAEMON_LOG")"; fi

for tool in tee grep tail agent-resume codex-sandbox-noop; do
    if grep -qx "$tool scope=Loom agent" "$CODEX_SCOPE_LOG" &&
        ! grep -qx "$tool scope=unscoped" "$CODEX_SCOPE_LOG"; then
        ok "direct Codex capture runs $tool inside the step scope"
    else bad "scope for $tool: $(cat "$CODEX_SCOPE_LOG")"; fi
done

# The capture stage propagates the CLI status through the scope.
# A pinned model with a cold catalog cache makes the launcher call
# `codex login status` and `codex debug models` BEFORE the final command: all
# three must run inside the step's scope (#16311 review).
rm -f "$T"/fake-home/.codex/.loom-model-catalog.txt
codex_run 0 hi LOOM_SYSTEMD_FORCE=1 STUB_MEM_OUT=4096 STUB_MEM_RC=0 LOOM_MODEL=gpt-test STUB_PROBE_IO="$T/probe-bytes"
if grep -qx 'codex-sub login status' "$CODEX_SCOPE_LOG" && grep -qx 'codex-sub debug models' "$CODEX_SCOPE_LOG" \
    && ! grep -qx 'codex scope=unscoped' "$CODEX_SCOPE_LOG" \
    && [[ "$(grep -cx 'codex scope=Loom agent' "$CODEX_SCOPE_LOG")" == 3 ]]; then
    ok "pinned model, cold cache: login-status and catalog probes run in the scope, like codex exec"
else bad "codex probes scope: $(cat "$CODEX_SCOPE_LOG") err=$SPAWN_ERR"; fi
if [[ "$SPAWN_RC" == 0 ]] && grep -q -- 'codex argv .* -m gpt-test ' "$CODEX_SCOPE_LOG"; then
    ok "the pinned model after 1 MiB of valid catalog data reaches Codex"
else bad "large-catalog model selection: $(cat "$CODEX_SCOPE_LOG")"; fi
if awk 'NF != 1 || $1 > 64 {bad=1} END {exit (NR == 0 || bad)}' "$T/probe-bytes"; then
    ok "login diagnostics and raw catalog bytes stay inside the probe scope"
else bad "bytes returned from probe scope: $(cat "$T/probe-bytes")"; fi

codex_run 1 hi LOOM_SYSTEMD_FORCE=1 STUB_MEM_OUT=4096 STUB_MEM_RC=0
if [[ "$SPAWN_RC" == "1" && "$SPAWN_OUT" == *"final message"* ]]; then ok "codex's own non-zero exit code passes through the wrap"; else bad "exit passthrough: rc=$SPAWN_RC"; fi

codex_run 23 hi LOOM_SYSTEMD_FORCE=1 LOOM_CODEX_NO_CAPTURE=1
if [[ "$(last_call)" == *"--slice=loom-agents.slice"*"-- codex "* && "$SPAWN_OUT" == "final message" && "$SPAWN_RC" == 23 ]]; then
    ok "direct exec without capture launches scoped Codex and preserves exit 23"
else bad "direct exec: rc=$SPAWN_RC out=$SPAWN_OUT scope=$(last_call)"; fi

# Replay invokes the bundle's absolute Codex path. Use a tools-only PATH
# with neither the host CLI nor the bundle's bin directory on it.
REPLAY_BUNDLE="$T/replay-bundle"
REPLAY_PATH="$T/replay-path"
REPLAY_PROFILE="$T/replay-profile"
mkdir -p "$REPLAY_BUNDLE/scripts" "$REPLAY_BUNDLE/bin" "$REPLAY_PATH" "$REPLAY_PROFILE"
cp "$SCRIPTS_DIR/spawn-codex.sh" "$REPLAY_BUNDLE/scripts/"
ln -s "$SCRIPTS_DIR/lib" "$REPLAY_BUNDLE/scripts/lib"
cp "$T/bin/codex" "$REPLAY_BUNDLE/bin/"
printf '%s\n' '{"token":"fake-replay-scope-test"}' >"$REPLAY_PROFILE/auth.json"
for tool in bash basename cat date dirname env git head jq mktemp rm sed tr true uname; do
    ln -s "$(type -P "$tool")" "$REPLAY_PATH/$tool"
done
for tool in grep tail tee systemd-run systemctl; do
    ln -s "$T/bin/$tool" "$REPLAY_PATH/$tool"
done
for no_capture in 1 ""; do
    reset_logs
    rc=0
    OUT="$(cd "$WS" && env -i HOME="$T/fake-home" PATH="$REPLAY_PATH" \
        LOOM_2AM_REPLAY=admit-v1 LOOM_ROLE=builder LOOM_MODEL=gpt-test \
        CODEX_HOME="$REPLAY_PROFILE" LOOM_CODEX_SESSION_EXEC=0 LOOM_CODEX_NO_CAPTURE="$no_capture" \
        LOOM_SWEEP_NICE=0 LOOM_WORKSPACE="$WS" LOOM_AGENT_SCOPE_CGROUP_FILE=/dev/null \
        LOOM_DAEMON_SELF_BIN="$T/bin/loom-daemon" STUB_REPLAY_SEALED=1 \
        LOOM_SYSTEMD_FORCE=1 STUB_MEM_OUT=192 SYSTEMD_RUN_LOG="$SYSTEMD_RUN_LOG" CODEX_SCOPE_LOG="$CODEX_SCOPE_LOG" \
        bash "$REPLAY_BUNDLE/scripts/spawn-codex.sh" -p hi 2>&1)" || rc=$?
    FINAL="$(last_call)"
    if [[ "$rc" == 0 && "$OUT" == *"final message"* && "$(grep -c '^codex-sub ' "$CODEX_SCOPE_LOG")" == 1 ]] \
        && grep -q '^codex-sub exec ' "$CODEX_SCOPE_LOG"; then
        ok "replay calls the packaged Codex exec exactly once (no_capture=$no_capture)"
    else bad "replay exec (no_capture=$no_capture): rc=$rc $OUT / $(cat "$CODEX_SCOPE_LOG")"; fi
    if [[ "$FINAL" == *"--slice=loom-agents.slice"* && "$FINAL" == *"-p MemoryMax=192M"* \
        && "$FINAL" == *"$REPLAY_BUNDLE/bin/codex "* && "$OUT" == *"scope enforced via systemd"* ]] \
        && grep -qx 'codex scope=Loom agent' "$CODEX_SCOPE_LOG"; then
        ok "packaged-only replay inherits the memory scope (no_capture=$no_capture)"
    else bad "replay scope (no_capture=$no_capture): $FINAL / $OUT"; fi
done

# The reply monitor writes the transcript. It and its child must both be scoped.
for rc in 0 23; do
    codex_run "$rc" '/loom:champion --pr 7' LOOM_SYSTEMD_FORCE=1
    if grep -qx 'monitor scope=Loom agent' "$CODEX_SCOPE_LOG" &&
        grep -qx 'grep scope=Loom agent' "$CODEX_SCOPE_LOG" &&
        ! grep -q 'scope=unscoped$' "$CODEX_SCOPE_LOG" &&
        grep -qx 'codex scope=Loom agent' "$CODEX_SCOPE_LOG" &&
        [[ "$(last_call)" == *"--slice=loom-agents.slice"* && "$SPAWN_OUT" == "final message" && "$SPAWN_RC" == "$rc" ]]; then
        ok "Champion reply capture launches scoped Codex and preserves exit $rc"
    else bad "capture: rc=$SPAWN_RC out=$SPAWN_OUT scope=$(last_call)"; fi
done

codex_run 0 hi LOOM_SYSTEMD_FORCE=1 STUB_REQUIRE_BUS=1
if grep -qx 'codex scope=unscoped' "$CODEX_SCOPE_LOG" && [[ "$SPAWN_OUT" == *"final message"* ]]; then
    ok "no systemd --user manager: Codex runs unwrapped"
else bad "codex no manager: calls=$(calls) out=$SPAWN_OUT"; fi
if [[ "$SPAWN_ERR" == *"probe failed"* && "$SPAWN_ERR" == *"NO scope"* ]]; then ok "…with a warning"; else bad "codex no-manager warning: $SPAWN_ERR"; fi

# The test hook is checked before the scope is built: no probe for an
# argv-only run.
reset_logs
env -u CODEX_HOME -u LOOM_CODEX_HOME -u LOOM_CODEX_PROFILE -u LOOM_ROLE -u LOOM_MODEL \
    -u LOOM_CODEX_AUTH_MODE_CHECK -u LOOM_RUNTIME -u LOOM_RESUME_HANDLE_FILE \
    -u LOOM_RESUME_SESSION_ID -u LOOM_RESUME_PROMPT "${SCRUB[@]}" LOOM_SYSTEMD_FORCE=1 \
    LOOM_SWEEP_NICE=0 LOOM_SPAWN_NO_EXPORT=1 LOOM_WORKSPACE="$WS" HOME="$T/fake-home" LOOM_CODEX_NO_EXEC=1 \
    LOOM_DAEMON_SELF_BIN="$T/bin/loom-daemon" LOOM_DAEMON_BIN="$T/bin/loom-daemon" PATH="$T/bin:$PATH" \
    bash "$SCRIPTS_DIR/spawn-codex.sh" -p hi >"$T/codex.noexec" 2>&1
if [[ "$(calls)" == "0" && "$(grep '^spawn-codex would-exec:' "$T/codex.noexec")" == "spawn-codex would-exec: codex exec "* ]]; then
    ok "the LOOM_CODEX_NO_EXEC test hook still prints the bare codex argv and makes no scope"
else bad "codex NO_EXEC hook: calls=$(calls) $(cat "$T/codex.noexec")"; fi

# A session-container dispatch is not wrapped: the hardened container is the
# boundary (#9979) and carries its own memory limit. The stub daemon answers
# the posture probe and runs `session-exec host` itself, which is the
# evidence the session path — not the bare-metal one — was taken.
PROFILE="$T/profiles/acct"
mkdir -p "$PROFILE"
# The fixture test-spawn-codex-session-exec.sh uses: a profile the exact
# sentinel `accounts session start` writes marks as adopted.
printf '{"token":"stub"}\n' >"$PROFILE/auth.json"
printf '{"hooks":{}}\n' >"$PROFILE/hooks.json"
printf '' >"$PROFILE/config.toml"
printf '{}\n' >"$PROFILE/loom-codex-hooks.json"
printf '{"schema_version":1,"container_name":"loom-codex-session-acct","adopted_at_unix":0}\n' >"$PROFILE/.session-managed.json"
codex_run 0 hi LOOM_SYSTEMD_FORCE=1 LOOM_CODEX_HOME="$PROFILE" LOOM_SPAWN_NO_EXPORT=
ERR="$SPAWN_ERR"
if grep -q "^session-exec host " "$DAEMON_LOG" && [[ "$SPAWN_RC" == "0" ]]; then
    if [[ "$(calls)" == "0" ]]; then
        ok "a session-container dispatch (docker-exec transport) makes no scope on a systemd host"
    else
        bad "session-exec made a scope: $(cat "$SYSTEMD_RUN_LOG")"
    fi
else
    bad "session-exec fixture did not reach its dispatch: rc=$SPAWN_RC daemon=$(cat "$DAEMON_LOG") err=$ERR"
fi

echo "exec lookup and exit status inside the scope (#16311 review)"
# A stale entry point (shebang interpreter removed) ahead of a working install of
# the same name on PATH: plain exec falls through to the working one, so the
# scope must too; a CLI's own nonzero status and a missing interpreter's 127
# must survive the wrap unchanged.
LK="$T/lookup"; mkdir -p "$LK/stale" "$LK/good"
printf '#!/nonexistent/interpreter\n' >"$LK/stale/lk-cli"; chmod +x "$LK/stale/lk-cli"
printf '#!/bin/sh\nexit "${LK_RC:-0}"\n' >"$LK/good/lk-cli"; chmod +x "$LK/good/lk-cli"
lookup_rc() { # <PATH-dirs> [LK_RC]
    (
        export LOOM_SYSTEMD_FORCE=1 LK_RC="${2:-0}" STUB_MEM_OUT=4096 STUB_MEM_RC=0
        export LOOM_DAEMON_SELF_BIN="$T/bin/loom-daemon" LOOM_DAEMON_BIN="$T/bin/loom-daemon"
        export PATH="$1:$T/bin:$PATH"
        log_info() { :; }; log_warn() { :; }
        # shellcheck source=../lib/agent-scope.sh
        source "$SCRIPTS_DIR/lib/agent-scope.sh"
        loom_agent_scope_wrap lookup lk-cli "$T" || exit 99
        [[ -n "${LOOM_AGENT_SCOPE_WRAP[0]:-}" ]] || exit 98
        "${LOOM_AGENT_SCOPE_WRAP[@]}" lk-cli
    ) >/dev/null 2>&1
}
lookup_rc "$LK/stale:$LK/good" 0; RC1=$?
lookup_rc "$LK/stale" 0; RC2=$?
lookup_rc "$LK/good" 23; RC3=$?
if [[ $RC1 == 0 ]]; then ok "scoped: a working install behind a stale entry point still runs"; else bad "stale-then-good rc=$RC1"; fi
if [[ $RC2 == 127 ]]; then ok "scoped: a missing interpreter keeps the unscoped 127"; else bad "stale-only rc=$RC2"; fi
if [[ $RC3 == 23 ]]; then ok "scoped: the CLI's own nonzero status passes through"; else bad "own status rc=$RC3"; fi

echo "passed=$PASS failed=$FAIL"
[[ $FAIL -eq 0 ]]
