#!/usr/bin/env bash
# test-spawn-agy.sh — Tests for spawn-agy.sh, the tier-3 adapter for Google's
# Antigravity CLI (issue #15109): the per-launch isolated HOME it creates, and
# the launch-time sweep that reclaims abandoned ones.
#
# Style matches test-spawn-generic-launch.sh — plain bash, hand-rolled
# assertions, hermetic: a stub `agy` on PATH (no live CLI, no network), a
# scratch TMPDIR holding every per-launch HOME, and the real
# `loom-daemon runtime-launch-env` pinned via loom_test_require_daemon_bin,
# because spawn-generic-launch.sh resolves the launch shape through it.
#
# Covers:
#   1. syntax + executable
#   2. a launch creates ONE isolated HOME under TMPDIR holding the gemini
#      settings file and a `.loom-pid` marker naming a pid that is alive for
#      the launch and gone once it ends — through the default `nice` re-exec
#      as well as with it disabled
#   3. the sweep removes ONLY a same-owner, past-cutoff directory whose valid
#      marker names a process confirmed gone. Everything else is kept: a HOME
#      whose marker names a running process, a live legacy HOME with no
#      marker, an abandoned marker-less HOME, an empty / malformed / unreadable
#      marker, a fresh dead-pid HOME, and a foreign-owner directory (asserted
#      only under root)
#   4. the stubs whose HOME survived the sweep can still open settings.json
#   5. a failing sweep neither fails nor changes the launch (`find` shadowed)
#   6. N launches leave no abandoned HOME past the cutoff
#   7. the two adapter-doc claims the issue found stale
#   8. a TMPDIR containing a space reaches the CLI as ONE intact `--settings`
#      argv element, and operator extra args follow the guarded argv as whole
#      tokens (#16049)
#   9. the policy profile follows the role (#16158): a role whose manifest
#      declares runtimeRequirements (Builder, Doctor, Judge) gets the WORKER
#      policy — native writes and commands still denied, exactly this
#      launch's guarded MCP server allowed, no `mcp(*)` deny — with that
#      server registered under the per-launch HOME; every other launch keeps
#      the read-only policy; and a worker-role launch whose worktree path is
#      unset, relative, missing, or unusable in the read rule refuses at 78
#      before anything is created or run
#  10. the output stream is guarded (#16152): every launch carries
#      `--output-format stream-json`, whose `result` event the launch log is
#      read for usage — and an override naming its own `--output-format`, any
#      value, refuses at 78 before anything is created or run
#
# Usage:
#   bash defaults/scripts/tests/test-spawn-agy.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# shellcheck source=lib/assert.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"
# shellcheck source=lib/bg-proc-trap.sh
source "$SCRIPT_DIR/lib/bg-proc-trap.sh"

TMPROOT="$(mktemp -d)"
# `set +e` leads each trap: bg_proc_reap's `kill` fails for a fixture that has
# already exited, and under this suite's `set -e` that would abort the trap
# before `rm -rf` runs and leak the scratch tree.
trap 'set +e; bg_proc_reap; rm -rf "$TMPROOT"' EXIT
trap 'set +e; bg_proc_reap; rm -rf "$TMPROOT"; exit 1' INT TERM

# The port under test is `loom-daemon runtime-launch-env` (#8671), which
# spawn-generic-launch.sh calls to resolve agy's launch shape; same rationale
# as test-spawn-generic-launch.sh (see lib/require-daemon-bin.sh).
source "$SCRIPT_DIR/lib/require-daemon-bin.sh"
loom_test_require_daemon_bin --self-only "$SCRIPTS_DIR" runtime-launch-env

# The profile assertions (#16158) compare the written policy and server
# registration as JSON, and the adapter itself reads the role manifest with
# jq. A missing jq is a failure, never a skip: the worker policy is the only
# containment a write-capable agy launch has.
if ! command -v jq >/dev/null 2>&1; then
    echo "FATAL: jq is required by test-spawn-agy.sh (the adapter reads the role manifest with it) and is not on PATH" >&2
    exit 1
fi

# backdate <path> <seconds-ago> — portable mtime backdating: `touch -d @ts` on
# GNU (Linux), `touch -t` on BSD/macOS.
backdate() {
    local path="$1" epoch stamp
    epoch=$(( $(date +%s) - $2 ))
    touch -d "@$epoch" "$path" 2>/dev/null && return 0
    stamp="$(date -r "$epoch" +%Y%m%d%H%M.%S 2>/dev/null || true)"
    [[ -n "$stamp" ]] || { echo "FATAL: cannot backdate $path" >&2; exit 1; }
    touch -t "$stamp" "$path"
}

# count_homes <dir> — number of loom-agy-* directories directly under <dir>.
count_homes() {
    local n=0 f
    for f in "$1"/loom-agy-*; do
        [[ -d "$f" ]] && n=$((n + 1))
    done
    echo "$n"
}

# mode_of <path> — permission bits as an octet (GNU `stat -c`, BSD `stat -f`),
# or "missing" for a path that does not exist.
mode_of() {
    stat -c '%a' "$1" 2>/dev/null || stat -f '%Lp' "$1" 2>/dev/null || echo "missing"
}

# dead_pid — prints a pid that has exited AND been reaped, so `kill -0` on it
# is ESRCH. Not handed to bg_proc_track: it is waited on right here, and a
# tracked pid that is already dead would be signalled again by the EXIT trap
# after the host may have reused it.
dead_pid() {
    local pid
    sleep 0.2 &
    pid=$!
    wait "$pid" || true
    echo "$pid"
}

# make_home <dir> [marker] — a same-owner loom-agy-* HOME holding the settings
# file. No marker unless <marker> is given; the literal "-" writes an EMPTY
# marker.
make_home() {
    mkdir -p "$1"
    printf '{"modelProvider": "gemini"}\n' >"$1/settings.json"
    if [[ "${2-}" == "-" ]]; then
        : >"$1/.loom-pid"
    elif [[ -n "${2-}" ]]; then
        printf '%s\n' "$2" >"$1/.loom-pid"
    fi
}

# live_stub <home> <trigger> <report> — a stand-in for a running agy whose HOME
# is <home>. It waits until <trigger> appears, records whether it can still open
# $HOME/settings.json into <report> ("ok" or "unreadable"), and then stays
# alive for the rest of the suite: the trap reaps a LIVE pid, never one that
# has already exited and that the host may have reused. The final wait is an
# `exec`, so the tracked pid IS the process the trap kills and no child is
# left behind. Its pid is left in LIVE_STUB_PID.
#
# The pid is NOT returned on stdout: a background job started inside a `$(...)`
# inherits the capture pipe, which would block the capture until the job exits.
LIVE_STUB_PID=""
live_stub() {
    HOME="$1" bash -c '
        trigger="$1" report="$2"
        while [[ ! -e "$trigger" ]]; do sleep 0.1; done
        if grep -q "\"modelProvider\": \"gemini\"" "$HOME/settings.json" >/dev/null 2>&1; then
            printf "ok\n" >"$report"
        else
            printf "unreadable\n" >"$report"
        fi
        exec sleep 300
    ' _ "$2" "$3" >/dev/null 2>&1 &
    LIVE_STUB_PID=$!
    bg_proc_track "$LIVE_STUB_PID"
}

# wait_for_reports <file>... — bounded wait (20s) until every file is non-empty.
wait_for_reports() {
    local i f
    for i in $(seq 1 200); do
        for f in "$@"; do
            [[ -s "$f" ]] || { sleep 0.1; continue 2; }
        done
        return 0
    done
    return 1
}

# report_of <file> — a stub's probe result, or "no-report" if it never answered.
report_of() {
    if [[ -s "$1" ]]; then cat "$1"; else echo "no-report"; fi
}

echo "Testing spawn-agy.sh syntax and permissions..."
TESTS_RUN=$((TESTS_RUN + 1))
if bash -n "$SCRIPTS_DIR/spawn-agy.sh" 2>/dev/null; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: spawn-agy.sh passes bash -n"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: spawn-agy.sh fails bash -n"
fi
TESTS_RUN=$((TESTS_RUN + 1))
if [[ -x "$SCRIPTS_DIR/spawn-agy.sh" ]]; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: spawn-agy.sh is executable"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: spawn-agy.sh must be executable"
fi

# A fake repo with the adapter chain installed at `.loom/scripts/` — the layout
# of a real consumer install, the same fixture shape as
# test-spawn-generic-launch.sh (#8700): spawn-generic-launch.sh resolves the
# manifest root through lib/repo-root.sh (#16397: $LOOM_PROJECT_ROOT, else the
# cwd's git root), and every launch below runs with its cwd here, so the
# resolved root and the manifests are one tree.
FAKE_ROOT="$TMPROOT/fakerepo"
mkdir -p "$FAKE_ROOT/.loom/runtimes" "$FAKE_ROOT/.loom/scripts" "$FAKE_ROOT/.loom/hooks"
git init -q "$FAKE_ROOT" >/dev/null 2>&1 || {
    echo "FATAL: could not git init the test fixture at $FAKE_ROOT" >&2
    exit 1
}
cp "$SCRIPTS_DIR/spawn-agy.sh" "$SCRIPTS_DIR/spawn-generic-launch.sh" \
    "$SCRIPTS_DIR/spawn-generic.sh" "$FAKE_ROOT/.loom/scripts/"
cp -R "$SCRIPTS_DIR/lib" "$FAKE_ROOT/.loom/scripts/lib"
chmod +x "$FAKE_ROOT/.loom/scripts/spawn-agy.sh" \
    "$FAKE_ROOT/.loom/scripts/spawn-generic-launch.sh" "$FAKE_ROOT/.loom/scripts/spawn-generic.sh"
cp "$SCRIPTS_DIR/../hooks/guard-agy-bridge.sh" "$FAKE_ROOT/.loom/hooks/guard-agy-bridge.sh"
chmod +x "$FAKE_ROOT/.loom/hooks/guard-agy-bridge.sh"
# The shipped manifest: defaults/runtimes/agy.json in the source tree, or the
# resynced .loom/runtimes/ copy beside an installed suite (#4688). With neither,
# the suite relies on the daemon's compiled-in fallback -- except in a source
# tree, where the file is tracked and a miss is a path regression that must not
# fall through to that fallback unnoticed (#15493).
AGY_MANIFEST="$SCRIPTS_DIR/../runtimes/agy.json"
if [[ -f "$AGY_MANIFEST" ]]; then
    cp "$AGY_MANIFEST" "$FAKE_ROOT/.loom/runtimes/agy.json"
elif [[ -f "$SCRIPTS_DIR/../../loom-daemon/Cargo.toml" ]]; then
    # A checkout carrying the daemon's source is the source tree -- the same
    # test lib/require-daemon-bin.sh makes.
    echo "FATAL: a source tree ships the agy manifest, but it is not at $AGY_MANIFEST" >&2
    echo "  The fixture would silently fall back to the daemon's compiled-in manifest (#15493)." >&2
    exit 1
fi
# The shipped role manifests, installed where the adapter reads them
# (`<scripts>/../roles`, as guard-worktree-paths.sh and spawn-claude.sh do):
# the policy profile follows the role's own `runtimeRequirements` (#16158),
# so the fixture has to carry the real declarations, not a copy of the list.
AGY_ROLES="$SCRIPTS_DIR/../roles"
mkdir -p "$FAKE_ROOT/.loom/roles"
for _role in architect auditor builder champion curator doctor driver guide hermit judge loom; do
    if [[ -f "$AGY_ROLES/$_role.json" ]]; then
        cp "$AGY_ROLES/$_role.json" "$FAKE_ROOT/.loom/roles/$_role.json"
    elif [[ -f "$SCRIPTS_DIR/../../loom-daemon/Cargo.toml" ]]; then
        echo "FATAL: a source tree ships defaults/roles/$_role.json, but it is not at $AGY_ROLES/$_role.json" >&2
        exit 1
    fi
done
# Everything below drives the INSTALLED copy; the syntax/permission checks
# above deliberately kept asserting against the tracked source file.
SPAWN_AGY="$FAKE_ROOT/.loom/scripts/spawn-agy.sh"

# The stub CLI: reports its HOME and argv, whether the `--settings` file it was
# handed is the gemini settings file, and whether the HOME's pid marker names a
# live process at the moment the CLI is running.
MOCK_BIN="$TMPROOT/mock-bin"
mkdir -p "$MOCK_BIN"
cat >"$MOCK_BIN/agy" <<'MOCK'
#!/usr/bin/env bash
echo "stub-agy: argv=$*"
echo "stub-agy: home=$HOME"
settings=""
want_settings=0
for arg in "$@"; do
    if [[ "$want_settings" -eq 1 ]]; then
        settings="$arg"
        want_settings=0
    fi
    [[ "$arg" == "--settings" ]] && want_settings=1
done
if [[ -n "$settings" && -r "$settings" ]] && \
    grep -q '"modelProvider": "gemini"' "$settings" 2>/dev/null; then
    echo "stub-agy: settings=ok"
else
    echo "stub-agy: settings=MISSING"
fi
# The ONE argv element that followed --settings, verbatim (#16049).
echo "stub-agy: settings-path=$settings"
marker="$HOME/.loom-pid"
if [[ -r "$marker" ]] && kill -0 "$(cat "$marker" 2>/dev/null)" 2>/dev/null; then
    echo "stub-agy: marker=live"
else
    echo "stub-agy: marker=absent"
fi
# The server registration a native-mcp worker launch writes (#16158), or absent.
if [[ -f "$HOME/.gemini/config/mcp_config.json" ]]; then
    echo "stub-agy: mcp-config=$(tr -d '\n\r' <"$HOME/.gemini/config/mcp_config.json")"
else
    echo "stub-agy: mcp-config=absent"
fi
# The Tier-2 hooks.json file (#17277): flattened, or absent.
if [[ -f "$HOME/.gemini/config/hooks.json" ]]; then
    echo "stub-agy: hooks-config=$(tr -d '\n\r' <"$HOME/.gemini/config/hooks.json")"
else
    echo "stub-agy: hooks-config=absent"
fi
echo "stub-agy: session-pid=${LOOM_AGENT_SESSION_PID:-<unset>}"
echo "stub-agy: git-config-global=${GIT_CONFIG_GLOBAL:-<unset>}"
echo "stub-agy: gh-config-dir=${GH_CONFIG_DIR:-<unset>}"
echo "stub-agy: gh-gateway-dir=${LOOM_GH_GATEWAY_DIR:-<unset>}"
MOCK
chmod +x "$MOCK_BIN/agy"

# launch <tmpdir> [path-prepend] — run the INSTALLED spawn-agy.sh against the
# stub agy with every per-launch HOME under <tmpdir>. Prints the launch's
# combined output and exits with the launch's status. Supplies
# LOOM_SPAWN_WORKER_DAEMON_BIN from the pinned checkout daemon (matching the
# spawn-worker handoff required by #15532) so this suite tests the HOME
# lifecycle directly without needing a real API-key pool. LOOM_SWEEP_NICE
# defaults to 0 here, keeping the chain free of the `nice` re-exec as in
# test-spawn-generic-launch.sh; set AGY_TEST_SWEEP_NICE=1 to take that re-exec
# the way a production launch does. AGY_TEST_EXTRA_ARGS, when non-empty,
# becomes LOOM_GENERIC_EXTRA_ARGS and AGY_TEST_MODEL the LOOM_MODEL of the
# launch (both empty otherwise).
#
# The policy profile (#16158) follows LOOM_ROLE, and the worker profile reads
# LOOM_WORKTREE_PATH, LOOM_WORKSPACE and LOOM_NATIVE_GUARD_DIR — all four of
# which a dispatched test run inherits from its own sweep. Each is removed
# from the launch and supplied only through its AGY_TEST_* knob
# (AGY_TEST_ROLE, AGY_TEST_WORKTREE, AGY_TEST_WORKSPACE, AGY_TEST_GUARD_DIR),
# so a suite run from inside a Builder session launches the read-only policy
# exactly like CI does.
CALLER_HOME="$TMPROOT/caller-home"
mkdir -p "$CALLER_HOME"
launch() {
    local path="$MOCK_BIN:$PATH"
    local _extra_argv=()
    if [[ -n "${AGY_TEST_EXTRA_ARGV:-}" ]]; then
        IFS=' ' read -r -a _extra_argv <<<"${AGY_TEST_EXTRA_ARGV}" || true
    fi
    if [[ -n "${2:-}" ]]; then
        path="$2:$path"
    fi
    (cd "$FAKE_ROOT" && env -u LOOM_GENERIC_CLI_BIN \
        -u LOOM_GENERIC_PROMPT_FLAG -u LOOM_ROLE -u LOOM_WORKTREE_PATH \
        -u LOOM_WORKSPACE -u LOOM_NATIVE_GUARD_DIR -u LOOM_AGY_CONTAINMENT \
        -u LOOM_EFFORT -u GIT_CONFIG_GLOBAL -u GH_CONFIG_DIR -u LOOM_GH_GATEWAY_DIR \
        HOME="$CALLER_HOME" PATH="$path" TMPDIR="$1" \
        LOOM_GENERIC_EXTRA_ARGS="${AGY_TEST_EXTRA_ARGS:-}" \
        LOOM_MODEL="${AGY_TEST_MODEL:-}" \
        LOOM_EFFORT="${AGY_TEST_EFFORT:-}" \
        LOOM_ROLE="${AGY_TEST_ROLE:-}" \
        LOOM_WORKTREE_PATH="${AGY_TEST_WORKTREE:-}" \
        LOOM_WORKSPACE="${AGY_TEST_WORKSPACE:-}" \
        LOOM_NATIVE_GUARD_DIR="${AGY_TEST_GUARD_DIR:-}" \
        LOOM_AGY_CONTAINMENT="${AGY_TEST_CONTAINMENT:-}" \
        LOOM_SPAWN_WORKER_DAEMON_BIN="$LOOM_DAEMON_SELF_BIN" \
        LOOM_SWEEP_NICE="${AGY_TEST_SWEEP_NICE:-0}" bash "$SPAWN_AGY" ${_extra_argv[@]+"${_extra_argv[@]}"} -p "hi" 2>&1)
}

# stub_argv <output> — the stub CLI's argv as the one flattened line it
# printed ("" when the launch never reached the stub). No token in the
# argv-order cases below contains a space, so the line is a faithful
# rendering of the element sequence.
stub_argv() { printf '%s\n' "$1" | sed -n 's/^stub-agy: argv=//p'; }

echo ""
echo "Testing a launch creates one isolated HOME whose pid marker lives and dies with the launch..."
HOMES="$TMPROOT/homes"
mkdir -p "$HOMES"
set +e
out="$(launch "$HOMES")"
rc=$?
set -e
assert_eq "0" "$rc" "the launch reaches the stub agy and exits with its status"
assert_contains "$out" "stub-agy: settings=ok" \
    "the stub agy is handed a readable gemini settings file out of its HOME"
assert_contains "$out" "--sandbox" "--sandbox is on the stub agy's argv"
assert_contains "$out" "--output-format stream-json" \
    "the stream whose result event the launch log is read for usage is on the stub agy's argv (#16152)"
assert_contains "$out" "stub-agy: home=$HOMES/loom-agy-" \
    "the CLI's HOME is a loom-agy-* directory under TMPDIR"
assert_contains "$out" "stub-agy: marker=live" \
    "the HOME's .loom-pid names a pid that is alive while the CLI is running"
assert_eq "1" "$(count_homes "$HOMES")" "exactly one loom-agy-* HOME is created per launch"
HOME_DIR="$(echo "$HOMES"/loom-agy-*)"
assert_eq "700" "$(mode_of "$HOME_DIR")" "the HOME is owner-only"
assert_eq "600" "$(mode_of "$HOME_DIR/.loom-pid")" "the pid marker is owner-only"
MARKER_PID="$(cat "$HOME_DIR/.loom-pid" 2>/dev/null || true)"
if [[ "$MARKER_PID" =~ ^[1-9][0-9]*$ ]]; then
    pass "the pid marker holds one positive integer"
else
    fail "the pid marker holds one positive integer (got: '${MARKER_PID:-<none>}')"
fi
set +e
if [[ "$MARKER_PID" =~ ^[1-9][0-9]*$ ]]; then
    kill -0 "$MARKER_PID" 2>/dev/null
    marker_alive=$?
else
    marker_alive="n/a (no valid marker)"
fi
set -e
assert_eq "1" "$marker_alive" "the marker pid is gone once the launch has exited"

echo ""
echo "Testing the default scheduling re-exec keeps the marker's pid..."
# A production launch leaves LOOM_SWEEP_NICE unset, so spawn-generic.sh re-execs
# itself through `nice`. The marker is only trustworthy if that hop keeps the
# pid it names, so this launch takes it.
NICE_HOMES="$TMPROOT/homes-niced"
mkdir -p "$NICE_HOMES"
set +e
out="$(AGY_TEST_SWEEP_NICE=1 launch "$NICE_HOMES")"
rc=$?
set -e
assert_eq "0" "$rc" "a launch through the nice re-exec reaches the stub agy and exits 0"
assert_contains "$out" "stub-agy: settings=ok" "the re-exec'd launch still hands over a readable settings file"
assert_contains "$out" "stub-agy: marker=live" \
    "the HOME's .loom-pid still names a live pid while the CLI runs behind the nice re-exec"
NICE_PID="$(cat "$(echo "$NICE_HOMES"/loom-agy-*)/.loom-pid" 2>/dev/null || true)"
set +e
if [[ "$NICE_PID" =~ ^[1-9][0-9]*$ ]]; then
    kill -0 "$NICE_PID" 2>/dev/null
    nice_alive=$?
else
    nice_alive="n/a (no valid marker)"
fi
set -e
assert_eq "1" "$nice_alive" "the re-exec'd launch's marker pid is gone once the launch has exited"

echo ""
echo "Testing the sweep removes only a dead launch's HOME and keeps every unknown-liveness one..."
# #15109. The rule under test: remove a same-owner loom-agy-* directory only
# when it is older than the cutoff AND its valid .loom-pid names a process
# confirmed gone. Anything whose liveness is unknown is kept — above all the
# HOME of a worker launched before the marker existed.
SWEEP="$TMPROOT/sweep"
LIVE="$TMPROOT/live"
mkdir -p "$SWEEP" "$LIVE"
TRIGGER="$LIVE/trigger"
STALE_SECONDS=172800 # 2 days: past the adapter's 1440-minute cutoff

DEAD_PID="$(dead_pid)"
LEGACY="$SWEEP/loom-agy-legacy"       # live, written before the marker existed
MARKED="$SWEEP/loom-agy-marked"       # live, marker names a running process
DEAD="$SWEEP/loom-agy-dead"           # the launch is over
ABANDONED="$SWEEP/loom-agy-nomarker"  # no marker, no process: liveness unknown
MALFORMED="$SWEEP/loom-agy-malformed"
EMPTY="$SWEEP/loom-agy-empty"
ZERO="$SWEEP/loom-agy-zero"
FRESH="$SWEEP/loom-agy-fresh"         # dead, but inside the cutoff

make_home "$LEGACY"
make_home "$MARKED"
make_home "$DEAD" "$DEAD_PID"
make_home "$ABANDONED"
make_home "$MALFORMED" "not-a-pid"
make_home "$EMPTY" -
make_home "$ZERO" "0"
make_home "$FRESH" "$DEAD_PID"

live_stub "$LEGACY" "$TRIGGER" "$LIVE/report-legacy"
STUB_LEGACY="$LIVE_STUB_PID"
live_stub "$MARKED" "$TRIGGER" "$LIVE/report-marked"
STUB_MARKED="$LIVE_STUB_PID"
printf '%s\n' "$STUB_MARKED" >"$MARKED/.loom-pid"

# A mode-000 marker is unreadable only for a non-root user.
UNREADABLE=""
if [[ "$EUID" -ne 0 ]]; then
    UNREADABLE="$SWEEP/loom-agy-unreadable"
    make_home "$UNREADABLE" "$DEAD_PID"
    chmod 000 "$UNREADABLE/.loom-pid"
else
    loom_test_skip "unreadable-marker case needs a non-root user (root reads a mode-000 marker; EUID=0)"
fi

# Creating a directory owned by ANOTHER user needs root. Never a silent pass:
# a host that cannot build the fixture says so and the skip is counted.
FOREIGN=""
if [[ "$EUID" -eq 0 ]] && command -v chown >/dev/null 2>&1; then
    FOREIGN="$SWEEP/loom-agy-foreign"
    make_home "$FOREIGN" "$DEAD_PID"
    chown 54321 "$FOREIGN"
else
    loom_test_skip "foreign-owner case needs root to create another user's directory (EUID=$EUID)"
fi

# Everything but FRESH is backdated AFTER its contents are written, since each
# write would refresh the directory's mtime.
for d in "$LEGACY" "$MARKED" "$DEAD" "$ABANDONED" "$MALFORMED" "$EMPTY" "$ZERO" \
    ${UNREADABLE:+"$UNREADABLE"} ${FOREIGN:+"$FOREIGN"}; do
    backdate "$d" "$STALE_SECONDS"
done
set +e
grep -q . < <(find "$SWEEP" -mindepth 1 -maxdepth 1 -name 'loom-agy-dead' -mmin +1440)
fixture_stale=$?
set -e
assert_eq "0" "$fixture_stale" "fixture precondition: the backdated HOME is past the cutoff"

set +e
out="$(launch "$SWEEP")"
rc=$?
set -e
assert_eq "0" "$rc" "the launch succeeds with stale HOMEs beside it"
assert_contains "$out" "stub-agy: settings=ok" "the launch's own new HOME is intact"

if [[ -e "$DEAD" ]]; then
    fail "a backdated HOME whose marker names a dead pid is removed"
else
    pass "a backdated HOME whose marker names a dead pid is removed"
fi

kept() { # <dir> <label>
    if [[ -d "$1" && -r "$1/settings.json" ]]; then
        pass "$2 is kept"
    else
        fail "$2 is kept"
    fi
}
kept "$LEGACY" "a live legacy HOME with no marker"
kept "$MARKED" "a live HOME whose marker names a running process"
kept "$ABANDONED" "a marker-less abandoned HOME (liveness unknown)"
kept "$MALFORMED" "a HOME with a malformed marker"
kept "$EMPTY" "a HOME with an empty marker"
kept "$ZERO" "a HOME whose marker is 0"
kept "$FRESH" "a fresh dead-pid HOME (inside the cutoff)"
if [[ -n "$UNREADABLE" ]]; then
    kept "$UNREADABLE" "a HOME with an unreadable marker"
fi
if [[ -n "$FOREIGN" ]]; then
    kept "$FOREIGN" "a HOME owned by another user"
fi

set +e
kill -0 "$STUB_LEGACY" 2>/dev/null
legacy_alive=$?
kill -0 "$STUB_MARKED" 2>/dev/null
marked_alive=$?
set -e
assert_eq "0" "$legacy_alive" "the legacy stub is still running after the sweep"
assert_eq "0" "$marked_alive" "the marked stub is still running after the sweep"

echo ""
echo "Testing the surviving stubs can still open their settings.json after the sweep..."
: >"$TRIGGER"
if wait_for_reports "$LIVE/report-legacy" "$LIVE/report-marked"; then
    pass "both live stubs answered the settings probe"
else
    fail "both live stubs answered the settings probe (timed out)"
fi
assert_eq "ok" "$(report_of "$LIVE/report-legacy")" \
    "the still-running legacy stub can open its settings.json after the sweep"
assert_eq "ok" "$(report_of "$LIVE/report-marked")" \
    "the still-running marked stub can open its settings.json after the sweep"

echo ""
echo "Testing a failing sweep neither fails nor changes the launch..."
# `find` shadowed by a stub that fails loudly. The launch must reach the stub
# agy and produce exactly what it produces without the shadow.
SHADOW="$TMPROOT/shadow-bin"
mkdir -p "$SHADOW"
cat >"$SHADOW/find" <<'STUB'
#!/usr/bin/env bash
echo "find-stub: simulated failure" >&2
echo "garbage without a NUL terminator"
exit 1
STUB
chmod +x "$SHADOW/find"
PLAIN="$TMPROOT/plain"
SHADOWED="$TMPROOT/shadowed"
mkdir -p "$PLAIN" "$SHADOWED"
# The raw output goes to a file first (`$(...)` would report the normaliser's
# status, not the launch's). Only the stub lines are compared: they are
# identical between two launches once the random mktemp suffix and this
# test's own scratch-directory names are erased, whereas the adapter's own log
# lines carry a timestamp.
norm() { grep '^stub-agy:' | sed -E 's#loom-agy-[A-Za-z0-9]{6}#loom-agy-XXXXXX#g; s#/(plain|shadowed)/#/#; s#session-pid=[0-9]+#session-pid=PID#'; }
set +e
launch "$PLAIN" >"$LIVE/control.raw"
control_rc=$?
launch "$SHADOWED" "$SHADOW" >"$LIVE/shadow.raw"
shadow_rc=$?
set -e
control_out="$(norm <"$LIVE/control.raw")"
shadow_out="$(norm <"$LIVE/shadow.raw")"
shadow_raw="$(cat "$LIVE/shadow.raw")"
assert_eq "0" "$shadow_rc" "the launch exits 0 with a failing find on PATH"
assert_eq "$control_rc" "$shadow_rc" "the launch exits as it does without the shadowed find"
assert_eq "$control_out" "$shadow_out" "the stub agy sees the same argv, HOME and marker as in the unshadowed run"
assert_contains "$shadow_out" "stub-agy: settings=ok" "the launch still reaches the stub agy"
assert_not_contains "$shadow_raw" "find-stub" "the sweep's own failure text never reaches the launch output"
assert_eq "1" "$(count_homes "$SHADOWED")" "the launch still gets its own fresh HOME"

echo ""
echo "Testing repeated launches leave no abandoned HOME past the cutoff..."
ACC="$TMPROOT/accumulate"
mkdir -p "$ACC"
for i in 1 2 3; do
    set +e
    launch "$ACC" >/dev/null
    step_rc=$?
    set -e
    assert_eq "0" "$step_rc" "launch $i succeeds"
done
assert_eq "3" "$(count_homes "$ACC")" "three fresh HOMEs are all kept (none is past the cutoff yet)"
for d in "$ACC"/loom-agy-*; do
    backdate "$d" "$STALE_SECONDS"
done
set +e
launch "$ACC" >/dev/null
rc=$?
set -e
assert_eq "0" "$rc" "the launch after three abandoned HOMEs succeeds"
assert_eq "1" "$(count_homes "$ACC")" \
    "only the newest launch's HOME remains: all three backdated dead-pid HOMEs were reclaimed"

echo ""
echo "Testing a TMPDIR containing a space reaches the CLI as one intact --settings path..."
# #16049. The per-launch HOME lives under TMPDIR, which the operator controls.
# Its settings path used to travel through the space-delimited
# LOOM_GENERIC_EXTRA_ARGS channel, which spawn-generic-launch.sh word-splits,
# so a HOME under a path with a space handed the CLI a `--settings` value
# naming a nonexistent file. The stub records the ONE element that follows
# `--settings`; it must be exactly the policy file under the one HOME created.
SPACED="$TMPROOT/homes with space"
mkdir -p "$SPACED"
set +e
out="$(launch "$SPACED")"
rc=$?
set -e
assert_eq "0" "$rc" "the launch under a TMPDIR containing a space succeeds"
assert_contains "$out" "stub-agy: settings=ok" "the CLI can open the settings file its --settings argument names"
assert_eq "1" "$(count_homes "$SPACED")" "exactly one loom-agy-* HOME is created under the spaced TMPDIR"
SPACED_HOME="$(echo "$SPACED"/loom-agy-*)"
assert_eq "$SPACED_HOME/settings.json" "$(printf '%s\n' "$out" | sed -n 's/^stub-agy: settings-path=//p')" \
    "--settings is followed by ONE argv element: the intact settings path, space included"
assert_eq "600" "$(mode_of "$SPACED_HOME/settings.json")" "…and that path names the policy file the adapter wrote"
case "$(stub_argv "$out")" in
  "--settings $SPACED_HOME/settings.json --sandbox"*" -p hi") order="yes" ;;
  *) order="no: $(stub_argv "$out")" ;;
esac
assert_eq "yes" "$order" \
    "the guarded policy still leads the argv (settings, then containment), ahead of the model and the prompt"

echo ""
echo "Testing operator extra args follow the guarded argv as whole tokens..."
# The tokens that survive screening used to be re-joined into the same
# space-delimited string as the guarded argv. They now travel as their own
# argv elements after it — the exact order the daemon's own integration
# suite pins (worker_spawn_api_keys.rs): settings, containment, the stream
# (#16152), every surviving token (a bare --sandbox override is dropped as a
# duplicate), then the model, then the prompt.
KEPT="$TMPROOT/homes-kept"
mkdir -p "$KEPT"
set +e
out="$(AGY_TEST_EXTRA_ARGS="--print-timeout=5m" AGY_TEST_MODEL=gemini-4-neon launch "$KEPT")"
rc=$?
set -e
assert_eq "0" "$rc" "a launch with compatible operator extra args succeeds"
assert_contains "$out" "stub-agy: settings=ok" "the guarded settings file is still handed over"
KEPT_HOME="$(echo "$KEPT"/loom-agy-*)"
assert_eq "--settings $KEPT_HOME/settings.json --sandbox --output-format stream-json --print-timeout=5m --model gemini-4-neon -p hi" \
    "$(stub_argv "$out")" "settings, containment, the stream, then every surviving token as one argv element each, then the model, then the prompt"
DUP="$TMPROOT/homes-dup"
mkdir -p "$DUP"
set +e
out="$(AGY_TEST_EXTRA_ARGS="--sandbox" AGY_TEST_MODEL=gemini-4-neon launch "$DUP")"
rc=$?
set -e
assert_eq "0" "$rc" "a launch with a bare --sandbox override succeeds"
DUP_HOME="$(echo "$DUP"/loom-agy-*)"
assert_eq "--settings $DUP_HOME/settings.json --sandbox --output-format stream-json --model gemini-4-neon -p hi" \
    "$(stub_argv "$out")" "a bare --sandbox override is dropped as a duplicate of the guarded one, exactly once on the argv"

echo ""
echo "Testing an --output-format of the operator's own refuses before anything is created (#16152)..."
# The launch log is read for the run's usage off the `result` event of
# `--output-format stream-json`, which the adapter passes itself because the
# CLI's default is `text`. An override naming its own format — any value, the
# same one included — would replace it, so it refuses the way --settings does.
OFMT="$TMPROOT/homes-output-format"
mkdir -p "$OFMT"
set +e
out="$(AGY_TEST_EXTRA_ARGS="--output-format json" AGY_TEST_MODEL=gemini-4-neon launch "$OFMT")"
rc=$?
set -e
assert_eq "78" "$rc" "an extra arg setting its own output format refuses at 78"
assert_contains "$out" "spawn-agy: refusing to launch (exit 78): [LOOM_GENERIC_EXTRA_ARGS] '--output-format'" \
    "the refusal names the source and the token"
assert_contains "$out" "REMEDIATION" "the refusal says what to do instead"
assert_not_contains "$out" "stub-agy:" "the CLI is never run"
assert_eq "0" "$(count_homes "$OFMT")" "no per-launch HOME is created for a refused launch"
set +e
out="$(AGY_TEST_EXTRA_ARGS="--output-format=stream-json" AGY_TEST_MODEL=gemini-4-neon launch "$OFMT")"
rc=$?
set -e
assert_eq "78" "$rc" "the guarded value under the operator's own flag refuses too: the argv already carries it"
assert_contains "$out" "[LOOM_GENERIC_EXTRA_ARGS] '--output-format=stream-json'" \
    "the refusal names the token as written"
assert_eq "0" "$(count_homes "$OFMT")" "still no per-launch HOME"

echo ""
echo "Testing Tier-2 default hooks mode: scoped settings, hooks.json, env forwarding, and --effort (#17277)..."
T2="$TMPROOT/homes-tier2"
mkdir -p "$T2"
PHYS_ROOT="$(cd "$FAKE_ROOT" && pwd -P)"
WORKTREE="$FAKE_ROOT/wt issue-42"
mkdir -p "$WORKTREE"
PHYS_WT="$(cd "$WORKTREE" && pwd -P)"
home_of() { printf '%s\n' "$1" | sed -n 's/^stub-agy: home=//p'; }

# Builder, Doctor, Judge, Curator, Guide, Champion, and role-less launches ALL
# run cleanly in Tier-2 hooks mode without requiring LOOM_WORKTREE_PATH.
for r in builder doctor judge curator guide champion auditor ""; do
    set +e
    out="$(AGY_TEST_ROLE="$r" launch "$T2")"
    rc=$?
    set -e
    assert_eq "0" "$rc" "Tier-2 default (${r:-none}) launches without LOOM_WORKTREE_PATH"
    h="$(home_of "$out")"
    assert_eq "absent" "$(printf '%s\n' "$out" | sed -n 's/^stub-agy: mcp-config=//p')" \
        "Tier-2 default (${r:-none}) does not register native-mcp"
    assert_eq "[]" "$(jq -Sc '.permissions.deny' "$h/settings.json")" \
        "Tier-2 default (${r:-none}) has empty deny array"
    assert_eq 'true' "$(jq -e --arg ws "$PHYS_ROOT" '
        (.permissions.allow | index("read_file(" + $ws + ")") != null) and
        (.permissions.allow | index("write_file(" + $ws + ")") != null) and
        (.permissions.allow | index("command(*)") != null)
    ' "$h/settings.json")" "Tier-2 default (${r:-none}) allows scoped read/write and command(*)"
    assert_eq 'true' "$(jq -e --arg root "$PHYS_ROOT" '
        .["loom-guards"].PreToolUse[0].matcher == "*" and
        (.["loom-guards"].PreToolUse[0].hooks[0].command | contains("guard-agy-bridge.sh")) and
        (.["loom-guards"].PreToolUse[0].hooks[0].command | contains("--project-root")) and
        (.["loom-guards"].PreToolUse[0].hooks[0].command | contains($root)) and
        (.["loom-guards"].Stop[0].command | contains("guard-agy-bridge.sh"))
    ' "$h/.gemini/config/hooks.json")" "Tier-2 default (${r:-none}) wires hooks.json to guard-agy-bridge.sh"
    assert_eq "600" "$(mode_of "$h/.gemini/config/hooks.json")" "hooks.json is mode 600"
done

# When LOOM_WORKTREE_PATH is set in Tier-2 mode, write_file is scoped to it.
set +e
out="$(AGY_TEST_ROLE=builder AGY_TEST_WORKTREE="$WORKTREE" launch "$T2")"
rc=$?
set -e
assert_eq "0" "$rc" "Tier-2 builder with LOOM_WORKTREE_PATH succeeds"
h="$(home_of "$out")"
assert_eq 'true' "$(jq -e --arg wt "$PHYS_WT" '
    (.permissions.allow | index("write_file(" + $wt + ")") != null) and
    (.permissions.allow | index("command(*)") != null)
' "$h/settings.json")" "Tier-2 builder with worktree scopes write_file to worktree"

# Missing guard-agy-bridge.sh fails closed at exit 78 in Tier-2 hooks mode.
mv "$FAKE_ROOT/.loom/hooks/guard-agy-bridge.sh" "$FAKE_ROOT/.loom/hooks/guard-agy-bridge.sh.away"
MISSING_BR="$TMPROOT/homes-missing-bridge"
mkdir -p "$MISSING_BR"
set +e
out="$(launch "$MISSING_BR")"
rc=$?
set -e
mv "$FAKE_ROOT/.loom/hooks/guard-agy-bridge.sh.away" "$FAKE_ROOT/.loom/hooks/guard-agy-bridge.sh"
assert_eq "78" "$rc" "Tier-2 refuses at 78 when guard-agy-bridge.sh is missing"
assert_contains "$out" "guard-agy-bridge.sh" "refusal names missing guard-agy-bridge.sh"
assert_eq "0" "$(count_homes "$MISSING_BR")" "no isolated HOME created when bridge missing"

# Effort forwarding (LOOM_EFFORT and explicit --effort) bypasses spawn-generic stripping.
EFF_DIR="$TMPROOT/homes-effort"
mkdir -p "$EFF_DIR"
set +e
out="$(AGY_TEST_EFFORT=high launch "$EFF_DIR")"
rc=$?
set -e
assert_eq "0" "$rc" "LOOM_EFFORT=high launch succeeds"
assert_contains "$(stub_argv "$out")" "--effort high" "LOOM_EFFORT=high reaches agy argv"

set +e
out="$(AGY_TEST_EXTRA_ARGV="--effort=xhigh" launch "$EFF_DIR")"
rc=$?
set -e
assert_eq "0" "$rc" "explicit --effort=xhigh launch succeeds"
assert_contains "$(stub_argv "$out")" "--effort xhigh" "explicit --effort=xhigh reaches agy argv"

# Env forwarding: LOOM_AGENT_SESSION_PID, GIT_CONFIG_GLOBAL, GH_CONFIG_DIR, LOOM_GH_GATEWAY_DIR, OAuth seeding.
ORIG_HOME_FX="$TMPROOT/orig-home"
mkdir -p "$ORIG_HOME_FX/.config/gh" "$ORIG_HOME_FX/.gemini/antigravity-cli"
printf '[user]\n\tname = Test\n' > "$ORIG_HOME_FX/.gitconfig"
printf '{"token":"dummy-oauth"}\n' > "$ORIG_HOME_FX/.gemini/antigravity-cli/antigravity-oauth-token"
ENV_FWD_TMP="$TMPROOT/homes-env-fwd"
mkdir -p "$ENV_FWD_TMP"
set +e
out="$(cd "$FAKE_ROOT" && env -u LOOM_GENERIC_CLI_BIN -u LOOM_GENERIC_PROMPT_FLAG \
    -u GEMINI_API_KEY -u GIT_CONFIG_GLOBAL -u GH_CONFIG_DIR -u LOOM_AGY_CONTAINMENT \
    HOME="$ORIG_HOME_FX" TMPDIR="$ENV_FWD_TMP" PATH="$MOCK_BIN:$PATH" \
    LOOM_GH_GATEWAY_DIR="$TMPROOT/gw" LOOM_SPAWN_WORKER_DAEMON_BIN="$LOOM_DAEMON_SELF_BIN" \
    LOOM_SWEEP_NICE=0 bash "$SPAWN_AGY" -p "hi" 2>&1)"
rc=$?
set -e
assert_eq "0" "$rc" "env forwarding + keyless OAuth launch exits 0"
assert_contains "$out" "stub-agy: git-config-global=$ORIG_HOME_FX/.gitconfig" "GIT_CONFIG_GLOBAL defaults to caller .gitconfig"
assert_contains "$out" "stub-agy: gh-config-dir=$ORIG_HOME_FX/.config/gh" "GH_CONFIG_DIR defaults to caller .config/gh"
assert_contains "$out" "stub-agy: gh-gateway-dir=$TMPROOT/gw" "LOOM_GH_GATEWAY_DIR forwarded"
ENV_H="$(home_of "$out")"
if [[ "$(printf '%s\n' "$out" | sed -n 's/^stub-agy: session-pid=//p')" =~ ^[1-9][0-9]*$ ]]; then
    pass "LOOM_AGENT_SESSION_PID exported"
else
    fail "LOOM_AGENT_SESSION_PID exported (got: $out)"
fi
assert_eq "400" "$(mode_of "$ENV_H/.gemini/antigravity-cli/antigravity-oauth-token")" "OAuth token seeded read-only (0400)"
assert_eq "null" "$(jq -r '.modelProvider // "null"' "$ENV_H/settings.json")" "keyless OAuth omits modelProvider=gemini"

echo ""
echo "Testing opt-in legacy --native-mcp policy profile follows runtimeRequirements (#16158)..."
# When opted in via LOOM_AGY_CONTAINMENT=native-mcp (or --native-mcp), Builder, Doctor,
# and Judge get the legacy worker MCP policy and non-worker roles keep read-only.

# expect_profile <role> <worker|read-only> <label> — launch under native-mcp as
# <role> from the worktree and assert the policy profile the launch wrote.
expect_profile() {
    local out home rc
    set +e
    out="$(AGY_TEST_CONTAINMENT=native-mcp AGY_TEST_ROLE="$1" AGY_TEST_WORKTREE="$WORKTREE" launch "$MATRIX")"
    rc=$?
    set -e
    assert_eq "0" "$rc" "$3: the launch reaches the stub agy"
    home="$(home_of "$out")"
    if [[ -f "$home/.gemini/config/mcp_config.json" ]]; then
        if [[ "$2" == worker ]]; then pass "$3: the guarded MCP server is registered"; else fail "$3: no MCP server is registered"; fi
    else
        if [[ "$2" == read-only ]]; then pass "$3: no MCP server is registered"; else fail "$3: the guarded MCP server is registered"; fi
    fi
    if [[ "$2" == worker ]]; then
        assert_eq '["write_file(*)","command(*)"]' "$(jq -Sc '.permissions.deny' "$home/settings.json")" \
            "$3: native writes and commands stay denied and no mcp(*) deny is written"
    else
        assert_eq '["write_file(*)","command(*)","mcp(*)"]' "$(jq -Sc '.permissions.deny' "$home/settings.json")" \
            "$3: the read-only denials are unchanged"
    fi
}
MATRIX="$TMPROOT/homes-matrix"
mkdir -p "$MATRIX"
expect_profile doctor worker "Doctor (worktreeIsolation + loomControl)"
expect_profile judge worker "Judge (loomControl)"
expect_profile development-worker worker "the development-worker alias, admitted against Builder's manifest"
expect_profile pr-fixer worker "the pr-fixer alias, admitted against Doctor's manifest"
expect_profile sweep-lifecycle worker "a sweep-lifecycle launch, admitted against Builder's manifest"
expect_profile Builder worker "a role name matched case-insensitively"
mkdir -p "$FAKE_ROOT/.loom-project/roles"
printf '{"runtimeRequirements":["loomControl"]}\n' > "$FAKE_ROOT/.loom-project/roles/curator.json"
AGY_TEST_CONTAINMENT=native-mcp AGY_TEST_WORKSPACE="$FAKE_ROOT" expect_profile curator worker "the project role manifest takes precedence"
rm "$FAKE_ROOT/.loom-project/roles/curator.json"
expect_profile curator read-only "Curator (no runtimeRequirements)"
expect_profile guide read-only "Guide (no runtimeRequirements)"
expect_profile architect read-only "Architect (no runtimeRequirements)"
expect_profile champion read-only "Champion (no runtimeRequirements)"
expect_profile sweep-lease-renew read-only "a name that is not a role"
expect_profile "" read-only "a launch with no role at all (the pilot's read-only prompt)"

echo ""
echo "Testing a worker-role launch writes the worker policy and this launch's guarded MCP server..."
# The worktree path carries a space, the edge the issue lists: it has to
# reach the read rule, the server's arguments and its cwd as one intact
# string. The server is named after the per-launch HOME, so it is unique per
# launch; --workspace is the checkout the launch belongs to (git's common
# directory, with LOOM_WORKSPACE unset) and --cwd the worktree, the shape
# the Kimi binding passes.
WK="$TMPROOT/homes-worker"
mkdir -p "$WK"
set +e
out="$(AGY_TEST_CONTAINMENT=native-mcp AGY_TEST_ROLE=builder AGY_TEST_WORKTREE="$WORKTREE" launch "$WK")"
rc=$?
set -e
assert_eq "0" "$rc" "a Builder launch that names its worktree reaches the stub agy and exits with its status"
assert_contains "$out" "stub-agy: settings=ok" "the worker launch still hands over the gemini settings file"
assert_contains "$out" "--sandbox" "--sandbox stays on a worker launch's argv"
assert_contains "$out" "--output-format stream-json" "the stream stays on a worker launch's argv (#16152)"
WK_HOME="$(home_of "$out")"
SERVER="$(basename "$WK_HOME")"
case "$SERVER" in
  loom-agy-??????) pass "the server is named after the per-launch HOME, unique per launch" ;;
  *) fail "the server is named after the per-launch HOME, unique per launch (got: '$SERVER')" ;;
esac
assert_eq "$(jq -Scn --arg wt "$PHYS_WT" --arg srv "$SERVER" \
    '{modelProvider: "gemini", agentMode: "", toolPermission: "request-review",
      permissions: {allow: ["read_file(\($wt))", "mcp(\($srv)/*)"], deny: ["write_file(*)", "command(*)"]}}')" \
    "$(jq -Sc . "$WK_HOME/settings.json")" \
    "the worker policy: the worktree readable, ONLY this launch's server allowed, native writes and commands denied, no mcp(*) deny"
assert_eq "$(cat "$WK_HOME/settings.json")" "$(cat "$WK_HOME/.gemini/antigravity-cli/settings.json")" \
    "the same worker policy sits at the CLI's default settings location"
MCP_JSON="$WK_HOME/.gemini/config/mcp_config.json"
assert_eq "1" "$(jq '.mcpServers | length' "$MCP_JSON")" "exactly one MCP server is registered"
assert_eq "$SERVER" "$(jq -r '.mcpServers | keys[0]' "$MCP_JSON")" "it is the server the allow rule names"
assert_eq "$LOOM_DAEMON_SELF_BIN" "$(jq -r ".mcpServers[\"$SERVER\"].command" "$MCP_JSON")" \
    "its command is the daemon binary whose floor this launch verified"
assert_eq "$(jq -Scn --arg root "$PHYS_ROOT" --arg wt "$PHYS_WT" '["native-mcp", "--workspace", $root, "--cwd", $wt]')" \
    "$(jq -Sc ".mcpServers[\"$SERVER\"].args" "$MCP_JSON")" \
    "the worktree path reaches the server as it expects: --workspace is the checkout, --cwd the worktree"
assert_eq "$PHYS_WT" "$(jq -r ".mcpServers[\"$SERVER\"].cwd" "$MCP_JSON")" "the server's own cwd is the worktree"
assert_eq "$(jq -Scn --arg root "$PHYS_ROOT" --arg bin "$LOOM_DAEMON_SELF_BIN" --arg guard "$PHYS_ROOT/.loom/hooks" \
    '{LOOM_WORKSPACE: $root, LOOM_NATIVE_TOOL_BIN: $bin, LOOM_NATIVE_GUARD_DIR: $guard, LOOM_DAEMON_SELF_BIN: $bin}')" \
    "$(jq -Sc ".mcpServers[\"$SERVER\"].env" "$MCP_JSON")" \
    "the server's environment names the root, the tool binary, the daemon its guard hooks call and the guard directory (.loom/hooks)"
assert_eq "false" "$(jq -r ".mcpServers[\"$SERVER\"].disabled" "$MCP_JSON")" "the server is enabled"
assert_not_contains "$(cat "$MCP_JSON")" "GEMINI" "no credential variable is named in the registration"
assert_eq "600" "$(mode_of "$MCP_JSON")" "the registration is owner-only"
assert_eq "700" "$(mode_of "$WK_HOME/.gemini/config")" "its directory is owner-only"
assert_eq "600" "$(mode_of "$WK_HOME/settings.json")" "the policy file is owner-only"

# A read-only launch writes no registration at all.
RO="$TMPROOT/homes-readonly"
mkdir -p "$RO"
set +e
out="$(AGY_TEST_CONTAINMENT=native-mcp launch "$RO")"
rc=$?
set -e
assert_eq "0" "$rc" "a launch with no role reaches the stub agy"
RO_HOME="$(home_of "$out")"
assert_eq "absent" "$(printf '%s\n' "$out" | sed -n 's/^stub-agy: mcp-config=//p')" "a read-only launch registers no MCP server"
assert_eq "$(jq -Scn --arg ws "$PHYS_ROOT" \
    '{modelProvider: "gemini", agentMode: "", toolPermission: "request-review",
      permissions: {allow: ["read_file(\($ws))"], deny: ["write_file(*)", "command(*)", "mcp(*)"]}}')" \
    "$(jq -Sc . "$RO_HOME/settings.json")" \
    "the read-only policy is unchanged: the launch directory readable, writes, commands and every MCP tool denied"

echo ""
echo "Testing the workspace root and guard directory of the server registration..."
# LOOM_WORKSPACE names the root when the dispatcher set it; the guard
# directory is an inherited LOOM_NATIVE_GUARD_DIR, else the installed hooks,
# else defaults/hooks — the daemon's own `guard::directory` rule.
mkdir -p "$TMPROOT/elsewhere" "$FAKE_ROOT/.loom/hooks" "$MATRIX"
ELSEWHERE="$(cd "$TMPROOT/elsewhere" && pwd -P)"
set +e
out="$(AGY_TEST_CONTAINMENT=native-mcp AGY_TEST_ROLE=builder AGY_TEST_WORKTREE="$WORKTREE" AGY_TEST_WORKSPACE="$ELSEWHERE" launch "$MATRIX")"
rc=$?
set -e
assert_eq "0" "$rc" "a Builder launch with LOOM_WORKSPACE set reaches the stub agy"
srv="$(basename "$(home_of "$out")")"
jq -r ".mcpServers[\"$srv\"].args[2], .mcpServers[\"$srv\"].env.LOOM_WORKSPACE, .mcpServers[\"$srv\"].env.LOOM_NATIVE_GUARD_DIR" \
    "$(home_of "$out")/.gemini/config/mcp_config.json" >"$MATRIX/roots.txt"
assert_eq "$(printf '%s\n' "$ELSEWHERE" "$ELSEWHERE" "$ELSEWHERE/defaults/hooks")" "$(cat "$MATRIX/roots.txt")" \
    "LOOM_WORKSPACE is the server's --workspace and LOOM_WORKSPACE, and the guard directory follows it"
set +e
out="$(AGY_TEST_CONTAINMENT=native-mcp AGY_TEST_ROLE=builder AGY_TEST_WORKTREE="$WORKTREE" launch "$MATRIX")"
rc=$?
set -e
assert_eq "0" "$rc" "a Builder launch with LOOM_WORKSPACE unset reaches the stub agy"
srv="$(basename "$(home_of "$out")")"
assert_eq "$PHYS_ROOT/.loom/hooks" \
    "$(jq -r ".mcpServers[\"$srv\"].env.LOOM_NATIVE_GUARD_DIR" "$(home_of "$out")/.gemini/config/mcp_config.json")" \
    "with no LOOM_NATIVE_GUARD_DIR and an installed .loom/hooks, that is the guard directory"
set +e
out="$(AGY_TEST_CONTAINMENT=native-mcp AGY_TEST_ROLE=builder AGY_TEST_WORKTREE="$WORKTREE" AGY_TEST_GUARD_DIR="$TMPROOT/pinned-hooks" launch "$MATRIX")"
rc=$?
set -e
assert_eq "0" "$rc" "a Builder launch with LOOM_NATIVE_GUARD_DIR set reaches the stub agy"
srv="$(basename "$(home_of "$out")")"
assert_eq "$TMPROOT/pinned-hooks" \
    "$(jq -r ".mcpServers[\"$srv\"].env.LOOM_NATIVE_GUARD_DIR" "$(home_of "$out")/.gemini/config/mcp_config.json")" \
    "an inherited LOOM_NATIVE_GUARD_DIR is passed through to the server"

echo ""
echo "Testing a worker-role launch with an unusable worktree path refuses at 78 before anything is created..."
# The guarded tools run in LOOM_WORKTREE_PATH and the read rule names it, so
# a worker-role launch that cannot state it refuses before the per-launch
# HOME exists: unset, relative, missing, a control character, or a character
# the read_file(<path>) rule cannot quote. This is also what keeps a
# roleDraw or preference entry naming agy for a worker role from launching
# anything: no dispatched child is pinned to a worktree path (recorded
# decision, #16159), so this refusal is the only gate until the live Builder
# and Judge runs lift the restriction.
mkdir -p "$FAKE_ROOT/star[*]" "$FAKE_ROOT/bracket[1]" "$FAKE_ROOT/brace{1}" "$FAKE_ROOT/paren(1)" \
    "$FAKE_ROOT/wt"$'\n'"line"
REFUSE_SEQ=0
# expect_refused <label> <needle> <role> <worktree> [workspace]
expect_refused() {
    local label="$1" needle="$2" dir out rc
    REFUSE_SEQ=$((REFUSE_SEQ + 1))
    dir="$TMPROOT/refuse-$REFUSE_SEQ"
    mkdir -p "$dir"
    set +e
    out="$(AGY_TEST_CONTAINMENT=native-mcp AGY_TEST_ROLE="$3" AGY_TEST_WORKTREE="$4" AGY_TEST_WORKSPACE="${5:-}" launch "$dir")"
    rc=$?
    set -e
    assert_eq "78" "$rc" "$label: exits 78"
    assert_contains "$out" "spawn-agy: refusing to launch (exit 78)" "$label: the adapter's refusal names itself"
    assert_contains "$out" "$needle" "$label: the refusal names the cause"
    assert_contains "$out" "REMEDIATION" "$label: includes a remediation"
    assert_not_contains "$out" "stub-agy:" "$label: the CLI never ran"
    assert_eq "0" "$(count_homes "$dir")" "$label: no per-launch HOME was created"
}
expect_refused "a Builder launch with no worktree path" "LOOM_WORKTREE_PATH is unset" builder ""
expect_refused "a Judge launch with no worktree path" "LOOM_WORKTREE_PATH is unset" judge ""
expect_refused "a relative worktree path" "is relative" builder "wt issue-42"
expect_refused "a worktree path that is not a directory" "is not an existing directory" builder "$FAKE_ROOT/does-not-exist"
expect_refused "a worktree path with a newline" "control character" builder "$FAKE_ROOT/wt"$'\n'"line"
expect_refused "a worktree path with a glob star" "cannot quote" builder "$FAKE_ROOT/star[*]"
expect_refused "a worktree path with a glob bracket" "cannot quote" builder "$FAKE_ROOT/bracket[1]"
expect_refused "a worktree path with a brace" "cannot quote" builder "$FAKE_ROOT/brace{1}"
expect_refused "a worktree path with a parenthesis" "cannot quote" builder "$FAKE_ROOT/paren(1)"
expect_refused "a relative workspace root" "is relative" builder "$WORKTREE" "relative/ws"
expect_refused "a workspace root that is not a directory" "is not an existing directory" builder "$WORKTREE" "$FAKE_ROOT/no-such-root"
# A named role whose manifest cannot be read: the policy cannot be determined
# and a guess could hand a worker a read-only run that still exits 0.
mv "$FAKE_ROOT/.loom/roles/builder.json" "$FAKE_ROOT/.loom/roles/builder.json.away"
expect_refused "a Builder launch whose role manifest is missing" "could not be read as JSON" builder "$WORKTREE"
mv "$FAKE_ROOT/.loom/roles/builder.json.away" "$FAKE_ROOT/.loom/roles/builder.json"
printf '{"runtimeRequirements": "worktreeIsolation"}\n' >"$FAKE_ROOT/.loom/roles/doctor.json"
expect_refused "a Doctor launch whose runtimeRequirements is not an array" "cannot be determined" doctor "$WORKTREE"
cp "$AGY_ROLES/doctor.json" "$FAKE_ROOT/.loom/roles/doctor.json"
# The refusals are the worker profile's alone: the same inputs under a
# read-only launch never reach them, because no path enters that policy
# beyond the launch directory.
set +e
out="$(AGY_TEST_CONTAINMENT=native-mcp AGY_TEST_ROLE=curator AGY_TEST_WORKTREE="$FAKE_ROOT/does-not-exist" launch "$MATRIX")"
rc=$?
set -e
assert_eq "0" "$rc" "a Curator launch ignores LOOM_WORKTREE_PATH: the read-only policy names no worktree"
expect_profile builder worker "the Builder manifest restored after the refusal cases"

echo ""
echo "Testing the adapter docs no longer call agy poolless..."
DOC="$SCRIPTS_DIR/../docs/runtime-adapters.md"
assert_doc_contains "$DOC" 'composes the binary gate with the' \
    "runtime-adapters.md says agy's tap composes the binary gate with a pool check"
assert_doc_lacks "$DOC" 'operator-defined) has no credential pool, so' \
    "runtime-adapters.md no longer states that every tier-3 runtime has no credential pool"
# The table runs from its heading to the next same-level heading (a blank line
# separates the heading from the rows, so a blank-line range would be empty).
ADAPTER_TABLE="$(sed -n '/^### Adapter status/,/^### Tier 3/p' "$DOC")"
assert_contains "$ADAPTER_TABLE" 'defaults/scripts/spawn-agy.sh' \
    "the Adapter status table has an agy row"

echo ""
echo "Testing the docs and the manifest say a bare agy launch journals no usage span (#16206)..."
assert_doc_contains "$DOC" 'journals no `loom.runtime.usage` or `usage_missing` span' \
    "runtime-adapters.md says a bare pooled agy launch journals no usage or usage_missing span"
assert_doc_contains "$DOC" '`LOOM_RUNTIME_<ROLE>=agy`' \
    "runtime-adapters.md names the pinned role tick as the agy launch that journals a span"
assert_doc_contains "$AGY_MANIFEST" 'journals no `loom.runtime.usage` or `usage_missing` span' \
    "the agy manifest note says a bare -p launch journals no usage or usage_missing span"
assert_doc_contains "$AGY_MANIFEST" '`LOOM_RUNTIME_<ROLE>=agy`' \
    "the agy manifest note names the pinned role tick as the launch that journals a span"

echo ""
echo "Testing the docs and the manifest say the stream is on every launch's argv (#16152)..."
assert_doc_contains "$DOC" 'passes `--output-format stream-json` itself' \
    "runtime-adapters.md says the agy adapter passes the stream-json itself"
assert_doc_contains "$DOC" 'stream-json-1.5.18-6386224290725888.jsonl' \
    "runtime-adapters.md names the recorded stream fixture the usage reader is tested against"
assert_doc_contains "$AGY_MANIFEST" '+ `--output-format stream-json` argv come from spawn-agy.sh' \
    "the agy manifest note names the stream as part of the guarded argv"
assert_doc_contains "$DOC" 'prints only the canonical alias' \
    "runtime-adapters.md records that spawn-agy.sh prints only the canonical alias statement onto stderr"

echo ""
echo "Testing headless launches copy only this launch's resolved model-alias line onto stderr (#16152 AC 4)..."
ALIAS_BIN="$TMPROOT/alias-bin"
mkdir -p "$ALIAS_BIN"
cat >"$ALIAS_BIN/agy" <<'MOCK_ALIAS'
#!/usr/bin/env bash
set -euo pipefail
# Prove `# LOOM_CLI_START` has already reached stderr BEFORE `agy` exits (no
# buffering around `spawn-generic-launch.sh`), and `.loom-pid` is live during
# the run.
marker_state="absent"
if [[ -r "$HOME/.loom-pid" ]] && kill -0 "$(cat "$HOME/.loom-pid" 2>/dev/null)" 2>/dev/null; then
    marker_state="live"
fi
cli_start_live="no"
if [[ -n "${AGY_TEST_STDERR_FILE:-}" && -f "$AGY_TEST_STDERR_FILE" ]] && \
    grep -q '^# LOOM_CLI_START runtime=agy$' "$AGY_TEST_STDERR_FILE" 2>/dev/null; then
    cli_start_live="yes"
fi
case "${AGY_STUB_LOG_MODE:-gemini}" in
    gemini)
        mkdir -p "$HOME/.gemini/antigravity-cli/log"
        cat >"$HOME/.gemini/antigravity-cli/log/cli-20261202_021225.log" <<'LOGEOF'
I1202 02:12:25.100000       1 main.go:42] PRIVATE_CLI_LOG_CANARY_NEVER_COPY
{"event":"step_update","text_delta":"model alias \"gemini-4-neon\" resolved to \"evil-json-model\""}
I1202 02:12:25.200000       1 bad.go:10] model alias "bad id" resolved to "evil-space-model"
I1202 02:12:25.293054       1 model_resolver.go:155] SAME_LINE_PRIVATE_PREFIX_CANARY model alias "gemini-4-neon" resolved to "gemini-4-neon-medium" SAME_LINE_PRIVATE_SUFFIX_CANARY
I1202 02:12:26.000000       1 model_resolver.go:155] model alias "gemini-4-neon" resolved to "second-alias-must-not-copy"
I1202 02:12:32.751100       1 session.go:210] TRAILING_PRIVATE_CANARY_NEVER_COPY
LOGEOF
        ;;
    home-log)
        mkdir -p "$HOME/log"
        printf 'I1202 02:12:25.100000 1 auth.go:1] HOME_LOG_PRIVATE_CANARY\nmodel alias "gemini-4-neon" resolved to "gemini-4-neon-high"\n' \
            >"$HOME/log/cli-20261202_021225.log"
        ;;
    oversized)
        mkdir -p "$HOME/log"
        {
            printf '{"event":"step_update","text_delta":"'
            dd if=/dev/zero bs=8192 count=1024 2>/dev/null | tr '\000' x
            printf '%s\n' ' model alias \"gemini-4-neon\" resolved to \"oversized-json\""}'
            printf '%8192s' ''
            printf 'model alias "gemini-4-neon" resolved to "oversized-diagnostic"\n'
            # An unterminated short record at EOF is still eligible.
            printf '%s' 'model alias "gemini-4-neon" resolved to "late-alias"'
        } >"$HOME/log/cli-20261202_021225.log"
        ;;
    both-dirs)
        mkdir -p "$HOME/.gemini/antigravity-cli/log" "$HOME/log"
        printf 'model alias "gemini-4-neon" resolved to "first-dir-alias"\n' \
            >"$HOME/.gemini/antigravity-cli/log/cli-20261202_021225.log"
        printf 'model alias "gemini-4-neon" resolved to "second-dir-must-not-copy"\n' \
            >"$HOME/log/cli-20261202_021225.log"
        ;;
    no-alias)
        mkdir -p "$HOME/.gemini/antigravity-cli/log"
        printf 'I1202 02:12:25.100000 1 main.go:42] ONLY_PRIVATE_LINES_HERE\n' \
            >"$HOME/.gemini/antigravity-cli/log/cli-20261202_021225.log"
        ;;
    none)
        ;;
esac
if [[ "${AGY_STUB_INTERACTIVE_PROBE:-0}" == "1" ]]; then
    if [[ "$$" == "$(cat "$HOME/.loom-pid" 2>/dev/null)" ]]; then
        echo "interactive-exec=yes"
    else
        echo "interactive-exec=no (self=$$ marker=$(cat "$HOME/.loom-pid" 2>/dev/null))"
    fi
    exit 0
fi
printf '{"event":"init","init":{"model":"gemini-4-neon"}}\n'
printf '{"event":"step_update","marker":"%s","cli_start_live":"%s"}\n' "$marker_state" "$cli_start_live"
exit "${AGY_STUB_EXIT:-0}"
MOCK_ALIAS
chmod +x "$ALIAS_BIN/agy"

# run_alias_case <tmpdir> <stdout_file> <stderr_file> [spawn-agy args...]
run_alias_case() {
    local tmpd="$1" out_f="$2" err_f="$3"
    shift 3
    (cd "$FAKE_ROOT" && env -u LOOM_GENERIC_CLI_BIN \
        -u LOOM_GENERIC_PROMPT_FLAG -u LOOM_ROLE -u LOOM_WORKTREE_PATH \
        -u LOOM_WORKSPACE -u LOOM_NATIVE_GUARD_DIR \
        PATH="$ALIAS_BIN:$PATH" TMPDIR="$tmpd" \
        AGY_TEST_STDERR_FILE="$err_f" \
        AGY_STUB_LOG_MODE="${AGY_STUB_LOG_MODE:-gemini}" \
        AGY_STUB_EXIT="${AGY_STUB_EXIT:-0}" \
        AGY_STUB_INTERACTIVE_PROBE="${AGY_STUB_INTERACTIVE_PROBE:-0}" \
        LOOM_GENERIC_NO_EXEC="${AGY_TEST_NO_EXEC:-}" \
        LOOM_MODEL="gemini-4-neon" \
        LOOM_SPAWN_WORKER_DAEMON_BIN="$LOOM_DAEMON_SELF_BIN" \
        LOOM_SWEEP_NICE="${AGY_TEST_SWEEP_NICE:-0}" \
        bash "$SPAWN_AGY" "$@" >"$out_f" 2>"$err_f")
}

ALIAS_HOMES="$TMPROOT/homes-alias"
mkdir -p "$ALIAS_HOMES/c1" "$ALIAS_HOMES/c2" "$ALIAS_HOMES/c3" "$ALIAS_HOMES/c4" "$ALIAS_HOMES/c5" "$ALIAS_HOMES/c6" "$ALIAS_HOMES/c7"
EXPECTED_ALIAS='model alias "gemini-4-neon" resolved to "gemini-4-neon-medium"'

# 1. Standard `.gemini/antigravity-cli/log/cli-*.log` under LOOM_SWEEP_NICE=1:
#    copies only the first valid non-`{` alias line to stderr, streams
#    `# LOOM_CLI_START` live before `agy` exits, keeps `.loom-pid` live during
#    the run and gone after, and leaves stdout free of the alias line.
set +e
AGY_TEST_SWEEP_NICE=1 AGY_STUB_LOG_MODE=gemini \
    run_alias_case "$ALIAS_HOMES/c1" "$TMPROOT/c1.out" "$TMPROOT/c1.err" -p "hi"
rc=$?
set -e
c1_out="$(cat "$TMPROOT/c1.out")"
c1_err="$(cat "$TMPROOT/c1.err")"
assert_eq "0" "$rc" "headless launch with CLI alias log exits 0"
assert_contains "$c1_out" '"marker":"live"' ".loom-pid is live during the headless child run (LOOM_SWEEP_NICE=1)"
assert_contains "$c1_out" '"cli_start_live":"yes"' "# LOOM_CLI_START reaches stderr live before agy exits (unbuffered)"
assert_contains "$c1_err" "$EXPECTED_ALIAS" "the resolved model-alias line is copied onto stderr"
assert_eq "1" "$(grep -Fc 'model alias "' "$TMPROOT/c1.err" || true)" "at most one model-alias line is emitted onto stderr"
assert_not_contains "$c1_out" "model alias" "the model-alias line is never emitted onto stdout"
for canary in PRIVATE_CLI_LOG_CANARY_NEVER_COPY TRAILING_PRIVATE_CANARY_NEVER_COPY SAME_LINE_PRIVATE_PREFIX_CANARY SAME_LINE_PRIVATE_SUFFIX_CANARY model_resolver.go evil-json-model evil-space-model second-alias-must-not-copy; do
    assert_not_contains "$c1_err" "$canary" "stderr excludes private/decoy CLI log text ($canary)"
    assert_not_contains "$c1_out" "$canary" "stdout excludes private/decoy CLI log text ($canary)"
done
c1_pid="$(cat "$(echo "$ALIAS_HOMES/c1"/loom-agy-*)/.loom-pid" 2>/dev/null || true)"
set +e
kill -0 "$c1_pid" 2>/dev/null
c1_alive=$?
set -e
assert_eq "1" "$c1_alive" ".loom-pid process is gone after the headless launch exits"

# 2. Fallback `$HOME/log/cli-*.log` path works identically.
set +e
AGY_STUB_LOG_MODE=home-log \
    run_alias_case "$ALIAS_HOMES/c2" "$TMPROOT/c2.out" "$TMPROOT/c2.err" --prompt=hi
rc=$?
set -e
assert_eq "0" "$rc" "headless --prompt= launch with \$HOME/log/cli-*.log exits 0"
assert_contains "$(cat "$TMPROOT/c2.err")" 'model alias "gemini-4-neon" resolved to "gemini-4-neon-high"' \
    "resolved alias line from \$HOME/log/cli-*.log is copied onto stderr"
assert_not_contains "$(cat "$TMPROOT/c2.err")" "HOME_LOG_PRIVATE_CANARY" \
    "private lines in \$HOME/log/cli-*.log are never copied"
assert_not_contains "$(cat "$TMPROOT/c2.out")" "model alias" \
    "stdout stays free of the alias line under --prompt="

# 3. Non-zero exit code preserved (both with an alias log and with no log at all).
set +e
AGY_STUB_LOG_MODE=gemini AGY_STUB_EXIT=23 \
    run_alias_case "$ALIAS_HOMES/c3" "$TMPROOT/c3.out" "$TMPROOT/c3.err" -p "hi"
rc=$?
set -e
assert_eq "23" "$rc" "non-zero child exit code (23) is preserved when an alias line is copied"
assert_contains "$(cat "$TMPROOT/c3.err")" "$EXPECTED_ALIAS" \
    "alias line is still copied when the child exits non-zero"

set +e
AGY_STUB_LOG_MODE=none AGY_STUB_EXIT=17 \
    run_alias_case "$ALIAS_HOMES/c4" "$TMPROOT/c4.out" "$TMPROOT/c4.err" -p "hi"
rc=$?
set -e
assert_eq "17" "$rc" "non-zero child exit code (17) is preserved when no CLI log exists"
assert_not_contains "$(cat "$TMPROOT/c4.err")" "model alias" "no alias line emitted when no CLI log exists"

# 4. Missing-alias and missing-log silent no-op on exit 0.
set +e
AGY_STUB_LOG_MODE=no-alias \
    run_alias_case "$ALIAS_HOMES/c5" "$TMPROOT/c5.out" "$TMPROOT/c5.err" -p "hi"
rc=$?
set -e
assert_eq "0" "$rc" "CLI log with no alias line is a silent no-op (exit 0)"
assert_not_contains "$(cat "$TMPROOT/c5.err")" "ONLY_PRIVATE_LINES_HERE" "private CLI log lines are not copied when no alias line matches"
assert_not_contains "$(cat "$TMPROOT/c5.err")" "model alias" "nothing alias-shaped is emitted when no alias line matches"

# 5. Interactive (no -p/--prompt) and LOOM_GENERIC_NO_EXEC=1 keep `exec`.
set +e
AGY_STUB_LOG_MODE=none AGY_STUB_INTERACTIVE_PROBE=1 \
    run_alias_case "$ALIAS_HOMES/c6" "$TMPROOT/c6.out" "$TMPROOT/c6.err"
rc=$?
set -e
assert_eq "0" "$rc" "interactive launch (no -p/--prompt) exits 0"
assert_contains "$(cat "$TMPROOT/c6.out")" "interactive-exec=yes" \
    "interactive launch keeps pid-preserving exec down the adapter chain"

set +e
AGY_STUB_LOG_MODE=gemini AGY_TEST_NO_EXEC=1 \
    run_alias_case "$ALIAS_HOMES/c7" "$TMPROOT/c7.out" "$TMPROOT/c7.err" -p "hi"
rc=$?
set -e
assert_eq "0" "$rc" "LOOM_GENERIC_NO_EXEC=1 exits 0"
assert_contains "$(cat "$TMPROOT/c7.out")" "spawn-generic would-exec: agy" \
    "LOOM_GENERIC_NO_EXEC=1 still surfaces the resolved argv without running agy"

# 6. A match in both supported log directories: the first directory wins.
mkdir -p "$ALIAS_HOMES/c8"
set +e
AGY_STUB_LOG_MODE=both-dirs \
    run_alias_case "$ALIAS_HOMES/c8" "$TMPROOT/c8.out" "$TMPROOT/c8.err" -p "hi"
rc=$?
set -e
assert_eq "0" "$rc" "launch with alias matches in both log directories exits 0"
assert_contains "$(cat "$TMPROOT/c8.err")" 'resolved to "first-dir-alias"' \
    "the first log directory's alias is the one emitted"
assert_not_contains "$(cat "$TMPROOT/c8.err")" "second-dir-must-not-copy" \
    "a later log directory never overwrites the first match"

# 7. Discard all chunks of large records and preserve the client's exit status.
mkdir -p "$ALIAS_HOMES/c9"
set +e
AGY_STUB_LOG_MODE=oversized AGY_STUB_EXIT=23 \
    run_alias_case "$ALIAS_HOMES/c9" "$TMPROOT/c9.out" "$TMPROOT/c9.err" -p "hi"
rc=$?
set -e
assert_eq "23" "$rc" "large diagnostics preserve the CLI's exit status"
assert_eq 'model alias "gemini-4-neon" resolved to "late-alias"' \
    "$(grep '^model alias ' "$TMPROOT/c9.err" || true)" \
    "large diagnostics are discarded through their newline before parsing the late alias"

echo ""
echo "==================================="
echo "Tests run: $TESTS_RUN, Passed: $TESTS_PASSED, Failed: $TESTS_FAILED, Skipped: ${TESTS_SKIPPED:-0}"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo "Some tests failed."
    exit 1
fi
echo "All tests passed."
