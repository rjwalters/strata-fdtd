#!/usr/bin/env bash
# test-script-invocation-record.sh — the usage record of the four no-caller
# operator scripts (issue #17622): check-shutdown.sh, validate-roles.sh,
# verify-token-precedence.sh and check-onidle-status.sh.
#
# Each of those scripts now reaches `loom-daemon script-invocation record` as
# its first act. This suite pins the two halves of that bargain:
#
#   1. THE RECORD. A run on a host where this checkout's loom-daemon resolves
#      leaves exactly one journal line naming the script's shipped basename and
#      a timestamp — and nothing about the run (no argument, no environment
#      value, no working directory).
#   2. NOTHING ELSE CHANGES. For every flag and every exit code each script's
#      header documents, stdout, stderr and the exit code are identical to a
#      copy of the script with the record block removed — when the record is
#      written, when no loom-daemon resolves, when the journal cannot be
#      written, and when the resolved binary is too old to know the subcommand
#      and says so loudly, and when recording is switched off.
#
# The reference copy is derived here (the block is cut out of the shipped
# file) rather than read from git, so the suite is hermetic and stays
# meaningful after this change is itself the tip of main.
#
# Hermetic: no forge, no network. `gh` and `claude` are stubs; the record goes
# to a journal under the suite's temp dir (LOOM_SCRIPT_INVOCATION_DIR), never
# the host's own ~/.loom/script-invocations. Needs a BUILT loom-daemon from
# this checkout (the record is written by Rust), plus jq, git and python3.

set -uo pipefail

TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TESTS_DIR/.." && pwd)"
# shellcheck source=lib/assert.sh
source "$TESTS_DIR/lib/assert.sh"
# shellcheck source=lib/require-daemon-bin.sh
source "$TESTS_DIR/lib/require-daemon-bin.sh"

for tool in jq git python3; do
    command -v "$tool" >/dev/null 2>&1 || { echo "FATAL: $tool is required" >&2; exit 1; }
done

# The shared test library switches the record off for every suite, so a test
# run of a recorded script is never counted as use and never writes under the
# real $HOME. This suite is the one that points it somewhere, per run.
assert_eq "off" "${LOOM_SCRIPT_INVOCATION_DIR:-}" "lib/assert.sh switches the usage record off for suites"

loom_test_require_daemon_bin "$SCRIPTS_DIR" script-invocation
REAL_BIN="$LOOM_DAEMON_SELF_BIN"
# From here on the suite decides, per run, which daemon (if any) resolves.
unset LOOM_DAEMON_SELF_BIN LOOM_DAEMON_BIN LOOM_PREFER_REPO_BUILD

WORK="$(mktemp -d "${TMPDIR:-/tmp}/script-invocation.XXXXXX")"
WORK="$(cd "$WORK" && pwd -P)"
trap 'rm -rf "$WORK"' EXIT

SCRIPTS=(check-shutdown.sh validate-roles.sh verify-token-precedence.sh check-onidle-status.sh)

# --- the reference copies: each script with the record block cut out --------
BASE="$WORK/base"
mkdir -p "$BASE"
ln -s "$SCRIPTS_DIR/lib" "$BASE/lib"
echo "--- reference copies ---"
for script in "${SCRIPTS[@]}"; do
    calls="$(grep -c 'loom_record_script_invocation "' "$SCRIPTS_DIR/$script" || true)"
    assert_eq "1" "$calls" "$script calls the record helper exactly once"
    awk '
        /^# Usage record \(#17622\)/ { cutting = 1 }
        !cutting { print }
        cutting && /^fi$/ { cutting = 0 }
    ' "$SCRIPTS_DIR/$script" >"$BASE/$script"
    chmod +x "$BASE/$script"
    left="$(grep -c 'script-helper\|loom_record_script_invocation' "$BASE/$script" || true)"
    assert_eq "0" "$left" "$script reference copy carries no record block"
    removed=$(( $(wc -l <"$SCRIPTS_DIR/$script") - $(wc -l <"$BASE/$script") ))
    assert_eq "9" "$removed" "$script reference copy differs by the 9-line block only"
done

# --- stub tools --------------------------------------------------------------
STUBS="$WORK/stubs"            # gh + claude
STUBS_NO_CLAUDE="$WORK/stubs2"  # gh only
mkdir -p "$STUBS" "$STUBS_NO_CLAUDE"
cat >"$STUBS/gh" <<'STUB'
#!/usr/bin/env bash
# `gh issue view <n> --json labels --jq '.labels[].name'`
[[ -n "${STUB_GH_LABELS:-}" ]] && printf '%s\n' $STUB_GH_LABELS
exit "${STUB_GH_RC:-0}"
STUB
cp "$STUBS/gh" "$STUBS_NO_CLAUDE/gh"
cat >"$STUBS/claude" <<'STUB'
#!/usr/bin/env bash
# `claude auth status --json`, keychain vs env-token, scripted by STUB_CLAUDE_*.
keychain='{"loggedIn": true, "email": "keychain@example.com"}'
if [[ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]]; then
    [[ "${STUB_CLAUDE_LOGGED_IN:-true}" == "true" ]] && { echo "$keychain"; exit 0; }
    echo '{"loggedIn": false}'; exit 1
fi
case "${STUB_CLAUDE_ENV_MODE:-fail}" in
    fail)  echo '{"loggedIn": false}'; exit 1 ;;
    same)  echo "$keychain" ;;
    other) echo '{"loggedIn": true, "email": "someone-else@example.com"}' ;;
esac
STUB
chmod +x "$STUBS/gh" "$STUBS_NO_CLAUDE/gh" "$STUBS/claude"

# A resolved binary that predates the subcommand, and is noisy about it.
OLD_BIN="$WORK/old-daemon/loom-daemon"
mkdir -p "$(dirname "$OLD_BIN")"
cat >"$OLD_BIN" <<'STUB'
#!/usr/bin/env bash
echo "noise on stdout from an old daemon"
echo "error: unrecognized subcommand 'script-invocation'" >&2
exit 2
STUB
chmod +x "$OLD_BIN"

# The host PATH minus every directory that could answer for loom-daemon or
# claude: "no daemon resolvable" and "claude not installed" must be true on a
# developer machine that has both installed.
SAFE_PATH=""
IFS=':' read -r -a _path_dirs <<<"$PATH"
for dir in "${_path_dirs[@]}"; do
    [[ -n "$dir" && -d "$dir" ]] || continue
    [[ -e "$dir/loom-daemon" || -e "$dir/claude" ]] && continue
    SAFE_PATH="${SAFE_PATH:+$SAFE_PATH:}$dir"
done

# --- the journal -------------------------------------------------------------
JOURNAL="$WORK/journal"
BLOCKER="$WORK/blocker"   # a FILE: a journal dir beneath it cannot be created
: >"$BLOCKER"
FAKE_HOME="$WORK/home"
mkdir -p "$FAKE_HOME"

journal_lines() {
    cat "$JOURNAL"/invocations-*.jsonl 2>/dev/null | wc -l | tr -d ' '
}
last_record() {
    cat "$JOURNAL"/invocations-*.jsonl 2>/dev/null | tail -n 1
}

# --- running a script --------------------------------------------------------
RUN_CWD="$WORK"
STUB_DIR="$STUBS"
RUN_RC=0
RUN_OUT=""
RUN_ERR=""

# _run <variant> <script> [args...]
#   base        the reference copy
#   recorded    the shipped script; this checkout's daemon pinned; journal writable
#   no-daemon   the shipped script; nothing resolves a loom-daemon
#   unwritable  the shipped script; daemon pinned; the journal cannot be created
#   old-daemon  the shipped script; the resolved binary lacks the subcommand
#   off         the shipped script; daemon pinned; LOOM_SCRIPT_INVOCATION_DIR=off
_run() {
    local variant="$1" script="$2"
    shift 2
    local dir="$SCRIPTS_DIR" self_bin="" journal="$JOURNAL"
    case "$variant" in
        base) dir="$BASE" ;;
        recorded) self_bin="$REAL_BIN" ;;
        no-daemon) ;;
        unwritable) self_bin="$REAL_BIN"; journal="$BLOCKER/journal" ;;
        old-daemon) self_bin="$OLD_BIN" ;;
        off) self_bin="$REAL_BIN"; journal="off" ;;
        *) echo "FATAL: unknown variant $variant" >&2; exit 1 ;;
    esac
    RUN_RC=0
    RUN_OUT="$(
        cd "$RUN_CWD" && env \
            -u LOOM_DAEMON_BIN -u LOOM_PROJECT_ROOT -u LOOM_WORKSPACE -u REPO_ROOT \
            -u LOOM_DAEMON_LOG -u CLAUDE_CODE_OAUTH_TOKEN \
            PATH="$STUB_DIR:$SAFE_PATH" HOME="$FAKE_HOME" \
            LOOM_DAEMON_BIN_DIR="$WORK/no-machine-install" \
            LOOM_DAEMON_SELF_BIN="$self_bin" \
            LOOM_SCRIPT_INVOCATION_DIR="$journal" \
            LOOM_CONFIG_DEFAULTS_FILE='' \
            "$dir/$script" "$@" 2>"$WORK/stderr.txt"
    )" || RUN_RC=$?
    RUN_ERR="$(cat "$WORK/stderr.txt")"
}

# same <label> <expected-rc> <script> [args...]
#
# The reference copy must exit <expected-rc>; every variant of the shipped
# script must then match its stdout, stderr and exit code exactly. The
# `recorded` variant must add exactly one journal line naming <script>; no
# other variant may add any.
same() {
    local label="$1" want_rc="$2" script="$3"
    shift 3
    _run base "$script" "$@"
    local base_rc="$RUN_RC" base_out="$RUN_OUT" base_err="$RUN_ERR"
    assert_eq "$want_rc" "$base_rc" "$script $label: exits $want_rc"

    local variant before after
    for variant in recorded no-daemon unwritable old-daemon off; do
        before="$(journal_lines)"
        _run "$variant" "$script" "$@"
        after="$(journal_lines)"
        if [[ "$RUN_RC" == "$base_rc" && "$RUN_OUT" == "$base_out" && "$RUN_ERR" == "$base_err" ]]; then
            pass "$script $label [$variant]: stdout, stderr and exit code unchanged"
        else
            fail "$script $label [$variant]: output differs from the reference copy"
            echo "    rc:     '$base_rc' -> '$RUN_RC'"
            echo "    stdout: '$base_out' -> '$RUN_OUT'"
            echo "    stderr: '$base_err' -> '$RUN_ERR'"
        fi
        if [[ "$variant" == "recorded" ]]; then
            assert_eq "1" "$((after - before))" "$script $label [recorded]: exactly one record"
            assert_eq "$script" "$(last_record | jq -r '.script')" \
                "$script $label [recorded]: the record names the shipped basename"
        else
            assert_eq "0" "$((after - before))" "$script $label [$variant]: no record"
        fi
    done
}

# --- fixtures ----------------------------------------------------------------
# A git workspace with a complete role set.
WS="$WORK/ws"
mkdir -p "$WS/.loom"
git -C "$WS" init -q
role_config() { # <role>...
    local terminals="" role
    for role in "$@"; do
        terminals="${terminals:+$terminals,}{\"id\":\"t-$role\",\"name\":\"$role\",\"roleConfig\":{\"roleFile\":\"$role.md\"}}"
    done
    printf '{"terminals":[%s]}\n' "$terminals"
}
role_config builder judge doctor champion curator >"$WS/.loom/config.json"

# The same, but a Builder with nobody to review its PRs.
WS_WARN="$WORK/ws-warn"
mkdir -p "$WS_WARN/.loom"
role_config builder >"$WS_WARN/.loom/config.json"

# A workspace whose config names no terminals at all.
WS_EMPTY="$WORK/ws-empty"
mkdir -p "$WS_EMPTY/.loom"
echo '{"terminals":[]}' >"$WS_EMPTY/.loom/config.json"

# Not a workspace: no `.loom` here or above (under the suite's temp dir).
NO_WS="$WORK/not-a-workspace"
mkdir -p "$NO_WS"

# ============================================================================
echo ""
echo "--- check-shutdown.sh: exit 0 (signal) / 1 (none), global and per-issue ---"
RUN_CWD="$WS"
same "no signal, no issue" 1 check-shutdown.sh
STUB_GH_LABELS="loom:issue loom:building" same "issue without loom:abort" 1 check-shutdown.sh 42
export STUB_GH_LABELS="loom:building loom:abort"
same "issue with loom:abort" 0 check-shutdown.sh 42
assert_eq "SHUTDOWN:abort:42" "$RUN_OUT" "check-shutdown.sh names the aborted issue"
unset STUB_GH_LABELS
STUB_GH_RC=1 same "forge lookup fails" 1 check-shutdown.sh 42
: >"$WS/.loom/stop-shepherds"
same "global stop file" 0 check-shutdown.sh
assert_eq "SHUTDOWN:global" "$RUN_OUT" "check-shutdown.sh reports the global signal"
same "global stop file wins over an issue" 0 check-shutdown.sh 42
rm -f "$WS/.loom/stop-shepherds"

echo ""
echo "--- validate-roles.sh: --json --strict --quiet --help, exit 0 / 1 / 2 ---"
RUN_CWD="$WS"
same "complete roles" 0 validate-roles.sh
same "complete roles --json" 0 validate-roles.sh --json
same "complete roles --quiet" 0 validate-roles.sh --quiet
same "complete roles --strict" 0 validate-roles.sh --strict
same "--help" 0 validate-roles.sh --help
assert_contains "$RUN_OUT" "--strict" "validate-roles.sh --help still prints its options"
same "unknown option" 1 validate-roles.sh --no-such-option
RUN_CWD="$WS_WARN"
same "missing dependency (warning)" 0 validate-roles.sh
same "missing dependency --quiet" 0 validate-roles.sh --quiet
same "missing dependency --json" 0 validate-roles.sh --json
same "missing dependency --strict" 2 validate-roles.sh --strict
same "missing dependency --json --strict" 2 validate-roles.sh --json --strict
RUN_CWD="$WS_EMPTY"
same "no terminals" 1 validate-roles.sh
same "no terminals --json" 1 validate-roles.sh --json
RUN_CWD="$NO_WS"
same "not a workspace" 1 validate-roles.sh
same "not a workspace --json" 1 validate-roles.sh --json

echo ""
echo "--- verify-token-precedence.sh: exit 0 (holds) / 1 (does not) / 2 (cannot tell) ---"
RUN_CWD="$WORK"
export STUB_CLAUDE_ENV_MODE=fail
same "bogus env token fails auth" 0 verify-token-precedence.sh
assert_contains "$RUN_OUT" "PASS: env-token takes precedence" "verify-token-precedence.sh reports PASS"
export STUB_CLAUDE_ENV_MODE=same
same "keychain account still reported" 1 verify-token-precedence.sh
assert_contains "$RUN_OUT" "FAIL: env-token did NOT take precedence" "verify-token-precedence.sh reports FAIL"
export STUB_CLAUDE_ENV_MODE=other
same "a different account" 2 verify-token-precedence.sh
unset STUB_CLAUDE_ENV_MODE
STUB_CLAUDE_LOGGED_IN=false same "not logged in" 2 verify-token-precedence.sh
STUB_DIR="$STUBS_NO_CLAUDE"
same "claude not installed" 2 verify-token-precedence.sh
assert_contains "$RUN_ERR" "'claude' CLI not found" "verify-token-precedence.sh names the missing CLI"
STUB_DIR="$STUBS"

echo ""
echo "--- check-onidle-status.sh: --root --daemon-log --json --help, exit 0 / 1 / 2 / 3 ---"
IDLE="$WORK/idle"
mkdir -p "$IDLE/.loom"
echo '{"autonomous":{"roleRunner":{"onIdle":["guide","hermit"]}}}' >"$IDLE/.loom/config.json"
fired() { # <role>
    echo "[2026-12-22T09:00:00+00:00] role_runner: idle edge for $IDLE — firing idle-triggered $1 run (#4364)"
}
{ fired guide; fired hermit; fired guide; } >"$WORK/all-fired.log"
fired guide >"$WORK/one-dormant.log"
RUN_CWD="$WS"
same "--help" 0 check-onidle-status.sh --help
same "-h" 0 check-onidle-status.sh -h
same "unknown option" 1 check-onidle-status.sh --no-such-option
same "nothing configured (default root)" 0 check-onidle-status.sh
same "nothing configured --root --json" 0 check-onidle-status.sh --root "$WS" --json
same "log missing" 2 check-onidle-status.sh --root "$IDLE" --daemon-log "$WORK/no-such.log"
same "log missing --json" 2 check-onidle-status.sh --root "$IDLE" --daemon-log "$WORK/no-such.log" --json
same "log missing (default log path)" 2 check-onidle-status.sh --root "$IDLE"
same "every role fired" 0 check-onidle-status.sh --root "$IDLE" --daemon-log "$WORK/all-fired.log"
same "every role fired --json" 0 check-onidle-status.sh --root "$IDLE" --daemon-log "$WORK/all-fired.log" --json
assert_eq "verified" "$(jq -r '.status' <<<"$RUN_OUT")" "check-onidle-status.sh --json reports verified"
same "one role dormant" 3 check-onidle-status.sh --root "$IDLE" --daemon-log "$WORK/one-dormant.log"
same "one role dormant --json" 3 check-onidle-status.sh --root "$IDLE" --daemon-log "$WORK/one-dormant.log" --json

# ============================================================================
echo ""
echo "--- the daemon-less contracts, stated outright ---"
RUN_CWD="$WS"
: >"$WS/.loom/stop-shepherds"
_run no-daemon check-shutdown.sh
assert_eq "0|SHUTDOWN:global|" "$RUN_RC|$RUN_OUT|$RUN_ERR" \
    "no loom-daemon: check-shutdown.sh prints SHUTDOWN:global and exits 0 on the stop file"
rm -f "$WS/.loom/stop-shepherds"
_run no-daemon check-shutdown.sh
assert_eq "1||" "$RUN_RC|$RUN_OUT|$RUN_ERR" \
    "no loom-daemon: check-shutdown.sh exits 1 with no signal"
RUN_CWD="$WS_WARN"
_run no-daemon validate-roles.sh --json
assert_eq "0" "$RUN_RC" "no loom-daemon: validate-roles.sh --json exits 0"
assert_eq 'true|["builder"]|judge' \
    "$(jq -r '[(.valid|tostring), (.configured_roles|tojson), .warnings[0].missing_dependency] | join("|")' <<<"$RUN_OUT")" \
    "no loom-daemon: validate-roles.sh --json validates the fixture config"

# ============================================================================
echo ""
echo "--- record content: the basename and a time, and nothing about the run ---"
SECRET_CWD="$WORK/cwd-SENTINEL-CWD-17622"
mkdir -p "$SECRET_CWD/.loom"
role_config builder >"$SECRET_CWD/.loom/config.json"
RUN_CWD="$SECRET_CWD"
before="$(journal_lines)"
export LOOM_TEST_SENTINEL="SENTINEL-ENV-17622"
_run recorded validate-roles.sh --SENTINEL-ARG-17622
unset LOOM_TEST_SENTINEL
assert_eq "1" "$RUN_RC" "the sentinel argument is an unknown option (exit 1)"
assert_eq "1" "$(( $(journal_lines) - before ))" "the run with sentinels is recorded once"
record="$(last_record)"
assert_eq "validate-roles.sh" "$(jq -r '.script' <<<"$record")" "the record carries the shipped basename"
if jq -e '.at | fromdateiso8601? // (sub("\\.[0-9]+Z$"; "Z") | fromdateiso8601) | . > 1700000000' <<<"$record" >/dev/null; then
    pass "the record carries a timestamp"
else
    fail "the record carries no parseable timestamp: $record"
fi
assert_eq "at,invocation_id,loom,script" "$(jq -r 'keys | join(",")' <<<"$record")" \
    "the record has exactly its four fields"
whole_journal="$(cat "$JOURNAL"/* 2>/dev/null)"
assert_not_contains "$whole_journal" "SENTINEL-ARG-17622" "no argument reaches the journal"
assert_not_contains "$whole_journal" "SENTINEL-ENV-17622" "no environment value reaches the journal"
assert_not_contains "$whole_journal" "SENTINEL-CWD-17622" "no working directory reaches the journal"
assert_not_contains "$whole_journal" "$WORK" "no path under the run's directories reaches the journal"
assert_not_contains "$whole_journal" "$FAKE_HOME" "the home directory does not reach the journal"

# The record is taken from the literal each script passes, never from $0: a
# renamed copy still records under the shipped name, and a name the daemon
# does not know records nothing.
ALIAS="$WORK/alias"
mkdir -p "$ALIAS"
ln -s "$SCRIPTS_DIR/lib" "$ALIAS/lib"
cp "$SCRIPTS_DIR/check-shutdown.sh" "$ALIAS/SENTINEL-RENAMED-17622.sh"
before="$(journal_lines)"
( cd "$WS" && env -u LOOM_DAEMON_BIN -u LOOM_PROJECT_ROOT PATH="$STUBS:$SAFE_PATH" HOME="$FAKE_HOME" \
    LOOM_DAEMON_SELF_BIN="$REAL_BIN" LOOM_SCRIPT_INVOCATION_DIR="$JOURNAL" \
    "$ALIAS/SENTINEL-RENAMED-17622.sh" >/dev/null 2>&1 ) || true
assert_eq "1" "$(( $(journal_lines) - before ))" "a renamed copy is recorded once"
assert_eq "check-shutdown.sh" "$(last_record | jq -r '.script')" "under its shipped basename"
before="$(journal_lines)"
rc=0
LOOM_SCRIPT_INVOCATION_DIR="$JOURNAL" "$REAL_BIN" script-invocation record \
    --script "/tmp/SENTINEL-FOREIGN-17622.sh" >/dev/null 2>&1 || rc=$?
assert_eq "1" "$([[ $rc -ne 0 ]] && echo 1 || echo 0)" "the daemon refuses a script outside its closed set"
assert_eq "0" "$(( $(journal_lines) - before ))" "and records nothing for it"
assert_not_contains "$(cat "$JOURNAL"/* 2>/dev/null)" "SENTINEL-FOREIGN-17622" "the refused name is not stored"

# ============================================================================
echo ""
echo "--- reading the records back on the host ---"
listed="$(LOOM_SCRIPT_INVOCATION_DIR="$JOURNAL" "$REAL_BIN" script-invocation list --script check-onidle-status.sh)"
in_journal="$(cat "$JOURNAL"/invocations-*.jsonl | jq -r 'select(.script == "check-onidle-status.sh") | .script' | wc -l | tr -d ' ')"
assert_eq "$in_journal" "$(grep -c 'check-onidle-status.sh$' <<<"$listed")" \
    "script-invocation list --script shows every run of that script"
assert_eq "0" "$(grep -vc 'check-onidle-status.sh$' <<<"$listed")" "and only that script's runs"
all_json="$(LOOM_SCRIPT_INVOCATION_DIR="$JOURNAL" "$REAL_BIN" script-invocation list --json)"
assert_eq "$(journal_lines)" "$(jq 'length' <<<"$all_json")" "script-invocation list --json returns every record"
assert_eq "4" "$(jq '[.[].script] | unique | length' <<<"$all_json")" "all four scripts were recorded"
assert_eq "$(journal_lines)" "$(jq '[.[].invocation_id] | unique | length' <<<"$all_json")" \
    "every record has its own invocation id"
if [[ "$(uname -s)" != MINGW* ]]; then
    assert_eq "700" "$(stat -c '%a' "$JOURNAL" 2>/dev/null || stat -f '%Lp' "$JOURNAL")" "the journal directory is owner-only"
fi
assert_eq "0" "$(find "$FAKE_HOME" -mindepth 1 | wc -l | tr -d ' ')" "nothing was written under HOME"
assert_eq "0" "$(find "$BLOCKER" -type d | wc -l | tr -d ' ')" "the unwritable journal stayed unwritable"
assert_eq "0" "$(find "$WORK" -name off | wc -l | tr -d ' ')" "\`off\` is a switch, never a directory named off"
off_list="$(LOOM_SCRIPT_INVOCATION_DIR=off "$REAL_BIN" script-invocation list --json)"
assert_eq "[]" "$off_list" "script-invocation list --json is empty while recording is off"

# --- Summary ----------------------------------------------------------------
echo ""
echo "Tests run: $TESTS_RUN, Passed: $TESTS_PASSED, Failed: $TESTS_FAILED"
[[ $TESTS_FAILED -eq 0 ]] || exit 1
