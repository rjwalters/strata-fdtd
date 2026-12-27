#!/usr/bin/env bash
# test-sweep-lease-renew-native.sh - `sweep-lease-renew.sh start|renew-once` as
# exec stubs over `lease renewer` (#17629).
#
# Runs the REAL installed script against the REAL binary this checkout built
# (LEASE_RENEW_DAEMON=<path>, loom-daemon or loom-tools) and a stateful stub
# `gh` (the controlled forge). The script's own contract is the subject, so
# every case invokes the `.sh` and asserts its exit code, its stdout, the
# PATCHes the stub recorded and the stderr diagnostics; the binary is only
# ever reached through the exec.
#
#   (a) renew-once: 0, empty stdout, one PATCH keeping the marker as the
#       literal first line with ONE trailer; `lease-cache=` on stderr names the
#       listed updated_at (z5); a cached cycle reads the since-window only
#   (b) no lease comment: 2, "nothing to renew"; an outsider's marker is prose
#   (c) an exact pair that does not match: 2; a partial pair: 1
#   (d) the own-yield guard (#6485): 4, nothing PATCHed
#   (e) usage keeps the script's exit 1 and messages; --help and an unknown
#       command keep the script's own usage
#   (f) start refuses a mis-split identity pair (#7876) with the hint
#   (g) start prints one loop pid, the loop PATCHes through the stub forge
#       under the pinned binary, a second start reports the same owner, and
#       the loop ends with its watch, leaving its reason line on stderr
#   (h) stop <pid> ends that loop; an unrelated pid is refused, nothing
#       signalled; release (local-only) ends an owner
#   (i) the heartbeat the fence reads: `ok` after a renewing cycle, gone once
#       the loop ends
#   (k) credentials (#10229): an App's reader/writer tokens per call; an App
#       403 climbs the ladder to the personal credential with the attempt
#       lines; an App that cannot write falls back to the ambient login,
#       tagged; an exhausted ladder fails closed (exit 1)
#   (m) an OLDER selected binary (no `lease renewer start`) keeps the shell
#       renewal: the probe fails, nothing is exec'd, and the PATCH is the
#       script's own
#
# Needs a built binary: LEASE_RENEW_DAEMON=<path>. Without one the suite
# prints SKIP and exits 0 (a bare shell CI leg has none); the cargo test
# loom-daemon/tests/lease_renew_cli.rs hands it the binaries cargo built.

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
SCRIPT="$SCRIPTS_DIR/sweep-lease-renew.sh"
GREEN='\033[0;32m'
RED='\033[0;31m'
NC=''
TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

DAEMON="${LEASE_RENEW_DAEMON:-}"
if [[ -z "$DAEMON" || ! -x "$DAEMON" ]]; then
    echo "SKIP: LEASE_RENEW_DAEMON does not name a built loom-daemon or loom-tools"
    exit 0
fi
DAEMON="$(cd "$(dirname "$DAEMON")" && pwd -P)/$(basename "$DAEMON")"
if ! "$DAEMON" lease renewer start --help > /dev/null 2>&1; then
    echo "FATAL: $DAEMON does not serve 'lease renewer start'; rebuild it (cargo build --package loom-daemon)" >&2
    exit 1
fi

# shellcheck source=lib/assert.sh
source "$TEST_DIR/lib/assert.sh"

T="$(mktemp -d)" || exit 1
T="$(cd "$T" && pwd -P)" || exit 1
STUB_DIR="$T/stub"
mkdir -p "$STUB_DIR" "$T/home"
WATCH_PIDS=()
LOOPS=()
# shellcheck disable=SC2317  # the EXIT trap
cleanup() {
    for pid in "${LOOPS[@]:-}" "${WATCH_PIDS[@]:-}"; do kill "$pid" 2> /dev/null || true; done
    rm -rf "$T"
}
trap cleanup EXIT

# --- Stub forge -------------------------------------------------------------
#   gh api repos/<o>/<r>/issues/<N>/comments[--paginate | ?since=S&per_page=100]
#       -> $STUB_DIR/comments.json ("[]" when absent); `?since=` serves
#          comments-window.json when present; fails while comments-fail exists;
#   gh api repos/<o>/<r>/issues/<N> --jq .state -> "open"
#   gh api --method PATCH repos/<o>/<r>/issues/comments/<id> -F body=@<file>
#       -> the body to $STUB_DIR/patch-<id>-<n>.body, "<id>" to patch-calls.log;
#          403 "not accessible by integration" for an App token while
#          app-403-PATCH exists; 404 while patch-404 exists; fails while
#          patch-fail exists
#   Every call records its method, path, GH_TOKEN and the per-attempt
#   attribution in cred.log.
cat > "$STUB_DIR/gh" <<'STUB'
#!/usr/bin/env bash
D="${LOOM_TEST_STUB_DIR:?stub gh: LOOM_TEST_STUB_DIR not set}"
[[ "$1" == api ]] || { echo "stub gh: unhandled: $*" >&2; exit 3; }
shift
method=GET path="" field="" paginate=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --method|-X) method="$2"; shift 2 ;;
    --paginate) paginate=1; shift ;;
    --jq|--hostname) shift 2 ;;
    -f|-F|--field|--raw-field) field="$2"; shift 2 ;;
    -*) shift ;;
    *) [[ -n "$path" ]] || path="$1"; shift ;;
  esac
done
echo "$method ${path%%\?*} tok=${GH_TOKEN-<unset>} cfg=${GH_CONFIG_DIR:+set} cred=${LOOM_LEASE_CREDENTIAL-<unset>} bin=${LOOM_DAEMON_BIN-<unset>}" >> "$D/cred.log"
if [[ "$method" == "GET" && "$path" == repos/*/issues/*/comments* ]]; then
  echo "paginate=$paginate $path" >> "$D/list-calls.log"
  if [[ -f "$D/comments-fail" ]]; then echo "stub gh: comments read failed" >&2; exit 1; fi
  if [[ "$path" == *"?since="* && -f "$D/comments-window.json" ]]; then cat "$D/comments-window.json"
  elif [[ -f "$D/comments.json" ]]; then cat "$D/comments.json"; else echo "[]"; fi
  exit 0
fi
if [[ "$method" == "GET" && "$path" == repos/*/issues/[0-9]* ]]; then echo open; exit 0; fi
if [[ "$method" == "PATCH" && "$path" == repos/*/issues/comments/* ]]; then
  id="${path##*/}"
  if [[ "$paginate" -eq 1 ]]; then :; fi
  n=$(( $(cat "$D/patch-count" 2> /dev/null || echo 0) + 1 )); echo "$n" > "$D/patch-count"
  if [[ -f "$D/patch-fail" ]]; then echo "gh: HTTP 403: API rate limit exceeded for the installation ID" >&2; exit 1; fi
  if [[ -f "$D/patch-404" ]]; then echo "gh: Not Found (HTTP 404)" >&2; exit 1; fi
  if [[ "${GH_TOKEN:-}" == ghs_* && -f "$D/app-403-PATCH" ]]; then
    echo "HTTP 403: Resource not accessible by integration" >&2; exit 1
  fi
  val="${field#*=}"
  [[ "$val" == @* ]] && cat "${val#@}" > "$D/patch-$id-$n.body" || printf '%s' "$val" > "$D/patch-$id-$n.body"
  echo "$id" >> "$D/patch-calls.log"; echo '{}'; exit 0
fi
echo "stub gh: unhandled: $method $path" >&2; exit 3
STUB
chmod +x "$STUB_DIR/gh"

# --- The checkout: a single-origin repo the write scope admits --------------
CO="$T/checkout"
mkdir -p "$CO"
# Every ambient influence the subject reads is pinned: a dispatched session
# running this suite carries a lease host id, a fleet route and a fleet store.
for v in LOOM_LEASE_HOST_ID LOOM_REPO GH_REPO GH_TOKEN GITHUB_TOKEN GH_CONFIG_DIR LOOM_SWEEP_RUN_ID \
    LOOM_LEASE_PUBLISH_HOSTNAME LOOM_SWEEP_ID LOOM_ROLE LOOM_TERMINAL_ID LOOM_HOST_ID HOSTNAME \
    LOOM_SWEEP_LEASE_RENEW_SOURCE SWEEP_LEASE_RENEW_INTERVAL_SECS SWEEP_LEASE_RENEW_MAX_AGE_SECS \
    LOOM_DAEMON_SELF_BIN LOOM_TOOLS_BIN CARGO_TARGET_DIR LOOM_FLEET_REPO \
    LOOM_DAEMON_UPDATE_GH_REPO LOOM_MACHINE_CHECKOUT LOOM_DAEMON_WORKSPACE LOOM_PERSONAL_GH_TOKEN \
    LOOM_GH_GATEWAY_DIR LOOM_GH_READER_ROOT LOOM_READ_ROUTING LOOM_FACADE_CWD_ROUTING; do
  unset "$v" 2> /dev/null || true
done
# shellcheck source=lib/write-scope-fixture.sh
source "$TEST_DIR/lib/write-scope-fixture.sh"
write_scope_register "$CO" acme/widget
cd "$CO" || exit 1
export HOME="$T/home"
export LOOM_HOST_ID="studio-host"
export LOOM_CONFIG_DEFAULTS_FILE=""
export LOOM_WORKSPACES_PATH="$T/workspaces.json"
export LOOM_LEASE_RENEW_STATE_DIR="$T/renew-state"
export LOOM_TEST_STUB_DIR="$STUB_DIR"
export PATH="$STUB_DIR:$PATH"
export SWEEP_LEASE_RENEW_INTERVAL_SECS=1
if [[ "${DAEMON##*/}" == loom-tools ]]; then
  # The tools binary resolves `mode` before any verb that reaches the forge.
  export LOOM_MODE=session
else
  unset LOOM_MODE
fi

run() { # <args after the verb>...
    OUT="$(LOOM_DAEMON_BIN="$DAEMON" "$SCRIPT" "$@" 2> "$STUB_DIR/stderr.log")"
    RC=$?
    ERR="$(cat "$STUB_DIR/stderr.log" 2> /dev/null || true)"
}
reset_state() {
    rm -f "$STUB_DIR"/comments*.json "$STUB_DIR"/comments-fail "$STUB_DIR"/patch-* "$STUB_DIR"/list-calls.log \
        "$STUB_DIR"/cred.log "$STUB_DIR"/stderr.log "$STUB_DIR"/mint-mode "$STUB_DIR"/config.json
    rm -rf "$LOOM_LEASE_RENEW_STATE_DIR" "$CO/.loom/logs" "$CO/.loom/scripts" "$CO/.loom/config.json" 2> /dev/null || true
    rm -rf "${LOOM_WRITE_SCOPE_CACHE_DIR:?}"
    write_scope_register "$CO" acme/widget
    if [[ -d "$T/app" ]]; then
        cp "$T/app/config.json" "$CO/.loom/config.json"
        mkdir -p "$CO/.loom/scripts/lib"
        cp "$T/app/github-app-token.sh" "$CO/.loom/scripts/lib/github-app-token.sh"
    fi
    for pid in "${LOOPS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
    LOOPS=()
    sleep 0.1
}
patches() { { wc -l < "$STUB_DIR/patch-calls.log" 2> /dev/null || echo 0; } | tr -d ' '; }
lease() { # <id> <host> <sweep> [<updated_at>]
    jq -n --argjson id "$1" --arg host "$2" --arg sweep "$3" --arg at "${4:-2026-10-01T05:00:00Z}" \
        '[{id: $id, updated_at: $at, created_at: "2026-09-01T00:00:00Z",
           body: ("<!-- loom:lease host=" + $host + " sweep=" + $sweep + " -->\nprose"),
           user: {login: "lease-owner", type: "User"}, author_association: "OWNER"}]'
}
# configure_app: a writer App whose minter is a stub (fresh mints answer `--force`).
configure_app() {
    mkdir -p "$T/app"
    jq -n '{forge: {githubApp: {appId: "2", privateKeyPath: "/nonexistent/key.pem", slug: "loom-fleet-dispatch"}}}' \
        > "$T/app/config.json"
    cat > "$T/app/github-app-token.sh" <<'MINT'
#!/usr/bin/env bash
forced=0
for a in "$@"; do [[ "$a" != --force ]] || forced=1; done
if [[ "$forced" == 1 ]]; then
  echo '{"status":"ok","token":"ghs_app-fresh","installation_id":"1","app_id":"2","expires_at":"2099-01-01T00:00:00Z"}'
else
  echo '{"status":"ok","token":"ghs_app","installation_id":"1","app_id":"2","expires_at":"2099-01-01T00:00:00Z"}'
fi
MINT
    chmod +x "$T/app/github-app-token.sh"
    # Every later reset_state re-installs the App and its stub minter.
    cp "$T/app/config.json" "$CO/.loom/config.json"
    mkdir -p "$CO/.loom/scripts/lib"
    cp "$T/app/github-app-token.sh" "$CO/.loom/scripts/lib/github-app-token.sh"
}
assert_true() {
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$1" == "true" ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $2"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $2"
    fi
}
# The watch target: a sleeper whose own output never holds a `$(...)` pipe open.
sleeper() { sleep 600 > /dev/null 2>&1 & WATCH_PIDS+=($!); echo "$!"; }

echo "Testing sweep-lease-renew.sh start|renew-once through $DAEMON (#17629)..."

# --- (a) renew-once keeps the marker, rewrites one trailer, reports the cursor
reset_state
lease 42 studio-host sweep-issue-6180-1000 "2026-10-01T05:00:00Z" > "$STUB_DIR/comments.json"
run renew-once 6180
assert_eq "0" "$RC" "(a) renew-once exits 0 when a lease comment exists (stderr: $(printf '%s' "$ERR" | tr '\n' ' ' | cut -c1-300))"
assert_eq "" "$OUT" "(a) renew-once prints nothing to stdout (all diagnostics go to stderr)"
assert_eq "1" "$(patches)" "(a) exactly one PATCH"
BODY="$(cat "$STUB_DIR/patch-42-1.body")"
assert_eq "<!-- loom:lease host=studio-host sweep=sweep-issue-6180-1000 -->" "$(head -n1 "$STUB_DIR/patch-42-1.body")" "(a) the marker is still the LITERAL first line"
assert_eq "1" "$(grep -c "loom:lease-renewed" "$STUB_DIR/patch-42-1.body")" "(a) exactly one trailer line"
assert_eq "true" "$([[ "$BODY" == *"<!-- loom:lease-renewed at="*" by=sweep-lease-renew.sh (#6180) -->" ]] && echo true || echo false)" "(a) the trailer carries the renewal time"
assert_contains "$ERR" "renewed lease comment 42 for issue #6180 at " "(a) the success diagnostic names the comment"
assert_contains "$ERR" "lease-cache=42@2026-10-01T05:00:00Z" "(a) the next cursor is the listed updated_at (#10229)"
assert_eq "false" "$([[ "$ERR" == *"lease-credential"* ]] && echo true || echo false)" "(a) with no App configured no credential diagnostic is printed"
# A second renewal replaces the trailer instead of accumulating it.
jq --rawfile body "$STUB_DIR/patch-42-1.body" --arg at "2026-10-01T05:05:00Z" \
    '.[0].body = $body | .[0].updated_at = $at' "$STUB_DIR/comments.json" > "$STUB_DIR/c.tmp" && mv "$STUB_DIR/c.tmp" "$STUB_DIR/comments.json"
cp "$STUB_DIR/comments.json" "$STUB_DIR/comments-window.json"
run renew-once 6180 --cached-lease 42@2026-10-01T05:00:00Z
assert_eq "0" "$RC" "(a) a cached cycle renews"
assert_eq "1" "$(grep -c "loom:lease-renewed" "$STUB_DIR/patch-42-2.body")" "(a) a second renewal still leaves ONE trailer"
assert_eq "paginate=0 repos/{owner}/{repo}/issues/6180/comments?since=2026-10-01T05:00:00Z&per_page=100" "$(tail -n1 "$STUB_DIR/list-calls.log")" "(a) the cached cycle read the one-page since-window, never a --paginate listing"

# --- (b) no lease: exit 2; an outsider's marker is prose --------------------
reset_state
echo '[{"id": 1, "body": "nothing to see here"}]' > "$STUB_DIR/comments.json"
run renew-once 6180
assert_eq "2" "$RC" "(b) no lease comment -> exit 2"
assert_contains "$ERR" "nothing to renew (#6180)" "(b) the exit-2 message explains why"
reset_state
printf '%s\n' '[{"id": 44, "updated_at": "2026-10-01T05:00:00Z", "user": {"login": "drive-by", "type": "User"}, "author_association": "NONE", "body": "<!-- loom:lease host=studio-host sweep=sweep-x -->\nprose"}]' > "$STUB_DIR/comments.json"
run renew-once 6180 --host studio-host --sweep-id sweep-x
assert_eq "2" "$RC" "(b) an untrusted author's lease comment is prose, never a renewal target"
assert_eq "0" "$(patches)" "(b) nothing was PATCHed"

# --- (c) exact and partial pairs --------------------------------------------
reset_state
lease 42 studio-host sweep-issue-6180-1000 > "$STUB_DIR/comments.json"
run renew-once 6180 --host other-host --sweep-id sweep-issue-6180-1000
assert_eq "2" "$RC" "(c) an exact pair that does not match -> exit 2"
run renew-once 6180 --host studio-host
assert_eq "1" "$RC" "(c) --host without --sweep-id is a usage error"
assert_contains "$ERR" "must both be given, or neither" "(c) the usage message is kept"
assert_eq "0" "$(patches)" "(c) no usage-error path ever PATCHes"

# --- (d) the own-yield guard (#6485) ----------------------------------------
reset_state
jq -s 'add' <(lease 55 k-host k-sweep) <(jq -n '[{id: 56, updated_at: "2026-10-01T05:00:00Z", body: "<!-- loom:lease-yield host=k-host sweep=k-sweep earliest_host=o earliest_sweep=p -->\nprose", user: {login: "lease-owner", type: "User"}, author_association: "OWNER"}]') > "$STUB_DIR/comments.json"
run renew-once 6485 --host k-host --sweep-id k-sweep
assert_eq "4" "$RC" "(d) a yield record matching the candidate's own (host, sweep) -> exit 4"
assert_contains "$ERR" "#6485 own-yield guard" "(d) stderr names the guard"
assert_eq "0" "$(patches)" "(d) the yielded lease was never PATCHed"

# --- (e) usage keeps the script's exit 1; usage itself is the script's ------
reset_state
run renew-once
assert_eq "1" "$RC" "(e) renew-once without an issue number is a usage error (exit 1)"
assert_contains "$ERR" "renew-once requires a positive integer issue number" "(e) the script's usage message is kept"
run renew-once notanumber
assert_eq "1" "$RC" "(e) a non-numeric issue number exits 1"
run renew-once 6180 --bogus-flag
assert_eq "1" "$RC" "(e) an unknown flag exits 1"
run renew-once 6180 --cached-lease bogus
assert_eq "1" "$RC" "(e) a malformed --cached-lease exits 1"
assert_eq "0" "$(patches)" "(e) no usage-error path ever PATCHes"
"$SCRIPT" --help > "$T/help.out" 2>&1
assert_eq "1" "$?" "(e) --help keeps the script's usage-exit convention (exit 1)"
assert_contains "$(head -n 2 "$T/help.out")" "Epic #6165" "(e) --help still prints the script's own header (its shebang and title lines skipped)"
"$SCRIPT" bogus-command > /dev/null 2>&1
assert_eq "1" "$?" "(e) an unknown command keeps the script's usage exit"

# --- (f) start refuses a mis-split identity pair (#7876) --------------------
reset_state
run start 7876 --watch-pid $$ --host "host-d9142cf3 sweep-20260916T105816Z" --sweep-id ""
assert_eq "1" "$RC" "(f) start refuses a whitespace-bearing --host (the zsh set-- mis-split shape)"
assert_contains "$ERR" "--host must not contain whitespace" "(f) the error names the whitespace problem"
assert_contains "$ERR" "read -r LEASE_HOST LEASE_SWEEP" "(f) the error hands the caller the shell-agnostic split"
reset_state
run start 7876 --watch-pid $$ --host lone-host --sweep-id ""
assert_eq "1" "$RC" "(f) start refuses --host given with an empty --sweep-id"
run start 7876 --watch-pid $$ --max-age not-a-number --host h --sweep-id s
assert_eq "1" "$RC" "(f) a non-numeric max age is a usage error"
assert_eq "" "$(pgrep -f "/${DAEMON##*/} lease renewer loop 7876 " || true)" "(f) no usage error forked a loop"
# A pre-port shell loop and a native loop share the dispatch path's flags.
reset_state
lease 77 n-host n-sweep > "$STUB_DIR/comments.json"
WATCH="$(sleeper)"
run start 7876 --interval 1 --watch-pid "$WATCH" --host n-host --sweep-id n-sweep
assert_eq "0" "$RC" "(f) a well-formed pair is accepted"
assert_true "$([[ "$OUT" =~ ^[0-9]+$ ]] && echo true || echo false)" "(f) start prints the forked loop's pid (got '$OUT')"
LOOP_N="$OUT"; LOOPS+=("$LOOP_N")
for _ in $(seq 1 20); do [[ "$(patches)" -ge 1 ]] && break; sleep 0.25; done
assert_eq "1" "$(patches)" "(f) the loop renewed the lease through the stub forge"
assert_true "$([[ "$(grep -c "bin=$(readlink -f "$DAEMON")\$" "$STUB_DIR/cred.log")" -ge 1 ]] && echo true || echo false)" "(f) the renewer's forge calls ran under the pinned binary"

# --- (g) one owner per key; the loop ends with its watch --------------------
reset_state
lease 10 studio-host sweep-mine-1000 > "$STUB_DIR/comments.json"
WATCH="$(sleeper)"
run start 6485 --interval 1 --watch-pid "$WATCH" --host studio-host --sweep-id sweep-mine-1000
assert_eq "0" "$RC" "(g) start exits 0"
assert_true "$([[ "$OUT" =~ ^[0-9]+$ ]] && echo true || echo false)" "(g) start prints one owner pid (got '$OUT')"
LOOP="$OUT"; LOOPS+=("$LOOP")
OWNER_ONCE="$LOOP"
for _ in $(seq 1 24); do [[ "$(patches)" -ge 1 ]] && break; sleep 0.25; done
assert_eq "true" "$([[ "$(patches)" -ge 1 ]] && echo true || echo false)" "(g) the native loop renewed the lease"
assert_eq "10" "$(tail -n1 "$STUB_DIR/patch-calls.log")" "(g) it PATCHed its own lease comment"
run start 6485 --interval 1 --watch-pid "$WATCH" --host studio-host --sweep-id sweep-mine-1000
assert_eq "$OWNER_ONCE" "$OUT" "(g) a second start for the same key reports the existing owner pid"
assert_eq "$OWNER_ONCE" "$(pgrep -f "/${DAEMON##*/} lease renewer loop 6485 " | tr '\n' ' ' | sed 's/ $//')" "(g) and no second loop was left running"
kill "$WATCH" 2> /dev/null || true
for _ in $(seq 1 40); do kill -0 "$LOOP" 2> /dev/null || break; sleep 0.25; done
assert_true "$([[ "$(kill -0 "$LOOP" 2> /dev/null; echo $?)" == "1" ]] && echo true || echo false)" "(g) the loop ends when its watch does"
assert_contains "$ERR" "a renewer (pid $OWNER_ONCE) already owns issue #6485; not starting a duplicate (#10229)" "(g) the duplicate start said whose loop owns the key"
N="$(patches)"; sleep 1.5
assert_eq "$N" "$(patches)" "(g) no further PATCH after the watch ended"

# The reason line reaches the caller's stderr: the loop's own log.
reset_state
lease 10 studio-host sweep-mine-1001 > "$STUB_DIR/comments.json"
WATCH="$(sleeper)"
OUT="$(LOOM_DAEMON_BIN="$DAEMON" "$SCRIPT" start 6486 --interval 1 --watch-pid "$WATCH" --host studio-host --sweep-id sweep-mine-1001 2> "$STUB_DIR/loop.log")"
LOOP="$OUT"; LOOPS+=("$LOOP")
kill "$WATCH" 2> /dev/null || true
for _ in $(seq 1 40); do grep -qs "renewal loop for issue #6486 exiting" "$STUB_DIR/loop.log" && break; sleep 0.25; done
assert_eq "sweep-lease-renew: renewal loop for issue #6486 exiting: reason=watch-ended watched_pid=$WATCH" "$(grep "renewal loop for issue #6486 exiting" "$STUB_DIR/loop.log")" "(g) every way out of the loop leaves its reason line on the caller's stderr (#16947)"

# --- (h) stop and release work on a native owner ----------------------------
reset_state
lease 10 studio-host sweep-mine-1002 > "$STUB_DIR/comments.json"
WATCH="$(sleeper)"
run start 6487 --interval 1 --watch-pid "$WATCH" --host studio-host --sweep-id sweep-mine-1002
LOOP="$OUT"; LOOPS+=("$LOOP")
sleep 0.5
BYS="$(sleeper)"
LOOM_DAEMON_BIN="$DAEMON" "$SCRIPT" stop "$BYS" > /dev/null 2>&1
assert_eq "1" "$?" "(h) stop of an unrelated pid is refused"
assert_true "$(kill -0 "$BYS" 2>/dev/null && echo true || echo false)" "(h) and signalled nothing"
LOOM_DAEMON_BIN="$DAEMON" "$SCRIPT" stop-issue 6487 > /dev/null 2>&1
assert_eq "0" "$?" "(h) stop-issue delegates to the native verb"
sleep 0.5
assert_eq "false" "$(kill -0 "$LOOP" 2>/dev/null && echo true || echo false)" "(h) the owner loop is gone"
reset_state
lease 10 studio-host sweep-mine-1003 > "$STUB_DIR/comments.json"
WATCH="$(sleeper)"
run start 6488 --interval 1 --watch-pid "$WATCH" --host studio-host --sweep-id sweep-mine-1003
LOOP="$OUT"; LOOPS+=("$LOOP")
sleep 0.5
LOOM_DAEMON_BIN="$DAEMON" "$SCRIPT" release 6488 --host studio-host --sweep-id sweep-mine-1003 > /dev/null 2>&1
assert_eq "0" "$?" "(h) release is the local-only renewer verb"
sleep 0.5
assert_eq "false" "$(kill -0 "$LOOP" 2>/dev/null && echo true || echo false)" "(h) release ended the owner"
assert_eq "0" "$(patches)" "(h) release posted nothing to the forge"

# --- (i) the heartbeat the fence reads --------------------------------------
reset_state
lease 10 studio-host sweep-mine-1004 > "$STUB_DIR/comments.json"
WATCH="$(sleeper)"
run start 6489 --interval 1 --watch-pid "$WATCH" --host studio-host --sweep-id sweep-mine-1004
LOOP="$OUT"; LOOPS+=("$LOOP")
# hb: the loop's heartbeat for issue 6489, at the fence's path.
hb() { find "$LOOM_LEASE_RENEW_STATE_DIR/heartbeat" -name 'issue-6489-*.heartbeat' 2> /dev/null | head -n1; }
for _ in $(seq 1 40); do grep -qs '^renewal=ok$' "$(hb)" 2> /dev/null && break; sleep 0.25; done
HB_TEXT="$(cat "$(hb)" 2> /dev/null || true)"
assert_true "$([[ "$HB_TEXT" == $'issue=6489\nhost=studio-host\nsweep=sweep-mine-1004\n'* ]] && echo true || echo false)" "(i) a renewing cycle writes the heartbeat at the fence's path, in its format (got: $(tr '\n' ' ' <<< "$HB_TEXT"))"
assert_true "$(grep -qs '^renewal=ok$' <<< "$HB_TEXT" && grep -qs '^interval=1$' <<< "$HB_TEXT" && grep -qs '^cycle_at=[0-9]*$' <<< "$HB_TEXT" && echo true || echo false)" "(i) with cycle_at, interval and renewal lines"
kill "$LOOP" "$WATCH" 2>/dev/null || true
sleep 0.3

# --- (k) credentials (#10229) -------------------------------------------------
# (k1) an App is configured: its reader token on the GETs, its writer on the PATCH.
reset_state
configure_app
lease 42 studio-host sweep-issue-6180-1000 > "$STUB_DIR/comments.json"
run renew-once 6180
assert_eq "0" "$RC" "(k1) renewal succeeds on the App credentials (stderr: $(printf '%s' "$ERR" | tr '\n' ' ' | cut -c1-300))"
assert_eq "false" "$([[ "$ERR" == *"lease-credential"* ]] && echo true || echo false)" "(k1) a clean App call stays silent"
assert_eq "1" "$(grep -c '^GET .*tok=ghs_app .*cred=app' "$STUB_DIR/cred.log")" "(k1) the comments read used the App token"
assert_eq "1" "$(grep -c '^PATCH .*tok=ghs_app .*cred=app' "$STUB_DIR/cred.log")" "(k1) the PATCH used the App token, attributed app"
assert_eq "0" "$(grep -c 'tok=<unset>' "$STUB_DIR/cred.log")" "(k1) nothing touched the ambient login"

# (k2) the App cannot PATCH (403): the ladder runs, then the ambient login lands it, tagged.
reset_state
configure_app
touch "$STUB_DIR/app-403-PATCH"
lease 42 studio-host sweep-issue-6180-1000 > "$STUB_DIR/comments.json"
run renew-once 6180
assert_eq "0" "$RC" "(k2) renewal succeeds after the App attempt fails"
assert_contains "$ERR" "lease-credential=ambient-fallback: the write call failed on the App credential (#10229)" "(k2) the fallback is tagged on stderr"
assert_contains "$ERR" "forge: 403 'not accessible by integration'" "(k2) the ladder's own diagnostic is not discarded"
assert_eq "PATCH tok=<unset> cred=ambient" "$(grep '^PATCH' "$STUB_DIR/cred.log" | tail -n1 | sed 's/ repos[^ ]*//; s/ cfg=[^ ]*//; s/ bin=.*//')" "(k2) the retry ran on the ambient credential"
assert_eq "1" "$(patches)" "(k2) exactly one PATCH landed"

# (k3) a mismatched GH_CONFIG_DIR: the personal rung recovers the call in the ladder.
reset_state
configure_app
touch "$STUB_DIR/app-403-PATCH"
lease 42 studio-host sweep-issue-6180-1000 > "$STUB_DIR/comments.json"
OUT="$(GH_CONFIG_DIR="$T/app-config" LOOM_DAEMON_BIN="$DAEMON" "$SCRIPT" renew-once 6180 2>&1)"
assert_eq "0" "$?" "(k3) the personal rung recovers the App 403"
assert_eq "false" "$([[ "$OUT" == *"ambient-fallback"* ]] && echo true || echo false)" "(k3) no wrapper fallback was needed"
assert_contains "$OUT" "lease-credential=ambient-recovered: the write call was recovered on the personal credential (personal-ambient) after the App credential's permission 403 (#10229)" "(k3) the personal recovery is tagged although the call succeeded"
assert_eq "attempt=1 credential=app attribution=app
attempt=2 credential=app-fresh-mint attribution=app
attempt=3 credential=personal-ambient attribution=ambient" "$(printf '%s\n' "$OUT" | sed -n 's/^lease-credential-attempt: //p')" "(k3) every attempt's credential and attribution is on stderr"
assert_eq "PATCH tok=ghs_app cfg=set cred=app
PATCH tok=ghs_app-fresh cfg=set cred=app
PATCH tok=<unset> cfg= cred=ambient" "$(grep '^PATCH' "$STUB_DIR/cred.log" | sed 's/ repos[^ ]*//; s/ bin=.*//')" "(k3) App, fresh-mint App, then the personal login without the App's config dir"

# (k4) an exhausted ladder fails closed with the script's message.
reset_state
lease 42 studio-host sweep-issue-6180-1000 > "$STUB_DIR/comments.json"
touch "$STUB_DIR/patch-fail"
run renew-once 6180
assert_eq "1" "$RC" "(k4) a PATCH the forge refuses fails closed (exit 1)"
assert_contains "$ERR" "ERROR: PATCH of lease comment 42 on issue #6180 failed" "(k4) the fail-closed error message is preserved verbatim"
reset_state
touch "$STUB_DIR/comments-fail"
run renew-once 6180
assert_eq "1" "$RC" "(k4) an unreadable listing fails closed"
assert_contains "$ERR" "escalation ladder exhausted" "(k4) the read failure is reported"

# --- (m) an older selected binary keeps the shell renewal -------------------
reset_state
cat > "$STUB_DIR/older-daemon" <<'OLDER'
#!/usr/bin/env bash
if [[ "${1:-} ${2:-}" == "forge trusted-comments" ]]; then exec jq -c -s 'add'; fi
if [[ "${1:-} ${2:-}" == "forge may-write" ]]; then echo "error: unrecognized subcommand 'may-write'" >&2; exit 2; fi
if [[ "${1:-} ${2:-}" == "forge token" ]]; then echo '{"status":"not_configured"}'; exit 0; fi
echo "error: unrecognized subcommand '$3'" >&2
exit 2
OLDER
chmod +x "$STUB_DIR/older-daemon"
lease 42 studio-host sweep-issue-6180-1000 > "$STUB_DIR/comments.json"
OUT="$(LOOM_DAEMON_BIN="$STUB_DIR/older-daemon" "$SCRIPT" renew-once 6180 2> "$STUB_DIR/stderr.log")"
RC=$?
ERR="$(cat "$STUB_DIR/stderr.log")"
assert_eq "0" "$RC" "(m) with a binary that lacks the verb the shell renewal still renews (stderr: $(printf '%s' "$ERR" | tr '\n' ' ' | cut -c1-300))"
assert_eq "1" "$(patches)" "(m) one PATCH, the script's own"

echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
if ((TESTS_FAILED > 0)); then
    echo -e "${RED}FAILED${NC}: $TESTS_FAILED test(s) failed"
    exit 1
fi
echo -e "${GREEN}ALL PASSED${NC}"
exit 0
