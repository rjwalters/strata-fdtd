#!/usr/bin/env bash
# test-sweep-lease-publish-native.sh - `sweep-lease-publish.sh publish` as an
# exec stub over `lease publish` (#17628).
#
# Runs the REAL installed script against the REAL binary this checkout built
# (LEASE_PUBLISH_DAEMON=<path>, loom-daemon or loom-tools) and a stateful stub
# `gh` (the controlled forge). The script's own contract is the subject, so
# every case invokes the `.sh` and asserts its exit code, its stdout and the
# POSTs the stub recorded; the binary is only ever reached through the exec.
#
#   (a) a clean issue: 0, `<host> <sweep-id>`, one POST whose body starts
#       with the marker, using the opaque host form by default
#   (b) the same identity again: 0, the same identity, no second POST
#   (c) a fresh peer on another host: 4, empty, nothing posted
#   (e) a fresh peer on THIS host under another sweep: 4, empty, nothing posted
#   (d) a stale peer does not block: 0, one POST
#   (f) an unreadable listing: ordinary 0 with one POST (fail open); strict 2,
#       empty, nothing posted
#   (g) a refused write scope: 2, empty, nothing posted
#   (h) strict: the claim visible on re-read: 0, identity, one POST
#   (i) strict: a listing that never shows the claim: 2, empty, one POST
#   (j) strict: an earlier live peer appears after the POST: 4, empty, one
#       POST, and exactly that comment is removed (its exit code is final:
#       the shell never publishes a second time)
#   (k) usage errors keep the script's exit 1, a flag before the issue number
#       included; --help and an unknown command keep the script's own usage
#   (m) an OLDER selected binary (no `lease publish`) keeps the shell
#       publisher: the probe fails, nothing is exec'd, and the POST is the
#       script's own `-F body=@-`
#
# Needs a built binary: LEASE_PUBLISH_DAEMON=<path>. Without one the suite
# prints SKIP and exits 0 (a bare shell CI leg has none); the cargo test
# loom-daemon/tests/lease_publish_cli.rs hands it the binaries cargo built.

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
SCRIPT="$SCRIPTS_DIR/sweep-lease-publish.sh"
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'
TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

DAEMON="${LEASE_PUBLISH_DAEMON:-}"
if [[ -z "$DAEMON" || ! -x "$DAEMON" ]]; then
    echo "SKIP: LEASE_PUBLISH_DAEMON does not name a built loom-daemon or loom-tools"
    exit 0
fi
DAEMON="$(cd "$(dirname "$DAEMON")" && pwd -P)/$(basename "$DAEMON")"
if ! "$DAEMON" lease publish --help > /dev/null 2>&1; then
    echo "FATAL: $DAEMON does not serve 'lease publish'; rebuild it (cargo build --package loom-daemon)" >&2
    exit 1
fi

# shellcheck source=lib/assert.sh
source "$TEST_DIR/lib/assert.sh"

T="$(mktemp -d)" || exit 1
trap 'rm -rf "$T"' EXIT
STUB_DIR="$T/stub"
mkdir -p "$STUB_DIR"

# --- Stub forge -------------------------------------------------------------
#   gh api repos/<o>/<r>/issues/<N>/comments[?per_page=100&page=N] [--paginate --jq F]
#       -> the issue's comments from $STUB_DIR/comments.json ("[]" when
#          absent), a failing read while $STUB_DIR/comments-fail exists;
#   gh api repos/<o>/<r>/issues/<N>/comments --input <file>      (the shared comment writer)
#   gh api --method POST repos/<o>/<r>/issues/<N>/comments -F body=@-   (the shell publisher)
#       -> the body is appended to $STUB_DIR/post-<n>.body and a line to
#          post-calls.log; fails while post-fail exists. Unless hide-own
#          exists, the comment joins the listing with id 9000+n; with
#          race-peer it joins next to a FRESH earlier peer (id 8000);
#   gh api -X DELETE repos/<o>/<r>/issues/comments/<id>
#       -> appended to deletes.log and removed from the listing;
#   anything else -> `{}` (the stub is not a fleet store or a GitHub host).
cat > "$STUB_DIR/gh" <<'STUB'
#!/usr/bin/env bash
D="${LOOM_TEST_STUB_DIR:?stub gh: LOOM_TEST_STUB_DIR not set}"
[[ "${1:-}" == api ]] || { echo "stub gh: unhandled: $*" >&2; exit 3; }
shift
method=GET; path=""; jq_filter=""; input=""; typed=""; raw=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --method|-X) method="$2"; shift 2 ;;
    --paginate|--silent) shift ;;
    --jq) jq_filter="$2"; shift 2 ;;
    --input) input="$2"; shift 2 ;;
    -F) [[ "${2:-}" == body=* ]] && typed="${2#body=}"; echo "-F" >> "$D/post-flags.log"; shift 2 ;;
    -f) [[ "${2:-}" == body=* ]] && raw="${2#body=}"; echo "-f" >> "$D/post-flags.log"; shift 2 ;;
    -*) shift 2 ;;
    *) [[ -n "$path" ]] || path="$1"; shift ;;
  esac
done
# A JSON body file with no explicit method is gh's own POST.
[[ -z "$input" || "$method" != GET ]] || method=POST
listing() {
  [[ ! -f "$D/comments-fail" ]] || { echo "stub gh: comments read failed" >&2; exit 1; }
  if [[ -n "$jq_filter" && -f "$D/comments.json" ]]; then jq -c "$jq_filter" "$D/comments.json"
  elif [[ -f "$D/comments.json" ]]; then cat "$D/comments.json"
  else echo '[]'; fi
}
if [[ "$method" == GET && "$path" == repos/*/issues/*/comments* ]]; then
  echo "GET $path" >> "$D/read-calls.log"
  listing
  exit 0
fi
if [[ "$method" == POST && "$path" == repos/*/issues/*/comments ]]; then
  [[ ! -f "$D/post-fail" ]] || { echo "stub gh: comment post failed" >&2; exit 1; }
  if [[ -n "$input" ]]; then body="$(jq -r .body "$input")"; echo "input" >> "$D/post-forms.log"
  elif [[ -n "$typed" ]]; then body="$(case "$typed" in @-) cat ;; *) printf '%s' "$typed" ;; esac)"; echo "typed" >> "$D/post-forms.log"
  else body="$raw"; echo "raw" >> "$D/post-forms.log"; fi
  n=$(( $(cat "$D/post-count" 2> /dev/null || echo 0) + 1 ))
  echo "$n" > "$D/post-count"
  printf '%s' "$body" > "$D/post-$n.body"
  echo "POST $path" >> "$D/post-calls.log"
  if [[ ! -f "$D/hide-own" ]]; then
    now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    base='[]'
    [[ ! -f "$D/race-peer" ]] || base="[$(jq -nc --arg ts "$now" \
      '{id: 8000, updated_at: $ts, body: "<!-- loom:lease host=peer-host sweep=sweep-peer -->\nprose", user: {login: "lease-owner", type: "User"}, author_association: "OWNER"}')]"
    rows="$(printf '%s' "$base" | jq -c --arg ts "$now" --arg b "$body" --argjson id $((9000 + n)) \
      '. + [{id: $id, updated_at: $ts, body: $b, user: {login: "lease-owner", type: "User"}, author_association: "OWNER"}]')"
    if [[ -f "$D/comments.json" ]]; then
      jq -s -c 'add' "$D/comments.json" <(printf '%s' "$rows") > "$D/c.tmp" && mv "$D/c.tmp" "$D/comments.json"
    else
      printf '%s' "$rows" > "$D/comments.json"
    fi
  fi
  printf '{"id": %s}\n' $((9000 + n))
  exit 0
fi
if [[ "$method" == DELETE && "$path" == repos/*/issues/comments/* ]]; then
  echo "${path##*/}" >> "$D/deletes.log"
  [[ ! -f "$D/comments.json" ]] || { jq --argjson id "${path##*/}" 'map(select(.id != $id))' "$D/comments.json" > "$D/c.tmp" && mv "$D/c.tmp" "$D/comments.json"; }
  exit 0
fi
echo "{}"
exit 0
STUB
chmod +x "$STUB_DIR/gh"
export LOOM_TEST_STUB_DIR="$STUB_DIR"
export PATH="$STUB_DIR:$PATH"

# --- The checkout: a single-origin repo the write scope admits --------------
CO="$T/checkout"
mkdir -p "$CO"
# Every ambient influence the subject reads is pinned: a dispatched session
# running this suite carries a lease host id, a fleet route and a fleet store.
for v in LOOM_LEASE_HOST_ID LOOM_REPO GH_REPO GH_TOKEN GITHUB_TOKEN LOOM_SWEEP_RUN_ID \
    LOOM_LEASE_PUBLISH_NOW LOOM_LEASE_TTL_MINUTES LOOM_LEASE_PUBLISH_HOSTNAME \
    LOOM_DAEMON_SELF_BIN LOOM_TOOLS_BIN CARGO_TARGET_DIR LOOM_FLEET_REPO \
    LOOM_DAEMON_UPDATE_GH_REPO LOOM_MACHINE_CHECKOUT LOOM_DAEMON_WORKSPACE \
    GH_CONFIG_DIR LOOM_GH_GATEWAY_DIR LOOM_GH_READER_ROOT; do
  unset "$v" 2> /dev/null || true
done
# shellcheck source=lib/write-scope-fixture.sh
source "$TEST_DIR/lib/write-scope-fixture.sh"
write_scope_register "$CO" acme/widget
cd "$CO" || exit 1
export LOOM_HOST_ID="studio-host"
export LOOM_CONFIG_DEFAULTS_FILE=""
export LOOM_WORKSPACES_PATH="$T/workspaces.json"
if [[ "${DAEMON##*/}" == loom-tools ]]; then
  # The tools binary resolves `mode` before any verb that reaches the forge.
  export LOOM_MODE=session
else
  unset LOOM_MODE
fi
# `LOOM_HOST_ID=studio-host` publishes as its opaque id (Issue #6322), the
# same value the shell publisher's suite pins.
OPAQUE_HOST="host-471642b3"

run() { # <args after `publish`>...
    OUT="$(LOOM_DAEMON_BIN="$DAEMON" "$SCRIPT" publish "$@" 2> "$STUB_DIR/stderr.log")"
    RC=$?
    ERR="$(cat "$STUB_DIR/stderr.log" 2> /dev/null || true)"
}
reset_state() {
    rm -f "$STUB_DIR"/comments.json "$STUB_DIR"/comments-fail "$STUB_DIR"/post-fail \
        "$STUB_DIR"/post-*.body "$STUB_DIR"/post-count "$STUB_DIR"/post-calls.log \
        "$STUB_DIR"/post-flags.log "$STUB_DIR"/post-forms.log "$STUB_DIR"/deletes.log \
        "$STUB_DIR"/read-calls.log "$STUB_DIR"/hide-own "$STUB_DIR"/race-peer "$STUB_DIR"/c.tmp
    # The permission probe's verdict is cached per credential: start it over,
    # so a refusal an earlier case produced never leaks into the next one.
    rm -rf "${LOOM_WRITE_SCOPE_CACHE_DIR:?}"
    write_scope_register "$CO" acme/widget
}
posts() { cat "$STUB_DIR/post-count" 2> /dev/null || echo 0; }
deletes() { wc -l < "$STUB_DIR/deletes.log" 2> /dev/null | tr -d ' ' || echo 0; }
# seed <id> <host> <sweep> <age-seconds>
seed() {
    local epoch ts
    epoch=$(( $(date -u +%s) - $4 ))
    ts="$(date -u -d "@$epoch" +%Y-%m-%dT%H:%M:%SZ 2> /dev/null || date -u -r "$epoch" +%Y-%m-%dT%H:%M:%SZ)"
    jq -n --argjson id "$1" --arg host "$2" --arg sweep "$3" --arg ts "$ts" \
        '[{id: $id, updated_at: $ts, body: ("<!-- loom:lease host=" + $host + " sweep=" + $sweep + " -->\nprose"), user: {login: "lease-owner", type: "User"}, author_association: "OWNER"}]' \
        > "$STUB_DIR/comments.json"
}

assert_rc() { assert_eq "$1" "$RC" "$2 (stderr: $(printf '%s' "$ERR" | tr '\n' ' ' | cut -c1-400))"; }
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

echo "Testing sweep-lease-publish.sh publish through $DAEMON (#17628)..."

# --- (a) a clean issue ------------------------------------------------------
reset_state
run 6320 --sweep-id sweep-A
assert_rc 0 "(a) publish exits 0 when no lease exists"
assert_eq "$OPAQUE_HOST sweep-A" "$OUT" "(a) stdout is exactly the '<host> <sweep-id>' identity line"
assert_eq "1" "$(posts)" "(a) exactly one comment was posted"
assert_eq "<!-- loom:lease host=$OPAQUE_HOST sweep=sweep-A -->" "$(head -n1 "$STUB_DIR/post-1.body")" "(a) the marker is the LITERAL first line, in the opaque host form by default"
assert_eq "input" "$(cat "$STUB_DIR/post-forms.log")" "(a) the POST went through the shared comment writer (a JSON body file), i.e. the native publisher"
assert_contains "$ERR" "OK: published lease record for issue #6320" "(a) stderr reports the publication"

# --- (b) idempotent for the same identity ----------------------------------
run 6320 --sweep-id sweep-A
assert_rc 0 "(b) the same identity again exits 0"
assert_eq "$OPAQUE_HOST sweep-A" "$OUT" "(b) the same identity is printed"
assert_eq "1" "$(posts)" "(b) no duplicate comment is posted"
assert_contains "$ERR" "not publishing a duplicate" "(b) stderr explains the no-op"

# --- (c) a fresh peer on another host --------------------------------------
reset_state
seed 500 peer-host sweep-peer 60
run 6320 --sweep-id sweep-A
assert_rc 4 "(c) a fresh peer-host lease -> exit 4"
assert_eq "" "$OUT" "(c) stdout is empty"
assert_eq "0" "$(posts)" "(c) nothing is posted over a live peer's lease"
assert_contains "$ERR" "different host" "(c) stderr names the peer-host condition"

# --- (e) a fresh peer on THIS host under another sweep ---------------------
reset_state
seed 500 "$OPAQUE_HOST" sweep-OLD 60
run 6320 --sweep-id sweep-A
assert_rc 4 "(e) a same-host, different-sweep fresh lease -> exit 4"
assert_eq "" "$OUT" "(e) stdout is empty"
assert_eq "0" "$(posts)" "(e) nothing is posted over the same-host peer"
assert_contains "$ERR" "different sweep on THIS SAME host" "(e) stderr names the same-host condition"

# --- (d) a stale peer does not block ---------------------------------------
reset_state
seed 500 peer-host sweep-peer 3600
run 6320 --sweep-id sweep-A
assert_rc 0 "(d) a stale peer lease does not block publication"
assert_eq "$OPAQUE_HOST sweep-A" "$OUT" "(d) the identity line is printed"
assert_eq "1" "$(posts)" "(d) the abandoned claim's lease is superseded"

# --- (f) an unreadable listing ---------------------------------------------
reset_state
touch "$STUB_DIR/comments-fail"
run 6320 --sweep-id sweep-A
assert_rc 0 "(f) ordinary: an unreadable listing fails open"
assert_eq "$OPAQUE_HOST sweep-A" "$OUT" "(f) ordinary: the identity line is printed"
assert_eq "1" "$(posts)" "(f) ordinary: one POST (the scoped write is still attempted)"
assert_contains "$ERR" "publishing anyway" "(f) ordinary: stderr says why"
reset_state
touch "$STUB_DIR/comments-fail"
run 6320 --sweep-id sweep-A --require-ownership
assert_rc 2 "(f) strict: an unreadable prestate exits 2"
assert_eq "" "$OUT" "(f) strict: stdout is empty"
assert_eq "0" "$(posts)" "(f) strict: nothing is posted"

# --- (g) a refused write scope ---------------------------------------------
reset_state
write_scope_register "$CO" acme/widget pull
run 6320 --sweep-id sweep-A
assert_rc 2 "(g) a credential that cannot write: exit 2"
assert_eq "" "$OUT" "(g) stdout is empty"
assert_eq "0" "$(posts)" "(g) no POST is made"
assert_contains "$ERR" "may-write refused the repo" "(g) stderr names the write-scope refusal"

# --- (h) strict: the claim is visible on re-read ---------------------------
reset_state
run 6320 --sweep-id sweep-A --require-ownership
assert_rc 0 "(h) strict publish exits 0 once its own claim is read back"
assert_eq "$OPAQUE_HOST sweep-A" "$OUT" "(h) stdout is the identity line"
assert_eq "1" "$(posts)" "(h) exactly one POST"
assert_eq "0" "$(deletes)" "(h) the winner's comment stays"

# --- (i) strict: the claim never shows -------------------------------------
reset_state
touch "$STUB_DIR/hide-own"
run 6320 --sweep-id sweep-A --require-ownership
assert_rc 2 "(i) a listing that never carries the claim: exit 2"
assert_eq "" "$OUT" "(i) stdout is empty (no identity is reported)"
assert_eq "1" "$(posts)" "(i) the POST happened once; only ownership is withheld"
assert_contains "$ERR" "could not confirm the published lease" "(i) stderr explains the indeterminate ownership"
assert_true "$([[ "$(wc -l < "$STUB_DIR/read-calls.log" | tr -d ' ')" -ge 3 ]] && echo true || echo false)" "(i) the prestate and the bounded re-reads were made"

# --- (j) strict: an earlier live peer appears after the POST ---------------
reset_state
touch "$STUB_DIR/race-peer"
run 6320 --sweep-id sweep-A --require-ownership
assert_rc 4 "(j) losing the claim order to an earlier live peer: exit 4"
assert_eq "" "$OUT" "(j) stdout is empty (ownership is not reported)"
assert_eq "1" "$(posts)" "(j) exactly one POST: the verb's exit code is final and the shell published nothing more"
assert_eq "9001" "$(cat "$STUB_DIR/deletes.log" 2> /dev/null)" "(j) only the comment this call posted is removed"
assert_contains "$ERR" "lost the claim order to an earlier live lease" "(j) stderr names the refusal"

# --- (k) usage errors keep exit 1; usage itself is the script's ------------
reset_state
run
assert_rc 1 "(k) publish without an issue number is a usage error (exit 1)"
assert_contains "$ERR" "publish requires a positive integer issue number" "(k) the script's usage message is kept"
run notanumber
assert_rc 1 "(k) a non-numeric issue number exits 1"
run 6320 --bogus-flag x
assert_rc 1 "(k) an unknown flag exits 1"
run 6320 --ttl-minutes abc
assert_rc 1 "(k) a non-numeric --ttl-minutes exits 1"
run --host worker 6320
assert_rc 1 "(k) a flag before the issue number exits 1, as the script read it"
assert_eq "0" "$(posts)" "(k) no usage-error path ever posts"
"$SCRIPT" --help > "$T/help.out" 2>&1
assert_eq "1" "$?" "(k) --help keeps the script's usage-exit convention (exit 1)"
assert_contains "$(head -n 1 "$T/help.out")" "/loom:sweep\` run (Issue #6320, Epic #6165)" "(k) --help still prints the script's own header (its shebang and title lines skipped)"
"$SCRIPT" bogus-command > /dev/null 2>&1
assert_eq "1" "$?" "(k) an unknown command keeps the script's usage exit"
run 6320 --ttl-minutes 0.5 --sweep-id sweep-frac
assert_rc 0 "(k) --ttl-minutes accepts a fractional value"

# --- (m) an older selected binary keeps the shell publisher ----------------
reset_state
cat > "$STUB_DIR/older-daemon" <<'OLDER'
#!/usr/bin/env bash
if [[ "${1:-} ${2:-}" == "forge trusted-comments" ]]; then exec jq -c -s '.'; fi
echo "error: unrecognized subcommand '$2'" >&2
exit 2
OLDER
chmod +x "$STUB_DIR/older-daemon"
OUT="$(LOOM_DAEMON_BIN="$STUB_DIR/older-daemon" "$SCRIPT" publish 6320 --sweep-id sweep-older 2> "$STUB_DIR/stderr.log")"
RC=$?
ERR="$(cat "$STUB_DIR/stderr.log")"
assert_eq "0" "$RC" "(m) with a binary that lacks the verb the shell publisher still publishes (stderr: $ERR)"
assert_eq "$OPAQUE_HOST sweep-older" "$OUT" "(m) the identity line is unchanged"
assert_eq "1" "$(posts)" "(m) one POST"
assert_eq "-F" "$(cat "$STUB_DIR/post-flags.log")" "(m) it was the script's own POST form, so nothing was exec'd"

echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
if ((TESTS_FAILED > 0)); then
    echo -e "${RED}FAILED${NC}: $TESTS_FAILED test(s) failed"
    exit 1
fi
echo -e "${GREEN}ALL PASSED${NC}"
exit 0
