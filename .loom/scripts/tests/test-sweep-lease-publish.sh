#!/usr/bin/env bash
# test-sweep-lease-publish.sh - Unit tests for sweep-lease-publish.sh (#6320).
#
# Black-box tests, mirroring test-sweep-lease-renew.sh's harness:
# sweep-lease-publish.sh is a full CLI script, so `gh` is stubbed on PATH
# (real `jq`/`date`/`awk` are used unstubbed — their logic is what's under
# test) and the real script runs as a subprocess, asserting on
# stdout/stderr/exit code and on the exact request body the stub captured.
#
# The stub reproduces real `gh api` -f/-F semantics: only `-F` applies the
# `@-` read-from-stdin magic, `-f` sends the literal string. That
# distinction is the subject of test (h) — the same trap that silently
# destroyed live lease records via sweep-lease-renew.sh.
#
# Covers:
#   (a) publish on an issue with no lease comment posts a well-formed record
#       whose LITERAL first line is the marker, and prints "<host> <sweep-id>"
#   (b) publish is idempotent for the same host+sweep-id with a fresh lease
#       (no duplicate comment posted, still exit 0)
#   (c) a fresh lease held by a DIFFERENT host -> exit 4, nothing posted
#   (d) a STALE lease (past TTL), same host or a peer's, does not block
#       publication
#   (e) regression (kicad-tools#5783): a fresh lease from a DIFFERENT sweep on the SAME
#       host -> exit 4, nothing posted (a same-host peer is just as live a
#       worktree co-occupancy hazard as a different-host one -- see the
#       "sweep-issue-5783-1790637192" style two-call sequence below, which
#       exercises this via two real, sequential `publish` invocations rather
#       than a hand-authored fixture)
#   (f) a `gh` READ failure fails open: publishes anyway
#   (g) a `gh` WRITE failure -> exit 2 (caller proceeds without a lease)
#   (h) the POST uses `-F body=@-` (stdin), never `-f` (literal "@-")
#   (i) usage errors: bad issue number, unknown flag, bad --ttl-minutes,
#       whitespace/`-->` in --host/--sweep-id
#   (j) comments that merely MENTION the marker mid-body are not leases
#       (startswith, not substring)
#   (k) --host omitted publishes the OPAQUE form of this host's identity by
#       default (Issue #6322/#6333), not the raw hostname; LOOM_LEASE_PUBLISH_
#       HOSTNAME=1 opts back into the raw form
#   (k3) blank and padded env values resolve like Rust's `non_blank`
#       (#13998): whitespace-only LOOM_LEASE_HOST_ID falls through to
#       LOOM_HOST_ID; padded trims to the same opaque id as its bare form
#   (l) publish -> fence round trip: a lease this script just published is
#       read back as "own, fresh" by sweep-lease-fence.sh's default (no
#       --host) resolution -- the exact invocation builder-pr.md makes. This
#       is the regression test for #6333: before the fix, sweep-lease-
#       publish.sh wrote the RAW host while sweep-lease-fence.sh compared
#       against the OPAQUE host, so a sweep's own fresh lease read back as a
#       PEER's and the fence self-deadlocked (exit 4) on every in-session run.
#   (m) regression (#6333 review): a fresher same-host/different-sweep lease
#       must not mask an OLDER-but-still-fresh PEER lease. Before this fix,
#       the peer check only inspected the single overall-freshest comment by
#       `updated_at` -- if that happened to be this host's own record under a
#       different sweep-id, the same-host NOTE branch published without ever
#       scanning for a genuinely different host's independently fresh lease.
#   (n) regression (Issue #5331): a fresh PEER lease that has already been
#       YIELDED (a matching `<!-- loom:lease-yield host=... sweep=...
#       earliest_host=... -->` record posted for that peer's own (host,
#       sweep) -- the daemon's dispatch-time claim-then-verify-order
#       tie-break, #6287) no longer blocks publication. Before this fix, a
#       still-"fresh" (within-TTL) but already-superseded lease kept forcing
#       every later publisher on the same issue to SKIP (exit 4) in
#       deference to a claim the tie-break machinery had already resolved
#       away -- the phantom-block mechanism that lets a multi-host race
#       churn indefinitely instead of converging. Mirrors sweep-lease-fence.
#       sh's own #6485 yield-exclusion fix, applied here on the write side.
#   (p) regression (kicad-tools#5783 AC4): two SEQUENTIAL, real `publish` calls for the
#       SAME issue with the SAME host but two DIFFERENT --sweep-id values --
#       exactly the observed kicad-tools#5781 incident shape -- result in exactly ONE
#       proceeding (the first: exit 0, one comment posted) and the second
#       exiting 4 with nothing posted, using the script's own freshly-posted
#       comment as the second call's evidence (not a hand-authored fixture).
#   (q) regression (#16758): a strict publish reports ownership only once a
#       trusted read carries the claim it just published -- the POST's
#       comment id together with this caller's host and sweep. A listing that
#       lags the acknowledged write is re-read a bounded number of times; one
#       that never shows the row, shows that id under another identity, or
#       stays unreadable exits 2 with no identity, so two strict publishers
#       can no longer both own one issue.
#
# Usage:
#   ./.loom/scripts/tests/test-sweep-lease-publish.sh

set -uo pipefail
# shellcheck source=lib/write-scope-fixture.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/write-scope-fixture.sh"

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
SCRIPT="$SCRIPTS_DIR/sweep-lease-publish.sh"

# shellcheck source=lib/assert.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"



assert_true() {
    local cond="$1" msg="$2"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$cond" == "true" ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg"
    fi
}

if [[ ! -x "$SCRIPT" ]]; then
    echo -e "${RED}FATAL${NC}: $SCRIPT not found or not executable" >&2
    exit 2
fi

STUB_DIR="$(mktemp -d)"
trap 'rm -rf "$STUB_DIR" 2>/dev/null || true' EXIT

# --- Stub gh on PATH ------------------------------------------------------
#   gh api repos/{owner}/{repo}/issues/<N>/comments --paginate --jq F
#       -> applies the real `jq` filter F to $STUB_DIR/comments.json (or "[]");
#          fails if $STUB_DIR/comments-fail exists, or once a POST has been
#          made if $STUB_DIR/comments-fail-after-post exists; counts every
#          read in $STUB_DIR/get-count. While $STUB_DIR/post-lag=N exists,
#          the first N reads after a POST answer with the listing that
#          predates the POST's own row; $STUB_DIR/comments-settled.json is
#          the listing that carries it.
#   gh api --method POST repos/{owner}/{repo}/issues/<N>/comments -F body=@-
#       -> resolves the body EXACTLY as real gh would (only -F reads stdin;
#          -f is a literal string), writes it to $STUB_DIR/post-<n>.body,
#          appends a line to $STUB_DIR/post-calls.log, prints a comment JSON;
#          fails if $STUB_DIR/post-fail exists
cat > "$STUB_DIR/gh" <<'STUB'
#!/usr/bin/env bash
D="${LOOM_TEST_STUB_DIR:?stub gh: LOOM_TEST_STUB_DIR not set}"
if [[ "$1" == "api" ]]; then
  shift
  method="GET"
  path=""
  jq_filter=""
  raw_body=""; have_raw_body=""
  typed_body=""; have_typed_body=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --method) method="$2"; shift 2 ;;
      -R|--repo)
        # Real `gh api` has no -R/--repo flag (#9552): fail exactly like it.
        echo "unknown shorthand flag: 'R' in -R" >&2; exit 1 ;;
      --paginate) shift ;;
      --jq) jq_filter="$2"; shift 2 ;;
      -f)
        if [[ "${2:-}" == body=* ]]; then raw_body="${2#body=}"; have_raw_body=1; fi
        echo "flag:-f" >> "$D/post-flags.log"
        shift 2
        ;;
      -F)
        if [[ "${2:-}" == body=* ]]; then typed_body="${2#body=}"; have_typed_body=1; fi
        echo "flag:-F" >> "$D/post-flags.log"
        shift 2
        ;;
      *)
        if [[ -z "$path" ]]; then path="$1"; fi
        shift
        ;;
    esac
  done
  echo "$path" >> "$D/api-paths.log"
  resolve_body() {
    if [[ -n "$have_typed_body" ]]; then
      case "$typed_body" in
        "@-") cat ;;
        @*) cat "${typed_body#@}" ;;
        *) printf '%s' "$typed_body" ;;
      esac
      return 0
    fi
    if [[ -n "$have_raw_body" ]]; then
      # -f is a LITERAL string: "@-" stays "@-", stdin is never read.
      printf '%s' "$raw_body"
      return 0
    fi
    return 0
  }
  if [[ "$method" == "GET" && "$path" == repos/*/issues/*/comments ]]; then
    n_gets=$(( $(cat "$D/get-count" 2>/dev/null || echo 0) + 1 ))
    echo "$n_gets" > "$D/get-count"
    if [[ -f "$D/comments-fail" || ( -f "$D/comments-fail-after-post" && -f "$D/post-count" ) ]]; then
      echo "stub gh: comments fetch failed" >&2
      exit 1
    fi
    canned="$D/comments.json"
    [[ -f "$canned" ]] || echo "[]" > "$canned"
    # Delayed visibility (#16758): the forge acknowledged the POST, but its
    # listing shows the new row only N reads later.
    if [[ -f "$D/comments-settled.json" ]] \
        && (( n_gets - "$(cat "$D/get-at-post" 2>/dev/null || echo 0)" > "$(cat "$D/post-lag")" )); then
      canned="$D/comments-settled.json"
    fi
    if [[ -n "$jq_filter" ]]; then
      jq -c "$jq_filter" "$canned"
    else
      cat "$canned"
    fi
    exit 0
  fi
  if [[ "$method" == "POST" && "$path" == repos/*/issues/*/comments ]]; then
    if [[ -f "$D/post-fail" ]]; then
      echo "stub gh: comment post failed" >&2
      exit 1
    fi
    n=$(( $(cat "$D/post-count" 2>/dev/null || echo 0) + 1 ))
    echo "$n" > "$D/post-count"
    resolve_body > "$D/post-$n.body"
    echo "$path" >> "$D/post-calls.log"
    # Race fixture: a competitor's comment (race-inject.json) landed between
    # this caller's read and its POST, so the listing it re-reads holds the
    # competitor's row too. Under post-lag (#16758) the competitor's row is
    # visible at once while this caller's own row joins the listing only
    # after N further reads.
    if [[ -f "$D/race-inject.json" || -f "$D/post-lag" ]]; then
      base="$D/race-inject.json"
      [[ -f "$base" ]] || echo "[]" > "$base"
      jq --slurpfile body <(jq -Rs . "$D/post-$n.body") --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --argjson id $((9000 + n)) \
        '. + [{id: $id, updated_at: $ts, body: $body[0], user: {login: "bot", type: "Bot"}, author_association: "OWNER"}]' \
        "$base" > "$D/listing.json"
      if [[ -f "$D/post-lag" ]]; then
        cp "$base" "$D/comments.json"
        mv "$D/listing.json" "$D/comments-settled.json"
        cat "$D/get-count" > "$D/get-at-post"
      else
        mv "$D/listing.json" "$D/comments.json"
      fi
    fi
    echo "{\"id\": $((9000 + n))}"
    exit 0
  fi
  if [[ "$method" == "DELETE" && "$path" == repos/*/issues/comments/* ]]; then
    echo "${path##*/}" >> "$D/delete-ids.log"
    exit 0
  fi
  if [[ "$method" == "PATCH" && "$path" == repos/*/issues/comments/* ]]; then
    resolve_body > "$D/patch.body"
    echo "${path##*/}" > "$D/patch-id"
    jq --arg body "$(cat "$D/patch.body")" --argjson id "${path##*/}" \
      'map(if .id == $id then .body = $body else . end)' "$D/comments.json" > "$D/patched.json"
    mv "$D/patched.json" "$D/comments.json"
    echo '{}'
    exit 0
  fi
  echo "stub gh: unhandled api args: method=$method path=$path" >&2
  exit 3
fi
echo "stub gh: unhandled args: $*" >&2
exit 3
STUB
chmod +x "$STUB_DIR/gh"

export LOOM_TEST_STUB_DIR="$STUB_DIR"
export PATH="$STUB_DIR:$PATH"
# #9548: the subject filters lease markers through `forge trusted-comments`.
# shellcheck source=lib/trust-stub.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/trust-stub.sh"
loom_trust_stub "$STUB_DIR"
# #9548: The lease write vets its write target through the write scope before it
# writes. It runs from a checkout registered as acme/widget (origin, .loom/, push
# reported to the permission probe), so the real decision admits it.
write_scope_register "$STUB_DIR/checkout" acme/widget
cd "$STUB_DIR/checkout" || exit 1
# Deterministic identity + clock for every case below.
export LOOM_HOST_ID="studio-host"
unset LOOM_LEASE_HOST_ID 2> /dev/null || true # a dispatched session running this suite carries one
# Issue #6322/#6333: by default (no LOOM_LEASE_PUBLISH_HOSTNAME opt-in), the
# script publishes the OPAQUE form of LOOM_HOST_ID, not the raw value -- this
# is the pinned first-8-hex-chars-of-sha256("loom-lease-host-id-v1:studio-host")
# result, mirroring `sweep_registry::opaque_host_id`'s exact algorithm (same
# fixture convention as test-sweep-lease-fence.sh's "host-60a4fb97").
OPAQUE_HOST="host-471642b3"

reset_state() {
    rm -f "$STUB_DIR"/comments.json "$STUB_DIR"/comments-settled.json "$STUB_DIR"/comments-fail "$STUB_DIR"/comments-fail-after-post
    rm -f "$STUB_DIR"/post-fail "$STUB_DIR"/post-lag "$STUB_DIR"/get-count "$STUB_DIR"/get-at-post "$STUB_DIR"/listing.json
    rm -f "$STUB_DIR"/post-*.body "$STUB_DIR"/post-count "$STUB_DIR"/post-calls.log
    rm -f "$STUB_DIR"/post-flags.log "$STUB_DIR"/race-inject.json "$STUB_DIR"/delete-ids.log
    unset LOOM_LEASE_PUBLISH_NOW LOOM_LEASE_HOST_ID
}

post_count() {
    cat "$STUB_DIR/post-count" 2>/dev/null || echo 0
}

run_script() {
    OUT="$("$SCRIPT" "$@" 2> "$STUB_DIR/stderr.log")"
    RC=$?
    ERR="$(cat "$STUB_DIR/stderr.log" 2> /dev/null || true)"
}

# A lease comment fixture: $1 = host, $2 = sweep id, $3 = updated_at
lease_json() {
    jq -n --arg host "$1" --arg sweep "$2" --arg ts "$3" \
        '[{updated_at: $ts, body: ("<!-- loom:lease host=" + $host + " sweep=" + $sweep + " -->\nprose")}]'
}

# A lease-YIELD comment fixture (Issue #5331 / mirrors #6485): $1 = yielding
# host, $2 = yielding sweep id, $3 = updated_at, $4 = earliest (winning) host,
# $5 = earliest (winning) sweep id.
lease_yield_json() {
    jq -n --arg host "$1" --arg sweep "$2" --arg ts "$3" --arg eh "$4" --arg es "$5" \
        '[{updated_at: $ts, body: ("<!-- loom:lease-yield host=" + $host + " sweep=" + $sweep + " earliest_host=" + $eh + " earliest_sweep=" + $es + " -->\nprose")}]'
}

NOW_ISO="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
NOW_EPOCH="$(date -u +%s)"
FRESH_ISO="$(date -u -d "@$((NOW_EPOCH - 120))" +"%Y-%m-%dT%H:%M:%SZ" 2> /dev/null \
    || date -u -r "$((NOW_EPOCH - 120))" +"%Y-%m-%dT%H:%M:%SZ")"
STALE_ISO="$(date -u -d "@$((NOW_EPOCH - 3600))" +"%Y-%m-%dT%H:%M:%SZ" 2> /dev/null \
    || date -u -r "$((NOW_EPOCH - 3600))" +"%Y-%m-%dT%H:%M:%SZ")"

echo "Testing sweep-lease-publish.sh (now=$NOW_ISO)..."

# --- (a) no existing lease -> publishes a well-formed record --------------
reset_state
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "0" "$RC" "(a) publish exits 0 when no lease exists"
assert_eq "1" "$(post_count)" "(a) exactly one comment posted"
assert_eq "$OPAQUE_HOST sweep-run-A" "$OUT" "(a) stdout is the resolved '<host> <sweep-id>' for threading into sweep-lease-renew.sh"
BODY_A="$(cat "$STUB_DIR/post-1.body" 2>/dev/null || echo MISSING)"
FIRST_LINE_A="$(head -n1 "$STUB_DIR/post-1.body" 2>/dev/null || echo MISSING)"
assert_eq "<!-- loom:lease host=$OPAQUE_HOST sweep=sweep-run-A -->" "$FIRST_LINE_A" "(a) the marker is the LITERAL first line (lease-record.md format contract), using the OPAQUE host form by default (#6322/#6333)"
assert_contains "$BODY_A" "in-session" "(a) prose identifies the record as an in-session publication"
assert_contains "$BODY_A" "defaults/docs/lease-record.md" "(a) prose points at the format contract"

# --- (h) the POST used -F (stdin), never -f (literal "@-") ----------------
assert_contains "$(cat "$STUB_DIR/post-flags.log" 2>/dev/null || echo NONE)" "flag:-F" "(h) POST passes the body with -F (stdin magic), not -f"
assert_true "$([[ "$BODY_A" != "@-" ]] && echo true || echo false)" "(h) posted body is the real comment text, not the literal '@-'"

# --- (b) idempotent for the same host+sweep-id with a fresh lease ---------
reset_state
lease_json "$OPAQUE_HOST" "sweep-run-A" "$FRESH_ISO" > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "0" "$RC" "(b) an existing fresh lease for this host+sweep-id exits 0"
assert_eq "0" "$(post_count)" "(b) no duplicate comment is posted"
assert_eq "$OPAQUE_HOST sweep-run-A" "$OUT" "(b) identity is still printed for the renewal call"
assert_contains "$ERR" "not publishing a duplicate" "(b) stderr explains the no-op"

# --- (c) a fresh lease held by a DIFFERENT host -> exit 4 ----------------
reset_state
lease_json "peer-host" "sweep-peer-1" "$FRESH_ISO" > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "4" "$RC" "(c) a fresh peer-host lease -> exit 4 (caller skips the issue)"
assert_eq "0" "$(post_count)" "(c) nothing is posted over a live peer's lease"
assert_contains "$ERR" "different host" "(c) stderr names the peer-host condition"

# --- (d) a STALE lease does not block publication ------------------------
reset_state
lease_json "peer-host" "sweep-peer-1" "$STALE_ISO" > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "0" "$RC" "(d) a stale peer lease (past TTL) does not block publication"
assert_eq "1" "$(post_count)" "(d) the abandoned claim's lease is superseded by a new record"

reset_state
lease_json "peer-host" "sweep-peer-1" "$FRESH_ISO" > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A --ttl-minutes 1
assert_eq "0" "$RC" "(d) --ttl-minutes tightens freshness: a 2-min-old peer lease is stale at ttl=1"
assert_eq "1" "$(post_count)" "(d) ... and publication proceeds"

# --- (e) regression (kicad-tools#5783): fresh lease, same host, DIFFERENT sweep id ->
# exit 4, nothing posted (was: publish anyway, the bug this issue fixes) ---
reset_state
lease_json "$OPAQUE_HOST" "sweep-run-OLD" "$FRESH_ISO" > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "4" "$RC" "(e) same-host/different-sweep fresh lease now exits 4, not 0"
assert_eq "0" "$(post_count)" "(e) nothing is posted over the same-host peer's live lease"
assert_contains "$ERR" "different sweep on THIS SAME host" "(e) stderr names the same-host peer condition distinctly from the cross-host one"

# --- (p) regression (kicad-tools#5783 AC4): two sequential real `publish` calls, same
# issue, same host, different --sweep-id -> exactly one proceeds ----------
reset_state
run_script publish 6320 --sweep-id sweep-issue-5783-a
FIRST_RC="$RC"
FIRST_POSTS="$(post_count)"
assert_eq "0" "$FIRST_RC" "(p) the first sweep's publish call proceeds (exit 0)"
assert_eq "1" "$FIRST_POSTS" "(p) the first call posts exactly one lease comment"
# Feed the first call's OWN posted comment back as evidence for the second
# call, exactly as a real forge round trip would: the second sweep's `gh api`
# read sees the first sweep's just-published record.
jq --arg body "$(cat "$STUB_DIR/post-1.body")" --arg stamp "$NOW_ISO" \
    '[{id: 42001, body: $body, updated_at: $stamp}]' -n > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-issue-5783-b
assert_eq "4" "$RC" "(p) the second, different-sweep-id call on the same issue exits 4"
assert_eq "$FIRST_POSTS" "$(post_count)" "(p) the second call posts nothing over the first sweep's live lease (post count unchanged since the first call)"
assert_contains "$ERR" "different sweep on THIS SAME host" "(p) the second call's stderr identifies a same-host peer"

# --- (m) regression (#6333): a fresher same-host/different-sweep lease must
# not mask an older-but-still-fresh PEER lease. The peer's lease
# ($FRESH_ISO, ~120s old) is NOT the overall-freshest comment -- this host's
# own different-sweep lease ($NOW_ISO, 0s old) is. Before the fix, only the
# overall freshest comment was inspected, so this host's own record took the
# same-host NOTE branch and published (exit 0) without ever seeing the
# peer's independently fresh lease.
reset_state
jq -s 'add' <(lease_json "peer-host" "sweep-peer-1" "$FRESH_ISO") \
    <(lease_json "$OPAQUE_HOST" "sweep-run-OLD" "$NOW_ISO") > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "4" "$RC" "(m) a peer's older-but-fresh lease still blocks publication even when this host's own newer lease sorts as the overall freshest"
assert_eq "0" "$(post_count)" "(m) nothing is posted over the live peer's lease"
assert_contains "$ERR" "different host" "(m) stderr names the peer-host condition"

# --- (n) regression (#5331): a fresh but ALREADY-YIELDED peer lease no
# longer blocks publication -----------------------------------------------
reset_state
jq -s 'add' <(lease_json "peer-host" "sweep-peer-1" "$FRESH_ISO") \
    <(lease_yield_json "peer-host" "sweep-peer-1" "$FRESH_ISO" "$OPAQUE_HOST" "sweep-run-A") \
    > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "0" "$RC" "(n) a fresh peer lease that has already posted its own loom:lease-yield standdown no longer blocks publication"
assert_eq "1" "$(post_count)" "(n) this host's own lease is published instead of skipping over a stood-down claim"

# (n2) sanity: a fresh peer lease with NO matching yield record still blocks
# (the yield-exclusion must be precise, not a blanket bypass).
reset_state
jq -s 'add' <(lease_json "peer-host" "sweep-peer-1" "$FRESH_ISO") \
    <(lease_yield_json "some-other-host" "sweep-other-1" "$FRESH_ISO" "peer-host" "sweep-peer-1") \
    > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "4" "$RC" "(n2) a yield record for a DIFFERENT (host, sweep) does not excuse an unrelated live peer lease"
assert_eq "0" "$(post_count)" "(n2) nothing is posted over the still-live peer's lease"

# (n3) yield is terminal for an identity, including when its lease remains.
reset_state
jq -s 'add' <(lease_json "$OPAQUE_HOST" "sweep-run-A" "$FRESH_ISO") \
    <(lease_yield_json "$OPAQUE_HOST" "sweep-run-A" "$FRESH_ISO" "peer-host" "sweep-peer-1") \
    > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "4" "$RC" "(n3) a yielded identity cannot publish a replacement invisible to readers"
assert_eq "0" "$(post_count)" "(n3) rejected reuse performs no write"
assert_contains "$ERR" "new sweep ID" "(n3) refusal explains how to start a legitimate new claim"

# (n4) a yield record alone is sufficient; no old lease need survive.
reset_state
lease_yield_json "$OPAQUE_HOST" "sweep-run-A" "$STALE_ISO" "peer-host" "sweep-peer-1" > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "4" "$RC" "(n4) a yield-only history still rejects reuse even after TTL"
assert_eq "0" "$(post_count)" "(n4) yield-only refusal performs no write"

# (n5) a new identity can claim, and reading its actual published body back
# must block a later host. Do not substitute a hand-authored lease fixture.
reset_state
lease_yield_json "$OPAQUE_HOST" "sweep-run-A" "$STALE_ISO" "peer-host" "sweep-peer-1" > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-B
assert_eq "0" "$RC" "(n5) the same host with a NEW sweep identity can publish"
jq --arg body "$(cat "$STUB_DIR/post-1.body")" --arg stamp "$FRESH_ISO" \
    '. + [{id:9001, body:$body, updated_at:$stamp}]' "$STUB_DIR/comments.json" > "$STUB_DIR/readback.json"
mv "$STUB_DIR/readback.json" "$STUB_DIR/comments.json"
"$SCRIPTS_DIR/sweep-lease-fence.sh" check 6320 > /dev/null 2> "$STUB_DIR/fence-stderr.log"
assert_eq "0" "$?" "(n5) the real fence accepts the published new identity"
assert_contains "$(cat "$STUB_DIR/fence-stderr.log")" "host matches this sweep" "(n5) fence recognizes ownership rather than failing open"
"$SCRIPTS_DIR/sweep-lease-renew.sh" renew-once 6320 --host "$OPAQUE_HOST" --sweep-id sweep-run-B > /dev/null 2> "$STUB_DIR/renew-stderr.log"
assert_eq "0" "$?" "(n5) the real renewer accepts the new identity after an old yield"
assert_eq "9001" "$(cat "$STUB_DIR/patch-id" 2>/dev/null)" "(n5) renewal patches the actual published comment"
assert_contains "$(cat "$STUB_DIR/patch.body" 2>/dev/null)" "sweep=sweep-run-B" "(n5) renewal preserves the new identity"
run_script publish 6320 --host later-peer --sweep-id sweep-later
assert_eq "4" "$RC" "(n5) a later peer is fenced by the actual new-identity lease"
assert_eq "1" "$(post_count)" "(n5) the later peer does not publish a competing lease"

# Requested yielded identity is refused even with a fresh own lease in history.
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "4" "$RC" "(n6) the original yielded identity remains rejected"
assert_contains "$ERR" "already yielded" "(n6) yield refusal takes precedence over candidate buckets"

# --- (f) a `gh` READ failure fails open ----------------------------------
reset_state
touch "$STUB_DIR/comments-fail"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "0" "$RC" "(f) a comments-read failure fails OPEN (exit 0)"
assert_eq "1" "$(post_count)" "(f) the lease is published despite unreadable evidence"
assert_contains "$ERR" "publishing anyway" "(f) stderr explains the fail-open"
rm -f "$STUB_DIR/comments-fail"

# Fresh Builder admission must not publish against an unreadable prestate.
reset_state
touch "$STUB_DIR/comments-fail"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "2" "$RC" "strict unreadable comments refuse ownership"
assert_eq "0" "$(post_count)" "strict unreadable comments post nothing"
assert_contains "$ERR" "ownership indeterminate" "strict failure explains refusal"
rm -f "$STUB_DIR/comments-fail"

reset_state
export LOOM_TEST_NO_TRUST_VERB=1
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
unset LOOM_TEST_NO_TRUST_VERB
assert_eq "2" "$RC" "strict unauthenticated comments refuse ownership"
assert_eq "0" "$(post_count)" "strict unauthenticated comments post nothing"

# #14376: two strict publishers both read an empty list; the competitor's comment
# (earlier id, fresh, different host/sweep) lands before ours. Only the earliest
# claim reports ownership; the loser removes its own comment.
reset_state
jq -n --arg ts "$FRESH_ISO" '[{id: 5, updated_at: $ts, body: "<!-- loom:lease host=peer-host sweep=sweep-peer-1 -->\nprose", user: {login: "bot", type: "Bot"}, author_association: "OWNER"}]' > "$STUB_DIR/race-inject.json"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "4" "$RC" "strict publish that lost the claim order exits 4"
assert_eq "" "$OUT" "the loser prints no identity (no renewal is started)"
assert_contains "$ERR" "lost the claim order" "loser explains the refusal"
assert_eq "9001" "$(cat "$STUB_DIR/delete-ids.log" 2>/dev/null || echo NONE)" "the loser removes only its own comment"

# The same interleaving where OUR comment is earliest keeps ownership.
reset_state
jq -n --arg ts "$FRESH_ISO" '[{id: 99999, updated_at: $ts, body: "<!-- loom:lease host=peer-host sweep=sweep-peer-1 -->\nprose", user: {login: "bot", type: "Bot"}, author_association: "OWNER"}]' > "$STUB_DIR/race-inject.json"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "0" "$RC" "strict publish with the earliest claim keeps ownership"
assert_eq "$OPAQUE_HOST sweep-run-A" "$OUT" "the winner prints its identity"

# --- (q) regression (#16758): a strict publish must see its OWN claim in the
# trusted listing before it reports ownership. The tie-break above only looks
# for an EARLIER peer, so a listing that omits this caller's comment -- a
# forge whose comment list lags an acknowledged write -- passed it, and two
# strict publishers on one issue both exited 0 with an identity. Below, the
# POST is acknowledged but every read keeps answering with the pre-POST
# listing: the reviewer's reproduction (gf180-jpeg-codec#334).
reset_state
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "1" "$(post_count)" "(q) the lease POST itself is acknowledged"
assert_eq "2" "$RC" "(q) a strict publish whose own comment never reaches the trusted listing exits 2, not 0"
assert_eq "" "$OUT" "(q) ... and prints no owner identity"
assert_contains "$ERR" "could not confirm the published lease" "(q) stderr names the unconfirmed claim"
assert_eq "4" "$(cat "$STUB_DIR/get-count" 2>/dev/null || echo NONE)" "(q) the confirmation read is bounded: the pre-publication read plus three attempts"
assert_eq "" "$(cat "$STUB_DIR/delete-ids.log" 2>/dev/null)" "(q) an unconfirmed publish removes nothing"
run_script publish 6320 --sweep-id sweep-run-B --require-ownership
assert_eq "2" "$RC" "(q) a second strict publisher against the same lagging listing is refused the same way"
assert_eq "" "$OUT" "(q) ... so a listing lag can no longer hand two sweeps the same claim"

# A listing that carries only a LATER peer is no confirmation either: the
# absence of an earlier peer is not evidence that this caller's claim exists.
reset_state
jq -n --arg ts "$FRESH_ISO" '[{id: 99999, updated_at: $ts, body: "<!-- loom:lease host=peer-host sweep=sweep-peer-1 -->\nprose", user: {login: "bot", type: "Bot"}, author_association: "OWNER"}]' > "$STUB_DIR/race-inject.json"
echo 3 > "$STUB_DIR/post-lag"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "2" "$RC" "(q) a listing that shows only a later peer, never this caller's own row, exits 2"
assert_eq "" "$OUT" "(q) ... with no owner identity"

# A trusted row that carries the returned id but ANOTHER identity contradicts
# the claim rather than lagging behind it: refused on the first read, and
# left in place -- under that id it may be another sweep's record.
reset_state
jq -n --arg ts "$STALE_ISO" '[{id: 9001, updated_at: $ts, body: "<!-- loom:lease host=other-host sweep=sweep-run-A -->\nprose"}]' > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "1" "$(post_count)" "(q) a stale foreign row does not block the POST"
assert_eq "2" "$RC" "(q) a row with the returned comment id but another host exits 2"
assert_eq "" "$OUT" "(q) ... and prints no owner identity"
assert_contains "$ERR" "another identity" "(q) stderr names the contradiction"
assert_eq "2" "$(cat "$STUB_DIR/get-count" 2>/dev/null || echo NONE)" "(q) a contradictory row is not retried: one pre-publication read, one after"
assert_eq "" "$(cat "$STUB_DIR/delete-ids.log" 2>/dev/null)" "(q) the contradictory row is not removed"

reset_state
jq -n --arg ts "$STALE_ISO" --arg host "$OPAQUE_HOST" \
    '[{id: 9001, updated_at: $ts, body: ("<!-- loom:lease host=" + $host + " sweep=sweep-run-OLD -->\nprose")}]' > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "2" "$RC" "(q) ... and so does the returned id under another sweep id on this host"
assert_eq "" "$OUT" "(q) ... with no owner identity"

# A listing that cannot be read at all after the POST is just as unconfirmed.
reset_state
touch "$STUB_DIR/comments-fail-after-post"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "1" "$(post_count)" "(q) the POST succeeds before the listing turns unreadable"
assert_eq "2" "$RC" "(q) a trusted listing that stays unreadable after the POST exits 2"
assert_eq "" "$OUT" "(q) ... with no owner identity"
assert_eq "4" "$(cat "$STUB_DIR/get-count" 2>/dev/null || echo NONE)" "(q) ... after the same bounded number of attempts"

# A lagging listing that catches up within the bound confirms the claim: the
# first read after the POST misses the row, the next one carries it.
reset_state
echo 1 > "$STUB_DIR/post-lag"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "0" "$RC" "(q) a listing that shows the published claim on a later read confirms ownership"
assert_eq "$OPAQUE_HOST sweep-run-A" "$OUT" "(q) ... and prints this caller's identity"
assert_eq "3" "$(cat "$STUB_DIR/get-count" 2>/dev/null || echo NONE)" "(q) ... after the pre-publication read, one lagging read and one confirming read"
assert_eq "" "$(cat "$STUB_DIR/delete-ids.log" 2>/dev/null)" "(q) a confirmed claim is never removed"

# Once that row is visible, the same listing decides the tie-break.
reset_state
jq -n --arg ts "$FRESH_ISO" '[{id: 5, updated_at: $ts, body: "<!-- loom:lease host=peer-host sweep=sweep-peer-1 -->\nprose", user: {login: "bot", type: "Bot"}, author_association: "OWNER"}]' > "$STUB_DIR/race-inject.json"
echo 1 > "$STUB_DIR/post-lag"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "4" "$RC" "(q) an earlier live peer on the confirming listing still wins the claim order: exit 4"
assert_eq "" "$OUT" "(q) ... with no identity printed"
assert_eq "9001" "$(cat "$STUB_DIR/delete-ids.log" 2>/dev/null || echo NONE)" "(q) ... after the loser removes only its own comment"

# --- (g) a `gh` WRITE failure -> exit 2 ----------------------------------
reset_state
touch "$STUB_DIR/post-fail"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "2" "$RC" "(g) a failed comment POST exits 2 (best-effort; caller proceeds without a lease)"
assert_contains "$ERR" "failed to publish lease comment" "(g) stderr names the write failure"
rm -f "$STUB_DIR/post-fail"

# --- (i) usage errors -----------------------------------------------------
reset_state
run_script publish notanumber
assert_eq "1" "$RC" "(i) a non-numeric issue number is a usage error"
run_script publish 6320 --bogus-flag x
assert_eq "1" "$RC" "(i) an unknown flag is a usage error"
run_script publish 6320 --ttl-minutes abc
assert_eq "1" "$RC" "(i) a non-numeric --ttl-minutes is a usage error"
run_script publish 6320 --sweep-id "has space"
assert_eq "1" "$RC" "(i) whitespace in --sweep-id is rejected (the marker grammar is space-delimited)"
run_script publish 6320 --host "evil --> host"
assert_eq "1" "$RC" "(i) a '-->' in --host is rejected (it would truncate the marker)"
assert_eq "0" "$(post_count)" "(i) no usage-error path ever posts a comment"

# --- (j) startswith, not substring ---------------------------------------
reset_state
jq -n '[{updated_at: "2999-01-01T00:00:00Z", body: "discussing `<!-- loom:lease host=peer-host sweep=s -->` as prose, not a record"}]' \
    > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A
assert_eq "0" "$RC" "(j) a comment merely MENTIONING the marker is not a lease (publication proceeds)"
assert_eq "1" "$(post_count)" "(j) ... and the record is published"

# --- (k) the raw-hostname opt-in (LOOM_LEASE_PUBLISH_HOSTNAME) still works -
reset_state
LOOM_LEASE_PUBLISH_HOSTNAME=1 run_script publish 6320 --sweep-id sweep-run-A
assert_eq "0" "$RC" "(k) the raw-hostname opt-in still publishes successfully"
assert_eq "studio-host sweep-run-A" "$OUT" "(k) LOOM_LEASE_PUBLISH_HOSTNAME=1 publishes the RAW host, not the opaque form"
FIRST_LINE_K="$(head -n1 "$STUB_DIR/post-1.body" 2>/dev/null || echo MISSING)"
assert_eq "<!-- loom:lease host=studio-host sweep=sweep-run-A -->" "$FIRST_LINE_K" "(k) the marker carries the raw host under the opt-in"

# --- (k2) LOOM_LEASE_HOST_ID outranks LOOM_HOST_ID: a session in a container
# is handed its dispatcher's lease host id, so the dispatcher's fresh lease
# under the same sweep id is this sweep's own (no-op), not a peer's (exit 4).
# `host-60a4fb97` is the pinned opaque id of "opaque-test-host"
# (test-sweep-lease-fence.sh (m)).
reset_state
lease_json "host-60a4fb97" "step-builder-6320-1" "$NOW_ISO" > "$STUB_DIR/comments.json"
LOOM_LEASE_HOST_ID="opaque-test-host" run_script publish 6320 --sweep-id step-builder-6320-1
assert_eq "0" "$RC" "(k2) the dispatcher's lease is this sweep's own under LOOM_LEASE_HOST_ID -> exit 0"
assert_eq "host-60a4fb97 step-builder-6320-1" "$OUT" "(k2) ... and the identity printed is the dispatcher's lease host"
assert_eq "0" "$(post_count)" "(k2) ... with no duplicate lease published"
run_script publish 6320 --sweep-id step-builder-6320-1
assert_eq "4" "$RC" "(k2) without LOOM_LEASE_HOST_ID the same lease reads as a peer's -> exit 4"

# --- (k3) blank and padded env values resolve like Rust's `non_blank`
# (#13998): a whitespace-only value counts as unset and falls through to
# LOOM_HOST_ID=studio-host, and a padded value trims to the same opaque id
# as its bare form -- both publish the pinned opaque form, not a distinct one.
reset_state
LOOM_LEASE_HOST_ID="   " run_script publish 6320 --sweep-id sweep-run-A
assert_eq "$OPAQUE_HOST sweep-run-A" "$OUT" "(k3) whitespace-only LOOM_LEASE_HOST_ID falls through to LOOM_HOST_ID's opaque form"
reset_state
LOOM_LEASE_HOST_ID=" studio-host " run_script publish 6320 --sweep-id sweep-run-A
assert_eq "$OPAQUE_HOST sweep-run-A" "$OUT" "(k3) padded LOOM_LEASE_HOST_ID trims to studio-host's opaque form"

# --- (l) publish -> fence round trip (regression test for #6333) ----------
# Before the fix, publish wrote the RAW host while sweep-lease-fence.sh's
# default (no --host) resolution compared against the OPAQUE host, so a
# sweep's own just-published lease read back as a PEER's -> exit 4
# (self-fencing deadlock, every in-session sweep reaching Step 1b would
# abort before push/PR-open). This exercises the exact pairing
# defaults/.claude/commands/loom/builder-pr.md makes: publish with no
# --host, then `fence check` with no --host, both resolving the same
# default identity.
reset_state
run_script publish 6320 --sweep-id sweep-run-roundtrip
assert_eq "0" "$RC" "(l) publish succeeds"
POSTED_BODY_L="$(cat "$STUB_DIR/post-1.body" 2>/dev/null || echo MISSING)"

FENCE_SCRIPT="$SCRIPTS_DIR/sweep-lease-fence.sh"
if [[ ! -x "$FENCE_SCRIPT" ]]; then
    echo -e "${RED}FATAL${NC}: $FENCE_SCRIPT not found or not executable" >&2
    exit 2
fi

# Simulate the just-published comment as it would be read back from the
# forge: same body, `updated_at` set to "now" (freshly posted).
jq -n --arg ts "$NOW_ISO" --arg body "$POSTED_BODY_L" \
    '[{updated_at: $ts, body: $body}]' > "$STUB_DIR/comments.json"

"$FENCE_SCRIPT" check 6320 > /dev/null 2> "$STUB_DIR/fence-stderr.log"
FENCE_RC=$?
FENCE_ERR="$(cat "$STUB_DIR/fence-stderr.log" 2>/dev/null || true)"
assert_eq "0" "$FENCE_RC" "(l) a lease this script just published passes its own default fence check as 'own, fresh' -- not a self-fencing deadlock"
assert_contains "$FENCE_ERR" "host matches this sweep" "(l) fence stderr confirms the published lease is recognized as this sweep's own host"

# --- (o) LOOM_REPO unset -> empty `repo_args[@]` must never surface as
# "unbound variable" and must not prevent publication (#8281). First on the
# ambient bash -- always runs -- then again under a real 3.x /bin/bash when one
# is present (macOS system bash), which is the one environment that actually
# exhibits the pre-fix bash-3.2 empty-array unbound-variable hazard; skipped,
# not failed, elsewhere. Mirrors the pattern used in test-sweep-lease-fence.sh's
# (s) case.
reset_state
unset LOOM_REPO
run_script publish 6320 --sweep-id sweep-repo-unset
assert_eq "0" "$RC" "(o) ambient bash: LOOM_REPO unset -> exit 0 (publish succeeds)"
assert_eq "1" "$(post_count)" "(o) ambient bash: the publish actually ran and posted a comment"
TESTS_RUN=$((TESTS_RUN + 1))
if [[ "$ERR" != *"unbound variable"* ]]; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: (o) ambient bash: no 'unbound variable' on stderr"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: (o) ambient bash: no 'unbound variable' on stderr"
    echo "    stderr: $ERR"
fi

LEGACY_BASH=""
if [[ -x /bin/bash ]]; then
    bash_version_output="$(/bin/bash --version 2>/dev/null)"
    if [[ "$bash_version_output" == *"version 3."* ]]; then
        LEGACY_BASH=/bin/bash
    fi
fi
if [[ -n "$LEGACY_BASH" ]]; then
    unset LOOM_REPO
    # Re-setup for bash 3.2 test run
    rm -f "$STUB_DIR"/comments.json "$STUB_DIR"/comments-fail "$STUB_DIR"/post-fail
    rm -f "$STUB_DIR"/post-*.body "$STUB_DIR"/post-count "$STUB_DIR"/post-calls.log "$STUB_DIR"/post-flags.log
    OUT="$("$LEGACY_BASH" "$SCRIPT" publish 6320 --sweep-id sweep-repo-unset-3x 2>"$STUB_DIR/stderr-legacy.log")"
    RC=$?
    ERR="$(cat "$STUB_DIR/stderr-legacy.log" 2>/dev/null || true)"
    assert_eq "0" "$RC" "(o) bash 3.2: LOOM_REPO unset -> exit 0 (publish succeeds)"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$ERR" != *"unbound variable"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: (o) bash 3.2: no 'unbound variable' on stderr"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: (o) bash 3.2: no 'unbound variable' on stderr"
        echo "    stderr: $ERR"
    fi
else
    echo "· skipped: (o) bash 3.2 unbound-variable regression check (no 3.x /bin/bash on this host)"
fi

# --- (r) the retained shell publisher with NO Loom binary at all (#17628) ----
# Wherever the selected binary serves `lease publish` the script is a thin
# exec stub over it; every case above runs the shell publisher through the
# trust stub, which models an OLDER binary (one with the trust helper but not
# the verb): its `lease publish --help` probe fails. These three run with no
# binary anywhere, so nothing the fallback does can consult one: not the
# capability probe, not `forge trusted-comments`, not `forge may-write`.
#   (r0) the older binary with the trust helper, strict: own claim visible on
#        re-read -> 0, identity line, 1 POST; a fresh peer -> 4, empty, 0 POSTs
#   (r1) no binary, ordinary, write accepted      -> 0, identity line, 1 POST
#   (r2) no binary, strict                        -> 2, empty,        0 POSTs
#   (r3) no binary, ordinary, write rejected      -> 2, empty,        0 POSTs
reset_state
# The stub shows the posted comment on the next read once a race fixture exists.
echo '[]' > "$STUB_DIR/race-inject.json"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "0" "$RC" "(r0) an older binary's trust helper, strict, own claim visible on re-read: exit 0 (stderr: $ERR)"
assert_eq "$OPAQUE_HOST sweep-run-A" "$OUT" "(r0) stdout is the identity line"
assert_eq "1" "$(post_count)" "(r0) exactly one POST"
reset_state
lease_json "peer-host" "sweep-peer-1" "$FRESH_ISO" > "$STUB_DIR/comments.json"
run_script publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "4" "$RC" "(r0) an older binary's trust helper, strict, a fresh peer: exit 4"
assert_eq "" "$OUT" "(r0) stdout is empty"
assert_eq "0" "$(post_count)" "(r0) nothing is posted over the peer"

# A PATH that holds neither Loom binary: the suite's own directory carries the
# trust stub as `loom-daemon` (an OLDER binary, see (r0)), so only its `gh` is
# linked in; and no build output anywhere the locator looks ($CARGO_TARGET_DIR,
# a repo build, the machine install).
clean_bin_path() {
    local p out="" dirs=()
    IFS=: read -ra dirs <<< "$PATH"
    for p in "${dirs[@]}"; do
        [[ -e "$p/loom-daemon" || -e "$p/loom-tools" ]] && continue
        out="${out:+$out:}$p"
    done
    printf '%s' "$out"
}
run_without_binary() {
    mkdir -p "$STUB_DIR/gh-only"
    ln -sf "$STUB_DIR/gh" "$STUB_DIR/gh-only/gh"
    OUT="$(env -u LOOM_DAEMON_BIN -u LOOM_DAEMON_SELF_BIN -u LOOM_MODE -u LOOM_PREFER_REPO_BUILD \
        -u CARGO_TARGET_DIR LOOM_DAEMON_BIN_DIR=/nonexistent LOOM_TOOLS_BIN=/nonexistent/loom-tools \
        PATH="$STUB_DIR/gh-only:$(clean_bin_path)" \
        "$SCRIPT" "$@" 2> "$STUB_DIR/stderr.log")"
    RC=$?
    ERR="$(cat "$STUB_DIR/stderr.log" 2>/dev/null || true)"
}

reset_state
run_without_binary publish 6320 --sweep-id sweep-run-A
assert_eq "0" "$RC" "(r1) no binary, ordinary, write accepted: exit 0 (stderr: $ERR)"
assert_eq "$OPAQUE_HOST sweep-run-A" "$OUT" "(r1) stdout is the identity line"
assert_eq "1" "$(post_count)" "(r1) exactly one POST"
assert_contains "$ERR" "publishing anyway" "(r1) an unauthenticated listing fails open for an ordinary caller"

reset_state
run_without_binary publish 6320 --sweep-id sweep-run-A --require-ownership
assert_eq "2" "$RC" "(r2) no binary, strict: exit 2"
assert_eq "" "$OUT" "(r2) stdout is empty (no identity is reported)"
assert_eq "0" "$(post_count)" "(r2) nothing is posted"

reset_state
git -C "$STUB_DIR/checkout" remote add upstream https://github.com/acme/upstream.git
run_without_binary publish 6320 --sweep-id sweep-run-A
assert_eq "2" "$RC" "(r3) no binary, ordinary, write rejected: exit 2 (stderr: $ERR)"
assert_eq "" "$OUT" "(r3) stdout is empty"
assert_eq "0" "$(post_count)" "(r3) no POST was made"
assert_contains "$ERR" "may-write refused the repo" "(r3) the single-origin write-scope fallback refuses a fork checkout"
git -C "$STUB_DIR/checkout" remote remove upstream

# --- Contract checks (mirrors test-sweep-lease-renew.sh) ------------------
"$SCRIPT" --help > "$STUB_DIR/help.out" 2>&1
HELP_RC=$?
assert_true "$([[ -s "$STUB_DIR/help.out" ]] && echo true || echo false)" "--help prints usage text"
assert_eq "1" "$HELP_RC" "--help exits 1 (usage-exit convention, matches sweep-lease-renew.sh)"
"$SCRIPT" bogus-command > /dev/null 2>&1
BOGUS_RC=$?
assert_true "$([[ "$BOGUS_RC" -ne 0 ]] && echo true || echo false)" "an unknown command exits non-zero"

# --- (p) LOOM_REPO set -> the repo is addressed in the endpoint PATH, never
# via `-R` (#9552): `gh api` has no -R flag, so the old splice made both the
# read and the POST fail and no lease was ever written.
reset_state
: > "$STUB_DIR/api-paths.log"
LOOM_REPO=acme/widget run_script publish 6320 --sweep-id sweep-repo-set
assert_eq "0" "$RC" "(p) LOOM_REPO set -> exit 0 (publish succeeds)"
assert_eq "1" "$(post_count)" "(p) LOOM_REPO set: the lease comment was actually posted"
assert_eq "repos/acme/widget/issues/6320/comments
repos/acme/widget/issues/6320/comments" "$(cat "$STUB_DIR/api-paths.log")" "(p) LOOM_REPO set: both the read and the POST name the repo in the path"

echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
if ((TESTS_FAILED > 0)); then
    echo -e "${RED}FAILED${NC}: $TESTS_FAILED test(s) failed"
    exit 1
fi
echo -e "${GREEN}ALL PASSED${NC}"
exit 0
