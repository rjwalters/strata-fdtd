#!/usr/bin/env bash
# test-sweep-lease-fence-native.sh - `sweep-lease-fence.sh check` as an exec
# stub over `lease fence` (#17630).
#
# Runs the REAL installed script against the REAL binary this checkout built
# (LEASE_FENCE_DAEMON=<path>, loom-daemon or loom-tools) and a stub `gh` (the
# controlled forge); the branch probe is a real `git ls-remote` against a local
# bare origin. The script's own contract is the subject, so every case invokes
# the `.sh` and asserts its exit code, its stdout and its stderr; the binary is
# only ever reached through the exec.
#
#   (a)-(h), (o)-(q), (r), (x), (n): the lease legs -- every pass case (a
#       fresh own lease, no lease, a malformed marker, an unreadable listing,
#       an expired peer's, the TTL boundary, a yielded lease, all yielded, a
#       same-host yield of another sweep, a raw-hostname lease under an
#       explicit --host), and both aborts (EXPIRED 3, SUPERSEDED 4, with and
#       without --sweep-id)
#   (hb) #16969: an expired own lease passes with a WARN on a fresh `failed`
#       heartbeat written at the renewer's path in its format; `ok`, stale
#       and missing heartbeats keep exit 3
#   (u), (v), (y), (own), (w): the branch leg -- a collision 5, a failed
#       probe 5, a refused name 6, this worktree's own upstream 0, a dead
#       PR's preserved head 0; both verdicts are always reported, with the
#       exit precedence 5 > 3/4 > 6 > 0 pinned on a superseding lease
#   (k) usage errors keep the script's exit 1 and messages; --help and an
#       unknown command keep the script's own usage
#   (m) the fallback: an OLDER selected binary (no `lease fence`) keeps the
#       shell fence, and with no binary at all both documented no-binary rows
#       keep their answers (branch never pushed: 6; own upstream: 0)
#
# Needs a built binary: LEASE_FENCE_DAEMON=<path>. Without one the suite
# prints SKIP and exits 0 (a bare shell CI leg has none); the cargo test
# loom-daemon/tests/lease_fence_cli.rs hands it the binaries cargo built.

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
SCRIPT="$SCRIPTS_DIR/sweep-lease-fence.sh"
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

DAEMON="${LEASE_FENCE_DAEMON:-}"
if [[ -z "$DAEMON" || ! -x "$DAEMON" ]]; then
    echo "SKIP: LEASE_FENCE_DAEMON does not name a built loom-daemon or loom-tools"
    exit 0
fi
DAEMON="$(cd "$(dirname "$DAEMON")" && pwd -P)/$(basename "$DAEMON")"
if ! "$DAEMON" lease fence --help > /dev/null 2>&1; then
    echo "FATAL: $DAEMON does not serve 'lease fence'; rebuild it (cargo build --package loom-daemon)" >&2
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
#          absent), a failing read while comments-fail exists, the caller's
#          own jq program applied when it passes one (the shell fallback);
#   gh pr list ...                 -> $STUB_DIR/pr-list.json, else `[]` (the
#                                    closed/merged-PR probe, #10027 / #16198)
#   gh repo view ...               -> acme/widget
#   gh api graphql / .../timeline  -> the "no open linked PR" answers unless
#                                    graphql.out / timeline.out exist
#   anything else                  -> `{}`
# Every invocation is appended to gh-calls.log.
cat > "$STUB_DIR/gh" <<'STUB'
#!/usr/bin/env bash
D="${LOOM_TEST_STUB_DIR:?stub gh: LOOM_TEST_STUB_DIR not set}"
echo "$*" >> "$D/gh-calls.log"
case "${1:-}" in
  pr) if [[ -f "$D/pr-list.json" ]]; then cat "$D/pr-list.json"; else printf '[]\n'; fi ;;
  repo) printf 'acme/widget\n' ;;
  api)
    case "${2:-}" in
      graphql)
        if [[ -f "$D/graphql.out" ]]; then cat "$D/graphql.out"
        else printf '%s\n' '{"data":{"repository":{"issue":{"closedByPullRequestsReferences":{"nodes":[]}}}}}'; fi ;;
      *timeline) if [[ -f "$D/timeline.out" ]]; then cat "$D/timeline.out"; fi ;;
      repos/*/issues/*/comments*)
        [[ ! -f "$D/comments-fail" ]] || { echo "stub gh: comments fetch failed" >&2; exit 1; }
        if [[ -f "$D/comments.json" ]]; then listing="$(cat "$D/comments.json")"; else listing='[]'; fi
        filter=""; args=("$@"); i=2
        while ((i < ${#args[@]})); do [[ "${args[$i]}" == --jq ]] && filter="${args[$((i + 1))]}"; i=$((i + 1)); done
        if [[ -n "$filter" ]]; then jq -c "$filter" <<< "$listing"; else printf '%s\n' "$listing"; fi ;;
      *) printf '{}\n' ;;
    esac ;;
  *) echo "stub gh: unhandled: $*" >&2; exit 3 ;;
esac
STUB
chmod +x "$STUB_DIR/gh"
export LOOM_TEST_STUB_DIR="$STUB_DIR"
export PATH="$STUB_DIR:$PATH"
export LOOM_GH_BIN="$STUB_DIR/gh"

# --- The checkout: a repo whose origin is a local bare repository -----------
CO="$T/checkout"
BARE="$T/origin.git"
git init -q --bare "$BARE"
mkdir -p "$CO"
git -C "$CO" init -q
git -C "$CO" config user.email t@example.invalid
git -C "$CO" config user.name t
git -C "$CO" commit -q --allow-empty -m seed
git -C "$CO" checkout -q --detach
git -C "$CO" remote add origin "$BARE"
# Every ambient influence the subject reads is pinned: a dispatched session
# running this suite carries a lease host id, a fleet route and a fleet store.
for v in LOOM_LEASE_HOST_ID LOOM_REPO GH_REPO GH_TOKEN GITHUB_TOKEN LOOM_SWEEP_RUN_ID \
    LOOM_LEASE_FENCE_NOW LOOM_LEASE_TTL_MINUTES LOOM_LEASE_PUBLISH_HOSTNAME \
    LOOM_DAEMON_SELF_BIN LOOM_TOOLS_BIN CARGO_TARGET_DIR LOOM_FLEET_REPO \
    LOOM_DAEMON_UPDATE_GH_REPO LOOM_MACHINE_CHECKOUT LOOM_DAEMON_WORKSPACE \
    GH_CONFIG_DIR LOOM_GH_GATEWAY_DIR LOOM_GH_READER_ROOT LOOM_FORGE_TYPE \
    LOOM_DEFAULT_BRANCH LOOM_BRANCH_LANDED_OFFLINE; do
    unset "$v" 2> /dev/null || true
done
# shellcheck source=lib/write-scope-fixture.sh
source "$TEST_DIR/lib/write-scope-fixture.sh"
write_scope_register "$CO" acme/widget
cd "$CO" || exit 1
export HOME="$T/home"
mkdir -p "$HOME"
export LOOM_HOST_ID="studio-host"
export LOOM_CONFIG_DEFAULTS_FILE=""
export LOOM_WORKSPACES_PATH="$T/workspaces.json"
export LOOM_FORGE_TYPE=github
export LOOM_LEASE_RENEW_STATE_DIR="$STUB_DIR/renew-state"
if [[ "${DAEMON##*/}" == loom-tools ]]; then
  # The tools binary resolves `mode` before the lease read reaches the forge.
  export LOOM_MODE=session
else
  unset LOOM_MODE
fi
# `LOOM_HOST_ID=studio-host` publishes as its opaque id (Issue #6322), the
# same value the shell fence's own suite pins.
OPAQUE_HOST="host-471642b3"

# A fixed "now" -- 2026-08-15T15:52:00Z -- so age math is deterministic.
NOW_EPOCH="$(date -u -d "2026-08-15T15:52:00Z" +%s 2>/dev/null || date -u -j -f '%Y-%m-%dT%H:%M:%SZ' "2026-08-15T15:52:00Z" +%s)"
export LOOM_LEASE_FENCE_NOW="$NOW_EPOCH"
ISSUE=6309
BR="feature/issue-$ISSUE"

assert_rc() { assert_eq "$1" "$RC" "$2 (stderr: $(printf '%s' "$ERR" | tr '\n' ' ' | cut -c1-300))"; }
assert_true() {
    local cond="$1" msg="$2"
    if [[ "$cond" == "true" ]]; then pass "$msg"; else fail "$msg"; fi
}

run() { # <args after `check`>...
    OUT="$(LOOM_DAEMON_BIN="$DAEMON" "$SCRIPT" check "$@" 2> "$STUB_DIR/stderr.log")"
    RC=$?
    ERR="$(cat "$STUB_DIR/stderr.log" 2> /dev/null || true)"
}
reset_state() {
    rm -f "$STUB_DIR"/comments.json "$STUB_DIR"/comments-fail "$STUB_DIR"/pr-list.json \
        "$STUB_DIR"/graphql.out "$STUB_DIR"/timeline.out "$STUB_DIR"/gh-calls.log \
        "$STUB_DIR"/older-daemon "$STUB_DIR"/stderr.log
    rm -rf "$STUB_DIR/renew-state"
    git -C "$BARE" update-ref -d "refs/heads/$BR" 2> /dev/null || true
    git -C "$CO" checkout -q --detach 2> /dev/null || true
    git -C "$CO" branch -D "$BR" > /dev/null 2>&1 || true
    git -C "$CO" update-ref -d "refs/remotes/origin/$BR" 2> /dev/null || true
    git -C "$CO" remote set-url origin "$BARE"
}
# seed <id> <host> <sweep> <age-seconds> -- one lease record by a trusted author.
seed() {
    local epoch ts
    epoch=$((NOW_EPOCH - $4))
    ts="$(date -u -d "@$epoch" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "$epoch" +%Y-%m-%dT%H:%M:%SZ)"
    jq -n --argjson id "$1" --arg host "$2" --arg sweep "$3" --arg ts "$ts" \
        '[{id: $id, updated_at: $ts, body: ("<!-- loom:lease host=" + $host + " sweep=" + $sweep + " -->\nprose"), user: {login: "lease-owner", type: "User"}, author_association: "OWNER"}]' \
        > "$STUB_DIR/comments.json"
}
# seed_rows <rows...> -- a whole thread; each row is a JSON object.
seed_rows() { jq -n --argjson a "${1:?}" '$a' > "$STUB_DIR/comments.json"; }
row() { # <id> <body> <age-seconds>
    local epoch ts
    epoch=$((NOW_EPOCH - $3))
    ts="$(date -u -d "@$epoch" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "$epoch" +%Y-%m-%dT%H:%M:%SZ)"
    jq -cn --argjson id "$1" --arg body "$2" --arg ts "$ts" \
        '{id: $id, updated_at: $ts, body: $body, user: {login: "lease-owner", type: "User"}, author_association: "OWNER"}'
}
# heartbeat_file <host> <sweep> -- the path sweep-lease-renew.sh's
# lease_heartbeat_path builds under the renewer state dir.
heartbeat_file() {
    local digest
    digest="$(printf '%s|%s' "$1" "$2" | { sha256sum 2> /dev/null || shasum -a 256; } | cut -c1-16)"
    printf '%s/heartbeat/issue-%s-%s.heartbeat' "$LOOM_LEASE_RENEW_STATE_DIR" "$ISSUE" "$digest"
}
# write_heartbeat <host> <sweep> <cycle-epoch> <interval> <renewal> <detail>
write_heartbeat() {
    local path
    path="$(heartbeat_file "$1" "$2")"
    mkdir -p "${path%/*}"
    printf 'issue=%s\nhost=%s\nsweep=%s\ncycle_at=%s\ninterval=%s\nrenewal=%s\ndetail=%s\n' \
        "$ISSUE" "$1" "$2" "$3" "$4" "$5" "$6" > "$path"
}
verdict_is() { # <expected VERDICT line>
    assert_contains "$ERR" "$1" "the final VERDICT line reports both legs ($1)"
    assert_eq "$1" "$(printf '%s\n' "$ERR" | grep '^VERDICT:' | tail -n 1)" "...and it is the last VERDICT line"
}
push_branch() { # put <branch> on origin without this worktree tracking it
    git -C "$CO" push -q "$BARE" "HEAD:refs/heads/$BR"
}

echo "Testing sweep-lease-fence.sh check through $DAEMON (#17630)..."

# --- (a) a fresh lease of this sweep's own host ----------------------------
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 120
run "$ISSUE"
assert_rc 0 "(a) a fresh lease owned by this host -> exit 0 (PASS)"
assert_eq "" "$OUT" "(a) check prints nothing to stdout (all diagnostics go to stderr)"
assert_contains "$ERR" "lease fence OK" "(a) stderr explains the pass"
assert_contains "$ERR" "host=$OPAQUE_HOST" "(a) the default --host is the PUBLISHED opaque id (#6322)"
assert_contains "$ERR" "age 2.00 min <= ttl 15 min" "(a) the age is reported against the TTL"
verdict_is "VERDICT: issue #$ISSUE branch-exit=0 ($BR) lease-exit=0"
assert_true "$([[ "$(grep -c 'comments' "$STUB_DIR/gh-calls.log")" -ge 1 ]] && echo true || echo false)" "(a) the lease read went through gh"

# --- (b) an expired lease of this sweep's own host -------------------------
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 1200
run "$ISSUE"
assert_rc 3 "(b) an expired lease owned by THIS host -> exit 3 (ABORT EXPIRED)"
assert_contains "$ERR" "ABORT: EXPIRED" "(b) stderr distinguishes EXPIRED"
assert_contains "$ERR" "age 20.00 min > ttl 15 min" "(b) the age and TTL are reported"
verdict_is "VERDICT: issue #$ISSUE branch-exit=0 ($BR) lease-exit=3"

# --- (c) a fresh lease of a different host ----------------------------------
reset_state
seed 1 other-host sweep-b 60
run "$ISSUE"
assert_rc 4 "(c) a fresh lease held by a different host -> exit 4 (ABORT SUPERSEDED)"
assert_contains "$ERR" "ABORT: SUPERSEDED" "(c) stderr distinguishes SUPERSEDED"
assert_contains "$ERR" "other-host" "(c) the superseding host is named"
assert_contains "$ERR" "host=$OPAQUE_HOST" "(c) this sweep's own host is named"
verdict_is "VERDICT: issue #$ISSUE branch-exit=0 ($BR) lease-exit=4"

# --- (r) an expired lease of a different host (#6783) ----------------------
reset_state
seed 1 dead-host sweep-dead 1800
run "$ISSUE"
assert_rc 0 "(r) an expired lease owned by a DIFFERENT host -> exit 0 (PASS, #6783)"
assert_contains "$ERR" "DIFFERENT host" "(r) stderr explains why it is not fenced against"
assert_contains "$ERR" "dead-host" "(r) the abandoned lease's host is named"

# --- (d), (e), (f): the fail-open cases ------------------------------------
reset_state
run "$ISSUE"
assert_rc 0 "(d) no lease comment -> exit 0 (fail-open)"
assert_contains "$ERR" "no lease comment found" "(d) stderr explains the fail-open reason"
reset_state
printf '[{"id": 1, "updated_at": "%s", "body": "<!-- loom:lease host=studio-host missing-sweep-field -->\\nprose", "user": {"login": "lease-owner", "type": "User"}, "author_association": "OWNER"}]' \
    "$(date -u -d "@$((NOW_EPOCH - 60))" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "$((NOW_EPOCH - 60))" +%Y-%m-%dT%H:%M:%SZ)" > "$STUB_DIR/comments.json"
run "$ISSUE"
assert_rc 0 "(e) a malformed lease marker -> exit 0 (fail-open)"
assert_contains "$ERR" "malformed marker" "(e) stderr explains the malformed-marker pass"
reset_state
: > "$STUB_DIR/comments.json"
printf '[{"id": 1, "body": "<!-- loom:lease host=studio-host sweep=sweep-a -->\\nprose", "user": {"login": "lease-owner", "type": "User"}, "author_association": "OWNER"}]' > "$STUB_DIR/comments.json"
run "$ISSUE"
assert_rc 0 "(e2) a lease comment with no readable updated_at -> exit 0 (fail-open)"
assert_eq "0" "$RC" "(e2) the unreadable row fences nobody"
reset_state
touch "$STUB_DIR/comments-fail"
run "$ISSUE"
assert_rc 0 "(f) a gh fetch failure -> exit 0 (fail-open)"
assert_contains "$ERR" "could not fetch comments" "(f) stderr explains the fetch-failure pass"
verdict_is "VERDICT: issue #$ISSUE branch-exit=0 ($BR) lease-exit=0"

# --- (g) the TTL boundary ---------------------------------------------------
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 900
run "$ISSUE" --ttl-minutes 15
assert_rc 0 "(g) an age exactly at the TTL is not yet expired"
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 901
run "$ISSUE" --ttl-minutes 15
assert_rc 3 "(g) one second past the TTL is expired"

# --- (h) the freshest lease decides ----------------------------------------
reset_state
seed_rows "[$(row 1 "<!-- loom:lease host=old-host sweep=sweep-old -->" 3600), $(row 2 "<!-- loom:lease host=$OPAQUE_HOST sweep=sweep-new -->" 90)]"
run "$ISSUE"
assert_rc 0 "(h) the freshest (not first-in-fixture) lease decides"
assert_contains "$ERR" "sweep-new" "(h) the freshest lease's sweep is named"

# --- (o), (p), (q): yield exclusion (#6485) ---------------------------------
reset_state
seed_rows "[$(row 1 "<!-- loom:lease host=$OPAQUE_HOST sweep=sweep-a -->" 1200), $(row 2 "<!-- loom:lease host=loser-host sweep=sweep-loser -->" 60), $(row 3 "<!-- loom:lease-yield host=loser-host sweep=sweep-loser earliest_host=$OPAQUE_HOST earliest_sweep=sweep-a -->" 30)]"
run "$ISSUE"
assert_rc 3 "(o) a yielded freshest lease is excluded; the next non-yielded one decides (here: own, expired)"
assert_contains "$ERR" "host=$OPAQUE_HOST sweep=sweep-a" "(o) the yielded peer's lease is not the one judged"
reset_state
seed_rows "[$(row 2 "<!-- loom:lease host=loser-host sweep=sweep-loser -->" 60), $(row 3 "<!-- loom:lease-yield host=loser-host sweep=sweep-loser earliest_host=$OPAQUE_HOST earliest_sweep=sweep-a -->" 30)]"
run "$ISSUE"
assert_rc 0 "(p) every lease yielded -> exit 0 (fail-open)"
assert_contains "$ERR" "every lease comment" "(p) stderr explains the all-yielded pass"
reset_state
seed_rows "[$(row 1 "<!-- loom:lease host=$OPAQUE_HOST sweep=sweep-a -->" 60), $(row 2 "<!-- loom:lease-yield host=$OPAQUE_HOST sweep=sweep-older-claim earliest_host=other-host earliest_sweep=other-sweep -->" 30)]"
run "$ISSUE"
assert_rc 0 "(q) a yield for ANOTHER sweep on the same host drops nothing"
assert_contains "$ERR" "lease fence OK" "(q) the later, legitimately-reclaimed lease stands"

# --- (n) a raw-hostname lease under the opaque default ----------------------
reset_state
seed 1 studio-host sweep-a 60
run "$ISSUE"
assert_rc 4 "(n) a lease carrying the raw hostname is not the opaque default's own (#6322)"
run "$ISSUE" --host studio-host
assert_rc 0 "(n) ...and is this sweep's own under an explicit --host, compared verbatim"

# --- (x) --sweep-id narrows ownership (#15043) ------------------------------
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 60
run "$ISSUE" --sweep-id sweep-a
assert_rc 0 "(x) a fresh lease of this (host, sweep) -> exit 0"
assert_contains "$ERR" "host and sweep both match" "(x) both halves of the identity are reported"
reset_state
seed 1 "$OPAQUE_HOST" sweep-peer 1200
run "$ISSUE" --sweep-id sweep-a
assert_rc 0 "(x) an expired same-host PEER lease -> exit 0 (abandoned peer)"
assert_contains "$ERR" "DIFFERENT dispatch on this SAME host" "(x) stderr names the same-host peer"
reset_state
seed 1 "$OPAQUE_HOST" sweep-peer 60
run "$ISSUE" --sweep-id sweep-a
assert_rc 4 "(x) a fresh same-host PEER lease -> exit 4 (SUPERSEDED)"
assert_contains "$ERR" "SAME host as this sweep" "(x) stderr names the co-tenant"
reset_state
seed 1 "$OPAQUE_HOST" sweep-peer 60
run "$ISSUE" --sweep-id ""
assert_rc 0 "(x) an EMPTY --sweep-id is omitted (host-only): a same-host peer's lease reads as own"
run "$ISSUE" --sweep-id sweep-a
assert_rc 4 "(x) control: the same lease is a peer's once a sweep id is given"
verdict_is "VERDICT: issue #$ISSUE branch-exit=0 ($BR) lease-exit=4"

# --- (hb) the write-outage heartbeat (#16969) -------------------------------
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 1200
write_heartbeat "$OPAQUE_HOST" sweep-a "$((NOW_EPOCH - 5))" 300 failed renew-once-exit-1
run "$ISSUE"
assert_rc 0 "(hb) an expired own lease passes with a WARN while a live renewer reports it could not renew"
assert_contains "$ERR" "WARN: lease fence for issue #$ISSUE is PASSING an EXPIRED own lease" "(hb) the WARN line is on stderr"
assert_contains "$ERR" "renew-once-exit-1" "(hb) the heartbeat's detail is relayed"
verdict_is "VERDICT: issue #$ISSUE branch-exit=0 ($BR) lease-exit=0"
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 1200
write_heartbeat "$OPAQUE_HOST" sweep-a "$((NOW_EPOCH - 5))" 300 ok ""
run "$ISSUE"
assert_rc 3 "(hb) a heartbeat whose cycle renewed keeps the EXPIRED abort"
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 1200
write_heartbeat "$OPAQUE_HOST" sweep-a "$((NOW_EPOCH - 601))" 300 failed ""
run "$ISSUE"
assert_rc 3 "(hb) a stale heartbeat keeps the EXPIRED abort"
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 1200
write_heartbeat "$OPAQUE_HOST" sweep-b "$((NOW_EPOCH - 5))" 300 failed ""
run "$ISSUE" --sweep-id sweep-a
assert_rc 3 "(hb) a heartbeat for another (host, sweep) is not consulted"
# The path and format are the renewer's own: the stem is sha256("<host>|<sweep>")[:16].
assert_true "$([[ "$(basename "$(heartbeat_file "$OPAQUE_HOST" sweep-a)")" =~ ^issue-6309-[0-9a-f]{16}\.heartbeat$ ]] && echo true || echo false)" "(hb) the heartbeat path is the renewer's"

# --- (u) a branch already on origin ----------------------------------------
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 60
push_branch
run "$ISSUE"
assert_rc 5 "(u) the branch exists on origin -> exit 5 (BRANCH_COLLISION)"
assert_contains "$ERR" "ABORT: BRANCH_COLLISION" "(u) stderr names the collision"
assert_contains "$ERR" "NEVER create a suffix branch" "(u) the collision is a hard stop"
verdict_is "VERDICT: issue #$ISSUE branch-exit=5 ($BR) lease-exit=0"
reset_state
seed 1 other-host sweep-b 60
push_branch
run "$ISSUE"
assert_rc 5 "(u) a collision plus a superseding lease: the exit is 5"
verdict_is "VERDICT: issue #$ISSUE branch-exit=5 ($BR) lease-exit=4"
assert_contains "$ERR" "ABORT: SUPERSEDED" "(u) ...and the lease verdict is still reported (#10027)"
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 1200
push_branch
run "$ISSUE"
assert_rc 5 "(u) a collision plus an expired own lease: the exit is 5"
verdict_is "VERDICT: issue #$ISSUE branch-exit=5 ($BR) lease-exit=3"

# --- (v) the branch probe itself fails (fail closed) ------------------------
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 60
git -C "$CO" remote set-url origin "$T/no-such-origin.git"
run "$ISSUE"
assert_rc 5 "(v) an origin that cannot be asked -> exit 5, not a verified absence"
assert_contains "$ERR" "ABORT: BRANCH_COLLISION" "(v) the failed probe is reported as the fail-closed collision"

# --- (y) a refused --branch name -------------------------------------------
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 60
run "$ISSUE" --branch "--upload-pack=/tmp/x"
assert_rc 6 "(y) a branch name the probe refuses -> exit 6 (BRANCH_PROBE_UNAVAILABLE)"
assert_contains "$ERR" "ABORT: BRANCH_PROBE_UNAVAILABLE" "(y) stderr names the unavailable probe"
assert_contains "$ERR" "NOT a branch collision and NOT an all-clear" "(y) neither a collision nor an all-clear"
verdict_is "VERDICT: issue #$ISSUE branch-exit=6 (--upload-pack=/tmp/x) lease-exit=0"
reset_state
seed 1 other-host sweep-b 60
run "$ISSUE" --branch "bad..name"
assert_rc 4 "(y) an unavailable probe plus a superseding lease: the exit is 4"
verdict_is "VERDICT: issue #$ISSUE branch-exit=6 (bad..name) lease-exit=4"
reset_state
run "$ISSUE" --branch ""
assert_rc 6 "(y) an empty --branch is refused by the probe, as by the daemon"

# --- (own) this worktree's own upstream is not a collision ------------------
reset_state
git -C "$CO" checkout -q -b "$BR"
git -C "$CO" push -q -u origin "$BR"
seed 1 "$OPAQUE_HOST" sweep-a 60
run "$ISSUE"
assert_rc 0 "(own) the branch is on origin AND this worktree's upstream -> exit 0"
verdict_is "VERDICT: issue #$ISSUE branch-exit=0 ($BR) lease-exit=0"
assert_not_contains "$ERR" "BRANCH_COLLISION" "(own) no collision is reported for this claim's own push"

# --- (w) a dead PR's preserved head is not a collision (#10027) -------------
reset_state
git -C "$CO" checkout -q --detach
push_branch
TIP="$(git -C "$BARE" rev-parse "refs/heads/$BR")"
printf '[{"number": 9447, "state": "CLOSED", "mergedAt": null, "headRefOid": "%s", "url": ""}]\n' "$TIP" > "$STUB_DIR/pr-list.json"
seed 1 "$OPAQUE_HOST" sweep-a 60
run "$ISSUE"
assert_rc 0 "(w) a closed PR's preserved head -> exit 0, the lease legs decide"
assert_contains "$ERR" "BRANCH OK:" "(w) the probe's exit 6 is relayed as BRANCH OK"
assert_contains "$ERR" "CLOSED_PR_HEAD" "(w) ...with the daemon's own diagnostic"
verdict_is "VERDICT: issue #$ISSUE branch-exit=0 ($BR) lease-exit=0"
reset_state
git -C "$CO" checkout -q --detach
push_branch
printf '[]\n' > "$STUB_DIR/pr-list.json"
run "$ISSUE"
assert_rc 5 "(w) control: the same branch with no dead PR on it is a collision"

# --- (k) usage errors keep the script's exit 1; usage stays the script's ----
reset_state
run
assert_rc 1 "(k) check without an issue number is a usage error (exit 1)"
assert_contains "$ERR" "check requires a positive integer issue number (got: '')" "(k) the script's usage message is kept"
run notanumber
assert_rc 1 "(k) a non-numeric issue number exits 1"
run "$ISSUE" --bogus-flag x
assert_rc 1 "(k) an unknown flag exits 1"
assert_contains "$ERR" "unknown flag '--bogus-flag'" "(k) ...naming the flag"
run "$ISSUE" --ttl-minutes abc
assert_rc 1 "(k) a non-numeric --ttl-minutes exits 1"
assert_contains "$ERR" "--ttl-minutes must be a non-negative number (got: 'abc')" "(k) ...with the script's message"
run "$ISSUE" --ttl-minutes 0.5
assert_rc 0 "(k) --ttl-minutes accepts a decimal"
"$SCRIPT" --help > "$T/help.out" 2>&1
assert_eq "1" "$?" "(k) --help keeps the script's usage-exit convention (exit 1)"
assert_contains "$(head -n 1 "$T/help.out")" "before push / PR-open (Issue #6309, Phase 3 of Epic #6165" "(k) --help still prints the script's own header"
"$SCRIPT" bogus-command > /dev/null 2>&1
assert_eq "1" "$?" "(k) an unknown command keeps the script's usage exit"

# --- (m) the fallback: an older binary, and none at all --------------------
reset_state
seed 1 "$OPAQUE_HOST" sweep-a 60
cat > "$STUB_DIR/older-daemon" <<'OLDER'
#!/usr/bin/env bash
# A daemon from before `lease fence` and `forge trusted-comments` (#9548).
echo "error: unrecognized subcommand '$2'" >&2
exit 2
OLDER
chmod +x "$STUB_DIR/older-daemon"
OUT="$(LOOM_DAEMON_BIN="$STUB_DIR/older-daemon" "$SCRIPT" check "$ISSUE" 2> "$STUB_DIR/stderr.log")"
RC=$?
ERR="$(cat "$STUB_DIR/stderr.log")"
assert_eq "6" "$RC" "(m) an OLDER selected binary keeps the shell fence (branch 6, lease 0: exit 6)"
assert_contains "$ERR" "could not be authenticated" "(m) ...its own fail-open message proves the shell path ran"
assert_contains "$ERR" "BRANCH_PROBE_UNAVAILABLE" "(m) ...the shell's branch leg answered too (no forge check-branch on the stand-in)"

# With no binary at all, both documented rows keep their answers.
mkdir -p "$T/ghonly"
ln -sf "$STUB_DIR/gh" "$T/ghonly/gh"
reset_state
seed 1 other-host sweep-b 60
OUT="$(env -u LOOM_DAEMON_BIN -u LOOM_MODE -u CARGO_TARGET_DIR -u LOOM_PREFER_REPO_BUILD PATH="$T/ghonly:/usr/bin:/bin" "$SCRIPT" check "$ISSUE" 2> "$STUB_DIR/stderr.log")"
RC=$?
ERR="$(cat "$STUB_DIR/stderr.log")"
assert_eq "6" "$RC" "(m) no binary, branch never pushed: exit 6 (branch 6, lease 0)"
assert_contains "$ERR" "could not be authenticated" "(m) no binary: the lease check fails open"
assert_contains "$ERR" "BRANCH_PROBE_UNAVAILABLE" "(m) no binary: the branch probe is unavailable"
git -C "$CO" checkout -q -b "$BR"
git -C "$CO" push -q -u origin "$BR"
OUT="$(env -u LOOM_DAEMON_BIN -u LOOM_MODE -u CARGO_TARGET_DIR -u LOOM_PREFER_REPO_BUILD PATH="$T/ghonly:/usr/bin:/bin" "$SCRIPT" check "$ISSUE" 2> "$STUB_DIR/stderr.log")"
RC=$?
ERR="$(cat "$STUB_DIR/stderr.log")"
assert_eq "0" "$RC" "(m) no binary, this worktree's upstream is origin/$BR: exit 0 (branch 0, lease 0)"
assert_not_contains "$ERR" "BRANCH_PROBE_UNAVAILABLE" "(m) no binary: the own-upstream branch leg never probes"

echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
if ((TESTS_FAILED > 0)); then
    echo -e "${RED}FAILED${NC}: $TESTS_FAILED test(s) failed"
    exit 1
fi
echo -e "${GREEN}ALL PASSED${NC}"
exit 0
