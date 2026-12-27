#!/usr/bin/env bash
# test-champion-capped-hold-routing.sh - #11905: the Capped-PR Recovery Pass
# routes a Champion-held PR at the Doctor-cycle cap to the operator inbox.
#
# Extract-and-execute (#7979): the SHIPPED bash block that follows "Route it
# to the operator inbox once" in champion-pr-merge.md is run with `gh`,
# `loom-daemon` and `post-comment.sh` stubbed. It must post the
# marker-opened recommendation and add `loom:operator` when
# `champion-hold capped-routing` answers `route`, never touch `loom:blocked`,
# and write nothing on any other answer (the episode is routed already, and a
# human may have removed `loom:operator` since; only a human removes it).
#
# #17616: the answer is once per cap episode, not once per PR. The daemon
# decides it from the trusted thread (`champion_hold::capped_routing`, whose
# unit tests carry the #17200 and #17475 threads); this test holds the block
# to that answer.
#
# Hermetic: no network, no forge, no tokens.
#
# Usage:
#   ./.loom/scripts/tests/test-champion-capped-hold-routing.sh

# SC2016: backticks in the asserted literals are Markdown, not expansions.
# shellcheck disable=SC2016

set -eEuo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../../.claude/commands/loom" && pwd)"
else
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../.claude/commands/loom" && pwd)"
fi
CHAMPION_MD="$PROMPT_DIR/champion-pr-merge.md"

TESTS_RUN=0
TESTS_FAILED=0
pass() { TESTS_RUN=$((TESTS_RUN + 1)); echo "  PASS: $1"; }
fail() { TESTS_RUN=$((TESTS_RUN + 1)); TESTS_FAILED=$((TESTS_FAILED + 1)); echo "  FAIL: $1"; }
assert_contains() {
    if grep -qF -- "$2" <<<"$1"; then pass "$3"; else fail "$3 (missing '$2' in: $1)"; fi
}
assert_lacks() {
    if grep -qF -- "$2" <<<"$1"; then fail "$3 (unexpected '$2' in: $1)"; else pass "$3"; fi
}

BLOCK=$(awk '
    /Route it to the operator inbox once/ { armed = 1; next }
    armed && /^```bash/ { inside = 1; next }
    inside && /^```/ { exit }
    inside { print }
' "$CHAMPION_MD")

echo "Test 1: the shipped block exists and is guarded by the daemon's answer"
if [[ -n "$BLOCK" ]]; then pass "block extracted"; else fail "block not found in $CHAMPION_MD"; fi
assert_contains "$BLOCK" '<!-- champion:capped-hold-recommendation -->' "posts under the recommendation marker"
assert_contains "$BLOCK" 'loom-daemon champion-hold capped-routing --pr "$PR_NUMBER")" = route' "writes only on an affirmative route"
assert_contains "$BLOCK" '--add-label "loom:operator"' "adds loom:operator"
assert_contains "$BLOCK" '--remove-label "loom:operator"' "can take its own label back when the comment does not land"
assert_contains "$BLOCK" 'loom-daemon champion-hold classify --pr "$PR_NUMBER"' "asks the daemon before it takes a label back"
assert_contains "$BLOCK" 'loom-daemon lease pr claim "$PR_NUMBER" --role champion --step champion_merge --watch-pid' "claims the PR's Champion lease before it writes"
assert_contains "$BLOCK" 'loom-daemon lease pr release "$PR_NUMBER" --role champion --watch-pid' "releases the lease"

trap 'echo "fixture setup failed at line $LINENO ($BASH_COMMAND)" >&2' ERR
WORK=$(mktemp -d)
[[ -n "$WORK" && -d "$WORK" ]]
WORK=$(cd -- "$WORK" && pwd -P)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/bin" "$WORK/.loom/scripts" "$WORK/home" "$WORK/gh-config"

# chmod alone can succeed on a noexec mount. Launch each mock by its exact path.
write_mock() {
    local path=$1
    {
        printf '%s\n' '#!/bin/sh' '[ "$1" != --probe ] || exit 0'
        cat
    } >"$path"
    chmod +x "$path"
    "$path" --probe
}
# A stateful forge: `$STATE/label` (on/off) is loom:operator on the PR and
# `$STATE/rec` (posted) the recommendation on its thread. Builtins only: the
# mocks run with no PATH beyond themselves. `COMMENT_LANDS=true` saves
# the comment whatever post-comment.sh then exits with (a lost response).
write_mock "$WORK/bin/gh" <<'EOF'
echo "gh $*" >>"$CALLS"
[ "$GH_FAILS" != true ] || exit 1
lease=free
[ ! -e "$STATE/lease" ] || read -r lease <"$STATE/lease"
case "$*" in
    *"--add-label loom:operator")
        [ "$lease" = held ] || echo "unleased: gh $*" >>"$LEASES"
        echo on >"$STATE/label" ;;
    *"--remove-label loom:operator")
        [ "$lease" = held ] || echo "unleased: gh $*" >>"$LEASES"
        echo off >"$STATE/label" ;;
esac
EOF
write_mock "$WORK/.loom/scripts/post-comment.sh" <<'EOF'
echo "post-comment $1 $2" >>"$CALLS"
lease=free
[ ! -e "$STATE/lease" ] || read -r lease <"$STATE/lease"
[ "$lease" = held ] || echo "unleased: post-comment" >>"$LEASES"
printf '%s\n' "$4" >"$BODY_FILE"
[ "${COMMENT_EXIT:-0}" -ne 0 ] && [ "${COMMENT_LANDS:-false}" != true ] || echo posted >"$STATE/rec"
exit "${COMMENT_EXIT:-0}"
EOF
# `unreadable` is a failed read (exit 3); `old-daemon` is a loom-daemon
# without the verb (clap's usage error, exit 2). Neither prints an answer.
# `classify` answers as the daemon does for a held PR whose loom:operator the
# fleet App applied (`TEST_ADDER=human`: someone else did): `stray-operator`
# only while no recommendation answers the episode. `TEST_CLASSIFY` forces a
# failed read.
#
# `TEST_ROUTING=live` answers from the forge state as the verb does: `route`
# until the PR carries loom:operator (`ineligible`) or the recommendation
# (`routed`). The PR lease is `$STATE/lease`, and every claim and release is
# logged to `$LEASES`. `TEST_PEER` is another pass that read `route` at the
# same moment as this one, as seen from this pass's claim: `holds` (it has the
# lease now, exit 4), `routed` (it routed the episode and released first),
# `rolled-back` (its comment did not land, it took its label back and
# released). `TEST_LEASE=unreadable` is a lease list that cannot be read.
write_mock "$WORK/bin/loom-daemon" <<'EOF'
case "$*" in
    "champion-hold capped-recovery --pr 42") answer=$TEST_RECOVERY ;;
    "champion-hold capped-routing --pr 42")
        answer=$TEST_ROUTING
        if [ "$answer" = live ]; then
            answer=route
            [ ! -e "$STATE/rec" ] || answer=routed
            label=off
            [ ! -e "$STATE/label" ] || read -r label <"$STATE/label"
            [ "$label" != on ] || answer=ineligible
        fi ;;
    "lease pr claim 42 --role champion "*"--watch-pid "[0-9]*)
        echo claim >>"$LEASES"
        # The order cannot be read back after the POST: only a `--step`
        # claim refuses; a role-only claim proceeds (#6287, #12252).
        if [ "${TEST_LEASE:-}" = unordered ]; then
            case "$*" in *"--step champion_merge "*) exit 5 ;; esac
        fi
        [ "${TEST_LEASE:-}" != unreadable ] || exit 5
        case "${TEST_PEER:-}" in
            holds) exit 4 ;;
            routed) echo on >"$STATE/label"; echo posted >"$STATE/rec" ;;
        esac
        echo held >"$STATE/lease"
        exit 0 ;;
    "lease pr release 42 --role champion --watch-pid "[0-9]*)
        echo release >>"$LEASES"
        echo free >"$STATE/lease"
        exit 0 ;;
    "champion-hold classify --pr 42")
        echo "loom-daemon $*" >>"$CALLS"
        [ "${TEST_CLASSIFY:-}" != unreadable ] || exit 3
        label=off; rec=absent
        [ ! -e "$STATE/label" ] || read -r label <"$STATE/label"
        [ ! -e "$STATE/rec" ] || read -r rec <"$STATE/rec"
        if [ "$label" = on ] && [ "$rec" = absent ] && [ "${TEST_ADDER:-fleet}" = fleet ]; then
            echo "LOOM-CHAMPION-HOLD state=stray-operator pr=42 detail=merge-risk"
        else
            echo "LOOM-CHAMPION-HOLD state=champion-hold pr=42 detail=merge-risk"
        fi
        exit 0 ;;
    *) exit 3 ;;
esac
[ "$answer" != unreadable ] || exit 3
[ "$answer" != old-daemon ] || exit 2
echo "$answer"
EOF
trap - ERR

# The shipped blocks use only shell builtins and these three mocks. Give them
# a fresh shell with no host credentials, exported functions, or fallback PATH.
CALLS="$WORK/calls.log"
STATE="$WORK/state"
mkdir -p "$STATE"
LEASES="$WORK/leases.log"
reset_forge() { rm -f "$STATE/label" "$STATE/rec" "$STATE/lease"; }
forge_state() {
    local label=off rec=absent
    [[ ! -e "$STATE/label" ]] || read -r label <"$STATE/label"
    [[ ! -e "$STATE/rec" ]] || read -r rec <"$STATE/rec"
    echo "label=$label rec=$rec"
}
run_block() (
    cd "$WORK"
    : >"$CALLS"
    : >"$WORK/body.txt"
    : >"$LEASES"
    env -i HOME="$WORK/home" GH_CONFIG_DIR="$WORK/gh-config" PATH="$WORK/bin" \
        CALLS="$CALLS" BODY_FILE="$WORK/body.txt" STATE="$STATE" LEASES="$LEASES" \
        PR_NUMBER=42 PRIOR_GRANTS=0 "${@:2}" "$BASH" -uo pipefail -c "$1"
)

echo "Test 2: a cap episode with no routing -> the label, then the recommendation"
run_block "$BLOCK" TEST_ROUTING=route
OUT=$(cat "$CALLS")
assert_contains "$OUT" "post-comment 42 --pr" "posts one comment"
assert_contains "$OUT" 'gh pr edit 42 --add-label loom:operator' "adds loom:operator"
BODY=$(cat "$WORK/body.txt")
if [[ "$BODY" == "<!-- champion:capped-hold-recommendation -->"* ]]; then
    pass "the comment opens with the marker"
else
    fail "the comment must open with the marker: $BODY"
fi
assert_contains "$BODY" 'remove both `loom:blocked` and `loom:operator` to release the hold' "names the release"
assert_contains "$BODY" '`<!-- loom:doctor-cycle-grant head=<sha> -->`' "names the scoped grant marker"
FIRST=$(head -n 1 <<<"$OUT")
if [[ "$FIRST" == "gh pr edit 42 --add-label loom:operator" ]]; then
    pass "the label goes on before the comment (a failed label write leaves no marker)"
else
    fail "loom:operator must be added first, got: $FIRST"
fi
assert_lacks "$OUT" "loom:blocked" "never edits loom:blocked"
if [[ "$(grep -c . "$CALLS")" -eq 2 ]]; then
    pass "one label write and one comment, nothing else"
else
    fail "expected exactly two forge writes, got: $OUT"
fi
if grep -q '^<!-- loom:doctor-cycle-grant' <<<"$BODY"; then
    fail "the recommendation must not carry a grant marker on a line of its own: $BODY"
else
    pass "names the grant marker in prose only (a grant is a human's own comment)"
fi

echo "Test 3: the episode is routed already -> no comment, no label (idempotent)"
# `routed`: the recommendation stands and no later cap record opened a new
# episode, whether or not a human has removed loom:operator since.
# `restoring`: the grant close owes the label. `granted`: an operator's grant
# answers the cap. A failed read and an older daemon answer nothing.
for answer in routed restoring granted ineligible unreadable old-daemon ""; do
    run_block "$BLOCK" TEST_ROUTING="$answer"
    OUT=$(cat "$CALLS")
    if [[ -z "$OUT" ]]; then
        pass "no forge writes on '${answer:-<empty>}'"
    else
        fail "expected no writes on '${answer:-<empty>}', got: $OUT"
    fi
done

echo "Test 3b: a failed label write posts no recommendation (the next pass retries)"
run_block "$BLOCK" TEST_ROUTING=route GH_FAILS=true || true   # the block reports the failed write
OUT=$(cat "$CALLS")
assert_contains "$OUT" 'gh pr edit 42 --add-label loom:operator' "the label write was attempted"
assert_lacks "$OUT" "post-comment" "no marker without the label"

echo "Test 3c: a comment that did not land takes the label back off (the next pass retries both)"
# post-comment.sh exits 75 when the content budget holds the comment and
# nothing is sent. The label alone would hide the PR from the discovery query
# with no marker on the thread, so the episode would never be routed. The
# daemon reads it as stray (the fleet's label, no routing), and it comes off.
for code in 75 1; do
    reset_forge
    run_block "$BLOCK" TEST_ROUTING=route COMMENT_EXIT="$code" || true
    OUT=$(cat "$CALLS")
    WANT='gh pr edit 42 --add-label loom:operator
post-comment 42 --pr
loom-daemon champion-hold classify --pr 42
gh pr edit 42 --remove-label loom:operator'
    if [[ "$OUT" == "$WANT" ]]; then
        pass "comment exit $code: label added, comment tried, daemon asked, label removed"
    else
        fail "comment exit $code: expected add, comment, classify, remove; got: $OUT"
    fi
    assert_lacks "$OUT" "loom:blocked" "comment exit $code: never edits loom:blocked"
    if [[ "$(forge_state)" == "label=off rec=absent" ]]; then
        pass "comment exit $code: the PR is back in the discovery query"
    else
        fail "comment exit $code: the label must be off again ($(forge_state))"
    fi
done
reset_forge
if run_block "$BLOCK" TEST_ROUTING=route COMMENT_EXIT=75; then
    fail "a deferred comment must report the failed routing"
else
    pass "a deferred comment reports the failed routing"
fi
# The retry: the label is off again, so the query selects the PR, the verb
# still answers route, and the next pass writes both.
run_block "$BLOCK" TEST_ROUTING=route
if [[ "$(grep -c . "$CALLS")" -eq 2 ]] && ! grep -q -- '--remove-label' "$CALLS" &&
    [[ "$(forge_state)" == "label=on rec=posted" ]]; then
    pass "the next pass routes the episode in full"
else
    fail "the retry must add the label and post the comment: $(cat "$CALLS") ($(forge_state))"
fi

echo "Test 3d: a comment that landed behind a lost response keeps its label"
# The review of be86a5cec: the POST saved the recommendation and the response
# was lost. The episode is routed, so removing the label would leave it
# outside the inbox for good (the verb answers `routed` from then on).
for code in 1 75; do
    reset_forge
    run_block "$BLOCK" TEST_ROUTING=route COMMENT_EXIT="$code" COMMENT_LANDS=true || true
    if [[ "$(forge_state)" == "label=on rec=posted" ]] && ! grep -q -- '--remove-label' "$CALLS"; then
        pass "comment exit $code with the comment saved: the routing stands"
    else
        fail "comment exit $code with the comment saved must keep the label: $(cat "$CALLS") ($(forge_state))"
    fi
done

echo "Test 3e: two passes on one route answer share one label"
# Both read `route`. One posts; the other's comment is deferred. Whichever
# order they finish in after that post, the label and the recommendation stay.
reset_forge
run_block "$BLOCK" TEST_ROUTING=route
run_block "$BLOCK" TEST_ROUTING=route COMMENT_EXIT=75 || true
if [[ "$(forge_state)" == "label=on rec=posted" ]] && ! grep -q -- '--remove-label' "$CALLS"; then
    pass "the deferred pass leaves the other pass's routing in place"
else
    fail "a deferred pass must not undo a routing that landed: $(cat "$CALLS") ($(forge_state))"
fi

echo "Test 3f: a label this pass cannot call its own is never removed"
# Someone else applied loom:operator (the daemon reads the label's events), or
# the daemon could not read the PR: the label stays, and the pass still fails.
reset_forge
run_block "$BLOCK" TEST_ROUTING=route COMMENT_EXIT=75 TEST_ADDER=human || true
if [[ "$(forge_state)" == "label=on rec=absent" ]]; then
    pass "a human's label is left alone"
else
    fail "a label the fleet did not apply must stay: $(cat "$CALLS") ($(forge_state))"
fi
reset_forge
run_block "$BLOCK" TEST_ROUTING=route COMMENT_EXIT=75 TEST_CLASSIFY=unreadable || true
if [[ "$(forge_state)" == "label=on rec=absent" ]]; then
    pass "a failed read removes nothing"
else
    fail "an unread PR must keep its label: $(cat "$CALLS") ($(forge_state))"
fi

echo "Test 3g: a human's dismissal after a routing is never undone"
# A person cleared loom:operator after the recommendation. The verb answers
# `routed` for that episode, so the pass writes nothing.
reset_forge
run_block "$BLOCK" TEST_ROUTING=route
rm -f "$STATE/label"
run_block "$BLOCK" TEST_ROUTING=routed
if [[ ! -s "$CALLS" && "$(forge_state)" == "label=off rec=posted" ]]; then
    pass "the dismissed episode is left dismissed"
else
    fail "a dismissed episode must get no write: $(cat "$CALLS") ($(forge_state))"
fi

echo "Test 3h: overlapping passes are serialized by the PR's Champion lease"
# The review of 6237c390f: two passes read `route` before either wrote. Unleased,
# both labelled, one comment was deferred, that pass took the label back, and
# the other's recommendation then landed on a PR outside the inbox; or both
# posted. Under the lease the second pass decides again after the first is
# done. Each case below is this pass's view of one ordering.
# Builtins only: the setup test runs this file on a PATH without coreutils.
leases() {
    local line out=""
    while read -r line; do out+="$line "; done <"$LEASES"
    echo "$out"
}
reset_forge
run_block "$BLOCK" TEST_ROUTING=live
if [[ "$(leases)" == "claim release " && "$(forge_state)" == "label=on rec=posted" ]]; then
    pass "alone: one claim, both writes under the lease, one release"
else
    fail "a lone pass must route under one lease: $(leases)($(forge_state))"
fi
# Ordering 1: the peer holds the lease when this pass claims.
reset_forge
run_block "$BLOCK" TEST_ROUTING=live TEST_PEER=holds
if [[ ! -s "$CALLS" && "$(leases)" == "claim " && "$(forge_state)" == "label=off rec=absent" ]]; then
    pass "a refused claim writes nothing and releases nothing"
else
    fail "a pass without the lease must not write: $(cat "$CALLS") $(leases)($(forge_state))"
fi
# Ordering 2: the peer routed and released between this pass's read and its
# claim. This pass's own comment would be deferred: it must not get that far.
for code in 0 75 1; do
    reset_forge
    RC=0
    run_block "$BLOCK" TEST_ROUTING=live TEST_PEER=routed COMMENT_EXIT="$code" || RC=$?
    if [[ "$RC" -eq 0 && ! -s "$CALLS" && "$(leases)" == "claim release " &&
        "$(forge_state)" == "label=on rec=posted" ]]; then
        pass "comment exit $code: the second pass finds the episode routed (one label, one recommendation)"
    else
        fail "comment exit $code: the second pass must write nothing: rc=$RC $(cat "$CALLS") $(leases)($(forge_state))"
    fi
done
# Ordering 3: the peer's comment did not land and it took its label back
# before it released. The episode is still owed: this pass routes it whole.
reset_forge
run_block "$BLOCK" TEST_ROUTING=live TEST_PEER=rolled-back
if [[ "$(grep -c . "$CALLS")" -eq 2 && "$(leases)" == "claim release " &&
    "$(forge_state)" == "label=on rec=posted" ]]; then
    pass "after a peer's rollback the episode is routed once, in full"
else
    fail "a rolled-back episode must be routed by the next pass: $(cat "$CALLS") $(leases)($(forge_state))"
fi
# The recovery runs under the lease too, and every path releases it.
for failure in COMMENT_EXIT=75 COMMENT_EXIT=1 GH_FAILS=true; do
    reset_forge
    run_block "$BLOCK" TEST_ROUTING=live "$failure" && fail "$failure must report the failed routing"
    if [[ "$(leases)" == "claim release " && "$(forge_state)" != *"label=on"* ]]; then
        pass "$failure: recovered and released under the same lease"
    else
        fail "$failure: expected one claim, one release and no label: $(leases)($(forge_state))"
    fi
done
reset_forge
run_block "$BLOCK" TEST_ROUTING=live TEST_LEASE=unreadable
if [[ ! -s "$CALLS" && "$(leases)" == "claim " ]]; then
    pass "unreadable leases write nothing"
else
    fail "a pass that cannot read the leases must not write: $(cat "$CALLS") $(leases)"
fi

reset_forge
run_block "$BLOCK" TEST_ROUTING=live TEST_LEASE=unordered
if [[ ! -s "$CALLS" && "$(leases)" == "claim " && "$(forge_state)" == "label=off rec=absent" ]]; then
    pass "ownership unverified after the lease POST writes nothing"
else
    fail "an unverified claim must not write: $(cat "$CALLS") $(leases)($(forge_state))"
fi

echo "Test 4: the forward-progress exception respects the operator cycle"
RECOVERY_BLOCK=$(awk '
    /^### Step 4a: Outcome — grant another Doctor cycle/ { armed=1; next }
    armed && /^```bash/ { inside=1; next }
    inside && /^```/ { exit }
    inside && !/^PR_NUMBER=<number>/ { print }
' "$CHAMPION_MD")
for result in parked unreadable eligible; do
    run_block "$RECOVERY_BLOCK" TEST_RECOVERY="$result"
    if [[ "$result" == eligible ]]; then
        assert_contains "$(cat "$CALLS")" 'gh pr edit 42 --remove-label loom:blocked' "ordinary capped recovery can proceed"
    elif [[ -s "$CALLS" ]]; then
        fail "$result must leave the sweep cap in place"
    else
        pass "$result preserves the park"
    fi
done

echo "Test 5: docs agree"
LSM="$PROMPT_DIR/../../../docs/label-state-machine.md"
[[ -f "$LSM" ]] || LSM="$SCRIPTS_DIR/../docs/label-state-machine.md"
if grep -qF '(the inbox, #11905)' "$LSM" 2>/dev/null; then
    pass "label-state-machine.md names the inbox routing"
else
    fail "label-state-machine.md must name the inbox routing ($LSM)"
fi
if grep -qF 'once per cap episode (#17616)' "$LSM" 2>/dev/null; then
    pass "label-state-machine.md says when a re-capped held PR is routed again"
else
    fail "label-state-machine.md must say when a re-capped held PR is routed again ($LSM)"
fi
if grep -qF 'once per cap episode (#11905, #17616)' "$CHAMPION_MD"; then
    pass "the pass text says the same"
else
    fail "champion-pr-merge.md must say the routing is once per cap episode"
fi

echo
echo "$TESTS_RUN tests, $TESTS_FAILED failed"
[[ "$TESTS_FAILED" -eq 0 ]]
