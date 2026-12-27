#!/usr/bin/env bash
# test-champion-pr-merge-unblock-gates.sh - #15942 / #15950 / #16115: Champion
# Step 5's `ALL_RESOLVED=true` branch must not promote an unblocked issue to
# `loom:issue` unless guide.md's `check_and_unblock` would - and must not
# lift `loom:blocked` at all when Guide would keep it on.
#
# Step 5 used to run an unconditional
#   gh issue edit "$blocked" --remove-label "loom:blocked" --add-label "loom:issue"
# so (a) an issue parked `by=curator` BEFORE approval was pushed straight
# into the Builder queue with no points estimate and no Champion evaluation,
# (b) a split tracker whose last child had just merged was re-promoted
# (#13635, the failure Guide's split-state gate exists for), (c) an issue
# whose own implementing PR was still open but blocked / operator-held /
# CONFLICTING had its hold cleared the moment a body-declared prerequisite
# merged (#15950, the failure Guide's superseding-block gate (#4634/#7267)
# exists for), and (d) an issue a role had re-parked with a reason-only
# record (naming no blocker) over its `Blocked by` records had that hold
# lifted when a later blocker's PR merged (#16115: the merge-triggered twin
# of Guide's #16111 gate; 2am#8896). Step 5 now runs the same four gates, in
# the same order, as guide.md -> check_and_unblock:
#   1. `loom-daemon park-record parse --json <<<"$BLOCKED_BODY" | jq -r '<verdict>'`
#      - `hold` (a non-transient record naming no blocker, with a later `at=`
#      than every blocker record) leaves `loom:blocked` in place: no label
#      edit, no comment, and gates 2-4 never run;
#   2. `has_superseding_block "$blocked"` - true leaves `loom:blocked` in
#      place: no label edit, no comment, and gates 3-4 never run;
#   3. `loom-daemon forge parent split-state --parent "$blocked"` - any exit
#      but 1 removes ONLY `loom:blocked` (fail closed);
#   4. `was_previously_approved "$blocked"` - true restores `loom:issue`,
#      false removes only `loom:blocked` (back to curation/approval).
#
# Extract-and-execute (#7979), not a mirror: the `ALL_RESOLVED=true` branch,
# both functions and the reason-only gate's jq verdict are lifted VERBATIM
# out of champion-pr-merge.md and run against stubbed `gh`, `loom-daemon` and
# post-comment.sh. The approval read is the REAL extracted function over
# canned label-event history, so "never approved" is driven by events, not by
# a canned `echo false`. The superseding read is the REAL extracted function
# over canned linked-PR fixtures (`closedByPullRequestsReferences` + `gh pr
# view` state/labels/merge state) answered by explicit `gh` stub arms - never
# by an unhandled `gh` subcommand failing behind the function's `2>/dev/null`,
# which would read as "no linked PR" and silently pass every hold case. The
# park read is answered by an explicit `park-record parse --json` stub arm per
# body fixture - never by an unhandled `loom-daemon` subcommand failing behind
# the gate's `2>/dev/null`, which would read as "no hold signal" and silently
# pass every clearing case. Both function texts and the jq verdict are also
# asserted byte-identical to guide.md's, so the two prompts cannot drift into
# divergent definitions.
#
# Hermetic: no network, no forge, no tokens.
#
# Usage:
#   ./.loom/scripts/tests/test-champion-pr-merge-unblock-gates.sh

# SC2034: blocked / PR_NUMBER / CLOSED_ISSUE / ALL_RESOLVED are read by the
# eval'd shipped branch. SC2016: the single-quoted needles are the literal
# text of the shipped code, not expansions.
# shellcheck disable=SC2034,SC2016

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
# Installed (.loom/scripts -> ../../.claude) vs. source (defaults/scripts ->
# ../.claude) layouts differ in depth; probe both (#6725).
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../../.claude/commands/loom" && pwd)"
else
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../.claude/commands/loom" && pwd)"
fi
CHAMPION_MD="$PROMPT_DIR/champion-pr-merge.md"
GUIDE_MD="$PROMPT_DIR/guide-unblocking.md"

source "$TEST_DIR/lib/assert.sh"

if ! command -v jq >/dev/null 2>&1; then
    echo "SKIP: jq not available"
    exit 0
fi

# ---- extraction -------------------------------------------------------------
# Step 5's ```bash block: the first one after the "### Step 5:" heading
# (not Step 5.5's).
STEP5="$(awk -v m='### Step 5: Unblock Dependent Issues' '
    f == 0 && index($0, m) == 1 { f = 1; next }
    f == 1 && /^```bash$/  { f = 2; next }
    f == 2 && /^```$/      { exit }
    f == 2                 { print }
' "$CHAMPION_MD")"

# The ALL_RESOLVED=true branch: from its `if` line to the first `  fi` at the
# same indent (the nested superseding and split-gate `fi`s sit deeper, at 4+
# spaces).
UNBLOCK_BRANCH="$(awk -v s='  if [ "$ALL_RESOLVED" = true ]; then' -v e='  fi' '
    $0 == s { f = 1 }
    f       { print }
    f && $0 == e { exit }
' <<<"$STEP5")"

extract_fn() { sed -n "/^$1() {\$/,/^}\$/p" "$2"; }
WPA_CHAMPION="$(extract_fn was_previously_approved "$CHAMPION_MD")"
WPA_GUIDE="$(extract_fn was_previously_approved "$GUIDE_MD")"
HSB_CHAMPION="$(extract_fn has_superseding_block "$CHAMPION_MD")"
HSB_GUIDE="$(extract_fn has_superseding_block "$GUIDE_MD")"

# The reason-only gate's jq verdict (#16115): everything between the `jq -r '`
# of the `reason_park=$(loom-daemon park-record parse --json ...)` read and
# the `'` closing it. Indentation counts - it is part of the program's bytes.
extract_reason_park_jq() {
    awk -v q="\047" '
        !f && index($0, "reason_park=$(loom-daemon park-record parse --json") { $0 = substr($0, index($0, "jq -r " q) + 7); f = 1 }
        f { if ((n = index($0, q))) { print substr($0, 1, n - 1); exit } print }
    ' "$1"
}
RP_CHAMPION="$(extract_reason_park_jq "$CHAMPION_MD")"
RP_GUIDE="$(extract_reason_park_jq "$GUIDE_MD")"

# ---- sandbox + forge stubs --------------------------------------------------
WORK="$(mktemp -d)" && trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/.loom/scripts" "$WORK/events" "$WORK/closers" "$WORK/prs"
cat >"$WORK/.loom/scripts/post-comment.sh" <<'EOF'
#!/usr/bin/env bash
# args: <number> --body <text>
echo "POST issue=$1" >>"$STUB_LOG"
printf '%s' "$3" >"${POST_BODY:-/dev/null}"
EOF
chmod +x "$WORK/.loom/scripts/post-comment.sh"

# Label-event history per issue (oldest-first, like the real endpoint).
# 42: approved, then parked - `loom:issue` was applied and later removed.
echo '[{"event":"labeled","label":{"name":"loom:curated"}},{"event":"labeled","label":{"name":"loom:issue"}},{"event":"unlabeled","label":{"name":"loom:issue"}},{"event":"labeled","label":{"name":"loom:blocked"}}]' >"$WORK/events/events-42.json"
# 1998: the #15942 shape - parked by the Curator before estimation/promotion;
# never carried `loom:issue`.
echo '[{"event":"labeled","label":{"name":"loom:triage"}},{"event":"labeled","label":{"name":"loom:blocked"}}]' >"$WORK/events/events-1998.json"
# 7: a split tracker that once carried `loom:issue` (an operator's accidental
# add/remove) - approval archaeology alone would promote it.
cp "$WORK/events/events-42.json" "$WORK/events/events-7.json"

# Linked-PR fixtures for the superseding gate (#15950). `closers-<n>.json` is
# what `gh issue view <n> --json closedByPullRequestsReferences` returns; an
# issue without one (42, 1998, 7) has no PR that would close it. `pr-<n>.json`
# is what `gh pr view <n> --json state,labels,mergeable,mergeStateStatus`
# returns.
#
#   5001 -> PR 5101: OPEN + loom:changes-requested (the original #4634 case)
#   5002 -> PR 5102: OPEN + loom:blocked
#   5003 -> PR 5103: OPEN + loom:operator only, clean merge state (#7267)
#   5004 -> PR 5104: OPEN, clean labels, mergeable=CONFLICTING
#   5005 -> PR 5105: OPEN, clean labels, mergeStateStatus=DIRTY
#   5006 -> PR 5106: OPEN, clean labels, mergeStateStatus=CONFLICTING
#   5007 -> PR 5107: MERGED
#   5008 -> PR 5108: CLOSED (not merged)
#   5009 -> PR 5109: OPEN + loom:review-requested, MERGEABLE/CLEAN
# Every one of them carried `loom:issue` before it was built, so without the
# superseding gate Step 5 would restore it.
echo '{"closedByPullRequestsReferences":[]}' >"$WORK/closers/none.json"
link_pr() { printf '{"closedByPullRequestsReferences":[{"number":%s}]}\n' "$2" >"$WORK/closers/closers-$1.json"; }
pr_fixture() { # <pr> <state> <labels-json> <mergeable> <mergeStateStatus>
    printf '{"state":"%s","labels":[%s],"mergeable":"%s","mergeStateStatus":"%s"}\n' "$2" "$3" "$4" "$5" >"$WORK/prs/pr-$1.json"
}
pr_fixture 5101 OPEN '{"name":"loom:changes-requested"}' MERGEABLE CLEAN; link_pr 5001 5101
pr_fixture 5102 OPEN '{"name":"loom:blocked"}' MERGEABLE CLEAN; link_pr 5002 5102
pr_fixture 5103 OPEN '{"name":"loom:operator"}' MERGEABLE CLEAN; link_pr 5003 5103
pr_fixture 5104 OPEN '' CONFLICTING UNSTABLE; link_pr 5004 5104
pr_fixture 5105 OPEN '' MERGEABLE DIRTY; link_pr 5005 5105
pr_fixture 5106 OPEN '' MERGEABLE CONFLICTING; link_pr 5006 5106
pr_fixture 5107 MERGED '{"name":"loom:pr"}' MERGEABLE CLEAN; link_pr 5007 5107
pr_fixture 5108 CLOSED '' UNKNOWN UNKNOWN; link_pr 5008 5108
pr_fixture 5109 OPEN '{"name":"loom:review-requested"}' MERGEABLE CLEAN; link_pr 5009 5109
for n in 5001 5002 5003 5004 5005 5006 5007 5008 5009; do
    cp "$WORK/events/events-42.json" "$WORK/events/events-$n.json"
done

# Park-record fixtures for the reason-only gate (#16111 / #16115).
# `parks/park-<key>.json` is what `loom-daemon park-record parse --json`
# answers for a body: the daemon's envelope, each record in its `record_json`
# shape (blocker, blocker_repo, by, at, reason, transient; `blockers` is not
# read by the verdict). The stub cannot parse a body, so the body Step 5 hands
# it names the fixture on a `<!-- park-fixture:<key> -->` line. `at` is in the
# daemon's own `2026-11-30T14:08:39Z` shape - the only one fromdateiso8601
# reads.
#
#   resolved            - one `Blocked by #1957` record: the ordinary Step 5 body
#   newer-reason        - 2am#8896: blockers parked 10:09, then a role's
#                         reason-only park at 14:08 -> the hold stands
#   reason-only         - no blocker record at all, a reason-only park over
#                         prose `Depends on #1957` -> the hold stands
#   older-reason        - the reason-only record (2026-10-06) predates the
#                         blockers -> the newer `Blocked by` record wins
#   undated-reason      - reason-only record with at=null
#   unparseable-reason  - reason-only record whose at= is not a timestamp
#   transient           - a `--transient` reason-only record newer than the
#                         blockers (its own release path)
#   no-records          - the daemon's no-record envelope (exit 1)
#   daemon-failure      - no file: the daemon exits 2 and prints nothing (an
#                         old binary without the subcommand)
#   non-json            - no file: a human error line where the envelope
#                         should be
mkdir -p "$WORK/parks"
R_1957='{"blocker":1957,"blocker_repo":null,"by":"curator","at":"2026-11-30T10:09:21Z","reason":"needs the schema migration","transient":null}'
R_1958='{"blocker":1958,"blocker_repo":null,"by":"curator","at":"2026-11-30T10:09:21Z","reason":"needs the backfill","transient":null}'
R_ATTENDED='{"blocker":null,"blocker_repo":null,"by":"curator","at":"2026-11-30T14:08:37Z","reason":"attended: telemetry store","transient":null}'
R_OLD='{"blocker":null,"blocker_repo":null,"by":"daemon","at":"2026-10-06T12:00:00Z","reason":"pr-less hold","transient":null}'
R_UNDATED='{"blocker":null,"blocker_repo":null,"by":"daemon","at":null,"reason":"insta-crash quarantine","transient":null}'
R_UNPARSEABLE='{"blocker":null,"blocker_repo":null,"by":"daemon","at":"x","reason":"legacy record","transient":null}'
R_TRANSIENT='{"blocker":null,"blocker_repo":null,"by":"builder","at":"2026-11-30T14:08:37Z","reason":null,"transient":{"cause":"capacity:batch","attempt":1,"until":"2026-11-30T14:38:37Z","due":false,"escalate":false}}'
envelope() { # <records-json> -> the daemon's envelope; declared iff any record
    local declared=false; [[ -n "$1" ]] && declared=true
    printf '{"records":[%s],"blockers":[],"withdrawn":[],"declared":%s}\n' "$1" "$declared"
}
envelope "$R_1957" >"$WORK/parks/park-resolved.json"
envelope "$R_1957, $R_1958, $R_ATTENDED" >"$WORK/parks/park-newer-reason.json"
envelope "$R_ATTENDED" >"$WORK/parks/park-reason-only.json"
envelope "$R_1957, $R_1958, $R_OLD" >"$WORK/parks/park-older-reason.json"
envelope "$R_1957, $R_1958, $R_UNDATED" >"$WORK/parks/park-undated-reason.json"
envelope "$R_1957, $R_1958, $R_UNPARSEABLE" >"$WORK/parks/park-unparseable-reason.json"
envelope "$R_1957, $R_1958, $R_TRANSIENT" >"$WORK/parks/park-transient.json"
envelope "" >"$WORK/parks/park-no-records.json"

gh() {
    case "${1:-} ${2:-}" in
        "issue edit") echo "EDIT $*" >>"$STUB_LOG" ;;
        "issue view")
            # has_superseding_block's closing-PR read: only the exact --json
            # field and --jq filter the shipped function sends are answered,
            # with the REAL jq over a per-issue fixture (absent => no linked
            # PR). Anything else is logged, never silently swallowed.
            [[ "${3:-}" =~ ^[0-9]+$ && "${4:-}" == "--json" && "${5:-}" == "closedByPullRequestsReferences" && "${6:-}" == "--jq" ]] \
                || { echo "UNEXPECTED gh issue view: $*" >>"$STUB_LOG"; echo "unexpected gh issue view: $*" >&2; return 99; }
            echo "CLOSERS $3" >>"$STUB_LOG"
            local closers="$WORK/closers/closers-$3.json"
            [[ -f "$closers" ]] || closers="$WORK/closers/none.json"
            jq -r "$7" "$closers" ;;
        "pr view")
            # has_superseding_block's per-PR state/labels/merge-state read.
            [[ "${3:-}" =~ ^[0-9]+$ && "${4:-}" == "--json" && "${5:-}" == "state,labels,mergeable,mergeStateStatus" && -f "$WORK/prs/pr-${3:-}.json" ]] \
                || { echo "UNEXPECTED gh pr view: $*" >>"$STUB_LOG"; echo "unexpected gh pr view: $*" >&2; return 99; }
            echo "PRVIEW $3" >>"$STUB_LOG"
            cat "$WORK/prs/pr-$3.json" ;;
        "api --paginate")
            local path="" filter="" a
            local -a args=("$@")
            for ((a = 0; a < ${#args[@]}; a++)); do
                [[ "${args[a]}" == "--jq" ]] && filter="${args[a + 1]}"
            done
            path="${args[2]}"
            echo "API $path" >>"$STUB_LOG"
            [[ "$path" =~ ^repos/\{owner\}/\{repo\}/issues/([0-9]+)/events\?per_page=100$ ]] || { echo "UNEXPECTED gh api path: $path" >>"$STUB_LOG"; echo "unexpected gh api path: $path" >&2; return 99; }
            jq -r "$filter" "$WORK/events/events-${BASH_REMATCH[1]}.json" ;;
        *) echo "UNEXPECTED gh call: $*" >>"$STUB_LOG"; echo "unexpected gh call: $*" >&2; return 99 ;;
    esac
}
loom-daemon() {
    case "${1:-} ${2:-} ${3:-}" in
        "forge parent split-state")
            [[ "${4:-}" == "--parent" ]] || { echo "UNEXPECTED split-state args: $*" >>"$STUB_LOG"; echo "unexpected split-state args: $*" >&2; return 99; }
            echo "SPLIT $5" >>"$STUB_LOG"
            echo "$SPLIT_OUT"
            return "$SPLIT_RC" ;;
        "park-record parse --json")
            # The reason-only gate's park-record read. The body on stdin names
            # the fixture to serve (`<!-- park-fixture:<key> -->`); a file
            # fixture is answered with the daemon's own exit contract (1 = no
            # record), which the verdict never reads - jq's status is the
            # pipeline's. `daemon-failure` prints nothing and exits 2 (an old
            # binary without the subcommand); `non-json` prints a human error
            # line where the envelope should be.
            cat >"$WORK/park_body"
            local key
            key=$(sed -n 's/^<!-- park-fixture:\(.*\) -->$/\1/p' "$WORK/park_body")
            case "$key" in
                daemon-failure) echo "PARKPARSE $key" >>"$STUB_LOG"; return 2 ;;
                non-json) echo "PARKPARSE $key" >>"$STUB_LOG"; echo "error: park-record: no such subcommand"; return 0 ;;
                *)
                    [[ -n "$key" && -f "$WORK/parks/park-$key.json" ]] || { echo "UNEXPECTED park-record key: ${key:-<none>}" >>"$STUB_LOG"; echo "unexpected park-record key: ${key:-<none>}" >&2; return 99; }
                    echo "PARKPARSE $key" >>"$STUB_LOG"
                    cat "$WORK/parks/park-$key.json"
                    jq -e '.records | length > 0' "$WORK/parks/park-$key.json" >/dev/null ;;
            esac ;;
        *) echo "UNEXPECTED loom-daemon: $*" >>"$STUB_LOG"; echo "unexpected loom-daemon: $*" >&2; return 99 ;;
    esac
}
export -f gh loom-daemon

# Run both extracted functions + the branch once for issue $1 with
# `split-state` answering rc $2 / stdout $3 and `park-record parse --json`
# answering the park fixture named by $4 (default `resolved`: the body's one
# `Blocked by` record, nothing newer). Prints the branch's own output and the
# stub log.
run_unblock() {
    (
        cd "$WORK" || exit 1
        export STUB_LOG="$WORK/log"; : >"$STUB_LOG"
        export POST_BODY="$WORK/last_post"; : >"$POST_BODY"
        SPLIT_RC="$2" SPLIT_OUT="$3"
        # BLOCKED_BODY is what Step 5's loop read before the branch; here it
        # only names the park fixture the stub answers.
        blocked="$1" PR_NUMBER=2000 CLOSED_ISSUE=1957 ALL_RESOLVED=true
        BLOCKED_BODY="<!-- park-fixture:${4:-resolved} -->"
        eval "$HSB_CHAMPION"
        eval "$WPA_CHAMPION"
        eval "$UNBLOCK_BRANCH"
        cat "$STUB_LOG"
    )
}
edits() { grep '^EDIT ' "$WORK/log" | sed 's/^EDIT //'; }
last_post() { cat "$WORK/last_post"; }
# Every forge-facing call in order, one per line, with the /events path
# folded to `API` - so a test can pin the whole sequence (which gates ran,
# in what order, and which never did).
calls() { sed -E 's#^API repos/\{owner\}/\{repo\}/issues/[0-9]+/events\?per_page=100$#API#' "$WORK/log"; }
precedes() { [[ "$(calls)" == *"$1"*"$2"* ]]; }

echo "=== test-champion-pr-merge-unblock-gates.sh ==="
echo

echo "Test 0: the shipped branch and functions are extractable (this suite RUNS them, it does not mirror them)"
assert_contains "$STEP5" 'Checking for issues blocked by' "Step 5 block extracted"
assert_contains "$UNBLOCK_BRANCH" 'All dependencies resolved - unblocking' "ALL_RESOLVED=true branch extracted"
if [[ -n "$WPA_CHAMPION" ]]; then
    pass "was_previously_approved() is defined in champion-pr-merge.md"
else
    fail "was_previously_approved() is not defined in champion-pr-merge.md"
fi
if [[ -n "$HSB_CHAMPION" ]]; then
    pass "has_superseding_block() is defined in champion-pr-merge.md"
else
    fail "has_superseding_block() is not defined in champion-pr-merge.md"
fi
if [[ "$RP_CHAMPION" == *'def ts:'* && "$RP_CHAMPION" == *'then "hold" else "clear" end'* ]]; then
    pass "the reason-only park jq verdict is inlined in champion-pr-merge.md"
else
    fail "the reason-only park jq verdict is not extractable from champion-pr-merge.md"
fi
echo

echo "Test 1: both functions and the reason-only park verdict are guide.md's, not divergent variants"
assert_eq "$WPA_GUIDE" "$WPA_CHAMPION" "champion-pr-merge.md's was_previously_approved() is byte-identical to guide.md's"
if [[ -n "$HSB_GUIDE" ]]; then
    pass "has_superseding_block() is extractable from guide.md"
else
    fail "has_superseding_block() is not extractable from guide.md"
fi
assert_eq "$HSB_GUIDE" "$HSB_CHAMPION" "champion-pr-merge.md's has_superseding_block() is byte-identical to guide.md's"
if [[ "$RP_GUIDE" == *'def ts:'* && "$RP_GUIDE" == *'then "hold" else "clear" end'* ]]; then
    pass "the reason-only park jq verdict is extractable from guide.md"
else
    fail "the reason-only park jq verdict is not extractable from guide.md"
fi
assert_eq "$RP_GUIDE" "$RP_CHAMPION" "champion-pr-merge.md's reason-only park jq verdict is byte-identical to guide.md's"
echo

echo "Test 2: the branch runs all four gates in guide.md's order - reason-only park, superseding block, split-state, then approval"
assert_contains "$UNBLOCK_BRANCH" 'loom-daemon park-record parse --json <<<"$BLOCKED_BODY"' "branch reads the park records through park-record parse --json"
assert_contains "$UNBLOCK_BRANCH" 'has_superseding_block "$blocked"' "branch consults has_superseding_block"
assert_contains "$UNBLOCK_BRANCH" 'loom-daemon forge parent split-state --parent "$blocked"' "branch consults forge parent split-state"
assert_contains "$UNBLOCK_BRANCH" 'was_previously_approved "$blocked"' "branch consults was_previously_approved"
PRE_HSB="${UNBLOCK_BRANCH%%has_superseding_block \"\$blocked\"*}"
if [[ "$PRE_HSB" == *'loom-daemon park-record parse --json'* && "$PRE_HSB" != *split-state* ]]; then
    pass "the park read is the first gate in the branch: it precedes has_superseding_block"
else
    fail "gate order is not park-record parse -> has_superseding_block (split-state ran first, or the park read is missing or late)"
fi
PRE_SPLIT="${UNBLOCK_BRANCH%%loom-daemon forge parent split-state*}"
if [[ "$PRE_SPLIT" == *'has_superseding_block "$blocked"'* && "$PRE_SPLIT" != *was_previously_approved* ]]; then
    pass "has_superseding_block precedes split-state, which precedes the approval read"
else
    fail "gate order is not has_superseding_block -> split-state -> was_previously_approved"
fi
echo

echo "Test 3: no newer park + no linked PR + previously approved + not split -> gates 1-2 pass, loom:issue restored"
OUT=$(run_unblock 42 1 "NOT_SPLIT")
assert_eq "issue edit 42 --remove-label loom:blocked --add-label loom:issue" "$(edits)" "loom:blocked removed and loom:issue restored"
assert_contains "$OUT" "POST issue=42" "unblock comment posted"
assert_contains "$(last_post)" 'Restored `loom:issue`' "comment says loom:issue was restored"
if precedes "CLOSERS 42" "SPLIT 42"; then
    pass "the superseding read ran before split-state"
else
    fail "split-state ran without the superseding read first"
fi
assert_not_contains "$OUT" "UNEXPECTED" "no gh call reached a stub unhandled"
echo

echo "Test 4: THE #15942 REGRESSION - parked by the Curator before approval, not split -> NO loom:issue"
OUT=$(run_unblock 1998 1 "NOT_SPLIT")
assert_eq "issue edit 1998 --remove-label loom:blocked" "$(edits)" "only loom:blocked is removed; the issue is not promoted"
assert_contains "$OUT" "POST issue=1998" "unblock comment posted"
assert_contains "$(last_post)" "re-enters curation/approval" "comment says it re-enters curation/approval"
assert_not_contains "$(last_post)" "Restored \`loom:issue\`" "comment does not claim a restore"
if precedes "CLOSERS 1998" "SPLIT 1998"; then
    pass "the superseding read ran before split-state"
else
    fail "split-state ran without the superseding read first"
fi
echo

echo "Test 5: THE #13635 REGRESSION - split tracker, children all closed, previously approved -> NO loom:issue"
OUT=$(run_unblock 7 0 "SPLIT_ALL_CLOSED #11 #12")
assert_eq "issue edit 7 --remove-label loom:blocked" "$(edits)" "only loom:blocked is removed; the tracker is not promoted"
assert_contains "$OUT" "POST issue=7" "unblock comment posted"
assert_contains "$(last_post)" "Not restoring \`loom:issue\`" "comment says loom:issue is not restored"
assert_contains "$(last_post)" "#11 #12" "comment names the closed children"
assert_not_contains "$OUT" "API " "the split gate decides first; the approval history is never read"
if precedes "CLOSERS 7" "SPLIT 7"; then
    pass "the superseding read ran before split-state"
else
    fail "split-state ran without the superseding read first"
fi
echo

echo "Test 6: split-state unreadable (any exit but 0/1) + previously approved -> fail closed, NO loom:issue"
OUT=$(run_unblock 42 2 "")
assert_eq "issue edit 42 --remove-label loom:blocked" "$(edits)" "loom:blocked still cleared, loom:issue not granted on an unreadable answer"
assert_contains "$OUT" "POST issue=42" "unblock comment posted"
assert_contains "$(last_post)" "not restored" "comment says loom:issue was not restored"
assert_not_contains "$OUT" "API " "an unreadable split answer never reaches the approval read"
echo

echo "Test 7: THE #15950 REGRESSION - previously approved + not split, but the linked PR is still open and blocked -> loom:blocked KEPT, nothing else touched"
# Each shape has_superseding_block treats as a superseding block. Step 5 must
# stop at gate 2 even though gates 1, 3 and 4 would all pass (the park fixture
# is `resolved`, split-state is NOT_SPLIT, and `loom:issue` is in /events): no
# label edit, no comment, no split-state call, no /events read.
for case in \
    "5001 5101 linked PR OPEN + loom:changes-requested" \
    "5002 5102 linked PR OPEN + loom:blocked" \
    "5003 5103 linked PR OPEN + loom:operator only, clean merge state" \
    "5004 5104 linked PR OPEN, clean labels, mergeable=CONFLICTING" \
    "5005 5105 linked PR OPEN, clean labels, mergeStateStatus=DIRTY" \
    "5006 5106 linked PR OPEN, clean labels, mergeStateStatus=CONFLICTING"; do
    read -r n pr desc <<<"$case"
    echo "  -> #$n: $desc"
    OUT=$(run_unblock "$n" 1 "NOT_SPLIT")
    assert_eq "PARKPARSE resolved
CLOSERS $n
PRVIEW $pr" "$(calls)" "park read, then the superseding read only: no split-state, no /events, no label edit, no comment"
    assert_contains "$OUT" "Skipped #$n (body dependency resolved, but a linked PR is still open and blocked" "a skip is logged"
    assert_not_contains "$OUT" "POST " "no Unblocked comment"
    assert_not_contains "$OUT" "UNEXPECTED" "no gh call reached a stub unhandled"
done
echo

echo "Test 8: linked PR that is merged, closed, or open and clean -> NOT superseding; gates 3-4 run exactly as before"
# The conservative complement of Test 7: a merged/closed closing PR, or an
# open one with no blocking label and a clean merge state, does not hold the
# issue - the previously-approved issue is promoted through the full chain.
for case in \
    "5007 5107 MERGED" \
    "5008 5108 CLOSED" \
    "5009 5109 OPEN + loom:review-requested, MERGEABLE/CLEAN"; do
    read -r n pr desc <<<"$case"
    echo "  -> #$n: linked PR $desc"
    OUT=$(run_unblock "$n" 1 "NOT_SPLIT")
    assert_eq "PARKPARSE resolved
CLOSERS $n
PRVIEW $pr
SPLIT $n
API
EDIT issue edit $n --remove-label loom:blocked --add-label loom:issue
POST issue=$n" "$(calls)" "$desc: park read, superseding read, then split-state, approval read, restore, comment - in order"
    assert_contains "$(last_post)" 'Restored `loom:issue`' "comment says loom:issue was restored"
    assert_not_contains "$OUT" "UNEXPECTED" "no gh call reached a stub unhandled"
done
echo

echo "Test 9: THE #16115 REGRESSION - a newer reason-only park record over resolved blockers -> loom:blocked KEPT, nothing else touched"
# 2am#8896 through the merge-triggered path: the blockers were parked at 10:09
# and have closed, then a role parked the issue again at 14:08 naming no
# blocker. Gates 2-4 would all pass (no linked PR, NOT_SPLIT, `loom:issue` in
# /events), so without gate 1 Step 5 lifted the hold AND restored `loom:issue`.
for case in \
    "newer-reason two resolved blockers (10:09) under a reason-only park written later (14:08)" \
    "reason-only no blocker record at all: a reason-only park over prose Depends on #1957"; do
    read -r key desc <<<"$case"
    echo "  -> $key: $desc"
    OUT=$(run_unblock 42 1 "NOT_SPLIT" "$key")
    assert_eq "PARKPARSE $key" "$(calls)" "park read only: no superseding read, no split-state, no /events, no label edit, no comment"
    assert_contains "$OUT" "Skipped #42 (body dependency resolved, but a newer reason-only park record remains — leaving loom:blocked)" "a skip is logged"
    assert_not_contains "$OUT" "POST " "no Unblocked comment"
    assert_not_contains "$OUT" "UNEXPECTED" "no stub reached unhandled"
done
echo

echo "Test 10: gate order - an issue with a blocked linked PR AND a newer reason-only park stops at gate 1, the park read"
OUT=$(run_unblock 5001 1 "NOT_SPLIT" newer-reason)
assert_eq "PARKPARSE newer-reason" "$(calls)" "the reason-only gate holds first; the superseding read never runs"
assert_contains "$OUT" "newer reason-only park record remains" "the skip names the reason-only park, not the linked PR"
assert_not_contains "$OUT" "POST " "no Unblocked comment"
echo

echo "Test 11: older, undated, unparseable or transient reason-only record, and an unreadable --json answer -> no hold; gates 2-4 run exactly as before"
# The controls: only a NEWER dated non-transient reason-only record holds.
# Everything else is no hold signal, and the previously-approved issue is
# promoted through the full chain.
for case in \
    "older-reason reason-only record written BEFORE the blockers: the newer Blocked by record wins" \
    "undated-reason reason-only record with at=null" \
    "unparseable-reason reason-only record whose at= is not a timestamp" \
    "transient --transient reason-only record newer than the blockers (its own release path)" \
    "no-records no park record at all (the daemon's exit-1 envelope)" \
    "non-json --json answered with a non-JSON line" \
    "daemon-failure --json unreadable: the daemon fails and prints nothing"; do
    read -r key desc <<<"$case"
    echo "  -> $key: $desc"
    # stderr dropped on purpose: the non-JSON answer makes the branch's own jq
    # complain there - the expected shape of that case, not a test defect.
    OUT=$(run_unblock 42 1 "NOT_SPLIT" "$key" 2>/dev/null)
    assert_eq "PARKPARSE $key
CLOSERS 42
SPLIT 42
API
EDIT issue edit 42 --remove-label loom:blocked --add-label loom:issue
POST issue=42" "$(calls)" "$key: park read, superseding read, split-state, approval read, restore, comment - in order"
    assert_not_contains "$OUT" "reason-only park record remains" "$key: no skip line"
    assert_contains "$(last_post)" 'Restored `loom:issue`' "$key: comment says loom:issue was restored"
    assert_not_contains "$OUT" "UNEXPECTED" "$key: no stub reached unhandled"
done
echo

echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]]
