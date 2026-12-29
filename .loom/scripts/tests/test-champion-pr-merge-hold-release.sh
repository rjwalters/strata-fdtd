#!/usr/bin/env bash
# test-champion-pr-merge-hold-release.sh - #11416: a human removing
# `loom:blocked` releases a Champion merge-risk hold, and a hold is never left
# as plain `loom:pr`, unmerged and invisible.
#
# Extract-and-execute (#7979), not a mirror: the SHIPPED bash blocks are lifted
# out of champion-pr-merge.md and run against canned forge JSON with `gh`,
# `loom-daemon`, `$GH_READ` and `post-comment.sh` stubbed. Blocks run:
#   1. the merge-risk criterion's sticky-hold precheck ("Run this precheck before judging
#      the axes") -> MERGE_BLOCKED_BY_HOLD / RELEASE_REASON /
#      MANUAL_RELEASE_SINCE_HOLD / label repair;
#   2. "Hold behavior" -> same-concern PASS vs. fresh hold notice + label;
#   3. the Held-PR Census `RELEASED` line.
# The four risk axes are an LLM judgment with no executable form, so the
# narrowed merge-risk rule and its kept set are pinned as doc literals
# (Test 1); the precheck itself is shown never to hold an unheld PR.
# #14833: the hold-notice idempotency guard is HEAD-SCOPED — a re-hold at a
# moved head posts its notice for that head (Tests 11/11c), a same-head repeat
# stays quiet with its digest refresh (Test 11b), and the EMITTED notice, fed
# to the real `merge-pr release-hold` decision, authorizes the audited release
# at the new head (Test 11d; daemon-gated, skipped without a build).
#
# Hermetic: no network, no forge, no tokens.
#
# Usage:
#   ./.loom/scripts/tests/test-champion-pr-merge-hold-release.sh

# SC2034: PR_NUMBER / GH_READ / CONCERN_BULLET are read by the eval'd shipped
# blocks. SC2043: the one-pass loop gives the precheck's `continue` a loop.
# shellcheck disable=SC2034,SC2043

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

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# Local assert_contains kept: uses grep -qF matching; shared helper uses a bash substring match.
assert_contains() {
    if grep -qF -- "$2" <<<"$1"; then pass "$3"; else fail "$3 (missing '$2' in: $1)"; fi
}
assert_lacks() {
    if grep -qF -- "$2" <<<"$1"; then fail "$3 (unexpected '$2' in: $1)"; else pass "$3"; fi
}
# Local assert_doc_contains kept: fixed $DOC/$CHAMPION_MD target, so (needle, msg) not (file, needle, msg).
assert_doc_contains() {
    if grep -qF -- "$1" "$CHAMPION_MD"; then pass "$2"; else fail "$2 (missing literal: $1)"; fi
}

# Print the first ```bash block that follows the first line containing $1.
extract_block() {
    awk -v m="$1" '
        f == 0 && index($0, m) { f = 1; next }
        f == 1 && /^```bash$/  { f = 2; next }
        f == 2 && /^```$/      { exit }
        f == 2                 { print }
    ' "$CHAMPION_MD" | grep -v '^PR_NUMBER=<number>$'
}

PRECHECK="$(extract_block '**Run this precheck before judging the axes**')"
HOLD_BEHAVIOR="$(extract_block '**Hold behavior** — name the')"
# End-marker range, not a fixed -A<N> window (#14078, #16698): starts at the
# top-level RELEASED="" init and stops at the echoed summary line.
CENSUS_RELEASED="$(awk -v m='RELEASED=""' -v e='echo "Released holds, not yet merged:' '
    f == 0 && $0 == m      { f = 1 }
    f == 1                 { print }
    f == 1 && index($0, e) { exit }
' "$CHAMPION_MD")"

WORK="$(mktemp -d)" && trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/.loom/scripts"
cat >"$WORK/.loom/scripts/post-comment.sh" <<'EOF'
#!/usr/bin/env bash
echo "POST $*" >>"$STUB_LOG"
# #14833: the notice body, for the head-recording and release-decision legs.
printf '%s' "$4" >"${POST_BODY:-/dev/null}"
EOF
chmod +x "$WORK/.loom/scripts/post-comment.sh"

# ---- forge stubs ------------------------------------------------------------
# FIX_PR       the "0. PR facts" payload (commits, labels, headRefOid; #12242)
# FIX_COMMENTS its trusted comments (loom-daemon forge trusted-comments --gh-shape)
# FIX_EVENTS   issues/N/events payload; FIX_EVENTS_FAIL=1 makes the read fail
# FIX_CENSUS_ISSUES / FIX_CENSUS_COMMENTS_DIR  REST candidate pages + per-PR comment pages for the census (#16698)
# #13200: the facts file lives under /tmp/loom-champion/<sha256 of the git common dir, first 12 hex>, not in .git.
FACTS_KEY="$(printf '%s\n' "$WORK" | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-12)"
[[ "$FACTS_KEY" =~ ^[0-9a-f]{12}$ ]] || { echo "FAIL: could not derive the facts key"; exit 1; }
FACTS_DIR="/tmp/loom-champion/$FACTS_KEY"
mkdir -p "$FACTS_DIR"; trap 'rm -rf "$WORK" "$FACTS_DIR"' EXIT
git() { [[ "$*" == "rev-parse --path-format=absolute --git-common-dir" ]] && echo "$WORK"; }
# Write the "0. PR facts" file the precheck reads, from FIX_PR + FIX_COMMENTS.
write_facts() { jq --argjson c "$FIX_COMMENTS" '.comments = $c' <<<"$FIX_PR" >"$FACTS_DIR/facts-pr-$1.json"; }
gh() {
    case "$1 $2" in
        "pr view") printf '%s\n' "$FIX_PR" ;;
        "pr edit") echo "EDIT $*" >>"$STUB_LOG" ;;
        "api repos/{owner}/{repo}/pulls/"*) echo "false false" ;;   # #13534: live state re-read: open
        "api repos/{owner}/{repo}/issues/"*)
            [[ "${FIX_EVENTS_FAIL:-0}" == 1 ]] && return 1
            local filter="" a
            local -a args=("$@")
            for ((a = 0; a < ${#args[@]}; a++)); do
                [[ "${args[a]}" == "--jq" ]] && filter="${args[a + 1]}"
            done
            jq -r "$filter" <<<"$FIX_EVENTS"
            ;;
        *) echo "unexpected gh call: $*" >&2; return 99 ;;
    esac
}
loom-daemon() {
    # #11861: the hold label is loom:blocked, applied with its park record.
    [[ "$1 $2" == "park-record apply" ]] && { echo "PARK $*" >>"$STUB_LOG"; return 0; }
    # #12933/#14833: the standing-authorization digest read; DIGEST_STUB
    # simulates the configured digest (empty = none configured). TIER_STUB is the
    # tier the --json form reports (#17695).
    [[ "$1 $2 $3 ${4:-}" == "config get champion.standingAuthorizations --json" ]] && { printf '{"found":true,"value":[],"tier":"%s"}\n' "${TIER_STUB:-fleet-repo}"; return 0; }
    [[ "$1 $2 $3" == "config get champion.standingAuthorizations" ]] && { printf '%s\n' "${DIGEST_STUB:-}"; return 0; }
    [[ "$1 $2 $3" == "forge trusted-comments --fetch" ]] || { echo "unexpected loom-daemon: $*" >&2; return 99; }
    if [[ -n "${FIX_CENSUS_COMMENTS_DIR:-}" ]]; then
        local pr="$4"
        [[ -n "${CENSUS_LOG:-}" ]] && echo "COMMENTS pr=$pr" >>"$CENSUS_LOG"
        if [[ -f "$FIX_CENSUS_COMMENTS_DIR/pr-$pr.fail" ]]; then
            # Simulates a later comment page failing after an earlier page
            # succeeded: real `forge trusted-comments --fetch` exits 1 with
            # empty stdout.
            return 1
        fi
        local raw="[]"
        [[ -f "$FIX_CENSUS_COMMENTS_DIR/pr-$pr.json" ]] && raw=$(cat "$FIX_CENSUS_COMMENTS_DIR/pr-$pr.json")
        # Flatten multi-page REST comment arrays in chronological order and
        # apply the workspace trust policy (mirroring comment_trust.rs).
        jq -c -s '[.[] | if type == "array" then .[] else . end
          | if type == "array" then .[] else . end
          | select(((.author_association // "") | ascii_upcase | IN("OWNER", "MEMBER", "COLLABORATOR"))
              or ((.user.login // "") | test("^loom-fleet-dispatch(-[0-9]+)?\\[bot\\]$")))]' <<<"$raw"
        return 0
    fi
    printf '%s\n' "$FIX_COMMENTS"
}
gh_read() {
    local filter="" a
    local -a args=("$@")
    for ((a = 0; a < ${#args[@]}; a++)); do
        [[ "${args[a]}" == "--jq" ]] && filter="${args[a + 1]}"
    done
    case "$1 $2" in
        "pr view") jq -r "$filter" <<<"{\"comments\": $FIX_COMMENTS}" ;;
        "pr list")
            [[ -n "${CENSUS_LOG:-}" ]] && echo "PR_LIST $*" >>"$CENSUS_LOG"
            jq -r "$filter" <<<"$FIX_LIST"
            ;;
        "api repos/{owner}/{repo}/issues?state=open&labels=loom:pr&per_page=100&page="*)
            local page="${2##*page=}"
            [[ -n "${CENSUS_LOG:-}" ]] && echo "API_ISSUES page=$page" >>"$CENSUS_LOG"
            [[ "${FIX_CENSUS_FAIL_PAGE:-}" == "$page" ]] && return 1
            local s=$(( (page - 1) * 100 )) e=$(( page * 100 ))
            jq -c --argjson s "$s" --argjson e "$e" '.[$s:$e]' <<<"${FIX_CENSUS_ISSUES:-[]}"
            ;;
        *) echo "unexpected GH_READ call: $*" >&2; return 99 ;;
    esac
}
export -f git gh loom-daemon gh_read
unset LOOM_PRIVATE_WORKSPACE   # this test can itself run in a Codex seat (#17695)

HOLD_AT="2026-10-09T08:53:41Z"
HOLD_HEAD="d4ea576427e62a710459ab601250e462993c19b7"
BULLET='- **Blast radius / reversibility**: rewrites claim-liveness in `review_claim.rs`.'
HOLD_COMMENT=$(jq -n --arg b "<!-- champion:merge-risk-hold -->
<!-- champion:hold-state head=$HOLD_HEAD -->
**Champion: Holding for Human Merge**

$BULLET" --arg at "$HOLD_AT" '{author: {login: "loom-fleet-dispatch"}, body: $b, createdAt: $at}')

pr_json() { # <head> <labels...>
    local head="$1"; shift
    jq -n --arg h "$head" --args '{headRefOid: $h, commits: [{committedDate: "2026-10-08T00:00:00Z"}], labels: [$ARGS.positional[] | {name: .}]}' "$@"
}
unlabeled_event() { # <created_at> [actor-login] [actor-type]
    jq -n --arg at "$1" --arg who "${2:-rjwalters}" --arg type "${3:-User}" '[{event: "labeled", label: {name: "loom:pr"}, actor: {login: "judge"}, created_at: "2026-10-08T00:00:00Z"},
                          {event: "unlabeled", label: {name: ($ENV.UNLABELED // "loom:blocked")}, actor: {login: $who, type: $type}, created_at: $at}]'
}

# Run the extracted precheck once; print the decision variables and the stub log.
run_precheck() {
    (
        cd "$WORK" || exit 1
        export STUB_LOG="$WORK/log"; : >"$STUB_LOG"
        PR_NUMBER=10280
        write_facts "$PR_NUMBER"
        for _once in 1; do eval "$PRECHECK" >/dev/null 2>&1; done
        echo "BLOCKED=$MERGE_BLOCKED_BY_HOLD PRIOR=$PRIOR_HOLD MANUAL=${MANUAL_RELEASE_SINCE_HOLD:-} REASON=${RELEASE_REASON:-}"
        cat "$STUB_LOG"
    )
}

# Run the precheck, then "Hold behavior" with $1 as this tick's concern bullet.
# The posted notice body (if any) is left in "$WORK/last_post" for inspection.
run_hold_behavior() {
    local concern="$1"
    (
        cd "$WORK" || exit 1
        export STUB_LOG="$WORK/log"; : >"$STUB_LOG"
        export POST_BODY="$WORK/last_post"; : >"$POST_BODY"
        PR_NUMBER=10280
        GH_READ=gh_read
        write_facts "$PR_NUMBER"
        for _once in 1; do eval "$PRECHECK" >/dev/null 2>&1; done
        MERGE_BLOCKED_BY_HOLD=false   # axes judged red this tick -> Hold behavior runs
        local block
        block=$(grep -v '^CONCERN_BULLET=' <<<"$HOLD_BEHAVIOR")
        CONCERN_BULLET="$concern"
        eval "$block" >/dev/null 2>&1
        echo "BLOCKED=$MERGE_BLOCKED_BY_HOLD"
        cat "$STUB_LOG"
    )
}

echo "=== test-champion-pr-merge-hold-release.sh ==="
echo

echo "Test 0: the shipped blocks are extractable (this suite RUNS them, it does not mirror them)"
assert_contains "$PRECHECK" 'MERGE_BLOCKED_BY_HOLD=false' "precheck block extracted"
assert_contains "$HOLD_BEHAVIOR" 'CONCERN_BULLET=' "Hold behavior block extracted"
assert_contains "$CENSUS_RELEASED" 'Released holds, not yet merged' "census RELEASED line extracted"
echo

echo "Test 1: the merge-risk criterion narrowed — claim/label machinery is not red by itself; the kept set is listed (#11416)"
assert_doc_contains '**Claim/label machinery is not red by itself (#11416).**' "the narrowed rule is stated"
assert_doc_contains '"Reverting cannot undo forge labels already changed" or "a defect could strand work fleet-wide" is **not** a red reason.' \
    "the reasoning behind the #10280/#11321 holds is named and rejected"
assert_doc_contains '- **Irreversible migration, no rollback step**' "kept set: irreversible migrations"
assert_doc_contains '- **The merge gate itself**' "kept set: the merge gate"
assert_doc_contains 'Writing a verdict label (the Judge'"'"'s `loom:pr` approval) is part of the gate, not a role hand-back' \
    "kept set: the merge gate: verdict-label writes are the gate, not a hand-back"
for producer in post-verdict.sh verdict-staleness-guard.sh reconcile_pr_verdicts comment_trust.rs 'forge trusted-comments' check-review-feedback.sh; do
    assert_doc_contains "\`$producer\`" "kept set: the merge gate names gate-input producer $producer"
done
assert_doc_contains '- **The other red entries in the table above**, unchanged.' "kept set: existing red entries"
echo

echo "Test 2: never held -> the precheck does not block (a claim-machinery PR is judged on the axes alone)"
export FIX_PR FIX_COMMENTS FIX_EVENTS FIX_EVENTS_FAIL
FIX_PR=$(pr_json "$HOLD_HEAD" loom:pr); FIX_COMMENTS='[]'; FIX_EVENTS='[]'; FIX_EVENTS_FAIL=0
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=false PRIOR=false" "no prior hold, nothing blocks"
echo

echo "Test 3: REGRESSION — hold + loom:blocked present + head unchanged -> still blocked"
FIX_PR=$(pr_json "$HOLD_HEAD" loom:pr loom:blocked); FIX_COMMENTS="[$HOLD_COMMENT]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true MANUAL=false REASON=" "sticky hold binds"
assert_lacks "$OUT" "EDIT" "no label write on a correctly-labelled sticky hold"
echo

echo "Test 4: THE #10280 SHAPE — hold + loom:blocked removed by a human + head unchanged -> released (e)"
FIX_PR=$(pr_json "$HOLD_HEAD" loom:pr); FIX_EVENTS=$(unlabeled_event "2026-10-10T12:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=false" "the hold no longer blocks the merge"
assert_contains "$OUT" "MANUAL=true" "MANUAL_RELEASE_SINCE_HOLD is set"
assert_contains "$OUT" 'REASON=the hold label removed by rjwalters at 2026-10-10T12:00:00Z' "RELEASE_REASON names who removed it and when"
assert_lacks "$OUT" "EDIT" "loom:blocked is not put back"
echo

echo "Test 5: label absent but the only removal PREDATES the hold -> not a release; label repaired"
FIX_EVENTS=$(unlabeled_event "2026-10-01T00:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true" "still held"
assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "loom:blocked restored, so the census counts it"
echo

echo "Test 6: label absent, no unlabeled event at all (failed --add-label on the hold tick) -> repaired, not released"
FIX_EVENTS='[]'
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true" "a missing label alone is never a release"
assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "label repaired"
echo

echo "Test 7: label absent, events read FAILS -> held this pass, and no label write over a possible human removal"
FIX_EVENTS_FAIL=1
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true" "unread -> conservative hold"
assert_lacks "$OUT" "EDIT" "no repair on an unread event list"
FIX_EVENTS_FAIL=0
echo

echo "Test 7b: label removed after the hold by a BOT (Champion's own Step 2 / Hold Cleared write) -> not a release; repaired"
for bot in 'loom-fleet-dispatch[bot] Bot' 'loom-fleet-dispatch[bot] User' 'loom-app Bot'; do
    read -r login type <<<"$bot"
    FIX_EVENTS=$(unlabeled_event "2026-10-10T12:00:00Z" "$login" "$type")
    OUT=$(run_precheck)
    assert_contains "$OUT" "BLOCKED=true PRIOR=true MANUAL=false" "removal by $login ($type) does not release the hold"
    assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "label repaired after $login ($type) removal"
done
echo

echo "Test 7c: removal with unidentified actor (null actor, missing/empty login or type) -> not a release; repaired"
for actor in 'null' '{"type":"User"}' '{"login":"","type":"User"}' '{"login":"rjwalters"}'; do
    FIX_EVENTS=$(jq -n --argjson a "$actor" '[{event: "labeled", label: {name: "loom:pr"}, actor: {login: "judge"}, created_at: "2026-10-08T00:00:00Z"},
                          {event: "unlabeled", label: {name: ($ENV.UNLABELED // "loom:blocked")}, actor: $a, created_at: "2026-10-10T12:00:00Z"}]')
    OUT=$(run_precheck)
    assert_contains "$OUT" "BLOCKED=true PRIOR=true MANUAL=false" "unidentified actor $actor does not release the hold"
    assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "label repaired for actor $actor"
done
echo

echo "Test 7b: a human removal of the pre-#11861 loom:operator still releases (#11861)"
FIX_PR=$(pr_json "$HOLD_HEAD" loom:pr); FIX_COMMENTS="[$HOLD_COMMENT]"
FIX_EVENTS=$(UNLABELED=loom:operator unlabeled_event "2026-10-10T12:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "MANUAL=true" "a legacy loom:operator removal is release (e)"
echo

echo "Test 7c: a loom:operator removal AFTER the capped-hold recommendation clears the inbox, not the hold (#11905)"
REC_COMMENT=$(jq -n '{author: {login: "loom-fleet-dispatch"}, body: "<!-- champion:capped-hold-recommendation -->\nreview it", createdAt: "2026-10-10T06:00:00Z"}')
FIX_COMMENTS="[$HOLD_COMMENT, $REC_COMMENT]"
FIX_EVENTS=$(UNLABELED=loom:operator unlabeled_event "2026-10-10T12:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true MANUAL=false" "the inbox clearing is not release (e)"
assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "the missing loom:blocked is repaired instead"
FIX_EVENTS=$(unlabeled_event "2026-10-10T12:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "MANUAL=true" "a human loom:blocked removal still releases after the recommendation"
FIX_EVENTS=$(UNLABELED=loom:operator unlabeled_event "2026-10-10T03:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "MANUAL=true" "a loom:operator removal before the recommendation still releases"
# #17616: a PR capped again carries a second recommendation. The inbox
# clearing between the two is still not a release.
REC2_COMMENT=$(jq -n '{author: {login: "loom-fleet-dispatch"}, body: "<!-- champion:capped-hold-recommendation -->\ncapped again", createdAt: "2026-10-10T18:00:00Z"}')
FIX_COMMENTS="[$HOLD_COMMENT, $REC_COMMENT, $REC2_COMMENT]"
FIX_EVENTS=$(UNLABELED=loom:operator unlabeled_event "2026-10-10T12:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true MANUAL=false" "an inbox clearing between two recommendations is not release (e)"
FIX_EVENTS=$(UNLABELED=loom:operator unlabeled_event "2026-10-10T03:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "MANUAL=true" "a loom:operator removal before the first recommendation still releases"
FIX_COMMENTS="[$HOLD_COMMENT]"
echo

echo "Test 8: head moved AND label removed -> (c) is the reason, MANUAL still set for the outcome rule"
FIX_PR=$(pr_json "abcdef1234567890" loom:pr); FIX_EVENTS=$(unlabeled_event "2026-10-10T12:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "MANUAL=true REASON=new head commit abcdef1" "the earlier signal keeps precedence for RELEASE_REASON"
echo

echo "Test 9: Hold behavior — human release + SAME concern -> PASS, no notice, no label"
FIX_PR=$(pr_json "$HOLD_HEAD" loom:pr)
OUT=$(run_hold_behavior "$BULLET")
assert_contains "$OUT" "BLOCKED=false" "not blocked: merges via Step 2 with the reversal block"
assert_lacks "$OUT" "POST" "no hold notice"
assert_lacks "$OUT" "EDIT" "loom:blocked not reasserted"
echo

echo "Test 10: Hold behavior — human release + NEW concern -> fresh notice despite the existing marker, label back"
OUT=$(run_hold_behavior '- **Kept set (merge gate)**: edits `merge-pr.sh` verdict guard.')
assert_contains "$OUT" "BLOCKED=true" "held"
assert_contains "$OUT" "POST 10280 --pr --body" "a fresh hold notice is posted, so the next removal releases THIS concern"
assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "loom:blocked reapplied"
echo

echo "Test 11: REGRESSION #14833 — hold at A, head at B, no release, axes red -> a FRESH notice for B"
# The consumer-repo sequence: Champion held at A, Doctor pushed B, Judge
# re-approved, Champion re-held — the old guard ("any notice exists") kept it
# silent, so the newest hold-state record stayed at A and --release-hold
# refused the release at B.
B=fedcba0987654321fedcba0987654321fedcba09
FIX_PR=$(pr_json "$B" loom:pr loom:blocked)
OUT=$(run_hold_behavior "$BULLET")
assert_contains "$OUT" "BLOCKED=true" "held"
assert_contains "$OUT" "POST 10280 --pr --body" "a fresh hold notice is posted for the new head"
NOTICE_B=$(cat "$WORK/last_post")
assert_contains "$NOTICE_B" "<!-- champion:hold-state head=$B" "the fresh notice records head B for --release-hold"
assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "label reasserted"
# The next tick at B (the fresh notice now the hold on record): quiet — exactly
# one notice for B. A Judge re-review releases the precheck so the axes are
# re-judged red and "Hold behavior" runs again.
B_NOTICE=$(jq -n --arg b "$NOTICE_B" '{author: {login: "loom-fleet-dispatch"}, body: $b, createdAt: "2026-10-12T00:00:00Z"}')
JUDGE_AT_B=$(jq -n '{author: {login: "judge"}, body: "**Approved** with comments", createdAt: "2026-10-12T01:00:00Z"}')
FIX_COMMENTS="[$HOLD_COMMENT, $B_NOTICE, $JUDGE_AT_B]"
OUT=$(run_hold_behavior "$BULLET")
assert_contains "$OUT" "BLOCKED=true" "held"
assert_lacks "$OUT" "POST" "repeat tick at B posts no second notice for B"
assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "label reasserted on the repeat tick"
FIX_COMMENTS="[$HOLD_COMMENT]"
echo

echo "Test 11b: same-head repeat (a new Judge review released the precheck, axes still red) -> quiet, digest refresh preserved"
JUDGE_REVIEW=$(jq -n '{author: {login: "judge"}, body: "**Approved** with comments", createdAt: "2026-10-11T00:00:00Z"}')
FIX_PR=$(pr_json "$HOLD_HEAD" loom:pr loom:blocked)
FIX_COMMENTS="[$HOLD_COMMENT, $JUDGE_REVIEW]"
OUT=$(run_hold_behavior "$BULLET")
assert_contains "$OUT" "BLOCKED=true" "held"
assert_lacks "$OUT" "POST" "idempotency guard suppresses the repeat notice at the same head"
assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "label reasserted"
DIGEST_STUB=1c4b2a6d
OUT=$(run_hold_behavior "$BULLET")
assert_contains "$OUT" "POST 10280 --pr --body" "a changed standing-authorization digest still records once at the same head (#12933)"
assert_contains "$(cat "$WORK/last_post")" "<!-- champion:hold-state head=$HOLD_HEAD auth=1c4b2a6d -->" "the re-read records the current digest at this head"
assert_lacks "$(cat "$WORK/last_post")" "<!-- champion:merge-risk-hold -->" "the digest re-read is not a hold notice"

echo
echo "Test 11c: a private-clone seat records only its dispatching host's digest (#17695)"
export LOOM_PRIVATE_WORKSPACE=1
UNRESOLVED='<!-- champion:standing-auth state=unresolved -->'
TIER_STUB=committed   # an older image or host: the digest on offer is the committed set's
OUT=$(run_hold_behavior "$BULLET")
assert_lacks "$OUT" "POST" "unresolved: a standing hold's recorded digest is left alone"
FIX_PR=$(pr_json "0123456789abcdef0123456789abcdef01234567" loom:pr loom:blocked)
for TIER_STUB in committed unresolved ""; do
    run_hold_behavior "$BULLET" >/dev/null
    NOTICE=$(cat "$WORK/last_post")
    assert_contains "$NOTICE" "<!-- champion:hold-state head=0123456789abcdef0123456789abcdef01234567 -->
$UNRESOLVED" "tier='$TIER_STUB': a new hold records its head and that the set is unresolved"
    assert_lacks "$NOTICE" "auth=" "tier='$TIER_STUB': no digest is recorded"
done
TIER_STUB=dispatcher
run_hold_behavior "$BULLET" >/dev/null
assert_contains "$(cat "$WORK/last_post")" "auth=1c4b2a6d -->" "dispatcher: a new hold records the digest"
assert_lacks "$(cat "$WORK/last_post")" "$UNRESOLVED" "dispatcher: and is not marked unresolved"
unset LOOM_PRIVATE_WORKSPACE TIER_STUB
DIGEST_STUB=""
FIX_COMMENTS="[$HOLD_COMMENT]"
echo

echo "Test 11c: a legacy notice (no recorded head) + commits after it -> fresh notice records the head"
LEGACY_HOLD=$(jq -n --arg b "<!-- champion:merge-risk-hold -->
**Champion: Holding for Human Merge**

$BULLET" --arg at "$HOLD_AT" '{author: {login: "loom-fleet-dispatch"}, body: $b, createdAt: $at}')
FIX_PR=$(jq -n --arg h "$B" '{headRefOid: $h, commits: [{committedDate: "2026-10-11T00:00:00Z"}], labels: [{name: "loom:pr"}, {name: "loom:blocked"}]}')
FIX_COMMENTS="[$LEGACY_HOLD]"
FIX_EVENTS='[]'
OUT=$(run_hold_behavior "$BULLET")
assert_contains "$OUT" "POST 10280 --pr --body" "a legacy hold with no recorded head posts a fresh notice"
assert_contains "$(cat "$WORK/last_post")" "<!-- champion:hold-state head=$B" "the fresh notice records the current head"
echo

echo "Test 11d: #14833 end-to-end — the EMITTED re-hold notice authorizes an audited release at B"
# The real release decision (`loom-daemon merge-pr release-hold`), resolved
# softly: this suite's own legs are hermetic and stay on the bash stubs, so the
# strict require-daemon-bin harness would fail the hermetic CI job. The
# CHECKOUT'S OWN BUILD wins over every env pin — a dispatched session exports
# LOOM_DAEMON_SELF_BIN/LOOM_DAEMON_BIN naming the host install (#10662's
# hazard), which is exactly the wrong binary to test a source change against.
# CI runs this suite a second time in the merge-pr daemon job, where the
# checkout's target/debug/loom-daemon exists (ci.yml, "merge-risk hold writer
# -> release decision"); anywhere else the leg is skipped, never silently.
RELEASE_DAEMON=""
REPO_ROOT="$(cd "$SCRIPTS_DIR/../.." && pwd)"
for _c in "$REPO_ROOT/target/debug/loom-daemon" "$REPO_ROOT/target/release/loom-daemon"; do
    [[ -x "$_c" ]] && RELEASE_DAEMON="$_c" && break
done
if [[ -z "$RELEASE_DAEMON" && -n "${LOOM_DAEMON_SELF_BIN:-}" && -x "${LOOM_DAEMON_SELF_BIN:-}" ]]; then
    RELEASE_DAEMON="$LOOM_DAEMON_SELF_BIN"   # an explicit pin, only when no build exists
fi
if [[ -z "$RELEASE_DAEMON" || ! -x "$RELEASE_DAEMON" ]]; then
    echo "  SKIP: no loom-daemon build for this checkout - the real release-decision leg does not run"
else
    VERDICT_B="<!-- loom:verdict-sha sha=$B verdict=approved -->"
    # #16144: the verb also runs the stale-check guard, whose rows arrive in
    # the --from-stdin document beside the comments. This suite is about the
    # markers, so the rows describe a fresh head.
    release_doc() { jq -cn --arg c "$1" '{comments: $c, required: ["ci"],
      check_runs: [{name: "ci", status: "completed", conclusion: "success", started_at: "2026-11-28T10:00:00Z", completed_at: "2026-11-28T10:00:00Z"}],
      statuses: null, base_tip: {sha: "0123456789abcdef0123456789abcdef01234567", committed_at: "2026-11-26T09:00:00Z"},
      merge_queue: false, base_ref: "main"}'; }
    for digest in "" "1c4b2a6d"; do
        DIGEST_STUB="$digest"
        FIX_PR=$(pr_json "$B" loom:pr loom:blocked)
        FIX_COMMENTS="[$HOLD_COMMENT]"
        FIX_EVENTS='[]'
        run_hold_behavior "$BULLET" >/dev/null
        NOTICE=$(cat "$WORK/last_post")
        assert_contains "$NOTICE" "<!-- champion:hold-state head=$B" "digest='${digest:-none}': Champion re-held at B"
        HISTORY="$(jq -r '.body' <<<"$HOLD_COMMENT")
$NOTICE
$VERDICT_B"
        RC=0
        REL_OUT="$(printf '%s\n' "$(release_doc "$HISTORY")" | "$RELEASE_DAEMON" merge-pr release-hold --pr 10280 --head-sha "$B" --operator alice --labels $'loom:pr\nloom:blocked' --from-stdin 2>/dev/null)" || RC=$?
        assert_eq 0 "$RC" "digest='${digest:-none}': the emitted history authorizes the audited release at B"
        assert_contains "$REL_OUT" "LOOM-HOLD-RELEASE-OK" "digest='${digest:-none}': the release decision prints its sentinel"
    done
    DIGEST_STUB=""
    # Stop the sequence BEFORE Champion re-holds: only the A marker and the B
    # approval -> refuse, naming both SHAs and the next action, writing nothing.
    STALE_HISTORY="$(jq -r '.body' <<<"$HOLD_COMMENT")
$VERDICT_B"
    RC=0
    REL_OUT="$(printf '%s\n' "$(release_doc "$STALE_HISTORY")" | "$RELEASE_DAEMON" merge-pr release-hold --pr 10280 --head-sha "$B" --operator alice --labels $'loom:pr\nloom:blocked' --from-stdin 2>/dev/null)" || RC=$?
    assert_eq 1 "$RC" "only the A marker and B approval: refused"
    assert_contains "$REL_OUT" "hold-state head=$HOLD_HEAD" "refusal names the stale marker's head"
    assert_contains "$REL_OUT" "current head=$B" "refusal names the current head"
    assert_contains "$REL_OUT" "Rerun Champion on this PR" "refusal gives the next action"
    assert_contains "$REL_OUT" "Nothing was written" "refusal performs no forge writes"
fi
FIX_PR=$(pr_json "$HOLD_HEAD" loom:pr loom:blocked)
FIX_COMMENTS="[$HOLD_COMMENT]"
FIX_EVENTS='[]'

echo "Test 11e: #16798 — after dispatch, the recorded merge-risk release produces a decision"
# What the PR carried on 2026-12-04, as the daemon's step_dispatch tests
# replay it too: the merge-risk notice at an older head, the operator's
# ruling and `clear the hold` comment, a new approval at a moved head, and
# loom:blocked taken off by hand. No Champion step reached it for 12 h — the
# step draw's re-evaluation ladder held it, at the head it was written
# against — so these legs pin the other half: once drawn, every branch leaves
# a record. $HOLD_HEAD stands for bdd091e26, $B for 79219f91a.
RULING=$(jq -n '{author: {login: "rjwalters"}, body: "**Operator ruling** (rjwalters, 2026-12-04, attended `/fleet:decide` round 20261204-r25): ordinary `klt gen-compose` must report a net it cannot connect as unroutable.", createdAt: "2026-12-04T03:40:23Z"}')
APPROVED_B=$(jq -n --arg b "<!-- loom:verdict-sha sha=$B verdict=approved -->
✅ **Approved!** Both items from the 2026-12-04 operator ruling are satisfied at \`$B\`." '{author: {login: "loom-fleet-dispatch"}, body: $b, createdAt: "2026-12-04T04:26:16Z"}')
CLEAR_HOLD=$(jq -n '{author: {login: "rjwalters"}, body: "clear the hold — **Operator ruling**: \"Once Judge approves the new head, merge it under this ruling\".", createdAt: "2026-12-04T16:42:30Z"}')
FIX_PR=$(pr_json "$B" loom:pr loom:important)
FIX_COMMENTS="[$HOLD_COMMENT, $RULING, $APPROVED_B, $CLEAR_HOLD]"
FIX_EVENTS=$(unlabeled_event "2026-12-04T03:41:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=false PRIOR=true" "the precheck does not bind: a release signal followed the hold"
assert_contains "$OUT" "REASON=operator comment cleared the hold — rjwalters at 2026-12-04T16:42:30Z" "release path (b): the operator's instruction, by who and when"
assert_contains "$OUT" "MANUAL=true" "release path (e): the human's label removal is on record"
assert_lacks "$OUT" "EDIT" "no label write from the precheck"
assert_lacks "$OUT" "PARK" "no park from the precheck"
# Axes red again, but with the concern the human already released: a PASS
# that names the release (Step 2's reversal block carries it) — no silent skip.
OUT=$(run_hold_behavior "$BULLET")
assert_contains "$OUT" "BLOCKED=false" "the same concern the human released passes on to critical-files"
assert_lacks "$OUT" "POST" "no hold notice for a concern that was released"
assert_lacks "$OUT" "PARK" "no label put back"
# Axes red with a concern nobody released: a fresh notice AT THE NEW HEAD,
# the record --release-hold reads, with the label.
OUT=$(run_hold_behavior '- **Kept set (merge gate)**: edits `merge-pr.sh` verdict guard.')
assert_contains "$OUT" "BLOCKED=true" "held"
assert_contains "$OUT" "POST 10280 --pr --body" "a fresh hold notice is posted for the new head"
assert_contains "$(cat "$WORK/last_post")" "<!-- champion:hold-state head=$B" "the notice records the current head: the record names PR and head"
assert_contains "$OUT" "PARK park-record apply --pr 10280 --reason champion merge-risk hold --by champion" "label reasserted"
FIX_PR=$(pr_json "$HOLD_HEAD" loom:pr loom:blocked)
FIX_COMMENTS="[$HOLD_COMMENT]"
FIX_EVENTS='[]'
echo
cond_comment() { # <marker-suffix ""|-met> <createdAt> <text> [author]
    jq -n --arg m "<!-- loom:release-condition$1 -->" --arg t "$3" --arg at "$2" --arg who "${4:-rjwalters}" \
        '{author: {login: $who}, body: ($m + "\n" + $t), createdAt: $at}'
}
COND=$(cond_comment "" "2026-10-10T09:00:00Z" "release only after predecessor #12000 merges")
MET=$(cond_comment "-met" "2026-10-12T09:00:00Z" "predecessor merged, healthy on all hosts")
NEWHEAD="abcdef1234567890"
FIX_EVENTS='[]'
FIX_PR=$(pr_json "$NEWHEAD" loom:pr loom:blocked); FIX_COMMENTS="[$HOLD_COMMENT, $COND]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true MANUAL=false REASON=" "new head + open condition still HOLDs"
assert_contains "$OUT" "release only after predecessor #12000 merges" "the notice names the condition text"
assert_contains "$OUT" "POST 10280 --pr --body" "a condition notice is posted once"
FIX_COMMENTS="[$HOLD_COMMENT, $COND]"
FIX_PR=$(pr_json "$NEWHEAD" loom:pr loom:blocked)
FIX_COMMENTS=$(jq -n --argjson c "$COND" '[$c, {author: {login: "loom-fleet-dispatch"}, body: "<!-- champion:release-condition-hold cond=2026-10-10T09:00:00Z -->\nheld", createdAt: "2026-10-10T09:05:00Z"}]')
OUT=$(run_precheck)
assert_lacks "$OUT" "POST" "the notice is idempotent per condition comment"
echo

echo "Test 13b: condition with no hold marker, label removed by a human, judgment-release paths all fire -> still HOLD, no label write"
FIX_PR=$(pr_json "$NEWHEAD" loom:pr); FIX_COMMENTS="[$COND]"; FIX_EVENTS=$(unlabeled_event "2026-10-11T12:00:00Z")
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true MANUAL=false" "human label removal does not satisfy the condition"
assert_lacks "$OUT" "PARK" "no label repair for a condition hold"
FIX_EVENTS='[]'
echo

echo "Test 13c: a later trusted -met comment closes it -> normal evaluation"
FIX_PR=$(pr_json "$NEWHEAD" loom:pr loom:blocked); FIX_COMMENTS="[$HOLD_COMMENT, $COND, $MET]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=false PRIOR=true" "condition closed, the new head releases the hold as before"
assert_contains "$OUT" "REASON=new head commit abcdef1" "release reason is the ordinary one"
FIX_COMMENTS="[$COND, $MET]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=false PRIOR=false" "closed condition and no hold marker -> never held"
echo

echo "Test 13d: amended condition wins; a -met older than the newest condition does not close it"
COND2=$(cond_comment "" "2026-10-14T09:00:00Z" "also needs a ruleset census")
FIX_COMMENTS="[$COND, $MET, $COND2]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true" "condition reopened by the newer comment"
assert_contains "$OUT" "also needs a ruleset census" "the latest condition text is quoted"
assert_lacks "$OUT" "predecessor #12000" "the superseded text is not"
echo

echo "Test 13e: Champion-authored lookalikes are ignored (condition and -met)"
CHAMP_COND=$(jq -n '{author: {login: "loom-fleet-dispatch"}, body: "<!-- loom:release-condition -->\nfake\n\n---\n*Automated by Champion role*", createdAt: "2026-10-10T09:00:00Z"}')
FIX_COMMENTS="[$CHAMP_COND]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=false PRIOR=false" "a Champion-authored condition does not hold"
CHAMP_MET=$(jq -n '{author: {login: "loom-fleet-dispatch"}, body: "<!-- loom:release-condition-met -->\nok\n\n*Automated by Champion role*", createdAt: "2026-10-12T09:00:00Z"}')
FIX_COMMENTS="[$COND, $CHAMP_MET]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true" "a Champion-authored -met does not close the condition"
echo

echo "Test 13f: loom:auto-merge-ok still overrides an open condition"
FIX_PR=$(pr_json "$NEWHEAD" loom:pr loom:blocked loom:auto-merge-ok); FIX_COMMENTS="[$HOLD_COMMENT, $COND]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=false PRIOR=true" "the explicit human override keeps its meaning"
assert_contains "$OUT" "REASON=override: \`loom:auto-merge-ok\` applied" "release reason is the override"
echo

echo "Test 13g: the doc states the condition rule"
assert_doc_contains '`<!-- loom:release-condition -->`' "condition marker documented"
assert_doc_contains '`<!-- loom:release-condition-met -->`' "met marker documented"
assert_doc_contains 'select(.body | is_release_instruction)' "path (b) reads the shared release-instruction definition"
echo

echo "Test 13h: the operator's own form — a 'clear the hold —' that cites the condition closes it; one that does not, or a reinforcement, does not"
person_comment() { # <createdAt> <body> [author]
    jq -n --arg at "$1" --arg b "$2" --arg who "${3:-rjwalters}" '{author: {login: $who}, body: $b, createdAt: $at}'
}
CLEAR_CITE=$(person_comment "2026-10-12T09:00:00Z" "clear the hold — 2026-10-20 operator ruling (rjwalters, attended session): the release condition in the ruling above is met.

**Evidence**: predecessor #12000 merged in v0.19.1178; every host healthy on it.")
CLEAR_OTHER=$(person_comment "2026-10-12T09:00:00Z" "clear the hold — the blast-radius hold is accepted; this change is revert-safe.")
REINFORCE=$(person_comment "2026-10-12T09:00:00Z" "do not clear the hold — the condition is not met yet.")
# Same head as the hold, so only a comment can release anything.
FIX_PR=$(pr_json "$HOLD_HEAD" loom:pr loom:blocked); FIX_COMMENTS="[$HOLD_COMMENT, $COND, $CLEAR_CITE]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=false PRIOR=true" "a citing clear closes the condition and releases the hold"
assert_contains "$OUT" "REASON=operator comment cleared the hold — rjwalters at 2026-10-12T09:00:00Z" "released on path (b)"
FIX_COMMENTS="[$HOLD_COMMENT, $COND, $CLEAR_OTHER]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true MANUAL=false REASON=" "an unrelated clear releases the merge-risk hold, and the condition re-imposes it"
assert_contains "$OUT" "release only after predecessor #12000 merges" "the notice names the still-open condition"
FIX_COMMENTS="[$HOLD_COMMENT, $COND, $REINFORCE]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true" "a reinforcement is not a release"
echo

echo "Test 13i: an App-spelled author (an unattended fleet role) can neither close a condition nor cite it closed"
BOT_MET=$(cond_comment "-met" "2026-10-12T09:00:00Z" "predecessor merged" "loom-fleet-dispatch[bot]")
BOT_CLEAR=$(person_comment "2026-10-12T09:00:00Z" "clear the hold — the release condition is met." "2am-fleet-dispatch-rjwalters[bot]")
FIX_COMMENTS="[$HOLD_COMMENT, $COND, $BOT_MET]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true" "a [bot] -met does not close the condition"
FIX_COMMENTS="[$HOLD_COMMENT, $COND, $BOT_CLEAR]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true" "a [bot] citing clear does not close the condition"
# Closing the condition is not itself a release of the merge-risk hold: at the
# held head the ordinary rows apply (still held); a new head then releases it.
FIX_COMMENTS="[$HOLD_COMMENT, $COND, $(cond_comment "-met" "2026-10-12T09:00:00Z" "predecessor merged" "example-reviewer")]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true MANUAL=false REASON=" "a person's -met closes the condition; the merge-risk hold still stands at its head"
assert_lacks "$OUT" "POST" "no condition notice once it is closed"
FIX_PR=$(pr_json "$NEWHEAD" loom:pr loom:blocked)
OUT=$(run_precheck)
assert_contains "$OUT" "REASON=new head commit abcdef1" "and the ordinary release paths apply again"
echo

echo "Test 13j: loom:auto-merge-ok overrides a condition that has no hold marker (path (a) never ran)"
FIX_PR=$(pr_json "$NEWHEAD" loom:pr loom:auto-merge-ok); FIX_COMMENTS="[$COND]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=false PRIOR=false" "the label overrides, marker or not"
assert_lacks "$OUT" "POST" "no condition notice under the override"
echo

echo "Test 13k: a condition that quotes a Champion marker name still binds, and same-line text is quoted"
QUOTING=$(person_comment "2026-10-10T09:00:00Z" "<!-- loom:release-condition --> release after #12000 merges; the champion:merge-risk-hold above stays until then")
FIX_PR=$(pr_json "$NEWHEAD" loom:pr loom:blocked); FIX_COMMENTS="[$HOLD_COMMENT, $QUOTING]"
OUT=$(run_precheck)
assert_contains "$OUT" "BLOCKED=true PRIOR=true" "quoting champion:merge-risk-hold does not void the condition"
assert_contains "$OUT" "release after #12000 merges; the champion:merge-risk-hold above stays until then" "text on the marker line is quoted"
echo

echo "Test 12: census uses bounded paginated REST reads + forge trusted-comments across multiple pages (#16698)"
CENSUS_DIR="$WORK/census-comments"
mkdir -p "$CENSUS_DIR"

# Helper to build REST comment objects (trusted fleet/maintainer vs untrusted outsider).
c_trusted()   { jq -cn --arg b "$1" '{user: {login: "loom-fleet-dispatch[bot]"}, author_association: "NONE", body: $b}'; }
c_owner()     { jq -cn --arg b "$1" '{user: {login: "rjwalters"}, author_association: "OWNER", body: $b}'; }
c_untrusted() { jq -cn --arg b "$1" '{user: {login: "outsider"}, author_association: "NONE", body: $b}'; }

# PR #10280: trusted merge-risk hold -> listed (and duplicated on page 2 -> listed once).
printf '[%s]\n' "$(c_trusted $'<!-- champion:merge-risk-hold -->\nheld')" >"$CENSUS_DIR/pr-10280.json"
# PR #9001: trusted critical-file hold on page 1, UNTRUSTED clear on page 2 -> untrusted ignored -> listed.
printf '[%s]\n[%s]\n' \
    "$(c_trusted $'<!-- champion:critical-file-hold -->\nheld')" \
    "$(c_untrusted $'<!-- champion:critical-file-hold-cleared -->\nspoofed clear')" >"$CENSUS_DIR/pr-9001.json"
# PR #9002: ordinary comment -> not listed.
printf '[%s]\n' "$(c_owner 'LGTM')" >"$CENSUS_DIR/pr-9002.json"
# PR #9003: quoted marker in prose -> not listed.
printf '[%s]\n' "$(c_owner 'quoting <!-- champion:merge-risk-hold --> in prose')" >"$CENSUS_DIR/pr-9003.json"
# PR #9004: trusted critical-file hold on page 1, trusted clear on LATER page 2 -> not listed.
printf '[%s]\n[%s]\n' \
    "$(c_trusted $'<!-- champion:critical-file-hold -->\nheld')" \
    "$(c_trusted $'<!-- champion:critical-file-hold-cleared -->\nnarrowed')" >"$CENSUS_DIR/pr-9004.json"
# PR #9005: trusted ratification hold on page 1, trusted ratification-release-respected on LATER page 2 -> listed.
printf '[%s]\n[%s]\n' \
    "$(c_trusted $'<!-- champion:ratification-hold -->\n<!-- champion:hold-state head=abc -->')" \
    "$(c_trusted $'<!-- champion:ratification-release-respected -->\n<!-- champion:hold-state head=abc -->')" >"$CENSUS_DIR/pr-9005.json"
# PR #9006: trusted ratification hold + cleared -> not listed.
printf '[%s]\n[%s]\n' \
    "$(c_trusted '<!-- champion:ratification-hold -->')" \
    "$(c_trusted '<!-- champion:ratification-hold-cleared -->')" >"$CENSUS_DIR/pr-9006.json"
# PR #9007: UNTRUSTED merge-risk hold -> untrusted marker ignored -> not listed.
printf '[%s]\n' "$(c_untrusted $'<!-- champion:merge-risk-hold -->\nspoofed hold')" >"$CENSUS_DIR/pr-9007.json"
# PR #9008: trusted ratification hold on page 1, UNTRUSTED ratification-release-respected on page 2 -> not listed.
printf '[%s]\n[%s]\n' \
    "$(c_trusted '<!-- champion:ratification-hold -->')" \
    "$(c_untrusted '<!-- champion:ratification-release-respected -->')" >"$CENSUS_DIR/pr-9008.json"
# Ordinary issue #8001 and excluded-label PRs #8002/#8003/#8004: give them a
# merge-risk hold comment so any failure to filter before reading comments would
# also visibly leak them into RELEASED.
for skip_n in 8001 8002 8003 8004; do
    printf '[%s]\n' "$(c_trusted '<!-- champion:merge-risk-hold -->')" >"$CENSUS_DIR/pr-$skip_n.json"
done
# Page 2 PR #9010: trusted merge-risk hold -> listed.
printf '[%s]\n' "$(c_trusted '<!-- champion:merge-risk-hold -->')" >"$CENSUS_DIR/pr-9010.json"
# Page 2 PR #9011: ratification released on page 1, re-armed on LATER page 2 -> not listed.
printf '[%s]\n[%s]\n' \
    "$(c_trusted '<!-- champion:ratification-release-respected -->')" \
    "$(c_trusted $'<!-- champion:ratification-hold -->\nre-armed')" >"$CENSUS_DIR/pr-9011.json"
# Page 2 PR #9012: critical-file hold on page 1, critical-file-release-respected on page 2 -> latest cf-hold family marker is still hold -> listed.
printf '[%s]\n[%s]\n' \
    "$(c_trusted '<!-- champion:critical-file-hold -->')" \
    "$(c_trusted '<!-- champion:critical-file-release-respected -->')" >"$CENSUS_DIR/pr-9012.json"

# Build a 2-page REST /issues?state=open&labels=loom:pr listing:
# Page 1 has 100 items (13 named items + 87 ordinary filler issues), Page 2 has
# duplicate #10280 plus #9010, #9011, #9012.
FIX_CENSUS_ISSUES=$(jq -n '
  [
    {number: 10280, pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9001,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9002,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9003,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9004,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9005,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9006,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9007,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9008,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 8001,                    labels: [{name: "loom:pr"}]},
    {number: 8002,  pull_request: {}, labels: [{name: "loom:pr"}, {name: "loom:blocked"}]},
    {number: 8003,  pull_request: {}, labels: [{name: "loom:pr"}, {name: "loom:operator"}]},
    {number: 8004,  pull_request: {}, labels: [{name: "loom:pr"}, {name: "loom:frozen"}]}
  ]
  + [range(20001; 20088) | {number: ., labels: [{name: "loom:pr"}]}]
  + [
    {number: 10280, pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9010,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9011,  pull_request: {}, labels: [{name: "loom:pr"}]},
    {number: 9012,  pull_request: {}, labels: [{name: "loom:pr"}]}
  ]
')

run_census_released() {
    (
        cd "$WORK" || exit 1
        export STUB_LOG="$WORK/census-write.log"; : >"$STUB_LOG"
        export CENSUS_LOG="$WORK/census-read.log"; : >"$CENSUS_LOG"
        export FIX_CENSUS_COMMENTS_DIR="$CENSUS_DIR"
        export FIX_CENSUS_ISSUES FIX_CENSUS_FAIL_PAGE
        GH_READ=gh_read
        HELD_STRUCTURAL_UNAVAILABLE=0
        eval "$CENSUS_RELEASED"
        echo "DEGRADED=$HELD_STRUCTURAL_UNAVAILABLE"
    )
}

FIX_CENSUS_FAIL_PAGE=""
OUT=$(run_census_released)
assert_contains "$OUT" "Released holds, not yet merged: #10280 #9001 #9005 #9010 #9012" \
    "multi-page candidates deduped, later-page clear/release honored, untrusted markers ignored (#16698)"
assert_contains "$OUT" "DEGRADED=0" "successful multi-page scan does not flag HELD_STRUCTURAL_UNAVAILABLE"
READ_LOG=$(cat "$WORK/census-read.log")
assert_contains "$READ_LOG" "API_ISSUES page=1" "candidate page 1 fetched via REST /issues"
assert_contains "$READ_LOG" "API_ISSUES page=2" "candidate page 2 fetched via REST /issues"
assert_lacks "$READ_LOG" "PR_LIST" "census never issues the bulk GraphQL pr list"
assert_eq "1" "$(grep -cx 'COMMENTS pr=10280' "$WORK/census-read.log")" "duplicate #10280 across pages reads comments once"
for skip_n in 8001 8002 8003 8004; do
    assert_lacks "$READ_LOG" "COMMENTS pr=$skip_n" "ordinary issue / excluded-label PR #$skip_n filtered before reading comments"
done
assert_eq "" "$(cat "$WORK/census-write.log")" "census only reads PRs (no writes)"
echo

echo "Test 12b: successful empty scan prints none and keeps HELD_STRUCTURAL_UNAVAILABLE=0"
FIX_CENSUS_ISSUES='[]'
FIX_CENSUS_FAIL_PAGE=""
OUT=$(run_census_released)
assert_contains "$OUT" "Released holds, not yet merged: none" "empty listing prints existing none line"
assert_contains "$OUT" "DEGRADED=0" "empty listing is not degraded"
assert_eq "" "$(cat "$WORK/census-write.log")" "empty scan performs no writes"

# Also when page 1 only has ordinary issues / excluded-label PRs (zero surviving PRs).
FIX_CENSUS_ISSUES='[{"number":8001,"labels":[{"name":"loom:pr"}]},{"number":8002,"pull_request":{},"labels":[{"name":"loom:pr"},{"name":"loom:blocked"}]}]'
OUT=$(run_census_released)
assert_contains "$OUT" "Released holds, not yet merged: none" "filtered-to-empty scan prints existing none line"
assert_contains "$OUT" "DEGRADED=0" "filtered-to-empty scan is not degraded"
assert_lacks "$(cat "$WORK/census-read.log")" "COMMENTS pr=" "filtered-to-empty scan reads zero PR comments"
echo

echo "Test 12c: candidate page 2 fails after page 1 succeeds -> partial list discarded, HELD_STRUCTURAL_UNAVAILABLE=1"
FIX_CENSUS_ISSUES=$(jq -n '
  [{number: 10280, pull_request: {}, labels: [{name: "loom:pr"}]}]
  + [range(20001; 20100) | {number: ., labels: [{name: "loom:pr"}]}]
  + [{number: 9010, pull_request: {}, labels: [{name: "loom:pr"}]}]
')
FIX_CENSUS_FAIL_PAGE=2
OUT=$(run_census_released)
assert_contains "$OUT" "Released holds, not yet merged: none" "partial candidate list discarded on page 2 failure"
assert_lacks "$OUT" "#10280" "page 1 matching candidate #10280 is not echoed when page 2 fails"
assert_contains "$OUT" "DEGRADED=1" "candidate page 2 failure sets HELD_STRUCTURAL_UNAVAILABLE=1"
assert_contains "$(cat "$WORK/census-read.log")" "API_ISSUES page=1" "page 1 succeeded before page 2 failed"
assert_contains "$(cat "$WORK/census-read.log")" "API_ISSUES page=2" "page 2 was attempted"
assert_eq "" "$(cat "$WORK/census-write.log")" "failed candidate scan performs no writes"
FIX_CENSUS_FAIL_PAGE=""
echo

echo "Test 12d: comment page fails on a later candidate after an earlier candidate matched -> partial list discarded, HELD_STRUCTURAL_UNAVAILABLE=1"
FIX_CENSUS_ISSUES='[
  {"number": 10280, "pull_request": {}, "labels": [{"name": "loom:pr"}]},
  {"number": 9001,  "pull_request": {}, "labels": [{"name": "loom:pr"}]},
  {"number": 9005,  "pull_request": {}, "labels": [{"name": "loom:pr"}]}
]'
: >"$CENSUS_DIR/pr-9001.fail"
OUT=$(run_census_released)
rm -f "$CENSUS_DIR/pr-9001.fail"
assert_contains "$OUT" "Released holds, not yet merged: none" "partial released list discarded when a later PR's comment page fails"
assert_lacks "$OUT" "#10280" "already-matched #10280 is discarded when #9001 comment fetch fails"
assert_contains "$OUT" "DEGRADED=1" "comment page failure sets HELD_STRUCTURAL_UNAVAILABLE=1"
assert_contains "$(cat "$WORK/census-read.log")" "COMMENTS pr=10280" "earlier candidate #10280 comments succeeded before #9001 failed"
assert_contains "$(cat "$WORK/census-read.log")" "COMMENTS pr=9001" "failing candidate #9001 comments were attempted"
assert_eq "" "$(cat "$WORK/census-write.log")" "failed comment scan performs no writes"
echo

echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]] || exit 1
