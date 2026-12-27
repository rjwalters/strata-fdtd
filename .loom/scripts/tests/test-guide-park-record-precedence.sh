#!/usr/bin/env bash
# test-guide-park-record-precedence.sh - Regression test for issues #13414/#14683
#
# Guide's unblock sweep lifted operator-ruled parks because unchecked
# acceptance-criterion `- [ ] #N` lines counted as gates. A park record now wins.
# parse_dependencies / has_restore_note are extracted VERBATIM from each shipped
# copy and run against fixtures (and a stubbed loom-daemon). For #14683 the
# whole check_and_unblock is extracted the same way and driven on the incident
# body (closed prose `Blocked by #333` over a live park record naming an open
# blocker): the label must stay; a control run with the blocker closed lifts it.
# For #16111 the same drive runs the 2am#8896 shape (closed blockers under a
# NEWER reason-only park record): the label must stay with no comment; an
# OLDER `(unstated)` record, a transient one, an undated one, equal `at=`, and
# an unreadable `--json` answer all lift as before.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TESTS_RUN=0; TESTS_FAILED=0
pass() { TESTS_RUN=$((TESTS_RUN + 1)); echo "  PASS: $1"; }
fail() { TESTS_RUN=$((TESTS_RUN + 1)); TESTS_FAILED=$((TESTS_FAILED + 1)); echo "  FAIL: $1"; }
assert_eq() { if [[ "$1" == "$2" ]]; then pass "$3"; else fail "$3 (got '$1', expected '$2')"; fi; }
command -v jq >/dev/null 2>&1 || { echo "SKIP: jq not available"; exit 0; }

# The stub dispatches on its arguments (#13895): one catch-all answer made the
# `park-record parse` call in parse_dependencies read has_restore_note's `[]`.
#   forge trusted-comments  -> $STUB_COMMENTS
#   park-record parse       -> $STUB_PARK_OUT, exit $STUB_PARK_RC, following the
#                              real contract: 0 = a live record exists (stdout =
#                              its blockers, one per line, possibly none),
#                              1 = no live record, anything else = daemon failure.
#   park-record parse --json -> $STUB_PARK_JSON (the daemon's envelope, or
#                              garbage), exit ${STUB_PARK_JSON_RC:-$STUB_PARK_RC}
#                              (#16111: check_and_unblock's reason-only gate).
#   dep-recheck-fingerprint dep-states -> ALL_RESOLVED/RESOLVED from $DEP_558
#                              (#14710), or verbatim from $DEP_STATES_RAW when
#                              set (#15193: partial-subset verdict shapes).
#   forge parent split-state -> NOT_SPLIT, exit 1 (an ordinary issue).
#   anything else           -> exit 2, so an unexpected call fails loudly.
STUB_COMMENTS='[]'
STUB_PARK_OUT=''; STUB_PARK_RC=2
STUB_PARK_JSON=''; STUB_PARK_JSON_RC=''
DEP_STATES_RAW=''
loom-daemon() {
    case "$1 ${2:-}" in
        "forge trusted-comments") printf '%s\n' "$STUB_COMMENTS" ;;
        "park-record parse")
            cat >/dev/null
            if [[ "$*" == *' --json'* ]]; then
                [[ -z "$STUB_PARK_JSON" ]] || printf '%s\n' "$STUB_PARK_JSON"
                return "${STUB_PARK_JSON_RC:-$STUB_PARK_RC}"
            fi
            [[ -z "$STUB_PARK_OUT" ]] || printf '%s\n' "$STUB_PARK_OUT"
            return "$STUB_PARK_RC" ;;
        "dep-recheck-fingerprint dep-states")
            # #14710: check_and_unblock resolves dependency state through the
            # daemon's binding-verified resolver. Answer it from $DEP_558 so the
            # open arm stays unresolved and the closed arm lifts the hold;
            # $DEP_STATES_RAW (#15193) overrides both with a verbatim verdict.
            if [[ -n "${DEP_STATES_RAW:-}" ]]; then
                printf '%s\n' "$DEP_STATES_RAW"
            elif [[ "${DEP_558:-}" == "CLOSED" ]]; then
                # RESOLVED is ONE space-joined line (the daemon's contract):
                # $4 may carry one ref per line (#16111's two-blocker fixture).
                printf "ALL_RESOLVED=true\nRESOLVED='%s'\n" "$(printf '%s' "$4" | tr -s '\n' ' ')"
            else
                printf "ALL_RESOLVED=false\nRESOLVED=''\n"
            fi ;;
        "forge parent")
            [[ "$3" == "split-state" ]] && { echo "NOT_SPLIT"; return 1; }
            echo "stub loom-daemon: unexpected call: $*" >&2; return 2 ;;
        *) echo "stub loom-daemon: unexpected call: $*" >&2; return 2 ;;
    esac
}

# --- #14683: the label-removal point ----------------------------------------
# The incident body: closed prose `Blocked by #333` ABOVE a live operator park
# record naming still-open example-org/tool-repo#558 (plus an older `(unstated)`
# curator record). The daemon stub answers what the real parser answers on this
# body — exactly the qualified ref — which the park_record unit test locks in
# against the verbatim fixture.
TMPD="$(mktemp -d)"; trap 'rm -rf "$TMPD"' EXIT
CALLS="$TMPD/calls"   # every `gh issue edit` and posted comment, one per line
post_comment() { printf '%s\n' "$*" >> "$CALLS"; }
check_and_unblock_prs() { :; }        # tail calls inside check_and_unblock,
convert_awaiting_revision_parks() { :; }  # out of scope here
release_due_transient_parks() { :; }
INCIDENT_BODY="$(printf '%s\n' \
    'Blocked by #333' \
    '<!-- loom:park Blocked by: example-org/tool-repo#558 by=human at=2026-10-29T03:00:18Z reason="operator ruling q93: the hold now waits on this open blocker" -->' \
    '<!-- loom:park Blocked by: (unstated) by=curator at=2026-10-15T23:32:21Z reason="tracker only while #558 owns the overlapping repair; redispatch needs a distinct measured residual (operator triage 2026-10-15)" -->')"
BLOCKED_JSON="$(jq -nc --arg body "$INCIDENT_BODY" \
    '[{number:334, title:"incident fixture", body:$body, labels:[{name:"loom:blocked"}]}]')"
INCIDENT_JSON="$BLOCKED_JSON"
# gh stub: the loom:blocked listing ($GH_READ routes here), blocker state
# ($3 = number; #333 closed, #558 = $DEP_558), no linked PRs, no label history;
# `issue edit` is recorded.
gh() {
    case "$1 $2" in
        "issue list") printf '%s\n' "$BLOCKED_JSON" ;;
        "issue view")
            case "$*" in
                *closedByPullRequestsReferences*) return 0 ;;
            esac
            case "$3" in
                333) echo CLOSED ;;
                558) echo "$DEP_558" ;;
                *)   echo OPEN ;;
            esac ;;
        "issue edit") printf '%s\n' "$*" >> "$CALLS" ;;
        # $STUB_APPROVED = 1: the label history carries a `loom:issue` labeled
        # event, so was_previously_approved answers true (#16111 controls).
        api*) [ "${STUB_APPROVED:-0}" != 1 ] || echo '{"event":"labeled","label":{"name":"loom:issue"}}'; return 0 ;;
        *) echo "stub gh: unexpected call: $*" >&2; return 1 ;;
    esac
}

cat "$REPO_ROOT/defaults/.claude/commands/loom/guide.md" \
    "$REPO_ROOT/defaults/.claude/commands/loom/guide-unblocking.md" > "$TMPD/cmd-guide-bundle.md"
cat "$REPO_ROOT/defaults/.agents/skills/loom-guide/SKILL.md" \
    "$REPO_ROOT/defaults/.agents/skills/loom-guide/references/guide-unblocking.md" > "$TMPD/skill-guide-bundle.md"

for copy in "defaults/.claude/commands/loom/guide.md" "defaults/.agents/skills/loom-guide/SKILL.md"; do
    if [[ "$copy" == *"SKILL.md" ]]; then f="$TMPD/skill-guide-bundle.md"; else f="$TMPD/cmd-guide-bundle.md"; fi; echo "Copy: $copy"
    [[ -f "$f" ]] || { fail "$copy exists"; continue; }
    PD="$(sed -n '/^parse_dependencies() {$/,/^}$/p' "$f")"
    HR="$(sed -n '/^has_restore_note() {/,/^}$/p' "$f")"
    [[ -n "$PD" && -n "$HR" ]] || { fail "extract functions from $copy"; continue; }
    eval "$PD"; eval "$HR"

    AC=$'## Acceptance Criteria\n- [ ] #100: something closed\n'
    PARK=$'<!-- loom:park Blocked by: #200 by=builder at=2026-10-31T00:00:00Z reason="see #300" -->'
    UNSTATED=$'<!-- loom:park Blocked by: (unstated) by=daemon at=x -->\n- [ ] #100'
    # A marker demoted to a code span by `park-record retract` (#13895), plus its audit line.
    DEMOTED=$'`<!-- loom:park Blocked by: #200 by=builder at=2026-10-31T00:00:00Z -->`\nPark withdrawn: #200 \xe2\x80\x94 by=guide at=2026-11-15T12:00:00Z reason="not a gate"\n'

    # Daemon answers (exit 0): its blocker list is the dependency list.
    STUB_PARK_OUT='200'; STUB_PARK_RC=0
    assert_eq "$(parse_dependencies "$AC$PARK")" "200" "park record wins over AC checkbox; reason refs ignored"
    # Two lines, built with printf: an escape written next to the owner would
    # read as part of its name to check-vendored-private-refs.sh.
    TWO_DEPS="$(printf '%s\n%s' '200' 'example-org/tool-repo#7')"
    STUB_PARK_OUT="$TWO_DEPS"
    assert_eq "$(parse_dependencies "$AC$PARK")" "$TWO_DEPS" "daemon blocker list passed through, cross-repo ref intact"
    assert_eq "$(parse_dependencies "$AC$PARK" | wc -l | tr -d ' ')" "2" "daemon blocker list keeps one blocker per line"
    STUB_PARK_OUT=''
    assert_eq "$(parse_dependencies "$UNSTATED")" "" "unstated park record gates nothing from AC"
    STUB_PARK_OUT='201'
    assert_eq "$(parse_dependencies "$DEMOTED$PARK$AC")" "201" "daemon answer wins over the legacy grep (which would read #200)"

    # Exit 1 = no live record: zero gates, and no fall-through to the generic patterns.
    STUB_PARK_OUT=''; STUB_PARK_RC=1
    assert_eq "$(parse_dependencies "$DEMOTED$AC")" "" "demoted (code-span) marker declares nothing; AC not read"

    # Any other exit (old binary, crash): the legacy grep path still answers.
    STUB_PARK_OUT='999'; STUB_PARK_RC=2
    assert_eq "$(parse_dependencies "$AC$PARK")" "200" "daemon failure: legacy grep reads the park record"
    assert_eq "$(parse_dependencies "$UNSTATED")" "" "daemon failure: unstated park record gates nothing from AC"
    assert_eq "$(parse_dependencies "$DEMOTED$AC")" "" "daemon failure: demoted marker still gates nothing"
    STUB_PARK_OUT=''

    # No `loom:park` text at all: the daemon is not consulted.
    assert_eq "$(parse_dependencies 'Depends on #962')" "962" "ordinary Depends on declaration is parsed"
    assert_eq "$(parse_dependencies "$AC")" "100" "no park record: checkbox dep still parsed"
    assert_eq "$(parse_dependencies $'- [ ] example-org/tool-repo#55: x')" "example-org/tool-repo#55" "cross-repo ref keeps owner prefix"

    STUB_COMMENTS='[{"body":"old"},{"body":"Restored hold.\n<!-- loom:hold-restored -->"}]'
    assert_eq "$(has_restore_note 1)" "true" "latest trusted comment restore note => skip"
    STUB_COMMENTS='[{"body":"<!-- loom:hold-restored -->"},{"body":"later comment"}]'
    assert_eq "$(has_restore_note 1)" "false" "restore note superseded by later comment"

    # #14683: drive the WHOLE unblock decision on the incident body. The gate
    # helpers are extracted verbatim alongside check_and_unblock so the run
    # exercises the same code the sweep ships.
    CU="$(awk '/^check_and_unblock\(\) \{/{f=1} f{print} /^\}/{if(f){exit}}' "$f")"
    HS="$(sed -n '/^has_superseding_block() {$/,/^}$/p' "$f")"
    HP="$(sed -n '/^has_permanent_block() {/,/^}$/p' "$f")"
    WA="$(sed -n '/^was_previously_approved() {$/,/^}$/p' "$f")"
    RD="$(sed -n '/^resolve_dep_states() {$/,/^}$/p' "$f")"
    DF="$(sed -n '/^deps_fully_resolved() {$/,/^}$/p' "$f")"
    if [[ -n "$CU" && -n "$HS" && -n "$HP" && -n "$WA" && -n "$RD" && -n "$DF" ]]; then
        pass "extracted check_and_unblock + gate helpers verbatim"
    else
        fail "extract check_and_unblock + gate helpers from $copy"; continue
    fi
    eval "$HS"; eval "$HP"; eval "$WA"; eval "$RD"; eval "$DF"
    # post-comment.sh is invoked by path; shadow it with the recorder by
    # rewriting the call in the extracted text only (split-parent test pattern).
    CU="${CU//.\/.loom\/scripts\/post-comment.sh/post_comment}"
    eval "$CU"

    # shellcheck disable=SC2034  # consumed inside the verbatim-extracted check_and_unblock ("$GH_READ")
    GH_READ=gh
    OUT="$TMPD/stdout"
    # What the real `park-record parse --json` prints on INCIDENT_BODY (its
    # record_json shape): the operator's blocker record and the OLDER `(unstated)`
    # curator record, newest first.
    JSON_14683='{"records":[{"blocker":558,"blocker_repo":"example-org/tool-repo","by":"human","at":"2026-10-29T03:00:18Z","reason":"operator ruling q93: the hold now waits on this open blocker","transient":null},{"blocker":null,"blocker_repo":null,"by":"curator","at":"2026-10-15T23:32:21Z","reason":"tracker only while #558 owns the overlapping repair; redispatch needs a distinct measured residual (operator triage 2026-10-15)","transient":null}],"blockers":["example-org/tool-repo#558"],"withdrawn":[],"declared":true}'
    run_unblock() {  # $1 = state of the park record's blocker #558
        DEP_558="$1"; STUB_COMMENTS='[]'
        STUB_PARK_OUT='example-org/tool-repo#558'; STUB_PARK_RC=0; STUB_PARK_JSON="$JSON_14683"
        : > "$CALLS"; : > "$OUT"
        check_and_unblock >"$OUT" 2>&1
    }

    run_unblock OPEN   # prose #333 closed, operator blocker #558 open
    if grep -q -- '--remove-label loom:blocked' "$CALLS"; then
        fail "#14683 regression: label lifted while example-org/tool-repo#558 is open: $(cat "$CALLS")"
    else
        pass "#558 open: loom:blocked kept (park record gates, closed prose #333 ignored)"
    fi
    if grep -q 'Unblocked' "$CALLS"; then
        fail "#14683 regression: Unblocked comment posted while #558 is open"
    else
        pass "#558 open: no Unblocked comment"
    fi

    run_unblock CLOSED   # control: the park record's own blocker closed
    if grep -q -- '--remove-label loom:blocked' "$CALLS"; then
        pass "control: #558 closed lifts loom:blocked"
    else
        fail "control: label not lifted with #558 closed: $(cat "$CALLS")"
    fi
    if grep -q 'Unblocked' "$CALLS"; then
        pass "control: Unblocked comment posted"
    else
        fail "control: no Unblocked comment: $(cat "$CALLS")"
    fi
    STUB_PARK_JSON=''  # later drives reach the --json gate with no envelope: no hold signal

    # #15193: the all-or-nothing gate. A five-record split-tracker body
    # (children #104-#108; #104-#106 closed, #107/#108 open) whose verdict
    # names only the closed subset must stay parked — both with
    # ALL_RESOLVED=false (the real daemon's shape on that body) and with
    # ALL_RESOLVED=true (the misread-verdict shape behind the sg13g2-sram#95
    # dispatch loop). Control: all five in RESOLVED lifts it.
    TRACKER_JSON="$(jq -nc --arg body "$(printf '%s\n' \
        '<!-- loom:park Blocked by: #104 by=curator at=2026-10-30T00:00:00Z reason="split child" -->' \
        '<!-- loom:park Blocked by: #105 by=curator at=2026-10-30T00:00:01Z reason="split child" -->' \
        '<!-- loom:park Blocked by: #106 by=curator at=2026-10-30T00:00:02Z reason="split child" -->' \
        '<!-- loom:park Blocked by: #107 by=builder at=2026-11-19T00:00:00Z reason="operator hold" -->' \
        '<!-- loom:park Blocked by: #108 by=builder at=2026-11-23T00:00:00Z reason="blocked on #107" -->')" \
        '[{number:95, title:"split tracker fixture", body:$body, labels:[{name:"loom:blocked"}]}]')"
    FIVE_DEPS="$(printf '%s\n' 104 105 106 107 108)"
    run_tracker() {  # $1 = raw dep-states verdict for the five-record body
        DEP_STATES_RAW="$1"; STUB_COMMENTS='[]'
        STUB_PARK_OUT="$FIVE_DEPS"; STUB_PARK_RC=0
        BLOCKED_JSON="$TRACKER_JSON"
        : > "$CALLS"
        check_and_unblock >/dev/null 2>&1
        DEP_STATES_RAW=''; BLOCKED_JSON="$INCIDENT_JSON"
    }
    for flag in false true; do
        run_tracker "ALL_RESOLVED=$flag
RESOLVED='#104 #105 #106'"
        if grep -q -- '--remove-label loom:blocked' "$CALLS"; then
            fail "#15193 regression (ALL_RESOLVED=$flag, closed subset 3-of-5): label lifted: $(cat "$CALLS")"
        else
            pass "ALL_RESOLVED=$flag + closed subset (3 of 5): loom:blocked kept"
        fi
        if grep -q -- '--add-label loom:issue' "$CALLS"; then
            fail "#15193 regression (ALL_RESOLVED=$flag, closed subset): loom:issue restored"
        else
            pass "ALL_RESOLVED=$flag + closed subset (3 of 5): no loom:issue"
        fi
        if grep -q 'Unblocked' "$CALLS"; then
            fail "#15193 regression (ALL_RESOLVED=$flag, closed subset): Unblocked comment posted"
        else
            pass "ALL_RESOLVED=$flag + closed subset (3 of 5): no Unblocked comment"
        fi
    done
    run_tracker "ALL_RESOLVED=true
RESOLVED='#104 #105 #106 #107 #108'"
    if grep -q -- '--remove-label loom:blocked' "$CALLS"; then
        pass "control: all five cited blockers resolved lifts loom:blocked"
    else
        fail "control: label not lifted with all five resolved: $(cat "$CALLS")"
    fi
    if grep -q 'Unblocked' "$CALLS"; then
        pass "control: all five resolved: Unblocked comment posted"
    else
        fail "control: all five resolved: no Unblocked comment: $(cat "$CALLS")"
    fi
    STUB_PARK_OUT=''; STUB_PARK_RC=2

    # #15528: #8698's shape. Two reason-only park records (`Blocked by:
    # (unstated)`) whose `reason=` text cites closed #8674, plus a CHECKED
    # `## Dependencies` item for it. The unblock sweep lifted this issue twice
    # (2026-11-19, 2026-11-26) naming #8674. No park record declares a blocker,
    # so `parse_dependencies` prints nothing and the sweep must write no label
    # and post no comment — even when the daemon would call #8674 resolved.
    BODY_8698="$(printf '%s\n' \
        'Needs the prerequisite before it can be built.' \
        '' \
        '## Dependencies' \
        '- [x] #8674: the earlier prerequisite' \
        '' \
        '<!-- loom:park Blocked by: (unstated) by=champion at=2026-10-27T05:21:27Z reason="waits on #8674, which has not landed" -->' \
        '<!-- loom:park Blocked by: (unstated) by=human at=2026-11-19T08:19:17Z reason="operator hold: #8674 was not enough" -->')"
    BODY_8698_JSON="$(jq -nc --arg body "$BODY_8698" \
        '[{number:8698, title:"#8698-shaped fixture", body:$body, labels:[{name:"loom:blocked"}]}]')"
    # Asserted on its own first: this is what the unblock decision hangs on.
    STUB_PARK_OUT=''; STUB_PARK_RC=0
    assert_eq "$(parse_dependencies "$BODY_8698")" "" "#15528: #8698-shaped body prints no dependency"
    for state in CLOSED OPEN; do
        DEP_558="$state"; STUB_COMMENTS='[]'
        # The misread-verdict shape: a resolver answer naming the closed #8674.
        DEP_STATES_RAW="ALL_RESOLVED=true
RESOLVED='#8674'"
        STUB_PARK_OUT=''; STUB_PARK_RC=0
        BLOCKED_JSON="$BODY_8698_JSON"
        : > "$CALLS"
        check_and_unblock >/dev/null 2>&1
        DEP_STATES_RAW=''; BLOCKED_JSON="$INCIDENT_JSON"
        if grep -q -- '--remove-label loom:blocked' "$CALLS"; then
            fail "#15528 regression: #8698-shaped body lifted loom:blocked: $(cat "$CALLS")"
        else
            pass "#15528: #8698-shaped body keeps loom:blocked (resolver says #8674 closed)"
        fi
        if grep -q -- '--add-label loom:issue' "$CALLS"; then
            fail "#15528 regression: #8698-shaped body got loom:issue restored"
        else
            pass "#15528: #8698-shaped body: no loom:issue restored"
        fi
        if grep -q 'Unblocked' "$CALLS"; then
            fail "#15528 regression: #8698-shaped body got an Unblocked announcement"
        else
            pass "#15528: #8698-shaped body: no Unblocked comment"
        fi
        if [[ "$state" == CLOSED ]]; then
            if [[ -s "$CALLS" ]]; then
                fail "#15528: unexpected calls: $(cat "$CALLS")"
            else
                pass "#15528: no gh/comment call at all"
            fi
        fi
    done
    STUB_PARK_OUT=''; STUB_PARK_RC=2

    # #16111: 2am#8896's shape. Two blocker records (10:09) that closed, then
    # a reason-only park written after them (14:08, `attended: telemetry
    # store`). The sweep read only the closed blockers, restored loom:issue
    # and dispatched a Builder about hourly for a step only a human can do.
    # The newest record is the current hold: no label write, no comment, one
    # kept-parked line. Every other ordering or shape below lifts as before.
    # Bodies and --json answers are built the way the daemon reports them
    # (record_json: blocker, blocker_repo, by, at, reason, transient).
    B_8894='<!-- loom:park Blocked by: #8894 by=curator at=2026-11-30T10:09:21Z reason="needs the schema migration" -->'
    B_8895='<!-- loom:park Blocked by: #8895 by=curator at=2026-11-30T10:09:21Z reason="needs the backfill" -->'
    B_ATTENDED='<!-- loom:park Blocked by: (unstated) by=curator at=2026-11-30T14:08:37Z reason="attended: telemetry store" -->'
    J_8894='{"blocker":8894,"blocker_repo":null,"by":"curator","at":"2026-11-30T10:09:21Z","reason":"needs the schema migration","transient":null}'
    J_8895='{"blocker":8895,"blocker_repo":null,"by":"curator","at":"2026-11-30T10:09:21Z","reason":"needs the backfill","transient":null}'
    J_ATTENDED='{"blocker":null,"blocker_repo":null,"by":"curator","at":"2026-11-30T14:08:37Z","reason":"attended: telemetry store","transient":null}'
    J_OLD_UNSTATED='{"blocker":null,"blocker_repo":null,"by":"daemon","at":"2026-10-06T12:00:00Z","reason":"pr-less hold","transient":null}'
    J_SAME_INSTANT='{"blocker":null,"blocker_repo":null,"by":"curator","at":"2026-11-30T10:09:21Z","reason":"same second as the blockers","transient":null}'
    J_TRANSIENT='{"blocker":null,"blocker_repo":null,"by":"builder","at":"2026-11-30T14:08:37Z","reason":null,"transient":{"cause":"capacity:batch","attempt":1,"until":"2026-11-30T14:38:37Z","due":false,"escalate":false}}'
    J_UNDATED='{"blocker":null,"blocker_repo":null,"by":"daemon","at":null,"reason":"insta-crash quarantine","transient":null}'
    J_AT_X='{"blocker":null,"blocker_repo":null,"by":"daemon","at":"x","reason":"legacy record","transient":null}'
    envelope() {  # $@ = record objects -> the daemon's --json envelope
        jq -nc --argjson records "$(printf '%s\n' "$@" | jq -s .)" '{records:$records,blockers:[],withdrawn:[],declared:true}'
    }
    BLOCKED_8896_JSON="$(jq -nc --arg body "$(printf '%s\n' "$B_8894" "$B_8895" "$B_ATTENDED")" \
        '[{number:8896, title:"attended lane fixture", body:$body, labels:[{name:"loom:blocked"}]}]')"
    TWO_DEPS_8896="$(printf '%s\n%s' 8894 8895)"
    run_8896() {  # $1 = --json envelope ('' = the daemon printed nothing); $2 = its exit (default 0)
        DEP_558=CLOSED; STUB_COMMENTS='[]'
        STUB_PARK_OUT="$TWO_DEPS_8896"; STUB_PARK_RC=0
        STUB_PARK_JSON="$1"; STUB_PARK_JSON_RC="${2:-0}"
        BLOCKED_JSON="$BLOCKED_8896_JSON"
        : > "$CALLS"; : > "$OUT"
        check_and_unblock >"$OUT" 2>&1
        STUB_PARK_JSON_RC=''; BLOCKED_JSON="$INCIDENT_JSON"
    }
    assert_held() {  # $1 = case label: label kept, no comment, one kept-parked line
        if grep -q -- '--remove-label loom:blocked' "$CALLS"; then
            fail "$1: loom:blocked lifted: $(cat "$CALLS")"
        else
            pass "$1: loom:blocked kept (no label write)"
        fi
        if grep -q 'Unblocked' "$CALLS"; then
            fail "$1: Unblocked comment posted"
        else
            pass "$1: no Unblocked comment"
        fi
        if grep -q 'newer reason-only park record remains' "$OUT"; then
            pass "$1: kept-parked line printed"
        else
            fail "$1: no kept-parked line on stdout: $(cat "$OUT")"
        fi
    }
    assert_lifted() {  # $1 = case label: hold cleared (never approved: no loom:issue), no kept-parked line
        if grep -q -- '--remove-label loom:blocked' "$CALLS" && ! grep -q -- '--add-label loom:issue' "$CALLS"; then
            pass "$1: loom:blocked lifted"
        else
            fail "$1: label not lifted as expected: $(cat "$CALLS")"
        fi
        if grep -q 'Unblocked' "$CALLS"; then
            pass "$1: Unblocked comment posted"
        else
            fail "$1: no Unblocked comment: $(cat "$CALLS")"
        fi
        if grep -q 'reason-only park record remains' "$OUT"; then
            fail "$1: kept-parked line printed on a lifting case"
        else
            pass "$1: no kept-parked line"
        fi
    }

    # THE #16111 REGRESSION: a newer reason-only record over closed blockers.
    run_8896 "$(envelope "$J_8894" "$J_8895" "$J_ATTENDED")"
    assert_held "#16111 regression (blockers 10:09, reason-only 14:08)"
    # The newest-listed-first order must not matter: same records, reversed.
    run_8896 "$(envelope "$J_ATTENDED" "$J_8895" "$J_8894")"
    assert_held "#16111: record order in the envelope is irrelevant"

    # Controls: every lift keeps the pre-#16111 behaviour.
    run_8896 "$(envelope "$J_8894" "$J_8895")"
    assert_lifted "control: only resolved blockers"
    run_8896 "$(envelope "$J_8894" "$J_8895" "$J_OLD_UNSTATED")"
    assert_lifted "older (unstated) record never holds (#14683 shape)"
    run_8896 "$(envelope "$J_8894" "$J_8895" "$J_SAME_INSTANT")"
    assert_lifted "equal at= is not newer"
    run_8896 "$(envelope "$J_8894" "$J_8895" "$J_TRANSIENT")"
    assert_lifted "transient reason-only record: not held by this check"
    run_8896 "$(envelope "$J_8894" "$J_8895" "$J_UNDATED")"
    assert_lifted "reason-only record with at=null: not held"
    run_8896 "$(envelope "$J_8894" "$J_8895" "$J_AT_X")"
    assert_lifted "reason-only record with unparseable at=: not held"

    # The --json read failed, is not JSON, or reports no record: no hold
    # signal, and the pre-existing gates decide (here: lift).
    run_8896 'example-org/tool-repo#558'
    assert_lifted "--json answered with non-JSON: no hold signal"
    run_8896 '' 2
    assert_lifted "--json unreadable (daemon failure): no hold signal"
    run_8896 '{"records":[],"blockers":[],"withdrawn":[],"declared":false}' 1
    assert_lifted "--json reports no record: no hold signal"
    STUB_PARK_JSON=''

    # A PREVIOUSLY APPROVED issue: the control restores loom:issue; the
    # regression shape stays parked regardless (the gate runs before the
    # approval read).
    STUB_APPROVED=1
    run_8896 "$(envelope "$J_8894" "$J_8895")"
    if grep -q -- '--remove-label loom:blocked --add-label loom:issue' "$CALLS"; then
        pass "control: resolved blockers, previously approved: loom:issue restored"
    else
        fail "control: resolved blockers, previously approved: loom:issue not restored: $(cat "$CALLS")"
    fi
    run_8896 "$(envelope "$J_8894" "$J_8895" "$J_ATTENDED")"
    if grep -q -- '--add-label loom:issue' "$CALLS"; then
        fail "#16111 regression: loom:issue restored under a newer reason-only park: $(cat "$CALLS")"
    else
        pass "#16111 regression: previously approved issue is not restored"
    fi
    STUB_APPROVED=0

    # The prompt itself must state the rule (the by-hand Guide path, #15528).
    # shellcheck disable=SC2016  # Match the literal command in the prompt.
    if grep -Fq 'run `parse_dependencies "$body"`' "$f" \
        && grep -Fq 'skip the dependency-based label edit' "$f"; then
        pass "#15528: $copy states the issue dependency rule for a manual sweep"
    else
        fail "#15528: $copy lacks the issue dependency rule for a manual sweep"
    fi
    # shellcheck disable=SC2016  # literal prompt text
    if grep -Fq 'loom-daemon park-record parse --json <<<"$body"' <<<"$CU"; then
        pass "#16111: check_and_unblock reads the park records for the issue side"
    else
        fail "#16111: check_and_unblock does not read park-record parse --json"
    fi
done
echo "Tests run: $TESTS_RUN"
[[ $TESTS_FAILED -eq 0 ]] && echo "All tests passed" || { echo "Tests failed: $TESTS_FAILED"; exit 1; }
