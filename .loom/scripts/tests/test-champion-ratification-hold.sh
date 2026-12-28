#!/usr/bin/env bash
# test-champion-ratification-hold.sh - runs the SHIPPED ratification-hold tick
# (#12992).
#
# Extracts the one ```bash block from champion-ratification-hold.md and executes
# it unchanged against stub `gh`, `loom-daemon` and `post-comment.sh`, asserting
# the forge writes each `action=` makes. The detector, the 2026-10-20 fixtures,
# the release rules and the state machine are unit-tested in
# loom-daemon/src/champion_hold/ratification/tests.rs; this file pins the tick
# side and the prompt wiring: every action's writes, fail-closed handling of a
# failed verb, that nothing in the hold consults a standing authorization, and
# (#16715) the key verdicts the notice shows and the ee request-changes handoff
# to Doctor across three ticks at one SHA.
#
# Usage: ./.loom/scripts/tests/test-champion-ratification-hold.sh

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../../.claude/commands/loom" && pwd)"
else
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../.claude/commands/loom" && pwd)"
fi
HOLD_MD="$PROMPT_DIR/champion-ratification-hold.md"
MERGE_MD="$PROMPT_DIR/champion-pr-merge.md"

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
PR=4242
if [[ ${1:-} == --dispatch-fixture ]]; then PR=5; fi
HEAD_SHA=0123456789abcdef0123456789abcdef01234567
MARKET_REVIEW="<!-- RATIFY-KEY: market verdict=escalate block=example-org/tool-repo#$PR sha=$HEAD_SHA reviewer=market date=2026-12-04 -->"
EE_REJECTION="<!-- RATIFY-KEY: ee verdict=request-changes block=example-org/tool-repo#$PR sha=$HEAD_SHA reviewer=someone date=2026-12-04 -->"

TESTS_RUN=0
TESTS_FAILED=0
check() { # <expected> <actual> <message>
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$1" == "$2" ]]; then
        echo "  PASS: $3"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo "  FAIL: $3"
        echo "    expected: '$1'"
        echo "    actual:   '$2'"
    fi
}

awk '/^```bash$/{f=1;next} /^```$/{f=0} f' "$HOLD_MD" | sed "s/^PR_NUMBER=<number>$/PR_NUMBER=$PR/" >"$T/tick.sh"
grep -q "^PR_NUMBER=$PR$" "$T/tick.sh" || { echo "FAIL: could not extract the tick from $HOLD_MD"; exit 1; }

mkdir -p "$T/bin" "$T/w/.loom/scripts"
cat >"$T/bin/gh" <<EOF
#!/usr/bin/env bash
S="$T"
case "\$1 \$2" in
  "pr edit") # every label op of the one edit, in order
    [ -e "\$S/edit_fail" ] && exit 1
    shift 2
    while [ \$# -gt 0 ]; do
      case "\$1" in
        --add-label) echo "LABEL+:\$2" >>"\$S/writes"; shift 2 ;;
        --remove-label) echo "LABEL-:\$2" >>"\$S/writes"; shift 2 ;;
        *) shift ;;
      esac
    done ;;
  "pr view") # return the current head
    while [ \$# -gt 0 ]; do [ "\$1" = --jq ] && { jq -r "\$2" "\$S/pr_json"; break; }; shift; done ;;
esac
exit 0
EOF
cat >"$T/bin/loom-daemon" <<EOF
#!/usr/bin/env bash
S="$T"
case "\$1 \$2" in
  "champion-hold ratification")
    cat "\$S/verb_out"; exit "\$(cat "\$S/verb_rc")" ;;
  "--version "*) echo "loom-daemon 0.20.92 (commit bea01cc)" ;;
  "forge trusted-comments")
    [ -e "\$S/read_fail" ] && exit 1
    [ -e "\$S/read_silent" ] && exit 0
    jq '.comments | map(select(.untrusted != true))' "\$S/pr_json" ;;
  "park-record apply")
    echo "PARK:\$*" | sed 's/--pr [0-9]* //' >>"\$S/writes" ;;
esac
EOF
cat >"$T/w/.loom/scripts/post-comment.sh" <<EOF
#!/usr/bin/env bash
S="$T"
body=\$4
if [ -f "\$S/late_review" ]; then
    jq --rawfile review "\$S/late_review" '.comments += [{body: \$review}]' "\$S/pr_json" >"\$S/next_json" || exit 1
    mv "\$S/next_json" "\$S/pr_json"
    rm "\$S/late_review"
fi
[ -e "\$S/comment_fail" ] && [ "\$(cat "\$S/comment_fail")" = all ] && exit 1
[ -e "\$S/comment_fail" ] && case "\$body" in *ratification-release-respected*) exit 1 ;; esac
echo "COMMENT:\$(printf '%s\n' "\$body" | head -1 | sed 's/<!-- champion:\(.*\) -->/\1/')" >>"\$S/writes"
printf '%s\n' "\$body" >"\$S/last_body"
EOF
chmod +x "$T/bin/gh" "$T/bin/loom-daemon" "$T/w/.loom/scripts/"*.sh

tick() { # <action|-> <rc> [files] [comment markers, comma-separated in posting order] [read mode: fail|silent]
    if [[ "$1" == "-" ]]; then : >"$T/verb_out"; elif [ "${BARE:-}" = 1 ]; then # a daemon older than #16715: no key columns
        echo "LOOM-CHAMPION-RATIFICATION verdict=hold action=$1 pr=$PR head=$HEAD_SHA files=${3:-spec/spec.md,spec/decisions/0001.md} keys=${KEYS:-hold}" >"$T/verb_out"
    else
        echo "LOOM-CHAMPION-RATIFICATION verdict=hold action=$1 pr=$PR head=$HEAD_SHA files=${3:-spec/spec.md,spec/decisions/0001.md} keys=${KEYS:-hold} ee=${EE:--} market=${MARKET:--} ee_url=${EE_URL:--} market_url=${MARKET_URL:--} gate=${GATE:--} retry_pending=${RETRY_PENDING:-false} held=${HELD:-false} reviews=${REVIEWS:-empty}" >"$T/verb_out"
    fi
    echo "$2" >"$T/verb_rc"
    if [ "${4:-}" = previous ]; then
        jq --rawfile body "$T/last_body" '.comments += [{body: $body}]' "$T/pr_json" >"$T/next_json"
        mv "$T/next_json" "$T/pr_json"
    elif [[ ${4:-} != fixture ]]; then
        jq -cn --arg rejection "$EE_REJECTION" --arg m "${4:-}" --arg h "$HEAD_SHA" --arg live "${LIVE_HEAD:-$HEAD_SHA}" '{headRefOid: $live, comments: [($m | split(",") | map(select(. != "")) | .[] | {untrusted: startswith("untrusted/"), body: (if . == "ee-rejection" then $rejection else "<!-- champion:" + ltrimstr("untrusted/") + " -->\n<!-- champion:hold-state head=" + $h + " -->\nbody" end)})]}' >"$T/pr_json"
    fi
    case "${5:-}" in # other-holds read mode: fail = exit non-zero; silent = exit 0 with no stdout
      fail) : >"$T/read_fail"; rm -f "$T/read_silent" ;;
      silent) : >"$T/read_silent"; rm -f "$T/read_fail" ;;
      *) rm -f "$T/read_fail" "$T/read_silent" ;;
    esac
    rm -f "$T/edit_fail" "$T/comment_fail"; [ "${EDIT_FAIL:-}" = 1 ] && : >"$T/edit_fail"; [ -n "${COMMENT_FAIL:-}" ] && echo "$COMMENT_FAIL" >"$T/comment_fail"
    : >"$T/writes"; rm -f "$T/last_body"
    OUT=$(cd "$T/w" && env -u LOOM_DAEMON_BIN PATH="$T/bin:$PATH" bash -c 'source "$1"; echo "SKIP=${SKIP_REMAINING:-false}"' _ "$T/tick.sh" 2>&1)
    SKIP=$(sed -n 's/^SKIP=//p' <<<"$OUT")
    WRITES=$(paste -sd';' "$T/writes")
}
PARK='PARK:park-record apply --reason champion ratification hold --by champion'

# The dispatch regression feeds these forge states directly to the Rust classifier.
# Apply the tick's successful writes to the labels and comments it started with.
# `stale` says the tick stopped on `CHAMPION-RATIFICATION-UNREAD` (#17032).
dispatch_fixture() {
    local labels='["loom:pr"]' held=false prior="" market="" ee="" bare="" outage="" unread=no
    case "$1" in
      held-outage|refresh-race|ee-after-hold|ee-after-hold-stale)
        labels='["loom:pr","loom:blocked"]'; held=true
        REVIEWS=$2 tick hold 0
        prior=$(cat "$T/last_body") || return 1 ;;
    esac
    case "$1" in
      first-outage|held-outage) ee=$EE_REJECTION; outage=1 ;;
      ee-before-hold|ee-after-hold) ee=$EE_REJECTION ;;
      ee-before-hold-stale|ee-after-hold-stale) ee=$EE_REJECTION; bare=1 ;;
      first-race|refresh-race)
        # post-comment.sh inserts the EE review after the verb read its status.
        echo "$EE_REJECTION" >"$T/late_review"
        if [[ $1 == refresh-race ]]; then market=$MARKET_REVIEW; fi ;;
      *) return 1 ;;
    esac
    jq -cn --arg h "$HEAD_SHA" --arg prior "$prior" --arg market "$market" --arg ee "$ee" \
        '{headRefOid:$h, comments: ([$prior, $market, $ee] | map(select(length > 0) | {body:.}))}' >"$T/pr_json"
    if [[ -n $outage ]]; then
        HELD=$held COMMENT_FAIL=all EE=request-changes tick doctor 0 - fixture
    elif [[ -n $bare ]]; then
        # A daemon older than the handoff prints no key columns: `hold` at a
        # never-held PR, `stands` at a held one, whatever the ee key said.
        HELD=$held BARE=1 tick "$([[ $held = true ]] && echo stands || echo hold)" 0 - fixture
    elif [[ -n $ee ]]; then
        HELD=$held EE=request-changes EE_URL=https://github.com/example-org/tool-repo/pull/5#issuecomment-31 tick "${4:-doctor}" 0 - fixture
    elif [[ -n $market ]]; then
        HELD=$held REVIEWS=$3 MARKET=escalate tick hold 0 - fixture
    else
        HELD=$held REVIEWS=$2 tick hold 0 - fixture
    fi
    grep -q '^CHAMPION-RATIFICATION-UNREAD ' <<<"$OUT" && unread=yes
    local body=""
    if [[ -f "$T/last_body" ]]; then body=$(cat "$T/last_body"); fi
    jq -c --argjson labels "$labels" --rawfile ops "$T/writes" --arg body "$body" --arg unread "$unread" '
      {labels: (reduce ($ops | split("\n")[]) as $op ($labels;
        if $op | startswith("LABEL+:") then . + [$op | ltrimstr("LABEL+:")]
        elif $op | startswith("LABEL-:") then . - [$op | ltrimstr("LABEL-:")]
        elif $op | startswith("PARK:") then . + ["loom:blocked"]
        else . end) | unique),
       stale: ($unread == "yes"),
       comments: ([.comments[].body] + (if $body == "" then [] else [$body] end))}' "$T/pr_json"
}
if [[ ${1:-} == --dispatch-fixture ]]; then dispatch_fixture "$2" "$3" "$4" "${5:-doctor}"; exit $?; fi

echo "--- every action's forge writes ---"
tick none 0;    check "" "$WRITES" "none: no writes";                       check false "$SKIP" "none: the other criteria run"
tick hold 0;    check "COMMENT:ratification-hold;$PARK" "$WRITES" "hold: notice and park record (apply adds loom:blocked)"
check true "$SKIP" "hold: ends this PR's pass"
check 1 "$(grep -Fxc '**Champion: Awaiting ratification**' "$T/last_body" || true)" "hold: pending notice says it is awaiting ratification"
check 1 "$(grep -c 'keys at this head: hold' "$T/last_body" || true)" "hold: notice records that the keys do not pass at this head"
check 1 "$(grep -c 'veto within 24 hours of the merge' "$T/last_body" || true)" "hold: notice names the post-merge veto"
check 1 "$(grep -c 'clear the hold' "$T/last_body" || true)" "hold: notice names the person's release comment (To-release block)"
check 1 "$(grep -c 'spec/spec.md' "$T/last_body" || true)" "hold: notice lists the declaring files"
check 1 "$(grep -cE '^- \*\*.+\*\*: ' "$T/last_body" || true)" "hold: notice's first bullet is a '**kind**: reason' line the digest extractor reads (#13875)"
check "<!-- champion:ratification-hold -->" "$(sed -n 1p "$T/last_body")" "hold: the marker stays the first line (daemon startswith depends on it)"
check "<!-- champion:hold-state head=$HEAD_SHA -->" "$(sed -n 2p "$T/last_body")" "hold: hold-state stays the second line (recorded_head depends on it)"
tick stands 0;  check "$PARK" "$WRITES" "stands: park re-asserted via apply, no comment"; check true "$SKIP" "stands: ends this PR's pass"
tick release 0; check "COMMENT:ratification-release-respected;LABEL-:loom:blocked" "$WRITES" "release: marker, label removed"; check false "$SKIP" "release: continues to the other criteria"
# #14249: the shared label moves only when no other Champion hold still stands.
tick release 0 - "merge-risk-hold";  check "COMMENT:ratification-release-respected" "$WRITES" "release: label kept while a merge-risk hold stands"
tick release 0 - "critical-file-hold";  check "COMMENT:ratification-release-respected" "$WRITES" "release: label kept while a critical-file hold stands"
tick release 0 - "merge-risk-hold,merge-risk-hold-cleared";  check "COMMENT:ratification-release-respected;LABEL-:loom:blocked" "$WRITES" "release: label removed after a merge-risk hold was cleared"
tick release 0 - "critical-file-hold,critical-file-hold-cleared,critical-file-hold";  check "COMMENT:ratification-release-respected" "$WRITES" "release: label kept when a hold is re-posted after its cleared notice"
tick release 0 - "merge-risk-hold,critical-file-hold";  check "COMMENT:ratification-release-respected" "$WRITES" "release: label kept while both other kinds stand"
CLR="COMMENT:ratification-hold-cleared;LABEL-:loom:blocked"
tick clear 0 - "";  check "$CLR" "$WRITES" "clear: marker, label removed (no other hold markers at all)"
tick clear 0 - "merge-risk-hold";  check "COMMENT:ratification-hold-cleared" "$WRITES" "clear: label kept while a merge-risk hold stands"
tick clear 0 - "critical-file-hold";  check "COMMENT:ratification-hold-cleared" "$WRITES" "clear: label kept while a critical-file hold stands"
# #14185: a cleared notice must un-match its hold, or loom:blocked is stranded with no standing hold.
tick clear 0 - "critical-file-hold,critical-file-hold-cleared,ratification-hold,ratification-hold-cleared"
check "$CLR" "$WRITES" "clear: label removed when every other hold is already cleared (#14185 fixture)"
tick clear 0 - "merge-risk-hold,merge-risk-hold-cleared";  check "$CLR" "$WRITES" "clear: label removed after a merge-risk hold was cleared"
tick clear 0 - "critical-file-hold,critical-file-hold-cleared,critical-file-hold";  check "COMMENT:ratification-hold-cleared" "$WRITES" "clear: label kept when a hold is re-posted after its cleared notice"
tick clear 0 - "merge-risk-hold,merge-risk-hold-cleared,critical-file-hold";  check "COMMENT:ratification-hold-cleared" "$WRITES" "clear: label kept when one kind is cleared but the other still stands"
# #14307: a failed or empty other-holds read is not a "no holds" answer — the
# shared label moves only on an explicit `false` (fail closed).
tick release 0 - "" fail;  check "COMMENT:ratification-release-respected" "$WRITES" "release: failed read keeps loom:blocked (fail closed)"
tick release 0 - "" silent;  check "COMMENT:ratification-release-respected" "$WRITES" "release: empty stdout, exit 0 keeps loom:blocked (fail closed)"
tick release 0 - "merge-risk-hold" fail;  check "COMMENT:ratification-release-respected" "$WRITES" "release: failed read keeps the label even when markers would clear it"
tick clear 0 - "" fail;  check "COMMENT:ratification-hold-cleared" "$WRITES" "clear: failed read keeps loom:blocked (fail closed)"
tick clear 0 - "" silent;  check "COMMENT:ratification-hold-cleared" "$WRITES" "clear: empty stdout, exit 0 keeps loom:blocked (fail closed)"
tick clear 0 - "critical-file-hold" fail;  check "COMMENT:ratification-hold-cleared" "$WRITES" "clear: failed read keeps the label even when markers would clear it"
echo "--- #16711: two approving keys ratify without the operator ---"
KEYS_W="COMMENT:ratification-release-respected;LABEL-:loom:blocked"
KEYS=pass tick keys 0;  check "$KEYS_W" "$WRITES" "keys: released marker, label removed, no operator comment needed"
check false "$SKIP" "keys: continues to the other criteria (the ordinary protected merge)"
check "<!-- champion:ratification-release-respected -->" "$(sed -n 1p "$T/last_body")" "keys: the released marker stays the first line (every released-state reader keys on it)"
check "<!-- champion:hold-state head=$HEAD_SHA -->" "$(sed -n 2p "$T/last_body")" "keys: hold-state records this head"
check "<!-- champion:ratification-keys-pass head=$HEAD_SHA -->" "$(sed -n 3p "$T/last_body")" "keys: the keys line tells this release from a person's"
check 1 "$(grep -c 'within 24 hours of the merge' "$T/last_body" || true)" "keys: notice names the post-merge veto window"
check 0 "$(grep -c 'clear the hold' "$T/last_body" || true)" "keys: no operator release is asked for"
EE=approve MARKET=not-applicable KEYS=pass tick keys 0
check "$KEYS_W" "$WRITES" "keys: a market not-applicable releases the hold"
check 1 "$(grep -Fc 'the market verdict was `not-applicable`' "$T/last_body" || true)" "keys: the release records the actual market verdict"
# An already-held PR (standing ratification hold) is released the same way.
KEYS=pass tick keys 0 - "ratification-hold";  check "$KEYS_W" "$WRITES" "keys: an already-held PR is released too"
# Overlapping holds: the keys release only the ratification hold.
KEYS=pass tick keys 0 - "merge-risk-hold";  check "COMMENT:ratification-release-respected" "$WRITES" "keys: label kept while a merge-risk hold stands"
KEYS=pass tick keys 0 - "critical-file-hold";  check "COMMENT:ratification-release-respected" "$WRITES" "keys: label kept while a critical-file hold (e.g. a permission increase) stands"
KEYS=pass tick keys 0 - "" fail;  check "COMMENT:ratification-release-respected" "$WRITES" "keys: failed other-holds read keeps loom:blocked (fail closed)"
# A changed head, or a missing/negative/untrusted key, reaches the tick as
# keys=hold with action hold or stands (pinned in ratification/tests.rs::decide).
tick hold 0;  check "COMMENT:ratification-hold;$PARK" "$WRITES" "keys=hold: the hold opens as before"
tick defer 0;   check "" "$WRITES" "defer: no writes"; check true "$SKIP" "defer: ends this PR's pass (no merge)"

echo "--- #16715: the notice shows the key verdicts; an ee request-changes goes to Doctor ---"
EE_URL=https://github.com/o/r/pull/4242#issuecomment-11
MARKET_URL=https://github.com/o/r/pull/4242#issuecomment-12
# Three ticks at one SHA. The first, with the ee key pending: the notice shows
# both verdicts (or "not posted") and the decision for that head.
tick hold 0
check 1 "$(grep -c '^| EE | not posted | - |$' "$T/last_body" || true)" "hold: the notice's key table shows the ee key not posted"
check 1 "$(grep -c '^| Market | not posted | - |$' "$T/last_body" || true)" "hold: the notice's key table shows the market key not posted"
check 1 "$(grep -c 'held for the operator\*\* — waiting on the EE key' "$T/last_body" || true)" "hold: the notice names the decision for this head (waiting on the ee key)"
check 1 "$(grep -c 'An EE `request-changes` on this head goes to Doctor' "$T/last_body" || true)" "hold: the notice says an ee request-changes goes to Doctor instead"
check 1 "$(grep -cE '^- \*\*.+\*\*: ' "$T/last_body" || true)" "hold: the key table adds no '**kind**: reason' bullet (the digest reads the first)"
EE=approve EE_URL=$EE_URL MARKET=escalate MARKET_URL=$MARKET_URL tick hold 0
check 1 "$(grep -c "^| EE | \`approve\` | $EE_URL |\$" "$T/last_body" || true)" "hold: the ee key's verdict and review link are shown"
check 1 "$(grep -c "^| Market | \`escalate\` | $MARKET_URL |\$" "$T/last_body" || true)" "hold: the market key's verdict and review link are shown"
check 1 "$(grep -c 'the EE key said `approve` and the market key said `escalate`' "$T/last_body" || true)" "hold: ee approve + market escalate leaves the decision with the operator"
check 1 "$(grep -Fc 'report `not-applicable`' "$T/last_body" || true)" "hold: the notice explains when the market verdict can clear the gate"
check "COMMENT:ratification-hold;$PARK" "$WRITES" "operator: ee approve + market escalate is held — nothing routed"
EE=approve EE_URL=$EE_URL MARKET=uncompetitive MARKET_URL=- tick hold 0
check "COMMENT:ratification-hold;$PARK" "$WRITES" "operator: ee approve + market uncompetitive is held — nothing routed"
check 1 "$(grep -c '^| Market | `uncompetitive` | - |$' "$T/last_body" || true)" "hold: a verdict without a review link still shows"
EE=legacy EE_URL=$EE_URL tick hold 0
check 1 "$(grep -c "^| EE | posted, but its marker is legacy and carries no verdict | $EE_URL |\$" "$T/last_body" || true)" "hold: a legacy marker is shown as one, not as a verdict"
# A gate withholds the handoff: the hold stands and the notice says why.
EE=request-changes EE_URL=$EE_URL MARKET=competitive GATE=self-author tick hold 0
check "COMMENT:ratification-hold;$PARK" "$WRITES" "gate: a reviewer who authored the PR keeps it held for the operator"
check 1 "$(grep -c '^| EE | `request-changes` | '"$EE_URL"' |$' "$T/last_body" || true)" "gate: the ee verdict is still shown"
check 1 "$(grep -Fc 'the EE key requested changes and a reviewer is an author of this PR (2am#388)' "$T/last_body" || true)" "gate: the notice covers authorship by either reviewer"
EE=request-changes EE_URL=$EE_URL GATE=same-session tick hold 0
check "COMMENT:ratification-hold;$PARK" "$WRITES" "gate: two keys from one session do not route — held for the operator"
check 1 "$(grep -c 'both keys name one session (2am#378), so Champion does not route it to Doctor' "$T/last_body" || true)" "gate: the notice names the same-session gate"
# An unreadable key status is shown as that, never as "not posted".
EE=unreadable MARKET=unreadable GATE=- tick hold 0
check "COMMENT:ratification-hold;$PARK" "$WRITES" "unreadable keys: the PR is held as today, nothing routed"
check 1 "$(grep -c '^| EE | unreadable | - |$' "$T/last_body" || true)" "unreadable keys: the notice says the ee status is unreadable"
check 1 "$(grep -c 'the key status at this head is unreadable' "$T/last_body" || true)" "unreadable keys: the decision line says so"
# #17032: a daemon older than the handoff prints no key columns. Its `hold`
# and `stands` are no verdict on the keys: it cannot see an ee rejection
# (loom-daemon 0.20.92 answered `stands` for four ticks on one PR),
# so the tick writes nothing and names the stop the step outcome reads.
STALE_OUT="CHAMPION-RATIFICATION-UNREAD pr=$PR"
BARE=1 tick stands 0 - "ratification-hold"
check "" "$WRITES" "stale daemon: a bare 'stands' at a held head writes nothing — no park, no comment"
check true "$SKIP" "stale daemon: the pass still ends (no merge)"
check "$STALE_OUT" "$(grep -Fx "$STALE_OUT" <<<"$OUT")" "stale daemon: the tick names the stop the step outcome reads"
check 1 "$(grep -c 'loom-daemon 0.20.92 (commit bea01cc) predates the ee request-changes handoff' <<<"$OUT" || true)" "stale daemon: the line names this host's daemon"
BARE=1 tick hold 0 - "ratification-hold"
check "" "$WRITES" "stale daemon: a bare 'hold' at a held head writes nothing"
BARE=1 tick hold 0
check "" "$WRITES" "stale daemon: a bare 'hold' at a never-held head posts no notice and no park"
check "$STALE_OUT" "$(grep -Fx "$STALE_OUT" <<<"$OUT")" "stale daemon: a never-held PR names the stop too"
# `none`, `clear` and `release` read no key column: an old daemon's answer stands.
BARE=1 tick none 0
check "" "$WRITES" "old daemon: 'none' stands"; check false "$SKIP" "old daemon: 'none' continues to the other criteria"
BARE=1 tick clear 0 - ""
check "$CLR" "$WRITES" "old daemon: 'clear' stands"
BARE=1 tick release 0 - ""
check "COMMENT:ratification-release-respected;LABEL-:loom:blocked" "$WRITES" "old daemon: a person's 'release' stands"
BARE=1 tick - 3; unset BARE
check "" "$WRITES" "old daemon: exit 3 is still 'defer'"; check true "$SKIP" "old daemon: exit 3 still ends the pass"
EE=request-changes EE_URL=$EE_URL tick - 3
check "" "$WRITES" "defer: an unreadable verb routes nothing (exit 3)"; check true "$SKIP" "defer: still ends the pass"
check 1 "$(grep -c 'key status unreadable' <<<"$OUT" || true)" "defer: the tick names the key status as unreadable"

# Tick 2: the ee key's trusted request-changes lands on the already-held head.
# One edit moves the verdict labels (loom:blocked off: no other hold), one
# comment links the review, no re-park, and the merge pass stops.
DOCTOR_W="LABEL+:loom:changes-requested;LABEL-:loom:pr;LABEL-:loom:blocked;COMMENT:ratification-release-respected"
EE=request-changes EE_URL=$EE_URL tick doctor 0 - "ratification-hold"
check "$DOCTOR_W" "$WRITES" "doctor: one edit adds loom:changes-requested and removes loom:pr and loom:blocked; one comment; no re-park"
check true "$SKIP" "doctor: ends this PR's pass"
check "<!-- champion:ratification-release-respected -->" "$(sed -n 1p "$T/last_body")" "doctor: the routing notice opens with the released marker (every reader ends the episode on it)"
check "<!-- champion:hold-state head=$HEAD_SHA -->" "$(sed -n 2p "$T/last_body")" "doctor: hold-state records this head"
check "<!-- champion:ratification-doctor head=$HEAD_SHA -->" "$(sed -n 3p "$T/last_body")" "doctor: the doctor line keys the routing per head"
check "<!-- loom:verdict-sha sha=$HEAD_SHA verdict=changes-requested -->" "$(sed -n 4p "$T/last_body")" "doctor: the verdict-sha marker lets the staleness guard judge the new verdict"
check 1 "$(grep -c -- "$EE_URL" "$T/last_body" || true)" "doctor: the ee review is linked once"
check 1 "$(grep -c 'Doctor owns the next step' "$T/last_body" || true)" "doctor: the notice says Doctor owns the next step"
check 0 "$(grep -c 'clear the hold' "$T/last_body" || true)" "doctor: no operator release is asked for"
# Tick 3: in Doctor's queue. A repeat tick at this head writes nothing more.
EE=request-changes EE_URL=$EE_URL tick routed 0 - "ratification-hold,ratification-release-respected"
check "" "$WRITES" "routed: a repeat tick at the routed head writes nothing — no duplicate notice, no re-park"
check true "$SKIP" "routed: the pass still stops (nothing merges a head the ee key rejected)"
# A rejection already present on the first tick hands off too: no hold notice.
EE=request-changes EE_URL=$EE_URL tick doctor 0
check "$DOCTOR_W" "$WRITES" "doctor: a rejection present on the first tick hands off — no hold notice, no park"
check 0 "$(grep -c 'champion:ratification-hold -->' "$T/last_body" || true)" "doctor: no hold notice is posted"
# A standing merge-risk or critical-file hold keeps the shared label: Doctor
# fixes the findings under that hold (#11861), which still blocks merge.
EE=request-changes EE_URL=$EE_URL tick doctor 0 - "merge-risk-hold"
check "LABEL+:loom:changes-requested;LABEL-:loom:pr;COMMENT:ratification-release-respected" "$WRITES" "doctor: loom:blocked stays while a merge-risk hold stands"
check 1 "$(grep -c 'left `loom:blocked` on: another Champion hold' "$T/last_body" || true)" "doctor: the notice says the other hold still blocks merge"
check 1 "$(grep -c -- "$EE_URL" "$T/last_body" || true)" "doctor: the ee review is linked under the standing hold too"
EE=request-changes EE_URL=$EE_URL tick doctor 0 - "critical-file-hold"
check "LABEL+:loom:changes-requested;LABEL-:loom:pr;COMMENT:ratification-release-respected" "$WRITES" "doctor: loom:blocked stays while a critical-file hold stands"
# A handoff that cannot finish stays reachable and visible: the hold notice at
# this head (not a bare park record, which classifies as another actor's park
# that Champion skips) plus the park record; the next tick answers `doctor`
# again from the comments actually written, and completes exactly once.
RETRY_W="COMMENT:ratification-hold;$PARK"
EE=request-changes EE_URL=$EE_URL tick doctor 0 - "" fail
check "$RETRY_W" "$WRITES" "doctor: a failed other-holds read routes nothing — the retry notice and park record are written"
check true "$SKIP" "doctor: a failed other-holds read still ends the pass"
check 1 "$(grep -c 'other-holds check is unreadable; kept held, handoff retried next tick' <<<"$OUT" || true)" "doctor: the retry is explained"
check 1 "$(grep -c 'Handoff pending' "$T/last_body" || true)" "doctor: the notice tells the operator the handoff is pending"
EE=request-changes EE_URL=$EE_URL tick doctor 0 - "" silent
check "$RETRY_W" "$WRITES" "doctor: an empty other-holds read routes nothing — retry notice and park record"
# The pending notice written at this head is the next tick's input.
check 1 "$(grep -cx '<!-- champion:ratification-doctor-pending -->' "$T/last_body" || true)" "doctor: the retry notice asks dispatch to redraw Champion"
RETRY_PENDING=true EDIT_FAIL=1 EE=request-changes EE_URL=$EE_URL tick doctor 0 - previous
check "$PARK" "$WRITES" "doctor: a repeated failure with a pending notice only reapplies the park"
EDIT_FAIL=1 EE=request-changes EE_URL=$EE_URL tick doctor 0 - "ratification-hold"
check "$RETRY_W" "$WRITES" "doctor: an ordinary hold needs a pending notice after a failed late handoff"
RETRY_PENDING=true EE=request-changes EE_URL=$EE_URL tick doctor 0 - previous
check "$DOCTOR_W" "$WRITES" "doctor: the next tick, from the notice actually written, completes the handoff once"
EE=request-changes EE_URL=$EE_URL tick doctor 0
check "$DOCTOR_W" "$WRITES" "doctor: a successful retry routes the same head"
# A failed label edit posts no routing comment (it is what makes the handoff
# idempotent) but leaves the retry notice.
EDIT_FAIL=1 EE=request-changes EE_URL=$EE_URL tick doctor 0; unset EDIT_FAIL
check "$RETRY_W" "$WRITES" "doctor: a failed label edit routes nothing — retry notice and park record, no routing comment"
check 1 "$(grep -c 'label edit failed; kept held, handoff retried next tick' <<<"$OUT" || true)" "doctor: the failed edit is reported"
# A routing comment that cannot be posted after the edit restores the labels
# and leaves the retry notice, never a half-moved PR with no routing record.
COMMENT_FAIL=1 EE=request-changes EE_URL=$EE_URL tick doctor 0; unset COMMENT_FAIL
check "LABEL+:loom:changes-requested;LABEL-:loom:pr;LABEL-:loom:blocked;LABEL+:loom:pr;LABEL-:loom:changes-requested;COMMENT:ratification-hold;$PARK" "$WRITES" "doctor: a failed routing comment undoes the edit and leaves the retry notice"
check 1 "$(grep -c 'routing comment failed; verdict labels restored' <<<"$OUT" || true)" "doctor: the failed comment is reported"
# Distinguish a failed first handoff from an existing, trusted Champion hold.
ROLLBACK="LABEL+:loom:changes-requested;LABEL-:loom:pr;LABEL-:loom:blocked;LABEL+:loom:pr;LABEL-:loom:changes-requested"
COMMENT_FAIL=all EE=request-changes tick doctor 0 - ee-rejection
check "$ROLLBACK" "$WRITES" "doctor: a total outage on the first handoff returns the PR to Champion without an ownerless park"
HELD=true COMMENT_FAIL=all EE=request-changes tick doctor 0 - "ratification-hold,ee-rejection"
check "LABEL+:loom:changes-requested;LABEL-:loom:pr;LABEL-:loom:blocked;$PARK;LABEL+:loom:pr;LABEL-:loom:changes-requested" "$WRITES" "doctor: a total outage restores the standing Champion park"
COMMENT_FAIL=all tick hold 0
check "" "$WRITES" "hold: a failed first notice leaves the PR reachable"
REVIEWS=1234 EE=approve MARKET=escalate tick hold 0 - ratification-hold
check "COMMENT:ratification-hold;$PARK" "$WRITES" "hold: a changed review snapshot refreshes the notice"
check "<!-- champion:ratification-reviews 1234 -->" "$(sed -n 3p "$T/last_body")" "hold: the notice records the reviews from the verb's read"
tick stands 0 - ratification-hold
check "$PARK" "$WRITES" "stands: matching review snapshot needs no new notice"
# The head moved after the keys were read: nothing is written.
LIVE_HEAD=fedcba9876543210fedcba9876543210fedcba98 EE=request-changes EE_URL=$EE_URL tick doctor 0; unset LIVE_HEAD
check "" "$WRITES" "doctor: a live head that is not the keys' head writes nothing"
check 1 "$(grep -c 'is not the head the keys were read at' <<<"$OUT" || true)" "doctor: the moved head is reported"
check true "$SKIP" "doctor: a moved head still ends the pass"
LIVE_HEAD=${HEAD_SHA:0:7} EE=request-changes EE_URL=$EE_URL tick doctor 0
check "" "$WRITES" "doctor: a partial live head cannot authorize the handoff"
EE=request-changes EE_URL=$EE_URL tick doctor 0 - "critical-file-hold,untrusted/critical-file-release-respected"
check "LABEL+:loom:changes-requested;LABEL-:loom:pr;COMMENT:ratification-release-respected" "$WRITES" "doctor: an untrusted release keeps the standing critical-file hold"
# A released critical-file hold does not keep the shared label (#16715).
EE=request-changes EE_URL=$EE_URL tick doctor 0 - "critical-file-hold,critical-file-release-respected"
check "$DOCTOR_W" "$WRITES" "doctor: a released critical-file hold no longer keeps loom:blocked"
EE=request-changes EE_URL=$EE_URL tick doctor 0 - "critical-file-hold,critical-file-hold-cleared"
check "$DOCTOR_W" "$WRITES" "doctor: a cleared critical-file hold no longer keeps loom:blocked"
unset EE MARKET EE_URL MARKET_URL GATE

echo "--- a failed verb fails closed ---"
# #17032: an action this tick does not know ends the pass. The v0.20.92 tick
# met `doctor` from a newer verb, matched no branch and kept SKIP unset.
tick future 0;  check "" "$WRITES" "unknown action: no writes"; check true "$SKIP" "unknown action: ends the pass, never the merge path"
check 1 "$(grep -c 'answered action=future, which this tick does not know' <<<"$OUT" || true)" "unknown action: the tick names what it could not read"
tick - 3;  check "" "$WRITES" "exit 3: no writes";  check true "$SKIP" "exit 3: no merge this pass"
tick - 0;  check "" "$WRITES" "empty stdout: no writes"; check true "$SKIP" "empty stdout: no merge this pass"
tick - 2;  check "" "$WRITES" "exit 2 (old daemon): no writes"; check false "$SKIP" "exit 2: merge-pr.sh still refuses a held PR"

echo "--- the hold is never waivable ---"
tick_src=$(cat "$T/tick.sh")
check 0 "$(grep -c 'standing_auth\|standingAuthorization\|auto-merge-ok' <<<"$tick_src" || true)" "the tick never consults a standing authorization or the auto-merge-ok override"
check 1 "$(grep -c 'standing_auth_eval' "$HOLD_MD" | awk '$1>=1{print 1}')" "the prompt states standing_auth_eval is not consulted"
# #14833: `stands` is same-head only — a moved head re-arms with a fresh notice
# recording the new head (pinned in ratification/tests.rs::decide), so the
# hold-state marker --release-hold reads never goes stale while the hold stands.
check 1 "$(grep -c 'At any other head the verb answers .hold.' "$HOLD_MD" | awk '$1>=1{print 1}')" "the prompt states stands is same-head only (#14833)"
check 1 "$(grep -c '### `ratification`: Ratification Hold' "$MERGE_MD")" "champion-pr-merge.md wires the hold in as ratification"
check 1 "$(grep -c 'champion-ratification-hold.md' "$MERGE_MD" | awk '$1>=1{print 1}')" "champion-pr-merge.md points at the hold prompt"
# #17032: the verb answers `doctor` only to a tick that carries this line; a
# tick without it has no branch for `doctor` and would run on toward the merge.
check 1 "$(grep -Fxc '<!-- loom:capability ratification-doctor-handoff -->' "$HOLD_MD" || true)" "the tick declares the handoff capability the verb reads before answering doctor"
# merge-risk/critical-files run standing_auth_eval before ratification; it sits after critical-files and before mergeable.
a=$(grep -n '^### `critical-files`: Critical File' "$MERGE_MD" | cut -d: -f1); b=$(grep -n '^### `ratification`: Ratification' "$MERGE_MD" | cut -d: -f1); c=$(grep -n '^### `mergeable`: Merge Conflict' "$MERGE_MD" | cut -d: -f1)
check yes "$([[ -n "$a" && "$a" -lt "$b" && "$b" -lt "$c" ]] && echo yes || echo no)" "ratification sits between critical-files and mergeable"

echo
echo "$((TESTS_RUN - TESTS_FAILED))/$TESTS_RUN passed"
[[ "$TESTS_FAILED" -eq 0 ]]
