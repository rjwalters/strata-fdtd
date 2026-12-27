#!/usr/bin/env bash
# test-champion-epic-child-discovery.sh - Regression test for issue #10935
#
# THE FAILURE MODE THIS GUARDS AGAINST
#
# Champion's "epic looks complete, close?" check sized an epic from
# discover_epic_children, which (1) never read the `<!-- loom:parent #N -->`
# marker or the epic's park record, (2) turned a failed read into "no children"
# (`|| echo '[]'`), and (3) cut the task list at 40 refs silently. An open child
# was missed (sky130-sar-adc#23 / #103) and the epic was escalated with a bare
# loom:operator. This extracts the real function from champion-common.md and
# runs it against a stubbed `gh`.
#
# Hermetic: no forge/network.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [[ -d "$REPO_ROOT/.claude/commands/loom" ]]; then
    ROLE_DIR="$REPO_ROOT/.claude/commands/loom"
else
    ROLE_DIR="$REPO_ROOT/defaults/.claude/commands/loom"
fi
COMMON="$ROLE_DIR/champion-common.md"
EPIC="$ROLE_DIR/champion-epic.md"

RED='\033[0;31m'; GREEN='\033[0;32m'; NC='\033[0m'
TESTS_RUN=0; TESTS_FAILED=0
pass() { TESTS_RUN=$((TESTS_RUN + 1)); echo -e "  ${GREEN}PASS${NC}: $1"; }
fail() { TESTS_RUN=$((TESTS_RUN + 1)); TESTS_FAILED=$((TESTS_FAILED + 1)); echo -e "  ${RED}FAIL${NC}: $1"; }
eq() { if [[ "$2" == "$3" ]]; then pass "$1"; else fail "$1 (got '$2', want '$3')"; fi; }
check() { if grep -qF -- "$3" "$2"; then pass "$1"; else fail "$1 (missing: $3)"; fi; }

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# Pull the function body out of the first bash block that defines it.
awk '/^discover_epic_children\(\) \{/{f=1} f{print} f&&/^\}/{exit}' "$COMMON" > "$TMP/fn.sh"
[[ -s "$TMP/fn.sh" ]] || { echo "FAIL: discover_epic_children not found in $COMMON"; exit 1; }

# Stub gh. Scenario knobs (env): FAIL_LIST=1 (issue list fails), FAIL_VIEW=<n>
# (view of that issue fails), BIG_TASKLIST=1 (epic body has 120 task refs),
# BIG_PAGE=1 (full 500-row loom:epic-phase page), PHASE_FIXTURE=<json file>
# (`loom:epic-phase` rows [{number,state,body,title,labels}], served the way gh
# serves a real list: --label keeps only rows carrying that label, --json
# projects only the requested fields), WEAK_FIXTURE=<json file> (rows the
# `Epic #23` search may return, served the way GitHub's `in:` qualifier narrows
# a search: a row matches when its title or its body names the epic, whichever
# of the two the query asks for), EMPTY_CONTAINMENT=1 (epic body has no
# task-list/park refs and no parent-marker children), VERIFY_STATE_STUB=<state>
# (the verification-child search returns one marker-carrying child whose jq-mapped
# state is that word: open | completed | not-planned), GH_CALL_LOG=<file> (one
# line per call), GH_WRITE_LOG=<file> (records write invocations such as
# `issue close`).
cat > "$TMP/gh" <<'STUB'
#!/usr/bin/env bash
args="$*"
[[ -n "${GH_CALL_LOG:-}" ]] && echo "$1" >> "$GH_CALL_LOG"
jqexpr=""; prev=""
for a in "$@"; do [[ "$prev" == "--jq" ]] && jqexpr="$a"; prev="$a"; done
emit() { if [[ -n "$jqexpr" ]]; then printf '%s' "$1" | jq -rc "$jqexpr"; else printf '%s' "$1"; fi; }
case "$1 $2" in
  "api repos/o/r/issues/23/sub_issues") echo "gh: Not Found (HTTP 404)" >&2; exit 1 ;;
  "issue close")
    [[ -n "${GH_WRITE_LOG:-}" ]] && echo "gh issue close $3" >> "$GH_WRITE_LOG"
    exit 0 ;;
  "issue list")
    [[ -n "${FAIL_LIST:-}" ]] && { echo "rate limited" >&2; exit 1; }
    label=""; fields=""; prev=""
    for a in "$@"; do
      [[ "$a" == --label=* ]] && label="${a#--label=}"
      [[ "$prev" == "--json" ]] && fields="$a"
      prev="$a"
    done
    if [[ -n "${VERIFY_STATE_STUB:-}" && "$args" == *champion:epic-verification-child:* ]]; then
      # One marker-carrying verification child; the block's own jq maps its state.
      st=COMPLETED; state=CLOSED
      case "$VERIFY_STATE_STUB" in open) state=OPEN ;; not-planned) st=NOT_PLANNED ;; esac
      emit "[{\"number\":77,\"state\":\"$state\",\"stateReason\":\"$st\",\"body\":\"<!-- champion:epic-verification-child:23 -->\",\"createdAt\":\"2026-10-01T00:00:00Z\"}]"
    else
    case "$args" in
      *'loom:epic-phase'*)
        if [[ -n "${BIG_PAGE:-}" ]]; then   # full 500-row page; only the LAST row carries the marker
          emit "$(jq -nc '[range(499) | {number: (1000 + .), state: "CLOSED", body: "unrelated"}]
            + [{number: 9999, state: "OPEN", body: "<!-- loom:epic:23:phase:1 -->"}]')"
        elif [[ -n "${PHASE_FIXTURE:-}" ]]; then
          emit "$(jq -c --arg l "$label" --arg f "$fields" '
            [.[] | select($l == "" or (.labels | index($l)))
              | with_entries(select(.key as $k | ($f | split(",") | index($k)) != null))]' "$PHASE_FIXTURE")"
        else emit '[]'; fi ;;
      *'Epic #23'*)
        if [[ -n "${BIG_PAGE_D:-}" ]]; then emit "$(jq -nc '[range(200) | {number: (2000 + .), state: "CLOSED"}]')"
        elif [[ -n "${WEAK_FIXTURE:-}" ]]; then   # GitHub's `in:title,body` is a union; the epic number is a whole token, so #230 never matches #23
          scope=body; [[ " $args " == *' in:title'* ]] && scope="title,body"
          emit "$(jq -c --arg s "$scope" --arg f "$fields" '
            [.[] | select(
                ((($s | split(",") | index("title")) != null) and ((.title // "") | test("Epic #23([^0-9]|$)"))) or
                ((($s | split(",") | index("body"))  != null) and ((.body  // "") | test("Epic #23([^0-9]|$)"))))
              | with_entries(select(.key as $k | ($f | split(",") | index($k)) != null))]' "$WEAK_FIXTURE")"
        else emit '[]'; fi ;;
      *'loom:parent #23'*)
        if [[ -n "${EMPTY_CONTAINMENT:-}" ]]; then emit '[]'
        else emit '[{"number":103,"state":"OPEN","body":"x\n<!-- loom:parent #23 -->"},{"number":104,"state":"OPEN","body":"<!-- loom:parent #230 -->"}]'; fi ;;
      *) emit '[]' ;;
    esac
    fi ;;
  "issue view")
    n="$3"
    if [[ "$n" == "23" ]]; then
      if [[ -n "${BIG_TASKLIST:-}" ]]; then
        body=""; for i in $(seq 200 320); do body="$body- [x] #$i\n"; done
        emit "{\"body\":\"$body\"}"
      elif [[ -n "${EMPTY_CONTAINMENT:-}" ]]; then
        emit '{"body":"Epic overview without task list or park record"}'
      else
        emit '{"body":"- [x] #24\n<!-- loom:park Blocked by: #50 by=curator at=2026-10-01T00:00:00Z -->\n| item | #99 |"}'
      fi
    else
      [[ "${FAIL_VIEW:-}" == "$n" ]] && { echo "boom" >&2; exit 1; }
      printf '%s' 'CLOSED'
    fi ;;
esac
STUB
chmod +x "$TMP/gh"

run() { # run <env assignments...> -> prints "open closed complete sources"
    env PATH="$TMP:$PATH" "$@" bash -c '
        source "$1"; discover_epic_children o/r 23
        echo "$EPIC_CHILD_STRONG_OPEN $EPIC_CHILD_STRONG_CLOSED $EPIC_CHILD_DISCOVERY_COMPLETE $EPIC_CHILD_SOURCES"
    ' _ "$TMP/fn.sh" 2>/dev/null
}

echo "Test 1: parent-marker child and park-record child are strong"
out="$(run X=1)"
read -r open closed complete srcs <<<"$out"
eq "open parent-marker child #103 counted (not #104 of epic #230)" "$open" "1"
eq "task-list #24 + park-record #50 counted closed" "$closed" "2"
eq "discovery complete" "$complete" "yes"
[[ "$srcs" == *parent-marker* ]] && pass "parent-marker listed as source" || fail "parent-marker not in sources ($srcs)"
[[ "$out" != *99* ]] && pass "table-cell #99 not promoted" || fail "table-cell ref promoted"

echo "Test 2: failed reads are not 'no children'"
read -r _ _ complete _ <<<"$(run FAIL_LIST=1)"
eq "failed issue-list read marks discovery incomplete" "$complete" "no"
read -r _ closed complete _ <<<"$(run FAIL_VIEW=24)"
eq "failed per-ref read marks discovery incomplete" "$complete" "no"

echo "Test 3: long task list is not truncated silently"
read -r _ _ complete _ <<<"$(run BIG_TASKLIST=1)"
eq ">100 task refs marks discovery incomplete" "$complete" "no"

echo "Test 3b: a full raw page trips the flag even when the marker filter leaves few rows"
read -r _ _ complete _ <<<"$(run BIG_PAGE=1)"
eq "full phase-marker page marks discovery incomplete" "$complete" "no"
read -r _ _ complete _ <<<"$(run BIG_PAGE_D=1)"
eq "full weak-reference page marks discovery incomplete" "$complete" "no"
read -r open _ complete _ <<<"$(run BIG_PAGE=1)"
eq "rows with no title key do not abort the marker filter (#9999 open, with parent-marker #103)" "$open" "2"

echo "Test 4: role docs wire the flag and the new routes"
check "0a refuses a completion candidate on incomplete discovery" "$EPIC" 'EPIC_CHILD_DISCOVERY_COMPLETE=no'
check "0c files a verification child under the epic" "$EPIC" 'create-issue.sh --parent "$EPIC_NUMBER" --label loom:triage'
check "0c routes judgement calls through operator-decision" "$EPIC" 'loom-daemon operator-decision apply "$EPIC_NUMBER"'
if grep -qF 'gh issue edit "$EPIC_NUMBER" --add-label "loom:operator"' "$EPIC"; then
    fail "0c still adds a bare loom:operator"
else pass "0c no longer adds a bare loom:operator"; fi
if grep -F "head -40" "$COMMON" | grep -vq '^\s*#'; then fail "silent head -40 cap remains"; else pass "no silent head -40 cap"; fi
check "0c assigns RESIDUE_KIND explicitly" "$EPIC" 'RESIDUE_KIND=judgement'
check "0c reads the verification child outcome" "$EPIC" 'VERIFY_STATE=$(gh issue list'
check "0c builds the decision JSON with jq --arg" "$EPIC" 'jq -n --arg n "$EPIC_NUMBER"'
check "0d table documents the new rows" "$EPIC" 'sky130-sar-adc#23 shape'
check "0d: an open child identified by title falls through Step 0.5 like a marker child" "$EPIC" 'carrying a phase marker or an `[Epic #N] Phase M` title'

echo "Test 5: an anchored \"[Epic #N] Phase M\" title identifies a phase child too (#15856)"
# Baseline (Test 1) is open=1 / closed=2: parent-marker #103, task-list #24 and
# park-record #50. `one` serves a single loom:epic-phase row through the stub
# and prints what that row ADDS: "<open> <closed>".
one() {
    printf '[%s]' "$1" > "$TMP/one.json"
    run PHASE_FIXTURE="$TMP/one.json" | { read -r open closed _; echo "$((open - 1)) $((closed - 2))"; }
}
eq "title-only child, closed, is strong-closed" \
   "$(one '{"number":300,"state":"CLOSED","title":"[Epic #23] Phase 1: alpha","body":"Part of #23 (Phase 1)","labels":["loom:epic-phase"]}')" "0 1"
eq "title-only child, open, is strong-open" \
   "$(one '{"number":301,"state":"OPEN","title":"[Epic #23] Phase 2: beta","body":"","labels":["loom:epic-phase"]}')" "1 0"
eq "a child with BOTH the title and the marker counts once" \
   "$(one '{"number":302,"state":"CLOSED","title":"[Epic #23] Phase 1: gamma","body":"<!-- loom:epic:23:phase:1 -->","labels":["loom:epic-phase"]}')" "0 1"
eq "a marker-only child is still counted" \
   "$(one '{"number":303,"state":"CLOSED","title":"no phase in this title","body":"<!-- loom:epic:23:phase:1 -->","labels":["loom:epic-phase"]}')" "0 1"
eq "the phase number is not scoped here: Phase 10 is a child of epic #23" \
   "$(one '{"number":307,"state":"CLOSED","title":"[Epic #23] Phase 10: ten","body":"","labels":["loom:epic-phase"]}')" "0 1"
eq "a longer parent number (#230) is not epic #23" \
   "$(one '{"number":304,"state":"CLOSED","title":"[Epic #230] Phase 1: other parent","body":"","labels":["loom:epic-phase"]}')" "0 0"
eq "a shorter parent number (#2) is not epic #23" \
   "$(one '{"number":305,"state":"CLOSED","title":"[Epic #2] Phase 1: prefix","body":"","labels":["loom:epic-phase"]}')" "0 0"
eq "a prose mention that is not at the title start" \
   "$(one '{"number":306,"state":"CLOSED","title":"Follow-up to [Epic #23] Phase 1","body":"","labels":["loom:epic-phase"]}')" "0 0"
eq "a title match WITHOUT the loom:epic-phase label" \
   "$(one '{"number":308,"state":"CLOSED","title":"[Epic #23] Phase 1: unlabeled","body":"","labels":["loom:triage"]}')" "0 0"
eq "a letter phase (B) stays marker-only" \
   "$(one '{"number":309,"state":"CLOSED","title":"[Epic #23] Phase B: letter","body":"","labels":["loom:epic-phase"]}')" "0 0"
eq "a letter-suffixed phase (1A) is not a digits-only phase" \
   "$(one '{"number":310,"state":"CLOSED","title":"[Epic #23] Phase 1A: suffix","body":"","labels":["loom:epic-phase"]}')" "0 0"
eq "no space between Phase and the number" \
   "$(one '{"number":311,"state":"CLOSED","title":"[Epic #23] Phase1: nospace","body":"","labels":["loom:epic-phase"]}')" "0 0"
eq "the prefix on a title's second line" \
   "$(one '{"number":312,"state":"CLOSED","title":"retitle:\n[Epic #23] Phase 1","body":"","labels":["loom:epic-phase"]}')" "0 0"
eq "a leading space before the prefix (the title form is exact, not trimmed)" \
   "$(one '{"number":313,"state":"CLOSED","title":" [Epic #23] Phase 1: leading space","body":"","labels":["loom:epic-phase"]}')" "0 0"

cat > "$TMP/phase.json" <<'FX'
[
 {"number":300,"state":"CLOSED","title":"[Epic #23] Phase 1: alpha","body":"Part of #23 (Phase 1)","labels":["loom:epic-phase"]},
 {"number":301,"state":"OPEN","title":"[Epic #23] Phase 2: beta","body":"","labels":["loom:epic-phase"]},
 {"number":302,"state":"CLOSED","title":"[Epic #23] Phase 1: gamma","body":"<!-- loom:epic:23:phase:1 -->","labels":["loom:epic-phase"]},
 {"number":303,"state":"CLOSED","title":"no phase in this title","body":"<!-- loom:epic:23:phase:1 -->","labels":["loom:epic-phase"]},
 {"number":304,"state":"CLOSED","title":"[Epic #230] Phase 1: other parent","body":"","labels":["loom:epic-phase"]},
 {"number":308,"state":"CLOSED","title":"[Epic #23] Phase 1: unlabeled","body":"","labels":["loom:triage"]}
]
FX
: > "$TMP/calls-baseline"; read -r b_open b_closed _ <<<"$(run GH_CALL_LOG="$TMP/calls-baseline")"
: > "$TMP/calls-title"; read -r open closed complete srcs <<<"$(run PHASE_FIXTURE="$TMP/phase.json" GH_CALL_LOG="$TMP/calls-title")"
eq "open: baseline + title-only #301" "$open" "$((b_open + 1))"
eq "closed: baseline + #300 (title), #302 (title + marker, once), #303 (marker)" "$closed" "$((b_closed + 3))"
eq "title matching leaves discovery complete" "$complete" "yes"
[[ "$srcs" == *phase-marker* ]] && pass "source (a) still reports as phase-marker, the token champion-epic-standdown.md carves out on" || fail "phase-marker missing from sources ($srcs)"
eq "title matching adds no API call" "$(grep -c . "$TMP/calls-title")" "$(grep -c . "$TMP/calls-baseline")"

echo "Test 6: an unlabelled \"[Epic #N] Phase M\" child is a weak reference, never a strong one (#15861)"
# Source (a) is a `loom:epic-phase` listing, so a titled child without the label
# can only be reached through source (d)'s search. The fixture mirrors
# kicad-tools#6441's three unlabelled titled children (#7856 open, #6836 and
# #6837 closed) with bodies that do not name the epic — the shape neither
# source (a) nor a body search can see. #24 is a strong child the search
# returns too; it must not be counted a second time.
run_weak() { # run_weak <env assignments...> -> "weak_open weak_closed strong_open strong_closed complete sources|weak_open_nums"
    env PATH="$TMP:$PATH" "$@" bash -c '
        source "$1"; discover_epic_children o/r 23
        printf "%s %s %s %s %s %s|%s\n" \
            "$EPIC_CHILD_WEAK_OPEN" "$EPIC_CHILD_WEAK_CLOSED" \
            "$EPIC_CHILD_STRONG_OPEN" "$EPIC_CHILD_STRONG_CLOSED" \
            "$EPIC_CHILD_DISCOVERY_COMPLETE" "$EPIC_CHILD_SOURCES" \
            "$EPIC_CHILD_WEAK_OPEN_NUMS"
    ' _ "$TMP/fn.sh" 2>/dev/null
}
cat > "$TMP/unlabeled.json" <<'FX'
[
  {"number":400,"state":"OPEN","title":"[Epic #23] Phase 5 measurement: coupled-trunk retention","body":"","labels":["loom:triage"]},
  {"number":401,"state":"CLOSED","title":"[Epic #23] Phase 2b: dual-row USB-C end","body":"","labels":[]},
  {"number":402,"state":"CLOSED","title":"[Epic #23] Phase 2c: extract engine-free package","body":"","labels":[]},
  {"number":24,"state":"CLOSED","title":"task-list child","body":"Part of Epic #23","labels":[]}
]
FX
out_weak="$(run_weak WEAK_FIXTURE="$TMP/unlabeled.json")"
read -r wopen wclosed sopen sclosed complete srcs <<<"${out_weak%%|*}"
wnums="${out_weak#*|}"
eq "unlabelled titled child, open: weak-open" "$wopen" "1"
eq "unlabelled titled children, closed: weak-closed" "$wclosed" "2"
eq "open weak reference numbers exported" "$wnums" "#400"
eq "strong-open unchanged (an unlabelled title is not containment)" "$sopen" "1"
eq "strong-closed unchanged (the searched task-list child #24 is not double-counted)" "$sclosed" "2"
eq "finding an unlabelled titled child leaves discovery complete" "$complete" "yes"
[[ "$srcs" == *prose-reference* ]] && pass "listed under prose-reference" || fail "prose-reference missing from sources ($srcs)"
check "source (d) searches titles as well as bodies" "$COMMON" 'Epic #$num\" in:title,body'
check "0a: a completion candidate needs WEAK_OPEN == 0" "$EPIC" '`STRONG_CLOSED > 0` and `WEAK_OPEN == 0` (discovery complete)'
check "0a: any open weak reference with STRONG_OPEN == 0 routes to the operator ask" "$EPIC" '`STRONG_OPEN == 0` and `WEAK_OPEN > 0`'
check "0c: the autonomous close requires WEAK_OPEN == 0" "$EPIC" '`STRONG_CLOSED > 0` and `WEAK_OPEN == 0` (0a'"'"'s completion candidate'
check "0d: phase-progression title-only row requires loom:epic-phase" "$EPIC" 'One `loom:epic-phase` child still open, **carrying a phase marker or an `[Epic #N] Phase M` title**'
read -r _ _ _ _ complete _ <<<"$(run_weak WEAK_FIXTURE="$TMP/unlabeled.json" BIG_PAGE_D=1)"
eq "a full weak page still marks discovery incomplete" "$complete" "no"

echo "Test 7: Step 0a routing and Step 0c executable action enforce WEAK_OPEN (#15861)"
# Extract the real Step 0a routing block and Step 0c block (`VERIFY_MARKER=`
# through its final `fi`) directly from champion-epic.md and execute them with
# stubbed writes — never trust prose alone.
awk '/^# Step 0a routing/{f=1} f&&/^```$/{exit} f{print}' "$EPIC" > "$TMP/step0a.sh"
[[ -s "$TMP/step0a.sh" ]] || { echo "FAIL: Step 0a routing block not found in $EPIC"; exit 1; }
awk '/^VERIFY_MARKER="/{f=1} f&&/^```$/{exit} f{print}' "$EPIC" > "$TMP/step0c.sh"
[[ -s "$TMP/step0c.sh" ]] || { echo "FAIL: Step 0c block not found in $EPIC"; exit 1; }
if bash -n "$TMP/step0a.sh" && bash -n "$TMP/step0c.sh"; then
    pass "extracted Step 0a and Step 0c shell blocks pass bash -n"
else
    fail "extracted Step 0a or Step 0c shell block failed bash -n"
fi

# Stub loom-daemon, post-comment.sh, and create-issue.sh in an isolated workdir.
mkdir -p "$TMP/work/.loom/scripts"
cat > "$TMP/loom-daemon" <<'STUB'
#!/usr/bin/env bash
if [[ "$1" == "operator-decision" && "$2" == "apply" ]]; then
  echo "loom-daemon operator-decision apply $3" >> "$GH_WRITE_LOG"
  prev=""
  for a in "$@"; do
    if [[ "$prev" == "--input" && -n "${DECISION_CAPTURE:-}" ]]; then
      cp "$a" "$DECISION_CAPTURE"
    fi
    prev="$a"
  done
  exit 0
fi
echo "loom-daemon $*" >> "$GH_WRITE_LOG"
exit 0
STUB
chmod +x "$TMP/loom-daemon"
cat > "$TMP/work/.loom/scripts/post-comment.sh" <<'STUB'
#!/usr/bin/env bash
echo "post-comment.sh $1" >> "$GH_WRITE_LOG"
[[ -n "${COMMENT_CAPTURE:-}" ]] && printf '%s\n' "$*" > "$COMMENT_CAPTURE"
exit 0
STUB
chmod +x "$TMP/work/.loom/scripts/post-comment.sh"
cat > "$TMP/work/.loom/scripts/create-issue.sh" <<'STUB'
#!/usr/bin/env bash
echo "create-issue.sh $*" >> "$GH_WRITE_LOG"
exit 0
STUB
chmod +x "$TMP/work/.loom/scripts/create-issue.sh"

run_step0a() { # run_step0a <env assignments...> -> prints STEP0A_OUTCOME
    env PATH="$TMP:$PATH" "$@" bash -c '
        source "$1"; discover_epic_children o/r 23
        source "$2"
        echo "$STEP0A_OUTCOME"
    ' _ "$TMP/fn.sh" "$TMP/step0a.sh" 2>/dev/null
}

cat > "$TMP/only-weak-open.json" <<'FX'
[
  {"number":400,"state":"OPEN","title":"[Epic #23] Phase 5 measurement","body":"","labels":[]}
]
FX
cat > "$TMP/weak-open-and-closed.json" <<'FX'
[
  {"number":400,"state":"OPEN","title":"[Epic #23] Phase 5 measurement","body":"","labels":[]},
  {"number":401,"state":"CLOSED","title":"[Epic #23] Phase 2b","body":"","labels":[]}
]
FX
cat > "$TMP/weak-closed-only.json" <<'FX'
[
  {"number":401,"state":"CLOSED","title":"[Epic #23] Phase 2b","body":"","labels":[]}
]
FX
cat > "$TMP/seven-closed-strong.json" <<'FX'
[
  {"number":301,"state":"CLOSED","title":"[Epic #23] Phase 1","body":"","labels":["loom:epic-phase"]},
  {"number":302,"state":"CLOSED","title":"[Epic #23] Phase 2","body":"","labels":["loom:epic-phase"]},
  {"number":303,"state":"CLOSED","title":"[Epic #23] Phase 3","body":"","labels":["loom:epic-phase"]},
  {"number":304,"state":"CLOSED","title":"[Epic #23] Phase 4","body":"","labels":["loom:epic-phase"]},
  {"number":305,"state":"CLOSED","title":"[Epic #23] Phase 5","body":"","labels":["loom:epic-phase"]},
  {"number":306,"state":"CLOSED","title":"[Epic #23] Phase 6","body":"","labels":["loom:epic-phase"]},
  {"number":307,"state":"CLOSED","title":"[Epic #23] Phase 7","body":"","labels":["loom:epic-phase"]}
]
FX

eq "0a: all-zero (no strong, no weak) stays undecomposed" \
    "$(run_step0a EMPTY_CONTAINMENT=1)" "undecomposed"
eq "0a: empty containment + one open unlabelled title match -> downgraded-weak-open" \
    "$(run_step0a EMPTY_CONTAINMENT=1 WEAK_FIXTURE="$TMP/only-weak-open.json")" "downgraded-weak-open"
eq "0a: empty containment + one open + one closed weak reference -> downgraded-weak-open" \
    "$(run_step0a EMPTY_CONTAINMENT=1 WEAK_FIXTURE="$TMP/weak-open-and-closed.json")" "downgraded-weak-open"
eq "0a: empty containment + closed weak only -> low-confidence-weak-closed" \
    "$(run_step0a EMPTY_CONTAINMENT=1 WEAK_FIXTURE="$TMP/weak-closed-only.json")" "low-confidence-weak-closed"
eq "0a: 7 closed containment + 1 open weak -> downgraded-weak-open" \
    "$(run_step0a EMPTY_CONTAINMENT=1 PHASE_FIXTURE="$TMP/seven-closed-strong.json" WEAK_FIXTURE="$TMP/only-weak-open.json")" "downgraded-weak-open"
eq "0a: 7 closed containment + 0 open weak -> completion-candidate" \
    "$(run_step0a EMPTY_CONTAINMENT=1 PHASE_FIXTURE="$TMP/seven-closed-strong.json" WEAK_FIXTURE="$TMP/weak-closed-only.json")" "completion-candidate"
eq "0a: incomplete discovery -> incomplete" \
    "$(run_step0a EMPTY_CONTAINMENT=1 PHASE_FIXTURE="$TMP/seven-closed-strong.json" BIG_PAGE_D=1)" "incomplete"

run_step0c() { # run_step0c <case-name> <env assignments...>
    local cname="$1"; shift
    : > "$TMP/writes-$cname.log"
    rm -f "$TMP/decision-$cname.json" "$TMP/comment-$cname.txt"
    (
        cd "$TMP/work" || exit 1
        env PATH="$TMP:$PATH" \
            GH_WRITE_LOG="$TMP/writes-$cname.log" \
            DECISION_CAPTURE="$TMP/decision-$cname.json" \
            COMMENT_CAPTURE="$TMP/comment-$cname.txt" \
            OUTCOME_FILE="$TMP/outcome-$cname.txt" \
            "$@" bash -c '
                EPIC_NUMBER=23
                EPIC_JSON='\''{"body":"","comments":[]}'\''
                MISSING="${MISSING:-}"
                UNCERTAINTY="${UNCERTAINTY:-}"
                source "$1"
                discover_epic_children o/r 23
                # 0a routes, 0c enforces, in ONE shell — the order
                # champion-epic.md runs them. SKIP_STEP0A=1 models a 0c run in
                # a shell where the 0a block never ran (#15887).
                if [[ "${SKIP_STEP0A:-}" == "1" ]]; then unset STEP0A_OUTCOME; else source "$3"; fi
                printf "%s" "${STEP0A_OUTCOME:-<unset>}" > "$OUTCOME_FILE"
                source "$2"
            ' _ "$TMP/fn.sh" "$TMP/step0c.sh" "$TMP/step0a.sh"
    )
}

# Case A: 7 closed containment children + 1 open weak reference (#400).
run_step0c seven-closed-one-weak-open \
    EMPTY_CONTAINMENT=1 \
    PHASE_FIXTURE="$TMP/seven-closed-strong.json" \
    WEAK_FIXTURE="$TMP/only-weak-open.json"
if grep -qF "gh issue close" "$TMP/writes-seven-closed-one-weak-open.log"; then
    fail "0c (7 closed strong + open weak #400): must NOT call gh issue close"
else
    pass "0c (7 closed strong + open weak #400): did not call gh issue close"
fi
check "0c (7 closed strong + open weak #400): invoked operator-decision apply" \
    "$TMP/writes-seven-closed-one-weak-open.log" "loom-daemon operator-decision apply 23"
check "0c (7 closed strong + open weak #400): decision JSON names #400" \
    "$TMP/decision-seven-closed-one-weak-open.json" "#400"
eq "0c (7 closed strong + open weak #400): recommends keeping open (b)" \
    "$(jq -r '.recommended' "$TMP/decision-seven-closed-one-weak-open.json")" "b"
check "0c (7 closed strong + open weak #400): posted completion-ask marker comment" \
    "$TMP/comment-seven-closed-one-weak-open.txt" "<!-- champion:epic-completion-ask -->"

# Case B: empty containment + 1 open unlabelled title match (#400) as only child.
run_step0c only-weak-open \
    EMPTY_CONTAINMENT=1 \
    WEAK_FIXTURE="$TMP/only-weak-open.json"
if grep -qF "gh issue close" "$TMP/writes-only-weak-open.log"; then
    fail "0c (only open weak #400): must NOT call gh issue close"
else
    pass "0c (only open weak #400): did not call gh issue close"
fi
check "0c (only open weak #400): invoked operator-decision apply" \
    "$TMP/writes-only-weak-open.log" "loom-daemon operator-decision apply 23"
check "0c (only open weak #400): decision JSON names #400" \
    "$TMP/decision-only-weak-open.json" "#400"
eq "0c (only open weak #400): recommends keeping open (b)" \
    "$(jq -r '.recommended' "$TMP/decision-only-weak-open.json")" "b"

# Case C: empty containment + 1 open (#400) + 1 closed (#401) weak reference.
run_step0c weak-open-and-closed \
    EMPTY_CONTAINMENT=1 \
    WEAK_FIXTURE="$TMP/weak-open-and-closed.json"
if grep -qF "gh issue close" "$TMP/writes-weak-open-and-closed.log"; then
    fail "0c (open #400 + closed #401 weak): must NOT call gh issue close"
else
    pass "0c (open #400 + closed #401 weak): did not call gh issue close"
fi
check "0c (open #400 + closed #401 weak): invoked operator-decision apply" \
    "$TMP/writes-weak-open-and-closed.log" "loom-daemon operator-decision apply 23"
check "0c (open #400 + closed #401 weak): decision JSON names #400" \
    "$TMP/decision-weak-open-and-closed.json" "#400"

# Case D: control — 7 closed containment children + 0 open weak -> closes directly.
run_step0c genuine-complete \
    EMPTY_CONTAINMENT=1 \
    PHASE_FIXTURE="$TMP/seven-closed-strong.json" \
    WEAK_FIXTURE="$TMP/weak-closed-only.json"
check "0c (control: 7 closed strong, 0 open weak): calls gh issue close 23" \
    "$TMP/writes-genuine-complete.log" "gh issue close 23"
if grep -qF "operator-decision" "$TMP/writes-genuine-complete.log"; then
    fail "0c (control: genuine complete): must NOT call operator-decision apply"
else
    pass "0c (control: genuine complete): did not call operator-decision apply"
fi
if grep -qF "create-issue.sh" "$TMP/writes-genuine-complete.log"; then
    fail "0c (control: genuine complete): must NOT file a verification child"
else
    pass "0c (control: genuine complete): did not file a verification child"
fi

# Case D1: Case D's shape with one deliverable absent from the default branch
# (#15896). 0c files a verification child whose body names the path — the
# leading space is the one 0b's loop accumulates — and neither closes nor asks.
run_step0c missing-path-named \
    EMPTY_CONTAINMENT=1 \
    PHASE_FIXTURE="$TMP/seven-closed-strong.json" \
    WEAK_FIXTURE="$TMP/weak-closed-only.json" \
    DEFAULT_BRANCH=main \
    MISSING=" x/y.spice"
check "0c (missing path): files the verification child under the epic" \
    "$TMP/writes-missing-path-named.log" 'create-issue.sh --parent 23 --label loom:triage'
check "0c (missing path): child body carries the verification marker" \
    "$TMP/writes-missing-path-named.log" "<!-- champion:epic-verification-child:23 -->"
check "0c (missing path): child body names the path" \
    "$TMP/writes-missing-path-named.log" "x/y.spice"
check "0c (missing path): child body names the ref that was checked" \
    "$TMP/writes-missing-path-named.log" "origin/main"
if grep -qE "gh issue close|operator-decision" "$TMP/writes-missing-path-named.log"; then
    fail "0c (missing path): must neither close nor ask"
else
    pass "0c (missing path): neither closed nor asked"
fi

# Case D2: a hand-set $UNCERTAINTY (a verification the epic body states) with a
# non-empty $MISSING — the hand-set text is kept, and the path is named with it.
run_step0c preset-uncertainty-kept \
    EMPTY_CONTAINMENT=1 \
    PHASE_FIXTURE="$TMP/seven-closed-strong.json" \
    WEAK_FIXTURE="$TMP/weak-closed-only.json" \
    DEFAULT_BRANCH=main \
    MISSING=" x/y.spice" \
    UNCERTAINTY="the epic body states: confirm the LVS run"
check "0c (pre-set UNCERTAINTY + missing path): hand-set text is preserved" \
    "$TMP/writes-preset-uncertainty-kept.log" "the epic body states: confirm the LVS run"
check "0c (pre-set UNCERTAINTY + missing path): child body still names the path" \
    "$TMP/writes-preset-uncertainty-kept.log" "x/y.spice"

# Case D3: every path is named, the ref follows $DEFAULT_BRANCH, and a $MISSING
# without 0b's leading space still reads as a list.
run_step0c two-paths-other-branch \
    EMPTY_CONTAINMENT=1 \
    PHASE_FIXTURE="$TMP/seven-closed-strong.json" \
    WEAK_FIXTURE="$TMP/weak-closed-only.json" \
    DEFAULT_BRANCH=master \
    MISSING="a/b.spice c/d.spice"
check "0c (two paths, master): names every path and the default branch" \
    "$TMP/writes-two-paths-other-branch.log" "deliverable path(s) a/b.spice c/d.spice not found on origin/master."

# Case E: incomplete discovery in 0c -> zero writes.
run_step0c incomplete-discovery \
    EMPTY_CONTAINMENT=1 \
    PHASE_FIXTURE="$TMP/seven-closed-strong.json" \
    BIG_PAGE_D=1
eq "0c (incomplete discovery): produces zero writes" \
    "$(wc -l < "$TMP/writes-incomplete-discovery.log" | tr -d ' ')" "0"

echo "Test 8: Step 0c writes only for the outcomes Step 0a routes to it (#15887)"
# 0a's table sends undecomposed / incomplete / open-containment epics
# elsewhere (Step 0.5 -> Step 1; never 0c). Before #15887 the 0c block did not
# read STEP0A_OUTCOME, so running it on an all-zero epic posted a ranked
# operator ask — and `operator-decision apply` adds loom:operator, a hold only
# a human removes, on an epic whose decomposition that hold then blocks.
writes() { wc -l < "$TMP/writes-$1.log" | tr -d ' '; }
outcome() { cat "$TMP/outcome-$1.txt"; }

# Case F: all four counts zero, discovery complete (0a: undecomposed).
run_step0c undecomposed EMPTY_CONTAINMENT=1
eq "0c (all-zero): 0a classified it undecomposed" "$(outcome undecomposed)" "undecomposed"
eq "0c (all-zero): produces zero writes" "$(writes undecomposed)" "0"
if grep -qF "operator-decision" "$TMP/writes-undecomposed.log"; then
    fail "0c (all-zero): must NOT call operator-decision apply"
else
    pass "0c (all-zero): did not call operator-decision apply"
fi

# Case G: an open containment child (0a: open-containment) — Step 0.5 owns it.
# Strong-closed > 0 and WEAK_OPEN == 0, so nothing but the guard keeps this
# from a close.
run_step0c open-containment
eq "0c (open containment child #103): 0a classified it open-containment" \
    "$(outcome open-containment)" "open-containment"
eq "0c (open containment child #103): produces zero writes" "$(writes open-containment)" "0"

# Case H: STEP0A_OUTCOME unset — 0a's block did not run in this shell. Fail
# closed: no writes, whatever the counts say.
run_step0c unset-all-zero EMPTY_CONTAINMENT=1 SKIP_STEP0A=1
eq "0c (unset, all-zero): STEP0A_OUTCOME was unset" "$(outcome unset-all-zero)" "<unset>"
eq "0c (unset, all-zero): produces zero writes" "$(writes unset-all-zero)" "0"
run_step0c unset-would-close \
    EMPTY_CONTAINMENT=1 \
    PHASE_FIXTURE="$TMP/seven-closed-strong.json" \
    WEAK_FIXTURE="$TMP/weak-closed-only.json" \
    SKIP_STEP0A=1
eq "0c (unset, 7 closed strong): produces zero writes — no close without 0a" \
    "$(writes unset-would-close)" "0"

# Case I: only closed weak references (0a: low-confidence-weak-closed) — 0c
# owns it, so the ask still goes out.
run_step0c weak-closed-only EMPTY_CONTAINMENT=1 WEAK_FIXTURE="$TMP/weak-closed-only.json"
eq "0c (closed weak only): 0a classified it low-confidence-weak-closed" \
    "$(outcome weak-closed-only)" "low-confidence-weak-closed"
check "0c (closed weak only): invoked operator-decision apply" \
    "$TMP/writes-weak-closed-only.log" "loom-daemon operator-decision apply 23"
check "0c (closed weak only): posted the completion-ask comment" \
    "$TMP/writes-weak-closed-only.log" "post-comment.sh 23"
eq "0c (closed weak only): recommends closing (a)" \
    "$(jq -r '.recommended' "$TMP/decision-weak-closed-only.json")" "a"

# Case J: a completion candidate whose deliverable is missing and has no
# verification child yet still files that child (#10935).
run_step0c missing-deliverable \
    EMPTY_CONTAINMENT=1 \
    PHASE_FIXTURE="$TMP/seven-closed-strong.json" \
    WEAK_FIXTURE="$TMP/weak-closed-only.json" \
    MISSING="x/y.spice"
eq "0c (missing deliverable): 0a classified it completion-candidate" \
    "$(outcome missing-deliverable)" "completion-candidate"
check "0c (missing deliverable): files the verification child" \
    "$TMP/writes-missing-deliverable.log" "create-issue.sh --parent 23 --label loom:triage"
if grep -qE "gh issue close|operator-decision" "$TMP/writes-missing-deliverable.log"; then
    fail "0c (missing deliverable): must neither close nor ask"
else
    pass "0c (missing deliverable): neither closed nor asked"
fi

# Case K: that verification child closed as completed -> criteria 2 and 4 are
# waived for the residue it covered, so the epic closes. The guard must not
# stand in front of that close.
run_step0c verification-completed \
    EMPTY_CONTAINMENT=1 \
    PHASE_FIXTURE="$TMP/seven-closed-strong.json" \
    WEAK_FIXTURE="$TMP/weak-closed-only.json" \
    VERIFY_STATE_STUB=completed \
    MISSING="x/y.spice"
eq "0c (verification completed): 0a classified it completion-candidate" \
    "$(outcome verification-completed)" "completion-candidate"
check "0c (verification completed): calls gh issue close 23" \
    "$TMP/writes-verification-completed.log" "gh issue close 23"
if grep -qE "operator-decision|create-issue" "$TMP/writes-verification-completed.log"; then
    fail "0c (verification completed): must NOT ask or file another child"
else
    pass "0c (verification completed): neither asked nor filed another child"
fi

echo "Test 8b: champion-epic.md states the 0a -> 0c contract"
check "0c gates its writes on 0a's published outcome" "$EPIC" 'case "${STEP0A_OUTCOME:-}" in'
check "0c prose: 0a and 0c run in the same shell" "$EPIC" 'Run 0a'"'"'s block and this one in the **same shell**'
check "0d invariant: 0c writes only on 0a's say-so" "$EPIC" '**0c writes only on 0a'"'"'s say-so.**'

echo
echo "Ran $TESTS_RUN, failed $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]]
