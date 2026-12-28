#!/usr/bin/env bash
# test-targeted-role-invocation.sh - Prompt-lint for issue #11863.
#
# The daemon invokes item roles with a target (`/loom:<role> <N>`): Judge and
# Doctor through the per-repository lanes today, every item role under step
# dispatch. Each role's targeted path ("## Argument Handling") skips "Finding
# Work", so every gate that discovery applies must be repeated there, before
# the first write:
#
#   Judge   - one REST read refuses an issue number, a closed PR and
#             loom:frozen; a fallback PR follows the Fallback Queue rules;
#             the claim (lease, then label) comes after the gate.
#   Curator - pool gate, then the kind probe, then the loom:curating claim;
#             the probe also refuses closed / frozen / hard-excluded.
#   Builder - `forge check-claim` before the loom:building claim, with the
#             never-overridable tokens refusing and the invoker's own claim
#             allowed.
#   Doctor  - `forge pr view <N>` before the claim: its non-zero exit refuses
#             an issue number, then state and the skip labels refuse (#14939).
#   Champion - the short contract the default `auto` profile runs states the
#             merge-risk judgement and gates the merge on the daemon's
#             recency check (#17869). A Rust pin in `champion_hold::recency`
#             reads the same text; this is the shell side.
#
# On a Gitea checkout `gh` cannot read the remote, so Judge and Doctor read
# the gate through `loom-daemon forge pr view`, which serves the Gitea API
# with the inherited GITEA_URL / GITEA_TOKEN (#14939); that command literal is
# pinned here for both roles.
#
# Each path ends with the LOOM_STEP_OUTCOME line, whose classes live in
# defaults/docs/targeted-role-invocation.md. A later trim could silently drop
# a gate, so this suite asserts each one is present and ordered, in the
# defaults/ source and in the generated agent-skill copies.
#
# Hermetic: reads files and runs the Curator quota probe with a stubbed gh.
# No forge, network, or loom-daemon binary.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CMDS="$REPO_ROOT/defaults/.claude/commands/loom"
SKILLS="$REPO_ROOT/defaults/.agents/skills"
MINIMAL="$REPO_ROOT/defaults/roles/minimal"
DOC="$REPO_ROOT/defaults/docs/targeted-role-invocation.md"
doctor_wrapper="$REPO_ROOT/defaults/.claude/agents/loom-doctor.md"
judge_wrapper="$REPO_ROOT/defaults/.claude/agents/loom-judge.md"
sweep_lifecycle="$CMDS/sweep-wave-lifecycle.md"
judge_prompts=("$CMDS"/judge*.md)

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# The resync ships this suite into consumer repos as .loom/scripts/tests/,
# where the defaults/ sources it lints do not exist (#17425). Skip only when
# no fixture is present at all: a partially present defaults/ tree is a broken
# source checkout and still fails below, and a consumer's own unrelated
# defaults/ directory is not mistaken for the Loom source tree.
present=0
first_missing=""
for f in "$CMDS/judge.md" "$CMDS/curator.md" "$CMDS/builder.md" "$CMDS/doctor.md" "$DOC" "$MINIMAL/curator.md" \
    "$MINIMAL/champion.md" \
    "$SKILLS/loom-judge/SKILL.md" "$SKILLS/loom-curator/SKILL.md" \
    "$SKILLS/loom-builder/SKILL.md" "$SKILLS/loom-doctor/SKILL.md" \
    "$doctor_wrapper" "$judge_wrapper" "$sweep_lifecycle" "${judge_prompts[@]}"; do
    if [[ -f "$f" ]]; then
        present=$((present + 1))
    elif [[ -z "$first_missing" ]]; then
        first_missing="$f"
    fi
done
if [[ "$present" -eq 0 ]]; then
    echo "SKIP: source-tree-only test, $first_missing not found (the defaults/ sources are not shipped into an installed repo)" >&2
    exit 0
fi
if [[ -n "$first_missing" ]]; then
    echo -e "${RED}FAIL${NC}: missing $first_missing" >&2
    exit 1
fi

# args <file> - print the "## Argument Handling" section only, so a match
# elsewhere in a 2000-line prompt cannot satisfy an assertion.
args() {
    awk '
        $0 ~ "^## " { if (f) exit; if ($0 ~ /^## Argument Handling/) f = 1 }
        f { print }
    ' "$1"
}

# expect <label> <haystack> <fixed-string>
expect() {
    if grep -qF -- "$3" <<< "$2"; then pass "$1"; else fail "$1 (missing: $3)"; fi
}

# before <label> <haystack> <first> <second> - <first> appears on an earlier
# line than <second>.
before() {
    local a b
    a="$(grep -nF -- "$3" <<< "$2" | head -1 | cut -d: -f1)"
    b="$(grep -nF -- "$4" <<< "$2" | head -1 | cut -d: -f1)"
    if [[ -n "$a" && -n "$b" && "$a" -lt "$b" ]]; then
        pass "$1"
    else
        fail "$1 (first=$a second=$b)"
    fi
}

PROBE="(.pull_request != null), .state, ([.labels[].name]"
# #14939: the gate read on a Gitea checkout, where `gh` cannot resolve the
# remote. The same literal for both PR roles.
GITEA_VIEW="loom-daemon forge pr view <number> --json number,state,labels,headRefOid,mergeable"
GITEA_CRED="\`GITEA_URL\` and \`GITEA_TOKEN\`"

check_judge() {
    local J="$1" where="$2"
    expect "$where judge: REST kind/state/label probe" "$J" "$PROBE"
    expect "$where judge: an issue number refuses"     "$J" "\`false\` (an issue number; Judge is a PR role)"
    expect "$where judge: closed, frozen and operator refuse" "$J" "\`closed\`, \`loom:frozen\`, any \`loom:operator*\` label (#11861; retired names too), or a failed read"
    expect "$where judge: a Gitea checkout reads the gate through forge pr view" "$J" "$GITEA_VIEW"
    expect "$where judge: the Gitea read names the inherited credential" "$J" "$GITEA_CRED"
    expect "$where judge: fallback PRs stay review-only" "$J" "\"Fallback Queue\" rules (guard, review only, never claim or label)"
    expect "$where judge: a priority label alone is unlabelled" "$J" "Neither those nor a verdict label (e.g. only \`loom:important\`)"
    expect "$where judge: changes requested without a new review request is a no-op" "$J" '`loom:changes-requested` → `noop` / `already_judged`'
    expect "$where judge: exit 10 admits the protected review" "$J" 'Exit `10` → claim'
    expect "$where judge: exit 0 declines the protected review" "$J" 'exit `0` → `noop` / `already_judged`'
    expect "$where judge: unreadable or unsupported protected probe fails" "$J" 'exit `1` or `2` → `failed` / `probe_failed`'
    expect "$where judge: outcome line"                "$J" "LOOM_STEP_OUTCOME role=judge"
    before "$where judge: probe precedes the claim"    "$J" "$PROBE" "claim exactly as Primary Queue step 2"
}

check_doctor() {
    local D="$1" where="$2"
    expect "$where doctor: forge pr view gate read"            "$D" "$GITEA_VIEW"
    expect "$where doctor: the gate names the inherited credential" "$D" "$GITEA_CRED"
    expect "$where doctor: outcome line"                       "$D" "LOOM_STEP_OUTCOME role=doctor"
    before "$where doctor: the gate precedes the claim"         "$D" "$GITEA_VIEW" "Claim the PR exactly as in Work Process step 2"
}

# check_champion <text> <where> - the two merge gates the short contract
# lacked (#17869). The merge-risk judgement is prose only Champion reads, and
# recency is a daemon verb the same text must call before the merge, so a
# trim that drops either one is invisible to every other test.
check_champion() {
    local C="$1" where="$2"
    for axis in "diff composition" "blast radius" "Judge review depth" "revertability"; do
        expect "$where champion: merge-risk judges $axis"          "$C" "$axis"
    done
    expect "$where champion: a red or unsure axis holds"          "$C" "hold on any red or unsure merge-risk axis"
    expect "$where champion: size alone never holds"              "$C" "never size alone"
    expect "$where champion: a hold is sticky"                    "$C" "Holds are sticky"
    expect "$where champion: loom:auto-merge-ok waives merge-risk alone" "$C" "\`loom:auto-merge-ok\` waives merge-risk alone"
    expect "$where champion: only a fresh PR merges"              "$C" "\`fresh\` from \`loom-daemon champion-hold recency --pr <PR>\`"
    expect "$where champion: recency binds held PRs too"          "$C" "Even if held"
    expect "$where champion: the hold and stale steps are pointed at" "$C" \
        "Hold, release and \`stale\` steps: \`.claude/commands/loom/champion-pr-merge.md\` (Loom source: under \`defaults/\`)"
    before "$where champion: classify precedes recency"           "$C" "champion-hold classify --pr <PR>" "champion-hold recency --pr <PR>"
    before "$where champion: recency precedes the merge"          "$C" "champion-hold recency --pr <PR>" "merge-pr.sh <PR> --expected-head"
    before "$where champion: the merge-risk judgement precedes the merge" "$C" "revertability" "merge-pr.sh <PR> --expected-head"
}

check_curator() {
    local C="$1" where="$2" full="$3"
    before "$where curator: core quota read precedes the kind probe" "$full" 'gh api rate_limit' "$PROBE"
    before "$where curator: GraphQL quota read precedes the kind probe" "$full" 'gh api graphql' "$PROBE"
    expect "$where curator: low or unreadable quota defers" "$full" 'class=refused reason=pool_gate'
    expect "$where curator: pool gate runs first"      "$C" "FIRST, run the pool gate (above) and the kind probe, then claim"
    expect "$where curator: REST kind/state/label probe" "$C" "$PROBE"
    expect "$where curator: closed/frozen/operator/hard-excluded refuse" "$C" "So do \`closed\`, \`loom:frozen\`, any \`loom:operator*\` label (#11861) and a hard-exclusion label"
    expect "$where curator: outcome line"              "$C" "LOOM_STEP_OUTCOME role=curator"
    before "$where curator: probe precedes the claim"  "$C" "$PROBE" "labels[]=loom:curating"
}

# Extract the Bash block following **Pool gate.** in either prompt format.
curator_pool_gate() {
    awk '
        /\*\*Pool gate\.\*\*/ { gate = 1 }
        gate && /^[[:space:]]*```/ { if (code) exit; code = 1; indent = index($0, "`") - 1; next }
        code { print substr($0, indent + 1) }
    ' "$1"
}

run_curator_pool_gate() (
    # This stub is called by the prompt's Bash block in the child shell.
    # shellcheck disable=SC2317
    gh() {
        case "$*" in
            'api rate_limit') printf '%s\n' "$REST_REPLY"; return "$REST_STATUS" ;;
            'api graphql -f query=query { rateLimit { remaining } }')
                printf '%s\n' "$GRAPHQL_REPLY"; return "$GRAPHQL_STATUS" ;;
            *) return 1 ;;
        esac
    }
    export -f gh
    REST_REPLY="$2" GRAPHQL_REPLY="$3" REST_STATUS="${4:-0}" GRAPHQL_STATUS="${5:-0}" bash -c "$1"
)

expect_curator_pool_gate() {
    local label="$1" expected="$2" actual=defer
    shift 2
    if run_curator_pool_gate "$@" >/dev/null 2>&1; then actual=proceed; fi
    if [[ "$actual" == "$expected" ]]; then pass "$label"; else fail "$label (got $actual, expected $expected)"; fi
}

check_builder() {
    local B="$1" where="$2"
    expect "$where builder: check-claim guard"         "$B" "loom-daemon forge check-claim <number>"
    for tok in TARGET_IS_PR CLOSED FROZEN OPERATOR TRACKER OPEN_PR MERGED_PR TRIAGE; do
        expect "$where builder: $tok refuses"          "$B" "\`$tok\`"
    done
    expect "$where builder: the guard passes an owned claim itself" "$B" "the guard itself passes your invoker's own claim when \`LOOM_SWEEP_CLAIM_OWNED\` names the number"
    expect "$where builder: invoker's own claim allowed" "$B" "refuse unless your invoker holds this claim (\`LOOM_SWEEP_CLAIM_OWNED\`"
    expect "$where builder: the sweep brief is an ownership signal" "$B" "your brief says \`This /loom:sweep pre-flighted #<number>\`"
    expect "$where builder: operator override is claim-only" "$B" "that overrides these three, never the eight above"
    expect "$where builder: other exits are not an all-clear" "$B" "Any other exit: stop"
    expect "$where builder: outcome line"              "$B" "LOOM_STEP_OUTCOME role=builder"
    before "$where builder: guard precedes the claim"  "$B" "forge check-claim <number>" "--add-label \"loom:building\""
}

# Doctor's handback must check the pushed head before returning the PR to Judge.
expect "Doctor wrapper uses the guarded handback" "$(cat "$doctor_wrapper")" "forge doctor-handback"
for f in "$CMDS/doctor.md" "$doctor_wrapper"; do
    if grep -Eq '^[[:space:]]*gh pr edit .*--add-label[ =]"?loom:review-requested"?([[:space:]]|$)' "$f"; then
        fail "$(basename "$f") returns a PR to review with a direct label edit"
    else
        pass "$(basename "$f") leaves the review handback to the daemon"
    fi
done

echo "Test group 1: role prompts (defaults/.claude/commands/loom)"
check_judge   "$(args "$CMDS/judge.md")"   "prompt"
check_curator "$(args "$CMDS/curator.md")" "prompt" "$(<"$CMDS/curator.md")"
check_builder "$(args "$CMDS/builder.md")" "prompt"
check_doctor  "$(args "$CMDS/doctor.md")"  "prompt"

echo ""
echo "Test group 2: generated agent-skill copies carry the same gates"
check_judge   "$(args "$SKILLS/loom-judge/SKILL.md")"   "skill"
check_curator "$(args "$SKILLS/loom-curator/SKILL.md")" "skill" "$(<"$SKILLS/loom-curator/SKILL.md")"
check_builder "$(args "$SKILLS/loom-builder/SKILL.md")"  "skill"
check_doctor  "$(args "$SKILLS/loom-doctor/SKILL.md")"   "skill"

echo ""
echo "Curator claim quota probe (full prompt, generated skill, and minimal contract)"
full_gate="$(curator_pool_gate "$CMDS/curator.md")"
for f in "$SKILLS/loom-curator/SKILL.md" "$MINIMAL/curator.md"; do
    if [[ -n "$full_gate" && "$(curator_pool_gate "$f")" == "$full_gate" ]]; then
        pass "${f#"$REPO_ROOT/"} uses the full prompt's quota probe"
    else
        fail "${f#"$REPO_ROOT/"} quota probe differs from the full prompt"
    fi
done
minimal="$(<"$MINIMAL/curator.md")"
before "minimal curator: GraphQL quota read precedes the kind probe" "$minimal" 'gh api graphql' 'gh api repos/{owner}/{repo}/issues/<N>'
before "minimal curator: kind probe precedes the lease" "$minimal" 'gh api repos/{owner}/{repo}/issues/<N>' 'loom-daemon lease pr claim'
expect "minimal curator: low or unreadable quota defers" "$minimal" "\`refused\` / \`pool_gate\`"

echo ""
echo "Minimal Judge contract: protected-merge independent second review (#16709)"
minimal_judge="$(<"$MINIMAL/judge.md")"
for f in "$CMDS/judge.md" "$SKILLS/loom-judge/SKILL.md"; do
    expect "${f#"$REPO_ROOT/"} gates loom:pr second review through forge verdict-proof --protected-second-review" "$(args "$f")" 'loom-daemon forge verdict-proof <n> --protected-second-review'
    before "${f#"$REPO_ROOT/"} checks the proof head before early CI verdicts" "$(<"$f")" "match \`REVIEW_HEAD_SHA\` to the proof's \`head=<sha>\`" '2b. **CI pre-check'
    before "${f#"$REPO_ROOT/"} checks the proof head before the docs-only path" "$(<"$f")" "match \`REVIEW_HEAD_SHA\` to the proof's \`head=<sha>\`" '4b. **Check docs-only fast-path eligibility**'
done
expect "minimal judge checks the protected review worktree head" "$minimal_judge" "match worktree \`HEAD\` to the proof's \`head=<sha>\`"
before "minimal Judge rechecks the live head before either verdict" "$minimal_judge" 're-read `loom-daemon forge pr view <PR> --json headRefOid` against the pinned `HEAD_SHA`' './.loom/scripts/post-verdict.sh <PR>'
expect "judge-claim.md documents forge verdict-proof --protected-second-review" "$(<"$CMDS/judge-claim.md")" 'loom-daemon forge verdict-proof <n> --protected-second-review'
expect "minimal judge: gates loom:pr second review through forge verdict-proof --protected-second-review" "$minimal_judge" 'loom-daemon forge verdict-proof <PR> --protected-second-review'
expect "minimal judge: keeps full Review Bar architectural trajectory mandate" "$minimal_judge" "Judge **runtime reality and architectural trajectory**, not checklist ceremony"
expect "minimal judge: keeps already_judged noop otherwise" "$minimal_judge" "\`noop\` / \`already_judged\`"
expect "minimal judge: a failed eligibility probe is failed / probe_failed" "$minimal_judge" "exit \`1\`/\`2\` -> \`failed\`/\`probe_failed\`"
for f in "$CMDS/judge-claim.md" "$SKILLS/loom-judge/references/judge-claim.md"; do
    expect "${f#"$REPO_ROOT/"}: UNREAD or unsupported eligibility probe is probe_failed" "$(<"$f")" "report \`failed\` / \`probe_failed\`"
done
before "minimal judge: verdict-proof check precedes PR lease claim" "$minimal_judge" "loom-daemon forge verdict-proof <PR> --protected-second-review" "loom-daemon lease pr claim <PR> --role judge"
# #17837: a wait longer than a foreground Bash call gets backgrounded, and the
# Stop guard's extra turn then replaces the reply carrying the outcome line.
expect "minimal judge: CI is one foreground snapshot" "$minimal_judge" 'loom-daemon forge wait-checks <PR> --timeout 20 --settle-red'
expect "minimal judge: pending CI hands back as ci_pending" "$minimal_judge" 'end `noop` / `ci_pending`'
if grep -qF -- '--timeout 1800' <<< "$minimal_judge"; then
    fail "minimal judge: told to wait on CI past a foreground Bash call"
else
    pass "minimal judge: no long CI wait"
fi

echo ""
echo "Minimal Champion contract: the merge-risk and recency merge gates (#17869)"
check_champion "$(<"$MINIMAL/champion.md")" "minimal"
doc_text="$(<"$DOC")"
expect "targeted-role-invocation doc: names --protected-second-review gate" "$doc_text" 'loom-daemon forge verdict-proof <N> --protected-second-review'
expect "targeted-role-invocation doc: names awaiting-second-runtime branch" "$doc_text" "awaiting-second-runtime"
expect "targeted-role-invocation doc: names no-attributed-approval runtimes=none branch" "$doc_text" "no-attributed-approval"
rest_available='{"resources":{"core":{"remaining":500},"graphql":{"remaining":4999}}}'
graphql_available='{"data":{"rateLimit":{"remaining":500}}}'
expect_curator_pool_gate "quota probe admits 500 in both pools" proceed "$full_gate" "$rest_available" "$graphql_available"
expect_curator_pool_gate "quota probe rejects low core quota" defer "$full_gate" '{"resources":{"core":{"remaining":499}}}' "$graphql_available"
expect_curator_pool_gate "quota probe rejects GraphQL quota below 500" defer "$full_gate" "$rest_available" '{"data":{"rateLimit":{"remaining":499}}}'
expect_curator_pool_gate "quota probe rejects exhausted GraphQL despite large REST estimate" defer "$full_gate" "$rest_available" '{"data":{"rateLimit":{"remaining":0}}}'
expect_curator_pool_gate "quota probe ignores a low REST estimate of GraphQL" proceed "$full_gate" '{"resources":{"core":{"remaining":500},"graphql":{"remaining":0}}}' "$graphql_available"
expect_curator_pool_gate "quota probe rejects a malformed core counter" defer "$full_gate" '{"resources":{"core":{"remaining":"650"}}}' "$graphql_available"
expect_curator_pool_gate "quota probe rejects a malformed GraphQL counter" defer "$full_gate" "$rest_available" '{"data":{"rateLimit":{"remaining":"unavailable"}}}'
expect_curator_pool_gate "quota probe rejects a missing GraphQL counter" defer "$full_gate" "$rest_available" '{"data":{"rateLimit":{}}}'
expect_curator_pool_gate "quota probe rejects an empty core response" defer "$full_gate" '' "$graphql_available"
expect_curator_pool_gate "quota probe rejects a failed REST read" defer "$full_gate" "$rest_available" "$graphql_available" 1
expect_curator_pool_gate "quota probe rejects a failed GraphQL read" defer "$full_gate" "$rest_available" "$graphql_available" 0 1
expect_curator_pool_gate "quota probe rejects partial GraphQL results with errors" defer "$full_gate" "$rest_available" '{"data":{"rateLimit":{"remaining":500}},"errors":[{"message":"query failed"}]}'

echo ""
echo "Test group 3: an attended sweep tells its Task Builders the claim is theirs"
# worker run --role builder exports LOOM_SWEEP_CLAIM_OWNED itself (pinned by
# worker_spawn::claim_owned's builder_worker_is_told_its_sweep_owns_the_claim); a Task
# subagent cannot get a per-subagent env (#3719), so the brief must say it.
SWL="$(cat "$sweep_lifecycle")"
expect "sweep step 4 requires the ownership sentence"  "$SWL" "\`This /loom:sweep pre-flighted #N and holds its claim and lease.\`"
before "the requirement sits in the Builder dispatch step" "$SWL" "### 4. Builder phase" "This /loom:sweep pre-flighted #N"

echo ""
echo "Test group 4: the outcome contract doc"
D="$(cat "$DOC")"
for cls in verdict noop refused failed; do
    expect "doc defines class $cls"                    "$D" "| \`$cls\` |"
done
expect "doc: forge post-state is authoritative"        "$D" "The forge post-state is authoritative."
expect "doc: outcome line format"                      "$D" "LOOM_STEP_OUTCOME role=<judge|curator|builder> target=<N> class=<verdict|noop|refused|failed> reason=<token>"
expect "doc: names where the loom:operator skip goes"  "$D" "The \`loom:operator\` skip (#11861)"
expect "doc: OPERATOR is a never-overridable token" "$D" "\`OPERATOR\`, \`TRACKER\`, \`OPEN_PR\`, \`MERGED_PR\`, \`TRIAGE\`) refuse whoever claimed"

# #11861 (C13 review): an explicit user instruction overrides only the claim
# race, never a category refusal or the loom:operator no-op.
for f in "$CMDS/judge.md" "$SKILLS/loom-judge/SKILL.md"; do
    expect "user exception, judge ($(basename "$(dirname "$f")")): never a category" "$(cat "$f")" \
        "never \`closed\` / \`loom:frozen\` / \`loom:operator\` / an issue number"
done
for f in "$CMDS/builder.md" "$SKILLS/loom-builder/SKILL.md"; do
    expect "user exception, builder ($(basename "$(dirname "$f")")): claim tokens only" "$(cat "$f")" \
        "overrides only its three claim tokens, never the eight refusals"
    nexpect="skip the label checks"
    if grep -qF "$nexpect" "$f"; then fail "user exception, builder: still says '$nexpect'"; else pass "user exception, builder: no blanket label-check skip"; fi
done
# A copied example must not reapply the verdict labels after post-verdict.sh
# has checked the reviewed head. Caller-owned companion labels are allowed.
expect "Judge wrapper uses the verdict writer" "$(cat "$judge_wrapper")" "post-verdict.sh"
for f in "${judge_prompts[@]}"; do
    if grep -Eq '^[[:space:]]*gh pr edit .*--add-label[ =]"?loom:(pr|changes-requested)"?([[:space:]]|$)' "$f"; then
        fail "$(basename "$f") writes workflow verdict labels directly"
    else
        pass "$(basename "$f") leaves workflow verdict labels to post-verdict.sh"
    fi
done

for tok in target_is_pr target_is_issue pool_gate frozen closed claimed probe_failed; do
    expect "doc: reason token $tok"                    "$D" "\`$tok\`"
done

echo ""
echo "================================"
echo "Tests run:    $TESTS_RUN"
echo -e "Tests passed: ${GREEN}${TESTS_PASSED}${NC}"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "Tests failed: ${RED}${TESTS_FAILED}${NC}"
    exit 1
fi
echo "All tests passed"
exit 0
