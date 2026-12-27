#!/usr/bin/env bash
# test-champion-stack-root-notice.sh - #15970: a stack member whose root cannot
# progress gets ONE notice per chain, on the ROOT, and no hold at all.
#
# Extract-and-execute (#7979): the SHIPPED helpers `pr_stack_field` and
# `champion_stack_root_notice` are pulled from champion-pr-merge.md by name,
# and the bash block under "### Part 1c:" by heading, then run with
# `loom-daemon`, `gh` and `post-comment.sh` stubbed (`jq` stays real).
# Scenarios (the 2026-11-29 incident: a draft root #12, members #44/#48/#51
# carrying loom:pr):
#   (a) member #44, root draft+unlabelled+conflicting => exactly one post, ON
#       THE ROOT, marker keyed on (root, root head), naming root / state /
#       members / lines — and NOT offering any release, and no label write
#       anywhere (the three useless holds, not reproduced);
#   (b) a second pass, and a pass on ANOTHER member (#48), post nothing;
#   (c) a flat PR => no-stack, nothing read, nothing posted;
#   (d) an unanswered resolver (exit 5) => unreadable, nothing posted;
#   (e) a legacy daemon (exit 2) => legacy, nothing posted;
#   (f) a frozen or external root => nothing read, nothing posted (hard
#       exclusion forbids even a comment);
#   (g) a healthy root (state ok) => nothing posted;
#   (h) the Part 1c block skips stacked and unreadable members and lets a
#       flat PR (or a legacy daemon) through to Part 2.
#
# Hermetic: no network, no forge, no tokens.
#
# Usage:
#   ./.loom/scripts/tests/test-champion-stack-root-notice.sh

# SC2034: variables are read by the eval'd shipped code. SC2016: backticks in
# the asserted literals are Markdown, not expansions. SC2043: the one-row loop
# exists so the shipped block's `continue` is valid where it will run.
# shellcheck disable=SC2034,SC2016,SC2043,SC2066

set -uo pipefail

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
    if grep -qF -- "$2" <<<"$1"; then pass "$3"; else fail "$3 (missing '$2')"; fi
}
assert_lacks() {
    if grep -qF -- "$2" <<<"$1"; then fail "$3 (unexpected '$2')"; else pass "$3"; fi
}

# The shipped helpers, by name.
for fn in pr_stack_field champion_stack_root_notice; do
    HELPERS="$(sed -n "/^${fn}() {\$/,/^}\$/p" "$CHAMPION_MD")"
    echo "Test 1: the shipped helper $fn exists"
    if [[ -n "$HELPERS" ]]; then pass "$fn extracted"; else fail "$fn not found in $CHAMPION_MD"; fi
    eval "$HELPERS"
done

# The Part 1c block: first ```bash fence after the "### Part 1c:" heading.
BLOCK=$(awk '
    /^### Part 1c:/ { armed = 1; next }
    armed && /^```bash/ { inside = 1; next }
    inside && /^```/ { exit }
    inside { print }
' "$CHAMPION_MD")
if [[ -n "$BLOCK" ]]; then pass "Part 1c block extracted"; else fail "Part 1c block not found in $CHAMPION_MD"; fi
assert_contains "$BLOCK" 'champion_stack_root_notice "$PR_NUMBER"' "Part 1c runs the resolver helper"
assert_contains "$BLOCK" 'stacked)' "Part 1c has a stacked arm"
assert_contains "$BLOCK" 'continue ;;' "a stacked member never reaches the criteria"

echo "Test 2: the notice offers no release and writes no label"
# The whole shipped helper: no label mutation, no release phrase, no hold.
HELPER_BODY="$(declare -f champion_stack_root_notice)"
assert_lacks "$HELPER_BODY" 'pr edit' "the helper never edits a label"
assert_lacks "$HELPER_BODY" 'issue edit' "the helper never edits an issue"
assert_lacks "$HELPER_BODY" '--release-hold' "the helper never offers a release"
assert_lacks "$HELPER_BODY" 'auto-merge-ok' "the helper never offers an override label"

# Canonical: on macOS mktemp answers under /var, a symlink to /private/var, and
# the hermetic check below compares against what `readlink -f` resolves to.
WORK=$(mktemp -d) || exit 1
WORK=$(cd "$WORK" && pwd -P) || exit 1
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/.loom/scripts"
cat >"$WORK/.loom/scripts/post-comment.sh" <<'EOF'
#!/usr/bin/env bash
echo "post-comment $1 $2" >>"$CALLS"
printf '%s\n' "$4" >"$BODY_FILE"
EOF
chmod +x "$WORK/.loom/scripts/post-comment.sh"
# Hermetic by construction, pinned: the shipped code posts through
# ./.loom/scripts/post-comment.sh RELATIVE to its cwd, so every run below cds
# into $WORK first. Assert the stub is what that path resolves to, so a later
# edit cannot let a test reach the real script (and the real forge) instead.
if [[ "$(cd "$WORK" && readlink -f ./.loom/scripts/post-comment.sh)" == "$WORK/.loom/scripts/post-comment.sh" ]]; then
    pass "post-comment.sh resolves to the stub from \$WORK (hermetic)"
else
    fail "the post-comment stub is not what ./.loom/scripts/post-comment.sh resolves to"
fi

# `gh`: `pr view N --json comments --jq PROG` answers from comments-N.json;
# every call is logged so a label write cannot hide.
gh() {
    echo "gh $*" >>"$CALLS"
    if [[ "${1:-} ${2:-} ${4:-} ${5:-}" == "pr view --json comments" ]]; then
        # The `gh --json comments` shape: an object with a `comments` key.
        printf '{"comments":%s}' "$(cat "$WORK/comments-$3.json" 2>/dev/null || printf '[]')" \
            | jq -r "${*: -1}" 2>/dev/null || echo "false"
    fi
}

# The resolver's answer, as `loom-daemon forge pr-stack <N>` prints it.
STACK_LINE="LOOM-PR-STACK state=stacked pr=44 root=12 root_head=1111111111111111111111111111111111111111 root_base=main root_branch=feat/cryo-a members=12 tips=1 tip=51 draft=1 fork=0 mergeable=CONFLICTING lane=unowned labels=- root_state=draft+unlabelled+conflicting lines=+95864/-19 files=143 files_capped=0"
STACK_RC=0
loom-daemon() {
    echo "loom-daemon $*" >>"$CALLS"
    if [[ "${1:-} ${2:-}" == "forge pr-stack" ]]; then
        printf '%s\n' "$STACK_LINE"
        return "$STACK_RC"
    fi
    return 1
}

export CALLS="$WORK/calls.log" BODY_FILE="$WORK/body.txt"
export GH_READ=gh
: >"$CALLS"
: >"$WORK/comments-12.json"

# run_notice [PR] — runs the shipped helper in $WORK; LOG is what it called.
run_notice() {
    : >"$CALLS"
    rm -f "$BODY_FILE"
    OUT=$(
        cd "$WORK" || exit 1
        champion_stack_root_notice "${1:-44}"
        echo "PR_STACK=$PR_STACK root=$PR_STACK_ROOT state=$PR_STACK_ROOT_STATE lane=$PR_STACK_LANE members=$PR_STACK_MEMBERS lines=$PR_STACK_LINES"
    )
    LOG=$(cat "$CALLS")
}
posts() { grep -c "^post-comment " "$CALLS" 2>/dev/null || true; }

echo "Test 3: a member of a chain whose root cannot progress => one notice, on the root"
run_notice 44
if [[ "$(posts)" -eq 1 ]]; then pass "exactly one comment posted"; else fail "expected exactly 1 post, got $(posts)"; fi
assert_contains "$LOG" "post-comment 12 --pr" "posted on the ROOT (#12), not the member (#44)"
assert_contains "$LOG" "loom-daemon forge pr-stack 44" "asked the resolver about the member"
BODY=$(cat "$BODY_FILE" 2>/dev/null || true)
if [[ "$BODY" == "<!-- champion:stack-root root=12 head=1111111111111111111111111111111111111111 -->"* ]]; then
    pass "opens with the marker keyed on (root, root head sha)"
else
    fail "the comment must open with the marker: $BODY"
fi
assert_contains "$BODY" "PR #44 is one of 12 open PRs stacked bottom-up on #12" "names the member, the count and the root"
assert_contains "$BODY" "it is draft, unlabelled and conflicting" "names the root's state in words"
assert_contains "$BODY" "+95864/-19 off the default branch at tip #51" "names the lines off the default branch and the tip"
assert_contains "$BODY" "This is not a hold: no label was added to any member and nothing needs releasing" "says plainly it is not a hold"
assert_contains "$BODY" 'Guide owns the root' "hands the root to its owner"
assert_lacks "$BODY" '--release-hold' "offers no release"
assert_lacks "$BODY" 'auto-merge-ok' "offers no override"
assert_lacks "$BODY" 'clear the hold' "offers no clear-the-hold phrase"
assert_lacks "$BODY" 'merge anyway' "offers no merge-anyway phrase"
assert_lacks "$LOG" "pr edit" "no label was written on any PR"
assert_lacks "$LOG" "issue edit" "no issue was relabelled"
assert_contains "$OUT" "PR_STACK=stacked root=12 state=draft+unlabelled+conflicting lane=unowned members=12 lines=+95864/-19" "the helper reports the stack for Part 1c"

echo "Test 4: a second pass, on this member or any other, posts nothing"
jq -n --arg b "$BODY" '[{body:$b}]' >"$WORK/comments-12.json"
run_notice 44
if [[ "$(posts)" -eq 0 ]]; then pass "second pass on the same member: no post"; else fail "re-posted on the same member ($(posts))"; fi
assert_contains "$OUT" "already flagged at this head" "says the root is already flagged"
run_notice 48
if [[ "$(posts)" -eq 0 ]]; then pass "a pass on ANOTHER member of the chain: no post"; else fail "re-posted for another member ($(posts))"; fi

echo "Test 5: a moved root head is a new chain episode"
jq -n '[{body:"<!-- champion:stack-root root=12 head=0000000000000000000000000000000000000000 -->\nold"}]' >"$WORK/comments-12.json"
run_notice 48
if [[ "$(posts)" -eq 1 ]]; then pass "one fresh notice at the new root head"; else fail "expected 1 post at a new root head, got $(posts)"; fi

echo "Test 6: a flat PR is no-stack, with nothing read or posted"
STACK_LINE="LOOM-PR-STACK state=no-stack pr=44"
run_notice 44
assert_contains "$OUT" "PR_STACK=no-stack" "reports no-stack"
if [[ "$(posts)" -eq 0 ]] && ! grep -q "pr view" "$CALLS"; then pass "nothing posted, no comment read"; else fail "a flat PR must cost no post and no comment read"; fi

echo "Test 7: an unanswered resolver is unreadable, never no-stack"
STACK_LINE=""
STACK_RC=5
run_notice 44
assert_contains "$OUT" "PR_STACK=unreadable" "reports unreadable"
assert_contains "$OUT" "SKIP #44: pr-stack unanswered (exit 5)" "says the PR is skipped"
if [[ "$(posts)" -eq 0 ]]; then pass "nothing posted"; else fail "posted on an unanswered resolver"; fi

echo "Test 8: a legacy daemon (exit 2) is legacy"
STACK_RC=2
run_notice 44
assert_contains "$OUT" "PR_STACK=legacy" "reports legacy"
if [[ "$(posts)" -eq 0 ]]; then pass "nothing posted"; else fail "posted on a legacy daemon"; fi
STACK_RC=0

echo "Test 9: a frozen or external root is never commented on"
for lane in frozen external; do
    STACK_LINE="LOOM-PR-STACK state=stacked pr=44 root=12 root_head=1111111111111111111111111111111111111111 root_base=main root_branch=feat/x members=3 tips=1 tip=44 draft=1 fork=0 mergeable=MERGEABLE lane=$lane labels=loom:$lane root_state=draft lines=+1/-0 files=1 files_capped=0"
    run_notice 44
    if [[ "$(posts)" -eq 0 ]] && ! grep -q "pr view" "$CALLS"; then pass "$lane root: nothing read, nothing posted"; else fail "$lane root must not be read or commented on"; fi
    assert_contains "$OUT" "PR_STACK=stacked" "$lane root: still a stack member (Part 1c skips the merge)"
done

echo "Test 10: a healthy root gets no notice"
STACK_LINE="LOOM-PR-STACK state=stacked pr=44 root=12 root_head=1111111111111111111111111111111111111111 root_base=main root_branch=feat/x members=3 tips=1 tip=44 draft=0 fork=0 mergeable=MERGEABLE lane=review labels=loom:review-requested root_state=ok lines=+1/-0 files=1 files_capped=0"
run_notice 44
if [[ "$(posts)" -eq 0 ]] && ! grep -q "pr view" "$CALLS"; then pass "root in review: nothing posted, no comment read"; else fail "a healthy root must not be commented on"; fi

echo "Test 11: the Part 1c block skips stacked and unreadable members, lets the rest through"
run_part1c() {
    : >"$CALLS"
    (
        cd "$WORK" || exit 1
        for PR_NUMBER in "${1:-44}"; do
            eval "$BLOCK"
            echo "REACHED-PART-2"
        done
    )
}
STACK_LINE="LOOM-PR-STACK state=stacked pr=44 root=12 root_head=1111111111111111111111111111111111111111 root_base=main root_branch=feat/x members=12 tips=1 tip=51 draft=1 fork=0 mergeable=CONFLICTING lane=unowned labels=- root_state=draft lines=+1/-0 files=1 files_capped=0"
: >"$WORK/comments-12.json"
OUT=$(run_part1c)
assert_lacks "$OUT" "REACHED-PART-2" "a stacked member never reaches Part 2"
assert_contains "$OUT" "SKIP #44: stacked on root #12" "says why"
assert_contains "$BLOCK" "outcome=skipped reason=janitor_rc3" "carries the targeted-mode outcome"
STACK_RC=5
STACK_LINE=""
OUT=$(run_part1c)
assert_lacks "$OUT" "REACHED-PART-2" "an unreadable answer never reaches Part 2"
STACK_RC=2
OUT=$(run_part1c)
assert_contains "$OUT" "REACHED-PART-2" "a legacy daemon carries on as before (#15970)"
STACK_RC=0
STACK_LINE="LOOM-PR-STACK state=no-stack pr=44"
OUT=$(run_part1c)
assert_contains "$OUT" "REACHED-PART-2" "a flat PR goes on to Part 2"

echo "Test 12: asked about the ROOT itself, Part 1c lets it through to Part 2 (judge #15994 finding 1)"
STACK_LINE="LOOM-PR-STACK state=stacked pr=12 root=12 root_head=1111111111111111111111111111111111111111 root_base=main root_branch=feat/a members=12 tips=1 tip=51 draft=0 fork=0 mergeable=MERGEABLE lane=approved labels=loom:pr root_state=ok lines=+1/-0 files=1 files_capped=0"
OUT=$(run_part1c 12)
assert_contains "$OUT" "REACHED-PART-2" "the root of a healthy stack reaches Part 2"
assert_lacks "$OUT" "SKIP #12" "the root is not skipped as stacked on itself"
assert_contains "$OUT" "#12 IS the root of its stack" "says it is the root"
STACK_LINE="${STACK_LINE/pr=12/pr=44}"
OUT=$(run_part1c 44)
assert_lacks "$OUT" "REACHED-PART-2" "a member of that same stack is still skipped"

echo "Test 13: the notice is posted only where Guide acts (judge #15994 finding 2)"
mkline() { STACK_LINE="LOOM-PR-STACK state=stacked pr=44 root=12 root_head=1111111111111111111111111111111111111111 root_base=main root_branch=feat/x members=3 tips=1 tip=44 draft=$4 fork=0 mergeable=MERGEABLE lane=$1 labels=$2 root_state=$3 lines=+1/-0 files=1 files_capped=0"; }
for spec in "approved loom:pr draft 1" "review loom:review-requested draft 1" "claimed loom:treating draft 1" "changes-requested loom:changes-requested draft 1"; do
    read -r lane labels state d <<<"$spec"
    mkline "$lane" "$labels" "$state" "$d"; : >"$WORK/comments-12.json"
    run_notice 44
    if [[ "$(posts)" -eq 1 ]]; then pass "draft root in lane $lane: one notice"; else fail "draft root in lane $lane must get a notice"; fi
done
for spec in "held loom:operator draft 1" "approved loom:pr conflicting 0" "review loom:review-requested conflicting 0"; do
    read -r lane labels state d <<<"$spec"
    mkline "$lane" "$labels" "$state" "$d"; : >"$WORK/comments-12.json"
    run_notice 44
    if [[ "$(posts)" -eq 0 ]]; then pass "$lane root ($state): no notice, Guide does not act there"; else fail "$lane root ($state) must not get a notice naming Guide as owner"; fi
done

echo
echo "$TESTS_RUN tests, $TESTS_FAILED failed"
[[ "$TESTS_FAILED" -eq 0 ]]
