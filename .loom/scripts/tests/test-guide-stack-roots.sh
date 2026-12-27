#!/usr/bin/env bash
# test-guide-stack-roots.sh - #15970: Guide owns the root of a stack whose root
# cannot progress, and acts ONCE per chain per root head sha.
#
# Extract-and-execute (#7979): the SHIPPED helpers of guide.md's "Stack Roots"
# section are pulled from the file by name and run with `gh`, `loom-daemon`
# and `post-comment.sh` stubbed (`jq` stays real). Scenarios (the 2026-11-29
# incident: a 12-PR chain rooted at draft #12):
#   (a) draft+unlabelled+conflicting root, Doctor routing enabled => marked
#       ready, routed to Doctor with the conflict pair, one act comment;
#   (b) draft+unlabelled root => marked ready, sent to review;
#   (c) unlabelled, not a draft => sent to review, no `gh pr ready`;
#   (d) a second pass at the same root head => silent;
#   (e) held / frozen / external / in-lane roots => nothing at all (no read,
#       no comment: hard exclusion forbids even a comment);
#   (f) a fork's branch => one ranked operator decision, no un-draft;
#   (g) conflict routing not `enabled` => the decision, no label write;
#   (h) a root that already carries a decision => no second ask;
#   (i) a failed label write or `gh pr ready` => the decision;
#   (j) the sweep skips silently when the resolver cannot answer, and acts
#       on each stranded chain exactly once;
#   (k) a resolver that did not run at all (any exit but 0 or 5 — a worker
#       binary without `pr-stack` exits 2) says so in one line and acts on
#       nothing; an empty exit-0 answer is a quiet "no stranded roots"
#       (#16814).
# Every operator ask is a `operator-decision apply` with valid decision JSON
# (label-state-machine.md: never a bare loom:operator).
#
# Hermetic: no network, no forge, no tokens.
#
# Usage:
#   ./.loom/scripts/tests/test-guide-stack-roots.sh

# SC2034: knobs are read by the stubs. SC2016: backticks are Markdown.
# shellcheck disable=SC2034,SC2016

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../../.claude/commands/loom" && pwd)"
else
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../.claude/commands/loom" && pwd)"
fi
GUIDE_MD="$PROMPT_DIR/guide-unblocking-pr.md"
GUIDE_UNBLOCKING_MD="$PROMPT_DIR/guide-unblocking.md"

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

for fn in pr_stack_field stack_root_body_has stack_root_has_marker guide_stack_root_decide guide_stack_root guide_stack_roots; do
    echo "Test 1: the shipped helper $fn exists"
    FOUND="$(sed -n "/^${fn}() {\$/,/^}\$/p" "$GUIDE_MD")"
    if [[ -n "$FOUND" ]]; then pass "$fn extracted"; else fail "$fn not found in $GUIDE_MD"; fi
    eval "$FOUND"
done

echo "Test 2: the shipped helpers never apply a bare operator hold"
SWEEP_BODY="$(declare -f guide_stack_root)$(declare -f guide_stack_root_decide)"
assert_lacks "$SWEEP_BODY" 'add-label "loom:operator"' "never adds loom:operator by hand"
assert_contains "$SWEEP_BODY" 'operator-decision apply' "the ask is a ranked decision"
assert_contains "$SWEEP_BODY" 'loom:operator-decision:start' "one hold per decision: an existing decision is left alone"

# Canonical: on macOS mktemp answers under /var, a symlink to /private/var, and
# the hermetic check below compares against what `readlink -f` resolves to.
WORK=$(mktemp -d) || exit 1
WORK=$(cd "$WORK" && pwd -P) || exit 1
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/.loom/scripts"
cat >"$WORK/.loom/scripts/post-comment.sh" <<'EOF'
#!/usr/bin/env bash
echo "post-comment $1 $2" >>"$CALLS"
mkdir -p "$COMMENTS"
jq -n --arg b "$4" --argjson old "$(cat "$COMMENTS/$1.json" 2>/dev/null || printf '[]')" \
    '$old + [{body:$b}]' >"$COMMENTS/$1.next"
mv "$COMMENTS/$1.next" "$COMMENTS/$1.json"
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
export CALLS="$WORK/calls.log" COMMENTS="$WORK/comments"
mkdir -p "$COMMENTS"

# Knobs (unset = the happy path): READY_FAIL, EDIT_FAIL, DECISION_FAIL, ROUTE.
gh() {
    echo "gh $*" >>"$CALLS"
    case "${1:-} ${2:-} ${4:-} ${5:-}" in
        "pr view --json comments")
            printf '{"comments":%s}' "$(cat "$COMMENTS/$3.json" 2>/dev/null || printf '[]')" \
                | jq -r "${*: -1}" 2>/dev/null || echo "false" ;;
        "pr view --json body")
            cat "$WORK/body-$3" 2>/dev/null || printf '' ;;
        *) : ;;
    esac
    case "${1:-} ${2:-}" in
        "pr ready") [[ -z "${READY_FAIL:-}" ]] ;;
        "pr edit") [[ -z "${EDIT_FAIL:-}" ]] ;;
        *) return 0 ;;
    esac
}

loom-daemon() {
    echo "loom-daemon $*" >>"$CALLS"
    case "${1:-} ${2:-}" in
        "forge pr-stack")
            cat "$ROOTS" 2>/dev/null
            return "${ROOTS_RC:-0}" ;;
        "park-record guide-conflict-route")
            printf '%s\n' "${ROUTE:-enabled}" ;;
        "operator-decision apply")
            cat >"$WORK/decision-$3.json"
            echo "decision-stdin $3" >>"$CALLS"
            [[ -z "${DECISION_FAIL:-}" ]] ;;
        *) return 1 ;;
    esac
}

export GH_READ=gh
ROOTS="$WORK/roots.txt"
: >"$ROOTS"

# line <root> <draft> <fork> <mergeable> <lane> <labels> <state> — one
# resolver line, newline-terminated as the verb prints it.
line() {
    printf 'LOOM-PR-STACK state=stacked root=%s root_head=%040d root_base=main root_branch=feat/a members=12 tips=1 tip=51 draft=%s fork=%s mergeable=%s lane=%s labels=%s root_state=%s lines=+95864/-19 files=143 files_capped=0\n' \
        "$1" "$1" "$2" "$3" "$4" "$5" "$6" "$7"
}
ROOT12=$(line 12 1 0 CONFLICTING unowned - draft+unlabelled+conflicting)

# act <LINE> — runs the shipped act on one resolver line; OUT and LOG result.
act() {
    : >"$CALLS"
    OUT=$(
        cd "$WORK" || exit 1
        guide_stack_root "$1"
    )
    LOG=$(cat "$CALLS")
}
posts() { grep -c "^post-comment " "$CALLS" 2>/dev/null || true; }
decisions() { grep -c "^loom-daemon operator-decision apply " "$CALLS" 2>/dev/null || true; }
other_calls() { grep -cvE '^loom-daemon forge pr-stack' "$CALLS" 2>/dev/null || true; }

echo "Test 3: a draft, unlabelled, conflicting root => ready, then Doctor with the conflict pair"
act "$ROOT12"
assert_contains "$LOG" "gh pr ready 12" "marked ready first"
assert_contains "$LOG" "loom-daemon park-record guide-conflict-route --base-ref main" "asks whether Doctor conflict routing is enabled"
assert_contains "$LOG" "gh pr edit 12 --add-label loom:changes-requested --add-label loom:merge-conflict" "routed to Doctor with the conflict-handoff pair"
if [[ "$(posts)" -eq 1 && "$(decisions)" -eq 0 ]]; then pass "one act comment, no operator ask"; else fail "expected 1 comment and 0 decisions, got $(posts) and $(decisions)"; fi
assert_contains "$OUT" "stack root #12: draft+unlabelled+conflicting -> Doctor, with the conflict" "says what it did"
BODY=$(jq -r '.[0].body' "$COMMENTS/12.json")
HEAD12=$(printf '%040d' 12)
if [[ "$BODY" == "<!-- loom:guide-stack-root root=12 head=$HEAD12 -->"* ]]; then
    pass "the act comment opens with the marker keyed on (root, root head sha)"
else
    fail "the act comment must open with the marker: $BODY"
fi
assert_contains "$BODY" "12 open PRs are stacked on #12" "names the chain"
assert_lacks "$BODY" 'loom:operator' "the act comment is not an operator ask"

echo "Test 4: a second pass at the same root head is silent"
act "$ROOT12"
if [[ "$(posts)" -eq 0 && "$(decisions)" -eq 0 ]] && ! grep -qE "gh pr (ready|edit)" "$CALLS"; then pass "no second act"; else fail "acted twice: $LOG"; fi
assert_contains "$OUT" "already handled at this head" "says the root was already handled"

echo "Test 5: a draft, unlabelled root with no conflict => ready, then review"
act "$(line 20 1 0 MERGEABLE unowned - draft+unlabelled)"
assert_contains "$LOG" "gh pr ready 20" "marked ready"
assert_contains "$LOG" "gh pr edit 20 --add-label loom:review-requested" "sent to review, root-first"
if [[ "$(decisions)" -eq 0 ]]; then pass "no operator ask"; else fail "unexpected operator ask"; fi
assert_contains "$OUT" "-> review, root-first" "says where it went"

echo "Test 6: an unlabelled root that is not a draft => review, with no gh pr ready"
act "$(line 30 0 0 MERGEABLE unowned - unlabelled)"
assert_lacks "$LOG" "gh pr ready 30" "nothing to un-draft"
assert_contains "$LOG" "gh pr edit 30 --add-label loom:review-requested" "sent to review"

echo "Test 7: a held, frozen, external or in-lane root gets nothing — not even a read"
for case in "held loom:operator conflicting" "held loom:operator draft" "frozen loom:frozen draft" "external external draft" "review loom:review-requested conflicting" "approved loom:pr conflicting" "claimed loom:treating conflicting"; do
    read -r lane labels state <<<"$case"
    act "$(line 40 1 0 CONFLICTING "$lane" "$labels" "$state")"
    if [[ -z "$LOG" && -z "$OUT" ]]; then pass "$lane root: nothing read, nothing written"; else fail "$lane root must be left alone: $LOG"; fi
done

echo "Test 7b: a DRAFT root already in a lane is un-drafted, comment only, no label (judge #15994 finding 2)"
ROOTN=40
for case in "approved loom:pr" "review loom:review-requested" "claimed loom:treating" "changes-requested loom:changes-requested"; do
    read -r lane labels <<<"$case"
    ROOTN=$((ROOTN + 1))
    act "$(line "$ROOTN" 1 0 MERGEABLE "$lane" "$labels" draft)"
    assert_contains "$LOG" "gh pr ready $ROOTN" "$lane draft root: marked ready"
    if [[ "$(posts)" -eq 1 ]] && ! grep -qE "gh pr edit|operator-decision" "$CALLS"; then pass "$lane draft root: one comment, no label write, no ask"; else fail "$lane draft root: expected comment only: $LOG"; fi
done

echo "Test 8: a fork's branch => one ranked operator decision, and no un-draft"
act "$(line 50 1 1 MERGEABLE unowned - draft+unlabelled)"
if [[ "$(decisions)" -eq 1 ]]; then pass "exactly one operator decision"; else fail "expected 1 decision, got $(decisions)"; fi
assert_lacks "$LOG" "gh pr ready 50" "Guide never un-drafts a fork's branch"
assert_lacks "$LOG" "gh pr edit 50" "no label is written"
if jq -e '(.question | length) > 0 and (.options | length) == 2 and .recommended == .options[0].id and all(.options[]; (.why | length) > 0)' "$WORK/decision-50.json" >/dev/null; then
    pass "the decision is valid decision JSON (2 ranked options, a why each)"
else
    fail "the operator ask is not valid decision JSON: $(cat "$WORK/decision-50.json")"
fi
assert_contains "$(cat "$WORK/decision-50.json")" 'Guide could not act on a fork' "the decision says what Guide could not do"

echo "Test 9: a root that already carries a decision is not asked twice"
printf 'x\n<!-- loom:operator-decision:start -->\n' >"$WORK/body-50"
act "$(line 50 1 1 MERGEABLE unowned - draft+unlabelled)"
if [[ "$(decisions)" -eq 0 ]]; then pass "no second ask"; else fail "asked twice on one root"; fi
assert_contains "$OUT" "already carries an operator decision" "says why"
rm -f "$WORK/body-50"

echo "Test 10: conflict routing not enabled => the decision, no label write"
ROUTE=disabled
act "$(line 60 0 0 CONFLICTING unowned - conflicting)"
if [[ "$(decisions)" -eq 1 ]]; then pass "one operator decision"; else fail "expected 1 decision, got $(decisions)"; fi
assert_lacks "$LOG" "gh pr edit 60" "no label is written when routing is disabled"
assert_contains "$(cat "$WORK/decision-60.json")" 'conflict routing answered: disabled' "the decision names what answered"
ROUTE=

echo "Test 11: a failed label write, or a failed gh pr ready => the decision"
EDIT_FAIL=1
act "$(line 70 0 0 MERGEABLE unowned - unlabelled)"
if [[ "$(decisions)" -eq 1 ]]; then pass "a failed label write becomes one decision"; else fail "expected 1 decision, got $(decisions)"; fi
assert_lacks "$LOG" "post-comment 70" "no act comment when nothing was routed"
EDIT_FAIL=
READY_FAIL=1
act "$(line 80 1 0 MERGEABLE unowned - draft+unlabelled)"
if [[ "$(decisions)" -eq 1 ]]; then pass "a failed gh pr ready becomes one decision"; else fail "expected 1 decision, got $(decisions)"; fi
assert_lacks "$LOG" "gh pr edit 80" "nothing is routed under a root still in draft"
READY_FAIL=

echo "Test 12: the sweep acts once per stranded chain, and skips when the resolver cannot answer"
{
    line 90 1 0 MERGEABLE unowned - draft+unlabelled
    line 91 1 0 MERGEABLE frozen loom:frozen draft
    line 92 0 0 MERGEABLE unowned - unlabelled
} >"$ROOTS"
: >"$CALLS"
SWEEP_OUT=$(cd "$WORK" && guide_stack_roots)
LOG=$(cat "$CALLS")
assert_contains "$LOG" "loom-daemon forge pr-stack --roots" "one resolver read for the whole repo"
assert_contains "$LOG" "gh pr edit 90 --add-label loom:review-requested" "acted on root #90"
assert_contains "$LOG" "gh pr edit 92 --add-label loom:review-requested" "acted on root #92"
assert_lacks "$LOG" "91" "never touched the frozen chain"
if [[ "$(posts)" -eq 2 ]]; then pass "one act comment per stranded chain"; else fail "expected 2 comments, got $(posts)"; fi
: >"$CALLS"
SWEEP_OUT=$(cd "$WORK" && guide_stack_roots)
LOG=$(cat "$CALLS")
if [[ "$(posts)" -eq 0 ]]; then pass "a second sweep posts nothing"; else fail "the sweep is not idempotent ($(posts))"; fi
: >"$ROOTS"
ROOTS_RC=5
: >"$CALLS"
SWEEP_OUT=$(cd "$WORK" && guide_stack_roots)
# The resolver call itself is logged; nothing else may be.
if [[ -z "$(grep -vE '^loom-daemon forge pr-stack' "$CALLS")" && -z "$SWEEP_OUT" ]]; then
    pass "an unanswered resolver: nothing read, nothing written"
else
    fail "the sweep must skip on exit 5: $(cat "$CALLS") $SWEEP_OUT"
fi

echo "Test 12b: a resolver that did not run says so, and acts on nothing (#16814)"
: >"$ROOTS"
ROOTS_RC=2
: >"$CALLS"
SWEEP_OUT=$(cd "$WORK" && guide_stack_roots)
assert_contains "$SWEEP_OUT" "Guide: stack-root check unavailable (loom-daemon forge pr-stack --roots exited 2)" "names the check that did not run and its exit status"
if [[ "$(other_calls)" -eq 0 ]]; then
    pass "no gh or post call on an unavailable check"
else
    fail "an unavailable check must act on nothing: $(cat "$CALLS")"
fi
line 95 0 0 MERGEABLE unowned - unlabelled >"$ROOTS"
: >"$CALLS"
SWEEP_OUT=$(cd "$WORK" && guide_stack_roots)
assert_contains "$SWEEP_OUT" "stack-root check unavailable" "rows printed under a non-zero exit are not an answer"
if [[ "$(other_calls)" -eq 0 ]]; then
    pass "rows under a non-zero exit are not acted on"
else
    fail "acted on rows the resolver did not vouch for: $(cat "$CALLS")"
fi
: >"$ROOTS"
ROOTS_RC=0
: >"$CALLS"
SWEEP_OUT=$(cd "$WORK" && guide_stack_roots)
assert_lacks "$SWEEP_OUT" "stack-root check unavailable" "an empty exit-0 answer is a quiet no-stranded-roots"
if [[ "$(other_calls)" -eq 0 && -z "$SWEEP_OUT" ]]; then
    pass "nothing to act on, nothing said"
else
    fail "an empty answer must read as quiet: $(cat "$CALLS") $SWEEP_OUT"
fi
ROOTS_RC=

echo "Test 14: the shipped cycle driver reaches guide_stack_roots (judge #15994 finding 1)"
if [[ -d "$SCRIPTS_DIR/../../.agents/skills" ]]; then
    GUIDE_UNBLOCKING_SKILL="$SCRIPTS_DIR/../../.agents/skills/loom-guide/references/guide-unblocking.md"
else
    GUIDE_UNBLOCKING_SKILL="$SCRIPTS_DIR/../.agents/skills/loom-guide/references/guide-unblocking.md"
fi
for f in "$GUIDE_UNBLOCKING_MD" "$GUIDE_UNBLOCKING_SKILL"; do
    [[ -f "$f" ]] || continue
    DRIVER="$(sed -n '/^check_and_unblock() {$/,/^}$/p' "$f")"
    if grep -qE '^[[:space:]]+guide_stack_roots([[:space:]]|$)' <<<"$DRIVER"; then
        pass "check_and_unblock invokes guide_stack_roots ($(basename "$f"))"
    else
        fail "check_and_unblock never calls guide_stack_roots ($f)"
    fi
done

echo
echo "$TESTS_RUN tests, $TESTS_FAILED failed"
[[ "$TESTS_FAILED" -eq 0 ]]
