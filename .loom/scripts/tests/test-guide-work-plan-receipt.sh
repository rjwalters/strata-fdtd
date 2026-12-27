#!/usr/bin/env bash
# test-guide-work-plan-receipt.sh - Regression test for issue #14204
#
# update_work_plan() reported its outcome only through `echo` + exit status
# (1 = current / debounced / provenance-refused, 0 = spliced), and the docs-PR
# body was a fixed heredoc claiming
# "WORK_PLAN.md: Regenerated backlog snapshot from current GitHub label
# state" no matter what had actually happened. A debounced or
# provenance-refused tick therefore filed PRs whose body asserted a
# regeneration that never occurred, and any "unchanged / matches live
# labels" claim in a docs PR was free text written by the LLM with no
# machine-recorded receipt to contradict it.
#
# The #14204 fix makes the outcome machine-recorded:
#   - update_work_plan() classifies each of its return points into the global
#     WORK_PLAN_RECEIPT (`written` / `current` /
#     `debounced (elapsed <X>s < window <Y>s)` / `provenance-refused` /
#     `write-failed`), and fingerprints the rendered body into
#     WORK_PLAN_RENDER_HASH (first 12 hex of its sha256).
#   - The tick initializes WORK_PLAN_RECEIPT="NOT RUN" before calling, so a
#     tick that never reached the function is visible rather than silent.
#   - Step 5 is one command, `loom-daemon guide create-docs-pr` (#15851). The
#     verb renders the receipt file's values as the PR body's
#     `- **WORK_PLAN check**: <receipt> (render-hash <hash>, <UTC time>)`
#     line — the body's ONLY plan-status claim — replacing the fixed bullet.
#     Until #15851 that splice lived in a 274-line inline bash function that
#     the Codex runtime read as a spec and hand-wrote around, so the line
#     never reached its PRs.
#   - #17358: the `written` receipt is the splice verb's. The prompt used to
#     hash the body inline and hand the result to `work-plan-receipt record`,
#     which persisted whatever it was given, including a hash of the STAMPED
#     region: syntactically valid, and it fails Judge's #15220 gate. The verb
#     now derives the hash from the plan body it wrote, records the receipt
#     itself and prints the hash; `record` refuses `written`. The inline hash
#     remains for the outcomes that do not write.
#
# Verifies that:
#   1. guide.md's update_work_plan() sets WORK_PLAN_RECEIPT at each of its
#      outcome branches and computes the render hash for the ones that do
#      not write; the `written` branch captures the verb's hash instead and
#      never records that outcome itself.
#   2. The NOT RUN default exists (documented tick initialization), and a
#      tick with no receipt file renders NOT RUN / none.
#   3. Step 5 names the verb, guide.md carries no inline create_docs_pr() or
#      `gh pr create` to hand-write around, and THE VERB, executed against a
#      stub gh, hands `gh pr create` a body with the template, exactly one
#      receipt line and the footer — for a written, a debounced and a
#      never-run tick.
#   4. The role text carries the no-free-text rule (Step 5 prose + the
#      phase's Constraints list).
#   5. THE RECEIPTS, executed rather than grepped: the exact assignment and
#      verb-call lines extracted VERBATIM from guide.md, evaluated in a sandbox
#      against fixture values, produce each classification. Since #15219 the
#      receipt file is owned by `loom-daemon guide work-plan-receipt`, which
#      this suite runs for real from the pinned binary.
#   6. The render-hash line computes the real sha256 prefix of the body, and
#      THE VERB's derived hash for a stamped splice of that same body is the
#      same stamp-free value (#17358). 6d (#17505): a standalone marker pair
#      whose preamble quotes the marker strings inline splices; a second
#      standalone marker line still refuses. 6e drives the shipped Step 3
#      update with that preamble in LF/CRLF and verbatim checkouts and
#      checks that a pending work-log edit survives through Step 5, even
#      when a proposed splice would introduce an extra marker.
#   7. The generated SKILL.md mirror is in sync (#14204).
#
# Needs a BUILT loom-daemon (lib/require-daemon-bin.sh): since #15851 the
# body under test is produced by the binary, so this suite is wired in the
# "Native Port Suites" CI job and FAILS, never skips, without one.
#
# Hermetic apart from that binary: greps + sandboxed eval of extracted lines
# + a stub gh and stub lock/telemetry scripts. No forge, network, or real
# `gh` calls.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
# guide.md is shipped (installed at .claude/commands/loom/guide-documents.md), so
# resolve it the way each layout actually lays it out: the installed path
# first (consumer repos, and Loom's own dogfooded checkout), falling back
# to the defaults/ source-tree path (a bare source checkout with no
# .claude/commands/loom/ copy yet). See issue #6194 / #6241.
if [[ -f "$REPO_ROOT/.claude/commands/loom/guide-documents.md" ]]; then
    GUIDE_MD="$REPO_ROOT/.claude/commands/loom/guide-documents.md"
else
    GUIDE_MD="$REPO_ROOT/defaults/.claude/commands/loom/guide-documents.md"
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# Local assert_eq kept: takes (actual, expected, msg); shared assert_eq is (expected, actual, msg).
assert_eq() {
    local actual="$1" expected="$2" msg="$3"
    if [[ "$actual" == "$expected" ]]; then pass "$msg"; else fail "$msg (got '$actual', expected '$expected')"; fi
}

if [[ ! -f "$GUIDE_MD" ]]; then
    echo -e "${RED}FATAL${NC}: guide.md not found at $GUIDE_MD"
    exit 1
fi

# ---------------------------------------------------------------------------
# The binary under test: Step 5's verb is what renders the PR body.
# ---------------------------------------------------------------------------
# shellcheck source=lib/require-daemon-bin.sh
source "$SCRIPT_DIR/lib/require-daemon-bin.sh"
# shellcheck source=lib/guide-docs-pr-fixture.sh
source "$SCRIPT_DIR/lib/guide-docs-pr-fixture.sh"
loom_test_guide_docs_pr_daemon "$SCRIPTS_DIR"

SANDBOX="$(mktemp -d)"
trap 'rm -rf "$SANDBOX"' EXIT

# ---------------------------------------------------------------------------
# Test 1: update_work_plan() records a receipt at each of its outcomes
# ---------------------------------------------------------------------------
echo "Test 1: update_work_plan() sets WORK_PLAN_RECEIPT at every outcome branch"

UWP_BODY="$(awk '/^update_work_plan\(\) \{/{flag=1} flag{print} /^\}/{if(flag){exit}}' "$GUIDE_MD")"
if [[ -n "$UWP_BODY" ]]; then
    pass "extracted update_work_plan() from guide.md"
else
    fail "could not extract update_work_plan() from guide.md"
fi

assert_contains "$UWP_BODY" 'record_work_plan_receipt "current"' \
    "the no-change fast path records receipt 'current'"
assert_contains "$UWP_BODY" 'record_work_plan_receipt "debounced (elapsed ${elapsed}s < window ${debounce_secs}s)"' \
    "the debounce suppression records receipt 'debounced' with elapsed vs window figures"
assert_contains "$UWP_BODY" 'record_work_plan_receipt "provenance-refused"' \
    "the provenance gate records receipt 'provenance-refused'"
assert_contains "$UWP_BODY" 'record_work_plan_receipt "write-failed"' \
    "a failed splice records receipt 'write-failed' instead of leaving a stale value"

# #17358: the `written` receipt is the splice verb's. The prompt neither
# records that outcome nor hashes the written region: on success it captures
# the hash the verb derived, and only then classifies the tick.
assert_not_contains "$UWP_BODY" 'record_work_plan_receipt "written"' \
    "the prompt never records 'written' through work-plan-receipt record: the splice verb does (#17358)"
assert_contains "$UWP_BODY" 'if ! splice_result="$(splice_plan_body "$spliced_region")"; then' \
    "the splice call's output — the hash the verb derived — is captured, and its failure is the write-failed branch (#17358)"
assert_contains "$UWP_BODY" 'WORK_PLAN_RENDER_HASH="$splice_result"' \
    "a written plan's render hash is the verb's, never a hash the prompt computed (#17358)"
assert_contains "$UWP_BODY" 'WORK_PLAN_RECEIPT="written"' \
    "a successful splice still classifies the tick as 'written'"
WRITTEN_SPLICE_LINE="$(grep -nF 'splice_result="$(splice_plan_body "$spliced_region")"' <<<"$UWP_BODY" | cut -d: -f1)"
WRITTEN_ASSIGN_LINE="$(grep -nF 'WORK_PLAN_RECEIPT="written"' <<<"$UWP_BODY" | head -1 | cut -d: -f1)"
if [[ -n "$WRITTEN_SPLICE_LINE" && -n "$WRITTEN_ASSIGN_LINE" && "$WRITTEN_SPLICE_LINE" -lt "$WRITTEN_ASSIGN_LINE" ]]; then
    pass "the tick is classified 'written' only after the splice verb succeeded"
else
    fail "WORK_PLAN_RECEIPT=\"written\" must follow the successful splice (splice at ${WRITTEN_SPLICE_LINE:-none}, assignment at ${WRITTEN_ASSIGN_LINE:-none})"
fi
assert_contains "$UWP_BODY" 'WORK_PLAN_RENDER_HASH="$(printf' \
    "update_work_plan() fingerprints the rendered body into WORK_PLAN_RENDER_HASH for the outcomes that do not write"
assert_contains "$UWP_BODY" 'cut -c1-12' \
    "the render hash is truncated to its first 12 hex characters"
assert_contains "$UWP_BODY" 'WORK_PLAN_RENDER_HASH="$(printf '"'"'%s\n'"'"' "$new_body" | { sha256sum' \
    "the only hash the prompt computes is of the rendered body — never of the stamped region"
if [[ "$(grep -v '^[[:space:]]*#' <<<"$UWP_BODY" | grep -c 'sha256sum')" == "1" ]]; then
    pass "exactly one inline hash remains in update_work_plan(), for the outcomes that do not write (#17358)"
else
    fail "update_work_plan() must carry exactly one inline hash line (the non-written outcomes')"
fi

# The receipt variables must NOT be declared local — the Step 5 verb cannot
# see shell state, but the same-call echo of the outcome still relies on them.
if grep -q 'local WORK_PLAN_RECEIPT\|local WORK_PLAN_RENDER_HASH' <<<"$UWP_BODY"; then
    fail "WORK_PLAN_RECEIPT/WORK_PLAN_RENDER_HASH must not be local to update_work_plan()"
else
    pass "WORK_PLAN_RECEIPT/WORK_PLAN_RENDER_HASH are globals (not declared local)"
fi

# ---------------------------------------------------------------------------
# Test 2: the NOT RUN default — a tick that never ran the check is visible
# ---------------------------------------------------------------------------
echo ""
echo "Test 2: WORK_PLAN_RECEIPT defaults to NOT RUN before the check runs"

assert_grep 'WORK_PLAN_RECEIPT="NOT RUN"' "$GUIDE_MD" \
    "the tick is documented to initialize WORK_PLAN_RECEIPT to NOT RUN before calling update_work_plan()"

# ---------------------------------------------------------------------------
# Test 3: Step 5 is the verb, and the verb renders the receipt line
# ---------------------------------------------------------------------------
echo ""
echo "Test 3: Step 5 hands the commit and the PR body to loom-daemon guide create-docs-pr"

STEP5="$(awk '/^### Step 5: Create Bundled Docs PR$/{f=1} /^### Document Maintenance Summary$/{f=0} f' "$GUIDE_MD")"
if [[ -n "$STEP5" ]]; then
    pass "extracted the Step 5 section from guide.md"
else
    fail "could not extract the Step 5 section from guide.md"
fi
assert_contains "$STEP5" 'loom-daemon guide create-docs-pr --docs-worktree "$DOCS_WT"' \
    "Step 5's code block runs the verb with the literal docs-worktree path"
assert_grep 'Never hand-write the commit or the `gh pr create` call' "$GUIDE_MD" \
    "Step 5 says not to hand-write the commit or gh pr create"
assert_not_contains "$GUIDE_MD" 'create_docs_pr() {' \
    "the inline create_docs_pr() function is gone from guide.md (#15851)"
assert_not_contains "$GUIDE_MD" '&& gh pr create' \
    "guide.md carries no inline gh pr create call to hand-write around"
# Only the fenced code, not the prose that describes what the verb avoids.
STEP5_CODE="$(awk '/^### Step 5: Create Bundled Docs PR$/{f=1} /^### Document Maintenance Summary$/{f=0} f && /^```bash[[:space:]]*$/{c=1; next} c && /^```[[:space:]]*$/{c=0; next} c' "$GUIDE_MD")"
assert_not_contains "$STEP5_CODE" 'add -A' \
    "Step 5's code never blanket-stages"
assert_not_contains "$STEP5_CODE" 'git ' \
    "Step 5's code runs no git command itself: the verb stages, commits and pushes"

# ---------------------------------------------------------------------------
# Test 3b: THE VERB, executed — the body handed to `gh pr create`
# ---------------------------------------------------------------------------
echo ""
echo "Test 3b: the verb, executed against a stub gh, renders the receipt line (#14204)"

RECEIPT_LINE_RE='^- \*\*WORK_PLAN check\*\*: '
# The #14176 adjacency the docs-only fast-path suite greps a PR body for.
CLOSING_ADJACENCY_RE='(close[sd]?|fix(es|ed)?|resolve[sd]?) #[0-9]'

tick() { # tick <n>: a fresh fixture whose tick edited WORK_LOG.md; runs the verb
    guide_docs_pr_fixture "$SANDBOX/tick-$1"
    printf '# Work Log\n\n### 2026-10-01\n\n- **PR #9**: recent\n- **PR #10**: newer\n' > "$GDP_WT/WORK_LOG.md"
}

assert_body_shape() { # assert_body_shape <label>
    local body; body="$(guide_docs_pr_body)"
    assert_eq "$(head -n 1 <<<"$body")" '<!-- loom:docs-only-fast-path -->' "$1: the fast-path marker is the first line"
    assert_eq "$(tail -n 1 <<<"$body")" '*Automated by Guide role - document maintenance phase*' "$1: the footer is the last line"
    local section
    for section in '## Summary' '### Changes' '### Context'; do
        assert_contains "$body" "$section" "$1: the body carries '$section'"
    done
    assert_eq "$(grep -cE "$RECEIPT_LINE_RE" <<<"$body")" "1" "$1: exactly one WORK_PLAN check line"
    assert_not_contains "$body" '@@WORK_PLAN_RECEIPT_LINE@@' "$1: the placeholder is fully consumed"
    assert_not_contains "$body" '**WORK_PLAN.md**: Regenerated backlog snapshot from current GitHub label state' \
        "$1: the old free-text 'Regenerated backlog snapshot' bullet is gone"
    if grep -Eq "$CLOSING_ADJACENCY_RE" <<<"$body"; then
        fail "$1: the body puts a closing keyword next to an issue reference (#14176)"
    else
        pass "$1: the body is free of closing-keyword adjacency (#14176)"
    fi
    assert_eq "$(grep -cE "$RECEIPT_LINE_RE"'.+ \(render-hash ([0-9a-f]{12}|none), [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\)$' <<<"$body")" "1" \
        "$1: the line reads '<receipt> (render-hash <12hex>|none, <UTC Z>)'"
}

# 3b-a. THE NEVER-CALLED TICK: no receipt file at all — the line must read
# NOT RUN / none, visible rather than silent.
tick a
guide_docs_pr_run
assert_eq "$GDP_RC" "0" "3b-a: a tick with a delta exits 0"
assert_body_shape "3b-a"
assert_contains "$(guide_docs_pr_body)" '- **WORK_PLAN check**: NOT RUN (render-hash none, ' \
    "3b-a: a tick that never called update_work_plan() renders 'NOT RUN (render-hash none, ...)'"
assert_eq "$(git -C "$GDP_WT" log -1 --format=%s)" 'docs: update WORK_LOG, WORK_PLAN, and README' \
    "3b-a: the commit subject is the verb's, not hand-written"
CALLS="$(cat "$GDP_CALLS")"
assert_contains "$CALLS" '--title docs: Guide document maintenance update --label loom:review-requested --body <body:' \
    "3b-a: gh pr create receives the title, the label and the body"

# 3b-b. (#14259) SEPARATE PROCESSES: Step 3 records the receipt in one
# process (the real splice verb), Step 5 renders it in another. #17358: the
# receipt carries the hash the splice derived from the body it wrote — the
# stamp-free one the #15220 gate recomputes — never the stamped region's.
tick b
GDP_STAMP='_Generated: 2026-12-10T09:00:00Z (snapshot; compare against live labels)_'
GDP_REGION='## Ready

- **#1**: First
- **#2**: Second'
printf '# Work Plan\n\n<!-- guide:plan-body:start -->\nOLD\n<!-- guide:plan-body:end -->\n' > "$GDP_WT/WORK_PLAN.md"
hash_of() { { sha256sum 2>/dev/null || shasum -a 256; } 2>/dev/null | cut -c1-12; }
# Judge's #15220 recomputation (judge-docs-only-fast-path.md, Step 5).
judge_head_hash() {
    local region body
    region="$(git -C "$1" show HEAD:WORK_PLAN.md | awk '/^<!-- guide:plan-body:start -->$/ { if (s) exit 1; s = NR; next }
         /^<!-- guide:plan-body:end -->$/   { if (!s || e) exit 1; e = NR; next }
         s && !e { print }
         END { if (!s || !e) exit 1 }')" || return 1
    body="$(printf '%s\n' "$region" | sed -e '1{/^_Generated: .* (snapshot; compare against live labels)_$/d;}')"
    printf '%s\n' "$body" | hash_of
}
GDP_STAMP_FREE="$(printf '%s\n' "$GDP_REGION" | hash_of)"
GDP_STAMPED="$(printf '%s\n%s\n' "$GDP_STAMP" "$GDP_REGION" | hash_of)"
if [[ "$GDP_STAMP_FREE" != "$GDP_STAMPED" ]]; then
    pass "3b-b: fixture — the stamp-free hash differs from the stamped region's"
else
    fail "3b-b: fixture — the stamp must change the hash (both are '$GDP_STAMP_FREE')"
fi
GDP_VERB_HASH="$("$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$GDP_WT" \
    <<<"$(printf '%s\n%s\n' "$GDP_STAMP" "$GDP_REGION")")"
assert_eq "$GDP_VERB_HASH" "$GDP_STAMP_FREE" \
    "3b-b: the splice verb prints the stamp-free hash it derived from the body it wrote"
guide_docs_pr_run
assert_eq "$GDP_RC" "0" "3b-b: the tick exits 0"
assert_body_shape "3b-b"
assert_contains "$(guide_docs_pr_body)" "- **WORK_PLAN check**: written (render-hash $GDP_STAMP_FREE, " \
    "3b-b: a receipt recorded by another process is rendered as 'written (render-hash <hash>, ...)' with the stamp-free hash"
assert_not_contains "$(guide_docs_pr_body)" "$GDP_STAMPED" \
    "3b-b: the PR body never carries the stamped region's hash"
assert_eq "$(git -C "$GDP_WT" show --name-only --format= HEAD)" $'WORK_LOG.md\nWORK_PLAN.md' \
    "3b-b: the commit carries the two edited documents and never the receipt file (staging is by exact path)"
assert_eq "$(judge_head_hash "$GDP_WT")" "$GDP_STAMP_FREE" \
    "3b-b: Judge's #15220 recomputation of the committed head region reproduces the receipt hash"
assert_eq "$(grep -c 'lock:release' "$GDP_CALLS")" "1" "3b-b: the verb released the docs-guide lock exactly once"
assert_eq "yes" "$(awk '/^telemetry:record/{t=NR} /^lock:release/{r=NR} END{print (t && r && t<r) ? "yes" : "no"}' "$GDP_CALLS")" \
    "3b-b: telemetry is recorded BEFORE the lock is released, so the record can carry the lock-hold age (#6136)"
assert_contains "$(cat "$GDP_CALLS")" '--pr 123 --duration-sec 42 --files WORK_LOG.md' \
    "3b-b: the record carries the PR number, the lock-hold age and the changed files"

# 3b-c. A debounced tick: the classification and the refused render's hash
# surface verbatim in the line — spaces, parens and `<` included.
tick c
"$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt record --docs-worktree "$GDP_WT" \
    --outcome 'debounced (elapsed 300s < window 3600s)' --render-hash 6c47a827e98f
guide_docs_pr_run
assert_eq "$GDP_RC" "0" "3b-c: the tick exits 0"
assert_body_shape "3b-c"
assert_contains "$(guide_docs_pr_body)" '- **WORK_PLAN check**: debounced (elapsed 300s < window 3600s) (render-hash 6c47a827e98f, ' \
    "3b-c: a debounced receipt renders verbatim into the PR body"

# 3b-d. An empty `receipt=` value is no outcome: the file exists and the line
# still says NOT RUN (the shell's `[ -n "$wp_file_val" ]`).
tick d
printf 'receipt=\nrender_hash=6c47a827e98f\n' > "$GDP_WT/.loom-work-plan-receipt"
guide_docs_pr_run
assert_eq "$GDP_RC" "0" "3b-d: the tick exits 0"
assert_contains "$(guide_docs_pr_body)" '- **WORK_PLAN check**: NOT RUN (render-hash none, ' \
    "3b-d: an empty receipt value falls back to NOT RUN / none"

# 3b-e. (#17358) A caller-supplied `written` receipt is refused. The hash of
# the STAMPED region is what a tick used to publish; it can no longer be
# recorded by hand, and the refused call publishes nothing.
tick e
if "$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt record --docs-worktree "$GDP_WT" \
    --outcome written --render-hash "$GDP_STAMPED" 2>/dev/null; then
    fail "3b-e: work-plan-receipt record must refuse outcome 'written'"
else
    pass "3b-e: work-plan-receipt record refuses outcome 'written'"
fi
if [[ -e "$GDP_WT/.loom-work-plan-receipt" ]]; then
    fail "3b-e: the refused call left a receipt file behind"
else
    pass "3b-e: the refused call published no receipt"
fi

# 3b-f. (#17358) A failed splice publishes no `written` receipt — not even
# an earlier one. A first splice succeeds and leaves its receipt; a second
# then faces this fixture's marker-less WORK_PLAN.md, refuses, and must take
# the stale receipt with it so nothing can be read as this call's write.
tick f
printf '# Work Plan\n\n<!-- guide:plan-body:start -->\nOLD\n<!-- guide:plan-body:end -->\n' > "$GDP_WT/WORK_PLAN.md"
"$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$GDP_WT" \
    <<<"$(printf '%s\n%s\n' "$GDP_STAMP" "$GDP_REGION")" >/dev/null
if [[ -e "$GDP_WT/.loom-work-plan-receipt" ]]; then
    pass "3b-f: fixture — the first splice left a written receipt"
else
    fail "3b-f: fixture — the first splice must leave a written receipt"
fi
echo plan > "$GDP_WT/WORK_PLAN.md"
if "$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$GDP_WT" <<<"X" 2>/dev/null; then
    fail "3b-f: a plan without the marker pair must refuse the splice"
else
    pass "3b-f: a plan without the marker pair refuses the splice"
fi
if [[ -e "$GDP_WT/.loom-work-plan-receipt" ]]; then
    fail "3b-f: a failed splice left a receipt file behind"
else
    pass "3b-f: a failed splice leaves no receipt, stale or fresh, so it can never be read as 'written'"
fi
guide_docs_pr_run
assert_eq "$GDP_RC" "0" "3b-f: the tick exits 0"
assert_contains "$(guide_docs_pr_body)" '- **WORK_PLAN check**: NOT RUN (render-hash none, ' \
    "3b-f: after a failed splice Step 5 renders NOT RUN, never 'written'"
assert_eq "$(git -C "$GDP_WT" show --name-only --format= HEAD)" 'WORK_LOG.md' \
    "3b-f: only the work log was committed"

# 3b-g. Git runs clean filters at the worktree root with the tracked path.
# Exercise both the root attributes file and a relative core.attributesFile.
for required in false true; do
    tick "filter-$required"
    attributes=.gitattributes
    if [[ "$required" == true ]]; then
        attributes=plan.attributes
        git -C "$GDP_WT" config core.attributesFile "$attributes"
    fi
    printf 'WORK_PLAN.md filter=plan\n' > "$GDP_WT/$attributes"
    printf 's/working title/canonical title/g\n' > "$GDP_WT/plan-clean.sed"
    git -C "$GDP_WT" config filter.plan.clean 'test %f = WORK_PLAN.md && sed -f plan-clean.sed'
    git -C "$GDP_WT" config filter.plan.required "$required"
    printf '<!-- guide:plan-body:start -->\nold title\n<!-- guide:plan-body:end -->\n' > "$GDP_WT/WORK_PLAN.md"
    git -C "$GDP_WT" add -- "$attributes" plan-clean.sed WORK_PLAN.md
    git -C "$GDP_WT" commit -qm 'Add plan filter fixture'
    if ! verb_hash="$(printf '%s\nworking title\n' "$GDP_STAMP" | \
        "$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$GDP_WT")"; then
        fail "3b-g (required=$required): splice with a repository-local clean filter"
        continue
    fi
    guide_docs_pr_run
    assert_eq "$GDP_RC" 0 "3b-g (required=$required): create-docs-pr succeeds"
    oracle_hash="$(judge_head_hash "$GDP_WT")"
    assert_eq "$oracle_hash" "$(printf 'canonical title\n' | hash_of)" \
        "3b-g (required=$required): Git committed the filtered plan"
    assert_eq "$verb_hash" "$oracle_hash" "3b-g (required=$required): splice prints the committed hash"
    assert_contains "$(guide_docs_pr_body)" "- **WORK_PLAN check**: written (render-hash $oracle_hash, " \
        "3b-g (required=$required): the PR receipt carries the committed hash"
done

# If the required filter itself fails, preserve even uncommitted plan text
# and leave Step 5 with neither an index change nor a stale written receipt.
printf 'uncommitted footer\n' >> "$GDP_WT/WORK_PLAN.md"
cp "$GDP_WT/WORK_PLAN.md" "$GDP_SANDBOX/plan-before"
before_index="$(git -C "$GDP_WT" rev-parse :WORK_PLAN.md)"
git -C "$GDP_WT" config filter.plan.clean false
if "$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$GDP_WT" <<<"different title" 2>/dev/null; then
    fail "3b-g: a failed required filter must refuse the splice"
else
    pass "3b-g: a failed required filter refuses the splice"
fi
if cmp -s "$GDP_SANDBOX/plan-before" "$GDP_WT/WORK_PLAN.md" && [[ ! -e "$GDP_WT/.loom-work-plan-receipt" ]]; then
    pass "3b-g: filter failure preserves the working plan and clears the previous receipt"
else
    fail "3b-g: filter failure must preserve the working plan and clear the previous receipt"
fi
assert_eq "$(git -C "$GDP_WT" rev-parse :WORK_PLAN.md)" "$before_index" \
    "3b-g: the failed preview preserves the real index entry"

# ---------------------------------------------------------------------------
# Test 4: the no-free-text rule is stated in the role text
# ---------------------------------------------------------------------------
echo ""
echo "Test 4: the role text forbids plan-status claims outside the receipt line"

assert_grep "is the PR body's only plan-status" "$GUIDE_MD" \
    "Step 5's prose states the check line is the PR body's only plan-status claim"
assert_grep "states WORK_PLAN's status only through the" "$GUIDE_MD" \
    "the phase Constraints list carries the no-free-text rule (#14204)"
assert_grep 'free-text a claim like "WORK_PLAN.md is' "$GUIDE_MD" \
    "the rule names the forbidden free-text form explicitly"

# ---------------------------------------------------------------------------
# Test 5: THE RECEIPTS, executed — extracted lines evaluated verbatim
# ---------------------------------------------------------------------------
echo ""
echo "Test 5: extracted receipt lines, evaluated in a sandbox, classify each outcome"

# The receipt helpers, extracted verbatim from guide.md for the sandbox.
RECORD_FN="$(awk '/^record_work_plan_receipt\(\) \{/{flag=1} flag{print} /^\}/{flag=0}' "$GUIDE_MD")"
READ_FN="$(awk '/^read_work_plan_receipt_field\(\) \{/{flag=1} flag{print} /^\}/{flag=0}' "$GUIDE_MD")"
if [[ -n "$RECORD_FN" && -n "$READ_FN" ]]; then
    pass "extracted record_work_plan_receipt()/read_work_plan_receipt_field() from guide.md"
else
    fail "could not extract the receipt helper functions from guide.md"
fi

# 5c. The debounced receipt assignment, extracted from update_work_plan(),
# composes its elapsed/window figures from the live arithmetic variables.
DEBOUNCED_LINE="$(grep -m1 'record_work_plan_receipt "debounced' "$GUIDE_MD" | sed 's/^[[:space:]]*//')"
SANDBOX_RUN="$SANDBOX/debounced"
mkdir -p "$SANDBOX_RUN"
{
    printf 'DOCS_WT=%q\n' "$SANDBOX_RUN"
    printf '%s\n' "$RECORD_FN"
    printf 'elapsed=300\ndebounce_secs=3600\n'
    printf '%s\n' "$DEBOUNCED_LINE"
    printf '%s\n' 'printf "%s\n" "$WORK_PLAN_RECEIPT"'
} > "$SANDBOX_RUN/run.sh"
RESULT="$(bash "$SANDBOX_RUN/run.sh")"
assert_eq "$RESULT" "debounced (elapsed 300s < window 3600s)" \
    "the extracted debounced assignment composes elapsed/window from the tick's arithmetic"

# 5i. The writer, run as its OWN process, then the reader in a SECOND process.
SANDBOX_RUN="$SANDBOX/cross-process"
mkdir -p "$SANDBOX_RUN"
{
    printf 'DOCS_WT=%q\n' "$SANDBOX_RUN"
    printf '%s\n' "$RECORD_FN"
    printf 'WORK_PLAN_RENDER_HASH=cafe00112233\n'
    printf '%s\n' 'record_work_plan_receipt "write-failed"'
} > "$SANDBOX_RUN/step3.sh"
{
    printf 'DOCS_WT=%q\n' "$SANDBOX_RUN"
    printf '%s\n' "$RECORD_FN" "$READ_FN"
    printf '%s\n' 'printf "%s|%s|%s\n" "${WORK_PLAN_RECEIPT:-unset}" "$(read_work_plan_receipt_field receipt)" "$(read_work_plan_receipt_field render_hash)"'
} > "$SANDBOX_RUN/step5.sh"
bash "$SANDBOX_RUN/step3.sh"
RESULT="$(bash "$SANDBOX_RUN/step5.sh")"
assert_eq "$RESULT" "unset|write-failed|cafe00112233" \
    "write-failed recorded by one process is recovered by a second process"

# 5j. Entry reset: update_work_plan() clears any stale file BEFORE its first
# early return (the skipDocs one), so a stale file cannot leak. #15219: the
# reset is the verb call — an inline `rm` on the variable-built path would be
# denied by the default guard before it could run.
RESET_LINE='loom-daemon guide work-plan-receipt reset --docs-worktree "$DOCS_WT"'
FIRST_RM_LINE="$(grep -nF "$RESET_LINE" <<<"$UWP_BODY" | head -1 | cut -d: -f1)"
FIRST_RETURN_LINE="$(grep -n 'return 1' <<<"$UWP_BODY" | head -1 | cut -d: -f1)"
# The skipDocs guard must stay the function's first statement (test-guide-skip-docs.sh),
# so the reset lives INSIDE that branch (before its `return 1`) AND right after it.
RM_COUNT="$(grep -cF "$RESET_LINE" <<<"$UWP_BODY")"
if [[ "$RM_COUNT" -ge 2 && -n "$FIRST_RM_LINE" && -n "$FIRST_RETURN_LINE" && "$FIRST_RM_LINE" -lt "$FIRST_RETURN_LINE" ]]; then
    pass "update_work_plan() resets the stale receipt file (via the verb) before the skipDocs early return and again after it"
else
    fail "update_work_plan() must reset the stale receipt file before its first early return (reset at ${FIRST_RM_LINE:-none}, return at ${FIRST_RETURN_LINE:-none})"
fi
assert_not_contains "$UWP_BODY" 'rm -f ' \
    "update_work_plan() performs no inline rm — the receipt reset rides the verb (#15219)"

# ---------------------------------------------------------------------------
# Test 6: the render-hash line computes the real sha256 prefix
# ---------------------------------------------------------------------------
echo ""
echo "Test 6: the prompt's inline render hash (the outcomes that do not write) is the first 12 hex of the body's sha256"

HASH_LINE="$(grep -m1 'WORK_PLAN_RENDER_HASH="$(printf' "$GUIDE_MD" | sed 's/^[[:space:]]*//')"
SANDBOX_RUN="$SANDBOX/hash"
mkdir -p "$SANDBOX_RUN"
FIXTURE_RENDER='## Ready

- **#1234**: fixture issue'
# No trailing newline: `new_body` arrives through `$(...)`, which strips them,
# so the inline hash and the verb's derived hash (Test 6b) see the same body.
{
    printf 'new_body=%q\n' "$FIXTURE_RENDER"
    printf '%s\n' "$HASH_LINE"
    printf '%s\n' 'printf "%s\n" "$WORK_PLAN_RENDER_HASH"'
} > "$SANDBOX_RUN/run.sh"
RESULT="$(bash "$SANDBOX_RUN/run.sh")"
EXPECTED_HASH="$(printf '%s\n' "$FIXTURE_RENDER" | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-12)"
assert_eq "$RESULT" "$EXPECTED_HASH" \
    "the extracted hash assignment equals an independently computed 12-hex sha256 prefix"

# 6b. (#17358) The verb's derived hash for a STAMPED splice of that same body
# is the same stamp-free value: one render, one hash, whichever side
# computes it — and never the hash of the stamped region the verb wrote.
echo ""
echo "Test 6b: the splice verb derives the same stamp-free hash for a stamped write (#17358)"
STAMP_LINE='_Generated: 2026-12-10T09:00:00Z (snapshot; compare against live labels)_'
STAMPED_HASH="$(printf '%s\n%s\n' "$STAMP_LINE" "$FIXTURE_RENDER" | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-12)"
SPLICE_WT="$SANDBOX/hash-splice"
git init -q "$SPLICE_WT"
printf 'head\n<!-- guide:plan-body:start -->\nOLD\n<!-- guide:plan-body:end -->\ntail\n' > "$SPLICE_WT/WORK_PLAN.md"
VERB_HASH="$("$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$SPLICE_WT" \
    <<<"$(printf '%s\n%s\n' "$STAMP_LINE" "$FIXTURE_RENDER")")"
assert_eq "$VERB_HASH" "$RESULT" \
    "the verb's printed hash for a stamped write equals the prompt's inline hash of the bare body"
assert_eq "$VERB_HASH" "$EXPECTED_HASH" \
    "the verb's printed hash is the independently computed stamp-free 12-hex sha256 prefix"
if [[ "$VERB_HASH" != "$STAMPED_HASH" ]]; then
    pass "the derived hash is not the stamped region's hash ($STAMPED_HASH)"
else
    fail "the derived hash must differ from the stamped region's hash"
fi
assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$SPLICE_WT" --field receipt)" "written" \
    "the splice verb recorded outcome 'written' itself"
assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$SPLICE_WT" --field render_hash)" "$VERB_HASH" \
    "the recorded receipt carries the derived stamp-free hash"

# 6c. Compare the public verb with Judge on actual commits. An existing
# CRLF blob under text=auto is preserved by git add, even though a fresh
# path under that attribute would be normalized.
echo ""
echo "Test 6c: receipt parity with the committed WORK_PLAN.md blob"
for mode in lf crlf verbatim legacy-auto; do
    SPLICE_WT="$SANDBOX/hash-$mode"
    git init -q "$SPLICE_WT"
    git -C "$SPLICE_WT" config user.name test
    git -C "$SPLICE_WT" config user.email test@example.com
    git -C "$SPLICE_WT" config commit.gpgsign false
    git -C "$SPLICE_WT" config core.autocrlf false
    git -C "$SPLICE_WT" config core.safecrlf false
    payload=$'A\r\nB'
    case "$mode" in
        lf|crlf) attr="text eol=$mode" ;;
        clean)
            attr=filter=plan
            printf 's/working title/canonical title/g\n' > "$GDP_WT/plan-clean.sed"
            git -C "$GDP_WT" config filter.plan.clean 'sed -f plan-clean.sed'
            git -C "$GDP_WT" config filter.plan.required true
            git -C "$GDP_WT" add -- plan-clean.sed
            current_render='working title'
            ;;
        ident)
            attr=ident
            current_render='Ticket $Id$'
            ;;
        verbatim) attr=-text; payload=$'A\001CR\001\r\nB' ;;
        legacy-auto) attr=-text ;;
    esac
    printf 'WORK_PLAN.md %s\n' "$attr" > "$SPLICE_WT/.gitattributes"
    printf 'head\n<!-- guide:plan-body:start -->\nOLD\r\n<!-- guide:plan-body:end -->\ntail\n' > "$SPLICE_WT/WORK_PLAN.md"
    git -C "$SPLICE_WT" add -- .gitattributes WORK_PLAN.md
    git -C "$SPLICE_WT" commit -qm base
    if [[ "$mode" == crlf ]]; then
        rm -- "$SPLICE_WT/WORK_PLAN.md"
        git -C "$SPLICE_WT" checkout-index -- WORK_PLAN.md
        assert_eq "$(grep -F '<!-- guide:plan-body:start -->' "$SPLICE_WT/WORK_PLAN.md")" \
            $'<!-- guide:plan-body:start -->\r' "6c ($mode): Git checked out a CRLF marker line"
    elif [[ "$mode" == legacy-auto ]]; then
        printf 'WORK_PLAN.md text=auto\n' > "$SPLICE_WT/.gitattributes"
    fi
    before_index="$(git -C "$SPLICE_WT" rev-parse :WORK_PLAN.md)"
    if ! VERB_HASH="$(printf '%s\n%s\n' "$STAMP_LINE" "$payload" | \
        "$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$SPLICE_WT")"; then
        fail "6c ($mode): the splice must accept these inputs"
        continue
    fi
    assert_eq "$(git -C "$SPLICE_WT" rev-parse :WORK_PLAN.md)" "$before_index" \
        "6c ($mode): the splice leaves the real Git index untouched"
    git -C "$SPLICE_WT" add -- WORK_PLAN.md
    git -C "$SPLICE_WT" commit -qm splice
    oracle_hash="$(judge_head_hash "$SPLICE_WT")"
    assert_eq "$VERB_HASH" "$oracle_hash" "6c ($mode): the splice prints Judge's hash of the committed region"
    assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$SPLICE_WT" --field render_hash)" \
        "$oracle_hash" "6c ($mode): the receipt carries Judge's hash of the committed region"
done

# A later stdin failure must invalidate the successful CLI receipt.
if printf '\377' | "$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$SPLICE_WT" 2>/dev/null; then
    fail "6c: invalid UTF-8 on stdin must refuse the splice"
else
    pass "6c: invalid UTF-8 on stdin refuses the splice"
fi
assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$SPLICE_WT" --field receipt)" "" \
    "6c: invalid UTF-8 leaves no stale written receipt"

# 6d. (#17505) A marker is a line that is exactly the marker — the boundary
# Judge's awk reads. Marker strings quoted inside a preamble line (a
# `git log -L` example, the reported refusal) are static content: with one
# standalone pair the verb splices, keeps the quoted line byte-identical and
# receipts the hash Judge recomputes; a genuine second standalone marker line
# still refuses, with the file untouched and the earlier receipt gone.
echo ""
echo "Test 6d: quoted inline marker text is static content; only a standalone line is a marker (#17505)"
SPLICE_WT="$SANDBOX/hash-inline"
git init -q "$SPLICE_WT"
git -C "$SPLICE_WT" config user.name test
git -C "$SPLICE_WT" config user.email test@example.com
git -C "$SPLICE_WT" config commit.gpgsign false
git -C "$SPLICE_WT" config core.autocrlf false
INLINE_PREAMBLE='# Work Plan
See git log -L from "<!-- guide:plan-body:start -->" to "<!-- guide:plan-body:end -->".
'
printf '%s<!-- guide:plan-body:start -->\nOLD\n<!-- guide:plan-body:end -->\ntail\n' "$INLINE_PREAMBLE" \
    > "$SPLICE_WT/WORK_PLAN.md"
if VERB_HASH="$(printf '%s\n%s\n' "$STAMP_LINE" "$FIXTURE_RENDER" | \
    "$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$SPLICE_WT")"; then
    pass "6d: one standalone pair with the marker strings quoted inline splices"
else
    fail "6d: one standalone pair with the marker strings quoted inline must splice"
    VERB_HASH=""
fi
printf '%s<!-- guide:plan-body:start -->\n%s\n%s\n<!-- guide:plan-body:end -->\ntail\n' \
    "$INLINE_PREAMBLE" "$STAMP_LINE" "$FIXTURE_RENDER" > "$SANDBOX/plan-inline-expected"
if cmp -s "$SANDBOX/plan-inline-expected" "$SPLICE_WT/WORK_PLAN.md"; then
    pass "6d: the quoted preamble, the marker lines and the tail are byte-identical; only the body changed"
else
    fail "6d: the spliced plan differs from the preamble + new body + tail"
    diff "$SANDBOX/plan-inline-expected" "$SPLICE_WT/WORK_PLAN.md" | head -10
fi
assert_eq "$VERB_HASH" "$EXPECTED_HASH" "6d: the verb prints the stamp-free hash of the body it wrote"
git -C "$SPLICE_WT" add -- WORK_PLAN.md
git -C "$SPLICE_WT" commit -qm splice
assert_eq "$(judge_head_hash "$SPLICE_WT")" "$VERB_HASH" \
    "6d: Judge's recomputation of the committed region reproduces the receipt hash"
assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$SPLICE_WT" --field render_hash)" \
    "$VERB_HASH" "6d: the receipt carries that hash"

printf '%s<!-- guide:plan-body:start -->\nOLD\n<!-- guide:plan-body:start -->\n<!-- guide:plan-body:end -->\ntail\n' \
    "$INLINE_PREAMBLE" > "$SPLICE_WT/WORK_PLAN.md"
cp "$SPLICE_WT/WORK_PLAN.md" "$SANDBOX/plan-inline-duplicate"
if "$LOOM_DAEMON_SELF_BIN" guide work-plan-splice --docs-worktree "$SPLICE_WT" <<<"X" 2>/dev/null; then
    fail "6d: a second standalone start-marker line must refuse the splice"
else
    pass "6d: a second standalone start-marker line refuses the splice"
fi
if cmp -s "$SANDBOX/plan-inline-duplicate" "$SPLICE_WT/WORK_PLAN.md"; then
    pass "6d: the refused splice left the duplicate-marker plan untouched"
else
    fail "6d: the refused splice changed the duplicate-marker plan"
fi
if [[ -e "$SPLICE_WT/.loom-work-plan-receipt" ]]; then
    fail "6d: the refused splice left the earlier written receipt behind"
else
    pass "6d: the refused splice leaves no written receipt behind"
fi

# 6e. Regression through the shipped caller. An unchanged render must not
# write a fresh stamp or make Step 5 discard a separate WORK_LOG.md update.
# The forge-dependent render, opt-out, debounce history and provenance
# checks are controlled; the update, receipt, reader, splice and Step 5 are
# the shipped functions and real daemon.
echo ""
echo "Test 6e: an unchanged plan with quoted markers preserves the stamp and work-log update (#17505)"
for fn in plan_stamp_line splice_plan_body; do
    definition="$(awk -v fn="$fn" '$0 == fn "() {" {f=1} f {print} f && /^}/ {exit}' "$GUIDE_MD")"
    if [[ -z "$definition" ]]; then
        fail "6e: could not extract $fn from guide.md"
        exit 1
    fi
    eval "$definition"
done
eval "$RECORD_FN"
eval "$UWP_BODY"
# These variables and stub functions are consumed by the extracted prompt.
# shellcheck disable=SC2034,SC2317
run_plan_update() (
    local render="$1"
    cd "$GDP_ROOT" || exit 2
    DOCS_WT="$GDP_WT"
    docs_maintenance_skipped() { return 1; }
    render_plan_body() { printf '%s\n' "$render"; }
    last_work_plan_write_epoch() { printf '1000000\n'; }
    verify_plan_provenance() { return 0; }
    LOOM_WORK_PLAN_DEBOUNCE_SECS=3600
    LOOM_WORK_PLAN_DEBOUNCE_NOW="${2:-1003601}"
    if [[ -n "${3:-}" ]]; then
        export LOOM_TEST_PLAN_PREVIEW_PID_FILE="$3"
        # Record the PID that execs the real preview so the test filter can
        # interrupt it during clean conversion.
        loom-daemon() {
            if [[ "$*" == 'guide work-plan-splice '* && "${*: -1}" == --check ]]; then
                sh -c 'printf "%s\n" "$$" > "$LOOM_TEST_PLAN_PREVIEW_PID_FILE"
                    exec "$@"' preview "$LOOM_DAEMON_SELF_BIN" "$@"
            else
                "$LOOM_DAEMON_SELF_BIN" "$@"
            fi
        }
    fi
    update_work_plan
)
# A pending WORK_LOG.md write carries a changed plan past the debounce, so a
# case about the debounce itself runs the update with the log edit set aside.
run_plan_update_without_log_edit() {
    local update_rc=0
    cp "$GDP_WT/WORK_LOG.md" "$GDP_SANDBOX/pending-log"
    git -C "$GDP_WT" show HEAD:WORK_LOG.md > "$GDP_WT/WORK_LOG.md"
    run_plan_update "$@" || update_rc=$?
    cp "$GDP_SANDBOX/pending-log" "$GDP_WT/WORK_LOG.md"
    return "$update_rc"
}
for mode in lf crlf legacy verbatim verbatim-trailing-crlf clean ident ident-window retry retry-crlf; do
    tick "current-inline-$mode"
    git -C "$GDP_WT" config core.autocrlf false
    preamble="$INLINE_PREAMBLE"
    stamp="$STAMP_LINE"$'\n'
    current_render=$'## Ready\n\n- **#42**: Example issue\n\nSee "<!-- guide:plan-body:end -->".'
    case "$mode" in
        lf|retry) attr='text eol=lf' ;;
        crlf|retry-crlf) attr='text eol=crlf' ;;
        legacy)
            attr='text eol=lf'
            stamp=""
            ;;
        clean)
            attr=filter=plan
            printf 's/working title/canonical title/g\n' > "$GDP_WT/plan-clean.sed"
            git -C "$GDP_WT" config filter.plan.clean 'sed -f plan-clean.sed'
            git -C "$GDP_WT" config filter.plan.smudge cat
            git -C "$GDP_WT" config filter.plan.required true
            git -C "$GDP_WT" add -- plan-clean.sed
            current_render='working title'
            ;;
        ident|ident-window)
            attr=ident
            current_render='Ticket $Id$'
            ;;
        verbatim)
            attr=-text
            preamble=$'# Work Plan\n'
            current_render=$'A\r\nB'
            ;;
        verbatim-trailing-crlf)
            attr=-text
            # The final LF was removed by command substitution. The
            # splice supplies it again, completing the CRLF line ending.
            current_render=$'A\r\nB\r\n\r'
            ;;
    esac
    current_hash="$(printf '%s\n' "$current_render" | hash_of)"
    printf 'WORK_PLAN.md %s\n' "$attr" > "$GDP_WT/.gitattributes"
    printf '%s<!-- guide:plan-body:start -->\n%s%s\n<!-- guide:plan-body:end -->\nquoted tail: "<!-- guide:plan-body:start -->"\n' \
        "$preamble" "$stamp" "$current_render" > "$GDP_WT/WORK_PLAN.md"
    git -C "$GDP_WT" add -- .gitattributes WORK_PLAN.md
    git -C "$GDP_WT" commit -qm 'Seed matching stamped plan'
    # Exercise the actual checkout conversion, including CRLF and ident.
    rm -- "$GDP_WT/WORK_PLAN.md"
    git -C "$GDP_WT" checkout-index -- WORK_PLAN.md
    if [[ "$attr" == 'text eol=crlf' ]]; then
        assert_eq "$(grep -Fx $'<!-- guide:plan-body:start -->\r' "$GDP_WT/WORK_PLAN.md")" \
            $'<!-- guide:plan-body:start -->\r' "6e ($mode): fixture has CRLF marker lines"
    fi
    if [[ "$mode" == clean ]]; then
        assert_contains "$(cat "$GDP_WT/WORK_PLAN.md")" 'canonical title' \
            '6e (clean): the checkout contains the filtered title'
    elif [[ "$attr" == ident ]]; then
        assert_contains "$(cat "$GDP_WT/WORK_PLAN.md")" '$Id: ' \
            "6e ($mode): Git expanded the identifier on checkout"
    fi
    cp "$GDP_WT/WORK_PLAN.md" "$GDP_SANDBOX/plan-before"
    ln "$GDP_WT/WORK_PLAN.md" "$GDP_SANDBOX/plan-inode"
    tick_time=1003601
    case "$mode" in
        ident-window) tick_time=1000100 ;;
        retry|retry-crlf)
            rc=0
            superseded_render="${current_render/Ready/In Progress}"
            run_plan_update "$superseded_render" > "$GDP_SANDBOX/step3-first.out" 2>&1 || rc=$?
            assert_eq "$rc" 0 "6e ($mode): the first attempt writes the In Progress render"
            assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field receipt)" \
                written "6e ($mode): the first attempt records written"
            assert_contains "$(cat "$GDP_WT/WORK_PLAN.md")" '## In Progress' \
                "6e ($mode): the superseded render is present before the retry"
            ;;
    esac
    rc=0
    run_plan_update "$current_render" "$tick_time" > "$GDP_SANDBOX/step3.out" 2>&1 || rc=$?
    assert_eq "$rc" 1 "6e ($mode): update_work_plan reports no change"
    assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field receipt)" \
        current "6e ($mode): the real caller records current"
    assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field render_hash)" \
        "$current_hash" "6e ($mode): current receipt carries the unchanged render hash"
    if cmp -s "$GDP_SANDBOX/plan-before" "$GDP_WT/WORK_PLAN.md"; then
        pass "6e ($mode): the timestamp and entire plan are byte-identical"
    else
        fail "6e ($mode): the unchanged plan was rewritten"
    fi
    if [[ "$mode" != retry* ]]; then
        if [[ "$GDP_WT/WORK_PLAN.md" -ef "$GDP_SANDBOX/plan-inode" ]]; then
            pass "6e ($mode): a current preview keeps the original file"
        else
            fail "6e ($mode): a current preview replaced the original file"
        fi
    fi
    guide_docs_pr_run
    assert_eq "$GDP_RC" 0 "6e ($mode): Step 5 succeeds with the pending work-log edit"
    assert_eq "$(git -C "$GDP_WT" show --name-only --format= HEAD)" WORK_LOG.md \
        "6e ($mode): Step 5 committed only the work log"
    assert_contains "$(git -C "$GDP_WT" show HEAD:WORK_LOG.md)" '- **PR #10**: newer' \
        "6e ($mode): the pending entry survived in the commit"
    assert_contains "$(guide_docs_pr_body)" "- **WORK_PLAN check**: current (render-hash $current_hash, " \
        "6e ($mode): the docs PR reports the unchanged plan as current"
done

# Interrupt a prospective change inside the debounce window. The clean
# filter observes the candidate on stdin and signals the preview process
# before it can return to Step 3, without relying on timing or a sleep.
tick interrupted-preview
git -C "$GDP_WT" config core.autocrlf false
printf 'WORK_PLAN.md text eol=lf filter=interrupt\n' > "$GDP_WT/.gitattributes"
cat > "$GDP_WT/interrupt-preview.sh" <<'FILTER'
set -eu
if [[ -z "${LOOM_TEST_PLAN_PREVIEW_PID_FILE:-}" ]]; then
    exec cat
fi
body="$(cat)"
if [[ "$body" == *'## In Progress'* ]]; then
    printf 'converting\n' > "$LOOM_TEST_PLAN_PREVIEW_PID_FILE.signal"
    kill -TERM "$(cat "$LOOM_TEST_PLAN_PREVIEW_PID_FILE")"
fi
printf '%s\n' "$body"
FILTER
git -C "$GDP_WT" config filter.interrupt.clean 'bash interrupt-preview.sh'
git -C "$GDP_WT" config filter.interrupt.required true
render=$'## Ready\n\n- **#42**: Example issue'
printf '%s<!-- guide:plan-body:start -->\n%s\n%s\n<!-- guide:plan-body:end -->\n' \
    "$INLINE_PREAMBLE" "$STAMP_LINE" "$render" > "$GDP_WT/WORK_PLAN.md"
git -C "$GDP_WT" add -- .gitattributes WORK_PLAN.md
git -C "$GDP_WT" commit -qm 'Seed Ready plan for interruption test'
cp "$GDP_WT/WORK_PLAN.md" "$GDP_SANDBOX/plan-before"
changed_render="${render/Ready/In Progress}"
rc=0
run_plan_update "$changed_render" 1000100 "$GDP_SANDBOX/preview.pid" \
    > "$GDP_SANDBOX/step3-interrupted.out" 2>&1 || rc=$?
assert_eq "$rc" 1 "6e (interrupted): Step 3 exits without publishing"
assert_eq "$(cat "$GDP_SANDBOX/preview.pid.signal" 2>/dev/null)" converting \
    "6e (interrupted): the test signals the preview during candidate conversion"
assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field receipt)" \
    write-failed "6e (interrupted): the preview did not finish conversion"
if cmp -s "$GDP_SANDBOX/plan-before" "$GDP_WT/WORK_PLAN.md"; then
    pass "6e (interrupted): the original plan and stamp survive the interruption"
else
    fail "6e (interrupted): a prospective render escaped into the live plan"
fi
rc=0
run_plan_update_without_log_edit "$changed_render" 1000100 > "$GDP_SANDBOX/step3-retry.out" 2>&1 || rc=$?
assert_eq "$rc" 1 "6e (interrupted): retry suppresses the candidate inside the debounce window"
assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field receipt)" \
    'debounced (elapsed 100s < window 3600s)' "6e (interrupted): the retry records debounced"
guide_docs_pr_run
assert_eq "$GDP_RC" 0 "6e (interrupted): Step 5 succeeds after the retry"
assert_eq "$(git -C "$GDP_WT" show --name-only --format= HEAD)" WORK_LOG.md \
    "6e (interrupted): Step 5 committed only the work log"
assert_contains "$(git -C "$GDP_WT" show HEAD:WORK_LOG.md)" '- **PR #10**: newer' \
    "6e (interrupted): the pending entry survived in the commit"

# A genuine render change still writes the original bytes and publishes the
# staged-blob hash, even if the comparison normalized CRLF.
for mode in verbatim clean; do
    tick "changed-$mode"
    git -C "$GDP_WT" config core.autocrlf false
    case "$mode" in
        verbatim)
            attr=-text
            changed_render=$'A\r\nC'
            committed_render="$changed_render"
            ;;
        clean)
            attr=filter=plan
            git -C "$GDP_WT" config filter.plan.clean 'sed s/working/canonical/g'
            git -C "$GDP_WT" config filter.plan.smudge cat
            git -C "$GDP_WT" config filter.plan.required true
            changed_render='new working title'
            committed_render='new canonical title'
            ;;
    esac
    printf 'WORK_PLAN.md %s\n' "$attr" > "$GDP_WT/.gitattributes"
    printf '%s<!-- guide:plan-body:start -->\n%s\nA\r\nB\n<!-- guide:plan-body:end -->\n' \
        "$INLINE_PREAMBLE" "$STAMP_LINE" > "$GDP_WT/WORK_PLAN.md"
    git -C "$GDP_WT" add -- .gitattributes WORK_PLAN.md
    git -C "$GDP_WT" commit -qm 'Seed stamped plan'
    git -C "$GDP_WT" checkout-index --force -- WORK_PLAN.md
    changed_hash="$(printf '%s\n' "$committed_render" | hash_of)"
    cp "$GDP_WT/WORK_PLAN.md" "$GDP_SANDBOX/plan-before"
    rc=0
    run_plan_update_without_log_edit "$changed_render" 1000100 > "$GDP_SANDBOX/step3-debounced.out" 2>&1 || rc=$?
    assert_eq "$rc" 1 "6e (changed-$mode): a genuine change inside the window is suppressed"
    assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field receipt)" \
        'debounced (elapsed 100s < window 3600s)' "6e (changed-$mode): a suppressed render records debounced"
    if cmp -s "$GDP_SANDBOX/plan-before" "$GDP_WT/WORK_PLAN.md"; then
        pass "6e (changed-$mode): debounce preserves the whole plan"
    else
        fail "6e (changed-$mode): debounce modified the plan"
    fi
    rc=0
    run_plan_update "$changed_render" > "$GDP_SANDBOX/step3.out" 2>&1 || rc=$?
    assert_eq "$rc" 0 "6e (changed-$mode): a genuine render change is written"
    assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field receipt)" \
        written "6e (changed-$mode): the real caller records written"
    guide_docs_pr_run
    assert_eq "$GDP_RC" 0 "6e (changed-$mode): Step 5 commits the changed plan with the pending log"
    assert_contains "$(git -C "$GDP_WT" show HEAD:WORK_PLAN.md)" "$committed_render" \
        "6e (changed-$mode): the committed region contains the expected bytes"
    first_line="$("$LOOM_DAEMON_SELF_BIN" guide work-plan-region --docs-worktree "$GDP_WT" | sed -n '1p')"
    if [[ "$first_line" =~ ^_Generated:\ [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\ \(snapshot\;\ compare\ against\ live\ labels\)_$ && "$first_line" != "$STAMP_LINE" ]]; then
        pass "6e (changed-$mode): the generated region starts with a fresh stamp"
    else
        fail "6e (changed-$mode): missing fresh stamp"
    fi
    assert_eq "$(judge_head_hash "$GDP_WT")" "$changed_hash" \
        "6e (changed-$mode): Judge hashes the committed bytes"
    assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field render_hash)" \
        "$changed_hash" "6e (changed-$mode): the written receipt matches Judge's hash"
    assert_contains "$(git -C "$GDP_WT" show HEAD:WORK_LOG.md)" '- **PR #10**: newer' \
        "6e (changed-$mode): the pending entry survived in the commit"
done

# A plan with one valid marker pair must never acquire a second pair member
# through splice's newline termination or the rendered body's own CRLF lines.
for mode in unterminated-tail crlf-body-marker; do
    tick "invalid-candidate-$mode"
    git -C "$GDP_WT" config core.autocrlf false
    printf 'WORK_PLAN.md -text\n' > "$GDP_WT/.gitattributes"
    printf '%s<!-- guide:plan-body:start -->\n%s\nOLD\n<!-- guide:plan-body:end -->\n' \
        "$INLINE_PREAMBLE" "$STAMP_LINE" > "$GDP_WT/WORK_PLAN.md"
    render=NEW
    if [[ "$mode" == unterminated-tail ]]; then
        printf '<!-- guide:plan-body:end -->\r' >> "$GDP_WT/WORK_PLAN.md"
    else
        render=$'NEW\n<!-- guide:plan-body:end -->\r\nmore'
    fi
    git -C "$GDP_WT" add -- .gitattributes WORK_PLAN.md
    git -C "$GDP_WT" commit -qm 'Seed readable stamped plan'
    if "$LOOM_DAEMON_SELF_BIN" guide work-plan-region --docs-worktree "$GDP_WT" >/dev/null; then
        pass "6e ($mode): the original region is readable"
    else
        fail "6e ($mode): fixture must have one readable marker pair"
    fi
    cp "$GDP_WT/WORK_PLAN.md" "$GDP_SANDBOX/plan-before"
    rc=0
    run_plan_update "$render" > "$GDP_SANDBOX/step3.out" 2>&1 || rc=$?
    assert_eq "$rc" 1 "6e ($mode): update_work_plan refuses an invalid candidate"
    assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field receipt)" \
        write-failed "6e ($mode): the refused candidate produces a failed receipt"
    if cmp -s "$GDP_SANDBOX/plan-before" "$GDP_WT/WORK_PLAN.md"; then
        pass "6e ($mode): the original plan is byte-identical"
    else
        fail "6e ($mode): refusal changed the plan"
    fi
    guide_docs_pr_run
    assert_eq "$GDP_RC" 0 "6e ($mode): Step 5 succeeds with the pending work-log edit"
    assert_eq "$(git -C "$GDP_WT" show --name-only --format= HEAD)" WORK_LOG.md \
        "6e ($mode): Step 5 committed only the work log"
    assert_contains "$(git -C "$GDP_WT" show HEAD:WORK_LOG.md)" '- **PR #10**: newer' \
        "6e ($mode): the pending entry survived in the commit"
done

# The failed region read must be distinct from an empty, valid region.
# In particular, a reader failure must not slip through the stamp filter
# as an empty body and produce a false current receipt.
tick "unreadable-plan"
printf '%s' "$INLINE_PREAMBLE" > "$GDP_WT/WORK_PLAN.md"
git -C "$GDP_WT" add -- WORK_PLAN.md
git -C "$GDP_WT" commit -qm 'Seed malformed plan'
cp "$GDP_WT/WORK_PLAN.md" "$GDP_SANDBOX/plan-before"
rc=0
run_plan_update "" > "$GDP_SANDBOX/step3.out" 2>&1 || rc=$?
assert_eq "$rc" 1 "6e (malformed): the empty render is refused"
assert_eq "$("$LOOM_DAEMON_SELF_BIN" guide work-plan-receipt read --docs-worktree "$GDP_WT" --field receipt)" \
    write-failed "6e (malformed): the failed reader does not produce a current receipt"
if cmp -s "$GDP_SANDBOX/plan-before" "$GDP_WT/WORK_PLAN.md"; then
    pass "6e (malformed): the plan is preserved"
else
    fail "6e (malformed): the failed read changed the plan"
fi
guide_docs_pr_run
assert_eq "$GDP_RC" 0 "6e (malformed): the pending work-log edit still proceeds"
assert_eq "$(git -C "$GDP_WT" show --name-only --format= HEAD)" WORK_LOG.md \
    "6e (malformed): Step 5 committed only the work log"

# ---------------------------------------------------------------------------
# Test 7: the generated SKILL.md mirror is in sync (#14204)
# ---------------------------------------------------------------------------
echo ""
echo "Test 7: the loom-guide SKILL.md mirror carries the receipt contract"

# Same installed-first resolution as guide.md above: the skill mirror ships
# under defaults/, and a consumer repo's installed copy (if it has one) sits
# at .agents/skills/. Neither layout present -> nothing to assert here.
SKILL_MD_TMP=""
if [[ -f "$REPO_ROOT/.agents/skills/loom-guide/references/guide-documents.md" ]]; then
    SKILL_MD_TMP="$(mktemp)"; cat "$REPO_ROOT/.agents/skills/loom-guide/references"/guide-documents*.md > "$SKILL_MD_TMP"
    SKILL_MD="$SKILL_MD_TMP"
elif [[ -f "$REPO_ROOT/defaults/.agents/skills/loom-guide/references/guide-documents.md" ]]; then
    SKILL_MD_TMP="$(mktemp)"; cat "$REPO_ROOT/defaults/.agents/skills/loom-guide/references"/guide-documents*.md > "$SKILL_MD_TMP"
    SKILL_MD="$SKILL_MD_TMP"
else
    echo "SKIP: no loom-guide SKILL.md mirror in this layout" >&2
    SKILL_MD=""
fi
if [[ -n "$SKILL_MD" ]]; then
    assert_grep 'WORK_PLAN_RECEIPT' "$SKILL_MD" \
        "the generated SKILL.md mirror was regenerated with the receipt variable"
    assert_grep 'WORK_PLAN check' "$SKILL_MD" \
        "the generated SKILL.md mirror was regenerated with the check line"
    assert_doc_contains "$SKILL_MD" 'loom-daemon guide create-docs-pr --docs-worktree "$DOCS_WT"' \
        "the generated SKILL.md mirror carries the Step 5 verb call (#15851)"
    assert_doc_lacks "$SKILL_MD" 'create_docs_pr() {' \
        "the generated SKILL.md mirror no longer carries the inline function"
    assert_doc_contains "$SKILL_MD" 'WORK_PLAN_RENDER_HASH="$splice_result"' \
        "the generated SKILL.md mirror carries the verb-derived hash of a written plan (#17358)"
    assert_doc_lacks "$SKILL_MD" 'record_work_plan_receipt "written"' \
        "the generated SKILL.md mirror never records 'written' from the prompt (#17358)"
    rm -f "$SKILL_MD_TMP"
fi

# ---------------------------------------------------------------------------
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
