#!/usr/bin/env bash
# test-docs-only-fast-path.sh - Regression tests for the docs-only fast path
# (#6134): Judge/Champion's mechanical eligibility check that lets a PR whose
# diff is confined to WORK_LOG.md/WORK_PLAN.md/README.md skip the full code
# evaluation + merge-risk judgment cycle, while still landing safely.
#
# Judge's judge-docs-only-fast-path.md and Champion's champion-docs-only-fast-path.md
# (gated siblings of judge.md / champion-pr-merge.md, #15236) are prose an LLM instance reads and executes, not a
# standalone script (same situation as test-champion-critical-file-check.sh)
# — so this file mirrors the documented `docs_only_fast_path_check()`
# function in a local copy and pins the shipped markdown's exact commands
# with `assert_doc_contains`, catching drift between the two.
#
# What this asserts:
#   1. The mirrored eligibility check correctly returns ELIGIBLE for diffs
#      confined to any non-empty subset of {WORK_LOG.md, WORK_PLAN.md,
#      README.md}.
#   2. It correctly rejects ANY diff that includes a file outside that exact
#      allowlist — including a nested README.md/WORK_LOG.md (path match, not
#      substring), an empty diff, and the two edge cases the issue's Test
#      Plan calls out explicitly: `.github/workflows/*.yml` and
#      `.loom/config.json` alongside otherwise-docs-only changes.
#   3. Judge's and Champion's shipped markdown both define an identical
#      allowlist and both independently re-derive the file list via the
#      paginated files API (never `gh pr view --json files`, and never by
#      trusting a marker/label).
#   4. Guide's docs-PR body (the Step 5 verb's template since #15851) emits
#      the informational marker but the shipped Judge/Champion markdown
#      never gates eligibility on it.
#
# Usage:
#   ./.loom/scripts/tests/test-docs-only-fast-path.sh

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"

# Two `..` reaches repo-root/.claude/commands/loom for an INSTALLED copy
# (SCRIPTS_DIR is .loom/scripts there); one `..` reaches defaults/.claude/
# commands/loom when running inside this source repo (SCRIPTS_DIR is
# defaults/scripts) -- the two layouts differ in depth, so probe both rather
# than hard-coding one (#6725).
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../../.claude/commands/loom" && pwd)"
else
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../.claude/commands/loom" && pwd)"
fi
# #15236: the check functions, their prose and the approval write live in gated
# sibling files, one per role (two copies, not one shared file, so divergence
# stays a visible drift). JUDGE_MD / CHAMPION_MD name those siblings; the role
# prompts keep only the decision points (JUDGE_PROMPT_MD / CHAMPION_PROMPT_MD).
JUDGE_MD="$PROMPT_DIR/judge-docs-only-fast-path.md"
CHAMPION_MD="$PROMPT_DIR/champion-docs-only-fast-path.md"
JUDGE_PROMPT_MD="$PROMPT_DIR/judge.md"
CHAMPION_PROMPT_MD="$PROMPT_DIR/champion-pr-merge.md"
GUIDE_MD="$PROMPT_DIR/guide-documents.md"

# shellcheck source=lib/assert.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# Pin a literal snippet as present verbatim in a doc file — catches drift
# between this test's mirrored function and the shipped markdown.

# Pin a literal snippet's ABSENCE from a doc file — catches a regression back
# to a truncating/trust-the-marker shortcut.

# =====================================================================
# The docs-only fast-path eligibility check, mirrored verbatim from BOTH
# judge.md's "Docs-Only Fast Path" section and champion-pr-merge.md's
# "Docs-only fast path" subsection of the merge-risk criterion — the two shipped copies
# are intentionally identical, and the doc pins below confirm both actually
# match this mirror.
# =====================================================================
DOCS_FAST_PATH_ALLOWLIST=("WORK_LOG.md" "WORK_PLAN.md" "README.md")
# Archive files (#12636): ONLY the month-rotated archives, month 01-12, one
# directory deep. Never a directory or *.md allowance.
DOCS_FAST_PATH_ARCHIVE_RE='^(work_log/WORK_LOG|work_plan/WORK_PLAN)_[0-9]{4}-(0[1-9]|1[0-2])\.md$'

docs_only_fast_path_check() {
    # Reads a newline-separated file list on stdin. Echoes "ELIGIBLE" if
    # every file is an exact match against DOCS_FAST_PATH_ALLOWLIST, or
    # "NOT ELIGIBLE: <file>" for the first file that is not.
    local file matched
    local saw_any=0
    while IFS= read -r file; do
        [ -z "$file" ] && continue
        saw_any=1
        matched=0
        for allowed in "${DOCS_FAST_PATH_ALLOWLIST[@]}"; do
            if [ "$file" = "$allowed" ]; then
                matched=1
                break
            fi
        done
        if [ "$matched" -ne 1 ] && [[ "$file" =~ $DOCS_FAST_PATH_ARCHIVE_RE ]]; then
            matched=1
        fi
        if [ "$matched" -ne 1 ]; then
            echo "NOT ELIGIBLE: $file"
            return 0
        fi
    done
    if [ "$saw_any" -eq 0 ]; then
        echo "NOT ELIGIBLE: empty file list"
        return 0
    fi
    echo "ELIGIBLE"
}

echo "--- docs_only_fast_path_check: eligible diffs ---"

out="$(printf '%s\n' "WORK_LOG.md" | docs_only_fast_path_check)"
assert_eq "ELIGIBLE" "$out" "a single-file WORK_LOG.md-only diff is eligible"

out="$(printf 'WORK_LOG.md\nWORK_PLAN.md\n' | docs_only_fast_path_check)"
assert_eq "ELIGIBLE" "$out" "WORK_LOG.md + WORK_PLAN.md is eligible"

out="$(printf 'WORK_LOG.md\nWORK_PLAN.md\nREADME.md\n' | docs_only_fast_path_check)"
assert_eq "ELIGIBLE" "$out" "all three allowlisted files together are eligible"

out="$(printf 'README.md\n' | docs_only_fast_path_check)"
assert_eq "ELIGIBLE" "$out" "a single-file README.md-only diff is eligible"

echo
echo "--- docs_only_fast_path_check: rejects any file outside the exact allowlist ---"

out="$(printf 'WORK_LOG.md\nsrc/lib.rs\n' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: src/lib.rs" "$out" \
    "a docs file plus a source file is rejected (mixed diff)"

out="$(printf 'WORK_LOG.md\ndocs/README.md\n' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: docs/README.md" "$out" \
    "a nested docs/README.md is rejected (path match, not substring/basename match)"

out="$(printf 'WORK_LOG.md\nmcp-loom/README.md\n' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: mcp-loom/README.md" "$out" \
    "a nested mcp-loom/README.md is rejected"

out="$(printf 'notes/WORK_LOG.md\n' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: notes/WORK_LOG.md" "$out" \
    "a non-root-level WORK_LOG.md is rejected"

out="$(printf '' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: empty file list" "$out" \
    "an empty diff (no files at all) is rejected, not silently treated as eligible"

echo
echo "--- docs_only_fast_path_check: issue #6134 Test Plan edge cases ---"

# "a docs-only PR that also modifies .github/workflows/*.yml ... must NOT
# qualify for the fast path even though those aren't 'code' in the
# traditional sense".
out="$(printf 'WORK_LOG.md\nWORK_PLAN.md\nREADME.md\n.github/workflows/ci.yml\n' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: .github/workflows/ci.yml" "$out" \
    "all three docs files plus .github/workflows/ci.yml is rejected"

# "... or .loom/config.json must NOT qualify for the fast path".
out="$(printf 'WORK_LOG.md\n.loom/config.json\n' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: .loom/config.json" "$out" \
    "WORK_LOG.md plus .loom/config.json is rejected"

# The order in which the disqualifying file appears must not matter — the
# loop must not stop at the first ALLOWED file and declare victory early.
out="$(printf '.loom/config.json\nWORK_LOG.md\nWORK_PLAN.md\nREADME.md\n' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: .loom/config.json" "$out" \
    ".loom/config.json first in the list is still caught (not masked by later allowed files)"

echo
echo "--- docs_only_fast_path_check: smuggling can't be won by a mislabeled/marked PR ---"

# A file list carrying something that merely *looks* docs-adjacent by name
# (e.g. a file whose name contains WORK_LOG as a substring but isn't the
# exact root file) must still be rejected — the check is exact-match, not
# substring/glob.
out="$(printf 'WORK_LOG.md.bak\n' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: WORK_LOG.md.bak" "$out" \
    "a file merely containing the allowlisted name as a substring is rejected"

echo
echo "--- docs_only_fast_path_check: month-rotated archive files (#12636) ---"

out="$(printf 'WORK_LOG.md\nwork_log/WORK_LOG_2026-08.md\n' | docs_only_fast_path_check)"
assert_eq "ELIGIBLE" "$out" "WORK_LOG.md plus a correctly named WORK_LOG archive is eligible"

out="$(printf 'WORK_PLAN.md\nwork_plan/WORK_PLAN_2026-12.md\n' | docs_only_fast_path_check)"
assert_eq "ELIGIBLE" "$out" "WORK_PLAN.md plus a correctly named WORK_PLAN archive is eligible"

for bad in 'work_log/notes.md' 'docs/work_log/WORK_LOG_2026-08.md' \
    'work_log/WORK_LOG_2026-13.md' 'work_log/WORK_LOG_2026-00.md' \
    'work_log/WORK_LOG_2026-8.md' 'work_log/WORK_LOG_2026-08.md.bak' \
    'work_log/sub/WORK_LOG_2026-08.md' 'work_plan/WORK_LOG_2026-08.md' \
    'work_log/WORK_PLAN_2026-08.md' 'work_log.md' 'work_log/'; do
    out="$(printf 'WORK_LOG.md\n%s\n' "$bad" | docs_only_fast_path_check)"
    assert_eq "NOT ELIGIBLE: $bad" "$out" "off-pattern path '$bad' stays ineligible"
done

out="$(printf 'work_log/WORK_LOG_2026-08.md\nsrc/main.rs\n' | docs_only_fast_path_check)"
assert_eq "NOT ELIGIBLE: src/main.rs" "$out" "an archive file mixed with a non-docs file is ineligible"

echo
echo "--- closing-reference condition (#14182): a docs-only diff that closes an issue is ineligible ---"

# Mirror of the shipped docs_only_fast_path_closing_check(), extracted from
# judge.md so this suite exercises the documented code, not a hand copy. `gh`
# is stubbed: GH_STUB_OUT is its stdout, GH_STUB_RC its exit status.
gh() { printf '%s' "${GH_STUB_OUT-}"; return "${GH_STUB_RC:-0}"; }
closing_fn_block() {
    awk '/^docs_only_fast_path_closing_check\(\) \{/{p=1} p{print} p && /^}$/{exit}' "$1"
}
eval "$(closing_fn_block "$JUDGE_MD")"

GH_STUB_RC=0 GH_STUB_OUT='closers=' out="$(docs_only_fast_path_closing_check 1)"
assert_eq "ELIGIBLE" "$out" "a PR with an empty closing set stays eligible"

GH_STUB_RC=0 GH_STUB_OUT='closers=42' out="$(docs_only_fast_path_closing_check 1)"
assert_eq "NOT ELIGIBLE: closes #42" "$out" "a PR closing one issue is ineligible"

GH_STUB_RC=0 GH_STUB_OUT='closers=42,77' out="$(docs_only_fast_path_closing_check 1)"
assert_eq "NOT ELIGIBLE: closes #42, #77" "$out" "a PR closing several issues is ineligible"

GH_STUB_RC=1 GH_STUB_OUT='' out="$(docs_only_fast_path_closing_check 1)"
assert_eq "NOT ELIGIBLE: closing-reference read failed" "$out" \
    "a failed read fails closed (not treated as 'no closers')"

GH_STUB_RC=1 GH_STUB_OUT='closers=' out="$(docs_only_fast_path_closing_check 1)"
assert_eq "NOT ELIGIBLE: closing-reference read failed" "$out" \
    "a non-zero exit fails closed even when stdout looks like an empty set"

GH_STUB_RC=0 GH_STUB_OUT='' out="$(docs_only_fast_path_closing_check 1)"
assert_eq "NOT ELIGIBLE: closing-reference read returned no proof" "$out" \
    "an empty-because-errored read (exit 0, no 'closers=' proof) fails closed"

unset -f gh

JUDGE_CLOSING="$(closing_fn_block "$JUDGE_MD" | grep -v '^[[:space:]]*#')"
CHAMPION_CLOSING="$(closing_fn_block "$CHAMPION_MD" | grep -v '^[[:space:]]*#')"
assert_contains "$JUDGE_CLOSING" "docs_only_fast_path_closing_check() {" "judge.md ships docs_only_fast_path_closing_check()"
assert_eq "$JUDGE_CLOSING" "$CHAMPION_CLOSING" \
    "judge.md and champion-pr-merge.md closing-check code is identical (comments aside)"

assert_doc_contains "$JUDGE_MD" \
    'ELIGIBILITY=$(docs_only_fast_path_closing_check "$PR_NUMBER")' \
    "judge.md folds the closing check into ELIGIBILITY"
assert_doc_contains "$CHAMPION_MD" \
    'FAST_PATH_RESULT=$(docs_only_fast_path_closing_check "$PR_NUMBER")' \
    "champion-pr-merge.md folds the closing check into FAST_PATH_RESULT"
assert_doc_contains "$JUDGE_MD" "closingIssuesReferences" "judge.md reads closingIssuesReferences"
assert_doc_contains "$CHAMPION_MD" "closingIssuesReferences" "champion-pr-merge.md reads closingIssuesReferences"

# Inline PROSE restatements of the eligibility condition (#14321). The LLM
# executing these prompts reads the lead-in / dispatch step before the code
# block, so prose narrower than the code block's gate (file list only) would
# grant a fast path the code refuses. Pin the closing-issue clause so adding a
# condition to the code block without updating its prose turns this red.
assert_doc_contains "$CHAMPION_PROMPT_MD" \
    "and the PR has no closing-issue" \
    "champion-pr-merge.md fast-path lead-in states the no-closing-issue condition (#14182)"
assert_doc_contains "$JUDGE_PROMPT_MD" \
    "and the PR has no closing-issue reference" \
    "judge.md Primary Queue step 4b states the no-closing-issue condition (#14182)"

echo
echo "--- Judge and Champion allowlist + archive pattern are byte-identical (#12636) ---"

fast_path_block() {
    # Allowlist, archive regex and function body, up to the closing brace.
    awk '/^DOCS_FAST_PATH_ALLOWLIST=/{p=1} p{print} p && /^}$/{exit}' "$1" \
        | grep -v '^[[:space:]]*#'
}
JUDGE_BLOCK="$(fast_path_block "$JUDGE_MD")"
CHAMPION_BLOCK="$(fast_path_block "$CHAMPION_MD")"
assert_eq "$JUDGE_BLOCK" "$CHAMPION_BLOCK" \
    "judge.md and champion-pr-merge.md allowlist+check code is identical (comments aside)"

ARCHIVE_RE_LINE="DOCS_FAST_PATH_ARCHIVE_RE='^(work_log/WORK_LOG|work_plan/WORK_PLAN)_[0-9]{4}-(0[1-9]|1[0-2])\\.md\$'"
assert_doc_contains "$JUDGE_MD" "$ARCHIVE_RE_LINE" "judge.md pins the narrow archive regex"
assert_doc_contains "$CHAMPION_MD" "$ARCHIVE_RE_LINE" "champion-pr-merge.md pins the narrow archive regex"
assert_doc_contains "$0" "$ARCHIVE_RE_LINE" "this suite's mirror uses the same archive regex"

echo
echo "--- Doc pins: judge.md ships the mechanical, marker-independent eligibility check ---"

assert_doc_contains "$JUDGE_MD" \
    'DOCS_FAST_PATH_ALLOWLIST=("WORK_LOG.md" "WORK_PLAN.md" "README.md")' \
    "judge.md defines the exact 3-file allowlist"

FILES_READ='FILES=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER/files" --paginate --jq '"'"'.[].filename'"'"')'
assert_doc_contains "$JUDGE_PROMPT_MD" "$FILES_READ" \
    "judge.md (always-loaded) reads the changed-file list via the paginated REST endpoint (not the truncating gh pr view --json files)"
assert_doc_contains "$JUDGE_PROMPT_MD" '|| FILES=""' \
    "judge.md: a failed file-list read leaves FILES empty (full review)"
assert_doc_lacks "$JUDGE_MD" "$FILES_READ" \
    "judge sibling does not fetch the file list itself; it reuses the parent's read"
FILES_LN=$(grep -nF -- "$FILES_READ" "$JUDGE_PROMPT_MD" | head -1 | cut -d: -f1)
GATE_LN=$(grep -nF -- '[`judge-docs-only-fast-path.md`](judge-docs-only-fast-path.md) |' "$JUDGE_PROMPT_MD" | head -1 | cut -d: -f1)
STEP4B_LN=$(grep -n '^4b\. \*\*Check docs-only' "$JUDGE_PROMPT_MD" | head -1 | cut -d: -f1)
if [ -n "$FILES_LN" ] && [ -n "$STEP4B_LN" ] && [ "$FILES_LN" -gt "$STEP4B_LN" ] && [ "$FILES_LN" -lt "${GATE_LN:-0}" ]; then
    pass "judge.md: file-list read sits in step 4b, before the load gate row"
else
    fail "judge.md: file-list read sits in step 4b, before the load gate row (4b=$STEP4B_LN read=$FILES_LN gate=$GATE_LN)"
fi

assert_doc_contains "$JUDGE_MD" \
    'docs_only_fast_path_check() {' \
    "judge.md defines docs_only_fast_path_check()"

assert_doc_contains "$JUDGE_MD" \
    "loom:docs-fast-path-evaluation" \
    "judge.md's fast-path approval carries the loom:docs-fast-path-evaluation marker"

assert_doc_contains "$JUDGE_MD" \
    "#6134" \
    "judge.md documents the #6134 fast path"

echo
echo "--- Load gate (#15236): role prompts keep the decision point, the siblings hold the bodies ---"
# A column-0 definition, not any mention: #16205's absent-sibling rule (pinned
# at the end of this suite) names `docs_only_fast_path_check() {` as the
# needle to grep for in a pre-#15236 consumer's installed copy, so a
# fixed-string lack here would reject the very rule that pin requires. Every
# extraction helper in this suite anchors on `^fn() {`, so that is the shape
# an inlined body has.
for fn in docs_only_fast_path_check docs_only_fast_path_closing_check docs_only_fast_path_plan_check; do
    assert_no_grep "^${fn}\(\) \{" "$JUDGE_PROMPT_MD" "judge.md no longer defines ${fn}() inline"
    assert_no_grep "^${fn}\(\) \{" "$CHAMPION_PROMPT_MD" "champion-pr-merge.md no longer defines ${fn}() inline"
done
assert_doc_lacks "$JUDGE_PROMPT_MD" "docs_only_fast_path_worklog_check() {" \
    "judge.md no longer carries docs_only_fast_path_worklog_check() inline"
assert_doc_contains "$JUDGE_PROMPT_MD" '[`judge-docs-only-fast-path.md`](judge-docs-only-fast-path.md) |' \
    "judge.md has a load-gate row for judge-docs-only-fast-path.md"
assert_doc_contains "$CHAMPION_PROMPT_MD" '[`champion-docs-only-fast-path.md`](champion-docs-only-fast-path.md) |' \
    "champion-pr-merge.md has a load-gate row for champion-docs-only-fast-path.md"
assert_doc_contains "$JUDGE_PROMPT_MD" "there is no fast path" \
    "judge.md states an unloaded sibling means no fast path (fails closed)"
# Champion's standing-authorization check reads FAST_PATH_FILES whether or not the
# sibling loads, so the fresh read AND a non-eligible default stay inline.
assert_doc_contains "$CHAMPION_PROMPT_MD" 'FAST_PATH_RESULT="NOT ELIGIBLE: docs-only fast path not run"' \
    "champion-pr-merge.md defaults FAST_PATH_RESULT to not-eligible (fails closed when the sibling is not loaded)"
assert_doc_lacks "$CHAMPION_MD" 'FAST_PATH_FILES=$(gh api' \
    "champion-docs-only-fast-path.md does not re-fetch the file list (champion-pr-merge.md owns the read)"
echo

echo "--- Doc pins: champion-pr-merge.md independently re-derives eligibility, never trusts Judge's marker ---"

assert_doc_contains "$CHAMPION_MD" \
    'DOCS_FAST_PATH_ALLOWLIST=("WORK_LOG.md" "WORK_PLAN.md" "README.md")' \
    "champion-pr-merge.md defines the same exact 3-file allowlist"

assert_doc_contains "$CHAMPION_MD" \
    'docs_only_fast_path_check() {' \
    "champion-pr-merge.md defines its own docs_only_fast_path_check()"

assert_doc_contains "$CHAMPION_PROMPT_MD" \
    'FAST_PATH_FILES=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER/files" --paginate --jq '"'"'.[].filename'"'"')' \
    "champion-pr-merge.md fetches the changed-file list via the paginated REST endpoint for its own fast-path check"

assert_doc_contains "$CHAMPION_PROMPT_MD" \
    "Never trust a marker, label, or the PR body's stated intent" \
    "champion-pr-merge.md explicitly states it never trusts Judge's marker/label for the fast path"

assert_doc_contains "$CHAMPION_MD" \
    "#6134" \
    "champion-pr-merge.md documents the #6134 fast path"

echo
echo "--- Doc pins: neither Judge nor Champion gates eligibility on a label/marker alone ---"

# Regression guard for AC2 ("verify the diff's file list server-side... not
# just trust the PR's stated intent"): the fast path must never be phrased
# as "if the marker/label is present, skip verification".
assert_doc_lacks "$JUDGE_MD" \
    'if grep -q "loom:docs-only-fast-path"' \
    "judge.md never short-circuits eligibility on a grep for the marker alone"

assert_doc_lacks "$CHAMPION_MD" \
    'if grep -q "loom:docs-only-fast-path"' \
    "champion-pr-merge.md never short-circuits eligibility on a grep for the marker alone"

echo
echo "--- Doc pins: the docs-PR body's fast-path marker is informational only ---"
# Since #15851 the docs PR body is a string literal in the Step 5 verb
# (`PR_BODY_TEMPLATE`, loom-daemon/src/cli/guide_docs_pr.rs), not a heredoc
# in the role prompt, so these pins read that source. An installed consumer
# repo has no daemon source: there the rendered body is asserted through the
# real binary by test-guide-work-plan-receipt.sh.
DOCS_PR_RS="$SCRIPTS_DIR/../../loom-daemon/src/cli/guide_docs_pr.rs"
if [[ ! -f "$DOCS_PR_RS" ]]; then
    echo "  SKIP: no loom-daemon source in this layout; the body pins run in the Loom repo" >&2
else
    assert_doc_contains "$DOCS_PR_RS" \
        "<!-- loom:docs-only-fast-path -->" \
        "the verb's docs-PR body emits the informational fast-path marker"

    assert_doc_contains "$DOCS_PR_RS" \
        "Judge and Champion never trust it" \
        "the body documents that the marker is informational, not authoritative"

    # Regression guard for #14176: a closing keyword sitting directly before
    # an issue reference in the docs-PR body (`drops closed #286`) makes
    # GitHub parse it as a closing link, so merging a docs-only PR would
    # close an unrelated issue. The body must carry the keyword-safety note,
    # the post-create backstop must read closingIssuesReferences and close
    # the PR when it is non-empty, and the body itself must stay free of
    # closing-keyword adjacency — the note included, since it is posted
    # verbatim (its examples use "<keyword> #N" placeholders instead).
    echo
    echo "--- Doc pins: docs-PR body keyword safety (#14176) ---"

    assert_doc_contains "$DOCS_PR_RS" \
        "Keyword safety (#14176)" \
        "the verb's body template carries the closing-keyword-safety note"
    assert_doc_contains "$DOCS_PR_RS" \
        "closingIssuesReferences" \
        "the verb's post-create backstop reads closingIssuesReferences"
    if grep -Eq '(close[sd]?|fix(es|ed)?|resolve[sd]?) #[0-9]' "$DOCS_PR_RS"; then
        fail "the Step 5 verb's source puts a closing keyword next to an issue reference (#14176)"
    else
        pass "the Step 5 verb's source is free of closing-keyword adjacency"
    fi
fi

# guide.md and its generated SKILL.md mirror used to be compared byte for
# byte over the docs-PR hunks, and each mirror's heredoc scanned on its own.
retired "the docs-PR hunks' byte-identity between guide.md and SKILL.md, and the PRBODY heredoc adjacency scan on each mirror" \
    "the body Judge and Champion see is the one the role ships, in every surface, and it carries no closing keyword next to a reference" \
    "the body is no longer in either mirror: it is one string literal in the verb, and SKILL.md is generated from guide.md wholesale" \
    "the adjacency scan above on the verb's source, the_body_never_puts_a_closing_keyword_before_a_reference on the rendered body (guide_docs_pr_tests.rs), and generate-agent-skills --check in CI for the mirror"

echo
echo "--- WORK_LOG record gate (#13760): new records verify against the base repository ---"

# Extract the shipped function from judge.md so this suite exercises the
# documented code, not a hand copy (same extraction the closing check above
# uses). No column-0 `}` may appear inside the function before its end.
worklog_fn_block() {
    awk '/^docs_only_fast_path_worklog_check\(\) \{/{p=1} p{print} p && /^\}$/{exit}' "$1"
}
WL_FN="$(worklog_fn_block "$JUDGE_MD")"
[[ -n "$WL_FN" ]] || { echo "FATAL: docs_only_fast_path_worklog_check() not found in judge.md"; exit 1; }
assert_contains "$(printf '%s\n' "$WL_FN" | grep -v '^[[:space:]]*#')" "docs_only_fast_path_worklog_check() {" \
    "judge.md ships docs_only_fast_path_worklog_check()"

# Stub `gh`: the PR's base repository is owner/mine (a second, foreign repo
# owner/other exists but the gate must NEVER query it), reached through
# WL_BASE_URL — the PR's own URL, answered for `pr view --json url` and then
# run through the caller's --jq filter with real jq, exactly as gh does. gh
# has no `baseRepository` field (#15005): any other --json field fails like
# real gh, so this suite can no longer pass against a field gh does not have
# (the earlier stub answered every `gh pr view` with the final value). The
# diff comes from WL_DIFF; the issues/N reads are recorded to WL_CALL_LOG so
# the tests assert the target actually queried. FAIL_LOOKUP=1 simulates a
# temporary forge failure on the record reads.
WL_CALL_LOG="$(mktemp)"
gh() {
    case "$1" in
        pr)
            case "$2" in
                view)
                    local json='' filter=''
                    shift 2
                    while [ $# -gt 0 ]; do
                        case "$1" in
                            --json) json="${2-}" ;;
                            --jq) filter="${2-}" ;;
                        esac
                        shift
                    done
                    if [ "$json" != url ]; then
                        echo "Unknown JSON field: \"$json\"" >&2
                        return 1
                    fi
                    [ "${WL_BASE_RC:-0}" -eq 0 ] || return "$WL_BASE_RC"
                    local url="${WL_BASE_URL-https://github.com/owner/mine/pull/1}"
                    [ -n "$url" ] || return 0
                    jq -rn --arg url "$url" '{url: $url} | '"${filter:-.}"
                    return $?
                    ;;
            esac ;;
        api)
            printf '%s\n' "$2" >> "$WL_CALL_LOG"
            [[ "${FAIL_LOOKUP:-}" == 1 ]] && return 1
            case "$2" in
                repos/owner/mine/issues/5) printf 'Add widget\ttrue\tclosed\ttrue'; return 0 ;;
                repos/owner/mine/issues/7) printf 'Fix gizmo\tfalse\tclosed\tfalse'; return 0 ;;
                repos/owner/mine/issues/10) printf 'Draft thing\ttrue\topen\tfalse'; return 0 ;;
                repos/owner/mine/issues/11) printf 'Open thing\tfalse\topen\tfalse'; return 0 ;;
                repos/owner/mine/issues/12) printf 'Closed unmerged\ttrue\tclosed\tfalse'; return 0 ;;
                *) return 1 ;;
            esac ;;
    esac
    return 1
}
eval "$WL_FN"

# A WORK_LOG-only diff adding one merged PR and one closed issue of this repo.
GOOD_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **PR #5**: Add widget
+- **Issue #7** (closed): Fix gizmo'

# Pure archive rotation: every added record is matched by an identical removal
# in the same diff, so nothing is new and nothing needs verifying.
ROTATION_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,4 +1,2 @@
-- **PR #5**: Add widget
-- **Issue #7** (closed): Fix gizmo
diff --git a/work_log/WORK_LOG_2026-10.md b/work_log/WORK_LOG_2026-10.md
--- /dev/null
+++ b/work_log/WORK_LOG_2026-10.md
@@ -0,0 +1,2 @@
+- **PR #5**: Add widget
+- **Issue #7** (closed): Fix gizmo'

# Rotation plus one genuinely NEW record (added, never removed).
ROTATION_PLUS_NEW_DIFF="$ROTATION_DIFF
diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -2,1 +4,2 @@
+- **PR #9**: Not in this repo"

# Full-literal fixtures (never derived via ${var/pat/rep} — that pattern is a
# GLOB and matches across newlines, silently mangling multi-line diffs; and
# assignment-only statements like `VAR=x out="$(fn)"` persist the assignment,
# so every invocation below puts its env INSIDE the command substitution).
ABSENT_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **PR #407**: sim: probe the two Row 4b band-edge kickback rejects (supplement)
+- **Issue #7** (closed): Fix gizmo'

TITLE_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **PR #5**: Totally different title
+- **Issue #7** (closed): Fix gizmo'

ISSUE_AS_PR_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **Issue #5** (closed): Add widget
+- **Issue #7** (closed): Fix gizmo'

PR_AS_ISSUE_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **PR #5**: Add widget
+- **PR #7**: Fix gizmo'

FOREIGN_REPO_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **PR owner/other#5**: Add widget
+- **Issue #7** (closed): Fix gizmo'

MIXED_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **PR #5**: Add widget
+- **PR #99**: Not there'

UNPARSEABLE_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,4 @@
+### 2026-11-19
+
+- **PR #zz**: Garbage'

# #14532 review: a duplicate number's LATER record must be verified against
# the cached fetch, not skipped — conflicting title and wrong kind, in both
# orders.
DUP_TITLE_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,6 @@
+### 2026-11-19
+
+- **PR #5**: Add widget
+- **PR #5**: sim: probe the Row 4b band-edge kickback rejects'

DUP_TITLE_REVERSED_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,6 @@
+### 2026-11-19
+
+- **PR #5**: sim: probe the Row 4b band-edge kickback rejects
+- **PR #5**: Add widget'

DUP_KIND_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,6 @@
+### 2026-11-19
+
+- **PR #5**: Add widget
+- **Issue #5** (closed): Add widget'

DUP_KIND_REVERSED_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,6 @@
+### 2026-11-19
+
+- **Issue #5** (closed): Add widget
+- **PR #5**: Add widget'

# State fixtures: an open PR, a closed-unmerged PR, and an open issue — the
# target set is the base repository's merged PRs and closed issues (#14532).
OPEN_PR_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **PR #10**: Draft thing'

UNMERGED_PR_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **PR #12**: Closed unmerged'

OPEN_ISSUE_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **Issue #11** (closed): Open thing'

# Withheld-title rows (#16151): a closed issue whose title must not be
# published is recorded as the ONE fixed literal
# `- **Issue #N** (closed): [title redacted]` instead of being dropped. The
# literal stands in for the TITLE only — number, kind and state are still
# verified against the base repository — and nothing else is accepted in its
# place: not a PR row, not the literal with trailing text, not a paraphrase.
REDACTED_ISSUE_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **PR #5**: Add widget
+- **Issue #7** (closed): [title redacted]'

REDACTED_ABSENT_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,4 @@
+### 2026-11-19
+
+- **Issue #99** (closed): [title redacted]'

REDACTED_OPEN_ISSUE_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,4 @@
+### 2026-11-19
+
+- **Issue #11** (closed): [title redacted]'

REDACTED_ISSUE_IS_PR_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,4 @@
+### 2026-11-19
+
+- **Issue #5** (closed): [title redacted]'

REDACTED_PR_ROW_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,4 @@
+### 2026-11-19
+
+- **PR #5**: [title redacted]'

REDACTED_TRAILING_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,4 @@
+### 2026-11-19
+
+- **Issue #7** (closed): [title redacted] (host identifier)'

REDACTED_PARAPHRASE_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,4 @@
+### 2026-11-19
+
+- **Issue #7** (closed): title withheld, see the issue'

REDACTED_FOREIGN_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,4 @@
+### 2026-11-19
+
+- **Issue owner/other#7** (closed): [title redacted]'

# One number recorded both verbatim and redacted: each record is verified on
# its own (the verbatim row against the forge title, the redacted row against
# the literal, both against number/kind/state) — neither is skipped (#14532).
REDACTED_PAIR_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@
+### 2026-11-19
+
+- **Issue #7** (closed): Fix gizmo
+- **Issue #7** (closed): [title redacted]'

# Realistic no-op diffs (#14532 review): WORK_PLAN.md's generated region
# renders backlog bullets as `- **#N**: Title` and README prose carries
# plain bold bullets — the same bold-bullet SHAPE as WORK_LOG records but in
# different files. The scan is scoped to WORK_LOG.md / work_log/WORK_LOG_*.md
# (AC 3), so these must stay no-ops, not "unparseable WORK_LOG record".
WORKPLAN_ONLY_DIFF='diff --git a/WORK_PLAN.md b/WORK_PLAN.md
--- a/WORK_PLAN.md
+++ b/WORK_PLAN.md
@@ -1,3 +1,7 @@
+## Backlog
+
+- **#13816**: fix(hooks): treat >(cmd) process substitution as non-target in vendored guard
+- **#14301**: Add the thing'

README_BOLD_DIFF='diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1,2 +1,4 @@
+## Notes
+
+- **Status**: green'

# File scoping must not skip real records: WORK_PLAN bullets ignored, the
# WORK_LOG record in the same diff still verified.
WORKPLAN_PLUS_RECORD_DIFF="$WORKPLAN_ONLY_DIFF
diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,4 @@
+### 2026-11-19
+
+- **PR #99**: Not there"

: >"$WL_CALL_LOG"
out="$(REVIEW_DIFF="$GOOD_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "ELIGIBLE" "$out" "a diff adding a matching PR and closed issue is eligible"
assert_eq "repos/owner/mine/issues/5
repos/owner/mine/issues/7" "$(cat "$WL_CALL_LOG")" \
    "the gate read the base repository owner/mine, once per distinct number"
if grep -q 'owner/other' "$WL_CALL_LOG"; then
    fail "the gate queried the foreign repository"
else
    pass "the gate never queried the foreign repository"
fi

out="$(FAIL_LOOKUP=1 REVIEW_DIFF="$GOOD_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 does not exist in owner/mine, or the read failed — if the record does not exist this IS a content verdict (#13760); if the read failed it is an environment failure. Either way, do NOT treat this as a passed or waived #13760 content check" "$out" \
    "a temporary forge failure on the target read is not eligible (fails closed, states both readings)"

out="$(REVIEW_DIFF="" docs_only_fast_path_worklog_check 1)"
assert_eq "ELIGIBLE" "$out" "an empty diff (no canonical records) is eligible"

: >"$WL_CALL_LOG"
out="$(REVIEW_DIFF="$WORKPLAN_ONLY_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "ELIGIBLE" "$out" "a WORK_PLAN-only diff with bold backlog bullets is eligible — no-op preserved (AC 3)"
[[ -s "$WL_CALL_LOG" ]] && fail "a WORK_PLAN-only diff queried the forge" || pass "a WORK_PLAN-only diff made zero forge reads"

out="$(REVIEW_DIFF="$README_BOLD_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "ELIGIBLE" "$out" "a README bold prose bullet is never read as a WORK_LOG record"

out="$(REVIEW_DIFF="$WORKPLAN_PLUS_RECORD_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #99 does not exist in owner/mine, or the read failed — if the record does not exist this IS a content verdict (#13760); if the read failed it is an environment failure. Either way, do NOT treat this as a passed or waived #13760 content check" "$out" \
    "file scoping ignores WORK_PLAN bullets but still verifies a WORK_LOG record in the same diff"

: >"$WL_CALL_LOG"
out="$(REVIEW_DIFF="$ROTATION_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "ELIGIBLE" "$out" "an exact archive rotation (added records all matched by removals) is eligible"
[[ -s "$WL_CALL_LOG" ]] && fail "a pure rotation still queried the forge" || pass "a pure rotation made zero forge reads"

out="$(REVIEW_DIFF="$ROTATION_PLUS_NEW_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #9 does not exist in owner/mine, or the read failed — if the record does not exist this IS a content verdict (#13760); if the read failed it is an environment failure. Either way, do NOT treat this as a passed or waived #13760 content check" "$out" \
    "records moved to a monthly archive are skipped, but a new record alongside them is still verified"

# Wrong-repo listings: a number absent from the target, and a number present
# in BOTH repos but with a different title or a different kind than recorded.
out="$(REVIEW_DIFF="$ABSENT_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #407 does not exist in owner/mine, or the read failed — if the record does not exist this IS a content verdict (#13760); if the read failed it is an environment failure. Either way, do NOT treat this as a passed or waived #13760 content check" "$out" \
    "a foreign repo's real PR number (absent here) is not eligible"

out="$(REVIEW_DIFF="$TITLE_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 title mismatch in owner/mine (record 'Totally different title', forge 'Add widget')" "$out" \
    "a number present in the target under a different title is not eligible"

out="$(REVIEW_DIFF="$ISSUE_AS_PR_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 is not an issue in owner/mine: - **Issue #5** (closed): Add widget" "$out" \
    "a number present in the target with the wrong kind (issue vs PR) is not eligible"

out="$(REVIEW_DIFF="$PR_AS_ISSUE_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #7 is not a PR in owner/mine: - **PR #7**: Fix gizmo" "$out" \
    "a closed issue recorded as a PR is not eligible"

# Source-supplied repository identity cannot override the target binding:
# a foreign row carrying the SAME number and title as the real target item.
out="$(REVIEW_DIFF="$FOREIGN_REPO_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record claims repository owner/other, not the base owner/mine: - **PR owner/other#5**: Add widget" "$out" \
    "a foreign-repo-identified record is refused even when number and title coincide"

# Mixed valid/invalid: one bad entry refuses the whole approval.
out="$(REVIEW_DIFF="$MIXED_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #99 does not exist in owner/mine, or the read failed — if the record does not exist this IS a content verdict (#13760); if the read failed it is an environment failure. Either way, do NOT treat this as a passed or waived #13760 content check" "$out" \
    "one invalid record among valid ones bars the fast path"

# A canonical-shaped line with an unparseable record body fails closed.
out="$(REVIEW_DIFF="$UNPARSEABLE_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: unparseable WORK_LOG record: - **PR #zz**: Garbage" "$out" \
    "a canonical-shaped line with a non-numeric number fails closed"

echo
echo "--- duplicate-number records are each verified, not skipped (#14532) ---"

# Conflicting-title duplicate, both orders: the LATER record for a seen number
# must be checked against the cached fetch instead of accepted unread.
: >"$WL_CALL_LOG"
out="$(REVIEW_DIFF="$DUP_TITLE_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 title mismatch in owner/mine (record 'sim: probe the Row 4b band-edge kickback rejects', forge 'Add widget')" "$out" \
    "a conflicting-title duplicate after a valid record is not eligible"
assert_eq "repos/owner/mine/issues/5" "$(cat "$WL_CALL_LOG")" \
    "the duplicate-number diff still reads the distinct number exactly once"

out="$(REVIEW_DIFF="$DUP_TITLE_REVERSED_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 title mismatch in owner/mine (record 'sim: probe the Row 4b band-edge kickback rejects', forge 'Add widget')" "$out" \
    "a conflicting-title duplicate before the valid record is not eligible either"

# Wrong-kind duplicate, both orders.
out="$(REVIEW_DIFF="$DUP_KIND_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 is not an issue in owner/mine: - **Issue #5** (closed): Add widget" "$out" \
    "a wrong-kind duplicate (PR then issue, same number) is not eligible"
out="$(REVIEW_DIFF="$DUP_KIND_REVERSED_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 is not an issue in owner/mine: - **Issue #5** (closed): Add widget" "$out" \
    "a wrong-kind duplicate (issue then PR, same number) is not eligible"

echo
echo "--- state: only merged PRs and closed issues are eligible (#14532) ---"

out="$(REVIEW_DIFF="$OPEN_PR_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #10 is not a merged PR in owner/mine (open or closed unmerged): - **PR #10**: Draft thing" "$out" \
    "an open PR recorded as a merged-PR record is not eligible"

out="$(REVIEW_DIFF="$UNMERGED_PR_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #12 is not a merged PR in owner/mine (open or closed unmerged): - **PR #12**: Closed unmerged" "$out" \
    "a closed-unmerged PR is not eligible"

out="$(REVIEW_DIFF="$OPEN_ISSUE_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #11 is not a closed issue in owner/mine: - **Issue #11** (closed): Open thing" "$out" \
    "an open issue recorded as a closed-issue record is not eligible"

echo
echo "--- withheld-title rows: the literal stands in for the title only (#16151) ---"

# The one fixed literal is accepted for a real closed issue of the base
# repository — and still verified there: one read, number + kind + state.
: >"$WL_CALL_LOG"
out="$(REVIEW_DIFF="$REDACTED_ISSUE_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "ELIGIBLE" "$out" \
    "a closed issue recorded with the [title redacted] literal is eligible"
assert_eq "repos/owner/mine/issues/5
repos/owner/mine/issues/7" "$(cat "$WL_CALL_LOG")" \
    "the redacted row was still verified against the base repository (number, kind, state)"

out="$(REVIEW_DIFF="$REDACTED_PAIR_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "ELIGIBLE" "$out" \
    "a verbatim row and a redacted row for one closed issue are each verified, not skipped"

out="$(REVIEW_DIFF="$REDACTED_ABSENT_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #99 does not exist in owner/mine, or the read failed — if the record does not exist this IS a content verdict (#13760); if the read failed it is an environment failure. Either way, do NOT treat this as a passed or waived #13760 content check" "$out" \
    "the literal for a number absent from the base repository is not eligible"

out="$(REVIEW_DIFF="$REDACTED_OPEN_ISSUE_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #11 is not a closed issue in owner/mine: - **Issue #11** (closed): [title redacted]" "$out" \
    "the literal for an open issue is not eligible (state is still checked)"

out="$(REVIEW_DIFF="$REDACTED_ISSUE_IS_PR_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 is not an issue in owner/mine: - **Issue #5** (closed): [title redacted]" "$out" \
    "the literal recorded as an issue for a PR number is not eligible (kind is still checked)"

out="$(REVIEW_DIFF="$REDACTED_PR_ROW_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 title mismatch in owner/mine (record '[title redacted]', forge 'Add widget')" "$out" \
    "a PR row carrying the literal is not eligible (PR rows never take it)"

out="$(REVIEW_DIFF="$REDACTED_TRAILING_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #7 title mismatch in owner/mine (record '[title redacted] (host identifier)', forge 'Fix gizmo')" "$out" \
    "the literal with trailing text is not the literal — title mismatch"

out="$(REVIEW_DIFF="$REDACTED_PARAPHRASE_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #7 title mismatch in owner/mine (record 'title withheld, see the issue', forge 'Fix gizmo')" "$out" \
    "a free-text description in place of the title is not eligible (not mechanically verifiable)"

out="$(REVIEW_DIFF="$REDACTED_FOREIGN_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record claims repository owner/other, not the base owner/mine: - **Issue owner/other#7** (closed): [title redacted]" "$out" \
    "a foreign-repo-identified redacted row is refused before any read"

out="$(FAIL_LOOKUP=1 REVIEW_DIFF="$REDACTED_ISSUE_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: WORK_LOG record #5 does not exist in owner/mine, or the read failed — if the record does not exist this IS a content verdict (#13760); if the read failed it is an environment failure. Either way, do NOT treat this as a passed or waived #13760 content check" "$out" \
    "an unreadable lookup fails closed with a redacted row in the diff too"

# Reads that fail must not read as eligible — and must say ENVIRONMENT so a
# tooling failure can never read as, or be waved through as, a content-check
# outcome (#15048): the target and the diff.
out="$(WL_BASE_RC=1 REVIEW_DIFF="$GOOD_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: ENVIRONMENT: base repository read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #13760 content check" "$out" \
    "a failed base-repository read is not eligible and is flagged as an environment failure, not a content verdict"
out="$(WL_BASE_URL='' REVIEW_DIFF="$GOOD_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: ENVIRONMENT: base repository read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #13760 content check" "$out" \
    "an empty base-repository read is not eligible and is flagged as an environment failure"
out="$(unset REVIEW_DIFF; docs_only_fast_path_worklog_check 1)"
assert_eq "NOT ELIGIBLE: ENVIRONMENT: PR diff read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #13760 content check" "$out" \
    "a failed diff read is not eligible and is flagged as an environment failure, not a content verdict"

# #15005: gh has no `baseRepository` field, so the target is derived from the
# PR's own URL — always its base repository's. Only the PR-URL shape is
# assumed, never the host, so a GH_HOST deployment resolves the same way.
: >"$WL_CALL_LOG"
out="$(WL_BASE_URL='https://github.example.test/owner/mine/pull/185' REVIEW_DIFF="$GOOD_DIFF" docs_only_fast_path_worklog_check 1)"
assert_eq "ELIGIBLE" "$out" "a PR URL on a non-GitHub host (GH_HOST) still resolves the base repository"
assert_eq "repos/owner/mine/issues/5
repos/owner/mine/issues/7" "$(cat "$WL_CALL_LOG")" \
    "a GH_HOST PR URL binds the record reads to the URL's owner/mine"

# A URL that is not a PR URL derives no repository, so the fail-closed guard
# fires with its own reason — a message only that guard prints, i.e. before
# any diff or record read.
for bad_url in 'not-a-url' 'https://github.com/owner/mine' 'https://github.com/owner/mine/issues/5'; do
    out="$(WL_BASE_URL="$bad_url" REVIEW_DIFF="$GOOD_DIFF" docs_only_fast_path_worklog_check 1)"
    assert_eq "NOT ELIGIBLE: ENVIRONMENT: base repository read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #13760 content check" "$out" \
        "a URL that is not a PR URL ('$bad_url') fails closed"
done

unset -f gh

echo
echo "--- Doc pins: judge.md wires the record gate into the fast path (#13760) ---"

assert_doc_contains "$JUDGE_MD" \
    'docs_only_fast_path_worklog_check() {' \
    "judge.md defines docs_only_fast_path_worklog_check()"
assert_doc_contains "$JUDGE_MD" \
    'ELIGIBILITY=$(docs_only_fast_path_worklog_check "$PR_NUMBER")' \
    "judge.md folds the WORK_LOG record check into ELIGIBILITY"
assert_doc_contains "$JUDGE_MD" \
    "#13760" \
    "judge.md documents the #13760 record gate"
# #16151: the record gate names the one withheld-title literal it accepts in
# place of a closed issue's title — in the shipped function, in its header,
# and in the Step 4 prose the Judge reads.
assert_contains "$WL_FN" "'[title redacted]'" \
    "judge.md's record gate accepts exactly the [title redacted] literal (#16151)"
assert_doc_contains "$JUDGE_MD" \
    '# WITHHELD TITLES (#16151)' \
    "judge.md's record gate header documents the withheld-title rule (#16151)"
assert_doc_contains "$JUDGE_MD" \
    'The one substitute for a recorded title is the withheld-title literal' \
    "judge.md Step 4 names the withheld-title literal as the only substitute for a title (#16151)"
assert_doc_contains "$JUDGE_PROMPT_MD" \
    "and every WORK_LOG record the diff adds verifies against the base repository" \
    "judge.md Primary Queue step 4b states the record-verification condition"
assert_doc_contains "$JUDGE_MD" \
    'git diff --no-color --no-ext-diff --no-textconv --no-renames --src-prefix=a/ --dst-prefix=b/ "$REVIEW_RANGE" --' \
    "judge.md reads the exact reviewed diff against the PR's base repository (not the cwd remote, not Guide's receipts or the PR prose)"
# #15005: gh has no `baseRepository` field, so the target comes from the PR's
# own URL; a URL of any other shape derives nothing and the fail-closed
# `[ -z "$out" ]` guard on that read fires.
assert_doc_contains "$JUDGE_MD" \
    '--json url --jq '"'"'.url | capture("^https://[^/]+/(?<r>[^/]+/[^/]+)/pull/[0-9]+/?$").r'"'"'' \
    "judge.md derives the target repository from the PR's own URL (#15005)"
assert_doc_lacks "$JUDGE_MD" \
    "baseRepository" \
    "judge.md no longer reads the nonexistent baseRepository field (#15005)"
assert_doc_contains "$JUDGE_MD" \
    "NOT ELIGIBLE: ENVIRONMENT: base repository read failed" \
    "judge.md's base-repository read failure says ENVIRONMENT, not a content verdict (#15048)"
assert_doc_contains "$JUDGE_MD" \
    "do NOT treat this as a passed or waived #13760 content check" \
    "judge.md's environment refusals tell the Judge not to waive the #13760 content check"

# The judge SKILL copy ships the same recipe — both must carry the identical
# edit (#15048 AC: judge.md and SKILL.md stay in lockstep). Mirror of the
# PROMPT_DIR probe above (#6725).
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    JUDGE_SKILL_MD="$SCRIPTS_DIR/../../.agents/skills/loom-judge/references/judge-docs-only-fast-path.md"
else
    JUDGE_SKILL_MD="$SCRIPTS_DIR/../.agents/skills/loom-judge/references/judge-docs-only-fast-path.md"
fi
assert_eq "$(worklog_fn_block "$JUDGE_MD")" "$(worklog_fn_block "$JUDGE_SKILL_MD")" \
    "judge-docs-only-fast-path.md and its SKILL.md ship a byte-identical worklog gate (#15048)"

# The Guide-side gate is the counterpart — guide.md must ship it and wire it.
assert_doc_contains "$GUIDE_MD" \
    'verify_work_log_provenance() {' \
    "guide.md defines verify_work_log_provenance()"
assert_doc_contains "$GUIDE_MD" \
    "#13760" \
    "guide.md documents the #13760 provenance gate"

echo
echo "--- WORK_PLAN plan-body region gate (#15220): a changed region needs the machine receipt ---"

# Extract BOTH shipped functions (region helper + gate) from judge.md so this
# suite exercises the documented code, not a hand copy — the same extraction
# discipline as the worklog gate above. No column-0 `}` may appear inside
# either function before its end.
plan_fn_block() {
    awk '/^docs_only_fast_path_plan_region\(\) \{/{p=1}
         /^docs_only_fast_path_plan_check\(\) \{/{q=1}
         p{print}
         q && /^\}$/{exit}' "$1"
}
PLAN_FN="$(plan_fn_block "$JUDGE_MD")"
[[ -n "$PLAN_FN" ]] || { echo "FATAL: docs_only_fast_path_plan_check() not found in judge.md"; exit 1; }
assert_contains "$(printf '%s\n' "$PLAN_FN" | grep -v '^[[:space:]]*#')" "docs_only_fast_path_plan_check() {" \
    "judge.md ships docs_only_fast_path_plan_check()"

# The patch and its base/head are inputs from the pinned Git comparison.
# The forge still supplies the PR body, URL, and raw contents for the pinned refs.
REVIEW_BASE_SHA=basesha
REVIEW_HEAD_SHA=headsha
PP_CALL_LOG="$(mktemp)"
gh() {
    case "$1" in
        pr)
            case "$2" in
                view)
                    local json='' filter=''
                    shift 2
                    while [ $# -gt 0 ]; do
                        case "$1" in
                            --json) json="${2-}" ;;
                            --jq) filter="${2-}" ;;
                        esac
                        shift
                    done
                    case "$json" in
                        url)
                            [ "${PP_URL_RC:-0}" -eq 0 ] || return 1
                            local url="${PP_URL-https://github.com/owner/mine/pull/1}"
                            [ -n "$url" ] || return 0
                            jq -rn --arg url "$url" '{url: $url} | '"${filter:-.}"
                            return $? ;;

                        body)
                            [ "${PP_BODY_RC:-0}" -eq 0 ] || return 1
                            jq -rn --arg body "${PP_BODY-}" '{body: $body} | '"${filter:-.}"
                            return $? ;;
                        *) echo "Unknown JSON field: \"$json\"" >&2; return 1 ;;
                    esac ;;
            esac ;;
        api)
            local a ref
            for a in "$@"; do
                case "$a" in
                    repos/owner/mine/contents/WORK_PLAN.md?ref=*)
                        ref="${a#*ref=}"
                        printf '%s\n' "$a" >> "$PP_CALL_LOG"
                        case "$ref" in
                            "$REVIEW_BASE_SHA") printf '%s' "${PP_BASE_FILE-}"; return "${PP_BASE_RC:-0}" ;;
                            "$REVIEW_HEAD_SHA") printf '%s' "${PP_HEAD_FILE-}"; return "${PP_HEAD_RC:-0}" ;;
                        esac
                        return 1 ;;
                esac
            done
            return 1 ;;
    esac
    return 1
}
eval "$PLAN_FN"

# The same hash the shipped gate (and guide.md's WORK_PLAN_RENDER_HASH)
# computes: sha256 of the stamp-stripped body plus one trailing newline,
# first 12 hex.
pp_plan_hash() { printf '%s\n' "$1" | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-12; }

# A committed WORK_PLAN.md: header prose, marker pair at column 0, stamp line
# directly above the body, end marker directly after it (guide.md's
# splice_plan_body shape), footer outside the region.
pp_plan_file() { # $1 = stamp line, $2 = region body
    printf '# Work Plan\n\n<!-- guide:plan-body:start -->\n%s\n%s\n<!-- guide:plan-body:end -->\n\nFooter.\n' "$1" "$2"
}
PP_STAMP_BASE='_Generated: 2026-11-23T21:49:26Z (snapshot; compare against live labels)_'
PP_STAMP_HEAD='_Generated: 2026-11-24T12:00:00Z (snapshot; compare against live labels)_'
PP_REGION_BASE='## Section A

- **#1**: First
- **#2**: Second'
PP_REGION_HEAD='## Section A

- **#1**: First
- **#2**: Second
- **#3**: Third'
PP_BASE_FILE="$(pp_plan_file "$PP_STAMP_BASE" "$PP_REGION_BASE")"
PP_HEAD_FILE="$(pp_plan_file "$PP_STAMP_HEAD" "$PP_REGION_HEAD")"

PP_PLAN_DIFF='diff --git a/WORK_PLAN.md b/WORK_PLAN.md
--- a/WORK_PLAN.md
+++ b/WORK_PLAN.md
@@ -3,3 +3,4 @@'
PP_WORKLOG_DIFF='diff --git a/WORK_LOG.md b/WORK_LOG.md
--- a/WORK_LOG.md
+++ b/WORK_LOG.md
@@ -1,2 +1,5 @@'
PP_ARCHIVE_DIFF='diff --git a/work_plan/WORK_PLAN_2026-10.md b/work_plan/WORK_PLAN_2026-10.md
--- /dev/null
+++ b/work_plan/WORK_PLAN_2026-10.md
@@ -0,0 +1,2 @@'
PP_NEWFILE_DIFF='diff --git a/WORK_PLAN.md b/WORK_PLAN.md
new file mode 100644
--- /dev/null
+++ b/WORK_PLAN.md
@@ -0,0 +1,3 @@'
PP_DELFILE_DIFF='diff --git a/WORK_PLAN.md b/WORK_PLAN.md
deleted file mode 100644
--- a/WORK_PLAN.md
+++ /dev/null
@@ -1,3 +0,0 @@'

# Default fixture: the diff touches WORK_PLAN.md and genuinely changes the
# region, and the PR body carries the machine receipt for exactly that render.
export REVIEW_DIFF="$PP_PLAN_DIFF"
PP_BODY="### Changes

- **WORK_PLAN check**: written (render-hash $(pp_plan_hash "$PP_REGION_HEAD"), 2026-11-24T12:00:00Z)

Prose below the receipt."

: >"$PP_CALL_LOG"
out="$(docs_only_fast_path_plan_check 1)"
assert_eq "ELIGIBLE" "$out" "a genuine 'written' receipt whose hash matches the head region is eligible"
assert_eq "repos/owner/mine/contents/WORK_PLAN.md?ref=$REVIEW_BASE_SHA
repos/owner/mine/contents/WORK_PLAN.md?ref=$REVIEW_HEAD_SHA" "$(cat "$PP_CALL_LOG")" \
    "the gate read base and head WORK_PLAN.md exactly once each"

out="$(REVIEW_DIFF="$PP_WORKLOG_DIFF" docs_only_fast_path_plan_check 1)"
assert_eq "ELIGIBLE" "$out" "a WORK_LOG-only diff is eligible"
out="$(REVIEW_DIFF="$PP_ARCHIVE_DIFF" docs_only_fast_path_plan_check 1)"
assert_eq "ELIGIBLE" "$out" "a monthly work_plan archive diff (no plan-body region) is eligible"

echo
echo "--- a changed region without the machine receipt is not eligible ---"

PP_NOTRUN_BODY="### Changes

- **WORK_PLAN check**: NOT RUN (render-hash none, 2026-11-24T12:00:00Z)"
out="$(PP_BODY="$PP_NOTRUN_BODY" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: the PR body's 'WORK_PLAN check:' line is not a machine-rendered 'written' receipt (render-hash <12hex>, <UTC>) — free prose, 'NOT RUN' or 'render-hash none' cannot verify a changed region (#15220)" "$out" \
    "a 'NOT RUN' line over a changed region is not eligible"

PP_NONE_BODY="### Changes

- **WORK_PLAN check**: written (render-hash none, 2026-11-24T12:00:00Z)"
out="$(PP_BODY="$PP_NONE_BODY" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: the PR body's 'WORK_PLAN check:' line is not a machine-rendered 'written' receipt (render-hash <12hex>, <UTC>) — free prose, 'NOT RUN' or 'render-hash none' cannot verify a changed region (#15220)" "$out" \
    "'render-hash none' over a changed region is not eligible"

PP_PROSE_BODY="### Changes

- **WORK_PLAN check**: written by manual edit, not by update_work_plan() (render-hash none, now)"
out="$(PP_BODY="$PP_PROSE_BODY" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: the PR body's 'WORK_PLAN check:' line is not a machine-rendered 'written' receipt (render-hash <12hex>, <UTC>) — free prose, 'NOT RUN' or 'render-hash none' cannot verify a changed region (#15220)" "$out" \
    "the incident's free-prose line (hand-written region, prose receipt) is not eligible"

PP_WRONGHASH_BODY="### Changes

- **WORK_PLAN check**: written (render-hash 000000000000, 2026-11-24T12:00:00Z)"
out="$(PP_BODY="$PP_WRONGHASH_BODY" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: WORK_PLAN render-hash mismatch — PR body claims '000000000000', the head region recomputes '$(pp_plan_hash "$PP_REGION_HEAD")' (#15220)" "$out" \
    "'written' with a wrong hash is not eligible"

# The reviewer may run in a linked worktree with a different installed Guide.
PP_WORKSPACE="$(mktemp -d)" || exit 1
trap 'rm -rf "$PP_WORKSPACE"' EXIT
git init -q "$PP_WORKSPACE/main" || exit 1
git -C "$PP_WORKSPACE/main" -c user.name=Test -c user.email=test@example.org \
    -c commit.gpgsign=false commit --allow-empty -qm fixture || exit 1
git -C "$PP_WORKSPACE/main" worktree add -q --detach "$PP_WORKSPACE/review" || exit 1
mkdir -p "$PP_WORKSPACE"/{main,review}/.loom/roles
PP_GUIDE="$PP_WORKSPACE/main/.loom/roles/guide.md"
printf '%s\n' 'WORK_PLAN check' > "$PP_WORKSPACE/review/.loom/roles/guide.md"
pp_review_without_receipt() (
    cd "$PP_WORKSPACE/review" || exit 1
    PP_BODY='no receipt line at all' docs_only_fast_path_plan_check 1
)
PP_NO_RECEIPT="NOT ELIGIBLE: PR body carries 0 'WORK_PLAN check:' lines where exactly one is required (#15220)"
assert_eq "$PP_NO_RECEIPT" "$(pp_review_without_receipt)" \
    "a missing primary Guide keeps the generic missing-receipt reason"
printf '%s\n' 'WORK_PLAN check' > "$PP_GUIDE"
assert_eq "$PP_NO_RECEIPT" "$(pp_review_without_receipt)" \
    "a receipt-capable Guide keeps the generic missing-receipt reason"
printf '%s\n' '# Guide' > "$PP_GUIDE"
assert_eq "NOT ELIGIBLE: installed Guide (.loom/roles/guide.md) lacks the #14204 receipt emitter — resync installed surfaces with ./.loom/scripts/resync-installed.sh; do NOT hand-type the receipt (#15220)" \
    "$(pp_review_without_receipt)" "a stale primary Guide names the resync even from a receipt-capable worktree"

# A read error must not be mistaken for grep's successful search with no match.
chmod 000 "$PP_GUIDE"
if [[ ! -r "$PP_GUIDE" ]]; then
    assert_eq "$PP_NO_RECEIPT" "$(pp_review_without_receipt)" \
        "an unreadable primary Guide keeps the generic missing-receipt reason"
fi

PP_DUP_BODY="### Changes

- **WORK_PLAN check**: written (render-hash $(pp_plan_hash "$PP_REGION_HEAD"), 2026-11-24T12:00:00Z)
- **WORK_PLAN check**: written (render-hash $(pp_plan_hash "$PP_REGION_HEAD"), 2026-11-24T12:05:00Z)"
out="$(PP_BODY="$PP_DUP_BODY" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: PR body carries 2 'WORK_PLAN check:' lines where exactly one is required (#15220)" "$out" \
    "duplicated receipt lines are not eligible (a decoy second line cannot confuse the scan)"

echo
echo "--- stamp-only and malformed-region edits fail closed ---"

out="$(PP_HEAD_FILE="$(pp_plan_file "$PP_STAMP_HEAD" "$PP_REGION_BASE")" \
    PP_BODY="### Changes

- **WORK_PLAN check**: written (render-hash $(pp_plan_hash "$PP_REGION_BASE"), 2026-11-24T12:00:00Z)" \
    docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: stamp-only edit to the WORK_PLAN guide:plan-body region — update_work_plan() records 'current' and never writes one (#15220)" "$out" \
    "a stamp-only region edit is not eligible even with a 'written' line carrying the unchanged body's hash"

out="$(REVIEW_DIFF="$PP_NEWFILE_DIFF" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: WORK_PLAN.md newly created by this PR — the plan-body region cannot be verified (#15220)" "$out" \
    "a PR that creates WORK_PLAN.md is not eligible"

out="$(REVIEW_DIFF="$PP_DELFILE_DIFF" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: WORK_PLAN.md deleted by this PR — the plan-body region cannot be verified (#15220)" "$out" \
    "a PR that deletes WORK_PLAN.md is not eligible"

PP_MARKERS_NONE='# Work Plan

No plan-body markers in this file at all.'
out="$(PP_HEAD_FILE="$PP_MARKERS_NONE" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: WORK_PLAN.md head has missing, duplicated or unordered guide:plan-body markers (#15220)" "$out" \
    "a head WORK_PLAN.md without markers is not eligible"

out="$(PP_BASE_FILE="$PP_MARKERS_NONE" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: WORK_PLAN.md base has missing, duplicated or unordered guide:plan-body markers (#15220)" "$out" \
    "a base WORK_PLAN.md without markers fails closed (region provenance unverifiable)"

out="$(PP_HEAD_FILE="# Work Plan

<!-- guide:plan-body:start -->
$PP_STAMP_HEAD
$PP_REGION_HEAD
<!-- guide:plan-body:start -->
<!-- guide:plan-body:end -->
" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: WORK_PLAN.md head has missing, duplicated or unordered guide:plan-body markers (#15220)" "$out" \
    "duplicated start markers are not eligible"

out="$(PP_HEAD_FILE="# Work Plan

<!-- guide:plan-body:end -->
<!-- guide:plan-body:start -->
" docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: WORK_PLAN.md head has missing, duplicated or unordered guide:plan-body markers (#15220)" "$out" \
    "unordered markers (end before start) are not eligible"

echo
echo "--- an unchanged region passes without any receipt ---"

out="$(PP_HEAD_FILE="$(printf '# Work Plan\n\n<!-- guide:plan-body:start -->\n%s\n%s\n<!-- guide:plan-body:end -->\n\nFooter changed.\n' "$PP_STAMP_BASE" "$PP_REGION_BASE")" \
    PP_BODY='no receipt line' docs_only_fast_path_plan_check 1)"
assert_eq "ELIGIBLE" "$out" \
    "a WORK_PLAN.md edit confined to text outside the region is eligible without a receipt"

echo
echo "--- read failures are ENVIRONMENT, never a passed or waived content check ---"

out="$(PP_BASE_RC=1 docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: ENVIRONMENT: WORK_PLAN.md base contents read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #15220 content check" "$out" \
    "a failed base contents read is flagged as an environment failure"
out="$(PP_HEAD_RC=1 docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: ENVIRONMENT: WORK_PLAN.md head contents read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #15220 content check" "$out" \
    "a failed head contents read is flagged as an environment failure"
out="$(unset REVIEW_DIFF; docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: ENVIRONMENT: PR diff read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #15220 content check" "$out" \
    "a failed diff read is flagged as an environment failure"
out="$(PP_URL_RC=1 docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: ENVIRONMENT: base repository read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #15220 content check" "$out" \
    "a failed PR URL read is flagged as an environment failure"
out="$(REVIEW_HEAD_SHA='' docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: ENVIRONMENT: PR ref-SHA read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #15220 content check" "$out" \
    "a failed ref-SHA read is flagged as an environment failure"
out="$(PP_BODY_RC=1 docs_only_fast_path_plan_check 1)"
assert_eq "NOT ELIGIBLE: ENVIRONMENT: PR body read failed (gh error, not a PR-content verdict) — take the normal review flow; do NOT treat this as a passed or waived #15220 content check" "$out" \
    "a failed PR body read is flagged as an environment failure"

# A non-WORK_PLAN diff never reaches the contents/body reads at all.
: >"$PP_CALL_LOG"
out="$(REVIEW_DIFF="$PP_WORKLOG_DIFF" PP_BODY_RC=1 docs_only_fast_path_plan_check 1)"
assert_eq "ELIGIBLE" "$out" "a WORK_LOG-only diff stays eligible even when the body read would fail"
[[ -s "$PP_CALL_LOG" ]] && fail "a WORK_LOG-only diff read WORK_PLAN.md contents" || pass "a WORK_LOG-only diff made zero contents reads"

unset -f gh

echo
echo "--- Doc pins: judge.md and champion-pr-merge.md wire the plan-body gate (#15220) ---"

assert_doc_contains "$JUDGE_MD" \
    'docs_only_fast_path_plan_check() {' \
    "judge.md defines docs_only_fast_path_plan_check()"
assert_doc_contains "$JUDGE_MD" \
    'docs_only_fast_path_plan_region() {' \
    "judge.md defines docs_only_fast_path_plan_region()"
assert_doc_contains "$JUDGE_MD" \
    'ELIGIBILITY=$(docs_only_fast_path_plan_check "$PR_NUMBER")' \
    "judge.md folds the plan-body gate into ELIGIBILITY"
assert_doc_contains "$JUDGE_MD" \
    "#15220" \
    "judge.md documents the #15220 plan-body gate"
assert_doc_contains "$JUDGE_PROMPT_MD" \
    'guide:plan-body` region carries the machine-rendered `written` receipt' \
    "judge.md Primary Queue step 4b states the plan-body receipt condition (#15220)"

assert_doc_contains "$CHAMPION_MD" \
    'docs_only_fast_path_plan_check() {' \
    "champion-pr-merge.md defines docs_only_fast_path_plan_check()"
assert_doc_contains "$CHAMPION_MD" \
    'FAST_PATH_RESULT=$(docs_only_fast_path_plan_check "$PR_NUMBER")' \
    "champion-pr-merge.md folds the plan-body gate into FAST_PATH_RESULT"
assert_doc_contains "$CHAMPION_MD" \
    "#15220" \
    "champion-pr-merge.md documents the #15220 plan-body gate"
assert_doc_contains "$CHAMPION_PROMPT_MD" \
    'guide:plan-body` region carries the machine-rendered `written` receipt' \
    "champion-pr-merge.md fast-path lead-in states the plan-body receipt condition (#15220)"

# Judge reads the pinned comparison, Champion reads its live merge candidate.
# Compare the complete receipt policy apart from those two input adapters.
plan_policy() {
    plan_fn_block "$1" | awk '
        /^[[:space:]]*#/ {next}
        /^  if ! (raw|shas)=/ || /^  if \[\[ -z "\$\{REVIEW_DIFF/ {adapter=1}
        adapter {if ($0=="  fi") adapter=0; next}
        /^  (raw|base_sha|head_sha)=/ {next}
        {sub(/local shas base_sha/, "local base_sha"); print}
    '
}
assert_eq "$(plan_policy "$JUDGE_MD")" "$(plan_policy "$CHAMPION_MD")" \
    "Judge and Champion apply identical plan-body rules to their respective comparison inputs"

# The judge SKILL copy ships the same gate — both must carry the identical
# edit (JUDGE_SKILL_MD is the #6725-layout probe from the worklog section
# above).
assert_eq "$(plan_fn_block "$JUDGE_MD")" "$(plan_fn_block "$JUDGE_SKILL_MD")" \
    "judge-docs-only-fast-path.md and its SKILL.md ship a byte-identical plan-body gate (#15220)"

echo
echo "--- Absent sibling (#16205): a pre-#15236 consumer gets a version-aware reason, never ELIGIBLE ---"

# The rule lives at the LOAD SITE (the role prompts), not in the sibling. A
# Judge dispatched from a post-#15307 judge.md onto a consumer whose installed
# tree still inlines the checks never reaches the sibling, so a reason placed
# there (#15766's stale-Guide text) cannot be seen; the prompt must say what
# an absent sibling means. Pin the probe needle, the version-aware reason with
# its resync remedy, the plain wording kept for a genuinely missing file, and
# the fail-closed continuation — in both prompts.
ABSENT_SIBLING_REASON="installed surfaces predate #15236 (fast path still inlined in this repo's prompt)"
ABSENT_SIBLING_RESYNC='./.loom/scripts/resync-installed.sh'

absent_sibling_block() {
    # The "**Sibling absent (#16205).**" paragraph through its closing line
    # ("... only.") — the region the role prompts own.
    awk '/^\*\*Sibling absent \(#16205\)\.\*\*/{p=1} p{print} p && /only\.$/{exit}' "$1"
}

# The region must exist before any block-scoped pin runs — otherwise the
# `assert_not_contains` pins below pass vacuously on an empty string.
JUDGE_ABSENT_BLOCK="$(absent_sibling_block "$JUDGE_PROMPT_MD")"
CHAMPION_ABSENT_BLOCK="$(absent_sibling_block "$CHAMPION_PROMPT_MD")"
[[ -n "$JUDGE_ABSENT_BLOCK" ]] || { echo "FATAL: judge.md carries no '**Sibling absent (#16205).**' rule"; exit 1; }
[[ -n "$CHAMPION_ABSENT_BLOCK" ]] || { echo "FATAL: champion-pr-merge.md carries no '**Sibling absent (#16205).**' rule"; exit 1; }

for prompt in "$JUDGE_PROMPT_MD" "$CHAMPION_PROMPT_MD"; do
    name="$(basename "$prompt")"
    assert_doc_contains "$prompt" 'docs_only_fast_path_check() {' \
        "$name absent-sibling rule names the pre-#15236 probe needle"
    assert_doc_contains "$prompt" "$ABSENT_SIBLING_REASON" \
        "$name absent-sibling rule reports the version skew by name"
    assert_doc_contains "$prompt" "$ABSENT_SIBLING_RESYNC" \
        "$name absent-sibling reason names the resync remedy"
    assert_doc_contains "$prompt" 'genuinely missing file' \
        "$name absent-sibling rule keeps the plain wording when nothing is inlined either"
done

# Reason and remedy as ONE quotable string on one line, per surface: prose
# with a backticked path for Judge, a bash assignment (no backticks inside
# the value) for Champion.
assert_doc_contains "$JUDGE_PROMPT_MD" \
    "$ABSENT_SIBLING_REASON; run \`$ABSENT_SIBLING_RESYNC\`" \
    "judge.md states the version-aware reason and remedy as one quotable string"
assert_doc_contains "$CHAMPION_PROMPT_MD" \
    "FAST_PATH_RESULT=\"NOT ELIGIBLE: $ABSENT_SIBLING_REASON; run $ABSENT_SIBLING_RESYNC\"" \
    "champion-pr-merge.md states the version-aware reason and remedy as one FAST_PATH_RESULT value"

# The "absent too" branch keeps today's wording, scoped to the rule's region.
assert_contains "$JUDGE_ABSENT_BLOCK" \
    '`judge-docs-only-fast-path.md` isn'"'"'t installed in this repo' \
    "judge.md absent-sibling rule keeps the not-installed wording for a genuinely missing sibling"
assert_contains "$CHAMPION_ABSENT_BLOCK" 'keep the default' \
    "champion-pr-merge.md absent-sibling rule keeps the fail-closed default for a genuinely missing sibling"

# Each branch ends in the fail-closed continuation, never an approval.
assert_doc_contains "$JUDGE_PROMPT_MD" 'and continue with the full evaluation' \
    "judge.md absent-sibling branch ends in the full evaluation, never an approval"
assert_doc_contains "$JUDGE_PROMPT_MD" 'there is no fast path in this pass' \
    "judge.md absent-sibling branch states there is no fast path"
assert_doc_contains "$CHAMPION_PROMPT_MD" 'fall through to the standing-authorization check below' \
    "champion-pr-merge.md absent-sibling branch falls through, never approves"

# No path from an absent sibling to ELIGIBLE: the probe changes the reason
# text only, so the rule's region must never carry an ELIGIBLE assignment.
assert_not_contains "$JUDGE_ABSENT_BLOCK" 'ELIGIBILITY="ELIGIBLE"' \
    "judge.md absent-sibling rule never assigns ELIGIBILITY=ELIGIBLE"
assert_not_contains "$CHAMPION_ABSENT_BLOCK" 'FAST_PATH_RESULT="ELIGIBLE"' \
    "champion-pr-merge.md absent-sibling rule never assigns FAST_PATH_RESULT=ELIGIBLE"

# The judge SKILL copy (Codex runtime) ships the same rule byte-identical —
# the lockstep the gated sibling already keeps (#15048). Mirror of the
# PROMPT_DIR probe above (#6725).
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    JUDGE_SKILL_PROMPT_MD="$SCRIPTS_DIR/../../.agents/skills/loom-judge/SKILL.md"
    CHAMPION_SKILL_PROMPT_MD="$SCRIPTS_DIR/../../.agents/skills/loom-champion/SKILL.md"
else
    JUDGE_SKILL_PROMPT_MD="$SCRIPTS_DIR/../.agents/skills/loom-judge/SKILL.md"
    CHAMPION_SKILL_PROMPT_MD="$SCRIPTS_DIR/../.agents/skills/loom-champion/SKILL.md"
fi
assert_doc_contains "$JUDGE_SKILL_PROMPT_MD" "$ABSENT_SIBLING_REASON" \
    "loom-judge/SKILL.md absent-sibling rule reports the version skew by name"
assert_eq "$(absent_sibling_block "$JUDGE_PROMPT_MD")" "$(absent_sibling_block "$JUDGE_SKILL_PROMPT_MD")" \
    "judge.md and loom-judge/SKILL.md ship a byte-identical absent-sibling rule (#16205)"

# The champion SKILL carries no load-gate table today, so champion-pr-merge.md
# is the rule's only Champion surface. Should it ever name the sibling, it
# becomes a load site too and must carry the rule (forward-compatible mirror).
if grep -qF 'champion-docs-only-fast-path' "$CHAMPION_SKILL_PROMPT_MD"; then
    assert_doc_contains "$CHAMPION_SKILL_PROMPT_MD" "$ABSENT_SIBLING_REASON" \
        "loom-champion/SKILL.md names the sibling, so it carries the absent-sibling rule too"
fi


# Run the shipped review-start, file-list, final CAS and approval blocks in order.
# Both heads have passing CI. Only the commit whose files were read can receive a verdict.
docs_review_block() {
    awk -v needle="$2" '
        /^[[:space:]]*```bash[[:space:]]*$/ { block=1; body=""; hit=0; next }
        block && /^[[:space:]]*```[[:space:]]*$/ { if (hit) { printf "%s",body; exit }; block=0 }
        block { body=body $0 "\n"; if (index($0,needle)) hit=1 }
    ' "$1"
}
DOCS_CASE="$PP_WORKSPACE/head-pin"
mkdir -p "$DOCS_CASE/.loom/scripts"
cat >"$DOCS_CASE/.loom/scripts/post-verdict.sh" <<'EOF'
#!/bin/sh
printf '%s %s %s\n' "$1" "$2" "$3" >> writes
EOF
chmod +x "$DOCS_CASE/.loom/scripts/post-verdict.sh"
(
    cd "$DOCS_CASE" || exit 1
    git init -q
    git config user.name Fixture
    git config user.email fixture@example.invalid
    git config commit.gpgsign false
    git config color.ui always
    git commit --allow-empty -qm base
    git tag fixture-base
    echo docs > README.md
    git add README.md && git commit -qm docs && git tag fixture-docs
    echo code > source.c
    git add source.c && git commit -qm code && git tag fixture-code
) || exit 1
cat >"$DOCS_CASE/review" <<'EOF'
set -e
N=42
REVIEW_STARTED=fixture
ISSUE_BODY_ARGS=()
gh() {
    case "$*" in
        "pr view 42 --json baseRefOid,headRefOid"*) printf '%s\t%s\n' "$BASE" "$START" ;;
        api*"pulls/42/files"*) echo README.md ;;
        "pr view 42 --json labels,headRefOid,baseRefOid") printf '{"labels":[{"name":"loom:reviewing"}],"baseRefOid":"%s","headRefOid":"%s"}\n' "$FINAL_BASE" "$FINAL_HEAD" ;;
        *) return 1 ;;
    esac
}
loom-daemon() { [[ "$1 $2 $3" = "lease pr fence" ]]; }
EOF
pin_line=$(grep -nF 'REVIEW_REFS=$(gh pr view' "$JUDGE_PROMPT_MD" | cut -d: -f1)
if [[ "$pin_line" =~ ^[0-9]+$ && "$pin_line" -lt "$STEP4B_LN" ]]; then
    pass "Judge pins the commits before docs-only eligibility"
else
    fail "Judge review pin is absent or starts after eligibility"
fi
docs_review_block "$JUDGE_PROMPT_MD" 'REVIEW_REFS=$(gh pr view' >>"$DOCS_CASE/review"
docs_review_block "$JUDGE_PROMPT_MD" "$FILES_READ" >>"$DOCS_CASE/review"
echo '[[ "$FILES" = README.md ]]' >>"$DOCS_CASE/review"
docs_review_block "$JUDGE_MD" '# Pinned docs-only file list' >>"$DOCS_CASE/review"
docs_review_block "$JUDGE_MD" 'docs_only_fast_path_check() {' >>"$DOCS_CASE/review"
echo '[[ "$ELIGIBILITY" = ELIGIBLE ]] || exit 3' >>"$DOCS_CASE/review"
echo '[[ "$REVIEW_DIFF" = "diff --git "* ]] || exit 4' >>"$DOCS_CASE/review"
docs_review_block "$JUDGE_PROMPT_MD" 'CURRENT=$(gh pr view $N --json labels,headRefOid,baseRefOid)' >>"$DOCS_CASE/review"
docs_review_block "$JUDGE_MD" '# ISSUE_BODY_ARGS is the per-issue argument list' >"$DOCS_CASE/publish"
cat >>"$DOCS_CASE/review" <<'EOF'
if [[ "${DROP_PIN:-}" = yes ]]; then unset REVIEW_HEAD_SHA; fi
export REVIEW_BASE_SHA REVIEW_HEAD_SHA VERDICT_BASE_SHA VERDICT_SHA PR_NUMBER REVIEW_STARTED FILES
bash publish
EOF
docs_publication_case() {
    local start="$1" finish="$2" base="$3" expected="$4" writes="$5" scenario="$6" rc=0
    : >"$DOCS_CASE/writes"
    (cd "$DOCS_CASE" && BASE="$(git rev-parse fixture-base)" START="$start" FINAL_HEAD="$finish" FINAL_BASE="$base" bash review) >"$DOCS_CASE/run.log" 2>&1 || rc=$?
    [[ "$rc" = "$expected" ]] || cat "$DOCS_CASE/run.log" >&2
    assert_eq "$expected" "$rc" "$scenario returns the expected status"
    assert_eq "$writes" "$(cat "$DOCS_CASE/writes")" "$scenario produces the expected verdict writes"
}
base=$(git -C "$DOCS_CASE" rev-parse fixture-base)
docs=$(git -C "$DOCS_CASE" rev-parse fixture-docs)
code=$(git -C "$DOCS_CASE" rev-parse fixture-code)
docs_publication_case "$docs" "$docs" "$base" 0 "42 approved $docs" 'the reviewed docs commit'
docs_publication_case "$docs" "$code" "$base" 1 '' 'the head advances after the file-list read'
docs_publication_case "$code" "$code" "$base" 3 '' 'the head returns to a code commit after a live README-only listing'
docs_publication_case "$docs" "$docs" "$code" 1 '' 'the base changes after the file-list read'
DROP_PIN=yes docs_publication_case "$docs" "$docs" "$base" 1 '' 'a fresh publication shell without the original pin'

echo
echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]] || exit 1
