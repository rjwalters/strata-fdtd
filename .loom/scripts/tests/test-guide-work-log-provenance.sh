#!/usr/bin/env bash
# test-guide-work-log-provenance.sh - Regression test for issue #13760
#
# A Guide backfill wrote another repository's merged history into a consumer
# repo's WORK_LOG.md (sg13g2-vco#311: 61 entries above that repo's highest
# number, verbatim titles from sg13g2-comparator), and Judge's docs-only fast
# path approved the file-name shape without reading the content. The Guide
# side fix is the #13760 provenance gate: before update_work_log() writes
# anything, compose_work_log_delta() emits the exact canonical lines the tick
# would publish and verify_work_log_provenance() verifies every one against
# the pinned repo — number exists there, kind matches (merged PR vs closed
# issue), title matches; a foreign/missing/wrong-kind/mismatched/unreadable
# entry refuses the whole delta.
#
# Verifies (stubbed `$GH_READ`, hermetic, two named repositories):
#   1. compose_work_log_delta() emits the canonical renderer format from the
#      candidate JSON arrays.
#   2. verify_work_log_provenance() ACCEPTS a delta whose entries match the
#      pinned repo (a merged PR and a closed issue), and a zero-entry delta
#      (no-op tick) with no forge reads at all.
#   3. It REJECTS a wrong-repo listing: a number absent from the target, a
#      number present with a different title, and a number present with the
#      wrong kind (target has an issue where the entry records a PR).
#   4. It REJECTS a foreign row carrying the SAME number and title as a real
#      target item, when the entry itself names the foreign repository —
#      source-supplied repository identity cannot override the target binding.
#   5. It REJECTS a mixed valid/invalid delta (no partial writes) and fails
#      closed on a temporary forge failure.
#   6. Every forge read hit the TARGET repository only (the stub records what
#      was queried), and distinct numbers are read once each.
#   7. update_work_log() actually wires the gate: the call sites exist in the
#      shipped prompt, after the debounce gate and before the write.
#   8. A repeated number's LATER records are verified against the cached
#      fetch — a conflicting-title or wrong-kind duplicate is rejected in
#      both orders, not skipped as a duplicate (#14532 review).
#   9. State: only a merged PR and a closed issue pass; an open PR, a
#      closed-unmerged PR, and an open issue are all rejected.
#  10. Withheld titles (#16151): compose_work_log_delta() renders a closed
#      issue whose number is in its third argument as the ONE fixed literal
#      row `- **Issue #N** (closed): [title redacted]` (no text of the title,
#      other rows verbatim), and verify_work_log_provenance() accepts that
#      literal in place of the title for a real closed issue ONLY — still
#      refused for a missing number, a PR number, an open issue, a PR row, a
#      foreign-repo identity, and the literal with trailing text or a
#      free-text paraphrase in its place.
#  11. The presence check work_log_has_issue() recognises the redacted row,
#      so the next tick treats the issue as recorded (#16151).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [[ -f "$REPO_ROOT/.claude/commands/loom/guide-documents.md" ]]; then
    GUIDE_MD="$REPO_ROOT/.claude/commands/loom/guide-documents.md"
else
    GUIDE_MD="$REPO_ROOT/defaults/.claude/commands/loom/guide-documents.md"
fi
source "$SCRIPT_DIR/lib/assert.sh"

extract() { awk -v re="^$1\\\\(\\\\) \\\\{" '$0 ~ re {f=1} f{print} /^\}/{if(f) exit}' "$GUIDE_MD"; }

CWD_FN="$(extract compose_work_log_delta)"
VWP="$(extract verify_work_log_provenance)"
[[ -n "$CWD_FN" && -n "$VWP" ]] || { echo "FATAL: helpers not found in guide.md"; exit 1; }
pass "helpers extracted from $GUIDE_MD"

# Stub: forge state for TWO named repositories. owner/mine is the pinned
# target (PR #5 "Add widget", closed issue #7 "Fix gizmo"); owner/other is a
# foreign repo the gate must never query. Every call is recorded to
# $GH_CALL_LOG so the tests can assert which target was actually queried.
# FAIL_LOOKUP=1 simulates a temporary forge failure (the call is logged, then
# exits 1).
GH_CALL_LOG="$(mktemp)"
GH_STUB="$(mktemp -d)/gh"
cat >"$GH_STUB" <<EOF
#!/usr/bin/env bash
printf '%s\n' "\$2" >> "$GH_CALL_LOG"
[[ "\${FAIL_LOOKUP:-}" == 1 ]] && exit 1
case "\$2" in
  repos/owner/mine/issues/5) printf 'Add widget\ttrue\tclosed\ttrue' ;;
  repos/owner/mine/issues/7) printf 'Fix gizmo\tfalse\tclosed\tfalse' ;;
  repos/owner/mine/issues/10) printf 'Draft thing\ttrue\topen\tfalse' ;;
  repos/owner/mine/issues/11) printf 'Open thing\tfalse\topen\tfalse' ;;
  repos/owner/mine/issues/12) printf 'Closed unmerged\ttrue\tclosed\tfalse' ;;
  *) exit 1 ;;
esac
EOF
chmod +x "$GH_STUB"
export GH_READ="$GH_STUB" GUIDE_REPO="owner/mine"
eval "$CWD_FN"
eval "$VWP"

echo "Test 1: compose_work_log_delta emits the canonical renderer format"
DELTA="$(compose_work_log_delta \
  '[{"number":5,"title":"Add widget"},{"number":6,"title":"Tidy docs"}]' \
  '[{"number":7,"title":"Fix gizmo"}]')"
assert_eq '- **PR #5**: Add widget
- **PR #6**: Tidy docs
- **Issue #7** (closed): Fix gizmo' "$DELTA" "delta composed as - **PR #N**: Title / - **Issue #N** (closed): Title"
DELTA="$(compose_work_log_delta '[]' '[]')"
assert_eq '' "$DELTA" "empty candidate arrays compose an empty delta (no-op tick)"

echo "Test 1b: compose_work_log_delta renders the withheld-title literal (#16151)"
# $3 = space-separated closed-issue numbers whose title must not be published.
# Those rows carry the ONE fixed literal in place of the title; every other
# row (PRs always, issues not listed) stays verbatim.
DELTA="$(compose_work_log_delta \
  '[{"number":5,"title":"Add widget"}]' \
  '[{"number":7,"title":"Fix gizmo"},{"number":11,"title":"Open thing"}]' \
  '7')"
assert_eq '- **PR #5**: Add widget
- **Issue #7** (closed): [title redacted]
- **Issue #11** (closed): Open thing' "$DELTA" \
  "a withheld issue number renders the fixed literal; PRs and unlisted issues stay verbatim"
DELTA="$(compose_work_log_delta '[]' '[{"number":7,"title":"Fix gizmo"},{"number":11,"title":"Open thing"}]' '7 11')"
assert_eq '- **Issue #7** (closed): [title redacted]
- **Issue #11** (closed): [title redacted]' "$DELTA" \
  "several withheld numbers each render the literal"
DELTA="$(compose_work_log_delta '[]' '[{"number":7,"title":"Fix gizmo"}]' '')"
assert_eq '- **Issue #7** (closed): Fix gizmo' "$DELTA" \
  "an empty withheld list renders every title verbatim"
DELTA="$(compose_work_log_delta '[]' '[{"number":7,"title":"Fix gizmo"}]')"
assert_eq '- **Issue #7** (closed): Fix gizmo' "$DELTA" \
  "an omitted third argument renders every title verbatim (today's behaviour)"
DELTA="$(compose_work_log_delta '[]' '[{"number":7,"title":"Fix gizmo"},{"number":70,"title":"Other"}]' '7')"
assert_eq '- **Issue #7** (closed): [title redacted]
- **Issue #70** (closed): Other' "$DELTA" \
  "a withheld number never matches a longer number that merely starts with it"
DELTA="$(compose_work_log_delta '[{"number":7,"title":"Fix gizmo"}]' '[]' '7')"
assert_eq '- **PR #7**: Fix gizmo' "$DELTA" \
  "a withheld number never redacts a PR row (PRs are out of scope, #16151)"
if compose_work_log_delta '[]' '[{"number":7,"title":"Fix gizmo"}]' '7' | grep -q 'Fix gizmo'; then
  fail "the withheld title leaked into the composed delta"
else
  pass "the withheld title appears nowhere in the composed delta"
fi

echo "Test 2: matching target entries pass"
verify_work_log_provenance $'- **PR #5**: Add widget' 2>/dev/null \
  && pass "matching target PR accepted" || fail "matching target PR rejected"
verify_work_log_provenance $'- **Issue #7** (closed): Fix gizmo' 2>/dev/null \
  && pass "matching closed issue accepted" || fail "matching closed issue rejected"
verify_work_log_provenance $'- **PR #5**: Add widget\n- **Issue #7** (closed): Fix gizmo' 2>/dev/null \
  && pass "mixed PR+issue delta accepted" || fail "mixed PR+issue delta rejected"
verify_work_log_provenance $'### 2026-11-19\n\nSome prose mentioning #5 and a non-canonical line\n- **PR #5**: Add widget' 2>/dev/null \
  && pass "prose and non-canonical lines are skipped (only canonical records verified)" || fail "prose lines were treated as records"

echo "Test 3: zero-entry delta passes with NO forge reads"
: >"$GH_CALL_LOG"
verify_work_log_provenance '' 2>/dev/null \
  && pass "empty delta accepted (no-op preserved)" || fail "empty delta rejected"
[[ -s "$GH_CALL_LOG" ]] && fail "empty delta still queried the forge" || pass "empty delta made zero forge reads"

echo "Test 4: wrong-repo listing rejected"
verify_work_log_provenance $'- **PR #99**: Brand new feature' 2>/dev/null \
  && fail "number absent from the target accepted" || pass "number absent from the target rejected"
verify_work_log_provenance $'- **PR #5**: Some other repo\x27s title' 2>/dev/null \
  && fail "wrong title accepted" || pass "wrong title rejected"
verify_work_log_provenance $'- **Issue #5** (closed): Add widget' 2>/dev/null \
  && fail "wrong kind accepted (target #5 is a PR)" || pass "wrong kind rejected (target #5 is a PR)"
verify_work_log_provenance $'- **PR #7**: Fix gizmo' 2>/dev/null \
  && fail "wrong kind accepted (target #7 is an issue)" || pass "wrong kind rejected (target #7 is an issue)"

echo "Test 5: source-supplied repository identity cannot override the target binding"
# Same number AND same title as the real target item — but the entry names a
# foreign repository, so it must be refused regardless of the coincidence.
verify_work_log_provenance $'- **PR owner/other#5**: Add widget' 2>/dev/null \
  && fail "foreign-repo-identified entry with matching number+title accepted" \
  || pass "foreign-repo-identified entry refused even with matching number+title"
verify_work_log_provenance $'- **Issue owner/other#7** (closed): Fix gizmo' 2>/dev/null \
  && fail "foreign-repo-identified issue entry accepted" \
  || pass "foreign-repo-identified issue entry refused"

echo "Test 6: mixed valid/invalid delta refused whole (no partial writes)"
verify_work_log_provenance $'- **PR #5**: Add widget\n- **PR #99**: Not there' 2>/dev/null \
  && fail "mixed valid+invalid delta accepted" || pass "one bad entry refuses the whole delta"

echo "Test 7: temporary forge failure fails closed"
FAIL_LOOKUP=1 verify_work_log_provenance $'- **PR #5**: Add widget' 2>/dev/null \
  && fail "forge failure treated as pass" || pass "unreadable target lookup fails closed"

echo "Test 8: the target actually queried is the pinned repo; distinct numbers read once"
: >"$GH_CALL_LOG"
verify_work_log_provenance $'- **PR #5**: Add widget\n- **Issue #7** (closed): Fix gizmo\n- **PR #5**: Add widget' 2>/dev/null \
  && pass "delta with a duplicate number accepted" || fail "delta with a duplicate number rejected"
assert_eq "repos/owner/mine/issues/5
repos/owner/mine/issues/7" "$(cat "$GH_CALL_LOG")" \
  "exactly two reads, both against the pinned repo owner/mine, deduped by number"
if grep -q 'owner/other' "$GH_CALL_LOG"; then
  fail "the gate queried the foreign repository"
else
  pass "the gate never queried the foreign repository"
fi

echo "Test 8b: a duplicate number's LATER record is verified, not skipped (#14532)"
# Conflicting-title duplicate: the first record verifies, and the second record
# for the SAME number must be checked against the cached fetch — accepted unread
# is the hole this closes. Both orders.
verify_work_log_provenance $'- **PR #5**: Add widget\n- **PR #5**: sim: probe the Row 4b band-edge kickback rejects' 2>/dev/null \
  && fail "conflicting duplicate title accepted (valid record first)" || pass "conflicting duplicate title rejected (valid record first)"
verify_work_log_provenance $'- **PR #5**: sim: probe the Row 4b band-edge kickback rejects\n- **PR #5**: Add widget' 2>/dev/null \
  && fail "conflicting duplicate title accepted (foreign record first)" || pass "conflicting duplicate title rejected (foreign record first)"
# Wrong-kind duplicate: a PR record and an issue record for the SAME number,
# both orders.
verify_work_log_provenance $'- **PR #5**: Add widget\n- **Issue #5** (closed): Add widget' 2>/dev/null \
  && fail "wrong-kind duplicate accepted (PR then issue)" || pass "wrong-kind duplicate rejected (PR then issue)"
verify_work_log_provenance $'- **Issue #5** (closed): Add widget\n- **PR #5**: Add widget' 2>/dev/null \
  && fail "wrong-kind duplicate accepted (issue then PR)" || pass "wrong-kind duplicate rejected (issue then PR)"

echo "Test 8c: state checks — merged PRs and closed issues only"
verify_work_log_provenance $'- **PR #10**: Draft thing' 2>/dev/null \
  && fail "open PR accepted" || pass "open PR rejected (not merged)"
verify_work_log_provenance $'- **PR #12**: Closed unmerged' 2>/dev/null \
  && fail "closed-unmerged PR accepted" || pass "closed-unmerged PR rejected (not merged)"
verify_work_log_provenance $'- **Issue #11** (closed): Open thing' 2>/dev/null \
  && fail "open issue accepted" || pass "open issue rejected (not closed)"

echo "Test 8d: withheld-title literal rows (#16151)"
# The ONE fixed literal `- **Issue #N** (closed): [title redacted]` stands in
# for a closed issue's title when that title must not be published (#8589),
# so the row is recorded instead of dropped. It is accepted in place of the
# title ONLY: the number/kind/state checks above still run against the forge.
: >"$GH_CALL_LOG"
verify_work_log_provenance $'- **Issue #7** (closed): [title redacted]' 2>/dev/null \
  && pass "the literal is accepted for a real closed issue" || fail "the literal was refused for a real closed issue"
assert_eq "repos/owner/mine/issues/7" "$(cat "$GH_CALL_LOG")" \
  "the literal row is still verified against the forge (one read: number, kind, state)"
verify_work_log_provenance $'- **PR #5**: Add widget\n- **Issue #7** (closed): [title redacted]' 2>/dev/null \
  && pass "a verbatim PR row and a redacted issue row pass together" || fail "mixed verbatim/redacted delta rejected"
# A number recorded both verbatim and redacted: each record is verified on
# its own (the verbatim row against the forge title, the redacted row against
# the literal, both against number/kind/state) — neither is skipped (#14532).
verify_work_log_provenance $'- **Issue #7** (closed): Fix gizmo\n- **Issue #7** (closed): [title redacted]' 2>/dev/null \
  && pass "verbatim + redacted records for one number are each verified and accepted" \
  || fail "verbatim + redacted records for one number were rejected"
verify_work_log_provenance $'- **Issue #99** (closed): [title redacted]' 2>/dev/null \
  && fail "the literal was accepted for a number missing from the target" || pass "the literal is refused for a number missing from the target"
verify_work_log_provenance $'- **Issue #5** (closed): [title redacted]' 2>/dev/null \
  && fail "the literal was accepted for a PR number" || pass "the literal is refused for a PR number (wrong kind)"
verify_work_log_provenance $'- **Issue #11** (closed): [title redacted]' 2>/dev/null \
  && fail "the literal was accepted for an open issue" || pass "the literal is refused for an open issue (not closed)"
verify_work_log_provenance $'- **PR #5**: [title redacted]' 2>/dev/null \
  && fail "a PR row carrying the literal was accepted" || pass "a PR row carrying the literal is refused (PR rows never take it)"
verify_work_log_provenance $'- **Issue #7** (closed): [title redacted] extra' 2>/dev/null \
  && fail "the literal with trailing text was accepted" || pass "the literal with trailing text is refused"
verify_work_log_provenance $'- **Issue #7** (closed): [title redacted' 2>/dev/null \
  && fail "a truncated literal was accepted" || pass "a truncated literal is refused"
verify_work_log_provenance $'- **Issue #7** (closed): title withheld (host identifier)' 2>/dev/null \
  && fail "a free-text description in place of the title was accepted" || pass "a free-text description in place of the title is refused"
verify_work_log_provenance $'- **Issue owner/other#7** (closed): [title redacted]' 2>/dev/null \
  && fail "a foreign-repo-identified redacted row was accepted" || pass "a foreign-repo-identified redacted row is refused"
FAIL_LOOKUP=1 verify_work_log_provenance $'- **Issue #7** (closed): [title redacted]' 2>/dev/null \
  && fail "the literal was accepted without a readable forge lookup" || pass "the literal fails closed on an unreadable lookup"
if verify_work_log_provenance $'- **Issue #7** (closed): [title redacted]' 2>&1 | grep -qi 'mismatch'; then
  fail "the literal row was compared as a title mismatch"
else
  pass "the literal row is never treated as a title mismatch"
fi

echo "Test 8e: work_log_has_issue recognises the redacted row (#16151)"
# The presence check keys on the bullet lead-in, never the title, so a row
# written with the literal ends the next tick's re-evaluation of the issue.
WLH_FN="$(extract work_log_has_issue)"
[[ -n "$WLH_FN" ]] || { echo "FATAL: work_log_has_issue not found in guide.md"; exit 1; }
DOCS_WT="$(mktemp -d)"
printf '%s\n' '- **Issue #7** (closed): [title redacted]' >"$DOCS_WT/WORK_LOG.md"
eval "$WLH_FN"
# The helper falls back to the monthly archives through $WORK_LOG_ARCHIVE_GLOB
# (#16197), so carry guide.md's own definition rather than restating the pattern.
WLH_GLOB="$(grep -m1 '^WORK_LOG_ARCHIVE_GLOB=' "$GUIDE_MD")"
[[ -n "$WLH_GLOB" ]] || { echo "FATAL: WORK_LOG_ARCHIVE_GLOB not found in guide.md"; exit 1; }
eval "$WLH_GLOB"
work_log_has_issue 7 \
  && pass "a redacted row counts as recorded for its issue number" || fail "a redacted row was read as absent"
work_log_has_issue 70 \
  && fail "presence check matched a longer number (#70 against a #7 row)" || pass "a longer number is still absent"
work_log_has_issue 8 \
  && fail "presence check matched an unrecorded number" || pass "an unrecorded number is still absent"
rm -rf "$DOCS_WT"

echo "Test 9: update_work_log() wires the gate before the write"
AWK_OUT="$(awk '/^update_work_log\(\) \{/{f=1} f{print} f && /^\}$/{exit}' "$GUIDE_MD")"
assert_contains "$AWK_OUT" 'delta="$(compose_work_log_delta "$new_prs" "$new_issues" "${WORK_LOG_WITHHELD_TITLES:-}")"' \
  "update_work_log composes the delta from the verified candidates, passing the withheld-title list through"
assert_contains "$AWK_OUT" 'verify_work_log_provenance "$delta"' \
  "update_work_log gates the delta before writing"
assert_contains "$AWK_OUT" 'PROVENANCE GATE' \
  "update_work_log marks the gate do-not-remove"
# Ordering: the compose call must precede the gate call, and both must precede
# the write step ("Group entries by date").
C_LINE="$(grep -n 'compose_work_log_delta "\$new_prs"' <<<"$AWK_OUT" | cut -d: -f1)"
V_LINE="$(grep -n 'verify_work_log_provenance "\$delta"' <<<"$AWK_OUT" | cut -d: -f1)"
W_LINE="$(grep -n 'Group entries by date' <<<"$AWK_OUT" | cut -d: -f1)"
if [[ -n "$C_LINE" && -n "$V_LINE" && -n "$W_LINE" && "$C_LINE" -lt "$V_LINE" && "$V_LINE" -lt "$W_LINE" ]]; then
  pass "gate order: compose -> verify -> write"
else
  fail "gate order wrong (compose=$C_LINE verify=$V_LINE write=$W_LINE)"
fi

echo "Test 9b: the compose/gate lockstep names the redaction literal (#16151)"
# TITLE ESCAPING LOCKSTEP: the renderer's one redaction and the gate's one
# accepted substitute are the same literal, named in both function headers
# (the contiguous `#` block directly above each function).
header_of() {
  awk -v fn="$1" '/^#/ {buf = buf $0 "\n"; next} $0 ~ "^" fn "\\(\\) \\{" {printf "%s", buf; exit} {buf = ""}' "$GUIDE_MD"
}
assert_contains "$(header_of compose_work_log_delta)" '[title redacted]' "compose_work_log_delta's header names the redaction literal"
assert_contains "$(header_of verify_work_log_provenance)" 'TITLE ESCAPING LOCKSTEP' "the gate keeps its lockstep comment"
assert_contains "$(header_of verify_work_log_provenance)" '[title redacted]' "the gate's lockstep header names the redaction literal"
assert_contains "$CWD_FN" '[title redacted]' "compose_work_log_delta's code carries the redaction literal"
assert_contains "$VWP" '[title redacted]' "verify_work_log_provenance's code carries the redaction literal"
# The Step 2 prose tells the agent to record the row, not drop the issue, and
# names the shell variable update_work_log() reads the list from.
assert_grep '^- \*\*Issue #N\*\* \(closed\): \[title redacted\]' "$GUIDE_MD" \
  "guide.md's redaction rule names the fixed row to write instead of omitting the issue"
assert_grep 'WORK_LOG_WITHHELD_TITLES' "$GUIDE_MD" \
  "guide.md documents the withheld-title list the renderer reads"

echo
echo "Tests run: $TESTS_RUN, passed: $TESTS_PASSED, failed: $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]] || exit 1
echo "All tests passed"
