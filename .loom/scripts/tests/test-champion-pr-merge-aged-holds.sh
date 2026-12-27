#!/usr/bin/env bash
# test-champion-pr-merge-aged-holds.sh - #17035: an aged bare `loom:sequenced`
# hold whose subject is gone reaches Champion's Merge-Risk Hold Digest, and
# the refresh that reports it changes no label.
#
# A bare `loom:sequenced` label is a human hold: the merge-sequencing pass
# never releases it and the work finder passes the PR over as `sequenced`, so
# nothing said when such a hold had outlived its subject (one sat for 33 h
# after the parent it named had merged). `loom-daemon merge-pr aged-holds` is
# the read-only scan; Step 1c of the digest renders it.
#
# Extract-and-execute (#7979), not a mirror: the SHIPPED bash blocks are lifted
# out of champion-pr-merge.md and run against canned scan JSON with
# `loom-daemon`, `gh` and `$GH_READ` stubbed. Blocks run:
#   1. the Per-PR Digest Step 1c block -> the count line, the evaluation note
#      and the aged-hold table, for one hold / none / a failed scan / a scan
#      that could not fully evaluate; it calls no forge write;
#   2. the Per-PR Digest Step 2 block -> the digest body carries the aged-hold
#      section, and only the digest issue is written; a hold a human lifted
#      has left the body on the next refresh.
#
# Hermetic: no network, no forge, no tokens.
#
# Usage:
#   ./.loom/scripts/tests/test-champion-pr-merge-aged-holds.sh

# SC2034: the AGED_*/DIGEST_* fixtures are read by the eval'd shipped blocks,
# which shellcheck cannot see. SC2317: run_step1c/run_step2 are invoked via
# command substitution the checker cannot trace.
# shellcheck disable=SC2034,SC2317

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
CHAMPION_COMMON_MD="$PROMPT_DIR/champion-common.md"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# Local assert_contains kept: uses grep -qF matching; shared helper uses a bash substring match.
assert_contains() {
    if grep -qF -- "$2" <<<"$1"; then pass "$3"; else fail "$3 (missing '$2' in: $1)"; fi
}
assert_lacks() {
    if grep -qF -- "$2" <<<"$1"; then fail "$3 (unexpected '$2' in: $1)"; else pass "$3"; fi
}
assert_doc_contains() { # <file> <literal> <msg>
    if grep -qF -- "$2" "$1"; then pass "$3"; else fail "$3 (missing literal in $(basename "$1"): $2)"; fi
}

# Print the first ```bash block that follows the first line containing $1.
extract_block() {
    awk -v m="$1" '
        f == 0 && index($0, m) { f = 1; next }
        f == 1 && /^```bash$/  { f = 2; next }
        f == 2 && /^```$/      { exit }
        f == 2                 { print }
    ' "$CHAMPION_MD"
}

STEP1C="$(extract_block '**Step 1c — aged bare sequencing holds')"
STEP2="$(extract_block '**Step 2 — write the digest to a durable tracking issue')"

WORK="$(mktemp -d)" && trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/.loom/scripts"
printf '%s\n' '#!/usr/bin/env bash' 'echo "POST $*" >>"$STUB_LOG"' >"$WORK/.loom/scripts/post-comment.sh"
printf '%s\n' '#!/usr/bin/env bash' 'echo "CREATE $*" >>"$STUB_LOG"' \
    'echo "https://github.com/example-org/tool-repo/issues/9999"' >"$WORK/.loom/scripts/create-issue.sh"
chmod +x "$WORK/.loom/scripts/post-comment.sh" "$WORK/.loom/scripts/create-issue.sh"

# ---- stubs ------------------------------------------------------------------
# SCAN_JSON   what the stubbed `loom-daemon merge-pr aged-holds` prints
# SCAN_RC     its exit status (non-zero = the scan failed)
gh() { echo "GH $*" >>"$STUB_LOG"; }
gh_read() {
    [[ "$1" == "--clear-cache" ]] && return 0
    echo "GH_READ $*" >>"$STUB_LOG"
    if [[ "$1 $2" == "issue list" ]]; then echo '[]'; else echo '{"body": ""}'; fi
}
# The shipped block calls the binary by name; the eval below runs in a
# subshell of this shell, where the function is what that name reaches.
loom-daemon() {
    echo "DAEMON $*" >>"$STUB_LOG"
    [[ "$SCAN_RC" == 0 ]] || return "$SCAN_RC"
    printf '%s\n' "$SCAN_JSON"
}
export -f gh gh_read

MARK='<!-- champion:merge-risk-hold-digest -->'

hold_json() { # one aged bare hold, the reported shape
    cat <<'JSON'
{
  "stall_hours": 12,
  "checked": 3,
  "holds": [
    {
      "pr": 186,
      "base": "main",
      "since": "2026-12-04T11:07:33Z",
      "age_hours": 33.9,
      "labels": ["loom:review-requested"],
      "reasons": [
        {"kind": "predecessor_gone",
         "evidence": "predecessor #183 named in the PR body (\"Stacked on #183\") merged at 2026-12-05T05:54:05Z"}
      ]
    }
  ],
  "unreadable": [],
  "evidence_unreadable": []
}
JSON
}

NONE_JSON='{"stall_hours": 12, "checked": 2, "holds": [], "unreadable": [], "evidence_unreadable": []}'

# Run the extracted Step 1c block once; print its outcome variables and the stub log.
run_step1c() {
    (
        cd "$WORK" || exit 1
        export STUB_LOG="$WORK/log"; : >"$STUB_LOG"
        eval "$STEP1C"
        echo "COUNT=$AGED_COUNT_LINE"
        echo "NOTE=$AGED_EVAL_NOTE"
        echo "TABLE=$AGED_TABLE"
        cat "$STUB_LOG"
    )
}

# Run the extracted Step 2 block with the Step 1c products $1..$3 and a digest issue to edit.
run_step2() { # <count line> <eval note> <table>
    (
        cd "$WORK" || exit 1
        export STUB_LOG="$WORK/log"; : >"$STUB_LOG"
        GH_READ=gh_read
        export HELD_STRUCTURAL_UNAVAILABLE=0 HELD_COUNT=0 HELD_CONFLICTING=0 HELD_ROTTING=0 \
            HELD_CONFLICTING_CLEAN=0 HELD_AT_DOCTOR=0 OLDEST_DAYS=0 HELD_NOTE="" RELEASED="" \
            ROT_THRESHOLD_DAYS=3 CONFLICT_SINCE_MARKERS="" DIGEST_ROWS="" \
            AGED_COUNT_LINE="$1" AGED_EVAL_NOTE="$2" AGED_TABLE="$3" \
            DIGEST_TITLE="Champion: Merge-Risk Hold Digest" DIGEST_MARKER="$MARK"
        DIGEST_ISSUE=777
        eval "$STEP2" >/dev/null 2>&1
        cat "$STUB_LOG"
    )
}

echo "=== test-champion-pr-merge-aged-holds.sh ==="
echo

echo "Test 0: the shipped blocks are extractable and the contract is documented (this suite RUNS them, it does not mirror them)"
assert_contains "$STEP1C" 'loom-daemon merge-pr aged-holds' "Step 1c calls the read-only scan verb"
assert_contains "$STEP1C" 'Aged bare sequencing holds: unreadable' "a failed scan is reported unreadable, never zero"
assert_contains "$STEP1C" '.unreadable[], .evidence_unreadable[]' "Step 1c names the holds a read could not fully evaluate"
assert_contains "$STEP2" '**Aged bare sequencing holds**: ${AGED_COUNT_LINE#*: }' "the digest body carries the aged-hold count line"
assert_contains "$STEP2" '$AGED_TABLE' "the digest body carries the aged-hold table"
assert_doc_contains "$CHAMPION_MD" 'It is **read-only**: it' "Step 1c is documented as read-only"
assert_doc_contains "$CHAMPION_MD" 'a refresh leaves `loom:sequenced` and every review' "a refresh is documented to leave the hold and review labels alone"
assert_doc_contains "$CHAMPION_COMMON_MD" 'Report the aged bare sequencing hold count' "the Completion Report requires the aged-hold count, zero included"
assert_doc_contains "$CHAMPION_COMMON_MD" 'Aged bare sequencing holds: 1 open PR(s)' "the report example carries the aged-hold line"
echo

echo "Test 1: one aged bare hold -> counted once, rendered with age, evidence, review state and base; no forge call"
SCAN_JSON="$(hold_json)"; SCAN_RC=0
OUT=$(run_step1c)
assert_contains "$OUT" "DAEMON merge-pr aged-holds" "the scan is invoked once per pass"
assert_eq 1 "$(grep -c '^DAEMON ' <<<"$OUT")" "exactly one scan call"
assert_contains "$OUT" "COUNT=Aged bare sequencing holds: 1 open PR(s)" "the mandatory line counts the hold"
assert_contains "$OUT" "NOTE=" "nothing was left unevaluated"
assert_contains "$OUT" '| #186 | bare `loom:sequenced` for 33.9h, since 2026-12-04T11:07:33Z — predecessor #183 named in the PR body ("Stacked on #183") merged at 2026-12-05T05:54:05Z | loom:review-requested | `main` |' \
    "the row shows the follower, hold age, evidence, review state and base"
assert_eq 1 "$(grep -c '^TABLE=| #186 |' <<<"$OUT")" "the hold appears once"
assert_eq 0 "$(grep -c '^GH' <<<"$OUT")" "Step 1c makes no forge call itself"
echo

echo "Test 2: no qualifying hold -> the zero line, a _none_ table"
SCAN_JSON="$NONE_JSON"; SCAN_RC=0
OUT=$(run_step1c)
assert_contains "$OUT" "COUNT=Aged bare sequencing holds: 0 open PR(s)" "zero is reported, not omitted"
assert_contains "$OUT" "TABLE=| _none_ | _none_ | _none_ | _none_ |" "an empty set renders the _none_ row"
assert_contains "$OUT" "NOTE=" "no evaluation note"
echo

echo "Test 3: the scan failed -> unreadable, never zero"
SCAN_JSON=""; SCAN_RC=1
OUT=$(run_step1c)
assert_contains "$OUT" "COUNT=Aged bare sequencing holds: unreadable (loom-daemon merge-pr aged-holds failed)" "a failed run says so"
assert_contains "$OUT" "TABLE=| _none_ | _none_ | _none_ | _none_ |" "a failed run renders no invented row"
echo

echo "Test 3b: the scan exits successfully with an unreadable report"
SCAN_RC=0
for SCAN_JSON in 'truncated {' '{}' '{"holds":{},"unreadable":[],"evidence_unreadable":[]}'; do
    OUT=$(run_step1c)
    assert_contains "$OUT" "COUNT=Aged bare sequencing holds: unreadable (invalid scan report)" "an invalid report is identified"
    assert_lacks "$OUT" "open PR(s)" "an invalid report supplies no count"
done
echo

echo "Test 4: a scan that could not fully evaluate -> the holds are named, once each"
SCAN_JSON='{"stall_hours": 12, "checked": 4, "holds": [], "unreadable": [192, 186], "evidence_unreadable": [186]}'
SCAN_RC=0
OUT=$(run_step1c)
assert_contains "$OUT" 'NOTE=Not fully evaluated — a read failed, so this list may be short: #186, #192' "unevaluated holds are listed, de-duplicated"
assert_contains "$OUT" "COUNT=Aged bare sequencing holds: 0 open PR(s)" "the count stays the count of surfaced holds"
echo

echo "Test 5: a PR with no other label and several reasons -> one row, each reason"
SCAN_JSON='{"stall_hours": 12, "checked": 1, "holds": [{"pr": 190, "base": "feature/issue-183", "since": "2026-12-04T11:07:33Z", "age_hours": 40.5, "labels": [], "reasons": [{"kind": "predecessor_gone", "evidence": "first"}, {"kind": "base_rewritten", "evidence": "second"}]}], "unreadable": [], "evidence_unreadable": []}'
SCAN_RC=0
OUT=$(run_step1c)
assert_contains "$OUT" '| #190 | bare `loom:sequenced` for 40.5h, since 2026-12-04T11:07:33Z — first; second | no stage label | `feature/issue-183` |' \
    "reasons are joined and an empty review state is named"
echo

echo "Test 6: the digest refresh writes the digest issue alone — no PR label or review state is touched"
OUT=$(run_step2 "Aged bare sequencing holds: 1 open PR(s)" "" \
    '| #186 | bare `loom:sequenced` for 33.9h, since 2026-12-04T11:07:33Z — merged | loom:review-requested | `main` |')
assert_contains "$OUT" "GH issue edit 777 --body" "the existing digest is edited in place"
# Regression: the section's prose sits inside a double-quoted bash string, so
# an unescaped backtick pair there is a command substitution that blanks the
# label name in the rendered digest.
assert_contains "$OUT" 'A bare `loom:sequenced` label is a human hold that only a human lifts' \
    "the section prose survives the double-quoted body (backticks escaped)"
assert_contains "$OUT" 'remove `loom:sequenced` yourself' "the remedy survives the double-quoted body"
assert_lacks "$OUT" " pr edit" "no PR label edit"
assert_lacks "$OUT" "pr comment" "no PR comment"
assert_lacks "$OUT" "DAEMON" "Step 2 runs no scan of its own"
echo

echo "Test 7: once a human lifts the hold, its row is gone on refresh"
BODY_ROW='| #186 | bare `loom:sequenced` for 33.9h, since 2026-12-04T11:07:33Z — merged | loom:review-requested | `main` |'
OUT=$(run_step2 "Aged bare sequencing holds: 1 open PR(s)" "" "$BODY_ROW")
assert_contains "$OUT" "GH issue edit 777 --body $MARK" "first refresh: the digest body is written"
assert_contains "$OUT" "#186" "first refresh: the hold is still listed"
OUT=$(run_step2 "Aged bare sequencing holds: 0 open PR(s)" "" "| _none_ | _none_ | _none_ | _none_ |")
assert_contains "$OUT" "GH issue edit 777 --body" "next refresh: the body is overwritten in place"
assert_lacks "$OUT" "#186" "the lifted hold's row left the digest"
echo

echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]] || exit 1
