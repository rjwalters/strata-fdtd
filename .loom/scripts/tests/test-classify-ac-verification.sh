#!/usr/bin/env bash
# test-classify-ac-verification.sh - tests for classify-ac-verification.sh,
# Champion's out-of-band acceptance-criteria gate (#6883).
#
# Covers all exit states (0 CLEAR / 1 ERROR / 10 NO-AC / 11 SATISFIED /
# 12 UNVERIFIED / 13 STALE-MARKER), the extraction scope (AC headings only),
# wrapped-bullet joining,
# "a checked box is not evidence", the `loom:ac-verified` marker's anchoring and
# abbreviation-tolerant SHA comparison, the #4840-style prose-quoting false-
# positive guard, the bare-word false-positive discipline the vocabulary is
# built around, the whole-item `out-of-band` absence declarations, and the
# word-boundary / mention-scoping rules that keep a phrase from holding an
# item that only mentions it (#17510).
#
# Hermetic: drives the script purely through --body-file / --evidence-file, so
# no forge, network, or token is touched.
#
# Usage:
#   ./defaults/scripts/tests/test-classify-ac-verification.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CLASSIFY_SCRIPT="$SCRIPTS_DIR/classify-ac-verification.sh"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# Local assert_contains kept: takes (needle, haystack, msg); shared helper is (haystack, needle, msg).
assert_contains() {
    local needle="$1" haystack="$2" msg="$3"
    if [[ "$haystack" == *"$needle"* ]]; then
        pass "$msg"
    else
        fail "$msg (expected substring '$needle' in: $haystack)"
    fi
}

# Local assert_not_contains kept: takes (needle, haystack, msg); shared helper is (haystack, needle, msg).
assert_not_contains() {
    local needle="$1" haystack="$2" msg="$3"
    if [[ "$haystack" != *"$needle"* ]]; then
        pass "$msg"
    else
        fail "$msg (unexpected substring '$needle' in: $haystack)"
    fi
}

if [[ ! -x "$CLASSIFY_SCRIPT" ]]; then
    echo -e "${RED}FATAL${NC}: $CLASSIFY_SCRIPT not found or not executable" >&2
    exit 1
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/classify-ac.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

# Capture stdout, stderr, and exit code from ONE invocation. Sets CAP_OUT,
# CAP_ERR, CAP_RC.
CAP_OUT=""
CAP_ERR=""
CAP_RC=0
run_classify() { # <body-text> [<evidence-text> [<head-sha>]]
    local body="$1" evidence="${2:-}" head_sha="${3:-}"
    local body_file="$WORK_DIR/body.md" evidence_file="$WORK_DIR/evidence.md"
    printf '%s\n' "$body" >"$body_file"
    local args=(--body-file "$body_file")
    if [[ -n "$evidence" ]]; then
        printf '%s\n' "$evidence" >"$evidence_file"
        args+=(--evidence-file "$evidence_file")
    fi
    [[ -n "$head_sha" ]] && args+=(--head-sha "$head_sha")
    CAP_OUT="$("$CLASSIFY_SCRIPT" "${args[@]}" 2>"$WORK_DIR/err.txt")"
    CAP_RC=$?
    CAP_ERR="$(cat "$WORK_DIR/err.txt")"
}

HEAD_SHA="a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"

# -------- Test 1: script exists and is executable --------
echo "Test 1: script exists and is executable"
if [[ -x "$CLASSIFY_SCRIPT" ]]; then
    pass "classify-ac-verification.sh is executable"
else
    fail "classify-ac-verification.sh is missing or not executable"
fi

# -------- Test 2: no AC checklist at all -> exit 10 (Step 4 unchanged) --------
echo "Test 2: no acceptance-criteria checklist -> exit 10, silent"
run_classify "## Summary

Refactors the token pool selector. No checklist anywhere in this body."
assert_eq "10" "$CAP_RC" "body with no AC heading exits 10 (NO-AC)"
assert_eq "" "$CAP_OUT" "NO-AC body prints nothing"
assert_eq "" "$CAP_ERR" "NO-AC body is silent on stderr too (a no-op, not a warning)"

# -------- Test 3: AC checklist, every item CI-checkable -> exit 0 --------
echo "Test 3: all criteria CI-checkable -> exit 0, silent"
run_classify "## Acceptance Criteria

- [ ] \`cargo test\` passes with the new selector
- [ ] the docs table lists all six risk axes
- [x] \`pnpm check:ci\` is green"
assert_eq "0" "$CAP_RC" "all-CI-checkable AC list exits 0 (CLEAR)"
assert_eq "" "$CAP_OUT" "CLEAR body prints nothing"

# -------- Test 4: out-of-band criterion, no marker -> exit 12 + verbatim text --------
echo "Test 4: out-of-band criterion with no evidence marker -> exit 12"
run_classify "## Suggested acceptance criteria

- [ ] The filter no longer drops items matching the pattern, covered by a unit test
- [ ] Confirm the dropped item is processed (or explicitly rejected on the
      merits) on the next real run — the current failure is invisible"
assert_eq "12" "$CAP_RC" "out-of-band criterion with no marker exits 12 (UNVERIFIED)"
assert_contains "real run" "$CAP_OUT" "the matched phrase is reported"
assert_contains "Confirm the dropped item is processed" "$CAP_OUT" "the criterion text is reported for verbatim quoting"
assert_not_contains "The filter no longer drops items" "$CAP_OUT" "the CI-checkable sibling criterion is NOT reported"

# -------- Test 5: a wrapped bullet is joined into one greppable line --------
echo "Test 5: wrapped continuation lines join into one criterion"
assert_eq "1" "$(printf '%s' "$CAP_OUT" | grep -c 'real run')" "the wrapped criterion is emitted as exactly one line"
assert_contains "merits) on the next real run" "$CAP_OUT" "the continuation line is joined onto the bullet, not dropped"

# -------- Test 6: a CHECKED box is not evidence --------
echo "Test 6: a checked [x] out-of-band criterion is still classified out-of-band"
run_classify "## Acceptance Criteria

- [x] Verified against the live source and the item now appears"
assert_eq "12" "$CAP_RC" "a checked box does not satisfy an out-of-band criterion"
assert_contains "against the live" "$CAP_OUT" "the checked criterion is still reported"

# -------- Test 7: Test Plan / Dependencies checklists are NOT swept --------
echo "Test 7: only AC-headed checklists are scanned"
run_classify "## Acceptance Criteria

- [ ] the parser rejects a malformed marker

## Test Plan

- [ ] Manual verification: watch the live dashboard on the next run

## Dependencies

- [x] #123: requires a live run of the ingest job"
assert_eq "0" "$CAP_RC" "out-of-band phrasing under Test Plan / Dependencies does not trigger the gate"
assert_eq "" "$CAP_OUT" "no criteria are reported from non-AC checklists"

# -------- Test 8: the AC section ends at the next heading --------
echo "Test 8: the AC section terminates at the next heading of any level"
run_classify "### Sharpened Acceptance Criteria

- [ ] the classifier is wired into Step 4

#### Notes

- [ ] someone should watch the live site for a week"
assert_eq "0" "$CAP_RC" "a checklist after the next heading is outside the AC section"

# -------- Test 9: multiple AC headings are all scanned --------
echo "Test 9: several acceptance-criteria headings in one body are all scanned"
run_classify "## Suggested acceptance criteria

- [ ] the fix lands with a unit test

---

## Curator Enhancement

### Sharpened Acceptance Criteria

- [ ] confirm the behaviour holds over the next 24 hours of scheduled ingest"
assert_eq "12" "$CAP_RC" "an out-of-band criterion under a SECOND AC heading is found"
assert_contains "over the next" "$CAP_OUT" "the second heading's criterion reports its matched phrase"

# -------- Test 10: multiple out-of-band criteria -> one line each --------
echo "Test 10: every out-of-band criterion is reported, one line each"
run_classify "## Acceptance Criteria

- [ ] confirm the item is processed on the next real run
- [ ] the docs table is updated
- [ ] a manual verification of the live site is recorded"
assert_eq "12" "$CAP_RC" "multiple out-of-band criteria exit 12"
assert_eq "2" "$(printf '%s\n' "$CAP_OUT" | grep -c .)" "exactly two criteria are reported (the docs one is CI-checkable)"

# -------- Test 11: current-SHA marker satisfies the gate -> exit 11 --------
echo "Test 11: a current-SHA loom:ac-verified marker satisfies the gate"
run_classify "## Acceptance Criteria

- [ ] confirm the item is processed on the next real run" \
"Ran the ingest job at 14:02 UTC against the live source; the previously-dropped
listing was processed. Log attached.

<!-- loom:ac-verified sha=$HEAD_SHA -->" \
"$HEAD_SHA"
assert_eq "11" "$CAP_RC" "a marker whose SHA is the head exits 11 (SATISFIED)"

# -------- Test 12: abbreviated marker SHA still matches the full head --------
echo "Test 12: an abbreviated marker SHA matches the full head SHA"
run_classify "## Acceptance Criteria

- [ ] confirm the item is processed on the next real run" \
"<!-- loom:ac-verified sha=a1b2c3d -->" \
"$HEAD_SHA"
assert_eq "11" "$CAP_RC" "a 7-char abbreviated marker SHA matches the 40-char head"

# -------- Test 13: a marker for a different tree is STALE, not satisfying --------
echo "Test 13: a marker naming a different SHA -> exit 13 (STALE-MARKER)"
run_classify "## Acceptance Criteria

- [ ] confirm the item is processed on the next real run" \
"<!-- loom:ac-verified sha=ffffffffffffffffffffffffffffffffffffffff -->" \
"$HEAD_SHA"
assert_eq "13" "$CAP_RC" "a marker describing another tree exits 13, not 11"
assert_contains "real run" "$CAP_OUT" "the unmet criterion is still reported on the stale-marker path"

# -------- Test 14: marker present but no head SHA known -> fails closed --------
echo "Test 14: a marker with no head SHA to check it against fails closed"
run_classify "## Acceptance Criteria

- [ ] confirm the item is processed on the next real run" \
"<!-- loom:ac-verified sha=a1b2c3d -->"
assert_eq "13" "$CAP_RC" "an uncheckable marker holds (13) rather than satisfying (11)"

# -------- Test 15: prose quoting the marker syntax is not a live marker --------
echo "Test 15: prose quoting the marker syntax (<head> placeholder) is not a match"
run_classify "## Acceptance Criteria

- [ ] confirm the item is processed on the next real run" \
"The convention is \`<!-- loom:ac-verified sha=<head> -->\`, posted once the
step has actually been performed. Nobody has performed it yet." \
"$HEAD_SHA"
assert_eq "12" "$CAP_RC" "a placeholder-quoting mention does not satisfy the gate"

# -------- Test 16: bare-word false-positive discipline --------
echo "Test 16: bare words that appear in ordinary AC prose do not trigger the gate"
run_classify "## Acceptance Criteria

- [ ] the dev server supports live reload
- [ ] the production build stays under the size budget
- [ ] run the test suite in CI and verify the output is deterministic
- [ ] the fixture uses a real-world example payload
- [ ] an end-to-end test covers the happy path"
assert_eq "0" "$CAP_RC" "live reload / production build / run the test suite / real-world / end-to-end are all CI-checkable"
assert_eq "" "$CAP_OUT" "no false-positive criterion is reported"

# -------- Test 17: '* [ ]' bullet form is recognized --------
echo "Test 17: the '* [ ]' task-list form is recognized"
run_classify "## Acceptance Criteria

* [ ] confirm the behaviour on a real run of the nightly job"
assert_eq "12" "$CAP_RC" "'* [ ]' bullets are classified like '- [ ]' bullets"

# -------- Test 18: matching is case-insensitive --------
echo "Test 18: phrase matching is case-insensitive"
run_classify "## Acceptance Criteria

- [ ] Confirm on the NEXT REAL RUN that the listing appears"
assert_eq "12" "$CAP_RC" "an upper-cased phrase still matches"

# -------- Test 19: usage errors fail closed with a nonzero exit --------
echo "Test 19: usage / precondition failures exit 1"
"$CLASSIFY_SCRIPT" >/dev/null 2>&1
assert_eq "1" "$?" "no arguments exits 1 (ERROR: no verdict, not a hold)"
"$CLASSIFY_SCRIPT" --body-file "$WORK_DIR/does-not-exist.md" >/dev/null 2>&1
assert_eq "1" "$?" "a missing --body-file exits 1"
"$CLASSIFY_SCRIPT" --bogus-flag >/dev/null 2>&1
assert_eq "1" "$?" "an unknown flag exits 1"

# -------- Test 20: the documented vocabulary is the one the script uses --------
echo "Test 20: the phrase vocabulary is present and instruction-shaped"
# Sourcing re-runs the subject's own TTY-colour block, which blanks $NC in a
# non-TTY run — save and restore it so the summary below stays readable.
_NC_SAVE="$NC"
# shellcheck source=/dev/null
source "$CLASSIFY_SCRIPT"
NC="$_NC_SAVE"
assert_contains "real run" "${OUT_OF_BAND_PHRASES[*]}" "vocabulary contains 'real run'"
assert_contains "over the next" "${OUT_OF_BAND_PHRASES[*]}" "vocabulary contains 'over the next'"
assert_contains "manual verification" "${OUT_OF_BAND_PHRASES[*]}" "vocabulary contains 'manual verification'"
BARE_WORD_FOUND=0
for phrase in "${OUT_OF_BAND_PHRASES[@]}"; do
    case "$phrase" in
        live|real|run|verify|production|manual|observe|end-to-end) BARE_WORD_FOUND=1 ;;
    esac
done
assert_eq "0" "$BARE_WORD_FOUND" "no bare single-word phrase is in the vocabulary"
ERE_METACHAR_FOUND=0
for phrase in "${OUT_OF_BAND_PHRASES[@]}"; do
    case "$phrase" in
        *[\.\[\]\(\)\*\+\?\{\}\|^\$\\]*) ERE_METACHAR_FOUND=1 ;;
    esac
done
assert_eq "0" "$ERE_METACHAR_FOUND" "no vocabulary phrase contains an ERE metacharacter (-qE depends on it)"

# -------- Test 21: forge evidence counts only via the trust filter (#9548) --------
echo "Test 21: --issue evidence is read through forge trusted-comments, never raw"
T21="$WORK_DIR/t21"; mkdir -p "$T21"
SHA21="abcdef1234567890abcdef1234567890abcdef12"
# gh: the issue body carries an out-of-band criterion; any raw comment read
# would see an (outsider's) marker for the head.
cat > "$T21/gh" <<STUB
#!/usr/bin/env bash
case "\$*" in
  *"--json body"*) printf '## Acceptance Criteria\n\n- [ ] Confirm it works on the next real run\n' ;;
  *"--json headRefOid"*) echo "$SHA21" ;;
  *) printf '<!-- loom:ac-verified sha=$SHA21 -->\n' ;;
esac
STUB
# loom-daemon stub: serve the trusted issue and PR listings independently.
cat > "$T21/loom-daemon" <<'STUB'
#!/usr/bin/env bash
case "$*" in
  "forge trusted-comments --fetch 5 "*) listing=$T21_ISSUE_LISTING ;;
  "forge trusted-comments --fetch 6 --with-body "*) listing=$T21_PR_LISTING ;;
  *) exit 1 ;;
esac
[[ -n "$listing" ]] || exit 1
printf '%s\n' "$listing"
STUB
chmod +x "$T21/gh" "$T21/loom-daemon"
run21() { PATH="$T21:$PATH" LOOM_DAEMON_BIN="$T21/loom-daemon" T21_ISSUE_LISTING="$1" T21_PR_LISTING="${2:-[]}" \
    "$CLASSIFY_SCRIPT" --issue 5 --pr 6 --repo o/r >/dev/null 2>&1; echo $?; }
assert_eq "12" "$(run21 '[]')" "no trusted marker -> 12, whatever raw comments say"
assert_eq "12" "$(run21 '')" "filter unavailable -> 12 (held open, fail safe)"
assert_eq "11" "$(run21 "[{\"body\":\"ran it <!-- loom:ac-verified sha=$SHA21 -->\"}]")" "a trusted marker for the head -> 11"

# Old notices quote the criterion verbatim. Only a separate observation can
# verify it, even when that observation refers back to the routing decision.
for header in "<!-- loom:ac-route route=queue pr=6 sha=$SHA21 -->" "<!-- champion:ac-hold pr=6 sha=$SHA21 -->"; do
    marker="<!-- loom:ac-verified sha=$SHA21 -->"
    notice=$(jq -n --arg h "$header" --arg m "$marker" '[{body: ($h + "\n> - [ ] Confirm on the next real run and post " + $m)}]')
    attested=$(jq --arg h "$header" --arg m "$marker" '. + [{body: ("Ran the requested check for\n" + $h + "\nObserved four results.\n" + $m)}]' <<<"$notice")
    assert_eq "12" "$(run21 "$notice")" "stored issue notice alone leaves the criterion open ($header)"
    assert_eq "12" "$(run21 '[]' "$notice")" "stored PR notice alone leaves the criterion open ($header)"
    assert_eq "11" "$(run21 "$attested")" "a separate trusted issue observation verifies the head ($header)"
    assert_eq "11" "$(run21 "$notice" "$attested")" "a separate trusted PR observation verifies the head ($header)"
done
echo ""

# -------- Test 22: phrase matching is boundary-anchored (#13900) --------
echo "Test 22: a vocabulary phrase inside a longer word does not match"
run_classify "## Acceptance Criteria

- [ ] a reproduction run of the bug is added to the regression suite
- [ ] the preproduction run artifacts are built by CI"
assert_eq "0" "$CAP_RC" "'reproduction run' / 'preproduction run' contain 'production run' only mid-word -> CI-checkable"
assert_eq "" "$CAP_OUT" "no mid-word phrase match is reported"
run_classify "## Acceptance Criteria

- [ ] production run of the nightly job confirms the export lands"
assert_eq "12" "$CAP_RC" "'production run' at item start still matches"
run_classify "## Acceptance Criteria

- [ ] check the export on the next Production run:"
assert_eq "12" "$CAP_RC" "'Production run:' mid-item, upper-cased, still matches"
run_classify "## Acceptance Criteria

- [ ] verify the (production run) metrics are archived"
assert_eq "12" "$CAP_RC" "'(production run)' after punctuation still matches"
run_classify "## Acceptance Criteria

- [ ] confirm the export lands on the _next run_ of the nightly job"
assert_eq "12" "$CAP_RC" "_next run_ underscore emphasis is a boundary (#14004)"

# -------- Test 23 retired (#14905) --------
# It lifted Champion's `hold_issue_on_unverified_ac` block out of
# champion-pr-merge.md and proved the rendered notice carried no live
# `loom:ac-verified` marker (#13900). That block moved to the daemon's
# merge-observation pass; the same assertion now runs against the notice it
# actually posts: `the_hold_notice_never_embeds_a_live_ac_verified_marker` in
# loom-daemon/src/claim_reconciliation/pass_loop/merge_observation_tests.rs.
# The classifier-side anchoring of the marker (hex SHA only, full comment form)
# stays covered by this file's marker tests above.

# -------- Test 24: whole-item `out-of-band: none` declaration (#16385) --------
echo "Test 24: a whole-item 'out-of-band: none; all criteria are CI-checkable' declaration is not out-of-band"
# Row 1 of #16385's reproduction table: the AC section of kicad-tools #10971
# verbatim (h3 heading, no blank line after it). The Test Plan checklist that
# follows carries a `Manual verification:` item that stays outside the AC section.
run_classify "### Acceptance Criteria
- [ ] A fixture with identical six-section centerlines on F.Cu/In1.Cu/In2.Cu/B.Cu, two short sections per layer inside the first source land, resolves with every segment on the path and \`audit.fully_covered\`, in both path directions.
- [ ] The entry group reports one narrowest actual entry width per fully connected layer (four layers), and \`PathAmpacityRule\` no longer assigns the full load to two front sections.
- [ ] A layer with no continuous entry from the pad centre to the shared landing adds no capacity (its width is absent from \`layer_widths()\`), whether the missing layer is inner or outer.
- [ ] A narrow inner entry lowers the reported total accordingly (each layer judged on its narrowest piece).
- [ ] Existing #10300 controls (two-layer split entry, Kelvin sense stub, missing/narrow back entry) keep their verdicts.
- [ ] Out-of-band: none; all criteria are CI-checkable.

### Implementation Guidance
Generalize the two-layer F/B condition.

### Test Plan
- [ ] Manual verification: \`kct\`/\`audit_current_paths\` on the four-layer fixture reports full coverage, both directions."
assert_eq "0" "$CAP_RC" "row 1 (original #10971 body): the declaration is not an out-of-band criterion"
assert_eq "" "$CAP_OUT" "row 1 reports nothing (the Test Plan below it is not swept)"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable."
assert_eq "0" "$CAP_RC" "row 2 (the declaration alone in the list) exits 0"
assert_eq "" "$CAP_OUT" "row 2 prints nothing"
run_classify "## Acceptance Criteria

- [ ] \`cargo test\` passes with the new selector"
assert_eq "0" "$CAP_RC" "row 3 (ordinary unit-test criterion) exits 0"
run_classify "## Acceptance Criteria

- [ ] Confirm delivery on the next scheduled run."
assert_eq "12" "$CAP_RC" "row 4 (scheduled-run criterion) still exits 12"
assert_contains "scheduled run" "$CAP_OUT" "row 4 reports the scheduled-run phrase"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable.
- [ ] Confirm delivery on the next scheduled run."
assert_eq "12" "$CAP_RC" "row 5 (declaration + scheduled-run bullet) still exits 12"
assert_contains "Confirm delivery on the next scheduled run" "$CAP_OUT" "row 5 reports the scheduled-run bullet"
assert_not_contains "Out-of-band: none" "$CAP_OUT" "row 5 quotes only the real instruction, not the declaration"
assert_eq "1" "$(printf '%s\n' "$CAP_OUT" | grep -c .)" "row 5 reports exactly one criterion"
run_classify "## Acceptance Criteria

- [ ] No external check is needed for the unit tests; confirm delivery on the next scheduled run."
assert_eq "12" "$CAP_RC" "row 6 (no-external-check-then-scheduled-run one-liner) still exits 12"
assert_contains "scheduled run" "$CAP_OUT" "row 6 reports the one-liner"

# -------- Test 25: the exemption is applied to the normalized item text --------
echo "Test 25: checkbox state, wrapped lines and emphasis markup do not hide the declaration"
run_classify "## Acceptance Criteria

- [x] Out-of-band: none; all criteria are CI-checkable."
assert_eq "0" "$CAP_RC" "declaration in a checked box is exempt"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are
      CI-checkable."
assert_eq "0" "$CAP_RC" "declaration wrapped across two lines is exempt"
run_classify "## Acceptance Criteria

- [ ] **Out-of-band: none; all criteria are CI-checkable.**"
assert_eq "0" "$CAP_RC" "bold-wrapped declaration is exempt"
run_classify "## Acceptance Criteria

- [ ] \`Out-of-band: none; all criteria are CI-checkable.\`"
assert_eq "0" "$CAP_RC" "backtick-wrapped declaration is exempt"
run_classify "## Acceptance Criteria

- [ ] _out-of-band: none; all criteria are ci-checkable_"
assert_eq "0" "$CAP_RC" "underscore-wrapped, lower-case declaration is exempt"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none, all criteria are CI-checkable"
assert_eq "0" "$CAP_RC" "optional ',' after 'none' and no trailing '.' are exempt"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none. All criteria are CI-checkable"
assert_eq "0" "$CAP_RC" "optional '.' after 'none' is exempt"

# -------- Test 26: the exemption is whole-item only --------
echo "Test 26: any text beyond the declaration keeps the item in the vocabulary"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable, except as noted below"
assert_eq "12" "$CAP_RC" "declaration plus a trailing clause in the SAME item still exits 12"
assert_contains "out-of-band" "$CAP_OUT" "the near-declaration still reports its group-4 phrase"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable; confirm delivery on the next scheduled run"
assert_eq "12" "$CAP_RC" "declaration plus a real instruction in the SAME item still exits 12"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none yet"
assert_eq "12" "$CAP_RC" "a bare declaration with a qualifier still exits 12"
assert_contains "out-of-band" "$CAP_OUT" "the qualified near-declaration still reports its group-4 phrase"
run_classify "## Acceptance Criteria

- [ ] out of band: none"
assert_eq "12" "$CAP_RC" "the spaced sibling of the bare declaration still exits 12"
assert_contains "out of band" "$CAP_OUT" "the spaced sibling reports its group-4 phrase"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none (all criteria are CI-checkable)"
assert_eq "12" "$CAP_RC" "a parenthesised clause after the bare declaration still exits 12"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; some criteria are CI-checkable"
assert_eq "12" "$CAP_RC" "a declaration with a changed word still exits 12"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: noneall criteria are CI-checkable"
assert_eq "12" "$CAP_RC" "no separator between 'none' and 'all' is not the declaration"
_NONE_RE="${OUT_OF_BAND_NONE_RE:-}"
assert_eq '^' "${_NONE_RE:0:1}" "the clause-form exemption regex is anchored at start (whole-item)"
assert_eq '$' "${_NONE_RE: -1}" "the clause-form exemption regex is anchored at end (whole-item)"
_NONE_BARE_RE="${OUT_OF_BAND_NONE_BARE_RE:-}"
assert_eq '^' "${_NONE_BARE_RE:0:1}" "the bare-form exemption regex is anchored at start (whole-item)"
assert_eq '$' "${_NONE_BARE_RE: -1}" "the bare-form exemption regex is anchored at end (whole-item)"

# -------- Test 27: the bare `out-of-band: none` declaration (#16871) --------
echo "Test 27: a whole-item bare 'out-of-band: none' declaration is not out-of-band"
# Both forms that held merged klayout-tools issues clear with no evidence at
# all: the bare declaration, and the declaration with its CI-checkable clause.
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none"
assert_eq "0" "$CAP_RC" "the bare declaration exits 0 (CLEAR) with empty evidence"
assert_eq "" "$CAP_OUT" "the bare declaration prints nothing"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable"
assert_eq "0" "$CAP_RC" "the declaration with its CI-checkable clause exits 0 with empty evidence"
assert_eq "" "$CAP_OUT" "the declaration with its CI-checkable clause prints nothing"
# The AC section of klayout-tools #9102 as curated (abridged): an h3 heading
# in lower case, real CI-checkable bullets, the declaration last.
run_classify "### Acceptance criteria

- [ ] \`erc_ties_checked_by_assertion\` returns only identities that start with \`erc.missing_tie:\`, in their original order. Non-string entries are still dropped.
- [ ] Item 11's verdict and every other \`power_delivery\` key are unchanged. A run with no substrate assertion produces byte-identical JSON.
- [ ] Out-of-band: none; all criteria are CI-checkable.

### Affected Files

- \`src/klayout_tools/signoff_power_delivery_substrate.py\`"
assert_eq "0" "$CAP_RC" "the klayout-tools #9102 shape clears"
assert_eq "" "$CAP_OUT" "the klayout-tools #9102 shape reports nothing"
# The bare form reaches the regex through the same normalization as the
# clause form: checkbox state, wrapping, emphasis, case, spacing after the
# colon, and one trailing separator.
run_classify "## Acceptance Criteria

- [x] Out-of-band: none."
assert_eq "0" "$CAP_RC" "bare declaration in a checked box with a trailing '.' is exempt"
run_classify "## Acceptance Criteria

- [ ] the docs table is updated
- [ ] Out-of-band: none;"
assert_eq "0" "$CAP_RC" "bare declaration with a trailing ';' beside a CI-checkable bullet is exempt"
run_classify "## Acceptance Criteria

- [ ] **Out-of-band: none**"
assert_eq "0" "$CAP_RC" "bold-wrapped bare declaration is exempt"
run_classify "## Acceptance Criteria

- [ ] Out-of-band:
      none"
assert_eq "0" "$CAP_RC" "bare declaration wrapped across two lines is exempt"
run_classify "## Acceptance Criteria

- [ ] out-of-band:none"
assert_eq "0" "$CAP_RC" "bare declaration with no space after the colon is exempt"
run_classify "## Acceptance Criteria

- [ ] OUT-OF-BAND: NONE"
assert_eq "0" "$CAP_RC" "upper-cased bare declaration is exempt"
# A mixed checklist still holds on its real verification step, and the report
# quotes only that step.
run_classify "## Acceptance Criteria

- [ ] the classifier exempts the bare declaration (unit test)
- [ ] Out-of-band: none
- [ ] Confirm delivery on the next scheduled run."
assert_eq "12" "$CAP_RC" "a bare declaration beside a scheduled-run bullet still exits 12"
assert_contains "Confirm delivery on the next scheduled run" "$CAP_OUT" "the mixed checklist reports the scheduled-run bullet"
assert_not_contains "Out-of-band" "$CAP_OUT" "the mixed checklist does not quote the declaration"
assert_eq "1" "$(printf '%s\n' "$CAP_OUT" | grep -c .)" "the mixed checklist reports exactly one criterion"

# -------- Test 28: #17510 regression rows -- a mention is not a verification step --------
echo "Test 28: #17510 regression rows: mentions and absence declarations do not hold"
# Rows of #17510's reproduction table, each as a single AC bullet with no
# evidence marker. Every row here wrongly exited 12 before #17510 (the first
# already cleared and is repeated to keep the table whole).
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable or reproducible with the command in the issue."
assert_eq "0" "$CAP_RC" "sg13g2-serdes#411: the declaration with its reproducibility clause exits 0"
assert_eq "" "$CAP_OUT" "sg13g2-serdes#411: nothing is reported"
run_classify "## Acceptance Criteria

- [ ] Keep the change scoped to the Antigravity test fixture. Production runtime resolution and the separate installed-parity failure are outside this issue's scope."
assert_eq "0" "$CAP_RC" "squad#406: 'production run' inside 'Production runtime' is not a match"
assert_eq "" "$CAP_OUT" "squad#406: nothing is reported"
run_classify "## Acceptance Criteria

- [ ] The scratch-commit demonstration covers both an item-1 file and an item-9 file, run with xschem absent from PATH (or on the real runner), and shows exit 3 with the [SKIP] … local_only lines."
assert_eq "0" "$CAP_RC" "sky130-temp-por#303: 'real run' inside 'the real runner' is not a match"
assert_eq "" "$CAP_OUT" "sky130-temp-por#303: nothing is reported"
run_classify "## Acceptance Criteria

- [ ] posts the audit comment on real runs."
assert_eq "0" "$CAP_RC" "loom#17273: a behavioural assertion on a bare plural is not a verification step"
assert_eq "" "$CAP_OUT" "loom#17273: nothing is reported"
run_classify "## Acceptance Criteria

- [ ] The workflow header comment and blocks/README.md (\"Adding a canary…\", currently \"manual trigger only … no schedule\" and \"do not auto-discover repos\") are updated to say the scheduled run proposes manifest changes as a PR and a human still reviews/merges."
assert_eq "0" "$CAP_RC" "klayout-tools#7882: reported documentation wording is not a verification step"
assert_eq "" "$CAP_OUT" "klayout-tools#7882: nothing is reported"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: n/a"
assert_eq "0" "$CAP_RC" "'Out-of-band: n/a' is an absence declaration"
assert_eq "" "$CAP_OUT" "'Out-of-band: n/a' reports nothing"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: not applicable"
assert_eq "0" "$CAP_RC" "'Out-of-band: not applicable' is an absence declaration"
assert_eq "" "$CAP_OUT" "'Out-of-band: not applicable' reports nothing"
# The same criteria as their issues carry them: code spans, emphasis and an
# identifier with an instruction word inside it (`..._checks.rs`) must not
# change the verdict.
run_classify "## Acceptance Criteria

- [ ] The scratch-commit demonstration covers **both** an item-1 file and an item-9 file, run with \`xschem\` absent from \`PATH\` (or on the real runner), and shows exit 3 with the \`[SKIP] … local_only\` lines."
assert_eq "0" "$CAP_RC" "sky130-temp-por#303 as written (code spans, bold) exits 0"
assert_eq "" "$CAP_OUT" "sky130-temp-por#303 as written reports nothing"
run_classify "## Acceptance Criteria

- [ ] \`loom-daemon/src/cli/merge_pr_required_checks.rs\` exposes repeatable \`--allow-missing-required <CONTEXT>\`, prints \`LOOM-REQUIRED-CHECKS-BYPASSED …\` naming the flag(s) and overridden context(s), and posts the audit comment on real runs."
assert_eq "0" "$CAP_RC" "loom#17273 as written (a \`_checks.rs\` identifier is prose-free of cues) exits 0"
assert_eq "" "$CAP_OUT" "loom#17273 as written reports nothing"
run_classify "## Acceptance Criteria

- [ ] The workflow header comment and \`blocks/README.md\` (\"Adding a canary…\", currently \"manual trigger only … no schedule\" and \"do not auto-discover repos\") are updated to say the scheduled run proposes manifest changes as a PR and a human still reviews/merges."
assert_eq "0" "$CAP_RC" "klayout-tools#7882 as written exits 0"
assert_eq "" "$CAP_OUT" "klayout-tools#7882 as written reports nothing"

# -------- Test 29: word boundaries on both sides; an explicit plural still matches --------
echo "Test 29: a phrase inside a longer word does not match; an explicit plural does"
run_classify "## Acceptance Criteria

- [ ] the real runners are provisioned by CI and the Production runtime config is covered by a unit test
- [ ] a reproduction runs of the bug is added to the regression suite"
assert_eq "0" "$CAP_RC" "'real runners' / 'Production runtime' / 'reproduction runs' are CI-checkable"
assert_eq "" "$CAP_OUT" "no longer-word match is reported"
run_classify "## Acceptance Criteria

- [ ] confirm the real pages render on the next runs of the nightly job"
assert_eq "12" "$CAP_RC" "'real pages' / 'next runs' (explicit plurals) still match"
assert_contains "real page	" "$CAP_OUT" "a plural occurrence reports its singular phrase"
run_classify "## Acceptance Criteria

- [ ] observe drift on scheduled runs, the canary on cron runs, the banner on live runs and delivery on production runs"
assert_eq "12" "$CAP_RC" "plural run phrases of every family still match"
assert_contains "live run	" "$CAP_OUT" "the first plural phrase in declared order is reported"
run_classify "## Acceptance Criteria

- [ ] the fixture must not be rebuilt against live sources or exercised against real responses"
assert_eq "12" "$CAP_RC" "plural 'live sources' / 'real responses' still match"
run_classify "## Acceptance Criteria

- [ ] xreal run of the job is archived"
assert_eq "0" "$CAP_RC" "a phrase glued to the word before it is not a match either"
run_classify "## Acceptance Criteria

- [ ] confirm the export lands on the _next runs_ of the nightly job"
assert_eq "12" "$CAP_RC" "_next runs_ underscore emphasis keeps a boundary on both sides"

# -------- Test 30: #17510 positive controls and their paired instructions --------
echo "Test 30: genuine verification instructions still hold, plural or wrapped in the same vocabulary"
run_classify "## Acceptance Criteria

- [ ] Confirm deliveries on the next real runs."
assert_eq "12" "$CAP_RC" "plural control: 'on the next real runs' exits 12"
assert_contains "real run	Confirm deliveries on the next real runs." "$CAP_OUT" "the plural control reports its phrase and text"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable; confirm delivery on the next scheduled run"
assert_eq "12" "$CAP_RC" "mixed control: a declaration plus an instruction in the SAME item exits 12"
assert_contains "scheduled run	Out-of-band: none; all criteria are CI-checkable; confirm delivery" "$CAP_OUT" "the mixed control reports its phrase and text"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: after merge, one workflow_dispatch run is observed against the live forge (confirm a run with no drift is green and a run with drift opens exactly one PR) — this cannot be proven by CI."
assert_eq "12" "$CAP_RC" "klayout-tools#7882 sibling: 'against the live forge' exits 12"
assert_contains "against the live	Out-of-band: after merge" "$CAP_OUT" "the live-forge sibling reports its phrase and text"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none yet"
assert_eq "12" "$CAP_RC" "ambiguous qualifier control: 'none yet' exits 12"
assert_contains "out-of-band	Out-of-band: none yet" "$CAP_OUT" "the qualified declaration reports its phrase and text"
# Paired with the two contextual fixtures: the same nouns, as instructions.
run_classify "## Acceptance Criteria

- [ ] Confirm the audit comment is posted on the next real runs."
assert_eq "12" "$CAP_RC" "audit comment, specific runs: exits 12"
assert_contains "real run	Confirm the audit comment is posted on the next real runs." "$CAP_OUT" "the specific-runs instruction reports its phrase and text"
run_classify "## Acceptance Criteria

- [ ] Confirm on the next real runs that the merge path posts the audit comment."
assert_eq "12" "$CAP_RC" "audit comment, plural instruction: exits 12"
run_classify "## Acceptance Criteria

- [ ] Confirm the audit comment is posted on real runs."
assert_eq "12" "$CAP_RC" "audit comment, passive voice: the behavioural shape does not reach it"
run_classify "## Acceptance Criteria

- [ ] Post the audit comment on real runs."
assert_eq "12" "$CAP_RC" "audit comment, imperative: the behavioural shape does not reach it"
run_classify "## Acceptance Criteria

- [ ] Confirm the tool posts the audit comment on real runs."
assert_eq "12" "$CAP_RC" "audit comment behind an instruction cue: ambiguous, holds"
run_classify "## Acceptance Criteria

- [ ] After merge, confirm the scheduled run proposes manifest changes as a PR."
assert_eq "12" "$CAP_RC" "scheduled run, specific runs: exits 12"
run_classify "## Acceptance Criteria

- [ ] Confirm deliveries on the next scheduled runs."
assert_eq "12" "$CAP_RC" "scheduled run, plural instruction: exits 12"
run_classify "## Acceptance Criteria

- [ ] Confirm the README says the scheduled run opens exactly one PR."
assert_eq "12" "$CAP_RC" "documentation wording without a change verb is not the reported-wording shape"
run_classify "## Acceptance Criteria

- [ ] The README is updated for the next real run to say the banner is green."
assert_eq "12" "$CAP_RC" "a run named before the report verb is not reported wording"
assert_contains "real run	The README is updated for the next real run" "$CAP_OUT" "the run before 'to say' reports its phrase and text"
run_classify "## Acceptance Criteria

- [ ] The README is updated to say \"the scheduled run opens a PR.\" Confirm on the next scheduled run that it does."
assert_eq "12" "$CAP_RC" "a quoted sentence ends the reported wording; the instruction after it holds"
assert_contains "scheduled run	The README is updated to say" "$CAP_OUT" "the instruction after the quoted wording reports its phrase and text"

# -------- Test 31: the absence declarations (#16385, #16871, #17510) --------
echo "Test 31: 'none', 'n/a' and 'not applicable' declare absence; anything else in the item still holds"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable or reproducible with the command in the issue"
assert_eq "0" "$CAP_RC" "the reproducibility clause without a trailing '.' is exempt"
run_classify "## Acceptance Criteria

- [ ] **Out-of-band: n/a; all criteria are CI-checkable.**"
assert_eq "0" "$CAP_RC" "'n/a' takes the clause and survives bold wrapping"
run_classify "## Acceptance Criteria

- [x] OUT-OF-BAND: NOT APPLICABLE."
assert_eq "0" "$CAP_RC" "'not applicable' is case-folded and exempt in a checked box"
run_classify "## Acceptance Criteria

- [ ] \`out-of-band:\`
      n/a"
assert_eq "0" "$CAP_RC" "'n/a' survives a code span and a wrapped line"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: n/a;"
assert_eq "0" "$CAP_RC" "'n/a' with one trailing ';' is exempt"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: n/a to this item"
assert_eq "12" "$CAP_RC" "'n/a' plus more text still exits 12"
assert_contains "out-of-band	Out-of-band: n/a to this item" "$CAP_OUT" "the qualified 'n/a' reports its group-4 phrase and text"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none needed"
assert_eq "12" "$CAP_RC" "'none needed' is not a listed absence term"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: not applicable yet"
assert_eq "12" "$CAP_RC" "'not applicable yet' carries a qualifier and still exits 12"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable or reproducible with a command in the PR"
assert_eq "12" "$CAP_RC" "a changed reproducibility clause is not the declaration"
assert_contains "out-of-band	Out-of-band: none; all criteria are CI-checkable or reproducible with a command in the PR" "$CAP_OUT" "the changed clause reports its group-4 phrase and text"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable or reproducible with the command in the issue, except item 9"
assert_eq "12" "$CAP_RC" "the reproducibility clause plus a trailing exception still exits 12"
run_classify "## Acceptance Criteria

- [ ] Out-of-band: none; all criteria are CI-checkable and reproducible with the command in the issue"
assert_eq "12" "$CAP_RC" "'and reproducible' is not 'or reproducible'"

# -------- Test 32: exempt items beside a genuine one in the same body --------
echo "Test 32: an exempt declaration or wording item beside a genuine criterion: only the genuine one is reported"
run_classify "## Acceptance Criteria

- [ ] The workflow header comment and \`blocks/README.md\` are updated to say the scheduled run proposes manifest changes as a PR and a human still reviews/merges.
- [ ] Out-of-band: none
- [ ] Out-of-band: after merge, one \`workflow_dispatch\` run is observed against the live forge (confirm a run with no drift is green and a run with drift opens exactly one PR) — this cannot be proven by CI."
assert_eq "12" "$CAP_RC" "klayout-tools#7882 shape: wording item + declaration + live-forge sibling exits 12"
assert_eq "1" "$(printf '%s\n' "$CAP_OUT" | grep -c .)" "exactly one criterion is reported"
assert_contains "against the live	Out-of-band: after merge" "$CAP_OUT" "the live-forge sibling is the one reported"
assert_not_contains "updated to say" "$CAP_OUT" "the wording item is not reported"
assert_not_contains "Out-of-band: none" "$CAP_OUT" "the declaration is not reported"
# A contradictory requirement in the SAME item stays eligible: the reported
# wording ends at the clause boundary, and the instruction after it holds.
run_classify "## Acceptance Criteria

- [ ] The workflow header comment is updated to say the scheduled run proposes manifest changes as a PR; confirm on the next scheduled run that a run with drift opens exactly one PR"
assert_eq "12" "$CAP_RC" "reported wording then an instruction after ';' exits 12"
assert_contains "scheduled run	The workflow header comment is updated to say" "$CAP_OUT" "the contradictory item reports its phrase and full text"
run_classify "## Acceptance Criteria

- [ ] The workflow header comment is updated to say the scheduled run proposes manifest changes as a PR. Confirm on the next scheduled run that a run with drift opens exactly one PR."
assert_eq "12" "$CAP_RC" "reported wording then an instruction in a new sentence exits 12"
run_classify "## Acceptance Criteria

- [ ] The workflow header comment is updated to say the scheduled run proposes manifest changes as a PR, and confirm on the next scheduled run that a run with drift opens exactly one PR"
assert_eq "12" "$CAP_RC" "reported wording then an instruction after ',' exits 12"
run_classify "## Acceptance Criteria

- [ ] The merge path posts the audit comment on real runs; confirm delivery on the next real run."
assert_eq "12" "$CAP_RC" "a behavioural mention then an instruction in the same item exits 12"
assert_contains "real run	The merge path posts the audit comment on real runs; confirm delivery" "$CAP_OUT" "the item is reported with its full text"
run_classify "## Acceptance Criteria

- [ ] \`loom-daemon/src/cli/merge_pr_required_checks.rs\` exposes repeatable \`--allow-missing-required <CONTEXT>\`, prints \`LOOM-REQUIRED-CHECKS-BYPASSED …\` naming the flag(s) and overridden context(s), and posts the audit comment on real runs.
- [ ] Confirm delivery on the next real run."
assert_eq "12" "$CAP_RC" "the loom#17273 bullet beside a real-run bullet exits 12"
assert_eq "1" "$(printf '%s\n' "$CAP_OUT" | grep -c .)" "exactly one criterion is reported beside the behavioural mention"
assert_contains "real run	Confirm delivery on the next real run." "$CAP_OUT" "only the real-run bullet is reported"
assert_not_contains "audit comment" "$CAP_OUT" "the behavioural mention is not reported"

# -------- Test 33: the audit-comment exemption is limited to the run phrase --------
echo "Test 33: the audit-comment assertion clears while other vocabulary survives"
run_classify "## Acceptance Criteria

- [ ] The merge path posts the audit comment on real runs."
assert_eq "0" "$CAP_RC" "the complete merge-path behavior assertion clears"
assert_eq "" "$CAP_OUT" "the behavior assertion alone produces no report"

criterion="\`merge.rs\` exposes repeatable \`--allow-missing-required\`, prints \`live run summary\` naming the flag(s) and overridden context(s), and posts the audit comment on real runs."
run_classify "## Acceptance Criteria

- [ ] $criterion"
assert_eq "12" "$CAP_RC" "a vocabulary phrase in a different part of the assertion still holds"
assert_eq "live run"$'\t'"$criterion" "$CAP_OUT" "the report preserves the other phrase and the full criterion"

# -------- Test 34: keep verification outside the reported wording --------
echo "Test 34: quoted wording ends at the closing quote; ambiguous unquoted text still holds"
criterion='The README is updated to say "enabled" and the release engineer must then verify delivery on the next scheduled run.'
run_classify "## Acceptance Criteria

- [ ] $criterion"
assert_eq "12" "$CAP_RC" "an instruction immediately after a closing quote still holds"
assert_eq "scheduled run"$'\t'"$criterion" "$CAP_OUT" "the report preserves the full criterion and its scheduled-run match"

criterion='The README is updated to say "the production run opens a PR." and someone must sign the release ticket on the next scheduled run.'
run_classify "## Acceptance Criteria

- [ ] $criterion"
assert_eq "12" "$CAP_RC" "a separate instruction holds even when the quote also mentions a run"
assert_eq "scheduled run"$'\t'"$criterion" "$CAP_OUT" "only the phrase outside the quote is eligible"

run_classify '## Acceptance Criteria

- [ ] The README is updated to say "the scheduled run opens a PR."'
assert_eq "0" "$CAP_RC" "a run wholly within quoted README wording clears"
assert_eq "" "$CAP_OUT" "quoted wording alone produces no report"

criterion="The README is updated to say \`the production run opens a PR\` and the release engineer must verify delivery on the next scheduled run."
run_classify "## Acceptance Criteria

- [ ] $criterion"
assert_eq "12" "$CAP_RC" "an instruction after backtick-delimited wording still holds"
assert_eq "scheduled run"$'\t'"$criterion" "$CAP_OUT" "backticks confine the exemption to their contents"

criterion='The README is updated to say the scheduled run opens a PR and the release engineer must verify delivery on the next scheduled run.'
run_classify "## Acceptance Criteria

- [ ] $criterion"
assert_eq "12" "$CAP_RC" "unquoted wording followed by an instruction without punctuation still holds"
assert_eq "scheduled run"$'\t'"$criterion" "$CAP_OUT" "the report includes the unquoted instruction"

# -------- Test 35: human actions and dependent clauses still hold --------
echo "Test 35: an actor collecting evidence or a waiting instruction still requires verification"
for criterion in \
    'A release engineer attaches a screenshot from production runs to the release ticket.' \
    'Wait until the service posts an audit comment on production runs before closing this issue.'; do
    run_classify "## Acceptance Criteria

- [ ] $criterion"
    assert_eq "12" "$CAP_RC" "production verification holds: $criterion"
    assert_eq "production run"$'\t'"$criterion" "$CAP_OUT" "the report preserves the production-run match and criterion"
done

criterion='A release engineer posts the audit comment on real runs.'
run_classify "## Acceptance Criteria

- [ ] $criterion"
assert_eq "12" "$CAP_RC" "the same audit-comment action by a person still holds"
assert_eq "real run"$'\t'"$criterion" "$CAP_OUT" "the person collecting evidence appears in the report"

# -------- Test 36: processing failure is a retryable error --------
echo "Test 36: an unavailable text processor returns ERROR"
mkdir "$WORK_DIR/failing-tools"
cat >"$WORK_DIR/failing-tools/sed" <<'STUB'
#!/usr/bin/env bash
exit 2
STUB
chmod +x "$WORK_DIR/failing-tools/sed"
PATH="$WORK_DIR/failing-tools:$PATH" run_classify "## Acceptance Criteria

- [ ] Confirm delivery on the next scheduled run."
assert_eq "1" "$CAP_RC" "a failed sed substitution exits 1 (ERROR)"
assert_eq "" "$CAP_OUT" "a processing failure produces no criterion report"

mv "$WORK_DIR/failing-tools/sed" "$WORK_DIR/failing-tools/grep"
PATH="$WORK_DIR/failing-tools:$PATH" run_classify "## Acceptance Criteria

- [ ] Confirm delivery on the next scheduled run."
assert_eq "1" "$CAP_RC" "a failed evidence lookup exits 1 instead of reporting no marker"
assert_eq "" "$CAP_OUT" "an evidence-processing failure produces no partial report"

# -------- Test 37: verb phrases keep their inflections past the trailing boundary --------
echo "Test 37: inflected verb phrases still hold; longer words still do not"
# The four #17511 review rows matched at the pre-#17510 base (leading-only
# boundary) and must keep holding; the rest cover the remaining forms of every
# verb phrase in the vocabulary.
while IFS='|' read -r expected_phrase criterion; do
    run_classify "## Acceptance Criteria

- [ ] $criterion"
    assert_eq "12" "$CAP_RC" "inflected verb phrase holds: $criterion"
    assert_eq "$expected_phrase"$'\t'"$criterion" "$CAP_OUT" "reports '$expected_phrase': $criterion"
done <<'ROWS'
manually confirm|Delivery is manually confirmed after merge.
manually confirm|The operator manually confirming delivery on staging.
manually confirm|The operator manually confirms delivery on staging.
manually verify|The operator is manually verifying the deploy after merge.
manually verify|The deploy is manually verified after merge.
manually verify|The operator manually verifies the deploy after merge.
verify manually|The deploy is verified manually after merge.
verify manually|The operator is verifying manually after merge.
live run|Confirmed during live running of the service.
scheduled run|The canary is checked during scheduled running of the job.
real run|The banner is checked during real running of the service.
observe over|The operator is observing over a week that no drift appears.
ROWS

# The trailing boundary still rejects longer words; `running` is accepted only
# as the whole word.
for criterion in \
    'The live runner image is built by CI.' \
    'The scheduled runtime config is covered by a unit test.' \
    'The real runners are provisioned by CI.' \
    'The next runnable job is picked by the scheduler unit test.' \
    'A manually confirmable flag is parsed by the CLI.' \
    'The cron runningtotal field is covered by a unit test.'; do
    run_classify "## Acceptance Criteria

- [ ] $criterion"
    assert_eq "0" "$CAP_RC" "a longer word is not an inflection: $criterion"
    assert_eq "" "$CAP_OUT" "nothing is reported: $criterion"
done

# -------- Summary --------
echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
if [[ "$TESTS_FAILED" -gt 0 ]]; then
    echo -e "${RED}FAILED${NC}: $TESTS_FAILED test(s) failed"
    exit 1
fi
echo -e "${GREEN}OK${NC}: all tests passed"
exit 0
