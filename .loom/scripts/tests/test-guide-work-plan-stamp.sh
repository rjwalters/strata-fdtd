#!/usr/bin/env bash
# test-guide-work-plan-stamp.sh - Regression test for issue #13909
#
# The generated region's timestamp dates the last substantive write (#13909).
# Check the shipped stamp helper and prompt wiring here. The receipt suite
# drives the caller and real daemon through the unchanged, changed, and
# debounced cases.
#
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
WORK_PLAN_MD="$REPO_ROOT/WORK_PLAN.md"
# imagine.md ships the same way, so resolve it like GUIDE_MD: installed path
# first (consumer repos, and Loom's own dogfooded checkout), defaults/
# source-tree fallback (a bare source checkout). See issue #15076.
if [[ -f "$REPO_ROOT/.claude/commands/loom/imagine.md" ]]; then
    IMAGINE_MD="$REPO_ROOT/.claude/commands/loom/imagine.md"
else
    IMAGINE_MD="$REPO_ROOT/defaults/.claude/commands/loom/imagine.md"
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

if [[ ! -f "$GUIDE_MD" ]]; then
    echo -e "${RED}FATAL${NC}: guide.md not found at $GUIDE_MD"
    exit 1
fi

plan_stamp_line_def="$(awk '/^plan_stamp_line\(\) \{/{flag=1} flag{print} /^\}/{if(flag){exit}}' "$GUIDE_MD")"
if [[ -z "$plan_stamp_line_def" ]] || ! eval "$plan_stamp_line_def"; then
    fail "could not load plan_stamp_line()"
    exit 1
fi

# ---------------------------------------------------------------------------
# Test 1: THE #5413 GUARD -- render_plan_body() stays wall-clock-free
# ---------------------------------------------------------------------------
echo ""
echo "Test 1: render_plan_body() never emits or references the stamp"

RPB_BODY="$(awk '/^render_plan_body\(\) \{/{flag=1} flag{print} /^\}/{if(flag){exit}}' "$GUIDE_MD")"
if [[ -n "$RPB_BODY" ]]; then
    pass "extracted render_plan_body()'s body from guide.md"
else
    fail "could not extract render_plan_body()'s body from guide.md"
fi
assert_not_contains "$RPB_BODY" "plan_stamp_line" \
    "render_plan_body() does not call plan_stamp_line() (stamp on write, not on render)"
assert_not_contains "$RPB_BODY" "_Generated" \
    "render_plan_body() contains no stamp text"

# ---------------------------------------------------------------------------
# Test 2: executed -- plan_stamp_line() emits the exact fixed shape
# ---------------------------------------------------------------------------
echo ""
echo "Test 2: plan_stamp_line() emits the fixed stamp shape"

STAMP_OUT="$(plan_stamp_line)"
if printf '%s\n' "$STAMP_OUT" | grep -Eq '^_Generated: [0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z \(snapshot; compare against live labels\)_$'; then
    pass "plan_stamp_line() matches '^_Generated: <UTC ISO-8601> (snapshot; compare against live labels)_'"
else
    fail "plan_stamp_line() emitted a malformed stamp: '$STAMP_OUT'"
fi

# ---------------------------------------------------------------------------
# The preview runs before debounce, and publication follows both gates.
# ---------------------------------------------------------------------------
echo ""
echo "Test 3: the staged comparison precedes debounce and the splice follows both gates"

UWP_BODY="$(awk '/^update_work_plan\(\) \{/{flag=1} flag{print} /^\}/{if(flag){exit}}' "$GUIDE_MD")"
PREVIEW_POS="$(grep -nF 'splice_plan_body "$spliced_region" --check' <<<"$UWP_BODY" | cut -d: -f1)"
DEBOUNCE_POS="$(grep -nF 'lt "$debounce_secs" ]' <<<"$UWP_BODY" | cut -d: -f1)"
PROVENANCE_POS="$(grep -nF 'if ! verify_plan_provenance "$new_body"' <<<"$UWP_BODY" | cut -d: -f1)"
SPLICE_POS="$(grep -nF 'splice_plan_body "$spliced_region")' <<<"$UWP_BODY" | cut -d: -f1)"
if [[ -n "$PREVIEW_POS" && -n "$DEBOUNCE_POS" && -n "$PROVENANCE_POS" && -n "$SPLICE_POS" ]] &&
   [[ "$PREVIEW_POS" -lt "$DEBOUNCE_POS" && "$DEBOUNCE_POS" -lt "$PROVENANCE_POS" && "$PROVENANCE_POS" -lt "$SPLICE_POS" ]]; then
    pass "the staged comparison precedes debounce and publication follows provenance"
else
    fail "expected preview, debounce, provenance, and publication in that order"
fi

# ---------------------------------------------------------------------------
# Test 4: the two headers point readers at the stamp (#13894 wording kept,
# stamp pointer added)
# ---------------------------------------------------------------------------
echo ""
echo "Test 4: WORK_PLAN.md and the imagine.md template point at the stamp"

# The WORK_PLAN.md header sits above the generated region's markers, so
# Guide re-renders never rewrite it: the wording is hand-maintained only in
# this repo's dogfood checkout (defaults/ source tree present). A consumer
# repo's committed header may predate the wording and resyncs never refresh
# it, so gate these two asserts on the dogfood layout and say so when
# skipping (#15076). The imagine.md assert below is layout-independent.
if [[ -d "$REPO_ROOT/defaults/.claude/commands/loom" ]]; then
    assert_doc_contains "$WORK_PLAN_MD" \
        'The `_Generated:` stamp at the top of the generated region dates the snapshot' \
        "committed WORK_PLAN.md header points readers at the stamp"
    assert_doc_contains "$WORK_PLAN_MD" \
        'it may lag live labels until the next one merges' \
        "WORK_PLAN.md keeps the #13894 snapshot-semantics wording"
else
    echo "  SKIP: WORK_PLAN.md header asserts skipped (consumer layout: header above the generated region is dogfood-maintained)"
fi
assert_doc_contains "$IMAGINE_MD" \
    'The `_Generated:` stamp at the top of the generated region dates the snapshot' \
    "imagine.md WORK_PLAN template header points readers at the stamp"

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
