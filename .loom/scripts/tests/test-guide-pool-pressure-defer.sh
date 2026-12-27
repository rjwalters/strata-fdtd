#!/usr/bin/env bash
# test-guide-pool-pressure-defer.sh - Regression test for issue #6135
#
# When the sweep queue runs dry, role agents (including Guide) still tick
# every 15-30 minutes, and Guide finds a WORK_LOG/WORK_PLAN delta each time.
# That is precisely when the fleet's Claude account pool tends to be under
# the most pressure -- other roles retrying against a shrinking set of
# available accounts (observed: 12 of 17 pool accounts quota-exhausted)
# while Guide kept filing its own doc-maintenance PRs into the same scarce
# pool. Every Guide-filed PR still has to clear Judge (and possibly Doctor),
# so filing one at exactly the worst time competes with substantive work for
# the resource under the most pressure.
#
# The #6135 fix adds a pool-pressure backoff to Guide's Document Maintenance
# Step 5, documented as Step 4b:
#   - a CHEAP read of the already-refreshed ranking (never a fresh
#     `tokens check --ranking` probe, which would itself burn a real request
#     against the pool this check exists to protect) -- reduced to "fraction
#     of accounts NOT `available`". Since #13839 it is the same read
#     `loom-daemon tokens pressure` makes rather than an open of the pool
#     directory itself: `guide` declares no `credential-store` capability, so
#     the role-tool-policy hook (#8256) DENIES any Bash call naming a path
#     under `.loom/tokens`, and the hardcoded repo-local path was wrong
#     anyway on a shared-pool host.
#   - the epoch of the most recently merged docs-maintenance PR of ANY kind
#     (WORK_LOG, WORK_PLAN, or README) -- deliberately NOT filtered to a
#     specific file the way last_work_log_write_epoch()/
#     last_work_plan_write_epoch() are (#5929), because this anchors "how
#     long has Guide gone without shipping ANYTHING", not "since this one
#     file last changed".
#   - a comparison of the fraction against
#     guide.docsMaintenance.poolPressureThreshold (default 0.70, env >
#     config > default, mirroring buildGate.loadThreshold); at/above
#     threshold, defers UNLESS guide.docsMaintenance.poolPressureMaxDeferSecs
#     (default 14400 = 4h) has elapsed since the last docs-maintenance PR
#     merged -- the "never starves permanently" ceiling (AC3). An
#     `unavailable` reading (empty or non-numeric output, #14162) is
#     pressure-UNKNOWN and fails CLOSED into the same bounded backoff --
#     defer within the ceiling, file past it -- never a silent "proceed".
#
# Since #15851 all three are steps of the Step 5 verb,
# `loom-daemon guide create-docs-pr`: the fraction is read in-process and
# the comparison is the verb's pressure_verdict. guide.md keeps documenting
# the backoff and its knobs; the behaviour is pinned in
# loom-daemon/src/cli/guide_docs_pr_tests.rs. Every assertion this suite
# used to make by extracting the shell helpers is therefore retired in place
# below (`retired()`), each naming the test that now proves its property.
#
# Verifies that:
#   1. guide.md documents the backoff, names the verb that runs it, and
#      documents both config knobs with their env-var + default names.
#   2. THE REGRESSION, executed rather than grepped, where prompt text
#      remains to execute:
#      a. #13839: `loom-daemon role-tool-policy check guide` ALLOWS the
#         command Step 5 actually runs (the regression that made the whole
#         check dead code), and still ALLOWS the read it makes in-process.
#      b. the merge clock's query shape, run against a fixture that proves
#         it is NOT restricted to a specific file (a README-only docs PR
#         still anchors the clock -- the opposite of
#         last_work_plan_write_epoch()'s #5929 fix, and deliberately so),
#         using the prompt's own GUIDE_DOCS_PR_EXCLUDE predicate.
#      c. #14162: Step 4b's prose names no direct pool/ranking read, and
#         guide.json still declares no capabilities.
#      d. #14162's reading classification, the knob resolution, the decision
#         arithmetic and the end-to-end outcome are the verb's Rust tests'
#         (pressure_reason_is_none_below_the_threshold_and_the_ceiling_bounds_the_rest,
#         a_reading_is_a_bare_decimal_and_anything_else_is_unknown,
#         pressure_inside_the_ceiling_discards_the_diff_and_defers).
#
# Hermetic: pure jq against fixture values, plus the role-tool-policy
# matcher when a loom-daemon is on PATH. No forge, network, `gh`, or
# real-daemon calls.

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
# Test 1: guide.md documents the pool-pressure backoff and names the verb
# that runs it.
# ---------------------------------------------------------------------------
echo "Test 1: guide.md documents the pool-pressure backoff and the verb that runs it"

assert_grep 'loom-daemon guide create-docs-pr' "$GUIDE_MD" \
    "Step 5 is the verb that performs the pool-pressure check (#6135, #15851)"
assert_grep 'loom-daemon tokens pressure' "$GUIDE_MD" \
    "the pressure is read through the same code as the loom-daemon tokens pressure verb (#13839)"
assert_grep 'LOOM_GUIDE_POOL_PRESSURE_THRESHOLD' "$GUIDE_MD" \
    "LOOM_GUIDE_POOL_PRESSURE_THRESHOLD is documented"
assert_grep 'LOOM_GUIDE_POOL_PRESSURE_MAX_DEFER_SECS' "$GUIDE_MD" \
    "LOOM_GUIDE_POOL_PRESSURE_MAX_DEFER_SECS is documented"
assert_grep 'guide\.docsMaintenance\.poolPressureThreshold` \(default `0\.7`\)' "$GUIDE_MD" \
    "the config fallback default for poolPressureThreshold is 0.7 (70%)"
assert_grep 'guide\.docsMaintenance\.poolPressureMaxDeferSecs` \(default `14400`' "$GUIDE_MD" \
    "the config fallback default for poolPressureMaxDeferSecs is 14400 (4h)"
retired "Test 1's greps for pool_pressure_fraction(), last_docs_maintenance_merge_epoch() and should_defer_for_pool_pressure(), their jq \`// default\` reads, and the merge clock reusing GUIDE_DOCS_PR_EXCLUDE unfiltered by file" \
    "three helpers implement the backoff, read both knobs env > config > default, and anchor the ceiling on the newest docs-maintenance PR of ANY kind" \
    "none of the three is text in guide.md any more: the read, the knob resolution and the merge clock are steps of the Step 5 verb" \
    "pinned_paths_fail_safe_and_the_knobs_fall_back_to_their_defaults (knob resolution and defaults), the_merge_clock_anchors_on_any_docs_pr_and_ignores_everything_else (any docs PR, never a non-docs one) and the_predicate_matches_the_role_prompt (the verb's docs-PR predicate equals GUIDE_DOCS_PR_EXCLUDE), all in loom-daemon/src/cli/guide_docs_pr_tests.rs; Test 4 below still executes the prompt's predicate"

# ---------------------------------------------------------------------------
# Test 2: the gate sits between the nothing-staged check and the commit --
# AC1: it gates "before opening a WORK_LOG/WORK_PLAN PR" and nothing else.
# ---------------------------------------------------------------------------
echo ""
echo "Test 2: the pressure gate sits between the nothing-staged check and the commit (AC1)"
retired "Test 2's line-order greps (the defer check after the 'no changes' guard and before the commit, with a release+return on the defer branch)" \
    "the pressure check runs only for a tick that has a real delta -- after nothing-staged, before any commit -- and a deferred tick discards its diff and releases the lock without committing" \
    "the gate is no longer a line of guide.md to order by line number; it is a step of the verb, between two other steps of it" \
    "nothing_staged_releases_the_lock_and_never_reads_pressure (no forge call at all when nothing is staged), pressure_inside_the_ceiling_discards_the_diff_and_defers (no commit, lock released, diff discarded) and a_tick_with_a_delta_commits_rechecks_pushes_and_opens_the_pr_with_the_rendered_body, in loom-daemon/src/cli/guide_docs_pr_tests.rs"

# ---------------------------------------------------------------------------
# Test 3: a reading is a bare decimal number and anything else is
# pressure-UNKNOWN (#14162). The classification is the verb's now.
# ---------------------------------------------------------------------------
echo ""
echo "Test 3: a reading is a bare decimal; anything else is pressure-UNKNOWN (#14162)"
retired "Test 3: pool_pressure_fraction(), sourced verbatim and executed against a stub loom-daemon (a real fraction, 0, empty, non-numeric and malformed output, a non-zero exit)" \
    "a successful numeric reading including 0 passes through; every non-reading shape -- empty, a stray line, 0.7.5, .5, 5., ., or a daemon without the verb -- is 'unavailable', never a number" \
    "the role no longer spawns loom-daemon tokens pressure, so there is no cross-process output to classify: the verb reads the fraction in-process, through the function the verb prints with, which leaves only the output-shape half of the classification able to occur" \
    "a_reading_is_a_bare_decimal_and_anything_else_is_unknown (every shape above, case for case) and pool_pressure_reads_the_workspace_ranking_like_tokens_pressure, in loom-daemon/src/cli/guide_docs_pr_tests.rs"
# ---------------------------------------------------------------------------
# Test 3b: #13839 -- the commands Step 5 needs are ALLOWED by the
# role-tool-policy hook for role `guide`. This is the actual reported
# regression: the prescribed read was once refused at the harness, so the
# whole #6135 backoff was dead code for any Guide that followed its prompt.
# Since #15851 the only command the role runs for Step 5 is the verb; the
# in-process read it makes is one the role was allowed to make itself.
# ---------------------------------------------------------------------------
echo ""
echo "Test 3b: role-tool-policy allows the command for role 'guide' (#13839)"

if ! command -v loom-daemon >/dev/null 2>&1; then
    echo "SKIP: loom-daemon not on PATH"
elif ! loom-daemon role-tool-policy check --help >/dev/null 2>&1; then
    echo "SKIP: this loom-daemon has no 'role-tool-policy check' subcommand"
else
    # The exact command line Step 5 runs, with the variable left intact --
    # the hook judges raw command text.
    PPF_CMD='loom-daemon guide create-docs-pr --docs-worktree "$DOCS_WT"'
    if loom-daemon role-tool-policy check guide --workspace "$REPO_ROOT" --command "$PPF_CMD" >/dev/null 2>&1; then
        pass "role-tool-policy ALLOWS the Step 5 verb for role 'guide' (#13839, #15851)"
    else
        fail "role-tool-policy DENIES the Step 5 verb for role 'guide' (#13839 regression)"
    fi

    # The read the verb makes in-process was allowed to the role on its own.
    PPF_CMD='loom-daemon tokens pressure --workspace "$(git rev-parse --show-toplevel 2>/dev/null || echo .)"'
    if loom-daemon role-tool-policy check guide --workspace "$REPO_ROOT" --command "$PPF_CMD" >/dev/null 2>&1; then
        pass "role-tool-policy ALLOWS the pool-pressure read for role 'guide'"
    else
        fail "role-tool-policy DENIES the pool-pressure read for role 'guide' (#13839 regression)"
    fi

    # Control: the pre-#13839 direct read is still denied, which is what makes
    # the assertion above meaningful rather than vacuously true.
    if loom-daemon role-tool-policy check guide --workspace "$REPO_ROOT" \
        --command 'awk -F"|" "{print}" .loom/tokens/.ranking' >/dev/null 2>&1; then
        fail "control: a direct read of .loom/tokens/.ranking should be DENIED for 'guide' -- the matcher is not exercising the capability"
    else
        pass "control: a direct read of .loom/tokens/.ranking is still denied for 'guide'"
    fi
fi

# ---------------------------------------------------------------------------
# Test 3c: #13839 -- guide.json keeps an EMPTY capability allowlist. The fix
# must not have widened the role's capabilities to make the read legal.
# ---------------------------------------------------------------------------
echo ""
echo "Test 3c: guide.json still declares no capabilities (#13839)"

GUIDE_JSON=""
for candidate in "$REPO_ROOT/.loom/roles/guide.json" "$REPO_ROOT/defaults/roles/guide.json"; do
    [[ -f "$candidate" ]] && { GUIDE_JSON="$candidate"; break; }
done

if [[ -z "$GUIDE_JSON" ]]; then
    fail "could not locate guide.json"
elif ! command -v jq >/dev/null 2>&1; then
    echo "SKIP: jq not available"
else
    CAPS="$(jq -c '.toolPolicy.allowedCapabilities // []' "$GUIDE_JSON")"
    assert_eq "$CAPS" "[]" "guide.json's allowedCapabilities is still empty (the fix did not grant credential-store)"
fi

# ---------------------------------------------------------------------------
# Test 3d: #14162 -- Step 4b prose and code describe ONLY the verb. A
# surviving description of a direct pool-directory / ranking-file read is a
# path an agent can follow even when the helper works, which is one of the
# two suspected causes of the reported skip.
# ---------------------------------------------------------------------------
echo ""
echo "Test 3d: Step 4b prose and code name no direct pool/ranking read (#14162)"

STEP4B="$(awk '/^### Step 4b/{flag=1} /^### Step 5/{flag=0} flag' "$GUIDE_MD")"
if [[ -z "$STEP4B" ]]; then
    fail "could not extract the Step 4b section from guide.md"
else
    for BANNED in '.loom/tokens' '.ranking' 'pool directory' 'directory yourself' 'LOOM_SHARED_TOKENS_DIR'; do
        if grep -qF -- "$BANNED" <<<"$STEP4B"; then
            fail "Step 4b still mentions '$BANNED' -- a direct read an agent could follow (#14162)"
        else
            pass "Step 4b names no '$BANNED' (helper is the only described read)"
        fi
    done
fi

# ---------------------------------------------------------------------------
# Test 4: THE REGRESSION (b) -- last_docs_maintenance_merge_epoch()'s jq
# filter, executed against a fixture proving it anchors on ANY
# docs-maintenance merge, not one restricted to a specific file.
# ---------------------------------------------------------------------------
echo ""
echo "Test 4: last_docs_maintenance_merge_epoch()'s jq filter, executed against a fixture"

if ! command -v jq >/dev/null 2>&1; then
    echo "SKIP: jq not available"
else
    # The docs-PR predicate is still the prompt's own (GUIDE_DOCS_PR_EXCLUDE,
    # used by Steps 1-4). The tail is the merge clock's query shape, kept
    # from the retired shell function by the verb's newest_docs_merge_epoch:
    # the newest mergedAt among docs PRs, never filtered by file. This
    # models the PORT (the Rust function), not a shell function in guide.md
    # -- there is none left -- and the_predicate_matches_the_role_prompt
    # (guide_docs_pr_tests.rs) pins the verb's copy of the predicate to the
    # prompt's.
    JQ_EXPR='[.[] | select($GUIDE_DOCS_PR_EXCLUDE)] | sort_by(.mergedAt) | reverse | .[0].mergedAt // empty'
    pass "the merge clock's query shape is modelled: the prompt's docs-PR predicate, newest mergedAt, no file filter"

    EXCLUDE_LINE="$(grep -m1 '^GUIDE_DOCS_PR_EXCLUDE=' "$GUIDE_MD")"
    GUIDE_DOCS_PR_EXCLUDE="${EXCLUDE_LINE#GUIDE_DOCS_PR_EXCLUDE=}"
    GUIDE_DOCS_PR_EXCLUDE="${GUIDE_DOCS_PR_EXCLUDE#\'}"
    GUIDE_DOCS_PR_EXCLUDE="${GUIDE_DOCS_PR_EXCLUDE%\'}"

    # Fixture: the MOST RECENTLY merged docs-maintenance PR touched ONLY
    # README.md (would be REJECTED as the anchor for last_work_plan_write_
    # epoch()/last_work_log_write_epoch(), which filter by file) -- here it
    # MUST still be selected, because this anchor asks "when did Guide last
    # ship anything", not "when did this one file last change". A genuine
    # (non-docs) PR merged even more recently must never be selected either.
    FIXTURE_JSON=$(jq -n '[
      {number: 6060, title: "docs: Guide document maintenance update",
       mergedAt: "2026-08-13T10:00:00Z", headRefName: "docs/guide-update-20260813-100000",
       files: [{path: "WORK_LOG.md"}]},
      {number: 6090, title: "docs: Guide document maintenance update",
       mergedAt: "2026-08-13T20:00:00Z", headRefName: "docs/guide-update-20260813-200000",
       files: [{path: "README.md"}]},
      {number: 6070, title: "feat(cli): add tokens check --ranking",
       mergedAt: "2026-08-13T21:00:00Z", headRefName: "feature/issue-6070",
       files: [{path: "WORK_LOG.md"}]}
    ]')

    RESULT="$(printf '%s\n' "$FIXTURE_JSON" | eval "jq -r \"$JQ_EXPR\"" 2>/dev/null)"
    assert_eq "$RESULT" "2026-08-13T20:00:00Z" \
        "the README-only docs PR (#6090, merged most recently among docs PRs) IS selected -- this anchor is not file-restricted; the later non-docs PR (#6070) is never eligible"
fi

# ---------------------------------------------------------------------------
# Tests 5-9 reconstructed should_defer_for_pool_pressure()'s decision
# arithmetic in bash and ran it against fixture values; Test 10 ran the
# three extracted Step 4b functions end-to-end against a stub daemon and a
# stub forge reader. The decision now lives in the verb's pressure_verdict,
# and a bash model of Rust is a copy nothing keeps in step.
# ---------------------------------------------------------------------------
echo ""
echo "Test 5: the decision -- below the threshold, inside the ceiling, past it, with no history, and for an unknown reading"
retired "Tests 5-9: pool_pressure_decision, the bash reconstruction of the defer arithmetic" \
    "below the threshold files; at or above it defers inside the max-defer ceiling and files past it, elapsed == ceiling counting as past and one second less as inside; no prior docs PR files; an unavailable reading defers inside the ceiling and files past it and at epoch 0" \
    "the reconstruction modelled a shell function that no longer exists; a second model of the Rust that replaced it would be a copy nothing keeps in step" \
    "pressure_reason_is_none_below_the_threshold_and_the_ceiling_bounds_the_rest (guide_docs_pr_tests.rs), which calls the verb's own pressure_reason and pressure_verdict for every one of those rows"
retired "Test 10: the extracted Step 4b functions executed end-to-end (#14162 AC case)" \
    "with the read available the outcome is the reading's: a high fraction defers naming the fraction, an unavailable read defers inside the ceiling naming the cause and files past it and with no history, a valid 0 proceeds" \
    "there is no function set in guide.md left to execute end to end" \
    "pressure_inside_the_ceiling_discards_the_diff_and_defers and pressure_past_the_ceiling_files_anyway (guide_docs_pr_tests.rs) run the real verb with the pressure reading injected; pressure_reason_is_none_below_the_threshold_and_the_ceiling_bounds_the_rest covers the unknown reading and both messages"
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
