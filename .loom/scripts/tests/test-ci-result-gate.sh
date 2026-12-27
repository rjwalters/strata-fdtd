#!/usr/bin/env bash
# test-ci-result-gate.sh - Black-box tests for scripts/ci-result-gate.sh, the
# pass/fail rule behind ci.yml's `CI Result` job, the ONE required check
# (#10444, #12106). Until #16347 nothing executed the gate under test, so a
# later edit to its rule could regress silently.
#
# The gate is a full CLI script (not sourced functions), so this is a black-box
# test: run the REAL gate as a subprocess with EVENT_NAME / NEEDS_JSON fixtures
# shaped like `toJSON(needs)` ({"<job>": {"result": "...", "outputs": {...}}})
# and assert on the exit code, the named problem line (stderr) and the pass
# line (stdout). Job ids are the real ones from ci.yml (`changes`,
# `backend-tests`, `lint`).
#
# Shapes covered (the issue's table):
#   pull_request  changes success + success                -> pass
#   pull_request  changes success + a job skipped          -> pass (path filter)
#   pull_request  a job failure                            -> red, "<job>: failure"
#   pull_request  changes failure + jobs skipped           -> red, "<job>: skipped
#                 because Detect Changes was failure" (the rule-6 case)
#   pull_request  changes cancelled + every job skipped    -> red (the #10403 shape)
#   push          changes not success, backend-tests cancelled / failure
#                                                         -> red, naming the job
#   merge_group   changes skipped or absent + jobs skipped -> pass (no filter);
#                 a job failure                            -> still red
#   any           NEEDS_JSON empty / {} / [] / not JSON / unset -> exit 2
#
# Hermetic: bash and jq only, no forge, network or daemon.
#
# Source-tree-only by design (#6194): scripts/ci-result-gate.sh lives at the
# repo root, not under defaults/, so it is never shipped into an installed
# consumer repo. This suite SKIPs (exit 0) rather than errors when the gate
# is absent.
#
# Usage:
#   bash defaults/scripts/tests/test-ci-result-gate.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
GATE="$REPO_ROOT/scripts/ci-result-gate.sh"

# shellcheck source=lib/assert.sh
source "$SCRIPT_DIR/lib/assert.sh"

if [[ ! -f "$GATE" ]]; then
  echo "SKIP: source-tree-only test, $GATE not found (not shipped into an installed repo)" >&2
  exit 0
fi
if [[ ! -x "$GATE" ]]; then
  echo "ERROR: $GATE is not executable (ci.yml runs it directly)" >&2
  exit 1
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
STDERR_FILE="$WORK/stderr"

# run_gate <event-name> <needs-json> -> sets RC, OUT (stdout) and ERR (stderr)
run_gate() {
  RC=0
  OUT="$(EVENT_NAME="$1" NEEDS_JSON="$2" "$GATE" 2>"$STDERR_FILE")" || RC=$?
  ERR="$(<"$STDERR_FILE")"
}

echo "T1: pull_request, changes success + every other job success -> pass"
run_gate pull_request '{"changes":{"result":"success","outputs":{"backend":"true"}},"backend-tests":{"result":"success"},"lint":{"result":"success"}}'
assert_eq 0 "$RC" "exit 0"
assert_contains "$OUT" "CI Result: ok" "pass line on stdout"
assert_eq "" "$ERR" "nothing on stderr"

echo "T2: pull_request, changes success + a path-filtered job skipped -> pass"
run_gate pull_request '{"changes":{"result":"success","outputs":{}},"backend-tests":{"result":"skipped"},"lint":{"result":"success"}}'
assert_eq 0 "$RC" "exit 0"
assert_contains "$OUT" "CI Result: ok" "pass line on stdout"
assert_eq "" "$ERR" "nothing on stderr"

echo "T3: pull_request, a job failure -> red, naming the job and its result"
run_gate pull_request '{"changes":{"result":"success","outputs":{"backend":"true"}},"backend-tests":{"result":"failure"},"lint":{"result":"success"}}'
assert_eq 1 "$RC" "exit 1"
assert_contains "$ERR" "CI Result: FAILED" "stderr announces the failure"
assert_contains "$ERR" "backend-tests: failure" "problem line names the job and its result"
assert_not_contains "$ERR" "  - lint:" "a passing job is not listed as a problem"
assert_not_contains "$OUT" "CI Result: ok" "no pass line on stdout"

echo "T4: pull_request, changes failure + jobs skipped -> red (the rule-6 case)"
run_gate pull_request '{"changes":{"result":"failure"},"backend-tests":{"result":"skipped"},"lint":{"result":"skipped"}}'
assert_eq 1 "$RC" "exit 1"
assert_contains "$ERR" "changes (Detect Changes): failure" "problem line reports the failed Detect Changes"
assert_contains "$ERR" "backend-tests: skipped because Detect Changes was failure" "a skipped job is a problem when changes failed"
assert_contains "$ERR" "lint: skipped because Detect Changes was failure" "every skipped job is listed"
assert_not_contains "$OUT" "CI Result: ok" "no pass line on stdout"

echo "T5: pull_request, changes cancelled + every job skipped -> red (the #10403 shape)"
run_gate pull_request '{"changes":{"result":"cancelled"},"backend-tests":{"result":"skipped"},"lint":{"result":"skipped"}}'
assert_eq 1 "$RC" "exit 1"
assert_contains "$ERR" "changes (Detect Changes): cancelled" "problem line reports the cancelled Detect Changes"
assert_contains "$ERR" "backend-tests: skipped because Detect Changes was cancelled" "the skip names the cancelled Detect Changes"

echo "T6: push, backend-tests cancelled -> red, naming the job"
run_gate push '{"changes":{"result":"success","outputs":{"backend":"true"}},"backend-tests":{"result":"cancelled"},"lint":{"result":"success"}}'
assert_eq 1 "$RC" "exit 1"
assert_contains "$ERR" "backend-tests: cancelled" "problem line names the cancelled job"

echo "T7: push, backend-tests failure -> red, naming the job"
run_gate push '{"changes":{"result":"success","outputs":{"backend":"true"}},"backend-tests":{"result":"failure"},"lint":{"result":"success"}}'
assert_eq 1 "$RC" "exit 1"
assert_contains "$ERR" "backend-tests: failure" "problem line names the failed job"

echo "T8: push, changes cancelled + every job skipped -> red (push is filtered too)"
run_gate push '{"changes":{"result":"cancelled"},"backend-tests":{"result":"skipped"},"lint":{"result":"skipped"}}'
assert_eq 1 "$RC" "exit 1"
assert_contains "$ERR" "changes (Detect Changes): cancelled" "problem line reports the cancelled Detect Changes"
assert_contains "$ERR" "backend-tests: skipped because Detect Changes was cancelled" "the skip is a problem on push too"

echo "T9: merge_group, changes skipped (does not run there) + jobs skipped -> pass"
run_gate merge_group '{"changes":{"result":"skipped","outputs":{}},"backend-tests":{"result":"skipped"},"lint":{"result":"success"}}'
assert_eq 0 "$RC" "exit 0 with changes present as skipped"
assert_contains "$OUT" "CI Result: ok" "pass line on stdout"
assert_eq "" "$ERR" "nothing on stderr"

echo "T10: merge_group, changes absent + jobs skipped -> pass"
run_gate merge_group '{"backend-tests":{"result":"skipped"},"lint":{"result":"success"}}'
assert_eq 0 "$RC" "exit 0 with changes absent"
assert_contains "$OUT" "CI Result: ok" "pass line on stdout"

echo "T11: merge_group, a job failure -> still red (no filter is not no gate)"
run_gate merge_group '{"changes":{"result":"skipped","outputs":{}},"backend-tests":{"result":"failure"},"lint":{"result":"success"}}'
assert_eq 1 "$RC" "exit 1"
assert_contains "$ERR" "backend-tests: failure" "problem line names the failed job"

echo "T12: bad NEEDS_JSON -> exit 2 (fails closed)"
for bad in "" "{}" "[]" "not-json"; do
  run_gate pull_request "$bad"
  assert_eq 2 "$RC" "exit 2 for NEEDS_JSON='$bad'"
  assert_contains "$ERR" "NEEDS_JSON is missing or not a non-empty object" "refusal names the input"
  assert_eq "" "$OUT" "no pass line for NEEDS_JSON='$bad'"
done
RC=0
OUT="$(EVENT_NAME=pull_request env -u NEEDS_JSON "$GATE" 2>"$STDERR_FILE")" || RC=$?
ERR="$(<"$STDERR_FILE")"
assert_eq 2 "$RC" "exit 2 for NEEDS_JSON unset"
assert_contains "$ERR" "NEEDS_JSON is missing or not a non-empty object" "refusal names the input for unset"

echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
if [[ "$TESTS_FAILED" -gt 0 ]]; then
  echo -e "${RED}$TESTS_FAILED test(s) failed${NC}"
  exit 1
fi
echo -e "${GREEN}All tests passed${NC}"
exit 0
