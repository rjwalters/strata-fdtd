#!/usr/bin/env bash
# test-version-bump-notify-failure.sh - Hermetic tests for
# scripts/version-bump-notify-failure.sh (issue #16320).
#
# Drives the real script against a fake `gh` shim on PATH (no network, no
# live forge) to verify:
#   - no open marker issue -> opens one issue via REST POST with marker + label
#   - open marker issue exists (even renamed/relabeled) -> one-line comment only
#   - open PR mentioning the marker is ignored (pull_request != null)
#   - closed marker issue (absent from state=open) allows a fresh issue
#   - schedule failures notify the same as push failures
#   - paginated GET /issues finds an open marker issue on page 2
#   - last ERROR: line is extracted (timestamp stripped); falls back to reason=
#   - log-fetch failure does not block opening/updating the notification issue
#   - multiple open marker issues -> comments on the first (oldest) only
#   - missing required env fails closed with zero API calls
#   - REST only (gh api), never GraphQL (gh issue ...)
#
# Source-tree-only by design: scripts/version-bump-notify-failure.sh lives at
# the repo root, not under defaults/, so it is not shipped into installed
# consumer repos. Skips cleanly (exit 0) when run outside Loom's source tree.
#
# Usage:
#   bash defaults/scripts/tests/test-version-bump-notify-failure.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SCRIPT="${LOOM_VBNF_SCRIPT:-$REPO_ROOT/scripts/version-bump-notify-failure.sh}"

if [[ ! -f "$SCRIPT" ]]; then
    if [[ ! -f "$REPO_ROOT/.loom-source" && -z "${LOOM_VBNF_SCRIPT:-}" ]]; then
        echo "SKIP: source-tree-only test, $SCRIPT not found (not shipped into an installed repo)" >&2
        exit 0
    fi
    echo "FAIL: $SCRIPT does not exist" >&2
    exit 1
fi

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

pass() {
    TESTS_RUN=$((TESTS_RUN + 1))
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo "  PASS: $1"
}

fail() {
    TESTS_RUN=$((TESTS_RUN + 1))
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo "  FAIL: $1"
    shift
    local detail
    for detail in "$@"; do
        echo "    $detail"
    done
}

assert_eq() {
    local expected="$1" actual="$2" msg="$3"
    if [[ "$expected" == "$actual" ]]; then
        pass "$msg"
    else
        fail "$msg" "expected: [$expected]" "actual  : [$actual]"
    fi
}

assert_contains() {
    local haystack="$1" needle="$2" msg="$3"
    if [[ "$haystack" == *"$needle"* ]]; then
        pass "$msg"
    else
        fail "$msg" "expected to contain: [$needle]" "actual: [$haystack]"
    fi
}

assert_not_contains() {
    local haystack="$1" needle="$2" msg="$3"
    if [[ "$haystack" != *"$needle"* ]]; then
        pass "$msg"
    else
        fail "$msg" "did not expect to contain: [$needle]" "actual: [$haystack]"
    fi
}

WORK="$(mktemp -d "${TMPDIR:-/tmp}/vbnf-test.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

FAKE_BIN="$WORK/bin"
mkdir -p "$FAKE_BIN"

# Fake `gh` shim supporting the exact `gh api` surface used by the script.
# Driven per-test by files in $FAKE_GH_DIR:
#   issues_page1.json, issues_page2.json (optional, for --paginate)
#   jobs.json
#   job_<id>.log (or job_<id>.fail to simulate log-fetch failure)
# Records:
#   calls.log            - one line per invocation: "<subcmd> <method> <path> <flags>"
#   created_issues.jsonl - one JSON payload per POST repos/.../issues
#   comments.jsonl       - one JSON object {issue, body} per POST .../comments
cat >"$FAKE_BIN/gh" <<'SHIM'
#!/usr/bin/env bash
set -euo pipefail

state_dir="${FAKE_GH_DIR:?FAKE_GH_DIR must be set}"

if [[ "${1:-}" != "api" ]]; then
    printf 'NON_API %s\n' "$*" >>"$state_dir/calls.log"
    echo "fake gh: unexpected non-api invocation: $*" >&2
    exit 99
fi
shift

paginate=0
method=""
jq_expr=""
input_file=""
allow_esc=0
endpoint=""
fields=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --paginate)
            paginate=1
            shift
            ;;
        --allow-escape-sequences)
            if [[ -f "$state_dir/old_gh" ]]; then
                echo "unknown flag: --allow-escape-sequences" >&2
                exit 1
            fi
            allow_esc=1
            shift
            ;;
        -X | --method)
            method="${2:-}"
            shift 2
            ;;
        -f | --raw-field | -F | --field)
            fields+=("${2:-}")
            shift 2
            ;;
        --jq | -q)
            jq_expr="${2:-}"
            shift 2
            ;;
        --input)
            input_file="${2:-}"
            shift 2
            ;;
        -*)
            echo "fake gh api: unhandled flag $1" >&2
            exit 98
            ;;
        *)
            if [[ -z "$endpoint" ]]; then
                endpoint="$1"
            else
                echo "fake gh api: unexpected positional arg $1" >&2
                exit 98
            fi
            shift
            ;;
    esac
done

# Match real `gh api` default: POST if -f/--input present and no -X given.
if [[ -z "$method" ]]; then
    if [[ ${#fields[@]} -gt 0 || -n "$input_file" ]]; then
        method="POST"
    else
        method="GET"
    fi
fi

fields_str=""
if [[ ${#fields[@]} -gt 0 ]]; then
    fields_str="$(printf '%s ' "${fields[@]}")"
fi
printf 'API %s %s paginate=%d fields=[%s]\n' "$method" "$endpoint" "$paginate" "${fields_str% }" >>"$state_dir/calls.log"

emit_json() {
    local file="$1"
    if [[ -n "$jq_expr" ]]; then
        jq -r "$jq_expr" "$file"
    else
        cat "$file"
    fi
}

case "$method:$endpoint" in
    GET:repos/*/issues | GET:repos/*/issues\?*)
        emit_json "$state_dir/issues_page1.json"
        if [[ "$paginate" -eq 1 && -f "$state_dir/issues_page2.json" ]]; then
            emit_json "$state_dir/issues_page2.json"
        fi
        ;;
    POST:repos/*/issues)
        payload="$(cat "$input_file")"
        printf '%s\n' "$(jq -c '.' <<<"$payload")" >>"$state_dir/created_issues.jsonl"
        next_num=501
        if [[ -f "$state_dir/next_issue_number" ]]; then
            next_num="$(cat "$state_dir/next_issue_number")"
        fi
        echo $((next_num + 1)) >"$state_dir/next_issue_number"
        resp="$state_dir/create_resp.json"
        jq -n --argjson n "$next_num" '{number: $n, html_url: ("https://github.com/owner/repo/issues/" + ($n | tostring))}' >"$resp"
        emit_json "$resp"
        ;;
    POST:repos/*/issues/*/comments)
        issue_num="${endpoint%/comments}"
        issue_num="${issue_num##*/}"
        payload="$(cat "$input_file")"
        jq -cn --arg issue "$issue_num" --argjson payload "$payload" '{issue: $issue, body: $payload.body}' >>"$state_dir/comments.jsonl"
        resp="$state_dir/comment_resp.json"
        jq -n '{id: 9001}' >"$resp"
        emit_json "$resp"
        ;;
    GET:repos/*/actions/runs/*/jobs | GET:repos/*/actions/runs/*/jobs\?*)
        if [[ -f "$state_dir/jobs.fail" ]]; then
            exit 1
        fi
        emit_json "$state_dir/jobs.json"
        ;;
    GET:repos/*/actions/jobs/*/logs)
        job_id="${endpoint%/logs}"
        job_id="${job_id##*/}"
        if [[ -f "$state_dir/job_${job_id}.fail" ]]; then
            echo "fake gh: simulated log fetch failure" >&2
            exit 1
        fi
        if [[ -f "$state_dir/job_${job_id}.log" ]]; then
            # Real gh refuses a body with ESC bytes unless the flag is given.
            if [[ "$allow_esc" -eq 0 ]] && grep -qa $'\033' "$state_dir/job_${job_id}.log"; then
                echo "refusing to emit terminal escape sequences; use --allow-escape-sequences" >&2
                exit 1
            fi
            cat "$state_dir/job_${job_id}.log"
        fi
        ;;
    *)
        echo "fake gh api: unhandled $method $endpoint" >&2
        exit 97
        ;;
esac
SHIM
chmod +x "$FAKE_BIN/gh"

setup_case() {
    local name="$1"
    CASE_DIR="$WORK/$name"
    mkdir -p "$CASE_DIR"
    : >"$CASE_DIR/calls.log"
    : >"$CASE_DIR/created_issues.jsonl"
    : >"$CASE_DIR/comments.jsonl"
    echo '[]' >"$CASE_DIR/issues_page1.json"
    cat >"$CASE_DIR/jobs.json" <<'JSON'
{
  "jobs": [
    {"id": 1001, "name": "Compute the version bump (at most once per release interval)", "conclusion": "success", "html_url": "https://github.com/owner/repo/actions/runs/500/job/1001"},
    {"id": 1002, "name": "Publish the bump through fleet-publish (never a direct push)", "conclusion": "failure", "html_url": "https://github.com/owner/repo/actions/runs/500/job/1002"}
  ]
}
JSON
    cat >"$CASE_DIR/job_1002.log" <<'LOG'
2026-11-30T23:07:10.1234567Z Attempt 1/5: HTTP 502 upstream_error -- retrying
2026-11-30T23:07:11.1234567Z ERROR: earlier transient error
2026-11-30T23:07:12.4567890Z ERROR: the publisher refused the bump: HTTP 403 denied (not_version_only) request_id=req-42
LOG
}

run_script() {
    local event="${1:-push}"
    local run_id="${2:-500}"
    local repo="${3:-owner/repo}"
    local summary="$CASE_DIR/summary.md"
    : >"$summary"
    PATH="$FAKE_BIN:$PATH" \
        FAKE_GH_DIR="$CASE_DIR" \
        GITHUB_REPOSITORY="$repo" \
        GITHUB_RUN_ID="$run_id" \
        GITHUB_SERVER_URL="https://github.com" \
        GITHUB_STEP_SUMMARY="$summary" \
        EVENT_NAME="$event" \
        bash "$SCRIPT"
}

echo "Testing scripts/version-bump-notify-failure.sh"
echo ""

# ---------------------------------------------------------------------------
# T1: No open marker issue -> opens one issue via REST POST
# ---------------------------------------------------------------------------
echo "T1: no open marker issue -> creates one issue"
setup_case t1
rc=0; out="$(run_script push 500 2>&1)" || rc=$?
assert_eq 0 "$rc" "T1: exits 0"
assert_contains "$out" "Opened failure tracking issue #501" "T1: logs opened issue number"
assert_eq 1 "$(wc -l <"$CASE_DIR/created_issues.jsonl" | tr -d ' ')" "T1: creates exactly one issue"
assert_eq 0 "$(wc -l <"$CASE_DIR/comments.jsonl" | tr -d ' ')" "T1: posts zero comments"
assert_eq 0 "$(grep -c '^NON_API ' "$CASE_DIR/calls.log" || true)" "T1: uses REST gh api only (no GraphQL gh issue calls)"
t1_payload="$(cat "$CASE_DIR/created_issues.jsonl")"
t1_labels="$(jq -r '.labels | join(",")' <<<"$t1_payload")"
t1_body="$(jq -r '.body' <<<"$t1_payload")"
assert_eq "loom:triage" "$t1_labels" "T1: applies loom:triage intake label"
assert_contains "$t1_body" "<!-- loom:version-bump-failing -->" "T1: body includes fixed dedupe marker"
assert_contains "$t1_body" "https://github.com/owner/repo/actions/runs/500" "T1: body includes run URL"
assert_contains "$t1_body" "push" "T1: body includes triggering event"
assert_contains "$t1_body" "ERROR: the publisher refused the bump: HTTP 403 denied (not_version_only) request_id=req-42" \
    "T1: body includes the last ERROR: line (timestamp stripped)"
assert_not_contains "$t1_body" "ERROR: earlier transient error" "T1: uses the last ERROR: line, not an earlier one"
assert_not_contains "$t1_body" "2026-11-30T23:07:12" "T1: strips leading GitHub Actions UTC timestamp"

echo ""

# ---------------------------------------------------------------------------
# T2: Open marker issue exists -> one-line comment only, no duplicate issue
# ---------------------------------------------------------------------------
echo "T2: open marker issue exists -> comments once, no second issue"
setup_case t2
cat >"$CASE_DIR/issues_page1.json" <<'JSON'
[
  {
    "number": 42,
    "title": "Human-edited title for bump outage",
    "labels": [{"name": "loom:operator"}],
    "body": "Tracking bump outage.\n\n<!-- loom:version-bump-failing -->\n"
  }
]
JSON
rc=0; out="$(run_script push 501 2>&1)" || rc=$?
assert_eq 0 "$rc" "T2: exits 0"
assert_contains "$out" "Commented on existing failure tracking issue #42" "T2: logs commented issue number"
assert_eq 0 "$(wc -l <"$CASE_DIR/created_issues.jsonl" | tr -d ' ')" "T2: does NOT create a second issue"
assert_eq 1 "$(wc -l <"$CASE_DIR/comments.jsonl" | tr -d ' ')" "T2: posts exactly one comment"
t2_issue="$(jq -r '.issue' "$CASE_DIR/comments.jsonl")"
t2_body="$(jq -r '.body' "$CASE_DIR/comments.jsonl")"
assert_eq "42" "$t2_issue" "T2: comments on existing issue #42 (even after rename/relabel)"
assert_eq 1 "$(printf '%s\n' "$t2_body" | wc -l | tr -d ' ')" "T2: comment is a single line"
assert_contains "$t2_body" "https://github.com/owner/repo/actions/runs/501" "T2: comment includes run URL"
assert_contains "$t2_body" "ERROR: the publisher refused the bump: HTTP 403 denied (not_version_only) request_id=req-42" \
    "T2: comment includes last ERROR: line"

echo ""

# ---------------------------------------------------------------------------
# T3: Open PR mentioning marker is ignored -> still opens a real issue
# ---------------------------------------------------------------------------
echo "T3: open PR mentioning marker is ignored"
setup_case t3
cat >"$CASE_DIR/issues_page1.json" <<'JSON'
[
  {
    "number": 16321,
    "title": "ci: add version bump failure notification",
    "pull_request": {"url": "https://api.github.com/repos/owner/repo/pulls/16321"},
    "body": "Uses marker <!-- loom:version-bump-failing --> to dedupe."
  }
]
JSON
rc=0; run_script push 502 >/dev/null 2>&1 || rc=$?
assert_eq 0 "$rc" "T3: exits 0"
assert_eq 1 "$(wc -l <"$CASE_DIR/created_issues.jsonl" | tr -d ' ')" "T3: opens an issue instead of matching the PR"
assert_eq 0 "$(wc -l <"$CASE_DIR/comments.jsonl" | tr -d ' ')" "T3: does not comment on the PR"

echo ""

# ---------------------------------------------------------------------------
# T4: Closed marker issue (only state=open queried) allows a fresh issue
# ---------------------------------------------------------------------------
echo "T4: closed marker issue allows a fresh issue (queries state=open via GET)"
setup_case t4
cat >"$CASE_DIR/issues_page1.json" <<'JSON'
[
  {
    "number": 17,
    "title": "Unrelated open issue",
    "body": "Nothing to do with version bumps."
  }
]
JSON
rc=0; run_script push 503 >/dev/null 2>&1 || rc=$?
assert_eq 0 "$rc" "T4: exits 0"
assert_eq 1 "$(wc -l <"$CASE_DIR/created_issues.jsonl" | tr -d ' ')" "T4: creates a fresh issue when no open marker issue exists"
t4_get_line="$(grep '^API GET repos/owner/repo/issues' "$CASE_DIR/calls.log" || true)"
assert_contains "$t4_get_line" "state=open" "T4: explicitly filters to state=open"
assert_contains "$t4_get_line" "paginate=1" "T4: paginates open issues lookup"

echo ""

# ---------------------------------------------------------------------------
# T5: Schedule failure notifies
# ---------------------------------------------------------------------------
echo "T5: schedule failure notifies"
setup_case t5
rc=0; run_script schedule 504 >/dev/null 2>&1 || rc=$?
assert_eq 0 "$rc" "T5: exits 0"
assert_eq 1 "$(wc -l <"$CASE_DIR/created_issues.jsonl" | tr -d ' ')" "T5: creates one issue on schedule failure"
t5_body="$(jq -r '.body' "$CASE_DIR/created_issues.jsonl")"
assert_contains "$t5_body" "schedule" "T5: body records schedule event"
assert_contains "$t5_body" "https://github.com/owner/repo/actions/runs/504" "T5: body includes run URL"

echo ""

# ---------------------------------------------------------------------------
# T6: Paginated GET /issues finds open marker issue on page 2
# ---------------------------------------------------------------------------
echo "T6: paginated open issues finds marker on page 2"
setup_case t6
cat >"$CASE_DIR/issues_page1.json" <<'JSON'
[
  {"number": 1, "title": "Unrelated 1", "body": "unrelated"}
]
JSON
cat >"$CASE_DIR/issues_page2.json" <<'JSON'
[
  {"number": 99, "title": "Version Bump on Merge is failing", "body": "<!-- loom:version-bump-failing -->"}
]
JSON
rc=0; run_script push 505 >/dev/null 2>&1 || rc=$?
assert_eq 0 "$rc" "T6: exits 0"
assert_eq 0 "$(wc -l <"$CASE_DIR/created_issues.jsonl" | tr -d ' ')" "T6: no duplicate created"
assert_eq 1 "$(wc -l <"$CASE_DIR/comments.jsonl" | tr -d ' ')" "T6: comments on page-2 issue"
assert_eq "99" "$(jq -r '.issue' "$CASE_DIR/comments.jsonl")" "T6: targeted issue #99 from page 2"

echo ""

# ---------------------------------------------------------------------------
# T7: Gate failure with reason= (no ERROR: line)
# ---------------------------------------------------------------------------
echo "T7: gate failure without ERROR: line falls back to reason="
setup_case t7
cat >"$CASE_DIR/jobs.json" <<'JSON'
{
  "jobs": [
    {"id": 2001, "name": "Compute the version bump (at most once per release interval)", "conclusion": "failure", "html_url": "https://github.com/owner/repo/actions/runs/506/job/2001"}
  ]
}
JSON
cat >"$CASE_DIR/job_2001.log" <<'LOG'
2026-12-01T01:00:00.0000000Z decision=error
2026-12-01T01:00:00.0000000Z reason=RELEASE_MIN_INTERVAL 'bogus' is not a non-negative integer number of seconds
LOG
rc=0; run_script push 506 >/dev/null 2>&1 || rc=$?
assert_eq 0 "$rc" "T7: exits 0"
t7_body="$(jq -r '.body' "$CASE_DIR/created_issues.jsonl")"
assert_contains "$t7_body" "reason=RELEASE_MIN_INTERVAL 'bogus' is not a non-negative integer number of seconds" \
    "T7: falls back to gate reason= line when no ERROR: line exists"

echo ""

# ---------------------------------------------------------------------------
# T8: Log fetch failure does not block opening the notification issue
# ---------------------------------------------------------------------------
echo "T8: log fetch failure is best-effort"
setup_case t8
touch "$CASE_DIR/job_1002.fail"
rc=0; run_script push 507 >/dev/null 2>&1 || rc=$?
assert_eq 0 "$rc" "T8: exits 0 even when job logs cannot be read"
assert_eq 1 "$(wc -l <"$CASE_DIR/created_issues.jsonl" | tr -d ' ')" "T8: still opens tracking issue"
t8_body="$(jq -r '.body' "$CASE_DIR/created_issues.jsonl")"
assert_contains "$t8_body" "https://github.com/owner/repo/actions/runs/507" "T8: still includes run URL"

echo ""

# ---------------------------------------------------------------------------
# T8b/T8c: log containing ESC bytes (gh refuses without the flag); old gh fallback
# ---------------------------------------------------------------------------
echo "T8b: escape-bearing log still yields the ERROR line, ANSI stripped"
setup_case t8b
printf '2026-11-30T23:07:12.4567890Z \033[31;1mERROR: the publisher refused the bump: HTTP 403\033[0m\n' >"$CASE_DIR/job_1002.log"
rc=0; run_script push 508 >/dev/null 2>&1 || rc=$?
assert_eq 0 "$rc" "T8b: exits 0"
t8b_body="$(jq -r '.body' "$CASE_DIR/created_issues.jsonl")"
assert_contains "$t8b_body" "ERROR: the publisher refused the bump: HTTP 403" "T8b: error line reaches the issue body"
assert_eq 0 "$(printf '%s' "$t8b_body" | grep -ac $'\033' || true)" "T8b: body has no raw ESC"

echo "T8c: old gh without the flag degrades safely (issue still filed)"
setup_case t8c
touch "$CASE_DIR/old_gh"
rc=0; run_script push 509 >/dev/null 2>&1 || rc=$?
assert_eq 0 "$rc" "T8c: exits 0"
assert_eq 1 "$(wc -l <"$CASE_DIR/created_issues.jsonl" | tr -d ' ')" "T8c: still opens tracking issue"

echo ""

# ---------------------------------------------------------------------------
# T9: Multiple open marker issues -> comments on first (oldest) only
# ---------------------------------------------------------------------------
echo "T9: multiple open marker issues -> comments on oldest only"
setup_case t9
cat >"$CASE_DIR/issues_page1.json" <<'JSON'
[
  {"number": 10, "title": "First", "body": "<!-- loom:version-bump-failing -->"},
  {"number": 20, "title": "Second", "body": "<!-- loom:version-bump-failing -->"}
]
JSON
rc=0; run_script push 508 >/dev/null 2>&1 || rc=$?
assert_eq 0 "$rc" "T9: exits 0"
assert_eq 0 "$(wc -l <"$CASE_DIR/created_issues.jsonl" | tr -d ' ')" "T9: creates zero issues"
assert_eq 1 "$(wc -l <"$CASE_DIR/comments.jsonl" | tr -d ' ')" "T9: posts exactly one comment"
assert_eq "10" "$(jq -r '.issue' "$CASE_DIR/comments.jsonl")" "T9: comments on oldest issue #10"

echo ""

# ---------------------------------------------------------------------------
# T10: Missing required env fails closed with zero API calls
# ---------------------------------------------------------------------------
echo "T10: missing required env fails closed"
setup_case t10
rc=0
PATH="$FAKE_BIN:$PATH" FAKE_GH_DIR="$CASE_DIR" GITHUB_REPOSITORY="" GITHUB_RUN_ID="509" \
    bash "$SCRIPT" >/dev/null 2>&1 || rc=$?
assert_eq 2 "$rc" "T10: missing GITHUB_REPOSITORY exits 2"
assert_eq 0 "$(wc -l <"$CASE_DIR/calls.log" | tr -d ' ')" "T10: zero API calls on missing GITHUB_REPOSITORY"

rc=0
PATH="$FAKE_BIN:$PATH" FAKE_GH_DIR="$CASE_DIR" GITHUB_REPOSITORY="owner/repo" GITHUB_RUN_ID="" \
    bash "$SCRIPT" >/dev/null 2>&1 || rc=$?
assert_eq 2 "$rc" "T10: missing GITHUB_RUN_ID exits 2"
assert_eq 0 "$(wc -l <"$CASE_DIR/calls.log" | tr -d ' ')" "T10: zero API calls on missing GITHUB_RUN_ID"

echo ""
echo "Tests run: $TESTS_RUN, Passed: $TESTS_PASSED, Failed: $TESTS_FAILED"
if [[ "$TESTS_FAILED" -gt 0 ]]; then
    exit 1
fi
