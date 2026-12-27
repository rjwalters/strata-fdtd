#!/usr/bin/env bash
# test-hermit-backlog-candidates.sh - Offline unit and prompt-contract tests
# for Hermit Backlog-Pruning Mode (issue #17266).
#
# Hermetic: runs completely offline with fixture JSON files and stub binaries
# under mktemp -d; works in both source-tree (defaults/) and installed-repo
# (.loom/ / .claude/) layouts.
#
# Usage:
#   bash defaults/scripts/tests/test-hermit-backlog-candidates.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CANDIDATES_SCRIPT="$SCRIPT_DIR/../hermit-backlog-candidates.sh"

# shellcheck source=lib/assert.sh
source "$SCRIPT_DIR/lib/assert.sh"

if [[ ! -x "$CANDIDATES_SCRIPT" ]]; then
    echo -e "${RED}FAIL${NC}: helper script not found or not executable: $CANDIDATES_SCRIPT" >&2
    exit 1
fi

if ! command -v jq >/dev/null 2>&1; then
    echo -e "${RED}FAIL${NC}: jq is required to run test-hermit-backlog-candidates.sh" >&2
    exit 1
fi

# Resolve role prompts with source-tree -> installed-repo fallback (#6194/#6241).
if [[ -f "$REPO_ROOT/defaults/.claude/commands/loom/hermit.md" ]]; then
    HERMIT_MD="$REPO_ROOT/defaults/.claude/commands/loom/hermit.md"
    HERMIT_PATTERNS_MD="$REPO_ROOT/defaults/.claude/commands/loom/hermit-patterns.md"
else
    HERMIT_MD="$REPO_ROOT/.claude/commands/loom/hermit.md"
    HERMIT_PATTERNS_MD="$REPO_ROOT/.claude/commands/loom/hermit-patterns.md"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Helper to invoke the script with clean config env overrides unless caller sets them.
run_helper() {
    local out_file="$TMP_DIR/stdout.txt"
    local err_file="$TMP_DIR/stderr.txt"
    LAST_RC=0
    "$CANDIDATES_SCRIPT" "$@" >"$out_file" 2>"$err_file" || LAST_RC=$?
    LAST_STDOUT="$(cat "$out_file")"
    LAST_STDERR="$(cat "$err_file")"
}

# =============================================================================
echo "Test group 1: Threshold gating (disabled, below threshold, exact boundary)"
# =============================================================================

cat >"$TMP_DIR/small-issues.json" <<'EOF'
[
  {"number": 1, "title": "Real issue 1", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-02T00:00:00Z", "labels": [], "comments": 0, "html_url": "https://github.com/org/repo/issues/1"},
  {"number": 2, "title": "Real issue 2", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-03T00:00:00Z", "labels": [], "comments": 1, "html_url": "https://github.com/org/repo/issues/2"},
  {"number": 3, "title": "PR in /issues feed", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-04T00:00:00Z", "labels": [], "comments": 0, "pull_request": {"url": "https://api.github.com/repos/org/repo/pulls/3"}}
]
EOF
echo '[]' >"$TMP_DIR/empty-prs.json"

HERMIT_BACKLOG_PRUNE_THRESHOLD=0 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/small-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "1" "$LAST_RC" "threshold=0 exits 1 (disabled)"
assert_eq "" "$LAST_STDOUT" "threshold=0 emits nothing on stdout"
assert_contains "$LAST_STDERR" "disabled" "threshold=0 reports disabled status on stderr"

HERMIT_BACKLOG_PRUNE_THRESHOLD=3 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/small-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "1" "$LAST_RC" "open_count (2, excluding PR) < threshold (3) exits 1"
assert_eq "" "$LAST_STDOUT" "below threshold emits nothing on stdout"
assert_contains "$LAST_STDERR" "below threshold" "below threshold reports status on stderr"

HERMIT_BACKLOG_PRUNE_THRESHOLD=2 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/small-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "0" "$LAST_RC" "open_count == threshold (2) exits 0"
assert_eq "2" "$(jq -r '.open_count' <<<"$LAST_STDOUT")" "exact boundary reports open_count=2 (PR excluded)"
assert_eq "2" "$(jq -r '.eligible_count' <<<"$LAST_STDOUT")" "exact boundary reports eligible_count=2"

# =============================================================================
echo ""
echo "Test group 2: Multi-page REST pagination (>100 items) & oldest-updated_at sorting"
# =============================================================================

# Generate 2 concatenated JSON arrays matching `gh api --paginate`:
# Page 1: 98 real issues + 2 PR objects = 100 items.
# Page 2: 5 real issues (including the oldest updated_at of all, #501).
# Total real open issues: 103 (>= default threshold 100).
jq -n '
  [ range(1; 99) | {
      number: .,
      title: ("Issue " + tostring),
      created_at: "2026-01-01T00:00:00Z",
      updated_at: ("2026-06-" + (if . < 10 then "0" + tostring else (if . <= 28 then tostring else "28" end) end) + "T" + (if (. % 24) < 10 then "0" else "" end) + ((. % 24) | tostring) + ":00:00Z"),
      labels: [{"name": "loom:triage"}],
      comments: (. % 5),
      html_url: ("https://github.com/org/repo/issues/" + tostring),
      url: ("https://api.github.com/repos/org/repo/issues/" + tostring)
    } ]
  + [
      {"number": 9001, "title": "PR 1", "pull_request": {"url": "x"}, "updated_at": "2026-01-01T00:00:00Z"},
      {"number": 9002, "title": "PR 2", "pull_request": {"url": "y"}, "updated_at": "2026-01-01T00:00:00Z"}
    ]
' >"$TMP_DIR/multipage-issues.json"
jq -n '
  [
    {"number": 501, "title": "Oldest on page 2", "created_at": "2025-01-01T00:00:00Z", "updated_at": "2025-02-01T00:00:00Z", "labels": [{"name": "bug"}], "comments": 3, "html_url": "https://github.com/org/repo/issues/501", "url": "https://api.github.com/repos/org/repo/issues/501"},
    {"number": 502, "title": "Protected on page 2", "created_at": "2025-01-02T00:00:00Z", "updated_at": "2025-02-02T00:00:00Z", "labels": [{"name": "loom:epic"}], "comments": 0, "html_url": "https://github.com/org/repo/issues/502"},
    {"number": 503, "title": "Mid on page 2", "created_at": "2025-01-03T00:00:00Z", "updated_at": "2025-03-01T00:00:00Z", "labels": [], "comments": 2, "html_url": "https://github.com/org/repo/issues/503"},
    {"number": 504, "title": "Newer on page 2", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-12-01T00:00:00Z", "labels": [], "comments": 0, "html_url": "https://github.com/org/repo/issues/504"},
    {"number": 505, "title": "Newest on page 2", "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-12-31T23:59:59Z", "labels": [], "comments": 7, "html_url": "https://github.com/org/repo/issues/505"}
  ]
' >>"$TMP_DIR/multipage-issues.json"

HERMIT_BACKLOG_PRUNE_THRESHOLD=100 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/multipage-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "0" "$LAST_RC" "multi-page (>100) fixture exits 0"
assert_eq "103" "$(jq -r '.open_count' <<<"$LAST_STDOUT")" "multi-page flattens both pages and excludes PRs (open_count=103)"
assert_eq "1" "$(jq -r '.protected_count' <<<"$LAST_STDOUT")" "multi-page counts protected issue on page 2 (protected_count=1)"
assert_eq "102" "$(jq -r '.eligible_count' <<<"$LAST_STDOUT")" "multi-page eligible_count=102"
assert_eq "100" "$(jq -r '.threshold' <<<"$LAST_STDOUT")" "output JSON includes threshold=100"
assert_eq "propose" "$(jq -r '.mode' <<<"$LAST_STDOUT")" "output JSON includes mode=propose"
assert_eq "5" "$(jq -r '.max_per_pass' <<<"$LAST_STDOUT")" "output JSON includes max_per_pass=5"
assert_eq "501" "$(jq -r '.candidates[0].number' <<<"$LAST_STDOUT")" "oldest-updated_at issue (#501 from page 2) sorts first"
assert_eq "505" "$(jq -r '.candidates[-1].number' <<<"$LAST_STDOUT")" "newest-updated_at issue (#505) sorts last"
assert_eq "true" "$(jq -r '(.candidates | map(.updated_at)) == (.candidates | map(.updated_at) | sort)' <<<"$LAST_STDOUT")" "candidates are monotonically sorted by updated_at"
assert_eq "https://github.com/org/repo/issues/501" "$(jq -r '.candidates[0].url' <<<"$LAST_STDOUT")" "candidate url prefers html_url over API url"
assert_eq "3" "$(jq -r '.candidates[0].comments' <<<"$LAST_STDOUT")" "candidate carries comments count"
assert_eq '["bug"]' "$(jq -c '.candidates[0].labels' <<<"$LAST_STDOUT")" "candidate carries label name strings"
assert_eq "2025-01-01T00:00:00Z" "$(jq -r '.candidates[0].created_at' <<<"$LAST_STDOUT")" "candidate carries created_at"
assert_eq "Oldest on page 2" "$(jq -r '.candidates[0].title' <<<"$LAST_STDOUT")" "candidate carries title"

# =============================================================================
echo ""
echo "Test group 3: All 11 protected labels excluded"
# =============================================================================

cat >"$TMP_DIR/protected-labels.json" <<'EOF'
[
  {"number": 101, "title": "building",       "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:building"}]},
  {"number": 102, "title": "important",      "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:important"}]},
  {"number": 103, "title": "very-important", "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:very-important"}]},
  {"number": 104, "title": "epic",           "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:epic"}]},
  {"number": 105, "title": "epic-phase",     "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:epic-phase"}]},
  {"number": 106, "title": "frozen",         "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:frozen"}]},
  {"number": 107, "title": "operator",       "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:operator"}]},
  {"number": 108, "title": "operator-only",  "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:operator-only"}]},
  {"number": 109, "title": "evaluating",     "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:evaluating"}]},
  {"number": 110, "title": "curating",       "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:curating"}]},
  {"number": 113, "title": "blocked",        "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:blocked"}]},
  {"number": 111, "title": "eligible-1",     "updated_at": "2026-01-02T00:00:00Z", "labels": [{"name": "loom:triage"}]},
  {"number": 112, "title": "eligible-2",     "updated_at": "2026-01-01T00:00:00Z", "labels": []}
]
EOF

HERMIT_BACKLOG_PRUNE_THRESHOLD=5 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/protected-labels.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "0" "$LAST_RC" "protected labels fixture exits 0"
assert_eq "13" "$(jq -r '.open_count' <<<"$LAST_STDOUT")" "open_count=13"
assert_eq "11" "$(jq -r '.protected_count' <<<"$LAST_STDOUT")" "all 11 protected labels counted in protected_count"
assert_eq "2" "$(jq -r '.eligible_count' <<<"$LAST_STDOUT")" "only 2 unprotected issues remain eligible"
assert_eq "[112,111]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "candidates contain only unprotected #112 and #111 sorted by updated_at"

# =============================================================================
echo ""
echo "Test group 4: Open-PR linked exclusion & fail-closed open-PR fetch"
# =============================================================================

cat >"$TMP_DIR/pr-link-issues.json" <<'EOF'
[
  {"number": 201, "title": "Closed by PR body",         "updated_at": "2026-01-01T00:00:00Z", "labels": []},
  {"number": 202, "title": "Fixed by PR body 1",        "updated_at": "2026-01-02T00:00:00Z", "labels": []},
  {"number": 203, "title": "Fixed by PR body 2",        "updated_at": "2026-01-03T00:00:00Z", "labels": []},
  {"number": 204, "title": "Resolved by PR title 1",    "updated_at": "2026-01-04T00:00:00Z", "labels": []},
  {"number": 205, "title": "Resolved by PR title 2",    "updated_at": "2026-01-05T00:00:00Z", "labels": []},
  {"number": 206, "title": "Linked via feature branch", "updated_at": "2026-01-06T00:00:00Z", "labels": []},
  {"number": 207, "title": "Linked via refs array",     "updated_at": "2026-01-07T00:00:00Z", "labels": []},
  {"number": 208, "title": "Mentioned without keyword", "updated_at": "2026-01-08T00:00:00Z", "labels": []}
]
EOF

# Multi-page concatenated PR arrays
cat >"$TMP_DIR/open-prs.json" <<'EOF'
[
  {"number": 10, "title": "Work on feature", "body": "Closes #201\nfixes: #202, #203\nSee #208 for background.", "head": {"ref": "feature/misc"}},
  {"number": 11, "title": "Resolves #204 and #205", "body": "", "head": {"ref": "fix/title"}}
][
  {"number": 12, "title": "Branch linked", "body": "", "head": {"ref": "feature/issue-206"}},
  {"number": 13, "title": "Explicit ref", "body": "", "head": {"ref": "main"}, "closingIssuesReferences": [{"number": 207}]}
]
EOF

HERMIT_BACKLOG_PRUNE_THRESHOLD=5 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/pr-link-issues.json" --prs-file "$TMP_DIR/open-prs.json"
assert_eq "0" "$LAST_RC" "open-PR link fixture exits 0"
assert_eq "7" "$(jq -r '.protected_count' <<<"$LAST_STDOUT")" "all 7 open-PR linked issues excluded"
assert_eq "[208]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "only non-closing mention #208 remains eligible"

# Fail-closed: missing --prs-file
HERMIT_BACKLOG_PRUNE_THRESHOLD=5 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/pr-link-issues.json" --prs-file "$TMP_DIR/does-not-exist.json"
assert_eq "2" "$LAST_RC" "missing --prs-file fails closed with exit 2"
assert_eq "" "$LAST_STDOUT" "missing --prs-file emits no candidates on stdout"
assert_contains "$LAST_STDERR" "fail-closed" "missing --prs-file prints fail-closed diagnostic"

# Fail-closed: malformed --prs-file
printf '{not-valid-json' >"$TMP_DIR/bad-prs.json"
HERMIT_BACKLOG_PRUNE_THRESHOLD=5 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/pr-link-issues.json" --prs-file "$TMP_DIR/bad-prs.json"
assert_eq "2" "$LAST_RC" "malformed --prs-file fails closed with exit 2"
assert_eq "" "$LAST_STDOUT" "malformed --prs-file emits no candidates on stdout"

# Fail-closed: live gh api open-PR fetch returns non-zero
mkdir -p "$TMP_DIR/fail-gh-bin"
cat >"$TMP_DIR/fail-gh-bin/gh" <<'EOF'
#!/usr/bin/env bash
echo "HTTP 503 Service Unavailable" >&2
exit 1
EOF
chmod +x "$TMP_DIR/fail-gh-bin/gh"

PATH="$TMP_DIR/fail-gh-bin:$PATH" \
HERMIT_BACKLOG_PRUNE_THRESHOLD=5 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/pr-link-issues.json" --repo "example-org/sample-repo"
assert_eq "2" "$LAST_RC" "failed live open-PR fetch fails closed with exit 2"
assert_eq "" "$LAST_STDOUT" "failed live open-PR fetch emits nothing on stdout"
assert_contains "$LAST_STDERR" "fail-closed" "failed live open-PR fetch logs fail-closed error"

# =============================================================================
echo ""
echo "Test group 5: Protected-dependency exclusion (Blocked by / Depends on / Requires)"
# =============================================================================

cat >"$TMP_DIR/dep-issues.json" <<'EOF'
[
  {"number": 301, "title": "Important parent",   "updated_at": "2026-01-01T00:00:00Z", "labels": [{"name": "loom:important"}], "body": "Blocked by #310\nDepends on: #311, #312"},
  {"number": 302, "title": "PR-linked parent",   "updated_at": "2026-01-01T00:00:00Z", "labels": [], "body": "**Requires:** #313 and #314\nRequires #notanumber"},
  {"number": 303, "title": "Unprotected issuer", "updated_at": "2026-01-02T00:00:00Z", "labels": [], "body": "Blocked by #315"},
  {"number": 310, "title": "Dep 1 (blocked by)", "updated_at": "2026-01-01T00:00:00Z", "labels": [], "body": "Depends on #316"},
  {"number": 311, "title": "Dep 2 (depends on)", "updated_at": "2026-01-01T00:00:00Z", "labels": [], "body": ""},
  {"number": 312, "title": "Dep 3 (depends on)", "updated_at": "2026-01-01T00:00:00Z", "labels": [], "body": ""},
  {"number": 313, "title": "Dep 4 (requires)",   "updated_at": "2026-01-01T00:00:00Z", "labels": [], "body": ""},
  {"number": 314, "title": "Dep 5 (requires)",   "updated_at": "2026-01-01T00:00:00Z", "labels": [], "body": ""},
  {"number": 315, "title": "Dep of unprotected", "updated_at": "2026-01-03T00:00:00Z", "labels": [], "body": ""},
  {"number": 316, "title": "2-hop transitive",   "updated_at": "2026-01-04T00:00:00Z", "labels": [], "body": ""}
]
EOF
cat >"$TMP_DIR/dep-prs.json" <<'EOF'
[
  {"number": 55, "title": "Fixes #302", "body": "", "head": {"ref": "feature/issue-302"}}
]
EOF

HERMIT_BACKLOG_PRUNE_THRESHOLD=5 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/dep-issues.json" --prs-file "$TMP_DIR/dep-prs.json"
assert_eq "0" "$LAST_RC" "protected-dependency fixture exits 0"
assert_eq "7" "$(jq -r '.protected_count' <<<"$LAST_STDOUT")" "2 directly protected + 5 1-hop deps = 7 protected"
assert_eq "[303,315,316]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "unprotected #303, unprotected-dep #315, and 2-hop #316 remain eligible"

# =============================================================================
echo ""
echo "Test group 6: Config validation, fail-closed mode, daemon & config-resolver fallback"
# =============================================================================

# Invalid mode fails closed to "propose"
HERMIT_BACKLOG_PRUNE_THRESHOLD=2 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=3 \
HERMIT_BACKLOG_PRUNE_MODE=destroy-everything \
    run_helper --issues-file "$TMP_DIR/small-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "0" "$LAST_RC" "invalid mode still runs safely"
assert_eq "propose" "$(jq -r '.mode' <<<"$LAST_STDOUT")" "invalid mode fails closed to 'propose'"
assert_contains "$LAST_STDERR" "failing closed to 'propose'" "invalid mode emits warning on stderr"

# Explicit valid "close" mode
HERMIT_BACKLOG_PRUNE_THRESHOLD=2 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=4 \
HERMIT_BACKLOG_PRUNE_MODE=close \
    run_helper --issues-file "$TMP_DIR/small-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "0" "$LAST_RC" "explicit 'close' mode exits 0"
assert_eq "close" "$(jq -r '.mode' <<<"$LAST_STDOUT")" "explicit 'close' mode preserved in JSON"
assert_eq "4" "$(jq -r '.max_per_pass' <<<"$LAST_STDOUT")" "max_per_pass=4 preserved in JSON"

# Invalid threshold & maxPerPass fall back to safe defaults (100 / 5)
HERMIT_BACKLOG_PRUNE_THRESHOLD=bogus \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=0 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/small-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "1" "$LAST_RC" "invalid threshold defaults to 100 -> 2 < 100 exits 1"
assert_contains "$LAST_STDERR" "defaulting to 100" "invalid threshold warns and defaults to 100"
assert_contains "$LAST_STDERR" "defaulting to 5" "invalid maxPerPass=0 warns and defaults to 5"

# Stub loom-daemon config get resolution
cat >"$TMP_DIR/fake-daemon" <<'EOF'
#!/usr/bin/env bash
# Expects: config get --workspace <dir> <key>
key="${@: -1}"
case "$key" in
    hermit.backlogPrune.threshold)
        echo '{"key":"hermit.backlogPrune.threshold","found":true,"value":2,"tier":"project","source":".loom-project/project.json"}'
        exit 0
        ;;
    hermit.backlogPrune.maxPerPass)
        echo '{"key":"hermit.backlogPrune.maxPerPass","found":true,"value":3,"tier":"project","source":".loom-project/project.json"}'
        exit 0
        ;;
    hermit.backlogPrune.mode)
        echo '{"key":"hermit.backlogPrune.mode","found":false,"value":null,"tier":null,"source":null}'
        exit 1
        ;;
    *)
        exit 2
        ;;
esac
EOF
chmod +x "$TMP_DIR/fake-daemon"

LOOM_DAEMON_BIN="$TMP_DIR/fake-daemon" \
HERMIT_BACKLOG_PRUNE_THRESHOLD="" \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS="" \
HERMIT_BACKLOG_PRUNE_MODE="" \
    run_helper --issues-file "$TMP_DIR/small-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "0" "$LAST_RC" "loom-daemon config get resolves threshold=2, maxPerPass=3, unset mode->propose"
assert_eq "2" "$(jq -r '.threshold' <<<"$LAST_STDOUT")" "daemon config get threshold=2"
assert_eq "3" "$(jq -r '.max_per_pass' <<<"$LAST_STDOUT")" "daemon config get max_per_pass=3"
assert_eq "propose" "$(jq -r '.mode' <<<"$LAST_STDOUT")" "daemon config get exit-1 unset key defaults to propose"

# Fallback to lib/config-resolver.sh when loom-daemon is unavailable
CFG_REPO="$TMP_DIR/cfg-repo"
mkdir -p "$CFG_REPO/.loom" "$TMP_DIR/empty-bin" "$TMP_DIR/no-daemon-bin"
cat >"$CFG_REPO/.loom/config.json" <<'EOF'
{
  "hermit": {
    "backlogPrune": {
      "threshold": 2,
      "maxPerPass": 7,
      "mode": "close"
    }
  }
}
EOF
# Build a minimal PATH directory containing only standard tools + jq (no loom-daemon).
for tool in bash env jq git sed grep cat mktemp rm dirname basename; do
    tpath="$(command -v "$tool" 2>/dev/null || true)"
    if [[ -n "$tpath" ]]; then
        ln -sf "$tpath" "$TMP_DIR/no-daemon-bin/$tool"
    fi
done

env -i \
    PATH="$TMP_DIR/no-daemon-bin" \
    HOME="$TMP_DIR/empty-bin" \
    LOOM_DAEMON_BIN_DIR="$TMP_DIR/empty-bin" \
    LOOM_CONFIG_DEFAULTS_FILE="" \
    LOOM_PROJECT_ROOT="$CFG_REPO" \
    bash "$CANDIDATES_SCRIPT" --issues-file "$TMP_DIR/small-issues.json" --prs-file "$TMP_DIR/empty-prs.json" \
    >"$TMP_DIR/fallback-out.txt" 2>"$TMP_DIR/fallback-err.txt"
FALLBACK_RC=$?
FALLBACK_OUT="$(cat "$TMP_DIR/fallback-out.txt")"
assert_eq "0" "$FALLBACK_RC" "config-resolver.sh fallback succeeds with no loom-daemon"
assert_eq "2" "$(jq -r '.threshold' <<<"$FALLBACK_OUT")" "config-resolver fallback reads threshold=2"
assert_eq "7" "$(jq -r '.max_per_pass' <<<"$FALLBACK_OUT")" "config-resolver fallback reads maxPerPass=7"
assert_eq "close" "$(jq -r '.mode' <<<"$FALLBACK_OUT")" "config-resolver fallback reads mode=close"

# =============================================================================
echo ""
echo "Test group 7: Live REST path parses origin remote without GraphQL"
# =============================================================================

LIVE_REPO="$TMP_DIR/live-repo"
mkdir -p "$LIVE_REPO" "$TMP_DIR/live-gh-bin"
git -C "$LIVE_REPO" init -q
git -C "$LIVE_REPO" remote add origin "git@github.com:example-org/sample-repo.git"

GH_LOG="$TMP_DIR/gh-calls.log"
: >"$GH_LOG"
cat >"$TMP_DIR/live-gh-bin/gh" <<EOF
#!/usr/bin/env bash
echo "\$*" >> "$GH_LOG"
case "\$*" in
    *"graphql"*|*"repo view"*)
        echo "ERROR: GraphQL forbidden" >&2
        exit 99
        ;;
    "api --paginate repos/example-org/sample-repo/issues?state=open&per_page=100")
        cat "$TMP_DIR/small-issues.json"
        exit 0
        ;;
    "api --paginate repos/example-org/sample-repo/pulls?state=open&per_page=100")
        echo '[{"number": 9, "title": "Closes #1", "body": "", "head": {"ref": "fix/1"}}]'
        exit 0
        ;;
    *)
        echo "Unexpected gh invocation: \$*" >&2
        exit 98
        ;;
esac
EOF
chmod +x "$TMP_DIR/live-gh-bin/gh"

PATH="$TMP_DIR/live-gh-bin:$PATH" \
LOOM_PROJECT_ROOT="$LIVE_REPO" \
HERMIT_BACKLOG_PRUNE_THRESHOLD=2 \
HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 \
HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper
assert_eq "0" "$LAST_RC" "live REST path succeeds via git remote parsing"
assert_eq "[2]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "live REST path excludes PR-linked #1 and emits #2"
assert_not_contains "$(cat "$GH_LOG")" "graphql" "live REST path makes zero GraphQL calls"
assert_not_contains "$(cat "$GH_LOG")" "repo view" "live REST path never invokes gh repo view"

# =============================================================================
echo ""
echo "Test group 8: Prompt-contract checks (hermit.md & hermit-patterns.md)"
# =============================================================================

if [[ -f "$HERMIT_MD" ]]; then
    pass "hermit.md found at $HERMIT_MD"
    assert_doc_contains "$HERMIT_MD" "hermit-backlog-candidates.sh" "hermit.md invokes hermit-backlog-candidates.sh"
    assert_doc_contains "$HERMIT_MD" "Backlog-Pruning Mode" "hermit.md documents Backlog-Pruning Mode"
    assert_doc_contains "$HERMIT_MD" "bypassing Backlog-Pruning Mode" "hermit.md documents explicit operator bypass"
    assert_doc_contains "$HERMIT_MD" '"propose"' "hermit.md defaults to propose mode"
    assert_doc_contains "$HERMIT_MD" "<!-- loom:hermit-prune-candidate -->" "hermit.md documents idempotency marker"
    assert_doc_contains "$HERMIT_MD" 'gh issue close' "hermit.md documents opt-in close command"
    for prot_label in loom:building loom:important loom:very-important loom:epic loom:epic-phase loom:frozen loom:operator loom:evaluating loom:curating loom:blocked; do
        assert_doc_contains "$HERMIT_MD" "$prot_label" "hermit.md names protected label $prot_label"
    done
    # Ensure retired alias is never placed on a --label / --add-label / --remove-label line
    if grep -E '(add-label|remove-label|--label).*loom:operator-only|loom:operator-only.*(add-label|remove-label|--label)' "$HERMIT_MD" >/dev/null 2>&1; then
        fail "hermit.md must not put retired loom:operator-only on a --label line"
    else
        pass "hermit.md keeps retired loom:operator-only off --label lines"
    fi
else
    fail "hermit.md missing at $HERMIT_MD"
fi

if [[ -f "$HERMIT_PATTERNS_MD" ]]; then
    pass "hermit-patterns.md found at $HERMIT_PATTERNS_MD"
    assert_doc_contains "$HERMIT_PATTERNS_MD" "## Backlog-Pruning Mode" "hermit-patterns.md has Backlog-Pruning Mode section"
    assert_doc_contains "$HERMIT_PATTERNS_MD" "hermit.backlogPrune.threshold" "hermit-patterns.md documents threshold config key"
    assert_doc_contains "$HERMIT_PATTERNS_MD" "hermit.backlogPrune.maxPerPass" "hermit-patterns.md documents maxPerPass config key"
    assert_doc_contains "$HERMIT_PATTERNS_MD" "hermit.backlogPrune.mode" "hermit-patterns.md documents mode config key"
    assert_doc_contains "$HERMIT_PATTERNS_MD" "<!-- loom:hermit-prune-candidate -->" "hermit-patterns.md documents prune candidate marker"
    assert_doc_contains "$HERMIT_PATTERNS_MD" "loom-daemon forge check-open-pr" "hermit-patterns.md documents live open-PR pre-close recheck"
    # shellcheck disable=SC2016
    assert_doc_contains "$HERMIT_PATTERNS_MD" 'gh issue close "$N" --reason "not planned"' "hermit-patterns.md documents close reason"
    if grep -E '(add-label|remove-label|--label).*loom:operator-only|loom:operator-only.*(add-label|remove-label|--label)' "$HERMIT_PATTERNS_MD" >/dev/null 2>&1; then
        fail "hermit-patterns.md must not put retired loom:operator-only on a --label line"
    else
        pass "hermit-patterns.md keeps retired loom:operator-only off --label lines"
    fi
else
    fail "hermit-patterns.md missing at $HERMIT_PATTERNS_MD"
fi

echo ""
echo "Test group 9: Qualified references in dependencies and PR closing lists"

jq -n '[range(21; 34) | {number: .}] + [{
    number: 40, labels: ["loom:blocked"],
    body: "Depends on #21, owner/sample-repo#22, example-org/SAMPLE-Repo#23 and #24\nBlocked by: example-org/sample-repo#25"
}]' >"$TMP_DIR/qualified-issues.json"
cat >"$TMP_DIR/qualified-prs.json" <<'EOF'
[{
    "title": "Fixes owner/sample-repo#26, #27 and example-org/SAMPLE-REPO#28",
    "body": "Closes example-org/Sample-Repo#29, example-org/different-repo#30, and #31. See example-org/sample-repo#32 and owner/fixes#33."
}]
EOF

HERMIT_BACKLOG_PRUNE_THRESHOLD=1 HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --repo Example-Org/sample-repo --issues-file "$TMP_DIR/qualified-issues.json" --prs-file "$TMP_DIR/qualified-prs.json"
assert_eq "[22,26,30,32,33]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "only foreign references and non-closing mentions remain eligible"

LOOM_PROJECT_ROOT="$LIVE_REPO" \
HERMIT_BACKLOG_PRUNE_THRESHOLD=1 HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/qualified-issues.json" --prs-file "$TMP_DIR/qualified-prs.json"
assert_eq "[22,26,30,32,33]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "origin identifies local qualified refs when --repo is omitted"

# Structured references: gh's shape, plus the number-only shapes.
cat >"$TMP_DIR/structured-prs.json" <<'EOF'
[
  {"closingIssuesReferences": [
    {"number": 21, "repository": {"name": "sample-repo", "owner": {"login": "owner"}}},
    {"number": 22, "repository": {"name": "different-repo", "owner": {"login": "example-org"}}},
    {"number": 23, "repository": {"name": "SAMPLE-Repo", "owner": {"login": "Example-Org"}}},
    {"number": 24},
    25
  ]},
  {"closing_issues_references": [
    {"number": 26, "repository": {"name": "sample-repo", "owner": {"login": "owner"}}},
    {"number": 27, "repository": {"name": "sample-repo", "owner": {"login": "example-org"}}}
  ]}
]
EOF
jq -n '[range(21; 28) | {number: .}]' >"$TMP_DIR/structured-issues.json"
HERMIT_BACKLOG_PRUNE_THRESHOLD=1 HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --repo example-org/sample-repo --issues-file "$TMP_DIR/structured-issues.json" --prs-file "$TMP_DIR/structured-prs.json"
assert_eq "[21,22,26]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "structured closing references to another repository do not protect local issues"

echo ""
echo "Test group 10: Only a trusted author's leading digest marker excludes an issue"

# shellcheck source=lib/trust-stub.sh
source "$SCRIPT_DIR/lib/trust-stub.sh"
loom_trust_stub "$TMP_DIR"
cat >"$TMP_DIR/digest-issues.json" <<'EOF'
[
  {"number": 51, "body": "<!-- champion:merge-risk-hold-digest -->\nBlocked by #55", "user": {"login": "loom-fleet-dispatch[bot]", "type": "Bot"}, "author_association": "CONTRIBUTOR"},
  {"number": 52, "body": "<!-- champion:merge-risk-hold-digest -->", "user": {"login": "outsider"}, "author_association": "CONTRIBUTOR"},
  {"number": 53, "body": "Example:\n<!-- champion:merge-risk-hold-digest -->", "user": {"login": "maintainer"}, "author_association": "MEMBER"},
  {"number": 54, "body": "<!-- champion:merge-risk-hold-digest-old -->", "user": {"login": "maintainer"}, "author_association": "MEMBER"},
  {"number": 55}
]
EOF
HERMIT_BACKLOG_PRUNE_THRESHOLD=1 HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 HERMIT_BACKLOG_PRUNE_MODE=close \
    run_helper --issues-file "$TMP_DIR/digest-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "[52,53,54,55]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "the trusted digest alone is protected, including when it quotes a blocker"

LOOM_TEST_NO_TRUST_VERB=1 \
HERMIT_BACKLOG_PRUNE_THRESHOLD=1 HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/digest-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
assert_eq "[51,52,53,54,55]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "no digest marker is trusted when the author filter is unavailable"

# The daemon reads its trust policy from its working directory. This stand-in
# does the same, and is named by a path relative to a caller outside the project.
TRUST_REPO="$TMP_DIR/trust-repo"
mkdir -p "$TRUST_REPO/.loom" "$TMP_DIR/outside/bin"
echo '{"forge": {"trustedCommenters": ["outsider"]}}' >"$TRUST_REPO/.loom/config.json"
cat >"$TMP_DIR/outside/bin/loom-daemon" <<'EOF'
#!/usr/bin/env bash
[[ "$*" == "forge trusted-comments" ]] || exit 2
trusted="$(jq -c '.forge.trustedCommenters' .loom/config.json 2>/dev/null)" || trusted='[]'
exec jq -c --argjson trusted "${trusted:-[]}" 'map(select(.user.login | IN($trusted[])))'
EOF
chmod +x "$TMP_DIR/outside/bin/loom-daemon"
pushd "$TMP_DIR/outside" >/dev/null || exit 1
LOOM_DAEMON_BIN="bin/loom-daemon" LOOM_PROJECT_ROOT="$TRUST_REPO" \
HERMIT_BACKLOG_PRUNE_THRESHOLD=1 HERMIT_BACKLOG_PRUNE_MAX_PER_PASS=5 HERMIT_BACKLOG_PRUNE_MODE=propose \
    run_helper --issues-file "$TMP_DIR/digest-issues.json" --prs-file "$TMP_DIR/empty-prs.json"
popd >/dev/null || exit 1
assert_eq "[51,53,54,55]" "$(jq -c '[.candidates[].number]' <<<"$LAST_STDOUT")" "a caller outside the project uses the selected project's trusted commenters"

echo ""
echo "========================================"
echo "Tests run: $TESTS_RUN | Passed: $TESTS_PASSED | Failed: $TESTS_FAILED"
echo "========================================"

if (( TESTS_FAILED > 0 )); then
    exit 1
fi
exit 0
