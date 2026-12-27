#!/usr/bin/env bash
# test-jq-reserved-word-args.sh - Static repo-wide regression guard for #8293:
# jq 1.6 rejects a bare `$<keyword>` variable reference (e.g. `$label`,
# `$end`) even when bound via `--arg`/`--argjson` for that exact name, though
# newer jq (1.7+) accepts it. Renaming the internal jq variable (the output
# JSON field name is unaffected) fixes it. This test needs no jq 1.6 binary
# on PATH -- it is a plain `git grep` over tracked `*.sh`, `*.yml` and
# `*.yaml` files for the `--arg(json)? <jq-keyword>` shape. The YAML pathspecs
# are #16382: an inline `jq` inside a workflow `run:` block is the same
# binding, and the original `*.sh`-only pathspec missed one in ci-daily.yml.
#
# Four parts:
#   1. The guard run for real against this repo's own tracked tree -> must
#      find zero matches (that's the actual regression check).
#   2. The guard's pattern is exercised against a throwaway fixture to
#      confirm it has no false positives against near-miss names
#      (`--arg endpoint`, `--arg label_name`), shell or YAML, nor against
#      prose in `*.md` (which is why `*.md` is NOT in the pathspec).
#   3. The pattern DOES fire against a deliberately reintroduced `--arg end`.
#   4. The pattern fires on the same violation inside a `.yml` / `.yaml`
#      workflow file, which the old `*.sh`-only pathspec was blind to.
#
# Usage:
#   ./defaults/scripts/tests/test-jq-reserved-word-args.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null || true)"

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

pass() { TESTS_RUN=$((TESTS_RUN + 1)); TESTS_PASSED=$((TESTS_PASSED + 1)); echo -e "  ${GREEN}PASS${NC}: $1"; }
fail() { TESTS_RUN=$((TESTS_RUN + 1)); TESTS_FAILED=$((TESTS_FAILED + 1)); echo -e "  ${RED}FAIL${NC}: $1"; [[ -n "${2:-}" ]] && echo "    $2"; }

if [[ -z "$REPO_ROOT" ]]; then
    echo "ERROR: not inside a git repository" >&2
    exit 1
fi
if ! command -v jq >/dev/null 2>&1; then
    echo "jq not found on PATH -- skipping test-jq-reserved-word-args.sh (grep-only guard, but jq is used to keep this consistent with the other suites)"
fi

# The reserved-word list independently confirmed against a real jq-1.6
# binary (see issue #8293): `if then elif else end as def reduce foreach try
# catch import include label and or` fail as a bare `$name` reference on jq
# 1.6; `not __loc__ null true false` do not, so they are excluded.
#
# NOTE: this uses `git grep -P` (PCRE), not `-E` (POSIX ERE) as originally
# sketched in the issue body -- this repo's git grep -E does not support the
# `\b` word-boundary escape (it is silently inert, causing both false
# negatives on genuine hits and false "no false positives" on near-misses
# for the wrong reason -- verified empirically while writing this test). `-P`
# implements `\b` correctly and is available wherever the PCRE2 backend is
# compiled in (confirmed present in this repo's git build; the same is true
# for GitHub's ubuntu-latest runners).
KWRE='(if|then|elif|else|end|as|def|reduce|foreach|try|catch|import|include|label|and|or)'

# Pathspec: shell scripts, plus the YAML that carries the same inline
# `jq ... --arg` bindings inside workflow `run:` blocks (#16382). NOT `*.md`:
# prose may legitimately say "jq --argjson and" (WORK_LOG.md does), which is
# a false positive, not a binding.
PATHSPEC=('*.sh' '*.yml' '*.yaml')

# guard_grep <repo-dir> <pathspec...> -- the guard's own grep, so every test
# below runs the identical pattern.
guard_grep() {
    local dir="$1"; shift
    (cd "$dir" && git grep -noP -- "--arg(json)? +${KWRE}\b" -- "$@" 2>/dev/null || true)
}

# --- Test 1: the real repo tree has zero matches ----------------------------
echo "Test 1: the guard finds zero --arg(json) <jq-keyword> bindings in the live tree"
# This file's own path is excluded: its comments/echo text and fixture
# heredocs below deliberately spell out the exact violation shape (as
# documentation and as Test 2/3/4 fixtures), which would otherwise
# self-match once this file itself is tracked -- confirmed the hard way
# while writing this test.
SELF_PATH="defaults/scripts/tests/$(basename "$0")"
matches="$(guard_grep "$REPO_ROOT" "${PATHSPEC[@]}" | grep -v '\.loom/worktrees/' | grep -vF "$SELF_PATH:" || true)"
if [[ -z "$matches" ]]; then
    pass "no reserved-word --arg/--argjson bindings found"
else
    fail "no reserved-word --arg/--argjson bindings found" "$matches"
fi

# --- Test 2: the pattern has no false positives on near-miss names ---------
echo "Test 2: the pattern does not false-positive on near-miss names or *.md prose"
fixture_repo="$(mktemp -d)"
trap 'rm -rf "$fixture_repo"' EXIT
(cd "$fixture_repo" && git init -q)
cat > "$fixture_repo/clean.sh" <<'EOF'
#!/usr/bin/env bash
jq -n --arg endpoint "$ENDPOINT" '{endpoint:$endpoint}'
jq -n --arg label_name "$LABEL" '{label_name:$label_name}'
jq -n --argjson reasoning "$FLAG" '{reasoning:$reasoning}'
jq -n --arg claim_label "$LABEL" '{label:$claim_label}'
EOF
cat > "$fixture_repo/clean.yml" <<'EOF'
name: fixture
jobs:
  report:
    runs-on: ubuntu-latest
    steps:
      - run: |
          jq -n --arg tracking_label "$TRACKING_LABEL" --arg how "$how" '{labels: [$tracking_label], body: $how}'
          jq -n --arg label_name "$LABEL" '{label_name: $label_name}'
EOF
# Prose, not a binding -- the real WORK_LOG.md says exactly this, and it is
# why *.md stays out of the pathspec.
cat > "$fixture_repo/WORK_LOG.md" <<'EOF'
- **Issue #1**: passes each tier as one jq --argjson and dies
EOF
(cd "$fixture_repo" && git add clean.sh clean.yml WORK_LOG.md)
clean_matches="$(guard_grep "$fixture_repo" "${PATHSPEC[@]}")"
# The prose line DOES carry the guard's shape; prove that, so the pass below
# is the pathspec excluding *.md and not the fixture happening to miss it.
md_matches="$(guard_grep "$fixture_repo" '*.md')"
if [[ -z "$clean_matches" ]] && grep -q 'WORK_LOG\.md:.*--argjson and' <<<"$md_matches"; then
    pass "near-miss names (endpoint, label_name, reasoning, claim_label) in shell and YAML are not flagged, and WORK_LOG.md prose is out of the pathspec"
else
    fail "near-miss names and *.md prose are not flagged" "matches: ${clean_matches:-<none>}; *.md shape check: ${md_matches:-<none>}"
fi

# --- Test 3: the pattern fires on a deliberately reintroduced violation ----
echo "Test 3: the pattern fires on a deliberately reintroduced --arg end/--argjson label"
cat > "$fixture_repo/dirty.sh" <<'EOF'
#!/usr/bin/env bash
jq -n --arg end "$END" '$end'
jq -n --argjson label "$LABEL" '$label'
EOF
(cd "$fixture_repo" && git add dirty.sh)
dirty_matches="$(guard_grep "$fixture_repo" "${PATHSPEC[@]}")"
if grep -q 'dirty.sh:.*--arg end' <<<"$dirty_matches" && grep -q 'dirty.sh:.*--argjson label' <<<"$dirty_matches"; then
    pass "reintroduced --arg end and --argjson label are both caught"
else
    fail "reintroduced --arg end and --argjson label are both caught" "$dirty_matches"
fi

# --- Test 4: the YAML twin is caught too, which '*.sh' alone never was -----
echo "Test 4: the pattern fires on a violating --arg label inside a .yml workflow file"
# The exact shape #16382 found live in ci-daily.yml: inline jq in a `run:`
# block, where only the binding NAME collides with a jq keyword (the JSON
# field `labels` is fine and stays as-is).
cat > "$fixture_repo/dirty.yml" <<'EOF'
name: fixture
jobs:
  report:
    runs-on: ubuntu-latest
    steps:
      - run: |
          jq -n --arg t "$TITLE" --arg label "$TRACKING_LABEL" '{title: $t, labels: [$label]}'
EOF
cat > "$fixture_repo/dirty.yaml" <<'EOF'
name: fixture
jobs:
  report:
    runs-on: ubuntu-latest
    steps:
      - run: |
          jq -n --argjson end "$END" '{end: $end}'
EOF
(cd "$fixture_repo" && git add dirty.yml dirty.yaml)
yaml_matches="$(guard_grep "$fixture_repo" "${PATHSPEC[@]}")"
sh_only_matches="$(guard_grep "$fixture_repo" '*.sh')"
if grep -q 'dirty\.yml:.*--arg label' <<<"$yaml_matches" \
   && grep -q 'dirty\.yaml:.*--argjson end' <<<"$yaml_matches" \
   && grep -q 'dirty\.sh:' <<<"$sh_only_matches" \
   && ! grep -qE 'dirty\.ya?ml:' <<<"$sh_only_matches"; then
    pass "reintroduced --arg label in dirty.yml and --argjson end in dirty.yaml are caught; the old '*.sh'-only pathspec saw dirty.sh but neither YAML file"
else
    fail "YAML twin is caught by the widened pathspec but not the '*.sh'-only one" "widened: ${yaml_matches:-<none>}; sh-only: ${sh_only_matches:-<none>}"
fi
rm -rf "$fixture_repo"
trap - EXIT

# --- Summary -----------------------------------------------------------------
echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "${RED}$TESTS_FAILED test(s) failed${NC}"
    exit 1
fi
echo -e "${GREEN}All tests passed${NC}"
exit 0
