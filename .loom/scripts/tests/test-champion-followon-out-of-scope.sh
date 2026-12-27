#!/usr/bin/env bash
# Exercise the shipped post-merge filing block against an isolated forge stub.
# Only a finding prepared for this PR can reach intake (#11761, #16570).
set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$SCRIPTS_DIR/../../.claude/commands/loom"
else
    PROMPT_DIR="$SCRIPTS_DIR/../.claude/commands/loom"
fi
source "$TEST_DIR/lib/assert.sh"

workspace=$(mktemp -d) || exit 1
trap 'rm -rf "$workspace"' EXIT
mkdir -p "$workspace/.loom/scripts"
awk '/^### Step 5\.5:/ { step=1; next } step && /^```bash$/ { block=1; next }
     block && /^```$/ { exit } block { print }' \
    "$PROMPT_DIR/champion-pr-merge.md" > "$workspace/file.sh"
[[ -s "$workspace/file.sh" ]] || { echo "Missing Step 5.5 filing block"; exit 1; }
step=$(awk '/^### Step 5\.5:/ { step=1 } step && /^## PR Rejection/ { exit } step { print }' \
    "$PROMPT_DIR/champion-pr-merge.md")
assert_contains "$step" 'pulls/<number>/comments" --paginate' "Step 5.5 reads every page of inline review notes"

cat > "$workspace/.loom/scripts/create-issue.sh" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "$@" > created
[ "${FAIL_CREATE:-0}" = 0 ] || exit 1
echo https://forge.example/loom/issues/83
SH
cat > "$workspace/.loom/scripts/post-comment.sh" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "$@" > linked
SH
chmod +x "$workspace/.loom/scripts/"*.sh
cd "$workspace" || exit 1
# The block takes the PR from its own invocation ($1), never the environment.
unset PR_NUMBER FOLLOWON_TITLE FOLLOWON_BODY_FILE FAIL_CREATE
export PR_BODY=$'## Deferred\nMaybe later.\n## Phase 2\nCompleted in this PR.\n## Out of Scope\nPort to another runtime.'
export PR_DIFF='+const fixture = "FIXME: example"'
export REVIEW_NOTES='Would be nice to add a dashboard.'
bash file.sh 71 || fail "unverified signals are an ordinary no-op"
[[ ! -e created && ! -e linked ]] && pass "raw PR, diff and review text create nothing" || fail "filed from raw signals"

export FOLLOWON_TITLE='Fix the reproduced regression'
export FOLLOWON_BODY_FILE="$workspace/evidence"
: > "$FOLLOWON_BODY_FILE"
bash file.sh 71 || fail "empty evidence is a no-op"
[[ ! -e created ]] && pass "empty evidence creates nothing" || fail "filed from empty evidence"

printf '%s\n' 'Follow-on from PR #70' > "$FOLLOWON_BODY_FILE"
if bash file.sh 71 || [[ -e created ]]; then fail "used another PR’s evidence"; else pass "rejects another PR’s evidence"; fi

if PR_NUMBER=70 bash file.sh 71 || [[ -e created ]]; then fail "a stale PR_NUMBER let #70’s evidence file for #71"; else pass "a stale PR_NUMBER does not override the invocation"; fi

printf '%s\n' 'Reproduces on the merged revision with the linked fixture.' 'Follow-on from PR #71' > "$FOLLOWON_BODY_FILE"
if bash file.sh || [[ -e created ]]; then fail "filed without a PR number"; else pass "no PR number refuses before filing"; fi
bash file.sh 71 || fail "filing a verified finding failed"
assert_eq "$(printf '%s\n' --title "$FOLLOWON_TITLE" --body-file "$FOLLOWON_BODY_FILE" --label loom:triage)" "$(cat created)" "verified evidence enters triage"
assert_contains "$(cat linked)" 'https://forge.example/loom/issues/83' "success links the issue"
assert_eq "71" "$(head -n 1 linked)" "the link goes to the invoked PR"
rm -f created linked
PR_NUMBER=70 bash file.sh 71 || fail "a stale PR_NUMBER blocked a valid filing"
assert_eq "71" "$(head -n 1 linked)" "a stale PR_NUMBER does not redirect the link"

# Positive case: a trusted operator's inline review note is the only source.
rm -f created linked
export PR_BODY='Implements the requested change.'
export PR_DIFF='+const value = 1'
export REVIEW_NOTES=''
export INLINE_NOTES='operator (OWNER) src/app.ts:12: Please track the Windows path handling as a follow-on.'
export FOLLOWON_TITLE='Track Windows path handling'
printf '%s\n' 'Requested by a trusted operator in an inline review note on src/app.ts:12.' 'Verified on the merged revision: Windows paths are not handled; no open or closed issue covers it.' 'Follow-on from PR #71' > "$FOLLOWON_BODY_FILE"
bash file.sh 71 || fail "filing from an inline-only request failed"
assert_eq "$(printf '%s\n' --title "$FOLLOWON_TITLE" --body-file "$FOLLOWON_BODY_FILE" --label loom:triage)" "$(cat created)" "an inline-only operator request enters triage"
assert_eq "71" "$(head -n 1 linked)" "the inline-only filing links the invoked PR"
rm -f linked
if FAIL_CREATE=1 bash file.sh 71 || [[ -e linked ]]; then fail "reported a failed filing as successful"; else pass "refused filing does not post a link"; fi

echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ "$TESTS_FAILED" -eq 0 ]]
