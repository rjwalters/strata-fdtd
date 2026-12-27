#!/usr/bin/env bash
# test-curator-rightsizing.sh - Prompt-lint for issue #9026 (backlog rightsizing).
#
# #9026 embedded three rules in the Curator role prompt so Curator stops
# fragmenting work into micro-issues, each of which pays the full
# Curator -> Builder -> CI -> Judge pipeline tax:
#   1. sibling batching (sibling tool bugs / multi-file doc passes / related
#      test fixes filed as ONE issue),
#   2. a ~20-45 min / 2-8 file sizing target, stated as a heuristic and
#      explicitly reconciled with the existing decomposition thresholds
#      (>6 h / >8 files / >400 LOC, builder-complexity.md's "under 4 h"),
#   3. a consolidation gate before `loom:curated` that never absorbs a
#      claimed/building/promoted/epic issue, a child of a parent, or one not
#      verified PR-free (check-open-pr exit 1 only), and preserves the
#      absorbed issues' original content and links.
#
# These rules live in prose that a later trim (the markdown token ratchet
# pushes every prompt edit to remove as much as it adds) could silently drop,
# so this suite asserts each load-bearing clause is still present, that the
# Decision Tree and Quality Checklist still route to the gate, that guide.md
# still hands sibling micro-issues to Curator, and that the generated
# agent-skill copies carry the same text.
#
# Hermetic: reads files only — no forge, network, or loom-daemon binary.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# Assert against the defaults/ SOURCE (what this repo ships and what the
# generated skills are built from), not an installed .claude/ mirror that may
# lag a resync.
scratch=$(mktemp -d) || exit 1
trap 'rm -rf "$scratch"' EXIT
cat "$REPO_ROOT/defaults/.claude/commands/loom/curator.md" \
    "$REPO_ROOT/defaults/.claude/commands/loom/curator-finding-work.md" \
    "$REPO_ROOT/defaults/.claude/commands/loom/curator-activities.md" \
    "$REPO_ROOT/defaults/.claude/commands/loom/curator-dependencies.md" > "$scratch/curator-bundle.md"
cat "$REPO_ROOT/defaults/.agents/skills/loom-curator/SKILL.md" \
    "$REPO_ROOT/defaults/.agents/skills/loom-curator/references"/curator-*.md > "$scratch/curator-skill-bundle.md"
CURATOR_MD="$scratch/curator-bundle.md"
GUIDE_MD="$REPO_ROOT/defaults/.claude/commands/loom/guide.md"
CURATOR_SKILL="$scratch/curator-skill-bundle.md"
GUIDE_SKILL="$REPO_ROOT/defaults/.agents/skills/loom-guide/SKILL.md"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

for f in "$CURATOR_MD" "$GUIDE_MD" "$CURATOR_SKILL" "$GUIDE_SKILL"; do
    if [[ ! -f "$f" ]]; then
        echo -e "${RED}FAIL${NC}: missing $f" >&2
        exit 1
    fi
done

# section <file> <heading-regex> — print one `## ` section (heading to the
# next `## ` heading), so an assertion cannot be satisfied by a stray match
# elsewhere in a 2000-line prompt.
section() {
    awk -v h="$2" '
        $0 ~ "^## " { if (f) exit; if ($0 ~ h) f = 1 }
        f { print }
    ' "$1"
}

# expect <label> <haystack> <fixed-string>
expect() {
    if grep -qF -- "$3" <<< "$2"; then pass "$1"; else fail "$1 (missing: $3)"; fi
}

echo "Test group 1: curator.md carries the Backlog Rightsizing section"
RS="$(section "$CURATOR_MD" '^## Backlog Rightsizing')"
if [[ -n "$RS" ]]; then pass "section '## Backlog Rightsizing' exists"; else fail "section '## Backlog Rightsizing' exists"; fi
expect "names the pipeline tax it amortizes"          "$RS" "Curator → Builder → CI → Judge"
expect "is framed as a heuristic, not a gate"         "$RS" "Heuristics, not a gate"
expect "sizing target: 20-45 min"                     "$RS" "~20–45 min of Builder work"
expect "sizing target: 2-8 related files"             "$RS" "2–8 related files"
expect "batching: sibling tool bugs"                  "$RS" "sibling tool bugs"
expect "batching: multi-file doc pass"                "$RS" "multi-file doc pass"
expect "batching: related test fixes"                 "$RS" "related test fixes"
expect "reconciled with curator decomposition thresholds" "$RS" ">6 h, >8 files, >400 LOC"
expect "reconciled with builder-complexity.md"        "$RS" "builder-complexity.md"
expect "floor-not-ceiling framing"                    "$RS" "Floor, not ceiling"

echo ""
echo "Test group 2: the consolidation gate's guardrails"
expect "gate runs before loom:curated"                "$RS" "Consolidation gate — before \`loom:curated\`"
expect "only triage/unlabeled siblings"               "$RS" "\`loom:triage\`/unlabeled siblings"
for label in 'loom:curating' 'loom:building' 'loom:issue' 'loom:blocked' 'loom:operator'; do
    expect "never absorbs a $label issue"             "$RS" "$label"
done
expect "never absorbs a hard-excluded issue"          "$RS" "hard-exclusion label"
for label in 'loom:epic' 'loom:epic-phase'; do
    expect "never absorbs a $label issue"             "$RS" "/\`$label\`"
done
expect "never absorbs a child of a parent issue"      "$RS" "a parent (sub-issue, \`Part of #N\`, \`[Parent #N]\`, or in a parent's task list)"
# check-open-pr's contract (loom-daemon/src/forge_check_open_pr.rs): ONLY
# exit 1 is a verified absence; 0 = open PR, 3 = forge declined, 5 = probe
# failed. The gate closes issues, so it must fold only on exit 1 and fail
# closed on everything else — pin the clause, not just the command name.
expect "open-PR probe: fold only on exit 1"           "$RS" "(\`loom-daemon forge check-open-pr <N>\`): fold only on exit 1;"
expect "open-PR probe: every other exit fails closed" "$RS" "any other exit (0 = open PR, 3, 5, …) ⇒ skip (fail closed)"
if grep -qE 'exit 0 ⇒ skip' <<< "$RS"; then
    fail "open-PR probe: no fail-open 'exit 0 ⇒ skip' wording"
else
    pass "open-PR probe: no fail-open 'exit 0 ⇒ skip' wording"
fi
expect "preserves original content verbatim"          "$RS" "quoted verbatim"
expect "preserves links (Consolidated from)"          "$RS" "## Consolidated from"
expect "cross-links the closed sibling"               "$RS" "Consolidated into #<survivor>"
expect "closes with the duplicate convention"         "$RS" "gh issue close <N> --reason \"not planned\""
expect "ambiguity falls back to a cross-link"         "$RS" "Related: #N"

echo ""
echo "Test group 3: the gate is reachable from the curation flow"
TRIAGE="$(section "$CURATOR_MD" '^## Triage: Ready or Needs Enhancement')"
expect "Decision Tree routes to the consolidation gate" "$TRIAGE" "run the consolidation gate (\"Backlog Rightsizing\" below)"
if grep -qF 'Mark it `loom:curated` immediately' <<< "$TRIAGE"; then
    fail "Decision Tree does not say 'mark immediately' ahead of the gate"
else
    pass "Decision Tree does not say 'mark immediately' ahead of the gate"
fi
CHECK="$(section "$CURATOR_MD" '^## Issue Quality Checklist')"
expect "Quality Checklist has a Right-sized item"     "$CHECK" "**Right-sized**"
DECOMP="$(section "$CURATOR_MD" '^## Decomposing Oversized Issues')"
expect "decomposition sizes children per rightsizing" "$DECOMP" "size each child per \"Backlog Rightsizing\""
TOC="$(awk '/<!-- toc:begin/,/<!-- toc:end -->/' "$REPO_ROOT/defaults/.claude/commands/loom/curator-activities.md")"
if [[ -n "$TOC" ]]; then
    expect "TOC lists the new section" "$TOC" "[Backlog Rightsizing (#9026)]"
else
    expect "sub-doc carries Backlog Rightsizing heading" "$(cat "$CURATOR_MD")" "## Backlog Rightsizing (#9026)"
fi

echo ""
echo "Test group 4: guide.md hands sibling micro-issues to Curator"
PRIO="$(section "$GUIDE_MD" '^## Priority Labels and Duplicate Checks')"
expect "guide defers sibling micro-issues to Curator" "$PRIO" "sibling micro-issues: leave for Curator"
expect "guide points at the curator section"          "$PRIO" "\"Backlog Rightsizing\""

echo ""
echo "Test group 5: generated agent-skill copies carry the same rules"
# The skills are generated by `loom-daemon generate-agent-skills`; CI's
# --check proves byte-sync. This group only proves the regenerate step was
# not skipped in a way that leaves the rules out of the cross-vendor surface.
SRS="$(section "$CURATOR_SKILL" '^## Backlog Rightsizing')"
expect "loom-curator skill has the section"           "$SRS" "Consolidation gate — before \`loom:curated\`"
expect "loom-guide skill has the handoff"             "$(cat "$GUIDE_SKILL")" "sibling micro-issues: leave for Curator"

echo ""
echo "Test group 6: Curator refuses a PR target before its first claim write (#9929)"
# Not rightsizing, but the same prompt-lint shape: a trim must not drop the
# kind probe, and it must precede the `loom:curating` write on the claim path.
ARGS="$(section "$CURATOR_MD" '^## Argument Handling')"
# #11863: the probe is one live REST read that answers kind, state and labels.
expect "kind probe reads pull_request off the REST issue" "$ARGS" "--jq '[(.pull_request != null), .state"
expect "a PR or a failed read means refuse"         "$ARGS" "\`true\` (a PR) or a failed read means refuse"
probe_line="$(grep -nF -- "(.pull_request != null)" <<< "$ARGS" | head -1 | cut -d: -f1)"
claim_line="$(grep -nF -- "labels[]=loom:curating" <<< "$ARGS" | head -1 | cut -d: -f1)"
if [[ -n "$probe_line" && -n "$claim_line" && "$probe_line" -lt "$claim_line" ]]; then
    pass "probe precedes the loom:curating claim write"
else
    fail "probe precedes the loom:curating claim write (probe=$probe_line claim=$claim_line)"
fi
CLAIMING="$(awk '/^## Claiming Work/{f=1;next} /^## /{f=0} f' "$CURATOR_MD")"
expect "general claim recipe defers to the kind probe" "$CLAIMING" "kind probe (Argument Handling)"

echo ""
echo "Test group 7: guarded Curator completion (#16565)"
for prompt in "$CURATOR_MD" "$CURATOR_SKILL" "$REPO_ROOT/defaults/.claude/agents/loom-curator.md"; do
    expect "completion uses the daemon in $prompt" "$(cat "$prompt")" "loom-daemon curation-complete"
    if grep -En -- '(labels\[\]=|--(add-)?label[ =]+)["'\'']?loom:curated' "$prompt"; then
        fail "direct curated label write in $prompt"
    else
        pass "no direct curated label write in $prompt"
    fi
done

# Exercise the instructions Curator and the attended sweep actually run.
wave="$REPO_ROOT/defaults/.claude/commands/loom/sweep-wave-lifecycle.md"
prompt_block() {
    awk -v marker="$2" '
        /^```bash$/ { active=1; body=""; found=0; next }
        active && /^```$/ { if (found) { printf "%s", body; exit } active=0 }
        active { body=body $0 "\n"; if (index($0, marker)) found=1 }
    ' "$1"
}
# Feed the private checker block mixed inline and section paths without editing the issue.
sed 's/^> *//' "$CURATOR_MD" > "$scratch/unquoted"
prompt_block "$scratch/unquoted" 'affected-files check --body-file' > "$scratch/check-paths"
(
    # The sourced Curator block reads these entries and sets rc.
    # shellcheck disable=SC2034
    AFFECTED_ENTRIES=('- `README.md`' '- `docs/intro.md`' '- `docs/new.md` (new)')
    git() { [[ "$*" = 'fetch origin --quiet' ]]; }
    loom-daemon() { [[ "$1 $2 $3" = 'affected-files check --body-file' ]] || return 1; cat "$4"; return 11; }
    source "$scratch/check-paths"
) > "$scratch/classification"
assert_eq $'## Affected Files\n- `README.md`\n- `docs/intro.md`\n- `docs/new.md` (new)\nrc=11' "$(cat "$scratch/classification")" 'base checker receives inline and listed paths, new markers and its own exit code'

prompt_block "$CURATOR_MD" 'reason=needs_reproduction' > "$scratch/defer"
prompt_block "$wave" 'curator_route()' > "$scratch/route"
mkdir -p "$scratch/.loom/scripts"
cat > "$scratch/.loom/scripts/sweep-checkpoint.sh" <<'EOF'
#!/bin/sh
echo "$*" >> writes
exit "${CHECKPOINT_RC:-0}"
EOF
chmod +x "$scratch/.loom/scripts/sweep-checkpoint.sh"
defer_case() (
    cd "$scratch" || exit 1
    : > writes
    gh() {
        case "$*" in
            'api repos/{owner}/{repo}/issues/42/labels -f labels[]=loom:triage') echo triage >> writes ;;
            'api -X DELETE repos/{owner}/{repo}/issues/42/labels/loom%3Acurating') echo release-claim >> writes ;;
            *) echo "unexpected forge call: $*" >> writes; return 1 ;;
        esac
    }
    loom-daemon() { [[ "$*" = 'lease pr release 42 --role curator' ]] && echo release-lease >> writes && return "$LEASE_RC"; }
    export N=42 CURATOR_LEASE_HELD_SELF="$1" LEASE_RC="$2"
    source ./defer
)
outcome=$(defer_case 1 0)
assert_eq $'triage\nrelease-lease\nrelease-claim' "$(cat "$scratch/writes")" 'deferred Curator retains triage and releases its owned lease and claim'
assert_eq 'LOOM_STEP_OUTCOME role=curator target=42 class=noop reason=needs_reproduction' "$outcome" 'deferred Curator emits a targeted no-op'
defer_case 0 0 > /dev/null
assert_eq $'triage\nrelease-claim' "$(cat "$scratch/writes")" 'standalone Curator releases only its label'
if defer_case 1 1 > "$scratch/outcome"; then fail 'cleanup failure must refuse'; else pass 'cleanup failure refuses'; fi
assert_eq '' "$(cat "$scratch/outcome")" 'failed cleanup cannot emit a successful no-op'
assert_eq $'triage\nrelease-lease' "$(cat "$scratch/writes")" 'failed lease release preserves the claim for retry'
prompt_block "$wave" 'curator_needed()' > "$scratch/needed"
# Optional 4th/5th args: step 1a's --claim-owned value and LOOM_SWEEP_CLAIM_OWNED.
sweep_case() (
    cd "$scratch" || exit 1
    : > writes
    export N=42 ISSUE="$1" CURATOR_OUTCOME="$2" CHECKPOINT_PHASE="$3" RUN_ID=fixture
    export CLAIM_OWNED="${4:-}" LOOM_SWEEP_CLAIM_OWNED="${5:-}"
    # EVENTS: the issue's events JSON for a claim hand-back; the real --jq filter runs on it.
    gh() {
        case "$*" in
            'issue view 42 --json state,labels') printf '%s\n' "$ISSUE" ;;
            'api repos/{owner}/{repo}/issues/42/events --paginate --jq '*)
                [[ -n "${EVENTS:-}" ]] || return 1
                printf '%s\n' "$EVENTS" | jq -r "$5" ;;
            'issue edit 42 '*) echo "edit ${*:4}" >> writes; return "${EDIT_RC:-0}" ;;
            *) echo "unexpected forge call: $*" >> writes; return 1 ;;
        esac
    }
    loom-daemon() { echo "daemon $*" >> writes; return "${LEASE_RC:-0}"; }
    source ./route
    cat writes
)
needed_case() (
    cd "$scratch" || exit 1
    export N=42 ISSUE="$1" CHECKPOINT_PHASE="$2"
    export CLAIM_OWNED="${3:-}" LOOM_SWEEP_CLAIM_OWNED="${4:-}"
    gh() { [[ "$*" = 'issue view 42 --json state,labels' ]] && printf '%s\n' "$ISSUE"; }
    source ./needed
)
ready='{"state":"OPEN","labels":[{"name":"loom:curated"}]}'
approved='{"state":"OPEN","labels":[{"name":"loom:issue"}]}'
building='{"state":"OPEN","labels":[{"name":"loom:building"}]}'
triage='{"state":"OPEN","labels":[{"name":"loom:triage"}]}'
assert_eq deferred "$(sweep_case "$triage" "$outcome" '')" 'missing reproduction defers without writing a checkpoint'
assert_eq deferred "$(sweep_case "$ready" "$outcome" '')" 'targeted deferral wins over a completion label'
assert_eq $'deferred\ndelete 42' "$(sweep_case "$triage" '' curator-done)" 'stale curation is cleared for a later retry'
assert_eq deferred "$(sweep_case '{"state":"OPEN","labels":[]}' '' '')" 'no returned outcome and no completion label defer'
assert_eq closed "$(sweep_case '{"state":"CLOSED","labels":[{"name":"loom:curated"}]}' '' '')" 'closed issue stops before approval'
assert_eq blocked "$(sweep_case '{"state":"OPEN","labels":[{"name":"loom:issue"},{"name":"loom:blocked"}]}' '' '')" 'a hold wins over approval'
assert_eq unreadable "$(sweep_case '{}' '' curator-done 2>/dev/null)" 'unreadable issue preserves its checkpoint and stops'
assert_eq $'ready\nwrite 42 curator-done --task-id fixture' "$(sweep_case "$ready" '' '')" 'successful curation records a checkpoint and advances'
assert_eq $'unreadable\nwrite 42 curator-done --task-id fixture' "$(CHECKPOINT_RC=1 sweep_case "$ready" '' '')" 'failed checkpoint write blocks approval'
assert_eq ready "$(sweep_case "$approved" '' curator-done)" 'preapproved issue advances without replacing its checkpoint'
assert_eq building "$(sweep_case "$building" '' curator-done)" 'mid-build restart preserves its checkpoint and skips approval'
assert_eq building "$(sweep_case '{"state":"OPEN","labels":[{"name":"loom:curated"},{"name":"loom:building"}]}' '' curator-done)" 'curated milestone cannot reopen an active Builder claim'
assert_eq building "$(sweep_case "$building" '' '')" 'an active Builder without a checkpoint is left in place'
assert_eq resume "$(sweep_case "$building" '' builder-done)" 'built issue resumes its existing PR without another promotion'
assert_eq deferred "$(sweep_case "$building" "$outcome" builder-done)" 'an explicit deferral suppresses even a resumed PR'

# Step 1a's daemon claim is this session's own: dispatch its Builder (#16566 review).
owned_claim='{"state":"OPEN","labels":[{"name":"loom:curated"},{"name":"loom:building"}]}'
assert_eq skip "$(needed_case "$owned_claim" '')" 'a daemon-claimed issue skips Curator'
assert_eq $'owned\nwrite 42 curator-done --task-id fixture' "$(sweep_case "$owned_claim" '' '' 42 42)" 'fresh owned claim records a checkpoint and dispatches its Builder'
assert_eq $'owned\nwrite 42 curator-done --task-id fixture' "$(sweep_case "$owned_claim" '' '' '' 42)" 'the environment signal alone carries ownership'
assert_eq $'owned\nwrite 42 curator-done --task-id fixture' "$(sweep_case "$owned_claim" '' '' 42 '')" 'the --claim-owned signal alone carries ownership'
assert_eq owned "$(sweep_case "$owned_claim" '' curator-done 42 42)" 'restarted owned session keeps its checkpoint and dispatches its Builder'
assert_eq building "$(sweep_case "$owned_claim" '' curator-done)" 'restart beside a live Builder without ownership leaves it in place'
assert_eq building "$(sweep_case "$owned_claim" '' '' 41 41)" 'ownership of another issue does not claim this one'
assert_eq resume "$(sweep_case "$owned_claim" '' builder-done 42 42)" 'owned claim past the build resumes its PR'

# A deferred issue keeps approval and triage; a later sweep must re-curate it.
deferred_approved='{"state":"OPEN","labels":[{"name":"loom:issue"},{"name":"loom:triage"}]}'
reproduced='{"state":"OPEN","labels":[{"name":"loom:issue"},{"name":"loom:curated"}]}'
assert_eq curate "$(needed_case "$triage" '')" 'a new triage issue gets a Curator pass'
assert_eq skip "$(needed_case "$approved" '')" 'an approved issue without triage skips Curator'
assert_eq skip "$(needed_case "$ready" curator-done)" 'completed curation skips Curator'
assert_eq curate "$(needed_case "$deferred_approved" curator-done)" 'triage outranks a stale curation checkpoint'
assert_eq skip "$(needed_case "$building" '')" 'an active Builder claim skips Curator'
assert_eq skip "$(needed_case '{"state":"OPEN","labels":[{"name":"loom:triage"},{"name":"loom:building"}]}' '')" 'triage cannot pull an active Builder claim back to Curator'
assert_eq skip "$(needed_case "$deferred_approved" builder-done)" 'a built issue is not re-curated'
assert_eq skip "$(needed_case '{}' '')" 'an unreadable issue skips Curator'
# First sweep: evidence is missing, so Curator defers and the issue keeps both labels.
assert_eq curate "$(needed_case "$deferred_approved" '')" 'first sweep curates the approved triage issue'
assert_eq deferred "$(sweep_case "$deferred_approved" "$outcome" '')" 'first sweep defers on missing evidence'
assert_eq '' "$(cat "$scratch/writes")" 'first sweep writes no checkpoint'
# Second sweep: the filer replied, so Curator runs again and completes.
assert_eq curate "$(needed_case "$deferred_approved" '')" 'second sweep re-curates after the filer replies'
assert_eq $'ready\nwrite 42 curator-done --task-id fixture' "$(sweep_case "$reproduced" 'LOOM_STEP_OUTCOME role=curator target=42 class=verdict reason=curated' '')" 'second sweep advances once the reproduction is supplied'
expect 'pre-flight passes a TRIAGE token on to the Curator pass' "$(cat "$wave")" '**Exit 0 with `TRIAGE` — continue pre-flight.**'

# Daemon dispatch of a triaged issue swaps loom:issue for loom:building and owns the claim (#16566 review).
owned_triage='{"state":"OPEN","labels":[{"name":"loom:triage"},{"name":"loom:building"}]}'
owned_curated_triage='{"state":"OPEN","labels":[{"name":"loom:curated"},{"name":"loom:triage"},{"name":"loom:building"}]}'
ev() { printf '{"event":"%s","label":{"name":"%s"},"created_at":"%s"}' "$1" "$2" "$3"; }
flip_events="[$(ev labeled loom:issue 2026-12-01T10:00:00Z),$(ev labeled loom:building 2026-12-02T18:38:39Z),$(ev unlabeled loom:issue 2026-12-02T18:38:39Z)]"
flip_events_reversed="[$(ev labeled loom:issue 2026-12-01T10:00:00Z),$(ev unlabeled loom:issue 2026-12-02T16:04:11Z),$(ev labeled loom:building 2026-12-02T16:04:12Z)]"
never_approved_events="[$(ev labeled loom:building 2026-12-02T18:38:39Z)]"
demoted_events="[$(ev labeled loom:issue 2026-12-01T10:00:00Z),$(ev unlabeled loom:issue 2026-12-01T11:00:00Z),$(ev labeled loom:building 2026-12-02T18:38:39Z)]"
handback_restore=$'release\nedit --remove-label loom:building --add-label loom:issue\ndaemon lease release 42'
handback_plain=$'release\nedit --remove-label loom:building\ndaemon lease release 42'
assert_eq curate "$(needed_case "$owned_triage" '' 42 42)" 'an owned claim still in triage gets a Curator pass'
assert_eq curate "$(needed_case "$owned_curated_triage" '' 42 '')" 'the --claim-owned signal alone re-curates an owned triage claim'
assert_eq curate "$(needed_case "$owned_curated_triage" curator-done '' 42)" 'an owned triage claim outranks a stale curation checkpoint'
assert_eq skip "$(needed_case "$owned_triage" '')" 'triage beside another session'"'"'s claim still skips Curator'
assert_eq skip "$(needed_case "$owned_triage" '' 41 41)" 'ownership of another issue cannot pull this claim back to Curator'
assert_eq skip "$(needed_case "$owned_claim" '' 42 42)" 'an owned claim without triage still skips Curator'
assert_eq skip "$(needed_case "$owned_triage" builder-done 42 42)" 'an owned claim past the build is not re-curated'
# Curator completes: triage comes off, so the owned claim dispatches its Builder.
assert_eq $'owned\nwrite 42 curator-done --task-id fixture' "$(sweep_case "$owned_claim" 'LOOM_STEP_OUTCOME role=curator target=42 class=verdict reason=curated' '' 42 42)" 'owned claim proceeds to its Builder once Curator is ready'
# Curator defers again: hand the claim back exactly as the dispatch took it.
assert_eq "$handback_restore" "$(EVENTS="$flip_events" sweep_case "$owned_triage" "$outcome" '' 42 42)" 'a second deferral restores loom:issue, removes the claim and releases the lease'
assert_eq "$handback_restore" "$(EVENTS="$flip_events_reversed" sweep_case "$owned_curated_triage" "$outcome" '' '' 42)" 'either write order of the dispatch flip is recognised'
assert_eq $'release\ndelete 42\nedit --remove-label loom:building --add-label loom:issue\ndaemon lease release 42' "$(EVENTS="$flip_events" sweep_case "$owned_curated_triage" "$outcome" curator-done 42 42)" 'a hand-back also clears a stale curation checkpoint'
assert_eq "$handback_restore" "$(EVENTS="$flip_events" sweep_case "$owned_claim" "$outcome" '' 42 42)" 'an owned needs_reproduction outcome hands the claim back'
assert_eq "$handback_plain" "$(EVENTS="$never_approved_events" sweep_case "$owned_triage" "$outcome" '' 42 42 2>&1)" 'a never-approved issue is handed back without approval'
assert_eq "$handback_plain" "$(EVENTS="$demoted_events" sweep_case "$owned_triage" "$outcome" '' 42 42)" 'an approval removed before the claim is not restored'
assert_eq "$handback_plain" "$(sweep_case "$owned_triage" "$outcome" '' 42 42 2>"$scratch/history-note")" 'an unreadable history restores no approval'
assert_contains "$(cat "$scratch/history-note")" '#42 label history unreadable, skipped restoring loom:issue' 'failed history lookup explains the omitted restoration for the summary'
assert_eq $'unreadable\ndelete 42\nedit --remove-label loom:building --add-label loom:issue' "$(EDIT_RC=1 EVENTS="$flip_events" sweep_case "$owned_triage" "$outcome" curator-done 42 42)" 'a failed label write stops before the lease release'
assert_eq $'unreadable\nedit --remove-label loom:building --add-label loom:issue\ndaemon lease release 42' "$(LEASE_RC=1 EVENTS="$flip_events" sweep_case "$owned_triage" "$outcome" '' 42 42)" 'a failed lease release is reported'
assert_eq building "$(EVENTS="$flip_events" sweep_case "$owned_triage" "$outcome" '')" 'another session'"'"'s claim beside triage is left in place'
assert_eq building "$(EVENTS="$flip_events" sweep_case "$owned_triage" "$outcome" '' 41 41)" 'ownership of another issue hands nothing back'

echo "================================"
echo "Tests run:    $TESTS_RUN"
echo -e "Tests passed: ${GREEN}${TESTS_PASSED}${NC}"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "Tests failed: ${RED}${TESTS_FAILED}${NC}"
    exit 1
fi
echo "All tests passed"
exit 0
