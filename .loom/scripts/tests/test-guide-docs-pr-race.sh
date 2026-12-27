#!/usr/bin/env bash
# test-guide-docs-pr-race.sh - Regression suite: does the existing
# single-writer discipline for Guide's Document Maintenance phase (Step 1's
# open-docs-PR check + the uncached recheck Step 5 performs, #5573/#5615)
# actually bound a multi-host race on the SAME debounce-eligible delta to
# exactly one `gh pr create` (Issue #6327), AND does it survive GitHub
# search-index propagation lag (Issue #7354 -- see Scenario 5 below).
#
# Needs a BUILT loom-daemon (lib/require-daemon-bin.sh): since #15851 Step 5
# is the verb `loom-daemon guide create-docs-pr`, and the scenarios below run
# it for real. Wired in the "Native Port Suites" CI job; FAILS, never skips,
# without a binary.
#
# ## Why this suite exists
#
# Issue #6327 was filed observing N-host duplicate `docs: Guide document
# maintenance update` PRs and initially asked for a generic lease/claim
# primitive for this phase -- "the way sweeps now have it" (#6165). Live
# forge-history verification (see the issue's "Verified corrections" +
# "Curator Enhancement" sections) found that premise incomplete: the
# lock+recheck combination this suite exercises was ALREADY implemented
# (`docs-guide-lock.sh`, #5573, same-host mkdir lock; the Step 5 uncached
# recheck, #5615, cross-host TOCTOU narrowing) before this issue was ever
# filed. What was missing was a REGRESSION TEST that actually simulates the
# interleaving and proves the combination holds, rather than asserting it by
# code-inspection/comments alone -- exactly the gap
# `test-sweep-lease-fence-race.sh` (#6315) closed for the analogous
# sweep-side lease fencing check. This suite mirrors that test's shape:
# run the REAL Step 1 command line (extracted from the prompt) and the REAL
# Step 5 (the verb) against a shared stubbed forge state across a sequence of
# simulated host attempts, and assert the aggregate `gh pr create` count.
#
# ## Why this is a separate suite from test-docs-guide-lock.sh
#
# `test-docs-guide-lock.sh` already unit-tests `docs-guide-lock.sh` itself
# (acquire/release/staleness reaping) in isolation. That is necessary but not
# sufficient: `docs-guide-lock.sh` is explicitly SAME-HOST ONLY (see its own
# header comment and guide.md's Step 1 "#5615 GAP" note) -- it can never, by
# itself, prove anything about a CROSS-HOST race, which is exactly the shape
# #6327 was filed against. This suite does not re-test the lock; it tests
# the Step 1 check + Step 5 recheck PAIR that guide.md documents as the
# cross-host mitigation, using a harness that models two-or-more INDEPENDENT
# hosts (no shared lock file) contending for the same forge state.
#
# ## Harness shape
#
# A fake shared "forge" is a JSON array of open docs-maintenance PRs in a
# temp file. `simulate_tick <host>` runs the EXACT Step 1 line (extracted
# verbatim from guide.md, using `$GH_READ`) and, if it finds no open PR, the
# REAL Step 5 -- `loom-daemon guide create-docs-pr`, whose uncached recheck
# (#5615) is a step inside it -- against that shared store, from a checkout
# of that host's own. Only if BOTH come back empty does the tick reach
# `gh pr create`, which the stub answers by appending an entry to the shared
# store and the host to `created.log`. Ticks are
# invoked in an explicit, documented order that models a specific timeline
# of forge-visible events (identical technique to
# `test-sweep-lease-fence-race.sh`'s `simulate_sweep_attempt` sequencing --
# this is not real OS-level concurrency, it is a deterministic reconstruction
# of the sequence of forge reads/writes that a genuine race produces).
#
# ## Scope (read before assuming this "proves no race is possible")
#
# This suite proves the REALISTIC race shape guide.md's own Step 1 comment
# describes as what the recheck narrows the window DOWN TO: two-or-more hosts
# that both pass Step 1 near-simultaneously (both see "no open PR"), but
# whose Step 5 rechecks are NOT the same forge read -- i.e. the winner's
# `gh pr create` has already landed on the forge by the time a loser's
# recheck runs. Every Guide tick does substantial work (rendering doc bodies,
# git operations) between Step 1 and Step 5, so in practice two hosts'
# Step-5 moments are separated by real wall-clock time even when their
# Step-1 checks were nearly simultaneous -- this is the scenario the #5615
# fix actually targets, and the one the issue's own "Verified corrections"
# analysis found no counter-evidence against in live forge history.
# It deliberately does NOT claim to prove atomicity for the case where two
# hosts' Step 5 rechecks both read the SAME pre-create forge state (an
# exact simultaneous double-recheck) -- guide.md's own Step 1 comment
# already documents that residual gap ("narrowing... not a hard guarantee").
# Closing that residual sliver, if it is ever observed live, is exactly the
# "the new regression test finds the existing lock+recheck insufficient"
# trigger condition #6327 names for building a real lease primitive --
# which this suite does not attempt, per the issue's explicit instruction
# not to build one preemptively.
#
# ## Scenario 5 (#7354): search-index propagation lag
#
# #7352/#7353 recurred the exact race Scenarios 2-4 prove is closed --
# despite the lock+recheck combination being present and correct by every
# check above. Root cause: the pre-#7354 Step 1/Step 5 lines queried GitHub's
# search/issues index (`--search "head:docs/guide-update"`), a SEPARATE,
# eventually-consistent store from the primary Pulls List API `gh pr create`
# writes to. "Uncached" (bare `gh`, no `gh-cached` TTL) only guarantees a
# fresh read of the local HTTP cache -- it says nothing about how fresh
# GitHub's own search index is relative to the Pulls List API, and that index
# can lag by minutes. Scenario 5 models this with a second, independently-
# synced "search index" store and shows: (a) the OLD `--search`-based line
# reproduces the #7352/#7353 duplicate-create when the search index hasn't
# caught up, (b) the FIX -- a plain `pr list --state open` read filtered
# client-side on `headRefName`, which never touches the search index -- does
# not, and (c) the OLD line was not wrong in general, only late (it does find
# the PR once the search index is synced), confirming this is a timing bug in
# the query shape rather than a logic bug in the recheck itself.
#
# Usage:
#   ./.loom/scripts/tests/test-guide-docs-pr-race.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
# guide-documents.md (the Guide's document-maintenance phase, split out of
# guide.md) is shipped (installed at .claude/commands/loom/), so resolve it
# the way each layout actually lays it out: the installed path first
# (consumer repos, and Loom's own dogfooded checkout), falling back to the
# defaults/ source-tree path (a bare source checkout with no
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
    echo -e "${RED}FATAL${NC}: guide-documents.md not found at $GUIDE_MD"
    exit 1
fi

if ! command -v jq >/dev/null 2>&1; then
    echo -e "${RED}FATAL${NC}: jq is required for this suite"
    exit 2
fi

# The binary under test: Step 5 is the verb.
# shellcheck source=lib/require-daemon-bin.sh
source "$SCRIPT_DIR/lib/require-daemon-bin.sh"
# shellcheck source=lib/guide-docs-pr-fixture.sh
source "$SCRIPT_DIR/lib/guide-docs-pr-fixture.sh"
loom_test_guide_docs_pr_daemon "$SCRIPTS_DIR"

# ---------------------------------------------------------------------------
# Test 1: the Step 1 guard line exists as documented (cached-OK read), Step 5
# is the verb that owns the uncached recheck -- sanity check before the
# scenarios run them below.
# ---------------------------------------------------------------------------
echo "Test 1: guide.md defines the Step 1 check, and Step 5 is the verb that rechecks"

# Step 1 reads through the one paging helper (#15841); Step 5's recheck is the
# verb's own paged read, so the prompt carries exactly one definition.
FIND_DEF_COUNT="$(grep -c '^find_open_docs_pr() {' "$GUIDE_MD")"
assert_eq "$FIND_DEF_COUNT" "1" \
    "find_open_docs_pr() is defined exactly once -- Step 1's fence; Step 5's recheck lives in the verb (#15841, #15851)"
assert_grep '^if ! OPEN_DOCS_PR="\$\(find_open_docs_pr "\$GH_READ"\)"; then' "$GUIDE_MD" \
    "Step 1 reads through find_open_docs_pr with \$GH_READ (may be cached) and checks its exit status"
assert_doc_contains "$GUIDE_MD" 'loom-daemon guide create-docs-pr --docs-worktree "$DOCS_WT"' \
    "Step 5 is loom-daemon guide create-docs-pr, which re-checks with an uncached read (#5615, #15851)"
assert_grep '#6327 CORRECTED UNDERSTANDING' "$GUIDE_MD" \
    "guide.md documents the #6327 corrected understanding near the Step 1 lock/recheck block"
# #7354: neither guard may use `--search` any more -- that routes through
# GitHub's eventually-consistent search index, which is what actually caused
# #7352/#7353 (see Scenario 5 below), not a cache/staleness bug in gh itself.
if grep -qF 'pr list --state open --search "head:docs/guide-update"' "$GUIDE_MD"; then
    fail "(1) neither Step 1 nor Step 5 guard uses --search (#7354 -- search index lag, not staleness)"
else
    pass "(1) neither Step 1 nor Step 5 guard uses --search (#7354 -- search index lag, not staleness)"
fi

# Extract Step 1's paging helper VERBATIM so this suite can never silently
# drift from the actual prompt text. Step 5 has nothing to extract since
# #15851: the scenarios below run the real verb.
FIND_SRC="$(awk '/^find_open_docs_pr\(\) \{/{flag=1} flag{print} flag && /^\}/{exit}' "$GUIDE_MD")"
if [[ -z "$FIND_SRC" ]] || ! bash -n <<<"$FIND_SRC"; then
    echo -e "${RED}FATAL${NC}: could not extract a parsable find_open_docs_pr() from guide-documents.md"
    exit 2
fi
eval "$FIND_SRC"

# The PRE-#7354 Step 5 line, hardcoded (guide.md no longer contains it) so
# Scenario 5 can demonstrate the bug it caused and confirm the fix actually
# closes that specific gap rather than just asserting the new line exists.
OLD_STEP5_LINE='OPEN_DOCS_PR_RECHECK=$(gh pr list --state open --search "head:docs/guide-update" --json number --jq '\''.[0].number // empty'\'')'

# ---------------------------------------------------------------------------
# Harness: a shared fake-forge store of open docs-maintenance PRs, and a stub
# `gh` that answers the query shapes the scenarios issue: the paged REST
# open-pulls listing both guards read, and `pr list` for the OLD-line demos.
# `pr create` is the forge write: it appends the PR to the shared store the
# instant it is asked, exactly when a real create lands.
# ---------------------------------------------------------------------------
STUB_DIR="$(mktemp -d)"
trap 'rm -rf "$STUB_DIR" 2>/dev/null || true' EXIT

SANDBOX="$STUB_DIR/hosts"
mkdir -p "$SANDBOX"
STORE="$STUB_DIR/open-prs.json"
SEARCH_STORE="$STUB_DIR/search-index.json"
CREATED_LOG="$STUB_DIR/created.log"
EVENT_LOG="$STUB_DIR/events.log"
GH_CALLS="$STUB_DIR/gh-calls.log"

cat > "$STUB_DIR/gh" <<STUB
#!/usr/bin/env bash
STORE='$STORE'
SEARCH_STORE='$SEARCH_STORE'
CREATED_LOG='$CREATED_LOG'
printf '%s\n' "\$*" >> '$GH_CALLS'
if [[ "\$1" == "api" && "\$2" == repos/*/pulls\?state=open* ]]; then
  page="\${2##*page=}"
  [[ ! -e '$STUB_DIR/fail-page-'"\$page" ]] || { echo "stub gh: page \$page failed" >&2; exit 1; }
  jq -c --argjson p "\$page" '[.[] | {number, head: {ref: .headRefName}}] | .[((\$p - 1) * 100):(\$p * 100)]' "\$STORE"
  exit 0
fi
if [[ "\$1 \$2" == "pr list" ]]; then
  shift 2
  filter=""
  source_store="\$STORE"
  while [[ \$# -gt 0 ]]; do
    case "\$1" in
      --search) source_store="\$SEARCH_STORE"; shift 2 ;;
      --jq) filter="\$2"; shift 2 ;;
      *) shift ;;
    esac
  done
  if [[ " \$* " == *" --state merged "* ]]; then
    echo '[]'
  elif [[ -n "\$filter" ]]; then
    jq -r "\$filter" "\$source_store"
  else
    jq -c . "\$source_store"
  fi
  exit 0
fi
case "\$1 \$2" in
  "pr create")
    n=\$(( 1000 + \$(wc -l < "\$CREATED_LOG" | tr -d '[:space:]') ))
    jq --argjson n "\$n" --arg h "docs/guide-update-\$n" \\
        '. + [{"number": \$n, "headRefName": \$h}]' "\$STORE" > "\$STORE.tmp" && mv "\$STORE.tmp" "\$STORE"
    printf '%s\\n' "\${LOOM_TEST_HOST:-?}" >> "\$CREATED_LOG"
    echo "https://github.com/example/repo/pull/\$n"
    ;;
  "pr view") echo '{"closingIssuesReferences":[]}' ;;
  "pr comment" | "pr close") ;;
  *) echo "stub gh: unhandled args: \$*" >&2; exit 3 ;;
esac
exit 0
STUB
chmod +x "$STUB_DIR/gh"

export PATH="$STUB_DIR:$PATH"
export GH_READ="gh"   # matches guide.md's fallback when gh-cached is absent

reset_state() {
    echo '[]' > "$STORE"
    : > "$CREATED_LOG"
    : > "$EVENT_LOG"
    : > "$GH_CALLS"
    echo '[]' > "$SEARCH_STORE"
}

# Each simulated host gets its own checkout (its own workspace root and docs
# worktree, so its own docs-guide lock) and shares nothing but the forge:
# the stub `gh` above is copied into every host's fixture.
declare -A HOST_ROOT HOST_WT
# add_host <scenario> <host>: a fresh checkout for that scenario. A host that
# already committed its docs delta in an earlier scenario has nothing left to
# file, so scenarios never share checkouts.
add_host() {
    guide_docs_pr_fixture "$SANDBOX/$1/$2"
    cp "$STUB_DIR/gh" "$GDP_BIN/gh"
    HOST_ROOT[$2]="$GDP_ROOT"
    HOST_WT[$2]="$GDP_WT"
}

# step1: the REAL Step 1 helper, extracted verbatim, against the shared store.
# Prints the open docs PR number it found, if any.
step1() {
    find_open_docs_pr "$GH_READ"
}

# step5 <host>: the REAL Step 5, the verb, from that host's workspace root
# on a tick that edited WORK_LOG.md. Leaves GDP_RC and GDP_OUT behind. A
# recheck that finds a PR says so in GDP_OUT and creates nothing.
step5() {
    GDP_ROOT="${HOST_ROOT[$1]}"
    GDP_WT="${HOST_WT[$1]}"
    printf '# Work Log\n\n### 2026-10-01\n\n- **PR #9**: recent\n- **PR #10**: newer\n' > "$GDP_WT/WORK_LOG.md"
    LOOM_TEST_HOST="$1" guide_docs_pr_run
}

# simulate_tick <host>
#
# Runs the REAL Step 1 line and, if it finds no open PR, the REAL Step 5
# (the verb) against the shared stub forge. Only if BOTH come back without
# an open PR does the tick reach `gh pr create`, which the stub answers by
# adding the PR to the shared store and the host to created.log. Logs which
# guard (if any) caused a skip.
simulate_tick() {
    local host="$1" open
    open="$(step1)"
    if [[ -n "$open" ]]; then
        echo "$host: Step 1 found open PR #$open -- skip" >> "$EVENT_LOG"
        return
    fi
    step5 "$host"
    if [[ "$GDP_OUT" == *"appeared (likely another fleet host's tick)"* ]]; then
        echo "$host: Step 5 recheck found an open PR -- discard local commit, skip" >> "$EVENT_LOG"
        return
    fi
    echo "$host: Step 1 and Step 5 both empty -- created a PR" >> "$EVENT_LOG"
}

created_count() { wc -l < "$CREATED_LOG" | tr -d '[:space:]'; }
created_contents() { cat "$CREATED_LOG"; }

# ============================================================================
# Scenario 1: sequential (non-racing) ticks -- host B's tick starts only
# after host A's whole tick (including its Step 1 check through PR creation)
# has already landed on the forge. This is the common case (staggered role-
# runner cadence) and the cheapest one for Step 1 alone to handle -- Step 5
# never even needs to fire for host B.
# ============================================================================
echo ""
echo "--- Scenario 1: sequential ticks -- Step 1 alone is enough ---"
reset_state
add_host s1 host-A
add_host s1 host-B
simulate_tick host-A
simulate_tick host-B
assert_eq "$(created_count)" "1" "(1) exactly one PR created across two sequential (non-racing) ticks"
assert_eq "$(created_contents)" "host-A" "(1) the first host's tick is the one that created the PR"
assert_grep "host-B: Step 1 found open PR" "$EVENT_LOG" \
    "(1) the second host's Step 1 check alone caught the already-open PR (Step 5 never needed to fire)"

# ============================================================================
# Scenario 2: genuine two-host race -- both hosts pass Step 1 while the
# store is still empty (interleaved starts), but host A reaches Step 5 (and
# creates) BEFORE host B's own Step 5 recheck runs -- the realistic shape
# the #5615 fix targets (near-simultaneous starts, staggered finishes, see
# "Scope" above).
# ============================================================================
echo ""
echo "--- Scenario 2: interleaved starts, staggered finishes -- host A wins ---"
reset_state
add_host s2 host-A
add_host s2 host-B

# Both hosts' Step 1 checks run back-to-back while the store is still empty
# (this models the near-simultaneous start -- store genuinely has nothing
# open yet for EITHER read).
STEP1_A="$(step1)"
STEP1_B="$(step1)"
assert_eq "$STEP1_A" "" "(2) host A's Step 1 check finds nothing (store still empty at start)"
assert_eq "$STEP1_B" "" "(2) host B's Step 1 check ALSO finds nothing (genuine interleaved start, not sequential)"

# Host A now completes the rest of its tick first: the verb's recheck (still
# empty) and its create, which lands on the shared store the moment it runs.
step5 host-A
assert_eq "$GDP_RC" "0" "(2) host A's Step 5 succeeds"
assert_not_contains "$GDP_OUT" "appeared (likely another fleet host's tick)" \
    "(2) host A's Step 5 recheck also finds nothing -- proceeds to create"
N="$(printf '%s' "$(( 1000 - 1 + $(created_count) ))")"
assert_eq "$(created_count)" "1" "(2) host A's create landed on the forge"

# Host B's Step 5 runs AFTER host A's create has landed on the (shared)
# store -- this is the #5615 mitigation actually firing, inside the verb.
step5 host-B
assert_eq "$GDP_RC" "0" "(2) host B's Step 5 ends the tick cleanly"
assert_contains "$GDP_OUT" "Docs PR #$N appeared (likely another fleet host's tick) since Step 1's check." \
    "(2) host B's Step 5 recheck now sees host A's just-created PR (the uncached #5615 recheck catching the race)"

assert_eq "$(created_count)" "1" "(2) exactly one PR created across the whole race (not zero, not two)"
assert_eq "$(created_contents)" "host-A" "(2) the surviving create belongs to the winner (host A) only"

# ============================================================================
# Scenario 3: same race, reversed winner -- proves the outcome depends on
# forge-visible ordering, not any host-identity bias baked into the checks.
# ============================================================================
echo ""
echo "--- Scenario 3: interleaved starts, staggered finishes -- host B wins ---"
reset_state
add_host s3 host-A
add_host s3 host-B

STEP1_A="$(step1)"
STEP1_B="$(step1)"
assert_eq "$STEP1_A" "" "(3) host A's Step 1 check finds nothing"
assert_eq "$STEP1_B" "" "(3) host B's Step 1 check also finds nothing"

# This time host B finishes first.
step5 host-B
assert_eq "$(created_contents)" "host-B" "(3) host B's tick created the PR"

step5 host-A
assert_contains "$GDP_OUT" "Docs PR #1000 appeared (likely another fleet host's tick) since Step 1's check." \
    "(3) host A's Step 5 recheck now sees host B's just-created PR"

assert_eq "$(created_count)" "1" "(3) exactly one PR created (not zero, not two) -- winner determined by finish order, not identity"
assert_eq "$(created_contents)" "host-B" "(3) the surviving create belongs to the winner (host B) only"

# ============================================================================
# Scenario 4: three-host interleave on the same debounce-eligible delta --
# the acceptance criteria's "≥2 dispatchers" case, exercised at N=3. All
# three pass Step 1 while the store is empty; only the first to reach Step 5
# succeeds, the other two's rechecks both catch the winner's PR.
# ============================================================================
echo ""
echo "--- Scenario 4: three-host interleave -- still exactly one winner ---"
reset_state
add_host s4 host-A
add_host s4 host-B
add_host s4 host-C

for h in host-A host-B host-C; do
    STEP1_H="$(step1)"
    if [[ -n "$STEP1_H" ]]; then
        fail "(4) $h's Step 1 check unexpectedly found an open PR before any host has created one"
    else
        pass "(4) $h's Step 1 check finds nothing (store still empty)"
    fi
done

# host-B reaches Step 5 first among the three (arbitrary finish order).
step5 host-B
assert_eq "$(created_count)" "1" "(4) host-B's Step 5 created the PR"

# host-A and host-C's Step 5 both run after host-B's create landed.
for h in host-A host-C; do
    step5 "$h"
    assert_contains "$GDP_OUT" "Docs PR #1000 appeared (likely another fleet host's tick) since Step 1's check." \
        "(4) $h's Step 5 recheck sees host-B's already-created PR and skips"
done

assert_eq "$(created_count)" "1" "(4) exactly one PR created across a 3-host interleave (not zero, not three)"
assert_eq "$(created_contents)" "host-B" "(4) the surviving create belongs to the single winner (host-B) only"

# ============================================================================
# Scenario 5 (#7354): search-index propagation lag -- the actual #7352/#7353
# shape. Host A creates a PR; the live Pulls List store reflects it
# immediately, but a separate "search index" store (modeling GitHub's
# eventually-consistent search/issues backend) has not been synced yet. The
# PRE-#7354 --search-based recheck (OLD_STEP5_LINE) reads the lagging store
# and comes back empty even though a PR already exists -- reproducing the
# duplicate-create bug. The verb's recheck reads the live store directly
# (a plain `pr list --state open`, never `--search`) and catches it
# immediately. Finally, once the search index is synced, the OLD line does
# find the PR too -- confirming this was a timing bug in the query shape,
# not a logic bug in the recheck.
# ============================================================================
echo ""
echo "--- Scenario 5: search-index lag reproduces #7352/#7353 with the OLD --search line; the #7354 fix closes it ---"
reset_state
add_host s5 host-A
add_host s5 host-B
export LOOM_TEST_SEARCH_STORE="$SEARCH_STORE"

# Host A: Step 1 empty, Step 5 recheck empty -- proceeds to create. The live
# store is updated immediately; the search-index copy is deliberately NOT
# synced (models real propagation lag).
STEP1_A="$(step1)"
assert_eq "$STEP1_A" "" "(5) host A's Step 1 check finds nothing"
step5 host-A
assert_eq "$(created_contents)" "host-A" "(5) host A's Step 5 found nothing and created a PR (search index deliberately NOT yet synced)"

# Host B started before host A's create landed (models the ~2m28s
# #7352/#7353 interleave) and is now at its own Step 5 moment. Run the OLD
# (pre-#7354) --search-based recheck at this exact point: it still returns
# EMPTY, because the search index it reads has not caught up -- reproducing
# the bug that shipped #7352/#7353.
OPEN_DOCS_PR_RECHECK=""; eval "$OLD_STEP5_LINE"
assert_eq "$OPEN_DOCS_PR_RECHECK" "" \
    "(5) OLD --search-based recheck returns EMPTY even though host A already created (unsynced search index) -- reproduces #7352/#7353"

# Now the verb's recheck at the identical point in the timeline: it reads
# the live store directly and finds host A's PR immediately.
step5 host-B
assert_contains "$GDP_OUT" "Docs PR #1000 appeared (likely another fleet host's tick) since Step 1's check." \
    "(5) the verb's recheck (plain pr list, client-side headRefName filter) finds host A's PR immediately -- #7354 closes the gap"
if grep -v -- '--jq' "$GH_CALLS" | grep -q -- '--search'; then
    fail "(5) the verb's forge listings must never pass --search (#7354)"
else
    pass "(5) none of the verb's forge listings passes --search (#7354)"
fi
assert_eq "$(created_count)" "1" "(5) still exactly one PR created"

# Sync the search index (as GitHub eventually would) and confirm the OLD line
# WOULD have caught the PR once it caught up -- proving this is an
# index-propagation timing bug, not a query-logic bug.
cp "$STORE" "$LOOM_TEST_SEARCH_STORE"
OPEN_DOCS_PR_RECHECK=""; eval "$OLD_STEP5_LINE"
assert_eq "$OPEN_DOCS_PR_RECHECK" "1000" \
    "(5) OLD --search-based recheck DOES find the PR once the search index catches up (confirms lag, not a logic bug)"

unset LOOM_TEST_SEARCH_STORE

# ============================================================================
# Scenario 6 (#15841): a docs PR at rank 101 -- invisible to a --limit 100
# read, found by Step 1's paged helper AND by the verb's paged recheck.
# ============================================================================
echo ""
echo "--- Scenario 6 (#15841): a docs PR at rank 101 is found by both guards ---"
reset_state
add_host s6 host-A
jq -n '[range(1; 101) | {number: ., headRefName: "feature/issue-\(.)"}] + [{number: 777, headRefName: "docs/guide-update-20261128-000001"}]' > "$STORE"
assert_eq "$(step1)" "777" "(6) Step 1's paged helper finds the docs PR at rank 101"
step5 host-A
assert_contains "$GDP_OUT" "Docs PR #777 appeared (likely another fleet host's tick) since Step 1's check." \
    "(6) the verb's paged recheck finds the docs PR at rank 101"
assert_eq "$(created_count)" "0" "(6) nothing was created"

# ============================================================================
# Scenario 7 (#15841): an unreadable page is "unknown" -- the verb pushes and
# creates nothing, and the lock is released.
# ============================================================================
echo ""
echo "--- Scenario 7 (#15841): an unreadable later page defers the verb ---"
reset_state
add_host s7 host-A
jq -n '[range(1; 101) | {number: ., headRefName: "feature/issue-\(.)"}]' > "$STORE"
touch "$STUB_DIR/fail-page-2"
step5 host-A
assert_contains "$GDP_OUT" "Could not re-read the whole open-PR listing before pushing" \
    "(7) a failed page 2 is reported as an unverified check"
assert_eq "$(created_count)" "0" "(7) nothing was created on an unverified check"
rm -f "$STUB_DIR/fail-page-2"

# ============================================================================
echo ""
echo "================================"
echo "Tests run:    $TESTS_RUN"
echo -e "Tests passed: ${GREEN}${TESTS_PASSED}${NC}"
if ((TESTS_FAILED > 0)); then
    echo -e "Tests failed: ${RED}${TESTS_FAILED}${NC}"
    exit 1
fi
echo "All tests passed"
exit 0
