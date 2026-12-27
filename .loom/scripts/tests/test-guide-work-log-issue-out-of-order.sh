#!/usr/bin/env bash
# test-guide-work-log-issue-out-of-order.sh - Regression test for issue #5539
#
# `update_work_log()` in guide.md used to filter candidate closed issues
# purely by `select(.number > $last_issue)`, assuming issue numbers close in
# the same order they were opened. They don't: a lower-numbered issue can
# stay open (blocked, deferred, reopened) longer than a higher-numbered issue
# that closes first. Once a later tick recorded the higher-numbered issue and
# advanced the watermark past the lower issue's number, `.number >
# $last_issue` could never become true for it again — it was dropped
# SILENTLY and PERMANENTLY. This is the exact #5516 failure shape (already
# fixed on the PR side by PR #5531's `work_log_has_pr()`), just on the issue
# side — observed for real as 30 out-of-order-closed issues silently dropped
# from WORK_LOG.md.
#
# The fix (#5539) replaces the number-watermark filter for issues with a
# presence check: a candidate is new if "Issue #<N>" is NOT already literally
# recorded in WORK_LOG.md, regardless of how its number compares to anything
# already recorded. The closed-issue query window was also widened from a
# fixed `--limit 50` count to a date-bounded `--search "closed:>=<since>"`
# (plus a larger `--limit` as a safety cap), so an out-of-order issue cannot
# be pushed out of the query purely because enough other issues closed after
# it.
#
# Verifies that:
#   1. guide.md defines `work_log_has_issue()` (the presence-check helper)
#      and wires it into `update_work_log()` instead of a
#      `.number > $last_issue` comparison for issue candidates; and that the
#      closed-issue query no longer relies solely on a fixed `--limit 50` (a
#      `closed:>=` date search is present, with a widened `--limit`).
#   2. THE REGRESSION, executed rather than grepped: issue A (lower number,
#      opens first) closes AFTER issue B (higher number). Once B is recorded
#      (so the old watermark sits above A's number), the fixed
#      presence-check logic still records A on the next simulated tick.
#   3. The out-of-order issue is still caught even when it would have fallen
#      outside a naive fixed-count window (the scenario the date-based
#      search widening addresses) — modeled by directly exercising the
#      presence check that no longer depends on `--limit`/count at all.
#   4. Multiple out-of-order issues landing in the same tick are all
#      recorded.
#   5. (#16197) An issue recorded ONLY in a `work_log/WORK_LOG_YYYY-MM.md`
#      archive — a re-closed issue whose latest close is inside the lookback
#      but whose first close's row has already rotated out — is NOT
#      re-appended, the drop is logged with its number, and every entry stays
#      unique across the active file plus the archives (the conservation
#      property `work-docs check` enforces). Runs the REAL helper.
#
# Hermetic: pure jq/grep against a temp dir. No forge, network, or `gh` calls.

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

if ! command -v jq >/dev/null 2>&1; then
    echo "SKIP: jq not available"
    exit 0
fi

if [[ ! -f "$GUIDE_MD" ]]; then
    echo -e "${RED}FATAL${NC}: guide.md not found at $GUIDE_MD"
    exit 1
fi

SANDBOX="$(mktemp -d)"
cleanup() { rm -rf "$SANDBOX"; }
trap cleanup EXIT

# ---------------------------------------------------------------------------
# Test 1: guide.md wires a presence check (not a pure number filter) into the
# closed-issue path, and widens the query window past a fixed --limit 50.
# ---------------------------------------------------------------------------
echo "Test 1: guide.md uses a presence check and a widened closed-issue window"

assert_grep '^work_log_has_issue\(\) \{' "$GUIDE_MD" \
    "work_log_has_issue() is defined"
assert_grep 'if ! work_log_has_issue' "$GUIDE_MD" \
    "update_work_log() gates new issue candidates through work_log_has_issue()"
# #6097 updated this assertion: the date-bounded window is no longer a
# literal `--search "closed:>=$since"` inlined at the call site — it is
# built inside the shared `_fetch_complete()` (see
# test-guide-work-log-issue-pagination.sh for that mechanism's own
# regression coverage) as `${date_field}:>=${start}`, called via
# `fetch_closed_issues_complete()` from
# `update_work_log()` with `$since` as the start argument. Either form is
# still "bounded by date, not just a fixed --limit" in substance.
assert_grep 'search_range="\$\{date_field\}:>=\$\{start\}"' "$GUIDE_MD" \
    "the closed-issue query is bounded by date, not just a fixed --limit"
assert_grep '\^- \\\*\\\*Issue #\$\{1\}\(\\\*\\\* \| \\\(closed\\\)\\\*\\\*:\)' "$GUIDE_MD" \
    "work_log_has_issue() is anchored to the bullet lead-in, not a bare substring scan (#6087)"
assert_grep 'fetch_closed_issues_complete "\$since"' "$GUIDE_MD" \
    "update_work_log() passes \$since as the date-window start into the closed-issue fetch"

# update_work_log() must no longer filter issue candidates with a number
# watermark comparison.
if grep -qE 'select\(\.number > \$last_issue\)' "$GUIDE_MD"; then
    fail "update_work_log() still filters issues with a .number > \$last_issue watermark"
else
    pass "update_work_log() no longer filters issues with a .number > \$last_issue watermark"
fi

# ---------------------------------------------------------------------------
# Reconstruct the fixed pipeline: candidates are date-bounded (NOT
# number-filtered), then gated one by one through a presence check mirroring
# work_log_has_issue().
# ---------------------------------------------------------------------------

# work_log_has_issue(), verbatim in behavior (post-#6087, post-#15820):
# anchored to the bullet lead-in and to whichever text follows the number
# (`^- **Issue #N** ` or `^- **Issue #N (closed)**:`), not a bare substring
# scan of the whole file — see Test 5 below for the title-substring
# false-positive regression this anchoring fixes, and Test 6 for the
# second-spelling regression, which runs the REAL function from guide.md.
work_log_has_issue() {
    local n="$1" work_log="$2"
    grep -qE "^- \*\*Issue #${n}(\*\* | \(closed\)\*\*:)" "$work_log" 2>/dev/null
}

# Mirror of update_work_log()'s fixed issue path: $1 = the closed-issue JSON
# gh would have returned for the query window (date-bounded, NOT limited by a
# fixed --number cutoff), $2 = the WORK_LOG.md path to presence-check
# against. Number order plays no role.
new_issues() {
    local candidates work_log="$2" out="[]"
    candidates=$(printf '%s\n' "$1" | jq -c 'sort_by(.closedAt) | reverse')
    while IFS= read -r issue_json; do
        [[ -z "$issue_json" ]] && continue
        local n
        n=$(printf '%s' "$issue_json" | jq -r '.number')
        if ! work_log_has_issue "$n" "$work_log"; then
            out=$(printf '%s\n' "$out" | jq -c --argjson issue "$issue_json" '. + [$issue]')
        fi
    done < <(printf '%s\n' "$candidates" | jq -c '.[]')
    printf '%s\n' "$out"
}

work_log_max_issue() {
    { grep -oE 'Issue #[0-9]+' "$1" 2>/dev/null | grep -oE '[0-9]+'; echo 0; } | sort -rn | head -1
}

# ---------------------------------------------------------------------------
# Test 2: THE REGRESSION — issue A (lower number, closes last) is dropped by
# the old watermark once issue B (higher number, closes first) is recorded.
# The fixed presence-check logic still records A.
# ---------------------------------------------------------------------------
echo ""
echo "Test 2: an out-of-order-closed issue is still recorded"

WORK_LOG="$SANDBOX/WORK_LOG.md"
cat > "$WORK_LOG" <<'EOF'
# Work Log

### 2026-08-06

- **Issue #5525** (closed): feat(fleet): add `fleet roll`
EOF

OLD_WATERMARK="$(work_log_max_issue "$WORK_LOG")"
assert_eq "$OLD_WATERMARK" "5525" \
    "watermark already sits above issue A's number (5510 < 5525) after B was recorded"

# Under the OLD (buggy) `.number > $last_issue` filter, issue A could NEVER
# be selected again: 5510 > 5525 is false, permanently.
OLD_FILTER_KEEPS_A=$(jq -n --arg n "5510" '($n | tonumber) > 5525')
assert_eq "$OLD_FILTER_KEEPS_A" "false" \
    "sanity check: the old number filter would have permanently excluded issue A"

# The next tick's closed-issue query window (date-bounded, includes both
# issues regardless of number order):
NEW_CANDIDATES=$(jq -n '[
  {number: 5510, title: "fix: a blocked issue that stayed open a long time", closedAt: "2026-08-06T09:30:06Z"},
  {number: 5525, title: "feat(fleet): add `fleet roll`",                    closedAt: "2026-08-06T05:01:50Z"}
]')

RESULT="$(new_issues "$NEW_CANDIDATES" "$WORK_LOG")"
assert_eq "$(printf '%s' "$RESULT" | jq 'length')" "1" \
    "exactly one candidate is new (B is already recorded, A is not)"
assert_eq "$(printf '%s' "$RESULT" | jq -r '.[0].number')" "5510" \
    "the fixed presence-check logic recovers issue A (#5510) despite its lower number"

# Simulate the append, and confirm the presence check now finds A too.
{
    printf '\n### 2026-08-06\n\n'
    printf '%s\n' "$RESULT" | jq -r '.[] | "- **Issue #\(.number)** (closed): \(.title)"'
} >> "$WORK_LOG"

if work_log_has_issue "5510" "$WORK_LOG"; then
    pass "Issue #5510 is now present in WORK_LOG.md after the simulated tick"
else
    fail "Issue #5510 was not written to WORK_LOG.md"
fi

# ---------------------------------------------------------------------------
# Test 3: edge case — the out-of-order issue would have fallen outside a
# naive fixed-count `--limit 50` window entirely. The presence check has no
# concept of "window position": it only asks "is this literally recorded
# yet?", so it still recovers the issue when handed a broader, date-bounded
# candidate set that a count-only query might have excluded it from.
# ---------------------------------------------------------------------------
echo ""
echo "Test 3: an out-of-order issue that a fixed-count window would have missed is still caught"

WORK_LOG2="$SANDBOX/WORK_LOG2.md"
cat > "$WORK_LOG2" <<'EOF'
# Work Log

### 2026-08-06

- **Issue #5600** (closed): some later, unrelated issue
EOF

# Simulate 60 intervening issues closing after the out-of-order issue A
# (#5510) but before this tick, plus the already-recorded issue #5600. A
# fixed `--limit 50 --state closed` query (no date bound) sorted
# newest-first would truncate before ever reaching #5510. The date-bounded
# query the fix uses has no such count ceiling, so it still surfaces #5510.
WIDE_CANDIDATES=$(jq -n '
  [{number: 5510, title: "fix: a blocked issue that stayed open a long time",
    closedAt: "2026-08-06T09:30:06Z"}]
  + [range(5541; 5601) | {
      number: .,
      title: "unrelated closed issue",
      closedAt: "2026-08-06T06:00:00Z"
    }]
')
assert_eq "$(printf '%s' "$WIDE_CANDIDATES" | jq 'length')" "61" \
    "fixture models 61 candidates closed since A, i.e. beyond a --limit 50 cutoff"

RESULT2="$(new_issues "$WIDE_CANDIDATES" "$WORK_LOG2")"
assert_eq "$(printf '%s' "$RESULT2" | jq '[.[] | select(.number == 5510)] | length')" "1" \
    "issue #5510 survives even inside a 61-candidate window a --limit 50 count would have truncated"

# ---------------------------------------------------------------------------
# Test 4: multiple out-of-order issues landing in the same tick are all kept.
# ---------------------------------------------------------------------------
echo ""
echo "Test 4: multiple out-of-order issues in one tick are all recorded"

WORK_LOG3="$SANDBOX/WORK_LOG3.md"
cat > "$WORK_LOG3" <<'EOF'
# Work Log

### 2026-08-06

- **Issue #5490** (closed): some already-recorded, higher-numbered issue
EOF

MULTI_CANDIDATES=$(jq -n '[
  {number: 5470, title: "Issue A: opened first, closed last",  closedAt: "2026-08-06T09:00:00Z"},
  {number: 5480, title: "Issue B: opened second, closed mid",  closedAt: "2026-08-06T08:00:00Z"},
  {number: 5490, title: "some already-recorded, higher-numbered issue", closedAt: "2026-08-06T07:00:00Z"}
]')

RESULT3="$(new_issues "$MULTI_CANDIDATES" "$WORK_LOG3")"
assert_eq "$(printf '%s' "$RESULT3" | jq 'length')" "2" \
    "both out-of-order issues (5470, 5480) are kept; the already-recorded one (5490) is dropped"
assert_eq "$(printf '%s' "$RESULT3" | jq -c '[.[].number] | sort')" "[5470,5480]" \
    "the two out-of-order issue numbers are exactly the ones recovered"

# ---------------------------------------------------------------------------
# Test 5: THE #6087 REGRESSION — a closed issue's number appearing only
# INSIDE another entry's title text must not false-positive the presence
# check. Reproduces the exact #6058/#5895 shape: issue #6058's own title
# contains the literal substring "Issue #5895", but #5895 never received its
# own genuine WORK_LOG.md bullet entry. An unanchored `grep -oE 'Issue
# #[0-9]+' | grep -qx` scan over the whole file would find "5895" as a
# substring match and incorrectly report it as already logged, permanently
# suppressing #5895's own entry. The anchored presence check must return
# false for #5895 here.
# ---------------------------------------------------------------------------
echo ""
echo "Test 5: an issue number appearing only inside another entry's title text is not a false-positive match (#6087)"

WORK_LOG5="$SANDBOX/WORK_LOG5.md"
cat > "$WORK_LOG5" <<'EOF'
# Work Log

### 2026-08-12

- **Issue #6058** (closed): Issue #5895 flaps between loom:building and loom:issue despite an open, operator-held implementing PR (#5904)
EOF

# Sanity check: the raw, unanchored repro from the issue body DOES
# false-match (illustrating the bug in generic grep-over-the-whole-file
# usage) — this is the shape the fix must NOT rely on.
if grep -oE 'Issue #[0-9]+' "$WORK_LOG5" | grep -oE '[0-9]+' | grep -qx "5895"; then
    pass "sanity check: an unanchored substring scan over the whole file does false-match #5895 (illustrates the bug)"
else
    fail "sanity check: expected the raw unanchored repro to false-match #5895"
fi

# The actual fixed work_log_has_issue() (anchored to the bullet lead-in)
# must NOT be fooled by #5895 appearing inside #6058's title text.
if work_log_has_issue "5895" "$WORK_LOG5"; then
    fail "work_log_has_issue() false-positived on #5895 (appears only inside #6058's title text)"
else
    pass "work_log_has_issue() correctly reports #5895 as NOT present (only appears inside #6058's title)"
fi

# #6058 itself, which genuinely has its own bullet entry, must still be
# found present.
if work_log_has_issue "6058" "$WORK_LOG5"; then
    pass "work_log_has_issue() still correctly finds #6058's own genuine bullet entry"
else
    fail "work_log_has_issue() failed to find #6058's own genuine bullet entry"
fi

# ---------------------------------------------------------------------------
# Test 6: THE #15820 REGRESSION — run against the REAL work_log_has_issue()
# extracted from guide.md, never a copy. The check used to anchor on the
# `** ` right after the number, which is only one of the two spellings a
# closed-issue bullet is written in:
#     - **Issue #1302** (closed): Title    (the documented write format)
#     - **Issue #1302 (closed)**: Title    (also written by real ticks)
# The second read as "absent", so the next tick re-appended it as a duplicate
# (14 in one downstream PR). Both spellings must count as recorded, while the
# #6087 guarantees hold: a longer number that merely extends it (#13021), or
# a number that only appears inside ANOTHER entry's title, is not a hit.
# ---------------------------------------------------------------------------
echo ""
echo "Test 6: both closed-issue bullet spellings count as recorded (#15820), against the real function from guide.md"

extract_fn() { awk -v n="$1" '$0 ~ "^"n"\\(\\) \\{" {p=1} p {print} p && /^}/ {exit}' "$GUIDE_MD"; }
REAL_FN="$SANDBOX/real_fn.sh"
# The helpers fall back to $WORK_LOG_ARCHIVE_GLOB (#16197), so carry that
# constant along: without it the archive read would silently miss under `set -u`.
{ extract_fn work_log_has_pr; extract_fn work_log_has_issue; grep -m1 '^WORK_LOG_ARCHIVE_GLOB=' "$GUIDE_MD"; } > "$REAL_FN"
if [[ "$(grep -c '^work_log_has_' "$REAL_FN")" -eq 2 ]]; then
    pass "the real work_log_has_pr() and work_log_has_issue() were extracted from guide.md"
else
    fail "could not extract the real presence checks from guide.md"
fi

# The extracted functions read "$DOCS_WT/WORK_LOG.md" and ignore any extra
# argument, so each fixture is its own directory. Usage: real_has <fn> <docs_wt> <n>
real_has() { (source "$REAL_FN"; DOCS_WT="$2" "$1" "$3"); }

WT6="$SANDBOX/wt6"; mkdir -p "$WT6"
cat > "$WT6/WORK_LOG.md" <<'EOF'
# Work Log

### 2026-11-25

- **Issue #1302 (closed)**: Honor --image in fpga/play_song.py render instead of silently rendering R1 for --image r2
- **Issue #1294** (closed): a spelling the check always recognised
- **Issue #1305** (closed): a title that mentions Issue #1317
- **PR #1302**: a merged PR sharing the number
EOF

if real_has work_log_has_issue "$WT6" 1302; then
    pass "spelling \`- **Issue #1302 (closed)**: T\` is reported as present"
else
    fail "spelling \`- **Issue #1302 (closed)**: T\` is reported as ABSENT (the #15820 duplicate bug)"
fi
if real_has work_log_has_issue "$WT6" 1294; then
    pass "spelling \`- **Issue #1294** (closed): T\` is still reported as present"
else
    fail "spelling \`- **Issue #1294** (closed): T\` is no longer reported as present"
fi
if real_has work_log_has_issue "$WT6" 1317; then
    fail "work_log_has_issue() false-positived on #1317 (it appears only inside #1305's title text)"
else
    pass "work_log_has_issue() correctly reports #1317 as NOT present (only appears inside #1305's title)"
fi

WT7="$SANDBOX/wt7"; mkdir -p "$WT7"
cat > "$WT7/WORK_LOG.md" <<'EOF'
# Work Log

### 2026-11-25

- **Issue #13021** (closed): a longer number
- **Issue #13021 (closed)**: the same longer number in the second spelling
EOF
if real_has work_log_has_issue "$WT7" 1302; then
    fail "work_log_has_issue(1302) matched a #13021 bullet"
else
    pass "work_log_has_issue(1302) does not match a #13021 bullet in either spelling"
fi
if real_has work_log_has_issue "$WT7" 13021; then
    pass "work_log_has_issue(13021) still finds the longer number's own bullet"
else
    fail "work_log_has_issue(13021) failed to find the longer number's own bullet"
fi

# What a tick would append, modeled on update_work_log()'s issue path: only
# the genuinely unrecorded issue survives the presence check.
APPENDED6=""
for n in 1302 1294 1317; do
    real_has work_log_has_issue "$WT6" "$n" || APPENDED6="$APPENDED6 $n"
done
assert_eq "$APPENDED6" " 1317" \
    "a tick appends only the unrecorded issue (#1317); neither recorded spelling is re-appended as a duplicate"

if real_has work_log_has_pr "$WT6" 1302; then
    pass "work_log_has_pr() is unchanged: still finds \`- **PR #1302**: T\`"
else
    fail "work_log_has_pr() no longer finds \`- **PR #1302**: T\`"
fi

# ---------------------------------------------------------------------------
# Test 7: THE #16197 REGRESSION — an issue recorded ONLY in a
# `work_log/WORK_LOG_YYYY-MM.md` archive whose LATEST close falls inside the
# lookback window must NOT be re-appended. GitHub's `closed:` qualifier follows
# the latest close, so a reopen-then-close puts a months-old first close back
# into the tick's candidate query while the row written for that first close
# has already rotated out of the active file. The active-file-only read this
# replaced saw such an issue as "absent", appended a duplicate under a new
# date block, and the duplicate then failed `loom-daemon work-docs archive`'s
# conservation dry run ("entries appear more than once") on every later tick
# until it was removed by hand. Runs the REAL helpers from guide.md.
# ---------------------------------------------------------------------------
echo ""
echo "Test 7: an archive-only issue inside the lookback is not re-appended (#16197), against the real function from guide.md"

WT8="$SANDBOX/wt8"; mkdir -p "$WT8/work_log"
cat > "$WT8/work_log/WORK_LOG_2026-09.md" <<'EOF'
# Work Log Archive — 2026-09

### 2026-09-18

- **Issue #8509** (closed): first close, already rotated out
- **Issue #8779 (closed)**: first close, second bullet spelling
- **Issue #85091** (closed): a longer number that extends #8509
- **Issue #9001** (closed): a title that mentions Issue #7007
- **PR #8509**: a merged PR sharing the number
EOF
cat > "$WT8/WORK_LOG.md" <<'EOF'
# Work Log

### 2026-11-25

- **Issue #12000** (closed): an ordinary, still-active entry
EOF

# Both bullet spellings count when the entry lives only in an archive.
if real_has work_log_has_issue "$WT8" 8509; then
    pass "work_log_has_issue(8509) finds an archive-only \`- **Issue #8509** (closed): T\` row"
else
    fail "work_log_has_issue(8509) reported an archive-only row as ABSENT (the #16197 re-append bug)"
fi
if real_has work_log_has_issue "$WT8" 8779; then
    pass "work_log_has_issue(8779) finds an archive-only second-spelling row (#15820 holds in archives too)"
else
    fail "work_log_has_issue(8779) reported an archive-only second-spelling row as ABSENT"
fi
if real_has work_log_has_pr "$WT8" 8509; then
    pass "work_log_has_pr(8509) also finds its archive-only row"
else
    fail "work_log_has_pr(8509) reported an archive-only row as ABSENT"
fi
if real_has work_log_has_issue "$WT8" 12000; then
    pass "an ordinary active-file entry is still found"
else
    fail "an ordinary active-file entry is no longer found"
fi

# The #6087 / #15820 guards hold inside archives: a longer number that merely
# extends the asked-for one, or a number that appears only in another entry's
# title, is not a hit; the longer number's own row is.
EMPTY_WT="$SANDBOX/empty-wt"; mkdir -p "$EMPTY_WT"
if real_has work_log_has_issue "$EMPTY_WT" 8509; then
    fail "work_log_has_issue(8509) matched with no WORK_LOG.md and no archive at all"
else
    pass "no WORK_LOG.md and no archive at all is a miss"
fi
mkdir -p "$EMPTY_WT/work_log"
cat > "$EMPTY_WT/work_log/WORK_LOG_2026-01.md" <<'EOF'
- **Issue #85091** (closed): a longer number
- **Issue #9001** (closed): a title that mentions Issue #7007
EOF
if real_has work_log_has_issue "$EMPTY_WT" 8509; then
    fail "work_log_has_issue(8509) matched an archive bullet for #85091"
else
    pass "work_log_has_issue(8509) does not match an archive bullet for #85091 (longer number)"
fi
if real_has work_log_has_issue "$EMPTY_WT" 7007; then
    fail "work_log_has_issue(7007) false-positived on a number inside an archive entry's title"
else
    pass "work_log_has_issue(7007) is not a hit for a title-text mention inside an archive"
fi
if real_has work_log_has_issue "$EMPTY_WT" 85091; then
    pass "work_log_has_issue(85091) still finds the longer number's own archive row"
else
    fail "work_log_has_issue(85091) failed to find the longer number's own archive row"
fi

# Only the exact archive pattern is read: strays in work_log/ do not count
# (mirrors create_docs_pr()'s by-pattern staging).
printf -- '- **Issue #5555** (closed): a stray note\n' > "$WT8/work_log/notes.md"
printf -- '- **Issue #5556** (closed): a stray malformed archive name\n' > "$WT8/work_log/WORK_LOG_2026-9.md"
if real_has work_log_has_issue "$WT8" 5555 || real_has work_log_has_issue "$WT8" 5556; then
    fail "a stray work_log/ file that does not match WORK_LOG_ARCHIVE_GLOB was read"
else
    pass "stray work_log/ files that do not match the archive pattern are not read"
fi

# No work_log/ directory at all: an active hit still works and an archive-only
# number is a clean miss (exit 1), not an error.
WT9="$SANDBOX/wt9"; mkdir -p "$WT9"; cp "$WT8/WORK_LOG.md" "$WT9/WORK_LOG.md"
ERR9="$SANDBOX/err9"
if real_has work_log_has_issue "$WT9" 12000 2>"$ERR9" && [[ ! -s "$ERR9" ]]; then
    pass "with no work_log/ directory an active-file hit still succeeds, silently"
else
    fail "an active-file hit broke when work_log/ is absent (stderr: $(cat "$ERR9"))"
fi
real_has work_log_has_issue "$WT9" 8509 2>"$ERR9"; RC9=$?
if [[ "$RC9" -eq 1 && ! -s "$ERR9" ]]; then
    pass "with no work_log/ directory an archive-only number is a clean miss (exit 1, no stderr)"
else
    fail "absent work_log/ is not a clean miss (rc=$RC9, stderr: $(cat "$ERR9"))"
fi

# What a tick appends, modeled on update_work_log()'s issue path with the REAL
# helper and the same two-way branch the call site uses: keep when absent,
# log when found only in an archive, stay silent on an ordinary active hit.
# The candidate set is what `closed:>=<since>` returns — both re-closed issues
# have their latest close inside the lookback, so both are candidates.
# (`${WORK_LOG_FOUND_IN:-}` so that a helper which never sets it — the
# pre-#16197 one — makes this model fail on the appended set, not on `set -u`.)
TICK7=$(jq -n '[
  {number: 8509,  title: "first close, already rotated out",   closedAt: "2026-11-01T03:25:00Z"},
  {number: 8779,  title: "first close, second bullet spelling", closedAt: "2026-11-01T03:25:00Z"},
  {number: 12000, title: "an ordinary, still-active entry",     closedAt: "2026-11-25T10:00:00Z"},
  {number: 13000, title: "a genuinely new closure",             closedAt: "2026-11-30T09:00:00Z"}
]')
# shellcheck disable=SC2034  # read by the sourced presence checks
RESULT7="$( DOCS_WT="$WT8"; source "$REAL_FN"; APPENDED=""; LOGGED=""
    while IFS= read -r issue_json; do
        [[ -z "$issue_json" ]] && continue
        n=$(printf '%s' "$issue_json" | jq -r '.number')
        if ! work_log_has_issue "$n"; then
            APPENDED="$APPENDED $n"
        elif [ "${WORK_LOG_FOUND_IN:-}" = archive ]; then
            LOGGED="$LOGGED $n"
        fi
    done < <(printf '%s\n' "$TICK7" | jq -c '.[]')
    printf '%s\n%s\n' "$APPENDED" "$LOGGED" )"
APPENDED7="$(printf '%s\n' "$RESULT7" | sed -n '1p')"
LOGGED7="$(printf '%s\n' "$RESULT7" | sed -n '2p')"
assert_eq "$APPENDED7" " 13000" \
    "the tick appends only the genuinely new issue; neither archive-only re-closure is re-appended"
assert_eq "$LOGGED7" " 8509 8779" \
    "each archive-only drop is logged with its number (the active-file hit is not)"

# Conservation: write what the tick kept (and only that), then every issue
# number must appear exactly once across the active file plus the archives —
# the property `loom-daemon work-docs check` enforces and `archive --dry-run`
# refuses on. Before the fix the two re-closed issues were "kept" as well, and
# each then counted twice: the exact "entries appear more than once" dry-run
# error that wedged rotation.
{
    printf '\n### 2026-11-30\n\n'
    for n in $APPENDED7; do
        printf '%s\n' "$TICK7" | jq -r --argjson n "$n" '.[] | select(.number == $n) | "- **Issue #\(.number)** (closed): \(.title)"'
    done
} >> "$WT8/WORK_LOG.md"
for n in 8509 8779 12000 13000; do
    COUNT7="$(grep -hE "^- \*\*Issue #${n}(\*\* | \(closed\)\*\*:)" "$WT8/WORK_LOG.md" "$WT8"/work_log/WORK_LOG_[0-9][0-9][0-9][0-9]-[0-9][0-9].md | wc -l | tr -d ' ')"
    assert_eq "$COUNT7" "1" "after the tick, Issue #$n appears exactly once across the work-docs set"
done

# The call site carries the same two-way branch, for issues and PRs alike, and
# the helpers read the archives through the one shared archive pattern.
assert_grep 'elif \[ "\$WORK_LOG_FOUND_IN" = archive \]' "$GUIDE_MD" \
    "update_work_log() has the archive-only drop branch"
assert_grep 'WORK_LOG: issue #\$n is already recorded in a work_log/ archive; not re-appending' "$GUIDE_MD" \
    "an archive-only issue drop is logged with its number"
assert_grep 'WORK_LOG: PR #\$n is already recorded in a work_log/ archive; not re-appending' "$GUIDE_MD" \
    "an archive-only PR drop is logged with its number"
assert_grep 'grep -qE "\$pattern" "\$DOCS_WT"/\$WORK_LOG_ARCHIVE_GLOB' "$GUIDE_MD" \
    "the presence checks read the archives through WORK_LOG_ARCHIVE_GLOB (exact pattern, no stray files)"
if grep -q 'read ONLY the active' "$GUIDE_MD"; then
    fail "guide.md still documents the presence checks as reading ONLY the active file"
else
    pass "guide.md no longer documents the presence checks as active-file-only"
fi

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
