#!/usr/bin/env bash
# test-champion-epic-umbrella-hash-normalization.sh - Regression test for #17553
#
# THE FAILURE MODE THIS GUARDS AGAINST
#
# champion-epic-standdown.md §0.5b dedupes its "Epic Already Decomposed —
# Tracking Only" note on `<!-- champion:epic-tracking-umbrella:body-<key> -->`,
# and until #17553 <key> was the guard's raw title + body hash. GitHub rewrites
# a `- [ ] #N` task-list entry to `- [x] #N` when #N closes (and back when it
# reopens), so a task-list epic's raw hash moved with every child event and
# each move bought one more note: eight stand-down notes on one downstream
# task-list epic, none of them after an edit.
#
# WHAT THIS SUITE DOES
#
# It runs the SHIPPED code, nothing copied from the prompts: `_sha256` and the
# guard's `BODY_HASH=` statement are extracted from champion-epic.md's
# "Idempotency Guard" block, Step 4's `BODY_HASH=` line from its escalation
# comment, and the whole §0.5b block from champion-epic-standdown.md, against a
# stubbed post-comment.sh. So removing the checkbox normalisation, or adding
# one to the rejection hash, fails here even though every copied string still
# matches.
#
#   1. AC 1 -- checkbox state does not move the umbrella key.
#   2. AC 2 -- every text change still does.
#   3. AC 3 -- a child close, then a reopen, on a noted body posts nothing.
#   4. AC 4 -- the rejection hash stays raw at both of its sites.
#   5. AC 5 -- a body noted under the old raw-hash marker is not re-noted.
#   6. AC 8 -- §0.5b and the §0.5c table say which entries the key ignores.
#   7. A fenced example is text: editing it moves the key, a real flip does not.
#   8. The key is derived in a shell the guard never ran in, and a key that
#      cannot be derived ends the pass with nothing matched or posted.
#
# The fixed vectors in Test 4 are sha256 values, so this suite needs sha256sum
# or shasum (the guard's own `cksum` last resort is not sha256 and would not
# reproduce them).
#
# Hermetic: file reads, jq over inline fixtures, a mktemp -d fixture dir. No
# forge/network. Requires jq. No `set -o pipefail` on purpose (#7790).

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# Role prompts are shipped (installed at .claude/commands/loom), so resolve the
# installed path first, then the defaults/ source tree (#6194 / #6241).
if [[ -d "$REPO_ROOT/.claude/commands/loom" ]]; then
    ROLE_DIR="$REPO_ROOT/.claude/commands/loom"
else
    ROLE_DIR="$REPO_ROOT/defaults/.claude/commands/loom"
fi
CHAMPION_EPIC="$ROLE_DIR/champion-epic.md"
CHAMPION_EPIC_STANDDOWN="$ROLE_DIR/champion-epic-standdown.md"

for f in "$CHAMPION_EPIC" "$CHAMPION_EPIC_STANDDOWN"; do
    if [[ ! -f "$f" ]]; then
        echo "FATAL: shipped file not found: $f" >&2
        exit 1
    fi
done
if ! command -v jq >/dev/null 2>&1; then
    echo "FATAL: jq is required by this suite but was not found on PATH" >&2
    exit 1
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# differs <a> <b> <msg>: the inverse of assert_eq, which lib/assert.sh lacks.
differs() {
    if [[ "$1" != "$2" ]]; then pass "$3"; else fail "$3 (both '$1')"; fi
}

# --- extraction: the shipped statements, never a copy -----------------------

# The guard's portable sha256 helper, from its definition line to the brace.
guard_sha_fn() {
    awk '/^_sha256\(\) \{/{p=1} p{print} p&&/^\}/{exit}' "$1"
}

# The guard's line-continued `BODY_HASH=` statement, plus the
# `VERDICT_MARKER=` line that keys the rejection marker on it.
guard_hash_stmts() {
    awk '/^BODY_HASH=/{p=1} p{print} p&&/^VERDICT_MARKER=/{exit}' "$1"
}

# Step 4's escalation comment re-derives the hash after `operator-decision
# apply` rewrote the body: one `&&`-continued assignment, returned without the
# leading `&& ` and the trailing line continuation.
step4_hash_stmt() {
    local line
    line="$(awk '/^ *&& BODY_HASH=\$\(printf/{print; exit}' "$1")"
    line="${line#*&& }"
    printf '%s\n' "${line% \\}"
}

# The first ```bash block of §0.5b: the whole stand-down decision.
standdown_block() {
    awk '/^## 0\.5b\./{s=1; next} s && /^```bash/{f=1; next} f && /^```$/{exit} f{print}' "$1"
}

echo "================================"
echo "test-champion-epic-umbrella-hash-normalization.sh (#17553)"
echo "================================"

FIXTURE_DIR="$(mktemp -d)"
trap 'rm -rf "$FIXTURE_DIR"' EXIT

# An isolated worktree-shaped dir: §0.5b posts through
# ./.loom/scripts/post-comment.sh, so the stub records the call and captures
# the body instead of touching any forge.
WORK="$FIXTURE_DIR/work"
mkdir -p "$WORK/.loom/scripts"
cat >"$WORK/.loom/scripts/post-comment.sh" <<'STUB'
#!/usr/bin/env bash
# post-comment.sh <number> --body <text>
n="$1"; shift
body=""
while [ $# -gt 0 ]; do
    case "$1" in --body) body="$2"; shift 2 ;; *) shift ;; esac
done
printf '%s\n' "$body" >"${LOOM_TEST_POSTED:?}"
echo "post-comment.sh $n" >>"${LOOM_TEST_POST_LOG:?}"
STUB
chmod +x "$WORK/.loom/scripts/post-comment.sh"

SHA_FN="$FIXTURE_DIR/sha.sh"
GUARD_HASH="$FIXTURE_DIR/guard-hash.sh"
STEP4_HASH="$FIXTURE_DIR/step4-hash.sh"
STANDDOWN_BLOCK="$FIXTURE_DIR/standdown.sh"
guard_sha_fn "$CHAMPION_EPIC" >"$SHA_FN"
guard_hash_stmts "$CHAMPION_EPIC" >"$GUARD_HASH"
step4_hash_stmt "$CHAMPION_EPIC" >"$STEP4_HASH"
standdown_block "$CHAMPION_EPIC_STANDDOWN" >"$STANDDOWN_BLOCK"

if [[ -s "$SHA_FN" && -s "$GUARD_HASH" && -s "$STEP4_HASH" && -s "$STANDDOWN_BLOCK" ]] \
    && bash -n "$SHA_FN" && bash -n "$GUARD_HASH" && bash -n "$STEP4_HASH" && bash -n "$STANDDOWN_BLOCK" \
    && [[ "$(head -n 1 "$STEP4_HASH")" == 'BODY_HASH=$(printf'* ]] \
    && grep -q 'UMBRELLA_MARKER=' "$STANDDOWN_BLOCK"; then
    pass "extracted _sha256, the guard's BODY_HASH statement, Step 4's BODY_HASH line and the §0.5b block from the shipped files"
else
    fail "could not extract the shipped hash statements or the §0.5b block (every later assertion is unreliable)"
fi

# --- drivers ---------------------------------------------------------------

# The guard's $BODY_HASH for one epic, straight from the extracted statement.
guard_body_hash() { # <title> <body>
    EPIC_JSON="$(jq -nc --arg t "$1" --arg b "$2" '{title:$t, body:$b}')" \
        bash -c 'source "$1"; source "$2"; printf "%s" "${BODY_HASH:-}"' _ "$SHA_FN" "$GUARD_HASH"
}

# The guard's $VERDICT_MARKER for the same epic.
guard_verdict_marker() { # <title> <body>
    EPIC_JSON="$(jq -nc --arg t "$1" --arg b "$2" '{title:$t, body:$b}')" \
        bash -c 'source "$1"; source "$2"; printf "%s" "${VERDICT_MARKER:-}"' _ "$SHA_FN" "$GUARD_HASH"
}

# Step 4's re-derived $BODY_HASH for the `gh issue view <n> --json title,body`
# output it stores in $J.
step4_body_hash() { # <issue json>
    J="$1" bash -c 'source "$1"; source "$2"; printf "%s" "${BODY_HASH:-}"' _ "$SHA_FN" "$STEP4_HASH"
}

# One Champion pass over one epic: the guard's hash statement first, as in a
# real pass, then the shipped §0.5b block with Step 0.5's inputs. Leaves
# POSTED (yes|no), PASS_OUT and POSTED_BODY behind.
standdown_pass() { # <title> <body> <comments, gh issue view shape>
    local title="$1" body="$2" comments="$3"
    PASS_OUT=""; POSTED_BODY=""
    : >"$WORK/post.log"
    ( cd "$WORK" && \
      EPIC_NUMBER=282 \
      EPIC_JSON="$(jq -nc --arg t "$title" --arg b "$body" --argjson c "$comments" '{title:$t, body:$b, comments:$c}')" \
      EPIC_CHILD_SOURCES=task-list EPIC_CHILD_STRONG_OPEN=8 EPIC_CHILD_STRONG_CLOSED=0 \
      IS_TRACKING_UMBRELLA=yes DEFAULT_BRANCH=main \
      LOOM_TEST_POSTED="$WORK/posted.txt" LOOM_TEST_POST_LOG="$WORK/post.log" \
      bash -c 'source "$1"; source "$2"; source "$3"' _ "$SHA_FN" "$GUARD_HASH" "$STANDDOWN_BLOCK" \
      >"$WORK/pass.out" 2>&1 )
    PASS_OUT="$(cat "$WORK/pass.out" 2>/dev/null)"
    if [[ -s "$WORK/post.log" ]]; then
        POSTED=yes
        POSTED_BODY="$(cat "$WORK/posted.txt" 2>/dev/null)"
    else
        POSTED=no
    fi
}

# The same pass in a FRESH shell that never ran the guard: only the guard's
# $BODY_HASH value is carried across (as an agent running each block in its own
# Bash call would), never its `_sha256` function. PATH is $3 when given.
standdown_pass_fresh() { # <title> <body> <comments> [PATH]
    local title="$1" body="$2" comments="$3" path="${4:-$PATH}" raw
    raw="$(guard_body_hash "$title" "$body")"
    standdown_pass_raw "$title" "$body" "$comments" "$raw" "$path"
}

# As standdown_pass_fresh, with the carried $BODY_HASH given explicitly.
standdown_pass_raw() { # <title> <body> <comments> <BODY_HASH> [PATH]
    local title="$1" body="$2" comments="$3" raw="$4" path="${5:-$PATH}" json
    PASS_OUT=""; POSTED_BODY=""
    : >"$WORK/post.log"; rm -f "$WORK/posted.txt"
    json="$(jq -nc --arg t "$title" --arg b "$body" --argjson c "$comments" '{title:$t, body:$b, comments:$c}')"
    ( cd "$WORK" && \
      PATH="$path" EPIC_NUMBER=282 EPIC_JSON="$json" BODY_HASH="$raw" \
      EPIC_CHILD_SOURCES=task-list EPIC_CHILD_STRONG_OPEN=8 EPIC_CHILD_STRONG_CLOSED=0 \
      IS_TRACKING_UMBRELLA=yes DEFAULT_BRANCH=main \
      LOOM_TEST_POSTED="$WORK/posted.txt" LOOM_TEST_POST_LOG="$WORK/post.log" \
      "$BASH" -c 'source "$1"' _ "$STANDDOWN_BLOCK" \
      >"$WORK/pass.out" 2>&1 )
    PASS_OUT="$(cat "$WORK/pass.out" 2>/dev/null)"
    if [[ -s "$WORK/post.log" ]]; then
        POSTED=yes
        POSTED_BODY="$(cat "$WORK/posted.txt" 2>/dev/null)"
    else
        POSTED=no
    fi
}

# The umbrella marker on the note a FIRST pass posts for this body. A pass
# that posts nothing yields a value unique to the body, so a broken block can
# never read as "same marker" for two different bodies.
umbrella_marker_of() { # <title> <body>
    standdown_pass "$1" "$2" '[]'
    if [[ "$POSTED" == yes ]]; then
        head -n 1 <<<"$POSTED_BODY"
    else
        printf 'NO-NOTE(%s)' "$(printf '%s' "$2" | cksum)"
    fi
}

# One trusted comment carrying a stand-down note whose first line is $1.
noted() { # <marker line>
    jq -nc --arg m "$1" '[{authorAssociation: "MEMBER", body: ($m + "\n**Champion: Epic Already Decomposed — Tracking Only**")}]'
}

# --- fixtures --------------------------------------------------------------
#
# A task-list tracking epic, shrunk: a line of prose, then task-list
# entries in every form discovery reads (`-` and `*`, with and without
# indentation, and no space after the box) plus a `+` bullet and a full issue
# URL, which discovery does not read but GitHub rewrites the same way.

TITLE="Tape-out tracking epic"
TASK_LINES=(
    '- [ ] #158'
    '- [ ] #160'
    '  * [ ] #161'
    '+ [ ] https://example.invalid/acme/widgets/issues/162'
    '- [ ]#163'
)

body_of() { # <task-list lines...>
    printf 'Ship the block.\n\n'
    printf '%s\n' "$@"
}

# Stored the way an issue body is stored: with a final newline.
BODY_OPEN="$(body_of "${TASK_LINES[@]}")"$'\n'
# #158 closes: GitHub ticks its box and touches nothing else.
BODY_CLOSED="$(body_of '- [x] #158' "${TASK_LINES[@]:1}")"$'\n'
BODY_CLOSED_UPPER="$(body_of '- [X] #158' "${TASK_LINES[@]:1}")"$'\n'
BODY_ALL_TICKED="$(body_of '- [x] #158' '- [X] #160' '  * [x] #161' \
    '+ [X] https://example.invalid/acme/widgets/issues/162' '- [x]#163')"$'\n'

MARKER_RE='^<!-- champion:epic-tracking-umbrella:body-[0-9a-f]{16} -->$'

# --- Test 1: AC 1 ----------------------------------------------------------
echo ""
echo "Test 1: checkbox state does not move the umbrella key (AC 1)"

M_OPEN="$(umbrella_marker_of "$TITLE" "$BODY_OPEN")"
if [[ "$M_OPEN" =~ $MARKER_RE ]]; then
    pass "a first pass posts one note whose first line is a 16-hex umbrella marker ($M_OPEN)"
else
    fail "a first pass did not post a well-formed umbrella marker (got '$M_OPEN')"
fi

# Control: the fixture reproduces the bug. Under the raw hash these two bodies
# differ, so a §0.5b without any normalisation fails the assertions below.
differs "$(guard_body_hash "$TITLE" "$BODY_OPEN")" "$(guard_body_hash "$TITLE" "$BODY_CLOSED")" \
    "control: the raw guard hash does move when #158 is ticked (the fixture reproduces #17553)"

assert_eq "$M_OPEN" "$(umbrella_marker_of "$TITLE" "$BODY_CLOSED")" \
    "- [x] #158 (child closed) posts the same marker as - [ ] #158"
assert_eq "$M_OPEN" "$(umbrella_marker_of "$TITLE" "$BODY_CLOSED_UPPER")" \
    "- [X] #158 (uppercase tick) posts the same marker"
assert_eq "$M_OPEN" "$(umbrella_marker_of "$TITLE" "$BODY_ALL_TICKED")" \
    "every entry ticked, across -, indented *, + and no-space forms and a full issue URL, posts the same marker"

# --- Test 2: AC 2 ----------------------------------------------------------
echo ""
echo "Test 2: every text change still moves the key (AC 2)"

M_TITLE="$(umbrella_marker_of "$TITLE (rev 2)" "$BODY_OPEN")"
M_PROSE="$(umbrella_marker_of "$TITLE" "$(printf 'Ship the block now.\n\n'; printf '%s\n' "${TASK_LINES[@]}")"$'\n')"
M_ADDED="$(umbrella_marker_of "$TITLE" "$(body_of "${TASK_LINES[@]}" '- [ ] #159')"$'\n')"
M_REMOVED="$(umbrella_marker_of "$TITLE" "$(body_of '- [ ] #158' "${TASK_LINES[@]:2}")"$'\n')"
M_REPOINTED="$(umbrella_marker_of "$TITLE" "$(body_of '- [ ] #159' "${TASK_LINES[@]:1}")"$'\n')"

differs "$M_TITLE" "$M_OPEN" "a title change yields a different marker"
differs "$M_PROSE" "$M_OPEN" "a prose change yields a different marker"
differs "$M_ADDED" "$M_OPEN" "a task-list entry added yields a different marker"
differs "$M_REMOVED" "$M_OPEN" "a task-list entry removed yields a different marker"
differs "$M_REPOINTED" "$M_OPEN" "an entry re-pointed from #158 to #159 yields a different marker"
assert_eq "6" "$(printf '%s\n' "$M_OPEN" "$M_TITLE" "$M_PROSE" "$M_ADDED" "$M_REMOVED" "$M_REPOINTED" \
    | LC_ALL=C sort -u | grep -c .)" \
    "the original and the five text changes give six distinct markers"

# --- Test 3: AC 3 ----------------------------------------------------------
echo ""
echo "Test 3: a child close, then a reopen, on a noted body posts nothing (AC 3)"

# A trusted comment carries the note posted at the earlier (open) state.
NOTED_OPEN="$(noted "$M_OPEN")"
standdown_pass "$TITLE" "$BODY_CLOSED" "$NOTED_OPEN"
assert_eq "no" "$POSTED" "#158 closes: no new note"
assert_contains "$PASS_OUT" "standing down silently" "...and that pass ends as a stand-down, not as an error"
standdown_pass "$TITLE" "$BODY_OPEN" "$NOTED_OPEN"
assert_eq "no" "$POSTED" "#158 reopens: no new note on the next pass either"
assert_contains "$PASS_OUT" "standing down silently" "...and that pass too is a stand-down"

# --- Test 4: AC 4 ----------------------------------------------------------
echo ""
echo "Test 4: the rejection hash stays raw at both of its sites (AC 4)"

# Today's expression on a ticked and an unticked body: sha256 of title,
# newline, body with its trailing newlines dropped; first 16 hex chars. Pinned
# with values computed by two independent tools (sha256sum and Python's
# hashlib) when this suite was written. If the guard's expression changes
# shape -- a normalisation, a kept trailing newline, a longer digest -- a
# rejection marker already on a live epic stops matching.
RAW_TICKED=8604a201758204d6
RAW_UNTICKED=82cac2d7160c2af8
V_TITLE="Tape-out"
V_TICKED=$'Ship.\n\n- [x] #158\n- [ ] #160\n'
V_UNTICKED=$'Ship.\n\n- [ ] #158\n- [ ] #160\n'
NL=$'\n'

assert_eq "$RAW_TICKED" "$(guard_body_hash "$V_TITLE" "$V_TICKED")" \
    "guard: a ticked entry still hashes to today's raw vector"
assert_eq "$RAW_TICKED" "$(guard_body_hash "$V_TITLE" "${V_TICKED%"$NL"}")" \
    "guard: the body's trailing newline is still dropped"
assert_eq "$RAW_UNTICKED" "$(guard_body_hash "$V_TITLE" "$V_UNTICKED")" \
    "guard: unticking the entry changes the REJECTION hash (it is deliberately not normalised)"
assert_eq "<!-- champion:epic-verdict:body-$RAW_TICKED -->" "$(guard_verdict_marker "$V_TITLE" "$V_TICKED")" \
    "guard: the rejection marker is keyed on that raw hash"
assert_eq "$RAW_TICKED" "$(step4_body_hash "$(jq -nc --arg t "$V_TITLE" --arg b "$V_TICKED" '{title:$t, body:$b}')")" \
    "Step 4: the escalation comment re-derives the same raw hash"
assert_no_grep '(^|[^A-Za-z_])(BODY_HASH|VERDICT_MARKER)=' "$STANDDOWN_BLOCK" \
    "the stand-down block never assigns the rejection hash or marker"

# --- Test 5: AC 5 ----------------------------------------------------------
echo ""
echo "Test 5: a body noted under the pre-#17553 raw marker is not re-noted (AC 5)"

# A body with no ticked box is its own normal form, so a pre-#17553 note
# posted at that state already carries what is now the umbrella key: every
# later child close or reopen is silent, with no note at all.
RAW_OPEN_MARKER="<!-- champion:epic-tracking-umbrella:body-$(guard_body_hash "$TITLE" "$BODY_OPEN") -->"
assert_eq "$RAW_OPEN_MARKER" "$M_OPEN" \
    "a body with no ticked box is its own normal form: its raw marker and umbrella marker are byte-identical"
LEGACY_OPEN="$(noted "$RAW_OPEN_MARKER")"
standdown_pass "$TITLE" "$BODY_CLOSED" "$LEGACY_OPEN"
assert_eq "no" "$POSTED" "noted raw at the all-unchecked state, then a child closes: no note"
standdown_pass "$TITLE" "$BODY_OPEN" "$LEGACY_OPEN"
assert_eq "no" "$POSTED" "   ...and none on the reopen either"

# A body that already had a ticked box when it was noted raw carries a key the
# umbrella key can never reproduce. The same body stays silent on upgrade;
# once a checkbox flips no marker matches it, so that ONE pass posts a
# current-key note, and both checkbox states are silent from then on.
R_CLOSED="$(guard_body_hash "$TITLE" "$BODY_CLOSED")"
LEGACY_CLOSED="$(noted "<!-- champion:epic-tracking-umbrella:body-$R_CLOSED -->")"
standdown_pass "$TITLE" "$BODY_CLOSED" "$LEGACY_CLOSED"
assert_eq "no" "$POSTED" "the current body, already noted under the raw-hash marker, stays silent on upgrade"
assert_contains "$PASS_OUT" "standing down silently" "...as a stand-down, not an error"
standdown_pass "$TITLE" "$BODY_OPEN" "$LEGACY_CLOSED"
assert_eq "yes" "$POSTED" "a raw marker posted with a box ticked no longer matches once it flips: one note"
assert_eq "$M_OPEN" "$(head -n 1 <<<"$POSTED_BODY")" "...and it carries the current key"
BOTH="$(jq -nc --argjson a "$LEGACY_CLOSED" --argjson b "$(noted "$M_OPEN")" '$a + $b')"
standdown_pass "$TITLE" "$BODY_OPEN" "$BOTH"
assert_eq "no" "$POSTED" "then the reopened state is silent"
standdown_pass "$TITLE" "$BODY_CLOSED" "$BOTH"
assert_eq "no" "$POSTED" "and so is the closed state"

# --- Test 6: AC 8 ----------------------------------------------------------
echo ""
echo "Test 6: §0.5b and the §0.5c table say which entries the key ignores (AC 8)"

SD_05B="$(awk '/^## 0\.5b\./{p=1} /^## 0\.5c\./{p=0} p' "$CHAMPION_EPIC_STANDDOWN")"
SD_05C="$(awk '/^## 0\.5c\./{p=1} p' "$CHAMPION_EPIC_STANDDOWN")"
assert_contains "$SD_05B" 'checked state of a task-list' \
    "§0.5b names the checked state of a task-list entry as the one thing the key ignores"
assert_contains "$SD_05C" 'task-list child closes or reopens' \
    "the §0.5c table carries the child close/reopen row"
assert_contains "$SD_05C" 'as unchecked' "   ...and says the key reads those boxes as unchecked"

# --- Test 7: fenced examples ------------------------------------------------
echo ""
echo "Test 7: a fenced example is text; only real task-list boxes are ignored"

# One real task-list child, then an example under a code fence. GitHub never
# ticks a box inside a fence, so a changed fenced box is an author's edit.
fenced_body() { # <real box> <fenced box> [fence]
    local fence="${3:-\`\`\`}"
    printf 'Spec.\n\n- [%s] #158\n\nExpected output:\n\n%stext\n- [%s] ship\n%s\n' \
        "$1" "$fence" "$2" "$fence"
}
F_TITLE="Specification"
M_F_BASE="$(umbrella_marker_of "$F_TITLE" "$(fenced_body ' ' ' ')"$'\n')"
if [[ "$M_F_BASE" =~ $MARKER_RE ]]; then
    pass "a fenced-example body posts a well-formed umbrella marker"
else
    fail "a fenced-example body did not post a well-formed umbrella marker (got '$M_F_BASE')"
fi
differs "$(umbrella_marker_of "$F_TITLE" "$(fenced_body ' ' 'x')"$'\n')" "$M_F_BASE" \
    "editing only the fenced example (\`\`\` fence, [ ] -> [x]) yields a different marker"
differs "$(umbrella_marker_of "$F_TITLE" "$(fenced_body ' ' 'x' '~~~')"$'\n')" \
    "$(umbrella_marker_of "$F_TITLE" "$(fenced_body ' ' ' ' '~~~')"$'\n')" \
    "editing only the fenced example (~~~ fence) yields a different marker"
assert_eq "$M_F_BASE" "$(umbrella_marker_of "$F_TITLE" "$(fenced_body 'x' ' ')"$'\n')" \
    "a real checkbox flip (#158 closes) beside the fenced example keeps the marker"
standdown_pass "$F_TITLE" "$(fenced_body ' ' 'x')"$'\n' "$(noted "$M_F_BASE")"
assert_eq "yes" "$POSTED" "a body noted before the fenced example changed gets one fresh note"
# A real box AFTER the fence is still normalised (the fence closed).
AFTER_OPEN="$(fenced_body ' ' ' ')"$'\n- [ ] #160\n'
AFTER_TICK="$(fenced_body ' ' ' ')"$'\n- [x] #160\n'
assert_eq "$(umbrella_marker_of "$F_TITLE" "$AFTER_OPEN")" "$(umbrella_marker_of "$F_TITLE" "$AFTER_TICK")" \
    "a real task-list box after the closed fence is still read as unchecked"
# A ~~~ line inside a backtick fence does not close it.
MIXED_A=$'Spec.\n\n```text\n~~~\n- [ ] ship\n```\n'
MIXED_B=$'Spec.\n\n```text\n~~~\n- [x] ship\n```\n'
differs "$(umbrella_marker_of "$F_TITLE" "$MIXED_A")" "$(umbrella_marker_of "$F_TITLE" "$MIXED_B")" \
    "a ~~~ line inside a backtick fence does not end the fence"

# --- Test 8: separate shells and an underivable key ------------------------
echo ""
echo "Test 8: the key is derived without the guard's shell; no key, no marker"

standdown_pass_fresh "$TITLE" "$BODY_OPEN" '[]'
assert_eq "yes" "$POSTED" "a fresh shell that never ran the guard posts the first note"
assert_eq "$M_OPEN" "$(head -n 1 <<<"$POSTED_BODY")" \
    "...carrying the same well-formed umbrella marker as the one-shell pass"
assert_not_contains "$PASS_OUT" "command not found" "...with no missing command on the way"
standdown_pass_fresh "$TITLE" "$BODY_CLOSED" "$(noted "$M_OPEN")"
assert_eq "no" "$POSTED" "a fresh shell, child closed, already noted: no note"
assert_contains "$PASS_OUT" "standing down silently" "...as a stand-down"

# A PATH with no sha256sum, shasum or cksum: only what the block and the stub
# need besides a hasher.
NOHASH_BIN="$FIXTURE_DIR/nohash-bin"
mkdir -p "$NOHASH_BIN"
for tool in jq awk bash env; do
    ln -s "$(command -v "$tool")" "$NOHASH_BIN/$tool"
done
STRAY_EMPTY="$(noted '<!-- champion:epic-tracking-umbrella:body- -->')"
standdown_pass_raw "$TITLE" "$BODY_OPEN" '[]' "$(guard_body_hash "$TITLE" "$BODY_OPEN")" "$NOHASH_BIN"
assert_eq "no" "$POSTED" "no hash tool: no note is posted (never a 'body-' marker)"
assert_contains "$PASS_OUT" "could not derive the tracking-umbrella key" "...and the pass says why it ended"
standdown_pass_raw "$TITLE" "$BODY_OPEN" "$STRAY_EMPTY" "$(guard_body_hash "$TITLE" "$BODY_OPEN")" "$NOHASH_BIN"
assert_not_contains "$PASS_OUT" "standing down silently" \
    "no hash tool: an earlier empty-key marker is never matched"
standdown_pass_raw "$TITLE" "$BODY_OPEN" "$STRAY_EMPTY" ""
assert_eq "no" "$POSTED" "an empty carried \$BODY_HASH: no note is posted"
assert_contains "$PASS_OUT" "could not derive the tracking-umbrella key" \
    "...and the empty raw marker is never matched against the earlier empty-key note"
standdown_pass_raw "$TITLE" "$BODY_OPEN" '[]' "not-a-hash"
assert_eq "no" "$POSTED" "a malformed carried \$BODY_HASH: no note is posted"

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
