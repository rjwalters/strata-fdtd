#!/usr/bin/env bash
# test-builder-tracker-marker-skip.sh - Regression test for issue #16137.
#
# A living tracker/hub marked `<!-- loom:tracker -->` (alone on a line, outside a
# code fence, #10886) that has picked up `loom:issue` must not be offered by any
# of builder.md's three finding-work tiers (priority / curated / approved-only),
# so a finding-work Builder session never draws it and never spends its only
# correct exit on re-parking it. The daemon classifier already skips the marker
# (#13244) and `forge check-claim` refuses it with TRACKER (unit-tested in Rust);
# this pins the third path, the role prompt's own listing queries.
#
# An unmarked issue with the same labels is still listed in its tier; a quoted,
# inline or fenced mention does not filter an ordinary issue out; the resolved
# skip-label set still applies beside the marker.
#
# Extracts the three shipped listing blocks from builder.md and runs them
# against fixtures: the forge read is replaced by a `gh` function that honors
# `--label` filters and the block's `--jq` program, and skip-labels.sh by a
# stub printing the fragment the daemon renders for this repo (hard exclusions
# only). Hermetic: file reads, jq, one temp dir. No `set -o pipefail` on
# purpose (#7790).

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [[ -d "$REPO_ROOT/.claude/commands/loom" ]]; then
    ROLE_DIR="$REPO_ROOT/.claude/commands/loom"
else
    ROLE_DIR="$REPO_ROOT/defaults/.claude/commands/loom"
fi
BUILDER="$ROLE_DIR/builder.md"
if [[ -d "$REPO_ROOT/.loom/docs" ]]; then
    DOCS="$REPO_ROOT/.loom/docs"
else
    DOCS="$REPO_ROOT/defaults/docs"
fi

PASS=0; FAIL=0
pass() { PASS=$((PASS + 1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

command -v jq >/dev/null || { echo "jq required"; exit 1; }
[[ -f "$BUILDER" ]] || { echo "missing $BUILDER"; exit 1; }

# The forge read, replaced: every `--label=X` is ANDed (as gh does), then the
# block's own `--jq` program runs over the surviving rows. Fixture comes from
# $FIXTURE_JSON; the rows are in fixture order.
gh() {
    local labels=() prog="" a
    while (($#)); do
        a="$1"
        case "$a" in
            --label=*) labels+=("${a#--label=}") ;;
            --jq) shift; prog="${1-}" ;;
            *) ;;
        esac
        shift
    done
    local filter='true' l
    for l in "${labels[@]}"; do
        filter="$filter and any(.labels[].name; . == \"$l\")"
    done
    jq -c "[.[] | select($filter)]" <<<"$FIXTURE_JSON" | jq -r "$prog"
}
export -f gh

# skip-labels.sh, replaced: the `--jq-not` fragment `loom-daemon skip-labels`
# renders with no `extraSkipLabels` configured (the hard-exclusion list).
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/.loom/scripts"
cat >"$TMP/.loom/scripts/skip-labels.sh" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' '(any(.labels[].name; . == "loom:frozen") | not) and (any(.labels[].name; . == "external") | not)'
EOF
chmod +x "$TMP/.loom/scripts/skip-labels.sh"

# Extract the three listing commands from the finding-work section.
awk -v d="$TMP" '
    /^### How to Find Work/ { in_sec = 1 }
    in_sec && /^## / { exit }
    in_sec && /^```bash/ { in_blk = 1; n++; f = sprintf("%s/step-%d.sh", d, n); next }
    in_sec && in_blk && /^```$/ { in_blk = 0; close(f); next }
    in_sec && in_blk { print > f }
' "$BUILDER"

# A fixture row: number, labels (comma-separated), body (a real string; use
# $'...' for newlines, since jq --arg does not interpret escapes).
mk() {
    jq -nc --argjson n "$1" --arg title "issue $1" --arg l "$2" --arg b "$3" \
        '{number:$n, title:$title, labels:($l | split(",") | map({name:.})), body:$b}'
}
M='<!-- loom:tracker -->'
FIXTURE_JSON="$(
    {
        mk 101 'loom:issue,loom:very-important' 'Ordinary priority work.'
        mk 102 'loom:issue,loom:very-important,points:1' $'Track the gap.\n'"$M"$'\n'
        mk 103 'loom:issue,loom:curated' 'Ordinary curated work.'
        mk 104 'loom:issue,loom:curated' "$M"
        mk 105 'loom:issue' 'Ordinary approved-only work.'
        mk 106 'loom:issue,points:2' $'Hub.\n'"$M"$'\n- [ ] #1'
        mk 107 'loom:issue' $'Example:\n```\n'"$M"$'\n```'
        mk 108 'loom:issue' "> $M"
        mk 109 'loom:issue' "see $M inline"
        mk 110 'loom:issue' "$M"$'\r\n'
        mk 111 'loom:issue' "  $M  "
        mk 112 'loom:issue,external' 'Hard-excluded: the skip-label set still applies.'
        mk 113 'loom:issue,loom:frozen' 'Frozen: the skip-label set still applies.'
    } | jq -s .
)"
export FIXTURE_JSON

run_block() { (cd "$TMP" && bash "$TMP/step-$1.sh" 2>&1); }

echo "Finding work (builder.md Steps 1-3):"
if [[ -f "$TMP/step-3.sh" && ! -f "$TMP/step-5.sh" ]]; then
    pass "the section's bash blocks were extracted (three listings + the claim probe)"
else
    fail "could not extract the section's bash blocks"
fi
out=$(run_block 1)
[[ "$out" == "#101: issue 101" ]] && pass "Step 1 (priority) lists the ordinary priority issue and skips the tracker" || fail "step 1: got '$out'"
out=$(run_block 2)
[[ "$out" == "#103: issue 103" ]] && pass "Step 2 (curated) lists the ordinary curated issue and skips the tracker" || fail "step 2: got '$out'"
out=$(run_block 3)
# 101 is a non-curated `loom:issue` item, so the approved-only query lists it
# too (a Builder claims it in Step 1 and never gets here); the trackers and
# the skip-labelled rows are absent.
want="#101: issue 101
#105: issue 105
#107: issue 107
#108: issue 108
#109: issue 109"
[[ "$out" == "$want" ]] && pass "Step 3 (approved-only) skips the tracker and keeps quoted/inline/fenced mentions" || fail "step 3: got '$out'"
case "$out" in
    *"issue 106"*) fail "step 3 listed the hub shape: '$out'" ;;
    *) pass "Step 3 skips the hub shape (prose, then the marker)" ;;
esac
case "$out" in
    *"issue 110"*|*"issue 111"*) fail "step 3 listed a CRLF or padded marker: '$out'" ;;
    *) pass "Step 3 skips a CRLF marker and a padded marker" ;;
esac
case "$out" in
    *"issue 112"*|*"issue 113"*) fail "step 3 listed a skip-labelled issue beside the marker filter: '$out'" ;;
    *) pass "the resolved skip-label set still applies beside the marker filter" ;;
esac

echo "Single-sourced shape:"
mapfile -t nt < <(grep '^NOT_TRACKER=' "$BUILDER")
if [[ "${#nt[@]}" -eq 3 && "${nt[0]}" == "${nt[1]}" && "${nt[1]}" == "${nt[2]}" && "${nt[0]}" == *'<!-- loom:tracker -->'* ]]; then
    pass "one NOT_TRACKER fragment, identical across exactly the three tiers"
else
    fail "NOT_TRACKER lines: ${#nt[@]} (want 3 identical)"
fi
n=$(grep -c -- '--json number,title,labels,body' "$BUILDER")
[[ "$n" -eq 3 ]] && pass "each tier requests body on the same listing read" || fail "--json …,body appears $n times (want 3)"
n=$(grep -c '(\$EXCL) and \$NOT_TRACKER' "$BUILDER")
[[ "$n" -eq 3 ]] && pass "each tier ANDs the skip-label fragment with the marker filter" || fail "EXCL-and-NOT_TRACKER select appears $n times (want 3)"

echo "Docs:"
grep -q 'Skip any item whose body carries `<!-- loom:tracker -->` alone on a line' "$BUILDER" && pass "builder.md Label Workflow names the marker as a skip" || fail "builder.md Label Workflow missing the marker"
grep -q 'Tracker marker' "$DOCS/label-state-machine.md" && pass "label-state-machine.md documents the marker" || fail "label-state-machine.md missing marker"
grep -q '`TRACKER`' "$BUILDER" && pass "builder.md Argument Handling names the TRACKER refusal token" || fail "builder.md missing the TRACKER token"

echo "$PASS passed, $FAIL failed"
[[ $FAIL -eq 0 ]]
