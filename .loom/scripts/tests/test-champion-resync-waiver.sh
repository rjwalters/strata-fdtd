#!/usr/bin/env bash
# test-champion-resync-waiver.sh - Regression tests for the Champion resync
# waiver (#13096): a `chore(loom): resync installed Loom to vX` PR passes the
# merge-risk kept-set hold only when every changed kept-set file has the same
# blob SHA as its defaults/ counterpart at tag vX, and holds on anything else.
#
# The rules live once, in loom-daemon (fleet_sync/workspace_resync/waiver.rs,
# unit-tested there; #13487). champion-pr-merge.md is prose an LLM executes, so
# this extracts the real resync_waiver_eval wrapper from it and runs it against
# a stubbed `loom-daemon forge resync-waiver`: only an exit-0 ELIGIBLE answer
# with a tag and a record passes, everything else fails closed. #15867: on a
# hold, the proof's public reason (`not a resync PR`) reaches the hold text.
#
# Usage:
#   ./.loom/scripts/tests/test-champion-resync-waiver.sh

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../../.claude/commands/loom" && pwd)"
else
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../.claude/commands/loom" && pwd)"
fi
CHAMPION_MD="$PROMPT_DIR/champion-pr-merge.md"
CHAMPION_REF_MD="$PROMPT_DIR/champion-reference.md"

# shellcheck source=lib/assert.sh
source "$TEST_DIR/lib/assert.sh"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# --- extract the shipped code -------------------------------------------------
SRC="$WORK/src.sh"
awk '/^resync_waiver_eval\(\) \{/{f=1} f{print} f&&/^}/{exit}' "$CHAMPION_MD" >"$SRC"
if grep -q "resync_waiver_eval" "$SRC"; then pass "extracted resync_waiver_eval from champion-pr-merge.md"; else fail "could not extract resync_waiver_eval"; fi
assert_not_contains "$(cat "$SRC")" "gh api" "the wrapper holds no second copy of the rules (no forge reads)"

# --- loom-daemon stub -----------------------------------------------------------
STUB="$WORK/loom-daemon"
cat >"$STUB" <<'STUBEOF'
#!/usr/bin/env bash
[ "$1 $2" = "forge resync-waiver" ] || exit 2
[ -f "$FX/stdout" ] && cat "$FX/stdout"
[ -f "$FX/stderr" ] && cat "$FX/stderr" >&2
exit "$(cat "$FX/rc" 2>/dev/null || echo 0)"
STUBEOF
chmod +x "$STUB"

new_fx() { FX="$(mktemp -d "$WORK/fx.XXXXXX")"; }
# run_eval [bin]: prints "<RESULT>|<TAG>|<RECORD>|<REASON>"
run_eval() {
    FX="$FX" LOOM_DAEMON_BIN="${1:-$STUB}" bash -c '
        set -u
        PR_NUMBER=7
        source "'"$SRC"'"
        resync_waiver_eval
        printf "%s|%s|%s|%s" "$RESYNC_WAIVER_RESULT" "$RESYNC_WAIVER_TAG" "$RESYNC_WAIVER_RECORD" "$RESYNC_WAIVER_REASON"
    '
}
result_of() { printf '%s' "${1%%|*}"; }
reason_of() { printf '%s' "${1##*|}"; }

echo "--- an ELIGIBLE answer ---"
new_fx
printf 'RESYNC_WAIVER=ELIGIBLE\nRESYNC_WAIVER_TAG=v0.19.1209\nRESYNC_WAIVER_RECORD=.loom/scripts/spawn-claude.sh: aaa111\nRESYNC_WAIVER_RECORD=.loom/scripts/guard-foo.sh: bbb222\n' >"$FX/stdout"
out="$(run_eval)"
assert_eq "ELIGIBLE" "$(result_of "$out")" "an exit-0 ELIGIBLE answer passes the kept-set hold"
assert_contains "$out" "|v0.19.1209|" "the tag is carried through"
assert_contains "$out" ".loom/scripts/spawn-claude.sh: aaa111" "the record lists each file with its blob SHA"
assert_contains "$out" ".loom/scripts/guard-foo.sh: bbb222" "the record lists every kept-set file"
assert_eq "" "$(reason_of "$out")" "an ELIGIBLE answer carries no reason"

echo "--- everything else fails closed ---"
new_fx; printf 'RESYNC_WAIVER=NOT_ELIGIBLE\n' >"$FX/stdout"; echo 1 >"$FX/rc"
assert_eq "NOT ELIGIBLE" "$(result_of "$(run_eval)")" "a NOT_ELIGIBLE answer holds"
new_fx; printf 'RESYNC_WAIVER=ELIGIBLE\nRESYNC_WAIVER_TAG=v1.2.3\nRESYNC_WAIVER_RECORD=a: b\n' >"$FX/stdout"; echo 1 >"$FX/rc"
assert_eq "NOT ELIGIBLE" "$(result_of "$(run_eval)")" "ELIGIBLE text with a non-zero exit holds"
new_fx; printf 'RESYNC_WAIVER=ELIGIBLE\n' >"$FX/stdout"
assert_eq "NOT ELIGIBLE" "$(result_of "$(run_eval)")" "ELIGIBLE without a tag or record holds"
new_fx; printf 'something else\n' >"$FX/stdout"
assert_eq "NOT ELIGIBLE" "$(result_of "$(run_eval)")" "unrecognised output holds"
new_fx
assert_eq "NOT ELIGIBLE" "$(result_of "$(run_eval "$WORK/no-such-daemon")")" "a missing binary holds"
new_fx; echo 2 >"$FX/rc"
assert_eq "NOT ELIGIBLE" "$(result_of "$(run_eval)")" "a daemon that predates the verb (clap exit 2) holds"

echo "--- the hold text states the proof's public reason (#15867, #17470) ---"
new_fx; printf 'RESYNC_WAIVER=NOT_ELIGIBLE\nRESYNC_WAIVER_REASON=not a resync PR\n' >"$FX/stdout"; echo 1 >"$FX/rc"
out="$(run_eval)"
assert_eq "NOT ELIGIBLE" "$(result_of "$out")" "a NOT_ELIGIBLE proof with a reason holds"
assert_contains "$out" "waiver proof did not hold (exit 1)" "the exit is still reported"
assert_contains "$out" "not a resync PR" "the proof's public reason is kept"
new_fx; printf 'RESYNC_WAIVER=NOT_ELIGIBLE\nRESYNC_WAIVER_REASON=.github/labels.yml is outside the Loom install set\n' >"$FX/stdout"; echo 1 >"$FX/rc"
assert_contains "$(run_eval)" ".github/labels.yml is outside the Loom install set" "an off-install-set file is named in the reason"
new_fx; echo 2 >"$FX/rc"; printf "error: unrecognized subcommand 'resync-waiver'\n\nUsage: loom-daemon forge <COMMAND> [OPTIONS]\n" >"$FX/stderr"
out="$(run_eval)"
assert_eq "waiver proof did not hold (exit 2)" "$(reason_of "$out")" "an older daemon gets a fixed fallback"
assert_not_contains "$out" "unrecognized subcommand" "an older daemon's clap error stays out of the hold"
new_fx; printf 'RESYNC_WAIVER=NOT_ELIGIBLE\n' >"$FX/stdout"; echo 1 >"$FX/rc"
assert_eq "waiver proof did not hold (exit 1)" "$(reason_of "$(run_eval)")" "a missing public reason keeps the bare-exit reason"
new_fx; printf 'RESYNC_WAIVER=NOT_ELIGIBLE\nRESYNC_WAIVER_REASON=tag v1.2.3 lookup unresolved upstream: HTTP 503\n' >"$FX/stdout"; echo 1 >"$FX/rc"
printf 'gh: HTTP 503 https://example.invalid/?access_token=fake-secret GH_CONFIG_DIR=/fake/home/gh\n' >"$FX/stderr"
out="$(run_eval)"
assert_eq "waiver proof did not hold (exit 1): tag v1.2.3 lookup unresolved upstream: HTTP 503" "$(reason_of "$out")" "an incomplete read reports the sanitized reason"
assert_not_contains "$out" "fake-secret" "stderr credentials stay out of the hold"
assert_not_contains "$out" "GH_CONFIG_DIR" "stderr environment and paths stay out of the hold"
printf 'RESYNC_WAIVER=NOT_ELIGIBLE\n' >"$FX/stdout"
assert_eq "waiver proof did not hold (exit 1)" "$(reason_of "$(run_eval)")" "an older daemon with raw diagnostics gets the safe fallback"
echo 0 >"$FX/rc"
assert_eq "no ELIGIBLE answer" "$(reason_of "$(run_eval)")" "unrecognized output ignores stderr too"

# The #13486 (tests/ exemption) and #13435 (Repo Skills) cases now run against the native proof:
# see fleet_sync/tests/workspace_resync_waiver.rs.

echo "--- docs ---"
assert_doc() { assert_contains "$(cat "$1")" "$2" "$3"; }
assert_doc "$CHAMPION_MD" "Resync waiver for the kept-set hold (#13096)" "champion-pr-merge.md documents the waiver"
assert_doc "$CHAMPION_MD" "champion:resync-waiver tag=" "pre-merge comment carries a greppable waiver marker"
assert_doc "$CHAMPION_MD" "KEPT_SET_PATTERNS\` stays hardcoded" "doc states the floor stays hardcoded"
assert_doc "$CHAMPION_MD" "compared byte-for-byte like any kept-set file (#13486)" "champion-pr-merge.md documents the tests/ exemption"
assert_doc "$CHAMPION_REF_MD" "Bump Repo Skills <from> -> <X.Y.Z>" "champion-reference.md documents the Repo Skills variant"
assert_doc "$CHAMPION_REF_MD" "Resync waiver (#13096)" "champion-reference.md documents the waiver"
assert_doc "$CHAMPION_REF_MD" 'Use that answer and its reported reason' "champion-reference.md defers eligibility to the verb"
assert_not_contains "$(cat "$CHAMPION_REF_MD")" "changed file outside" "champion-reference.md states no directory shortcut (co-owned files can be eligible)"
# Sticky holds: the release decision lives in the owning outcomes table only.
assert_doc "$CHAMPION_REF_MD" 'outcomes table alone decides' "champion-reference.md defers hold release to the outcomes table"
assert_not_contains "$(cat "$CHAMPION_REF_MD")" "five signals listed" "champion-reference.md restates no release-signal list"
assert_doc "$CHAMPION_MD" "Step 3b: Close Superseded Resync PRs" "champion-pr-merge.md closes superseded resyncs"
assert_doc "$CHAMPION_MD" 'hold under the kept set and cite' "the hold bullet is told to cite the waiver reason"
assert_doc "$CHAMPION_MD" '$RESYNC_WAIVER_REASON` verbatim in the hold bullet' "the reason is cited verbatim, not restated as a bare exit (#15867)"
assert_doc "$CHAMPION_MD" "not a resync PR" "the doc names the reason an ineligible title gets (#15867)"
# #17470: the Repo Skills waiver reads the canonical release source alone, and
# a hold tells a tag the source lacks from a lookup that did not complete.
assert_doc "$CHAMPION_MD" "canonical Repo Skills release source" "champion-pr-merge.md names the canonical Repo Skills release source (#17470)"
assert_doc "$CHAMPION_REF_MD" 'the canonical Repo Skills release' "champion-reference.md names the canonical Repo Skills release source (#17470)"
assert_not_contains "$(cat "$CHAMPION_MD")" "rjwalters/repo" "champion-pr-merge.md names no previous owner as the proof source (#17470)"
assert_doc "$CHAMPION_MD" 'tag vX.Y.Z not found upstream' "the doc names the reason a tag the release source lacks gets (#17470)"
assert_doc "$CHAMPION_MD" 'tag vX.Y.Z lookup unresolved upstream' "the doc names the reason a tag lookup that did not complete gets (#17470)"
assert_doc "$CHAMPION_MD" '.agents/skills/repo/references/X   <- skills/repo/references/X' "the generated .agents reference directory maps to its .claude twin's source (#17467)"
assert_doc "$CHAMPION_MD" "operator ruling on #17479" "a byte-identical reference guide keeps the protected review (#17479)"
# A backticked `.md` path in prose is a link `verify-install.sh check-links` resolves in every
# fresh Loom install, which ships no Repo Skills file: the mapping must stay fenced.
if awk '/^[[:space:]]*(```|~~~)/{f=!f;next} !f' "$CHAMPION_MD" \
    | grep -qE '`\.claude/skills/repo/[A-Za-z0-9_./-]*\.md`'; then
    fail "a Repo Skills .md path is backticked outside a fence in champion-pr-merge.md"
else
    pass "no Repo Skills .md path is backticked outside a fence (#17467)"
fi

echo
echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]] || exit 1
