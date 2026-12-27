#!/usr/bin/env bash
# test-merge-pr-release-hold.sh - `merge-pr.sh <N> --release-hold` (#13517),
# its stale-check guard (#16144) and its base-merge head rule (#16907).
#
# The eligibility decision is `loom-daemon merge-pr release-hold` (Rust,
# loom-daemon/src/merge_pr/hold_release.rs); this suite drives the REAL verb
# through its --from-stdin fixture seam (trusted comments + the guard's rows in
# one JSON document) and checks the merge-pr.sh wiring. Trusted-author
# filtering of the comments is merge-pr.sh's `_trusted_pr_comments`: an
# untrusted marker reaches the verb as ABSENT, which the "no marker" case
# below covers. The live forge reads are covered by the Rust unit tests.
set -euo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPERS_DIR="$(cd "$TEST_DIR/.." && pwd)"
MERGE_PR_SRC="$HELPERS_DIR/merge-pr.sh"
# shellcheck source=lib/assert.sh
source "$TEST_DIR/lib/assert.sh"
# shellcheck source=lib/require-daemon-bin.sh
source "$TEST_DIR/lib/require-daemon-bin.sh"
loom_test_require_daemon_bin "$HELPERS_DIR" "merge-pr"

H=abcdef1234567890abcdef1234567890abcdef12
OLD=1111111222222233333334444444555555556666
BASE=0123456789abcdef0123456789abcdef01234567
LBL=$'loom:pr\nloom:blocked'
good="<!-- champion:hold-state head=$H -->
<!-- loom:verdict-sha sha=$H verdict=approved -->"

# doc <comments> [check_completed=<ts>] [base_committed=<ts>] [merge_queue=<bool>] [extra jq object]
# -> a --from-stdin document: `ci` succeeded at check_completed, `main` tip
# $BASE committed at base_committed. Defaults: fresh. `extra` is merged last.
doc() {
  local comments="$1" check="${2:-2026-11-28T10:00:00Z}" base="${3:-2026-11-26T09:00:00Z}" queue="${4:-false}" extra="${5:-{\}}"
  jq -cn --arg c "$comments" --arg sha "$BASE" --arg check "$check" --arg base "$base" \
    --argjson queue "$queue" --argjson extra "$extra" \
    '{comments: $c, required: ["ci"],
      check_runs: [{name: "ci", status: "completed", conclusion: "success", started_at: $check, completed_at: $check}],
      statuses: null,
      base_tip: {sha: $sha, committed_at: $base}, merge_queue: $queue, base_ref: "main"} + $extra'
}

# run <labels> <stdin-doc> [verb flags...] -> sets OUT, RC
run() {
  local labels="$1" input="$2"; shift 2
  RC=0
  OUT="$(printf '%s\n' "$input" | "$LOOM_DAEMON_BIN" merge-pr release-hold --pr 9 --head-sha "$H" --operator alice --labels "$labels" --from-stdin "$@" 2>/dev/null)" || RC=$?
}

# --- the #13517 decision (unchanged) ------------------------------------------
run "$LBL" "$(doc "$good")"
assert_eq 0 "$RC" "happy path releases"
assert_contains "$OUT" "LOOM-HOLD-RELEASE-OK" "happy path prints the sentinel"
assert_contains "$OUT" "@alice" "audit comment names the operator"
assert_contains "$OUT" "champion:hold-released-by-operator head=$H" "audit comment carries the marker and head"

run "$LBL" "$(doc "<!-- champion:hold-state head=$OLD -->
<!-- loom:verdict-sha sha=$H verdict=approved -->")"
assert_eq 1 "$RC" "head moved since the hold refuses"
assert_contains "$OUT" "Nothing was written" "refusal says nothing was written"
# #14833: the stale-marker refusal names both SHAs and the recovery path.
assert_contains "$OUT" "hold-state head=$OLD" "refusal names the stale marker's head"
assert_contains "$OUT" "current head=$H" "refusal names the current head"
assert_contains "$OUT" "Rerun Champion on this PR" "refusal says to rerun Champion"
assert_contains "$OUT" "retry \`merge-pr.sh 9 --release-hold\`" "refusal says to retry --release-hold once the current hold is recorded"

run "$LBL" "$(doc "<!-- champion:hold-state head=$H -->
<!-- loom:verdict-sha sha=$OLD verdict=approved -->")"
assert_eq 1 "$RC" "head moved since the Judge approval refuses"

run "$LBL"$'\nloom:changes-requested' "$(doc "$good")"
assert_eq 1 "$RC" "an extra contradicting label refuses"

run "$LBL" "$(doc "<!-- loom:verdict-sha sha=$H verdict=approved -->")"
assert_eq 1 "$RC" "no hold-state marker refuses"

# --- #16907: a head reached from the recorded heads only by a base merge ------
# `gh pr update-branch` (the #16144 remedy above) mints a two-parent merge whose
# first parent is the approved head and whose second parent is the base tip, so
# the head no longer equals either marker's SHA and both exact-SHA refusals
# above fired on it. Live, the verb re-derives from git objects and the forge
# that NOTHING but clean automatic merges of the base branch separate a
# recorded head from the current head (verdict_equivalence::clean_merge, the
# #9416 evidence function); the fixture seam answers that question through the
# document's `head_lineage` row. Absent, it is the ordinary moved head.
MERGED=9999999888888877777776666666555555554444
carried="<!-- champion:hold-state head=$H -->
<!-- loom:verdict-sha sha=$H verdict=approved -->"
from_h='{"head_lineage": {"base_merge_from": ["'"$H"'"]}}'

run_head() { # <head-sha> <labels> <stdin-doc> [verb flags...] -> sets OUT, RC
  local head="$1" labels="$2" input="$3"; shift 3
  RC=0
  OUT="$(printf '%s\n' "$input" | "$LOOM_DAEMON_BIN" merge-pr release-hold --pr 9 --head-sha "$head" --operator alice --labels "$labels" --from-stdin "$@" 2>/dev/null)" || RC=$?
}

# Both markers name $H; the head is $H plus a clean merge of main -> release.
# The audit comment names the approved head, the head being merged, and what
# was proven about the path between them.
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false "$from_h")"
assert_eq 0 "$RC" "a head reached from both recorded heads only by a base merge releases"
assert_contains "$OUT" "LOOM-HOLD-RELEASE-OK" "the carried head prints the sentinel"
assert_contains "$OUT" "@alice" "audit comment names the operator"
assert_contains "$OUT" "current head \`$MERGED\`" "audit comment names the head being merged"
assert_contains "$OUT" "Judge-approved head \`$H\`" "audit comment names the approved head"
assert_contains "$OUT" "Champion's hold-state head \`$H\`" "audit comment names the recorded hold-state head"
assert_contains "$OUT" "clean automatic merges of the base branch" "audit comment says what the head is made of"
assert_contains "$OUT" "champion:hold-released-by-operator head=$MERGED" "audit marker names the head being merged"
assert_not_contains "$OUT" "OVERRIDDEN" "a carried head is not an override"

# Either record may be the one that moved: Champion re-recorded its hold at
# the merged head with Judge's approval still on the old one, or the reverse.
run_head "$MERGED" "$LBL" "$(doc "<!-- champion:hold-state head=$MERGED -->
<!-- loom:verdict-sha sha=$H verdict=approved -->" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false "$from_h")"
assert_eq 0 "$RC" "Judge's approval carries across the base merge when the hold is already at the merged head"
run_head "$MERGED" "$LBL" "$(doc "<!-- champion:hold-state head=$H -->
<!-- loom:verdict-sha sha=$MERGED verdict=approved -->" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false "$from_h")"
assert_eq 0 "$RC" "Champion's hold-state head carries across the base merge when Judge approved the merged head"

# An abbreviated marker SHA names the same commit as the full one on record.
run_head "$MERGED" "$LBL" "$(doc "<!-- champion:hold-state head=$H -->
<!-- loom:verdict-sha sha=${H:0:7} verdict=approved -->" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false "$from_h")"
assert_eq 0 "$RC" "an abbreviated verdict SHA matches the recorded lineage head"

# Nothing on record for a moved head: the existing refusals, byte for byte.
run_head "$MERGED" "$LBL" "$(doc "$carried")"
assert_eq 1 "$RC" "a moved head with no base-merge lineage on record still refuses"
assert_contains "$OUT" "the head moved since Champion's hold (hold-state head=$H, current head=$MERGED)" "the hold-state refusal is unchanged"
run_head "$MERGED" "$LBL" "$(doc "<!-- champion:hold-state head=$MERGED -->
<!-- loom:verdict-sha sha=$H verdict=approved -->")"
assert_eq 1 "$RC" "the Judge refusal is unchanged without a lineage"
assert_contains "$OUT" "the head moved since the Judge approval (approved head=$H, current head=$MERGED)" "the Judge refusal is unchanged"

# A lineage that answers for some OTHER commit carries nothing.
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{"head_lineage": {"base_merge_from": ["'"$OLD"'"]}}')"
assert_eq 1 "$RC" "a lineage from another head does not cover the recorded one"
assert_contains "$OUT" "the head moved since Champion's hold" "an unrelated lineage leaves the hold-state refusal"

# Fail closed: an unreadable ancestry refuses and names the cause. The refusal
# keeps the "head moved" wording, and --allow-stale-checks (#16144) does not
# reach it: that override is the stale-check guard's, not the head checks'.
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{"head_lineage": {"unreadable": "the clone is shallow"}}')"
assert_eq 1 "$RC" "an unreadable ancestry refuses"
assert_contains "$OUT" "the head moved since Champion's hold" "an unreadable ancestry is still reported as a moved head"
assert_contains "$OUT" "could not be determined: the clone is shallow" "the refusal names why the ancestry could not be read"
assert_contains "$OUT" "An unreadable ancestry is not permission to release" "the refusal states the fail-closed rule"
assert_contains "$OUT" "Nothing was written" "an unreadable ancestry writes nothing"
assert_not_contains "$OUT" "LOOM-HOLD-RELEASE-OK" "an unreadable ancestry prints no sentinel"
run_head "$MERGED" "$LBL" "$(doc "<!-- champion:hold-state head=$MERGED -->
<!-- loom:verdict-sha sha=$H verdict=approved -->" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{"head_lineage": {"unreadable": "gh is down"}}')"
assert_eq 1 "$RC" "an unreadable ancestry behind an approved marker refuses"
assert_contains "$OUT" "the head moved since the Judge approval" "the Judge head check fails closed the same way"
assert_contains "$OUT" "could not be determined: gh is down" "the Judge refusal names the cause"
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-22T10:00:00Z 2026-12-01T09:00:00Z false '{"head_lineage": {"unreadable": "gh is down"}}')" --allow-stale-checks
assert_eq 1 "$RC" "--allow-stale-checks does not override an unreadable ancestry"
run_head "$MERGED" "$LBL" "$(doc "$carried")" --allow-stale-checks
assert_eq 1 "$RC" "--allow-stale-checks does not carry a head with nothing on record"

# A malformed row is an unreadable input (exit 2), never a silent default.
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{"head_lineage": {"base_merge_from": "abcdef1234567890abcdef1234567890abcdef12"}}')"
assert_eq 2 "$RC" "a head_lineage row that is not the documented shape is a usage error"
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{"head_lineage": {"base_merge_from": ["not-a-sha"]}}')"
assert_eq 2 "$RC" "a head_lineage head that is not hex is a usage error"
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{"head_lineage": {"base_merge_from": ["'"$H"'"], "unreadable": "gh is down"}}')"
assert_eq 2 "$RC" "a row that both carries and cannot answer is a usage error"
assert_not_contains "$OUT" "LOOM-HOLD-RELEASE-OK" "a malformed row never releases"

# The #16144 guard still governs a carried head exactly as an unmoved one:
# stale checks refuse, and the override releases and says so.
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-22T10:00:00Z 2026-12-01T09:00:00Z false "$from_h")"
assert_eq 1 "$RC" "a carried head with stale checks still refuses"
assert_contains "$OUT" "\`ci\` completed 2026-11-22T10:00:00Z" "the stale refusal is the guard's own"
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-22T10:00:00Z 2026-12-01T09:00:00Z false "$from_h")" --allow-stale-checks
assert_eq 0 "$RC" "--allow-stale-checks on a carried head releases"
assert_contains "$OUT" "**OVERRIDDEN with \`--allow-stale-checks\`**" "the override on a carried head is on record"
assert_contains "$OUT" "Judge-approved head \`$H\`" "the override audit still names the approved head"
run_head "$MERGED" "$LBL" "$(doc "$carried" 2026-11-22T10:00:00Z 2026-12-01T09:00:00Z true "$from_h")"
assert_eq 0 "$RC" "a merge-queue base still skips the guard on a carried head"

# --- the #16144 stale-check guard ---------------------------------------------
# Checks on 2026-11-22; main moved on 2026-12-01 -> refuse, nothing written.
run "$LBL" "$(doc "$good" 2026-11-22T10:00:00Z 2026-12-01T09:00:00Z)"
assert_eq 1 "$RC" "required check older than the base tip refuses"
assert_contains "$OUT" "Merge blocked: --release-hold refused for PR #9" "stale refusal is a Merge blocked"
assert_contains "$OUT" "\`ci\` completed 2026-11-22T10:00:00Z" "refusal names the stale check and its completion time"
assert_contains "$OUT" "\`main\` tip $BASE was committed at 2026-12-01T09:00:00Z" "refusal names the base tip SHA and time"
assert_contains "$OUT" "\`gh pr update-branch 9\`" "refusal prints the refresh command"
assert_contains "$OUT" "retry \`merge-pr.sh 9 --release-hold\`" "refusal says to retry after refreshing"
assert_contains "$OUT" "\`--allow-stale-checks\`" "refusal names the override"
assert_contains "$OUT" "Nothing was refreshed, waited for or retried" "refusal states it refreshed nothing (#12063)"
assert_contains "$OUT" "Nothing was written" "stale refusal writes nothing"
assert_not_contains "$OUT" "LOOM-HOLD-RELEASE-OK" "stale refusal prints no sentinel"

# Base tip older than the checks -> release; the audit comment records what
# the guard compared. Equal timestamps count as fresh (not "before").
run "$LBL" "$(doc "$good" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z)"
assert_eq 0 "$RC" "base tip older than the checks releases"
assert_contains "$OUT" "required check \`ci\` completed 2026-11-28T10:00:00Z, after \`main\` tip $BASE was committed at 2026-11-26T09:00:00Z" "audit comment records the comparison"
assert_not_contains "$OUT" "OVERRIDDEN" "no override recorded when the flag was not passed"
run "$LBL" "$(doc "$good" 2026-11-28T10:00:00Z 2026-11-28T10:00:00Z)"
assert_eq 0 "$RC" "check completed exactly at the base tip is not 'before' it"

# Several required checks with differing times: the newest successful one governs.
run "$LBL" "$(doc "$good" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{
  "required": ["lint", "ci"],
  "check_runs": [
    {"name": "lint", "status": "completed", "conclusion": "success", "started_at": "2026-11-22T10:00:00Z", "completed_at": "2026-11-22T10:00:00Z"},
    {"name": "ci", "status": "completed", "conclusion": "success", "started_at": "2026-11-28T10:00:00Z", "completed_at": "2026-11-28T10:00:00Z"}
  ]}')"
assert_eq 0 "$RC" "newest successful required check (ci) postdates the tip -> release despite stale lint"
assert_contains "$OUT" "required check \`ci\` completed 2026-11-28T10:00:00Z" "the newest check is the one on record"
run "$LBL" "$(doc "$good" 2026-11-28T10:00:00Z 2026-11-27T09:00:00Z false '{
  "required": ["lint", "ci"],
  "check_runs": [
    {"name": "lint", "status": "completed", "conclusion": "success", "started_at": "2026-11-22T10:00:00Z", "completed_at": "2026-11-22T10:00:00Z"},
    {"name": "ci", "status": "completed", "conclusion": "success", "started_at": "2026-11-26T10:00:00Z", "completed_at": "2026-11-26T10:00:00Z"}
  ]}')"
assert_eq 1 "$RC" "every successful required check predates the tip -> refuse"
assert_contains "$OUT" "\`ci\` completed 2026-11-26T10:00:00Z" "the refusal names the NEWEST stale check, not the oldest"

# Override: release, and the audit comment says so.
run "$LBL" "$(doc "$good" 2026-11-22T10:00:00Z 2026-12-01T09:00:00Z)" --allow-stale-checks
assert_eq 0 "$RC" "--allow-stale-checks releases a stale head"
assert_contains "$OUT" "LOOM-HOLD-RELEASE-OK" "override prints the sentinel"
assert_contains "$OUT" "**OVERRIDDEN with \`--allow-stale-checks\`**" "audit comment records the override"
assert_contains "$OUT" "\`ci\` completed 2026-11-22T10:00:00Z, before \`main\` tip $BASE" "audit comment records what the override covered"
run "$LBL" "$(doc "$good" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z)" --allow-stale-checks
assert_eq 0 "$RC" "--allow-stale-checks on a fresh head still releases"
assert_contains "$OUT" "the override was not needed" "audit comment says the override was not needed"

# Merge-queue base: the queue re-tests the merged result, so the guard skips.
run "$LBL" "$(doc "$good" 2026-11-22T10:00:00Z 2026-12-01T09:00:00Z true)"
assert_eq 0 "$RC" "merge-queue base skips the guard"
assert_contains "$OUT" "a merge queue re-tests the merged result on \`main\`" "audit comment records the skip"

# Fail closed: an undated success, an unreadable base tip, a missing key.
run "$LBL" "$(doc "$good" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{
  "check_runs": [{"name": "ci", "status": "completed", "conclusion": "success", "started_at": "2026-11-28T10:00:00Z", "completed_at": null}]}')"
assert_eq 1 "$RC" "a success with no completed_at refuses"
assert_contains "$OUT" "required check \`ci\` succeeded but reported no completed_at" "refusal names the undated check"
run "$LBL" "$(doc "$good" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{"base_tip": null}')"
assert_eq 1 "$RC" "a missing base tip refuses once there is a check to compare"
assert_contains "$OUT" "\`main\` branch tip could not be read" "refusal names the unreadable base tip"
assert_contains "$OUT" "An unreadable guard is not permission to merge" "refusal states the fail-closed rule"
run "$LBL" "$(printf '%s\n' "$(doc "$good")" | jq -c 'del(.required)')"
assert_eq 1 "$RC" "a document without its required contexts refuses (unreadable, not none)"
run "$LBL" "$(doc "$good" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{"base_tip": null}')" --allow-stale-checks
assert_eq 0 "$RC" "--allow-stale-checks also covers an unreadable guard"
assert_contains "$OUT" "**OVERRIDDEN with \`--allow-stale-checks\`**" "the override of an unreadable guard is on record"

# Zero successful required checks is the required-context gate's to refuse
# (#10688), not this guard's: pending -> not stale, no refusal from here.
run "$LBL" "$(doc "$good" 2026-11-28T10:00:00Z 2026-11-26T09:00:00Z false '{
  "check_runs": [{"name": "ci", "status": "in_progress", "conclusion": null, "started_at": "2026-11-28T10:00:00Z", "completed_at": null}]}')"
assert_eq 0 "$RC" "a pending required check is not a stale-check refusal"

# Without --from-stdin the live reads need --repo: exit 2, never a silent skip.
RC=0
OUT="$(printf '%s\n' "$good" | "$LOOM_DAEMON_BIN" merge-pr release-hold --pr 9 --head-sha "$H" --operator alice --labels "$LBL" 2>/dev/null)" || RC=$?
assert_eq 2 "$RC" "no --repo and no --from-stdin is a usage error"
assert_not_contains "$OUT" "LOOM-HOLD-RELEASE-OK" "the guard is never skipped by omission"

# #16486: the operator must be a plausible forge login. A gh error body that
# reached stdout (the fleet facade's 403 JSON) must never be recorded as the
# releasing operator.
run_op() { # <operator> -> sets OUT, RC
  RC=0
  OUT="$(printf '%s\n' "$(doc "$good")" | "$LOOM_DAEMON_BIN" merge-pr release-hold --pr 9 --head-sha "$H" --operator "$1" --labels "$LBL" --from-stdin 2>/dev/null)" || RC=$?
}
run_op '{"message":"Resource not accessible by integration","status":"403"}'
assert_eq 1 "$RC" "a JSON 403 body as the operator refuses"
assert_contains "$OUT" "forge login could not be read" "JSON operator refusal names the unreadable login"
assert_contains "$OUT" "Nothing was written" "JSON operator refusal says nothing was written"
run_op $'alice\n'
assert_eq 1 "$RC" "an operator with a trailing newline refuses"
run_op "app/loom"
assert_eq 1 "$RC" "a bot spelling as the operator refuses"
run_op "a-human"
assert_eq 0 "$RC" "a plain hyphenated login still releases"
assert_contains "$OUT" "@a-human" "audit comment names the hyphenated operator"

# #16486: _release_champion_hold drives the real verb with a gh whose failed
# `api user` prints an error body on stdout (as the fleet facade does) and exits
# non-zero. The release must refuse, in --dry-run and live alike.
HOLD_FN="$(grep '^_release_champion_hold() {' "$MERGE_PR_SRC")"
[[ -n "$HOLD_FN" ]] || { echo "FATAL: could not extract _release_champion_hold" >&2; exit 2; }
HOLD_OUT_FILE="$(mktemp)"
# _release_champion_hold passes --repo/--base-ref (live forge reads, #16144);
# this case is about the operator login, so route the verb through a wrapper
# that feeds it an empty-requirements --from-stdin document instead of the forge.
HOLD_DAEMON="$(mktemp)"
cat >"$HOLD_DAEMON" <<WRAP
#!/usr/bin/env bash
args=(); skip=0
for a in "\$@"; do
  if [[ \$skip == 1 ]]; then skip=0; continue; fi
  case "\$a" in --repo|--base-ref) skip=1 ;; *) args+=("\$a") ;; esac
done
jq -cn --arg c "\$(cat)" '{comments: \$c, required: [], check_runs: []}' | exec "$LOOM_DAEMON_BIN" "\${args[@]}" --from-stdin
WRAP
chmod +x "$HOLD_DAEMON"
# shellcheck disable=SC2034  # the variables below are read by the eval'd _release_champion_hold
(
  eval "$HOLD_FN"
  gh() { echo '{"message":"Resource not accessible by integration","status":"403"}'; return 1; }
  _trusted_pr_comments() { printf '%s\n' "$good"; }
  _mp_daemon_roll_hint() { :; }
  warning() { echo "WARN: $*"; }
  error() { echo "ERROR: $*"; exit 1; }
  LOOM_DAEMON_BIN="$HOLD_DAEMON"; RELEASE_HOLD=true; PR_NUMBER=9; PR_JSON='{"base":{"ref":"main"}}'; PR_HEAD_SHA="$H"; PR_LABELS="$LBL"; REPO_NWO=o/r
  DRY_RUN=true; _release_champion_hold
  DRY_RUN=false; _release_champion_hold
) >"$HOLD_OUT_FILE" 2>&1 && RC=0 || RC=$?
OUT="$(cat "$HOLD_OUT_FILE")"; rm -f "$HOLD_OUT_FILE" "$HOLD_DAEMON"
assert_contains "$OUT" "[dry-run] Would BLOCK" "--dry-run blocks when gh api user fails with a body on stdout"
assert_not_contains "$OUT" "Would release" "--dry-run does not claim a release as the error body"
assert_eq 1 "$RC" "live --release-hold errors when gh api user fails with a body on stdout"
assert_contains "$OUT" "ERROR: Merge blocked: --release-hold refused" "live refusal is the fail-closed message"

# --- merge-pr.sh wiring --------------------------------------------------------
assert_contains "$(cat "$MERGE_PR_SRC")" "--release-hold) RELEASE_HOLD=true" "script parses --release-hold"
assert_contains "$(cat "$MERGE_PR_SRC")" "--allow-stale-checks) ALLOW_STALE_CHECKS=true" "script parses --allow-stale-checks"
assert_contains "$(cat "$MERGE_PR_SRC")" "merge-pr release-hold --pr \"\$PR_NUMBER\" --head-sha \"\$PR_HEAD_SHA\" --operator \"\$op\" --labels \"\$PR_LABELS\" --repo \"\$REPO_NWO\" --base-ref" "script passes --repo/--base-ref so the guard reads the forge"
assert_contains "$(cat "$MERGE_PR_SRC")" '[[ "${ALLOW_STALE_CHECKS:-false}" != "true" ]] || sg=(--allow-stale-checks)' "script passes --allow-stale-checks through to the verb"
assert_contains "$(cat "$MERGE_PR_SRC")" '--allow-stale-checks is valid only together with --release-hold' "--allow-stale-checks without --release-hold is an error"
# The flag is read in exactly one place: inside the --release-hold decision
# (a no-op unless RELEASE_HOLD), so the normal merge flow gains no guard.
hold_fn="$(grep '^_release_champion_hold() {' "$MERGE_PR_SRC")"
assert_contains "$hold_fn" '[[ "$RELEASE_HOLD" == "true" ]] || return 0' "the guard's only caller is a no-op without --release-hold"
assert_eq 1 "$(grep -c 'sg=(--allow-stale-checks)' "$MERGE_PR_SRC")" "the stale-check flag is wired in one place only"
assert_not_contains "$hold_fn" "forge_gh_" "the decision half makes no forge writes"

bare="$("$LOOM_DAEMON_BIN" merge-pr verdict-contradiction --pr 9 --head-sha "$H" --labels "$LBL" || true)"
assert_contains "$bare" "merge-pr.sh 9 --release-hold" "bare refusal on the hold shape names --release-hold"

echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]]
