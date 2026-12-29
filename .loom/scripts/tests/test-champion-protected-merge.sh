#!/usr/bin/env bash
# test-champion-protected-merge.sh - tests for Champion's protected-merge
# safeguards (#16712, operator ruling 2026-12-03 in #16708).
#
# champion-protected-merge.md is prose an LLM executes, so this extracts the
# shipped `protected_merge_*` functions from it and drives them against stub
# `loom-daemon` / `gh` binaries. It exercises the decision for: a hook
# refactor with complete evidence (admitted), a permission increase (operator,
# even with other evidence missing), unreadable grant evidence, a critical
# change whose reversal cannot be established, incomplete and failing required
# checks, a moved head, and the two sibling seams (#16709, #16710) absent -- the
# state before those slices land, which must keep the hold. It then pins the
# call sites in champion-pr-merge.md and champion-critical-file-hold.md.
#
# Usage:
#   ./defaults/scripts/tests/test-champion-protected-merge.sh

# shellcheck disable=SC2015,SC2016  # pass/fail chains; literal prompt text
set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"

if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../../.claude/commands/loom" && pwd)"
else
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../.claude/commands/loom" && pwd)"
fi
PROTECTED_MD="$PROMPT_DIR/champion-protected-merge.md"
CHAMPION_MD="$PROMPT_DIR/champion-pr-merge.md"
CF_HOLD_MD="$PROMPT_DIR/champion-critical-file-hold.md"

# shellcheck source=lib/assert.sh
source "$TEST_DIR/lib/assert.sh"

SRC="$(mktemp)"
STUB_DIR="$(mktemp -d)"
trap 'rm -f "$SRC"; rm -rf "$STUB_DIR"' EXIT

for fn in protected_merge_judge_evidence protected_merge_register_watch \
    protected_merge_required_ci_green protected_merge_record_hold protected_merge_eval protected_merge_admits_critical; do
    awk -v fn="$fn" '$0 ~ "^"fn"\\(\\) \\{"{f=1} f{print} f&&/^}/{exit}' "$PROTECTED_MD" >>"$SRC"
    grep -q "^$fn() {" "$SRC" && pass "$fn is shipped in champion-protected-merge.md" \
        || fail "$fn is shipped in champion-protected-merge.md"
done

HEAD=0123456789abcdef0123456789abcdef01234567
OTHER=fedcba9876543210fedcba9876543210fedcba98
GREEN_CHECKS="LOOM-CHECKS-GREEN $HEAD"

# Stubs read their behaviour from the environment and log every call.
cat >"$STUB_DIR/loom-daemon" <<'EOF'
#!/usr/bin/env bash
echo "loom-daemon $*" >>"$STUB_LOG"
case "$1 $2" in
  "forge wait-checks") [[ "$*" == "forge wait-checks 7 --required-only --require-configured --timeout 0" ]] || exit 2; printf '%s\n' "${STUB_CHECKS-}"; exit "${STUB_CHECKS_RC:-0}" ;;
  "forge grant-widening") printf '%s\n' "${STUB_GRANT_OUT:-GRANT_WIDENING=0}"; exit "${STUB_GRANT_RC:-0}" ;;
  "forge revert-safety") printf '%s\n' "${STUB_REVERT_OUT:-REVERT_SAFETY=1}"; exit "${STUB_REVERT_RC:-0}" ;;
  # Before #16709 / #16710 land, clap rejects the unknown subcommand with 2.
  "forge distinct-runtime-approvals") exit "${STUB_JUDGE_RC:-2}" ;;
  "main-ci-watch register") [ -z "${STUB_WATCH_OUT-}" ] || printf '%s\n' "$STUB_WATCH_OUT"; exit "${STUB_WATCH_RC:-2}" ;;
esac
exit 2
EOF
cat >"$STUB_DIR/gh" <<'EOF'
#!/usr/bin/env bash
echo "gh $*" >>"$STUB_LOG"
case "$1 $2" in
  "pr view") printf '%s\n' "${STUB_LIVE_HEAD-}"; exit 0 ;;
esac
exit 1
EOF
chmod +x "$STUB_DIR/loom-daemon" "$STUB_DIR/gh"

# decide [VAR=value ...] -- head: prints "RESULT|WHY", leaves the call log in $STUB_DIR/log.
decide() {
    local head="$1"; shift
    : >"$STUB_DIR/log"
    env STUB_LOG="$STUB_DIR/log" STUB_CHECKS="$GREEN_CHECKS" STUB_LIVE_HEAD="$HEAD" \
        STUB_JUDGE_RC=0 STUB_WATCH_RC=0 "$@" PATH="$STUB_DIR:$PATH" \
        bash -c "$(cat "$SRC")"'
protected_merge_eval 7 "$0"; printf "%s|%s" "$PROTECTED_MERGE_RESULT" "$PROTECTED_MERGE_WHY"' "$head"
}
result() { printf '%s' "${1%%|*}"; }
why() { printf '%s' "${1#*|}"; }
called() { grep -q "$1" "$STUB_DIR/log"; }

echo "--- a hook refactor with every safeguard in place is admitted ---"
out=$(decide "$HEAD")
assert_eq ADMIT "$(result "$out")" "kept-set refactor, no widening, reversal, CI, two runtimes, watch -> ADMIT"
called "main-ci-watch register --pr 7 --head $HEAD" && pass "the revert watch is registered for the admitted head" \
    || fail "the revert watch is registered for the admitted head"
called "forge grant-widening 7 --head $HEAD" && pass "the grant check is pinned to the head" \
    || fail "the grant check is pinned to the head"

echo "--- before #16709 / #16710 land, the seams keep the hold ---"
out=$(decide "$HEAD" STUB_JUDGE_RC=2 STUB_WATCH_RC=2)
assert_eq WAIT "$(result "$out")" "no distinct-runtime-approvals verb -> WAIT"
assert_contains "$(why "$out")" "#16709" "the reason names the missing second-runtime Judge"
called "main-ci-watch register" && fail "no watch registration without the Judge evidence" \
    || pass "no watch registration without the Judge evidence"
out=$(decide "$HEAD" STUB_WATCH_RC=2)
assert_eq WAIT "$(result "$out")" "no main-ci-watch verb -> WAIT"
assert_contains "$(why "$out")" "#16710" "the reason names the missing revert watch"
out=$(decide "$HEAD" STUB_JUDGE_RC=1)
assert_eq WAIT "$(result "$out")" "one approval, or two on the same runtime -> WAIT"

echo "--- a private seat refuses a protected merge by name (#16710) ---"
# placed [VAR=value ...]: prints "RESULT|PLACEMENT" and the marker line, if any.
placed() {
    env STUB_LOG="$STUB_DIR/log" STUB_CHECKS="$GREEN_CHECKS" STUB_LIVE_HEAD="$HEAD" \
        STUB_JUDGE_RC=0 STUB_WATCH_RC=0 "$@" PATH="$STUB_DIR:$PATH" \
        bash -c "$(cat "$SRC")"'
protected_merge_eval 7 "$0"; printf "%s|%s" "$PROTECTED_MERGE_RESULT" "$PROTECTED_MERGE_PLACEMENT"' "$HEAD"
}
REFUSED="LOOM-MAIN-CI-WATCH REFUSED pr=7 head=$HEAD reason=host_checkout_required"
assert_eq "CHAMPION-HOST-CHECKOUT-REQUIRED pr=7 head=$HEAD
WAIT|host_checkout_required" "$(placed STUB_WATCH_RC=3 STUB_WATCH_OUT="$REFUSED")" \
    "the typed refusal waits, and names the placement"
assert_eq "WAIT|" "$(placed STUB_WATCH_RC=1 STUB_WATCH_OUT="$REFUSED")" "another exit code is not a placement miss"
assert_eq "WAIT|" "$(placed STUB_WATCH_RC=3)" "exit 3 without the line is not a placement miss"
assert_eq "WAIT|" "$(placed STUB_WATCH_RC=3 STUB_WATCH_OUT="${REFUSED/$HEAD/$OTHER}")" \
    "a refusal for another head is not this one's"
assert_eq "WAIT|" "$(placed STUB_JUDGE_RC=1 STUB_WATCH_RC=3 STUB_WATCH_OUT="$REFUSED")" \
    "missing evidence is an ordinary wait, asked before the watch"
assert_eq "ADMIT|" "$(placed)" "a host checkout admits as before"

echo "--- a permission increase is the one human class ---"
out=$(decide "$HEAD" STUB_GRANT_RC=1 STUB_JUDGE_RC=2 STUB_WATCH_RC=2 \
    STUB_GRANT_OUT=$'GRANT_WIDENING=1\nGRANT_WIDENING_REASON=.github/workflows/ci.yml: token:contents: read -> write')
assert_eq OPERATOR "$(result "$out")" "a widening -> OPERATOR, even with other evidence missing"
assert_contains "$(why "$out")" "token:contents: read -> write" "the reason quotes the widening"
called "forge revert-safety" && fail "nothing after the widening is asked" || pass "nothing after the widening is asked"
out=$(decide "$HEAD" STUB_GRANT_RC=3 STUB_GRANT_OUT=$'GRANT_WIDENING=unknown\nGRANT_WIDENING_REASON=HTTP 502')
assert_eq WAIT "$(result "$out")" "unreadable grant evidence defers (WAIT, not OPERATOR, not ADMIT)"
assert_contains "$(why "$out")" "HTTP 502" "the deferral names the failed read"
out=$(decide "$HEAD" STUB_GRANT_RC=2 STUB_GRANT_OUT=)
assert_eq WAIT "$(result "$out")" "a daemon without forge grant-widening defers"

echo "--- a critical change whose reversal cannot be established waits ---"
out=$(decide "$HEAD" STUB_REVERT_RC=1 \
    STUB_REVERT_OUT=$'REVERT_SAFETY=0\nREVERT_SAFETY_UNPROVEN=db/migrations/0002.sql: DROP TABLE')
assert_eq WAIT "$(result "$out")" "unproven reversal -> WAIT (rework or evidence), not OPERATOR"
assert_contains "$(why "$out")" "db/migrations/0002.sql" "the reason names the file"

echo "--- required CI must be complete and green on the head ---"
out=$(decide "$HEAD" STUB_CHECKS="LOOM-CHECKS-TIMEOUT $HEAD ci" STUB_CHECKS_RC=8)
assert_eq WAIT "$(result "$out")" "incomplete required checks -> WAIT"
assert_contains "$(why "$out")" "$HEAD ci" "the reason names the pending check"
out=$(decide "$HEAD" STUB_CHECKS="LOOM-CHECKS-RED $HEAD ci" STUB_CHECKS_RC=1)
assert_eq WAIT "$(result "$out")" "a failing required check -> WAIT"
out=$(decide "$HEAD" STUB_CHECKS="LOOM-CHECKS-TIMEOUT $HEAD ci" STUB_CHECKS_RC=1)
assert_eq WAIT "$(result "$out")" "a cancelled required check -> WAIT"
out=$(decide "$HEAD" STUB_CHECKS= STUB_CHECKS_RC=1)
assert_eq WAIT "$(result "$out")" "no required checks, or an unreadable read -> WAIT"

out=$(decide "$HEAD" STUB_CHECKS="LOOM-CHECKS-GREEN $OTHER")
assert_eq WAIT "$(result "$out")" "green on a different head waits"

echo "--- a moved head waits, and registers nothing ---"
out=$(decide "$HEAD" STUB_LIVE_HEAD="$OTHER")
assert_eq WAIT "$(result "$out")" "head moved after the evidence was read -> WAIT"
called "main-ci-watch register" && fail "a moved head registers no watch" || pass "a moved head registers no watch"
for bad in "" "not-a-sha"; do
    out=$(decide "$bad")
    assert_eq WAIT "$(result "$out")" "unpinned head '$bad' -> WAIT"
done

echo "--- one evaluation per PR head per pass ---"
: >"$STUB_DIR/log"
out=$(env STUB_LOG="$STUB_DIR/log" STUB_CHECKS="$GREEN_CHECKS" STUB_LIVE_HEAD="$HEAD" STUB_JUDGE_RC=0 STUB_WATCH_RC=0 \
    PATH="$STUB_DIR:$PATH" bash -c "$(cat "$SRC")"'
protected_merge_eval 7 "$0"; protected_merge_eval 7 "$0"; printf "%s" "$PROTECTED_MERGE_RESULT"' "$HEAD")
assert_eq ADMIT "$out" "a repeat ask returns the cached result"
assert_eq 1 "$(grep -c 'main-ci-watch register' "$STUB_DIR/log")" "the watch is registered once, not per criterion"

echo "--- the critical-files check-loop's question ---"
out=$(env STUB_LOG="$STUB_DIR/log" STUB_CHECKS="$GREEN_CHECKS" STUB_LIVE_HEAD="$HEAD" STUB_JUDGE_RC=0 STUB_WATCH_RC=0 \
    EXPECTED_HEAD="$HEAD" PATH="$STUB_DIR:$PATH" bash -c "$(cat "$SRC")"'
if protected_merge_admits_critical package.json 7; then echo admit; else echo hold; fi')
assert_eq admit "$out" "an additive critical change with every safeguard is admitted"
out=$(env STUB_LOG="$STUB_DIR/log" STUB_CHECKS="$GREEN_CHECKS" STUB_LIVE_HEAD="$HEAD" STUB_JUDGE_RC=0 STUB_WATCH_RC=0 \
    STUB_REVERT_RC=1 EXPECTED_HEAD="$HEAD" PATH="$STUB_DIR:$PATH" bash -c "$(cat "$SRC")"'
if protected_merge_admits_critical db/migrations/1.sql 7; then echo admit; else echo hold; fi')
assert_eq hold "$out" "a critical change with no established reversal is not admitted"
out=$(bash -c 'if protected_merge_admits_critical x 7 2>/dev/null; then echo admit; else echo hold; fi')
assert_eq hold "$out" "an older prompt without the function holds (the check-loop's elif)"

# A batch pass shares one shell: PR 41's permission increase must not become PR 42's
# disposition when PR 42's repository lookup fails.
: >"$STUB_DIR/log"
out=$(env -u EXPECTED_HEAD STUB_LOG="$STUB_DIR/log" STUB_GRANT_RC=1 \
    STUB_GRANT_OUT=$'GRANT_WIDENING=1\nGRANT_WIDENING_REASON=x: token:contents: read -> write' \
    PATH="$STUB_DIR:$PATH" bash -c "$(cat "$SRC")"'
protected_merge_eval 41 "$0"; printf "%s\n" "$PROTECTED_MERGE_RESULT"
git() { return 128; }
if protected_merge_admits_critical package.json 42; then echo admit; else echo hold; fi
printf "%s|%s|%s" "$PROTECTED_MERGE_RESULT" "$PROTECTED_MERGE_WHY" "$PROTECTED_MERGE_KEY"' "$HEAD")
assert_eq $'OPERATOR\nhold\nWAIT|repository lookup failed|42@' "$out" \
    "a failed lookup gives the second PR its own WAIT and reason, not the previous PR's"
called "forge grant-widening 42" && fail "a failed lookup reads nothing for the PR" \
    || pass "a failed lookup reads nothing for the PR"

# ---------------------------------------------------------------------------
# AC3: a previously held PR, driven through the REAL self-release block and the
# REAL Step 3 block extracted from champion-pr-merge.md, against stubbed forge.
# ---------------------------------------------------------------------------
echo "--- a held PR is released by the safeguards and handed off at the registered head ---"

WORK="$STUB_DIR/work"
mkdir -p "$WORK/.loom/scripts"
git -C "$WORK" init -q -b main 2>/dev/null || git -C "$WORK" init -q
cat >"$WORK/.loom/scripts/merge-pr.sh" <<'EOF'
#!/usr/bin/env bash
echo "merge-pr.sh $*" >>"$STUB_LOG"
exit 0
EOF
chmod +x "$WORK/.loom/scripts/merge-pr.sh"

# A standing legacy hold gets one assessment, then no duplicate comment on a repeat.
cat >"$WORK/.loom/scripts/post-comment.sh" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$4" >>"$STUB_LOG"
EOF
chmod +x "$WORK/.loom/scripts/post-comment.sh"
assess() {
  (cd "$WORK" && env STUB_LOG="$STUB_DIR/assess" bash -c "$(cat "$SRC")"'
    protected_merge_record_hold 7 merge-risk "$1" "$2" "$3"' _ "$HEAD" "$1" "$2")
}
legacy=$(jq -n --arg h "$HEAD" '{comments:[{body:("<!-- champion:merge-risk-hold -->\n<!-- champion:hold-state head="+$h+" -->")}]}')
assess WAIT "$legacy"
notice=$(cat "$STUB_DIR/assess")
assert_contains "$notice" "state=waiting head=$HEAD" "the legacy hold records a same-head retry"
waiting=$(jq --arg notice "$notice" '.comments += [{body:$notice}]' <<<"$legacy")
: >"$STUB_DIR/assess"
assess WAIT "$waiting"
assert_eq "" "$(cat "$STUB_DIR/assess")" "an unchanged waiting disposition is silent"
assess OPERATOR "$waiting"
assert_contains "$(cat "$STUB_DIR/assess")" "state=operator head=$HEAD" "a widening stops the retry"

# The stubs above only knew the decision verbs: teach them the calls the two real blocks make.
cat >"$STUB_DIR/loom-daemon" <<'EOF'
#!/usr/bin/env bash
echo "loom-daemon $*" >>"$STUB_LOG"
case "$1 $2" in
  "forge wait-checks") [[ "$*" == "forge wait-checks 7 --required-only --require-configured --timeout 0" ]] || exit 2; printf '%s\n' "${STUB_CHECKS-}"; exit "${STUB_CHECKS_RC:-0}" ;;
  "forge grant-widening") printf '%s\n' "${STUB_GRANT_OUT:-GRANT_WIDENING=0}"; exit "${STUB_GRANT_RC:-0}" ;;
  "forge revert-safety") printf '%s\n' "${STUB_REVERT_OUT:-REVERT_SAFETY=1}"; exit "${STUB_REVERT_RC:-0}" ;;
  "forge distinct-runtime-approvals") exit "${STUB_JUDGE_RC:-2}" ;;
  "main-ci-watch register") [ -z "${STUB_WATCH_OUT-}" ] || printf '%s\n' "$STUB_WATCH_OUT"; exit "${STUB_WATCH_RC:-2}" ;;
  "park-record decision") exit 0 ;;
  "champion-hold classify") printf '%s\n' "${STUB_HOLD_OUT:-champion-hold pr=7 state=clear head=x}"; exit 0 ;;
  "forge merge-queue")
    [ "$3" = step ] || exit 2
    printf '%s\n' "${STUB_QUEUE_OUT:-LOOM-MERGE-QUEUE-DIRECT pr=7}"; exit "${STUB_QUEUE_RC:-0}" ;;
esac
exit 2
EOF
cat >"$STUB_DIR/gh" <<'EOF'
#!/usr/bin/env bash
echo "gh $*" >>"$STUB_LOG"
case "$1 $2" in
  "pr view") printf '%s\n' "${STUB_LIVE_HEAD-}"; exit 0 ;;
  "api "*) printf '%s\n' "${STUB_FILES-}"; exit "${STUB_FILES_RC:-0}" ;;
esac
exit 1
EOF
chmod +x "$STUB_DIR/loom-daemon" "$STUB_DIR/gh"

# The shipped definitions the self-release block reads, then the block itself (its one
# placeholder, the model's stated confidence, pinned to 0: this path never forms one).
REL_SRC="$STUB_DIR/release-src.sh"
awk '/^KEPT_SET_PATTERNS=\(/{f=1} f{print} f&&/^\)/{exit}' "$CHAMPION_MD" >"$REL_SRC"
for fn in self_release_threshold self_release_clears kept_set_hit; do
    awk -v fn="$fn" '$0 ~ "^"fn"\\(\\) \\{"{f=1} f{print} f&&/^}/{exit}' "$CHAMPION_MD" >>"$REL_SRC"
done
cat "$SRC" >>"$REL_SRC"
awk '/^if \[ "\$OPEN_CONDITION" = true \] && kept_set_hit "\$PR_NUMBER"; then$/{f=1} f{print} f&&/^fi$/{exit}' \
    "$CHAMPION_MD" | sed 's/^  SELF_CONF=<.*>$/  SELF_CONF=0/' >>"$REL_SRC"
grep -q 'protected_merge_eval "\$PR_NUMBER"' "$REL_SRC" && pass "the real self-release block was extracted" \
    || fail "the real self-release block was extracted"

STEP3_SRC="$STUB_DIR/step3-src.sh"
awk '/^```bash$/{buf=""; inb=1; next} /^```$/{if(inb && buf ~ /Attempting to merge PR/){printf "%s", buf; exit} inb=0; next} inb{buf=buf $0 "\n"}' \
    "$CHAMPION_MD" >"$STEP3_SRC"
grep -q 'CHAMPION-MERGE-OUTCOME' "$STEP3_SRC" && pass "the real Step 3 merge block was extracted" \
    || fail "the real Step 3 merge block was extracted"

# release [VAR=value ...]: a held, kept-set PR at $HEAD. Prints KEY=value lines.
release() {
    : >"$STUB_DIR/log"
    env STUB_LOG="$STUB_DIR/log" STUB_CHECKS="$GREEN_CHECKS" STUB_LIVE_HEAD="$HEAD" \
        STUB_JUDGE_RC=0 STUB_WATCH_RC=0 STUB_FILES=$'loom-daemon/src/judge_backstop.rs' \
        PR_NUMBER=7 PR_JSON="{\"headRefOid\":\"$HEAD\"}" HOLD_AT=then \
        OPEN_CONDITION=false PRIOR_HOLD=true RELEASE_REASON= MERGE_BLOCKED_BY_HOLD=true \
        "$@" PATH="$STUB_DIR:$PATH" bash -c "$(cat "$REL_SRC")"'
printf "RELEASE=%s\nBLOCKED=%s\nHEAD=%s\nADMIT_BLOCK=%s\nREVERSAL=%s\nNOTE=%s\n" \
  "$RELEASE_REASON" "$MERGE_BLOCKED_BY_HOLD" "${PROTECTED_MERGE_HEAD:-}" "${PROTECTED_MERGE_BLOCK:+yes}" \
  "${HOLD_REVERSAL_BLOCK:+yes}" "$(printf "%s" "${PROTECTED_MERGE_NOTE:-}" | grep -o "state=[a-z]*" | head -n1)"'
}
field() { printf '%s\n' "$1" | sed -n "s/^$2=//p" | head -n1; }

# handoff HEAD_PIN [VAR=value ...]: the real Step 3 block, in a scratch repo with a stub merge-pr.sh.
handoff() {
    local pin="$1"; shift
    : >"$STUB_DIR/log"
    (cd "$WORK" && env STUB_LOG="$STUB_DIR/log" ${pin:+EXPECTED_HEAD="$pin"} "$@" PATH="$STUB_DIR:$PATH" \
        bash -c "$(cat "$STEP3_SRC")" step3 7)
}

out=$(release)
assert_eq "protected-merge safeguards (#16712)" "$(field "$out" RELEASE)" "ADMIT on a held kept-set PR names the safeguards as the release"
assert_eq false "$(field "$out" BLOCKED)" "the hold no longer blocks the merge this pass"
assert_eq yes "$(field "$out" REVERSAL)" "the mandatory reversal block is produced for the held PR"
assert_eq yes "$(field "$out" ADMIT_BLOCK)" "the admission record is produced"
PINNED=$(field "$out" HEAD)
assert_eq "$HEAD" "$PINNED" "the admitted head is the head the evidence was read at"
REGISTERED=$(sed -n 's/^loom-daemon main-ci-watch register --pr 7 --head \([0-9a-f]*\).*/\1/p' "$STUB_DIR/log" | head -n1)
assert_eq "$HEAD" "$REGISTERED" "the revert watch was registered for exactly that head"

echo "--- direct handoff: the merge is pinned to the registered head ---"
hout=$(handoff "$PINNED")
MERGED=$(sed -n 's/^merge-pr.sh 7 --auto --expected-head \([0-9a-f]*\)$/\1/p' "$STUB_DIR/log" | head -n1)
assert_eq "$REGISTERED" "$MERGED" "merge-pr.sh --expected-head is the registered head"
assert_contains "$hout" "CHAMPION-MERGE-OUTCOME pr=7 rc=0" "the direct merge completes"
assert_contains "$(cat "$STUB_DIR/log")" "forge merge-queue step 7 --approved-sha $REGISTERED" "the queue step is asked about the registered head"

echo "--- queue handoff: the enqueue is pinned to the registered head, nothing merges directly ---"
hout=$(handoff "$PINNED" STUB_QUEUE_OUT='LOOM-MERGE-QUEUE-QUEUED pr=7' STUB_QUEUE_RC=7)
assert_contains "$(cat "$STUB_DIR/log")" "forge merge-queue step 7 --approved-sha $REGISTERED" "the queue is handed the registered head"
called "merge-pr.sh" && fail "a queued PR is not also merged directly" || pass "a queued PR is not also merged directly"
assert_contains "$hout" "CHAMPION-MERGE-OUTCOME pr=7 rc=7" "a queued handoff is not-merged-this-pass, not a failure"

echo "--- an independent outstanding hold survives the safeguards ---"
# (a) An operator-named release condition holds first: no release, no evidence read, no watch.
out=$(release OPEN_CONDITION=true)
assert_eq "" "$(field "$out" RELEASE)" "an open operator release condition is not released by ADMIT-able evidence"
assert_eq true "$(field "$out" BLOCKED)" "the PR stays blocked by its hold"
called "main-ci-watch register" && fail "no revert watch is registered for a PR that stays held" \
    || pass "no revert watch is registered for a PR that stays held"
# (b) A grant widening keeps the hold and says it is the human class.
out=$(release STUB_GRANT_RC=1 STUB_GRANT_OUT=$'GRANT_WIDENING=1\nGRANT_WIDENING_REASON=x: token:contents: read -> write')
assert_eq "" "$(field "$out" RELEASE)" "a grant widening does not release the hold"
assert_eq true "$(field "$out" BLOCKED)" "a grant widening keeps the PR blocked"
assert_eq state=operator "$(field "$out" NOTE)" "the hold notice marks the human class"
# (c) Even after an ADMIT, a hold the sticky-hold classifier still reports stops Step 3 at the boundary.
hout=$(handoff "$PINNED" STUB_HOLD_OUT='champion-hold pr=7 state=held head=x')
assert_contains "$hout" "CHAMPION-HOLD-SKIP pr=7" "a still-standing hold is honoured at the merge boundary"
called "merge-pr.sh" && fail "a still-held PR is not merged" || pass "a still-held PR is not merged"
called "merge-queue step" && fail "a still-held PR is not enqueued" || pass "a still-held PR is not enqueued"

# (d) A private seat keeps the hold and leaves the marker that places the next step.
out=$(release STUB_WATCH_RC=3 STUB_WATCH_OUT="$REFUSED")
assert_eq true "$(field "$out" BLOCKED)" "a private seat's refusal keeps the PR held"
assert_eq state=waiting "$(field "$out" NOTE)" "and records the waiting state the dispatcher places by"

echo "--- call sites ---"
assert_doc_contains "$CHAMPION_MD" 'protected_merge_eval "$PR_NUMBER" "$(jq -r '"'"'.headRefOid'"'"' <<<"$PR_JSON")"' \
    "the kept-set branch of Self-release asks the safeguards"
assert_doc_contains "$CHAMPION_MD" 'elif protected_merge_admits_critical "$file" <number> 2>/dev/null; then' \
    "the critical-files check-loop asks the safeguards before it can FAIL"
assert_doc_contains "$CHAMPION_MD" '${PROTECTED_MERGE_BLOCK:-}' "the pre-merge comment carries the admission record"
assert_doc_contains "$CHAMPION_MD" 'EXPECTED_HEAD=<PROTECTED_MERGE_HEAD>' "Step 3 pins the merge to the admitted head"
assert_doc_contains "$CHAMPION_MD" '<!-- champion:protected-merge state=operator' "the merge-risk hold notice marks the human class"
assert_doc_contains "$CHAMPION_MD" '<!-- champion:protected-merge state=waiting' "the merge-risk hold notice marks a PR waiting for evidence"
assert_doc_contains "$CF_HOLD_MD" '<!-- champion:protected-merge state=operator' "the critical-file hold notice marks the human class"
assert_doc_contains "$CF_HOLD_MD" '<!-- champion:protected-merge state=waiting' "the critical-file hold notice marks a PR waiting for evidence"
assert_doc_contains "$CHAMPION_MD" '`$CRITERION3_PROTECTED_RESULT` / `$PROTECTED_MERGE_WHY`' "the critical-file handoff names the variable the hold tick reads"
assert_doc_contains "$CF_HOLD_MD" '${CRITERION3_PROTECTED_RESULT:-}' "the hold tick reads CRITERION3_PROTECTED_RESULT"
assert_doc_contains "$CHAMPION_MD" 'kept set, protected-merge `ADMIT` (#16712)' "a previously held PR is released through the sticky-hold table"
# The kept set still never self-releases on confidence.
assert_doc_contains "$CHAMPION_MD" "A kept-set PR is never self-released at any confidence" \
    "self-release still never reaches the kept set"
# champion-reference.md leaves release and re-arm to the hold's state machine.
assert_doc_contains "$PROMPT_DIR/champion-reference.md" '"The state machine" alone decides' \
    "champion-reference.md defers critical-file release to the state machine"

echo
echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]] || exit 1
