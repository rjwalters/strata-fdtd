#!/usr/bin/env bash
# test-champion-targeted-modes.sh - Champion's targeted and non-item modes
# (#11859): `/loom:champion --pr N`, `--issue N`, `--non-item`.
#
# THE GAP: the step dispatcher hands Champion one item per step, but
# champion.md had no argument handling: it always discovered its own queues.
# And a targeted merge could not pin the head it evaluated (merge-pr.sh read
# its own), so a push after evaluation was merged under a stale verdict.
#
# WHAT THIS SUITE DOES
#   1. BEHAVIOUR -- champion-pr-merge.md's Step 3 block is EXTRACTED and RUN
#      against stubs: with no EXPECTED_HEAD (batch) it is unchanged: the head
#      comes from its own read and merge-pr.sh gets no --expected-head. With
#      EXPECTED_HEAD set (--pr N) the evaluated SHA is the queue's
#      --approved-sha and merge-pr.sh's --expected-head, with no head re-read;
#      merge-pr.sh's exit 8 re-queues and is never "Merge failed".
#   2. WIRING -- champion.md routes the three arguments to
#      champion-targeted.md and leaves the no-argument batch pass in place;
#      champion-targeted.md defines each mode's outcomes, the --issue verdict
#      set lives in ONE table, and --non-item skips both item queues.
#   3. TRIAGE (#12499) -- --pr N's step-1 block is EXTRACTED and RUN against a
#      stub PR read: an open, non-draft PR with no stage label, hold or claim
#      is TRIAGE=yes and nothing else is; an untrusted author's fork PR is
#      UNTRUSTED_FORK=yes and must end triage-operator, never triaged; the
#      triage section has exactly its outcomes, each one label transition,
#      review-requested the normal case.
#
# Hermetic: file reads plus a mktemp -d dir with stub gh / git / loom-daemon /
# merge-pr.sh. No forge, no network.

# SC2034: MARGV / QARGV / VERDICTS are read inside `check ... eval '...'` strings.
# shellcheck disable=SC2034

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
pick_dir() { if [[ -d "$REPO_ROOT/$1" ]]; then echo "$REPO_ROOT/$1"; else echo "$REPO_ROOT/$2"; fi; }
ROLE_DIR="$(pick_dir defaults/.claude/commands/loom .claude/commands/loom)"
CHAMPION_MD="$ROLE_DIR/champion.md"
TARGETED_MD="$ROLE_DIR/champion-targeted.md"
PR_MERGE_MD="$ROLE_DIR/champion-pr-merge.md"

PASS=0; FAIL=0
ok()   { PASS=$((PASS+1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL+1)); echo "  FAIL: $1"; }
check() { local d="$1"; shift; if "$@"; then ok "$d"; else fail "$d"; echo "----- output -----"; echo "${out:-}"; echo "------------------"; fi; }
has()   { [[ "$out" == *"$1"* ]]; }
hasnt() { [[ "$out" != *"$1"* ]]; }
doc_has()   { grep -qF -- "$2" "$1"; }
doc_lacks() { ! grep -qF -- "$2" "$1"; }

for f in "$CHAMPION_MD" "$TARGETED_MD" "$PR_MERGE_MD"; do
  [[ -f "$f" ]] || { echo "FAIL: missing $f"; exit 1; }
done

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bin" "$TMP/.loom/scripts"

# ---------------------------------------------------------------------------
echo "--- 1. Step 3 merge block, batch vs --pr N ---"
awk '/^```bash$/{buf="";inb=1;next} /^```$/{if(inb&&buf~/merge-queue step/){printf "%s",buf;exit} inb=0} inb{buf=buf $0 "\n"}' "$PR_MERGE_MD" > "$TMP/step3.sh"
[[ -s "$TMP/step3.sh" ]] || { echo "FAIL: could not extract Step 3 block"; exit 1; }
bash -n "$TMP/step3.sh" || { echo "FAIL: Step 3 block is not valid bash"; exit 1; }

# git: only `rev-parse --path-format=absolute --git-common-dir` answers (it keys the
# temp dir where the --pr pin file lives, #13200).
mkdir -p "$TMP/gitdir"
PIN_KEY="$(printf '%s\n' "$TMP/gitdir" | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-12)"
# An empty key would aim the cleanup trap at the shared /tmp/loom-champion/.
[[ "$PIN_KEY" =~ ^[0-9a-f]{12}$ ]] || { echo "FAIL: could not derive the pin key"; exit 1; }
PIN_DIR="/tmp/loom-champion/$PIN_KEY"
mkdir -p "$PIN_DIR"; trap 'rm -rf "$TMP" "$PIN_DIR"' EXIT
cat > "$TMP/bin/git" <<S
#!/usr/bin/env bash
[ -n "\${FAKE_GIT_FAIL:-}" ] && { echo "git \$*" >>"$TMP/git-failed"; exit 128; }
[ "\$*" = "rev-parse --path-format=absolute --git-common-dir" ] && echo "$TMP/gitdir"
exit 0
S
cat > "$TMP/bin/gh" <<S
#!/usr/bin/env bash
case "\$*" in
  "api --paginate repos/"*"/commits?per_page=100") echo '[]' ;;
  "api repos/"*"/pulls/"*)
    [ "\${FAKE_UNREAD_PR:-}" = "\${2##*/}" ] && exit 1
    printf '%s' "\${FAKE_PR_JSON:-}" ;;
  *"--json headRefOid"*) echo HEAD_READ >> "$TMP/gh-calls"; echo "\${FAKE_HEAD:-1111111111111111111111111111111111111111}" ;;
esac
exit 0
S
cat > "$TMP/bin/loom-daemon" <<S
#!/usr/bin/env bash
case "\$*" in
  "forge trusted-comments --fetch "*) echo '[]'; exit 0 ;;
  "forge merge-queue step "*) printf '%s\n' "\$*" >> "$TMP/queue-argv"; echo LOOM-MERGE-QUEUE-DIRECT; exit 0 ;;
  "champion-hold classify "*) echo "LOOM-CHAMPION-HOLD state=clear pr=42 detail=-"; exit 0 ;;
esac
exit 99
S
cat > "$TMP/.loom/scripts/merge-pr.sh" <<S
#!/usr/bin/env bash
printf '%s\n' "\$*" > "$TMP/merge-argv"
exit \${MERGE_STUB_RC:-0}
S
chmod +x "$TMP"/bin/* "$TMP/.loom/scripts/merge-pr.sh"

EVAL_SHA=2222222222222222222222222222222222222222
run_step3() { # [EXPECTED_HEAD]
  rm -f "$TMP/gh-calls" "$TMP/queue-argv" "$TMP/merge-argv"
  if [[ -n "${1:-}" ]]; then
    out=$( cd "$TMP" && EXPECTED_HEAD="$1" PATH="$TMP/bin:$PATH" bash "$TMP/step3.sh" 42 2>&1 )
  else
    out=$( cd "$TMP" && env -u EXPECTED_HEAD PATH="$TMP/bin:$PATH" bash "$TMP/step3.sh" 42 2>&1 )
  fi
  MARGV="$(cat "$TMP/merge-argv" 2>/dev/null)"; QARGV="$(cat "$TMP/queue-argv" 2>/dev/null)"
}

run_step3
check "batch: merge-pr.sh argv is exactly today's" eval '[[ "$MARGV" == "42 --auto" ]]'
check "batch: the head comes from Step 3's own read" eval '[[ -s "$TMP/gh-calls" ]] && [[ "$QARGV" == *"--approved-sha 1111111111111111111111111111111111111111"* ]]'

run_step3 "$EVAL_SHA"
check "--pr N: merge-pr.sh gets --expected-head <evaluated sha>" eval '[[ "$MARGV" == "42 --auto --expected-head $EVAL_SHA" ]]'
check "--pr N: the queue authorizes the evaluated sha, not a fresh read" eval '[[ "$QARGV" == *"--approved-sha $EVAL_SHA"* ]] && [[ ! -s "$TMP/gh-calls" ]]'
check "--pr N, merged: outcome rc=0" has "CHAMPION-MERGE-OUTCOME pr=42 rc=0"

export MERGE_STUB_RC=8
run_step3 "$EVAL_SHA"
check "exit 8 (head moved after evaluation) re-queues, never 'Merge failed'" \
  eval 'has "not merged this pass (exit 8)" && hasnt "Merge failed" && has "CHAMPION-MERGE-OUTCOME pr=42 rc=8"'
export MERGE_STUB_RC=1
run_step3 "$EVAL_SHA"
check "exit 1 is still a failure under --pr N" eval 'has "Merge failed for PR #42"'
unset MERGE_STUB_RC

echo "--- 1b. the --pr pin file: fail closed when the pin does not reach Step 3 ---"
PIN_FILE="$PIN_DIR/pin-pr-42"
printf '%s\n' "$EVAL_SHA" > "$PIN_FILE"
run_step3
check "pin file + NO EXPECTED_HEAD (the env var was lost between calls): no merge, no queue call" \
  eval '[[ ! -e "$TMP/merge-argv" && ! -e "$TMP/queue-argv" ]]'
check "pin file + no EXPECTED_HEAD: CHAMPION-PIN-MISSING names the SHA to write, outcome rc=9 (re-queued, #11861)" \
  eval 'has "CHAMPION-PIN-MISSING pr=42: set EXPECTED_HEAD=$EVAL_SHA" && has "CHAMPION-MERGE-OUTCOME pr=42 rc=9"'
check "a lost pin is a re-queue, never 'Merge failed' (#11861)" \
  eval 'has "not merged this pass (exit 9)" && hasnt "Merge failed"'
run_step3 1111111111111111111111111111111111111111
check "pin file + a DIFFERENT EXPECTED_HEAD: no merge" eval '[[ ! -e "$TMP/merge-argv" ]] && has CHAMPION-PIN-MISSING'
run_step3 "$EVAL_SHA"
check "pin file + the literal pinned SHA: merges pinned" \
  eval '[[ "$MARGV" == "42 --auto --expected-head $EVAL_SHA" ]] && hasnt CHAMPION-PIN-MISSING'
touch -t 202001010000 "$PIN_FILE"
run_step3
check "a pin file over 60 minutes old (a crashed step) no longer blocks the batch merge" \
  eval '[[ "$MARGV" == "42 --auto" ]] && hasnt CHAMPION-PIN-MISSING'
# #11902: the pin records its step's agent process ($PPID); while that runs, a
# step longer than 60 minutes keeps its backstop (up to 24h).
sleep 600 & LIVE_PID=$!
( exit 0 ) & DEAD_PID=$!; wait "$DEAD_PID"
two_hours_ago() { touch -t "$(date -r $(( $(date +%s) - 7200 )) +%Y%m%d%H%M 2>/dev/null || date -d @$(( $(date +%s) - 7200 )) +%Y%m%d%H%M)" "$PIN_FILE"; }
printf '%s %s\n' "$EVAL_SHA" "$LIVE_PID" > "$PIN_FILE"; two_hours_ago
run_step3
check "a 2h-old pin whose step process still runs (a long --pr step) still refuses an unpinned merge" \
  eval '[[ ! -e "$TMP/merge-argv" ]] && has "CHAMPION-PIN-MISSING pr=42: set EXPECTED_HEAD=$EVAL_SHA"'
run_step3 "$EVAL_SHA"
check "the long step's literal pin still merges pinned" \
  eval '[[ "$MARGV" == "42 --auto --expected-head $EVAL_SHA" ]]'
printf '%s %s\n' "$EVAL_SHA" "$DEAD_PID" > "$PIN_FILE"; two_hours_ago
run_step3
check "a 2h-old pin whose step process is gone (a crashed step) does not block the batch merge" \
  eval '[[ "$MARGV" == "42 --auto" ]] && hasnt CHAMPION-PIN-MISSING'
printf '%s %s\n' "$EVAL_SHA" "$LIVE_PID" > "$PIN_FILE"; touch -t 202001010000 "$PIN_FILE"
run_step3
check "a live process cannot hold a pin past 24h (pid reuse)" \
  eval '[[ "$MARGV" == "42 --auto" ]] && hasnt CHAMPION-PIN-MISSING'
printf '%s %s\n' "$EVAL_SHA" "$LIVE_PID" > "$PIN_FILE"
run_step3
check "a fresh pin with a recorded pid reads the SHA alone" \
  eval 'has "CHAMPION-PIN-MISSING pr=42: set EXPECTED_HEAD=$EVAL_SHA in this block"'
kill "$LIVE_PID" 2>/dev/null; wait "$LIVE_PID" 2>/dev/null
rm -f "$PIN_FILE"

echo "--- 1b2. a host with shasum and no sha256sum (macOS without GNU coreutils) ---"
# A PATH holding only what the blocks call, with shasum as the one SHA-256 tool.
mkdir -p "$TMP/shasum-only"
for t in bash cat cut date env find grep head jq mkdir mktemp rm sed tr; do ln -s "$(command -v "$t")" "$TMP/shasum-only/$t"; done
if command -v shasum >/dev/null 2>&1; then
  ln -s "$(command -v shasum)" "$TMP/shasum-only/shasum"
else
  printf '#!%s\n[ "$1 $2" = "-a 256" ] && exec %s\nexit 1\n' "$(command -v bash)" "$(command -v sha256sum)" > "$TMP/shasum-only/shasum"
  chmod +x "$TMP/shasum-only/shasum"
fi
awk '/^   CHAMPION_GIT_DIR=/{on=1} on{sub(/^   /,""); print} on && /^echo "EVALUATED_SHA=/{exit}' "$TARGETED_MD" | sed 's/pin-pr-N/pin-pr-42/g' > "$TMP/pin-write.sh"
rm -f "$PIN_FILE"
out=$( cd "$TMP" && EVALUATED_SHA="$EVAL_SHA" PATH="$TMP/bin:$TMP/shasum-only" bash "$TMP/pin-write.sh" 2>&1 ); rc=$?
check "shasum only: step 1 writes the pin under the same key" \
  eval '[[ $rc -eq 0 && "$(cat "$PIN_FILE" 2>/dev/null)" == "$EVAL_SHA "* ]]'
rm -f "$TMP/merge-argv" "$TMP/queue-argv"
out=$( cd "$TMP" && env -u EXPECTED_HEAD PATH="$TMP/bin:$TMP/shasum-only" bash "$TMP/step3.sh" 42 2>&1 )
check "shasum only: Step 3 reads that pin back" \
  eval '[[ ! -e "$TMP/merge-argv" ]] && has "CHAMPION-PIN-MISSING pr=42: set EXPECTED_HEAD=$EVAL_SHA"'
rm -f "$PIN_FILE"

echo "--- 1c. a failed repository lookup stops before any state access ---"
export FAKE_GIT_FAIL=1
run_step3 "$EVAL_SHA"
check "Step 3: no repository, no merge and no queue call" \
  eval '[[ ! -e "$TMP/merge-argv" && ! -e "$TMP/queue-argv" ]] && has "CHAMPION-PIN-UNREADABLE pr=42" && has "CHAMPION-MERGE-OUTCOME pr=42 rc=9"'
awk '/^   CHAMPION_GIT_DIR=/{on=1} on{sub(/^   /,""); print} on && /^echo "EVALUATED_SHA=/{exit}' "$TARGETED_MD" > "$TMP/pin.sh"
awk '/^### 0\. PR facts:/{on=1} on&&/^```bash$/{inb=1;next} inb&&/^```$/{exit} inb{print}' "$PR_MERGE_MD" | sed 's/<number>/42/g' > "$TMP/facts.sh"
# The key an unchecked lookup would derive: the hash of empty input.
EMPTY_DIR="/tmp/loom-champion/$({ sha256sum 2>/dev/null || shasum -a 256; } </dev/null | cut -c1-12)"
for b in pin facts; do
  [[ -s "$TMP/$b.sh" ]] || { echo "FAIL: could not extract the $b block"; exit 1; }
  bash -n "$TMP/$b.sh" || { echo "FAIL: the $b block is not valid bash"; exit 1; }
  before="$(ls -A "$EMPTY_DIR" 2>/dev/null)"
  rm -f "$TMP/git-failed"
  out=$( cd "$TMP" && PR_NUMBER=42 EVALUATED_SHA="$EVAL_SHA" PATH="$TMP/bin:$PATH" bash "$TMP/$b.sh" 2>&1 ); rc=$?
  check "$b block: reaches git, exits 1, reports no evaluated SHA, writes nothing" \
    eval '[[ $rc -eq 1 && -s "$TMP/git-failed" && "$(ls -A "$EMPTY_DIR" 2>/dev/null)" == "$before" ]] && hasnt "EVALUATED_SHA="'
  [[ $b != facts ]] || check "facts block: names the failed lookup" has "SKIP #42: repository lookup failed"
done
unset FAKE_GIT_FAIL

# ---------------------------------------------------------------------------
echo "--- 2. champion.md routing ---"
check "champion.md reads \$ARGUMENTS" doc_has "$CHAMPION_MD" '**Arguments**: `$ARGUMENTS`'
check "the three arguments route to champion-targeted.md" \
  doc_has "$CHAMPION_MD" '`--pr N`, `--issue N` or `--non-item`: follow `champion-targeted.md` instead of "Finding Work"'
check "no arguments: the batch pass, unchanged" doc_has "$CHAMPION_MD" 'No arguments: the batch pass below, unchanged.'
check "champion-targeted.md is load-gated (not charged to every Champion session)" \
  doc_has "$CHAMPION_MD" '| `champion-targeted.md` | `--pr`, `--issue`, `--non-item` modes | `$ARGUMENTS` given |'
for p in "Priority 1: Safe PRs Ready to Auto-Merge" "Priority 2: Quality Issues Ready to Promote" \
         "Priority 3: Architect/Hermit/Auditor Proposals" "Priority 4: Epic Proposals" \
         "Priority 5: Doctor-Cycle-Capped PRs" "Rollout Check Pass"; do
  check "batch pass keeps: $p" doc_has "$CHAMPION_MD" "$p"
done

echo "--- 3. champion-targeted.md modes ---"
check "every mode ends with one CHAMPION-STEP line" \
  doc_has "$TARGETED_MD" '`CHAMPION-STEP mode=<pr|issue|non-item> item=<N|-> outcome=<outcome>`'
check "an unknown or doubled argument refuses and touches nothing" \
  doc_has "$TARGETED_MD" 'Error: /loom:champion takes --pr N, --issue N or --non-item'
# --pr N
check "--pr: the pin records the step's agent process (#11902)" doc_has "$TARGETED_MD" '"$EVALUATED_SHA" "$PPID" > "/tmp/loom-champion/$CHAMPION_KEY/pin-pr-N"'
check "--pr: Step 3 must carry the SHA literally (env does not survive tool calls)" \
  doc_has "$TARGETED_MD" 'first line must be `EXPECTED_HEAD=<that SHA, written out literally>`'
check "--pr: a lost pin is outcome requeued, never merged" doc_has "$TARGETED_MD" '9 (`CHAMPION-PIN-MISSING`): not merged, still approved, no "Merge Failed"'
# #17033: the removal is `rm --` behind an existence test, never `rm -f`. The Codex CLI's
# command review refuses force-style rm, so the first block of a --pr step was rejected on
# that runtime and approved PRs ended `skipped reason=guard_refused` before any criterion ran.
PIN_CLEANUP='if [ -e "/tmp/loom-champion/$CHAMPION_KEY/pin-pr-N" ] || [ -L "/tmp/loom-champion/$CHAMPION_KEY/pin-pr-N" ]; then rm -- "/tmp/loom-champion/$CHAMPION_KEY/pin-pr-N" || exit 1; fi'
check "--pr: the pin file is removed at the end of every step, by a literal command" \
  doc_has "$TARGETED_MD" "\`$PIN_CLEANUP\`"
check "--pr: the step-1 block clears a stale pin the same way, never with rm -f (#17033)" \
  doc_has "$TARGETED_MD" "   $PIN_CLEANUP"
check "--pr: no Champion state file is removed with rm -f, which a runtime's command review refuses (#17033)" \
  doc_lacks "$TARGETED_MD" 'rm -f "/tmp/loom-champion/'
check "PR facts: no Champion state file is removed with rm -f (#17033)" \
  doc_lacks "$PR_MERGE_MD" 'rm -f "/tmp/loom-champion/'
check "PR merge checks and queue step clean up their temporary files without force (#17033)" \
  doc_lacks "$PR_MERGE_MD" 'rm -f "$'
check "batch Step 3 never reads a pin it was not given: the guard is a no-op without a pin file" \
  doc_has "$PR_MERGE_MD" 'if [ -n "$PIN" ] && [ "${EXPECTED_HEAD:-}" != "$PIN" ]; then MERGE_RC=9'
check "--pr: full criteria, sticky holds, merge-risk axes, health pass" \
  doc_has "$TARGETED_MD" 'all 6 Safety Criteria with the merge-risk'
check "--pr: exit 8 is outcome head-moved, not a failure" \
  doc_has "$TARGETED_MD" '| `head-moved` | `merge-pr.sh` exit **8**'
check "--pr: never re-reads and retries inside the step" doc_has "$TARGETED_MD" '**Never re-read the head and retry the merge**'
# --issue N
check "--issue: claims with loom:evaluating via the promo per-issue order" \
  doc_has "$TARGETED_MD" 'the Claim with `loom:evaluating`'
check "--issue: the verdict set is one table, the single place to change it" \
  doc_has "$TARGETED_MD" '**This table is the only list of `--issue` outcomes.**'
VERDICTS="$(awk '/^### Promotion verdict set/{on=1;next} on&&/^## /{exit} on&&/^\| `/{print $2}' "$TARGETED_MD" | tr -d '`' | tr '\n' ' ')"
check "--issue: the four terminal verdicts plus closed and not-eligible, no deferred/skipped (#11860)" \
  eval '[[ "$VERDICTS" == "promoted revise blocked operator closed not-eligible " ]]'
check "--issue: revise sends the issue to Curator as loom:triage without loom:curated (#11860)" \
  doc_has "$TARGETED_MD" '`loom:curated` and the claim removed, `loom:triage` added'
check "--issue: a blocked issue is lifted only once its blocker has closed (#11860)" \
  doc_has "$TARGETED_MD" 'body is a closed issue or a merged PR, remove `loom:blocked` and go on.'
check "--issue: a still-blocked issue is left untouched, outcome blocked (#12078)" \
  doc_has "$TARGETED_MD" 'Otherwise leave the issue exactly as it is (no comment, no label change,'
check "--issue: a proposal carrying loom:triage is not-eligible, Curator's turn (#13902)" \
  doc_has "$TARGETED_MD" 'A proposal carrying `loom:triage` is'
# --non-item
NONITEM="$(awk '/^## `--non-item`/{on=1} on' "$TARGETED_MD")"
out="$NONITEM"
check "--non-item: says the role runner launches every interval run this way" has 'The role runner launches every interval and idle-edge Champion run this way'
for q in "Pass 0b, Pass 0c" "Priority 3: architect, hermit and auditor proposals" "Priority 4: epic proposals" \
         "Priority 5: Doctor-cycle-capped PRs" "Rollout Check Pass" "Held-PR Census and Per-PR Digest"; do
  check "--non-item runs: $q" has "$q"
done
check "--non-item skips Priority 1 (loom:pr merges) and Priority 2 (curated)" \
  has '**Skipped:** Priority 1 (`pr-queue --role champion`, every merge, the Held-PR'
check "--non-item: never claims, evaluates or writes a verdict on a curated proposal (epics stay Priority 4's); writes nothing on a loom:pr PR" \
  has 'It never
claims, evaluates or writes a verdict on a curated proposal (epics are
Priority 4'"'"'s), and it writes nothing on a `loom:pr` PR'
check "--non-item: the census line is still mandatory" has '`Merge-risk holds:` line is still mandatory'

echo "--- 4. --pr N on an unlabelled PR: triage (#12499) ---"
awk '/^## `--pr N`: one merge decision/{on=1} on&&/^ *```bash$/{inb=1;next} inb&&/^ *```$/{exit} inb{sub(/^   /,""); print}' "$TARGETED_MD" > "$TMP/step1.sh"
[[ -s "$TMP/step1.sh" ]] || { echo "FAIL: could not extract --pr step 1 block"; exit 1; }
bash -n "$TMP/step1.sh" || { echo "FAIL: --pr step 1 block is not valid bash"; exit 1; }
run_step1() { # FAKE_PR_JSON
  out=$( cd "$TMP" && FAKE_PR_JSON="$1" PATH="$TMP/bin:$PATH" bash "$TMP/step1.sh" 2>&1 )
  pin_rc=$?
}
# HEAD_REPO (a JSON value: the head repo object, or null for a deleted fork)
# and ASSOC (author_association) default to a same-repo PR by the owner.
pr_json() { # state draft labels...
  local state="$1" draft="$2"; shift 2
  local ls; ls=$(printf '{"name":"%s"},' "$@"); ls="[${ls%,}]"; [[ $# -eq 0 ]] && ls="[]"
  local head_repo='{"full_name":"o/r"}'; [[ -n "${HEAD_REPO:-}" ]] && head_repo="$HEAD_REPO"
  printf '{"state":"%s","draft":%s,"author_association":"%s","head":{"sha":"%s","repo":%s},"base":{"repo":{"full_name":"o/r"}},"labels":%s}' \
    "$state" "$draft" "${ASSOC:-OWNER}" "$EVAL_SHA" "$head_repo" "$ls"
}
run_step1 "$(pr_json open false)"
check "an open, non-draft PR with no labels is a triage, and pins nothing" eval 'has "TRIAGE=yes" && has "EVALUATED_SHA=none"'
run_step1 "$(pr_json open false loom:ci-failure loom:important)"
check "a lane or priority label is not a stage: still a triage" has "TRIAGE=yes"
run_step1 "$(pr_json open true)"
check "a draft is never triaged (the classifier passes it, draft)" has "TRIAGE=no"
for l in loom:pr loom:review-requested loom:changes-requested loom:sequenced loom:blocked loom:operator loom:frozen loom:treating; do
  run_step1 "$(pr_json open false "$l")"
  check "$l: not a triage (a stage, hold or claim decides it)" has "TRIAGE=no"
done
run_step1 "$(pr_json closed false)"
check "a closed PR is not a triage" has "TRIAGE=no"
eligible_pr="$(pr_json open false loom:pr)"
pin="$PIN_DIR/pin-pr-N"
run_step1 "$eligible_pr"
check "a loom:pr PR still takes the merge path, pinned" \
  eval '[[ "$pin_rc" -eq 0 && $(cat "$pin") == "$EVAL_SHA "* ]] && has "TRIAGE=no" && has "EVALUATED_SHA=$EVAL_SHA"'

echo "--- Pin and facts cleanup before writing (#17033) ---"
run_step1 "$(pr_json closed false)"
check "an ineligible PR clears the previous pin and succeeds without a new SHA" \
  eval '[[ "$pin_rc" -eq 0 && ! -e "$pin" ]] && has "EVALUATED_SHA=none"'
ln -s "$TMP/missing-pin-target" "$pin"
run_step1 "$eligible_pr"
check "the pin replaces a dangling symlink with the evaluated SHA" \
  eval '[[ "$pin_rc" -eq 0 && -f "$pin" && ! -L "$pin" && ! -e "$TMP/missing-pin-target" && $(cat "$pin") == "$EVAL_SHA "* ]]'
rm -- "$pin"
mkdir "$pin"
run_step1 "$eligible_pr"
check "failed pin cleanup exits before reporting an evaluated SHA" \
  eval '[[ "$pin_rc" -eq 1 && -d "$pin" ]] && hasnt "EVALUATED_SHA="'
rmdir "$pin"

# Allow the redirection to create the file, but make the actual write fail,
# even when the suite runs as root. Ignoring SIGXFSZ lets printf return an error.
out=$(cd "$TMP" && trap '' XFSZ && ulimit -f 0 &&
  FAKE_PR_JSON="$eligible_pr" PATH="$TMP/bin:$PATH" bash "$TMP/step1.sh" 2>&1)
pin_rc=$?
check "a failed write to a new pin exits before reporting an evaluated SHA" \
  eval '[[ "$pin_rc" -ne 0 && ! -s "$pin" ]] && hasnt "EVALUATED_SHA="'
rm -f "$pin"

rmdir "$PIN_DIR"
touch "$PIN_DIR"
run_step1 "$(pr_json closed false)"
check "failed directory setup stops the step even when no pin write is needed" \
  eval '[[ "$pin_rc" -ne 0 ]] && hasnt "EVALUATED_SHA="'
rm -- "$PIN_DIR"
mkdir "$PIN_DIR"

awk '/^### 0\. PR facts:/{on=1} on&&/^```bash$/{inb=1;next} inb&&/^```$/{exit} inb{print}' "$PR_MERGE_MD" > "$TMP/facts-template"
sed 's/<number>/42/g' "$TMP/facts-template" > "$TMP/facts-standalone.sh"
check "single-PR facts caller checks the operation status" \
  doc_has "$TARGETED_MD" 'read_pr_facts || exit 1'
check "batch facts caller continues past a failed operation" \
  doc_has "$PR_MERGE_MD" 'read_pr_facts || continue'
{
  sed 's/^read_pr_facts$/read_pr_facts || exit 1/' "$TMP/facts-standalone.sh"
  echo 'echo "PR facts ready #$PR_NUMBER"'
} > "$TMP/facts.sh"
{
  # The guard requires literal PR numbers in the paths, so render each row
  # independently inside one shell loop.
  echo 'for number in 42 43; do'
  echo '  case "$number" in'
  for number in 42 43; do
    echo "    $number)"
    sed "s/<number>/$number/g; /^read_pr_facts$/d" "$TMP/facts-template"
    echo '      ;;'
  done
  echo '  esac'
  echo '  read_pr_facts || continue'
  echo '  echo "PR facts ready #$PR_NUMBER"'
  echo 'done'
} > "$TMP/facts-batch.sh"
for script in "$TMP/facts-standalone.sh" "$TMP/facts.sh" "$TMP/facts-batch.sh"; do
  bash -n "$script" || { echo "FAIL: PR facts block is not valid bash"; exit 1; }
done
run_facts() { # script [unread PR number]
  out=$(cd "$TMP" && FAKE_PR_JSON="$eligible_pr" FAKE_UNREAD_PR="${2:-}" PATH="$TMP/bin:$PATH" bash "$1" 2>&1)
  facts_rc=$?
}
facts="$PIN_DIR/facts-pr-42.json"
second_facts="$PIN_DIR/facts-pr-43.json"
ln -s "$TMP/missing-facts-target" "$facts"
run_facts "$TMP/facts.sh"
check "the facts write replaces a dangling symlink with the current PR facts" \
  eval '[[ "$facts_rc" -eq 0 && -f "$facts" && ! -L "$facts" && ! -e "$TMP/missing-facts-target" ]] &&
        has "PR facts ready #42" &&
        jq -e --arg sha "$EVAL_SHA" ".headRefOid == \$sha" "$facts" >/dev/null'
rm -- "$facts"
mkdir "$facts"
run_facts "$TMP/facts.sh"
check "failed facts cleanup stops the single-PR caller before using facts" \
  eval '[[ "$facts_rc" -eq 1 && -d "$facts" ]] && has "stale PR facts could not be removed" && hasnt "PR facts ready"'
run_facts "$TMP/facts-batch.sh"
check "failed facts cleanup skips only the affected batch row and visits the healthy row" \
  eval '[[ "$facts_rc" -eq 0 && -d "$facts" ]] &&
        has "SKIP #42: stale PR facts could not be removed" && hasnt "PR facts ready #42" &&
        has "PR facts ready #43" &&
        jq -e --arg sha "$EVAL_SHA" ".headRefOid == \$sha" "$second_facts" >/dev/null'
rmdir "$facts"
rm -- "$second_facts"

printf 'stale\n' > "$facts"
run_facts "$TMP/facts-standalone.sh" 42
check "a failed forge read returns nonzero from the standalone facts operation" \
  eval '[[ "$facts_rc" -eq 1 && ! -e "$facts" ]] && has "SKIP #42: PR facts unread"'
printf 'stale\n' > "$facts"
run_facts "$TMP/facts.sh" 42
check "a failed forge read stops the single-PR caller before using facts" \
  eval '[[ "$facts_rc" -eq 1 && ! -e "$facts" ]] && has "SKIP #42: PR facts unread" && hasnt "PR facts ready"'
printf 'stale\n' > "$facts"
run_facts "$TMP/facts-batch.sh" 42
check "a failed forge read skips only the affected batch row and visits the healthy row" \
  eval '[[ "$facts_rc" -eq 0 && ! -e "$facts" ]] &&
        has "SKIP #42: PR facts unread" && hasnt "PR facts ready #42" &&
        has "PR facts ready #43" &&
        jq -e --arg sha "$EVAL_SHA" ".headRefOid == \$sha" "$second_facts" >/dev/null'

run_step1 "$(pr_json open false)"
check "a same-repo PR by the owner is not an untrusted fork" has "UNTRUSTED_FORK=no"
for a in CONTRIBUTOR FIRST_TIME_CONTRIBUTOR FIRST_TIMER NONE; do
  run_step1 "$(HEAD_REPO='{"full_name":"stranger/r"}' ASSOC=$a pr_json open false)"
  check "a fork PR by a $a author is UNTRUSTED_FORK=yes (and still a triage)" eval 'has "UNTRUSTED_FORK=yes" && has "TRIAGE=yes"'
done
run_step1 "$(HEAD_REPO=null ASSOC=NONE pr_json open false)"
check "a deleted fork by an untrusted author is UNTRUSTED_FORK=yes" has "UNTRUSTED_FORK=yes"
for a in OWNER MEMBER COLLABORATOR; do
  run_step1 "$(HEAD_REPO='{"full_name":"insider/r"}' ASSOC=$a pr_json open false)"
  check "a fork PR by a $a is not an untrusted fork" has "UNTRUSTED_FORK=no"
done
run_step1 "$(ASSOC=NONE pr_json open false)"
check "a same-repo branch is not a fork, whatever the association" has "UNTRUSTED_FORK=no"

TRIAGE_SECTION="$(awk '/^## `--pr N` on an unlabelled PR: triage/{on=1;next} on&&/^## /{exit} on' "$TARGETED_MD")"
out="$TRIAGE_SECTION"
check "the triage section exists" eval '[[ -n "$TRIAGE_SECTION" ]]'
check "step 1 routes TRIAGE=yes to the triage section" \
  doc_has "$TARGETED_MD" '`TRIAGE=yes` (open, not a draft, no stage label, no hold, no claim):'
check "exactly one label transition per triage" has '**exactly one label transition**'
TRIAGE_OUTCOMES="$(printf '%s\n' "$TRIAGE_SECTION" | awk '/^\| `/{print $2}' | tr -d '`' | tr '\n' ' ')"
check "triage outcomes: triaged, triage-blocked, triage-operator, not-eligible" \
  eval '[[ "$TRIAGE_OUTCOMES" == "triaged triage-blocked triage-operator not-eligible " ]]'
check "triaged: the normal case adds loom:review-requested" \
  has '| `triaged` | **The normal case**: none of the rows below applies | `gh pr edit N --add-label loom:review-requested` |'
check "triage-blocked: duplicate, superseded, or closing an already-closed issue, with a reason comment" \
  eval 'has "**duplicate**" && has "**superseded**" && has "**closes an issue that is already closed**" && has "park-record apply --pr N --by champion --reason"'
check "triage-blocked: a confirmed-superseded PR is commented then closed; unconfirmed is parked greppably" \
  eval 'has "**Superseded, confirmed**" && has "then \`gh pr close N\`" && has "--is-ancestor" && has "superseded (unconfirmed):"'
check "triage-operator: a human decision, through the routing rule" \
  eval 'has "**needs a human decision**" && has "operator-decision apply N" && has "--add-label loom:operator"'
check "an untrusted fork PR ends triage-operator, never triaged" \
  eval 'has "is **always \`triage-operator\`, never
\`triaged\`**" && has "| \`triage-operator\` | \`UNTRUSTED_FORK=yes\`, whatever else applies;" && has "The one exception is
\`UNTRUSTED_FORK=yes\`, which is never \`triaged\`."'
check "triage-operator: operator-decision apply adds loom:operator itself (one transition)" \
  has "which adds \`loom:operator\` itself. Only a human-hands step:"
check "step 1 reads the hard exclusions from the registry, not a hard-coded list" \
  doc_has "$TARGETED_MD" "loom-daemon labels list --property hard_exclusion 2>/dev/null || printf 'external\\n'"
check "triage closes only a confirmed-superseded PR, never pushes or adds loom:pr" has 'Close a PR only when its
supersession is confirmed (the `triage-blocked` row); never push to it or
add `loom:pr`.'

echo "Results: $PASS passed, $FAIL failed"
[[ $FAIL -eq 0 ]]
