<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 4 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

The Repo Skills reference guides (#17467) map through the same installer's own lines, which
name no other `.agents/skills/repo*` destination:

```text
.claude/skills/repo/SKILL.md       <- skills/repo/SKILL.md
.claude/skills/repo/references/X   <- skills/repo/references/X
.agents/skills/repo/references/X   <- skills/repo/references/X
```

The lines are fenced rather than backticked in prose because a fresh Loom install ships none
of these paths. Upstream has no `.agents/` tree: `install.sh` renders that one directory from
the source of its `.claude` twin. Everything else it writes there it generates — the Codex
entry points `.agents/skills/repo/SKILL.md` and `.agents/skills/repo-<verb>/SKILL.md`, and that
surface's `install-metadata.json` — so no upstream blob can vouch for it: it holds as
generated, not as a missing counterpart. A legacy `.agents/` mirror of the `.claude/` tree has
no copy line and holds as unmapped. A guide is compared like any kept-set file, so one that
differs from the tag holds on its bytes; one that is byte-identical holds as well, by the
operator ruling on #17479 (2026-12-18): a new reference mapping may be waived only through a
merge that enforces the base as well as the head, and until a merge does, such a bump keeps the
protected review. The reason names the tag path the guide matched; cite it as is.

A differing byte, a local-only file, a missing or unparsable tag, or any failed read gives
`NOT ELIGIBLE` and the kept-set hold applies exactly as before. A non-resync PR never matches.

Champion reports `tag vX.Y.Z not found upstream` when the release source returns a complete
list of matching refs that omits the exact tag (#17470). This includes an empty list and a list
containing only longer tag names with the same prefix. A shed reader (`loom-shed`), a refused
credential, a transport failure, or an incomplete or malformed listing produces
`tag vX.Y.Z lookup unresolved upstream` with a sanitized failure summary,
such as `HTTP 503` or `incomplete response (more pages)`. Both outcomes hold the PR.

```bash
# resync_waiver_eval: sets RESYNC_WAIVER_RESULT (ELIGIBLE|NOT ELIGIBLE), RESYNC_WAIVER_TAG,
# RESYNC_WAIVER_RECORD (one "path: sha" line per kept-set file) and RESYNC_WAIVER_REASON.
# Reads PR_NUMBER. The rules are NOT here: they live once, in loom-daemon
# (`fleet_sync/workspace_resync/waiver.rs`), which also runs them when the daemon lands its own
# resync PR (#13487). Exit 0 plus RESYNC_WAIVER=ELIGIBLE is the only eligible answer; a missing or
# older binary, any other exit, or any other output is NOT ELIGIBLE (fail closed).
# #15867, #17470: on a refusal the proof emits a public RESYNC_WAIVER_REASON= line on
# stdout (an ineligible title, an off-surface file, a confirmed missing tag, or a sanitized
# summary of an incomplete read). Only that field goes into the hold bullet; stderr may
# contain credentials or local diagnostics. Older or unavailable binaries get a fixed
# fallback reason.
resync_waiver_eval() {
  local out rc=0 line why=""
  RESYNC_WAIVER_RESULT="NOT ELIGIBLE"; RESYNC_WAIVER_TAG=""; RESYNC_WAIVER_RECORD=""; RESYNC_WAIVER_REASON=""
  out=$("${LOOM_DAEMON_BIN:-loom-daemon}" forge resync-waiver "$PR_NUMBER" 2>/dev/null) || rc=$?
  if [ "$rc" -ne 0 ]; then
    if [ "$rc" -eq 1 ] && printf '%s\n' "$out" | grep -qx 'RESYNC_WAIVER=NOT_ELIGIBLE'; then
      why=$(printf '%s\n' "$out" | sed -n 's/^RESYNC_WAIVER_REASON=//p' | head -n1 | head -c 300)
    fi
    RESYNC_WAIVER_REASON="waiver proof did not hold (exit $rc)${why:+: $why}"; return 0
  fi
  printf '%s\n' "$out" | grep -qx 'RESYNC_WAIVER=ELIGIBLE' || { RESYNC_WAIVER_REASON="no ELIGIBLE answer"; return 0; }
  RESYNC_WAIVER_TAG=$(printf '%s\n' "$out" | sed -n 's/^RESYNC_WAIVER_TAG=//p' | head -n1)
  while IFS= read -r line; do RESYNC_WAIVER_RECORD="${RESYNC_WAIVER_RECORD}${line}"$'\n'; done \
    < <(printf '%s\n' "$out" | sed -n 's/^RESYNC_WAIVER_RECORD=//p')
  if [ -z "$RESYNC_WAIVER_TAG" ] || [ -z "$RESYNC_WAIVER_RECORD" ]; then
    RESYNC_WAIVER_RESULT="NOT ELIGIBLE"; RESYNC_WAIVER_TAG=""; RESYNC_WAIVER_RECORD=""
    RESYNC_WAIVER_REASON="ELIGIBLE answer without a tag or record"; return 0
  fi
  RESYNC_WAIVER_RESULT="ELIGIBLE"
}
```

Run it once per pass, when `merge-risk` reads a kept-set path as red (`PR_NUMBER`,
`KEPT_SET_PATTERNS` and `standing_auth_fetch_diff` come from "Standing operator authorization"
above). On `ELIGIBLE`, the kept-set entries for these files are not red: judge the remaining axes
as usual, and name the tag in the pre-merge comment (Step 2 renders `$RESYNC_BULLET` from
`RESYNC_WAIVER_TAG` and `RESYNC_WAIVER_RECORD`). On `NOT ELIGIBLE`, hold under the kept set and cite
`$RESYNC_WAIVER_REASON` verbatim in the hold bullet — it carries the proof's public reason (for
example `not a resync PR` for a versionless `chore: resync installed Loom surfaces` PR, or the
file the proof found outside the install set), which is what tells an operator whether the fix is
a producer change or a file to move. Use only this summary for an incomplete read; never
quote raw stderr, response details or local diagnostics in the consumer PR.

**Vetted CI-workflow change (#12677, operator ruling 2026-10-17).** A change
to a CI workflow is not red on blast radius *because it is a workflow* when
`ci_workflow_blast_eval` returns `WF_BLAST=green`:

- no changed or renamed workflow file is in the kept set;
- every changed workflow file, read in full at the PR head SHA with whole-line
  YAML comments dropped, matches none of `PRIVILEGED_CONTENT_PATTERNS` (#12988):
  classification is by capability, never by file name, so `ci.yml` with a
  `secrets.CLOUDFLARE_API_TOKEN` deploy step is red for any edit and an offline
  `claude-bot-deploy-plan.yml` is not. This check uses the list below.
  Each standing-authorization class reads its regexes from its own
  `privilegedContentPatterns` configuration (#12954).
  Secret use is classified structurally (#14915), not by line regex: a
  `secrets` context inside an evaluated `${{ … }}` expression other than
  `secrets.GITHUB_TOKEN`, or a `secrets: inherit` key, holds — while an
  existing `deploy_secrets.py` path filter, a `secrets.sh tests` step name or
  a comment naming either is literal text and clears;
- every workflow file has a non-empty patch, and no added or removed workflow
  line matches, case-insensitively, the words `secrets`, `id-token`,
  `pull_request_target`, `workflow_run`, `github.token`, `GITHUB_TOKEN`; and
  `permissions` is judged by direction (#13291): an *added* bare `permissions:`
  or `permissions: {}` header reads green (its children are checked against
  `PRIVILEGED_CONTENT_PATTERNS`, so `contents: read` passes while any `write`,
  `write-all` or `id-token` child is red), but any *removed* line naming
  `permissions`, and any other added shape (`read-all`, a flow map, a quoted
  key, a comment) stays red; and no *added* `run:` or `uses:` line (YAML comments ignored)
  names publish, release, deploy or merge, which is a new release step;
- the PR carries `loom:pr` (the `judge-approval` criterion has already checked that the approval
  is for this head) and CI is green right now, with at least one passing
  check and none pending, failing or cancelled.

The rest of the PR is still judged on all four axes as usual. `WF_BLAST=red`
keeps the "CI workflows" entry red, and the rationale names `WF_BLAST_REASON`;
`WF_BLAST=none` means no workflow file changed. Every failed or incomplete read
is red.

```bash
# PRIVILEGED_CONTENT_PATTERNS (#12988): the capability list (jq/Oniguruma
# regexes, one per element) a workflow's full head contents must not match.
# Both Champion workflow suites extract this list. For a standing class,
# keep the legacy `write-all` regex alongside this list and set
# `checkWorkflowWriteAll: true` to use the same structural permission check.
# The two `secrets` entries are likewise substituted, entry for entry, by
# `forge workflow-secrets-check` (#14915) — always here, and for a class
# after `checkWorkflowSecrets: true`.
PRIVILEGED_CONTENT_PATTERNS=(
  'secrets\.(?!GITHUB_TOKEN\b)' 'secrets:\s*inherit' '^\s*environment:'
  ':\s*write\b' 'id-token' 'pull_request_target' '\bworkflow_run\b'
  '^\s*release:' 'types:.*released' 'wrangler\s+deploy' 'npm\s+publish'
  'gh\s+release'
)

# ci_workflow_blast_eval: sets WF_BLAST (none|green|red) and WF_BLAST_REASON.
# Reads PR_NUMBER, LABELS, KEPT_SET_PATTERNS, PRIVILEGED_CONTENT_PATTERNS,
# standing_auth_content_clear, read_ci_checks. Always reads the
# PR's files afresh and checks the list is complete (count == changed_files).
ci_workflow_blast_eval() {
  local WF_FILES CHANGED_COUNT f lf pattern LINES_JSON CONTENT_FILES STEP_HIT rx rc
  WF_BLAST=red
  WF_BLAST_REASON=""
  [ "${#KEPT_SET_PATTERNS[@]}" -gt 0 ] 2>/dev/null || { WF_BLAST_REASON="kept set not loaded"; return 0; }
  standing_auth_fetch_diff || { WF_BLAST_REASON="files API unreadable"; return 0; }
  CHANGED_COUNT=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER" --jq '.changed_files' 2>/dev/null) \
    || { WF_BLAST_REASON="changed_files unreadable"; return 0; }
  printf '%s' "$DIFF_JSON" | jq -e --argjson n "${CHANGED_COUNT:-null}" 'type == "array" and length == $n' >/dev/null 2>&1 \
    || { WF_BLAST_REASON="files API list incomplete"; return 0; }
  WF_FILES=$(printf '%s' "$DIFF_JSON" | jq -r '.[] | .filename, (.previous_filename // empty) | select(ascii_downcase | startswith(".github/workflows/"))' 2>/dev/null) \
    || { WF_BLAST_REASON="files API unreadable"; return 0; }
  if [ -z "$WF_FILES" ]; then
    WF_BLAST=none
    return 0
  fi
  while IFS= read -r f; do
    [ -z "$f" ] && continue
    lf=$(printf '%s' "$f" | tr '[:upper:]' '[:lower:]')
    for pattern in "${KEPT_SET_PATTERNS[@]}"; do
      # Lowercased: Loom-Champion.yml is as much a kept-set path as champion.yml.
      # shellcheck disable=SC2053
      if [[ "$f" == $pattern || "$lf" == $pattern ]]; then
        WF_BLAST_REASON="$f is in the kept set ($pattern)"
        return 0
      fi
    done
  done <<<"$WF_FILES"
  # Every workflow file needs a non-empty patch: a binary, oversized or
  # pure-rename entry cannot be checked line by line.
  LINES_JSON=$(printf '%s' "$DIFF_JSON" | jq -c '
    [.[] | select(((.filename | ascii_downcase) | startswith(".github/workflows/")) or (((.previous_filename // "") | ascii_downcase) | startswith(".github/workflows/")))]
    | if all(.[]; ((.patch // "") | length) > 0) then [.[].patch | split("\n")[] | select(test("^[+-]")) | .[1:]] else error("no patch") end' 2>/dev/null) \
    || { WF_BLAST_REASON="a workflow file has no readable patch"; return 0; }
  # Capability, not name (#12988): read each surviving workflow at its new path
  # (a removed file has no contents; its lines are judged below) and hold on
  # any privileged line. standing_auth_content_clear fails closed.
  CONTENT_FILES=$(printf '%s' "$DIFF_JSON" | jq -c '
    [.[] | select(((.filename | ascii_downcase) | startswith(".github/workflows/")) and ((.status // "") != "removed"))]' 2>/dev/null) \
    || { WF_BLAST_REASON="workflow files unparseable"; return 0; }
  if [ "$CONTENT_FILES" != "[]" ]; then
    standing_auth_content_clear "$CONTENT_FILES" "$(printf '%s\n' "${PRIVILEGED_CONTENT_PATTERNS[@]}")" true true \
      || { WF_BLAST_REASON="a workflow's head contents are privileged or unreadable"; return 0; }
  fi
  # permissions (#13291): direction-aware. A removed line naming it is red (it
  # widens the token back to the repo default); an added one is red unless it is
  # exactly the header `permissions:` or `permissions: {}`. The children are
  # judged above, by the head-contents check (`:\s*write\b`, `write-all`,
  # `id-token`), so `read-all`, flow maps and quoted keys stay red here.
  PERM_HIT=$(printf '%s' "$DIFF_JSON" | jq -r '
    [.[] | select(((.filename | ascii_downcase) | startswith(".github/workflows/")) or (((.previous_filename // "") | ascii_downcase) | startswith(".github/workflows/")))
         | .patch | split("\n")[] | select(test("^[+-]"))
         | select(test("^-.*\\bpermissions\\b"; "i")
             or (test("^\\+.*\\bpermissions\\b"; "i") and (test("^\\+\\s*permissions:\\s*(\\{\\s*\\})?\\s*$") | not)))]
    | length' 2>/dev/null) || { WF_BLAST_REASON="workflow lines unparseable"; return 0; }
  [ "$PERM_HIT" = "0" ] || { WF_BLAST_REASON="a workflow line removes or changes permissions beyond a bare 'permissions:' header"; return 0; }
  for rx in '\bsecrets\b' 'id-token' 'pull_request_target' '\bworkflow_run\b' \
    'github\.token' 'github_token'; do
    printf '%s' "$LINES_JSON" | jq -e --arg rx "$rx" 'any(.[]; test($rx; "i"))' >/dev/null 2>&1
    rc=$?
    # rc 1 = no such line; 0 = a hit; anything else = an error. Only 1 passes.
    [ "$rc" -eq 1 ] || { WF_BLAST_REASON="a workflow line matches '$rx'"; return 0; }
  done
  # A step that introduces a release/deploy/publish/merge action (#12934,
  # #12988): added run:/uses: lines only. A whole-line comment is dropped; a
  # trailing ` #...` is cut only on a line with no quote at all, so
  # `echo "#release"` and any line not parsed safely stay scanned whole.
  STEP_HIT=$(printf '%s' "$DIFF_JSON" | jq -r '
    [.[] | select(((.filename | ascii_downcase) | startswith(".github/workflows/")) or (((.previous_filename // "") | ascii_downcase) | startswith(".github/workflows/")))
         | .patch | split("\n")[] | select(test("^\\+")) | .[1:]
         | select(test("^\\s*#") | not)
         | if test("[\"\u0027]") then . elif test("\\s#") then sub("\\s#.*$"; "") else . end
         | select(test("^\\s*(-\\s+)?(run|uses)\\s*:.*\\b(publish|release|deploy|merge)\\b"; "i"))]
    | length' 2>/dev/null) || { WF_BLAST_REASON="workflow lines unparseable"; return 0; }
  [ "$STEP_HIT" = "0" ] || { WF_BLAST_REASON="an added workflow step names publish/release/deploy/merge"; return 0; }
  echo "$LABELS" | grep -q "loom:pr" || { WF_BLAST_REASON="no loom:pr approval"; return 0; }
  read_ci_checks "$PR_NUMBER"
  # Green = at least one passing check and nothing pending, failing or
  # cancelled: a workflow edit that skips every job must not pass on its own CI.
  if [ "$NO_CHECKS" != "false" ] \
    || ! printf '%s\n' "$CHECKS" | jq -e 'any(.[]; .bucket == "pass") and all(.[]; .bucket == "pass" or .bucket == "skipping")' >/dev/null 2>&1; then
    WF_BLAST_REASON="CI is not green"
    return 0
  fi
  WF_BLAST=green
  WF_BLAST_REASON="vetted workflow change: $(printf '%s' "$WF_FILES" | sort -u | tr '\n' ' ')"
}

ci_workflow_blast_eval
echo "WF_BLAST=$WF_BLAST${WF_BLAST_REASON:+ ($WF_BLAST_REASON)}"
```

**The four risk axes** — answer each; **any red answer holds the PR**:

| Axis | Green (safe to auto-merge) | Red (hold for a human) |
|------|----------------------------|------------------------|
| **Diff composition** | The bulk of the diff is tests, docs/markdown, fixtures, or a self-contained new module not yet wired into an existing path. The load-bearing hunks are few and you can name them. | Load-bearing hunks change the *existing* behavior of a shared runtime path, and you cannot enumerate them — or the diff is dense enough that you skimmed rather than read it. |
| **Blast radius** | Changes are confined to one crate/module/role file, or to surfaces whose failure affects a single feature. | Touches anything that mediates merging, branch/worktree deletion, credential/token selection, guard hooks, installers/updaters, CI workflows (unless `WF_BLAST=green`, #12677), or shared config schema — e.g. `merge-pr.sh`, `worktree.sh`, `loom-clean`, `.loom/hooks/guard-*.sh`, `spawn-claude.sh` / `spawn-worker.sh`, `install-loom.sh`, `resync-installed.sh`. Failure there damages the repo or the whole fleet, not one feature. |
| **Judge review depth** | The Judge's verdict cites specifics from the diff — named files/functions, concrete behavior, what was run or verified. | A short generic approval ("LGTM", "looks good") with no evidence the diff was read, or a review that explicitly defers verification of some part ("did not check X"). |
| **Revertability** | `git revert -m 1 <merge-sha>` fully undoes it: no data/schema migration, no published artifact, no state written outside the repo. | The change performs a one-way action when it runs (deletes branches/worktrees, rewrites installed files, publishes a release, migrates data, moves credentials), so reverting the commit does not undo the effect. |

**Revertability counts only what happens on merge or roll (#12528).** A one-way effect is red only if it happens **when the PR merges or when hosts roll to it**. It is not red when it happens only because an operator later runs a tool or a runbook by hand: that action is the operator's own decision, taken with the effect in view. A PR that adds or edits a script, workflow step or runbook whose one-way action runs only on an operator's say-so is green on this axis; one that makes hosts perform the action on roll (an installer or updater rewriting installed files) stays red.

**Claim/label machinery is not red by itself (#11416).** Loom's own claim, lease, label-transition, dispatch and hand-back code is judged like any other code. Writing labels or claims *when it runs* is not a one-way action: `git revert` restores the old writer, and the state it wrote is re-derivable (janitors, lease reapers, `loom-recover-orphans` and the next tick repair a stranded claim or misrouted label). "Reverting cannot undo forge labels already changed" or "a defect could strand work fleet-wide" is **not** a red reason. Judge-approved + CI green + revert restores the behavior -> green on blast radius and revertability. "Mediates merging" in the table means the merge-gate entry of the kept set, nothing wider. **Kept set** — only these stay red (name the entry in the hold bullet). Red no longer means "held for an operator" (#16712): "Self-release" step 1 sends a kept-set PR to the protected-merge safeguards ([`champion-protected-merge.md`](./champion-protected-merge.md)), which admit it on mechanical evidence, and only a grant widening waits for a human:
- **Irreversible migration, no rollback step**: a bulk relabel, or a rename/delete in `.github/labels.yml`, of live labels without a restore step; a lease/checkpoint/registry format the previous release cannot read.
- **The merge gate itself** — code whose output decides *whether a PR merges*: the `judge-approval`, `merge-risk`, `critical-files`, `mergeable`, `recency` and `ci-green` criteria and the sticky-hold logic (this file, `champion-critical-file-hold.md`, `champion-protected-merge.md`); `merge-pr.sh`'s verdict/label/ordering guards; any code that writes or invalidates a verdict label or marker (`post-verdict.sh`, `verdict-staleness-guard.sh`, the daemon's `reconcile_pr_verdicts`, `check-review-feedback.sh`) or decides whose markers and comments are trusted (`comment_trust.rs`, `forge trusted-comments`). The gate cannot vouch for a change to itself on one review, so a change to it needs the protected-merge safeguards' second, different-runtime Judge (#16712); in addition a Loom resync PR whose every kept-set file byte-matches the upstream tag passes this entry ("Resync waiver", #13096). Writing a verdict label (the Judge's `loom:pr` approval) is part of the gate, not a role hand-back; only routing that cannot make a PR mergeable (Builder/Doctor hand-backs, claims) is outside it.
- **The other red entries in the table above**, unchanged. A CI-workflow change with `WF_BLAST=green` (#12677) is not red for being a workflow; the rest of its diff is judged as usual. Critical files fail `critical-files` regardless, except where a `coversCriticalFiles` or `criticalFilesOnly` class applies (see `critical-files` below). A `criticalFilesOnly` class (#12648) does not change this judgment: the PR is judged on these axes as usual.

**A resync PR can pass the kept-set hold, by byte equality only (#13096).** When `resync_waiver_eval` ("Resync waiver for the kept-set hold") returns `ELIGIBLE`, the merge-gate and installer entries are not red for the files it recorded; the other axes are judged as usual. Any difference, missing tag or failed read holds as before.

**No standing authorization satisfies the kept set (#12528), except additive SQL migrations (#13102).** An opt-in `additiveMigrations` class lifts the `*migrations/*` kept-set entry for a PR that `loom-daemon forge additive-migrations` clears (only newly added `.sql` files of additive statements); that is the only kept-set carve-out, and it does not touch the "Irreversible migration, no rollback step" entry above, which concerns bulk relabels and persisted-format changes, not additive SQL. The irreversible-migration and merge-gate entries and the remaining red entries (credential/token selection, guard hooks, installers/updaters that rewrite installed files on roll) can never be waived for the `critical-files` criterion by a class, with or without `coversCriticalFiles` or `criticalFilesOnly` (the additive-migrations carve-out above aside): the `KEPT_SET_PATTERNS` floor in "Standing operator authorization" disqualifies the PR from every covering class.

**Decision rule**:
- Docs-only fast path found `ELIGIBLE` **and** no prior hold is still in force -> **PASS**, continue to the `critical-files` criterion — the axes are not judged for this PR (see "Docs-only fast path" above).
- Standing operator authorization matched (`STANDING_AUTH_RESULT=ELIGIBLE`) **and** no prior hold is still in force -> **PASS**, continue to the `critical-files` criterion — the axes are not judged for this PR (see "Standing operator authorization (#6850)" above). Name `STANDING_AUTH_ID` in the rationale.
- All four axes green **and** no prior hold is still in force -> **PASS**, continue to the `critical-files` criterion; export it with `loom-daemon park-record decision --pr "$PR_NUMBER" --outcome pass --confidence 1 >/dev/null 2>&1 || true` (#12950).
- All four axes green **but** the sticky-hold precheck found a hold still in force -> **HOLD the merge** (silently; the axes do not get a vote here — see "Sticky holds" below). The PR is **not** dropped from this pass: continue to the **Held-PR Health Pass** (#6720).
- Any axis red or unsure, **and** "Self-release" (#12950) clears -> **PASS**, continue to the `critical-files` criterion; Step 2 carries the self-release block (and the reversal block when `PRIOR_HOLD=true`).
- Any axis red -> **HOLD the merge** (see hold behavior below), then continue to the **Held-PR Health Pass** (#6720) — except a human-released same concern, (e) in "Sticky holds" (#11416).
- **Unsure on any axis -> HOLD.** Conservative bias: a held PR costs one human merge; a bad auto-merge costs a revert on `main`.
- Merging a PR that ever carried a hold marker -> **PASS + mandatory reversal comment** (Step 2 must state what changed; see "Sticky holds").

**Size is not a proxy for any axis.** An 886-line PR that is 700 lines of new tests plus one self-contained module is green on all four; a 12-line change to `merge-pr.sh`'s ordering guard is red on blast radius *and* revertability. Never hold a PR because it is large, and never merge a PR because it is small.

#### Self-release (#12950)

Operator direction (2026-10-20): Champion makes the call itself when the answer is clear. When the four-axis read is **red or unsure** (a fresh PR, or a held one: `PRIOR_HOLD=true` with no `RELEASE_REASON`), Champion may clear the hold on its own confidence that a human would release it. This relaxes **the `merge-risk` criterion only**: `critical-files`, `loom:auto-merge-ok` and every other criterion are untouched.

**Order is fixed; each step can only stop the release.**

1. **Kept-set check, deterministic, no judgment.** If any changed file, or any `previous_filename` on a rename, matches `KEPT_SET_PATTERNS` (hardcoded above, so no config can narrow it), or the file list cannot be read, **no confidence is formed**, so a high-confidence misjudgment cannot reach a kept-set path. Instead the PR goes to the **protected-merge safeguards** ([`champion-protected-merge.md`](./champion-protected-merge.md), #16712, operator ruling 2026-12-03 in #16708): two Judge approvals of the head from different runtimes, all required CI green on it, a reversal `forge revert-safety` establishes and a registered post-merge revert watch admit it (`ADMIT` -> PASS); a grant widening found by `forge grant-widening` holds for the operator (`OPERATOR`); any missing or unreadable evidence holds until it exists (`WAIT`). An operator-named release condition (#12594) still holds first. Unmatched but uncertain also holds (the confidence step below).
2. **State the confidence** (0-1) that a human would release this PR, from the evidence only: revertability (does `git revert -m 1` undo it), blast radius, Judge review depth (named files, what was run), and cited operator rulings on the same kind of PR (PR or comment links, e.g. a `clear the hold —` comment). A ruling that cannot be linked is not evidence. Name the single axis that was red.
3. **Compare with the threshold.** `champion.mergeRisk.selfReleaseConfidence`, a number in (0, 1], absent = 0.9, read below. At or above it: self-release. Below it, or when the key is `1.0`: hold exactly as today.
4. **Validate the record before passing (#16697).** A complete record is a prerequisite: the block (and Step 2's final comment body) must carry `<!-- champion:merge-risk-self-release -->` on its own line plus `- **Confidence**: <0-1> (threshold <0-1>)` matching `calibration.rs::parse_confidence`, with the score clearing the recorded threshold (`self_release_record_valid`). Otherwise treat it as a hold (post nothing, merge nothing). Do not post a standalone self-release marker from any other path.

```bash
PR_NUMBER=<number>

# Threshold: resolved through the daemon's config tiers (fleet / repo-class /
# .loom/config.json), like champion.outOfBandAcGate. Absent, unreadable, a
# missing verb or any value that is not a number in (0, 1] means 0.9.
self_release_threshold() {
  local out v
  command -v loom-daemon >/dev/null 2>&1 || { echo 0.9; return; }
  out=$(loom-daemon config get champion.mergeRisk.selfReleaseConfidence --json 2>/dev/null) || { echo 0.9; return; }
  v=$(printf '%s' "$out" | jq -r 'if .found == true and (.value | type) == "number" and .value > 0 and .value <= 1 then .value else 0.9 end' 2>/dev/null) || v=0.9
  [ -n "$v" ] && echo "$v" || echo 0.9
}

# Exit 0 only when self-release is on (threshold < 1.0; 1.0 disables it) and
# the stated confidence $1 is a number in [threshold, 1].
self_release_clears() {
  local t
  t=$(self_release_threshold)
  awk -v t="$t" -v c="$1" 'BEGIN { exit !(t < 1 && c ~ /^[0-9]*\.?[0-9]+$/ && c + 0 >= t + 0 && c + 0 <= 1) }'
}

# Check the decision block with the same writer rule Step 2 applies to the full comment.
self_release_record_valid() {
  jq -Rse -L ./.loom/scripts/lib 'include "champion-self-release-record"; release_record | complete' <<<"$1" >/dev/null
}

# Exit 0 (= HOLD) on any kept-set hit, an unreadable list or an empty one.
kept_set_hit() {
  local list file pattern
  list=$(gh api "repos/{owner}/{repo}/pulls/$1/files" --paginate --jq '.[] | .filename, (.previous_filename // empty)' 2>/dev/null) || return 0
  [ -n "$list" ] || return 0
  [ "${#KEPT_SET_PATTERNS[@]}" -gt 0 ] 2>/dev/null || return 0
  while IFS= read -r file; do
    [ -z "$file" ] && continue
    for pattern in "${KEPT_SET_PATTERNS[@]}"; do
      # shellcheck disable=SC2053
      [[ "$file" == $pattern ]] && return 0
    done
  done <<<"$list"
  return 1
}

# Only when the axes are red/unsure and no durable release signal fired:
MERGE_RISK_PROTECTED_RESULT=""
if [ "$OPEN_CONDITION" = true ] && kept_set_hit "$PR_NUMBER"; then
  loom-daemon park-record decision --pr "$PR_NUMBER" --outcome hold >/dev/null 2>&1 || true
  : # an operator-named release condition (#12594) is the hold, kept set or not
elif kept_set_hit "$PR_NUMBER"; then
  # #16712: no confidence is formed for the kept set. The protected-merge safeguards
  # (champion-protected-merge.md) admit it, or say why not: OPERATOR only for a grant
  # widening, WAIT for missing evidence. Both hold exactly as today.
  protected_merge_eval "$PR_NUMBER" "$(jq -r '.headRefOid' <<<"$PR_JSON")"
  MERGE_RISK_PROTECTED_RESULT="$PROTECTED_MERGE_RESULT"
  if [ "$PROTECTED_MERGE_RESULT" = ADMIT ]; then
    if [ "$PRIOR_HOLD" = true ] && [ -z "$RELEASE_REASON" ]; then
      RELEASE_REASON="protected-merge safeguards (#16712)"
      MERGE_BLOCKED_BY_HOLD=false
      HOLD_REVERSAL_BLOCK="<!-- champion:merge-risk-hold-cleared -->
**Reversing a prior merge-risk hold** (held $HOLD_AT):

- **What released it**: $RELEASE_REASON
- **Axis that flipped**: blast radius (kept set): $PROTECTED_MERGE_RECORD
- **Original hold concern**: <QUOTE_THE_AXIS_AND_CONCERN_FROM_THE_HOLD_COMMENT>
"
    fi
    PROTECTED_MERGE_BLOCK="<!-- champion:protected-merge state=admitted head=$PROTECTED_MERGE_HEAD -->
**Protected merge (#16712)**: $PROTECTED_MERGE_RECORD. A confirmed red required \`main\` run on the landed commit is reverted automatically (#16710); the operator can still revert or reopen after the merge.
"
    loom-daemon park-record decision --pr "$PR_NUMBER" --outcome pass --confidence 1 >/dev/null 2>&1 || true
    # PASS the `merge-risk` criterion; Step 3 runs with EXPECTED_HEAD=$PROTECTED_MERGE_HEAD.
  else
    loom-daemon park-record decision --pr "$PR_NUMBER" --outcome hold >/dev/null 2>&1 || true
    # Hold as today. The notice says which kind of hold it is, so the census can count the
    # human class (state=operator) apart from PRs waiting for evidence (state=waiting).
    if [ "$PROTECTED_MERGE_RESULT" = OPERATOR ]; then
      PROTECTED_MERGE_NOTE="
<!-- champion:protected-merge state=operator head=$PROTECTED_MERGE_HEAD -->
- **Permission increase (human approval, #16712)**: $PROTECTED_MERGE_WHY"
    else
      PROTECTED_MERGE_NOTE="
<!-- champion:protected-merge state=waiting head=$PROTECTED_MERGE_HEAD -->
- **Awaiting automatic safeguards (#16712)**: $PROTECTED_MERGE_WHY. $(case "$PROTECTED_MERGE_WHY" in "reversal not established"*) printf 'This waits for rework or evidence: Champion re-checks every pass, but a reversal that is not established does not resolve by itself.' ;; *) printf 'No operator action is needed; Champion re-checks every pass and merges once the evidence exists.' ;; esac)"
    fi
  fi
elif [ "$OPEN_CONDITION" = true ]; then
  : # an operator-named release condition (#12594) is the hold; Champion never self-releases it
else
  SELF_CONF=<0-1, stated from the evidence above>
  if self_release_clears "$SELF_CONF"; then
    SELF_AXIS="<the axis that was red>"
    SELF_EVIDENCE="<revertability; blast radius; Judge review depth; cited rulings as links>"
    SELF_THR=$(self_release_threshold)
    SELF_RELEASE_BLOCK="<!-- champion:merge-risk-self-release -->
**Champion self-release** (head $(jq -r '.headRefOid' <<<"$PR_JSON")):

- **Axis**: $SELF_AXIS
- **Confidence**: $SELF_CONF (threshold $SELF_THR)
- **Evidence**: $SELF_EVIDENCE
"
    if self_release_record_valid "$SELF_RELEASE_BLOCK"; then
      SELF_RELEASE=true
      # Held PR: un-stick it for this pass; the reversal block names the release.
      if [ "$PRIOR_HOLD" = true ] && [ -z "$RELEASE_REASON" ]; then
        RELEASE_REASON="Champion self-release (confidence $SELF_CONF >= $SELF_THR)"
        MERGE_BLOCKED_BY_HOLD=false
        HOLD_REVERSAL_BLOCK="<!-- champion:merge-risk-hold-cleared -->
**Reversing a prior merge-risk hold** (held $HOLD_AT):

- **What released it**: $RELEASE_REASON
- **Axis that flipped**: $SELF_AXIS: <the concrete, falsifiable reason it is now clear>
- **Original hold concern**: <QUOTE_THE_AXIS_AND_CONCERN_FROM_THE_HOLD_COMMENT>
"
      fi
      loom-daemon park-record decision --pr "$PR_NUMBER" --outcome self-release --confidence "$SELF_CONF" >/dev/null 2>&1 || true
      # PASS the `merge-risk` criterion and continue to `critical-files`. Step 2 posts the block(s) below.
    else
      SELF_RELEASE=false
      SELF_RELEASE_BLOCK=""
      loom-daemon park-record decision --pr "$PR_NUMBER" --outcome hold >/dev/null 2>&1 || true
      : # incomplete self-release record (#16697): hold as today, never post marker
    fi
  else
    loom-daemon park-record decision --pr "$PR_NUMBER" --outcome hold --confidence "$SELF_CONF" >/dev/null 2>&1 || true
    : # below threshold or disabled: hold as today
  fi
fi
if [ "$PRIOR_HOLD" = true ] && [ "$MERGE_BLOCKED_BY_HOLD" = true ]; then
  protected_merge_record_hold "$PR_NUMBER" merge-risk "$(jq -r '.headRefOid' <<<"$PR_JSON")" \
    "${MERGE_RISK_PROTECTED_RESULT:-}" "$PR_JSON"
fi
```

**Properties that must hold.**

- **A high confidence never overrides the kept set**, because step 1 runs first and ends the attempt. A kept-set PR is never self-released at any confidence, including `1.0`; only the mechanical protected-merge safeguards (#16712) admit it, and a grant widening never.
- **`champion.mergeRisk.selfReleaseConfidence=1.0` never self-releases.** `self_release_clears` returns false for any threshold of 1.0.
- **A complete record is a prerequisite (#16697).** `<!-- champion:merge-risk-self-release -->` is posted only through Step 2's pre-merge comment when `SELF_RELEASE=true` and the shared record check accepts the final comment body (standalone marker plus `- **Confidence**: <0-1> (threshold <0-1>)` clearing its threshold). Without that record, hold instead of posting or merging; never post a standalone marker from any other path.
- **Nothing is carried over.** The confidence is formed on this pass against this head SHA; a self-release comment on an earlier head is never read as a release (the sticky precheck does not look for it), so a push after a self-release gets a fresh decision. The comment is an audit record of a decision made in the same pass as the merge, in the same comment as the reversal block, so it creates no new trusted-marker input (`comment-trust.md`).
- **Not the shadow score.** The confidence is not the #8545 pre-score, which never changes a verdict ([`champion-merge-risk-shadow.md`](./champion-merge-risk-shadow.md)).
- **Telemetry on every decision.** The `park-record decision` calls above (and the `pass` call in the all-green row of the decision rule: `--outcome pass --confidence 1`) export the outcome and confidence as `hold.transition` records (`loom.hold.confidence_pct`), so calibration can be checked against later reverts and operator overrides. Best-effort: a failed call changes nothing. The 7-day revert comparison is `loom-daemon champion-hold self-release-calibration` (#12952).

**Optional shadow pre-score (#8545).** Only with `TYPESAFE_API_KEY` set, and only *after* your verdict above is final, log a score per [`champion-merge-risk-shadow.md`](./champion-merge-risk-shadow.md) — telemetry about this rubric, never an input to it. Unset: skip; nothing changes.

#### Sticky holds — a hold does NOT clear on a re-read alone (#4742)

Axis scoring is a judgment call, so it is **not deterministic across ticks**: the
same diff read by a later Champion pass can score green where an earlier pass
scored red. Before this rule existed, that alone was enough to merge — the hold
carried no state, so the later pass never knew a hold existed, and the
idempotency guard (which correctly suppresses *repeat hold* comments) meant the
reversal produced no comment either. On PR #4700 (2026-07-31) a documented hold
on two red axes was followed ~7h later by a merge with **no** `loom:auto-merge-ok`
label and **no** comment of any kind: the last comment on the PR is still the
hold notice. A hold that can silently evaporate is not a hold.

**The rule**: once `<!-- champion:merge-risk-hold -->` is on a PR, that hold
**binds every later tick** until a *durable, externally-observable* release
signal exists. Your own re-read of the same diff is never such a signal.

**Run this precheck before judging the axes** (it also computes the reversal
block Step 2 is required to post):
