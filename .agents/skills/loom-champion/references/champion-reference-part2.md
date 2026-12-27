<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-reference.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 2 of 2** of [`champion-reference.md`](./champion-reference.md).

### Edge Case 11c: Standing Operator Authorization for a Merge-Risk Class (#6850)

**Scenario**: A repo's operator has repeatedly reviewed the same *class* of PR
— e.g. any PR that only touches `.loom/hooks/guard-*.sh` /
`defaults/hooks/guard-*.sh` — and made the same merge-risk call every time
given Judge approval and green CI. Without a standing-authorization
mechanism, every future PR in that class still needs its own individual
merge-risk judgment (and, if scored red even once, its own individual human
merge to clear the hold) even though the operator has effectively already
decided the policy question for the whole class.

**Handling**: An operator opts a repo in via an optional
`.loom/config.json` → `champion.standingAuthorizations` block (absent by
default — no config, no behavior change):

```json
{
  "champion": {
    "standingAuthorizations": [
      {
        "id": "guard-hooks",
        "description": "Guard hook script changes, given Judge approval and green CI",
        "filePatterns": [".loom/hooks/guard-*.sh", "defaults/hooks/guard-*.sh"],
        "conditions": ["judgeApproval", "greenCi"]
      }
    ]
  }
}
```

The `merge-risk` criterion consults this config **after** the sticky-hold precheck and the
docs-only fast path (#6134), and **before** the four-axis table: if the PR's
full changed-file list is an exact-glob-subset match against one class's
`filePatterns` **and** every condition in that class's `conditions` array
is mechanically re-verified true (not merely assumed from an earlier
criterion), the `merge-risk` criterion passes without scoring the four axes — the same
shape as the docs-only fast path, generalized to an operator-declared,
per-repo class instead of a hardcoded, always-safe one.

**Repo-declared critical paths (#13542)**: a separate, optional `champion.extraCriticalPaths` array
(e.g. `["infra/bot/**", "policy/*-policy.json"]`) adds repo-specific critical paths to the
`critical-files` criterion. Entries are anchored bash globs on the full path (`*` crosses `/`),
matched against `filename` and `previous_filename`. It only adds: built-ins still hold, a non-array
value or an empty/non-string entry is skipped with a warning, and it holds on any edit. No
standing-authorization class, carve-out or merge-risk self-release can waive a declared hit; only the
human release of the critical-file hold does. See `champion-pr-merge.md` → `critical-files`.

**Precedence and interactions** (all preserved exactly):

- **Sticky-hold precheck runs first, always.** A standing authorization
  never releases or bypasses an existing hold on a specific PR — only the
  precheck's own release signals do (`champion-pr-merge.md` → "Sticky
  holds").
- **`loom:auto-merge-ok` is untouched and orthogonal.** That label overrides
  a hold already written on *one* PR; a standing authorization instead
  prevents a hold from being written for a whole *class* of PR in the first
  place. Neither reads the other, and this mechanism does not change
  `loom:auto-merge-ok`'s semantics or its critical-file caveat.
- **Fail-safe on malformed config.** A class entry missing `id`,
  `filePatterns`, or `conditions`, or naming a condition outside the closed
  vocabulary (today: `judgeApproval`, `greenCi`, `authorIsDependabot`, `noMajorBump`), is skipped — that entry
  never authorizes anything, and a malformed entry never disables sibling
  entries in the array. No config, or an empty array, is a full no-op.
- **The `judge-approval`, `critical-files`, `mergeable`, `recency` and `ci-green` criteria still run independently.** A standing
  authorization only ever waives the `merge-risk` criterion's four-axis judgment for a
  matching PR — nothing else, **except** the `critical-files` criterion for a class that
  opts in with `"coversCriticalFiles": true` (#12528, below). A PR that
  matches a class but fails, say, the critical-file check (`critical-files`) on a class
  without that flag, or CI (`ci-green`), still does not merge.

**Decision**:
- Full changed-file list matches an authorized class's patterns and every
  stated condition holds -> the `merge-risk` criterion **PASS** without judging the axes;
  name the class `id` in the Step 2 rationale.
- Any file outside every authorized class's patterns, or any stated
  condition does not hold, or the config entry is malformed/unrecognized ->
  fall through to the normal four-axis judgment, unchanged.

**Rationale**: This is additive to, not a replacement for, the existing
conservative bias — "unsure on any axis -> HOLD" still applies to any PR
that does not cleanly match an authorized class. It gives an operator a way
to retire a whole class of recurring, already-decided merge-risk judgments
without weakening review for anything outside that class, addressing the
monotonically-growing held-PR backlog documented in #6848.

**Covering critical files (#12528)**: a class may add
`"coversCriticalFiles": true`, `"excludeFilePatterns": [...]` (globs) and
`"forbiddenDiffPatterns": [...]` (jq `test()` regexes over every added/removed line). Criterion
`critical-files` then runs the class check before it emits FAIL. Worked examples, class
`ci-steps` = `filePatterns: [".github/workflows/*.yml"]`, `coversCriticalFiles: true`,
`privilegedContentPatterns` (below), no name excludes,
`forbiddenDiffPatterns: ["^\\s*permissions:", "id-token", "secrets\\.", "pull_request_target"]`,
`conditions: ["judgeApproval", "greenCi"]`:

| PR | Result |
|---|---|
| `.github/workflows/ci.yml`, one added `run:` step, Judge-approved, CI green | `critical-files` **PASS**, rationale names `ci-steps`; no hold |
| `ci.yml` plus `Cargo.toml` | `Cargo.toml` is outside the class: **FAIL**, today's hold |
| `.github/workflows/publish.yml` holding `npm publish` or a non-`GITHUB_TOKEN` secret | privileged content: **FAIL**, hold |
| `.github/workflows/claude-bot-deploy-plan.yml`, credential-free and read-only, a `runs-on` edit | no privileged content: `critical-files` **PASS**, whatever the name |
| `ci.yml` with an existing `secrets.CLOUDFLARE_API_TOKEN` step, a `runs-on` edit | privileged content at the head SHA: **FAIL**, hold |
| `ci.yml`, but its contents cannot be read at the head SHA | unreadable content: **FAIL**, hold |
| `ci.yml` adding a `permissions:` block | forbidden diff line: **FAIL**, hold |
| `ci.yml`, but the files API returns no patch for it | unreadable diff: **FAIL**, hold |
| `ci.yml`, CI red or pending | `greenCi` does not hold: **FAIL**, hold |
| same class without `coversCriticalFiles` | `critical-files` unchanged: **FAIL**, hold |
| `defaults/hooks/guard-x.sh` under a class that lists it with the flag | kept set: **FAIL**, hold |

**Classify by capability, not by filename (#12954)**: `"privilegedContentPatterns": [...]`
(jq `test()` regexes, matched line by line against each covered file's full
contents at the PR head SHA) holds any file that carries a privilege and
covers any file that does not, whatever it is called. `forbiddenDiffPatterns`
still catches a PR that adds a privilege. Example list for `ci-steps`:
`["secrets\\.(?!GITHUB_TOKEN\\b)", "secrets:\\s*inherit", "^\\s*environment:", ":\\s*write\\b", "write-all", "id-token", "pull_request_target", "\\bworkflow_run\\b", "^\\s*release:", "types:.*released", "wrangler\\s+deploy", "npm\\s+publish", "gh\\s+release"]`.
The `workflow_run` entry is word-bounded (#16412): the privileged thing is
the `workflow_run` *event*, not the Actions API's plural `.workflow_runs[]`
response field, which a read-only job may list under `actions: read`. A bare
`workflow_run` regex matches that field and produced the six kicad-tools holds
in #16412, each on one untouched jq line. JSON doubles the backslash; in the
shell array it is `'\bworkflow_run\b'`. **Where the default matcher is supplied**:
the built-in CI-workflow check uses `PRIVILEGED_CONTENT_PATTERNS` from
`./champion-pr-merge.md`.
`./.loom/scripts/resync-installed.sh` updates that check in the installed
`.claude/commands/loom/`. A standing-authorization class uses the example
regexes only if its configuration supplies them in `privilegedContentPatterns`.
An omitted or empty list supplies no regexes. A repository that copied the
bare `workflow_run` pattern must update its own configuration to use the
word-bounded pattern.
For a class that covers only GitHub workflow YAML, set `"checkWorkflowWriteAll": true`
to check `write-all` at workflow and job scope instead of matching that text
in a test name or command. Keep exactly one literal `write-all` pattern as
the older Champion's fallback. The opt-in requires the native YAML check and
holds when that check cannot read or classify the file. Custom regexes keep
their ordinary matching behavior.
Set `"checkWorkflowSecrets": true` for the same substitution on the two
secrets entries: an evaluated `${{ secrets.NAME }}` reference (other than the
built-in `secrets.GITHUB_TOKEN`) or a `secrets: inherit` key holds, while
literal text — a `deploy_secrets.py` path filter, a `secrets.sh tests` step
name, a YAML comment naming either — clears (#14915). Keep at least one of
the literal `secrets\\.(?!GITHUB_TOKEN\\b)` / `secrets:\\s*inherit` patterns
as the fallback; other regexes are untouched. The vetted CI-workflow check
uses this classifier for its own list unconditionally.
Unreadable or empty content, an oversized or removed file, an invalid regex or
a head SHA that moved fails closed. Whole-line YAML comments are not scanned
(a comment grants nothing; the 2026-10-20 fixtures say "no id-token: write"
in comments); trailing comments and every other line are. The fixture set in
`defaults/scripts/tests/fixtures/champion-workflows/` (`cases.tsv`) pins the
expected outcomes so an attended mirror can run the same cases.

The kept set (irreversible migrations, the merge gate itself, credential/token
selection, guard hooks, installers/updaters that rewrite installed files on
roll) is never satisfiable by a class. Revertability is red only for a one-way
effect that happens on merge or roll, not for one an operator later triggers
by hand. Absent `coversCriticalFiles`, nothing changes.

**Resync waiver (#13096)**: the one exception to the kept-set hold is not a
class and has no config key. A `chore(loom): resync installed Loom to vX` PR
passes the `merge-risk` kept-set entries when `resync_waiver_eval` (a call to `loom-daemon forge resync-waiver`, the one implementation the daemon's own landing shares, #13487) proves every
changed kept-set file has the same blob SHA as its `defaults/` counterpart at
tag `vX` (the title and `.loom/install-metadata.json` must both name `X`;
`.loom/roles/<f>` maps to `defaults/roles/<f>` and `.agents/skills/<f>` to
`defaults/.agents/skills/<f>`, #13665). A differing byte, a removed or renamed
file, a kept-set file with no upstream counterpart, a missing tag or a failed
read holds as before (the reason says `tag ... not found upstream` for a tag
the release source lacks and `tag ... lookup unresolved upstream` for a lookup
that did not complete, #17470, with a sanitized failure summary). So does any changed file outside `.loom/`,
`.claude/` and `.agents/skills/`. A merge-gate file (the daemon's `GATE` list: `champion*`,
`judge*`, `merge-pr.sh`, `merge_pr*`, `verdict*`, comment trust, `config.json`,
#12945) is byte-checked like any kept-set file: a byte-identical one waives
only when the tag is additionally a published, non-draft release upstream —
fail closed if the release cannot be read (operator ruling 2026-11-17,
#13982) — and a gate file that differs, is renamed or removed, or has no
counterpart still holds, because the gate never waives a change to itself
(#12945). Files under `.loom/scripts/tests/` are compared byte-for-byte rather
than treated as gate paths (#13486). The same rule covers a Repo Skills bump PR (`Bump Repo Skills <from> -> <X.Y.Z>`, #13435)
against the tag `vX.Y.Z` of `2AMLogic/repo`, the canonical Repo Skills release
source (#17470: fixed by the PR's kind, never taken from the PR's own text),
mapped through that installer's copy lines; a bump that changes
`.claude/settings.json` holds, and its gate paths still hold outright (the ruling
concerns Loom's own gate). After a resync PR merges, Step 3b closes open
resync PRs for lower versions as superseded. The pre-merge
comment lists the tag and each file's SHA. See `champion-pr-merge.md`
"Resync waiver for the kept-set hold".

**Critical files only (#12648)**: `"criticalFilesOnly": true` narrows a class
to the critical-file hits. Its `filePatterns`, `excludeFilePatterns` and
`forbiddenDiffPatterns` are applied to the files the `critical-files` criterion flags (and each
one's `previous_filename`) and nothing else; the kept set still covers every
changed file. It waives the `critical-files` criterion only and is never eligible for criterion
`merge-risk`. Class `ci-only` = `ci-steps` above with `criticalFilesOnly: true`:

| PR | Result |
|---|---|
| `.github/workflows/ci.yml` plus `docs/guide.md`, Judge-approved, CI green | `critical-files` **PASS** under `ci-only`, naming `ci.yml`; the `merge-risk` criterion still judges the whole PR on the four axes and may hold it |
| same PR, `ci.yml` adds a `permissions:` block | forbidden line in a critical file: `critical-files` **FAIL**, hold |
| `ci.yml` plus `defaults/scripts/install-loom.sh` | kept set: `critical-files` **FAIL**, hold |
| `src/ci.yml` renamed to `.github/workflows/ci.yml` | the previous name is outside the class: `critical-files` **FAIL**, hold |
| `docs/guide.md` alone | no critical-file hit: the class does not apply, `critical-files` passes on its own |
| `ci.yml` plus `package.json` scripts, classes `workflow-critical-only` and `package-scripts` (#13042) | each hit is covered by its own class: `critical-files` **PASS** naming both; a forbidden line in either hunk, or a third critical file neither covers, **FAIL**s |

**Opt-in critical-file verbs.** Two class keys make a `criticalFilesOnly`-shaped class conditional on a
daemon verb that fails closed (any non-zero exit, forge error or older daemon keeps the hold). Neither is
on by default and neither is eligible for `merge-risk`:

- `"additiveMigrations": true` (#13102) lifts the `*migrations/*` kept-set entry when
  `loom-daemon forge additive-migrations <pr>` exits 0 (only newly added additive `.sql` files).
- `"lockedDepsOnly": true` (2am#6942) covers `Cargo.toml` hits when `loom-daemon forge locked-deps-only <pr>`
  exits 0: no `Cargo.lock` hunk adds a `source =`/`checksum =` line or changes an existing package, no
  changed manifest line names `git =`, `registry =`, `build =`, `links =`, `[patch.*]`, `[replace]` or an
  out-of-repo `path =`, and a manifest change comes with a lock change. Every hit the class covers must be a
  `Cargo.toml`. Example: a new `infra/<crate>/Cargo.toml` using `reqwest`/`serde` already locked passes; the
  same crate adding a new registry dependency, or bumping a locked crate, holds.

**Dependabot bumps merge by default (#12948)**: operator direction 2026-10-20,
"merge Dependabot and then fix things that break". Two more conditions express
it, so no new config block is needed:

- `authorIsDependabot`: the PR object's `user.login` is `dependabot[bot]` and
  `user.type` is `Bot`, read live from the forge. A comment, title or label
  claim never counts; a failed or empty read fails closed.
- `noMajorBump`: opt-out for semver majors. Reads the version move from the
  title Dependabot writes (`Bump X from A to B`); a changed first component
  (second for `0.x`), or a title that does not parse (group bumps), holds.

Fleet-default class (set in the fleet tier, not in this repo's committed file;
omit `noMajorBump` to merge majors, which is the default):

```json
{
  "id": "dependabot-bumps",
  "description": "Dependabot manifest/lockfile bumps, given Judge approval and green CI",
  "filePatterns": ["package.json", "*/package.json", "package-lock.json", "*/package-lock.json",
                   "pnpm-lock.yaml", "yarn.lock", "Cargo.toml", "*/Cargo.toml", "Cargo.lock",
                   "go.mod", "go.sum", "requirements*.txt", "uv.lock", "poetry.lock"],
  "conditions": ["authorIsDependabot", "judgeApproval", "greenCi"],
  "coversCriticalFiles": true
}
```

It sets no `forbiddenDiffPatterns`: that list is per class and optional, so
version lines are not refused unless a class asks. A human PR with the same
manifest diff fails `authorIsDependabot` (held); a Dependabot PR that also
touches any file outside `filePatterns` is held; the kept set still applies.
Fix forward: a red `main` after such a merge is Auditor or Builder work, not a
reason to pre-hold. After a Dependabot merge, `champion-pr-merge.md` Step 3.5
comments `@dependabot rebase` once on open Dependabot PRs that now conflict.

**Action** (single authoritative policy — implemented in
`champion-pr-merge.md` → "Safety Criteria → `merge-risk`: Merge-Risk Judgment →
Standing operator authorization (#6850)"): see that section for the config
schema, the matcher, and the condition vocabulary.

---

### Edge Case 12: GitHub API Rate Limiting

**Scenario**: Champion makes too many API calls and hits rate limit.

**Handling**: `gh` commands will fail with rate limit error.

**Current behavior**: Error handling workflow catches this, adds comment to PR, continues.

**Recommendation**: Add exponential backoff or skip iteration if rate-limited (future enhancement).

---

### Edge Case 13: PR Approved by Multiple Judges

**Scenario**: Multiple agents or humans add comments/approvals to the same PR.

**Handling**: No special handling - `loom:pr` label is single source of truth.

**Decision**: **Allow merge** - redundant approvals are harmless.

**Rationale**: Label-based coordination prevents duplicate merges.

---

### Edge Case 14: Follow-on Issue Creation

Use Step 5.5 in `./champion-pr-merge.md` after merge. For example, three TODOs added as parser fixtures are example inputs. When the linked issue is complete, leave them in the PR. For a demonstrated failure that persists on the merged revision, Step 5.5 checks existing coverage and uses `create-issue.sh` to file uncovered work in triage.

---

## Summary: Edge Case Decision Matrix

| Edge Case | Decision | Action |
|-----------|----------|--------|
| No CI checks | Allow | Continue to merge |
| Pending CI checks | Skip | Defer to next iteration |
| Force-push after approval | Allow | If criteria still pass |
| Merge conflicts | Fail | Comment and skip |
| Stale PR (>24h) | Route to Doctor | Comment once (idempotent marker), swap `loom:pr` → `loom:changes-requested` |
| Doctor-cycle-capped PR (`loom:blocked` + `loom:changes-requested`) | Three-way on forward progress | Distinct new defects → grant a cycle (remove `loom:blocked` only); same-defect/ambiguous → keep parked with rationale; approach not viable → add `loom:operator`, recommend closing (never close it) |
| Proposal already recorded as dependency-deferred | Dependency-Defer Fast Path (run FIRST) | `--check-defer` still `DEFER` → block on the open blockers (#11860); `REEVALUATE` → fall through to the Idempotency check |
| Unrevised proposal re-entering the queue every cycle | Idempotency marker + `PRIOR_REJECTIONS` bound | Every evaluation ends in a verdict (#11860): an unchanged body goes straight to Step 4's bound (title+body hash marker, never `updatedAt`); revise → `loom:triage`; at the bound a final/disposition Curator round, then a ranked decision; `loom:evaluating` prevents double evaluation |
| Proposal whose only recurring finding is an open, non-cycle dependency | Dependency-timing gate (`classify-dependency-block.sh --check-defer`) | **Block, never escalate** — it stays blocked until lifted once the blocker closes (nothing lifts it automatically since #11301); blocker already closed → re-evaluate rather than escalate on a stale finding (#5664) |
| Proposal (parked or not) whose blocker is still open but that declares a `## Startable Subset` covering only part of its scope | Sub-issue granularity carve-out ("recurred after closure", #5664) | Criterion 2's dependency finding does not fail the whole issue; promote scoped to the declared subset (`Part of #<issue>`) — `detect-startable-subset.sh` |
| Test-only changes | Allow | Standard criteria apply |
| Human holds PR (removes `loom:pr`) | Skip | Not a merge candidate without `loom:pr` |
| Multiple linked issues | Allow | Verify all closed (each is gated independently by the out-of-band AC gate below) |
| Linked issue's AC names a live-source / real-run / over-time step, with no `loom:ac-verified` marker at the merged head | **Merge, but hold the issue's close** (#6883) | The daemon holds on `classify-ac-verification.sh` exit `12`/`13` only, notice first: comment quoting the unmet criterion verbatim (idempotent `<!-- champion:ac-hold pr=<N> sha=<head> -->`), then reopen if GitHub auto-closed, then add `loom:operator`; a notice that cannot be posted holds nothing — issue left as found, retried next tick (#17154). Exit `1` is no verdict: issue left as found, WARNING recorded, retried next tick — never held. Exits `0`/`10`/`11` close exactly as before — a body with no AC checklist is a byte-for-byte no-op |
| Mixed-state CI | Fail on `fail`/`cancel` | `pending` defers; `skipping` is OK |
| Unknown critical file | Miss | Needs pattern update |
| Critical file matched (no version-only carve-out) | **Durable hold, not a retry** (#6879) | Comment once behind `<!-- champion:critical-file-hold -->`, add `loom:blocked` (#11861), keep `loom:pr`; releases when a later push matches no pattern (removes `loom:blocked`, posts `<!-- champion:critical-file-hold-cleared -->`) or when the operator hand-removes it at the held head (#9016; a new head re-arms); `loom:auto-merge-ok` does not release it |
| Large but low-risk PR (e.g. mostly tests) | Allow | Judged on the 4 risk axes, not line count |
| Small but high-blast-radius PR | Hold for human | Comment names the specific concern, keep `loom:pr`, retry next tick |
| Prior merge-risk hold, later tick scores the same diff green | **Hold stands (sticky)** | Skip silently, post nothing (anti-spam guard already covers it). Release only on `loom:auto-merge-ok`, an explicit operator clearing comment after the hold (leading-clause instruction, not a negation or a question), a new head SHA, or a new Judge review |
| Prior merge-risk hold released, PR merges | Allow + **mandatory reversal comment** | Pre-merge comment carries `<!-- champion:merge-risk-hold-cleared -->` naming the override honored or the axis that flipped and why; never suppressed by the hold idempotency guard |
| `loom:auto-merge-ok` present | Allow | Explicit human/Judge override of a merge-risk hold (does not waive critical files); a *previously posted* hold still requires the reversal comment |
| PR matches an operator-declared standing authorization class (`champion.standingAuthorizations`, #6850) and every stated condition holds | Allow | The `merge-risk` criterion passes without the four-axis judgment; runs after the sticky-hold precheck and docs-only fast path, orthogonal to `loom:auto-merge-ok`; no config present = unchanged behavior |
| API rate limit | Error | Comment and continue |
| Multiple approvals | Allow | Label is source of truth |
| Follow-on indicators found | Inspect | File verified, uncovered work under Step 5.5 |

---

## Complete Auto-Merge Workflow Script

**The auto-merge workflow lives in a single source of truth: [`champion-pr-merge.md`](./champion-pr-merge.md)** — the Verdict-State Janitor, the 6 safety criteria, the pre-merge comment, the merge, linked-issue closure verification, dependent-issue unblocking, and Step 5.5 Follow-on Issue Creation. The edge cases and decision matrix above are the reference for non-standard situations; they describe *behavior* and defer to `champion-pr-merge.md` for the *script* (why there are two files rather than one, and not a duplicate copy of the script: workspace `.loom/docs/champion-file-split-history.md`).

---

## Troubleshooting

### Common Issues

**PR not merging despite passing all checks**
- Check if rulesets require additional approvals
- Verify GitHub API rate limits haven't been hit
- Check for webhook delays in GitHub's processing

**Issue not auto-closing after merge**
- Verify PR body format: "Closes #123" (not "closes issue #123")
- Cross-repo references may need a manual close

**Blocked issues not unblocking**
- Verify dependency format: "Blocked by #123" or "Depends on #123" — markdown
  emphasis and an optional colon before `#N` are also tolerated, e.g.
  "**Blocked by:** #123 (reason)" or "_Depends on_ #123" (#4508)
- Check if all dependencies are truly closed
- Manual unblock may be needed for complex dependency patterns

**Worktree checkout errors**
- Expected from a worktree; Champion verifies the merge via API, not exit
  code — no action needed, the merge still succeeds

### Debugging Commands

```bash
# PR merge + CI status
gh pr view <number> --json state,mergeable
loom-daemon forge wait-checks <number> --timeout 20

# View linked issues (uses GitHub's authoritative parser; `Updates #N` is excluded)
gh pr view <number> --json closingIssuesReferences --jq '.closingIssuesReferences[].number'

# List blocked issues
gh issue list --label "loom:blocked" --search "-label:loom:frozen" --state open --limit 500

# Check API rate limit
gh api rate_limit
```

## Merge-risk self-release (#12950)

Champion may clear a merge-risk hold itself when its confidence that a human
would release the PR is at or above `champion.mergeRisk.selfReleaseConfidence`.
The procedure is `champion-pr-merge.md` `merge-risk` criterion → "Self-release"; this is
the reference for its knobs.

- **Key**: `champion.mergeRisk.selfReleaseConfidence`, a number in (0, 1],
  **absent = 0.9**. Resolved through the daemon's config tiers
  (`loom-daemon config get champion.mergeRisk.selfReleaseConfidence --json`), so
  it is settable per fleet and per repo. Absent, unreadable, a missing verb or a
  non-numeric / out-of-range value means 0.9. **`1.0` disables self-release.**
- **Kept set**: `KEPT_SET_PATTERNS` (hardcoded in `champion-pr-merge.md`: the
  merge gate, tokens and credentials, guard hooks, installers and updaters,
  worktree/branch deletion and cleanup, label-schema migrations, migrations,
  account binding). It is checked **before** any confidence is formed, against
  every changed `filename` and `previous_filename`. A hit, or an unreadable file
  list, always holds, at any confidence. The `critical-files` criterion still runs afterwards.
- **Record**: the pre-merge comment carries `<!-- champion:merge-risk-self-release -->`
  with the axis, confidence, evidence and head SHA; on a previously held PR it
  sits beside the `champion:merge-risk-hold-cleared` reversal block.
- **Telemetry**: `loom-daemon park-record decision --pr N --outcome
  hold|self-release|pass [--confidence 0-1]` journals a `hold.transition` of
  transition `decision` (`reason_code` `merge-risk-hold`,
  `merge-risk-self-release` or `merge-risk-pass`) with `loom.hold.confidence_pct`.
- **Calibration**: `loom-daemon champion-hold self-release-calibration [--min-age-days 7]`
  (read-only, #12952) lists mature self-released PRs with a revert yes/no and the
  hit rate per confidence bucket, so the 0.9 threshold can be judged.
- **Not the shadow score**: the confidence is Champion's own, never the #8545
  pre-score.
