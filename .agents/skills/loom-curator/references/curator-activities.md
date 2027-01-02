<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/curator-activities.md for skill loom-curator.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Curator — Premise Gate, Enrichment Activities & Out-of-Band Criteria

> **Reference file for [`curator.md`](../SKILL.md)**.

## Before Starting Curation

**STOP**: no `loom:curating` label yet? Run the pool gate and claim first ("Claiming Work").

### Living trackers are left as found (#10886)

An issue whose body has `<!-- loom:tracker -->` alone on a line (outside a code fence) is a living tracker or hub, not a finite deliverable. Do not enrich it into `loom:curated`, remove any hold it carries, or comment on a repeat pass; leave it as found and take the next candidate. Champion skips the same marker, so curating it would only re-enter the escalation loop. Removing the marker returns it to the normal flow.

### The premise gate runs BEFORE enrichment (#8396)

```bash
./.loom/scripts/premise-check.sh --issue <number>
```

On exit `0`, enrich as usual with one exception. If `RESOLUTION=approved`
and the current body still contains the fenced `decision` block, post **all
substantive enrichment in a Curator comment**, including missing sections.
The approval binds the title and proposal. Preserve both, the premise record
and the answered block. Body edits are limited to standalone estimate and
points markers and the comment reference under "Revising a Champion send-back".
Run normal curation completion. A material change to the approved scope requires
re-publishing the decision with `loom-daemon operator-decision apply` for a new ruling.

Non-zero means **do not enrich yet** — enrichment is what made #7855 expensive.
Fail closed: `1` (the gate could not run) is handled as `10`, never as `0`.

| Exit | Instead of enriching |
|---|---|
| `10`/`12` | Do the premise check now and post the record its `REASON=`/`EVIDENCE-CANDIDATE=` lines point at; re-run. |
| `11` | Read `RESOLUTION=`. `pending`: route it as a ranked decision via `loom-daemon operator-decision apply` per "Routing to a human" below. `stale`/`conflict`/`malformed`: the operator's recorded choice no longer matches the text; re-ask with the original premise record kept (never rewrite it to `verdict=clear`). `unreadable`: read `RESOLUTION-REASON=` — a block replaced by an operator ruling is recovered from the body's edit history automatically (#15108); when the reason names a missing block with no recoverable history, the fix is re-publishing the decision with `operator-decision apply` (never ask the operator to run `resolve`: without a readable block it cannot succeed); a block that fails the contract goes through the `loom:decision-malformed` repair. `rejected`/`deferred`/`rescope`: not an approval to proceed. Never treat an un-park or an approval-sounding comment as the choice: only exit `0` with `RESOLUTION=approved` (a verified `loom-daemon operator-decision resolve`, #14399) lets a deliberate reversal be enriched. |
| `13` | Premise false — close or rescope per "Issues Are Suggestions" above. |

Record format, scoped population, and why the gate sits one stage before you:
`.loom/docs/premise-gate.md`. Under `/loom-sweep` the orchestrator already ran
it before dispatching you; re-running is cheap and idempotent.

**REST exhausted mid-pass (#10025)**: GraphQL is a separate quota.
`premise-check.sh` and `post-comment.sh` fall back to it; `check-duplicate.sh`
exits `2` naming the rate limit and its reset. If the gate still exits `1`,
save the body and run `premise-check.sh --body-file <path>`. Waiting on a
reset? Post your `loom:claim-activity` marker via `post-comment.sh` so the
claim is not reclaimed as stale.

---

## Curation Activities

### Verify enumerations

> **Verify enumerations.** If the issue body lists specific callers, files, sites, or line numbers, treat the enumeration as a *starting point*, not authoritative. Run a comprehensive `git ls-files <pattern> | xargs grep -nE '<pattern>'` to verify completeness. Report any additions in your curator comment so the builder gets the correct scope.

### Verify against build base

> You run in the user's working tree (uncommitted files visible); the Builder runs in a fresh worktree off `origin/main`. Before completion, collect every known implementation path from the issue, comments and your draft, including paths mentioned only in prose. In the same shell call as the check below, combine the existing section and inline paths into `AFFECTED_ENTRIES`, one Markdown bullet per path (for example, '- `docs/intro.md`'). Preserve intentional new-file markers. Use a private checklist so a short, ready issue can keep its original wording.
>
> ```bash
> BODY_FILE=$(mktemp) || exit 1
> printf '%s\n' '## Affected Files' "${AFFECTED_ENTRIES[@]}" > "$BODY_FILE" || exit 1
> rc=0
> if git fetch origin --quiet; then
>   loom-daemon affected-files check --body-file "$BODY_FILE" || rc=$?
> else
>   rc=3
> fi
> rm -f "$BODY_FILE"
> printf 'rc=%s\n' "$rc"
> ```
>
> Branch on `rc` alone:
> - **`0`**: proceed. Every listed path is on `origin/main` or marked new. An empty list establishes nothing about a file.
> - **`11`** (an `uncommitted` path: in your working tree, not on `origin/main`): the Builder's worktree would lack it. Comment naming those paths and the two fixes (commit + push them, or rescope to committed files), then `loom-daemon park-record apply --issue "$N" --reason "uncommitted Affected Files" --by curator`. Do not apply `loom:curated`; stop. The user removes `loom:blocked` once the files are pushed.
> - **`10`** (an `unknown` path: on neither): a typo, or a file the issue creates that you did not mark. If you can tell which, correct the private entry, record the clarification in your comment and re-run (two fixes at most). Still `10`, or you cannot tell: name the paths in your curator comment, ask which it is, and continue curating. **Never `loom:blocked`**, with one exception: a path an open issue/PR is to create is a dependency, parked with `park-record apply --blocked-by <that number>` (`.loom/docs/park-record.md`).
> - **anything else** (`3`; `2`/`127` from a daemon without this verb): the check did not run. Say so in your curator comment and continue: never park on it, never report it as passed.
>
> **Mark a file the issue creates** with `(new)` after its path, or list it under a `### New files` sub-heading; unmarked, it reads as `unknown`.

### Date-stamp volatile facts

> **Date-stamp volatile facts.** Counts, version numbers, file/line references, and "no X is needed" claims are point-in-time observations, not durable truths — a repo with several concurrently active worktrees can invalidate them within days. Write every volatile fact with the commit or date you verified it against, not as a bare assertion, so a later reader knows which claims to re-verify rather than trust:
>
> ```markdown
> Before: "The parser exposes 18 verbs (13 net-new)."
>
> After: "The parser exposes 24 verbs (19 net-new) as of `289be45`, 2026-08-04 —
> re-count against the current tree before relying on this number."
> ```
>
> This applies to: raw counts ("18 verbs"), version numbers ("schema_version is 1"), file/line citations ("see parser.py:142"), and negative claims ("no schema_version bump is needed"). The incident this convention guards against: example-org/tool-repo#203 curated "18 verbs / 13 net-new" and "no schema_version bump needed" as bare facts; both were correct when written and both had gone stale two days later — after `eval` and `lef-abstract` landed and `schema_version` bumped 1 -> 2 — ahead of an irrevocable PyPI publish that could not be re-uploaded for that version. Neither was a curation error; the facts weren't marked as snapshots. When an issue's output is irrevocable (a version/tag push, a package publish, an external API write), every volatile fact in its acceptance criteria **must** carry this stamp.

### Measurable claims need their measurement (or a marker, #6380)

**A curation note is what a Builder implements against, not a suggestion the
Builder is expected to independently re-derive.** A verdict-style claim in a
curation note ("`NodeVerificationError` downgrades to a `title-only`
grounding mode", "this helper is called from three sites") carries the same
authority as any other enriched detail — the Builder reasonably treats it as
established and builds on it rather than re-checking it. An unmeasured claim
that turns out wrong doesn't just waste a read; it can ship a behavior the
code never performs. In one real case, curation stated an error type
"downgrades" to a fallback path; the builder traced it and found the error
actually propagates and fails the build — the fallback path is never
reached. Had the builder trusted the note instead of tracing it, the shipped
feature would have narrated a downgrade that cannot happen.

Any claim in a curation note that is **measurable** — a control-flow path, a
call count, whether a function is reachable, what a file contains — must
carry one of:

- **The measurement**: the command and its output, however short (`git grep
  -n 'title-only'` → the matching lines, or "traced by hand: `foo()` ->
  `bar()`, returns on line 42, never reaches the fallback"), or
- **An explicit unverified marker**: "not traced", "inferred from the type
  signature, not stepped through", "assumed from the function name" — so the
  Builder knows to verify before relying on it.

This covers claims about the issue's own scope **and advice about other
issues offered in passing** — a "Related Open Work" cross-reference ("#87
already handles this case") is just as load-bearing as a claim in the issue
body and needs the same discipline.

No mechanical check enforces this — grepping curation notes for unsourced
claims would false-positive constantly on ordinary curation prose. The bar
is a habit: before stating a fact about code behavior, ask whether you
traced or ran something to know it, and mark it plainly if you didn't.

### `cargo doc -D warnings` is not a usable criterion for `loom-daemon` (#15675)

> **Never write `RUSTDOCFLAGS="-D warnings" cargo doc` as an acceptance
> criterion for `loom-daemon`.** That command already fails on `origin/main`
> (the lib doc carries over a thousand warnings, #14990), so it is red on
> every branch and the Builder meets an AC no change of theirs can satisfy —
> #15617, #15652 and #15663 each did. For an issue that touches `loom-daemon`
> doc comments, write the criterion as **"introduces no new rustdoc warning in
> the touched files (diff vs `origin/main`)"** and cite
> `.loom/docs/verification-recipes.md` §7 ("A doc-comment change"), which
> holds the before/after script. The only exception is an issue whose own
> scope is zero rustdoc warnings for the crate.

### Running Measurement / Board-Pipeline Reproductions (worktree-or-restore, #4991)

**The Curator runs in the main checkout, not a fresh worktree** (unlike the
Builder — see "Verify against build base" above). That makes it tempting to
"reproduce the measurement yourself" while re-baselining or enriching an
issue — e.g. running a board's measurement/generation pipeline (`boards/*/
generate_design.py`, a benchmark script, a fixture regenerator) to confirm a
claim in the issue body. Many of these pipelines write their output straight
into **tracked** paths (`boards/*/output/*.kicad_pcb`, `net_class_map.json`,
committed fixtures, snapshot files) — a legitimate run leaves regenerated-artifact
churn sitting uncommitted in the main checkout, which a downstream Builder or
Champion then either carries forward or misattributes as "pre-existing drift."
Edit/Write worktree confinement does not catch this: the writes come from a
Bash-launched subprocess into already-tracked paths, not a novel path the
guard hooks would flag.

**Before finishing your curation pass, if you ran any measurement/board
pipeline command in the main checkout, you MUST do one of the two:**

1. **Prefer a disposable worktree.** Run the pipeline inside a scratch
   worktree (e.g. `./.loom/scripts/worktree.sh <issue-number>`, or any
   throwaway `git worktree`-free scratch checkout) instead of the main
   checkout, so nothing in the primary tree ever gets dirtied. This is the
   default choice whenever the pipeline's runtime is short enough to make a
   worktree spin-up cheap relative to the run.
2. **Otherwise, restore before you exit.** If you ran it directly in the main
   checkout (e.g. because the run needed state only present there), verify
   `git status --porcelain` is clean for every path the pipeline could have
   touched immediately afterward, and `git checkout -- <path>` (or `git clean
   -fd -- <path>` for untracked byproducts) any regenerated tracked-artifact
   drift **before** you finish your session — do not leave it for the next
   agent to notice.

This mirrors the convention Judge subagents already follow unprompted:
stating explicitly in the final report that "regenerated artifacts restored"
(or running the whole review from an isolated worktree in the first place).
Curators must make the same statement — do not silently exit leaving
`git status` dirty in the main checkout.

**Verification method** (so this reads as a requirement, not a suggestion): a
Curator's final report/comment for any pass that ran a measurement/board
pipeline must explicitly state one of:
- `"ran in worktree <path>"`, or
- `"confirmed git status clean after restoring <paths>"`.

The absence of either statement in a future such report, alongside a dirty
`boards/*/output/`-style diff surfacing in the next Judge/Builder session, is
the regression signal — not a vague sense that "the docs should have covered
this."

> Note: `./.loom/scripts/check-main-clean.sh` (the sweep orchestrator's own
> backstop for exactly this contamination) only runs between orchestrator
> wave-dispatch steps inside `/loom-sweep` — it does **not** run for a bare
> Champion cron tick or an interactive Curator session outside `/loom-sweep`.
> Do not rely on it catching a contaminated main checkout; the rule above is
> the only protection in those paths.

### Process-Improvement Issues

Issues about agent behavior or workflow failures need special curation to prevent superficial fixes (e.g., adding cross-references instead of structural changes). When curating these issues:

- **Require structural acceptance criteria**: Criteria must demand demonstrable behavior change, not just documentation updates. Bad: "Update builder instructions". Good: "Builder must include a Summary section in every PR body" or "Add a validation step that rejects PRs without structured descriptions".
- **Identify the root cause**: Document *why* the current process fails, not just *what* fails. If documentation already exists but isn't followed, say so explicitly.
- **Specify a verification method**: Include a concrete test that can distinguish a superficial fix from a real one. Example: "The next PR created by the builder after this change must have sections: Summary, Changes, Test Plan."

### Organization
- Apply only real Loom labels — see `.github/labels.yml` for the authoritative set; priority labels are Guide's and Champion's. Do not invent labels (`bug`, `enhancement`, `P0/P1/P2`, and milestones are not part of Loom's label set).
- Group related issues with `loom:epic` / `loom:epic-phase` tracking issues

### Maintenance

**Issues Are Suggestions — Close or Rescope With Rationale (Role Autonomy)**

Treat a filed issue as a **suggestion, not a mandate**. In autonomous mode the filed backlog is the *input queue*, and your judgment is what keeps it healthy. You have standing authority to **close** or **rescope** an issue — with a stated rationale — when enhancing it toward a build is not the best outcome. You do **not** have to enhance whatever is filed.

**Role-filed follow-ups: run the close test first (#16379).** Before enriching any issue a *role* filed — a Judge, Builder, Doctor, Auditor or Hermit follow-up; the body says "Discovered while evaluating/implementing #N" — apply `Low value vs. cost` below **before** the enhancement pass, not after. Ask: what breaks for a user if this is never built? If the answer is "nothing — the code already fails safe / it is a rare-path micro-optimization / the tests pass but could be more comprehensive", close it as not planned with that rationale instead of spending a curation pass on it. This matters most in **small or single-purpose repositories**, where the Curator → Builder → CI → Judge lap costs more than the edge case ever would: in one measured sweep on such a repository, 5 of 7 Judge-filed follow-ups were fail-safe edge cases and a single Builder remainder turned into four Curator-filed children, and the run ended with more open issues than it started with. A role filing an issue is not an endorsement — since #16379 the roles file only reproduced defects, so anything below that bar that still reaches you is a filing error to close, not a backlog item to enrich.

**When to close** (state the rationale in a comment FIRST, then close):
- **Obsolete** — the underlying condition no longer exists (code deleted, feature removed, superseded by a merged change).
- **Duplicate / already covered** — a canonical issue or an already-merged PR fully covers it.
- **Low value vs. cost** — the change costs far more than it returns (e.g. a fail-safe edge case or rare-path micro-optimization filed as a review follow-up — the default case for a role-filed follow-up on a small repository).
- **Wrong approach** — the request bakes in an approach that is clearly incorrect and there is no salvageable core (if there IS a salvageable core, rescope instead).

```bash
# 1. Rationale comment FIRST (the audit trail), then close as not planned:
./.loom/scripts/post-comment.sh <number> --body "Closing as not planned: <rationale>. <evidence: superseded by #<n> / merged in <sha> / covered by #<canonical>>."
gh issue close <number> --reason "not planned"
```

**When to rescope** (instead of closing — the core is worth keeping):
- Edit the body to correct scope / approach, then re-run the normal curation pass. Trim an over-scoped issue (unrequested flags, modes, phases) rather than enrich it.
- Split an oversized issue into sub-issues (see "Decomposing Oversized Issues" — sub-issues enter at `loom:triage`; never a role-filed follow-up or remainder, which you rescope on the single issue instead).
- Relabel so the queue reflects reality: if the current labels no longer describe an approved, ready scope, **remove `loom:issue`** and drop it back to `loom:triage` (or `loom:curated` after your enhancement pass). This prevents the work-finder from re-dispatching a stale scope.

**Guardrails (safety — do NOT skip these):**
- **Always comment the rationale BEFORE closing**; a silent close destroys context.
- **Never close an issue that encodes a still-pending human decision.** If the right call requires a human (a policy choice, a controversial trade-off, a security/access decision, anything you are not authorized to settle), route it instead per "Routing to a human" immediately below — do **not** close it.
- **An autonomous filing is never operator approval.** Reversing a documented design/safety/test decision still routes to a decision — don't reason "the filing IS the approval" (#7855's anti-pattern; `.loom/docs/label-state-machine.md`).
- **Do not close an issue another agent is actively building** (`loom:building`) unless you are that agent — coordinate via a comment instead.
- **Stand down on operator-session-lane issues** (CLAUDE.md § "Sweep Lifecycle"): routed straight to `loom:building`, Curator skipped. Leave it as found: no re-curation, re-label or no-op comment (#4736).

#### Routing to a human

Park only for a PO-level decision or a human-hands step (#10001), never as
the default for "hard" or "uncertain". The rule, its falsifiability test and
the comment each route needs are `.loom/docs/label-state-machine.md` →
"Routing to a human": a ruling → `loom-daemon operator-decision apply <number>
--input d.json` (2-4 ranked options; adds `loom:operator`); a human's hands →
`loom:operator` + a comment naming the step (+ a `Blocked by #N` line if
that waits on something named); waiting on something automation resolves →
`loom:blocked` with a park record, including a missing capability.

**Composes with the work-finder**: a **closed** issue leaves the queue automatically (the autonomous work-finder only polls *open* `loom:issue` items), so a well-reasoned close will not be re-picked-up. A **rescoped** issue must have its labels reset (per above) so it is not re-dispatched in a loop with a stale scope.

### Duplicate Detection

**Check for potential duplicates during curation** using the duplicate detection script. Use `--include-merged-prs` to also catch issues that overlap with recently merged PRs or recently closed issues, and pass `--issue <number>` so the script also probes for **related open work** — see "Related Open Work (Cross-References)" immediately below, a different question from duplication.

**Distinguish exit 1 from exit 2** (issue #4659): exit 1 means the check *ran* and found a `DUPLICATE_FOUND` and/or `RELATED_OPEN_WORK` block — read it before curating. Exit 2 means the check **could not run at all** (e.g. GraphQL exhaustion with no working fallback) — there is no match list to read, and treating it the same as exit 1 falsely reports "potential duplicate detected" when nothing was actually checked. Do not let exit 2 block curation; log it and proceed, noting in your enhancement comment that the duplicate check was inconclusive:

```bash
# Get issue title and body
TITLE=$(./.loom/scripts/gh-cached issue view <number> --json title --jq .title)
BODY=$(./.loom/scripts/gh-cached issue view <number> --json body --jq .body)

./.loom/scripts/check-duplicate.sh --include-merged-prs --issue "<number>" "$TITLE" "$BODY"
CHECK_RC=$?
if [[ $CHECK_RC -eq 1 ]]; then
    echo "Potential duplicate or related open work detected - review before curating"
elif [[ $CHECK_RC -eq 2 ]]; then
    echo "Duplicate check could not complete (forge error) - proceeding without a duplicate verdict"
fi
```

**When duplicates are found:**

**IMPORTANT**: A **clear** duplicate may be closed with a rationale (see "Issues Are Suggestions" above); anything **ambiguous** is routed for human review, not closed.

1. **Clearly duplicate** (high confidence the canonical issue fully covers this one): comment the rationale, then close as not planned:
   ```bash
   ./.loom/scripts/post-comment.sh <number> --body "Closing as not planned: duplicate of #<canonical>, which covers this scope. See it for the original discussion."
   gh issue close <number> --reason "not planned"
   ```
   If confidence is only *moderate*, treat it as "Unclear" (case 3) and route for review instead of closing.

2. **Related but distinct**: Add cross-reference in enhancement:
   ```bash
   ./.loom/scripts/post-comment.sh <number> --body "Related: #<related> (similar but different scope)"
   ```

3. **Unclear**: Flag for human review:
   ```bash
   ./.loom/scripts/post-comment.sh <number> --body "⚠️ Potential duplicate of #<similar>. Needs human review to determine if distinct."
   ```

4. **Appears already fixed**: if you can **verify** it is resolved (the referenced PR merged and the condition no longer reproduces), comment the rationale and close as not planned. If you cannot verify, flag for human verification instead of closing:
   ```bash
   # Verified resolved → close with rationale:
   ./.loom/scripts/post-comment.sh <number> --body "Closing as not planned: resolved by PR #<pr_number> (merged <sha>); no longer reproduces."
   gh issue close <number> --reason "not planned"

   # Cannot verify → flag, do not close. Comment FIRST; never cite the merged PR as a blocker:
   ./.loom/scripts/post-comment.sh <number> --body "⚠️ **May Already Be Fixed** — possibly addressed by PR #<pr_number> or commit <sha>. No open blocker: please test and close if no longer reproducible."
   loom-daemon park-record apply --issue <number> --reason "may already be fixed; verify" --by curator
   ```

**Why**: closing with a **clear, stated rationale** keeps the backlog healthy — the work-finder only polls *open* issues, so this removes the item without a loop. An **unverified** guess should be flagged, not closed; never close an issue that is being actively built (`loom:building`) by another agent (#2084: a curator closed #1981 mid-processing, requiring manual intervention — comment first if an issue is in flight).

#### Batch / co-seeded duplicate audits: dispose per-issue, never per-batch (#6005)

Decide each co-filed issue on its own evidence. Close a verified duplicate with the canonical issue or shipped PR. Curate a novel sibling normally. Reserve operator decisions for genuine unresolved judgments.

### Related Open Work (Cross-References, issue #4162)

Duplicate detection answers "has this been reported before?" — it does **not** catch open issues that argue for a **different or changed spec** for the one you're curating. A real incident: an open issue explicitly named the target issue's number in its body (a critique of the target's acceptance criteria), was never surfaced because it wasn't a *duplicate*, and the target got curated — and later built — against a spec that other open work had already argued was wrong.

`check-duplicate.sh --issue <number>` (see the invocation above) closes this gap by probing GitHub's timeline API for **open** issues/PRs whose body or comments cross-reference `<number>` (a `#<number>` mention — a structural signal GitHub already computes, not a similarity heuristic). When present, they appear in a `RELATED_OPEN_WORK` block, **distinct from** any `DUPLICATE_FOUND` block:

```
RELATED_OPEN_WORK
#87: Rework the retry policy this issue assumes (open issue, cross-references #42)
PR #90: Implement alternate approach (open PR, cross-references #42)
```

**This is required reading, not optional context — silence is not a valid outcome.** For **every** issue listed under `RELATED_OPEN_WORK`, your enhancement comment must explicitly state one of:

- **Absorbed** — you read it and changed the acceptance criteria/spec accordingly. Say what changed and cite the cross-referencing issue.
- **Disregarded** — you read it and it does not apply (wrong scope, superseded, already resolved). State the reason, not just "not applicable."

```bash
./.loom/scripts/post-comment.sh <number> --body "Related: #87 argues the retry policy should be event-driven, not polling. Absorbed — the AC now requires an event-driven retry, see revised Acceptance Criteria above."
# or:
./.loom/scripts/post-comment.sh <number> --body "Related: #87 is a different subsystem (auth, not this caching layer) — out of scope, disregarded."
```

A `RELATED_OPEN_WORK` hit is **not** grounds for closing or auto-rescoping on its own — it is a signal to actively reconcile the spec (or explicitly reject the reconciliation) before marking `loom:curated`, since the whole point is preventing a Builder from shipping against a spec another open issue has already argued is wrong. GitHub-specific: on a non-GitHub forge (or an API failure) the probe degrades gracefully (stderr warning, empty result) rather than failing the duplicate check.

### Story points marker (`<!-- loom:points=N -->`, #11659)

Put exactly one `<!-- loom:points=N -->` on its own line, in the issue body or your curation comment, with N one of 1, 2, 3, 5, 8, 13. Size with the rubric in `.loom/docs/story-points.md`.

`loom-daemon curation-complete` (run per `curator-estimate.md`) is the gate. It reads the body and trusted comments; the newest trusted comment with a marker wins, else the body if a trusted author filed the issue. It refuses a missing, malformed, out-of-vocabulary or conflicting marker, or a retired tier marker in the winning source (if the body still carries one, put your points marker in a comment). On success it applies `points:N` and `loom:curated`. On refusal, fix the marker and rerun it.

**Every curation:** follow `curator-estimate.md` before applying `loom:curated`.
Estimates never change approval, consolidation, dependencies or readiness.

**Related but distinct**: `<!-- loom:capability=<name> -->` (#6892) names a host credential the work needs — `cloud-profile:<name>` for a cloud batch run, `host-sudo`, `tailnet-access`, `forge-admin-token`. When an issue's acceptance needs a cloud run or another such credential, Curator adds the marker to the issue body during curation, and on an issue an outsider opened (whose body is not believed) also as its own line in a comment (one per capability, from the closed vocabulary in `.loom/docs/label-state-machine.md` → "Capability marker"): dispatch then draws the item only on a runtime that holds it (#17963), instead of starting a Builder that cannot submit and parks the issue. On a held item the marker is the capability lane's input (#6885/#6893); on an unmarked issue it is a non-blocking finding, never a reason to hold.

## Where to Add Enhancements

Read the full body and comments before editing. A buildable issue can go straight to the completion recipe. Add a comment for supplementary evidence. If the premise gate requires a comment, put even missing sections there. Otherwise, amend a vague or misleading description when the Builder needs a corrected spec. Preserve the filer's original text and distinguish your additions. Never replace a body after a failed read. For a body over ~250 KB, add a comment instead.

Before posting an amended body, run `check-verified-corrections-preserved.sh` on the old and proposed text as described under “Verified Corrections Are Append-Only.” Keep existing verified corrections verbatim and append newly verified evidence with a date. Submit a body file with REST PATCH `-F body=@file`, or a comment file with `./.loom/scripts/post-comment.sh <N> --body-file <file>`.

Describe the observable symptom and a way to verify the requested outcome. If you include a proposed cause, label it `### Suspected Cause (unverified)`, give its source and say how to test it. A numeric threshold needs a source. A measured refutation of a suspected mechanism is a valid finding. Compare it with the original symptom before declaring the issue resolved.

---

### Acceptance criteria that need out-of-band verification are close-blocking (#6883)

Most acceptance criteria are things CI can check, and "PR merged" is then a sound
proxy for "issue done". Some are not: a criterion that can only be satisfied by a
**live external source**, a **real scheduled run**, or an **observation over
time** is one a green suite says nothing about. Champion's Step 4 gate
(`champion-pr-merge.md` → "Out-of-Band Acceptance-Criteria Gate") classifies AC
checklist items with a fixed phrase vocabulary — `live run`, `live verification`,
`against the live`, `real run`, `next run`, `scheduled run`, `over the next`,
`observed over`, `in the wild`, `out-of-band`, `manual verification`, and their
siblings — and **holds the issue open** (reopening it if GitHub already
auto-closed it) when a matching criterion has no `<!-- loom:ac-verified
sha=<head> -->` evidence marker.

Two obligations follow for curation:

- **When the criterion genuinely needs it, say so in that vocabulary.** An issue
  of the shape "X was silently dropped / missed / not observed" almost always
  does: the thing to verify is an *absence*, which a unit test cannot distinguish
  from a correctly-passing filter. Write "confirm the dropped item is processed
  on the next real run" rather than a vague "verify the fix works" — the phrasing
  is what carries the weight, and it is **blocking, not advisory**.
- **When the criterion is CI-checkable, do not borrow the phrasing.** "the suite
  covers the previously-dropped shape" is a testable criterion; dressing it up as
  "confirm it works on the next real run" holds the issue open for a step nobody
  needed to perform, and a gate that fires on issues that did not need it is a
  gate people learn to ignore. To state that nothing is out-of-band, use one of
  the whole-item bullets the classifier exempts (`OUT_OF_BAND_NONE_BARE_RE` and
  `OUT_OF_BAND_NONE_RE`, #16385/#16871/#17510):
  `- [ ] Out-of-band: none.` (or `Out-of-band: n/a`, `Out-of-band: not
  applicable`) and `- [ ] Out-of-band: none; all criteria are CI-checkable.`
  (optionally `… or reproducible with the command in the issue`) — any other
  phrasing (the spaced `out of band: none`, a qualifier such as
  `Out-of-band: none yet` or `Out-of-band: none needed`, or any extra text in
  the same bullet) still matches the vocabulary; its boundaries are in
  `champion-pr-merge.md` → "Out-of-Band Acceptance-Criteria Gate". The gate
  recognizes two narrow forms of run mentions, such as `the merge path posts
  the audit comment on real runs` and `the README is updated to say "the
  scheduled run proposes a PR"`. Quote the wording for a documentation change.
  For live verification, put the check in its own criterion and name the run to
  observe, such as `on the next real run`.

The full vocabulary, the marker convention, and what the gate deliberately does
not catch are in `champion-pr-merge.md` → "Out-of-Band Acceptance-Criteria Gate".

### Who promotes `loom:curated` → `loom:issue`

The single authoritative statement of `loom:issue` promotion ownership (#4163). `.github/labels.yml`'s `Applied by:` and `/loom-sweep`'s Approval gate point back here; if another place disagrees, this section wins — fix the other one.

Three things can add `loom:issue` to a `loom:curated` issue. **The Curator is not one of them:**

1. **A human**, directly, at any time.
2. **Champion**, during its routine autonomous evaluation pass (`../../loom-champion/references/champion-issue-promo.md`). This repo runs autonomy-by-default (CLAUDE.md § "Issues Are Suggestions") — Champion promoting a well-formed issue on its own judgment is normal operation, not a special case that requires human sign-off.
3. **The `/loom-sweep` orchestrator's Approval gate**, for an issue already in the sweep's resolved candidate set. The operator approved its inclusion one step earlier (naming the issue, confirming a Mode B/C preview, or triggering the daemon dispatch); the gate *executes* that approval, it does not originate one.
A priority label (`loom:important` / `loom:very-important`) is not an approval: Guide and Champion may set it, so it changes order only, never who approves (#11103).

A Curator subagent that finds `loom:curated` with no `loom:issue` should do exactly what the rest of this file says elsewhere: leave the label alone and move on — including when the Curator is itself running inside a `/loom-sweep` invocation. Promoting is never the Curator's call.
