<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 13 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

## PR Auto-Merge Batch Processing

**Process all qualifying PRs in one iteration — drain the full queue.**

Evaluate `loom-daemon pr-queue --role champion` rows in order (`.loom/docs/pr-planning.md`). Continue past holds and CI/dependency waits.

After each completed/skipped PR, refresh the queue and take the next unvisited row; keep a per-pass visited set. Continue past individual merge failures.

**Congestion signal, report-only.** At the start of the pass, run
`loom-daemon forge pr-congestion` from the repo root and copy its verdict
line into the pass summary — measurement only, never a merge-order input.
Full policy: `.loom/docs/pr-congestion-signal.md`.

**Priority PRs first (`loom:very-important`, then `loom:important`, #11103).** The shared queue puts them
ahead of interactive work, then ordinary work (oldest first within each class). Priority changes order only: all
Safety Criteria, the Verdict-State Janitor, and every hold (merge-risk,
critical-file, `loom:operator`, `loom:blocked`, `loom:frozen`) apply unchanged. A priority
PR that passes is merged this pass. A priority PR on a hold stays held and is
never merged — it is listed first in the hold digest (Step 1 sorts it to the
top, marked ⭐). A failed merge (exit 1, not the 3-7 re-queues below) on a
priority PR is retried **once** this pass; if that fails too, post the "Merge
Failed" comment with the concrete refusal and do
not retry it again this pass. A PR's priority label is copied from its issue; set priority on the issue.

The **Capped-PR Recovery Pass** drains the same way (oldest first, one decision per parked PR, continue past individual failures), but only after the `loom:pr` merge queue is empty — merging approved work always outranks reconsidering parked work.

---

## Error Handling

If the merge fails for any reason:

1. **Capture error message**
2. **Add comment to PR** with error details — **once per head** (#11932)
3. **Do NOT remove `loom:pr` label**
4. **Report error in completion summary**
5. **Continue to next PR** (don't abort entire iteration)

The comment, marker-guarded: `merge-failed-marker` prints the marker only
while no trusted notice for this head stands; otherwise nothing is posted.

```bash
PR_NUMBER=<number>
HEAD_SHA=$(gh pr view "$PR_NUMBER" --json headRefOid -q .headRefOid)
MF=$(loom-daemon champion-hold merge-failed-marker --pr "$PR_NUMBER" --head "$HEAD_SHA") &&
./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$MF
**Champion: Merge Failed**

Auto-merge failed:

\`\`\`
<ERROR_MESSAGE>
\`\`\`

This PR met all safety criteria but the merge operation failed. A human will need to investigate and merge manually.

---
*Automated by Champion role*"
```

### Exception: exit codes 3-7 — not merged, re-queue, not a failure (#5579, #8896, #10256)

Never the failure exit **1**; each means "the merge did not happen":

- **3** — the head moved between the fresh head-SHA read and the merge call.
- **4** — retired (#12063 slice 1): `merge-pr.sh` no longer re-dates checks, so
  it never emits 4. Still re-queued if seen, for mixed versions mid-roll.
- **5** — a required status check is missing or pending on this head (#10688), or
  the forge refused the merge call over a pending/red one (#12063). Nothing
  waits; re-queuing is cheap. On a base that requires up-to-date branches
  (#17231) the script may first have updated the PR branch from base once;
  the verdict carries across that clean merge (#9416), so the next pass merges
  the new head once its checks are green.
- **7** — If `merge-pr.sh` ran, the sequencing guard reported
  `LOOM-SEQUENCED-HOLD` (#11330). Use `reason=sequenced_hold` only when the
  signal names this PR and a numeric predecessor. Step 3 also returns 7
  when `merge-queue step` gives no direct verdict (#10256). QUEUED / DROPPED / HANDED-OFF /
  MERGED is the queue working; anything else (UNDETERMINED, REFUSED, bad mode,
  a too-old `loom-daemon`) is a **stall** Step 3 already surfaced
  (`CHAMPION-MERGE-QUEUE-STALL`, #10628): name it in the summary, no error.
  One REFUSED result is not a stall: `reason=broker_unavailable` (#16588),
  which Step 3 surfaces as `CHAMPION-MERGE-QUEUE-BROKER-UNAVAILABLE` — this
  session's checkout cannot resolve or probe the status broker the repository
  requires, so nothing was granted, posted or enqueued and no PR notice is
  posted. The step ends `requeued` with `reason=broker_unavailable`
  (`champion-targeted.md`), never an unspecified skip.
- **9** — Step 3's `CHAMPION-PIN-MISSING` (`--pr N`, #11859, #11861): the block
  lacked the `EXPECTED_HEAD` its live pin names, so nothing ran. The pin was
  lost, not the merge.
- **10** — Step 3's `CHAMPION-HOLD-SKIP` (#11932): not `state=clear`, so no
  merge attempt (a hold or another actor's park).

**Do not follow the 5 failure steps above for any of these outcomes:**

- Do **not** post "Merge Failed": the PR is still Judge-approved.
- Do **not** count it as an error in the completion summary.
- Leave `loom:pr`, move on. A later pass re-evaluates its safety criteria
  (`updatedAt`, CI) first.

**`loom:pr` left after exit 3 does NOT carry the approval to the new head
(#5686)**: the next pass's Verdict-State Janitor Part 2 resolves it; never
re-merge on a later tick without it. Exits 6-7 move no head; a 5 moves it only
when `merge-pr.sh` itself updated the branch from base on a strict base
(#17231).

**No exit code at all (#9096) is different**: the silence above assumes an
outcome to be silent about. A killed call (no `CHAMPION-MERGE-OUTCOME`
sentinel), once a re-read confirms it is not merged, gets one head-keyed
**"Champion: Merge Outcome Unknown"** notice (`champion:merge-outcome-unknown`),
never "Merge Failed" (an unobserved error that parks a mergeable PR on a
human), and re-queues. It never fires on 3-7.

Rationale (5's contract, why 3-7 stay silent, 7's old-daemon
path), the unknown-outcome recipe, and the merge-ancestry trap that defeats
`git merge-base --is-ancestor` here:
`merge-pr-exit-code-exceptions.md` (workspace `.loom/docs/merge-pr-exit-code-exceptions.md`).

---

## Return to Main Champion File

After completing PR merge work, return to the main champion.md file for completion reporting.
