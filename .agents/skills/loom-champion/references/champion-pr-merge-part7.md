<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 7 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

## Held-PR Health Pass (#6720)

**A merge-risk hold governs *merging*. It does not suspend *health reporting*.**
Before #6720 the sticky-hold bail-out skipped the `mergeable`, `recency` and `ci-green` criteria on a held PR,
and `recency`'s stale route is the only path from `loom:pr` to Doctor (held: only if
`HELD_CI_FAILING=true`, #6852): 20 of 21 held
PRs sat `CONFLICTING` with Doctor's queue empty (2026-08-22).

### When this pass runs

Whenever `MERGE_BLOCKED_BY_HOLD=true` — set by the `merge-risk` criterion on **either** hold
outcome:

- the **sticky** hold (`PRIOR_HOLD=true`, no `RELEASE_REASON`), and
- a **fresh** hold posted this tick (any red axis, or "unsure on any axis").

Both block the merge identically, so both get the health pass identically. Do
not implement this for the sticky case only — a first-tick hold rots exactly the
same way.

### What runs, and what does not

| Criterion | Under a hold | Why |
|---|---|---|
| `judge-approval` | Already ran (it gates entry to `merge-risk`) | — |
| `merge-risk` | **Held** — this is the block | The hold itself |
| `critical-files` | **Skipped** | Pure merge gate: it has no remedy and no routing consequence, so evaluating it under a hold would only burn a paginated file read |
| `mergeable` | **Runs** | Mechanical state with a remedy (rebase); must be surfaced |
| `ci-green` | **Runs** | Mechanical state; a held PR whose CI broke underneath it must not do so silently — and it is also the signal `recency` reads to tell a **hold-only** stale PR from a **hold-plus-feedback** one (#6852) |
| `recency` | **Runs** | Mechanical state with a remedy (route to Doctor) — but ONLY when the PR also carries genuine unresolved feedback (`HELD_CI_FAILING=true`, set by `ci-green`). A stale PR whose *only* blocker is the hold itself is left in place, not routed (#6852) |
| Step 2 / Step 3 (pre-merge comment + merge) | **Skipped** | The PR is not merging this pass |

Evaluate `mergeable`, then `ci-green`, then `recency` — in that order. #6852 reorders `recency` and `ci-green` from
their original #6720 sequence: the conflict diagnosis lands first, then CI
status is known, so the routing decision at `recency` can tell a hold-only stale PR
from a hold-plus-feedback one before it acts on either.

### `mergeable` under a hold — surface the conflict, idempotently

```bash
PR_NUMBER=<number>
# The same "0. PR facts" value the mergeable criterion already read.
CHAMPION_KEY=$(git rev-parse --path-format=absolute --git-common-dir | sha256sum | cut -c1-12)
MERGEABLE=$(jq -r '.mergeable' "/tmp/loom-champion/$CHAMPION_KEY/facts-pr-$PR_NUMBER.json")

if [ "$MERGEABLE" = "CONFLICTING" ] && [ "${MERGE_BLOCKED_BY_HOLD:-false}" = true ]; then
  CONFLICT_MARKER="<!-- champion:held-pr-conflict-notice -->"
  # Idempotency guard — same discipline as the hold / stale-PR / verdict-janitor
  # notices: one comment per conflict episode, not one per 10-minute tick.
  # `startswith`, not a bare substring match (#5371): a later comment quoting
  # this marker in prose must never suppress the real notice.
  # Cached ("$GH_READ") — a marker grep only answers "did I already post this?".
  if [ "$("$GH_READ" pr view "$PR_NUMBER" --json comments --jq "[.comments[].body] | any(startswith(\"$CONFLICT_MARKER\"))")" = "true" ]; then
    echo "Held-PR conflict notice already posted for #$PR_NUMBER — skipping"
  else
    ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$CONFLICT_MARKER
**Champion: Held PR Has Drifted Into Conflict**

This PR is on a merge-risk hold (see the \`champion:merge-risk-hold\` notice above) **and** \`main\` has since moved: \`mergeable\` now reads \`CONFLICTING\`.

The hold is unchanged and still governs the merge — this notice reports *health*, not permission. It is posted so the conflict is visible without anyone enumerating \`mergeable\` by hand.

**What happens next, without any human action:**
- The hold keeps binding; Champion will not auto-merge a conflicted PR either way (the mergeable criterion).
- The PR waits on the hold; it goes to Doctor (\`loom:changes-requested\`, hold kept) only if CI also fails (#6852).

**What a human can do now**, if this should not keep waiting:
- Rebase it yourself, or
- Clear the hold (start a comment with \`clear the hold — <why>\`) and let the normal conflict/Doctor flow take over.

---
*Automated by Champion role*"
    "$GH_READ" --clear-cache   # your own write must not be masked by your own cache
    echo "Posted held-PR conflict notice on #$PR_NUMBER"
  fi
fi
```

**Why a notice and not an immediate route to Doctor.** Doctor's *Priority 1*
queue is exactly "`loom:pr` + `CONFLICTING`", and it excludes every park —
`loom:blocked` (the hold's label since #11861) included, as `loom:operator` was
before (#5978) — so autonomous Finding Work never rebases and force-pushes a
held PR. That exclusion is correct and this section does **not** reverse it: a
held+conflicting PR is *surfaced* here, and only becomes Doctor's work through
the recency route below (only if `HELD_CI_FAILING=true`, #6852), which lands it
on `loom:changes-requested` (Doctor's
*Priority 2* queue, which serves `loom:changes-requested` + `loom:blocked` with
a standing trusted Champion hold marker, #11861).
Conflict alone is a report; conflict plus staleness is a route.

### `ci-green` under a hold — report a broken build, and flag genuine feedback (#6852)

Run the `ci-green` criterion here (ahead of `recency` — see the reordered table above) and capture
its outcome in `HELD_CI_FAILING`, which `recency` below reads to decide whether this is
a **hold-only** stale PR (suspend the route) or a **hold-plus-feedback** one
(route unchanged from #6720):

```bash
PR_NUMBER=<number>
read_ci_checks "$PR_NUMBER"   # from the ci-green criterion's own Verification command

if [ "$NO_CHECKS" = "true" ] || [ "$NO_CHECKS" = "unknown" ]; then
  # No checks configured, or an ambiguous/still-pending read: neither is a
  # CONFIRMED genuine failure. Treating "unknown" as feedback would recreate
  # the treadmill via a different signal — a transient forge blip or a still-
  # running check must not by itself force a rebase-to-Doctor route.
  HELD_CI_FAILING=false
else
  FAILING_CHECKS=$(printf '%s\n' "$CHECKS" | jq -r '.[] | select(.bucket == "fail" or .bucket == "cancel") | .name')
  if [ -n "$FAILING_CHECKS" ]; then
    HELD_CI_FAILING=true
  else
    HELD_CI_FAILING=false
  fi
fi
```

If `HELD_CI_FAILING=true` (failing/cancelled checks on a held PR), post the
ordinary rejection comment from "PR Rejection Workflow → Rejection Comment"
with `CRITERION_KEY="ci-status"`. That path's `REASON_KEY` is already the sorted
list of failing check names, so it comments once per distinct failure and stays
silent across ticks while the failure is unchanged (#4818). Change no labels
here: a broken build on a held PR is a report, and the hold plus the `ci-green` criterion
both already prevent the merge.

`SKIP` outcomes (pending checks, or the ambiguous-empty-read fail-closed of
#6211) produce **no** comment on this path — they are transient by construction
and resolve themselves, and (per the block above) they do **not** count as
`HELD_CI_FAILING=true` either.

### `recency` under a hold — route to Doctor only when there is ALSO genuine feedback (#6852)

Run the recency check exactly as the `recency` criterion specifies. On failure, the route
depends on `HELD_CI_FAILING` from `ci-green` above:

- **Hold-plus-feedback** (`HELD_CI_FAILING=true`): this PR is stale AND carries
  a real, unrelated problem. Use the **"Stale PR (recency check failed),
  hold-plus-feedback or unheld"** block in "PR Rejection Workflow" below — it is
  hold-aware and keys off `MERGE_BLOCKED_BY_HOLD`, and it reuses this same run's `$LAST_ACTIVITY` as
  the notice marker's per-episode key (#6860), and its behavior is byte-for-byte
  what #6720 shipped: route to Doctor, keep the hold.
- **Hold-only** (`HELD_CI_FAILING=false`, or unset because `ci-green` never ran a fresh
  read this pass): this PR's *only* blocker is the standing hold itself — no
  failing check, no other red safety criterion. Routing it to Doctor buys
  nothing: `main` will keep moving faster than the human merge decision
  resolves, so the PR would simply go conflicting and stale again next round —
  the "rebase treadmill" (#6848/#6852). Use the **"Hold-only Stale PR —
  suspend the route"** block in "PR Rejection Workflow" below instead: it
  reports the state once per episode and changes **no label at all**.

Two invariants apply on **both** branches, both load-bearing:

1. **The `<!-- champion:merge-risk-hold -->` marker is preserved.** Never delete,
   edit, or minimize the hold comment on either path. The marker is what makes
   `PRIOR_HOLD=true` on the tick *after* the hold is eventually released or
   Doctor's rebase returns the PR to the merge queue — which in turn is what
   makes Step 2's reversal comment **mandatory** if the PR ever does merge.
   Clearing it would launder a held PR into a never-held one and re-open the
   exact silent-reversal hole #4742 closed. (Doctor's push is a legitimate
   release signal under "Sticky holds" path (c) — the diff genuinely moved, so
   the axes get re-judged. That is re-judgment, not laundering: if blast radius
   is still red the PR is simply re-held, and the idempotency guard keeps that
   silent. What must never happen is the *marker* disappearing.) On the
   hold-only branch this is automatic: nothing on that branch ever touches the
   marker.
2. **`loom:blocked` stays on** — see the decision below.

### `loom:blocked` on the held-and-stale route: KEEP it (#11861)

The route never removes `loom:blocked`, so the PR is never a plain approval
while the hold stands and `merge-pr.sh` refuses it throughout. Doctor and then
Judge still reach it: `pr-queue` serves `loom:changes-requested` (Doctor) and
then `loom:review-requested` (Judge) beside `loom:blocked` when a trusted
Champion hold marker stands. Judge's re-approval restores `loom:pr` +
`loom:blocked`, the janitor exception, and the precheck re-judges the hold
(the push is release (c)). Only a human removes the label.

### What this pass must never do

- **Never merge.** `MERGE_BLOCKED_BY_HOLD=true` means Steps 2 and 3 do not run,
  full stop. Nothing in this section is a release signal.
- **Never clear the hold.** The four release signals in "Sticky holds" are the
  only ones there are, and Champion cannot release its own hold.
- **Never remove or rewrite the hold comment.**
- **Never re-post the hold notice.** The hold-notice idempotency guard still
  governs; this pass adds its own separately-keyed markers precisely so it does
  not collide with it.

---
