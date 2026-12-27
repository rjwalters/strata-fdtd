<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 12 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

## PR Rejection Workflow

If ANY safety criterion fails, do NOT merge. How the failure is handled depends on whether it is **transient** (clears on its own or on the next push — pending CI, conflicts being resolved, `UNKNOWN` mergeability), **terminal** (the PR has gone stale and cannot clear without a rebase), a **merge-risk hold** (the `merge-risk` criterion judged the PR to need a human merge), or a **critical-file hold** (the `critical-files` criterion matched a critical-file pattern).

**Merge-risk holds** keep `loom:pr` like a transient failure, but comment **once** behind the `<!-- champion:merge-risk-hold -->` idempotency marker because the condition does not clear on its own, and additionally carry `loom:blocked` with a reason-only park record (#11861; `loom:operator` before, #5502), added alongside the marker and removed alongside its reversal. Beside `loom:pr` with the marker it is the one allowed approval + park pair, which `pr-queue --role champion` keeps serving so the hold is re-evaluated (see workspace `.loom/docs/label-state-machine.md`). Unlike a transient failure, the hold is **sticky**: later ticks re-check it against the release conditions (`loom:auto-merge-ok`, an explicit operator clearing comment, a new push, a new Judge review) rather than re-deriving it from a fresh axis read, and any merge that reverses one carries a mandatory reversal comment (#4742). The exact commands live with the criterion itself — see "Safety Criteria → 2. Merge-Risk Judgment → Sticky holds / Hold behavior"; do not duplicate them here.

**Critical-file holds** work the same way (#6879): a FAIL keeps `loom:pr`, comments once behind `<!-- champion:critical-file-hold -->` (distinct from `champion:merge-risk-hold`), and carries `loom:blocked` with a reason-only park record (#11861). No sticky-hold precheck (the file-pattern match is deterministic); it releases when the diff leaves every critical-file pattern, or (#9016) the operator hand-removes `loom:blocked` at the held head — durable, which is what lets the `merge-pr.sh` human-merge path pass the #8112 guard. `loom:auto-merge-ok` does **not** release it (the `merge-risk` criterion only). Commands: [`champion-critical-file-hold.md`](./champion-critical-file-hold.md); do not duplicate them here.

### Transient failures — keep `loom:pr`, retry next tick

Add a comment explaining why, and **keep the `loom:pr` label** so the PR is re-evaluated on the next Champion tick once the blocking condition clears.

**Idempotency guard (mirrors the stale-PR pattern above, #4586; keyed on a stable
identity rather than freeform prose, #4818).** A static failing criterion (e.g. a
size check that cannot pass without a new push) is guaranteed to fail identically on
every re-evaluation, and closely-spaced Champion ticks (cron + daemon role runner, or
a busy period with multiple ticks in flight) can hit the same PR several times before
the condition changes — left unguarded, this reposts a near-identical rejection
comment on every single tick (8 duplicates in 5 minutes was observed on PR #4540, all
citing the identical static size-check failure). An earlier version of this guard
(#4586/#4754) compared the freeform `$REASON` sentence verbatim against the most
recently posted comment — but `$REASON` is composed fresh by the LLM on every tick,
so its wording drifts even when the underlying failure hasn't changed at all (PR
#4796 collected 4 differently-worded "CI check X is failing" comments in 42 minutes,
all for the same never-changing check — see #4818). Key the marker on a **stable
identity** instead: the failing criterion (`$CRITERION_KEY`) *plus* a deterministic
`$REASON_KEY` built mechanically from the failure data — never freeform prose — so
near-duplicate wording for the *same* underlying failure is recognized and
suppressed, while a genuinely different failure (a different check name, a different
set of missing labels, …) produces a fresh comment. **Known limitation:** the guard
only compares against the single most-recently-posted marker for the criterion, so
it cannot represent "this criterion passed at some intervening tick" (a passing tick
posts no marker) — if the identical `$REASON_KEY` reappears after clearing and
re-failing, it is still treated as a duplicate and the comment is suppressed. This
is accepted: it under-notifies on a re-flapped check rather than spamming, and
doesn't affect merge/safety decisions (#4835):

- **ci-status**: the sorted, comma-joined list of currently failing/cancelled check
  names (`echo "$FAILING_CHECKS" | sort | paste -sd, -`) — not the prose sentence
  describing them.
- **label-check**: the sorted, comma-joined list of missing/conflicting label names.
- **size-check / merge-conflict**: nothing about these failures varies tick to tick
  (the whole PR is over the line, or has a conflict) — use `$CRITERION_KEY` itself as
  `$REASON_KEY`.

```bash
PR_NUMBER=<number>
# Slug for the criterion that failed: label-check | size-check | merge-conflict
# | ci-status. (Recency-check failures use the dedicated Stale PR path below,
# and critical-file failures use their own durable-hold path in Safety
# Criteria → critical-files — see "Critical-file holds" above — neither uses this one.)
CRITERION_KEY="<CRITERION_SLUG>"
# Deterministic identity of THIS failure, built mechanically from the check/label/file
# data above (see the per-criterion list) — never the freeform prose sentence. Must
# not contain a newline or "-->".
REASON_KEY="<STABLE_IDENTITY>"
REJECT_MARKER="<!-- champion:reject:$CRITERION_KEY:$REASON_KEY -->"
REASON="<SPECIFIC_REASON>"  # human-readable prose for the comment body — free to vary
                            # tick to tick; no longer load-bearing for dedup

# Idempotency guard: find the most recently posted rejection comment for this
# criterion (any REASON_KEY) and compare its marker line, verbatim, against the
# marker for the CURRENT failure. Skip re-commenting only when the identity is
# unchanged. A different REASON_KEY (a different failing check, a different missing
# label, …) always gets a fresh comment. Known limitation: because this only looks
# at the single most-recently-posted marker, a REASON_KEY that reappears after the
# criterion cleared (passed) and then failed again with the same identity is
# indistinguishable from "never cleared" and is still suppressed as a duplicate
# (#4835) — acceptable since it under-notifies rather than spams and doesn't affect
# merge/safety decisions.
LAST_MARKER=$(gh pr view "$PR_NUMBER" --json comments --jq '.comments' \
  | jq -r --arg prefix "<!-- champion:reject:$CRITERION_KEY:" \
  '[.[] | select(.body | startswith($prefix))] | last | .body // "" | split("\n")[0]')

if [ "$LAST_MARKER" = "$REJECT_MARKER" ]; then
  echo "Rejection identity for $CRITERION_KEY unchanged since last comment on #$PR_NUMBER — skipping duplicate comment"
else
  ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$REJECT_MARKER
**Champion: Cannot Auto-Merge**

Cannot auto-merge:

- <CRITERION_NAME>: $REASON

**Next steps:**
- <SPECIFIC_ACTION_1>
- <SPECIFIC_ACTION_2>

Keeping \`loom:pr\` label. Champion will retry on the next tick once the blocking condition clears.

---
*Automated by Champion role*"
  echo "Posted rejection comment for $CRITERION_KEY on #$PR_NUMBER"
fi
```

**Do NOT remove the `loom:pr` label for transient failures** — the next tick retries automatically. This guard only gates the *comment*, never the retry itself — a still-failing PR is still re-evaluated (and, once the condition clears, still eligible to merge) on every tick; only the redundant comment is suppressed.

### Stale PR (recency check failed), hold-plus-feedback or unheld — comment once, route to Doctor

A stale PR (>24h) will never clear on its own, and under the 10-minute cron a bare "keep the label + comment" loop would re-comment on the same PR **every tick forever**. Instead, **comment once (idempotently)** and **swap `loom:pr` → `loom:changes-requested`** so the PR leaves the auto-merge queue and is picked up by Doctor for a rebase/refresh. This is the single, authoritative stale-PR policy — `champion-reference.md` Edge Case 5 defers to it.

**This path fires from a held state too (#6720)** — it is reached from the
Held-PR Health Pass as well as from an ordinary `recency` criterion failure, and it is
the *only* automated route from `loom:pr` to Doctor. Gating it behind a hold is
what produced the 20-of-21-conflicting pile. The block below is hold-aware in
one place, keyed on `MERGE_BLOCKED_BY_HOLD`: the notice text. **The
`champion:merge-risk-hold` marker comment, the park record and `loom:blocked`
are never touched on either variant** — the hold must survive the round-trip
(#11861).

**Not reached for a hold-only stale PR (#6852).** When `MERGE_BLOCKED_BY_HOLD=true`
and `HELD_CI_FAILING` (set by the Held-PR Health Pass's `ci-green` step, above) is not
`true`, use the **"Hold-only Stale PR — suspend the route"** block below
instead — this block is for the unheld path (unchanged from #5802) and the
held-**plus-feedback** path (unchanged from #6720):

```bash
PR_NUMBER=<number>
# From the merge-risk criterion (sticky precheck or a fresh hold posted this pass); false
# / unset on the ordinary unheld path.
HELD="${MERGE_BLOCKED_BY_HOLD:-false}"
# From the Held-PR Health Pass's ci-green step (only meaningful when HELD=true).
CI_FAILING="${HELD_CI_FAILING:-false}"

# Guard, defense-in-depth (#6852): this block must never run the swap below
# for a hold-only stale PR — that PR belongs to the "Hold-only Stale PR" block
# instead. This should be unreachable if the routing decision in the Held-PR
# Health Pass's recency section was followed, but fail closed rather than silently
# routing a hold-only PR if it is ever reached anyway.
if [ "$HELD" = true ] && [ "$CI_FAILING" != true ]; then
  echo "PR #$PR_NUMBER is hold-only stale — use 'Hold-only Stale PR' below, not this block" >&2
  return 0 2>/dev/null || exit 0
fi

# Episode key: $LAST_ACTIVITY, the same value the recency criterion's recency check
# (above) just computed to decide this PR is stale in the first place —
# mirrors the reject/park markers' own per-episode keying
# ($CRITERION_KEY:$REASON_KEY and $LATEST_REJECTION_ID above), neither of
# which this marker had (#6860). A staleness *episode* ends only when
# something REAL happens — a new commit, or a comment from anyone/anything
# other than Champion (#6843/#6844's own definition of "real activity") —
# which is exactly what should reopen eligibility for a fresh notice if the
# PR then goes stale again. This is safe from self-triggering: #6843/#6844
# already made LAST_ACTIVITY exclude Champion's own comments (matched via
# `champion:|Automated by Champion role`) and Loom's machine-written PR-lease
# records (`loom:pr-lease`, `-yield`, `-renewed`, `-released`; #13921), and
# the notice posted below is itself a Champion comment, so posting it does
# NOT advance LAST_ACTIVITY and does not fabricate a "new" episode on the
# very next tick.
STALE_MARKER="<!-- champion:stale-pr-notice:$LAST_ACTIVITY -->"

if [ "$HELD" = true ]; then
  STALE_HOLD_NOTE="

**This PR is on a merge-risk hold, and the hold is preserved.** Routing it to Doctor addresses staleness only — it is not a release signal and does not clear the hold. The \`champion:merge-risk-hold\` marker stays on this PR, so if a later tick merges it, Champion must still post the mandatory hold-reversal comment naming what changed (#4742). Rebasing a held PR does not make it an unheld one.

\`loom:blocked\` stays on, so this PR cannot be merged while the hold stands; Doctor works it by the hold marker, and a human releases the hold by removing the label (#11861)."
else
  STALE_HOLD_NOTE=""
fi

# Idempotency guard: only comment + relabel once PER EPISODE (same
# LAST_ACTIVITY). If a prior tick already posted the stale notice for THIS
# EXACT LAST_ACTIVITY value, do nothing (prevents per-tick comment spam
# within one still-stale episode). A notice posted for an OLDER
# LAST_ACTIVITY — a past episode that later cycled back through Doctor ->
# Judge with real new activity and has now gone stale again — does NOT match
# and must produce a fresh notice (#6860); marker-existence alone (ever, any
# episode) is not the right test.
# Cached ("$GH_READ") — idempotency-marker grep.
# `startswith`, not a bare substring match — a later comment discussing or
# quoting this marker must never be mistaken for the notice's own comment
# and wrongly suppress the real post (#5371).
if [ "$("$GH_READ" pr view "$PR_NUMBER" --json comments --jq "[.comments[].body] | any(startswith(\"$STALE_MARKER\"))")" = "true" ]; then
  echo "Stale-PR notice already posted for #$PR_NUMBER for this episode (last activity $LAST_ACTIVITY) — skipping"
else
  ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$STALE_MARKER
**Champion: PR Is Stale**

Not updated within the recency window (24h) — routed out of the auto-merge queue for a rebase/refresh.

**Next steps:**
- Rebase onto the latest \`main\` and resolve any drift
- Re-request Judge review to return it to the auto-merge queue
$STALE_HOLD_NOTE

---
*Automated by Champion role*"
  # Route to Doctor: leave the auto-merge queue. Identical on both variants —
  # the hold changes what the PR carries, never whether it gets routed. A held
  # PR keeps loom:blocked (#11861): Doctor works it by its trusted marker.
  gh pr edit "$PR_NUMBER" --remove-label "loom:pr" --add-label "loom:changes-requested"
  echo "Routed stale PR #$PR_NUMBER to Doctor (loom:pr → loom:changes-requested)"
fi
```

**Never delete or edit the `champion:merge-risk-hold` comment here** (or
anywhere else). Preserving the marker is what keeps `PRIOR_HOLD=true` on the
tick after Doctor's rebase returns the PR to the merge queue, which is what
makes Step 2's hold-reversal comment mandatory if it ever merges. A rebase is a
legitimate release *signal* — the axes get re-judged against a diff that
genuinely moved — but it must never erase the *record* that a hold existed.

### Hold-only Stale PR — suspend the route, report once (#6852)

Reached only when `MERGE_BLOCKED_BY_HOLD=true` and `HELD_CI_FAILING` is not
`true` (see the Held-PR Health Pass's `recency` section, above): this PR's *only*
blocker is the standing hold itself — it went stale purely because `main` moved
faster than the pending human merge decision, not because of any problem the PR
itself has. Routing it to Doctor would not resolve anything the hold isn't
already the resolution for, and `main` would keep moving in the meantime — the
"rebase treadmill" (#6848/#6852). So **this block changes no label at all**:
`loom:pr` stays, `loom:blocked` stays (never touched, so trivially preserved),
and the `champion:merge-risk-hold` marker stays (also never touched). The PR
remains fully visible — it is still counted by the Held-PR Census below, like a
PR that did route to Doctor (counted there by its marker).

```bash
PR_NUMBER=<number>
SUSPEND_MARKER="<!-- champion:held-stale-suspended -->"

# Idempotency guard — same discipline as every other notice on this path: one
# comment per suspended episode, not one per 10-minute tick. `startswith`, not
# a bare substring match (#5371).
# Cached ("$GH_READ") — a marker grep only answers "did I already post this?".
if [ "$("$GH_READ" pr view "$PR_NUMBER" --json comments --jq "[.comments[].body] | any(startswith(\"$SUSPEND_MARKER\"))")" = "true" ]; then
  echo "Hold-only stale suspension notice already posted for #$PR_NUMBER — skipping"
else
  ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$SUSPEND_MARKER
**Champion: Held PR Is Stale, But the Rebase Cycle Is Suspended**

This PR is on a merge-risk hold and \`main\` has moved past the recency window (24h) — but this PR carries no other blocker: CI is passing (or has no checks configured) and no other safety criterion is red. Its only outstanding blocker is the standing hold itself.

Routing a hold-only PR to Doctor for a rebase would not resolve anything the hold isn't already the resolution for: the human merge decision is still outstanding, and \`main\` will keep moving in the meantime, producing the same conflict/stale cycle again next round (the \"rebase treadmill\", #6852). So this PR is **not** being routed to Doctor this tick. It stays on \`loom:pr\`, still held, and is still counted in every Held-PR Census (\`loom:blocked\` is unaffected).

**What happens next:**
- If \`main\`'s drift ever produces a real problem on this PR — a failing required check — the next Champion pass routes it to Doctor exactly as before (#6720's hold-plus-feedback path, unchanged).
- A human can rebase it directly at any time, or clear the hold (start a comment with \`clear the hold — <why>\`) to have the axes re-judged.

---
*Automated by Champion role*"
  "$GH_READ" --clear-cache   # your own write must not be masked by your own cache
  echo "Held-only stale PR #$PR_NUMBER: suspended the automatic rebase route, kept loom:pr (#6852)"
fi
```

**Never swap labels or touch the hold marker on this path.** The whole point of
this block is that nothing routes — a hold-only PR's next state change comes
from a human (a rebase, a hold-clearing comment) or from `main`'s drift finally
producing a genuine, unrelated problem (`HELD_CI_FAILING` flips `true`), never
from this block itself.

---

## Capped-PR Recovery Pass (`loom:blocked` + `loom:changes-requested`)

**Scope**: open PRs carrying **both** `loom:blocked` and `loom:changes-requested`. This is the parked state `/loom-sweep` writes when a PR exhausts `sweep.max_doctor_cycles` (`PR #P blocked: doctor cycle exhausted after <k> Doctor→Judge round(s); human attention required`). Without this pass that state is **terminal for automation** — the work-finder skips blocked items and Mode C pre-flight skips blocked PRs — so a PR whose Doctor was making real, distinct progress is never reconsidered (issue #4574, PR #4543 incident, 2026-07-30). (Whoever applies this park should also record it as a park record — see `.loom/docs/park-record.md`.)

This pass **never merges or closes anything**. For each parked PR it makes exactly one of three decisions, each with a mandatory rationale comment: **grant one more Doctor→Judge cycle**, **keep parked**, or **recommend closing** (routed to the operator). Run it after the auto-merge queue has been drained — it is the lowest-priority Champion work.

### Step 1: Find capped PRs

`gh pr list` ANDs repeated `--label` values, so this returns exactly the parked set:

```bash
# Cached ("$GH_READ") — queue discovery; each parked PR is re-read live
# before any action is taken on it. Operator holds: champion-common.md "Hold set".
OP_HOLDS=$(loom-daemon labels list --property operator_gate --with-retired 2>/dev/null || echo loom:operator); export OP_HOLDS
"$GH_READ" pr list \
  --label "loom:blocked" \
  --label "loom:changes-requested" \
  --state open \
  --limit 500 \
  --json number,title,updatedAt,labels,comments \
  --jq '($ENV.OP_HOLDS | split("\n")) as $o | .[] | select(any(.labels[]?.name; . == "loom:frozen" or IN($o[])) | not) | "#\(.number) \(.title)"'
```

**A Champion-held PR (a standing trusted hold marker, #11861) is the
human's**: only a human releases its `loom:blocked`. If it also hit the
Doctor-cycle cap (a trusted `<!-- loom:doctor-cycle-cap -->` comment, or a
legacy `doctor cycle exhausted` line, after the hold), Doctor no longer works
it. Route it to the operator inbox once per cap episode (#11905, #17616); never remove
`loom:blocked`, never grant a cycle, skip the steps below:

```bash
REC="<!-- champion:capped-hold-recommendation -->"  # a human may remove loom:operator
# Once per cap episode, read off the trusted thread (#17616): `route` on a
# first cap, and again when Doctor was admitted since the last routing (an
# operator grant, a fresh hold notice) and the PR is capped again. The verb
# re-reads the live PR, so one released, frozen, closed or routed since
# discovery answers `ineligible`. Any other answer, an unread thread or an
# older loom-daemon writes nothing.
#
# One pass at a time (#17616): interval passes overlap, and two can read
# `route` before either writes. The PR's Champion lease covers the decision,
# both writes and the recovery: the answer is read again under it, a refused
# claim (a peer holds it, or the leases were unreadable) writes nothing, and
# the lease is released on every path. `--step` makes the claim verified: one
# whose order cannot be read back after its POST is withdrawn and refused.
WATCH="${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}"
if [ "$(loom-daemon champion-hold capped-routing --pr "$PR_NUMBER")" = route ] &&
  loom-daemon lease pr claim "$PR_NUMBER" --role champion --step champion_merge --watch-pid "$WATCH" >/dev/null; then
  ROUTING_RC=0
  if [ "$(loom-daemon champion-hold capped-routing --pr "$PR_NUMBER")" = route ]; then
    # Label first: a failed label write leaves no marker, so the next pass
    # retries. A comment that fails or is deferred (exit 75) may still have
    # landed (a lost response), so the label is never taken back blind. The
    # daemon re-reads the thread and the label's events: only `stray-operator`
    # (the fleet applied it and no routing answers this episode) takes it off,
    # so the query above selects the PR again. Any other answer, a failed read
    # included, leaves the label alone.
    gh pr edit "$PR_NUMBER" --add-label "loom:operator" &&
    { ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$REC
**Champion: Held PR at the Doctor-cycle cap**

<WHY_DOCTOR_CANNOT_FINISH_IT> A human should review it, close it, remove both \`loom:blocked\` and \`loom:operator\` to release the hold, or grant **one scoped Doctor cycle**: comment \`<!-- loom:doctor-cycle-grant head=<sha> -->\` (the PR's current head) followed by the scope, and the daemon admits exactly one Doctor pass at that head (\`label-state-machine.md\` → \"The operator's one-cycle Doctor grant\"). Removing only \`loom:operator\` clears the inbox item and releases nothing.

---
*Automated by Champion role*" || {
      case "$(loom-daemon champion-hold classify --pr "$PR_NUMBER" 2>/dev/null)" in
        *" state=stray-operator "*) gh pr edit "$PR_NUMBER" --remove-label "loom:operator" ;;
      esac
      false; }; }
    ROUTING_RC=$?
  fi
  loom-daemon lease pr release "$PR_NUMBER" --role champion --watch-pid "$WATCH" >/dev/null
  [ "$ROUTING_RC" -eq 0 ]
fi
```

**The query skips any PR with an operator hold**: it is already routed to a human. Process the rest oldest first.

**Why a held PR is routed again.** An operator's grant or a fresh hold notice
admits Doctor once more, and a blocking review then parks the PR under a new
cap record. That is a new episode and gets one routing: the grant close puts
`loom:operator` back when the consumption took it off (the receipt reads
`routing=removed`, then `routing=restored`), and this pass routes it when the
label was already off (`routing=kept`). On a re-route,
`<WHY_DOCTOR_CANNOT_FINISH_IT>` names what capped the PR this time (the
blocking review that ended the granted cycle, or the cap under the new hold).
A second cap record for the same park, and a human's removal of
`loom:operator`, never cause another routing. Neither does a second pass that
read `route` at the same moment: the block holds the PR's Champion lease from
its second read to its last write, so the later pass finds the episode routed.

**The one-cycle grant is a human's to give** (#17447). On a held capped PR the
recommendation above names it beside release and closure: an operator comments
`<!-- loom:doctor-cycle-grant head=<sha> -->` followed by the scope, and the
daemon's step engine admits exactly one scoped Doctor pass at that head,
reserving the grant under the Doctor lease and spending it when Doctor launches. Champion never writes that marker
(an automation identity's grant is not one), never removes the `loom:operator`
a grant supersedes (the consumption does), and needs no step of its own when a
grant stands: the PR is Champion's again only once the pass is over.

Two more entry guards, checked against the thread in Step 2 before any decision is made:

- **Only PRs parked by the Doctor-cycle cap are in scope.** The label pair alone is not proof. If the history shows no cap block (no `<!-- loom:doctor-cycle-cap -->` comment or `doctor cycle exhausted` line, or fewer than two Judge rejections), this PR was blocked for some other reason — keep it parked and say so.
- **A human hold is authoritative.** If a human comment holds the PR — instruction-shaped phrasing such as `hold until`, `wait until`, `defer`, `not before`, `do not start` (not a bare `hold`/`wait` substring, mirroring the sweep's explicit-hold convention) — never grant. Keep it parked, quoting the hold.

### Step 2: Read the full rejection history

```bash
PR_NUMBER=<number>
gh pr view "$PR_NUMBER" --comments
```

Read the **whole** thread (the post-mortem view is why this decision lives here, not in the sweep that parked it). Identify:

- Every Judge rejection (Judge rejections start with `❌ **Changes Requested**`), in order.
- The Doctor work between them (fix comments, pushed commits) — evidence that a previous rejection's defects were actually addressed.
- Any prior grants from this pass, marked `<!-- champion:capped-pr-grant -->`:

```bash
# How many extra cycles this pass has already granted (0 for a first-time decision).
# `startswith`, not a bare substring match — a comment that merely quotes
# this marker while discussing a grant must not be double-counted as a
# genuine grant (#5371).
PRIOR_GRANTS=$("$GH_READ" pr view "$PR_NUMBER" --json comments \
  --jq '[.comments[] | select(.body | startswith("<!-- champion:capped-pr-grant -->"))] | length')
```

The two comments the decision turns on are the **latest** Judge rejection and the **immediately preceding** one.

### Step 3: Apply the forward-progress test

This is the **same test** as the sweep's in-sweep distinct-defect exception ([Doctor-cycle cap](../../loom-sweep/references/sweep-execution-model-part2.md#doctor-cycle-cap-sweepmax_doctor_cycles-issue-3668) → "Distinct-defect exception"), applied at a different decision point: periodic, post-mortem, with the full history instead of the dying sweep's local context.

**Grant only when ALL of these hold:**

1. There are **at least two** Judge rejections to compare (nothing to compare = no grant).
2. The latest rejection names defects **demonstrably distinct** from the previous rejection's defects: the previous defects are not re-raised, the Doctor's fix for them visibly landed, and the new findings were reachable only *because* that fix landed. Judge saying so explicitly ("the Doctor made real progress") is strong evidence.
3. The new defects look **fixable by one Doctor cycle** — a bounded code change, not a design disagreement or a scope renegotiation.
4. Read as a whole, the chain is **converging**: each earlier grant also produced fresh progress, and the defect list is not migrating around the same area with no end in sight.

**Never grant when:**

- The latest rejection **re-litigates** a defect already named in a prior rejection — the same underlying disagreement restated, even in different words. This is thrash, exactly what the cap exists to stop, and it stays parked no matter how many grants preceded it.
- The comparison is **ambiguous** — the rejections partly overlap, or the comments do not make clear whether the prior fix actually landed. **Ambiguity is not a grant**; fall through to keep-parked (or recommend-closing).
- The rejection is about the **approach** rather than the implementation — no number of Doctor cycles fixes a wrong design.
- The chain is long and each round buys less than the one before it, even if every individual step technically moved forward. Park it and say so.

**No hard grant cap.** Champion may grant repeatedly across ticks as long as *each* new rejection shows fresh forward progress. The anti-thrash guarantee comes from applying this test **every round**, not from a counter — so do not add one, and do not treat a high `PRIOR_GRANTS` as automatic grounds for either granting or parking. The `<!-- champion:capped-pr-grant -->` comments are the audit trail that makes a long chain reviewable at a glance.

**No double-grant with the sweep-side exception.** A PR reaches `loom:blocked` only *after* the sweep's single-use grace cycle was consumed or inapplicable, so this pass never stacks on it; neither caps the other.

**Checkpoints are not this pass's business.** Do not write `.loom/sweep-checkpoint/` state: the terminal rejection left the last `doctor-done` checkpoint and its `attempt`, so the next Doctor cycle increments from there and the escalation ladder keeps progressing across grants.

### Step 4a: Outcome — grant another Doctor cycle

A scoped operator grant controls recovery at its granted head and its handback
head, including a sweep park with no Champion hold or inbox label. Read the
live grant state before applying the forward-progress exception.

Remove **only** `loom:blocked`. `loom:changes-requested` stays, and it is what routes the PR back to Doctor via the normal flow (the fleet role runner, or the next `/loom-sweep --prs` at C1b). Do **not** add `loom:pr` or `loom:review-requested`, and do not dispatch anything yourself — there is no new dispatch surface here.

```bash
PR_NUMBER=<number>
GRANT_MARKER="<!-- champion:capped-pr-grant -->"
# PRIOR_GRANTS from Step 2 (0 on a first-time decision).

# Only an affirmative live read permits this automatic grant.
if RECOVERY=$(loom-daemon champion-hold capped-recovery --pr "$PR_NUMBER") && [ "$RECOVERY" = eligible ]; then
  ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$GRANT_MARKER
**Champion: Extra Doctor Cycle Granted**

Parked at the Doctor-cycle cap; the latest rejection shows forward progress, so it is returned to the Doctor→Judge flow for one more bounded cycle.

- **Previous rejection**: <DEFECTS_NAMED_IN_PRIOR_REJECTION>
- **Latest rejection**: <DEFECTS_NAMED_IN_LATEST_REJECTION>
- **Why this is forward progress**: <WHY_THE_LATEST_DEFECTS_ARE_DISTINCT_AND_ONLY_REACHABLE_AFTER_THE_PRIOR_FIX_LANDED>
- **Grants so far on this PR (including this one)**: $((PRIOR_GRANTS + 1))

Removing \`loom:blocked\`; \`loom:changes-requested\` stays, so Doctor picks this up on the normal path. If the next rejection re-litigates a defect already raised here, this PR parks again regardless of history.

---
*Automated by Champion role*"

  # Remove ONLY loom:blocked — never touch loom:changes-requested here.
  gh pr edit "$PR_NUMBER" --remove-label "loom:blocked" &&
    echo "Granted an extra Doctor cycle on #$PR_NUMBER (loom:blocked removed)"
else
  echo "Keeping #$PR_NUMBER parked: operator cycle active or grant state unavailable."
fi
```

A granted PR leaves the parked set at once, so this outcome is self-idempotent.

### Step 4b: Outcome — keep parked

Comment the **specific** reason a human is still needed (not a generic "still blocked"), and change no labels. Because the parked PR stays in the query, the verdict is guarded per rejection **episode** — skip while a keep-parked verdict already covers the newest rejection — so the 10-minute cron does not re-post the same verdict every tick while a genuinely new rejection still gets a fresh decision:

```bash
PR_NUMBER=<number>

# Per-episode idempotency key: the newest Judge rejection comment. Champion's
# own capped-PR comments are excluded from the match so this pass's output can
# never become its own key (which would re-post forever).
LATEST_REJECTION_ID=$(gh pr view "$PR_NUMBER" --json comments \
  --jq '[.comments[]
         | select((.body | contains("champion:capped-pr")) | not)
         | select(.body | test("Changes Requested"; "i"))]
        | last | .id // "none"')
# The key written into the marker is informational only — suppression never
# matches on its spelling (#13903, #13880): on gf180-parasynth#647 four passes
# keyed on four spellings of one head SHA, so the exact-match guard never fired
# and five identical verdicts landed on one rejection. Prefer the rejection id
# printed by the command above (`none` when there is no rejection) for the
# audit trail.
PARK_MARKER="<!-- champion:capped-pr-parked:$LATEST_REJECTION_ID -->"

# Key-spelling-tolerant guard (#13903) — this is the ONLY suppression guard.
# Skip if ANY comment starting with `<!-- champion:capped-pr-parked:` was
# posted at or after the newest Judge rejection's last EDIT time (REST
# `updated_at`: `gh pr view --json comments` has no edit time, and an edited
# rejection with changed findings must still get a fresh verdict). A rejection
# newer than every park marker never matches. There is no separate exact-key
# arm: an edit does not change a comment's id, so a correctly-keyed marker
# still matched `PARK_MARKER` verbatim after a rejection edit and
# re-suppressed the fresh verdict the episode check had correctly cleared
# (removed in the #13968 review).
# `startswith`, not a bare substring match — a later comment quoting the
# marker in prose must never be mistaken for a park marker and wrongly
# suppress the real post (#5371).
# The read is uncached `gh api --paginate` on purpose: it needs REST
# `updated_at` (edit time), which the cached `gh pr view` read cannot see,
# and Champion's 10-minute cron draws on the independent REST pool, which
# has headroom.
# `$rejected` takes `updated_at | max` across ALL rejections, deliberately
# NOT the key's `last`: an older rejection edited today also opens a fresh
# episode, which errs toward posting — do not "align" the two selectors.
# No rejection in the thread at all ($rejected == null — a PR parked without
# any Judge rejection, where the marker key reads `none`): no new episode can
# start, so ANY existing park comment suppresses and none has posted yet
# allows one. Without this arm the whole guard is false on such PRs and the
# 10-minute cron re-posts the same verdict every tick (#13880, observed shape:
# gf180-parasynth#534).
PARKED_SINCE_REJECTION=$(gh api --paginate "repos/{owner}/{repo}/issues/$PR_NUMBER/comments" --jq '.[]' \
  | jq -s '([.[]
             | select((.body | contains("champion:capped-pr")) | not)
             | select(.body | test("Changes Requested"; "i"))
             | .updated_at] | max) as $rejected
           | any(.[]; (.body | startswith("<!-- champion:capped-pr-parked:"))
                      and (($rejected == null) or (.created_at >= $rejected)))')

if [ "$PARKED_SINCE_REJECTION" = "true" ]; then
  echo "Keep-parked verdict already posted for #$PR_NUMBER on this rejection — skipping"
else
  ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$PARK_MARKER
**Champion: Keeping This PR Parked**

Reviewed the rejection history against the forward-progress test; no qualifying Doctor cycle.

- **Reason**: <SAME_DEFECT_RE_LITIGATED | AMBIGUOUS_COMPARISON | ONLY_ONE_REJECTION | CHAIN_NOT_CONVERGING | APPROACH_DISAGREEMENT | NOT_CAP_PARKED | HUMAN_HOLD>
- **Specifics**: <WHICH_DEFECT_REPEATS_ACROSS_REJECTIONS_OR_WHAT_IS_UNCLEAR>
- **What a human needs to decide**: <THE_SPECIFIC_JUDGMENT_AUTOMATION_CANNOT_MAKE>
- **How this park releases** (no new Judge rejection can land on a parked PR, so nothing re-opens it by itself):
  - **Inherited-CI park only** — the verdict was a CI-only rejection AND every red check on the head fails the same way on the PR's merge base while being green on the default branch: once the default branch's required checks are green, the daemon's CI-gate recovery pass merges the recovered default branch into this PR's branch (a merge commit, never a force-push) and returns the PR to review once the new head's checks are verified exactly green (#10178, #14813). If that update conflicts, the PR is handed to Doctor's conflict lane (\`loom:merge-conflict\`) instead.
  - **Every other reason above** — release needs exactly the condition or decision the Reason/Specifics lines name: a human decision for \`HUMAN_HOLD\`, a qualifying forward-progress record for the cap reasons. State that condition here; do not promise a re-evaluation that cannot happen.

Labels unchanged (\`loom:blocked\` + \`loom:changes-requested\`).

---
*Automated by Champion role*"
  echo "Kept #$PR_NUMBER parked (rationale posted)"
fi
```

### Step 4c: Outcome — recommend closing (route to the operator)

Use this when the history shows the **approach itself** is not viable — repeated rejections on the design, a superseded change, or a PR whose premise a merged change invalidated. **Champion is the router here, not the closer**: do not close the PR. File a ranked decision with `loom-daemon operator-decision apply` (adds `loom:operator`; a genuine human ruling is needed here, not a self-clearing wait; see `.loom/docs/label-state-machine.md` → "Routing to a human"), keeping `loom:blocked` + `loom:changes-requested` so the PR leaves the automation queue for good — Mode C pre-flight skips `loom:blocked` PRs and Doctor's queue excludes them — and state the recommendation plainly for the human.

```bash
PR_NUMBER=<number>
CLOSE_MARKER="<!-- champion:capped-pr-close-recommended -->"

# Cached ("$GH_READ") — idempotency-marker grep.
# `startswith`, not a bare substring match — a later comment quoting this
# marker in prose must never be mistaken for the recommendation's own
# comment and wrongly suppress the real post (#5371).
if [ "$("$GH_READ" pr view "$PR_NUMBER" --json comments --jq "[.comments[].body] | any(startswith(\"$CLOSE_MARKER\"))")" = "true" ]; then
  echo "Close recommendation already posted for #$PR_NUMBER — skipping"
else
  # Options (operator-decision.md): close this PR / return it to the recovery pass.
  loom-daemon operator-decision apply "$PR_NUMBER" --input /tmp/decision-"$PR_NUMBER".json \
    && ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$CLOSE_MARKER
**Champion: Recommending Closure — Operator Decision Required**

Parked at the Doctor-cycle cap; the approach, not the implementation, looks non-viable. Ranked options are in the body.

- **Rejection history**: <SHORT_SUMMARY_OF_THE_ROUNDS>
- **Why more Doctor cycles will not help**: <WHY_THE_APPROACH_NOT_THE_IMPLEMENTATION_IS_THE_PROBLEM>

---
*Automated by Champion role*"
  echo "Routed #$PR_NUMBER to the operator with a close recommendation"
fi
```

**Never** `gh pr close` from this pass, and never close the PR's linked issue — a still-pending human decision is routed, not resolved.

---
