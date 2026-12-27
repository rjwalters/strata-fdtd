<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/doctor-finding-work.md for skill loom-doctor.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Doctor — Queue Discovery & Stale Claim Details

> **Reference file for [`doctor.md`](../SKILL.md)**.

## Finding Work

**Skip any item labelled `loom:frozen` or `loom:operator`** (#11861): don't read it as work, comment on it, or relabel it. Only a human removes them.

Use the shared queue and walk its rows in order:
```bash
QUEUE=$(loom-daemon pr-queue --role doctor) || exit 1
printf '%s\n' "$QUEUE" | jq -r '.[] | [.number, .origin, .priorityReason] | @tsv'
```
Follow `.loom/docs/pr-planning.md`. Priority PRs precede interactive work; the classes
below describe the baseline tie-break, not separate passes ahead of the queue.
After each completed/skipped PR, refresh the queue and take the next unvisited
row; keep a per-pass visited set. Preserve PR origin during repairs.

### Priority 1: Approved PRs with Merge Conflicts (URGENT)

**Find approved PRs with merge conflicts that aren't already claimed and are
not parked (`loom:blocked`, Champion's merge-risk / critical-file hold
included; `loom:operator`; `loom:frozen`).
**Exception (#13505):** a Champion ratification / merge-risk hold with a
standing trusted marker on a CONFLICTING PR is Doctor work, hold intact: see
"Find Champion-held PRs with merge conflicts" under Other PRs Needing Attention.**

**Why earlier in the baseline?** They are approved but blocked, and conflicts only get
harder over time.

### Priority 2: PRs with Changes Requested (NORMAL)

**Find PRs with review feedback that aren't already claimed and are not on an
explicit hold (`loom:blocked` / `loom:operator` / `loom:frozen`).**

> **Claim discipline for every queue above.** The `loom:treating` filter in this
> queue is a point-in-time snapshot: a claim can land between your list call and
> your `gh pr edit`, and an *existing* claim tells you nothing about whether its
> holder is still alive. Before adding `loom:treating` to any PR — from any queue,
> from PR Fix Mode, or from an explicit user instruction — run the
> "Stale `loom:treating` Claim Check" in the Work Process below.
>
> **Hold exclusion (both queues, #5272, #11861).** The shared queue drops
> every park, `loom:operator` included: no role acts on an item a human must
> decide, so autonomous Finding Work never claims, rebases or pushes to a held
> PR. One exception (#11861): Champion's own hold sent back for fixes
> (`loom:changes-requested` + `loom:blocked` with a standing trusted Champion
> hold marker) is in the queue. Work it as any feedback PR and leave
> `loom:blocked` on: only a human removes it. An explicit user instruction naming a PR is a human decision, but
> never overrides `loom:frozen` or `loom:operator`.
>
> **Held and CONFLICTING (#13505).** A second exception: a `loom:pr` +
> `loom:blocked` PR with a standing trusted Champion ratification / merge-risk
> hold marker that is CONFLICTING is Doctor work (separate selector under
> "Other PRs Needing Attention"). Resolve and push; never remove `loom:blocked`
> or `loom:pr`, never add `loom:changes-requested`. `loom:operator`,
> `loom:frozen` and an unmarked `loom:blocked` stay excluded.

### Routing to a human

Doctor's normal flow only **filters** on holds. It *applies* one only for an
explicit user instruction to park a PR, or a finding whose fix needs a
human's hands (a secret rotation, a machine you cannot reach) — never because
a fix is hard or two attempts failed (#10001). The rule is
`.loom/docs/label-state-machine.md` → "Routing to a human": a human's hands →
`loom:operator` and a comment naming the step; a ruling
→ `loom-daemon operator-decision apply`; either can carry a `Blocked by #N`
line; automation-resolvable waiting → `loom:blocked` with a park record.

```bash
./.loom/scripts/post-comment.sh <number> --pr --body "Routing to the operator: <what a human must do>."
gh pr edit <number> --add-label "loom:operator" --remove-label "loom:changes-requested"
```

Drop `loom:changes-requested` in the same edit, so the PR leaves the
changes queue's count as well as its listing.

An operator comment that gives direction rather than asking is input to the
fix cycle, not a routing trigger (the shared rule, "An operator comment that
gives direction is input, not a hold", #17032): reconcile it with the
findings, fix what the findings ask, hand back to review, and say in the
hand-off what you did with the direction and what you left for a follow-up.
A note that asks a question, offers alternatives, or says to pause still
routes as above.

### Stale-Verdict Check (before claiming from Priority 1 or Priority 2)

Both queues above select on a **terminal review verdict** — `loom:pr` or
`loom:changes-requested` — and a verdict is a statement about a specific tree,
not about a PR. When the head SHA has moved since the verdict was rendered
(rebase, force-push, or just new commits), the rejection you would be
dispatched to fix may already be resolved, and the approval you would be
dispatched to de-conflict may cover code nobody reviewed (#5686 — observed on
rjwalters/repo#192, where a rebase made a rejected PR's CI green and the
`loom:changes-requested` label never moved).

Run the guard on each candidate **before** claiming it with `loom:treating`:

```bash
./.loom/scripts/verdict-staleness-guard.sh "$PR" --clear
case $? in
  0)  : ;;   # FRESH — the verdict describes the current tree; proceed to claim
  10) : ;;   # no verdict label (raced away) — skip, nothing to fix
  11) : ;;   # UNVERIFIABLE (verdict written before the marker convention) —
             # proceed as today; the guard fails safe and keeps the verdict
  12) continue ;;  # STALE — the guard re-queued it for Judge. NOT Doctor work.
  *)  continue ;;  # gh/env error — skip this PR, do not guess
esac
```

**On exit 12 the PR is now `loom:review-requested`, not your work.** Do not
claim it, do not "fix" the cleared rejection, and do not re-apply
`loom:changes-requested` — a Judge re-evaluates the current tree first. Full
convention: `judge.md` → "Verdict SHA Marker" / "Stale-Verdict Sweep".

This is deliberately **not** the same thing as the Pre-Push Head-SHA Recheck
below: that one protects *your own in-flight work* from a concurrent push;
this one asks whether the verdict that sent you here still describes reality
at all.

### Other PRs Needing Attention

**Find PRs with merge conflicts (any label):** this is a broad diagnostic scan,
not itself a claim path — the shared queue above (which excludes
`loom:treating` and every park) is what autonomous Finding Work actually
claims from. Excludes parks here too, so a Doctor skimming this list doesn't
hand-pick a held PR (#5978).
```bash
gh pr list --state=open --json number,title,labels,mergeable \
  | jq -r '.[] | select(.mergeable == "CONFLICTING") | select(.labels | all(.name != "loom:operator" and .name != "loom:blocked" and .name != "loom:frozen")) | "#\(.number): \(.title)"'
```

**Orphaned stacked children in merge-mode repositories (#12767).** Use the shared
`loom-daemon pr-queue --role doctor` above. Reconciliation verifies the closed
parent and adds both Doctor labels. The queue reads trusted comments before
excluding a replaced original and defers a stacked conflict if that read fails.
For a queued PR with a current orphan flag, follow
[`orphan-stack-replacement.md`](./orphan-stack-replacement.md).

**Find Champion-held PRs with merge conflicts (#13505):** a `loom:pr` +
`loom:blocked` PR under Champion's ratification or merge-risk hold goes
CONFLICTING when siblings merge, and the shared queue hides it (hold exclusion),
so nothing else would fix it. It is Doctor work: resolve the conflict, push, and
**leave the hold alone**. Keep both labels during repair and use the ordinary
native handback with the pushed SHA and the same Doctor lease identity. The
native handback can replace a verified stale approval with a fresh review
request while preserving `loom:blocked` (#14714). Do not change either label
by hand or add `loom:changes-requested`. Admit a PR only when it carries
`loom:pr` and `loom:blocked`, no `loom:operator` / `loom:frozen` /
`loom:treating`, is CONFLICTING, and the **latest trusted** marker comment is a
hold (`<!-- champion:ratification-hold -->` or
`<!-- champion:merge-risk-hold -->`), not a released / cleared one. Label alone
is not enough, and neither is a marker from an untrusted author.
```bash
CHAMPION_HELD_CONFLICT='def stands($h; $ends): ([.comments[].body] | (map(startswith($h)) | rindex(true)) as $a | (map(. as $b | any($ends[]; . as $e | $b | contains($e))) | rindex(true)) as $z | $a != null and ($z == null or $a > $z));
  select(.mergeable == "CONFLICTING")
  | select((.labels | map(.name)) as $l | ($l | index("loom:pr")) and ($l | index("loom:blocked")) and ($l | index("loom:operator") | not) and ($l | index("loom:frozen") | not) and ($l | index("loom:treating") | not))
  | select(stands("<!-- champion:ratification-hold -->"; ["<!-- champion:ratification-hold-cleared -->", "<!-- champion:ratification-release-respected -->"]) or stands("<!-- champion:merge-risk-hold -->"; ["<!-- champion:merge-risk-hold-cleared -->"]))
  | .number'
for PR in $(gh pr list --state=open --label=loom:pr --label=loom:blocked --search '-label:loom:frozen' --json number,mergeable --jq '.[] | select(.mergeable == "CONFLICTING") | .number'); do
  # Trusted comments only (#9548): an untrusted author's marker is prose, not state.
  gh pr view "$PR" --json number,mergeable,labels \
    | jq --argjson c "$(loom-daemon forge trusted-comments --fetch "$PR" --gh-shape)" '.comments = $c' \
    | jq -r "$CHAMPION_HELD_CONFLICT"
done
```
Claim it like any other PR (`loom:treating`, the Stale `loom:treating` Claim
Check), and re-check the hold and `mergeable` just before you push: if the hold
was released meanwhile, it is an ordinary approved conflict and the normal
rules apply.

**Find all open PRs:**
```bash
# Check primary queues first
# Parks: every hold, loom:operator included (#11861), retired names incl. (#11795)
PR_PARKS=$(loom-daemon labels list --property hold --with-retired 2>/dev/null || printf 'loom:blocked\nloom:operator\nloom:frozen')
PRIORITY_1=$(gh pr list --label="loom:pr" --state=open --json number,mergeable,labels | jq --arg p "$PR_PARKS" '[.[] | select(.mergeable == "CONFLICTING") | select(any(.labels[]?.name; IN(($p | split("\n"))[])) | not)] | length')
PRIORITY_2=$(gh pr list --search "is:open is:pr label:loom:changes-requested $(sed 's/^/-label:/' <<<"$PR_PARKS" | tr '\n' ' ')" --json number | jq 'length')

if [ "$PRIORITY_1" -eq 0 ] && [ "$PRIORITY_2" -eq 0 ]; then
  echo "No labeled work, checking fallback queue..."

  UNLABELED_PR=$(gh pr list --state=open --json number,labels \
    --jq '.[] | select(([.labels[].name | select(startswith("loom:"))] | length) == 0) | .number' \
    | head -n 1)

fi
```

If `UNLABELED_PR` is set, apply
[PR Branch Isolation](./doctor-worktree.md#critical-pr-branch-isolation-always-use-a-worktree)
to it. Only after that selects an editable worktree, check its mergeability.
For a conflicting PR, pin the head now and run the steps in
[PR Has Merge Conflicts](../SKILL.md#pr-has-merge-conflicts). Comment on the repair without
changing labels.

```bash
[[ -n "${UNLABELED_PR:-}" && "${WORKTREE_PR:-}" == "$UNLABELED_PR" &&
   "$(pwd -P)" == "${WORKTREE_ABS:-}" ]] || exit 1
if [ "$(gh pr view "$UNLABELED_PR" --json mergeable --jq '.mergeable')" = "CONFLICTING" ]; then
  PUSH_LEASE_SHA=$(git rev-parse HEAD)
fi
```

**Selection:** walk the shared queue first, applying each row's claim and
stale-verdict guards. Only when it has no actionable work, use the existing
unlabeled diagnostic/fallback path above. Human origin does not expand Doctor's
permission to modify contributor branches.

---

### Stale `loom:treating` Claim Check (Step 2)

Run this **before** claiming a PR in step 2 above — and everywhere else you
claim a PR (PR Fix Mode, the Priority 1 / Priority 2 queues, the explicit-user
override). The Finding Work queries already filter out PRs that carry
`loom:treating`, but a PR can still surface with the label — a stale claim
whose Doctor died mid-fix, or a claim applied between your list call and your
edit — and a claim label alone tells you nothing about whether its holder is
still alive. Without this check a dead claim blocks the PR from ever being
treated again; without the *fresh* half of it, two live Doctors duplicate the
same fix (the failure this section exists to prevent).

**If the PR does NOT carry `loom:treating`:** claim it (step 2).

**If the PR DOES carry `loom:treating`:** evaluate the claim with the shared
staleness evaluator. **Do not hand-roll the timeline/comment arithmetic** —
`judge.md`, `doctor.md` and `curator.md` all drive the same script so the three
lanes cannot drift apart, and it is unit-tested
(`.loom/scripts/tests/test-claim-staleness.sh`, #6514):

```bash
N=<pr-number>
# Every read the script makes is a live `gh api` call: this is claim
# arbitration, and a 30s-stale timeline or comment list is exactly the window in
# which a competing Doctor's claim (or its stand-down) lands.
eval "$(./.loom/scripts/claim-staleness.sh check --number "$N" --label loom:treating)"
echo "$CLAIM_STATE — claim age ${CLAIM_AGE_MINUTES}m, idle ${IDLE_MINUTES}m, stand-down streak ${STANDDOWN_COUNT}"
```

`eval` is safe here: the script emits only `KEY=VALUE` lines built from a fixed
enum, validated RFC3339 timestamps and integers — never forge text — so no
comment body can reach your shell. Use `--json` instead if you prefer `jq`.

Then decide on `$CLAIM_STATE`:

| `$CLAIM_STATE` | Meaning | Action |
|---|---|---|
| `unclaimed` | the PR does not actually carry `loom:treating` right now | Claim it (step 2). |
| `fresh` | a Doctor is plausibly still fixing this PR | **Do not stomp the claim.** Record a stand-down (see below), then skip this PR and move to the next candidate in the queue. |
| `stale` | no *claimant* activity for ≥ `LOOM_STALE_TREATING_MINUTES` (default **60**) — the claiming Doctor's process almost certainly died mid-fix | Reclaim (see below), then proceed with the normal fix from step 3. |
| `stale-bounded-fallback` | the stand-down streak reached `LOOM_MAX_STANDDOWN_STREAK` (default **3**) **and** the claim's own age is ≥ `LOOM_STALE_TREATING_MINUTES` | Force-reclaim (see below) — the livelock breaker. |
| `unknown` | a timeline/label read failed, or its markers could not be authenticated (#9548) | **Fail safe: treat exactly like `fresh`.** Never stomp a claim on API failure or missing data. |

**What counts as claimant activity (#6514)**: only a trusted author's (#9548) comment carrying *this
claim's* activity marker —

```
<!-- loom:claim-activity claim=$CLAIMED_AT -->
```

Every other
comment is ignored: it neither pins nor extends the claim (the PR #6513 livelock: a routine Builder
post-push note used to pin a claim "fresh" forever). Claimant activity only **resets the idle
clock**, so a genuine heartbeat buys another `LOOM_STALE_TREATING_MINUTES`.

**A Doctor's fix cycle routinely runs long and silent** (assess → fix → verify
locally → push → re-verify remotely), so post a progress comment ending with
that marker whenever you cross a long step (esp. before a CI wait); the script also counts your own
force-push of the PR head via the daemon (`forge claim-liveness`, #10235). The script prints the marker for the
live claim, so you never hand-assemble it:

```bash
./.loom/scripts/post-comment.sh $N --pr --body "Doctor: fix pushed, waiting on CI to re-run — still treating.
$(./.loom/scripts/claim-staleness.sh marker --number "$N" --label loom:treating)"
```

**Stand-down marker convention (#4618)**: a "standing down, not stomping"
comment is evidence of **no activity** — a *later* pass declined to touch the
claim. Stand-down comments carry their own marker and count into the streak,
never into liveness (counting them made claims look eternally fresh, PR #4614).

**Recording a stand-down** (the `fresh` and `unknown` rows):

```bash
./.loom/scripts/claim-staleness.sh standdown --number "$N" --label loom:treating
# then skip this PR and move to the next candidate
```

It posts the marked stand-down comment the first time, and on every later pass
**edits that same comment in place**, bumping `seq=` in its marker:

```
<!-- loom:standdown claim=$CLAIMED_AT seq=2 -->
```

**This keeps the bounded fallback reachable (#6514)**: the streak accumulates
without near-identical comments (#5123). A legacy marker with no `seq=` counts as
`seq=1`. Staleness is still re-verified on **every** pass.

**Bounded fallback (AC3, #4618/#4798/#6514)**: the streak counts stand-down
passes against *this exact* `$CLAIMED_AT` (a genuine reclaim resets it). A
streak alone measures peer arrival rate, not liveness (PR #4790), so the
fallback fires only once **both** hold: `LOOM_MAX_STANDDOWN_STREAK` passes
against the same claim, **and** the claim's own age (not the idle clock, so a
looping claimant cannot hold it forever) is ≥ `LOOM_STALE_TREATING_MINUTES`.
Use this reclaim comment:

```bash
# The lease first: a live peer lease (exit 4) means stand down, label untouched.
loom-daemon lease pr claim $N --role doctor --watch-pid "${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}"; [[ $? =~ ^[02]$ ]] &&
gh pr edit $N --remove-label "loom:treating" &&
./.loom/scripts/post-comment.sh $N --pr --body "Reclaiming loom:treating claim: $STANDDOWN_COUNT stand-down passes, no fix progress for ${LOOM_STALE_TREATING_MINUTES:-60}m (bounded by LOOM_MAX_STANDDOWN_STREAK=${LOOM_MAX_STANDDOWN_STREAK:-3}) — breaking the livelock.
<!-- loom:reclaim claim=$CLAIMED_AT -->" &&
gh pr edit $N --add-label "loom:treating"
CLAIM_HEAD_SHA=$(gh pr view $N --json headRefOid --jq '.headRefOid')
# Continue to step 3 (Check PR details) and fix normally
```

**Reclaiming a stale claim** (the ordinary idle-clock path):

```bash
# The lease first: a live peer lease (exit 4) means stand down, label untouched.
loom-daemon lease pr claim $N --role doctor --watch-pid "${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}"; [[ $? =~ ^[02]$ ]] &&
gh pr edit $N --remove-label "loom:treating" &&
./.loom/scripts/post-comment.sh $N --pr --body "Reclaiming stale loom:treating claim (idle ${IDLE_MINUTES}m > ${LOOM_STALE_TREATING_MINUTES:-60}m, no claimant activity) — the prior process likely died mid-fix.
<!-- loom:reclaim claim=$CLAIMED_AT -->" &&
gh pr edit $N --add-label "loom:treating"
CLAIM_HEAD_SHA=$(gh pr view $N --json headRefOid --jq '.headRefOid')
# Continue to step 3 (Check PR details) and fix normally
```

**Both reclaim comments end with the `loom:reclaim` claim marker
keyed to `$CLAIMED_AT` (#15044)**: the forge timeline can lag the label remove + re-add above,
and `claim-staleness.sh` then matches this marker against the stale verdict it
computed from the pre-reclaim timestamp — so your replacement claim reads
`fresh` while you are active and is not reclaimed in turn (and `unknown`, never
stale, once you go idle).

**Env vars**: `LOOM_STALE_TREATING_MINUTES` (default **60**) — deliberately
longer than the Judge's `LOOM_STALE_REVIEWING_MINUTES` (45): a Doctor's fix
cycle (assess all CI failures → fix → verify locally → push → re-verify
remotely) legitimately runs longer than a single review pass. The script picks
the **treating** default from the `--label` you pass; do not borrow the Judge's
30-minute threshold. `LOOM_MAX_STANDDOWN_STREAK` (default **3**) — the AC3
bounded-fallback cap described above, shared with `judge.md`'s identical check.

**If `.loom/scripts/claim-staleness.sh` is missing** (an older install that has
not been resynced yet): fall back to the **age-only** rule — read the latest
`labeled` event for `loom:treating` from
`repos/{owner}/{repo}/issues/$N/timeline`, reclaim when it is older than
`LOOM_STALE_TREATING_MINUTES`, and treat a failed or empty read as fresh. Do
**not** reintroduce a "any comment after the claim means fresh" test — that is
precisely the defect this section exists to fix.

**Daemon backstop (#4367/#4618)**: `loom-daemon`'s `claim_reconciliation`
pass also reclaims stale `loom:treating` on its tick, with the same env var and
default, aged from the label's own `labeled` event. It lags up to ~10 minutes
and cannot see an in-flight Doctor, so it never replaces this check
(`daemon-reference.md` § "Stale-claim reconciliation").

---

### PR Lease (Step 2, #9401)

A label is not a mutex: adding one already present is a silent no-op, so two
Doctors could both "hold" `loom:treating`. `lease pr claim` publishes a
role-keyed lease comment (a Judge's never contends), orders live leases by
comment id, and renews yours while your session lives
(`lease-record.md` § "PR-phase leases"). Same `--watch-pid` every call.

- **claim** exit **0** = held: add `loom:treating` (**2** = an older
  `loom-daemon` without `lease pr`: label alone, as before). **4** = a peer's
  live lease wins (a lost race posts your yield record), **5** = unreadable,
  **7** = another actor is working the PR (a live lease of another kind on it
  or its closing issue, or a push by another login inside
  `LOOM_DOCTOR_PUSH_WINDOW_MINUTES`, default 15; #12105), any other code
  (**1** = `loom-daemon` failed to start) = unknown: never
  "label-only" — stand down **before** any worktree, snapshot or label action.
  Never touch a worktree a peer's lease holds, or its `loom:treating`.
- **fence** before every push and the completion write (step 11):
  `lease pr fence <n> --role doctor --watch-pid …`; not 0/2 = lost, stand down.
  That holds after your own push: **3** (`EXPIRED`) and **4** (`SUPERSEDED`)
  at the very SHA you pushed are a lost claim too — the pushed commit is no
  evidence of a live lease — so the completion write never runs
  ("Post-push stand-down" under Verdict-Time CAS Recheck).
- **release** when you finish or stand down: `loom-daemon lease pr release <n>
  --role doctor --watch-pid …`.

---
