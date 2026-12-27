<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/curator-dependencies.md for skill loom-curator.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Curator — Dependencies & Send-Backs

> **Reference file for [`curator.md`](../SKILL.md)**.

## Checking Dependencies

Before marking an issue as `loom:curated`, check if it has a **Dependencies** section with a task list.

### First: skip `loom:operator` (#11861)

An issue carrying `loom:operator` (Champion's out-of-band AC hold beside
`loom:blocked` included, #6883) is a human's: no role acts on it. Skip it here
with no comment, no claim and no re-check; it never enters "How to Check
Dependencies" or "Re-check Idempotency".

### How to Check Dependencies

Read the issue body's `## Dependencies` checklist. Record a discovered dependency as `- [ ] #N: why it is required`. If all items are checked, first check for a superseding block as described below. If no dependency or other blocker remains, use the completion recipe.

An unchecked open prerequisite keeps the issue blocked. For an existing block, apply “Re-check Idempotency” before posting any change. For a newly discovered blocker, record it before leaving the issue.

Only then park it with `park-record apply` (#10152): it writes the **body** park record, then adds `loom:blocked` — what `check-stale-blocked` (#8927), the unblock sweep and `merge-pr.sh` read; not comments. It refuses a closed blocker (#9102: your re-check below would unblock it). No open numbered blocker? Pass `--reason "<why>"`; never invent one.
```bash
loom-daemon park-record apply --issue <number> --blocked-by <N> --by curator
```

### When Dependencies Complete

GitHub automatically checks boxes when issues close. **Before acting on all-boxes-checked, first check for a superseding block reason (#4634)** —
`loom:blocked` can get re-applied later for a reason that has nothing to do
with the body's original Dependencies section. A body dependency closing does
NOT mean the label's *current* justification has cleared, and blindly
trusting it caused a live flip-flop loop on #4492: three separate Curator
passes each stripped `loom:blocked` citing "dependency resolved" while the
real, current block (an open PR with `loom:changes-requested`) was still
active, forcing Champion to keep manually re-blocking with the real reason
each time.

**Primary check (preferred, mechanical/testable) — run this first:**
```bash
# Any PR that would close this issue, still OPEN, is checked below for two
# independent superseding-block signals — label state and merge state.
# (Kept on GraphQL: closedByPullRequestsReferences has no REST field.)
gh issue view <number> --json closedByPullRequestsReferences \
  --jq '.closedByPullRequestsReferences[].number'
# For each PR number returned:
gh pr view <pr_number> --json state,labels,mergeable,mergeStateStatus
```

`closedByPullRequestsReferences` returns **this issue's own
implementing/closing PR(s)** — the PR(s) GitHub will merge to close *this*
issue. It is unrelated to a prerequisite PR belonging to a *different* issue
named in this issue's own Dependencies checklist — that is a separate case,
outside the scope of this primary check, and is unaffected by anything below.
**For that separate case** (a checklist item naming a different, non-closing
issue/PR — confirmed live on #6335, blocked on #6333, which does not carry
`Closes #6335`), drive the same shared script's `named-dependency` subcommand
instead (#7314): `./.loom/scripts/dep-recheck-fingerprint.sh named-dependency
--number "$ISSUE_NUMBER"` parses this issue's own body `## Dependencies`
checklist and reports `VERDICT=blocked` while any unchecked item is still
open, `VERDICT=clear` once every one of them has merged or closed — reading
each reference's own `state`, never its labels, so a referenced PR's
review-cycle label churn (`loom:pr`, `loom:review-requested`,
`loom:changes-requested`, `loom:merge-conflict`, `loom:operator`, …) cannot
flip this verdict on its own. Fold its `CONCLUSION_HASH` into the "Re-check
Idempotency" marker below exactly like the primary check's own output.
Evaluate each returned still-OPEN PR against both sub-checks, in order —
**this is unambiguous and covers every case, including this issue's own
implementing PR**:

- **Label check (primary signal).** `state == "OPEN"` AND `labels` includes
  `loom:changes-requested` or `loom:blocked` → a superseding block is active.
  Leave `loom:blocked` in place, do NOT mark `loom:curated`, and do NOT post
  an "unblocked"/"dependencies resolved" comment — even though the body's
  checklist is fully checked. (This is the #4492 case above, restated as its
  own explicit rule: it also covers the case where this issue's own
  implementing PR hits the Doctor-cycle cap and needs human review, which
  surfaces as `loom:changes-requested` on that same PR.)
- **An open implementing PR carrying neither `loom:changes-requested` nor
  `loom:blocked` is NOT, by itself, a superseding block.** This includes an
  open implementing PR carrying only `loom:pr`/`loom:operator`
  (Judge-approved, held on a Champion merge-risk hold — the #6317 case) — that
  label combination does **not** trigger this check on label grounds alone.
  Continue to the merge-state check below before concluding "no block."
- **Merge-state check (secondary signal, independent of labels).**
  Regardless of what labels are present, `mergeable == "CONFLICTING"` or
  `mergeStateStatus` in (`"DIRTY"`, `"CONFLICTING"`) on that same open PR is,
  on its own, independently sufficient evidence of a superseding block — a PR
  in that state cannot currently land no matter what its labels say. Treat it
  exactly like the label check above: leave `loom:blocked` in place and do
  not mark `loom:curated`.
- Only when every open implementing PR clears **both** checks (no blocking
  label, and `mergeable`/`mergeStateStatus` is not `CONFLICTING`/`DIRTY`) —
  or there is no open implementing PR at all — does this primary check clear.

**Secondary heuristic (fragile, optional defense-in-depth, does NOT override
the primary check above):** if there is no linked PR at all, scan recent
issue comments for the most recent explicit `loom:blocked` justification
(e.g. "doctor cycle exhausted", "Sweep coordination: blocking", "Champion:
re-blocking") and confirm that specific condition has since cleared — not
just that the body's stated dependency closed. When in doubt, leave
`loom:blocked` in place.

**If either check tells you the tracked dependency is done but something else is
holding the issue open, stop before writing "no action needed"** — that is the
diagnosed-but-orthogonal case, and it escalates rather than settling. See
"Diagnosed-but-orthogonal blockers" below.

**Only once the superseding-block check clears**, proceed:
1. Claim it if not already claimed (pool gate, then `gh api repos/{owner}/{repo}/issues/<number>/labels -f 'labels[]=loom:curating'`)
2. Run the completion recipe, plus `gh api -X DELETE repos/{owner}/{repo}/issues/<number>/labels/loom%3Ablocked`
3. Issue awaits `loom:issue` promotion (human, Champion, or a `/loom-sweep` orchestrator) before Workers can claim

### Re-check Idempotency: never re-post an unchanged conclusion (#4986)

**Problem this section fixes**: the re-check above runs on *every* Curator pass
over a `loom:blocked` issue, and multiple invocations (manual, autonomous, sweep-triggered)
land on the same stale issue. Without a dedup rule the steady state is "one
comment per pick-up, forever" — #4736 got six near-identical "still blocked
on PR #4743, no change" comments in a day.

**Rule**: a Dependencies re-check comment is only worth posting when its
*conclusion* differs from the conclusion you last reported on that issue.
Re-verifying is cheap and always required; **commenting** is not.

**Claim discipline (#7617): compute the fingerprint before claiming, not
after.** A `loom:blocked` issue is already excluded from Priority 1/2
discovery (see "Finding Work" above), so re-checking it is never "starting
enhancement work" in the sense "Claiming Work"/"Before Starting Curation"
means — do **not** apply that general claim-before-you-touch-it rule to this
pass. Everything through computing `CONCLUSION_HASH` and consulting
`PRIOR_HASH`/`PRIOR_AGE_H` (below) is a read: no claim needed, and none
should be taken. Only the two-way split at the end of "Four-way decision"
below decides whether to claim at all:

- **Skip silently** → never claim `loom:curating`. This is the fix: the old
  shape claimed *then* discovered there was nothing to do, released the
  claim again, and repeated that churn on every re-check pass with zero work
  performed. The new shape never claims in the first place.
- **Comment, heartbeat, or escalate** (anything that posts or changes a
  label) → claim `loom:curating` immediately before that action, as described under “Claiming Work.”
  Release it after posting, or after the daemon succeeds if this pass also completes curation.

**Conclusion fingerprint** — what the re-check concluded, not how it was worded:

- the verdict (`blocked` vs `clear`), and
- the identity + status of every current blocker: each linked PR/issue number,
  its state, **whether it carries a superseding-block label**
  (`loom:changes-requested` or `loom:blocked` — presence/absence only, not the
  full label set) and its merge-state bucket (mergeable vs conflicting), plus
  the block reason when the block came from the secondary heuristic rather
  than a linked PR (hashed case/space-folded since v0.19.187, #8320;
  older builds hashed it verbatim — see `recheck.rs`, #9308).

Two passes have the *same* conclusion only when both parts match exactly. A
different blocking number, a blocker that closed or merged, a superseding-block
label appearing or clearing, a merge state crossing the
mergeable/conflicting boundary, or a flip between `blocked` and `clear` is a
**changed** conclusion. A PR's *other* label churn — `loom:pr` /
`loom:review-requested` / `loom:reviewing` / `loom:treating` / `loom:operator`
transitioning among themselves, with no superseding-block label and no
merge-state change — is **not** a changed conclusion (#7362): none of those
transitions individually flips whether this issue's Dependencies checklist
item can be checked, so folding them into the fingerprint only produced
comment spam on actively-reviewed PRs (28+ near-duplicate re-check comments on
#6805 in 36 hours) without ever changing the substantive answer.

Embed the fingerprint as a marker in every re-check comment you post, so the
next pass can compare mechanically instead of re-reading prose. **Do not
hand-roll the VERDICT/BLOCKERS/CONCLUSION_HASH computation** — every Curator
pass re-deriving it independently from prose is exactly what let the hash
churn across dozens of distinct values on #6335/#6805 despite an unchanged
blocking condition, defeating this whole section (#7281). Drive the shared,
unit-tested script instead
(`.loom/scripts/tests/test-dep-recheck-fingerprint.sh`), mirroring how
"Stale `loom:curating` Claim Check" above drives `claim-staleness.sh` (#6514):

```bash
ISSUE_NUMBER=<number>

# Mechanical half: fetches the issue's own closedByPullRequestsReferences PRs
# and computes VERDICT/BLOCKERS itself — including the #7281 fix that fails
# safe (treats as still-blocking, never as newly-cleared) when a PR's
# mergeable/mergeStateStatus is transiently UNKNOWN rather than a real value.
eval "$(./.loom/scripts/dep-recheck-fingerprint.sh dep-recheck --number "$ISSUE_NUMBER")"
# When there is no linked PR and the block came from the secondary heuristic
# instead, override the mechanical (empty-BLOCKERS -> clear) default and fold
# in the cited justification, so a *changed* reason ("doctor cycle exhausted"
# → "Sweep coordination: blocking") still reads as a changed conclusion:
#   eval "$(./.loom/scripts/dep-recheck-fingerprint.sh dep-recheck --number "$ISSUE_NUMBER" \
#     --verdict blocked --block-reason "doctor cycle exhausted")"
RECHECK_MARKER="<!-- curator:dep-recheck:$CONCLUSION_HASH -->"

# Most recent prior Curator re-check comment, of ANY conclusion.
# NOTE: `printf '%s\n' "$VAR" | jq`, never `echo "$VAR" | jq` — zsh's `echo`
# builtin reinterprets `\n`/`\t` escapes by default, corrupting captured
# JSON output (a literal `\n` inside a body/comment string becomes a
# raw newline) before jq ever parses it (#5094).
PRIOR=$(gh api --paginate repos/{owner}/{repo}/issues/"$ISSUE_NUMBER"/comments \
  --jq '.[] | select(.body | test("<!-- curator:dep-recheck:"))' | jq -cs 'last // {}')
PRIOR_HASH=$(printf '%s\n' "$PRIOR" | jq -r '.body // ""' \
  | sed -n 's|.*<!-- curator:dep-recheck:\([0-9a-f]\{1,\}\) -->.*|\1|p' | tail -n 1)
PRIOR_AT=$(printf '%s\n' "$PRIOR" | jq -r '.created_at // empty')

# Age in hours (portable: BSD `date -j -f` on macOS, GNU `date -d` elsewhere).
_epoch() { date -u -j -f '%Y-%m-%dT%H:%M:%SZ' "$1" +%s 2>/dev/null || date -d "$1" +%s; }
if [ -n "$PRIOR_AT" ]; then
  PRIOR_AGE_H=$(( ( $(date +%s) - $(_epoch "$PRIOR_AT") ) / 3600 ))
else
  PRIOR_AGE_H=""   # no prior re-check comment at all
fi

# The "Four-way decision" itself (#7617) — still entirely read-only, no claim
# yet. Emits ACTION (none|skip|comment|heartbeat) and CLAIM (true|false).
if [ -n "$PRIOR_HASH" ]; then
  eval "$(./.loom/scripts/dep-recheck-fingerprint.sh decide --hash "$CONCLUSION_HASH" \
    --prior-hash "$PRIOR_HASH" --prior-age-hours "$PRIOR_AGE_H")"
else
  eval "$(./.loom/scripts/dep-recheck-fingerprint.sh decide --hash "$CONCLUSION_HASH")"
fi
```

`eval` is safe here because every value is shell-quoted, not because of its
source: `BLOCK_REASON`/`ORTHOGONAL` are your own free text, echoed back
as one quoted word each (#9041). **If
`.loom/scripts/dep-recheck-fingerprint.sh` is missing** (an older install
that has not been resynced yet): fall back to computing `VERDICT`/`BLOCKERS`
inline exactly as this section did before #7281, but apply the same UNKNOWN
fail-safe by hand — never let a PR's `mergeable`/`mergeStateStatus` reading
`UNKNOWN` (rather than a confirmed value) flip `VERDICT` from `blocked` to
`clear` on its own. Fall back the same way for `decide` if it is also missing:
compare `$CONCLUSION_HASH`/`$PRIOR_HASH`/`$PRIOR_AGE_H` by hand using the table
below, but the claim-discipline rule it encodes does not change.

**Four-way decision** — `$ACTION`/`$CLAIM` above already computed this; the
table just names each row. Nothing above this point has claimed anything:

| Prior re-check comment | `$ACTION` | `$CLAIM` |
|---|---|---|
| Any, when the tracked blocker is stale but a **different** condition is live | **Escalate** — see "Diagnosed-but-orthogonal blockers" below. This row is checked first, is never suppressed by the rows beneath it, and is not something `decide` computes directly — folding `--orthogonal` into `$CONCLUSION_HASH` before calling `decide` makes it surface as an ordinary changed-hash `comment` row. | `true` |
| **None** (first-ever check on this issue) | **Comment.** Always report the first conclusion — never skip a first pass. | `true` |
| Present, **different** `CONCLUSION_HASH` | **Comment.** A changed conclusion always gets a comment — no exception, no window, no budget. | `true` |
| Present, **same** hash, newer than the staleness window | **Skip silently.** No comment, no label change, **no claim** (#7617 — this is the fixed no-op path). Leave the issue exactly as found. | `false` |
| Present, **same** hash, older than the staleness window | **Comment once** (heartbeat). Posting refreshes the marker's timestamp, so the next window starts over. | `true` |

Pre-existing "still blocked" comments written before this section landed carry
no marker, so `PRIOR_HASH` is empty and the first pass after them counts as
"none" — it posts one marked comment and every unchanged pass after that skips.
That one-time re-post is expected; do not try to parse legacy prose to avoid it.

**Staleness window**: 24h (`LOOM_DEP_RECHECK_HEARTBEAT_HOURS`, default `24`). It
exists so a genuinely long-stalled issue still shows periodic proof-of-life
rather than going silent forever; it is *not* a licence to re-confirm hourly.

**When `$CLAIM=true`** (every row except silent skip): claim immediately
before posting, exactly as "Claiming Work" describes —
the pool gate, then the `loom:curating` label POST — post the comment (and
any label change), then DELETE `loom:curating` afterward **unless** this same
pass also runs the completion recipe, which releases the claim after success.

**When `$CLAIM=false`** (silent skip, or `$ACTION=none` when there was
nothing to report at all): make no label write whatsoever. A silent
skip is a complete outcome, not a deferral: do **not** also strip or add
labels, do **not** claim and release `loom:curating` "just to be safe", and do
**not** hand the issue to another role "because nothing was said". The issue
stays `loom:blocked` with its existing justification intact.

**Leaving room for a future escalation counter (#4967)**: if this re-check ever
grows an "escalate to a human after N unchanged confirmations" step, that count
must be tracked **independently of the comment-suppression decision** — never
derived from "how many comments did we actually post", because the very passes
that would advance it are the ones being silently skipped. Record the tally on
the existing marker comment (PATCH `repos/{owner}/{repo}/issues/comments/<id>`,
exactly as `champion-issue-promo.md`'s "Bounding the silent skip" does) so a
silent skip still increments it. The marker above is deliberately shaped to
allow that: it is a durable, addressable comment carrying the conclusion
identity, not a bare "did we comment?" boolean. Do not add the escalation step
speculatively — just do not build the suppression in a way that makes it
unreachable.

### Diagnosed-but-orthogonal blockers: escalate, never "no action needed" (#6516)

**Problem this section fixes**: the re-check above has exactly two outcomes for a
still-blocked issue — leave `loom:blocked`, or clear it — and both end in "no
action needed" once the *tracked* blocker (the body's Dependencies entry, or a
linked PR) looks resolved. That is right when the tracked blocker is simply still
active. It is badly wrong when the re-check's **own analysis** concludes the
tracked blocker is substantively done and identifies a *different, currently
active* condition as the real reason the issue cannot proceed: the system has
then diagnosed its own deadlock and filed the diagnosis as a comment nobody
reads.

Observed verbatim on a downstream repo (2026-08-18): "the prior comment's blocker
description is now stale… the substance #14 tracks is done… #14 itself remains
open, but for an unrelated reason: a Champion objection about epic process
structure" — followed by "No action needed until both clear." Two buildable
issues sat blocked for days behind an epic that was finished, in a fleet starved
for work.

**Trigger — all three, and nothing weaker:**

1. Your re-check concluded the **tracked** blocker is substantively cleared
   (merged / closed / superseded), not merely quiet.
2. You identified a **specific, currently active** condition that is *not* the
   tracked blocker and *not* in the body's Dependencies section — a process or
   format objection, a label state, an unrelated hold.
3. That condition is not something you can clear yourself in this pass.

If the tracked blocker is genuinely still active, none of this applies and the
ordinary suppression rules above stand unchanged. This branch is not a licence to
escalate every heartbeat; it fires on the *transition* into "the tracked reason
is stale and the real reason is elsewhere".

**Mechanism (this is what makes it unsuppressible, not the prose):** fold the
orthogonal condition's identity into the conclusion fingerprint. The linked-PR
blocker set is what stayed constant while the truth moved, so a hash built only
from it re-suppresses the very pass that discovered the problem.

```bash
# Stable identity of the orthogonal condition — the thing an operator must act
# on, not your wording of it. e.g. "epic-open-but-complete:owner/repo#14",
# "champion-format-objection:#14", "label-hold:loom:operator".
eval "$(./.loom/scripts/dep-recheck-fingerprint.sh dep-recheck --number "$ISSUE_NUMBER" \
  --orthogonal "epic-open-but-complete:owner/repo#14")"
```

`ORTHOGONAL` is empty on an ordinary re-check, so every existing fingerprint is
unchanged and no existing suppression behavior moves. When it is non-empty the
hash necessarily differs from the pass that preceded the discovery — the
"changed conclusion always comments" row fires by construction.

**Then escalate, in one pass:**

1. **Retrack the real blocker.** Edit the body's Dependencies section so it names
   the currently active condition, striking or annotating the stale entry — the
   next pass must re-check the true blocker, not the dead one.
2. **Comment** the finding (never suppressed — the hash changed), stating what
   cleared, what is actually blocking, and what would unblock it.
3. **Route by the *condition***, keeping `loom:blocked` in place (see
   "Routing to a human" above):

| Orthogonal condition | Route |
|---|---|
| A finished-but-open epic / a stale process or format objection an operator can just close or withdraw | Add `loom:operator`; the comment names the step — confirmation, no judgement |
| A **named** open issue/PR that will genuinely deliver something first, after which a human acts | Add `loom:operator`; include the literal `Blocked by #N` line |
| A real preference/authority call about how to proceed | `loom-daemon operator-decision apply` — the options' whys name the disagreement axis |

```bash
# Terminal check first: a human already owns it — say nothing, change nothing.
./.loom/scripts/gh-cached issue view <number> --json labels --jq '.labels[].name' | grep -q '^loom:operator$' \
  && echo "already routed — skip silently" \
  || {
    # $CLAIM=true here (escalation is a changed-hash "comment" row) — claim
    # immediately before mutating, per "Claim discipline (#7617)" above.
    gh api repos/{owner}/{repo}/issues/<number>/labels -f 'labels[]=loom:curating'
    ./.loom/scripts/post-comment.sh <number> --body "<!-- curator:dep-recheck:$CONCLUSION_HASH -->
<!-- curator:orthogonal-block:$ORTHOGONAL -->
**Curator: tracked blocker is stale — the real block is elsewhere**

The Dependencies entry (\`<tracked blocker>\`) is substantively resolved: <evidence>.
This issue is still blocked, but by an unrelated active condition: <the orthogonal
condition, and what would clear it>.

Routing to the operator rather than re-confirming a stale blocker (#6516)."
    gh api repos/{owner}/{repo}/issues/<number>/labels -f 'labels[]=loom:operator'
    gh api -X DELETE repos/{owner}/{repo}/issues/<number>/labels/loom%3Acurating
  }
```

The `curator:orthogonal-block:$ORTHOGONAL` marker plus the terminal
`loom:operator` check bound this to **one** escalation per distinct
condition — a second pass finding the same condition sees the label and skips
silently.

**Behavioral checks** (what a change here must still produce):

| Re-check situation | Required outcome |
|---|---|
| Tracked blocker (an epic) is substantively done but formally open for an unrelated reason — the #20/#22 shape | Escalation: body retracked, comment posted, `loom:operator` applied. **Never** "no action needed" |
| Tracked blocker genuinely still active, nothing else changed | Ordinary suppression, unchanged — silent skip inside the window, heartbeat outside it. **No** escalation |
| Same orthogonal condition, second pass | Silent skip via the `loom:operator` terminal check — exactly one escalation per condition |
| Orthogonal condition clears, tracked blocker still stale | `ORTHOGONAL` empties, the hash changes again, the ordinary "changed conclusion" comment fires |

**This does not consume the reserved #4967 counter above** (*N unchanged
confirmations of the same blocker*; it does not exist). This branch fires on the
first pass naming a different active condition: a change of identity, no tally.

## Repairing `loom:decision-malformed` (#10057)

The operator UI bounces a `loom:operator` decision lacking a valid fenced
`decision` block (one-line question, 1-2 lines context, 2-4 ranked options each
with a why), swapping in `loom:decision-malformed` and commenting
`<!-- loom-ui:decision-bounce -->`. Query `gh issue list --label loom:decision-malformed`; include them even
with `loom:operator`. Read body, escalation comment, and bounce comment, then:

- **Real operator call**: build the decision JSON from options already in the
  thread (never invent options), post `<!-- loom:curator-decision-repair -->`,
  then `loom-daemon operator-decision apply <number>` (clears the bounce label).
  Same for a prose decision on a `loom:operator` issue you touch, if faithful.
- **No real operator call**: remove the label, comment why, and re-route per
  `label-state-machine.md` (normal flow or a human-gated park).
- **No-loop guard**: a decision-bounce comment newer than your repair marker means
  the repair bounced. Comment once and leave it alone.

## Revising a Champion send-back (#10753, #11860)

Champion's revise verdict swaps `loom:curated` for `loom:triage` and posts `Champion Review: NEEDS REVISION` with `<!-- champion:revise:body-<H> -->`. On any `loom:triage` issue, check first: it is **unanswered** while `<H>` hashes the current title + body (pre-#11860: `champion:proposal-verdict:body-<H>`):

```bash
J=$(gh issue view <N> --json title,body)   # Champion's hash; markers from TRUSTED comments only (#9548)
H=$(printf '%s\n%s' "$(jq -r '.title // ""' <<<"$J")" "$(jq -r '.body // ""' <<<"$J")" | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-16)
loom-daemon forge trusted-comments --fetch <N> --gh-shape | jq -r '.[].body' | grep -qE "champion:(revise|proposal-verdict):body-$H" && echo UNANSWERED
```

Claim an unanswered send-back (`loom:curating`) and read the findings in the trusted comment's first bullet list.
If the body contains a fenced `decision` block, run `./.loom/scripts/premise-check.sh --issue <N>`
before revising and follow the premise gate's non-zero exits above. Other send-backs skip that gate.

- **Revise within a verified approval.** On exit `0` with `RESOLUTION=approved` and the block still present,
  first check the requested change against the approved scope. A material change takes the ranked decision
  path below for a new ruling. For a clarification in a round that permits revision, answer each finding
  by name with evidence from `origin/main` in a dated `## Revision` comment. Put the posted reply's
  permalink on one standalone body line, `<!-- loom:revision-comment=<permalink> -->`, replacing
  any previous revision reference. Reuse the same reply when retrying this send-back.
  Champion hashes the reference with the body and reads the reply on its next evaluation.
  The approval's scope digest ignores the standalone line. Before normal curation completion, run
  `./.loom/scripts/premise-check.sh --issue <N> --no-cache` and confirm exit `0` with `RESOLUTION=approved`.
- **Revise an ordinary send-back.** Edit the body, never only comment (an unchanged body is a failed round). Fix each finding
  (verify against `origin/main`) or refute it with evidence, then append a
  dated `## Revision` section answering each by name. If the issue is a split
  parent (it has children, all closed) and the revision adds work the
  children do not cover, also add `<!-- loom:split-rescoped -->` alone on its
  own line in the body, outside any code fence (#15242): without it
  `forge parent split-state` reads `SPLIT_ALL_CLOSED` and the Builder refuses
  the parent. Never add it to a pure tracker. Then use the completion recipe. Run `loom-daemon curation-complete` to add `loom:curated` before releasing the claim.
- **Split** an oversized issue per "Decomposing Oversized Issues", then park
  the parent on its children:
  `loom-daemon park-record apply --issue <N> --blocked-by <children> --by
  curator --remove-label loom:triage --remove-label loom:curating`. If the
  parent body carries `<!-- loom:split-rescoped -->` alone on a line, remove
  that line in the same edit that parks it (#15256; removing it is not the
  content edit a `champion:revision-disposition` round forbids): the marker describes a
  revision the new children supersede, and a stale one makes `forge parent
  split-state` print `NOT_SPLIT` once the new children close, so the Builder
  is re-dispatched onto an empty parent (the #13635 loop).
- **Close** an obsolete, duplicate or wrong-approach one.
- **A PO-level call**: `loom-daemon operator-decision apply` with 2-4 ranked
  options (`.loom/docs/operator-decision.md`), then remove `loom:triage`.

**Guide-converted parks (#10936):** Guide moves a `loom:blocked` issue parked only as "awaiting (Architect) revision" / "awaiting a design epic" (no named blocker) onto this path: `loom:triage`, park record removed, and a `Guide: NEEDS REVISION` comment carrying the same `champion:revise:body-<H>` marker. Treat it exactly like a Champion send-back; the park reason in that comment is the finding. Rule: [Awaiting-Revision Parks → Revise Path](../../loom-guide/references/guide-unblocking-pr.md#awaiting-revision-parks--revise-path-10936).

A routing comment carrying `<!-- champion:revision-exhausted -->` is the
**final round**: prefer a split, close or decision to a marginal edit. A
preference or authority failure goes to the operator; a factual one gets a
`<!-- champion:revision-disposition -->` round: close, split or file a decision,
never edit. Champion's `PRIOR_REJECTIONS` bounds the rounds: `.loom/docs/promotion-throughput.md`.

## Operator-held issues: no Curator action (#11861)

`loom:operator` is a no-op for every role. The two procedures that acted on it
are retired: "Checking Operator-Held Premises" (#6849, which commented when a
parked reference closed) and "De-escalating Fact-Based Champion Escalations"
(#7650, which removed the label). A dependency-only wait is a `loom:blocked`
park (nothing lifts it automatically since #11301); everything left on
`loom:operator` waits for a human, who removes the label.
`loom:decision-malformed` is the exception that is not one: the operator's
bounce hands that item to Curator ("Repairing `loom:decision-malformed`").
