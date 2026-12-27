<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-issue-promo.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 2 of 3** of [`champion-issue-promo.md`](./champion-issue-promo.md).

## Concurrency Guard and Idempotency (`loom:evaluating`)

**Problem this section fixes (#4954)**: an unrevised `loom:architect` proposal re-entering the queue every cycle used to get a **full re-evaluation and a fresh "NEEDS REVISION" comment every single time** — six duplicate comments over ~6.5 hours in the incident that motivated this section — and two evaluations landed comments 40 seconds apart because nothing claimed the issue while it was being evaluated. The same three mechanisms `champion-pr-merge.md`'s Capped-PR Recovery Pass already uses for PRs (idempotency marker, escalation marker, `loom:operator` routing) apply here, adapted with a Curator-style (`loom:curating`) claim label instead of the full Judge-style CAS machinery — proposal evaluation runs seconds to a few minutes, not the review-duration timescale `judge.md`'s stale-claim system is sized for.

**Applies to every proposal evaluated by this file** — `loom:curated`, `loom:architect`, `loom:hermit`, and `loom:auditor` alike — not just the `loom:architect` case that surfaced it.

**There is no silent skip (#11860).** Every evaluation is terminal, so an unchanged body this file already rejected is not skipped: it goes straight to Step 4's bound, which ends in a verdict. Read "The bound without a silent skip" below before changing either half.

**Does not shadow the Epic-Aware Blocker Check (#5211)**: this section's skip
is keyed to a hash of the *proposal's own* title + body, which is exactly
correct for detecting "has the proposal been revised" — but a dependent
citing an epic as a blocker can sit at an unchanged body hash for weeks while
the *epic* underneath it finishes. If the "Epic-aware blocker sub-check"
under criterion 2 runs, it must run on **every** pass regardless of whether
this section's marker matched — the two markers
are independent (`champion:proposal-verdict:body-*` here vs.
`champion:epic-block:*` in `champion-common.md`), and only the latter is
keyed to the blocker's own state, so only the latter can detect a resolved
blocker under an unrevised proposal body.

### Idempotency check (run BEFORE claiming — an already-rejected, unchanged body goes straight to Step 4)

Compute a marker keyed to a **hash of the proposal's own text** (title + body), so a genuine revision always gets a fresh evaluation while an unchanged one is never re-evaluated: no match → evaluate; match → **Step 4 directly** on the verdict already on file (`UNREVISED=yes`).

```bash
ISSUE_NUMBER=<number>

# Cached ("$GH_READ"): a content check. Comments: TRUSTED authors only (#9548):
# every marker below is control, and an outsider can post a well-formed one.
ISSUE_JSON=$("$GH_READ" issue view "$ISSUE_NUMBER" --json title,body,labels | jq --argjson c "$(loom-daemon forge trusted-comments --fetch "$ISSUE_NUMBER" --gh-shape)" '.comments = $c') \
  || { echo "SKIP #$ISSUE_NUMBER: comments unauthenticated (no claim, no verdict)"; exit 0; }

# Portable sha256 (sha256sum on Linux, shasum on macOS) — same fallback shape
# the repo's own scripts use. 16 hex chars is plenty for change detection.
_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum
  elif command -v shasum >/dev/null 2>&1; then shasum -a 256
  else cksum; fi
}
# NOTE: use `printf '%s\n' "$VAR" | jq`, never `echo "$VAR" | jq`, for any
# variable holding captured `gh --json` output. zsh's `echo` builtin
# reinterprets `\n`/`\t` escape sequences by default, so a body/comment string
# containing a literal two-character `\n` inside the JSON gets turned into a
# raw newline before it reaches jq — corrupting the JSON and causing jq to
# fail (or, worse, an `-e ... && echo yes || echo no` construct to silently
# take the "no" branch). See #5094.
BODY_HASH=$(printf '%s\n%s' \
  "$(printf '%s\n' "$ISSUE_JSON" | jq -r '.title // ""')" \
  "$(printf '%s\n' "$ISSUE_JSON" | jq -r '.body // ""')" \
  | _sha256 | awk '{print substr($1, 1, 16)}')
VERDICT_MARKER="<!-- champion:proposal-verdict:body-$BODY_HASH -->"
REVISE_MARKER="<!-- champion:revise:body-$BODY_HASH -->"   # Curator's intake keys on it (#11860)

# Step 4's inputs, computed HERE (#4967) so a marker match can go straight to
# Step 4. Step 4 reuses these same variables.
PRIOR_REJECTIONS=$(printf '%s\n' "$ISSUE_JSON" | jq \
  '[.comments[] | select(.body | contains("Champion Review: NEEDS REVISION"))] | length')
# A human owns the proposal when it carries ANY hold (#8245, #11795):
# loom:operator is Step 4's own terminal state and an operator's park;
# loom:blocked / loom:frozen are parks, which escalating would silently undo.
# All end the pass identically. Registry sets: champion-common.md "Hold set".
HOLDS=$(loom-daemon labels list --property hold --with-retired 2>/dev/null || printf 'loom:blocked\nloom:operator\nloom:frozen'); export HOLDS
OP_HOLDS=$(loom-daemon labels list --property operator_gate --with-retired 2>/dev/null || echo loom:operator); export OP_HOLDS
HELD_BY=$(printf '%s\n' "$ISSUE_JSON" | jq -r \
  '($ENV.HOLDS | split("\n")) as $h | [.labels[].name | select(IN($h[]))] | join(",")')
# A living tracker/hub (<!-- loom:tracker --> alone on a line, outside code fences,
# #10886) is never a promotion candidate: terminal like a hold, never counted.
if printf '%s\n' "$ISSUE_JSON" | jq -e '(.body // "") | gsub("```[\\s\\S]*?```"; "") | test("(^|\n)<!-- loom:tracker -->[ \\t\\r]*(\n|$)")' >/dev/null; then
  HELD_BY="${HELD_BY:+$HELD_BY,}loom:tracker-marker"
fi
ALREADY_ROUTED=$([ -n "$HELD_BY" ] && echo yes || echo no)
UNREVISED=no             # yes: THIS body already failed; Step 4 decides without re-evaluating (#11860)
FORCE_REEVALUATE=no      # set to yes when an escalation was just undone (#5664)
OPERATOR_RULED=no        # set to yes when a human un-parked THIS body revision after its rejection (#8245)

# No self-healing un-escalation (#11861): Pass 0 is retired and a held issue
# (ALREADY_ROUTED) is terminal. FORCE_REEVALUATE stays "no".

if [ "$FORCE_REEVALUATE" = "no" ] && printf '%s\n' "$ISSUE_JSON" | jq -e --arg m "$VERDICT_MARKER" \
     '.comments[] | select(.body | contains($m))' >/dev/null; then
  # This exact revision was already evaluated. Read the verdict from the trusted
  # comments already held (#11902): a second fetch that failed left Step 4 no findings.
  VERDICT_COMMENT=$(printf '%s\n' "$ISSUE_JSON" | jq --arg m "$VERDICT_MARKER" '[.comments[] | select(.body | contains($m))] | last')
  COMMENT_BODY=$(printf '%s\n' "$VERDICT_COMMENT" | jq -r '.body // ""')
  VERDICT_CREATED_AT=$(printf '%s\n' "$VERDICT_COMMENT" | jq -r '.createdAt // ""')

  # Operator un-park (#8245, porting champion-epic.md's #7921): loom:operator
  # removed AFTER this revision's own rejection is a human ruling on THIS body —
  # never re-escalate it, unrevised. Without it the next pass re-escalates: no
  # label distinguishes "ruled on" from "never escalated". A DIFFERENT signal from FORCE_REEVALUATE
  # above (a human's label edit, not a closed dependency) — never fold the two.
  # The actor is not inspected (agents authenticate as the operator); the bot's
  # OWN un-park is excluded by TIME, via the marker classify-dependency-block.sh
  # --apply posts right after removing the label. Why not the epic path's
  # presence-based BOT_UNESCALATABLE: docs/design/champion-epic-guard-invariants.md
  # in the Loom repository (maintainer notes; not shipped).
  BOT_UNESCALATED_AT=$(printf '%s\n' "$ISSUE_JSON" | jq -r \
    '[.comments[] | select(.body | contains("<!-- champion:proposal-unescalated")) | .createdAt] | max // ""')
  UNPARKED_AT=$(gh api "repos/{owner}/{repo}/issues/$ISSUE_NUMBER/timeline" --paginate \
    --jq '($ENV.OP_HOLDS | split("\n")) as $o | .[] | select(.event == "unlabeled" and (.label.name | IN($o[]))) | .created_at' \
    | sort | tail -n 1)
  # Unknown inputs fail OPEN, never closed (#7965's rule): an empty
  # VERDICT_CREATED_AT is an unknown time, and `> ""` matches ANY un-park.
  if [ -n "$UNPARKED_AT" ] && [ -n "$VERDICT_CREATED_AT" ] \
     && [[ "$UNPARKED_AT" > "$VERDICT_CREATED_AT" ]] \
     && { [ -z "$BOT_UNESCALATED_AT" ] || [[ "$UNPARKED_AT" > "$BOT_UNESCALATED_AT" ]]; }; then
    OPERATOR_RULED=yes
  fi

  if [ "$ALREADY_ROUTED" = "yes" ]; then
    # Already terminal: a hold is a verdict (blocked / operator) or a freeze.
    echo "#$ISSUE_NUMBER is held by $HELD_BY — already terminal (no comment, no claim)"
  elif [ "$OPERATOR_RULED" = "yes" ]; then
    # A human answered this revision's escalation by un-parking it (#8245):
    # evaluate afresh; Step 4 never re-escalates this body.
    echo "#$ISSUE_NUMBER: loom:operator removed at $UNPARKED_AT, after this revision's rejection — re-evaluating; body $BODY_HASH is never escalated again"
  else
    # No silent skip (#11860): Step 4 decides on the verdict already on file.
    UNREVISED=yes
    echo "#$ISSUE_NUMBER unchanged since its verdict at $BODY_HASH — straight to Step 4's bound"
  fi
fi
```

`ALREADY_ROUTED=yes`: **stop here** — no comment, no claim; the hold is already a terminal state. Otherwise claim. `UNREVISED=yes` then goes **straight to Step 4**, skipping Steps 1–3 (the text is unchanged, so the verdict is too); `OPERATOR_RULED=yes` goes to Step 1 for a full evaluation.

#### Why a body hash and NOT the issue's `updatedAt` (#4966)

`updatedAt` is **self-invalidating**: posting the verdict comment bumps it, so a marker keyed to it never matches and every pass re-evaluates and re-comments. A hash of title + body changes only when the proposal is edited; comments, label churn and Champion's own verdict leave it alone. Claim staleness has the same trap and the same fix, an anchor Champion's own write does not bump: the label's `labeled` timeline event (Claim below; `judge.md` and `daemon-reference.md` "Stale-claim reconciliation" for `loom:reviewing`/`loom:treating`). Never use `updatedAt` for either.

#### The bound without a silent skip (#4967, #11860)

**Read this before editing either half.** The idempotency check and Step 4's bound are coupled. #4966's real skip once made Step 4 unreachable for an unrevised proposal, so it never escalated (#4967); a per-skip tally (`champion:unrevised-skips`) fixed that, and #11860 removed both: a skip left the issue `loom:curated` with no verdict, and a body-hash counter would never advance anyway, because Curator's revise always changes the hash.

**`PRIOR_REJECTIONS` is the one counter.** It counts every posted `Champion Review: NEEDS REVISION` comment, across revisions, and never resets. An unchanged body (`UNREVISED=yes`) counts as a failed round and goes straight to Step 4's bound. Invariants a future edit must preserve:

- **Every evaluation ends in a verdict**: promote, revise, block or escalate (or the premise-false close). None leaves the issue `loom:curated` with no verdict.
- **Comment budget for an unrevised proposal is at most 4**: one `NEEDS REVISION`, the final-round and disposition rounds, one escalation (#10753).
- **Escalation goes through the claim.** `UNREVISED=yes` falls through to the Claim step and the verdict-time recheck, so two concurrent passes cannot post two escalations.
- **`ALREADY_ROUTED=yes` short-circuits everything.** A proposal carrying `loom:operator`, `loom:blocked` or `loom:frozen` (#8245, #11795) is already terminal: never re-escalated (Pass 0's un-escalation is retired, #11861).
- **An un-park is a ruling on the current revision (#8245).** `OPERATOR_RULED=yes` re-evaluates but never re-escalates this body. Two preconditions keep that safe: a non-empty `VERDICT_CREATED_AT` (an empty one is an unknown time, and `> ""` matches any historical un-park), and an `UNPARKED_AT` newer than `BOT_UNESCALATED_AT`, so Champion's own un-escalation cannot masquerade as a human's (see `docs/design/champion-epic-guard-invariants.md` in the Loom repository; maintainer notes, not shipped).
- **Escalation is gated on the finding's *kind*** (#5664): Step 4's dependency-timing gate blocks, rather than escalates, an open non-cycle dependency.

`LOOM_MAX_UNREVISED_EVALUATIONS` (default **2**): the `PRIOR_REJECTIONS` count at which Step 4's bound applies.

#### A Curator-appended `## Revision` section is an ordinary body edit, not a special case (#7650, #10753)

Two Curator paths revise a proposal by appending a dated `## Revision` section to its body: "De-escalating Fact-Based Champion Escalations" (#7650, which also removes `loom:operator`) and "Revising a Champion send-back" (#10753, #11860, which puts `loom:curated` back). Neither needs Champion-side code. `BODY_HASH` hashes `.title` + `.body` verbatim, so any appended text gives a new `VERDICT_MARKER`; the Idempotency check finds no comment carrying it, and the next pass evaluates fresh, as if a human had edited the proposal. `tests/test-classify-dependency-block.sh` checks that the hash changes when a `## Revision` section is appended.

### Claim (staleness-aware, run only when NOT skipped above)

The staleness check below (`check-evaluating-staleness.sh`) is the SAME script the
"Pass 0b: Stale `loom:evaluating` Claim Re-Scan" section uses (see above, and
`champion.md`'s Priority 2/3 discovery notes) — one implementation of "how old
is this labeled event", never two copies that can drift apart (#6828):

```bash
ISSUE_NUMBER=<number>

# check-evaluating-staleness.sh does its own plain (uncached) `gh issue view` +
# timeline read for claim arbitration — never "$GH_READ" (mirrors judge.md's
# rule for its Stale Claim Check: a stale cache would reintroduce the
# double-claim race #4954 closed).
STALE_OUT=$(./.loom/scripts/check-evaluating-staleness.sh --issue "$ISSUE_NUMBER"); STALE_RC=$?
DECISION=$(printf '%s\n' "$STALE_OUT" | sed -n 's/^DECISION=//p')
CLAIM_AGE_MIN=$(printf '%s\n' "$STALE_OUT" | sed -n 's/^AGE_MIN=//p')

if [ "$STALE_RC" -eq 1 ]; then
  # Usage/environment error (e.g. a `gh` call failed) — fail safe: proceed to
  # claim as though no concurrent claim existed, exactly like the pre-#6828
  # inline check did when its own `gh` calls could not resolve a timestamp.
  echo "WARNING: could not determine #$ISSUE_NUMBER's loom:evaluating staleness ($STALE_OUT) — proceeding to claim"
elif [ "$DECISION" = "FRESH" ]; then
  echo "#$ISSUE_NUMBER already claimed by a concurrent evaluation (${CLAIM_AGE_MIN}m ago) — skipping, not stomping"
  # Continue the batch to the next issue.
elif [ "$DECISION" = "STALE" ]; then
  echo "Reclaiming stale loom:evaluating claim on #$ISSUE_NUMBER (age ${CLAIM_AGE_MIN}m >= ${LOOM_STALE_EVALUATING_MINUTES:-45}m) — a prior Champion pass likely died mid-evaluation"
fi
# DECISION=NOT_PRESENT (STALE_RC=10) means no concurrent claim exists at all — fall straight through to claiming, same as before.

gh issue edit "$ISSUE_NUMBER" --add-label "loom:evaluating"
```

**Post-claim candidacy recheck (#11989).** The claim only says nobody else is
evaluating *right now*. Your candidate list was read earlier, so another
Champion (this host's next tick, or a peer host's) may have claimed, decided
and released this issue in between: on one issue (2026-10-15) one host promoted
the issue and released its claim at 00:01:59Z, and a second host, working from
the same stale list, claimed it at 00:02:00Z and promoted it again, with a
second approval comment. Right after claiming, re-read the issue **uncached**
(plain `gh`, never `"$GH_READ"`) and step back if a verdict already landed:

```bash
POST_CLAIM=$(gh issue view "$ISSUE_NUMBER" --json state,labels \
  --jq '[.state, ([.labels[].name] | join(","))] | @tsv')
if ! printf '%s\n' "$POST_CLAIM" | awk -F'\t' '
     $1 != "OPEN" { exit 1 }
     $2 ~ /(^|,)loom:(issue|building|operator|blocked|frozen)(,|$)/ { exit 1 }
     $2 !~ /(^|,)loom:(curated|architect|hermit|auditor)(,|$)/ { exit 1 }'; then
  gh issue edit "$ISSUE_NUMBER" --remove-label "loom:evaluating"
  echo "#$ISSUE_NUMBER was decided since discovery ($POST_CLAIM) — claim released, skipping"
  # Continue the batch to the next issue. No comment, no other label.
fi
```

A label claim is not a compare-and-swap: two passes that both find no claim in
the same second both add it. The recheck above closes the sequential case,
which is the one observed; the simultaneous one stays possible and is caught
by the verdict-time recheck below only when the other pass has already
written its verdict.

`LOOM_STALE_EVALUATING_MINUTES` (default **45**) — named to mirror `LOOM_STALE_REVIEWING_MINUTES`/`LOOM_STALE_TREATING_MINUTES`; longer than a Champion step's 30-minute timeout (#11909), so a running promotion step's claim never reads as stale. `check-evaluating-staleness.sh` reads the same env var (or an explicit `--threshold-minutes`) for its own default.

**Release the claim** — `--remove-label "loom:evaluating"` — as part of the SAME command that writes the verdict (promote, revise, block or escalate) in Steps 3/4 below, never as a separate call. This keeps "claimed but no verdict written yet" the only window where the label is genuinely in flight.

### Verdict-time recheck (immediately before writing the outcome)

Before posting a verdict comment and writing labels in Step 3 or Step 4, re-read labels one more time — this shrinks the race window from the full evaluation duration to the gap between the recheck and the write:

```bash
RECHECK_LABELS=$(gh issue view "$ISSUE_NUMBER" --json labels --jq '[.labels[].name] | join(",")')
```

If `loom:evaluating` is no longer present (reclaimed as stale by a concurrent Champion pass while you were evaluating), **abort**: do not comment, do not write any label. A later pass will pick this issue up cleanly.

Abort the same way if `RECHECK_LABELS` already carries `loom:issue`, `loom:building`, `loom:operator`, `loom:blocked` or `loom:frozen`: another pass wrote a verdict (or a human placed a hold) while you evaluated (#11989), and a second verdict would only duplicate or contradict it, or override the hold. Release your claim first (`gh issue edit "$ISSUE_NUMBER" --remove-label "loom:evaluating"`), then move on.

---
