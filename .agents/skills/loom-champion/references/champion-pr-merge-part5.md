<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 5 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

```bash
PR_NUMBER=<number>
HOLD_MARKER="<!-- champion:merge-risk-hold -->"

# Reset per PR, FIRST (#6720): it routes the Held-PR Health Pass, so a `true`
# leaked from the previous PR would mis-route this one.
MERGE_BLOCKED_BY_HOLD=false
SELF_RELEASE=false   # #12950: set only by "Self-release" below, never by this precheck
SELF_RELEASE_BLOCK=""
PROTECTED_MERGE_BLOCK=""   # #16712: set only by "Self-release" step 1 on ADMIT
PROTECTED_MERGE_NOTE=""    # #16712: set only by "Self-release" step 1 on OPERATOR / WAIT

# "0. PR facts" — this pass's live read, NOT "$GH_READ": it gates the merge.
# Comments are TRUSTED authors only (#9548, `.loom/docs/comment-trust.md`): an
# outsider's marker, release phrase or ✅ is prose. No facts -> skip the PR.
CHAMPION_KEY=$(git rev-parse --path-format=absolute --git-common-dir | sha256sum | cut -c1-12)
PR_JSON=$(cat "/tmp/loom-champion/$CHAMPION_KEY/facts-pr-$PR_NUMBER.json") \
  || { echo "SKIP #$PR_NUMBER: no PR facts — no merge, no comment"; MERGE_BLOCKED_BY_HOLD=true; continue; }

# `startswith`, not `contains`: a later comment may quote the marker in prose;
# selecting it would lose HOLD_HEAD (#5371).
HOLD_BODY=$(jq -r --arg m "$HOLD_MARKER" \
  '[.comments[] | select(.body | startswith($m))] | last | .body // ""' <<<"$PR_JSON")

# ONE definition of "an operator release instruction", shared by release paths
# (b) and (f) so the two can never drift (#12594). **Instruction-shaped
# phrasing, mechanically enforced**: the trigger phrase must OPEN the comment's
# leading clause (the first sentence of its first line, minus an optional
# "@mention " / "please " courtesy prefix), and that clause must not be a
# question. A plain substring match is not good enough — it reads "please do
# NOT merge anyway", "do not clear the hold yet" and "is it ok to merge?" as
# release signals, i.e. it releases the hold on the very comments where a human
# just reinforced it. Anchoring is what rules those out: any negation or
# interrogative lead-in ("do not", "don't", "never", "can we", "should I")
# necessarily sits *before* the phrase, so the phrase is no longer the leading
# clause. Prepended to a jq program: `jq "$RELEASE_DEFS"'<program>'`.
RELEASE_DEFS='
  def lead: sub("^[[:space:]]+"; "") | split("\n")[0]
    | match("^[^.?!]*[.?!]?").string
    | sub("^@[A-Za-z0-9_-]+[[:space:]]+"; "")
    | sub("^please[[:space:]]*,?[[:space:]]*"; ""; "i");
  def is_release_instruction: lead as $l
    | ($l | test("\\?[[:space:]]*$") | not)
    and ($l | test("^(clear|clearing|cleared|lift|lifting|lifted|override|overriding)([[:space:]]+(this[[:space:]]+|the[[:space:]]+)?hold\\b|[[:space:]]*[:,.—-]|[[:space:]]*$)|^merge[[:space:]]+(it[[:space:]]+)?anyway\\b|^ok[[:space:]]+to[[:space:]]+merge\\b|^proceed[[:space:]]+with[[:space:]]+(the[[:space:]]+)?merge\\b"; "i"));
'

if [ -z "$HOLD_BODY" ]; then
  PRIOR_HOLD=false          # never held — today's behavior, unchanged
  HOLD_AT=""; HOLD_HEAD=""; RELEASE_REASON=""; HOLD_OVERRIDE=false
  MANUAL_RELEASE_SINCE_HOLD=false   # no prior episode, so nothing to release (#7048)
else
  PRIOR_HOLD=true
  HOLD_OVERRIDE=false
  HOLD_AT=$(jq -r --arg m "$HOLD_MARKER" \
    '[.comments[] | select(.body | startswith($m))] | last | .createdAt' <<<"$PR_JSON")
  # Persisted state written by the hold template below:
  #   <!-- champion:hold-state head=<sha> -->
  # Empty for legacy holds posted before that line existed — the timestamp
  # tests below still work, only the force-push test degrades.
  HOLD_HEAD=$(printf '%s' "$HOLD_BODY" \
    | sed -n 's/.*champion:hold-state head=\([0-9a-f]*\).*/\1/p' | head -1)
  RELEASE_REASON=""

  # (a) Durable label override — an explicit human/Judge statement. Unchanged
  #     semantics: it overrides the merge-risk criterion outright (axes are not re-scored).
  if jq -e '[.labels[].name] | any(. == "loom:auto-merge-ok")' >/dev/null <<<"$PR_JSON"; then
    RELEASE_REASON="override: \`loom:auto-merge-ok\` applied"
    HOLD_OVERRIDE=true
  fi

  # (b) An operator comment posted AFTER the hold that explicitly clears it:
  #     an `is_release_instruction` comment (the shared RELEASE_DEFS above —
  #     anchored trigger phrase, not a question). Never a Champion-authored
  #     comment either — Champion must not release its own hold.
  if [ -z "$RELEASE_REASON" ]; then
    CLEARED=$(jq -r --arg at "$HOLD_AT" "$RELEASE_DEFS"'
      [ .comments[]
        | select(.createdAt > $at)
        | select((.body | test("champion:|Automated by Champion role")) | not)
        | select(.body | is_release_instruction)
      ] | last
      | if . == null then "" else "\(.author.login) at \(.createdAt): \(.body | split("\n")[0])" end' <<<"$PR_JSON")
    if [ -n "$CLEARED" ]; then
      RELEASE_REASON="operator comment cleared the hold — $CLEARED"
    fi
  fi

  # (c) Changed circumstances: the diff itself moved since the hold. The head
  #     SHA comparison is the primary test — it catches a force-push/rebase
  #     that leaves commit dates untouched. `committedDate` is the fallback for
  #     legacy holds with no recorded head.
  if [ -z "$RELEASE_REASON" ]; then
    HEAD_SHA=$(jq -r '.headRefOid' <<<"$PR_JSON")
    NEW_COMMITS=$(jq -r --arg at "$HOLD_AT" \
      '[.commits[] | select(.committedDate > $at)] | length' <<<"$PR_JSON")
    if [ -n "$HOLD_HEAD" ] && [ "$HEAD_SHA" != "$HOLD_HEAD" ]; then
      RELEASE_REASON="new head commit ${HEAD_SHA:0:7} (hold was written against ${HOLD_HEAD:0:7})"
    elif [ -z "$HOLD_HEAD" ] && [ "$NEW_COMMITS" -gt 0 ]; then
      RELEASE_REASON="$NEW_COMMITS commit(s) pushed after the hold at $HOLD_AT"
    fi
  fi

  # (d) Changed circumstances: a NEW Judge review landed after the hold (the
  #     "deeper re-review" path). Match Judge's verdict format, not a bare
  #     mention of the word — and Champion's own comments never qualify.
  if [ -z "$RELEASE_REASON" ]; then
    NEW_REVIEW=$(jq -r --arg at "$HOLD_AT" '
      [ .comments[]
        | select(.createdAt > $at)
        | select((.body | test("champion:|Automated by Champion role")) | not)
        | select(.body | test("^[[:space:]]*(✅|❌)|\\*\\*(Approved|Changes Requested)"; "i"))
      ] | last
      | if . == null then "" else "\(.author.login) at \(.createdAt)" end' <<<"$PR_JSON")
    if [ -n "$NEW_REVIEW" ]; then
      RELEASE_REASON="new Judge review after the hold — $NEW_REVIEW"
    fi
  fi

  # (e) A human removed the hold label after the hold (#11416; was #7048's
  #     "respected, still held"). The label is `loom:blocked` since #11861; a
  #     human removal of the pre-#11861 `loom:operator` counts too, so a hold
  #     released before the migration stays released. Proof is a human-identified
  #     `unlabeled` event after HOLD_AT, not bare absence (a failed add is no
  #     release). Bot removals are Champion's own (Step 2,
  #     critical-file "Hold Cleared") and never count, like (b). Computed even
  #     when (a)-(d) fired.
  HOLD_LABEL_NOW=$(jq -r '[.labels[].name] | any(. == "loom:blocked")' <<<"$PR_JSON")
  # A `loom:operator` removal after the capped-hold recommendation (#11905) clears
  # the inbox item, never the hold: only earlier removals can be a release. The
  # FIRST recommendation bounds them: a re-capped PR carries several (#17616).
  REC_AT=$(jq -r '[.comments[] | select(.body | startswith("<!-- champion:capped-hold-recommendation -->"))] | first | .createdAt // ""' <<<"$PR_JSON")
  MANUAL_RELEASE_SINCE_HOLD=false; LABEL_REPAIR=false
  if [ "$HOLD_LABEL_NOW" = false ]; then
    if REMOVED_BY=$(gh api "repos/{owner}/{repo}/issues/$PR_NUMBER/events" --paginate --jq \
      ".[] | select(.event == \"unlabeled\" and (.label.name == \"loom:blocked\" or (.label.name == \"loom:operator\" and (\"$REC_AT\" == \"\" or .created_at <= \"$REC_AT\"))) and .created_at > \"$HOLD_AT\" and .actor.type == \"User\" and ((.actor.login // \"\") | length > 0 and (endswith(\"[bot]\") | not))) | \"\(.actor.login) at \(.created_at)\"" 2>/dev/null); then
      REMOVED_BY=$(tail -n 1 <<<"$REMOVED_BY")
      [ -z "$REMOVED_BY" ] && LABEL_REPAIR=true   # read OK, no removal on record
    else
      REMOVED_BY=""   # unread: neither release nor repair this pass
    fi
    if [ -n "$REMOVED_BY" ]; then
      MANUAL_RELEASE_SINCE_HOLD=true
      [ -z "$RELEASE_REASON" ] && RELEASE_REASON="the hold label removed by $REMOVED_BY"
    fi
  fi
fi

# (f) Operator-named release condition (#12594). A trusted comment opening with
#     `<!-- loom:release-condition -->` (the condition text follows, on that
#     line or the next) binds like a hold until a LATER comment closes it.
#     Latest condition wins (an amendment replaces it; a closing comment older
#     than the newest condition does not close it). It needs no prior hold
#     marker, and it overrides release paths (b)-(e) — a new head, a Judge
#     re-review, a label removal or an unrelated clearing comment must not drop
#     an operator's condition — but NOT `loom:auto-merge-ok` (a), the explicit
#     human override. Champion never decides a condition is met.
#
#     What CLOSES it: a trusted comment after the condition, by a person — an
#     App-spelled author (`x[bot]`) never counts, so an unattended fleet role
#     cannot record an operator's condition as met — not Champion-authored, that
#     either
#       - opens with `<!-- loom:release-condition-met -->`, or
#       - is a release instruction (RELEASE_DEFS: `clear the hold — …`,
#         `override: …`, `ok to merge — …`) whose body CITES the condition
#         (the word "condition" anywhere in it). That is the operator's own
#         form — "the hold may be cleared by a comment beginning `clear the
#         hold —` that cites it" — and the same phrase the daemon redraws a
#         held-at-head PR on (#12901). A `clear the hold` that does not cite
#         the condition releases only the merge-risk hold, which (f) then
#         re-imposes (the condition stays open, and is named in the notice).
#     The Champion exclusions differ by direction, on purpose: a CONDITION is
#     ignored only when Champion signed it (`*Automated by Champion role*`) —
#     the broad `champion:` test would void an operator's condition that
#     quotes a marker name, which fails open; a CLOSING comment is ignored on
#     the broad test, which fails closed.
COND_AT=$(jq -r '
  [ .comments[]
    | select((.body | test("Automated by Champion role")) | not)
    | select(.body | startswith("<!-- loom:release-condition -->")) ] | last | .createdAt // ""' <<<"$PR_JSON")
OPEN_CONDITION=false; COND_TEXT=""
if [ -n "$COND_AT" ]; then
  COND_MET=$(jq -r --arg at "$COND_AT" "$RELEASE_DEFS"'
    [ .comments[]
      | select(.createdAt > $at)
      | select(((.author.login // "") | endswith("[bot]")) | not)
      | select((.body | test("champion:|Automated by Champion role")) | not)
      | select(.body | startswith("<!-- loom:release-condition-met -->")
                      or (is_release_instruction and test("\\bcondition"; "i"))) ] | length' <<<"$PR_JSON")
  if [ "$COND_MET" -eq 0 ]; then
    OPEN_CONDITION=true
    COND_TEXT=$(jq -r --arg at "$COND_AT" '
      [ .comments[] | select(.createdAt == $at)
        | select(.body | startswith("<!-- loom:release-condition -->")) ] | last | .body
      | ltrimstr("<!-- loom:release-condition -->") | split("\n")
      | map(gsub("^[[:space:]]+|[[:space:]]+$"; "")) | map(select(length > 0)) | .[0:3] | join(" ")' <<<"$PR_JSON")
  fi
fi
# The label is read here, not through HOLD_OVERRIDE: with no hold marker (a)
# never ran, and `loom:auto-merge-ok` must override a condition either way.
if [ "$OPEN_CONDITION" = true ] \
   && ! jq -e '[.labels[].name] | any(. == "loom:auto-merge-ok")' >/dev/null <<<"$PR_JSON"; then
  PRIOR_HOLD=true
  RELEASE_REASON=""
  MANUAL_RELEASE_SINCE_HOLD=false   # a human label removal does not satisfy the condition
  LABEL_REPAIR=false                # the condition, not Champion's marker, is the hold
else
  OPEN_CONDITION=false              # closed, or overridden by the label: the rows below apply as usual
fi

if [ "$PRIOR_HOLD" = true ] && [ -z "$RELEASE_REASON" ] && [ "$SELF_RELEASE" != true ]; then
  # Not final yet (#12950): this is the first pass through the block, so
  # SELF_RELEASE is false. "Self-release" below judges a held PR's axes too and,
  # only if it clears, sets RELEASE_REASON and resets MERGE_BLOCKED_BY_HOLD.
  MERGE_BLOCKED_BY_HOLD=true
  if [ "$OPEN_CONDITION" = true ]; then
    # Name the condition once per condition comment (idempotent: the marker
    # carries the condition's createdAt, so an amendment posts a new notice).
    COND_MARKER="<!-- champion:release-condition-hold cond=$COND_AT -->"
    if ! jq -e --arg m "$COND_MARKER" '[.comments[].body] | any(startswith($m))' >/dev/null <<<"$PR_JSON"; then
      ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$COND_MARKER
**Champion: Holding for an Operator Release Condition**

Not merging: an operator-named release condition is still open — $COND_TEXT

It survives new pushes, re-reviews, label removal and clearing comments that do not cite it. A person (not a fleet App) closes it with a comment that opens \`clear the hold — <evidence>\` and names the release condition it meets, or with one that opens with \`<!-- loom:release-condition-met -->\` followed by the evidence. \`loom:auto-merge-ok\` still overrides. Champion never decides a condition is met.

---
*Automated by Champion role*" >/dev/null 2>&1 || true
    fi
    echo "STICKY HOLD: #$PR_NUMBER has an open operator release condition ($COND_TEXT) — not merging"
  fi
  # Label missing, no removal on record: restore it, so a sticky-held PR
  # never reads as plain approved and stays in the census (#11416).
  [ "$LABEL_REPAIR" = true ] && loom-daemon park-record apply --pr "$PR_NUMBER" \
    --reason "champion merge-risk hold" --by champion >/dev/null 2>&1 || true
  [ "$OPEN_CONDITION" = true ] || echo "STICKY HOLD: #$PR_NUMBER was held at $HOLD_AT and nothing has changed since — not merging"
  # Post NOTHING (the hold notice is already on the PR — see Hold behavior's
  # idempotency guard) and do NOT merge this PR this pass, whatever the axes say.
  #
  # #6720: do NOT `continue` / drop the PR here. A hold governs *merging*, not
  # *health reporting* — the mergeable criterion (conflict), recency (recency) and ci-green (CI) are
  # mechanical states with their own automated remedies and MUST still be
  # evaluated. Fall through to "Held-PR Health Pass" below; only the critical-files criterion
  # and Steps 2-3 (comment + merge) are skipped.
fi
```

**Outcomes** — exactly these, and nothing else:

| Precheck result | What the `merge-risk` criterion does |
|---|---|
| `PRIOR_HOLD=false` | Judge the four axes normally. No behavior change from before #4742. |
| `PRIOR_HOLD=true`, no `RELEASE_REASON`, "Self-release" clears (#12950) | The `merge-risk` criterion **PASS**: no kept-set path is touched and the confidence is at or above the threshold. Continue to `critical-files`. Step 2's reversal block **and** self-release block are **mandatory**. |
| `PRIOR_HOLD=true`, no `RELEASE_REASON`, kept set, protected-merge `ADMIT` (#16712) | The `merge-risk` criterion **PASS** on mechanical evidence ([`champion-protected-merge.md`](./champion-protected-merge.md)): `RELEASE_REASON` names the safeguards. Step 2's reversal block **and** `PROTECTED_MERGE_BLOCK` are **mandatory**; Step 3 runs with `EXPECTED_HEAD=$PROTECTED_MERGE_HEAD`. `OPERATOR` (a grant widening) or `WAIT` (evidence missing) keeps the hold, and the hold bullet names which. |
| `PRIOR_HOLD=true`, no `RELEASE_REASON`, "Self-release" does not clear | **HOLD the merge, silently.** The PR is not merged this pass regardless of how the axes read this tick, and no comment is posted (anti-spam guard already covers it). It is **not** skipped, though: `MERGE_BLOCKED_BY_HOLD=true` routes it to the **Held-PR Health Pass** (#6720), which still evaluates the `mergeable`, `recency` and `ci-green` criteria. |
| `OPEN_CONDITION=true` (#12594), no `loom:auto-merge-ok` | **HOLD the merge** whatever (b)-(e) and the axes say — `PRIOR_HOLD=true`, `RELEASE_REASON=""`, `MERGE_BLOCKED_BY_HOLD=true`, even with no hold marker on the PR. The notice names the condition (once per condition comment). Closed only by a later trusted comment from a person (never an `x[bot]` author, never Champion) that opens with `<!-- loom:release-condition-met -->`, or that is a release instruction (`clear the hold — …`, `override: …`, `ok to merge — …`) citing the condition (the word "condition" in its body); then the rows below apply as usual. A clearing comment that does not cite it releases nothing: the condition is the hold. |
| `PRIOR_HOLD=true`, released by `loom:auto-merge-ok` (`HOLD_OVERRIDE=true`) | The `merge-risk` criterion **PASS** by override — the axes are not re-scored. Continue to `critical-files`. Step 2's reversal block is **mandatory**. |
| `PRIOR_HOLD=true`, released by (b), (c), (d), or (e) | Re-judge the four axes normally. Now green -> **PASS**, continue to `critical-files`, and Step 2's reversal block is **mandatory**. Still red **and** `MANUAL_RELEASE_SINCE_HOLD=true` **and** the concern is byte-identical to the prior hold's bullet -> **PASS** the same way: a human released exactly that concern (#11416); "Hold behavior"'s first branch executes it (no notice, no label). When your concern *is* the one on record, copy the prior bullet verbatim; write a new bullet only for a concern it does not name. Still red otherwise -> the hold persists: `MERGE_BLOCKED_BY_HOLD=true`, "Hold behavior" below (at a NEW head it posts its notice for that head, #14833, so the `--release-hold` marker stays current), then the **Held-PR Health Pass**. |

**Once released, stays released.** A release signal is consumed by the change
itself, not by a counter: after a new commit lands, later ticks keep seeing
`HEAD_SHA != HOLD_HEAD` and are free to re-judge. That is correct — the hold was
written against a diff that no longer exists. What can never happen is a merge of
the *same* diff on a *different* read.

**Champion cannot release its own hold by re-reading it.** The one exception is "Self-release" (#12950), which is not a stored signal: it is a fresh decision each pass behind the deterministic kept-set check, and no earlier self-release comment is ever read back as one. Every release test (a)-(e) excludes comments
containing `champion:` or `*Automated by Champion role*`. A hold is released by a
human/Judge signal or by the code moving — never by Champion talking to itself.
That exclusion is also what keeps Champion's own rejection/janitor comments from
tripping release path (b) or (d). Path (f) applies it to the comment that
*closes* a condition (fail-closed), but only the `*Automated by Champion role*`
signature to the comment that *opens* one: a condition an operator wrote is not
voided because it quotes `champion:merge-risk-hold` (that would fail open). A
condition is also closed only by a person's comment — an App-spelled author
(`x[bot]`, how `forge trusted-comments --gh-shape` spells the fleet's own
Apps) is trusted to hold, never to record an operator's condition as met.

**Edge cases the precheck already covers** (no extra handling needed):

- **Several hold comments from different ticks** — only the *latest* one matters
  (`| last`); the count is irrelevant, and the marker's presence is what binds.
  The idempotency guard is head-scoped to that latest notice (#14833): a repeat
  tick at the head it records is quiet, while a red verdict at a NEW head posts
  a fresh notice for that head — exactly one notice per held head, so the
  `champion:hold-state` marker `--release-hold` reads never goes stale while
  the hold stands.
- **Force-push that leaves commit dates untouched** — caught by the head-SHA
  comparison, which is why the hold records `champion:hold-state head=<sha>`.
  Legacy holds without that line fall back to `committedDate`, so a same-date
  force-push keeps them held (fail-safe, the conservative direction).
- **PR closed and reopened** — comments survive, so the hold survives with them.
  A reopened PR is re-held until a real release signal appears.
- **A comment that *reinforces* or merely *asks about* the hold** — `Please do NOT
  merge anyway until QA signs off`, `Do not clear the hold yet`, `Is it ok to
  merge?` — is **not** a release signal. Path (b) matches the trigger phrase only
  as the leading clause of a non-interrogative first sentence, so a negation or a
  question lead-in (which must precede the phrase) fails the anchor. The
  conservative direction is preserved: an unrecognized phrasing leaves the hold in
  force, which costs one human merge; a false release costs a bad auto-merge.
- **A human `--remove-label loom:blocked` IS release (e) (#11416, #11861)** — before,
  #7048 only stopped the label being reasserted while the precheck still
  refused the PR, so it sat as plain `loom:pr`, unmerged and out of the census
  (#10280). Only a positively identified human counts (`actor.type == "User"`, non-empty login, no `[bot]` suffix); type `Bot`, a `[bot]` login, or a null/missing actor or login is
  not a release, so a failed merge after Step 2 is never read as one. Limit: where agents run under the operator's own user token, the
  two are indistinguishable. A missing label with no human removal after the
  hold is repaired, not released.

**Reversal is one mandatory comment, and the idempotency guard must not eat it.**
Whenever `PRIOR_HOLD=true` and this PR proceeds to merge, Step 2's pre-merge
comment MUST carry the reversal block (`<!-- champion:merge-risk-hold-cleared -->`).
That guard governs **repeat hold notices only**; a hold-to-merge transition is a
distinct, once-per-PR event that must always produce exactly one new comment —
never zero. Build the block here so Step 2 can inject it verbatim:

```bash
# Carried into Step 2. Empty string on the never-held path, so the normal
# pre-merge comment is byte-for-byte what it was before #4742.
if [ "$PRIOR_HOLD" = true ]; then
  HOLD_REVERSAL_BLOCK="<!-- champion:merge-risk-hold-cleared -->
**Reversing a prior merge-risk hold** (held $HOLD_AT):

- **What released it**: $RELEASE_REASON
- **Axis that flipped**: <NAME_THE_PREVIOUSLY_RED_AXIS and the concrete, falsifiable reason it is now green — same bar as the hold comment itself. Write 'n/a — loom:auto-merge-ok override honored, axes not re-scored' ONLY when the release was that label, or 'none — a human removed the hold label for this same concern' ONLY for that (e) outcome.>
- **Original hold concern**: <QUOTE_THE_AXIS_AND_CONCERN_FROM_THE_HOLD_COMMENT>
"
else
  HOLD_REVERSAL_BLOCK=""
fi
```

`$HOLD_REVERSAL_BLOCK` non-empty is also the exact signal that gates the
`loom:blocked` label removal (#5502, #11861) — this precheck already distinguishes
"never held", "held and still bound" (which bails out at the STICKY HOLD
branch above and never reaches here with a merge decision), and "held and
genuinely released", so the label reuses that same computation instead of a
second state-tracking mechanism. The actual `gh pr edit --remove-label` call
lives in Step 2 below, in the same pass that posts this block's text — see
"Step 2: Add Pre-Merge Comment".

"Seems fine now", "re-evaluated, looks OK", or any restatement that would read
the same against the original diff is **not** an acceptable flip rationale — if
you cannot name what changed, the precheck should not have released the hold.

**Hold behavior** — name the **specific** concern, keep `loom:pr`, retry next tick:

```bash
PR_NUMBER=<number>
HOLD_MARKER="<!-- champion:merge-risk-hold -->"
# Head SHA at hold time, recorded in the comment so a later tick can tell
# "the diff moved" from "someone re-read the same diff" (#4742). Reuses the
# sticky-hold precheck's single live read.
HEAD_SHA=$(jq -r '.headRefOid' <<<"$PR_JSON")

# The exact "- **<AXIS>**: <SPECIFIC_CONCERN>" bullet you are about to write
# below — compute it FIRST, so the (e) comparison against the prior hold's
# own bullet runs before deciding anything (#7048, #11416).
CONCERN_BULLET="- **<AXIS>**: <SPECIFIC_CONCERN — name the file/function and what could break>"
BLOCKER_NUMBERS=""   # #10937: open issue/PR numbers the concern names (e.g. "pending verification in #N"); empty if none
PRIOR_CONCERN_BULLET=$(printf '%s\n' "$HOLD_BODY" | grep -m1 -E '^- \*\*.+\*\*:')

# Digest of the effective standing authorizations, for the hold marker (#12933). A
# private-clone seat knows the set only if its dispatching host passed it (#17695); otherwise its
# own daemon would digest the committed set, so the hold is marked unresolved instead and the
# daemon re-reads it until a run that knows the set records a digest.
hold_auth_read() {
  local tier
  HOLD_AUTH=""; HOLD_AUTH_FIELD=""; HOLD_AUTH_UNRESOLVED=""
  tier=$(loom-daemon config get champion.standingAuthorizations --json 2>/dev/null | jq -r '.tier // ""' 2>/dev/null)
  if [ "$tier" = unresolved ] || { [ "${LOOM_PRIVATE_WORKSPACE:-}" = 1 ] && [ "$tier" != dispatcher ]; }; then
    echo "Standing authorizations unresolved in this seat (#17695): no auth= digest recorded"
    HOLD_AUTH_UNRESOLVED="
<!-- champion:standing-auth state=unresolved -->"
    return 0
  fi
  HOLD_AUTH=$(loom-daemon config get champion.standingAuthorizations --digest 2>/dev/null)
  [ -z "$HOLD_AUTH" ] || HOLD_AUTH_FIELD=" auth=$HOLD_AUTH"
}

# Live, uncached re-read of the PR's state immediately before anything is posted
# (#13534): `$PR_JSON` was read earlier in the pass and the assessment can outlast
# a concurrent merge (human `merge-pr.sh`, a second Champion pass), which left
# merged PRs carrying a hold notice + `loom:blocked`. Plain `gh api` (REST), not
# `$GH_READ`: a cached read is exactly the stale read being fixed.
LIVE_STATE=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER" --jq '"\(.merged) \(any(.labels[]; .name == "loom:blocked"))"' 2>/dev/null)
LIVE_MERGED=${LIVE_STATE%% *}; LIVE_BLOCKED=${LIVE_STATE##* }
MERGED_NOTE_MARKER="<!-- champion:merged-before-hold -->"

if [ "$LIVE_MERGED" = true ]; then
  # Merged before the hold could apply: no hold notice, no park record, and a
  # hold that already landed on the merged PR is removed in this same pass.
  echo "PR #$PR_NUMBER merged before the merge-risk hold could apply — no hold"
  if [ "$LIVE_BLOCKED" = true ]; then
    gh api -X DELETE "repos/{owner}/{repo}/issues/$PR_NUMBER/labels/loom%3Ablocked" >/dev/null 2>&1 || true
  fi
  if [ "$("$GH_READ" pr view "$PR_NUMBER" --json comments --jq "[.comments[].body] | any(startswith(\"$MERGED_NOTE_MARKER\"))")" != "true" ]; then
    ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$MERGED_NOTE_MARKER
**Champion: merged before hold could apply** — this PR merged while the merge-risk assessment was still running, so no hold was placed. The concern below was never addressed; file it as a follow-up if it still matters:

$CONCERN_BULLET

---
*Automated by Champion role*"
  fi
  MERGE_BLOCKED_BY_HOLD=true   # nothing left to merge this pass
elif [ "$LIVE_MERGED" != false ]; then
  # Fail closed: an unreadable live state posts nothing; the next tick retries.
  echo "Live state of #$PR_NUMBER unreadable — no hold notice, no label write; retry next tick"
  MERGE_BLOCKED_BY_HOLD=true
elif [ "$MANUAL_RELEASE_SINCE_HOLD" = true ] && [ "$CONCERN_BULLET" = "$PRIOR_CONCERN_BULLET" ]; then
  # Not a hold (#11416): a human removed the hold label for exactly this
  # concern. PASS — continue to critical-files; Step 2's reversal block is mandatory.
  echo "PASS: #$PR_NUMBER — human released this same concern ($RELEASE_REASON)"
else
  # Idempotency guard, HEAD-SCOPED (#14833): comment once per hold episode AT
  # A HEAD, not once per PR. The hold BINDS later ticks (see "Sticky holds").
  # The precheck's HOLD_BODY/HOLD_HEAD are the latest `$HOLD_MARKER` notice and
  # the head it recorded — the same latest-notice read release path (c) uses, so
  # the guard and the release test can never disagree. A notice recorded at
  # THIS tick's head is a repeat tick: quiet. A notice at an older head, or a
  # legacy one with no recorded head, was written against a diff that no longer
  # exists — this tick's red verdict re-holds the PR at a NEW head, so the
  # fresh notice below must post and record `champion:hold-state
  # head=<current>`, or `merge-pr.sh --release-hold` reads the stale head and
  # refuses a valid release at the current one. A NEW concern after a human
  # removal (#11416) always posts: it becomes the hold on record, so the
  # human's next removal releases it instead of looping on a concern they were
  # never shown.
  if [ "$MANUAL_RELEASE_SINCE_HOLD" != true ] && [ -n "$HOLD_HEAD" ] && [ "$HOLD_HEAD" = "$HEAD_SHA" ]; then
    echo "Merge-risk hold already posted for #$PR_NUMBER at this head — hold stands, no comment"
    # #12933: the daemon drew this hold because the standing-authorization
    # digest moved (or a legacy record has none). The hold stands, so record
    # the current digest ONCE at this head — the daemon reads the LAST trusted
    # `champion:hold-state` record — or every later tick redraws it, the no-op
    # loop #12901 removed. Not a notice (no $HOLD_MARKER) and not a release
    # phrase, so the hold on record and the state machine are unchanged.
    hold_auth_read
    RECORDED_AUTH=$(jq -r '[.comments[].body | capture("<!-- champion:hold-state head=[0-9a-f]+(?: auth=(?<a>[0-9a-f]+))?")] | last | .a // ""' <<<"$PR_JSON")
    if [ -n "$HOLD_AUTH" ] && [ "$RECORDED_AUTH" != "$HOLD_AUTH" ]; then
      ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "<!-- champion:hold-state head=$HEAD_SHA auth=$HOLD_AUTH -->
**Champion: hold re-read under changed standing authorizations (#12933)** — re-evaluated at this head; the hold notice above still applies. The digest is recorded so this re-read happens once per policy change."
    fi
  else
    # Standing-authorization digest (#12933): a later change to
    # `champion.standingAuthorizations` differs from it and re-reads this hold once.
    hold_auth_read
    ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "$HOLD_MARKER
<!-- champion:hold-state head=$HEAD_SHA${HOLD_AUTH_FIELD} -->${HOLD_AUTH_UNRESOLVED}
**Champion: Holding for Human Merge**

Judge-approved and passing the mechanical safety criteria, but not
auto-merging:

$CONCERN_BULLET${PROTECTED_MERGE_NOTE:-}

**Next steps** — this hold stays in force until one of these happens; Champion re-reading the same diff will **not** clear it:
- A human releases it and merges in one audited step: \`./.loom/scripts/merge-pr.sh $PR_NUMBER --release-hold\` (#13517). It refuses if the head moved since this hold or the Judge approval, and posts a comment naming you and the approved head. Bare \`merge-pr.sh\` still refuses \`loom:pr\` + \`loom:blocked\` together (#8112)
- Or applies \`loom:auto-merge-ok\` to override the hold; Champion merges on the next tick
- Or comments here to clear it explicitly — **start the comment with the instruction**: \`clear the hold — <why>\`, \`cleared: <why>\`, \`override: <why>\`, \`merge anyway, <why>\`, \`ok to merge — <why>\`. Phrasing that only mentions those words later in a sentence, negates them (\`do not merge anyway\`), or asks about them (\`is it ok to merge?\`) deliberately does **not** release the hold, and neither does a bare 'looks fine'
- Or the situation actually changes: a new push that narrows the concern, or a deeper Judge re-review

Whichever path releases it, Champion will post a comment naming what changed before it merges.

Keeping \`loom:pr\`. This PR stays in the queue and is re-checked each tick against the release conditions above.

---
*Automated by Champion role*"
  fi

  # loom:blocked + a reason-only park record (#11861, was loom:operator #5502),
  # applied alongside the marker above. Idempotent (the record is written once
  # per reason, the label only when missing), so safe every tick the hold
  # binds. Beside loom:pr with the marker it is Champion's own hold: the one
  # exception to the verdict-label invariant, served by `pr-queue --role
  # champion`, so the release precheck still fires each tick. Never applied in
  # place of loom:pr.
  loom-daemon park-record apply --pr "$PR_NUMBER" --reason "champion merge-risk hold" \
    --by champion >/dev/null 2>&1 || true
  # #10937: when the concern names an OPEN issue/PR, record it too (the extra
  # record is inert: Guide skips a standing Champion hold; a closed or
  # unnamed blocker makes `apply` refuse, leaving today's record). Never a release.
  for N in $BLOCKER_NUMBERS; do loom-daemon park-record apply --pr "$PR_NUMBER" --blocked-by "$N" \
    --reason "champion merge-risk hold: human evidence gate" --by champion >/dev/null 2>&1 || true; done

  # Do NOT merge this PR this pass. But do NOT drop it from the pass either
  # (#6720): a hold blocks the merge, it does not suspend the mechanical health
  # criteria. Fall through to the "Held-PR Health Pass" below (mergeable/recency/ci-green).
  MERGE_BLOCKED_BY_HOLD=true
fi
```

The concern must be **specific and falsifiable**. Good: *"touches `merge-pr.sh`'s ordering guard — a regression there can delete a worktree branch before the merge lands"*. Bad: *"large PR"*, *"seems risky"*, *"too many lines changed"*.

**`loom:auto-merge-ok` override**: this label is an explicit human/Judge statement that the PR is safe to auto-merge. It **overrides a merge-risk hold on this criterion only** — it does **not** waive the `critical-files` criterion (critical file exclusion), nor any of the `judge-approval`, `mergeable`, `recency` and `ci-green` criteria. A human who wants a critical-file PR merged should merge it themselves.

```bash
CHAMPION_KEY=$(git rev-parse --path-format=absolute --git-common-dir | sha256sum | cut -c1-12)
HAS_AUTO_MERGE_OK=$(jq '[.labels[].name] | any(. == "loom:auto-merge-ok")' "/tmp/loom-champion/$CHAMPION_KEY/facts-pr-<number>.json")
if [ "$HAS_AUTO_MERGE_OK" = "true" ]; then
  echo "PASS: Merge-risk hold overridden by loom:auto-merge-ok label"
fi
```

It is also release path (a) in the sticky-hold precheck — the one signal that
releases a *previously posted* hold without re-scoring the axes. When it does,
Step 2's reversal block is still mandatory: the comment must cite the label as
the honored override, so the merge is not silent (#4742).

This label is orthogonal to, and unaffected by, the **standing operator
authorization** mechanism above (#6850): `loom:auto-merge-ok` is a per-PR,
human/Judge-applied override of a hold that already exists on *this specific*
PR; a standing authorization is an operator-declared, config-driven
pre-authorization for an entire *class* of PR that prevents a hold from being
written in the first place. Neither mechanism reads or short-circuits the
other, and this issue does not change `loom:auto-merge-ok`'s semantics,
its critical-file caveat, or its role as sticky-hold release path (a).

**Rationale**: A raw line count is a poor risk proxy. Every substantive change-plus-tests PR exceeds any tolerable numeric threshold, so a ceiling holds *all* real work while letting through small changes to exactly the high-blast-radius files that most need human eyes (on 2026-07-30 the 200-line ceiling stalled four consecutive Judge-approved, CI-green PRs: #4551, #4558, #4560, #4562). Champion is an LLM agent that has already read the diff and the Judge's review — it can assess actual risk directly. The four axes keep that judgment concrete and checkable rather than a vague "use your best judgment".

**Migration note (retired config knob)**: `champion.auto_merge_max_lines` is **no longer read** — an existing key in `.loom/config.json` is inert and can be deleted. A repo that used a low value to keep Champion conservative should rely instead on this criterion's conservative bias, hold individual PRs by removing `loom:pr`, or stop running the auto-merge pass.
