<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-epic.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 3 of 3** of [`champion-epic.md`](./champion-epic.md).

### Step 4: Reject (One or More Criteria Fail)

If any criteria fail, first check whether this rejection should **escalate**
instead of posting another comment — the mechanism that stops the duplicate
"Epic Needs Revision" loop:

```bash
# All five were computed by the "Idempotency Guard for Unrevised Epics" above,
# which always runs first — do NOT recompute them here:
#   PRIOR_REJECTIONS   — posted "Champion Review: Epic Needs Revision" comments (any revision)
#   SKIP_STREAK        — silent skips recorded for THIS body revision (0 if the marker did not match)
#   ALREADY_ROUTED     — yes when loom:operator, loom:blocked, or loom:frozen is present (#7734)
#   OPERATOR_RULED     — yes when loom:operator was removed after THIS revision's rejection (#7921)
#   ESCALATE_UNREVISED — yes when the guard sent you straight here without re-evaluating
UNREVISED_EVALS=$(( PRIOR_REJECTIONS + SKIP_STREAK ))
```

**If `ESCALATE_UNREVISED=yes`, or `UNREVISED_EVALS >= ${LOOM_MAX_UNREVISED_EVALUATIONS:-2}`
— and, in both cases, `PRIOR_REJECTIONS >= 1`, `ALREADY_ROUTED=no`, and
`OPERATOR_RULED=no`** — escalate to the operator instead of rejecting again.
`PRIOR_REJECTIONS >= 1` ties this branch to a **real, posted**
`Champion Review: Epic Needs Revision` comment: an epic nobody has ever rejected
must never reach it, whatever markers its thread carries (#7666). Keep
`loom:epic` (parked, not withdrawn) and apply `loom:operator`: repeatedly
failing structural criteria is a judgement call about shape, never a
self-clearing dependency wait, so a `Blocked by #N` line is never right here.

List what was counted (#12081): one line per posted rejection (its `html_url`), then one line for the
unrevised re-entries, linking the verdict comment that carries the tally. The total reads
`N posted rejection(s) + M unrevised re-entr(ies)`, never "rejected N+M times" — a re-entry
is a counted non-verdict, and the operator must be able to tell the two apart.

```bash
# Portable sha256 — same fallback shape as the "Idempotency Guard for Unrevised
# Epics" section above (`_sha256`, restated here so this block is self-contained
# and does not depend on that section having already run in this shell).
_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum
  elif command -v shasum >/dev/null 2>&1; then shasum -a 256
  else cksum; fi
}
ESCALATE_MARKER="<!-- champion:epic-escalated -->"
EVALUATIONS_TEXT=$(gh api "repos/{owner}/{repo}/issues/<number>/comments" --paginate \
  --jq '.[] | select(.body | contains("Champion Review: Epic Needs Revision")) | "- posted rejection: " + .html_url')
[ "$SKIP_STREAK" -gt 0 ] && EVALUATIONS_TEXT="$EVALUATIONS_TEXT
- $SKIP_STREAK unrevised re-entry(ies), no comment (tally on the verdict comment: $(printf '%s\n' "$VERDICT_COMMENT" | jq -r '.html_url // "link unavailable"'))"
# Options (operator-decision.md): restructure / close / file as ordinary issues.
loom-daemon operator-decision apply <number> --input /tmp/decision-<number>.json \
  && J=$(gh issue view <number> --json title,body) \
  && BODY_HASH=$(printf '%s\n%s' "$(jq -r .title <<<"$J")" "$(jq -r .body <<<"$J")" | _sha256 | awk '{print substr($1, 1, 16)}') \
  && ./.loom/scripts/post-comment.sh <number> --body "$ESCALATE_MARKER
<!-- champion:epic-verdict:body-$BODY_HASH -->
**Champion: Escalating to Operator — Epic Rejected Repeatedly Without Revision**

Evaluated $UNREVISED_EVALS+ times with converging feedback ($PRIOR_REJECTIONS posted rejection(s) + $SKIP_STREAK unrevised re-entry(ies)), never revised. Re-evaluating changes nothing and skipping hides it. Ranked options are in the body.

**Evaluations counted:**
$EVALUATIONS_TEXT

**Recurring findings:**
- [Criterion that failed, repeated across rejections]: [Specific reason]

---
*Automated by Champion role*"
```

`apply` rewrites the body, so the hash is re-derived and stamped on the comment:
an un-park then reads as `OPERATOR_RULED` (#7921). On exit 1, fix the JSON and re-run.

**Anti-regression caveat (#6715): `apply` above removes no label and must not remove `loom:epic`**
(epics are discovered by it and nothing re-applies it).

When you arrive here via `ESCALATE_UNREVISED=yes` you have **not** re-run the 6
criteria, and must not: the title and body are byte-identical to the revision the
prior verdict was written against. Lift the **Recurring findings** verbatim from
that prior "Epic Needs Revision" comment (`$COMMENT_BODY`, fetched by the guard).

**Otherwise** (first or second evaluation, not yet routed): leave detailed
feedback and keep the `loom:epic` label.

```bash
# Both markers are load-bearing: $VERDICT_MARKER makes the next cycle skip
# silently; the skip tally (seeded at 0) is what that silent skip increments, so
# the epic still escalates on schedule while staying quiet.
./.loom/scripts/post-comment.sh <number> --body "$VERDICT_MARKER
<!-- champion:epic-unrevised-skips:$BODY_HASH:0 -->
**Champion Review: Epic Needs Revision**

This epic requires additional work before approval:

- [Criterion that failed]: [Specific reason]
- [Another criterion]: [Specific reason]

**Recommended actions:**
- [Specific suggestion 1]
- [Specific suggestion 2]

Keeping \`loom:epic\` label. The Architect can revise and resubmit.

---
*Automated by Champion role*"
```

`$VERDICT_MARKER` and `$BODY_HASH` come from the guard above. **This rejection
template is the only place in this file that may emit `$VERDICT_MARKER`** — the
single-writer rule under the guard's "Hard constraint", enforced by
`defaults/scripts/tests/test-champion-epic-verdict-marker-scope.sh`. Omitting
the verdict marker (or substituting a timestamp-keyed one) reopens the
duplicate-comment loop; omitting the `champion:epic-unrevised-skips:$BODY_HASH:0`
line beside it makes skips free, so `UNREVISED_EVALS` never advances past
`PRIOR_REJECTIONS` and an unrevised epic is skipped quietly forever. **Both
markers ship together or neither works.**

---

## Phase Progression

When all issues in a phase are closed, Champion creates the next phase's issues.

**Before creating the next phase's issues, re-run "Step 2.5: Epic-Aware
Blocker Check Before Creating Phase Issues" above** if that phase's own
description names an external "Blocked by" reference — the same trap applies
at any phase boundary, not just Phase 1.

### Detecting Phase Completion

This checks whether **this epic's own** Phase N children are all closed, to
decide whether to create Phase N+1 — one phase at a time. `champion-common.md`
→ "Epic-Aware Blocker Check" Step 2 generalizes the same query across every
phase of a *different* epic named as a blocker (#5211); **Step 0** answers "is
*this* epic finished overall" via `discover_epic_children`, since this query
sees only phase children — by marker or `[Epic #N] Phase M` title — and is
scoped to one phase (#6516). It reads the same candidate set and the same
phase-token rule as Step 2.75 above; keep the two call sites identical
(#6967, #15856).

**Idempotency guard on the "not yet complete" branch
(`champion:epic-phase-progress:*`, #7188)**: a `**Champion: Phase progress
update**` comment is posted only when the *observed state* changed since the
last one — a hash of the phase's open/closed issue-number sets plus any
epic-text gate status is embedded in the comment and checked before posting, so
an unchanged epic is skipped silently instead of accumulating one near-identical
comment per pass. Unlike the "Idempotency Guard for Unrevised Epics" above,
**no escalation ladder is added here**: an unchanged, in-progress epic is not
stuck, it is *waiting* — the same state Step 2.5's blocker hold and Step 0.5's
tracking-umbrella stand-down (#7666) treat with permanent silence. Indefinite
silent-skip on no change is the correct steady state, not a bug to bound.

```bash
# Check if all Phase N issues for an epic are closed
EPIC_NUMBER=123
PHASE=1

# A=1, B=2, C=3, ... ; a bare integer canonicalizes to itself; anything else
# (multi-char/non-alpha token) is returned unchanged — never guessed at. Same
# helper as Step 2.75 above — kept in sync so the two call sites can never
# disagree about which existing issues belong to this phase (#6967).
canonicalize_phase() {
  local token
  token=$(printf '%s' "$1" | tr -d '[:space:]' | tr '[:lower:]' '[:upper:]')
  if [[ "$token" =~ ^[0-9]+$ ]]; then
    printf '%s' "$token"
  elif [[ "$token" =~ ^[A-Z]$ ]]; then
    printf '%s' "$(( $(printf '%d' "'$token") - 64 ))"
  else
    printf '%s' "$token"
  fi
}
CANONICAL_PHASE=$(canonicalize_phase "$PHASE")

# Get every issue with loom:epic-phase — UNFILTERED by epic and by phase,
# narrowed by the filter below. The earlier `--search` for the marker could
# not return a phase child whose body has no marker (#15856): one filed
# directly by the operator or another role with the label and an
# `[Epic #N] Phase M` title. The machine-generated marker Step 3 emits into
# each phase-issue body (`<!-- loom:epic:<epic>:phase:<n> -->`) stays the
# first form read — an exact, drift-free token, unlike the old
# natural-language "Epic: #N Phase: N" phrase, which never matched the
# "**Epic**: #N" / "**Phase**: 1 of N" prose the body template actually emits.
# Asking the forge for one literal phase string is still never done (#6967):
# the canonicalized comparison below does the narrowing. Includes
# loom:frozen (dedup).
CANDIDATE_PHASE_ISSUES=$(gh issue list \
  --label="loom:epic-phase" \
  --state=all \
  --limit=500 \
  --json number,title,state,body \
  --jq '.')

# A full page was cut at --limit (more than 500 `loom:epic-phase` issues in
# the repository, newest first): a dropped row may be this phase's open child,
# so the counts are a lower bound and cannot prove completion — the rule
# `discover_epic_children` applies to its own copy of this list (#10935).
PHASE_PAGE_FULL=$([ "$(printf '%s\n' "$CANDIDATE_PHASE_ISSUES" | jq 'length')" -ge 500 ] && echo yes || echo no)

# Keep only the candidates whose own phase token canonicalizes to THIS phase:
# the marker's, else the digits of an anchored `[Epic #N] Phase M` title — the
# same rule as Step 2.75 above, where it is documented in full (#15856). This
# is what makes `phase:B` count toward `PHASE=2` (both canonicalize to 2)
# while `phase:1` never counts toward `PHASE=2` (#6967), and `Phase 10` never
# toward `PHASE=1`. An issue carrying both forms counts once.
PHASE_ISSUES=$(printf '%s\n' "$CANDIDATE_PHASE_ISSUES" | jq -c '.[]' | while IFS= read -r issue; do
  ISSUE_PHASE=$(printf '%s' "$issue" | jq -r '.body' | \
    grep -oE "loom:epic:$EPIC_NUMBER:phase:[A-Za-z0-9]+" | head -1 | \
    sed -E "s/^loom:epic:$EPIC_NUMBER:phase://")
  [ -z "$ISSUE_PHASE" ] && ISSUE_PHASE=$(printf '%s' "$issue" | jq -r '.title // ""' | \
    sed -nE "s/^\[Epic #$EPIC_NUMBER\] Phase ([0-9]+)([^0-9A-Za-z]|$).*/\1/p")
  [ -z "$ISSUE_PHASE" ] && continue
  if [ "$(canonicalize_phase "$ISSUE_PHASE")" = "$CANONICAL_PHASE" ]; then
    printf '%s\n' "$issue" | jq 'del(.body)'
  fi
done | jq -s '.')

# Count open vs closed (`printf`, never `echo`, into jq — #5094).
OPEN_COUNT=$(printf '%s\n' "$PHASE_ISSUES" | jq '[.[] | select(.state == "OPEN")] | length')
CLOSED_COUNT=$(printf '%s\n' "$PHASE_ISSUES" | jq '[.[] | select(.state == "CLOSED")] | length')

if [ "$OPEN_COUNT" -eq 0 ] && [ "$CLOSED_COUNT" -gt 0 ] && [ "$PHASE_PAGE_FULL" = no ]; then
    echo "Phase $PHASE complete! Creating Phase $((PHASE + 1)) issues..."
    # Proceed to "Creating Next Phase Issues" below — this is a state
    # transition, not a repeat status narration, so it is never gated by the
    # idempotency guard below.
else
    # Not yet complete — or the candidate page was truncated
    # (`PHASE_PAGE_FULL=yes`): an open child may be the row that was cut, so
    # completion is not proven and the counts below are a lower bound. Only
    # post a "Phase progress update" status comment if the observed state
    # actually changed since the last one (#7188) — sorted
    # issue-number sets, not just counts, so two different issues swapping
    # open/closed while the totals happen to match is still seen as a change.
    OPEN_NUMBERS=$(printf '%s\n' "$PHASE_ISSUES" | jq -c '[.[] | select(.state == "OPEN") | .number] | sort')
    CLOSED_NUMBERS=$(printf '%s\n' "$PHASE_ISSUES" | jq -c '[.[] | select(.state == "CLOSED") | .number] | sort')

    # A truncated page makes both counts lower bounds; say so instead of
    # letting "N total" read as the whole phase.
    PAGE_NOTE=""
    [ "$PHASE_PAGE_FULL" = yes ] && PAGE_NOTE=" (lower bound: the candidate list was cut at 500 \`loom:epic-phase\` issues)"

    # Any epic-text gate status this phase names (e.g. "2C still unfiled,
    # waiting on X") — the same "Blocked by" reference Step 2.5 above reads.
    # Included verbatim so a gate lifting, even with the issue-number sets
    # unchanged, still counts as a change. Cached (${GH_READ:-gh}) — this is
    # a content check, not claim arbitration.
    EPIC_JSON=$(${GH_READ:-gh} issue view "$EPIC_NUMBER" --json body,comments)
    GATE_STATUS=$(printf '%s\n' "$EPIC_JSON" | jq -r '.body // ""' | grep -iE "blocked by|gate" || true)

    # Portable sha256 — same fallback shape as the "Idempotency Guard for
    # Unrevised Epics" section above (`_sha256`, restated here so this block
    # is self-contained and does not depend on that section having already
    # run earlier in this pass).
    _sha256() {
      if command -v sha256sum >/dev/null 2>&1; then sha256sum
      elif command -v shasum >/dev/null 2>&1; then shasum -a 256
      else cksum; fi
    }
    PHASE_STATE_HASH=$(printf '%s\n%s\n%s\n%s' \
      "$PHASE" "$OPEN_NUMBERS" "$CLOSED_NUMBERS" "$GATE_STATUS" \
      | _sha256 | awk '{print substr($1, 1, 16)}')
    PROGRESS_MARKER="<!-- champion:epic-phase-progress:$EPIC_NUMBER:$PHASE:$PHASE_STATE_HASH -->"

    if printf '%s\n' "$EPIC_JSON" | jq -e --arg m "$PROGRESS_MARKER" \
         '.comments[] | select(.body | contains($m))' >/dev/null; then
      echo "Phase $PHASE state unchanged since the last progress update ($PHASE_STATE_HASH) — skipping silently (no comment, no label change)"
      # Continue to the next epic; do not post.
    else
      # State changed (a different open/closed split, or a gate line
      # changed), or no prior marker exists for this phase at all (first-ever
      # status comment). Post as before, with the marker embedded so the next
      # unchanged pass can detect the match.
      ./.loom/scripts/post-comment.sh "$EPIC_NUMBER" --body "**Champion: Phase progress update**

Phase $PHASE: $CLOSED_COUNT closed / $((OPEN_COUNT + CLOSED_COUNT)) total$PAGE_NOTE — not yet complete.

$GATE_STATUS

$PROGRESS_MARKER

---
*Automated by Champion role*"
    fi
fi
```

| Guard outcome | Next action |
|---|---|
| Phase complete (`OPEN_COUNT -eq 0 && CLOSED_COUNT -gt 0 && PHASE_PAGE_FULL=no`) | Proceed to "Creating Next Phase Issues" below — a state transition, never gated by this guard |
| Every candidate is closed but the page was truncated (`PHASE_PAGE_FULL=yes`) | **Not complete** — the open child may be the row `--limit` cut; the not-complete branch runs with lower-bound counts (#15856) |
| Phase not complete, marker match (state unchanged since the last progress comment) | Silent skip — no comment, no label change |
| Phase not complete, marker mismatch or no prior marker for this phase | Post the "Phase progress update" status comment, with `PROGRESS_MARKER` embedded |

Unlike the rejection-path guard's `PRIOR_REJECTIONS` / `SKIP_STREAK` tally and
`LOOM_MAX_UNREVISED_EVALUATIONS` cap, there is no escalation counter here and
none is needed — see the rationale above ("no escalation ladder is added
here").

### Creating Next Phase Issues

**Run "Step 2.75: Pre-Creation Existence Check for Phase Issues" above FIRST,
with `PHASE=N+1`.** If it stood down (existing Phase N+1 issues found — for
example because a prior pass already created them and this is a re-scan,
`#6601`), stop here — do not create a duplicate set.

Otherwise, when Phase N completes, create Phase N+1 issues following the same pattern as Step 3 above, but with:
- Updated phase number — **including the marker**: emit `<!-- loom:epic:<epic-number>:phase:<N+1> -->` in each new body so phase-completion detection can find them
- Dependencies referencing Phase N completion
- Updated epic comment showing progress

### Epic Completion

When all phases are complete. This is the *phase-marker* route into closure —
Champion decomposed the epic itself and knows the last phase just closed.
**Step 0's Completion-First Check is the other route**, for children Champion did
not create (#6516); both close on the same evidence standard, differing only in
how the children are found.

```bash
# Close the epic
gh issue close <epic-number> --comment "**Epic Complete**

All phases have been implemented and merged:

**Phase 1**: Complete
- #<issue-1>: <title>
- #<issue-2>: <title>

**Phase 2**: Complete
- #<issue-3>: <title>

**Success Criteria Met**:
- [x] <criterion 1>
- [x] <criterion 2>

Total issues: N
Total PRs merged: N

---
*Automated by Champion role*"
```

---

## Epic Rate Limiting

**Approve at most 1 epic per iteration.**

Epics generate multiple issues, so limit epic approvals to prevent overwhelming the backlog. Phase progression (creating next phase issues) does not count against this limit, and neither does Step 0's close/operator ask — closing finished work creates no backlog, and rate-limiting it would be a way of keeping deadlocked epics open.

---

## Return to Main Champion File

After completing epic evaluation work, return to the main champion.md file for completion reporting.
