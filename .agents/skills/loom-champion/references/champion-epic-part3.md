<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-epic.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 3 of 3** of [`champion-epic.md`](./champion-epic.md).

## Phase Progression

When all issues in a phase are closed, Champion creates the next phase's issues.

**Before creating the next phase's issues, re-run "Step 2.5: Epic-Aware
Blocker Check Before Creating Phase Issues" above** if that phase's own
description names an external "Blocked by" reference — the same trap applies
at any phase boundary, not just Phase 1.

### Detecting Phase Completion

This checks whether **this epic's own** Phase N children are all closed, to
decide whether to create Phase N+1 — one phase at a time. It sees only phase
children — by marker or `[Epic #N] Phase M` title — scoped to one phase:
`champion-common.md` → "Epic-Aware Blocker Check" Step 2 generalizes the same
query across every phase of a *different* epic named as a blocker (#5211), and
**Step 0** answers "is *this* epic finished overall" via `discover_epic_children`
(#6516). It reads the same candidate set and the same phase-token rule as
Step 2.75 above; keep the two call sites identical (#6967, #15856).

**Idempotency guard on the "not yet complete" branch
(`champion:epic-phase-progress:*`, #7188)**: a `**Champion: Phase progress
update**` comment is posted only when the *observed state* changed since the
last one — a hash of the phase's open/closed issue-number sets plus any
epic-text gate status is embedded in the comment and checked before posting.
**No escalation ladder is added here**, unlike the "Idempotency Guard for
Unrevised Epics" above: an unchanged, in-progress epic is not stuck, it is
*waiting*, the same state Step 2.5's blocker hold and Step 0.5's stand-down
(#7666) treat with permanent silence.

```bash
# Check if all Phase N issues for an epic are closed
EPIC_NUMBER=123
PHASE=1

# A=1, B=2, C=3, ... ; a bare integer canonicalizes to itself; anything else
# (multi-char/non-alpha token) is returned unchanged — never guessed at. Same
# helper as Step 2.75 above, kept in sync (#6967).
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
# narrowed by the filter below: the same candidate set Step 2.75 reads, for the
# same reasons (#15856, #6967). The marker Step 3 emits into each phase-issue
# body stays the first form read — an exact, drift-free token, unlike the
# natural-language "Epic: / Phase:" prose the body template emits. Includes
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
# same rule as Step 2.75 above, documented there in full (#15856, #6967). An
# issue carrying both forms counts once.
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
    # actually changed since the last one (#7188) — sorted issue-number sets,
    # not just counts, so two issues swapping open/closed under matching
    # totals is still a change.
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
