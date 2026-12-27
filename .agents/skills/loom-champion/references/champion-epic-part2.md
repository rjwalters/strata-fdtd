<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-epic.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 2 of 3** of [`champion-epic.md`](./champion-epic.md).

### Step 0: Completion-First Check — ask "is this already done?" before "is this well-shaped?" (#6516)

The 6 criteria above describe an epic **awaiting decomposition**. Run against an
epic whose work is already decomposed, executed, and merged, they are a
**permanent deadlock**: nobody retrofits a Phase 1/2/3 skeleton onto finished
work, so the finding never clears and the epic stays open forever, blocking every
dependent that cites it (the #6516 incident: all four children closed, deliverable
merged, and two buildable downstream issues sat `loom:blocked` for days). So:
**completion is checked first, and a completion candidate never reaches Step 2's
structural criteria on that pass.**

#### 0a. Discover the children (marker-independent — this is the load-bearing part)

```bash
# Read champion-common.md → "Step 1.5 — discover an epic's children" if not
# already loaded this pass, then:
# owner/repo this Champion is running in, derived with zero API calls — the same
# derivation champion-pr-merge.md Step 5 uses.
THIS_REPO=$(git remote get-url origin 2>/dev/null \
  | sed -E 's#^(git@[^:]+:|https?://[^/]+/)##; s#\.git$##')
discover_epic_children "$THIS_REPO" "$EPIC_NUMBER"
EPIC_BODY=$(printf '%s\n' "$EPIC_JSON" | jq -r '.body // ""')   # fetched by the guard above

# Step 0a routing (matches the table below; executable so tests exercise it directly):
if [ "$EPIC_CHILD_DISCOVERY_COMPLETE" != "yes" ]; then
  STEP0A_OUTCOME=incomplete
elif [ "$EPIC_CHILD_STRONG_OPEN" -gt 0 ]; then
  STEP0A_OUTCOME=open-containment
elif [ "$EPIC_CHILD_WEAK_OPEN" -gt 0 ]; then
  STEP0A_OUTCOME=downgraded-weak-open
elif [ "$EPIC_CHILD_STRONG_CLOSED" -gt 0 ]; then
  STEP0A_OUTCOME=completion-candidate
elif [ "$EPIC_CHILD_WEAK_CLOSED" -gt 0 ]; then
  STEP0A_OUTCOME=low-confidence-weak-closed
else
  STEP0A_OUTCOME=undecomposed
fi
```

**Do NOT substitute "Detecting Phase Completion" below for this.** That query
matches `<!-- loom:epic:N:phase:M -->` or an `[Epic #N] Phase M` title, and it
is scoped to a single phase — so it sees only Champion-style phase children,
exactly what an epic decomposed some other way lacks. Depending on that query
here would reproduce the #6516 blind spot.

| Discovery result | Outcome |
|---|---|
| `EPIC_CHILD_DISCOVERY_COMPLETE=no` — a source read failed or a list was truncated (#10935) | **Never a completion candidate** (`incomplete`), whatever the counts say (they are a lower bound: the open child that was missed is exactly the sky130-sar-adc#23 / #103 failure). End the pass for this epic with no close, no comment and no label; the next pass re-runs discovery. Do not file a verification child for a transient read failure |
| `STRONG_OPEN == 0`, `STRONG_CLOSED == 0`, `WEAK_OPEN == 0`, and `WEAK_CLOSED == 0` — no children found by any source (discovery complete) | **Not a completion candidate** (`undecomposed`). An epic that was never decomposed is exactly what the structural criteria are for → continue to **Step 0.5** (which declines unless the author declared a tracking epic, #13874) and on to Step 1 |
| `STRONG_OPEN > 0` — containment children still open (discovery complete) | Not complete (`open-containment`) → continue to **Step 0.5**, which stands the epic down if those children were created by someone other than Step 3 (#7666); an epic Champion decomposed itself falls through Step 0.5 to Step 1, and "Phase Progression" handles its next phase |
| `STRONG_OPEN == 0` and `STRONG_CLOSED > 0` and `WEAK_OPEN == 0` (discovery complete) | **Completion candidate** (`completion-candidate`) → 0b |
| `STRONG_OPEN == 0` and `WEAK_OPEN > 0` (discovery complete — whether `STRONG_CLOSED > 0` or `STRONG_CLOSED == 0`, and whatever `WEAK_CLOSED` is) — no open containment child, yet an open issue names this epic without containment: a `[Epic #N] Phase M`-titled child that lacks the `loom:epic-phase` label (source (a) cannot list it, #15861) or a prose `Epic #N` mention | **Downgraded candidate** (`downgraded-weak-open`): the open reference may be a real phase child (including when it is the epic's only found child, or paired with closed weak references) → 0c's operator ask naming the open references (`$EPIC_CHILD_WEAK_OPEN_NUMS`), **never** an autonomous close |
| `STRONG_OPEN == 0`, `STRONG_CLOSED == 0`, `WEAK_OPEN == 0`, and `WEAK_CLOSED > 0` (discovery complete) | **Low-confidence candidate** (`low-confidence-weak-closed`): prose references only, containment never established → 0c's operator ask, **never** an autonomous close |

#### 0b. Verify the deliverables the epic itself names

An epic that says it delivers `path/to/thing` is not complete until that thing
is on the default branch, however many children closed.

```bash
git fetch origin --quiet   # the check reads the remote's tip, not a stale local ref
# Path-shaped backticked tokens in the epic body. The required directory
# component is deliberate: it keeps `loom:epic-phase`, `cargo check`, and a
# prose "see README.md" out of the deliverable set, at the cost of missing a
# top-level file — precision matters more here, because a false "missing" only
# downgrades to an ask while a false "present" would close live work.
DELIVERABLES=$(printf '%s\n' "$EPIC_BODY" \
  | grep -Eo '`[A-Za-z0-9._/-]+/[A-Za-z0-9._-]+\.[A-Za-z0-9]+`' | tr -d '`' | sort -u)
MISSING=""
for P in $DELIVERABLES; do
  git cat-file -e "origin/${DEFAULT_BRANCH:-main}:$P" 2>/dev/null || MISSING="$MISSING $P"
done
```

An epic naming no path-shaped deliverable satisfies this vacuously — the same
evidence standard "Epic Completion" below closes on. A **non-empty** `$MISSING`
downgrades the candidate to 0c's **verification child**, whose body names the
missing path (0c fills `$UNCERTAINTY` from `$MISSING`) — a route to an agent, not
an operator ask — and must **not** assert completion. The grep is a floor: if you
can *see* the epic promising an artifact it did not capture, verify that too, and
ask rather than close when you cannot.

#### 0c. Close, or ask the operator to

When it cannot close, route the residue to an agent first and to the operator only for a real judgement call (#10935).

Close autonomously only when **all four** hold (and `EPIC_CHILD_DISCOVERY_COMPLETE=yes`, 0a):

1. `STRONG_OPEN == 0` and `STRONG_CLOSED > 0` and `WEAK_OPEN == 0` (0a's completion candidate — containment, not prose, and no open reference).
2. `$MISSING` is empty (0b).
3. The epic carries none of `loom:blocked`, `loom:operator`, `loom:frozen`.
4. No comment on the epic raises outstanding **content** work dated after the last child closed. Champion's own structural verdicts (`<!-- champion:epic-verdict:body-* -->` / "Epic Needs Revision") explicitly do **not** count — those are the format gate this step supersedes, and treating them as objections would restore the deadlock through the back door.

**A closed verification child settles the residue it was filed for (#10935).** The
child filed below carries `$VERIFY_MARKER` and is itself a strong child, so once
it closes the next pass reaches 0c with `STRONG_OPEN == 0` and the same residue.
Read its outcome first (`VERIFY_STATE`, below): `completed` means the check
passed, so criteria 2 and 4 are **waived for that residue only** (criteria 1 and 3
and `EPIC_CHILD_DISCOVERY_COMPLETE=yes` still apply) and the epic closes;
`not-planned` means it was abandoned, not passed, so it routes to the ranked
decision as `judgement`. Without this rule the verification child would dedupe on
`EXISTING` forever and the epic would stall with no close, no ask and no hold.

**0a routes; 0c writes only on 0a's say-so.** The block gates every write on
`$STEP0A_OUTCOME`, the variable 0a's block publishes, and writes nothing unless
it is one of the three outcomes 0a's table sends here (`completion-candidate`,
`downgraded-weak-open`, `low-confidence-weak-closed`). `undecomposed`,
`incomplete` and `open-containment` belong to other steps, so an agent that runs
0c on such an epic anyway gets no close, no operator ask and no child — an ask
there would add `loom:operator` and hold the very decomposition the epic still
needs (#15887). Run 0a's block and this one in the **same shell**: with
`STEP0A_OUTCOME` unset — 0a's block did not run there — this block fails closed
and writes nothing.

```bash
VERIFY_MARKER="<!-- champion:epic-verification-child:$EPIC_NUMBER -->"
# none | open | completed | not-planned — the newest marker-carrying child decides.
VERIFY_STATE=$(gh issue list --state=all --limit=50 --search "\"champion:epic-verification-child:$EPIC_NUMBER\" in:body" \
  --json number,state,stateReason,body,createdAt \
  | jq -r --arg m "$VERIFY_MARKER" '[.[] | select(.body | contains($m))] | sort_by(.createdAt) | last
      | if . == null then "none" elif .state == "OPEN" then "open"
        elif .stateReason == "NOT_PLANNED" then "not-planned" else "completed" end') || VERIFY_STATE=open  # unreadable = do nothing new

# Residue kind (0c's routing). Computed here, before the branch reads it:
#   machine-checkable — 0b's non-empty $MISSING, or a verification the epic body
#     itself states ("verify that …", "confirm …"; set it by hand and name the
#     check in $UNCERTAINTY).
#   judgement — everything else (criterion 4's comment, prose-only containment,
#     an open weak reference: WEAK_OPEN > 0).
RESIDUE_KIND=judgement
if [ -n "${MISSING:-}" ]; then RESIDUE_KIND=machine-checkable; fi
if [ "$VERIFY_STATE" = "not-planned" ]; then
  RESIDUE_KIND=judgement
  UNCERTAINTY="the verification child was closed as not planned, so the check never ran. ${UNCERTAINTY:-}"
fi

# Enforce criterion 1, discovery completeness, and verification state in code
# before any close (#15861). A caller may pre-set CLOSE_DIRECTLY=no (e.g. for
# criterion 3 or 4); any shell-verifiable failure below forces CLOSE_DIRECTLY=no.
CLOSE_DIRECTLY="${CLOSE_DIRECTLY:-yes}"
WEAK_REFS=""
if [ "${EPIC_CHILD_WEAK_OPEN:-0}" -gt 0 ]; then
  CLOSE_DIRECTLY=no
  RESIDUE_KIND=judgement
  WEAK_REFS="${EPIC_CHILD_WEAK_OPEN_NUMS:-($EPIC_CHILD_WEAK_OPEN open)}"
  UNCERTAINTY="open weak reference(s) $WEAK_REFS name Epic #$EPIC_NUMBER without containment (may be an unlabelled phase child). ${UNCERTAINTY:-}"
elif [ "${EPIC_CHILD_STRONG_CLOSED:-0}" -eq 0 ]; then
  CLOSE_DIRECTLY=no
  RESIDUE_KIND=judgement
  if [ -z "${UNCERTAINTY:-}" ]; then
    UNCERTAINTY="containment was never established (prose references only)."
  fi
fi
# 0b's missing path(s) lead $UNCERTAINTY so the verification child (or a ranked
# decision) names what to check; what the branches above recorded follows (#15896).
if [ -n "${MISSING:-}" ]; then
  UNCERTAINTY="deliverable path(s) ${MISSING# } not found on origin/${DEFAULT_BRANCH:-main}. ${UNCERTAINTY:-}"
fi
if [ -n "${MISSING:-}" ] && [ "$VERIFY_STATE" != "completed" ]; then
  CLOSE_DIRECTLY=no
fi
if [ "$VERIFY_STATE" = "open" ] || [ "$VERIFY_STATE" = "not-planned" ]; then
  CLOSE_DIRECTLY=no
fi

# 0a routes, 0c enforces (#15887): the outcome 0a publishes is the single
# routing source, so this block cannot drift from 0a's table. Only the three
# outcomes that table sends here may write; incomplete / open-containment /
# undecomposed are another step's, and an unset value (0a's block did not run
# in this shell) fails closed.
case "${STEP0A_OUTCOME:-}" in
  completion-candidate|downgraded-weak-open|low-confidence-weak-closed) STEP0C_MAY_WRITE=yes ;;
  *) STEP0C_MAY_WRITE=no ;;
esac

if [ "$STEP0C_MAY_WRITE" = "no" ]; then
  # Incomplete discovery, an open containment child (Step 0.5 owns it) or an
  # undecomposed epic (Step 0.5 → Step 1): no close, no ask, no child.
  :
elif [ "$CLOSE_DIRECTLY" = "yes" ]; then
  # Same close as "Epic Completion" below, reached without a phase marker.
  gh issue close "$EPIC_NUMBER" --comment "<!-- champion:epic-completion-close -->
**Champion: Epic Complete — Closing**

All $EPIC_CHILD_STRONG_CLOSED linked children are closed (discovered via: $EPIC_CHILD_SOURCES) and every deliverable this epic names is present on \`${DEFAULT_BRANCH:-main}\`. Closing as delivered rather than re-evaluating pre-decomposition structure against finished work (#6516).

---
*Automated by Champion role*"
else
  # Not confident enough to close unilaterally. Classify the residue (#10935):
  #   machine-checkable — 0b's missing path, or a verification the epic body
  #     states ("verify that …", "confirm …"): an agent can run it → route to an
  #     agent as a verification child. NEVER a bare loom:operator.
  #   judgement — criterion 4's outstanding-content comment, prose-only
  #     containment, an open weak reference (0a's downgraded candidate), or an
  #     acceptance call: → a ranked operator decision.
  if [ "$RESIDUE_KIND" = "machine-checkable" ]; then
    # One child per epic: VERIFY_STATE != none means one was already routed (open: wait;
    # completed: CLOSE_DIRECTLY above already closed the epic).
    EXISTING=$([ "$VERIFY_STATE" = "none" ] && echo 0 || echo 1)
    if [ "${EXISTING:-1}" = "0" ]; then
      ./.loom/scripts/create-issue.sh --parent "$EPIC_NUMBER" --label loom:triage \
        --title "Verify epic #$EPIC_NUMBER deliverable before closing" --body "$VERIFY_MARKER
Every child of epic #$EPIC_NUMBER is closed (discovered via: $EPIC_CHILD_SOURCES), but: $UNCERTAINTY

**Acceptance:** run the check, then comment the result here. If it passes, close this issue — Champion closes the epic on its next pass. If it fails, say what is missing and file the work as further children of #$EPIC_NUMBER."
    fi
    # The open child is now a strong child (loom:parent marker): Step 0.5 stands
    # the epic down until it closes, and this step re-runs and closes the epic.
  else
    DECISION_MARKER="<!-- champion:epic-completion-ask -->"
    printf '%s\n' "$EPIC_JSON" | jq -e --arg m "$DECISION_MARKER" \
      '.comments[]? | select((.body // "") | contains($m))' >/dev/null || {
      DECISION_FILE=$(mktemp)
      if [ "${EPIC_CHILD_WEAK_OPEN:-0}" -gt 0 ]; then
        if [ "${EPIC_CHILD_STRONG_CLOSED:-0}" -gt 0 ]; then
          DECISION_QUESTION="Epic #$EPIC_NUMBER has every containment child closed, but open weak reference(s) ($WEAK_REFS) remain — close it?"
        else
          DECISION_QUESTION="Epic #$EPIC_NUMBER has open weak reference(s) ($WEAK_REFS) and no containment children — keep it open or close it?"
        fi
        DECISION_REC="b"
      elif [ "${EPIC_CHILD_STRONG_CLOSED:-0}" -eq 0 ]; then
        DECISION_QUESTION="Epic #$EPIC_NUMBER has only closed weak references (no containment children) — close it?"
        DECISION_REC="a"
      else
        DECISION_QUESTION="Epic #$EPIC_NUMBER has every containment child closed — close it?"
        DECISION_REC="a"
      fi
      # jq --arg, not a heredoc: $UNCERTAINTY can quote a comment ("/newlines).
      jq -n --arg n "$EPIC_NUMBER" --arg src "$EPIC_CHILD_SOURCES" --arg u "${UNCERTAINTY:-}" \
        --arg q "$DECISION_QUESTION" --arg rec "$DECISION_REC" '{
        question: $q,
        context: "Children found via: \($src). \($u)",
        options: [
          {id: "a", label: "Close the epic as delivered",
           why: "Right if the epic is delivered and the residue named above is out of scope."},
          {id: "b", label: "Keep it open and name what is outstanding",
           why: "Right if the residue is real work; costs one more decomposition round."}],
        recommended: $rec}' > "$DECISION_FILE"
      loom-daemon operator-decision apply "$EPIC_NUMBER" --input "$DECISION_FILE" \
        && ./.loom/scripts/post-comment.sh "$EPIC_NUMBER" --body "$DECISION_MARKER
**Champion: Epic Completion Needs Operator Decision** — Posted as a ranked decision above.

---
*Automated by Champion role*"
      rm -f "$DECISION_FILE"
    }
  fi
fi
```

`$UNCERTAINTY` is the one specific reason this is not a close — 0b's missing
path, "containment was never established (prose references only)", 0a's open
weak reference (`WEAK_OPEN > 0`: populated automatically from
`$EPIC_CHILD_WEAK_OPEN_NUMS` — an unlabelled `[Epic #N] Phase M` child may be a
real phase of this epic, #15861), or criterion 4's outstanding-content comment.
A bare "not confident" does not satisfy it.
`$RESIDUE_KIND` is assigned in the block above: `machine-checkable` for 0b's
non-empty `$MISSING` and for a verification the epic body itself states;
`judgement` for prose-only containment, an open weak reference,
and criterion 4. When unsure, it is `judgement` — but still a ranked decision,
never a bare `loom:operator` (a hold with no `decision` block is what #10935
removes).

Either branch **ends the pass for this epic**: do not fall through to Step 1.
Neither counts against "Epic Rate Limiting" below, and the guard's
`ALREADY_ROUTED=yes` short-circuit drops an asked epic from every later pass — so
the comment budget for a complete-but-open epic is exactly **one**.

#### 0d. Behavioral checks (what a change to this section must still produce)

Verify against a real epic, not by reading — these are the outcomes #6516 is
defined by:

| Epic shape | Required outcome on the **same** pass |
|---|---|
| All children closed, deliverable on `main`, no content objection — **and no phase markers anywhere** (the #6516 shape) | Autonomous close. **No** Phase 1/2/3 checklist re-run, no "Epic Needs Revision" comment |
| Same, but already carrying two "Epic Needs Revision" rejections | Same close — the body-hash marker match must not skip past Step 0 |
| All children closed, but the body names `x/y.spice` that is **not** on `main` | A verification child (`create-issue.sh --parent`, `loom:triage`) naming `x/y.spice`; the open child stands the epic down (Step 0.5); the epic closes once it closes. **No** close now, no bare `loom:operator`, no claim that the epic is complete (#10935) |
| Verification child closed as completed (`VERIFY_STATE=completed`), no other open child | Autonomous close — criteria 2 and 4 waived for the residue it covered (#10935) |
| Verification child closed as not planned | Ranked `operator-decision`, `judgement` residue. **No** close |
| Only prose "Epic #N" references, all closed | Ranked `operator-decision` (2–4 options). **No** close, no bare `loom:operator` |
| No open containment child (every containment child closed, or none at all), and an open issue names `Epic #N` without containment — an unlabelled `[Epic #N] Phase M` child (#15861, including when it is the epic's only child or alongside closed weak references) or a prose mention (`STRONG_OPEN == 0`, `WEAK_OPEN > 0`) | Ranked `operator-decision`, `judgement` residue, naming the open references (`$EPIC_CHILD_WEAK_OPEN_NUMS`). **No** close |
| Open child linked only by `<!-- loom:parent #N -->` or the epic's park record (the sky130-sar-adc#23 shape) | Counted as a strong open child → no completion ask; Step 0.5 stands down |
| A discovery source read failed, or the task list exceeds the cap (`EPIC_CHILD_DISCOVERY_COMPLETE=no`) | No close, no ask, no label this pass; retried next pass |
| No children found by any source (all four counts zero — undecomposed epic) | Falls through Step 0.5 (no children, does not fire) → Step 1 → Step 2's 6 criteria, byte-for-byte the pre-existing behavior. Running 0c's block on it anyway writes nothing (`undecomposed`, #15887) |
| One `loom:epic-phase` child still open, **carrying a phase marker or an `[Epic #N] Phase M` title** (a Champion-style phase issue, #15856; without `loom:epic-phase`, a title-only match is weak — see the `WEAK_OPEN > 0` row above) | Falls through Step 0.5 to Step 1; "Phase Progression" unaffected |
| One strong child still open, **discovered without a `loom:epic-phase` phase marker or labelled `[Epic #N] Phase M` title** (Curator decomposition / sub-issues / task list) | Step 0.5's tracking-umbrella stand-down: one comment per body hash, then silence. **No** structural evaluation, no `loom:operator` (#7666) |

**Invariants a future edit must preserve:**

- **Completion is evaluated before structure, never after.** Reordering these so
  Step 2 can reject first reinstates the exact deadlock (#6516).
- **Discovery stays marker-independent.** Narrowing 0a back to the phase-marker
  query re-blinds the check to every epic Champion did not decompose itself.
- **Nothing closes on prose alone.** Weak (`Epic #N` mention) evidence may only
  reach the operator ask; autonomous closure requires containment. The same
  holds in the other direction: an *open* weak reference (`WEAK_OPEN > 0` with
  `STRONG_OPEN == 0`, e.g. an unlabelled `[Epic #N] Phase M` child, #15861 —
  whether containment children are closed or absent) routes to that operator
  ask naming the open issue numbers — a completion candidate needs
  `WEAK_OPEN == 0`.
- **A failed or truncated read is never "no children".** Discovery that did not
  complete must not reach 0b/0c's close, however many children closed (#10935).
- **The operator is asked only through a ranked decision.** A machine-checkable
  residue goes to an agent as a verification child; a judgement residue goes
  through `operator-decision apply`. A bare `loom:operator` is neither.
- **Absence of children is undecomposed, not done.** All-zero counts must route
  to Step 0.5 (which declines) and on to Step 1, never to 0c.
- **0c writes only on 0a's say-so.** 0c's block gates its writes on
  `$STEP0A_OUTCOME`, never on a predicate it re-derives from the counts, so
  0a's table and 0c's enforcement are one list (#15887). An unset value fails
  closed.

### Step 0.5: Tracking-Umbrella Stand-Down — an already-decomposed epic is not awaiting decomposition (#7666)

Step 0 asks "is this epic **finished**?"; this step asks "has it already been
**decomposed** by someone other than Step 3?" — a Curator pass, native
sub-issues, or a hand-written task list, none of which carry the phase marker,
so a literal Step 2.75 would create a duplicate Phase 1 set. **Read and follow
instructions in `./champion-epic-standdown.md`**: it reuses
Step 0a's discovery, stands such an epic down with its own
`champion:epic-tracking-umbrella:body-*` marker (once per body hash, no
counter, no operator routing), and ends the pass. An epic Champion decomposed
itself (`phase-marker` source) or an undecomposed one falls through to Step 1.
An epic whose author put `<!-- loom:tracking-epic -->` alone on a line (outside
a code fence) is stood down the same way even with no discoverable children
(#13874). Step 0 can never close that epic (it sees no children), so its note
says the author or an operator closes it by hand.

### Step 1: Read the Epic

```bash
gh issue view <number>
```

Read the full epic body, noting phases, issues, and dependencies.

### Step 2: Evaluate Against Criteria

Check each of the 6 criteria above. If ANY criterion fails, skip to Step 4 (rejection).

### Step 2.5: Epic-Aware Blocker Check Before Creating Phase Issues (#5211)

An epic's own phase description sometimes names an external blocker — e.g.
"Phase 1 — Blocked by: `owner/repo#N`" — often another epic, sometimes in a
different repo. **Do not read that reference as a bare `state == OPEN` check** —
an epic can sit open for months after every capability child has shipped, simply
because nobody ran "Epic Completion" below to close it; treating that as a live
block is what produced the unrecoverable cross-repo deadlock behind #5211.

If the phase you are about to create issues for (Step 3, or a later phase
under "Phase Progression") names such a reference:

1. Read `champion-common.md` → "Epic-Aware Blocker Check" if you have not
   already loaded it this pass.
2. `extract_blocker_refs` the phase's dependency text, `parse_blocker_ref`
   each match (cross-repo aware), and classify each with that section's Step
   2.
3. Act on the classification, with `DEPENDENT_ISSUE` = **this epic** (the one
   whose phase creation you are deciding) in Step 4 of that section:

| `EPIC_BLOCK_STATE` | Action |
|---|---|
| `not-epic` | Unchanged — plain state check (`OPEN` holds the phase, `CLOSED` proceeds) |
| `resolved` | Proceed to Step 3 / next-phase creation as normal |
| `blocked-not-started` / `blocked-in-progress` | Genuine, unresolved blocker — hold this phase (comment + keep `loom:epic`), exactly as before this section existed |
| `epic-complete-unpromoted` | **Proceed to Step 3 / next-phase creation anyway.** Unlike a proposal in `champion-issue-promo.md` (which can only pass or fail a promotion decision), Champion evaluating an epic already has standing authority to create phase issues directly — so here the constructive action *is* "unblock and proceed", not just "stop failing the check". The shared check still posts its flag/escalation comments on this epic (as `DEPENDENT_ISSUE`) and on the referenced epic, exactly as documented in `champion-common.md` Step 4, so the trail is preserved even though this epic itself is not held |

This changes behavior only for `epic-complete-unpromoted` — an epic whose
external blocker is genuinely still in progress or not yet decomposed
continues to hold exactly as it did before this section existed.

### Step 2.75: Pre-Creation Existence Check for Phase Issues (#6601)

**Run this immediately before the `gh issue create` loop, at BOTH creation
sites — Step 3 (Phase 1) below and "Creating Next Phase Issues" (Phase N+1)
under "Phase Progression" — never only at one.**

**Problem this section fixes (#6601)**: neither creation site had *any*
pre-creation existence check, so a later pass re-ran phase-issue creation for an
already-completed-and-closed phase and created a second, duplicate set carrying
the identical marker. The two creations were ~2 hours apart, not simultaneous —
a missing idempotency check, not a race — so the fix is a query, not a lock (see
"Why this alone is sufficient — no mutex change" below).

**Phase-form normalization (#6967)**: the marker's phase token is not always a
plain integer — a foreign convention or another tool can leave a letter-form
marker (`phase:B`) on an existing issue, and a later pass re-deriving `PHASE=2`
must still recognize it as "already exists" or it creates a duplicate; an exact
literal `--search` match cannot (GitHub treats `phase:B` and `phase:2` as
unrelated). `canonicalize_phase()` maps both forms (`A`/`B`/`C`/… and
`1`/`2`/`3`/…, case-insensitively) to the same integer; an unrecognized token
is left as-is so it can never *falsely* collapse into a match.

**Title-identified phase children (#15856)**: the marker query saw only
children carrying `<!-- loom:epic:N:phase:M -->`. A phase issue filed directly
— by the operator or another role — commonly carries the `loom:epic-phase`
label and an exact `[Epic #N] Phase M: …` title but no marker, so this check
reported `EXISTING_COUNT=0`, and "Detecting Phase Completion" below reported an
empty phase for a phase that exists (kicad-tools#5784 and #6441). Both call
sites now read the **same** widened candidate set — every `loom:epic-phase`
issue, each one's own phase token taken from its marker, else from its anchored
title. They must be widened together: completion alone would let a title-only
phase read as complete while this check still saw nothing for phase N+1 and
created a duplicate set, which is exactly what #6601 added this section to
prevent.

```bash
EPIC_NUMBER=<number>
PHASE=<N>   # 1 at Step 3; N+1 at "Creating Next Phase Issues"
PHASE_MARKER="<!-- loom:epic:$EPIC_NUMBER:phase:$PHASE -->"

# A=1, B=2, C=3, ... ; a bare integer canonicalizes to itself; anything else
# (multi-char/non-alpha token) is returned unchanged — never guessed at.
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

# Any state — a materialized-and-CLOSED phase must dedupe exactly like an
# open one (that's precisely the incident this fixes: the canonical set was
# closed-complete, not open, when the duplicate was created). This is the
# same query "Detecting Phase Completion" already uses below, so the two
# call sites can never disagree about what "already exists" means. Cached
# (${GH_READ:-gh}) — this is a content check, not claim arbitration.
#
# Fetched UNFILTERED by epic and narrowed locally (#15856): the earlier body
# `--search` for `loom:epic:N:phase` could not return a phase child whose body
# has no marker. The narrowing #6967 moved out of the query — never ask for
# one literal phase token, compare canonicalized phase tokens instead — now
# happens entirely in the filter below, so a differently-formed marker
# (`phase:B`) and a title-only child are admitted by the same rule. Includes
# loom:frozen (dedup). `--limit=500` keeps the newest 500 `loom:epic-phase`
# issues of the whole repository — the bound `discover_epic_children` reads and
# flags as incomplete; a repository past it is seen here through that window.
CANDIDATE_PHASE_ISSUES=$(${GH_READ:-gh} issue list \
  --label="loom:epic-phase" \
  --state=all \
  --limit=500 \
  --json number,title,state,body \
  --jq '.')

# Each candidate's own phase token decides membership: the body marker's (the
# historical form), else the digits of an anchored `[Epic #N] Phase M` title
# (#15856). Canonicalized comparison is what makes `phase:B` match `PHASE=2`
# (both canonicalize to 2) while `phase:1` never matches `PHASE=2` (#6967),
# and it parses the whole phase number, so `Phase 10` never counts toward
# `PHASE=1`. The title must START with `[Epic #<full epic number>] Phase
# <digits>`: a different parent (`#12` vs epic `#1`) or a mid-title mention
# never matches, and a letter phase (`Phase B`) or a letter-suffixed one
# (`Phase 1A`) is not read from a title. `([^0-9A-Za-z]|$)` is jq's `\b`,
# spelled for sed: the phase digits must end at a non-word character or at
# the title's end. A candidate carrying neither form is not a phase child of
# this epic; one carrying both is emitted once, on the marker's phase.
EXISTING_PHASE_ISSUES=$(printf '%s\n' "$CANDIDATE_PHASE_ISSUES" | jq -c '.[]' | while IFS= read -r issue; do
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
EXISTING_COUNT=$(printf '%s\n' "$EXISTING_PHASE_ISSUES" | jq 'length')

if [ "$EXISTING_COUNT" -gt 0 ]; then
  # Already materialized. CLOSED counts exactly the same as OPEN — a phase
  # closed as merged-and-shipped AND a phase closed as "not planned" both
  # count as materialized: either way the set of issues for this phase
  # already exists and must never be recreated. (Explicit AC decision,
  # #6601: "not planned" is not treated differently from "merged" here —
  # both are simply CLOSED to this state==all query.)
  STANDDOWN_MARKER="<!-- champion:epic-phase-standdown:$EPIC_NUMBER:$PHASE -->"
  ALREADY_COMMENTED=$(${GH_READ:-gh} issue view "$EPIC_NUMBER" --json comments \
    --jq --arg m "$STANDDOWN_MARKER" '[.comments[] | select(.body | contains($m))] | length')
  if [ "$ALREADY_COMMENTED" -eq 0 ]; then
    ISSUE_LIST=$(printf '%s\n' "$EXISTING_PHASE_ISSUES" | jq -r '.[] | "- #\(.number) (\(.state)): \(.title)"')
    ./.loom/scripts/post-comment.sh "$EPIC_NUMBER" --body "$STANDDOWN_MARKER
**Champion: Phase $PHASE Issues Already Exist — Skipping**

Found $EXISTING_COUNT existing issue(s) covering phase $PHASE (canonical form: \`$PHASE_MARKER\`, letter-form — #6967, or an \`[Epic #$EPIC_NUMBER] Phase $PHASE\` title — #15856):

$ISSUE_LIST

Not creating a duplicate set. If this phase is not actually complete, resolve
the issues above rather than re-running phase creation.

---
*Automated by Champion role*"
  fi
  # Do NOT run the gh issue create loop below for this phase. Continue to the
  # next epic (Step 3) or fall through to "Epic Completion" (phase progression).
else
  # No existing issues carry this phase's marker or title in any state —
  # proceed with creation below exactly as documented.
  :
fi
```

#### Why this alone is sufficient — no mutex change (#6601, addresses the mutex-scope AC)

The `#3707` `IssueCreationMutex` (`loom-daemon/src/issue_creation_mutex.rs`) is
an in-process `tokio::sync::Mutex` held only inside `epic_supervisor.rs`; it
cannot serialize a plain Champion pass (a separate `claude` process) against the
daemon, and extending it would need a persistent forge-visible lock — a
materially bigger change than the failure calls for. That failure was two
creations ~2 hours apart with the first phase closed in between, which the
existence check above closes exactly. The residual — two creators evaluating
this check in the same instant, both observing `EXISTING_COUNT=0` — is the same
already-accepted risk the "Idempotency Guard for Unrevised Epics" documents for
its own marker check: bounded to one extra, dedupable-on-next-pass set rather
than an unbounded stream. No incident evidence implicates that window.

### Step 3: Approve and Create Phase 1 Issues

If all 6 criteria pass (and Step 2.5 above did not hold this phase):

> **Run "Step 2.75: Pre-Creation Existence Check for Phase Issues" above FIRST, with `PHASE=1`.** If it stood down (existing Phase 1 issues found), stop here — do not run the creation loop below.

> **Serialize this phase-issue creation loop against any other issue-creating agent (#3707).** Concurrent `gh issue create` bursts (Architect / Curator-decomposition / another Champion epic-phase run) race on server-assigned issue numbers and cross-contaminate bodies; one filer must finish its full burst before the next starts. See `sweep.md` → "Execution Model → Only Builders parallelize".

1. **Create Phase 1 issues** with `loom:architect` label:

```bash
# For each issue in Phase 1.
# NOTE: emit the machine-checkable phase marker `<!-- loom:epic:<epic-number>:phase:1 -->`
# in the body. Phase-completion detection searches for this exact token (see
# "Detecting Phase Completion"), NOT the natural-language "**Epic**: / **Phase**:"
# prose — which drifts and is unreliable for GitHub `--search in:body`.
./.loom/scripts/create-issue.sh --title "[Epic #<epic>] <Issue Title>" --body "$(cat <<'EOF'
<!-- loom:epic:<epic-number>:phase:1 -->
**Epic**: #<epic-number> - <Epic Title>
**Phase**: 1 of N
**Phase Goal**: <phase 1 goal from epic>

## Description

<Issue description from epic, expanded with context>

## Acceptance Criteria

- [ ] <specific criterion>
- [ ] <specific criterion>

## Dependencies

Part of Epic #<epic-number>. This is a Phase 1 issue with no blocking dependencies.

---
*Created by Champion from Epic #<epic-number>*
EOF
)" --label "loom:architect" --label "loom:epic-phase"
```

2. **Update the epic issue** to track phase progress:

```bash
# Add comment tracking Phase 1 creation
./.loom/scripts/post-comment.sh <epic-number> --body "**Champion: Epic Approved**

Phase 1 issues created and awaiting individual approval:
- #<issue-1>: <title>
- #<issue-2>: <title>

Epic will progress to Phase 2 when all Phase 1 issues are closed.

---
*Automated by Champion role*"
```

3. **Keep epic open** - it tracks progress across all phases.
