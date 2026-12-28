# Champion epic evaluation: why the rules read as they do

History for `champion-epic.md` (under `.claude/commands/loom/`): the incidents, the rejected alternatives and the explanations behind its rules, moved out of the prompt in #17876 so that a Champion pass loads rules, commands and markers only. No role loads this file, and nothing here modifies a rule in the prompt: where the two differ, the prompt is right.

Each section quotes the prompt as it read before the cut, under the heading it came from. Where a paragraph mixed a rule with its history, the history left and the rule stayed in the prompt in shorter form, so a quotation shows the whole paragraph as it was, rule included. The shell comment blocks inside fenced code that lost their history are quoted in the last section. No executable line changed: every fenced code line of the prompt that is not a comment is byte-identical to what it was.

A bare file name below (`champion-epic.md`, `champion-common.md`, `champion-epic-standdown.md`, `test-*.sh`) is relative to `defaults/.claude/commands/loom/` or `defaults/scripts/tests/` in the Loom repository. The maintainer notes for the rejection guard's own code are a separate page there, `docs/design/champion-epic-guard-invariants.md`, which does not ship. The history of the proposal-side guard this one was ported from is in [champion-issue-promo-rationale.md](champion-issue-promo-rationale.md).

## Idempotency Guard for Unrevised Epics (`champion:epic-verdict:body-*`)

### What this is

Two paragraphs that came before the rules, now one:

> **Problem this section fixes (#5865)**: without it, Step 4 re-evaluated the 6
> criteria and posted a fresh "Epic Needs Revision" comment on **every** pass, so
> an unrevised epic accumulated one near-identical rejection per cycle indefinitely
> and no human was ever pulled in. This ports `champion-issue-promo.md`'s
> "Concurrency Guard and Idempotency (`loom:evaluating`)" (#4954/#4966/#4967) —
> its "Bounding the silent skip" invariants apply verbatim, with `Champion Review:
> Epic Needs Revision` for `Champion Review: NEEDS REVISION`. Only what differs is
> restated below.
>
> **Deliberately NOT ported.** The `loom:evaluating` claim label — epic approvals
> are rate-limited to one per iteration and sit outside the high-frequency proposal
> loop, so a concurrent-evaluation race is bounded by the body-hash marker to one
> extra comment. The dependency-timing gate and Pass 0 self-healing un-escalation
> (#5664) — none of the 6 epic criteria is a blocker-state finding that clears
> itself; an epic whose *phase* names an external blocker is held by Step 2.5
> without a verdict at all.

### What this guard must never suppress

The first and third bullets:

> - An **approved** epic never carries the marker. Step 2.5's Epic-Aware Blocker
>   Check and everything under "Phase Progression" run on every pass exactly as
>   before (the #5211 caveat: a blocker's state changes underneath an unchanged
>   body, so a body hash can never gate it).

> - **Step 0's Completion-First Check (#6516) and Step 0.5's Tracking-Umbrella
>   Stand-Down (#7666).** Whether an epic is *finished*, or has been *decomposed
>   by someone other than Step 3*, is a fact about its children, not its text —
>   children close or appear underneath a byte-identical body, so the marker keeps
>   matching. So a marker match must run Step 0 and Step 0.5 **before** it skips or
>   escalates, or a healthy epic escalates on a stale rejection.

Under *Hard constraint: this marker has exactly one writer*, the last bullet:

> - **If this file has no template for the situation you are in, add one** (as
>   #7666 did, in Step 0.5) — never reuse a marker name documented for something
>   else. `defaults/scripts/tests/test-champion-epic-verdict-marker-scope.sh`
>   enforces the single-writer rule statically.

### The check (run FIRST, once per epic — before Step 0)

The outcome table's first row:

```text
| No marker match — a new epic, or one revised since its last rejection | Step 0 (Completion-First Check) → Step 0.5 (Tracking-Umbrella Stand-Down) → Step 1 (Read) → Step 2 (Evaluate) → Step 2.5 → Step 3 or 4. Either of Step 0 / Step 0.5 may end the pass on its own (close / operator ask / stand-down); only an epic that is neither finished nor already decomposed reaches the structural criteria — that part is then a **full** re-evaluation, exactly as before this section existed |
```

## Epic Approval Workflow

### Step 0: Completion-First Check — ask "is this already done?" before "is this well-shaped?" (#6516)

> The 6 criteria above describe an epic **awaiting decomposition**. Run against an
> epic whose work is already decomposed, executed, and merged, they are a
> **permanent deadlock**: nobody retrofits a Phase 1/2/3 skeleton onto finished
> work, so the finding never clears and the epic stays open forever, blocking every
> dependent that cites it (the #6516 incident: all four children closed, deliverable
> merged, and two buildable downstream issues sat `loom:blocked` for days). So:
> **completion is checked first, and a completion candidate never reaches Step 2's
> structural criteria on that pass.**

#### 0c. Close, or ask the operator to

> **A closed verification child settles the residue it was filed for (#10935).** The
> child filed below carries `$VERIFY_MARKER` and is itself a strong child, so once
> it closes the next pass reaches 0c with `STRONG_OPEN == 0` and the same residue.
> Read its outcome first (`VERIFY_STATE`, below): `completed` means the check
> passed, so criteria 2 and 4 are **waived for that residue only** (criteria 1 and 3
> and `EPIC_CHILD_DISCOVERY_COMPLETE=yes` still apply) and the epic closes;
> `not-planned` means it was abandoned, not passed, so it routes to the ranked
> decision as `judgement`. Without this rule the verification child would dedupe on
> `EXISTING` forever and the epic would stall with no close, no ask and no hold.

> **0a routes; 0c writes only on 0a's say-so.** The block gates every write on
> `$STEP0A_OUTCOME`, the variable 0a's block publishes, and writes nothing unless
> it is one of the three outcomes 0a's table sends here (`completion-candidate`,
> `downgraded-weak-open`, `low-confidence-weak-closed`). `undecomposed`,
> `incomplete` and `open-containment` belong to other steps, so an agent that runs
> 0c on such an epic anyway gets no close, no operator ask and no child — an ask
> there would add `loom:operator` and hold the very decomposition the epic still
> needs (#15887). Run 0a's block and this one in the **same shell**: with
> `STEP0A_OUTCOME` unset — 0a's block did not run there — this block fails closed
> and writes nothing.

> `$RESIDUE_KIND` is assigned in the block above: `machine-checkable` for 0b's
> non-empty `$MISSING` and for a verification the epic body itself states;
> `judgement` for prose-only containment, an open weak reference,
> and criterion 4. When unsure, it is `judgement` — but still a ranked decision,
> never a bare `loom:operator` (a hold with no `decision` block is what #10935
> removes).

#### 0d. Behavioral checks (what a change to this section must still produce)

The table of required outcomes stays in the prompt. The list that followed it restated, for an editor, rules that 0a, 0b and 0c each state where they enforce them:

> **Invariants a future edit must preserve:**
>
> - **Completion is evaluated before structure, never after.** Reordering these so
>   Step 2 can reject first reinstates the exact deadlock (#6516).
> - **Discovery stays marker-independent.** Narrowing 0a back to the phase-marker
>   query re-blinds the check to every epic Champion did not decompose itself.
> - **Nothing closes on prose alone.** Weak (`Epic #N` mention) evidence may only
>   reach the operator ask; autonomous closure requires containment. The same
>   holds in the other direction: an *open* weak reference (`WEAK_OPEN > 0` with
>   `STRONG_OPEN == 0`, e.g. an unlabelled `[Epic #N] Phase M` child, #15861 —
>   whether containment children are closed or absent) routes to that operator
>   ask naming the open issue numbers — a completion candidate needs
>   `WEAK_OPEN == 0`.
> - **A failed or truncated read is never "no children".** Discovery that did not
>   complete must not reach 0b/0c's close, however many children closed (#10935).
> - **The operator is asked only through a ranked decision.** A machine-checkable
>   residue goes to an agent as a verification child; a judgement residue goes
>   through `operator-decision apply`. A bare `loom:operator` is neither.
> - **Absence of children is undecomposed, not done.** All-zero counts must route
>   to Step 0.5 (which declines) and on to Step 1, never to 0c.
> - **0c writes only on 0a's say-so.** 0c's block gates its writes on
>   `$STEP0A_OUTCOME`, never on a predicate it re-derives from the counts, so
>   0a's table and 0c's enforcement are one list (#15887). An unset value fails
>   closed.

### Step 2.5: Epic-Aware Blocker Check Before Creating Phase Issues (#5211)

> An epic's own phase description sometimes names an external blocker — e.g.
> "Phase 1 — Blocked by: `owner/repo#N`" — often another epic, sometimes in a
> different repo. **Do not read that reference as a bare `state == OPEN` check** —
> an epic can sit open for months after every capability child has shipped, simply
> because nobody ran "Epic Completion" below to close it; treating that as a live
> block is what produced the unrecoverable cross-repo deadlock behind #5211.

Two rows of the `EPIC_BLOCK_STATE` table, and the paragraph that followed it:

```text
| `blocked-not-started` / `blocked-in-progress` | Genuine, unresolved blocker — hold this phase (comment + keep `loom:epic`), exactly as before this section existed |
| `epic-complete-unpromoted` | **Proceed to Step 3 / next-phase creation anyway.** Unlike a proposal in `champion-issue-promo.md` (which can only pass or fail a promotion decision), Champion evaluating an epic already has standing authority to create phase issues directly — so here the constructive action *is* "unblock and proceed", not just "stop failing the check". The shared check still posts its flag/escalation comments on this epic (as `DEPENDENT_ISSUE`) and on the referenced epic, exactly as documented in `champion-common.md` Step 4, so the trail is preserved even though this epic itself is not held |
```

> This changes behavior only for `epic-complete-unpromoted` — an epic whose
> external blocker is genuinely still in progress or not yet decomposed
> continues to hold exactly as it did before this section existed.

### Step 2.75: Pre-Creation Existence Check for Phase Issues (#6601)

> **Problem this section fixes (#6601)**: neither creation site had *any*
> pre-creation existence check, so a later pass re-ran phase-issue creation for an
> already-completed-and-closed phase and created a second, duplicate set carrying
> the identical marker. The two creations were ~2 hours apart, not simultaneous —
> a missing idempotency check, not a race — so the fix is a query, not a lock (see
> "Why this alone is sufficient — no mutex change" below).

> **Phase-form normalization (#6967)**: the marker's phase token is not always a
> plain integer — a foreign convention or another tool can leave a letter-form
> marker (`phase:B`) on an existing issue, and a later pass re-deriving `PHASE=2`
> must still recognize it as "already exists" or it creates a duplicate; an exact
> literal `--search` match cannot (GitHub treats `phase:B` and `phase:2` as
> unrelated). `canonicalize_phase()` maps both forms (`A`/`B`/`C`/… and
> `1`/`2`/`3`/…, case-insensitively) to the same integer; an unrecognized token
> is left as-is so it can never *falsely* collapse into a match.

> **Title-identified phase children (#15856)**: the marker query saw only
> children carrying `<!-- loom:epic:N:phase:M -->`. A phase issue filed directly
> — by the operator or another role — commonly carries the `loom:epic-phase`
> label and an exact `[Epic #N] Phase M: …` title but no marker, so this check
> reported `EXISTING_COUNT=0`, and "Detecting Phase Completion" below reported an
> empty phase for a phase that exists (kicad-tools#5784 and #6441). Both call
> sites now read the **same** widened candidate set — every `loom:epic-phase`
> issue, each one's own phase token taken from its marker, else from its anchored
> title. They must be widened together: completion alone would let a title-only
> phase read as complete while this check still saw nothing for phase N+1 and
> created a duplicate set, which is exactly what #6601 added this section to
> prevent.

#### Why this alone is sufficient — no mutex change (#6601, addresses the mutex-scope AC)

This section was replaced in the prompt by one sentence: no lock is added, because the duplicate was two creations two hours apart and the same-instant race is bounded to one extra, dedupable set. The reasoning:

> The `#3707` `IssueCreationMutex` (`loom-daemon/src/issue_creation_mutex.rs`) is
> an in-process `tokio::sync::Mutex` held only inside `epic_supervisor.rs`; it
> cannot serialize a plain Champion pass (a separate `claude` process) against the
> daemon, and extending it would need a persistent forge-visible lock — a
> materially bigger change than the failure calls for. That failure was two
> creations ~2 hours apart with the first phase closed in between, which the
> existence check above closes exactly. The residual — two creators evaluating
> this check in the same instant, both observing `EXISTING_COUNT=0` — is the same
> already-accepted risk the "Idempotency Guard for Unrevised Epics" documents for
> its own marker check: bounded to one extra, dedupable-on-next-pass set rather
> than an unbounded stream. No incident evidence implicates that window.

## Phase Progression

### Detecting Phase Completion

> This checks whether **this epic's own** Phase N children are all closed, to
> decide whether to create Phase N+1 — one phase at a time. `champion-common.md`
> → "Epic-Aware Blocker Check" Step 2 generalizes the same query across every
> phase of a *different* epic named as a blocker (#5211); **Step 0** answers "is
> *this* epic finished overall" via `discover_epic_children`, since this query
> sees only phase children — by marker or `[Epic #N] Phase M` title — and is
> scoped to one phase (#6516). It reads the same candidate set and the same
> phase-token rule as Step 2.75 above; keep the two call sites identical
> (#6967, #15856).

> **Idempotency guard on the "not yet complete" branch
> (`champion:epic-phase-progress:*`, #7188)**: a `**Champion: Phase progress
> update**` comment is posted only when the *observed state* changed since the
> last one — a hash of the phase's open/closed issue-number sets plus any
> epic-text gate status is embedded in the comment and checked before posting, so
> an unchanged epic is skipped silently instead of accumulating one near-identical
> comment per pass. Unlike the "Idempotency Guard for Unrevised Epics" above,
> **no escalation ladder is added here**: an unchanged, in-progress epic is not
> stuck, it is *waiting* — the same state Step 2.5's blocker hold and Step 0.5's
> tracking-umbrella stand-down (#7666) treat with permanent silence. Indefinite
> silent-skip on no change is the correct steady state, not a bug to bound.

A paragraph that followed the outcome table restated the one above it:

> Unlike the rejection-path guard's `PRIOR_REJECTIONS` / `SKIP_STREAK` tally and
> `LOOM_MAX_UNREVISED_EVALUATIONS` cap, there is no escalation counter here and
> none is needed — see the rationale above ("no escalation ladder is added
> here").

## Shell comments that lost their history

These comment blocks sit inside fenced code in the prompt. Each kept its rule and lost its narrative; the code around them did not change.

Under *The check*, reading the verdict comment:

```bash
  # Marker AND rejection title (#8795): a pre-#7666 stray carries the marker on
  # a PASSING verdict, whose skip tally would otherwise read as this revision's
  # rejection history.
```

Under *The check*, the un-park:

```bash
  # Operator un-park (#7921): loom:operator removed AFTER this revision's
  # own rejection is a human ruling on THIS body — keep it in flow, unrevised,
  # until the body changes (a revision posts a newer verdict and resumes the
  # ladder). Without it the very next pass re-escalates: no label distinguishes
  # "ruled on" from "never escalated", and the tally is already at the cap.
  # The actor is deliberately not inspected; BOT_UNESCALATABLE (a
  # champion:proposal-escalated comment — classify-dependency-block.sh's own
  # precondition for un-escalating anything, which Step 4 never writes) and a
  # non-empty VERDICT_CREATED_AT are what keep that safe (#7965; notes below).
```

Under *The check*, before the branches:

```bash
  # NOTE: the branches below are reached only if Step 0's Completion-First Check
  # and Step 0.5's Tracking-Umbrella Stand-Down both declined to act. Run them
  # first — an epic can finish, or be decomposed by someone else, under an
  # unchanged body, and this marker matches by construction on exactly the
  # rejected-then-completed (#6516) and rejected-then-decomposed (#7666) epics
  # that must not be skipped into silence or escalated.
```

```bash
    # Stray marker: no "Epic Needs Revision" comment stands behind the match —
    # none was ever posted (#7666), or the comment CARRYING the marker is not
    # itself a rejection (#8795; PRIOR_REJECTIONS spans the whole issue history,
    # so rejections of a SUPERSEDED body cannot stand in for this check). Only
    # Step 4's rejection branch may write this marker (see "Hard constraint"
    # above), so either shape is a defect in the writer — not an unrevised
    # rejection and not a stuck epic. Never tally it, NEVER escalate on it. A
    # failed REST re-read lands here too, in the safe direction (#7965).
```

Under *Step 0 — 0a*:

```bash
# Read champion-common.md → "Step 1.5 — discover an epic's children" if not
# already loaded this pass, then:
# owner/repo this Champion is running in, derived with zero API calls — the same
# derivation champion-pr-merge.md Step 5 uses.
```

Under *Step 0 — 0b*:

```bash
# Path-shaped backticked tokens in the epic body. The required directory
# component is deliberate: it keeps `loom:epic-phase`, `cargo check`, and a
# prose "see README.md" out of the deliverable set, at the cost of missing a
# top-level file — precision matters more here, because a false "missing" only
# downgrades to an ask while a false "present" would close live work.
```

Under *Step 0 — 0c*, before the branch:

```bash
# Residue kind (0c's routing). Computed here, before the branch reads it:
#   machine-checkable — 0b's non-empty $MISSING, or a verification the epic body
#     itself states ("verify that …", "confirm …"; set it by hand and name the
#     check in $UNCERTAINTY).
#   judgement — everything else (criterion 4's comment, prose-only containment,
#     an open weak reference: WEAK_OPEN > 0).
```

Under *Step 0 — 0c*, gating the writes:

```bash
# 0a routes, 0c enforces (#15887): the outcome 0a publishes is the single
# routing source, so this block cannot drift from 0a's table. Only the three
# outcomes that table sends here may write; incomplete / open-containment /
# undecomposed are another step's, and an unset value (0a's block did not run
# in this shell) fails closed.
```

Under *Step 0 — 0c*, inside the not-confident branch:

```bash
  # Not confident enough to close unilaterally. Classify the residue (#10935):
  #   machine-checkable — 0b's missing path, or a verification the epic body
  #     states ("verify that …", "confirm …"): an agent can run it → route to an
  #     agent as a verification child. NEVER a bare loom:operator.
  #   judgement — criterion 4's outstanding-content comment, prose-only
  #     containment, an open weak reference (0a's downgraded candidate), or an
  #     acceptance call: → a ranked operator decision.
```

Under *Step 2.75*, fetching the candidates:

```bash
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
```

Under *Step 2.75*, the filter:

```bash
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
```

Under *Step 2.75*, the stand-down branch:

```bash
  # Already materialized. CLOSED counts exactly the same as OPEN — a phase
  # closed as merged-and-shipped AND a phase closed as "not planned" both
  # count as materialized: either way the set of issues for this phase
  # already exists and must never be recreated. (Explicit AC decision,
  # #6601: "not planned" is not treated differently from "merged" here —
  # both are simply CLOSED to this state==all query.)
```

Under *Detecting Phase Completion*, fetching the candidates:

```bash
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
```

Under *Detecting Phase Completion*, the filter:

```bash
# Keep only the candidates whose own phase token canonicalizes to THIS phase:
# the marker's, else the digits of an anchored `[Epic #N] Phase M` title — the
# same rule as Step 2.75 above, where it is documented in full (#15856). This
# is what makes `phase:B` count toward `PHASE=2` (both canonicalize to 2)
# while `phase:1` never counts toward `PHASE=2` (#6967), and `Phase 10` never
# toward `PHASE=1`. An issue carrying both forms counts once.
```

Under *Detecting Phase Completion*, the not-complete branch:

```bash
    # Not yet complete — or the candidate page was truncated
    # (`PHASE_PAGE_FULL=yes`): an open child may be the row that was cut, so
    # completion is not proven and the counts below are a lower bound. Only
    # post a "Phase progress update" status comment if the observed state
    # actually changed since the last one (#7188) — sorted
    # issue-number sets, not just counts, so two different issues swapping
    # open/closed while the totals happen to match is still seen as a change.
```
