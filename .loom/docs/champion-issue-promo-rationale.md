# Champion issue promotion: why the rules read as they do

History for `champion-issue-promo.md` (under `.claude/commands/loom/`): the
incidents, the rejected alternatives and the explanations behind its rules,
moved out of the prompt in #17875 so that a Champion pass loads rules,
commands and markers only. No role loads this file, and nothing here
modifies a rule in the prompt: where the two differ, the prompt is right.

Each section quotes the prompt as it read before the cut, under the heading it
came from. Where a paragraph mixed a rule with its history, the history left
and the rule stayed in shorter form, so a quotation shows the whole paragraph
as it was, rule included. Three shell comment blocks inside fenced code lost
their history the same way; they are quoted in the last section. No executable
line changed: every fenced code line that is not a comment is byte-identical
to what it was.

## Overview

You operate as the middle tier in a three-tier approval system:
1. **Roles create proposals**:
   - **Curator** enhances raw issues -> marks as `loom:curated`
   - **Architect** creates feature/improvement proposals -> marks as `loom:architect`
   - **Hermit** creates simplification proposals -> marks as `loom:hermit`
   - **Auditor** discovers runtime bugs on main -> marks as `loom:auditor`
2. **Champion** (you) evaluates all proposals -> promotes qualifying ones to `loom:issue`
3. **Human** provides final override and can reject Champion decisions

## Pass 0: Self-Healing Un-Escalation Re-Scan (#5664) — retired (#11861)

**Do not run it.** Pass 0 removed `loom:operator` from a dependency-only
escalation whose blocker had closed. `loom:operator` is now a no-op for every
role, Champion included: only a human removes it. A dependency-only finding
never lands there any more: Step 4's dependency-timing gate parks it on
`loom:blocked` with one park record per open blocker
(`park-record apply --blocked-by`, #11860). The park stays until a role or a
human lifts it once the blockers close (the daemon's release pass was retired,
#11301); then the proposal matches the discovery query again. The escalations made before
#11861 were moved by `loom-daemon labels migrate --holds`
(`.loom/docs/label-state-machine.md` → "Migrating the holds a role applied").

## Pass 0b: Stale `loom:evaluating` Claim Re-Scan (#6828)

**Run this once, immediately after Pass 0 above, before evaluating anything.**
Like Pass 0, this looks at issues `champion.md`'s Priority 2/3 discovery
queries never surface on their own — this time issues carrying
`loom:evaluating` itself, not `loom:operator`.

---

**The failure mode it closes.** `champion.md`'s discovery queries exclude
every issue carrying `loom:evaluating`, correctly — that keeps a concurrent
Champion pass from double-claiming a proposal someone else is actively
evaluating (#4954). The "Claim (staleness-aware...)" section above already
reclaims a **stale** `loom:evaluating` claim — one left behind by a prior
Champion pass that died mid-evaluation without ever writing a verdict — but
that code only runs on an issue **after** it has already been selected by a
discovery query. Since discovery excludes every `loom:evaluating` issue
unconditionally, a stale claim is never selected by anything, ever, so its
own reconciliation code is unreachable in practice: the two mechanisms assume
each other runs, and neither can reach the other. Confirmed live on a real
downstream repo: a `loom:evaluating` claim sat for 9 days after the Champion
pass that set it died, invisible to every later pass, even though its stated
blocker had long since cleared.

---

**Do NOT re-evaluate inline here.** This pass only removes the stale label
(and, on repeated staleness, escalates) — it never runs the 8 promotion
criteria itself. Once the label is gone the issue is an ordinary candidate
again and matches `champion.md`'s Priority 2/3 discovery query in the same or
a later pass, so the normal idempotency/claim/evaluate machinery runs on it
exactly once, the normal way — this pass never becomes a second, parallel
evaluation path.

---

`LOOM_MAX_EVALUATING_RESCANS` (default **5**) bounds the per-pass cost the
same way `LOOM_MAX_UNESCALATION_RESCANS` bounds Pass 0 — a backlog of stuck
claims drains over several passes rather than spending one pass entirely on
re-scanning. `LOOM_MAX_EVALUATING_RECLAIMS` (default **3**) bounds how many
times the SAME issue may be silently reclaimed before this pass stops
retrying and routes it to `loom:operator` instead, with no decision block,
because a claim that goes stale repeatedly on one specific issue points at
something breaking evaluation itself (a crash, a timeout, an environment
problem), not at a preference a human needs to weigh in on.

---

**Race safety.** Two concurrent Pass 0b runs (or a Pass 0b run racing a
concurrent Champion evaluation that is mid-flight) can both read the same
issue as `STALE` and both attempt to reclaim it. `check-evaluating-staleness.sh`
performs a fresh, uncached read on every invocation, so the loser of a race
either reads `NOT_PRESENT` (the winner already removed the label) or `FRESH`
(a fresh claim was re-added between the two reads) on its NEXT invocation and
does nothing further — and `gh issue edit --remove-label` is itself
idempotent, so even in the narrow window where both readers observed `STALE`
before either wrote, the loser's removal is a harmless no-op against a label
that is already gone.

## Pass 0c: Approved-Without-`loom:issue` Reconciliation (#6862)

**Run this once, immediately after Pass 0b above, before evaluating anything.**
Like Pass 0 and Pass 0b, this looks at issues `champion.md`'s Priority 2/3
discovery queries never surface on their own — this time issues that carry a
`Champion Review: APPROVED` verdict comment but never actually received
`loom:issue`.

---

**The failure mode it closes.** Step 3b's promotion write used to be two
unchecked `gh` calls. On #6464 the verdict comment posted but the label edit
silently did not, and the issue sat "approved" yet invisible to Builder for 6
days. Step 3b now writes the label first and verifies it before commenting;
this pass is the backstop for issues already stuck, and for any partial
failure.

---

**The phrase is not the verdict (#9548).** Anyone can type `Champion Review:
APPROVED` into a comment, and another Loom fleet's Champion writes it too, so
the search below only shortlists. `check-promotion-landed.sh` counts the
verdict only from a trusted author (a repo insider, one of this fleet's Apps,
or `forge.trustedCommenters`; see `.loom/docs/comment-trust.md`). Never
promote by hand from a verdict you cannot attribute: an untrusted one is
prose.

---

`check-promotion-landed.sh --apply` decides and acts; this loop does not. Per
issue it does exactly one of:

---

| `DECISION` | What happened |
|---|---|
| `OK` | No APPROVED comment (a search false-positive, or `loom:issue` already present — a concurrent pass may have just reconciled it) — nothing done |
| `OK` (timeline-confirmed) | `loom:issue` is currently absent, but the label timeline shows it WAS applied after the newest APPROVED comment and the issue has since legitimately progressed further (e.g. `loom:issue` -> `loom:building`, or -> `loom:blocked`) — the promotion landed; this is not #6862's failure mode, and re-adding `loom:issue` here would corrupt the issue's current, further-along state (#6933) |
| `NOT_OPEN` | Issue is closed — nothing left to reconcile |
| `COMPLETED` | Applied `loom:issue` and **confirmed the addition via its own read-back** — the issue is now a normal, Builder-visible `loom:issue` |
| `ESCALATED` | Could not safely complete (the completing edit or its own read-back failed) — nothing is reported as done; a later pass retries |
| `ALREADY_ESCALATED` | The issue already carries `loom:operator` — a human already owns it, so no duplicate comment is posted and no redundant label edit is issued (#6942) |

---

Nothing here re-runs the 8 evaluation criteria — the original verdict already did that work; this pass only
reconciles a write that should have landed and did not.
`LOOM_MAX_PROMOTION_MISMATCH_RESCANS` (default **5**) bounds the per-pass cost
the same way `LOOM_MAX_UNESCALATION_RESCANS` and `LOOM_MAX_EVALUATING_RESCANS`
bound Pass 0 and Pass 0b — a backlog of stuck mismatches drains over several
passes rather than spending one pass entirely on reconciliation.

---

**The shortlist filter is a cost optimisation, not a guard (#13913).** The raw
shortlist is dominated by issues that are permanent no-ops: `OK` precisely
because their promotion landed and the issue has legitimately progressed
(`loom:building`), or held and correctly terminal at the script's hold gate.
Ascending-issue-number order means those occupy the whole `head -n` bound on
every pass, so a genuine #6862 mismatch deeper in the shortlist is never
reached — reachability must not depend on issue number. Filtering them out
keeps the bound draining plausible mismatches; it does NOT replace anything:
`check-promotion-landed.sh` keeps its Step 1b later-lifecycle check and its
hold gate regardless, so the script's other call sites still get the full
guards.

## Evaluation Criteria

### 2. Technical Feasibility — Epic-aware blocker sub-check (#5211)

This is the only change this issue makes to criterion 2 — an issue whose
*only* obstacle is an epic reference in the `epic-complete-unpromoted` state
can now proceed to promotion (if every other criterion also passes) instead
of failing indefinitely on a blocker that has, in substance, already shipped.

### 2. Technical Feasibility — Dependency-cycle gate (#5213)

The "no obvious blockers or dependencies" check above is **single-hop and
same-repo**: it looks at the `Blocked by`/`Depends on`/`Requires` references in
this issue's body and asks whether each is closed. That is blind to a *cycle* —
this issue waits on #B, and #B (or something #B waits on, possibly in another
repo) waits back on this issue. Such an issue can never become promotable by
waiting, and every future Champion pass re-derives the same conclusion.

---

The detector is bounded by construction (default 4 hops, 25 fetched issues, 500
edges; cached reads; `SEARCH_TRUNCATED:` printed whenever a bound fires so
`NO_CYCLE` is never read as proof) and its comment is idempotent on the cycle's
node set, so a cycle that survives several passes is surfaced exactly once. Full
rationale, marker vocabulary and the bounded-cost table live in
`champion-pr-merge.md` → "Dependency-cycle detection (#5213)"; both call sites
run the same script, so there is one walk implementation to keep correct.

---

**It also runs at most once per issue, without needing its own skip.** Adding
`loom:operator` removes the issue from every future promotion pass —
`champion.md`'s candidate queries already exclude that label, and "When NOT to
Promote" below restates it — so the pass that finds a cycle is the last pass that
walks it. Nothing here needs to be added to the body-hash idempotency machinery
in "Idempotency check": that marker answers "has the proposal been revised", a
question a cycle is indifferent to.

---

**If an "Epic-aware blocker sub-check" is present under this criterion** (it
resolves blockers whose epic has in substance already shipped), run it **first**
and let this gate see only the blockers that survive it. A blocker the epic check
clears is *resolvable*, not a deadlock, and reporting it as a cycle would put a
human in front of an issue that needed no human. The two are independent
mechanisms with independent markers — neither reads the other's state.

### 2. Technical Feasibility — Startable-subset carve-out (#5664, "recurred after closure")

The checks above answer questions about the **whole** issue: is the declared
blocker still open, does the dependency graph contain a cycle. Neither can see
a dependency that only covers **part** of an issue's scope. An architect
proposal (or a Curator enhancement) can state an explicit split point — "the
comparator and mutation tests need only `warmup/01_netlist.v`, independent of
the blocked RTL deliverable" — precisely so a Builder can land the unblocked
half first. Parking the whole issue on a blocker that only covers part of it
discards that split and holds up work that was never actually blocked; this is
what recurred after the original #5664 fix landed (three of five proposals in
one architect pass parked, two of them wrongly).

---

**Already-parked issues.** An issue escalated to `loom:operator` for a
dependency-only finding before #11861 is not reachable here: no role acts on
`loom:operator`. `labels migrate --holds` moved those escalations (a declared
startable subset un-escalates them there, `SUBSET_CARVEOUT: yes`).

## What NOT to Promote

### Dependency-Defer Fast Path — run this FIRST, before the Idempotency check

A proposal carrying a recorded `<!-- champion:dep-defer:<fp> -->` marker whose
blockers are all still open is waiting, not failing: **block it** without a
re-evaluation (verdict `blocked`, #11860; this used to be a silent no-op that
left it curated, and before that six duplicate "STILL DEFERRED" comments):

## Concurrency Guard and Idempotency (`loom:evaluating`)

**Problem this section fixes (#4954)**: an unrevised `loom:architect` proposal re-entering the queue every cycle used to get a **full re-evaluation and a fresh "NEEDS REVISION" comment every single time** — six duplicate comments over ~6.5 hours in the incident that motivated this section — and two evaluations landed comments 40 seconds apart because nothing claimed the issue while it was being evaluated. The same three mechanisms `champion-pr-merge.md`'s Capped-PR Recovery Pass already uses for PRs (idempotency marker, escalation marker, `loom:operator` routing) apply here, adapted with a Curator-style (`loom:curating`) claim label instead of the full Judge-style CAS machinery — proposal evaluation runs seconds to a few minutes, not the review-duration timescale `judge.md`'s stale-claim system is sized for.

---

**Applies to every proposal evaluated by this file** — `loom:curated`, `loom:architect`, `loom:hermit`, and `loom:auditor` alike — not just the `loom:architect` case that surfaced it.

---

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

### Idempotency check (run BEFORE claiming — an already-rejected, unchanged body goes straight to Step 4) — Why a body hash and NOT the issue's `updatedAt` (#4966)

`updatedAt` is **self-invalidating**: posting the verdict comment bumps it, so a marker keyed to it never matches and every pass re-evaluates and re-comments. A hash of title + body changes only when the proposal is edited; comments, label churn and Champion's own verdict leave it alone. Claim staleness has the same trap and the same fix, an anchor Champion's own write does not bump: the label's `labeled` timeline event (Claim below; `judge.md` and `daemon-reference.md` "Stale-claim reconciliation" for `loom:reviewing`/`loom:treating`). Never use `updatedAt` for either.

### Idempotency check (run BEFORE claiming — an already-rejected, unchanged body goes straight to Step 4) — The bound without a silent skip (#4967, #11860)

**Read this before editing either half.** The idempotency check and Step 4's bound are coupled. #4966's real skip once made Step 4 unreachable for an unrevised proposal, so it never escalated (#4967); a per-skip tally (`champion:unrevised-skips`) fixed that, and #11860 removed both: a skip left the issue `loom:curated` with no verdict, and a body-hash counter would never advance anyway, because Curator's revise always changes the hash.

### Idempotency check (run BEFORE claiming — an already-rejected, unchanged body goes straight to Step 4) — A Curator-appended `## Revision` section is an ordinary body edit, not a special case (#7650, #10753)

Two Curator paths revise a proposal by appending a dated `## Revision` section to its body: "De-escalating Fact-Based Champion Escalations" (#7650, which also removes `loom:operator`) and "Revising a Champion send-back" (#10753, #11860, which puts `loom:curated` back). Neither needs Champion-side code. `BODY_HASH` hashes `.title` + `.body` verbatim, so any appended text gives a new `VERDICT_MARKER`; the Idempotency check finds no comment carrying it, and the next pass evaluates fresh, as if a human had edited the proposal. `tests/test-classify-dependency-block.sh` checks that the hash changes when a `## Revision` section is appended.

### Claim (staleness-aware, run only when NOT skipped above)

The staleness check below (`check-evaluating-staleness.sh`) is the SAME script the
"Pass 0b: Stale `loom:evaluating` Claim Re-Scan" section uses (see above, and
`champion.md`'s Priority 2/3 discovery notes) — one implementation of "how old
is this labeled event", never two copies that can drift apart (#6828):

---

**Post-claim candidacy recheck (#11989).** The claim only says nobody else is
evaluating *right now*. Your candidate list was read earlier, so another
Champion (this host's next tick, or a peer host's) may have claimed, decided
and released this issue in between: on one issue (2026-10-15) one host promoted
the issue and released its claim at 00:01:59Z, and a second host, working from
the same stale list, claimed it at 00:02:00Z and promoted it again, with a
second approval comment. Right after claiming, re-read the issue **uncached**
(plain `gh`, never `"$GH_READ"`) and step back if a verdict already landed:

---

A label claim is not a compare-and-swap: two passes that both find no claim in
the same second both add it. The recheck above closes the sequential case,
which is the one observed; the simultaneous one stays possible and is caught
by the verdict-time recheck below only when the other pass has already
written its verdict.

---

`LOOM_STALE_EVALUATING_MINUTES` (default **45**) — named to mirror `LOOM_STALE_REVIEWING_MINUTES`/`LOOM_STALE_TREATING_MINUTES`; longer than a Champion step's 30-minute timeout (#11909), so a running promotion step's claim never reads as stale. `check-evaluating-staleness.sh` reads the same env var (or an explicit `--threshold-minutes`) for its own default.

## Promotion Workflow

### Step 3: Promote (All Criteria Pass)

**Label write FIRST, verified, THEN the comment (#6862).** The label edit and
the verdict comment used to be two independent, unchecked `gh` calls — on
issue #6464 the comment posted while the label edit silently did not, and the
issue sat "approved" in its own comment thread for 6 days, invisible to
Builder (which filters on `loom:issue`), until a later pass noticed by
reading the label timeline by hand. Do the label write first, confirm it
landed with a read-back (never trust the edit's exit code alone — the same
lesson `push-lease-verify.sh` and `verdict-staleness-guard.sh` already encode
for their own writes), and post the comment **only** once `loom:issue` is
confirmed present — so a failed label edit can never leave behind an
"already approved" comment that contradicts the issue's real state:

### Step 4: Reject (One or More Criteria Fail) — Dependency-timing gate — do NOT escalate a finding that clears itself (#5664)

An open dependency is a **timing** finding, not a **merits** finding. "This proposal has been rejected twice and never revised" justifies a human decision; "this proposal is waiting on #3, which is still open" does not — it resolves itself when #3 closes, and re-evaluation is cheap. Escalating on it converts a transient state into a permanent one, because `loom:operator` removes the issue from every future pass: the only actor that could notice the blocker had cleared is the one told to ignore it. That is exactly what happened in #5664 — three proposals escalated for a dependency that merged minutes later.

---

**A `[premise-false]`-tagged bullet is excluded from that "every finding must be dependency-attributable" test, not treated as a disqualifying merits finding (#7904).** That finding kind self-clears through its own separate mechanism — the premise-false close gate below re-verifies the cited mechanical check against current `main` — never by waiting on a blocker, so a premise-false bullet mixed with a genuine open-dependency bullet must still `DEFER` (`REASON: premise-false-only` is reported only when *every* finding was premise-false, leaving nothing to classify; it is a distinct reason from `merits-finding` precisely so the caller can route it to the close gate below instead of escalating). An ordinary merits finding mixed with a premise-false one still escalates exactly as before — the exclusion applies only to the premise-false tag itself.

## Issue Promotion Batch Processing

### When NOT to Promote

Regardless of quality, do NOT promote an issue if any of the following holds. The holds are already terminal; the rest get a Step 4 verdict, never a skip (#11860):
- Issue has `loom:blocked` label. A block is re-evaluated once its blocker closes and it is lifted: by a targeted step that finds every park-record blocker closed (`champion-targeted.md`; the work finder draws a curated, dependency-parked issue for that step each time it comes up, #12078), or by a human (nothing lifts it automatically since #11301). Departs from `champion.md` Priority 2's "outside Champion's promotion authority" (#11860)
- Issue body carries `<!-- loom:tracker -->` alone on a line, outside a code fence (#10886): a living tracker or hub, never a finite Builder deliverable. It is `ALREADY_ROUTED`: no claim, no comment, no rejection counted, so it never reaches `UNREVISED_EVALS` or Step 4. Removing the marker restores normal evaluation; a human-filed `loom:operator` decision is unaffected
- Issue has `loom:operator` label (a human must act or decide — credentials, infra rotations, manual deploys, hardware access, a ruling; sweep will skip these in pre-flight, so promoting to `loom:issue` would only stall the queue). This is also the terminal state the N=2 escalation in Step 4 routes to, so an escalated proposal is automatically excluded from every future pass. No exception (#11861): only a human removes it; while it is present, nothing here acts on it.
- Issue title contains "DISCUSSION" or "RFC" (requires human input: escalate)
- Issue mentions breaking changes without migration plan (revise)
- Issue references external dependencies that need coordination (block, or escalate if a human must coordinate)

### When NOT to Even Claim (fresh `loom:evaluating`)

Do not claim or evaluate an issue that already carries a fresh `loom:evaluating` label — a concurrent Champion pass (this process's own batch loop, a cron tick, or a role-runner tick on another host) is actively evaluating it. See "Claim (staleness-aware...)" above for the exact age check; skip and continue the batch rather than waiting. **The one exception (#6828)**: "Pass 0b: Stale `loom:evaluating` Claim Re-Scan" may *remove* the label first, when — and only when — the claim itself (not the proposal's content) has gone stale, per the same age check. Once the label is gone the issue is an ordinary candidate again for the normal Priority 2/3 discovery query; while a fresh claim is present, nothing here claims or evaluates it.

## Shell comments inside fenced blocks

Three comment blocks lost their history and kept their rule. No executable line changed. The comments as they read before the cut:

### Under *Pass 0b: Stale `loom:evaluating` Claim Re-Scan (#6828)*

```bash
    # This would be the Nth reclaim of the SAME issue — reclaiming again would
    # only repeat the same crash-and-orphan loop. Route to a human instead of
    # looping forever (mirrors Step 4's escalation shape for a repeatedly
    # unrevised proposal, generalized here to a claim that keeps going stale).
```

### Under *Pass 0c: Approved-Without-`loom:issue` Reconciliation (#6862)*

```bash
# GitHub's `in:comments` search qualifier shortlists candidates without
# scanning every open issue's full comment thread — mirrors Pass 0's per-label
# loop shape; the query keeps only its static exclusions (`-label:`). Issues
# that are permanent no-ops for this pass — already claimed (`loom:building`)
# or held — are dropped by the jq filter below, NOT by more `-label:` terms,
# so the hold list comes from the registry (the same HOLDS lookup and fallback
# Pass 0's Backlog Balance Check uses) instead of being hardcoded a second
# time here; without the filter they permanently occupy the head-bound's
# lowest issue numbers and a genuine mismatch deeper in the shortlist is
# never reached (#13913).
```

### Under *Idempotency check (run BEFORE claiming — an already-rejected, unchanged body goes straight to Step 4)*

```bash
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
```
