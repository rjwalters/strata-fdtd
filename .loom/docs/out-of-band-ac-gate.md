# Out-of-Band Acceptance-Criteria Gate

The contract behind `champion.outOfBandAcGate` (#12703) and
`<!-- loom:ac-verified sha=<head> -->` (#6883), as Champion's prompt stated it
before #17874 moved it here. Champion's own duties, the read-only Step 4 check and
staying out of the daemon's way, are in
`champion-pr-merge.md` (under `.claude/commands/loom/`); the classifier is
`.loom/scripts/classify-ac-verification.sh` and the hold is `merge_observation.rs`
in `loom-daemon`. Keep this file, the script and the prompt's summary in sync.

**The incident this closes.** In a consumer repo an input filter silently dropped
items — nothing errored, so a filtered run and a genuinely empty one looked
identical. The issue's acceptance criteria therefore named an explicit
end-to-end step: *"confirm the dropped item is processed (or explicitly rejected
on the merits) on the next real run — the current failure is invisible, and a fix
that cannot be observed to work is not verified."* A PR was opened, unit tests
passed, Judge approved, Champion merged and auto-closed the issue. **The fix did
not work.** It rested on a wrong assumption about what the external source
returns; the regression test passed because its fixture *fabricated* the source
payload the fix assumed. Nobody performed the step the AC named, and nothing in
the pipeline noticed it had not been performed. The shape generalizes: any issue
of the form "X was silently missed / dropped / not observed" has it, because the
thing to verify is an **absence**, and an absence is exactly what a unit test
cannot distinguish from a correctly-passing filter.

**Per-repo switch: `champion.outOfBandAcGate` (#12703).** Boolean, **absent =
`true`** (the gate as described below). A repo that tests on its live deployment
and does not want a human hold waiting on a confirmation of a real run sets it
`false` through the normal config tiers (for the fleet state store: the repo's override
in `fleet.yml`; no new plumbing, same resolution as `champion.standingAuthorizations`).
First use case: 2AMLogic/loom-ui. With `false`, neither Step 4's read-only
check nor the daemon's merge-observation pass runs the classifier or the hold for
any linked issue: no
`loom:operator` is added for an out-of-band criterion and the issue closes as
normal. Only an explicit boolean `false` disables the gate; absent, unreadable,
a missing `loom-daemon config` verb or a non-boolean value (including the
string `"false"`) leaves it on. The gate text below stays in this file and is
inert when the switch is off.

**What the gate does.** `./.loom/scripts/classify-ac-verification.sh` reads the
linked issue's body, extracts its acceptance-criteria checklist, classifies each
item, and looks for an evidence marker. It is the enforcement side of the
contract this subsection states; keep the two in sync.

**1. Locating the checklist — AC headings only.** An acceptance-criteria
checklist is every markdown task-list item (`- [ ]` / `- [x]` / `* [ ]`) under a
heading whose text contains **"acceptance criteria"** (case-insensitive) — which
covers every heading this fleet emits: `## Acceptance Criteria`, `## Suggested
acceptance criteria`, `### Sharpened Acceptance Criteria`. The section ends at
the next heading of any level. A criterion's text is its bullet plus its wrapped
continuation lines, joined into one line.

`## Test Plan` and `## Dependencies` checklists are deliberately **not** swept.
Test-plan execution is Judge's, and its posture there is explicitly non-blocking
([Test Plan Execution](https://github.com/2AMLogic/loom/blob/main/defaults/.claude/commands/loom/judge-evaluation.md#test-plan-execution)); folding it in here would hold issues on steps
this gate has no standing to gate. **An issue with no AC heading at all yields no
items (exit `10`) and the issue is handled exactly as it was before this gate existed**
— that is the common case and it must stay a no-op.

**2. Classifying each item — a fixed phrase vocabulary, not judgment.** An item
requires **out-of-band verification** when it contains one of these
instruction-shaped fragments (case-insensitive, with a word boundary on **both**
sides inside the joined criterion — `Production run:` and `(production run)`
match but `reproduction run`, `Production runtime` and `the real runner` do
not, #13900/#17510; a listed inflection keeps matching and reports the
vocabulary phrase: a plural `s` (`on the next real runs` reports `real run`),
`running` for the `… run` phrases (`live running`, never `live runner`), and
the verb forms of `manually confirm`, `manually verify`, `verify manually` and
`observe over` (`manually confirmed`, `manually verifying`); the script's
`OUT_OF_BAND_PHRASES` array, matched in declared order so the
reported phrase is deterministic). Everything else is CI-checkable.

| Failure shape | Phrases |
|---|---|
| Requires a **live external source** | `live verification`, `live run`, `live source`, `live site`, `against the live`, `against production`, `production run`, `real response`, `real page`, `real api` |
| Requires a **real scheduled run** | `real run`, `next run`, `scheduled run`, `cron run` |
| Requires an **observation over time** | `over the next`, `observed over`, `observe over`, `over a period`, `in the wild` |
| **Explicitly declared** out-of-band / manual | `out-of-band`, `out of band`, `manual verification`, `manually verify`, `verify manually`, `manually confirm` |

Bare words are deliberately **excluded**: `live` ("live reload"), `real`
("real-world example"), `run` ("run the test suite"), `verify` ("verify the
output"), `production` ("production build"), `manual`, `observe`, and
`end-to-end` (an end-to-end *test* is ordinarily CI-checkable). Each appears in
ordinary acceptance-criteria prose constantly, so a bare-substring vocabulary
would flag essentially every issue and train its readers to ignore the gate —
the same instruction-shaped-fragment discipline `warn-operator-gated.sh` applies
to its own `PHRASES` (see [Operator-gate advisory scan](https://github.com/2AMLogic/loom/blob/main/defaults/.claude/commands/loom/sweep-scheduling-signals.md#operator-gate-advisory-scan-body-phrase--title-prefix-detection-5137-extended-6391)).

**Contextual exemptions for run mentions (#17510).** The classifier scans the
rest of the criterion after removing the recognized wording or run phrase. A
match elsewhere still holds and the report quotes the full criterion.

- *Documentation wording.* After `the README is updated to say` or the
  equivalent documentation or workflow header comment change, a pair of
  double quotes or backticks delimits the exempt wording. An instruction
  following the closing delimiter is scanned even if it follows without
  punctuation. The unquoted form is limited to a complete description of a
  scheduled run proposing or opening a PR, including the wording about manifest
  changes and human review from klayout-tools #7882. Additional unquoted prose
  keeps the criterion eligible for a hold.
- *Merge audit comment.* The complete assertion `posts the audit comment on
  real runs` can appear on its own, describe the merge path, or follow the
  Rust source file's flag and output clauses from #17273. Here `real runs`
  denotes non-dry-run execution. Human evidence collection, waiting
  instructions, and additional requirements remain eligible for a hold.

**Whole-item exemptions: the `out-of-band` absence declarations (#16385,
#16871, #17510).** An item whose *entire* text is an `out-of-band: <nothing>`
declaration — the bare `out-of-band: none`, `out-of-band: n/a` or
`out-of-band: not applicable`, or the sentence `out-of-band: none; all
criteria are ci-checkable`, optionally extended by `or reproducible with the
command in the issue` — **declares the absence of out-of-band checks and is
classified CI-checkable** — it does not match the group-4 phrase `out-of-band`.
Without the exemption Champion held the close on fully CI-verified issues that
merely stated they needed no live check: the sentence form (kicad-tools
#10971), the bare form, which sent sixteen merged klayout-tools issues to
`loom:operator` (#9102), and — until #17510 — the extended sentence
(sg13g2-serdes #411) and the `n/a` / `not applicable` spellings. The script
applies it to the item after the task-list prefix is stripped, wrapped
continuation lines are joined and whitespace-collapsed, the text is case-folded,
and `` ` `` / `*` / `_` emphasis characters are removed; the matches themselves
are the script's `OUT_OF_BAND_NONE_BARE_RE`,
`^out-of-band:[[:space:]]*(none|n/a|not applicable)[,.;]?$`, and
`OUT_OF_BAND_NONE_RE` (same absence term),
`^out-of-band:[[:space:]]*<term>([,.;][[:space:]]*|[[:space:]]+)all[[:space:]]+criteria[[:space:]]+are[[:space:]]+ci-checkable([[:space:]]+or[[:space:]]+reproducible[[:space:]]+with[[:space:]]+the[[:space:]]+command[[:space:]]+in[[:space:]]+the[[:space:]]+issue)?\.?$`.
The bare form takes optional whitespace after the colon and one optional
trailing `,` / `.` / `;` — `Out-of-band: none`, `Out-of-band: n/a.` and
`**Out-of-band: not applicable**` all match. The sentence form takes, after the
term, `,` / `.` / `;` (optionally followed by whitespace) or plain whitespace,
keeps `ci-checkable` hyphenated, allows the one optional `or reproducible with
the command in the issue` clause and one trailing `.` —
`Out-of-band: none; all criteria are CI-checkable.`,
`Out-of-band: none, all criteria are CI-checkable`,
`Out-of-band: none. All criteria are CI-checkable`,
`**Out-of-band: none; all criteria are CI-checkable.**` and
`Out-of-band: none; all criteria are CI-checkable or reproducible with the
command in the issue.` all match. Both are anchored `^…$` and whole-item **on
purpose**: any additional text in the same item (`Out-of-band: none; all
criteria are CI-checkable, except as noted below`, `Out-of-band: n/a to this
item`), a qualifier on the bare form (`Out-of-band: none yet`,
`Out-of-band: none needed`, `Out-of-band: not applicable yet`), a changed word
(`some criteria are CI-checkable`, `… or reproducible with a command in the
PR`), a missing separator (`noneall criteria are CI-checkable`), and any other
phrasing of "none" — including the spaced siblings `out of band: none` and
`out of band: none; all criteria are CI-checkable`, which the regexes do not
match — still go through `OUT_OF_BAND_PHRASES` unchanged and hold like any
other group-4 criterion. The declaration covers only its own item: a sibling
bullet that does match (`- [ ] Confirm delivery on the next scheduled run.`) is
still reported.

**This phrasing is close-blocking, not advisory.** An issue author or Curator who
writes one of those fragments into an acceptance criterion is not adding
color — they are declaring that a merged, green PR is **not** sufficient
evidence for that line, and Champion will hold the issue open until someone
attests the step. The converse obligation is just as real: do not reach for this
vocabulary when a criterion genuinely is CI-checkable ("the suite covers the
previously-dropped shape" rather than "confirm it works on the next real run"),
or the gate becomes noise. `curator.md` → "Required Sections" carries the same
note for the curation side.

**A checked `- [x]` box is classified exactly like an unchecked one.** In the
incident the person who checked the box was the person whose assumption was
untested; a checkbox carries no author, no timestamp, and no binding to a tree.
Only the marker below satisfies this gate.

**3. The evidence marker: `<!-- loom:ac-verified sha=<head> -->`.** Modeled
directly on `judge.md`'s `<!-- loom:verdict-sha sha=... verdict=... -->` (#5686),
which answers "which tree does this verdict describe"; this one answers **"was
the out-of-band step actually performed, and against which tree"**.

- **Who posts it**: whoever performed the step — the Builder, the operator, or
  the Judge who witnessed a recorded live run (`judge-reference.md` → "Live Verification
  and the Circular-Fixture Smell", form (b)) — and it counts only from a
  **trusted author** (#9548: an outsider's marker is prose).
- **Where**: a comment on the linked issue or the PR, or the PR body when the
  PR's author is trusted. The classifier skips comments that open with a route
  or hold marker. Those notices quote the requested work, including in older
  threads where the notice may contain a literal verification marker.
- **Form**: the full HTML-comment shape with a **hex** SHA of 7–40 characters,
  `<!-- loom:ac-verified sha=<40-char or abbreviated head> -->`. Anchoring to the
  complete comment form is what stops prose that merely quotes the syntax with a
  `<head>` placeholder from reading as a live marker (the #4840 anchoring rule
  `extract-capability-markers.sh` also follows).
- **What it must accompany**: prose saying what was run and what was observed —
  the same requirement a verdict comment carries. The marker is the machine-
  readable half, not the whole claim. **Do not stamp it for a step you did not
  perform**; that converts this gate back into the silent close it exists to
  prevent, with a paper trail that says otherwise.
- **SHA binding**: the marker satisfies the gate only when its SHA is the PR's
  merged `headRefOid` (abbreviation-tolerant in either direction). A marker
  naming a different tree is `STALE-MARKER` (exit `13`) and holds exactly like no
  marker at all — evidence about another tree is not evidence about this one,
  the same fail-safe the verdict-SHA convention applies.

**4. Routing an unmet criterion (#18044).** On exit `12` or `13` — and only on
those two — the issue must **not** be left closed. The PR stays merged: this
gate is about the issue's state, never about reversing a merge. The **daemon**
(`merge_observation.rs` and `merge_observation/ac_route.rs`) picks who can meet
the criterion. Champion does not. The issue stays open on every route.

| Route | When | Labels |
|---|---|---|
| **queue** | every unmet criterion names a batch or simulation job, and none needs a person | `loom:issue`; `loom:operator` and `loom:building` taken off |
| **triage** | no criterion needs a person, and at least one match is doubtful (it names neither a job nor a person step) | `loom:triage`, for the Curator |
| **operator** | any criterion needs a person, or the route cannot be established | `loom:operator` (the hold below) |

**The rule** is a fixed vocabulary, matched per criterion on the same
classifier report, case-insensitive, whole words, ignoring `` ` `` / `*` / `_`.
The most cautious route of all the criteria wins (operator, then triage, then
queue). Person words are tested first:

| Needs a person | Words (with their ordinary inflections) |
|---|---|
| bench hardware | bench, hardware, oscilloscope, multimeter, silicon, physical, real device, solder |
| a login | log in, login, sign in, credential, password, 2FA, MFA, API key, access token |
| a deploy | deploy, redeploy, prod, production, live site, roll out |
| a purchase | purchase, buy, bought, pay, payment, paid, billing, invoice, costs money, spend, procure, subscription, tape-out |
| days, or a schedule | over the next, observed / observe over, over a period, in the wild, day, week, month, fortnight, overnight, soak, daily, weekly, nightly, cron, scheduled, next run, next real run |
| a hand step | manual, manually, by hand, operator, human, maintainer, in person, approve, approval, sign-off |

A **worker job** is named by: batch fleet / job / run / submit / submission /
backend, spot batch, simulate, simulation, `klt sim`, Monte Carlo, ngspice,
spice, corner sweep, PVT corner / sweep / grid. `testbench` (or "test bench") is
a file, not a bench.

**Cannot be established → operator, never the queue or a close**: an empty or
unreadable report; a `loom:frozen` issue; a `loom:operator` hold this gate did
not apply; an unreadable timeline (the pass count); a routing notice no trusted
author posted; and, for the queue, an author who does not pass
`loom-daemon forge promotion-author` (#10827).

**Return and triage.** One notice per `(PR, head)`, marked
`<!-- loom:ac-route route=<queue|triage> pr=<N> sha=<head> -->`, quotes the
criteria; a queue notice says the pass is for that step only. It also carries
`<!-- loom:landed-route pr=<N> -->` so the landed pre-filter (#11853) does not
bounce the issue for having a merged PR. The notice comes first (no notice, no
label change), then reopen, then the labels, the new lane's label last. A write
that fails is retried; an applied route is never applied again, so another
host replaying the merge does not undo a claim, a Curator decision or a hold.

**The pass limit.** A returned or triaged issue gets **two** worker passes. A
pass is a `loom:building` claim on the issue timeline since the merge; one still
held is not finished. After two with no current-head evidence marker the daemon
holds it (`loom:operator`, `loom:issue` taken off). The count is read from the
forge, so it survives a daemon restart and re-processing a merge record cannot
raise it; taking `loom:operator` off restarts it.
`.loom/state/merge-bookkeeping/ac-step-<issue>.json` only lists which issues to
check, and is dropped when the issue closes or the gate clears.

**5. Hold behavior (the operator route).** The hold is, in order (#17154):

1. post one notice per `(PR, head SHA)` hold episode, idempotent on the marker
   `<!-- champion:ac-hold pr=<N> sha=<head> -->`. It quotes the unmet criteria
   and shows the `loom:ac-verified` marker **shape** with a `<head>`
   placeholder so a reader must supply the verified revision (#13900). The
   notice comes **first and gates the rest**: a hold whose reason is not on the
   issue is a silent `loom:operator` label that neither the operator nor any
   role can act on;
2. reopen the issue if GitHub's own `Closes #N` linkage already closed it —
   the load-bearing half, since by the time anything runs the silent close has
   usually already happened;
3. add `loom:operator` (the engine has stopped until a human performs or attests
   one step). Idempotent.

**No notice, no hold.** If the notice cannot be posted, nothing is reopened or
labeled: the issue stays exactly as found, the close check is left unmarked, and
a later pass retries (#17154 — the order used to be reopen → notice → label, and
240 of the 336 issues one host held carried no notice at all).

**To clear a hold or finish a returned step**, perform the quoted criteria on the
merged PR head. A marker attests only the revision it names. If a scheduled
run or deployment used another revision, or its revision is unknown, record
what you observed, leave the criterion open and post no marker.

After verifying the criteria on the merged head, comment with what you ran and
observed, ending with `<!-- loom:ac-verified sha=<head> -->` (full 40-char SHA
or a 7+-char abbreviation of the merged head), then close the issue. On a
returned step, the Builder must first confirm that
`classify-ac-verification.sh --issue <N> --pr <PR>` exits `11`. No new PR is
needed. If the criterion was never actually out-of-band, reword it so it no
longer reads as live/scheduled/over-time.

**6. Exit `1` (ERROR) is no verdict — leave the issue as found and retry.**
A missing classifier script, one that could not spawn, or a usage,
precondition, or processing failure indicates a host fault, so the
daemon neither holds nor closes on it: the issue stays exactly as found (not
reopened, not labeled, not closed), a WARNING naming the issue and PR is
recorded, and the close check is left unmarked so a later tick retries it,
bounded by the record TTL like any other unestablished fact (`close_check` in
`merge_observation.rs`, #17154). Never group `1` with `12`/`13`: those are
verdicts that an out-of-band criterion is unmet, and only a verdict earns a
hold — which reopens the issue and routes it to the operator. Until #17154 the
daemon did group them, and one host reopened 336 closed, merged issues and
held every one for the operator, 240 with no notice at all (the likely
path: its classifier could not run). The cost of the new direction is
accepted: while the classifier is broken no hold is applied, and one broken
past the record TTL leaves an unverified issue closed — the pre-#6883
outcome for that one issue, recoverable by hand, against a fleet of silent
holds for the old direction.

**Withholding is not holding.** The `ci-green` criterion fails closed on an
ambiguous CI read (#6211) by *refusing to merge*; this gate's hold is an
*action on the issue*, and the safe direction for `1` is the one that acts on
nothing. The dependent-unblock gate in Step 4's script above still withholds
on `1`, and should: it only declines to unblock dependents and never reopens
or labels anything, so being conservative there costs a delayed unblock and
nothing more. Leave that `case` as it is, and do not copy it into the hold.

**7. What this gate does NOT catch — a clear result is not an all-clear.** The
signal is a fixed phrase vocabulary over an AC checklist, so it cannot see: an
out-of-band requirement stated only in the issue's **prose** rather than as a
checklist item; one phrased in vocabulary nobody anticipated ("watch it for a
fortnight"); or a criterion that is CI-checkable **as written** but whose test
fabricates the external payload it asserts on — that last one is Judge's
"circular fixture" smell (`judge-reference.md` → "Live Verification and the
Circular-Fixture Smell"), and the two
mechanisms are complements, not substitutes. Do not extend the vocabulary to
chase semantic cases (cf. `sweep.md` → "What this scan does NOT catch"): a
broader list would still miss the next phrasing while flagging ordinary prose.
