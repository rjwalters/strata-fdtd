# Work Plan

Backlog snapshot from current GitHub label state, maintained by the Guide role.
Direction lives in the hand-written roadmap: `ROADMAP.md`.

The body below is a snapshot of GitHub label state as of the last merged docs-maintenance PR — it may lag live labels until the next one merges. The `_Generated:` stamp at the top of the generated region dates the snapshot; `git log -1 -- WORK_PLAN.md` finds the merge that wrote it.

<!-- Maintained automatically by the Guide triage agent. Manual edits are fine but may be overwritten. -->

<!-- guide:plan-body:start -->
_Generated: 2026-12-27T07:29:01Z (snapshot; compare against live labels)_
## Operator Attention: Merge-Risk-Hold Pileup

Judge-approved PRs under a hold (`loom:blocked` or `loom:operator`) — a human merge decision, or the prerequisite shown, is missing.

- **#132**: chore: refresh lockfiles and require Python 3.11 *(held: champion critical-file hold)*

## Very Important

`loom:very-important` (one counts per workspace); every stage takes these first.

- **#118**: Refresh dependencies

## Important

`loom:important`; taken before unlabelled work.

- **#108**: Add EM/Maxwell solver alongside acoustic FDTD

## Ready

Human-approved issues (`loom:issue`) ready for implementation — excluding held (`loom:blocked`/`loom:operator`/`loom:frozen`), `loom:building`, and issues with an open linked PR (native admission `OPEN_PR`; listed under Issues with Open PRs).

_None._

## Issues with Open PRs (Not Dispatchable)

`loom:issue` issues an open linked PR already holds — native admission would refuse them (`OPEN_PR`); listed with the PR and its stage, not counted above.

_None._

## In Progress

Issues currently being built (`loom:building`).

- **#20**: Add system tray with recent files menu
- **#21**: Add screenshots and diagrams to documentation
- **#108**: Add EM/Maxwell solver alongside acoustic FDTD
- **#109**: Spike: evaluate Burn (Rust) as alternative GPU backend
- **#118**: Refresh dependencies
- **#121**: Give the standalone GPU solvers the convolutional PML
- **#123**: Speaker tools: match CTA-2034 weights and catch inconsistent input

## PRs Awaiting Review

PRs waiting on Judge (`loom:review-requested`).

- **#139**: fix(gpu): give the standalone GPU solvers the convolutional PML
- **#142**: docs: add real screenshots, figures and CLI transcripts

## Approved (Awaiting Merge)

PRs that passed review (`loom:pr`); unmarked PRs are queued for Champion auto-merge, PRs marked `*(held …)*` are not (the hold decides).

- **#132**: chore: refresh lockfiles and require Python 3.11 — closes #118 *(held: champion critical-file hold)*

## Proposed

Issues carrying `loom:curated`.

- **#20**: Add system tray with recent files menu *(curated)*
- **#21**: Add screenshots and diagrams to documentation *(curated)*
- **#118**: Refresh dependencies *(curated)*
- **#120**: Finish CUDA support in the GPU solvers *(curated)* *(held)*
- **#121**: Give the standalone GPU solvers the convolutional PML *(curated)*
- **#123**: Speaker tools: match CTA-2034 weights and catch inconsistent input *(curated)*

## Proposed (Architect / Hermit)

- **#134**: Remove obsolete static worker bundles from both viewers *(hermit)*
- **#141**: Remove leftover migration script and stale agent onboarding docs *(hermit)*

## Epics

_None._

## Backlog Balance

| Bucket | Count |
|------|-------|
| Operator merge-risk holds | 1 |
| Very important | 1 |
| Important | 1 |
| Ready (`loom:issue`, net of holds/building/open-linked-PRs) | 0 |
| In Progress (`loom:building`) | 7 |
| Held, no other bucket | 4 |
| PRs awaiting review | 2 |
| Approved PRs awaiting merge | 1 |
| Curated | 6 |
| Architect / Hermit proposals | 2 |
| Active epics | 0 |
<!-- guide:plan-body:end -->
