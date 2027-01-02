# Work Plan

Backlog snapshot from current GitHub label state, maintained by the Guide role.
The body below is a snapshot of GitHub label state as of the last merged docs-maintenance PR — it may lag live labels until the next one merges. The `_Generated:` stamp at the top of the generated region dates the snapshot; `git log -1 -- WORK_PLAN.md` finds the merge that wrote it.

<!-- Maintained automatically by the Guide triage agent. Manual edits are fine but may be overwritten. -->

<!-- guide:plan-body:start -->
_Generated: 2027-01-02T12:46:05Z (snapshot; compare against live labels)_
## Operator Attention: Merge-Risk-Hold Pileup

Judge-approved PRs under a hold (`loom:blocked` or `loom:operator`) — a human merge decision, or the prerequisite shown, is missing.

- **#170**: chore(loom): resync installed Loom to v0.20.217 *(held: champion merge-risk hold)*

## Very Important

`loom:very-important` (one counts per workspace); every stage takes these first.

_None._

## Important

`loom:important`; taken before unlabelled work.

_None._

## Ready

Human-approved issues (`loom:issue`) ready for implementation — excluding held (`loom:blocked`/`loom:operator`/`loom:frozen`), `loom:building`, and issues with an open linked PR (native admission `OPEN_PR`; listed under Issues with Open PRs).

- **#134**: Remove obsolete static worker bundles from both viewers
- **#141**: Remove leftover migration script and stale agent onboarding docs
- **#145**: Share the HDF5 loading hook across the web and desktop viewers
- **#148**: Remove unused FFmpeg dependencies from the web viewer
- **#150**: Remove unused ThreeViewer, useSimulation and probe-loader hook from @strata/ui
- **#151**: Remove the unused, non-working second HDF5 writer and reader (io/output.py)
- **#153**: Remove the unreachable guided tutorial from the web viewer
- **#156**: Share the point decoder for LTTB and min-max worker responses
- **#158**: Consolidate the three voxel downsampling panels

## Issues with Open PRs (Not Dispatchable)

`loom:issue` issues an open linked PR already holds — native admission would refuse them (`OPEN_PR`); listed with the PR and its stage, not counted above.

_None._

## In Progress

Issues currently being built (`loom:building`).

_None._

## PRs Awaiting Review

PRs waiting on Judge (`loom:review-requested`).

_None._

## Approved (Awaiting Merge)

PRs that passed review (`loom:pr`); unmarked PRs are queued for Champion auto-merge, PRs marked `*(held …)*` are not (the hold decides), and PRs marked `*(draft: not queued)*` are drafts the Champion queue skips.

- **#170**: chore(loom): resync installed Loom to v0.20.217 *(held: champion merge-risk hold)*

## Proposed

Issues carrying `loom:curated`.

- **#120**: Finish CUDA support in the GPU solvers *(curated)* *(held)*

## Proposed (Architect / Hermit)

- **#156**: Share the point decoder for LTTB and min-max worker responses *(hermit)*
- **#158**: Consolidate the three voxel downsampling panels *(hermit)*
- **#164**: Remove the never-rendered spectrogram, waterfall and impulse-response views from @strata/ui (or wire them in) *(hermit)* *(held)*
- **#167**: Remove the unused export helpers in io/legacy.py *(hermit)* *(held)*
- **#171**: Share the forward FFT and remove redundant segment copies in @strata/ui *(hermit)*

## Epics

_None._

## Backlog Balance

| Bucket | Count |
|------|-------|
| Operator merge-risk holds | 1 |
| Very important | 0 |
| Important | 0 |
| Ready (`loom:issue`, net of holds/building/open-linked-PRs) | 9 |
| In Progress (`loom:building`) | 0 |
| Held, no other bucket | 2 |
| PRs awaiting review | 0 |
| Approved PRs awaiting merge | 1 |
| Curated | 1 |
| Architect / Hermit proposals | 5 |
| Active epics | 0 |
<!-- guide:plan-body:end -->
