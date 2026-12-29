# Work Plan

Backlog snapshot from current GitHub label state, maintained by the Guide role.
Direction lives in the hand-written roadmap: `ROADMAP.md`.

The body below is a snapshot of GitHub label state as of the last merged docs-maintenance PR — it may lag live labels until the next one merges. The `_Generated:` stamp at the top of the generated region dates the snapshot; `git log -1 -- WORK_PLAN.md` finds the merge that wrote it.

<!-- Maintained automatically by the Guide triage agent. Manual edits are fine but may be overwritten. -->

<!-- guide:plan-body:start -->
_Generated: 2026-12-29T18:27:20Z (snapshot; compare against live labels)_
## Operator Attention: Merge-Risk-Hold Pileup

Judge-approved PRs under a hold (`loom:blocked` or `loom:operator`) — a human merge decision, or the prerequisite shown, is missing.

_None._

## Very Important

`loom:very-important` (one counts per workspace); every stage takes these first.

_None._

## Important

`loom:important`; taken before unlabelled work.

- **#160**: Add a total-field/scattered-field plane wave and check scattering from a cylinder

## Ready

Human-approved issues (`loom:issue`) ready for implementation — excluding held (`loom:blocked`/`loom:operator`/`loom:frozen`), `loom:building`, and issues with an open linked PR (native admission `OPEN_PR`; listed under Issues with Open PRs).

- **#145**: Share the HDF5 loading hook across the web and desktop viewers

## Issues with Open PRs (Not Dispatchable)

`loom:issue` issues an open linked PR already holds — native admission would refuse them (`OPEN_PR`); listed with the PR and its stage, not counted above.

_None._

## In Progress

Issues currently being built (`loom:building`).

- **#160**: Add a total-field/scattered-field plane wave and check scattering from a cylinder

## PRs Awaiting Review

PRs waiting on Judge (`loom:review-requested`).

_None._

## Approved (Awaiting Merge)

PRs that passed review (`loom:pr`); unmarked PRs are queued for Champion auto-merge, PRs marked `*(held …)*` are not (the hold decides), and PRs marked `*(draft: not queued)*` are drafts the Champion queue skips.

_None._

## Proposed

Issues carrying `loom:curated`.

- **#120**: Finish CUDA support in the GPU solvers *(curated)* *(held)*
- **#160**: Add a total-field/scattered-field plane wave and check scattering from a cylinder *(curated)*

## Proposed (Architect / Hermit)

- **#134**: Remove obsolete static worker bundles from both viewers *(hermit)* *(held)*
- **#141**: Remove leftover migration script and stale agent onboarding docs *(hermit)* *(held)*
- **#148**: Remove unused FFmpeg dependencies from the web viewer *(hermit)* *(held)*
- **#150**: Remove unused ThreeViewer, useSimulation and probe-loader hook from @strata/ui *(hermit)* *(held)*
- **#151**: Remove the unused, non-working second HDF5 writer and reader (io/output.py) *(hermit)* *(held)*
- **#153**: Remove the unreachable guided tutorial from the web viewer *(hermit)* *(held)*
- **#156**: Share the point decoder for LTTB and min-max worker responses *(hermit)*
- **#158**: Consolidate the three voxel downsampling panels *(hermit)*
- **#164**: Remove the never-rendered spectrogram, waterfall and impulse-response views from @strata/ui (or wire them in) *(hermit)*

## Epics

_None._

## Backlog Balance

| Bucket | Count |
|------|-------|
| Operator merge-risk holds | 0 |
| Very important | 0 |
| Important | 1 |
| Ready (`loom:issue`, net of holds/building/open-linked-PRs) | 1 |
| In Progress (`loom:building`) | 1 |
| Held, no other bucket | 2 |
| PRs awaiting review | 0 |
| Approved PRs awaiting merge | 0 |
| Curated | 2 |
| Architect / Hermit proposals | 9 |
| Active epics | 0 |
<!-- guide:plan-body:end -->
