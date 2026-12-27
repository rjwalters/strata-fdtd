# Dispatch plan: per host, and across the fleet

The **dispatch plan** is the order Loom will work in, published as a
projection of the work finder's real tick. It has two layers, and they answer
different questions:

| Layer | Question | Issue | Where it lives |
|-------|----------|-------|----------------|
| Host-local plan | "What is *this* daemon going to start next?" | #9288 | `loom-daemon/src/work_finder/dispatch_plan.rs` |
| Fleet merge | "What is *the fleet* working on, when several hosts list the same issue?" | #9310 | This document: a written rule, with no in-repo implementation (#16585) |

The host-local layer is documented with the rest of the queue surface in
[`daemon-reference.md`](daemon-reference.md) ("Dispatch plan (#9288)") and
as the `loom.queue.*` span attributes in
[`telemetry-schema.md`](telemetry-schema.md). This document is about the second layer: the fleet merge.

The fleet merge is a **written rule**. Loom publishes each host's plan but
ships no code that folds several hosts' plans into one: the Rust reference
was removed in #16585, because nothing in this repository called it and its
planned CLI consumer (#9524) was closed as not planned. A consumer that
presents several hosts' plans together — a fleet dashboard, for instance —
implements the rule below itself.

## Why a merge rule at all

Every host publishes its own plan. A row's `position` is a 1-based index into
*that host's* shaped pass-2 order, after its per-repo-cap shaping — so two hosts' positions are not on one scale. Host A with three
repos and host B with thirty both have a `position: 1`, and they mean
completely different things.

Meanwhile the same issue appears on every host that manages its repo: host A
runs it (`plan_state: running`), host B sees it held by a peer
(`plan_state: blocked`). A fleet view that simply concatenated the hosts'
rows would count that issue twice, call it blocked, and interleave the two
hosts by whichever happened to see more work.

The fleet merge rule below resolves both.

## The rule

The merge takes one plan per host — the host's id, its `plan.shard` posture
and its rows — and returns one **fleet plan**:

- `hosts`: the contributing host ids, sorted. A host that contributed no
  rows is still listed, so an idle host is visibly present rather than
  missing.
- `items`: one per `repo#issue` + `step`, in fleet order. Each item carries
  its `repo`, `issue` and resolved `step`, the `plan_state` of its
  **primary** (the observation that classifies the item), the `primary`
  observation itself, and `others` — every other host's observation of the
  same item and step, best first by the same rule, omitted when there are
  none. An observation is a host id plus that host's own row, carried
  through unchanged.

### 1. Fold by `repo#issue` + `step`

Rows are grouped by `owner/repo` plus issue number — not the bare issue
number, which collides across repos — plus the row's **`step`** (#11910).
A row with no repo or issue (a private row withheld from the public
dashboard view) has nothing to fold on and stays one item per row.

`step` is the role session that would advance the item: the step-dispatch
design ([`docs/design/work-finder-step-dispatch.md`](https://github.com/2AMLogic/loom/blob/main/docs/design/work-finder-step-dispatch.md)
§12, #11894) dispatches one step of one item at a time, so the same issue can
be a Builder row on one host and a Judge row on another. Those are two
pieces of work and fold to two fleet items; only rows at the same step fold
together.

- **Values** are the classifier's `Step` names
  (`loom-daemon/src/work_finder/step_item.rs`): `curator`,
  `curator_keep_or_close`, `champion_promote`, `champion_reevaluate`,
  `builder`, `judge`, `doctor`, `champion_merge`,
  `champion_hold_reevaluate`, `champion_triage`.
- **An absent `step` is `builder`.** Every plan published before step
  dispatch was a Builder plan, so an older host's row folds into the same
  item as a newer host's explicit `builder` row. A host that does not set
  the field omits it from the wire (never `null`), so older readers parse
  newer plans unchanged: the change is additive, with no schema bump.
- **An unknown step name** (a newer daemon's step this build does not know)
  is kept verbatim and is its own fold key. It never merges into `builder`
  or into another step.
- Each merged item carries its resolved `step`; every observation under it
  (the primary and `others`) is that host's row unchanged.

The work finder's step tick sets `step` on every row it publishes: each
row is one drawn `(item, step)` (`step_dispatch/tick.rs`, #11909).

One host can report the same issue at two steps with equal state and
position. The merge breaks that tie on `step`, in ascending wire-name order
(`builder` before `judge`).

### 2. Pick the primary

The **primary** is the observation that classifies the item for the fleet.
Among the hosts that list the same issue at the same step, in order:

1. **Most advanced `plan_state`** — `running` > `next` > `queued` >
   `blocked`. An `unknown` state (a newer daemon's state this build does not
   know) ranks last, so it never displaces a state that is understood.
2. **The shard owner** — the host whose `plan.shard.host_shard` equals the
   row's `owning_shard`: the host the role-runner ring (#6374) assigns the
   repo to. Dispatch no longer prefers that host (the repo slice is retired,
   see [`dispatcher-repo-sharding.md`](dispatcher-repo-sharding.md), #11682),
   but the ring still gives every repo exactly one owner, so the rule still
   picks one host deterministically. An unsharded host owns nothing, so an
   unsharded fleet falls straight through to the next key.
3. **Lower `position`** — within one state band, the host that has it nearer
   the front of its own plan. A row with no position (outside that host's
   plan this tick) sorts behind every row that has one.
4. **Lower host id** — the final tie-break, so the result never depends on
   the order the hosts were merged in.

Every other host's observation stays attached to the item as `others`,
best-first by the same rule, so a UI can still show "host-b: held by a peer".

### 3. Order the fleet

1. **`plan_state` band** — every `running` item, then every `next`, then
   `queued`, then `blocked`, then `unknown`.
2. **Round-robin interleave** within each band. Each host's items are taken
   in that host's own `position` order and handed out round by round: round
   *k* of every host precedes round *k+1*, and hosts within a round go by
   host id.
3. **`repo`, issue number, then `step`** — the last resort, when one host
   reports two rows at the same position. `step` compares by wire name.

The interleave is what keeps two hosts' positions from being compared as one
scale. It also means one host's long backlog never buries another host's
first row:

```
host-a (queued): #600 pos 1, #601 pos 2, #602 pos 3
host-b (queued): #700 pos 1

fleet order:     #600 (a, round 0), #700 (b, round 0), #601 (a, round 1), #602 (a, round 2)
```

## What the merge deliberately does not compare

**`workspace_weight` is per-host and unsynced.** It comes from each host's
own `.loom/config.json`, so host A's `priority: 100` and host B's
`priority: 100` are two unrelated operators numbering their own repos.
Comparing them across hosts would let one host's local numbering silently
reorder another host's queue. Each host uses its own weight when assigning
`position`. The fleet interleave reads that position.

**Wall-clock inputs** (`created_at`, and how long ago an observation
arrived) are not merge inputs either, for the same reason: each host already
applied them inside its own comparator. Re-applying them across hosts would
double-count age and would make the merged order depend on telemetry
latency.

The merge is **pure, total and deterministic**: the output depends only on
the input plans, never on their order, and an empty fleet merges to an empty
plan. A single-host fleet is a pass-through — every row becomes one item with
no `others`, in that host's own plan order.

## Changing the merge rule

This document is the whole specification: to change the rule, change it
here. The Rust reference (`merge_plans` and its `HostPlan` / `FleetPlan`
types), its tests and its JSON fixture were removed in #16585, so nothing in
this repository checks the examples above against an implementation. A
consumer that implements the rule keeps its own tests for it.

## Pre-#9288 rows

A host can report a row without plan fields. The host-local plan's reader
(`loom-daemon/src/types/dispatch_plan.rs`) defaults its state to `Unknown`,
leaves `position` absent, and resolves a missing `step` to `builder`. Within
the same state and host, rows with a reported position sort ahead of rows
without one.
