# Unified Hyperparameters

**Issue #9683.** One typed, validated surface for Loom's operational
tunables — the knobs that govern dispatch cadence, concurrency, lease
lifetimes, and review-debt backoff — with run-level provenance (a digest
stamped onto every telemetry span) and per-field provenance of which
config tier supplied each value.

Implementation: `loom-daemon/src/hyperparams.rs`. Consumers overlay their
legacy config readers (`work_finder/config.rs`, `work_finder/build_backoff.rs`,
`idle_exit.rs`, `claim_reconciliation.rs`) — the legacy homes keep working.

## The config block

Live in `.loom/config.json` under the top-level `"hyperparameters"` key
(same tier-merge resolution as every other config key: machine defaults →
host config → repo config — see `config_resolver.rs`).

```json
{
  "hyperparameters": {
    "dispatch": {
      "tickIntervalSecs": 60,
      "maxConcurrent": 3,
      "backlogExponent": 0,
      "busyExponent": 0
    },
    "lifecycle": {
      "leaseTtlMinutes": 15,
      "idleExitMinutes": 60
    },
    "rework": {
      "buildBackoffHigh": 40,
      "buildBackoffLow": 25,
      "noChangePassesPerHead": 3,
      "reviewLaneParkHolds": 5,
      "reviewThrashHeads": 5
    }
  }
}
```

### Fields

Every field is optional; absent fields fall through the precedence chain
below. Types/ranges are strict **on this surface** (see Validation).

| Group | Key | Default | Range | Governs | Legacy home | Single-knob env |
|---|---|---|---|---|---|---|
| `dispatch` | `tickIntervalSecs` | 60 | 5–3600 | Work-finder tick cadence | `autonomous.workFinder.intervalSecs` | `LOOM_WORK_FINDER_INTERVAL_SECS` |
| `dispatch` | `maxConcurrent` | 3 | 1–256 | The host's **one agent budget** (#17548): step dispatch and the role runner share every slot of it, and no slot is reserved for either. The only admission cap, nothing lowers it (#12406). Hot-applies to both dispatchers. See [One host budget](#one-host-budget-17548) | `autonomous.workFinder.maxConcurrent` | `LOOM_WORK_FINDER_MAX_CONCURRENT` |
| `dispatch` | `itemWeightRedMain` | 50 | 1–1000000 (integer) | Step engine item draw (#11896): priority factor of a red-main fix in `weight = actionable × priority × age`. Read per tick by the draw (`step_dispatch/item_draw.rs`) | — | — |
| `dispatch` | `itemWeightVeryImportant` | 8 | 1–1000000 (integer) | Item-draw priority factor of `loom:very-important`, after the very-important cap (#11896) | — | — |
| `dispatch` | `itemWeightImportant` | 3 | 1–1000000 (integer) | Item-draw priority factor of `loom:important` (#11896) | — | — |
| `dispatch` | `itemAgeCapDays` | 90 | 0–3650 (integer) | Most stage-age days the item-draw age term `1 + min(age, cap) / divisor` counts (#11896; 0 turns the term off) | — | — |
| `dispatch` | `itemAgeDivisorDays` | 30 | 1–3650 (integer) | Divisor of the item-draw age term (#11896) | — | — |
| `dispatch` | `backlogExponent` | 0 | 0–1 (float) | Item draw α (#12185): 0 keeps a repo's share fixed whatever its backlog, 1 makes the pool flat. See [The item draw](#the-item-draw-12185). Hot-applies | — | — |
| `dispatch` | `busyExponent` | 0 | 0–100 (float) | Item draw β (#12185): a repo's weight is divided by `(1 + in_flight_repo)^β`; 0 is off. Hot-applies | — | — |
| `lifecycle` | `leaseTtlMinutes` | 15.0 | >0–1440 | Lease-freshness TTL (#6286) | — | `LOOM_LEASE_TTL_MINUTES` |
| `lifecycle` | `idleExitMinutes` | 60 | 1–10080 | Idle-exit turnaround (#4467) | `autonomous.idleExit.idleMinutes` | `LOOM_AUTONOMOUS_IDLE_EXIT_MINUTES` |
| `rework` | `buildBackoffHigh` | 40 | 1–100000 | Per-repo PR-debt level that engages a repo's build back-off (#9410, #10624) | `autonomous.workFinder.buildBackoff.high` | — |
| `rework` | `buildBackoffLow` | 25 | 0–100000, `< high` | Per-repo PR-debt level that releases it | `autonomous.workFinder.buildBackoff.low` | — |
| `rework` | `noChangePassesPerHead` | 3 | 1–100 (integer) | The per-head bound on review re-dispatch (#15967): the most no-change review passes (a Judge pass without a verdict, a Doctor pass without a change) one PR head gets before the PR is held for the operator with `loom:operator`. Read at every release and reap; the windowed Judge backstop (#11855) is unchanged beside it. See [The per-head bound](#the-per-head-bound-15967). Hot-applies | — | — |
| `rework` | `reviewLaneParkHolds` | 5 | 2–100 (integer) | The repo-level breaker over those holds (#15971): the most open PRs held for one repo-level cause (an equal `ci=` token on their hold records) a red `main`'s review lane tolerates before the repo's Judge and Doctor steps are parked and one operator item names the cause. Read at every step gather (`step_dispatch/review_lane_park.rs`). See [The repo-level breaker](#the-repo-level-breaker-15971). Hot-applies | — | — |
| `rework` | `reviewThrashHeads` | 5 | 2–100 (integer) | The multi-reviewer thrash bound (#17167): the most consecutive reviewed heads of a Champion-held PR that may each draw a blocking verdict (the Judge, the independent second review or a ratification key) before Doctor is stopped on it and the PR is parked for the operator through the Doctor-cycle-cap record, with a per-reviewer, per-head table. Read at every step gather and every Doctor queue (`champion_hold/review_thrash.rs`). One more Doctor pass past it needs an operator's cycle grant ([One more cycle by grant](#one-more-cycle-by-grant-17447)). See [The multi-reviewer thrash bound](#the-multi-reviewer-thrash-bound-17167). Hot-applies | — | — |
| `champion` | `prSlice` | 10 | 1–1000 | PR rows Champion handles before the promotion pass (#10753) | — | `LOOM_CHAMPION_PR_SLICE` |
| `champion` | `promotionSlice` | 3 | 1–100 | Fresh promotion verdicts per pause while PR rows remain | — | `LOOM_CHAMPION_PROMOTION_SLICE` |
| `champion` | `tier2Cap` | 2 | 0–100 (0 disables) | No-level promotions per repo per pass (old Tier 2 cap, mapped by population #11512) | — | `LOOM_CHAMPION_TIER2_CAP` |
| `champion` | `tier3Cap` | 1 | 0–100 | Unused since #11512; parsed for config compatibility (old Tier 3 per-pass cap) | — | `LOOM_CHAMPION_TIER3_CAP` |
| `champion` | `tier3BacklogCap` | 5 | 0–1000 | Unused since #11512; parsed for config compatibility (old Tier 3 backlog gate) | — | `LOOM_CHAMPION_TIER3_BACKLOG_CAP` |

**Retired draw keys** (accepted, ignored, never a startup error; `loom-daemon hyperparams --validate` and the daemon's startup log warn once per key):
`dispatch.drawTemperature` (the #11684 softmax temperature, retired by #11742),
`dispatch.maxAdmissionsPerTick` (the per-tick ramp cap, retired by #12406: a
tick may admit into every free slot) and `dispatch.weightBonusRedMainFix` / `weightBonusVeryImportant` /
`weightBonusImportant` (the repo-level points, retired by #12185: the step tick
draws one item from one pool, so a repo no longer earns points for holding
urgent work; the item priority factors below do that job per item). Their
values are not range-checked, do not enter the digest and no longer change any
draw. Delete them from the config.

## The item draw (#12185)

The step tick draws **one item** from a single pool of every actionable item
across the host's repos (`step_dispatch/item_draw.rs`; design
[`work-finder-step-dispatch.md`](https://github.com/2AMLogic/loom/blob/main/docs/design/work-finder-step-dispatch.md)
§1 ruling 1, §4.2). There is no separate repo draw. An item's weight is

```
w_item = w_repo × priority × age × S_r^(α−1) × (1 + in_flight_repo)^(−β)
```

and the draw picks an item with probability `w_item / Σ w_item` over the pool
(without replacement within the tick, so `S_r` and the counts are recomputed
for the items still in the pool at each draw). These are the draw's knobs,
exactly, and what raising each one does:

| Term | Knob | Home | Raising it |
|---|---|---|---|
| `w_repo` | the repo's base weight (default 1; 0 = never drawn) | the fleet roster (`workspaces.json`, set from the fleet store, #11103). **Not** in the hyperparameter block: it is per repo, not per host | draws more from that repo, in proportion |
| `α` | `dispatch.backlogExponent` (0–1, float, default 0) | hyperparameters | moves the pool from "a repo's share is its `w_repo`, split among its items" (0) toward "every item is as likely as any other, scaled by `w_repo`, so a repo's share grows with its backlog" (1). Spreads draws over more distinct items, which cuts claim collisions on small repos |
| `priority`, red main | `dispatch.itemWeightRedMain` (1–1000000, default 50) | hyperparameters | draws a verified red-main fix more |
| `priority`, `loom:very-important` | `dispatch.itemWeightVeryImportant` (default 8) | hyperparameters | draws it more (after the one-per-repo very-important cap) |
| `priority`, `loom:important` | `dispatch.itemWeightImportant` (default 3) | hyperparameters | draws it more |
| `age` | `dispatch.itemAgeCapDays` (0–3650, default 90), `dispatch.itemAgeDivisorDays` (1–3650, default 30) | hyperparameters | `age = 1 + min(stage_age_days, cap) / divisor`: a longer cap or a smaller divisor favours old items more; a cap of 0 turns age off |
| `in_flight_repo`, `β` | `dispatch.busyExponent` (0–100, float, default 0) | hyperparameters | draws a repo less the more of its items are being worked on right now. 0 is off |

`priority` is one factor, not a product: a red-main fix that is also
very-important weighs the red-main factor. `S_r` is the sum of `priority × age`
over the repo's items still in the pool. `n_items` (the repo's pooled item
count) is not a term; it is recorded beside each draw for plotting.

Reading the formula at its ends:

- **α = 0, β = 0** (the defaults) gives `w_repo × priority × age / S_r`: the
  distribution of the earlier two-stage draw with its repo-level bonuses at 0.
  A repo's share is `w_repo / Σ w_repo` however many items it holds.
- **α = 1, β = 0** gives `w_repo × priority × age`: a flat pool.

`in_flight_repo` counts the repo's items this host runs plus the live claims
peers advertise over the peer-claim view, read at the start of the tick and
not updated as the tick spawns. It is as fleet-wide as the peers' claim
adverts reach; a peer that does not advertise is not counted.

**Knobs live in the fleet state store.** Set the six hyperparameter keys in
`fleet/defaults.json` or a host overlay like any other `hyperparameters` key
(they are in the strict validated block, enter `loom.hyperparams.digest`, and
are re-read every tick, so the fleet state store merge applies without a restart).
`dispatch.backlogExponent` must be in `[0, 1]` and `dispatch.busyExponent`
in `[0, 100]`; `--validate` rejects a value outside, a non-number, or an
unknown `dispatch` key. The exponents are read from the primary workspace's
layer, since the pool is host-wide; the item weights are read per repo.

**Replay.** The draw stays seeded (`loom-draw/v3`, per draw, no workspace in
the seed). `pick.decision`'s `item_draw` records both exponents, each repo's
`w_repo`, `in_flight` and `n_items`, the starting pool with every item's
`priority × age`, the repos closed mid-tick, and every roll,
so a tick's picks replay from the record. `loom.dispatch.step` carries the
drawn item's draw weight, the pool total at that draw, and its repo's
`n_items` and `in_flight_repo` (`loom.step.weight`, `loom.step.total_weight`,
`loom.step.repo_items`, `loom.step.in_flight_repo`); `weight / total_weight`
is the item's selection probability.

The `champion` values enter the run digest. Champion's shell snippets read
the `LOOM_CHAMPION_*` env vars directly, so the resolver honours them at the
top tier (provenance `env`) with the shell's own parse: a non-negative
integer wins (`0` included, unclamped), empty/non-integer falls through. The
daemon does not yet export block values into role sessions (follow-up
on #10753): until it does, a config value is digested but only the env
var changes Champion's behaviour.

### The per-head bound (#15967)

`rework.noChangePassesPerHead` (default **3**) is the limit the Judge
no-verdict backstop's second count trips at ([`lease-record.md`](lease-record.md)
§ "Judge no-verdict backstop"). A release or a reap that leaves a PR where its
lease found it writes a record on the PR: a Judge pass that reached no verdict
(`verdict=none`), a Doctor pass that did not push (`role=doctor …
`verdict=none`: the PR is still at the head its lease recorded, whatever the
labels did — a hand-back to review at the same head counts). Records are
counted **per head**, across both
roles and whatever the `loom:*` labels did in between, and never age out of
the count. When a release makes the count reach the limit, the PR is held for
the operator: one comment with the evidence, `loom:operator`, and a
`hold.transition` record of reason `no-change-hold` carrying `loom.hold.role`
and `loom.hold.count`. The hold lifts on a new head, when the head's CI state
changes (one more look), when `lease pr backstop-clear` rewrites the records,
or when a human removes the label; time alone never lifts it.

The limit is read where it is used — `lease pr release` runs in the role's
own process, which has no startup capture — so a committed edit applies
without a restart. `LOOM_JUDGE_BACKSTOP=0` turns the hold off with the rest of
the backstop (records are still written); a PR already carrying `loom:operator`
is left alone.

### The repo-level breaker (#15971)

`rework.reviewLaneParkHolds` (default **5**) is how many open PRs of one repo,
held for **one** repo-level cause, it takes to park that repo's review lane.
When one check is red on `main`, every PR of the repo trips the per-head bound
on its own: the operator gets one `loom:operator` hold per PR, and the repo's
other PRs keep drawing Judge and Doctor passes that cannot reach a verdict.
Two held PRs share a cause exactly when their hold records carry the same
`ci=` token (a digest of the head's failing checks); a pending or an unreadable
CI, or a head with nothing failing, is not a cause. Once ≥ K PRs share one
token and the repo's `main` reads red, the daemon:

- keeps the repo's **Judge and Doctor** steps out of the draw
  (`review_lane_parked` on `loom.dispatch.excluded` and the `dispatch_state`
  journal) — every other step is untouched, and so is a red-main fix's own
  review, which is what turns `main` green again;
- files **one** repo-level `loom:operator` issue naming the cause — the failing
  checks, the held PRs — marked `<!-- loom:review-lane-parked ci=<token> -->`,
  and finds it again by that marker, so a second tick or a second daemon files
  nothing;
- logs `repo parked: main red, N PRs held` once per park edge and emits one
  `review_lane.park` span per change.

The park clears when the cause stops tripping — `main` no longer reads red, or
fewer than K PRs are held on the token — and the daemon then closes its item
with a comment; the lane is drawn again on the next tick. A human closing the
item early draws the lane again for that token until it stops tripping and
trips again. The per-PR holds are untouched: they lift only by the per-head
bound's own rules above. The count is fed from the release pass's own reads
(`step_dispatch/hold_release.rs`), a few PRs per tick, so a repo that holds
many PRs is counted over a few ticks; it adds no forge read.

Like the bound, the limit is read where it is used (every step gather), so a
committed edit applies without a restart.

### The multi-reviewer thrash bound (#17167)

`rework.reviewThrashHeads` (default **5**) is how many consecutive reviewed
heads of a Champion-held PR may each draw a blocking verdict — the Judge's,
the independent second review's (#16709) or a ratification key's — before
Doctor is stopped on that PR. It bounds the loop the Doctor-cycle cap does
not: that cap is counted by a `/loom:sweep` run, and a ratification PR is
driven instead by Champion's hold, the step engine's Doctor and Judge draws
and the ratification lane, none of which counts rounds. On the PR that
motivated the bound (#17167) that loop ran to 15 Doctor heads, every reviewed
head blocked by at least one reviewer.

Once the last N reviewed heads are each blocked, the daemon stops drawing
Doctor for the PR (the step classifier and the role runner's Doctor queue
alike), and the step gather posts the Doctor-cycle-cap record — a trusted
comment opening with `<!-- loom:doctor-cycle-cap -->` and carrying a
per-reviewer, per-head table — so Champion's Capped-PR Recovery Pass routes
the PR to the operator inbox as it does for a capped PR. The bound lifts when
a reviewed head draws no blocking verdict: that is the reviewers converging.
It is read from the verdict markers every reviewer already posts, so it
survives the fresh hold notice a new head gets, and a blocking verdict on that
new head parks the PR again. The rule and its record are specified in the
sweep's execution model, `sweep-execution-model.md`, under "Doctor-cycle cap".

#### One more cycle by grant (#17447)

The bound (and the Doctor-cycle cap beside it) is lifted for exactly one
Doctor pass by an **operator's cycle grant** — never by a knob. The
authority, syntax and lifecycle are in `label-state-machine.md` → "The
operator's one-cycle Doctor grant": a PR comment by a human operator whose
first line is `<!-- loom:doctor-cycle-grant head=<sha> -->` and whose rest is
the scope. What matters for this surface:

- **Scope.** The grant narrows one pass: its scope travels to the Doctor
  session in its prompt and is the only thing the grant carries. It lifts
  no hold, no review requirement and no merge gate, and it never widens a
  gate: a frozen PR or an independently held one is ineligible with a
  current grant.
- **Consumption.** The step engine admits the pass only at the granted head
  and only while the grant stands; the spawn that holds the PR's Doctor
  lease reserves it before launch. A confirmed pre-launch failure cancels
  the receipt and restores the prior routing. Once Doctor starts, the
  receipt spends the grant across ticks, hosts and restarts. It does not touch the
  bound's count: the produced head is a reviewed head like any other.
- **Expiration.** Unconsumed, the grant expires when the head moves off the
  granted one or a newer grant stands; nothing is written and the bound
  holds as before. `reviewThrashHeads` itself is not changed, reset or
  consulted by a grant.
- **Interaction with both caps.** A grant admits one pass past whichever
  cap stopped Doctor. After the pass, a blocking verdict on the produced
  head re-parks the PR under the ordinary rules: the bound fires again when
  the streak is still `reviewThrashHeads` long (the oldest blocked head
  having scrolled out, a single blocked produced head is enough) and posts
  its record, and for a Doctor-cycle cap with no streak the step gather
  posts the cap record instead. The sweep's distinct-defect grace cycle
  (`sweep-execution-model.md`) and Champion's forward-progress grants are
  separate authorities: neither consumes, extends nor is counted by a
  grant, and a granted pass is not a sweep cycle.

### Role-runner knobs (`autonomous.roleRunner.*`)

These are not hyperparameter-surface fields: they live under `autonomous.roleRunner`
(resolved per root, re-read every role-runner tick) and keep their own validation
(an invalid value drops to the default). The full table, with env overrides and
semantics, is in [`daemon-reference.md`](daemon-reference.md) (search for
`autonomous.roleRunner`). The ones that change how much work runs:

| Key | Default | Governs |
|---|---|---|
| `enabled` | `false` | Periodic standalone support-role runner on/off (#4015) |
| `maxConcurrent` | — | **Retired (#17548), accepted and ignored.** Role runs take their slots from the host's one budget, `dispatch.maxConcurrent`; the daemon warns once per process per knob while the key or `LOOM_ROLE_RUNNER_MAX_CONCURRENT` is set |
| `roleMaxConcurrent` | `max(1, maxConcurrent / 2)` per role — **1** at the fallback ceiling of 3 | Per-role budget under the host budget (#9391): it bounds runs of one role, on top of the budget every agent shares |
| `eventTriggers.enabled` | `false` | Event-driven auditor/guide launches instead of every interval (#10816). Curator is not gated: it runs as a step (#11911) |
| `eventTriggers.maxQuietSecs` | 86400 | A gated role that has not launched in this long launches anyway |

`demandWidth` (demand-weighted width, the Champion-first reservation and the
per-repository judge / doctor lanes) is retired (#17748): a config that still
sets it is warned about once per key and otherwise ignored.

### One host budget (#17548)

Step dispatch and the role runner admit from **one ceiling**: this surface's
`dispatch.maxConcurrent`, by the precedence below, with the compiled fallback
of **3**. There is no role-runner ceiling and no new key.

- **What counts against it.** Every agent the daemon runs: a step counts live
  from its registry (a run adopted from the journal at startup included, before
  the first step tick), a step spawn holds its slot from its admission until
  its claim lands or fails, and a role run holds its slot for the run's
  lifetime (a roll-resumed run rejoins unbounded and still counts).
- **No reservation.** No slot is held back from steps for roles. Under a
  sustained step backlog the steps may fill every slot, at a ceiling of one
  included; a role is refused while the budget is full and is admitted once a
  slot frees. If telemetry later shows roles starved, a role reservation is a
  separate follow-up.
- **One lock.** A step and a role racing for the last slot admit at most one
  of them, in either order, across the daemon's managed workspaces and
  whatever a tick's earlier count said.
- **Live for both.** The step tick and every role loop re-read the ceiling
  from the daemon's **primary workspace**, so a committed edit reaches both
  without a restart. A lower cap leaves running agents alone and refuses new
  admissions until occupancy falls below it. While `LOOM_WORK_FINDER_MAX_CONCURRENT`
  is set it wins and a config edit changes nothing (restart-only, as always).
- **The log line.** `host_budget: one host budget = N` once at startup and
  once per change of `N`; a tick that reads the same value prints nothing.
- **Retired knobs.** `autonomous.roleRunner.maxConcurrent` and
  `LOOM_ROLE_RUNNER_MAX_CONCURRENT` are accepted and ignored, whatever their
  value: the daemon starts, warns once per knob per process, and neither knob
  affects admission. `autonomous.roleRunner.roleMaxConcurrent` still limits its
  own role.

`eventTriggers` changes how many role records are written; see
[`telemetry-kind-pick-decision.md`](telemetry-kind-pick-decision.md).

## Precedence

```
single-knob env var                      (one-off operator override, one run)
  > "hyperparameters" config block       (committed, validated, canonical)
  > legacy autonomous.* config key       (still honored; block wins where both set)
  > built-in default                     (the constant each knob used before)
```

> **The optimizer’s JSON environment vector is retired (#11107).** The daemon
> and `loom-daemon hyperparams` log one warning when they ignore the retired
> setting. Use the `hyperparameters` config block or a single-knob environment
> variable.

Notes:

- Tranche-1 fields **hot-apply** (#9768): `maxConcurrent` (to step dispatch
  and the role runner alike, #17548), the item-draw
  knobs (#12185), idle exit, and the backoff pair re-read config every tick,
  the lease TTL re-resolves
  from the layer on every lease check, `noChangePassesPerHead` (#15967)
  is read at every release and reap, `reviewLaneParkHolds` (#15971) at
  every step gather, and `reviewThrashHeads` (#17167) at every step gather
  and Doctor queue — a committed-block edit lands without
  a daemon restart. The exception is `dispatch.tickIntervalSecs`, which still
  needs a restart (#12090). (The single-knob env vars are process
  environment: fixed at launch, as always.)
- A legacy key and a block key may coexist; the block wins per field, the
  legacy key fills fields the block omits.

## Validation (fail fast at startup)

`hyperparams::startup_init` runs once at daemon startup (before any span
exists) and **aborts startup** when the hyperparameters surface — the
committed block — has:

- an unknown group or unknown key inside a known group (typo catcher),
- a wrongly-typed value, or a value outside its documented range,
- a crossed `rework` pair (`buildBackoffLow >= buildBackoffHigh`).

The error names every offending dotted path, so an optimizer that samples an
invalid config learns exactly which coordinate was rejected.

Legacy `autonomous.*` values are **never** gated by this — those keys keep
their own documented soft-fallback semantics (e.g. a crossed legacy backoff
pair falls back to 40/25 with a warning), so an existing committed config
can never start failing this gate after an upgrade.

## Run provenance

After validation, `startup_init` resolves the effective vector down the full
precedence chain and records a digest — `sha256:<hex>` over the vector's
canonical JSON — in a process global. The trace provenance stamper
(`telemetry/trace/provenance.rs`) then writes it as
**`loom.hyperparams.digest`** on every `loom.*` span, alongside
`loom.daemon.revision` and `loom.prompts.digest` (policy:
[trace-identity](trace-identity.md)). A run's telemetry is therefore
reproducible from the exact hyperparameter vector it ran under.

A single-step run that names a prompt modifier (`LOOM_PROMPT_MODIFIER`, #15017) has
its name folded into the digest as a trailing `promptModifier` member, so runs that
differ only in the modifier digest differently; with none set the serialization, and
so every existing digest, is unchanged. `loom-daemon hyperparams` prints it.

The digest covers the whole resolved vector including inherited defaults —
two runs with identical digests ran identical tunables, even if they got
there by different tiers.

## Inspecting & validating: `loom-daemon hyperparams`

```
$ loom-daemon hyperparams              # human-readable table + digest
$ loom-daemon hyperparams --json       # {"params":…, "sources":…, "digest":…}
$ loom-daemon hyperparams --validate   # run the startup gate without a daemon
```

`sources` reports, per field, which tier supplied it
(`env | config | legacy | default`; `env` is champion-only) —
the first thing to check when a value "didn't take".

`--validate` runs the same strict gate daemon startup enforces (unknown
keys, types, ranges, crossed backoff pair) against a
workspace **without booting one** — a config lint for a proposed
`.loom/config.json` edit. Exit 0 and
`hyperparams: OK` when valid; non-zero naming every offending path
otherwise. Combine with `--json` for a machine-readable violations array
(#9768).

## Merge-queue mode: enablement prerequisites and rollback

Queue mode (#9978) is not a hyperparameter. It is a per-repository merge-mode
setting, defined by Phase A (#10255), that defaults to direct. Before any
repository switches to queue mode, it must pass
`loom-daemon merge-group-ci eligibility`. That check requires an
organization-owned repository, push permission, an active `merge_queue` rule,
required checks, and a workflow audit proving that every required suite
validates the combined merge-group tree. The switch also needs operator
authorization, because a ruleset change is a protected-settings change. To
roll back, pause new admissions and drain or dequeue existing entries in
queue mode. Have the operator remove the `merge_queue` rule and the
`loom/merge-authorization` requirement and verify the pre-cutover CI checks.
Then switch to direct mode and resume merges. The full checklist is in
[merge-queue-ci](merge-queue-ci.md).

### The setting: `champion.mergeMode` (#10255)

There is one key, `champion.mergeMode`. It is a top-level config key, not part
of the `"hyperparameters"` block, and the strict gate described above does not
cover it.

| Value | Meaning |
|---|---|
| `direct` (default) | `merge-pr.sh` merges the approved PR itself. This is today's behaviour. |
| `queue` | Put the approved head on the forge's merge queue. Opt-in; see below. |

Precedence is `$LOOM_MERGE_MODE` (an empty value counts as unset), then the
tier-merged config (`config_resolver.rs`, with `.loom-local` above
`.loom-project` above `.loom/config.json` above machine defaults), then
`direct`. Any other value, including `"Queue"`, `"queued"` or a non-string, is
an error that names the value and where it came from. It **never** falls back
to `direct`.

`loom-daemon forge merge-queue` exposes the typed controls in
`loom-daemon/src/forge_merge_queue/`:

- `mode` prints the resolved mode, its source and the execution gate.
- `preflight [--repo] [--branch]` is read-only. It reports one of these
  distinct kinds: `UNSUPPORTED_FORGE`, `UNSUPPORTED_REPOSITORY`,
  `MISSING_QUEUE_RULE`, `MISSING_REQUIRED_CHECKS`, `CONFIG_INACCESSIBLE` or
  `RATE_LIMITED`.
- `status <pr>` shows the PR's head and its queue entry.
- `enqueue <pr> --approved-sha SHA` always sends `expectedHeadOid` set to the
  approved head and never sends `jump`.
- `dequeue <pr>` removes the PR from the queue.

Enqueue and dequeue are idempotent: if the PR is already queued at the approved
head, or is not queued at all, nothing is sent. A head mismatch is reported and
never retried with the refreshed SHA. Diagnostics redact anything that looks
like a token.

Exit codes are 0 for ok, 1 for failed or not capable, 2 for an invalid config,
3 for could-not-determine, and 4 for a refusal before any forge call.

**Opt-in.** Queue execution is compiled on (`QUEUE_EXECUTION_ENABLED = true`,
#12323). Under `direct` (the default), `enqueue` and `dequeue` refuse with
`NOT_QUEUE_MODE` before any forge call. Under `queue`, they reach the forge;
the repo also needs the daemon running (its group pass publishes
`loom/merge-authorization` as the writer App, #16590) and a ruleset entry for
that context bound to the writer's App ID. No workflow publishes it:
`defaults/optional/github-workflows/merge-group-check.yml` is retired as a
publisher.

## Tranche roadmap

Tranche 1 (this issue) consolidates the seven fields above. Later tranches
migrate the remaining tunables — merge-train bounds, role execution budgets — onto the same surface.
Adding a field is: one struct entry + range check in `hyperparams.rs`, one
consumer overlay, one row in the table above.
