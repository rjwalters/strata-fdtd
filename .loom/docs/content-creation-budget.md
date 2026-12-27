# The captain's content-creation budget (#17578, sized by #17602)

GitHub throttles **content creation** per actor (the secondary rate limit that
answers "You have exceeded a secondary rate·limit and have been temporarily
blocked from content creation", the signature spelled with `·` as
`judge.md`'s table does). Every fleet host writes as the one dispatch
App for direct writes, so those writes share one limit. From 16:20 to
17:20 UTC on 2026-12-21, telemetry counted 598 command invocations (287
`issue comment`, 151 `issue create`, 135 `pr create` and 25 `pr comment`).
A pre-burst hour had about 30 such invocations. The query did not count
successful creations. The first reported refusals came around 17:22 UTC on
comment commands. Dispatch stopped for about 30 minutes. [Incident report](https://github.com/2AMLogic/loom/issues/17573)

The captain controls permits for direct writes in two ways.

- **The fleet-wide hold** (`fleet_dispatch/write_hold.rs`) starts when a host
  reports a content-creation refusal. After the hold expires, the captain
  allows one probe. A successful probe lifts the hold and another refusal
  renews it. [Hold design](https://github.com/2AMLogic/loom/issues/17575)
- **The budget** (`fleet_dispatch/write_budget.rs`) paces permits at the
  rate configured in the fleet store. GitHub can still refuse a write for
  which the captain granted a permit.

Both sit behind **one gate** (`fleet_dispatch/write_gate.rs`): the hold comes
first, since it is GitHub's own answer, and only an open hold reaches the budget.
The hold stands whatever the budget's pacing, off included.

## The budget

A token bucket **per writer identity**, on the captain's monotonic clock, soft
state like everything else the captain keeps (a restart forgets it; the next
write finds a full bucket).

| | |
|---|---|
| Pacing | `fleetDispatch.writeBudgetPerHour` in the fleet store's `config.defaults` (fleet-wide: every host writes as the one App, so the host tiers do not overlay it). A positive whole number of writes an hour, `1..=10000`; `false` or `"off"` switches pacing off. Absent is the default, `1800`. Applied on every roster reload. |
| Default | `1800` an hour (thirty a minute): about 50% headroom over the 1,209 writes in the 21:00Z replay. That estimate uses spawned steps, command invocations and assumed merges. At the default the replay queues no permits. GitHub's limit for the App is unknown. [Sizing](#sizing-17602) below. |
| Bound | `10000` is a sanity bound that catches a typo, not a ceiling derived from GitHub: where GitHub's limit sits for this App is unknown, and nothing measured here says whether the published figure for one actor (500 an hour) holds for it. A larger value is clamped to it, with a warning in the captain's log. |
| Malformed | A zero, a negative, a fraction, another string, `true` or a list is never taken as it stands and **cannot switch pacing off**: the default applies, with a warning in the captain's log that names the key, the value, and the two valid forms. An explicit `off` is logged there too, so the one setting that drops the pacing is never quiet. |
| Burst | A quarter of an hour's allowance, between 12 and 60: every roster host can claim at once after a captain roll, and a post-roll spike stays bounded. |
| Identity | One bucket, `fleet-writer`: claims, `next` offers and every `/v1/write-permit` request are charged to it. The request's `writer` (`app-<id>`, a bot's login) is logged but opens no bucket of its own, since the captain cannot tell another name for the dispatch App from a second actor (`write_budget::canonical_writer`). |
| Answer | `granted: true`, or `granted: false` with `reason` and `retry_after_s`: when a permit will be. With pacing off, never `write_queued`. |

Whatever the store sets, a bucket grants at most its burst plus an hour's
refill: 1,860 at the default, 10,060 at the bound. That is the budget's whole
claim on GitHub's behalf — a bound, not a promise that the bound is under any
ceiling.

### Two classes

| Class | Writes | Under contention |
|---|---|---|
| `verdict` | a claim's lease comment, a Judge verdict, a PR creation, a review, a merge | **last to wait**: granted to the last permit |
| `proposal` | an Architect, Hermit or Guide proposal | **first to wait**: may spend only the upper half of the bucket |

A proposal queues once the bucket's level falls to its floor (the lower half),
while verdicts on the same identity are still granted, and a verdict queues
only when the identity really has nothing left. The refill serves verdicts
first; proposals flow again once verdict demand drops below the rate and the
level recovers past the floor. The classes matter only while pacing is finite.

### Pacing off

`fleetDispatch.writeBudgetPerHour: false` (or `"off"`) stops the budget from
queuing: no bucket is consulted, every claim, offer and direct write the hold
admits is granted, and nothing is ever refused `write_queued`. What does
**not** change:

- **The hold** is evaluated first, as always: a content-creation refusal from
  one host holds every host's claim, `next` offer and direct write until its
  time passes, one write goes as the probe, a landed probe lifts the hold and
  a blocked probe re-arms it. A pacing reload, to a finite rate or back to
  off, leaves the hold as it stands.
- **Grants are still named**: every claim keeps its assignment id and every
  `/v1/write-permit` grant its `permit_id`, so a caller whose write GitHub
  refused still reports it (`/v1/refuse`), which is what arms the hold.
- **Workers still ask**: `LOOM_WRITE_PERMIT=off` is a process's own escape
  hatch and is not this setting; with pacing off at the captain the asks are
  answered at once.

A finite rate again resumes with every bucket full at that rate, since
nothing was counted while off. Off is the right setting only while the
fleet's writes are known to be under GitHub's limit for this App, or while
that limit is being measured. With pacing off, the captain starts holding
permits when a host reports a content-creation refusal.

## What asks for a permit

Operator direction (the operator's infra tracker, 2026-12-21): content-creating writes
should mostly go through the write Worker (`github-write`); a write that stays
direct is the exception. Worker routing is **not complete** — the `fleet-roles`
profile changes are still an operator ruling (#17593 owns the Loom-side
routing) — so the table below lists what is direct today, whether it asks the
captain for a permit, and whether it is expected to move.

Every direct write that reaches GitHub as the dispatch App now asks, at the
last point before it is sent:

- **A write the daemon spawns** asks in the `gh` facade
  (`GhInvocation::execute`, the one `gh` spawn choke point, #9985): the
  argv says what it creates (`gh_invocation/route.rs`, `permit_class`), so
  every site is covered — `forge comment`'s POST and its GraphQL
  `addComment` fallback, `forge create-issue` and its REST fallback, the
  reconciliation comments, a review — without each remembering to.
- **A deferred lease comment** (#17576) asks on `/v1/write-permit` from the
  daemon's writer (`lease pr claim --write-deferred`), as a verdict, once
  the step it belongs to runs: the claim it was deferred by spent nothing.
- **A write a script or a role agent sends itself** — `create-pr.sh`'s
  `gh pr create`, an agent's `gh issue comment`, `gh pr review` — asks in
  the agent `gh` front (`agent_gh/write_span.rs`), which every dispatched
  session has first on `PATH` as `gh`. A child the facade spawned is
  booked (`LOOM_GH_BOOKED`) and never asks twice: one write, one permit.
- **The sanctioned merge** (`merge-pr.sh` → `loom-daemon merge-pr
  merge-exec`) asks in the orchestrator before its first forge write, as a
  verdict (below).

| Write | Where | Class | Asks now? | Expected to move |
|---|---|---|---|---|
| A step's **lease comment** (every claim begins with one, unless it is deferred) | `sweep_registry/step_spawn/lease.rs`, `cli/pr_lease.rs` | `verdict` | **Yes**, through `/v1/claim` itself: the gate takes a permit before the table grants and spends it on the grant. The claim's own POST is marked already-permitted (`write_already_permitted`), so it spends **one permit in total**; a yield, a hold or a Doctor-grant comment the live lease posts later asks for its own. A claim with no permit is refused `write_queued` with `retry_after_s`, a free pass (no forge call). `next` offers stop the same way. **Deferred (#17576):** a merge, a review or a fix asks with `defer_lease`; while the gate stands such a claim is granted `lease_deferred` instead, spending nothing and writing nothing, and the daemon's writer then asks for the comment's permit on `/v1/write-permit` once the step runs — one permit for the comment, taken when it is written. Builder claims are never deferred. | No — it is the forge's ownership record; only *when* it is written changed (#17576) |
| A **verdict comment** | `scripts/post-verdict.sh` → `forge_gh_comment_rl_safe` → `loom-daemon forge comment` | `verdict` | **Yes**, in the facade. Held: `forge comment` exits 75 and `post-verdict.sh` exits 75 — nothing posted, no labels applied, retry on a later pass | Possibly, with #17576 |
| A **merge** | `scripts/merge-pr.sh` → `merge-pr merge-exec` → `forge_merge_pr` (`gh api …/merge -X PUT`) | `verdict` | **Yes**, before the first forge write. Held: the `HOLD` sentinel, exit 5 — nothing written, re-queue on a later pass, like a required-check hold. A granted merge GitHub blocks as content creation is reported with its `Retry-After` | No (needs `pull_requests: write`) |
| A **PR creation** | `scripts/create-pr.sh` (`gh pr create`, REST fallback `POST …/pulls`) | `verdict` | **Yes**, in the `gh` front (every dispatched session's `gh`). Held: exit 75, nothing sent | No (the known hard case) |
| An **issue creation**: Architect / Hermit / Guide proposals, Curator filings, Builder issues, watchdog escalations, epics | `scripts/create-issue.sh` (behind the fleet filing slot #13918) → `loom-daemon forge create-issue` (`forge_create_issue.rs`); in-daemon creators reach the facade the same way | `proposal` | **Yes**, in the facade, inside the filing lock. Held: `forge create-issue` exits `75` (`write_deferred`), the code `create-issue.sh` already returns for a deferred burst — nothing filed, the duplicate checks unchanged | **Yes**: proposals are the Worker's `create_issue` under the bounded-broker option |
| A **role's comment** on an issue or PR (Curator, Champion, a Doctor's note) | `scripts/post-comment.sh` and `forge_gh_comment_rl_safe` (`forge comment`, gated in the facade); a role agent's own `gh issue comment` / `gh pr comment` through the `gh` front | `verdict` | **Yes**, both paths | **Yes**: ordinary issue and PR comments are the Worker's under the bounded-broker option |
| **PR reviews and review comments** | a role agent's `gh pr review`, `gh api POST …/reviews`, `…/comments`, `…/replies` through the `gh` front; a daemon site through the facade | `verdict` | **Yes**: the content routes are the same rule (`CONTENT_ROUTES`) on both paths | Possibly, with #17576 |
| **Reconciliation comments**: a re-anchored or unanchored verdict, a CI-gate recovery note, a dependency classification note, a claims-room drain | `claim_reconciliation/{verdict_invalidation,unanchored_verdict,ci_gate_recovery}.rs`, `dep_classify/apply.rs`, `fleet/drain_reset.rs`, `worktree_ops/gh.rs` | `verdict` | **Yes**, in the facade. Held: the call is `Unavailable::WriteDeferred`, nothing is sent, and the site's next pass posts it | Possibly, with #17576 |

### Why a merge is still charged (#17602)

GitHub does not count a merge as content creation (`write_class` says
`other_write`), yet `permit_class` charges it a verdict's permit, on both
paths that make one: `gh pr merge` or its `PUT` through the facade or the
`gh` front, and the sanctioned orchestrator's own ask. #17602 looked at
removing the charge and kept it, for three reasons:

- The merge is a write by the **same blocked identity**. During a
  content-creation block GitHub refuses it too, so it must pass the hold and
  answer its grant (`merge_exec.rs::merge_and_verify` reports a blocked merge,
  which arms the hold, and a merge that lands ends a probe). Uncharging it
  would need a second ask that gates on the hold but not the budget — more
  wire for one write an hour or two.
- **One bucket, one ask.** Every permit-consuming write draws from the fleet's
  one bucket on every path; a free class would be a path a future writer
  could take by mistake.
- **It is in the workload the default is sized from.** The replay workload
  carries an assumed 135 merges among its budgeted writes, so the charge is
  paid for, not borrowed from the verdicts.

The merge's permit covers its `PUT` alone. A comment the merge flow leaves —
a merge note, a follow-up issue — is a separate `gh` invocation that asks for
its own permit through the front, and is counted among the hour's comments,
never among its merges.

### What stays direct, and why

- **Worker-routed writes** — `complete_curation`, `notify_cleared_blocker`
  and `apply_marker_edit` go through the `github-write` broker
  (`fleet_curation_broker.rs`) under their own Apps — are unchanged: no
  permit is asked, and the broker's own refusal (a throttle included) fails
  closed exactly as before, never falling back to a direct write. Off fleet
  mode the same verbs write directly and, fleet mode being off, ask nothing.
- **Not content-creating**: label edits (`gh issue edit --add-label`,
  `label_flip`), issue and PR body edits (`--patch-created`), a close, a
  reopen, a delete, and every read. `permit_class` returns nothing for
  them, whatever a site declared.
- **Depends on configuration**: a `gh` that is not the front (a host without
  the shim on `PATH`, an operator's shell that bypasses it) sends a script's
  write unpaced; the daemon's own writes still ask, in the facade. A Gitea
  workspace (`forge_comment.rs`'s curl transport, `gitea_api`) has no
  GitHub content ceiling and asks nothing. `LOOM_WRITE_PERMIT_WAIT_SECS`
  bounds the wait (default 30 s); a `retry_after_s` past it returns the
  deferral at once.

So the budget paces **every direct content write**: a claim's lease
comment through `/v1/claim`, and everything else through `/v1/write-permit`
at the boundary that sends it. A transport fallback (`gh issue create` →
REST, REST → GraphQL `addComment`) asks once per attempt that reaches
GitHub, so a write that falls back spends two permits — the safe direction.

## The wire

`POST /v1/write-permit` — `{host_id, writer, class}` → `{server_epoch, granted}`
or `{server_epoch, granted: false, reason: write_held | write_queued,
retry_after_s}`, HTTP 200 either way (a refusal is an answer, never a failure).
Identity and `host_id` are checked as on every route (`403`), and a malformed
`writer` or `class` is `400`.

Every grant carries a `permit_id`. A caller whose write GitHub refused **must**
report it, whichever grant it was: that arms the fleet-wide hold. A grant made
while the hold's time has passed is the hold's **one probe write** (#17575), and
also needs its success reported. The caller answers with
`POST /v1/release` `{assignment_id: permit_id, outcome: success}` when the
write landed, or `POST /v1/refuse` `{assignment_id: permit_id, reason:
content_creation_blocked, retry_after_s?}` when GitHub refused it. Unanswered,
it lapses at the captain in 120 s like a probe claim.

`RefusalReason::write_queued` on `/v1/claim` is additive: an older worker reads
it as `other` and still refuses; an older captain never sends it.

## The worker's side

`loom-daemon fleet-dispatch write-permit acquire --class verdict|proposal
[--writer ID] [--wait-secs N]` asks and waits up to `N` seconds (default 30):
exit 0 when granted (printing the permit id), exit 0 and
nothing when fleet mode is off or the captain could not be asked (the write
goes unpaced, the fallback counted), exit 75 (`EX_TEMPFAIL`) when no permit
came: **the write must wait**. `write-permit done --permit ID --landed` (or
`--blocked [--retry-after-secs N]`) answers a permit. A re-ask waits as long as
the captain said; a time past `--wait-secs` exits 75 at once, and so does a
failed re-ask after a refusal.

`fleet_dispatch/write_permit.rs` is the library form for a caller in the
daemon: `acquire` asks, `settle` answers a grant (`Settled::Landed`, or
`Settled::Blocked` with the `Retry-After`), `class_for_argv` is the one rule
that says what a `gh` argv asks for, and `PERMITTED_ENV`
(`LOOM_GH_WRITE_PERMITTED=1`) marks a child whose write its parent already
asked about. A held write the daemon facade would have sent comes back as
`Unavailable::WriteDeferred`, whose text begins `write_deferred:` — the
`forge comment` and `forge create-issue` verbs exit 75 on it.

## Telemetry

- `/v1/write-permit` is a `loom.fleet_dispatch.call` span on both sides:
  `result` `granted` (with `reason` = the class) or `refused` with `reason`
  `write_held` / `write_queued` and `retry_after_s`.
- For a refused claim, the `/v1/claim` span records the refusal reason and
  the worker's `loom.dispatch.step` span records the corresponding
  `loom.dispatch.reason`. With fleet write pacing off, the budget never
  returns `write_queued`, so the worker never reports `captain_write_queued`.
  An active fleet hold can still return `write_held`. When the hold refuses
  a claim, the worker reports `captain_write_held`. Either refusal stops
  the host from drawing more work for the rest of the tick.
- A grant that deferred its lease comment (#17576) is a `/v1/claim` or
  `/v1/next` span with `result` `granted` and `reason` `lease_deferred`, on
  the captain; its comment's own asks are `/v1/write-permit` spans.
- `loom.fleet_dispatch.refusals` gains `kind="permit"` beside `claim` and
  `refuse`.
- A probe permit's events are the hold's usual `write-hold` spans, its
  `permit_id` in place of an assignment id.

## Sizing (#17602)

The first release (v0.20.164) sized the budget from a pre-burst hour's "about
30" content-creating `gh` commands — 240 an hour, capped at 400 — and counted
neither claims nor merges. A claim is the fleet's most frequent content write
(every step's claim begins with a lease comment), and in ordinary operation
the spawn and command counts below ran far above both numbers: a budget that
size cannot serve the replay workload, and queues it with no block from
GitHub involved.

**The replay's inputs.** From the fleet's telemetry, UTC, 2026-12-21: `loom.dispatch.step`
spans with `admission_result = spawned`, and `invoke github` spans for `issue
comment`, `pr comment`, `issue create` and `pr create`. Both are proxies for
the writes the budget would charge. Neither is a count of the content-creating
requests GitHub accepted for the App. The counts are the filer's
([#17602](https://github.com/2AMLogic/loom/issues/17602)), read from the
backend by hand; the Builder could not re-run the query (see the gaps).

| Hour (UTC) | Steps spawned | The four commands | Replay input (estimated budgeted writes) |
|---|---|---|---|
| 18:00 | 688 | 448 | 1,136 + merges |
| 19:00 | 613 | 374 | 987 + merges |
| 20:00 | 711 | 374 | 1,085 + merges |
| 21:00 | 761 | 313 | **1,209** (135 merges assumed) |
| 22:00 | 711 | 293 | 1,004 + merges |
| 23:00 | 702 | 323 | 1,025 + merges |
| 03:00 (22nd) | 285 | 108 | 393 + merges |
| 05:00 (22nd) | 301 | 114 | 415 + merges |

Each spawned step takes a fresh claim unless it renewed a live one, and each
claim takes a permit; each of the four commands takes one when it stays
direct. So the sum is an **estimate** of the claims and direct writes the
budget would have charged, before merges: the workload the replay is fed. It
is not a count of accepted writes and not a bound on them. A spawn that
renewed a live lease and a command that was Worker-routed took no permit, and
the merges were not counted at all. No hour drew a block. The block of
17:24–17:55Z fell in the burst, which was switched off at 18:06Z.

**The default, `1800`.** The 21:00Z hour had the most spawned steps in the
table. The replay takes its 761 steps as fresh claims and its 313 command
invocations as direct writes, then adds 135 assumed merges based on the burst
hour's `pr create` invocations. That gives 1,209 permit requests. The default
allows about 50% headroom over this workload and grants every replayed
request without queuing. GitHub's published guidance is 500 content writes
an hour and 80 a minute for one actor. The App's limit is **unknown** and
did not determine the default.

**What the evidence does not show.**

- *Where GitHub's limit is.* Unspecified. The content-creating requests GitHub
  accepted for this App were not counted in any of these hours, so a
  block-free hour sets no lower figure for the limit and does not test the
  published figure either way. Nothing shows what a per-minute spike costs.
  At the default, both the 21:00Z workload and the 1,494-write burst replay
  fit within the budget. The burst replay still draws refusals from a server
  that enforces the published figure. In the fleet, a reported refusal
  triggers the **hold**.
- *Fresh claims versus spawned steps.* Spawn counts are a proxy for grants.
  Captain `/v1/claim` and `/v1/next` spans (`result = granted`) are the real
  count and were not read.
- *The class split of the 313.* The four commands were not read separately for
  21:00Z; the replay splits them in the burst hour's proportions (an
  assumption). The total is a count of invocations.
- *Merges.* Not in the table at all; assumed, not counted. The 135 is the
  burst hour's PR creations, and another hour's PR count does not bound this
  hour's merges.
- *Direct versus routed.* Some of the four commands may be Worker-routed and
  so never ask; the replay counts them all as direct.
- *Lease edits and releases.* A renewal or release that PATCHes the live
  lease comment is an edit, not content creation, and asks nothing; a release
  that posts a new comment is one of the hour's comments. Neither was counted
  on its own here.
- *Timing.* Only hourly counts survive; the replay spreads each kind evenly.

**Closing the gaps.** The queries below, against the traces backend, give the
counts per hour by class, route, method, operation, outcome and writer.
They were **not run** for this change: this Builder's host has no
telemetry reader provisioned (`TELEMETRY_READER_URL` and
`TELEMETRY_READER_HEADERS_FILE` unset, see [observability](observability.md)
and [github-authentication](github-authentication.md)). Run them with
`loom-daemon telemetry-query --sql-file`, and record the counts, the query and
the windows here. Until a count of the content writes GitHub accepted for the
dispatch App is recorded, the replay input stays an estimate and the App's
limit stays unspecified.

```sql
-- Content-creating forge invocations per UTC hour, by what made them.
-- `github.write_class` is absent on rows from before #17574: reconstruct those
-- from `github.command`, `github.route` and `http.request.method`.
SELECT
  toStartOfHour(timestamp)                                    AS hour_utc,
  attributes_string['github.command']                         AS command,
  attributes_string['github.route']                           AS route,
  attributes_string['http.request.method']                    AS method,
  attributes_string['github.operation']                       AS operation,
  attributes_string['github.write_class']                     AS write_class,
  attributes_string['github.billing']                         AS billing,
  attributes_string['github.outcome']                         AS outcome,
  attributes_string['github.account']                         AS writer,
  count()                                                     AS invocations,
  sum(toUInt64OrZero(attributes_string['github.http.requests'])) AS http_requests
FROM signoz_traces.signoz_index_v3
WHERE name = 'invoke github'
  AND timestamp >= toDateTime('2026-12-21 18:00:00', 'UTC')
  AND timestamp <  toDateTime('2026-12-22 06:00:00', 'UTC')
GROUP BY hour_utc, command, route, method, operation, write_class, billing, outcome, writer
ORDER BY hour_utc, command
```

```sql
-- Fresh captain grants per UTC hour: the claims and offers a permit was spent on.
SELECT
  toStartOfHour(timestamp)                     AS hour_utc,
  attributes_string['loom.fleet_dispatch.host'] AS host,
  attributes_string['loom.fleet_dispatch.endpoint'] AS endpoint,
  attributes_string['loom.fleet_dispatch.result']   AS result,
  attributes_string['loom.fleet_dispatch.reason']   AS reason,
  count()                                      AS calls
FROM signoz_traces.signoz_index_v3
WHERE name = 'loom.fleet_dispatch.call'
  AND attributes_string['loom.fleet_dispatch.side'] = 'captain'
  AND timestamp >= toDateTime('2026-12-21 18:00:00', 'UTC')
  AND timestamp <  toDateTime('2026-12-22 06:00:00', 'UTC')
GROUP BY hour_utc, host, endpoint, result, reason
ORDER BY hour_utc, endpoint
```

Read the first with care: a nested front span of a facade spawn carries
`other_write` (one creation, one span), a creation invocation may make several
HTTP requests, `billing = not_sent` is an attempt that never left, and a
failed attempt is still a request GitHub saw unless it was not sent. Count
Worker identities (`github.account`) apart from the dispatch App before adding
anything to the replay.

## Simulated replay

`write_budget::tests` replays an hour's writes against the budget on a
simulated clock, against a GitHub in miniature that blocks the writer once it
passes a per-minute and a per-hour count. Writes land or wait and ask again at
`retry_after_s`; every write is granted within the hour or counted deferred.
Only hourly counts survive, so each kind is spread evenly over the hour.

- **The 21:00Z replay** (`busy_hour`) takes 761 spawned steps as fresh
  claims. It splits the 313 comment and creation commands in the burst hour's
  proportions (150 issue comments, 71 PR creations and 13 PR comments as
  verdicts and 79 issue creations as proposals). Adding 135 assumed merges
  brings the replay to 1,209 writes (1,130 verdicts and 79 proposals). With
  the simulated server accepting every write, the default budget grants all
  permits without queuing or deferring either class
  (`replaying_the_busy_hour_at_the_default_grants_every_write`). At the old
  default and the old cap the same hour cannot be served: a full bucket plus
  an hour's refill is 300 permits at 240 and 460 at 400, and the other 909
  and 749 writes wait past the hour's end
  (`the_old_default_and_cap_cannot_serve_the_busy_hour`).
- **The burst hour with its claims** (`burst_hour_with_claims`: 598 commands,
  761 steps treated as fresh claims and 135 assumed merges) offers 1,494
  writes. At the old cap of 400 an hour, the budget queues writes and the
  simulated server refuses none. At the default of 1800, the budget queues
  zero writes and the simulated server refuses 994 of the 1,494
  (`a_budget_under_the_model_paces_the_burst_hour_with_its_claims`).
  The server in this test uses GitHub's published guidance for one actor.
- **The burst hour alone** trips the model
  (`the_burst_hour_alone_trips_the_simulated_ceiling`).

The replay charges every write a permit, which is the state once all the
direct writers above call the gate. It assumes even spread; a real hour's
writes cluster within dispatch ticks, so the bucket sees short spikes the
replay does not model, and the burst is what absorbs them.
