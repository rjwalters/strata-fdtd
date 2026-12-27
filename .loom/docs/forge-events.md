# Forge state mirror: operator reference

> **Removed 2026-10-19 (#12809).** The per-host dashboard event feed client, its early-tick consumers
> (`forgeEvents.events.*`), feed-based poll gating (`forgeEvents.pollGating`)
> and the `forge_events.*` status block no longer exist. Each worker loop polls on its
> own timer. A config that still carries `forgeEvents`, or an environment that
> still sets `LOOM_FORGE_EVENTS_*`, is ignored; the daemon logs one startup
> warning naming them. History: ADR-0021 (superseded for the feed by this
> ruling).
>
> What remains is the **state mirror** below: discovery reads and the
> change-stream pull with its cursors.

## The state mirror (`forge.mirror`): discovery reads and the change stream

A **state mirror** is a second piece of operator infrastructure, separate
from the removed per-host feed. It keeps, per repo, the issues and PRs the
fleet asks about (state, labels, author, body, sub-issue counts, head and
base) current from GitHub App webhooks, corrects what webhooks miss with a
slow reconcile, and stamps every answer with the repo's **freshness
watermark**: `last_event_at`, `last_reconciled_at` and `served_at`. It also
serves a per-repo, sequence-numbered **change stream**. Workers can use the
worklist for discovery and the stream to measure change latency. The fleet
captain uses its own stream to refresh its queue (§2).

```json
"forge": { "mirror": {
  "origin": "https://events.example.com",
  "keyRef": "ssm:///events/keys/host-a",
  "region": "example-region-1",
  "discovery": "worklist",
  "maxStalenessSecs": 600,
  "changePollSecs": 30
} }
```

- **`origin`**: `https://<host>` or a bare host, never a GitHub host.
- **`keyRef`** (`key_ref` is accepted too): `ssm://<parameter>` (read with
  the AWS CLI and an explicit region: `region`, else `AWS_REGION`, else
  `AWS_DEFAULT_REGION`) or `file:<path>`, as for `forge.gateway`
  ([`github-authentication.md`](github-authentication.md)). The key is held
  in memory and sent only as `Authorization: Bearer`.
- **`awsProfile`** (optional): as for `forge.gateway`. Unset, an `ssm://`
  read runs as the host's instance role; set, it names a profile in the
  default `~/.aws` files; invalid, `ssm://` reads are refused.
- **`discovery`** defaults to `"direct"`. Set it to `"worklist"` for a
  worker to use the mirror for discovery (§1.1).
- **`maxStalenessSecs`** defaults to 600 and is clamped to 30–900 seconds.
  The worker uses it to classify vouched worklist rows as fresh or stale.
  It checks the age of the newest event or reconcile at `served_at` and
  checks `served_at` against the worker's clock. A vouched repo with status
  `ok` still supplies rows when stale. The worker treats its PR heads as
  unverified and holds Builder dispatch for that repo while the listing is
  stale. Lowering the bound can therefore leave work visible without Builder
  starts.
  Across the whole worklist, `loom.discovery.stale_repos` counts repos whose
  newest event or reconcile timestamp is older than this bound at the tick,
  or that have neither usable timestamp. This includes repos still backfilling.
- **`changePollSecs`** (default 30, clamped to 10-300): the change-stream
  pull cadence.

Put a fleet-wide value in the fleet tier and a canary in one host's tier.
The worker re-reads the block every minute and re-reads the key every five
minutes, or at once after a `401`.

### 1. Discovery reads

On `forge.mirror.discovery = "worklist"` discovery reads the mirror once per
step tick (§1.1). There is no per-listing mirror read: the per-call leg that
used to precede each ETag-cached REST listing was removed in #12307, and
`"per_call"`, the value that selected it, is accepted and reads as
`"direct"`.

The tick's one snapshot also feeds the other loops that used to list the forge
on their own, so on `"worklist"` they make no listing of their own: the
blocked-queue gauge (`loom:blocked` rows), quarantine reconciliation's blocked
set and claim reconciliation's open-PR listing. A repo the snapshot has not
read is a failed listing for them, never an empty one. Their writes stay
gated on live reads of their own
(the per-issue comment and timeline scans, a PR's mergeability and state).
When the worklist supplies every requested repo, the tick makes zero per-repo
forge listings. A tick that lists a repo through a fallback tier counts those
listing calls in `loom.discovery.forge_reads`.

**Decision reads never come from the mirror.** Claim, label-transition and
merge reads stay on their current path (ADR-0021's invariant 3: reads
that gate a decision are never held). A source test pins the modules that name
the mirror or the snapshot.

### 1.1 The worklist and the discovery chain (`forge.mirror.discovery`, #12311)

`"worklist"` is **one read per step tick**: `GET /v1/mirror/worklist`, which returns, per repo, a `status`
(`ok` | `unknown` | `backfilling` | `error`), the watermark, and every open
issue and PR with the fields discovery uses. It is ETagged, so an unchanged
fleet costs a `304`; the daemon keeps one in-memory `(etag, body)`, replaced
every tick, dropped on restart, never persisted and never merged with the
change stream.

The daemon records the discovery tier for each repo. The tick span reports
the most degraded tier in `loom.discovery.tier`.

| Tier | Used when | How |
|---|---|---|
| `mirror` | first in worklist mode | the worklist supplies repos whose `status` is `ok` and whose watermark vouches for them |
| `gateway` | per-repo listings with a usable gateway config | the router selects the request path for each owner. A listing can go directly to GitHub, for example when the owner has no gateway profile |
| `gh` | per-repo listings without a usable gateway config | the worker lists with its standalone or fleet discovery credential |
| `none` | every configured tier failed | no draw from that repo this tick; running sessions are unaffected |

To verify the request path, filter `loom.forge.calls` by
`purpose="discovery"` and group by `target_owner` and `route`. For these
reads, `route="gateway"` means the gateway was used and
`route="direct_read"` means the request went directly to GitHub.

Removing `forge.mirror` or selecting `"direct"` skips the worklist. A
separately configured `forge.gateway` can still route listings for owners
with a live gateway profile.
Fallback from the worklist is capped at one listing per repo per work-finder
interval. Between listings the worker draws from the last result. A gateway
reserve refusal ends discovery for that tick without tripping the rate-limit
breaker. There is no writer fallback tier. Claim, label-transition and merge
reads continue to use the forge.

#### Standalone Loom (#12312)

One daemon outside any fleet, on GitHub or Gitea, is a first-class mode and
the default. With both `forge.mirror` and `forge.gateway` unset, the **direct
backend** lists each requested repo per tick with the installation's own
credential. There is no mirror request, no gateway request, no fleet config
and no second App. The tick span says `loom.discovery.tier = gh`, or `none`
when no repo could be read, and a failed listing serves the last-good copy
for `LAST_GOOD_TTL`.

The backend is forge-neutral at the interface and forge-specific underneath.
GitHub is one `/issues` walk (it includes PRs) plus `/pulls`. Gitea is
`/issues?type=issues` and `/issues?type=pulls` plus `/pulls?state=open`,
paged by `limit=50`. The draw needs number, kind, state, labels and a PR's
head SHA; a field a forge cannot give is `None` (`labels_at`, sub-issue and
blocked-by counts, `author_association`, the check summary) and the
classifier tolerates it. The landed pre-filter's GraphQL stays GitHub-only.
A response without an `ETag` is never cached, so it is never a stale hit.

On the fleet the same backend is the `gateway` and `gh` tiers. The fleet's
`gh` tier runs in an isolated `gh` environment (its own `GH_CONFIG_DIR`,
`LOOM_DISCOVERY_GH_CONFIG_DIR`, default `~/.loom/discovery-gh`, with every
token variable removed), so it never borrows an App profile and fails closed
on a host that has not logged in there.

### 2. Change stream

While a mirror is live, the worker pulls `GET /v1/changes?repos=…&after=…`
for the repos it serves (its workspace and every provisioned root) every
`changePollSecs`. It keeps its own cursor per repo in
`$HOME/.loom/forge-mirror/cursors.json`, for one origin, and records the
change-to-pull latency.

- A repo with no cursor is baselined at its latest change, so a restart never
  replays history.
- A cursor the stream truncated, or one past the repo's latest change (the
  mirror's log was reset), re-baselines.

Worker polling keeps its configured cadence if the stream goes down. The
fleet captain starts a separate feed from its own mirror configuration and
keeps its cursors in memory. When the stream names changed repos, the captain
fetches the worklist and applies those repos to its queue. A periodic full
refresh also picks up changes the stream missed.

### 3. Measuring it

- `loom.forge.mirror.reads{caller, repo, outcome}`: change-stream requests
  only (`caller` = `wake`, `repo` = `-`); `outcome` is `hit` or `error`. The
  worklist read is on the tick span instead (`loom.discovery.worklist.*`).
- `loom.forge.mirror.changes{repo, kind}` and
  `loom.forge.mirror.wake_latency{repo}` (summed seconds from a change at the
  mirror to the pull that saw it; divide by `changes` for the mean).

**Stale draws report back (#12318).** In worklist mode, a claim refused because
the live read disagreed with the drawn snapshot (`claimed`, or a
`label_flip_failed` whose item moved; never `claim_lost` or a host-side
refusal) makes the step driver `POST /v1/mirror/recheck {repo, number}`, so
the mirror re-reads that one item. The daemon is a polite client: the call is
fire-and-forget off the tick, deduplicated per `(repo, number)` per tick,
never retried, and capped by a local token bucket at the mirror's per-caller
default (60 an hour), so an excess is dropped on the host. It carries no state
and nothing depends on it having happened; the refusal cooldown still applies.
`loom.discovery.recheck{reason, outcome}` counts them (`outcome` = `sent`,
`error` or `skipped`); the refused-for-staleness count per host is the
daemon-side health measure for fleet discovery.

On a tick with `loom.discovery.tier = mirror`, `loom.discovery.forge_reads = 0`
means the worker made zero per-repo listings. It can still query GitHub for
merged PRs that close candidate issues (`loom.discovery.live_reads.landed`)
and read hold-marker comments (`loom.discovery.live_reads.markers`). Both
carry `purpose="discovery"`. To measure the change in discovery traffic,
compare `loom.forge.calls{purpose="discovery"}` totals over comparable windows.

**Break-glass.** Unset `forge.mirror` on the worker. Discovery returns to
per-repo listings and the worker stops pulling changes at its next config
refresh (one-minute interval). Listings can still use a live gateway profile
for the repo's owner. Check the `route` label on `loom.forge.calls` for the
request path.
The captain loads its own mirror configuration when its queue feed starts.
The fleet store fetch is independent of the mirror.

## See also

- [ADR-0021](https://github.com/2AMLogic/loom/blob/main/docs/adr/0021-forge-event-plane.md) — the decision and its
  alternatives (the feed half is superseded) · [ADR-0014](https://github.com/2AMLogic/loom/blob/main/docs/adr/0014-forge-coordination-decoupling.md) — the invariants
- [`observability.md`](observability.md) — the sibling operator-deployed
  backend, same shape
- [`credential-storage.md`](credential-storage.md) — where keys may live
- [`network-inputs.md`](network-inputs.md) — where the mirror sits among every network input to the daemon (row 7a)
- Source: `loom-daemon/src/forge_mirror.rs` and `forge_mirror/`
