# Merge-Queue Authorization Protocol

**Issue #10256** (Phase B1 of #9978). Implementation:
`loom-daemon/src/forge_merge_queue/authz.rs`; fake-forge tests:
`authz_tests.rs`.

**Status: queue execution is compiled on for the Phase C pilot (#12323)**
(`QUEUE_EXECUTION_ENABLED = true`; `champion.mergeMode` still defaults to
`direct`, so the direct merge path is unchanged for repos that do not opt in).
`INVARIANT_FULLY_DEMONSTRATED` stays `false`: the operator accepted that gap on #10257.

## Problem

GitHub merges a queued PR on its own schedule, independent of Loom's labels.
Verifying approval once and cleaning up on a later daemon tick leaves PRs
mergeable after approval was revoked. The protocol must be enforced by the
forge, not by Loom's cadence.

## Protocol

1. **Authority is a grant.** A grant binds one PR to one approved head SHA and
   lives in a `GrantStore`. Default state is deny.
2. **The required check is the enforcement point.** Queue mode requires the
   `merge_group` status context `loom/merge-authorization`. Its body
   (`merge_group_check`) succeeds only when a grant exists for the PR's current
   head and the live facts still pass `evaluate`: head unchanged, approval label
   present, verdict current, no reviewing claim, no human hold, no contradicting
   label. Any fact that cannot be determined, an unreachable grant store, and a
   forge error all conclude `Failure`. A required check that fails, errors or
   never reports blocks the merge. If a withdrawal fails after a success, the
   earlier status can still satisfy the rule until it is superseded.
3. **External changes need no Loom cooperation.** A human removing a label,
   adding a hold or force-pushing changes the live facts the check reads.
4. **Loom-owned transitions revoke first.** `revoke_then_dequeue` revokes the
   grant, then dequeues; both are always attempted and both are idempotent.
   `Revocation::safe_to_transition` is true only when the grant is confirmed
   revoked or the PR is confirmed out of the queue; only then may verdict
   invalidation, a reviewing claim or `loom:operator` proceed.
5. **Enqueue re-validates after the write.** `authorize_and_enqueue`: gate,
   evaluate, grant, enqueue pinned to the approved head, evaluate again; a
   revocation that raced the enqueue is rolled back in the same call.

## What is demonstrated (fake forge)

Unauthorized PRs cannot merge in these cases: no grant; revocation before
enqueue; head race (forge rejects the pinned enqueue, grant rolled back); head
moved after enqueue; revocation while checks are pending; failed dequeue after
revoke; grant-store outage; forge-fact outage; each external change (label,
verdict, claim, hold, contradiction) with no daemon involvement; duplicate
revocation events; a stale grant after a head move.

## Known gap (why the mode stays disabled)

The window between the required check passing on the merge-group commit and
GitHub performing the merge cannot be closed by any Loom-side step: GitHub has
no atomic evaluate-then-merge hook. A revocation that completes inside it, with
a failing dequeue, can still merge. The test
`known_gap_revocation_after_check_pass_can_still_merge` pins this, and
`INVARIANT_FULLY_DEMONSTRATED` is `false`. Enabling queue mode requires either
a forge-side mechanism that closes the window or an explicit operator decision
to accept it; neither is in scope here. Phase B4 (below) narrows the window
but does not close it.

## Phase B4 (#10256): whole groups, conclude last, re-fail on revocation

`forge_merge_queue::group_authz` (fake-GitHub tests: `group_authz_tests.rs`)
fixes three ways the single-PR check above leaves a revoked PR mergeable:

1. **Grouped merges.** The merge group for the entry at position *k* carries
   every entry ahead of it, and GitHub can merge them all when that group
   passes. `merge_group_check` evaluates only the group's own PR, so a revoked
   PR ahead of it could merge inside a later group
   (`revoked_pr_cannot_ride_a_later_group` shows the old check passing).
   `group_check` evaluates **every member**; any unauthorized member fails
   the group.
2. **Early pass.** `group_check` reports `pending`, which blocks, until every
   other required check on the group commit has succeeded, and only then
   reads the live facts. Until then the live facts are not read, so a
   facts-API or grant-store outage while CI runs also leaves it `pending`;
   the only early `failure` is a definite grant denial (no grant, or a grant
   for another head), which needs no live read. An unknown at the final
   evaluation is a `failure`, never a pass. A hold added while CI runs is
   seen at the final evaluation with no daemon involvement. If nothing
   re-runs the check (daemon or runner outage), it stays pending and GitHub
   times the entry out rather than merging it.
3. **Green but not yet merged** (GitHub's minimum-group-size wait).
   `revoke_refail_dequeue` revokes the grant, posts a `failure` commit status
   for `loom/merge-authorization` on every live group commit that contains
   the PR (statuses are latest-wins per context), then dequeues. Each step is
   attempted regardless of the others, and each is idempotent. The re-fail
   only withdraws authority, so a dormant build does it too.

`GroupRevocation::passed_checks_withdrawn()` reports whether every such
group was re-failed. When it is `false`, a green group may still merge.

**What remains open (pinned as `known_gap_*`):** (a) a revocation after the
final pass while the status API is unreachable and the dequeue fails; (b)
GitHub committing a fully green group before the re-fail arrives. In (b) the
revocation reports `already_merged`, never success. (b) is the same
decide-then-merge interval the direct path has: a label read followed by a
merge call is not atomic either. The fake models GitHub's group semantics as
an assumption, which the Phase C live pilot must confirm. A group-discovery
read that wrongly returns no groups counts as "withdrawn", so discovery must
fail closed (an `Err`), never return an empty list on error.

Phases B5 and B6 below describe the GitHub adapters, revocation wiring and
the queue-mode daemon pass that publishes the group verdict.

## Phase B2 (#10256): lifecycle, delivered dormant

`forge_merge_queue::lifecycle` adds, behind fake-forge tests: a guarded
`handoff` (all gates then enqueue; refused in direct mode), `reconcile_pr`
(confirms GitHub-reported merge, routes drops by verified reason, reports an
unknown reason as unknown), revocation-then-dequeue before Loom-owned
stale-verdict transitions (`forge disable-auto-merge`, claim-reconciliation
disarm), a daemon-tick sweep, a comment-backed `GrantStore`, and deduplicated enqueue/removed/merged
telemetry. Direct mode makes no forge call from any of these. Issue closure
stays GitHub's `Closes #N` on the confirmed merge; worktree cleanup stays the
reaper's merged-PR pass.

## Champion wiring (#10256, B3)

`champion-pr-merge.md` Step 3 calls `loom-daemon forge merge-queue step <PR>
--approved-sha <head>` immediately before `merge-pr.sh`. `step` is `reconcile`
then, only on `LOOM-MERGE-QUEUE-CONTINUE`, `handoff`. The Champion falls
through to the unchanged direct `merge-pr.sh` call **only** when the first line
is `LOOM-MERGE-QUEUE-DIRECT` on stdout with exit 0. A daemon that predates the
`step` verb can already honor `champion.mergeMode=queue`, so an unrecognized
subcommand alone is NOT permission to merge directly. #10628 allows the
pre-#10256 direct merge, logged as `LOOM-MERGE-QUEUE-COMPAT`, only when direct
mode is *proven*: the same binary's `forge merge-queue mode` prints
`mode=direct`, or the binary has no `merge-queue` verb at all and so predates
merge modes. Every other result (queued, dropped, merged, undetermined, invalid
mode, unprovable mode, empty output) sets `MERGE_RC=7`: nothing merged, the PR
stays approved, no direct merge. The non-queue 7s are surfaced as
`CHAMPION-MERGE-QUEUE-STALL` plus one head-keyed PR notice. See
`merge-pr-exit-code-exceptions.md` → "Exit 7". Failure mode guarded:
a queue-mode PR merged directly, bypassing the authorization protocol.

## Still not done

The grant store is PR comments. That survives a daemon restart, but it is
not tamper-proof: a trusted author who deletes or edits a revoke comment
brings the grant back. The B4 group protocol is wired through the daemon's
group pass (below). `judge.md` is not wired either:
review claims and revocations reach the queue through `forge
disable-auto-merge`, the claim-reconciliation revoke, and the live
`loom/merge-authorization` check. The post-check-pass window above is
narrowed by B4 but still open, so `INVARIANT_FULLY_DEMONSTRATED` stays `false`. Production use needs
Phase C qualification (`merge-queue-ci.md`).

## Group-aware revocation wiring (Phase B5)

`group_github` adds the GitHub adapters (queue entries via GraphQL `mergeQueue.entries`, group commit = entry `headCommit`, members = entries `1..=k`; commit-status write for `loom/merge-authorization`). `revoke_for_root` and `forge merge-queue revoke` now call `revoke_for_transition_groups`, which revokes, re-fails every live group containing the PR, then dequeues, and reports an unconfirmed re-fail as the residual window in the transition comment. Still not wired: a durable GrantStore, `judge.md`. `INVARIANT_FULLY_DEMONSTRATED` stays false.

## Check runner (Phase B6)

`forge merge-queue group-check --commit <merge-group-sha>` (module
`group_run`) is the runner that turns `group_check` into the posted
`loom/merge-authorization` commit status: it finds the live group for the
commit, reads the ruleset's other required contexts (newest run per name,
`success`/`neutral`/`skipped` only, truncated listings are errors), evaluates
every member, and reports the status on that SHA. Exit 0 confirms `success`.
Exit 1 confirms `failure` and exit 6 confirms `pending`, both of which block
the merge. Exit 3 means Loom could not confirm the status. A missing first
publication leaves the required context pending. After an earlier success on
the same SHA, an unconfirmed withdrawal can leave the group mergeable.
A commit outside the live groups receives `failure` if the write succeeds.
A group-discovery outage skips the write. In queue mode, the daemon's
`tick_groups` pass evaluates every live group and publishes through the
trusted writer App or its enrolled broker. It runs on its own interval
(`forge.mergeQueue.groupIntervalSecs`, default 300 s, limit 600 s), not on the
claim-reconciliation interval (#17666); see step 7 of
[merge-queue-ci](merge-queue-ci.md). Inside the daemon, one group's
evaluate-and-post and a stale-verdict revocation never interleave.

### Status writes per group (#17850)

Each write spends the publisher's daily `statuses` cap, so a group that stays
`pending` is written once, not once per pass. The runner reads the commit's
statuses first and skips the write when:

- `pending`: the commit already shows `pending`, whatever the description says.
  The description on the commit is the one from that first write; the daemon
  log carries the current waiting-on detail (`debug`, "status unchanged").
- `success` / `failure`: the state and the description both match.

What "the commit shows" depends on the route:

- Direct, or a status command with `statusCommandAppId`: the newest
  `loom/merge-authorization` status is from the publisher App. Another App's
  status never counts.
- A status command without `statusCommandAppId`: nothing names the publisher,
  so only `pending` can be skipped, and only when the newest status is
  `pending` and no creator's newest one is `success` or `failure`. Whichever
  creator is the publisher, another `pending` would then change nothing.
  `success` and `failure` are posted on every pass, as before. No setting is
  required; if another creator leaves a `success` or `failure` on a group
  commit, its `pending` is re-posted on every pass until
  `statusCommandAppId` is enrolled.

An unreadable or incomplete listing never skips a write.

`loom/merge-authorization` is an authorization context, separate from test
success: it is a commit status (not a CI job) that turns `success` only while
every PR head in the group still has a live Judge/Champion grant and the
required CI checks are green, and `failure` on revocation or head change. Test
success is the separate `CI Result` context; both must be required.

## Publisher and source binding (#16590)

Only the daemon's trusted writer publishes `loom/merge-authorization`, and the
ruleset accepts it only from that writer. A merge group runs the workflow
files of its own commit, so a queued PR could otherwise edit a workflow,
give it `statuses: write`, and post `success` for its own group without a
grant. Reading `.loom/` from the protected branch fixes only the policy
input; it does not change who may write the status. The correction is
two-fold. The effective rule is checked by `merge-group-ci eligibility`.
The operator verifies isolation of the publisher and trusted comment issuers before cutover
([merge-queue-ci](merge-queue-ci.md)):

| Concern | Where it lives | What a queued PR can change |
|---|---|---|
| Policy | `.loom/config.json` of the daemon's protected base checkout (`champion.mergeMode`, trusted commenters, `forge.mergeQueue.statusCommand`) | Nothing: the group commit is never checked out for policy |
| Verdict | `group_check` reads the grant and Judge verdict using the target checkout's comment policy, alongside the live group, CI and member facts | Cutover requires evidence that candidate workflows cannot act as a trusted grant or verdict issuer |
| Commit receiving the status | The live group's head SHA, read from the queue; it identifies the group and nothing else | Nothing: an unknown SHA is not a live group and posts `failure` |
| Writer credential and posting authority | The isolated daemon or enrolled broker | Cutover requires evidence that candidate workflows can neither mint this App's tokens nor request a status through the broker |
| Enforcement | The branch ruleset's `required_status_checks` entry for the context, bound to the writer's App | Nothing: a ruleset is a protected setting |

The binding is the `integration_id` of the context's ruleset entry: the
GitHub App ID whose status alone satisfies the rule. A same-name status from
any other source, a GitHub Actions run included, leaves the expected check
unsatisfied. An entry with no `integration_id` accepts any source and fails
eligibility (`AUTHORIZATION_SOURCE_UNBOUND`), as does one bound to another
App (`AUTHORIZATION_SOURCE_MISMATCH`) or one whose expected App cannot be
determined (`AUTHORIZATION_SOURCE_UNKNOWN`). A workflow that still runs
`forge merge-queue group-check` from Actions with `statuses: write` fails it
too (`ACTIONS_AUTHORIZATION_PUBLISHER`): the shipped
`merge-group-check.yml` files publish nothing and hold no write permission.

With green CI, a missing or revoked grant calls for a `failure` status.
A failed first publication leaves the required context pending. A failed
withdrawal can leave an earlier success effective on the same group SHA.
Check the dequeue result and the writer's status before treating that group
as withdrawn. For a direct write, the daemon checks the returned context
and state and resolves the creator's App ID against the configured writer.
An unattributed response leaves the write unconfirmed on both group and PR heads.

Under `forge.mergeQueue.statusCommand` the broker's own credential is the
publisher. Record the App ID verified with the broker operator as a positive
integer in `forge.mergeQueue.statusCommandAppId` in the registered target's
configuration. Live eligibility compares it with the effective rules.
Omitting the ID keeps the existing broker route but reports
`AUTHORIZATION_SOURCE_UNKNOWN` for a bound rule. An explicitly invalid ID
refuses the route before Loom probes the broker or requests a status write.

## External status poster (`forge.mergeQueue.statusCommand`, #12679)

For consumers whose writer App lacks `statuses: write` (the grant is broad on a
multi-repo installation), set `forge.mergeQueue.statusCommand` to an argv array
(no shell) in the effective config. Every `loom/merge-authorization` post then
goes to that command instead of `gh api .../statuses/...`: the handoff head
`success`, the rollback `pending`/`failure`, head and group-commit revoke
`failure`, and the daemon's periodic group check. The writer App's `statuses`
permission is no longer read, and **there is no fallback to the daemon's own
token**: a non-zero exit, timeout, spawn failure or malformed setting refuses
the post (`HeadStatus`, or `WRITER_CANNOT_POST_STATUSES` at the preflight), so
nothing is granted and no other host's grant is revoked. Unset, behaviour is
unchanged.

Flags appended to the argv: `--repo OWNER/REPO --sha SHA --context CTX --state
success|pending|failure --description TEXT --idempotency-key KEY`, plus `--pr N`
only when the post is about one PR's head (omitted for a group commit, which
holds several PRs). The key is the SHA-256 of `repo|sha|context|state|description`.
The preflight and `merge-group-ci eligibility` run the same command with
`--dry-run` appended (sha all zeros, state `pending`); it must post nothing.
Exit 0 means posted (or would post); any other exit is a refusal whose first
stdout line is the reason. Each call is bounded at 60 s. Eligibility reports the
route as `facts.status_route: "statusCommand"` and a refused probe as
`STATUS_COMMAND_REFUSED`. Out of scope: the broker itself and its allowlist.

### Which checkout may configure the route (#14632)

The command is per-target configuration, so it is resolved from a root that is
**verifiably of the exact target**, never from whatever directory the
invocation happened to run in:

1. a workspace registered on this machine (`loom-daemon workspace list`) whose
   `origin` is the target — the checkout the fleet sync materializes
   `.loom-local/fleet-repo.json` into;
2. otherwise the invocation's own checkout, when its `origin` is the target
   **and the machine has no registered workspaces at all** (a developer clone,
   a CI checkout). An unreadable registry, or one that manages other
   repositories but not this one, trusts no invocation checkout.

`origin` must match the target's host (`github.com`, or `GH_HOST`) as well as
its `owner/repo` slug; a same-slug remote on another host is another repository.

A registered root wins even when the invocation runs from another clone of the
same repository: an isolated clone's git-ignored local tiers are not the
fleet's configuration for it. This closes one plausible way a handoff could
lose the broker and fall back to a writer credential without `statuses: write`
(#14632); the retained traces of that incident cannot establish that this was
the cause, so #14632 and #14636 stay open until a natural admission is
observed. With no verifiable root, a command configured in the invocation
directory **refuses** the route before any grant, status or enqueue (a bare
`--repo` cannot authorize a broker), while an unset one keeps the direct path
for repositories that never configured a broker. A trusted root with an
unreadable or malformed config tier refuses too (a dead tier would otherwise
read as "no command"), and so does a target whose earlier route observations
show a command route but which resolves none now. That refusal identifies the
earlier broker route record. The selected root supplies the existing config
tiers in their original precedence order.

Every invocation appends one bounded observation to
`.loom/logs/merge-queue-route.jsonl` (deduplicated against its recent tail, and
the file is cut to a bounded size): target, route, root class, an opaque root
identity, and the config tier that supplied the command. Each status write
additionally appends a record carrying the PR and the approved head sha, so a
normal handoff can be joined to the route it took. Never command argv,
credentials, environment, URLs, absolute paths or raw stderr.

Still open: the grant store is PR comments (not tamper-proof), the
post-pass-to-merge window above, and no live pilot has yet confirmed the fake's
model of GitHub's group semantics (2AMLogic/loom-ui, #10257).
`INVARIANT_FULLY_DEMONSTRATED` stays `false`.

### Broker-required policy and attempt evidence (#14632, #14636)

A target is *broker-required* when the machine-level defaults tier
(`~/.local/share/loom/config/defaults.json`, outside every checkout) lists it in
`forge.mergeQueue.brokerRequiredRepos` (`["owner/repo", …]`). With no resolvable
`forge.mergeQueue.statusCommand` the route is then refused — never the direct
writer — even on a fresh host with no route history. The diagnostic names the
machine policy key that requires the broker. The route log supplies a separate
fallback signal when the machine policy has no entry for the target. Each
probe and post attempt appends a bounded record with
the exact PR/head and a typed `outcome` (`probe_ok`, `probe_refused`,
`post_ok`, `post_failed`), including refusals that make no mutation.
