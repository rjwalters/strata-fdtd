# Targeted role invocation (`/loom:<role> <N>`, Issue #11863)

A **targeted** invocation hands a role one item number instead of letting it
discover its own work: `/loom:judge <PR>`, `/loom:curator <issue>`,
`/loom:builder <issue>`, `/loom:doctor <PR>`. Step dispatch (one role session
moves one item one stage) invokes every item role this way; the per-repository
role-runner lanes that once dispatched Doctor and Judge (#10632, #10630) are
retired (#17748). That makes the targeted path a
daemon contract, not just an operator convenience, and this doc is the
contract:

- the **gates** each role runs, in order, before its first write;
- the **outcome classes** a step ends in, and how the daemon tells them apart.

The role prompts carry the gates inline (they must run before anything else
loads). This doc carries the reasoning, the outcome vocabulary, and the audit.

## Gates, in order, before the first write

| Role | 1. Pool gate | 2. Kind probe | 3. State and skip labels | 4. Claim + lease | Stale-claim check |
|---|---|---|---|---|---|
| Curator | `gh api rate_limit`, min(core, graphql) under ~500 or unreadable → refuse `pool_gate` | one live REST read of `issues/<N>`: `pull_request != null` → refuse `target_is_pr` | same read: `closed`, `loom:frozen`, any `loom:operator*` label, a hard-exclusion label → refuse | `loom:curating`; **no lease yet** (see "Gaps") | `claim-staleness.sh check --label loom:curating` |
| Judge | none (the role runner's pool gate runs before spawn) | one live REST read of `issues/<N>`: `pull_request == null` → refuse `target_is_issue` | same read: `closed` (also merged), `loom:frozen`, any `loom:operator*` label → refuse; verdict label without `loom:review-requested` → `noop already_judged` (except `loom:pr` when `loom-daemon forge verdict-proof <N> --protected-second-review` exits `10` on an uncapped waiting protected hold at the live head — either `awaiting-second-runtime` on a distinct runtime or `no-attributed-approval` with `runtimes=none` for the first dispatch-bound review, #16709; exit `0` stays the no-op, while exit `1` `UNREAD` or an unsupported invocation is `failed probe_failed`); no stage label (`loom:review-requested`, `loom:reviewing`, a verdict label; a priority label alone does not count) → Fallback Queue rules (review only, never claim) | `lease pr claim --role judge`, then `loom:reviewing` | `claim-staleness.sh check --label loom:reviewing` |
| Doctor | none (as Judge) | one live read of `forge pr view <N>` (#14939): its non-zero exit names an issue number or a failed read | same read: `CLOSED` or `MERGED`, `loom:frozen`, any `loom:operator*` label → refuse; `.headRefOid` is the claim's head | `lease pr claim --role doctor`, then `loom:treating` | `claim-staleness.sh check --label loom:treating` |
| Builder | none (as Judge) | `forge check-claim <N>` → `TARGET_IS_PR` | same probe → `CLOSED`, `FROZEN`, `OPERATOR`, `TRACKER`, `OPEN_PR`, `MERGED_PR`, `TRIAGE`; a hard-exclusion label → refuse | `loom:issue` → `loom:building`; `worktree.sh` runs `lease ensure` | `check-claim`'s `BUILDING` / `LEASE_ALREADY_HELD` / `BRANCH_EXISTS`, unless the invoker holds the claim |

Protected Judge reviews require a dispatch-bound PR lease. On Gitea, where
leases are label-only, the protected hold stays with Champion.

Before admitting a protected Judge review, the gate re-reads the open issues
linked by the PR body or its same-repository Builder branch. A frozen linked
issue blocks the claim. An operator hold binds through a closing link,
including the Builder branch. A verified non-closing mention alone permits
the review. The dispatcher and the targeted gate apply the same link trust,
label exclusions and competing-claim rules.

Why each gate sits where it does:

- **Pool gate first** (Curator, #10039). A claim taken when the forge budget
  is nearly spent becomes a claim the session cannot finish, and it then sits
  until the stale-claim check reclaims it 30 minutes later. Judge and Builder
  rely on the role runner's pre-spawn credential gate instead; their claim
  paths spend mostly REST.
- **Kind before claim** (#9929). Issues and pull requests share one number
  space, and `gh issue edit`, the labels API and `gh issue view` all accept
  the other kind silently. An issue role that labels a PR (or a PR role that
  leases an issue) starts a lifecycle that can never close.
- **One read, three answers.** `GET /repos/{owner}/{repo}/issues/<N>` returns
  `pull_request` (kind), `state` and `labels` together. It is REST (the core
  pool, not GraphQL) and live, never cached, because it gates a claim.
  Builder gets the same three answers from `forge check-claim`, whose label
  leg requests `labels,state,url` (the `CLOSED` token was added here) — and,
  since #16137, `body`, for the tracker answer below.
- **On Gitea the read is `loom-daemon forge pr view <N>` (#14939).** `gh`
  cannot resolve a Gitea remote (`none of the git remotes point to a known
  GitHub host`) and refuses the `host:port` of its origin as a hostname, so
  the GitHub probes above cannot run there. The daemon serves the numeric
  `--json` view from the Gitea API itself, on the connection the write-scope
  probe resolves (`GITEA_URL`, else `forge.gitea.url`; `GITEA_TOKEN`, else
  `forge.gitea.token`, else `FORGE_TOKEN`), in `gh … view --json`'s shape:
  kind, state, labels, `headRefOid` and `mergeable` (`UNKNOWN` included) in
  one live read. Its non-zero exit — an issue number, an unknown number, a
  missing credential, an unreadable answer — is itself the kind probe.
- **Skip labels refuse without a write.** `loom:frozen` means only a human
  removes it, so a targeted role must not comment on it, relabel it or claim
  it. The same holds for a hard-exclusion label (`hard-exclusion-labels.sh`)
  and for the tracker marker (`label-state-machine.md` § "Tracker marker",
  #10886): a body with `<!-- loom:tracker -->` alone on a line is a living
  tracker, and Builder's `forge check-claim` refuses it with `TRACKER` —
  `worktree.sh`'s `--force-claim` create path included, since the token is
  never overridable (#16137). The step classifier already skips it (#13244);
  this closes the hand-claim and finding-work paths.
- **A dispatcher-held claim is the invoker's, not a peer's.** A daemon sweep
  flips `loom:issue → loom:building` and publishes a lease before it spawns
  the session, and says so through `LOOM_SWEEP_CLAIM_OWNED=<N>`. An in-session
  `/loom:sweep` publishes the lease at pre-flight. A Builder launched by either
  sees its invoker's claim as `BUILDING` / `LEASE_ALREADY_HELD` /
  `BRANCH_EXISTS` and must continue, not refuse. `forge check-claim` applies
  that itself where the marker is set: with `LOOM_SWEEP_CLAIM_OWNED=<N>` it
  exits `1` past `BUILDING`, `BRANCH_EXISTS` and a `LEASE_ALREADY_HELD` whose
  lease is this host's (another host's lease still blocks), naming on stderr
  what it passed, so the session need not reason about it. The signal is
  mechanical on every launch path:
  - daemon sweep (Task subagent or `worker run`): the daemon exports
    `LOOM_SWEEP_CLAIM_OWNED=<N>` and every child inherits it;
  - a hand-run `worker run --role builder --issue <N>` (an attended in-session
    sweep's orchestrator never takes this path, #15299): the worker is
    launched with `LOOM_SWEEP_CLAIM_OWNED=<N>` when none is inherited
    (`worker_spawn/claim_owned.rs`). Its other readers agree for a
    sweep-owned Builder: `build-gate.sh` arms the dispatch backoff for `<N>`,
    `cpu-budget.sh` excludes the sweep's own count, and the containment
    label names `<N>`;
  - attended sweep, Task subagent: the Task tool cannot set a per-subagent
    environment (#3719), so `sweep-wave-lifecycle.md` step 4 requires the
    brief to say, verbatim, `This /loom:sweep pre-flighted #N and holds its
    claim and lease.`

  The never-overridable tokens (`TARGET_IS_PR`, `CLOSED`, `FROZEN`,
  `OPERATOR`, `TRACKER`, `OPEN_PR`, `MERGED_PR`, `TRIAGE`) refuse whoever claimed. A step engine that pre-claims a Builder
  step must export the same `LOOM_SWEEP_CLAIM_OWNED=<N>`, or not pre-claim.
- **The step engine pre-takes only the lease for every other role (#11906).**
  Judge, Doctor, Curator and Champion read a fresh claim label as another
  agent's, so for their steps the daemon takes the role-keyed lease alone
  (`lease pr claim --role <role> --step <step>`, under the step's sweep id)
  and the prompt applies its own label. The session's `lease pr claim`
  (no `--step`) resolves the same sweep id (`LOOM_TERMINAL_ID`), and a lease
  is owned by role, host and sweep (the step is metadata), so it re-attaches
  to that lease (exit 0) rather than standing down. A
  lease held by `$LOOM_SWEEP_ID` is the session's own: each prompt says so
  beside its claim, the same override `LEASE_ALREADY_HELD` has for Builder.
- **An operator's explicit word overrides a claim, never a category.** An
  attended `/loom:builder <N>` told to resume or force a claim (the
  operator's own crashed run, say) passes `BUILDING` / `LEASE_ALREADY_HELD` /
  `BRANCH_EXISTS`, exactly as `check-claim --force-claim` does. It never
  passes the eight never-overridable tokens.

### The `loom:operator` skip (#11861)

`loom:operator` is a no-op for every role. Each targeted path refuses it (by
prefix, so the retired `loom:operator-*` names too) in
the same place as `loom:frozen`, writing nothing:

- Curator and Judge: a refusal condition on the one REST read (gate 3);
- Builder: the `forge check-claim` token `OPERATOR`, beside `FROZEN` and as
  never-overridable, so every `check-claim` caller (`worktree.sh` included)
  gets it;
- Doctor: its PR Fix Mode, beside its `loom:frozen` skip.

## Outcome classes

Every targeted step ends in exactly one class. The class decides what the
step-outcome ledger does next, so the four must be told apart:

| Class | Meaning | Ledger effect (#11900) |
|---|---|---|
| `verdict` | The role reached a decision that moved the item: Judge approved or requested changes, Builder opened a PR, parked the issue or returned its scope to triage, Curator curated, parked or closed it | none; the next step comes from the labels |
| `noop` | The role took (or evaluated) the item and found nothing to do | a cooldown per `(item, step)`, of the issue-keyed no-op cooldown's default length (1 h); `ci_pending` does not count toward the repeat cap |
| `refused` | The item was not this step's to act on: wrong kind, wrong state, a skip label, a fresh peer claim, or the pool gate | a short cooldown for `pool_gate` and `claimed`; `claim_lost` redraws (counted). A state refusal re-classifies the item. A second identical state refusal, or a second `claim_lost`, in a row on the same `(item, step)` arms the refusal cooldown, doubling to 24 h. No refusal counts toward the repeat cap |
| `failed` | The step did not complete for a reason unrelated to the item's state: a crash, a probe that could not answer, a claim left held | fast, Builder step: the fast-fail ladder; fast, any other step (Curator, Champion promotion, a PR step): the ledger's own doubling window, never the issue quarantine, whose release restores `loom:issue`; slow: counted toward the repeat cap only |

### How the daemon tells them apart

**The forge post-state is authoritative.** A session's own words never
upgrade a step: a `verdict` claim with no matching label is `failed`, the
same rule `sandbox_noop` and `toolless_launch` apply to an exit-0 run that
did nothing. The table below is what a classifier reads after the session
exits (pre-state = the state the step was drawn on):

| Role | `verdict` when | `noop` when | `refused` when | `failed` when |
|---|---|---|---|---|
| Judge | the PR gained `loom:pr` or `loom:changes-requested` with a verdict-SHA marker at the current head; or, for a fallback PR, a `loom:fallback-evaluated` marker at the head | no verdict and no claim left behind, with a `noop` outcome line | nothing changed and the pre-state fails gate 2 or 3, or a stand-down marker was posted | `loom:reviewing` or a live Judge PR lease is still held after exit; anything else |
| Builder | an open PR linked to `<N>` with `loom:review-requested` was created during the step — by the session, or by the daemon from the branch the session pushed and left without one (#17036); or the issue was parked (`loom:blocked` / `loom:operator`) or closed, or returned to `loom:triage` with both `loom:issue` and `loom:building` removed | `.loom/worktrees/issue-<N>/.no-changes-needed` exists and was written during the step (the sweep's own signal, #6670; the step engine reads it at the claim release, #15818) | nothing changed and `forge check-claim` would refuse the pre-state | `loom:building` is still held with no PR and no marker the step wrote |
| Curator | the issue gained `loom:curated`, was parked or was closed, and `loom:curating` is gone | `loom:curating` is gone and nothing else changed, with a `noop` outcome line | nothing changed and the pre-state fails gates 1 to 3, or a stand-down marker was posted | `loom:curating` is still on the issue after exit |
| Doctor | the PR gained `loom:review-requested` | the PR is unmoved with no claim left, and the line says `noop` (`no_fix_needed`) | the unmoved item takes the line's `refused` | the Doctor claim is still held after exit |
| Champion (promote) | the issue gained `loom:issue` or `loom:triage` | the issue is unmoved with no claim left (`blocked`) | `not-eligible` on an open item | the claim is still held after exit |
| Champion (merge) | the PR closed (merged), or left `loom:pr` with a replacement label (`loom:review-requested`, `loom:changes-requested`, `loom:blocked`, or `loom:operator`) | the PR is unmoved and the line says `noop` (`held` / `requeued` / `skipped`) | as promote | the line says `failed` (merge holds no claim, so a held claim can never fire) |

(Doctor and Champion are classified by the same `outcome_ledger::classify`; the
labels each role moves an item to are `advanced_labels` in
`sweep_registry/restore_to_ready/step_restore.rs`. The one exception is
Champion merge, whose verdict post-state is the special-case arm in
`step_post_state` in that same file — `advanced_labels` is empty for it.)

Champion writes a `CHAMPION-STEP` line rather than a `LOOM_STEP_OUTCOME` one,
so the claim-versus-post-state check below has no claimed class for it.

**The outcome line separates what the forge cannot.** `refused` and `failed`
both leave the forge untouched, and a `pool_gate` refusal is invisible in the
item's own state. So the session ends with one line:

```
LOOM_STEP_OUTCOME role=<judge|curator|builder> target=<N> class=<verdict|noop|refused|failed> reason=<token>
```

It is advisory: a classifier uses it only to choose between classes the
post-state already allows, never to claim a `verdict` the forge does not show.
A missing line on an unchanged item is `failed` with reason `unclassified`.
The daemon also records the disagreement (#14234): the step's `loom.sweep`
close carries `loom.step.outcome.agrees` (`false` when a `verdict` claim the
forge does not show was classified `failed`), so how often a runtime claims a
result it did not produce is a trace query, not a log grep
(`telemetry-schema.md`). It changes no classification.
The reason is read with `-` folded to `_` (#13500): `reason=ci-pending`, the
spelling of the Judge's `--skip-reason`, is the `ci_pending` token below.

### Reason tokens

| Class | Token | Roles | Source |
|---|---|---|---|
| `verdict` | `approved`, `changes_requested`, `fallback_reviewed` | Judge | `post-verdict.sh`; the fallback marker |
| `verdict` | `pr_opened`, `parked`, `closed`, `rescoped` | Builder | PR creation, recorded wait, closure, or a return to triage for fresh curation |
| `verdict` | `curated`, `parked`, `closed` | Curator | Decision Tree; Routing to a human; Admission keep-or-close |
| `noop` | `already_judged`, `ci_pending`, `fallback_skip` | Judge | gate 2; Primary Queue step 2b; `judge-fallback-guard.sh` exit 10/11/12 |
| `verdict` | `fixed` | Doctor | a pushed fix; the PR returns to review |
| `noop` | `no_fix_needed` | Doctor | the PR needed no change |
| `failed` | `handback_failed` | Doctor | `forge doctor-handback` exit 1 (#14165) — one token for the whole class (lock held, deadline, refused forge read, credential), so the ledger's repeat accounting never fragments across per-cause spellings |
| `noop` | `no_changes_needed` | Builder | the `.no-changes-needed` marker |
| `verdict` | `pr_recovered` | Builder | the daemon's recovery (#17036): the session pushed `feature/issue-N` ahead of the default branch and exited 0 with no PR, and `create-pr.sh` opened one from it before the claim was released |
| `failed` | `pushed_no_pr` | Builder | the same branch, and the adopt path refused (a `HEAD` with no passing pre-PR gate receipt, the issue's PR open on another branch, a failed create): the work stays on the branch. Recorded where the outcome otherwise said `unclassified` |
| `noop` | `nothing_to_add` | Curator | the issue already meets the Quality Checklist and was curated before |
| `refused` | `target_is_pr`, `target_is_issue` | issue roles, PR roles | gate 2 |
| `refused` | `closed`, `frozen`, `hard_excluded`, `open_pr`, `merged_pr`, `triage`, `tracker`, `branch_exists` | as gate 3 applies | gate 3; `check-claim` tokens |
| `refused` | `claimed`, `claim_lost`, `head_moved` | all | a fresh peer claim or lease; Judge's verdict-time CAS recheck |
| `refused` | `pool_gate` | Curator | gate 1 |
| `failed` | `probe_failed`, `crashed`, `unclassified` | all | a gate read that could not answer (`check-claim` exit 5, a failed REST read); everything else |

A Builder `noop` needs two things the step engine does itself, since a Builder
step has no sweep around it to do them (#15818): the Builder writes the marker
and exits, leaving `loom:building` where it is. At the step's end the engine's
claim release (`sweep_registry/restore_to_ready/step_restore.rs`) reads the
marker the step wrote — one whose file time falls inside the step; a marker an
earlier pass left in the worktree does not count, so a later crash on the same
issue stays `failed` — and, when the issue is open, carries no hold and has no
open PR, it records the no-op release for that dispatch (what
`record-noop-release.sh` records for a sweep), releases `loom:building` back to
`loom:issue`, and notes a post-state the classifier reads as `noop` /
`no_changes_needed`. The marker stands in for the outcome line the Builder
never wrote; a line the session did write still decides between the classes the
post-state allows.

**A pushed branch with no PR (#17036).** A Builder step that exits 0 with
`feature/issue-N` pushed — `refs/remotes/origin/feature/issue-N` at the
checked-out commit — and holding substantive commits ahead of the default
branch, from a worktree with no substantive edit left uncommitted, on an
issue with no open PR, gets one before its claim is released
(`sweep_registry/step_spawn/builder_pr_recovery.rs`): the sweep's own
Builder recovery path (`create-pr.sh`, adopt-first, behind the pre-PR gate
receipt), titled with the branch's own commit subject. The release then holds
`loom:building` for that PR as for one the session opened itself, and the
ledger records `verdict` / `pr_recovered`. A refusal is `failed` /
`pushed_no_pr`. Any other exit, a branch that is not ahead of the default
branch or not fully pushed, a worktree with edits left uncommitted, and an
issue whose PR is already open are left as they were, and so is a session
whose line says it moved the item another way (`parked`, `closed`,
`rescoped`): it is not second-guessed.

**Who posts the reason comment (#13054).** For a Builder step the daemon does,
not the Builder prompt (a cut-short Builder never reaches the prompt): when
the step engine records a Builder step as `noop` or `failed`,
`SweepRegistry::note_builder_outcome` posts one comment tagged
`<!-- loom:builder-step-outcome (#13054) sweep=<id> -->` with the outcome's
reason token and, for a `noop`, the first 200 characters of
`.no-changes-needed` when the worktree still has it. It is keyed by the step's
sweep id, so one step never comments twice. The `/loom:sweep` orchestrator
posts its own comment on its path (`sweep-wave-lifecycle.md`); the two paths
do not overlap, because a sweep-run Builder is not a recorded step.

## Audit (2026-10-14, at `6b6f2074f`)

| Role | Gate | Before this change | Now |
|---|---|---|---|
| Curator | pool gate before claim | present (Argument Handling step 1) | unchanged |
| Curator | kind probe | present, via `gh issue view --json url` (GraphQL) | one live REST read that also answers state and labels |
| Curator | closed / frozen / hard-excluded | checked only in "Finding Work", which the targeted path skips | refused on the same read |
| Curator | claim + lease | `loom:curating` only; no lease exists | unchanged (see "Gaps") |
| Curator | stale claim | `claim-staleness.sh` | unchanged |
| Judge | kind probe | **absent**: an issue number reached `lease pr claim` and `gh pr edit` | refused on one REST read |
| Judge | closed / frozen | `loom:frozen` checked only in discovery | refused on the same read |
| Judge | stage | none: a targeted Judge claimed and labelled an unlabelled PR, which the Fallback Queue forbids; the lanes assign fallback rows too | fallback PRs follow the Fallback Queue rules; a judged PR is a no-op |
| Judge | claim + lease, stale claim | `lease pr claim` + `loom:reviewing`, stale check | unchanged |
| Builder | kind, frozen, open PR, peer claim | **absent**: the targeted path claimed straight away, skipping the guard the "Finding Work" path runs | `forge check-claim` first, with the invoker's own claim allowed |
| Builder | closed | absent everywhere, `check-claim` included | `check-claim` token `CLOSED`, never overridable |
| Builder | claim + lease | label claim; `worktree.sh` leases | unchanged |
| all three | outcome reporting | exit status only; the role runner sees success or failure | this doc's classes, forge post-state rules and outcome line |

## Gaps left to other work

- **The Curator prompt does not take its lease yet.** #11898 added the
  Curator lease: `loom-daemon lease pr claim <N> --role curator` (marker
  `<!-- loom:pr-lease role=curator host=… sweep=… step=curator -->` when a step
  claims it). It is role-keyed, like the Judge and Doctor leases, rather than
  an issue-path `loom:lease`, because every issue-path reader assumes one
  claim per number: a live Curator lease would read as a peer to the Builder
  that follows it. The step engine's spawn (#11906) takes it for a daemon
  Curator step (`LOOM_SWEEP_CLAIM_OWNED` is a Builder step's alone). An attended or role-runner
  `/loom:curator <N>` still claims by label, with `claim-staleness.sh` and
  `stale_after_minutes` (`loom:curating`, 30) as the liveness, until its
  prompt is taught the lease.
  A dead daemon step does not strip such a label-only claim (#11969): its
  release reads a claim label applied more than 60 s after the step started,
  and outside the step's own lease, as another claimant's and writes nothing.
  The same holds for an attended Doctor, which also claims by label alone.
- **The classifier.** The step-outcome ledger (#11900,
  `loom-daemon/src/step_dispatch/outcome_ledger.rs`) parses
  `LOOM_STEP_OUTCOME` and `CHAMPION-STEP`, applies the post-state rule
  (`classify`) and maps each class to its effect. The step spawn (#11906)
  reads a step's last `LOOM_STEP_OUTCOME` line from its log into its end
  record and role-tick capture. The work finder's step tick computes each
  role's post-state from the claim release's own read, before its restore
  write (`step_dispatch/step_end.rs`, #11909); a release that noted its own
  read failed (fail-open, #11480) supplies no observation, so the tick reads
  the item itself then (#14899) — only no successful read at all is
  `probe_failed`. A Builder's own `.no-changes-needed` marker rides that
  noted post-state (#15818, `PostState::noop_marker`): the release probes the
  worktree once, before its write, and a tick that reads the item itself
  instead has not looked, so it classifies from the labels alone.
- **Doctor** was out of this audit's original scope (it was already
  targeted). Its PR Fix Mode had no kind probe; #14939 gave it one — the
  `forge pr view <N>` read of its gates-table row — and removed the
  GitHub-only transport from that read: on a Gitea checkout the daemon
  answers it from the Gitea API.
- **The Judge lane assigner** hands fallback rows to `/loom:judge <PR>`. The
  prompt now handles them review-only, so this is safe, but each such run
  spends a session on a comment.

## Verification

Statically: each role's targeted section was read against the four gates
above, and `defaults/scripts/tests/test-targeted-role-invocation.sh` pins the
gates and their order in all three prompts and their generated skills.
`cargo test -p loom-daemon forge_check_claim` covers the `CLOSED` token.
Against the live forge, read-only: `forge check-claim` on a closed issue and
on a PR number, and the REST probe on an issue, an open PR and a merged PR.
A full targeted step per role on a scratch repository was **not** run
in-session: it needs a daemon-spawned agent with forge write access to a test
repository.
