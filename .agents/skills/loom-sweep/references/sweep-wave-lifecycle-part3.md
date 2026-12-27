<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/sweep-wave-lifecycle.md for skill loom-sweep.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 3 of 5** of [`sweep-wave-lifecycle.md`](./sweep-wave-lifecycle.md).

### 3. Approval gate (per-issue)

Each issue must reach `loom:issue` before the Builder can claim it. This promotion is authorized — see [Who promotes `loom:curated` → `loom:issue`](../../loom-curator/references/curator-activities.md#who-promotes-loomcurated--loomissue) for the full rule. In short: the orchestrator only ever promotes an issue that is already a member of *this sweep's own resolved candidate set*, so the promotion executes an approval already given one step earlier in this same run (the operator named or confirmed the issue, or the daemon dispatch that started this sweep did) — it is not independent agent judgment, and it is not the Curator acting.

Only an issue routed `ready` in step 2 reaches this gate; an `owned` issue goes straight to step 4. Promotion is also confined to the **frozen candidate set** — never an issue created during this run ("Frozen candidate set" in [`sweep-arguments.md`](./sweep-arguments.md)), however relevant it looks.

- If the issue already has `loom:issue`, proceed.
- Otherwise, promote it (add-only — matches Champion promotion):
  ```bash
  gh issue edit N --add-label "loom:issue"
  ```
  **Do not remove `loom:curated`.** Per #3288 (Option A), `loom:curated` is a persistent milestone marker, not a transient step label — a promoted issue carries *both* `loom:curated` and `loom:issue`. Stripping it here would falsely surface the issue in the Curator Priority 1 "approved-but-uncurated" query (`loom:issue` without `loom:curated`) and drop the Builder prioritization signal that ranks `loom:issue` + `loom:curated` ahead of `loom:issue` alone. This keeps sweep promotion consistent with `champion-issue-promo.md`, which also preserves `loom:curated`.

### 4. Builder phase (parallel within the wave)

**Checkpoint skip.** For each surviving issue, if `CHECKPOINT_PHASE` is one of `builder-done`, `judge-rejected`, `judge-done`, `doctor-done`, the Builder phase has already completed for this issue. Read the `pr_number` from the checkpoint and route the PR directly into the Judge phase (step 5) — do NOT dispatch a builder subagent.

```bash
EXISTING_PR=$(./.loom/scripts/sweep-checkpoint.sh read N | sed -n 's/.*"pr_number"[[:space:]]*:[[:space:]]*\([0-9]*\).*/\1/p')
```

If `CHECKPOINT_PHASE` is `judge-rejected`, `judge-done`, or `doctor-done`, see the corresponding skip rules in steps 5/6 — the PR is routed further along, not back to Builder.

For issues without `builder-done`-or-later checkpoints, proceed with the normal Builder dispatch:

Dispatch up to `min(resolved-wave-size, surviving-candidates-in-wave-needing-builder)` `loom-builder` subagents **in a single tool-call block** from this orchestrator session, where `resolved-wave-size` is the explicit `--builders-per-wave` value or, when the flag was omitted, the Stage -1 auto wave size ("Resolve auto wave size"). Note this Wave Lifecycle is the **subagent** path, so the auto size here is core-scaled within `[3, 6]` (#3289-safe floor 3, ceiling 6, #3693) — the daemon path never runs this section (it dispatches detached processes and exits at Stage -1). **Do NOT invoke `/loom-sweep` as a subagent here** — see the "One level deep" rule in Execution Model above.

**Tell each Builder the claim is the sweep's (#11863).** Every brief starts `/loom-builder N` and includes, verbatim: `This /loom:sweep pre-flighted #N and holds its claim and lease.` Include the exact successful preflight `RUN_ID` in the brief and have the Builder assign that literal to its local `RUN_ID`. A Task cannot inherit a per-issue process environment (#3719), so its helper invocation sets `LOOM_SWEEP_CLAIM_OWNED=N` and `LOOM_SWEEP_RUN_ID=<that RUN_ID>` on that command only. Never invent this proof after refused preflight. `worker run --role builder` sets the issue marker itself but must receive that same `LOOM_SWEEP_RUN_ID`. Otherwise its gate reads this sweep's Step 1b lease as `LEASE_ALREADY_HELD` and refuses.

For each attended Builder Task, include the literal co-author line from “Commit attribution for attended Builder and Doctor Tasks” in the Execution Model.

Each builder is responsible for:

- Claiming its issue (`loom:issue` → `loom:building`).
- Creating an issue worktree via `LOOM_SWEEP_CLAIM_OWNED=N LOOM_SWEEP_RUN_ID="$RUN_ID" ./.loom/scripts/worktree.sh N --require-ownership` (idempotent — re-entering after a kill reuses a managed, claimed worktree and branch).
  A nonzero result ends this Builder attempt before entering the checkout. Do not retry without `--require-ownership` or add `--force-claim`; this also applies to the stacked `--base` path below.
- Implementing the change, running tests, committing.
- Building per `cargo-target-isolation.md` (each role's own prompt loads it). A build or scratch directory that must live outside the repo comes from `loom-daemon scratch dir <name>` — never a path of the agent's own choosing, which the rm-scope guard then refuses to delete — and is `rm -rf`'d by its printed path once the build has exited. The same holds for the Judge (step 5) and the Doctor (step 6) (#16718).
- Recording out-of-scope discoveries in the PR body, and filing an issue via `./.loom/scripts/create-issue.sh --label loom:triage` **only** for a reproduced defect with user-visible harm or a concrete blocking prerequisite (per `builder-complexity.md` → "Scope Management") — **never** a bare `gh issue create` (#5047). A single such filing is not the concurrent issue-creation-burst hazard the #3707 rule above guards against, so it is expected behavior inside a parallel wave. Do not lower or raise that bar in the brief — "file at most one follow-up" reads as a quota to fill (#16379). Ask each Builder to name every issue it filed (`Filed: #M`) in its final message so the `FILED_THIS_RUN` list can attribute it.
- Pushing the branch and opening a PR labeled `loom:review-requested`.
- Closing references: `Closes #N` in the PR body for a complete increment; `Part of #N` plus the `Loom-Issue: owner/repo#N` trailer for a partial one, with the remaining items left unchecked on `#N`'s own body checklist — never a new "remainder of #N" issue (`builder-pr.md` → "Multi-PR landings", #16379).

**Stacked-dependency gated path (`--depends-on`, #3729 v1; per-issue map generalization, `--auto-stack`, #3759).** This gate fires **only** when a parent is set for the issue being built — look it up in the per-issue map `DEPENDS_ON[N]` (one entry per detected `--auto-stack` child; a single-issue `--depends-on <parent>` is one entry). When `DEPENDS_ON[N]` is unset for issue `N`, the two steps below are byte-for-byte the default behavior. When `DEPENDS_ON[N]=<parent>` is set, the builder for issue `N` must:
  - Create its worktree branched off the parent's branch: `LOOM_SWEEP_CLAIM_OWNED=N LOOM_SWEEP_RUN_ID="$RUN_ID" ./.loom/scripts/worktree.sh N --require-ownership --base feature/issue-<parent>` (instead of the bare `LOOM_SWEEP_CLAIM_OWNED=N LOOM_SWEEP_RUN_ID="$RUN_ID" ./.loom/scripts/worktree.sh N --require-ownership`). `worktree.sh` resolves `feature/issue-<parent>` from `origin/feature/issue-<parent>` (or a local branch), so the parent sweep must have created/pushed its branch first; if the base cannot be resolved, `worktree.sh` hard-fails rather than silently branching off the default branch.
  - Open its PR against the parent branch: `gh pr create --base feature/issue-<parent> --label "loom:review-requested" --body "Closes #N ..."` (instead of the default base). The PR stays stacked on the parent until reconciliation, which now fires automatically when the parent merges (see "Stacked dependency (auto-reconciliation on parent merge)").
  The **only** thing `--auto-stack` changes here is how `DEPENDS_ON[N]` is *sourced* — the `worktree.sh --base` / `gh pr create --base` mechanics are untouched. Two sources feed the map: (a) an explicit single-issue `--depends-on <parent>` (unchanged, typically a daemon `dispatch_sweep` forwarding `depends_on` as `--depends-on`), and (b) an auto-stack-detected same-candidate-set edge (see "Auto-stack detection and wave ordering"). Absent both, the wave lifecycle does not auto-create stacks.
  **Same-wave parent/child.** When the topological ordering placed a parent and its child in the **same** wave, the child's Builder branches off `feature/issue-<parent>` even though the parent's Builder is running concurrently in that wave — `worktree.sh --base` resolves the parent branch as soon as the parent Builder has pushed it. The child does **not** branch off the shared pre-wave `main` snapshot its unstacked wave-mates use.

**Await all builders in the wave** before proceeding to Judge. Collect each builder's PR number (or failure marker). This await is **mandatory and explicit** — a bounded, non-blocking `TaskOutput` poll per builder (see the context-safe recipe, #6168), not one large blocking call. The harness may launch each Task async regardless of `run_in_background: false`, so this explicit await — never a dispatch flag — is what keeps Judge from starting before builders finish (#3822).

**Run the main-clean check after EACH builder returns, not once per wave (#4380).** As each individual builder's `TaskOutput` arrives — before moving on to the next one's result and long before the wave advances to Judge — run the contamination check with that builder's issue in the label:

```bash
# Immediately after builder for issue N returns (per builder, inside the await loop):
./.loom/scripts/check-main-clean.sh \
    --baseline "$MAIN_CLEAN_BASELINE" \
    --quarantine \
    --label "run=$RUN_ID issue=$N"
# exit 0 ⇒ clean · exit 4 ⇒ contamination found and QUARANTINED (continue) · exit 3 ⇒ dirty, NOT quarantined (hard-block)
```

Per builder, not per wave: one post-wave check would make the risk window wave-sized and the culprit unknown; per `TaskOutput`, the `--label` names it in the quarantine log. Keep the per-wave check as a final pass (Backstop, below).

**Assert the Builder's cwd before it edits anything.** Before the Builder
subagent prompt does any Write/Edit/Bash file mutation, it MUST resolve the
configured worktree root and capture `WORKTREE_ABS` in one shell invocation —
`source ./.loom/scripts/lib/worktree-root.sh || exit 1`, then
`WORKTREE_ROOT_DIR=$(loom_worktree_root "$(pwd -P)") || exit 1`, then
`WORKTREE_ABS="$(cd "$WORKTREE_ROOT_DIR/issue-N" && pwd)"` — and verify both: the
`.loom-managed` sentinel is present at `$WORKTREE_ABS`, and `git -C
"$WORKTREE_ABS" rev-parse --show-toplevel` equals `$WORKTREE_ABS` — then use
`$WORKTREE_ABS` (never a bare repo-relative path) for every subsequent
file-mutating call, Write/Edit or Bash alike (see `builder.md` → "Pre-Work
Validation" / "Validation Checklist", #4178). A denied write is never a signal
to retry the same target through a different tool (Edit/Write vs. Bash) — see
below.

**Backstop: verify the main worktree is clean after EACH builder returns (#3513, per-builder cadence + atomic quarantine #4380).** A builder subagent is dispatched via the Task tool ("one level deep", step 4 above) and inherits the orchestrator's single shared process env, which has **no** `LOOM_WORKTREE_PATH`, because the Task tool exposes no per-subagent env-injection parameter (#3719).

> **Do not re-derive the stale "the guard cannot arm here" claim.** The absent env var does **not** disable worktree confinement. `guard-worktree-paths.sh`'s **path-derived fallback** (#4007, PR #4129) arms with **no env var at all**: it denies any Edit/Write whose target resolves into the main checkout while any `.loom-managed` worktree exists anywhere in the repo. This is directly evidenced, not theoretical — `.loom/logs/hook-errors.log` records a dense deny cluster during the 2026-07-29 #4364 build (`[guard-worktree-paths] Denied: BLOCKED: Edit/Write path '…/loom-daemon/src/main_health_gate.rs' resolves to the main repository checkout …`). `guard-destructive-generic.sh` extends the identical confinement to the common Bash-tool write idioms (`>`/`>>` redirection, `tee`, `sed -i`, `cp`/`mv`, #4178 / PR #4210), closing the escape #4063 used (a write denied on Edit/Write retried through Bash instead).
>
> **Both guards are PreToolUse DENY hooks. Neither guard reverts anything** — they block *before* the write lands, and never touch a file that already exists. So a builder narrative like "the guard reverted most of my edits" is a misreading of *denied* writes (which never landed) as *reverted* writes; the "partial" part of that story came from the builder's own ad-hoc per-file `git checkout --` cleanup, not from any hook. That ad-hoc cleanup is exactly what the `--quarantine` mode below replaces.

This `check-main-clean.sh` backstop stays load-bearing despite the guard coverage: it is a whole-tree status check, not an idiom scan, so it catches anything the guards' heuristics don't recognize (an interpreter one-liner like `python -c`, `git apply`/`patch`, most deletion vectors — all deliberately out of scope for #4178's pattern list) or a write that landed before any worktree existed.

**Cadence: after each individual builder's `TaskOutput`, plus once more after the whole wave.** The per-builder run is the primary one — its `--label` carries that builder's issue number, which is what makes the quarantine log entry attributable. The post-wave run is belt-and-suspenders (it catches anything that landed between the last builder's return and the Judge hand-off) and is labelled with the wave rather than an issue:

```bash
# Per builder, inside the await loop (primary — narrow window, exact attribution):
./.loom/scripts/check-main-clean.sh --baseline "$MAIN_CLEAN_BASELINE" \
    --quarantine --label "run=$RUN_ID issue=$N"

# Once more after all builders in the wave return, before advancing any PR to Judge:
./.loom/scripts/check-main-clean.sh --baseline "$MAIN_CLEAN_BASELINE" \
    --quarantine --label "run=$RUN_ID wave=$WAVE_INDEX"
```

The `--baseline` argument points at the snapshot taken once at step 0 (before wave 1). With it, the check subtracts any dirt that predated the sweep and flags **only** changes that appeared after the snapshot — so pre-existing working-tree dirt (a regenerated lockfile, an operator scratch edit) no longer false-positives as contamination on every check (#3648). If the baseline file is missing or unreadable, the check warns and falls back to the whole-status hard-fail (fail-safe).

**Exit codes and what to do with each:**

| Exit | Meaning | Action |
|------|---------|--------|
| `0` | Main is clean (or carries only baselined dirt) | Continue normally. |
| `4` | New dirt was found and **quarantined** to a stash rescue ref; main is provably back at the baseline | **Continue** — do not hard-block. Record the quarantine in the wave summary (see below). |
| `3` | New dirt was found and could **not** be quarantined (or `--quarantine` was not passed) | **Hard-block** the wave from advancing any PR to Judge until it is resolved. |

**Remediation is ALL-OR-NOTHING, and `--quarantine` performs it.** On detection, the check moves **every** offending path — tracked modifications *and* untracked files together — into a stash rescue ref in **one** `git stash push --include-untracked` operation scoped to exactly those paths, then emits **exactly one** structured JSON line naming the label, the offending paths, and the stash commit:

```
{"event":"main-clean.quarantine","ts":"…","result":"quarantined","label":"run=… issue=4364","main":"/…","stash_ref":"stash@{0}","stash_commit":"<sha>","paths":["…"],"count":2}
```

That entry goes to stderr and is appended to `.loom/logs/main-quarantine.log` (override with `--log FILE`). Properties that matter:

- **It is a rescue, never a discard.** The full diff survives in the stash; recover it with `git stash show -p <sha>` and replay it into the owning issue worktree.
- **Baselined dirt is spared.** Only the paths the check flagged as *new* are stashed, so an operator's unrelated working-tree edits are untouched.
- **It is verified.** After stashing, the check re-runs detection and only reports success (exit `4`) if main is back at the baseline; a residual-dirt result is reported as a failure (exit `3`), never as a partial success.
- **An empty quarantine is never created (#5185).** The offending path set is re-derived from a fresh `git status` immediately before the stash push, so dirt that a concurrent sweep / the builder's own commit resolved in the meantime is dropped from the pathspec instead of producing a content-free stash entry. When nothing is left to rescue, no stash is pushed and the check emits `"result":"no_op"` and exits `0` (main is provably at the baseline — treat it exactly like any other exit `0`). `"result":"quarantined_empty"` marks the residual race where an entry was created but captured nothing.
- **The rescue ref stays outstanding until a human reconciles it.** Nothing drops it automatically, and `git stash`'s reflog is shared by every linked worktree, so entries accumulate. List them with `./.loom/scripts/check-main-clean.sh --list-quarantined` (also surfaced as a `Quarantined work` section by `./.loom/bin/loom status`).

**Do NOT restore contamination piecemeal.** Per-file `git checkout -- <path>` / `rm <path>` sequences are forbidden as the remediation path: they are what produced the half-restored main checkout this section exists to prevent, and a main checkout that is neither the baseline nor the builder's intended change is worse than either extreme. If for any reason you must remediate by hand (e.g. `--quarantine` itself failed and returned `3`), do it as a **single** `git stash push --include-untracked -m "loom-quarantine: run=$RUN_ID issue=$N" -- <all offending paths>` — one operation, all paths, logged.

**Reporting.** Surface every non-zero result loudly in the wave summary — **quote the specific offending paths** the check printed (under `Offending changes:` on exit `3`, or in the `paths` array of the quarantine entry on exit `4`) so the operator can see exactly which files escaped a worktree, along with the stash sha when one was created. The guard-hook denials plus the cwd-assertion prompt discipline above are the primary defense; this status check is the backstop that catches whatever they miss, and the quarantine is what makes its cleanup deterministic.

**On successful PR creation**, write the `builder-done` checkpoint for that issue (record the PR number):
```bash
# Append --model <resolved> when you passed a model param to the builder subagent (#3482).
./.loom/scripts/sweep-checkpoint.sh write N builder-done --task-id "$RUN_ID" --pr-number <PR>
```

If the builder failed (no PR opened), do NOT write a checkpoint — leave the checkpoint at the previous phase (typically `curator-done`) so the next sweep retries the builder from scratch.

**Genuine no-op conclusion vs. builder failure (#6670, first in-repo caller #6740).** No PR opened is not automatically a failure — distinguish two cases before deciding what to do next:

- **Builder failure** (build error, test failure, unrecoverable conflict, crash) — no PR, and no `.no-changes-needed` marker in the issue's worktree (at `$WORKTREE_ROOT_DIR/issue-N/.no-changes-needed`, once the root is resolved as in step 1 below). Leave the checkpoint as described above and fall through to "Per-builder failure isolation" below.
- **Genuine no-op** — the worktree carries an untracked `.no-changes-needed` marker ([Signaling "No Changes Needed"](../../loom-builder/references/builder-workflow.md#signaling-no-changes-needed)): the builder investigated and deliberately concluded no code changes are required this pass, rather than crashing or erroring out. This is a self-reported "no actionable delta this pass" conclusion — exactly the shape `autonomous.workFinder.noopCooldown` (#6670) exists to suppress immediate re-dispatch on (see `daemon-reference.md` → "No-op re-dispatch cooldown (#6670)"). Handle it as its own outcome, distinct from a failure:
  1. **Before releasing the claim**, record the no-op so the work finder does not immediately re-offer the same candidate. The marker lives under the root `worktree.sh` created the worktree at — not `.loom/worktrees` once `LOOM_WORKTREE_ROOT` / `worktree.root` is set (#15902) — so resolve it with the same `source` + `loom_worktree_root` idiom as `judge.md` / `doctor.md`, in the same shell as the call that reads it (step 2's block re-resolves for the same reason: an unset `WORKTREE_ROOT_DIR` reads `/issue-N/…` and posts an empty reason):
     ```bash
     source ./.loom/scripts/lib/worktree-root.sh || exit 1
     WORKTREE_ROOT_DIR=$(loom_worktree_root "$(pwd -P)") || exit 1
     ./.loom/scripts/record-noop-release.sh N --reason "$(head -c 200 "$WORKTREE_ROOT_DIR/issue-N/.no-changes-needed")"
     ```
     This call is best-effort and defensive, mirroring `build-gate.sh`'s `dispatch-backoff record` arm (#6192): a missing, unreachable, or older `loom-daemon` makes it a silent no-op and never fails the sweep.
  2. **Release the claim** back to `loom:issue` — do NOT close the issue (the marker records "nothing to do this pass," not "this issue is resolved"). **Exception — split parent (#13635):** if `loom-daemon forge parent split-state --parent N` exits `0` (children exist and all are closed) or `2` (children unreadable, fail closed), do NOT add `loom:issue`: only `gh issue edit N --remove-label "loom:building"`, and say in the comment that the children carry the code, so Curator can close it as already covered. Returning it to `loom:issue` is what let the same tracker be re-dispatched.
     ```bash
     source ./.loom/scripts/lib/worktree-root.sh || exit 1
     WORKTREE_ROOT_DIR=$(loom_worktree_root "$(pwd -P)") || exit 1
     gh issue edit N --remove-label "loom:building" --add-label "loom:issue"
     ./.loom/scripts/post-comment.sh N --body "Builder found no actionable changes this pass: $(head -c 200 "$WORKTREE_ROOT_DIR/issue-N/.no-changes-needed"). Releasing the claim; a self-reported no-op cooldown was recorded so this issue is not immediately re-offered (#6670)."
     ```
     (A Builder run as a daemon *step* gets this comment from the daemon instead, once per step id: `targeted-role-invocation.md` → "Who posts the reason comment". Do not post it for a step-engine run.)
  3. **Do NOT write a `builder-done` checkpoint** — leave it at the previous phase, exactly like the failure path. The marker is untracked and never committed, so nothing about this outcome is durable on the branch itself; the checkpoint staying at `curator-done` is what lets a future sweep pass re-evaluate the issue fresh (the noop-cooldown window from step 1, not the checkpoint, is what actually suppresses the immediate re-dispatch).
  4. Record it as `no-op (no changes needed)` in the wave summary — distinct from `blocked (builder failed)` — so an operator does not mistake a deliberate conclusion for an error.

**Per-builder failure isolation.** If builder for issue `#A` fails to open a PR (build error, test failure, unrecoverable conflict, etc.), log it and **continue** with the other builders' PRs in this wave. The failed issue is recorded as `blocked (builder failed)` in the summary. Do NOT abort the wave. Do NOT skip Judge for the other PRs.

**Mid-builder kill semantics (#3373).** If sweep is killed during the Builder phase, the next invocation will see `CHECKPOINT_PHASE == "curator-done"` (no `builder-done` was written), so the Builder dispatches again from scratch. The worktree from the killed run is preserved by `worktree.sh`'s idempotency — `LOOM_SWEEP_CLAIM_OWNED=N LOOM_SWEEP_RUN_ID="$RUN_ID" ./.loom/scripts/worktree.sh N --require-ownership` reuses `.loom/worktrees/issue-N` only when it is managed and not marked unclaimed. The builder re-enters the worktree, sees the partial diff, and decides whether to commit / amend / discard. **Sweep itself does not introspect the partial diff** — that's the builder's job.

**Task-liveness check before Builder re-dispatch (#5897).** The "Mid-builder kill semantics" above is written for the case where sweep's own process died — but "sweep was killed" is not the only way an orchestrator ends up back at `CHECKPOINT_PHASE == "curator-done"` staring at a partial diff. On a **session-roll resume path** — a session-limit kill resumed via `/login` + re-invocation, or a `/clear` + re-invoke — the **orchestrator's own process survives**, and a Builder Task dispatched before the roll can survive with it: dispatched `Task`-tool subagents are not children of the terminal session in the way a killed CLI process's child processes are, so the roll does not necessarily take the in-flight Builder down with it. The incident this rule is drawn from: a `/loom-sweep all` run hit a session limit and was resumed via `/login`; at resume the orchestrator inspected the issue's worktree (uncommitted partial diff, no branch pushed, no PR) and concluded the Builder had died mid-edit — but the original Builder Task was still running, and completed ~40 minutes later (its completion notification arrived in the resumed context), by which point a duplicate Builder had already been dispatched into the same worktree. For a window, two Builders were live against one worktree — a genuine race, not just wasted work, because either could have committed/pushed over the other's in-flight state.

- **The failure signature, stated precisely: "worktree has an uncommitted partial diff, no pushed branch, no PR" is NOT proof the Builder is dead.** It is proof only that the Builder has not yet reached `builder-done`. When the *orchestrator* process survived whatever triggered the resume (session-limit `/login` resume, `/clear` re-invoke), the dispatched Task can still be running and can still complete later, producing a genuine PR after the orchestrator already treated it as dead.
- **Before re-dispatching a Builder for an issue whose worktree shows an in-flight partial diff, check whether the original Builder Task is still live in the harness** — not just forge/worktree state. Use whatever task-liveness surface the harness exposes for the current session (e.g., a non-blocking `TaskOutput` poll on the original dispatch's task id, or reviewing the transcript/session for a still-outstanding Task dispatch with no completion notification) before concluding the worktree state alone means the builder died.
- **If the original may still be live, prefer a bounded wait/poll over immediate re-dispatch.** A short, bounded non-blocking `TaskOutput` poll (same context-safe recipe as elsewhere in this doc, #6168) costs little and avoids the duplicate-builder race outright; only fall through to a fresh Builder dispatch once you have positive evidence of death (the harness reports the task itself as gone/errored, or the wait window elapses with no sign of life) — not merely the absence of a pushed branch.
- **If a duplicate is dispatched anyway and the original then completes, stop the duplicate before it can commit/push.** The moment the original Builder's completion notification (or its pushed branch / opened PR) is observed, treat that as authoritative and `TaskStop` the duplicate Builder Task immediately — before it reaches its own commit/push step — to prevent it from racing a second commit or push against the original's already-landed work into the same worktree/branch.

This rule only *adds* a liveness check ahead of "Mid-builder kill semantics" above — it does not change what happens once a Builder is confirmed dead (worktree preserved by idempotency, next Builder decides commit / amend / discard, sweep itself still does not introspect the diff).

**This generalizes beyond Builder re-dispatch (#6765).** The underlying rule — *query the harness's own liveness surface before treating an indirect proxy (a worktree diff, a lock's holder PID, silence, a stale kill notification) as proof a dispatched subagent has died* — is not specific to the worktree-diff proxy above. Apply the same three steps at **any** point an orchestrator is about to act on the assumption that a subagent it dispatched has died: (1) query positive liveness via the harness before inferring death from a proxy; (2) if liveness is genuinely unknowable from here (the agent was dispatched out-of-session, on another host, or otherwise unpollable), say so explicitly rather than picking a proxy anyway; (3) absent positive evidence of death, default to assuming the agent is live and do not adopt work associated with it. The lock-specific worked case this generalizes to — reaping an orphaned lock is fine, but adopting the branch/worktree it was protecting is a separate decision requiring its own positive "done" signal — is documented in `.loom/docs/troubleshooting.md` → "A dead lock-holder PID is not evidence the requesting agent is dead (#6765)".

### Stacked dependency (auto-reconciliation on parent merge) — #3729 (v1), #3747 (v2 items 1 & 2)

Stacked-PR mode pipelines a genuine dependency: when issue B consumes issue A's output (schema, file, manifest), B is built on `feature/issue-A` so B's lifecycle runs concurrently with A's review instead of serializing behind A's merge. **The dispatch surface is opt-in, daemon-`dispatch_sweep`-only, and linear-chains-only.**

**How to dispatch a chain.** A chain is N independent `dispatch_sweep` calls, each naming its immediate predecessor — there is no multi-node planner:

```text
# Parent A (independent):
mcp__loom__dispatch_sweep  kind={"Issue": A}  workspace_root=$WORKSPACE_ROOT
# Child B stacked on A:
mcp__loom__dispatch_sweep  kind={"Issue": B}  depends_on=A  workspace_root=$WORKSPACE_ROOT
# Grandchild C stacked on B (A→B→C works because each hop names only its parent):
mcp__loom__dispatch_sweep  kind={"Issue": C}  depends_on=B  workspace_root=$WORKSPACE_ROOT
```

The daemon forwards `depends_on` to the child as `--depends-on <parent>`; the child's Builder branches off `feature/issue-<parent>` and opens its PR with `--base feature/issue-<parent>` (see the gated path in the Builder phase above). A single optional parent makes diamonds / multi-parent stacks **unrepresentable** — there is no rejection logic because the type itself forbids them.

**Block-the-subtree on parent failure (daemon-side, #3729 item 4).** If the parent sweep ends in `loom:blocked` (Doctor-cycle budget exhausted, or an operator cancel), the daemon's reaper does **not** let a child whose `depends_on` names that parent auto-progress: it publishes `sweep.issue.{child}.blocker` on the existing frozen topic (no new topic) so the stuck stack surfaces to the operator. Auto-detach (rebasing an orphaned child onto the default branch) is **not** implemented in v1 — block-the-subtree is the only cascade behavior.

**Reconciliation now fires automatically on parent merge (v2 item 1, #3747).** After the parent merges to the default branch (as a merge commit, #9105), the child branch still carries the parent's original commits in its history. `merge-pr.sh` now reconciles child PRs automatically at its post-merge choke point (alongside the partial-increment label reset, before branch deletion): it discovers open child PRs via a **live forge query** (`gh pr list --base feature/issue-<parent>` — never the daemon registry, which is ephemeral and may not be running under a Champion cron or interactive merge), then splits safe/unsafe per child on the child **issue's** `loom:building` label (fresh, uncached `gh api` read):

- **Safe** (child issue not `loom:building`): invokes `./.loom/scripts/reconcile-stack.sh <child-pr> feature/issue-<parent>` for you.
- **Unsafe** (child issue still `loom:building`): a live Builder likely holds the child branch checked out, so the auto-rebase is **skipped** and a comment is posted on the child PR flagging deferred reconciliation. A later parent-merge-triggered pass (once the issue is no longer `loom:building`), or a manual run, picks it up.

The step is **best-effort** — a reconciliation failure never fails the parent merge — and idempotent (once a child's base is retargeted away from the parent branch, the query returns zero rows).

**Pre-merge merge-ordering guard now ships too (v2 item 2, #3747).** Item 1's reconciliation runs *after* the parent has already merged, and the repo setting Loom itself recommends (`delete_branch_on_merge:true`, applied by `setup-repository-settings.sh`) makes GitHub delete `feature/issue-<parent>` **synchronously during the merge API call** — before the post-merge reconcile pass runs, and once the ref is gone `reconcile-stack.sh`'s `git rebase --onto <default> <parent-branch>` can no longer resolve `<parent-branch>`. So item 1 could race and *lose* against the repo's own settings. To close that race, `merge-pr.sh` now runs a **pre-merge guard** (before both the auto-merge and synchronous-merge paths) that discovers open child PRs with the same live-forge query (`gh pr list --base feature/issue-<parent> --state open`) and, by default, **hard-blocks the merge** (`exit 1`, naming the blocking child PR number(s) and the `reconcile-stack.sh` unblock command) rather than letting the parent merge create the race. This is a normal, recoverable failure — Champion's cron retries it next tick, exactly like any other merge-blocking condition. Unlike item 1's post-merge pass, the guard keys **purely on "does an open child PR still target this branch"** — never on the child's `loom:building` label, since a "safe" child is just as exposed to branch deletion as an "unsafe" one. Pass **`--allow-stacked-children`** to `merge-pr.sh` to bypass the guard once you have manually reconciled/verified the children (operator asserts responsibility, mirroring `--worktree-path`); `--dry-run` still runs the guard and reports the would-be block without exiting 1.

`reconcile-stack.sh` remains available for **manual** invocation — for the unsafe/deferred case once the Builder finishes, or to reconcile ahead of a merge (`--dry-run` previews the surgery):

```bash
./.loom/scripts/reconcile-stack.sh <child-pr> feature/issue-<parent>
# = git rebase --onto <default-branch> feature/issue-<parent> <child-branch>
#   git push --force-with-lease=<child>:<pin>   (these two: rebase mode, #10771)
#   gh pr edit <child-pr> --base <default-branch>
```

**Rebase-on-parent-amend now ships too (v2 item 3, #3747).** Items 1 and 2 handle the *parent-merge* moment; item 3 the commoner *pre-merge* case: while a stacked parent's PR (`feature/issue-<parent>`) is still open under review and Doctor amends the parent branch (rewrite or additive commits), any child that branched off the parent's *pre-amend* tip goes silently stale. The standalone `./.loom/scripts/rebase-stacked-children.sh feature/issue-<parent>` discovers open child PRs with the same live-forge query (`gh pr list --base feature/issue-<parent> --state open`), detects staleness per child via `git merge-base --is-ancestor origin/<parent> origin/<child>` (up-to-date children are skipped), and reuses item 1's safe/unsafe split on the child **issue's** `loom:building` label: safe stale children are rebased (rebase mode only, #10771; merge mode reports them) onto the parent's current tip (`git rebase origin/<parent> <child>` + `git push --force-with-lease`, **base NOT retargeted**), while unsafe children (issue still `loom:building`) get a deferred-rebase comment instead. It is manual-first (like v1's `reconcile-stack.sh`): **Doctor runs it as a documented workflow step 9a** after pushing to a `feature/issue-<N>` branch (see `doctor.md`), best-effort — a failure never fails the Doctor's own work. `--dry-run` previews the per-child outcome.

**Epic #3747 status (complete):** all four v2 items shipped — the **merge-ordering guard** (item 2), **rebase-on-parent-amend** (item 3, above), and **out-of-set dependency detect-and-warn** (item 4 — the *safe* half of broad dependency-awareness; see "Out-of-set dependency detect-and-warn" below). The two remaining v1-deferred ideas were **decided won't-do** (operator, 2026-07-23): **diamonds / multi-parent** (kept single-parent by design — `depends_on: Option<u32>`; reopen via a fresh issue if a real diamond need appears) and **auto-detach** (proving non-dependence is unreliable — an operator action, not automated). The unsafe **auto-expansion** form of dependency auto-detection is likewise rejected: item 4 ships *detection + advisory only*, never silently reaching out to external issues.
