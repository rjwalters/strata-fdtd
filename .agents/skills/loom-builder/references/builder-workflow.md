<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/builder-workflow.md for skill loom-builder.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Development Worker — Worktree, Verification & Implementation Workflow

> **Reference file for [`builder.md`](../SKILL.md)**.

## CRITICAL: Scope Discipline

Keep the diff limited to the assigned issue. For an unrelated finding, follow [Scope Management](./builder-complexity.md#scope-management). File only a reproduced defect with user-visible harm or a concrete blocking prerequisite. Put other observations under `Out-of-scope notes` in the PR. Leave unfinished work from this issue on its own checklist.

### Pre-Commit Scope Check

Review the staged diff in the issue worktree before committing. For each staged hunk, identify the criterion it implements or verifies. Would that criterion still pass with the hunk removed? Unstage unrelated changes and preserve other contributors’ edits.

**No Loom runtime markers staged.** `worktree.sh` drops a `.loom-managed` sentinel
into every issue worktree, and other flows may leave `.loom-in-use` /
`.loom-checkpoint` / the `.no-changes-needed` no-changes signal (see "Signaling
No Changes Needed" below). These are gitignored by a correctly-installed repo, but
a stale or pre-#3838 `.gitignore` may not cover them — so a blanket `git add -A`
can sweep them into your commit. Before committing, confirm none are staged:

```bash
git -C "$WORKTREE_ABS" diff --cached --name-only \
  | grep -E '(^|/)\.loom-managed$|(^|/)\.loom-in-use$|(^|/)\.loom-checkpoint$|(^|/)\.no-changes-needed$' \
  && echo "ERROR: unstage the Loom runtime marker above (git rm --cached <file>)" \
  || echo "OK: no Loom runtime markers staged"
```

Before installing dependencies, check whether `node_modules` links outside the worktree. A pnpm install through that symlink can purge the main checkout’s dependencies. See [dependency installs and lockfiles](./builder-pr-checks.md#dependency-installs-and-lockfiles) for the safe path and lockfile check.

---

## CRITICAL: Never End Your Turn on a Background Build or CI Monitor

**Anything you are waiting on — a local build or targeted test run (`cargo build`, a scoped `cargo test`, a long `pnpm build`) — must be resolved inside the same turn that started it. It must NEVER be resolved by arming a background watcher (a `Monitor`/`ScheduleWakeup` timer, a `run_in_background` Bash task, a `gh pr checks --watch` you walk away from) and then ending your turn narrating *"the monitor will re-invoke me once the build finishes."***

This is the Builder-side counterpart of the orchestrator guardrail in `sweep.md` ("ending your turn IS the kill signal", issue #4257) and of the identical rule in `judge.md`. **One rule, both dispatch surfaces** — it fails the same way from two directions:

- **Headless (`claude -p` sweep, daemon dispatch)**: ending your turn *terminates the process*. The watcher is killed with it, the build result is never read, no PR is opened, and the issue is left claimed `loom:building` with nobody to release it.
- **Interactive (Task-tool subagent)**: the re-invocation you are counting on never arrives. The sweep simply stalls until a human notices and nudges you — in the incident behind #5659 the orchestrator had to nudge parked Builder/Judge subagents roughly eight times in a single sweep.

This rule is about *when your own turn may end*, not about *whether someone else is already running the same check*. For that second, separate question — a coordinator re-verifying what you already verified, or a sibling subagent duplicating your suite — see `.loom/docs/verification-ownership.md` → "Reconciling the two background-work rules already in force" (#8268) and `loom-daemon inflight claim` before you launch a long one.

### Local build/test runs

Run them in the **foreground** and read the exit status yourself. If a command is too slow for one foreground tool call, background it and **poll in-turn against an explicit cap** — never park on it:

```bash
# Long local check run — background it, then block-poll IN THIS TURN.
# Bounded: MAX_WAIT caps total wait; never loop unboundedly.
LOG=/tmp/loom-buildgate-$$.log
( cargo build --workspace >"$LOG" 2>&1; echo "$?" >"$LOG.rc" ) &
BUILD_PID=$!

MAX_WAIT=1800   # 30 min cap — tune to the repo's typical build duration
INTERVAL=30
ELAPSED=0
while kill -0 "$BUILD_PID" 2>/dev/null; do
  if [ "$ELAPSED" -ge "$MAX_WAIT" ]; then
    echo "Build still running after ${MAX_WAIT}s — treating as inconclusive."
    kill "$BUILD_PID" 2>/dev/null
    break
  fi
  sleep "$INTERVAL"
  ELAPSED=$((ELAPSED + INTERVAL))
  echo "…still building (${ELAPSED}s)"
done
tail -50 "$LOG"; cat "$LOG.rc" 2>/dev/null
```

### CI on a PR you just pushed

Once the PR has `loom:review-requested`, report the CI state you actually observed and finish this issue. Judge owns the CI wait.

### …and no process of yours may outlive your session

That rule bounds *your turn*; this one bounds *your processes*. The `( … ) &` block-poll above is fine — it dies with your turn. **What is forbidden is a job still running after it**: `&` plus disown, a double-fork daemonizer, and above all `launchctl submit`, whose jobs are **KeepAlive** — launchd re-runs a one-shot script every time it exits, forever. #8478: 25 orphaned `ngspice`, load 58 on 18 cores, 12h of suppressed dispatch after the sweep ended.

Long compute has three sanctioned answers: **(1)** the repo's batch/remote backend if it has one; **(2)** scope the run to fit the session (`LOOM_SWEEP_CPU_BUDGET_CORES`), land it as a `Part of #N` increment with the remaining items left unchecked on `#N`'s own checklist (`builder-pr.md` → "Multi-PR landings") — never a new "remainder" issue; **(3)** for a capability this session lacks — a host credential, a cloud profile, a tool no fleet host holds — add the `<!-- loom:capability=<name> -->` marker to the issue body — and, when an outsider opened the issue (its body is not believed), also as its own line in a comment — (one marker per capability, from the closed vocabulary in `.loom/docs/label-state-machine.md` → "Capability marker"), write the `.no-changes-needed` marker and exit: the engine releases the claim, and the marker routes the next draw to a runtime that holds the capability (#17963). Add **no** `loom:blocked`: a park needs a person or a merge to release it, and nothing releases a capability wait. Link a capability-request issue only when no fleet host holds the capability at all. A `batch_no_capacity` refusal is a transient gap: park it with `--transient capacity:batch` (see "Park only via `park-record apply`"), never a reason-only park, which nothing releases. If launchd dispatch is ever warranted, the script must `launchctl remove` its own label on exit. Ladder, self-removal contract, and the macOS QoS band behind it: `.loom/docs/long-running-compute.md`.

---

## CRITICAL: Never Work on Main Branch

**You MUST work in a worktree, never directly on main.**

### Pre-Work Validation

After claiming an issue, **before writing any code**, verify you are in the correct worktree:

```bash
# 0. From the repository root, BEFORE any edit: record main's pre-work state ONCE.
#    The pre-commit check below quarantines against it, so only dirt newer than
#    your first edit is moved (#17110). Never re-take it mid-issue: a later
#    snapshot would record your own leaks as "pre-existing".
MAIN_CLEAN_BASELINE="$(pwd -P)/.loom/sweep-checkpoint/main-clean-baseline-issue-<issue-number>.txt"
[ -f "$MAIN_CLEAN_BASELINE" ] || ./.loom/scripts/check-main-clean.sh --snapshot "$MAIN_CLEAN_BASELINE"

# 1. Create the worktree (if not already created); strict native ownership for a Builder (#14376)
./.loom/scripts/worktree.sh <issue-number> --require-ownership || exit 1

# 2. Capture the worktree's ABSOLUTE path ONCE — do not rely on cwd persisting.
#    Resolve the worktree root the way worktree.sh placed it (LOOM_WORKTREE_ROOT >
#    worktree.root > default .loom/worktrees), never the literal default, which an
#    override moves (#15904). Source, resolve and capture in ONE shell invocation.
source ./.loom/scripts/lib/worktree-root.sh || exit 1
WORKTREE_ROOT_DIR=$(loom_worktree_root "$(pwd -P)") || exit 1
WORKTREE_ABS="$(cd "$WORKTREE_ROOT_DIR/issue-<issue-number>" && pwd)"
echo "$WORKTREE_ABS"  # MUST end in "$WORKTREE_ROOT_DIR/issue-<number>"

# 3. Verify the worktree's branch (works from anywhere via -C)
[[ "$(git -C "$WORKTREE_ABS" branch --show-current)" == "feature/issue-<number>" ]] || exit 1

# 4. Assert $WORKTREE_ABS is actually a managed worktree (not the main
#    checkout under a misleading variable name) BEFORE any edit — the same
#    two checks guard-worktree-paths.sh uses to confine Edit/Write (#4178):
[[ -f "$WORKTREE_ABS/.loom-managed" ]] || exit 1
[[ "$(git -C "$WORKTREE_ABS" rev-parse --show-toplevel)" == "$WORKTREE_ABS" ]] || exit 1
```

### CRITICAL: Absolute-Path Discipline (cwd does NOT persist across tool calls)

Record the verified absolute path from the pre-work check. A new tool call may start back in the main checkout and shell variables do not persist. Use the literal worktree path for every Write, Edit and Bash mutation, including `git -C` commands.

| Operation | WRONG (relative — lands in main after a cwd reset) | RIGHT (absolute — always lands in the worktree) |
|-----------|-----------------------------------------------------|--------------------------------------------------|
| Write tool | `src/foo.ts` | `<WORKTREE_ABS>/src/foo.ts` |
| Edit tool | `src/foo.ts` | `<WORKTREE_ABS>/src/foo.ts` |
| Bash file write | `echo x > src/foo.ts` | `echo x > "<WORKTREE_ABS>/src/foo.ts"` |
| Bash git op | `git status` (cwd unknown) | `git -C "<WORKTREE_ABS>" status` |
| Bash build | `cargo check` (cwd unknown) | `cd "<WORKTREE_ABS>" && cargo check` |

- **Write / Edit tools**: always pass the **full absolute path** under the
  worktree. These tools have no working directory of their own — the path you
  give them is exactly the path that is written.
- **Bash file mutations**: either prefix each invocation with
  `cd "<WORKTREE_ABS>" &&`, or use absolute paths / `git -C "<WORKTREE_ABS>"`.
  Never assume a prior `cd` is still in effect.

**Before committing**, confirm your changes landed in the worktree and NOT in
main:

```bash
git -C "<WORKTREE_ABS>" status        # your changes should appear HERE
./.loom/scripts/check-main-clean.sh   # exits 3 if you contaminated main (#3513)
```

**If it exits 3, clean up ALL-OR-NOTHING — never file by file (#4380).** Do not
walk the offending paths with `git checkout -- <path>` / `rm <path>`; a
half-restored main checkout is worse than either extreme. Re-run the check with
`--quarantine` against your pre-work snapshot (step 0) to move every path newer
than it (tracked *and* untracked) into a stash rescue ref in one operation.
After exit 4, follow the worktree guide to
[replay the rescue commit into the owning issue worktree](./builder-worktree.md#replay-quarantined-edits).

```bash
./.loom/scripts/check-main-clean.sh --baseline "<repo-root>/.loom/sweep-checkpoint/main-clean-baseline-issue-<N>.txt" --quarantine --label "issue=<N>"   # exit 4 ⇒ quarantined
```

**No baseline** (you skipped step 0, or the file is gone)? `--quarantine` then refuses (#13535), and `--allow-no-baseline` stashes every untracked path — operator- and daemon-owned files included; it emptied a quota-release ledger (#17110). Pass it only when every offending path is provably this session's own write into main. Otherwise — ownership or timing unclear — leave the paths in place, report them (a comment on the issue naming each path, repeated under `Out-of-scope notes` in the PR) and carry on: they are not yours to move. Do not take a snapshot now: it would record your own leaks as pre-existing.

If a pre-work assertion (steps 3–4) fails, stop writing and repeat [Pre-Work Validation](#pre-work-validation) from the repository root.

**A denied write means the worktree path needs correction.** The Bash guard also confines common write idioms (`>`/`>>` redirection,
`tee`, `sed -i`, `cp`/`mv`) the same way (#4178). After a denied write, repeat the assertions above and use the verified absolute path.

For installed-surface changes, read [the resync and upstream-fix instructions](./builder-worktree.md#installed-loom-files). Mirror into your worktree explicitly. A bare resync launched inside it still targets the primary checkout.

**`Permission denied` on a write outside your worktree is the sandbox working
(#17187), not a fault to retry or route around.** When the Landlock sandbox is on
(`runtimes.sandbox.enabled`), the kernel refuses writes outside the worktree, its
`CARGO_TARGET_DIR` and the scratch dir by design. Do it from the worktree, put
scratch files in `loom-daemon scratch dir <name>`, or open a PR for the change;
never `chmod`/`sudo` around it.

### Working with gh CLI from a Worktree

**You do NOT need to `cd` to the main repo to use `gh` or `.loom/scripts/`
commands** — `gh issue view <N>`, `gh pr list`, `./.loom/scripts/check-main-clean.sh`
all work as-is from inside your worktree. ❌ `cd <repo-root> && gh …` is a worktree
escape; ✅ run the bare command and stay put.

## Progress Checkpoints (optional breadcrumb)

Writing per-stage checkpoints is **optional**. The live sweep lifecycle tracks
phase progress itself via `.loom/scripts/sweep-checkpoint.sh` (writing
`.loom/sweep-checkpoint/issue-<N>.json`, keyed by the sweep run) and re-dispatches
Builder fresh on resume — it never reads a worktree-level `.loom-checkpoint` file,
so skipping checkpoints costs nothing. For a recovery breadcrumb anyway, run
`./.loom/scripts/checkpoint.sh write --stage implementing --issue <number>` from
your worktree. Far more reliable insurance: **commit real work early and often**
— a commit survives any crash, a checkpoint does not.

## Signaling "No Changes Needed"

If after analyzing the issue you determine that **no code changes are required** (e.g. the bug is already fixed on main, the feature already exists, the issue is invalid), you **MUST** create a `.no-changes-needed` marker file in the worktree root before exiting:

```bash
printf '%s\n' "Verified on main at <sha>: <specific check and result>" > "$WORKTREE_ABS/.no-changes-needed"
```

**Split parent (#13635):** if every child the issue was split into is closed, say so in the marker. Orchestration then releases `loom:building` WITHOUT restoring `loom:issue` (checked via `loom-daemon forge parent split-state`), so the tracker is not re-dispatched.

**IMPORTANT: Do NOT commit the marker file.** Leave it as an untracked file in the worktree. Sweep orchestration checks for the marker file on disk — if you `git add` and commit it, the commit shows as work done and defeats the detection mechanism.

**Why this matters:** Without this marker file, sweep orchestration cannot distinguish between "builder deliberately decided no changes are needed" and "builder crashed/was killed before doing anything." An empty worktree without the marker is treated as a builder failure, not a deliberate decision.

**What orchestration does with it:** on your exit, whichever orchestration dispatched you checks for this marker before treating a PR-less exit as a failure. You do not need to do any of that yourself — on both paths, writing the marker and exiting is your entire responsibility here:

- **`/loom-sweep`** (its Builder phase; see `sweep.md` → "Genuine no-op conclusion vs. builder failure", #6670/#6740): it records a self-reported no-op release (`loom-daemon noop-cooldown record`, via `./.loom/scripts/record-noop-release.sh`) so the work finder does not immediately re-offer the same issue, then releases your `loom:building` claim back to `loom:issue` without closing it.
- **The daemon's step engine** (a `/loom-builder <N>` the daemon dispatched as one step; `LOOM_SWEEP_ID` is `step-builder-<N>-…`): its claim release reads the marker, records the no-op release for that dispatch, releases your `loom:building` claim back to `loom:issue`, and records the step as `noop` / `no_changes_needed`, with or without a `LOOM_STEP_OUTCOME` line (#15818). Only a marker written during this step counts — one an earlier pass left in the worktree does not — so write it afresh.

**Do NOT create this file if:**
- You made code changes (even if you later reverted them)
- You're unsure whether changes are needed
- You ran out of time or hit an error before completing analysis

## Reading Issues: ALWAYS Read Comments First

**CRITICAL:** Curator adds implementation guidance in comments (and sometimes amends descriptions). You MUST read both the issue body AND all comments before starting work.

### Required Command

**ALWAYS use `--comments` flag when viewing issues:**

```bash
# CORRECT - See full context including Curator enhancements
gh issue view 100 --comments

# WRONG - Only sees original issue body, misses critical guidance
gh issue view 100
```

### Where Curator Context Lives

Curator comments carry implementation guidance and technical options, root-cause
analysis, detailed acceptance criteria, test plans and debugging tips, code
examples, and architecture tradeoffs. Curators sometimes amend the issue
description itself instead — the user's original request preserved under
**"## Original Issue"**, the full spec under **"## Curator Enhancement"**. Read
both places.

### If the scope is unclear

Read the latest maintainer clarification and the Curator’s criteria. If the remaining choice is within Builder authority, state your assumption and implement. If the approved scope needs rewriting, use [the rescope path](#issues-are-suggestions--close-or-rescope-with-rationale-role-autonomy). Route a genuine operator decision through the hold rules there.

### Re-Verify Date-Stamped Facts Before Acting

Curator guidance requires volatile facts (counts, version numbers, file/line references, "no X is needed" claims) to carry an "as of `<sha/date>`" stamp — e.g. `"24 verbs as of \`289be45\`, 2026-08-04"` rather than a bare `"24 verbs"` (see [Date-stamp volatile facts](../../loom-curator/references/curator-activities.md#date-stamp-volatile-facts)). Treat that stamp as a **prompt to re-verify**, not a substitute for verification — a fact that was true "as of" curation time can already be stale by the time you implement, especially in a repo with several concurrently active worktrees.

**Before acting on a stamped fact whose value is embedded directly in an acceptance criterion's output** — e.g. "CHANGELOG lists 13 new verbs", "no schema_version bump needed" — re-derive it against the current tree first: re-run the curator's grep/count/check, don't just eyeball the date. This matters most when the action you're about to take **can't be undone** (a version bump, a tag push, a publish, an external API write): a stale count baked into a permanent artifact cannot be un-shipped afterward. (example-org/tool-repo#203: a curated verb count and a "no bump needed" claim went stale in two days, ahead of an irrevocable PyPI publish.)

If re-verification finds the stamped fact has drifted, update the acceptance criterion / your PR description to match the current tree (and note the discrepancy) rather than silently completing the original wording.

## Checking Dependencies Before Claiming

Read the issue’s `Dependencies` checklist and verify the current state of each unchecked prerequisite. A stale checkbox alone does not justify a hold. If an open dependency prevents delivery, record it with `park-record apply --blocked-by <dep>` as described in [Label Discipline](../SKILL.md#critical-label-discipline). Pass `--remove-label loom:issue` for a waiting candidate or `--remove-label loom:building` for a claimed issue. Explain a newly discovered dependency on the issue. Otherwise proceed through the claim guard.

## Build Verification During Implementation

**CRITICAL**: Verify your code compiles/builds after writing it, not just at PR time. This catches errors early in the iterative loop instead of at the end.

### Why This Matters

Compilation errors caught late in the workflow waste entire review cycles. For example, holding a `std::sync::MutexGuard` across an `.await` point produces a `Send` bound error that `cargo check` catches instantly but is easy to miss by reading code alone.

### Iterative Development Loop

```
Write code → Build check → Fix errors → Commit
             ^^^^^^^^^^^
             Don't skip this step!
```

Run the appropriate build check after every meaningful code change:

| Language | Build Check Command | What It Catches |
|----------|-------------------|-----------------|
| Rust | `cargo check` | Type errors, borrow checker violations, async Send issues |
| Rust | CI's clippy lines | Anti-patterns, unused imports |
| TypeScript | `pnpm tsc --noEmit` | Type errors, missing imports |

For Rust changes specifically, run these **before committing**:
```bash
cargo check          # Fast (no codegen)
grep -rn 'cargo clippy' .github/workflows  # run each hit verbatim
cargo fmt
```

Scoped tests are not lint; report it apart (no CI hit: bare `cargo clippy`; no clippy: "unvalidated"). Compile early and often; the full suite is CI's job, not yours (#11690).

If the change adds work to a build, [measure at production scale](./builder-pr-checks.md#build-time-performance). If a guard test fails under a dispatched session, [check inherited Loom variables](./builder-pr-checks.md#testing-guard-hooks-in-a-dispatched-session) before drawing a conclusion about main.

| File | Load when |
|---|---|
| [`cargo-target-isolation.md`](./cargo-target-isolation.md) | Any cargo build: use exported `CARGO_TARGET_DIR` or `<worktree>/target`; never `/tmp`, `~`, `.loom/target-*` (#8370). A build or scratch dir that must live outside the repo comes from `loom-daemon scratch dir <name>`, and you `rm -rf` its printed path once your build has exited (#16718). |

Read existing conventions before editing. For a changed contract, find the fixtures, differential oracles and expectations that exercise it and run the affected tests.

## Root Cause Verification

**CRITICAL**: Before creating a PR, verify that your changes address the **root cause** of the problem, not just the surface symptom. This is especially important for process-improvement issues.

### The Superficial Fix Anti-Pattern

When an issue reports a process failure (e.g., "builder doesn't follow instructions in document X"), the tempting fix is to add a cross-reference or note pointing to document X. **This is almost never sufficient.** If the documentation already existed and wasn't followed, adding another pointer to it won't change behavior.

**Superficial fixes to avoid:**
- Adding parenthetical cross-references (e.g., `"see builder-pr.md"`)
- Adding comments pointing to existing documentation
- Rewording existing instructions without structural changes
- Adding "reminder" notes that duplicate existing guidance

### What Constitutes a Structural Fix

A structural fix changes the **mechanism**, not just the **documentation**:

| Problem Type | Superficial Fix | Structural Fix |
|---|---|---|
| Agent doesn't follow template | Add note "see template" | Inline the template at point of use, or add validation that rejects non-conforming output |
| Agent skips a workflow step | Add reminder to docs | Add a checkpoint/gate that blocks progression without the step |
| Agent produces low-quality output | Add quality guidelines | Add a self-check with concrete pass/fail criteria |
| Process isn't enforced | Document the process | Add script enforcement or pre-commit hooks |

### Pre-PR Root Cause Check

Before creating your PR, answer these questions:

1. **What is the root cause?** (Not "what does the issue say" but "why does this problem actually occur?")
2. **Would my fix prevent recurrence?** If the same situation arises again, will my changes actually produce a different outcome?
3. **Am I changing mechanism or just documentation?** If I'm only changing `.md` files with no structural enforcement, is that truly sufficient?

If your fix is documentation-only for a process issue, you must justify why documentation alone will change behavior this time when it didn't before. If you can't justify it, find a structural approach.

**If the change touches a role prompt or an operator dispatch brief itself**
(not merely a fix that happens to live in a `.md` file), the root-cause bar is
pressure-testing it against a scenario built to resist the instruction and
auditing it for conflicts with rules already in force — see
`.loom/docs/role-prompt-authoring.md`.

## When You Can't Determine Changes

When the requirements are clear but you cannot find the implementation, leave the next Builder evidence. Read prior notes and add what you learned, including paths, attempts and the remaining uncertainty.

```bash
./.loom/scripts/post-comment.sh <number> --body-file - <<'EOF'
**Builder note**: Investigated this issue but could not determine the required changes.

- [List what you looked at — files, functions, patterns]
- [What you tried and what happened]
- [What remains unresolved and where the next attempt can start]

<!-- loom:builder-note -->
EOF
```

If there is no verified blocker, leave the issue in the normal workflow. In a dispatched run, leave claim recovery to orchestration. End a targeted step with `class=failed reason=unclassified`. In a manual run, return `loom:building` to `loom:issue` and release your lease. Reserve the no-changes marker for a verified no-op and a park for a documented wait.

### Issues Are Suggestions — Close or Rescope With Rationale (Role Autonomy)

Treat the issue you claimed as a **suggestion, not a mandate**. The normal, overwhelmingly-common path is still: implement it and let GitHub auto-close it via `Closes #N` in the PR body. But you are **not** obligated to build whatever is filed. When, after investigating, you judge that building it is not the best outcome, you have standing authority to **close** it (with a rationale) or **rescope** it — rather than forcing a low-value or wrong PR.

**When to close directly** (state the rationale in a comment FIRST, then close — no PR needed):
- **Obsolete** — the condition no longer exists (code/feature already gone; nothing to change).
- **Already covered** — a merged PR or another issue already delivers it (a genuine "no changes needed").
- **Low value vs. cost** — an extreme-edge or trivial follow-up whose cost dwarfs its return.
- **Wrong approach with no salvageable core** — the request bakes in an incorrect approach and there is nothing worth keeping (if there IS a salvageable core, rescope instead).

```bash
# Rationale comment FIRST (the breadcrumb), then close, then release the claim:
./.loom/scripts/post-comment.sh <number> --body "Closing as not planned: <specific rationale>. <evidence: already delivered by #<n> / condition gone as of <sha> / …>."
gh issue close <number> --reason "not planned"
gh issue edit <number> --remove-label "loom:building"
```

> **Under `/loom-sweep` orchestration**, prefer the `.no-changes-needed` marker (see "Signaling No Changes Needed" above) and let orchestration finalize the lifecycle — a Builder subagent closing the issue out from under the orchestrator can race it. Write the marker with your rationale and exit; the direct `gh issue close` path above is for **manual Builder runs** where you own the whole lifecycle.

**When to rescope** (the core is worth keeping, but not as filed):
- Correct the scope by editing the body / adding a comment, then implement the corrected scope in your PR.
- If the approved scope needs fresh curation, explain what must change and reset the issue to `loom:triage`, removing `loom:building`, `loom:issue` and any stale `loom:curated` in that transition. Release a manual lease. For a targeted step that returned the issue to triage, report `class=verdict reason=rescoped`. For genuinely independent work that merits children, follow the decomposition procedure in `builder-complexity.md`.

**Guardrails (safety — do NOT skip these):**
- **Always comment the rationale BEFORE closing.** A silent close destroys context and looks like an escape. `--reason "not planned"` marks it a judgment call, not a fix.
- **Never close an issue that encodes a still-pending human decision.** Route it using the rules below and explain the decision needed.
- Close only with evidence. An unresolved implementation follows [When You Can’t Determine Changes](#when-you-cant-determine-changes).
- **Never invent new labels.** Use only the existing label set.

#### Routing to a human

Park only for a PO-level decision or a human-hands step (#10001) — a failed
attempt or a hard bug is not one. The rule is
`.loom/docs/label-state-machine.md` → "Routing to a human": a ruling →
`loom-daemon operator-decision apply <number> --input d.json --remove-label
loom:building` (2-4 ranked options; adds `loom:operator`); a human's hands →
`loom:operator` + a comment naming the step (+ `Blocked by #N` if it waits
on something named); automation-resolvable waiting → `loom:blocked` with a
park record.

**Composes with the work-finder**: a **closed** issue leaves the queue automatically (the autonomous work-finder only polls *open* `loom:issue` items), so a well-reasoned close is not re-picked-up. A **rescoped** issue must have its labels reset so it is not re-dispatched in a loop with a stale scope.

---

## Fleet-Comms Etiquette (optional)

If the `safehouse_send` / `safehouse_read` MCP tools are present in this
session, post sparingly to the fleet room: one line on claim ("starting issue
#N: `<title>`"), one line on PR creation, and any *notable* mid-task finding
(surprising discovery, a concern worth human eyes) — not routine progress. A
genuine blocker gets `type: handoff`. If the MCP tools are absent, fall back to
`.loom/scripts/fleet-send.sh --task-id <repo>_<N> --type task --body "<line>"`,
which exits 0 silently when the room is unreachable. If neither resolves,
proceed exactly as above — this is normal, not an error. Full etiquette
(detection, threading, what NOT to do): `.loom/docs/fleet-comms.md`.
