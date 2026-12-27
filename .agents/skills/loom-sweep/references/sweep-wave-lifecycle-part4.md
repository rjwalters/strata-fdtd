<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/sweep-wave-lifecycle.md for skill loom-sweep.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 4 of 5** of [`sweep-wave-lifecycle.md`](./sweep-wave-lifecycle.md).

### Auto-stack detection and wave ordering (`--auto-stack`, #3759)

This section is the single home for the opt-in `--auto-stack` behavior. It is entered **only** when `AUTO_STACK=true` (Modes A/B). Absent the flag, none of this runs and the sweep is byte-for-byte unchanged. It **generalizes the single-value `--depends-on` / `worktree.sh --base` / auto-reconcile mechanics above (already shipped, #3729/#3747/#3752) from one global value to a per-issue dependency map** — it does **not** introduce any new worktree/PR/merge machinery. Mode C never runs this (no Builder phase to stack).

**1. Detection — authoritative body-text signal, same-candidate-set only.** During the Stage 0 candidate survey (which already reads each candidate's `title,labels,state` — auto-stack adds `body` to that same `gh issue view N --json` read, **no new API call**), grep each candidate's body for the dependency phrases. **Reuse the regex vocabulary from `../../loom-guide/SKILL.md` (`parse_dependencies`, the `(Blocked by|Depends on|Requires|\- \[ \])[*_:[:space:]]*(OWNER/REPO)?#[0-9]+` convention — #4508, #7973), restricted here to `Depends on` / `Requires` and local `#N` only (no `OWNER/REPO`):**

```bash
# Modeled on guide.md's parse_dependencies — restricted to the two declaration phrases.
# Deliberately EXCLUDES `Blocked by` (that phrase drives the distinct loom:blocked
# unblock machinery in guide.md / champion-reference.md and is NOT repurposed here)
# and EXCLUDES the `- [ ]` task-list form (not a stacking declaration).
# Two-stage (#4508): select matching lines, tolerant of markdown emphasis/colon
# before the first #N, then extract every #N on those lines.
# The sed stage between them is the #14732/#14750 parent-reference rule, identical
# to champion-common.md's extract_blocker_refs: a reference introduced by
# `Part of` (case-insensitive, optionally followed by the one bounded word `Epic`)
# names the issue's PARENT, not a stacking edge, and is masked before extraction —
# keys off the introducing phrase, never the number, and admits no wider word run.
echo "$BODY" | grep -E '(Depends on|Requires)[*_:[:space:]]*#[0-9]+' \
  | sed -E 's/[Pp][Aa][Rr][Tt] [Oo][Ff][*_:.[:space:]]*([Ee][Pp][Ii][Cc][*_:.[:space:]]*)?([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)?#[0-9]+/ /g' \
  | grep -oE '#[0-9]+' | tr -d '#' | sort -u
```

A matched `#A` becomes a **stacking edge only when `#A` is also a member of this sweep invocation's own deduplicated candidate list.** A `Depends on #A` naming an issue **outside** the candidate set is left completely untouched — it is not an edge, it does not stack, and it flows through the existing `loom:blocked` handling exactly as today (this feature never touches out-of-set references). This "same-candidate-set only" restriction is load-bearing: it is what keeps auto-stack scoped to one sweep's own resolved set and prevents it from silently reaching out to arbitrary external issues.

**2. Linear, single-parent edges only — no diamonds.** A candidate may declare at most **one** in-set parent, mirroring #3729's `Option<u32>` design (do **not** build a `Vec` of parents). If a body matches multiple in-set `#A` references, take the **first** and log a warning that only single-parent edges are honored (`WARNING: #<child> declares multiple in-set parents (#a, #b) — honoring #a only (single-parent edges)`). Diamonds / multi-parent stacks are structurally unrepresentable, consistent with #3729/#3747.

**3. Cycle guard — drop, never silently orient.** If the surviving edges form a cycle within the candidate set (e.g. `#128 Depends on #129` and `#129 Depends on #128`), **drop every edge in the cycle** and log a warning (`WARNING: dropped cyclic stacking edges among #128 #129 — building independently`), falling back to default (unstacked) behavior for those issues. Never silently pick a direction.

**4. Wave ordering — topological, parent at-or-before child.** After edges resolve, order candidates so **every parent lands in a wave at or before its child's wave** — a topological pass restricted to the linear-chain shape above (no general DAG solver). A parent/child pair **may** land in the *same* wave: in that case the child's Builder still branches off the parent's branch via `--base feature/issue-<parent>`, **not** off the shared pre-wave `main` snapshot its other wave-mates use. This ordering feeds the existing wave-partition pass (Stage 0 step 2 / the wave partition consumed by the Wave Lifecycle) — it reorders the candidate list, then the normal `--builders-per-wave` chunking applies.

**5. Per-issue `DEPENDS_ON[N]` map.** The detected edges populate a per-issue lookup `DEPENDS_ON[N] = <parent>`. This is the sole new data structure — it **generalizes** the pre-existing single global `DEPENDS_ON` value (from `--depends-on <parent>`) into a map keyed by child issue. Sourcing precedence: an explicit single-issue `--depends-on N` seeds `DEPENDS_ON[N]` and a detected auto-stack edge for `N` never overrides it; every other entry comes from detection. The **Builder-phase gate** and the **daemon-dispatch loop** consume `DEPENDS_ON[N]` (see those sections) — the underlying `worktree.sh N --base feature/issue-<parent>` and `gh pr create --base feature/issue-<parent>` mechanics are **not** touched, only how the per-issue parent value is sourced.

**6. Operator confirmation — reuse the existing gate.** When `--auto-stack` finds ≥1 edge, the "Detected stacking pairs" block (see the Stage 0 dry-run output spec) is printed as part of the same candidate-set display Mode B / `--dry-run` already show before awaiting confirmation. **Mode A** (explicit numeric list, today's no-prompt fast path) gains a confirmation prompt **only when `--auto-stack` actually found ≥1 edge** — a zero-edge `--auto-stack` run on Mode A stays prompt-free (identical to the flag being absent). Declining exits cleanly, matching every other gate in this skill. Mode B already prompts, so this adds only the stacking block to its existing display. **`--yes` bypasses the wait, not the print**: when this Mode A prompt would otherwise fire (≥1 edge found), `--yes` still prints the "Detected stacking pairs" block but proceeds without waiting for input — see "`--yes` (non-interactive confirmation)" in `sweep-arguments.md`. A zero-edge run is already prompt-free, so `--yes` changes nothing there.

**Explicitly out of scope for v1** (do not attempt here): file-overlap-heuristic auto-detection (#3729 rejected file paths as a topology signal — the reactive #3647 in-wave overlap-and-revalidate gate stays the backstop for *accidental* same-file collisions this feature doesn't stack); diamonds / multi-parent stacks; cross-`/loom-sweep` coordination (two independently-running sweeps stacking each other's candidates is #3768's scope — this feature only ever stacks within one sweep invocation's own resolved candidate set); `Part of #A` / `Blocked by #A` timeline cross-reference detection; and any change to `merge-pr.sh` / `reconcile-stack.sh` / `worktree.sh` (reconciliation is reused unchanged).

### Out-of-set dependency detect-and-warn (v2 item 4, #3747)

This is the **safe** half of broad dependency-awareness: the *detection* of dependency references that point **outside** the sweep's resolved candidate set, **without** the unsafe auto-expansion `--auto-stack`'s "same-candidate-set only" restriction (above) deliberately forbids. It runs **unconditionally** in Modes A and B (there is no flag to enable it — an out-of-set dependency is always worth surfacing), and it **never modifies the candidate set**. Where `--auto-stack` acts on **in-set** `Depends on`/`Requires` edges (to *stack* them), this pass warns on **out-of-set** `Depends on`/`Requires`/`Part of` references (to *surface* them). Mode C never runs it (no Builder phase / candidate issues to stack).

**Mechanism.** During candidate-set resolution, for each resolved candidate issue, scan its `body` for dependency references and warn on any that would build against a base the sweep isn't producing:

```bash
# Reuses guide.md's parse_dependencies vocabulary (the same convention #3759's
# --auto-stack derives from), restricted to the three DECLARATION phrases:
./.loom/scripts/warn-out-of-set-deps.sh \
    --candidates "<resolved candidate issue numbers>" \
    --depends-on "<operator --depends-on values, if any>"
```

- **Parser reuse (not a second parser).** `warn-out-of-set-deps.sh` REUSES the exact `(Depends on|Requires|Part of)[*_:[:space:]]*#[0-9]+` vocabulary (tolerant of markdown emphasis/colon before `#N`, #4508) — a restriction of guide.md's `parse_dependencies` — rather than introducing a divergent parser. It EXCLUDES `Blocked by` (that phrase drives the distinct `loom:blocked` unblock machinery), exactly as `--auto-stack` does.
- **Warn condition.** For each referenced `#A` that is **open** AND **not** a member of this sweep's resolved candidate set AND **not** already covered by an operator `--depends-on`, emit a clear advisory warning, e.g.:
  `warning: issue #B declares "Depends on #A", but #A is not in this sweep's candidate set — pass --depends-on <A> or include #A to stack them; otherwise #B may build against a stale base.`
- **No auto-expansion — the load-bearing safety property stays intact.** The candidate set is **never** auto-grown to include `#A`; the tool never probes/expands to external issues beyond the single openness check on a referenced number. This is detection + advisory *only* — the inverse (auto-adding un-named external issues) was **rejected** (operator, 2026-07-23) precisely because it would break the same-set guarantee.
- **Non-blocking.** The warning never stops the sweep — the helper always exits `0`. In Mode A's no-prompt fast path the warnings go to **stderr/log** (never a prompt); in interactive/Mode B contexts they may also appear alongside the candidate-set preview before the confirmation gate.
- **Silent cases (no warning).** An **in-set** reference (that is `--auto-stack`'s domain), a reference already covered by an operator **`--depends-on`**, a **closed** dependency (nothing stale to build on), and a self-reference all produce **no** warning.
- **Dedup.** At most **one** warning per `(candidate, dependency)` pair, even if the body names the same dependency via multiple phrases.

The helper is covered by `defaults/scripts/tests/test-warn-out-of-set-deps.sh` (out-of-set open → warns; in-set → silent; `--depends-on`-covered → silent; closed → silent; dedup; non-blocking exit 0).

### 5. Judge phase (sequential per PR within the wave)

For each PR in the wave (including PRs whose Builder just ran *and* PRs routed in via a `builder-done` checkpoint), in the order the builders completed (or any deterministic order — wave-internal ordering is not load-bearing), run the Judge phase sequentially. **"Sequentially" means await each Judge's completion explicitly** (a bounded, non-blocking `TaskOutput` poll — see the context-safe recipe, #6168) — and, when Judge requests changes, await the inline Doctor→Judge cycle (step 6) — before dispatching the next PR's Judge. The harness may launch each Judge/Doctor Task async regardless of `run_in_background: false`, so this per-PR ordering is enforced by an explicit await, never by a dispatch flag (see "Subagent dispatch is async-only", #3822):

```
WAVE_MERGED_FILES = {}                          # union of changed paths merged so far this wave (#3647)
for pr in wave_prs:
    judge(pr)                                   # may approve or request changes — against the PR's own pre-wave base
    if changes_requested:
        doctor(pr)                              # Doctor->Judge cycle(s), up to the cap (see step 6)
    if still_approved:
        revalidate_if_overlaps(pr, WAVE_MERGED_FILES)   # step 7 gate — re-judge / Doctor if pr shares a file with an already-merged sibling
        merge(pr)                               # step 7
        WAVE_MERGED_FILES |= changed_files(pr)  # feed the next PR's overlap probe
post_wave_integration_gate()                    # step 8 — buildGate-against-main backstop for cross-file coupling
```

`WAVE_MERGED_FILES` is the load-bearing state for the intra-wave collision guard (#3647): it accumulates the changed-file paths of every PR already merged **in this wave**, so the step 7 gate can tell whether the next PR overlaps a sibling that has already landed. Seed it empty at the start of each wave (it does **not** carry across waves — each wave rebases onto a settled `main`).

**Checkpoint skip.** For each PR:
- If `CHECKPOINT_PHASE == "judge-done"`, Judge approved in a prior run, but a head pushed since is unreviewed (#11384). No `loom:pr` → checkpoint and forge diverged: log a warning, re-run Judge. Else skip Judge, run `./.loom/scripts/verdict-staleness-guard.sh <PR> --clear`, and route by exit as Mode C's C1c table: `0` (FRESH) → Merge (step 7); `12` (STALE, re-queued) → re-run Judge; `11` (UNVERIFIABLE) or other → do not merge, log, keep the checkpoint.
- If `CHECKPOINT_PHASE == "doctor-done"`, Doctor has already run (a feedback fix, or a rebase pass). **Re-run the Judge phase** for this PR — Judge has not yet evaluated the post-doctor diff in the current sweep run.
- If `CHECKPOINT_PHASE == "judge-rejected"`, an earlier sweep run's Judge already completed and requested changes on this PR — the sweep was killed before the inline Doctor cycle finished. **Do NOT re-run the initial Judge pass.** Route directly to the Doctor phase (step 6) for this PR. **Forge/checkpoint divergence guard:** before trusting this checkpoint, verify the PR still carries `loom:changes-requested`:
  ```bash
  # Plain `gh` — NOT "$GH_READ": this recheck exists precisely to detect that a
  # concurrent process moved the PR on, which a cached label set would hide.
  gh pr view <PR> --json labels --jq '[.labels[].name] | contains(["loom:changes-requested"])'
  ```
  If it does not (a concurrent process merged, re-judged, or moved the PR on), the checkpoint and forge state have diverged — log a warning and run Judge normally.
- Otherwise (`builder-done`, or no checkpoint yet because Builder just ran in this wave), run Judge normally.

- Load and follow the instructions in `../../loom-judge/SKILL.md` for the PR.
- **In-session Judge dispatch (#13222):** do not hand the Judge the orchestrator's run id as `LOOM_SWEEP_ID` — the gate reads the review start from a `step-judge-<pr>-<epoch>` id or the PR judge lease, and a run id that predates the Curator's body edit makes `post-verdict.sh` refuse every approval (exit 7). Brief the Judge to run `loom-daemon lease pr claim <pr> --role judge --watch-pid "${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}"` (and `release`) with that same `--watch-pid` value on every call (#13264): without it the claim records `pr-lease-unknown` and `post-verdict.sh` refuses the approval as a peer's lease (exit 10).
- The judge uses `gh pr comment` (NOT `gh pr review --approve`) because GitHub's self-review API restriction applies — see `judge.md` for the full explanation.
- Like the Builder above, the Judge **defaults to a verdict comment** for non-blocking findings, and files an issue via `./.loom/scripts/create-issue.sh --label loom:triage` only for a reproduced out-of-scope defect with user-visible harm — see [Handling Minor Concerns](../../loom-judge/references/judge-evaluation.md#handling-minor-concerns). The sweep orchestrator does not suppress that filing, and does not lower its bar in the brief either (no "file at least/at most one follow-up" quota, #16379). Ask the Judge to name every issue it filed (`Filed: #M`) in its final message so the `FILED_THIS_RUN` list can attribute it.
- **If a previous Judge attempt for this PR died mid-flight without writing a fresh checkpoint** (rate limit, crash), re-verify forge state and complete only the missing steps before re-dispatching — see "Mid-phase-death recovery" above.
- Expected exit states per PR:
  - **Approve** → PR labeled `loom:pr`. Write the `judge-done` checkpoint for this issue (carrying the PR number), then continue to Merge (step 7) for this PR, then advance to the next PR in the wave.
    ```bash
    # Append --model <resolved> when you passed a model param to the judge subagent (#3482).
    ./.loom/scripts/sweep-checkpoint.sh write N judge-done --task-id "$RUN_ID" --pr-number <PR>
    ```
  - **Request changes** → PR labeled `loom:changes-requested`. Write the `judge-rejected` checkpoint for this issue **before** continuing to Doctor, so a resume after a kill re-enters the Doctor phase directly instead of repeating this Judge pass:
    ```bash
    ./.loom/scripts/sweep-checkpoint.sh write N judge-rejected --task-id "$RUN_ID" --pr-number <PR>
    ```
    Continue to Doctor (step 6) **inline for this PR**, then re-judge, then merge or block. Do **not** write a `judge-done` checkpoint here — the PR is not yet approved. (Re-rejections after a Doctor cycle also write `judge-rejected` — with an `--attempt` — under the multi-cycle rules in step 6; the terminal rejection that exhausts the cap does not get a `judge-rejected` write. See step 6's "Doctor-cycle cap" bullets.)

**Why sequential?** Parallel Judges add coordination cost without clear benefit.

### 6. Doctor phase (inline per PR, only if Judge requested changes)

If Judge requests changes on PR `#X` mid-wave, **or `CHECKPOINT_PHASE == "judge-rejected"` resumed a Judge rejection that already completed in a prior sweep run** (see step 5's checkpoint skip — do NOT dispatch another initial Judge for `#X` in this case), run inline Doctor→Judge cycles for `#X` — **up to `sweep.max_doctor_cycles`** (default 1; see "Doctor-cycle cap" in the Execution Model) — before moving to the next PR's Judge:

- Load and follow the instructions in `../../loom-doctor/SKILL.md` for PR `#X`.
- **In-session sweep (#13222):** before the first Doctor dispatch for `#X`, release the closing issue's lease (`loom-daemon lease release N`) — the Builder has opened the PR, and a live `loom:lease` on the closing issue otherwise makes the Doctor stand down with `PEER_ACTIVE`. Dispatch the Doctor with `LOOM_DOCTOR_PUSH_WINDOW_MINUTES=0`: every role pushes as the operator's one GitHub login, so the Builder's own recent push would otherwise count as another actor (15-minute wait).
- **If a previous Doctor attempt for `#X` died mid-flight without writing a fresh `doctor-done` checkpoint** (rate limit, crash), re-verify forge state (pushed commit? already re-labeled `loom:review-requested`?) and complete only the missing steps rather than dispatching a fresh Doctor that would duplicate the pushed fix — see "Mid-phase-death recovery" above.
- **Model escalation (#3481)**: this Doctor is dispatched because of a Judge rejection, so resolve its model per "Model escalation on Judge rejection" in the Execution Model — pass `ladder[min(attempt - 1, len - 1)]` from `sweep.escalation` (cycle 1 → `ladder[1]`) via the Task tool's `model` parameter, **unless** a tier-1/tier-2 pin applies (pins win) or escalation is disabled (`[]`/`false`). Run a pinned ID through `resolve-model.sh --task-alias` (#4282). **A Doctor dispatched from a resumed `judge-rejected` checkpoint resolves this identically** — read `attempt` from the checkpoint (`sweep-checkpoint.sh attempt N`); an absent `attempt` field means this is the first cycle, equivalent to attempt 2 (same convention as every other checkpoint reader in this doc).
- Include this attended Doctor Task's literal co-author line from “Commit attribution for attended Builder and Doctor Tasks” in the Execution Model.
- **GLM Doctor rejections (#11359)**: when a GLM tap can serve Doctor, run the record/route steps of `sweep-doctor-glm-escalation.md` (`sweep-checkpoint.sh doctor-*`) around each Doctor; `route=claude` replaces the role preference for that dispatch only, and K never extends the cap.
- Doctor addresses the judge's feedback, commits the fixes, and pushes.
- **On successful Doctor completion**, write the `doctor-done` checkpoint for the issue (carrying the PR number, the attempt counter, and the model the Doctor actually ran on — escalated or pinned, #3482) **before** re-invoking Judge:
  ```bash
  # <attempt>: unchanged for a rebase pass (Execution Model); else cycle index + 1 (2, 3, ...).
  ./.loom/scripts/sweep-checkpoint.sh write N doctor-done --task-id "$RUN_ID" --pr-number <PR> --attempt <attempt> --model <doctor-model>
  ```
  So a kill between Doctor and the follow-up Judge resumes at Judge (step 5), not the Doctor work.
- On completion, re-label the PR from `loom:changes-requested` back to `loom:review-requested` and **re-run the Judge phase** (step 5) for this PR.
- **Cap: up to `sweep.max_doctor_cycles` Doctor→Judge cycles per PR (default 1).** If Judge still requests changes after the configured number of Doctor passes, park it (`loom-daemon park-record apply --pr <P> --reason "doctor cycle exhausted" --by sweep`, and a comment opening `<!-- loom:doctor-cycle-cap -->`, #11861) (`PR #X blocked: doctor cycle exhausted after <k> Doctor→Judge round(s); human attention required`), log it, and move to the next PR (never block the wave on it). **Do NOT write a `judge-rejected` checkpoint for this terminal rejection** — leave the last checkpoint (`doctor-done`) as-is (the PR leaves this run); the reaper honors that PR-side block and skips its #4256 resume dispatch (#8689), and stale-checkpoint cleanup handles it once the PR is closed or reconciled.
- **Re-rejection under the cap (multi-cycle, #4185).** If Judge requests changes again and the cap has **not** yet been reached (`sweep.max_doctor_cycles > 1`, or the distinct-defect grace cycle below is granted), write `judge-rejected` for this issue **before** dispatching the next Doctor cycle — same as the initial rejection in step 5, but this time carry `--attempt` matching the value the **next** `doctor-done` write will use, so a kill-and-resume re-enters the correct escalation cycle and the cap survives the kill:
  ```bash
  ./.loom/scripts/sweep-checkpoint.sh write N judge-rejected --task-id "$RUN_ID" --pr-number <PR> --attempt <next-attempt>
  ```
- **Distinct-defect exception (default cap only).** When `max_doctor_cycles` is at its default of 1 and the second Judge rejection is a demonstrably distinct defect from the first (forward progress, not the same disagreement re-litigated), you MAY grant **exactly one** additional bounded Doctor→Judge cycle before blocking — single-use per PR, never composing with an operator-raised cap. Emit the required log line naming the distinction (`PR #X: granted one extra Doctor cycle — second rejection is a distinct defect (<short reason>)`). If granted, this is a "re-rejection under the cap" per the bullet above — write `judge-rejected` with the matching `--attempt` before the grace cycle. Same-defect or ambiguous rejections block at once (no grace, no `judge-rejected` write); see "Doctor-cycle cap".

The Doctor cycle for `#X` does **not** block other PRs — but because Judge runs sequentially per-PR within the wave, the next PR's Judge waits for `#X`'s Doctor→Judge cycle to settle before it starts. "Waits for … to settle" means **explicitly await the Doctor Task, then the re-run Judge** — the same bounded `TaskOutput` await as step 5 (#6168, #3822), never a dispatch flag.

### 7. Merge (per PR)

**Intra-wave overlap revalidation — run this BEFORE the merge below (#3647).** Every builder in this wave branched off the *same pre-wave `main`* (step 0's snapshot), and Judge (step 5) validated each PR against that shared base — never against the `main` that a *sibling* PR in the same wave just produced. So two PRs that both touch the same file can each pass independently and then break `main` once both land — a *semantic* merge conflict git reports as clean. As the Execution Model's base-branch-only callout states, GitHub's `mergeable`/`mergeStateStatus` compares each PR against the base branch alone and is **not** a sibling-PR conflict check, and the repo's branch ruleset gives **no** server-side protection here either: it has no "require branches up to date" rule, and `merge-pr.sh --auto` settles the checks that ran on the PR's own head — none of which was re-run against the new base. This gate is the **reactive** backstop for overlap the **proactive** partitioner ("Overlap-aware wave partitioning", #4161) could not separate into different waves; the step 8 integration gate closes the cross-file case this probe cannot see.

Before calling `merge-pr.sh` for PR `#X`:

1. **Cheap read-only overlap probe — a failed read is "unknown", never "disjoint" (#6390).** Fetch `#X`'s changed-file set and compare it against `WAVE_MERGED_FILES` (the union of paths already merged in this wave — see the step 5 loop), capturing the call's own success/failure explicitly rather than trusting an empty result:
   ```bash
   # Plain `gh` — NOT "$GH_READ". Everything from here to the merge call is
   # merge-gating: the last read before an irreversible action must observe
   # current state unconditionally (#4667).
   PROBE_FILES="$(gh pr view X --json files -q '.files[].path')"
   PROBE_RC=$?
   ```
   - **`PROBE_RC == 0`** (the read itself succeeded — regardless of how many lines came back) is the only case where `$PROBE_FILES` is authoritative:
     - **Disjoint** (no path in `$PROBE_FILES` shared with `WAVE_MERGED_FILES` — this includes a genuinely empty `$PROBE_FILES`, e.g. a real 0-file-diff PR) → **keep the fast path**: fall straight through to the merge below. Two PRs touching disjoint files are safe, so no revalidation latency is added — the common case. *(Caveat: file-path granularity cannot see cross-file semantic coupling — e.g. a `to_dict()` in a source file vs. an exact-dict assertion in a test file, which are disjoint paths. That class is the step 8 integration gate's job, not this probe's.)*
     - **Any shared path** → enter the revalidation path (step 2) before merging.
   - **`PROBE_RC != 0`** (the read failed — e.g. a 503/404/timeout during a forge outage or other transient failure) → the file list is **unknown**, not disjoint. An empty or missing `$PROBE_FILES` produced by a failed call carries no evidence either way — do **not** fast-path on it. Fall back to deriving `#X`'s changed-file set locally, scoped to `#X`'s own base/head (never a hardcoded ref — `<base>` is the default branch, or `feature/issue-<parent>` when `#X`'s issue is stacked per `DEPENDS_ON[N]`, and `N` is `#X`'s corresponding issue number):
     ```bash
     git fetch origin feature/issue-N
     git diff --name-only origin/<base>...origin/feature/issue-N
     ```
     Treat this fallback's output exactly like a successful `gh` read (disjoint → fast path, shared path → step 2). **If the fallback also fails** (no local access to `origin`, unresolvable ref, etc.), the overlap status is genuinely unknown — never guess disjoint. Default to treating `#X` as overlapping and enter the revalidation path (step 2), which is always safe (merely slower) even if the PRs did not overlap.
2. **Revalidate `#X` against the freshly-merged `main`.** Update `#X`'s branch onto the current `main` so it actually contains the already-merged sibling's changes:
   ```bash
   gh pr update-branch X    # or the forge equivalent (forge_update_branch)
   ```
   Re-check `mergeStateStatus` (`gh pr view X --json mergeStateStatus`) and route:
   - **`DIRTY`** (the merge introduced a textual conflict) → `#X` is approved with no rejection outstanding, so this is a **rebase pass**, not a step 6 cycle: Doctor rebases onto the updated `main`, then re-Judge, then merge. It draws on the **rebase budget** (3 per PR per run), never on `sweep.max_doctor_cycles` — "Doctor-cycle cap" in the Execution Model owns the procedure, the park reason once that budget is spent, and the rule that a re-Judge rejection is an ordinary step 6 cycle.
   - **Clean, but the branch was updated** → the update pulled the sibling's changes into `#X`'s branch, so **re-run the Judge phase (step 5) against the integrated branch** before merging — its build/tests catch a *same-file* semantic break the pre-wave Judge could not. If the integrated build/tests fail → route to Doctor (or, if `#X`'s Doctor-cycle budget is spent, park `#X` as below, surface it, and do **not** merge a known-red change).
   - **A real break Doctor cannot clear in one cycle** → park `#X` (`loom-daemon park-record apply --pr <X> --reason "<why>" --by sweep`), log the reason, skip its merge, and continue with the rest of the wave (do not block the whole wave on it). Consistent with the step 6 cap.

Overlapping PRs in a wave are thus **serialized-with-revalidation**; disjoint PRs keep the parallel fast path. Under `--dry-run` nothing here runs — the plan may simply note the serialization.

Use the merge script (CLAUDE.md "Merging PRs" mandate — never `gh pr merge`):

```bash
./.loom/scripts/merge-pr.sh <PR_NUMBER> --auto
```

That call waits on no checks (#12063), so the default Bash-tool timeout suffices. Why no `CHAMPION-MERGE-OUTCOME` sentinel (#9096): exit codes (workspace `.loom/docs/merge-pr-exit-code-exceptions.md`).

It merges via the forge API and cleans the worktree. `--auto` waits for the head's check-runs to settle, re-validates `loom:pr` and the head SHA, then merges **in this process** — never via the server-side queue, which re-reads neither once armed (#8410). An already-settled head merges at once, so `--auto` is always safe to pass (#3820).

**If a previous Merge attempt for this PR died mid-flight without deleting the checkpoint** (rate limit, crash between `merge-pr.sh` success and the delete call), re-verify forge state first: if the PR is already **merged**, just delete the stale checkpoint — do **not** re-run the merge. See "Mid-phase-death recovery" above.

**On successful merge** (script returns 0), add `#X`'s changed-file paths to `WAVE_MERGED_FILES` (so the next PR's overlap probe sees them), then delete the issue's sweep checkpoint:
```bash
./.loom/scripts/sweep-checkpoint.sh delete N
```

This is the terminal state. The checkpoint must go, so a later `/loom-sweep` of the same issue cannot take a stale `merge-done` short-circuit. Step 1's stale-checkpoint cleanup is the backstop if this delete is missed: the next sweep touching the issue detects the closed-issue + checkpoint mismatch and removes it.

**Approved but conflicting (#9265).** If `merge-pr.sh` refuses an approved `#X` for merge conflicts and `gh pr view X --json mergeable` confirms `CONFLICTING` (`main` moved outside this wave), do not consult the Doctor-cycle cap: take the `DIRTY` route above — rebase pass → re-Judge → merge.

**Exits 3-7 are re-queues, not failures** (nothing merged; 7 = `LOOM-SEQUENCED-HOLD`; table: "exit codes" above): keep the checkpoint, log "not merged this pass", no diagnosis. After 3/4 (head moved) step 5's `judge-done` guard re-Judges.

If `merge-pr.sh` fails otherwise (e.g. a required check failed), do **not** delete the checkpoint — leave it at `judge-done` so the next sweep retries the merge from a clean state. **Before logging why it failed, classify the failure text through "Forge write failure diagnosis (#6425)"** (Mode B, above) — a forge 5xx/outage signature or an unconfirmed permission-scope 403 must be logged as forge-transient / "will retry", never as a "needs operator attention" credential diagnosis without the positive-evidence check.

### 8. Wave settled → post-wave integration gate → advance to next wave

Once every PR in the wave has reached a terminal state (merged, blocked, or builder-failed), run the integration gate below **before** starting the next wave's builders.

**Post-wave integration gate (#3647).** The step 7 overlap probe is file-path-granular: it catches two PRs that edit the **same** file, but it **cannot** see cross-file semantic coupling. That is exactly the shape of the #3647 incident — PR A changed a `to_dict()` in a *source* file and PR B added an exact-dict assertion in a *test* file. Their changed-file sets are **disjoint**, so step 7 took the fast path for both, yet `main` went red once both landed. File-path overlap alone therefore cannot protect the original incident; this gate is the load-bearing backstop for it:

- **If a build/test command is configured** (`buildGate.command`, honoring `buildGate.enabled`, in `.loom/config.json`), run its fast tier (`buildGate.fastCommand`, else `LOOM_BUILD_GATE_TIER=fast <command>`; never the full suite, #11690) on the refreshed post-wave `main`. On failure, **halt the sweep**: do not start the next wave, log the failing command and its output, and surface the red `main` (e.g. leave a clear error in the summary and/or open a recovery issue — a red `main` is a real defect, so that issue clears the filing bar; if you open one, append `orchestrator=#M` to `FILED_THIS_RUN`, and do not sweep it in this run). A red `main` must stop the run rather than compound across subsequent waves.
- **If no such command is configured**, the step 7 overlap revalidation is the only intra-wave protection — same-file collisions are caught, but cross-file semantic coupling (source-vs-test) is **not**. Log a one-line advisory recommending a `buildGate.command` for waves that cluster on one subsystem, and — per the issue's mitigation #3 — prefer placing issues likely to touch a shared serialization/schema surface in **separate size-1 waves** rather than parallelizing them.

Under `--dry-run` the gate does not run (no checkout, no command execution); the plan may note that a post-wave integration check would run if `buildGate.command` is configured.

Once the gate has passed (or is not configured), refresh this run's registry heartbeat (Step 0a's "Heartbeat refresh, at each wave boundary" — `./.loom/scripts/sweep-run-registry.sh heartbeat "$RUN_ID"`, best-effort, non-fatal) and advance to the next wave — or, when no candidates remain, to **step 8b**. Do not start the next wave's builders until the current wave's PRs are all settled and the integration gate (if configured) is green.

**Advance only within the frozen candidate list (#16379).** The next wave is the next chunk of the list resolved at the confirmation gate — never re-run candidate discovery between waves (`gh issue list` / the REST fallback / the `all` query), and never append an issue this run created: a Judge or Builder follow-up, a Curator's decomposition child, a park record's blocker, or the recovery issue the integration gate just opened. Each of those waits for the next sweep; an operator who wants one swept now names it by number, interactively ("Frozen candidate set" in [`sweep-arguments.md`](./sweep-arguments.md)). Step 8a below only ever *drops or reroutes* what is already in the plan, so it cannot pull one in either.
