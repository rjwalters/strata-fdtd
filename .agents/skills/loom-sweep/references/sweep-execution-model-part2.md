<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/sweep-execution-model.md for skill loom-sweep.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 2 of 2** of [`sweep-execution-model.md`](./sweep-execution-model.md).

### Credit-exhaustion fallback — one rung down, any rung (issue #5687)

**The signature.** `You're out of usage credits` — which `classify_error` (`.loom/scripts/lib/classify-error.sh`) reports as **`MODEL_CREDITS_EXHAUSTED`**, a category of its own. Credits are scoped to a **model tier**, so this is *not* the account dying: the same account, on a cheaper model, is still fully usable. Observed 2026-08-08 on a wave-width-6 `/loom-sweep all` run: all six wave builders, on the session-default model, died within minutes of each other when that tier's credits ran out.

**Why this is not `TOKEN_EXPIRED` / `TOKEN_EXHAUSTED`.** Those name the *account credential* dying (weekly/session/plan limit, expired OAuth token); the only remedy is rotating to a different token in the pool. Credit exhaustion is one axis narrower, and the difference is decisive **on the in-session path specifically**: Task-tool subagents share the orchestrator's own credential and have **no token pool to rotate through** — but their `model` parameter is chosen fresh at every dispatch. The remedy that exists here (drop a model rung) and the one that does not (rotate the account) are exactly inverted relative to the wrapper/daemon path, so the two classes must not be conflated. (A forge GraphQL rate limit is a *third* axis — neither of these; see "Mid-phase-death recovery".)

**The response — same attempt, one rung down, no Doctor cycle consumed.** Structurally identical to the `MODEL_REFUSAL` handling above, keyed on a different signature and **not restricted to the `fable` rung**:

1. Resolve the cheaper rung **by command, not by judgement**:

   ```bash
   NEXT_MODEL="$(./.loom/scripts/resolve-model.sh "$CURRENT_MODEL" --downgrade)"   # opus -> sonnet
   ```

   `--downgrade` steps one rung down the Task-tool cost ladder `fable → opus → sonnet → haiku`, accepts a bare alias, a pinned ID, or an `@effort` form, and always emits a **Task-passable alias** — so it subsumes the `--task-alias` degradation and no second pass is needed. Its `fable → opus` hop is deliberately the same hop the refusal fallback above hard-codes. **Exit 3** ⇒ no cheaper rung; see terminal behavior below.
2. **Re-dispatch the same phase for the same issue at `$NEXT_MODEL`** — same attempt, same worktree, same claim, same wave. For a Builder this is exactly the "resume from builder start" path the Builder scope limit already prescribes (`worktree.sh` is idempotent, and the resumed builder decides for itself whether to commit, amend, or discard the partial diff its predecessor left).
3. **Do not consume a Doctor cycle and do not advance the `attempt` counter.** Credit exhaustion is an *availability* fault, not a quality signal: it must not eat the `max_doctor_cycles` budget, and it must never trigger the *upward* escalation ladder, which is reserved for real Judge rejections.
4. **Log the substitution loudly**, matching the refusal-fallback / Task-degradation log conventions:
   `credit exhaustion: issue #N builder killed (MODEL_CREDITS_EXHAUSTED) — re-dispatching same attempt at 'sonnet' (was 'opus'); no Doctor cycle consumed`

**Recover the whole wave, not one subagent.** Credit exhaustion is **correlated across a wave by construction** — every builder in a wave shares one account and, absent a per-issue operator pin or experiment arm, one model. N simultaneous deaths is the *expected* observation, not a coincidence. So:

- Re-dispatch **every** affected member of the wave at its downgraded model **in a single tool-call block**, exactly as the wave was originally dispatched. Do not serialize the recovery — that turns one wave-width-6 outage into six sequential retries.
- Downgrade **per subagent, from that subagent's own resolved model**. A builder on `opus` and one on `haiku` are not on the same rung; never pick one replacement model for the whole wave.
- Never re-dispatch a phase that already wrote a checkpoint, and never re-dispatch a member that exited cleanly.

**Terminal behavior — when there is no rung below.** If `resolve-model.sh --downgrade` exits 3 (the phase was already at `haiku`, or the model is not Claude-family), **stop downgrading**: there is no cheaper tier, and retrying the same one dies the same way. Fall through to the "Mid-phase-death recovery" procedure below — re-verify forge state, complete only the missing steps — and if the phase still cannot be completed, record the issue as `rate-limited (unresumable: <phase> MODEL_CREDITS_EXHAUSTED mid-phase, no cheaper model rung available)` and advance. **One rung per kill, never a blind loop**: if the re-dispatch at the cheaper rung dies with the same signature, downgrade once more *from that rung*. The ladder terminates at `haiku`; never re-dispatch the same phase at the same model on this signature.

**What this does not change.**

- **The No-Fable-Judge invariant holds trivially** — the ladder only descends, so a downgrade can never land on `fable`.
- **The daemon / process-spawn path rotates, it does not downgrade.** With no per-dispatch model knob, `claude-wrapper.sh` answers `MODEL_CREDITS_EXHAUSTED` by rotating the account. #8058 changed the mark's *scope*, not the remedy: it names the model class in flight, and `tokens select --model` skips only that class, so an Opus ceiling no longer starves Sonnet. Class-less marks still block the account; `loom-daemon health`/`status` break the healthy count down per class. See `defaults/docs/token-pool.md`.

### Spend-limit fallback — session-default first, any rung (issue #6518)

**The signature.** `"You've hit your monthly spend limit"` / `"hit your ... spend limit"` — the exact wording observed 2026-08-19 killing an in-session `model: opus` Builder mid-turn ("Agent terminated early due to an API error: You've hit your monthly spend limit · raise it at claude.ai/settings/usage"). `classify_error` (`.loom/scripts/lib/classify-error.sh`) already reports this as **`TOKEN_EXHAUSTED`** (added by issue #5631) — that classification is correct and unchanged for the **subprocess / daemon path**: `claude-wrapper.sh`'s `is_account_exhaustion` already rotates to a different pooled account on it, same as any other `TOKEN_EXHAUSTED`. Nothing in this section touches that path.

The gap is the same one #5687 (`MODEL_CREDITS_EXHAUSTED`) closed for credit exhaustion: **on the in-session Task-tool dispatch path there is no subprocess, so `classify_error` never runs at all.** The orchestrator must pattern-match the raw Task-tool failure text itself, exactly as it does for the credit-exhaustion signature. `SPEND_LIMIT` is purely **this orchestrator's own reason-prefix label** for the phrase — not a `classify_error()` return value; the classifier still reports `TOKEN_EXHAUSTED` for this text everywhere it runs.

**Why the remedy differs from the credit-exhaustion fallback above.** `MODEL_CREDITS_EXHAUSTED` is *definitionally* scoped to one model tier — "You're out of usage credits" always means the same account is fine on a cheaper model, so walking `resolve-model.sh --downgrade` is always a safe first move. A monthly **spend** limit is not definitionally scoped that way: it reads like a dollar cap on the whole account, which a cheaper model would also eventually hit, not a per-tier ceiling. The 2026-08-19 incident is consistent with *either* reading (the killed dispatch carried an explicit `model: opus` override; a bare re-dispatch with no `model` param — inheriting the session default — succeeded), so **do not assume the per-tier reading and jump straight to a cost-ladder walk.** Apply the remedy the incident validated, and let the account-wide case reveal itself:

1. **If the killed dispatch carried an explicit `model` param** (a role `suggestedModel`, a `sweep.escalation` rung, or any other override above session default): **re-dispatch the exact same attempt with the `model` param OMITTED entirely** — not a rung-down alias, the parameter itself absent, so the subagent inherits the parent session's own model. This is the remedy the incident observed working, and it assumes neither reading of the limit.
2. **If that session-default re-dispatch also dies with the same `"spend limit"` signature — or the killed dispatch had no explicit `model` param to omit in the first place (it was already running at session default)** — this is decisive evidence of the **account-wide** reading: there is no `model` left to change. **Stop substituting models.** Fall straight through to the ordinary "Mid-phase-death recovery" procedure below (re-verify forge state, complete only the missing steps), and if the phase still cannot be completed, record the issue as `rate-limited (unresumable: <phase> SPEND_LIMIT mid-phase, no session-default fallback available)` and advance.
3. **Same attempt, no Doctor cycle consumed, at any rung** — identical to the credit-exhaustion and refusal fallbacks: the `attempt` counter is unchanged, and this never triggers the *upward* escalation ladder (reserved for real Judge rejections). Applies whether the killed dispatch was a first-attempt role resolution or a `sweep.escalation`-ladder rung — a rejection-triggered Doctor escalated onto a spend-limited rung gets the same omit-the-model-param treatment before its cycle is considered consumed.
4. **Log the substitution loudly**, matching the existing conventions: `spend limit: issue #N builder killed (SPEND_LIMIT) — re-dispatching same attempt with model param omitted (was 'opus'); no Doctor cycle consumed`.

**Recover the whole wave, not one subagent.** Like credit exhaustion, a spend-limit kill can plausibly correlate across a wave (shared account); apply the same "re-dispatch every affected member in one tool-call block, never serialize" discipline as "Credit-exhaustion fallback" above.

**What this does not change.**

- **The No-Fable-Judge invariant holds trivially** — omitting a `model` param can never resolve to `fable`.
- **The daemon / process-spawn path keeps its own remedy**, same as `MODEL_CREDITS_EXHAUSTED` — `claude-wrapper.sh` already treats this signature as `TOKEN_EXHAUSTED` (rotate the account, mark it exhausted) via the existing #5631 pattern. One daemon-side **attribution** bug was fixed alongside this section: the reaper's crash-signature table (`loom-daemon/src/sweep_registry/crash_signals.rs::exhaustion_signatures`) still carried the pre-#5631 fixed alternation, so a spend-capped detached child matched **no** signature and the reaper charged the **issue's** insta-crash quarantine tally instead of marking the account (the backwards attribution #4501 fixed for the per-model ceiling). It is now in lockstep with the shell classifier. The account pool's *treatment* is unchanged (`rate-limited`, transient exhaustion).
- **No new `classify-error.sh` category.** Unlike `MODEL_REFUSAL`/`MODEL_CREDITS_EXHAUSTED`, this section does not need one: the subprocess path already classifies the phrase correctly as `TOKEN_EXHAUSTED`, and the in-session orchestrator keys off the raw phrase directly (same mechanism `MODEL_CREDITS_EXHAUSTED`'s own text match uses upstream of any classifier call). A distinct daemon-side category is a separate follow-up, should crash forensics ever need to tell a spend cap from other `TOKEN_EXHAUSTED` causes.

### Why no pre-resolved chain (issue #5697)

Issue #5697 asked whether the reactive one-rung-down remedy above should instead pre-resolve a *whole* fallback chain at dispatch time. **Closed as not worth building** — no `sweep.fallbackChain` config key, no dispatch-time chain data structure:

1. **A "chain" is fully derivable, not an independent fact to configure.** `fable → opus → sonnet → haiku` is what repeatedly applying `model_tiers::downgrade_task_alias` (`resolve-model.sh --downgrade`) produces. A `sweep.fallbackChain` key could only duplicate that pure function and drift from it.
2. **The Task tool takes one `model` param per call, and the orchestrator re-dispatches on every kill regardless.** Only the next rung can ever be used on the next dispatch — a subagent cannot consult a fallback list mid-turn — so the rung is looked up exactly once per re-dispatch, whether resolved early or at kill time.
3. **`downgrade_task_alias` is already an O(1) table lookup** — resolving ahead of the kill saves no recomputation.
4. **The daemon/process-spawn path has no consumer for it.** It has no per-dispatch model knob (see "What this does not change" above) and answers `MODEL_CREDITS_EXHAUSTED` by rotating pool accounts, never by downgrading. (#8058 scoped that mark to one model class, not a substitution.)

**Item 2 (daemon-path telemetry) — implemented, not closed.** Tagging credit exhaustion distinctly in the daemon's per-sweep outcome telemetry *was* worth building: a `MODEL_CREDITS_EXHAUSTED` daemon-dispatched death was indistinguishable from a plan/quota `TOKEN_EXHAUSTED` death in the durable outcomes journal, and the fix is a pure reporting addition. The reaper's crash classifier (`sweep_registry::classify_account_exhaustion` / `classify_crash`) now recognizes the prose ("You're out of usage credits") as its own `model-credits-exhausted` signature, distinct from `rate-limited` / `rate-limit-abort` / `model-limit`, persisted on the `#4644` outcomes journal's `crash_classification` field (`account-exhausted:model-credits-exhausted`). The account pool's health policy is unchanged. (`tokens_pool::health`'s `TokenExhausted | ModelCreditsExhausted` arms were fused until #8058 Phase 2; a class-naming mark now holds just it, in `class_cooldowns`.)

### Doctor-cycle cap (`sweep.max_doctor_cycles`, issue #3668)

The Doctor→Judge cycle cap bounds how many times a single PR can bounce between Judge and Doctor before it is blocked for human attention. It exists to stop Judge/Doctor disagreement loops and bound worst-case latency. The cap is configurable in `.loom/config.json` under `sweep.max_doctor_cycles`, read once at lifecycle entry like `sweep.escalation`:

```json
{
  "sweep": {
    "max_doctor_cycles": 1
  }
}
```

Three states:

| `sweep.max_doctor_cycles` value | Behavior |
|---------------------------------|----------|
| Key absent | Default cap of **1** applies — one Doctor→Judge cycle per PR (the historical behavior) |
| Invalid (non-integer, or `< 1`) | Falls back to the default cap of **1** and logs a warning; a malformed config never blocks a sweep |
| Valid integer `>= 1` | Up to that many Doctor→Judge cycles per PR before the PR is blocked |

**Counting.** A "cycle" is one Doctor pass plus the re-Judge that evaluates it. The cap reuses the existing `attempt` checkpoint field: attempt 1 is the Builder's PR (or the PR as it enters Mode C); the Doctor dispatched after the first Judge rejection is attempt 2 (cycle 1), the Doctor after the second rejection is attempt 3 (cycle 2), and so on. Doctor cycle `k` is permitted while `k <= max_doctor_cycles` (equivalently `attempt <= max_doctor_cycles + 1`). When the cap is reached and Judge still requests changes, park the PR (`loom-daemon park-record apply --pr <P> --reason "doctor cap" --by sweep`, #10152), leaving the Judge's `loom:changes-requested` in place (that label pair is what Champion's recovery pass below keys on) — log `PR #P blocked: doctor cycle exhausted after <k> Doctor→Judge round(s); human attention required`, and advance to the next candidate. The `attempt` value written on each Doctor cycle is `k + 1`.

**Rebase pass — not a cycle (#9265).** A Doctor dispatched because the PR conflicts with its base (`DIRTY`/`CONFLICTING`) with **no `loom:changes-requested` verdict outstanding** is a **rebase pass**: `main` moved, not a quality signal. It does **not consume a Doctor cycle**, does not advance `attempt`, and never climbs the escalation ladder (Doctor's unescalated Phase 1 model). The reason is fixed at dispatch (a conflicting PR with a rejection outstanding is an ordinary cycle); log `PR #P: rebase pass dispatched (no outstanding rejection)`. Then write `doctor-done` (if a checkpoint is in scope), `attempt` unchanged, run `./.loom/scripts/verdict-staleness-guard.sh P --clear` (exit `12` re-queues the stale `loom:pr`) and re-Judge (fast-track on Doctor's `<!-- loom:conflict-only -->` marker). A rejection there is an ordinary cycle: it counts against `sweep.max_doctor_cycles` and feeds the distinct-defect test.

**Rebase budget: 3 rebase passes per PR per sweep run** — fixed (no config key), so no PR loops against a fast-moving `main`. Tally in-run; if lost, recount the PR's trusted `<!-- loom:conflict-only -->` comments newer than `$RUN_ID`'s timestamp. On a 4th conflict dispatch nothing: `loom-daemon park-record apply --pr <P> --reason "rebase budget exhausted after 3 conflict-only passes; main is moving" --by sweep`, log `PR #P parked: rebase budget exhausted after 3 conflict-only passes; main is moving`, and advance. The approval stands: leave `loom:pr`, write no `judge-rejected`.

**Escalation composes.** Because the ladder is consumed as `ladder[min(attempt - 1, len - 1)]`, raising the cap activates deeper rungs automatically (see "Model escalation on Judge rejection" point 3). The cap and the ladder are independent knobs.

**Distinct-defect exception (default cap only).** When `max_doctor_cycles` is at its **default of 1** and the *second* Judge rejection names a defect that is demonstrably **distinct** from the first rejection's defect — forward progress (the first fix worked and uncovered a genuinely new problem), not thrash (the same disagreement re-litigated) — the orchestrator MAY grant **exactly one** additional bounded Doctor→Judge cycle before blocking. This is a judgment call made by comparing the two Judge rejection comments:

- **Distinct defect** (e.g. rejection 1 = "duplicate ampacity rules"; rejection 2 = "root-only test-permission flaw uncovered after the dedup fix") → grant one grace cycle, and **emit a required log line** naming the distinction, matching the block-log convention so the grant is auditable:
  `PR #P: granted one extra Doctor cycle — second rejection is a distinct defect (<short reason>)`.
- **Same defect re-rejected, or ambiguous** → **block immediately** per the cap. The anti-thrash guarantee is unchanged for the thrash case.

Constraints that keep the exception from becoming an unbounded loop:

- It is **single-use per PR** — one grace cycle only. A *third* rejection after the grace cycle always blocks, even if it too looks distinct.
- It applies **only at the default cap** (`max_doctor_cycles == 1`). When an operator has already raised the cap above 1, the exception does **not** compose on top — the configured cap is the entire budget. (Layering a per-rejection grace cycle onto an operator-raised cap would reintroduce the indefinite-thrash risk the cap exists to prevent.)
- The distinction MUST be stated in the log line. An unlogged grace cycle is a bug.

**Operator-side counterpart (#17447).** On a Champion-held PR neither this exception nor Champion's pass can grant anything: the hold is a human's. A human operator may still authorize exactly one scoped Doctor pass with a cycle grant (`defaults/docs/label-state-machine.md` → "The operator's one-cycle Doctor grant"), which the daemon's step engine admits and consumes without a sweep; it composes with neither the grace cycle nor the cap count.

**Champion-side counterpart (issue #4574).** Champion's Capped-PR Recovery Pass (`champion-pr-merge.md` → "Capped-PR Recovery Pass") reconsiders a blocked PR — open PRs carrying `loom:blocked` + `loom:changes-requested` — and may grant a further bounded Doctor→Judge cycle by removing `loom:blocked`. It applies **this same forward-progress test** at a different decision point: periodically, post-mortem, with the PR's complete rejection history rather than the dying sweep's local context. The two cannot double-grant (a PR reaches `loom:blocked` only after the in-sweep exception was consumed or inapplicable) and **neither imposes a numeric cap on the other** — the in-sweep exception stays single-use per PR; Champion's repeat grants are bounded by re-applying the forward-progress test each round, not by a shared counter.

#### The multi-reviewer thrash bound (daemon-held PRs, issue #17167)

The cap above is counted by this sweep run. A Champion-held PR is often not driven by a sweep at all: the ratification hold routes an ee-key rejection to Doctor (#16715), the daemon's step engine draws Doctor and Judge in turn, and the ratification lane reviews every head — none of which counts rounds, so on one ratification PR (#17167) three reviewers each raising one new finding per head kept Doctor pushing heads — 15 in two days — with no cap park. The daemon closes that gap with the **thrash bound** (`rework.reviewThrashHeads`, default 5; `defaults/docs/hyperparameters.md`):

- **Rule.** A PR whose last N *reviewed* heads each drew a blocking verdict — the Judge's, the independent second review's (#16709) or a ratification key's, read from the verdict markers they already post — is stopped: the step engine and the role runner draw no Doctor for it, and a repaired approval is not routed back to Judge. A head every reviewer approved ends the streak; a head nobody has reviewed yet counts neither way.
- **Park.** The step gather posts the Doctor-cycle-cap record — a trusted comment opening with `<!-- loom:doctor-cycle-cap -->` and carrying a per-reviewer, per-head table — so the PR is parked as the cap above parks one: `loom:blocked` stays, and Champion's Capped-PR Recovery Pass routes it to the operator inbox once. It never grants a cycle on a held PR; a person reviews it, closes it, or releases the hold.
- **What it does not change.** This sweep's counting above is untouched on the PRs it drives. The bound is not reset by the fresh hold notice a new head gets: a blocking verdict on that head parks the PR again, and only a reviewed head that draws no blocking verdict lifts it.
- **One more cycle by grant (#17447).** A person — never this sweep, Champion or any automation identity — may authorize exactly one scoped Doctor pass on a held PR that either cap parked: an operator's `<!-- loom:doctor-cycle-grant head=<sha> -->` comment followed by the scope (`defaults/docs/label-state-machine.md` → "The operator's one-cycle Doctor grant"). The daemon's step engine admits the pass at that head only, spends the grant on launch, and parks the PR again when a reviewer blocks the head recorded by Doctor at handback. A granted pass is not a sweep cycle: the `attempt` count, the grace cycle above and Champion's forward-progress grants neither consume, extend nor count it.

Each record is one `review_thrash.park` span and one `review_thrash.head` span per head of the streak (`defaults/docs/telemetry-schema.md`), so the thrash is measurable: how many heads, and which reviewer blocked each.

### Model-cost experiment mode (`sweep.modelExperiment` / `LOOM_MODEL_EXPERIMENT`, issue #3725)

> **Fallback note (issue #4809).** For a **daemon-dispatched** sweep (the
> normal `dispatch_sweep` / work-finder / epic-supervisor path), arm
> assignment and the forced Builder model are now resolved **natively in the
> daemon at dispatch time** (`sweep_registry::resolve_autonomous_dispatch_model`)
> — the daemon computes the SAME deterministic arm this section describes and
> passes the resolved model as the dispatch `--model`, so it wins the #4501
> default-pin precedence instead of being silently overridden by it. Per-sweep
> outcome telemetry (`sweep.outcome` records) is likewise attributed an `arm`
> automatically from the dispatched model, with no action from this skill.
> This is the fix for two compounding defects discovered in the 2026-07-31
> canary rollout: (1) the deterministic per-phase instructions below are
> **LLM-authored prose** and were observed to never execute in a headless
> `-p` child — no banner, no `assign-arm`/`record` calls, zero rows in
> `.loom/stats/sweep-model-stats.jsonl` across a full day of canary sweeps;
> and (2) even when they *would* execute, the #4501 dispatch model pin is
> tier-1 and structurally outranks a model only ever "forced" in prose. The
> instructions below remain a **best-effort fallback** for non-daemon
> contexts (a manual `/loom-sweep` run in an interactive session, or a
> Task-tool in-session dispatch that never passes through `dispatch_sweep`) —
> keep following them there — but they are no longer the primary data path
> for a daemon-dispatched canary.

This mode instruments a sweep to produce the balanced A/B evidence #3718 needs to decide the Builder `opus → sonnet` retune. **It is off by default and is byte-for-byte a no-op when unset** — every deterministic instruction below runs only when the mode resolves to `observe` or `experiment`. All the arithmetic (mode resolution, arm assignment, the durable append, the harvest) lives in `./.loom/scripts/sweep-experiment.sh` (a thin stub over `loom-daemon sweep-experiment`); this skill never computes a modulo by hand.

**Tri-state resolution (read once at lifecycle entry, same point as `sweep.escalation`).** Resolve `./.loom/scripts/sweep-experiment.sh resolve-mode` → one of `off` | `observe` | `experiment`. Precedence follows the **string-valued** guard pattern (`guards.rmScope` / `guards.forceScope`), not the boolean one:

- highest: `LOOM_MODEL_EXPERIMENT` env (`off`/`observe`/`experiment`) → then `.loom/config.json` → `sweep.modelExperiment` → default `off`.
- Unknown/malformed value → treated as `off` with a stderr warning; a bad value **never** aborts the sweep.

The three states:

| Mode | Behavior |
|------|----------|
| `off` | No instrumentation. Zero behavior change. No `.loom/stats/` file is created. |
| `observe` | Passive measurement. No model forcing, no arm. One JSONL record appended per phase (`arm` null). Safe to run anywhere. |
| `experiment` | Active A/B, or N arms (#9122). Builder is forced to the assigned arm's model; records are tagged with the `arm`. **Canary-only** (see Guardrails). |

**Two arms map onto #3718's inequality.** `resolve-mode` in `experiment` picks a per-issue arm via `./.loom/scripts/sweep-experiment.sh assign-arm --issue N` → prints `<arm> <model>`:

- **Arm A = opus-first** — Builder forced to `opus`; the normal escalation ladder still applies on Judge rejection. Resolve the printed `<model>` through `./.loom/scripts/resolve-model.sh` (or pass `--resolve` to `assign-arm`, which prints the already-resolved ID) before dispatch, so Arm A reaches **Opus 5** (`claude-opus-5`) on the wire rather than the stale gen-4 `opus` alias (issue #3982). Arm B's `sonnet` is unaffected (it passes through unchanged). On the Task-tool path the pinned ID degrades as usual — see "Pinned-ID degradation on Task-tool dispatch" (#4282).
- **Arm B = sonnet-first + escalate** — Builder forced to `sonnet`; on Judge rejection the Doctor escalates via the existing `sweep.escalation` ladder (#3481), exactly as documented in "Model escalation on Judge rejection". Arm B *is* the candidate policy #3718 is evaluating.

**Deterministic, resume-safe assignment.** The arm is a pure function of the issue number alone, so a killed-and-resumed sweep re-running the same issue **lands on the same arm**. No body read, no stratum (the complexity tier was retired in #11665).

**N arms and a budget cap (#9122).** `sweep.modelExperimentArms` (2+ weighted **Claude-only** arms, not just A/B) and `sweep.modelExperimentBudgetFraction` / `LOOM_MODEL_EXPERIMENT_BUDGET_FRACTION` (default `1.0` — fraction of issues getting *any* forced arm) are read by `assign-arm`/`banner` themselves; a bad value warns and falls back to A/B, never failing the sweep. **Your only handling:** `assign-arm` printing `none -` means sampled **out** — treat as `observe` (null `arm`, no forcing, **normal tier-3 resolution**). Everything else: `.loom/docs/model-cost-experiment.md`.

**Forced-arm precedence.** The forced arm slots into the Builder model-resolution chain **above tier 3** but **below tier 1 / tier 2 operator pins**: an explicit dispatch param (tier 1) or a `roleConfig.model` workspace pin (tier 2) still wins — a pinned canary is intentionally opted out of the experiment. The forced arm only ever replaces what tier 3 would have resolved for the Builder.

**Durable stats store (`observe`/`experiment` only).** Also append one JSONL record per role phase to `.loom/stats/sweep-model-stats.jsonl` (gitignored; outlives the checkpoint):

```bash
./.loom/scripts/sweep-experiment.sh record --mode <mode> --issue N --phase <curator|builder|judge|doctor|merge> \
  --role <role> --model <resolved-model> --arm <arm-id|"" > --attempt <k> --story-points <N|omit-if-unsized> \
  --verdict <pass|changes|""> --agent-id <agent-id> --stats-file .loom/stats/sweep-model-stats.jsonl
```

Each record carries the **HARD deterministic outcome-chain** (`arm`, `model`, `attempt`, `judge_verdict`, `cycle_count`, `story_points`, the issue's `points:*` label from the labels you already hold at dispatch — absent when unsized) — alone enough for #3718's inequality — **plus the `agent-id` join key** (Task-result metadata), which the harvest joins against #3726's transcript index for exact cost.

**Token fidelity.** The Task result carries no tokens; the harvest recovers the exact split from each subagent's `agent-<id>.jsonl` `usage` blocks (below). Each record stamps `token_fidelity` (`none` | `sweep-aggregate-log` | `transcript`). The outcome-chain is the load-bearing signal; exact cost makes it precise.

**Guardrails (load-bearing).** `off` by default; `observe` is safe anywhere. `experiment` is **canary-only**: `resolve-mode` refuses to honor it on a non-canary target and **loudly downgrades to `observe`** unless the operator confirms a canary via an **uncommitted** signal — the `LOOM_MODEL_EXPERIMENT_CANARY=1` env var or the gitignored `.loom/CANARY` sentinel file. The committed `sweep.modelExperimentCanary` config flag is **no longer** an accepted confirmation (#3731): it would propagate with a copied config and fire experiment on production. A git-tracked `.loom/CANARY` is refused for the same reason. The `sweep.modelExperiment` *mode* may still live in committed config — it stays inert without the uncommitted confirmation. At lifecycle entry, print the loud banner naming the active mode, the canary confirmation source, and — in `experiment` — the arm assigned to the issue:

```bash
./.loom/scripts/sweep-experiment.sh banner --issue N
```

**Harvest (exact per-role cost).** After a canary run, aggregate the store into the per-arm inequality inputs #3718 consumes — first-attempt Judge-pass rate, mean Doctor cycles, exact cache-aware cost per arm, and the merge-rate quality floor — via the reader alongside `agent-metrics.sh`:

```bash
./.loom/scripts/agent-metrics.sh --model-experiment --archive-dir "$LOOM_TRANSCRIPT_ARCHIVE"
# equivalently: ./.loom/scripts/sweep-experiment.sh harvest --archive-dir "$LOOM_TRANSCRIPT_ARCHIVE"
```

The harvest parses each joined `agent-<id>.jsonl` transcript's `usage` blocks (input/output + `cache_read_input_tokens`/`cache_creation_input_tokens`) and prices them with the same **cache-aware** per-model table as `loom-daemon`'s `resource_usage.rs`. Transcripts are located through #3726's `loom.transcript-index/v1` archive index (`--archive-dir` = `LOOM_TRANSCRIPT_ARCHIVE`); harvest should run periodically (cron) over a multi-day canary so usage is extracted into the compact stats store before `~/.claude/projects` is pruned.

> **Daemon detached-child path.** A daemon-dispatched child's role-subagent transcripts *are* durable and harvestable via the same #3726 periodic sync, but the reaper cannot trigger a precise single-session archive on exit — the cron sync is the backstop. Where they land and why: `.loom/docs/model-cost-experiment.md`.

### Other constraints

- **Do NOT write to `.loom/daemon-state.json`.** That file is owned by the standalone daemon. `/loom-sweep` runs independently and must not race with the daemon on shepherd-slot bookkeeping. Reading `daemon-state.json` for situational awareness is fine; writing is not.

### Cached forge reads (`gh-cached`, #4667)

Every concurrent sweep, Judge, and Champion on this host shares **one**
personal `gh` rate-limit budget (#4665), and they re-issue the same candidate
listings and candidate surveys independently. Route those repeated
**observation** reads through the short-TTL cache wrapper; keep every
**arbitration** and **merge-gating** read on plain `gh`.

Resolve the wrapper **once**, at sweep start (alongside Step 0a's run id):

```bash
# Degrades to plain `gh` when the wrapper is absent or its Python runtime is
# broken — the same probe merge-pr.sh uses. Nothing in this document depends on
# the cache existing; it is a budget optimization, never a correctness mechanism.
GH_READ="gh"
_ghc="$(git rev-parse --show-toplevel 2>/dev/null)/.loom/scripts/gh-cached"
if [[ -x "$_ghc" ]] && "$_ghc" --version >/dev/null 2>&1; then GH_READ="$_ghc"; fi
```

**Route through `$GH_READ` (cached, 30s TTL):**

| Call site | Where |
|---|---|
| Mode B / Mode C candidate resolution (`gh issue list` / `gh pr list` translations) | Validation rules, Examples |
| The `all` sentinel's whole-backlog `gh issue list --state open --limit 100` | Validation rules |
| The one-per-invocation `gh label list --limit 200` token validation | Validation rules |
| `--dry-run` Stage 0 per-candidate surveys (`gh issue view` / `gh pr view`) | Dry-run gate, Procedures |

**Keep on plain `gh` (deliberately uncached — do NOT wrap these):**

| Call site | Why it must be live |
|---|---|
| Per-issue pre-flight step 1 (`gh issue view N --json state,labels,closedByPullRequestsReferences`), the timeline existing-PR probe, and the follow-up `gh pr view` routing read | **Claim arbitration.** A 30s-stale `loom:building` / open-PR view is exactly the window a competing Builder's claim lands in — the failure mode is a duplicate builder on a claimed issue |
| Mode C's C0 per-PR pre-flight (`--json number,state,labels,closingIssuesReferences`) | Same: routes a PR to Judge/Doctor/Merge; must see another session's just-written verdict |
| Step 5's checkpoint-divergence recheck (`gh pr view <PR> --json labels`) | Its entire purpose is detecting that a concurrent process moved the PR on |
| Step 7's overlap probe (`gh pr view X --json files`) and `mergeStateStatus` recheck | **Merge gating** — the last read before an irreversible merge. A failed probe call must be observed as a failure (exit status), not silently coerced into an empty-and-therefore-disjoint result — see step 7's `git diff` local fallback (#6390) |
| The `--dry-run` "Verifying nothing mutates" before/after reads | **Differential check** — the identical command runs twice around the operation under test; a cache hit would return the "before" value and make the check vacuously pass |

**Writes stay literal `gh`.** Never wrap `gh issue edit` / `gh pr comment` in
`"$GH_READ"` — the destructive-command guard hooks pattern-match the literal
command text and a wrapped form slips past them. After a mutation this sweep
made, drop the cache instead: `"$GH_READ" --clear-cache` (a local `/tmp`
sweep, zero API cost) so a later cached read cannot return pre-write state.

Full policy, TTL/invalidation semantics, and manual verification steps:
`.loom/docs/gh-cached.md` (source: `defaults/docs/gh-cached.md`).
