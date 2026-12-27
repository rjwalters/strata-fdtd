<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/guide-documents.md for skill loom-guide.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 6 of 6** of [`guide-documents.md`](./guide-documents.md).

## Document maintenance constraints
- **Every write goes to `$DOCS_WT`, never the main checkout** — the role runner
  starts this role in the workspace root, where both worktree-isolation guards
  deny writes. This was a silent root cause of the #5413 outage; do not "fix" a
  denial by disabling a guard or switching write tool
- The main checkout is never `git checkout`-ed onto another branch — concurrent
  sweeps and `check-main-clean.sh` assume it stays on the default branch
- **The docs-guide lock (`docs-guide-lock.sh`) serializes concurrent ticks —
  SAME HOST ONLY** (#5573) — held from Step 1's acquire through Step 5's
  release, so two ticks starting within the same short window on **the same
  host** can never both pass the open-PR check and race each other into
  `docs-worktree.sh` / `gh pr create`. Non-blocking (a busy tick just skips)
  and self-healing (a lock older than `LOOM_DOCS_GUIDE_LOCK_STALE_SECS`,
  default 30 min, is reaped by the next `acquire` — see the script's header
  comment for why staleness is age-based, not PID-based, in this context). It
  is a local `mkdir` under this checkout's `.loom/locks/` — it provides **no**
  protection across different fleet hosts, each of which has its own
  checkout and its own lock (#5615)
- **Cross-host guard: an uncached recheck immediately before `gh pr create`**
  (#5615) — `loom-daemon guide create-docs-pr` re-runs Step 1's exact
  open-docs-PR check a
  second time, right after committing but before pushing/creating, using
  plain `gh` (never `$GH_READ`/`gh-cached`, whose per-host read TTL could mask
  a PR another host just opened). If that recheck finds a PR, this tick
  discards its local commit and releases the lock instead of pushing —
  shrinking the cross-host TOCTOU window from the whole Step 1-5 phase down to
  the gap between the recheck and the create call, the same narrowing tactic
  Judge/Champion's Verdict-Time CAS Recheck uses for the analogous PR-label
  race. **Both this recheck and Step 1's check read the plain Pulls List API
  (`repos/{owner}/{repo}/pulls?state=open`, paged 100 rows at a time, + a
  client-side head-branch filter), never `--search`** (#7354, #15841) — GitHub's search/issues index is a separate,
  eventually-consistent store that can lag the primary Pulls List API by
  minutes, so an uncached `--search` call is not actually a fresh read of PR
  existence; #7352/#7353 (two byte-identical docs PRs, 2m28s apart) recurred
  for exactly this reason
- Only one docs PR open at a time (prevents accumulation) — the open-PR check
  matches the `docs/guide-update` branch **prefix**, filtered client-side out
  of the paged open-pulls listing, so it catches the
  timestamped branches `docs-worktree.sh` creates. This is distinct from the
  lock above: the lock stops concurrent ticks from racing each other, this
  check stops a later tick from piling a second PR onto a still-open one from
  an earlier, non-racing tick
- **Doc-maintenance throughput is separately observable** (issue #6136) — each
  successful Step 5 records a local telemetry line (PR number,
  repo, files changed, and the phase's elapsed lock-hold time as an
  agent/token-spend proxy) via `guide-docs-telemetry.sh record`, appended to
  `.loom/logs/guide-docs-telemetry.jsonl`. Query it with
  `./.loom/scripts/guide-docs-telemetry.sh report --since 7d` (or `--json` for
  scripting) to see doc-maintenance PR count and spend over a window without
  manually correlating PR history — this is purely additive visibility and
  never changes what this phase does or when it runs. See
  `.loom/docs/observability.md` for how this fits (and does not fit) the
  fleet-wide `sweep.*` telemetry pipeline
- High-water marks are derived from the committed WORK_LOG.md itself (not a
  gitignored side-car that resets every fresh cron checkout), so they survive
  across ticks and prevent duplicate WORK_LOG entries
- **This phase's own merged docs PRs are excluded from `new_prs`** (#5454) — by
  the `docs/guide-update` head-branch prefix *or* the exact
  `docs: Guide document maintenance update` title. Without that exclusion the
  phase is self-perpetuating: its own merged PR is "new content" for the next
  tick, so merging PR N always justifies PR N+1 and the loop never terminates
- WORK_PLAN is only regenerated when label state actually changes — which
  requires `render_plan_body`'s output and the committed marker region to be
  comparable byte-for-byte (see the #5413 bug note in Step 3)
- **A WORK_PLAN diff must also survive `LOOM_WORK_PLAN_DEBOUNCE_SECS` (default
  24h) since WORK_PLAN.md was last actually WRITTEN by a merged docs-maintenance
  PR before it is written again, unless this tick is already publishing
  WORK_LOG.md** (#5890, refined by #5929 to anchor on a PR
  that touched WORK_PLAN.md specifically, not any docs-maintenance PR
  regardless of content) — otherwise a rapidly bouncing
  `loom:building`/`loom:issue` transition on any issue (Builder-claim ->
  Judge-approve -> Champion merge-risk-hold -> re-claim, observed on
  #5607/#5629) manufactures a fresh docs PR on every tick, or (the #5929
  failure mode) an unrelated stream of WORK_LOG-only docs PRs keeps resetting
  the clock and suppresses an overdue WORK_PLAN rewrite indefinitely. A change
  that persists past the window still produces exactly one PR; a change that
  reverts before the window elapses produces none (see Step 3)
- **A docs-maintenance PR body states WORK_PLAN's status only through the
  machine-recorded `WORK_PLAN check:` receipt line** (#14204) —
  `update_work_plan()` (Step 3) classifies its own outcome into
  `WORK_PLAN_RECEIPT` (written / current / debounced / provenance-refused /
  write-failed); for a written plan the splice verb records `written` with
  the hash it derives from the body it wrote (#17358), and for every other
  outcome the prompt hashes the rendered body into
  `WORK_PLAN_RENDER_HASH` and records it through the verb;
  both land in `$DOCS_WT/.loom-work-plan-receipt` (#14259) so a Step 3 /
  Step 5 split across shell invocations still renders them; Step 5 renders
  those verbatim. Never free-text a claim like "WORK_PLAN.md is
  unchanged/current" anywhere else in the body, and never reintroduce a fixed
  bullet asserting a regeneration that may not have happened (a debounced or
  provenance-refused tick used to file PRs whose body still claimed
  "Regenerated backlog snapshot from current GitHub label state"). A tick that
  never reached Step 3's check renders `NOT RUN`, so a missing run is visible
  instead of silent
- **Never-list (#16436) — `guide work-plan-splice` is internal to
  `update_work_plan()` and fed only by `render_plan_body()`, never a
  hand-written region; the docs-PR body is composed only by
  `loom-daemon guide create-docs-pr`, never a hand-run `gh pr create`; and the
  `WORK_PLAN check:` line is never hand-typed** — with no machine receipt, only
  the verb's own `NOT RUN` fallback is permitted (see Step 3 and Step 5)
- **A pending WORK_LOG.md delta is batched, not written on every tick that
  finds one** (#6133) — WORK_LOG is append-only/event-driven (unlike
  WORK_PLAN's periodic full-regenerate), so the gate combines two knobs
  instead of pure elapsed time: a delta writes IMMEDIATELY once it reaches
  `LOOM_WORK_LOG_MIN_ENTRIES` (default 1000 combined new-PR-plus-closed-issue
  entries — a backstop for an extraordinary burst, not a routine trigger),
  and otherwise waits for `LOOM_WORK_LOG_DEBOUNCE_SECS` (default 86400 = 24h,
  the same as WORK_PLAN's, for about one docs PR per repo per day) since
  WORK_LOG.md was last actually
  WRITTEN by a merged docs-maintenance PR, anchored via
  `last_work_log_write_epoch()` the same way `last_work_plan_write_epoch()`
  anchors WORK_PLAN's clock (filtered to merges whose changed files include
  WORK_LOG.md, so an unrelated WORK_PLAN-only or README-only write can never
  reset it). Observed before this fix: 4 near-identical WORK_LOG-only docs
  PRs merged in ~3h for ~20 total net lines (#6088-#6091)
- **Hand-written regions of `WORK_PLAN.md` are subject to the same churn
  prevention as the generated region, not exempt from it** (#5930) — the
  "Operator Attention: Merge-Risk-Hold Pileup" call-out that used to live
  above the markers as a hand-appended narrative log is now rendered by
  `render_plan_body()` (Step 3) as its FIRST generated section, so it rides
  the same byte-for-byte comparison and the same `LOOM_WORK_PLAN_DEBOUNCE_SECS`
  gate as Ready/Very Important/etc. Do not
  reintroduce a hand-appended `**Update (... UTC)**:` paragraph for it, or
  for any other section that needs per-tick freshness — that bypasses the
  debounce the same way it did before, because an appended paragraph is
  never byte-identical to the previous commit even when the underlying facts
  (which PRs are held, why) have not changed
- README updates are conservative (stale sections only)
- **A ready-to-file WORK_LOG/WORK_PLAN delta is deferred, not filed
  immediately, when the fleet's Claude account pool is under pressure**
  (#6135, Step 4b) — filing a docs-maintenance PR still costs a Judge pass
  (and possibly Doctor), competing with substantive work for the pool's
  scarcest capacity at exactly the moment other roles are retrying against
  a shrinking set of available accounts. Gated on the pool-pressure fraction
  (the same filesystem-only read of the already-refreshed ranking as
  `loom-daemon tokens pressure`, never a fresh probe — and in-process, so the
  role needs no `credential-store` capability, #13839) against
  `guide.docsMaintenance.poolPressureThreshold`
  (default 0.70), and bounded by an absolute
  `guide.docsMaintenance.poolPressureMaxDeferSecs` ceiling (default 14400 =
  4h) so doc maintenance never starves permanently even if pressure never
  clears — or a pressure read fails, which is treated as pressure-unknown
  and deferred the same way (#14162)
- All changes go through the standard PR review pipeline
