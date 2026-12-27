<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/guide-documents.md for skill loom-guide.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 3 of 6** of [`guide-documents.md`](./guide-documents.md).

### Step 2b: Rotate WORK_LOG.md Into Archives (#12634)

Keeps the active `WORK_LOG.md` short by running `loom-daemon work-docs archive`
(the content-preserving move verb; layout and eligibility floor in
`.loom/docs/work-docs-archive.md`) against `$DOCS_WT`. Rotation rides the same
bundled docs PR as everything else: it never opens a PR of its own.

```bash
# WORK_LOG_ARCHIVE_GLOB is defined with the other WORK_LOG_* constants in Step
# 2 (the presence checks there read the archives too, #16197); it is in scope
# here because the step-2 block ran first.

# $1 = 1 when update_work_log() wrote entries this tick (it returned 0), else 0.
# Returns 0 only when it moved sections; every other path leaves $DOCS_WT as it was.
rotate_work_log() {
  local wrote="${1:-0}" report moved

  # #14116: rotation rewrites WORK_LOG.md, so a skipped file is left untouched.
  docs_maintenance_skipped WORK_LOG.md && return 1

  # Fail-safe invariant (see the note above work_log_has_pr()): the cutoff must
  # stay older than the lookback by the margin. The presence checks also read
  # the archives (#16197), so a drift no longer re-appends archived entries,
  # but it still means the active file no longer covers the lookback — skip
  # loudly, never rotate, so the drift is seen and fixed rather than absorbed.
  if [ "$WORK_LOG_ROTATE_OLDER_THAN_DAYS" -lt $(( WORK_LOG_LOOKBACK_DAYS + WORK_LOG_ROTATE_MARGIN_DAYS )) ]; then
    echo "WARNING: WORK_LOG rotation skipped: cutoff ${WORK_LOG_ROTATE_OLDER_THAN_DAYS}d is not at least ${WORK_LOG_ROTATE_MARGIN_DAYS}d older than the ${WORK_LOG_LOOKBACK_DAYS}d lookback (would re-append archived entries)." >&2
    return 1
  fi

  # Dry run first: it writes nothing, so a tick with nothing eligible cannot
  # produce a diff. A verb failure (or an installed daemon without `work-docs`)
  # skips rotation; it never blocks the rest of Document Maintenance.
  report="$(loom-daemon work-docs archive --root "$DOCS_WT" \
    --older-than-days "$WORK_LOG_ROTATE_OLDER_THAN_DAYS" --dry-run 2>&1)" || {
    echo "WARNING: WORK_LOG rotation skipped: dry run failed: $report" >&2
    return 1
  }
  moved="$(printf '%s\n' "$report" | sed -n 's/^dry run: \([0-9][0-9]*\) sections.*/\1/p')"
  [ "${moved:-0}" -gt 0 ] || return 1

  # Trigger: rotate only when this tick already writes WORK_LOG, or when at
  # least one whole month is past the floor. The dry run counts sections, not
  # months, so approximate "a whole month" as >= 28 sections (one per day).
  if [ "$wrote" != "1" ] && [ "$moved" -lt 28 ]; then
    echo "WORK_LOG rotation deferred: $moved eligible section(s), and this tick writes no WORK_LOG entries."
    return 1
  fi

  loom-daemon work-docs archive --root "$DOCS_WT" \
    --older-than-days "$WORK_LOG_ROTATE_OLDER_THAN_DAYS" || {
    echo "WARNING: WORK_LOG rotation failed; discarding its partial changes." >&2
    git -C "$DOCS_WT" checkout -- WORK_LOG.md 2>/dev/null
    return 1
  }

  # Conservation check before anything can be staged. Non-zero aborts rotation.
  if ! loom-daemon work-docs check --root "$DOCS_WT"; then
    echo "WARNING: WORK_LOG conservation check failed after rotation; discarding it." >&2
    git -C "$DOCS_WT" checkout -- WORK_LOG.md 2>/dev/null
    git -C "$DOCS_WT" clean -fdq -- work_log 2>/dev/null
    return 1
  fi
  return 0
}
```

Call it after `update_work_log()`, passing `1` when that function returned 0
and `0` otherwise. Its result does not change whether the tick proceeds: the
debounce (#6133), the `$GUIDE_DOCS_PR_EXCLUDE` self-loop filter and the
docs-guide lock are untouched, and Step 5's verb still opens no PR when
nothing differs from `origin`.

**Interrupted ticks need no special handling.** Rotation is repeatable (a second
run is a byte-identical no-op) and `docs-worktree.sh` resets `$DOCS_WT` to a
clean `origin/<default-branch>` checkout every tick (`reset --hard`, `clean -fd`).
A tick that rotated but never opened its PR therefore leaves nothing behind;
the next tick recomputes the same rotation from the committed documents. No
gitignored sidecar holds any state.

### Step 3: Update WORK_PLAN.md

**Opt-out (#14116).** If `WORK_PLAN.md` is listed in
`guide.docsMaintenance.skipDocs`, `update_work_plan()` returns before doing
anything — no create (first creation included), no update, no PR for that
file — and this pass proceeds without deferring. See "WORK_PLAN.md vs a
hand-written ROADMAP.md", rule 3.

Regenerate the backlog snapshot from current GitHub label state. Only rewrite if labels
have changed **and** that change has survived a debounce window since the last
docs-maintenance merge (see "WORK_PLAN debounce" below, #5890).

The generated region of `WORK_PLAN.md` is delimited by
`<!-- guide:plan-body:start -->` / `<!-- guide:plan-body:end -->`. **Everything
between those markers is machine-generated and is overwritten wholesale; nothing
else in the file is touched.**

**Never-list (#16436) — the region is rendered, never written.**
`loom-daemon guide work-plan-splice` is internal to `update_work_plan()`: the
tick calls `update_work_plan()`, never the verb by hand, and the verb's only
permitted input is `render_plan_body()`'s output — never a hand-written region,
however faithfully it imitates the section shapes (a 2026-11-28 tick did
exactly that, then hand-typed a `written` receipt with no render-hash: the
#15220 gate refused the fast path, and a two-file docs diff paid a full review
for a region nobody could verify). A region that looks stale or oddly shaped is
a reason to run `update_work_plan()`, not to write over it.

**First creation (#14009).** If `$DOCS_WT/WORK_PLAN.md` does not exist, this
pass **creates it without asking** — create-by-default, never defer (see
"WORK_PLAN.md vs a hand-written ROADMAP.md", rules 2 and 5). Build the file as
the static preamble below, then the two marker lines with a freshly rendered
`render_plan_body()` between them. The debounce gate in `update_work_plan()`
does not apply to creation: there is no committed `old_body` to compare
against, and holding off would just re-create the pdks #78/#93
defer-then-create-anyway inconsistency. The preamble is static text outside
the markers — which is also where the repo's roadmap is linked when one
exists:

```markdown
# Work Plan

Backlog snapshot from current GitHub label state, maintained by the Guide role.
Direction lives in the hand-written roadmap: `ROADMAP.md`.

The body below is a snapshot of GitHub label state as of the last merged docs-maintenance PR — it may lag live labels until the next one merges. The `_Generated:` stamp at the top of the generated region dates the snapshot; `git log -1 -- WORK_PLAN.md` finds the merge that wrote it.

<!-- Maintained automatically by the Guide triage agent. Manual edits are fine but may be overwritten. -->
```

The "Direction lives…" line is included **only** when a roadmap file exists,
and the generated WORK_PLAN.md links the file actually found — `ROADMAP.md`,
`docs/ROADMAP.md`, or `docs/roadmap.md`, as a repo-root-relative path. The
fence shows the path backticked only because this role file must not carry a
link that dangles in repos without a roadmap. With no
roadmap, omit that line entirely. Keep this preamble wording in lockstep with
the WORK_PLAN.md template in `../../loom-imagine/SKILL.md` (the
bootstrap seed uses the same distinction).

**#13909 stamp-on-write — the region carries its own generated-at line.** The
spliced region's first line is a fixed-shape stamp,
`_Generated: <UTC instant> (snapshot; compare against live labels)_`.
`update_work_plan()` builds the candidate with `plan_stamp_line()`. The
splice compares the candidate after Git conversion with the committed region,
ignoring the stamp. Only a substantive update that passes debounce and
provenance publishes a fresh stamp. The committed stamp dates the last
label-state rewrite referenced by the `WORK_PLAN.md` header (#13894).

The generated region is never archived (`defaults/docs/work-docs-archive.md`, "WORK_PLAN").

**#5930, DO NOT put a hand-written narrative section outside the markers.**
The "Operator Attention: Merge-Risk-Hold Pileup" call-out used to live above
the markers as hand-written prose, updated by *appending* a fresh
`**Update (... UTC)**:` paragraph on every tick instead of being rewritten.
That defeated the #5890 debounce below entirely: the debounce only ever
gated `render_plan_body()`'s output, and an appended paragraph is by
construction never byte-identical to what came before, so
`git diff --cached --quiet` in Step 5 always found
something to commit — ~30 `docs: Guide document maintenance update` PRs
merged in one day, driven almost entirely by that section, with no
corresponding change in which PRs were actually held. The fix folds it into
`render_plan_body()` as its first `section` call instead (queried into
`$held` below): identical `loom:operator` membership renders byte-identical
text, so it now rides the SAME `new_body == old_body` comparison and the
SAME `LOOM_WORK_PLAN_DEBOUNCE_SECS` gate as every other section — no separate
mechanism to keep in sync, and nothing left to silently append to. Any other
hand-written annotation still belongs *outside* the markers, but must be a
static, rarely-edited note (e.g. a comment pointing at a doc), never a
per-tick narrative log — an ever-growing log there reproduces this exact bug
for whatever section carries it.

**WORK_PLAN debounce (#5890) — a rendered diff alone is not enough to justify a
rewrite.** Any `loom:building`/`loom:issue` transition on ANY issue reshapes
`render_plan_body()`'s "Ready"/"In Progress" sections — and an issue bouncing
through Builder-claim -> Judge-approve -> Champion merge-risk-hold -> re-claim
cycles (observed on #5607/#5629) can do that several times an hour. Before
#5890, the *only* gate here was "does the rendered body differ from the
committed one" — true on every one of those bounces — so each bounce
manufactured its own `docs: Guide document maintenance update` PR (9 merged in
~8h on 2026-08-10, no substantive work in between, mirroring the #5643
label-flip incident — the same failure mode for the plan-body regeneration).

No gitignored side-car state is used here either — same reasoning as "State
Tracking" above: a fresh-checkout cron tick would reset it to nothing every
time. The durable, cross-host anchor is the forge's own merged-PR history: the
`mergedAt` of the most recently merged docs-maintenance PR that actually
**touched `WORK_PLAN.md`** — identified by `$GUIDE_DOCS_PR_EXCLUDE` (already
defined in Step 2 above — reused verbatim here, via
`last_work_plan_write_epoch()` below, so the two "is this a docs-maintenance
PR" checks can never diverge) **AND** whose changed-files list includes
`WORK_PLAN.md`. `update_work_plan()` only writes a rewritten body once at
least `LOOM_WORK_PLAN_DEBOUNCE_SECS` (default 86400 = 24h) have elapsed since
that write, or when this tick has already written `WORK_LOG.md` in the docs
worktree. In that second case a docs PR is being filed anyway, so including the
plan costs no extra PR and keeps the two clocks aligned. Otherwise it
skips this tick's rewrite exactly as if `new_body` had matched `old_body`.

**#5929 BUG, DO NOT REINTRODUCE:** an earlier version of this anchor
(`last_docs_pr_merged_epoch()`) looked at the merge time of ANY
docs-maintenance PR, including one whose commit only touched WORK_LOG.md
(Step 5 stages `WORK_LOG.md WORK_PLAN.md README.md` together, but only files
that actually changed end up non-empty in the diff — so a WORK_LOG-only tick
still produces a docs PR with no WORK_PLAN.md
in it). On a repo with sustained merge cadence, WORK_LOG-only docs PRs kept
landing every 15-40 minutes, which kept resetting the debounce clock forever
even though WORK_PLAN.md's own content had gone stale far longer ago — an
overdue rewrite could be suppressed indefinitely. Filtering the merged-PR
history down to PRs whose `files` actually include `WORK_PLAN.md` anchors the
clock to "time since WORK_PLAN.md's content last changed via a write" instead
of "time since any docs-PR merge", which still fully preserves the #5890
flap-suppression intent below (a WORK_PLAN rewrite that itself flaps still
resets the clock on every merge that carries one) while guaranteeing a diff
that persists eventually gets written, independent of how often unrelated
WORK_LOG activity triggers docs-maintenance merges.

This still satisfies "a genuine change is never silently dropped": `old_body`
(the comparison baseline) only advances when a rewrite is actually committed,
so a change that persists past the debounce window is still caught — on the
first tick at or after the window elapses — and produces exactly one PR. A
change that reverts before the window elapses (the flap case) never gets an
`old_body` update to diff against, so `new_body` eventually matches `old_body`
again on some later tick and no PR is ever produced for it.

```bash
# Epoch seconds of the most recently MERGED docs-maintenance PR whose changed
# files actually included WORK_PLAN.md, or 0 if none has ever merged (empty
# history / query failure). Reuses GUIDE_DOCS_PR_EXCLUDE (Step 2) as the "is
# this a docs-maintenance PR" predicate instead of redefining it, so the two
# checks can never drift apart. #5929: a docs-maintenance PR that only
# touched WORK_LOG.md (or README.md) must NOT anchor this clock — see the
# #5929 note above — hence the extra `.files[].path` filter beyond
# GUIDE_DOCS_PR_EXCLUDE alone.
last_work_plan_write_epoch() {
  local ts
  ts=$("$GH_READ" pr list --state merged --limit 30 --json number,title,mergedAt,headRefName,files \
    --jq "[.[] | select($GUIDE_DOCS_PR_EXCLUDE) | select([(.files // [])[].path] | index(\"WORK_PLAN.md\") != null)] | sort_by(.mergedAt) | reverse | .[0].mergedAt // empty")
  [ -z "$ts" ] && { echo 0; return; }
  date -u -d "$ts" +%s 2>/dev/null || date -u -j -f '%Y-%m-%dT%H:%M:%SZ' "$ts" +%s 2>/dev/null || echo 0
}
```
