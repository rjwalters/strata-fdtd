<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/guide-orphans.md for skill loom-guide.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Guide — Orphan Verification & Recovery

> **Reference file for [`guide.md`](../SKILL.md)**.

## Verification: Prevent Orphaned Issues

**Run every 15-30 minutes** alongside priority assessment to catch orphaned issues.

### Problem: Orphaned Open Issues

Sometimes issues are completed but stay open because PRs didn't use the magic keywords (`Closes #X`, `Fixes #X`, `Resolves #X`). This creates:
- ❌ Open issues that appear incomplete
- ❌ Confusion about what's actually done
- ❌ Stale backlog clutter

### Verification Tasks

**1. Check for Orphaned `loom:building` Issues**

**Run the orphan-recovery tool to detect and auto-reset orphaned issues:**

```bash
# Proactively recover orphaned issues (recommended - run every triage cycle)
loom-recover-orphans --recover
# (equivalent shell entry point: ./.loom/scripts/recover-orphaned-shepherds.sh --recover)

# Check for orphaned building issues (dry run, for investigation)
loom-recover-orphans --verbose

# JSON output for automation
loom-recover-orphans --json
```

`loom-recover-orphans` (native `loom-daemon recover-orphans` subcommand as of
issue #4272; the `./.loom/scripts/recover-orphaned-shepherds.sh` wrapper
delegates to it) detects orphaned work by cross-referencing GitHub
`loom:building` labels against an authoritative liveness source (the
`loom-daemon` registry / `.loom/locks/issue-<N>/`).

**Recovery cases and actions** — these are the reason codes the native
implementation actually emits (`untracked_building` orphans; the older
`blocked_pr` / `stale_pr` rows described intended behavior that was never
implemented and are gone):

| Case | Condition | Auto-Recovery Action |
|------|-----------|---------------------|
| `no_spawn_loop_entry` | `loom:building`, not live in any liveness source, no valid claim lock, no sweep journal on this host, label older than the grace period (`LOOM_LABEL_GRACE_PERIOD`, default 10m) | Reset to `loom:issue` |
| `journal_pid_dead` | Same, but a sweep-journal entry exists and its recorded PID is dead | Reset to `loom:issue` |
| `no_journal_record_stale` | Same, but the journal exists on this host and has **no** record for the issue — needs the longer stale-building threshold (`LOOM_STALE_BUILDING_HOURS`, default 4h) | Reset to `loom:issue` |

Each reset also does a best-effort stale-worktree cleanup and posts a dedup'd
`## Orphan Recovery` comment — a reset with **no** comment did not come from
`loom-recover-orphans`.

> **Fail-safe (#3651):** when no authoritative liveness source is available (no
> reachable daemon registry and no `.loom/locks/`), `loom-recover-orphans` treats
> every `loom:building` claim as ALIVE and recovers nothing — it never tears down
> a live sweep. Use the manual verification below when you need to check a
> specific issue by hand.

> **Open linked PR blocks every reset (#5511):** before any of the three cases
> above resets a label, the forge's closes-graph is queried for an **open** PR
> linked to the issue (`Closes #N`, however the branch is named). A verified open
> PR — or a probe that could not answer at all (forge outage, wedged `gh`) —
> blocks the reset; only a *verified* "no open linked PR" lets it proceed. A
> MERGED linked PR does not count as open. This closed the #5501 hole, where the
> reset path consulted only registry liveness, the claim lock, and the journal —
> never the forge — and so reset an issue whose `Closes` PR was open and actively
> being treated.

**Why proactive recovery matters:**

Without orphan recovery, orphaned `loom:building` labels cause:
- False capacity signals (the queue looks like work is happening)
- Pipeline stalls (no new work gets picked up)
- Silent failures (no alerts or recovery)

**Manual verification** (to check one issue by hand):

```bash
# Get all loom:building issues
"$GH_READ" issue list --label "loom:building" --search "-label:loom:frozen" --state open --json number,title

# For each issue, check:
# 1. Worktree exists?
ls -la .loom/worktrees/issue-NUMBER 2>/dev/null

# 2. PR exists?
"$GH_READ" pr list --search "issue-NUMBER in:body OR issue NUMBER in:body" --state open

# 3. Live sweep for this issue? (if loom-daemon is running)
#    Inspect the daemon registry via mcp__loom__list_sweeps and look for the
#    issue number; there is no on-disk .loom/daemon-state.json to jq (the Rust
#    daemon holds its registry in memory).
```

**If no worktree, no PR, and no live sweep (>2 hours):**
- Run `loom-recover-orphans --recover` to auto-reset, or manually:
- Remove `loom:building` and add `loom:issue`
- Comment explaining the recovery

**Note:** `loom-recover-orphans` handles the case where `loom:building` is
orphaned (no worktree, no PR, no live sweep for >2h). This is different from the
Guide's triage scope - the Guide should **never add labels to building issues**,
regardless of whether they're stale or not. The orphan-recovery tool handles
recovery of orphaned issues.

**2. Verify Merged PRs Closed Their Issues**

Check recently merged PRs to ensure referenced issues were closed:

```bash
# Get recently merged PRs (last 7 days)
"$GH_READ" pr list --state merged --limit 20 --json number,title,body,closedAt

# For each PR, extract issue numbers from body
# Check if those issues are still open
gh issue view NUMBER --json state
```

**If issue is still open after PR merged:**
1. Check if PR body used correct syntax (`Closes #X`)
2. **Exclude intentional partial increments first** — if the merged PR body contains a non-closing reference (`Part of #X` / `Contributes to #X`), or the still-open issue is labeled `loom:epic` / `loom:epic-phase`, the issue is **supposed** to stay open across increments. Not an orphan: do NOT close or flag it.
3. If genuinely missing keyword (a full-implementation PR that used sloppy syntax), manually close the issue with explanation
4. Leave comment documenting what happened

```bash
# Guard: skip closure if this is a deliberate partial increment
gh pr view <pr-number> --json body -q .body | grep -Eiq 'part of #|contributes to #' && echo "PARTIAL — leave issue open"
gh issue view <issue-number> --json labels -q '.labels[].name' | grep -Eqx 'loom:epic|loom:epic-phase' && echo "EPIC/family — leave issue open"
```

**3. Close Orphaned Issues**

> **Only close TRUE orphans.** A `loom:epic` / `loom:epic-phase` issue, or an issue whose merged PR referenced it with `Part of #N` / `Contributes to #N`, is intentionally kept open until its final increment lands — it is not orphaned. Never close it as "completed but missing keyword".

When you find a completed issue that stayed open (and the partial-increment exclusion above does not apply):

```bash
# Close the issue
gh issue close NUMBER --comment "$(cat <<'EOF'
✅ **Closing completed issue**

This issue was completed in PR #XXX (merged YYYY-MM-DD) but stayed open because the PR didn't use the magic keyword syntax.

**What happened:**
- PR #XXX used "Issue #NUMBER" instead of "Closes #NUMBER"
- GitHub only auto-closes with specific keywords (Closes, Fixes, Resolves)
- Manual closure now to clean up backlog

**Completed work:** [Brief summary of what was done]

**To prevent this:** See Builder role docs on PR creation - always use "Closes #X" syntax.
EOF
)"
```

### Verification Commands

**Quick check script:**

```bash
# 1. Find loom:building issues without PRs
echo "=== In-Progress Issues ==="
"$GH_READ" issue list --label "loom:building" --search "-label:loom:frozen" --state open

# 2. Find recently merged PRs
echo "=== Recently Merged PRs ==="
"$GH_READ" pr list --state merged --limit 10

# 3. For each merged PR, check if it references open issues
# (Manual verification for now - can be automated later)
```

Use the merged diff and the issue's remaining acceptance criteria to confirm completion. A reference to an issue alone does not establish delivery.
