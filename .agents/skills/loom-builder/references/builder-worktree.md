<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/builder-worktree.md for skill loom-builder.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Builder: Worktree Workflows

This document covers git worktree management for the Builder role. For the core builder workflow, see `builder.md`.

## On-Demand Git Worktrees

When working on issues, you should **create worktrees on-demand** to isolate your work. This prevents conflicts and allows multiple agents to work simultaneously.

### IMPORTANT: Use the Worktree Helper Script

**Always use `./.loom/scripts/worktree.sh <issue-number> --require-ownership` to create worktrees.** On any refusal, stop this attempt; never retry without the flag or add `--force-claim` to bypass ownership. This helper script ensures:
- Correct path (`$WORKTREE_ROOT_DIR/issue-{number}`; worktree root default `.loom/worktrees`, or the `LOOM_WORKTREE_ROOT` / `worktree.root` override)
- Prevents nested worktrees
- Consistent branch naming
- Sandbox compatibility

```bash
# CORRECT - Use the helper script
./.loom/scripts/worktree.sh 84 --require-ownership || exit 1

# WRONG - Don't use git worktree directly
git worktree add .loom/worktrees/issue-84 -b feature/issue-84 main
```

### Why This Matters

1. **Prevents Nested Worktrees**: Helper detects if you're already in a worktree and prevents double-nesting
2. **Sandbox-Compatible**: Worktrees under the worktree root (default `.loom/worktrees/`) stay within workspace
3. **Gitignored**: the default `.loom/worktrees/` is already gitignored
4. **Consistent Naming**: `issue-{number}` naming matches GitHub issues
5. **Safety Checks**: Validates issue numbers, checks for existing directories

### Worktree Workflow Example

```bash
# 1. Claim an issue
gh issue edit 84 --remove-label "loom:issue" --add-label "loom:building"

# 2. Create worktree using helper
./.loom/scripts/worktree.sh 84 --require-ownership || exit 1
# -> Creates: .loom/worktrees/issue-84   (default root; an override places it under <worktree-root>/issue-84)
# -> Branch: feature/issue-84

# 3. Capture the worktree ABSOLUTE path ONCE (see warning below) — resolve the
#    worktree root the way worktree.sh placed it, in the same shell invocation
source ./.loom/scripts/lib/worktree-root.sh || exit 1
WORKTREE_ROOT_DIR=$(loom_worktree_root "$(pwd -P)") || exit 1
WORKTREE_ABS="$(cd "$WORKTREE_ROOT_DIR/issue-84" && pwd)"
# -> e.g. /Users/you/repo/.loom/worktrees/issue-84 under the default root

# 3a. Assert it's really a managed worktree BEFORE any edit — the same two
#     checks guard-worktree-paths.sh applies to every Edit/Write/Bash write
#     it confines (#4178):
[[ -f "$WORKTREE_ABS/.loom-managed" ]] || echo "FATAL: no .loom-managed sentinel"
[[ "$(git -C "$WORKTREE_ABS" rev-parse --show-toplevel)" == "$WORKTREE_ABS" ]] || echo "FATAL: toplevel mismatch"

# 4. Do your work using ABSOLUTE paths (implement, test, commit)
#    - Write/Edit: pass "$WORKTREE_ABS/<file>"
#    - Bash:       git -C "$WORKTREE_ABS" ...  OR  cd "$WORKTREE_ABS" && <cmd>
# ... work work work ...

# 5. Push and create PR from the worktree.
#    ALWAYS ./.loom/scripts/create-pr.sh, never a bare `gh pr create` (#6074):
#    it adopts an already-open PR for this branch instead of failing, and it
#    survives the GitHub App permission window that made `git push` succeed
#    while `gh pr create` returned 403 — see builder-pr.md § "Creating the PR".
git -C "$WORKTREE_ABS" push -u origin feature/issue-84
./.loom/scripts/create-pr.sh --title "fix: ..." --body "..." --label "loom:review-requested"

# 6. Worktree cleanup is automatic - DO NOT manually delete worktrees
# Worktrees are cleaned up automatically when PRs merge or by loom-clean
```

### CRITICAL: `cd` Does NOT Persist Across Tool Calls

**The harness resets your working directory between tool calls.** A `cd
.loom/worktrees/issue-N` in one Bash call does **not** carry over to the next
Write, Edit, or Bash call — the next call starts back at the main repo root.
If you rely on a persisted `cd` and then use a repo-relative path, your file
operation lands in the **main worktree** instead of your issue worktree,
silently contaminating main (#3513, recurrence of #2802).

**Do this instead:**

1. Capture the worktree's absolute path **once**, right after creating it —
   resolve the worktree root and `cd` in the same shell invocation:
   ```bash
   source ./.loom/scripts/lib/worktree-root.sh || exit 1
   WORKTREE_ROOT_DIR=$(loom_worktree_root "$(pwd -P)") || exit 1
   WORKTREE_ABS="$(cd "$WORKTREE_ROOT_DIR/issue-N" && pwd)"
   ```
2. Use absolute paths for **every** file-mutating operation thereafter:
   - **Write / Edit tools** — pass the full path `"$WORKTREE_ABS/path/to/file"`.
     These tools have no cwd; the path you give is the path written.
   - **Bash** — either re-assert `cd "$WORKTREE_ABS" &&` at the **start of each
     file-mutating invocation**, or use `git -C "$WORKTREE_ABS" ...` and
     absolute paths. Never assume an earlier `cd` is still in effect.
3. Before committing, verify your changes are in the worktree and main is clean:
   ```bash
   git -C "$WORKTREE_ABS" status        # changes should be HERE
   ./.loom/scripts/check-main-clean.sh  # backstop: exits 3 if main is dirty
   ```

**A guard denial is not a signal to retry via a different tool.** Two
independent PreToolUse guards confine writes to your worktree while any
managed worktree exists: `guard-worktree-paths.sh` on the Edit/Write matcher,
and `guard-destructive-generic.sh` on the Bash matcher for the common write
idioms (`>`/`>>` redirection, `tee`, `sed -i`, `cp`/`mv`) (#4178). If one
denies, the fix is always to re-derive `$WORKTREE_ABS` and use it — never to
fall back from Edit/Write to a Bash write (or vice versa) for the same target.
That fallback is exactly how sweep #4063 escaped worktree isolation and edited
live guard hooks in the main checkout.

### Collision Detection

The worktree helper script prevents common errors:

```bash
# If you're already in a worktree
./.loom/scripts/worktree.sh 84 --require-ownership || exit 1
# -> ERROR: You are already in a worktree!
# -> Instructions to return to main before creating new worktree

# If directory already exists
./.loom/scripts/worktree.sh 84 --require-ownership || exit 1
# -> Checks if it's a valid worktree or needs cleanup
```

### Working Without Worktrees

**You start in the main workspace.** Only create a worktree when you claim an issue and need isolation:

- **NO worktree needed**: Browsing code, reading files, checking status
- **CREATE worktree**: When claiming an issue and starting implementation

This on-demand approach prevents worktree clutter and reduces resource usage.

## Shelving work and recovering edits

Linked worktrees share `refs/stash`. Two Builders using raw `git stash` can
pop or drop each other's edits (#4821).

- **Save a patch.** Run `./.loom/scripts/worktree.sh snapshot <issue-number>`.
  It writes staged and unstaged tracked changes to
  `<worktree-root>/.snapshots/issue-<N>-<timestamp>.patch` and leaves your
  edits in place. Add `--include-untracked` to capture new text files too.
  A `Binary files … differ` line contains no bytes for `git apply` to restore.
  Keep a separate, verified copy of each such file before removing the worktree.
- **Compare against a clean baseline.** Run
  `./.loom/scripts/worktree.sh stash-push <issue-number>`. It saves tracked
  edits under `refs/loom/stash-baseline/issue-<N>` and resets that worktree
  to HEAD. Add `--include-untracked` to move new files aside too. Run the
  baseline check in the issue worktree, then run
  `./.loom/scripts/worktree.sh stash-pop <issue-number>` to restore the edits
  and any files moved aside, even if the check failed (#5217).
- **Compare against a baseline in the main checkout.** Use
  `./.loom/scripts/worktree.sh stash-push main` and
  `./.loom/scripts/worktree.sh stash-pop main`. This pair uses
  `refs/loom/stash-baseline/main` and leaves the shared stack alone (#6076).

Inside a managed worktree with a second managed worktree active, the guard
denies raw stash creation (`git stash`, `git stash push`, `git stash save`)
before anything changes. Its message gives the helper commands for your issue.
Raw `git stash pop`, `drop`, and `clear` ask for confirmation when the stack
is at risk, including in main. A headless Builder cannot answer that prompt (#5754).

### Replay quarantined edits

`check-main-clean.sh --quarantine` uses the shared stash to rescue edits from
the main checkout. On exit 4, use the **commit SHA** printed on the
`Rescue ref` line so another stash cannot change which edits you replay.
Inspect the paths. If they all belong to the issue, apply the patch in its
worktree.

```bash
git -C "<MAIN_ROOT>" stash show --include-untracked --name-status "<rescue-sha>"
git -C "<MAIN_ROOT>" stash show --include-untracked --binary -p "<rescue-sha>" |
  git -C "<WORKTREE_ABS>" apply -
```

A raw `git stash pop` in main would put the edits back in the checkout you just cleaned.

## Handling Merge Conflicts in Worktrees

When your feature branch has conflicts with main, you have two options depending on the severity of divergence.

### Option 1: Resolve Conflicts in the Worktree (Recommended)

For minor conflicts or small divergence from main:

```bash
# In the worktree. Merge unless the repo allows rebase; unknown = merge (#10771)
BRANCH=$(git branch --show-current)
BRANCH_UPDATE=$(loom-daemon branch-update strategy) || BRANCH_UPDATE=merge
if [ "$BRANCH_UPDATE" = rebase ]; then  # rebase rewrites: pin the lease first (#9487)
  LEASE=$(loom-daemon push-lease pin-flag --branch "$BRANCH" --local-ref "refs/heads/$BRANCH") || exit 1; fi
git fetch origin main
if [ "$BRANCH_UPDATE" = rebase ]; then git rebase origin/main; else git merge --no-ff -m "Merge origin/main into $BRANCH (Builder: sync with main)" origin/main; fi

# If conflicts occur: edit the files, `git add <resolved-files>`, then
# `git commit --no-edit` (merge) or `git rebase --continue` (rebase)

# Version-bearing-file sync gate (#7168, #7341, #7743). If it
# fires your branch carries a version-bearing edit. Never hand-patch VERSION/CLAUDE.md/etc
# or `version.sh bump` -- `git checkout origin/main -- <files>`, commit, re-gate.
if [ -x ./.loom/scripts/version-check-gate.sh ] && ! ./.loom/scripts/version-check-gate.sh --fix-hint "then push."; then
  echo "Version-bearing files out of sync after update (see BLOCKER:/Fix: above) - revert, never bump"
  exit 1
fi

# Merge: plain push (rejected = fetch + merge again, never force). Rebase: the pinned lease.
if [ "$BRANCH_UPDATE" = rebase ]; then git push "$LEASE" origin "HEAD:$BRANCH"; else git push origin "HEAD:$BRANCH"; fi
```

**When to use this approach:**
- Few files have conflicts
- Conflicts are straightforward to resolve
- Your changes are relatively small

### Option 2: Create a Fresh Worktree (For Significant Divergence)

If conflicts are too complex or main has changed significantly:

```bash
git diff --binary HEAD > ~/my-changes.patch   # 1. save tracked changes (copy untracked files separately)
cd /path/to/main/repo                         # 2. back to the main repository
source ./.loom/scripts/lib/worktree-root.sh || exit 1   # resolve the worktree root (default .loom/worktrees)
WORKTREE_ROOT_DIR=$(loom_worktree_root "$(pwd -P)") || exit 1
git worktree remove "$WORKTREE_ROOT_DIR/issue-XX" --force   # 3. remove the stale worktree
git branch -D feature/issue-XX                # 4. delete the old branch
git fetch origin main                         # 5. fetch latest main
./.loom/scripts/worktree.sh XX --require-ownership || exit 1 # 6. fresh worktree from updated main
cd "$WORKTREE_ROOT_DIR/issue-XX"              # 7. re-apply: cherry-pick, patch, or reimplement
```

**When to use this approach:**
- Many files have conflicts
- Main has diverged significantly (many commits ahead)
- Conflicts are in areas you didn't intentionally change
- Easier to reimplement than untangle

### Never Do This

**Don't delete worktrees manually with `git worktree remove`**
- Running `git worktree remove` while your shell is in the worktree corrupts shell state
- Even `pwd` will fail with "No such file or directory" errors
- Use `loom-clean` for safe cleanup (handles edge cases)
- Worktrees auto-cleanup when PRs merge

**Don't switch to the main repository directory to work on features**
- Always work in worktrees for isolation
- Main should stay clean and on the default branch

**Don't create branches directly in main**
- Always use `./.loom/scripts/worktree.sh` to create branches
- Prevents nested worktree issues

**Don't leave a detached process running after your session ends**
- It outlives the sweep, holds files open in a worktree that is auto-removed on
  merge, and loads the host with work no owner can be found for.
- **Never `launchctl submit`**: its jobs are **KeepAlive**, so launchd re-runs a
  one-shot script every time it exits, forever (#8478: 25 orphaned `ngspice`,
  load 58, 12h of suppressed dispatch).
- Long compute → the repo's batch backend, or scoped to fit the session, or
  the recorded capability or transient-capacity wait described in `builder.md` and `.loom/docs/long-running-compute.md`.

**Never `git push --force`, and never a bare `--force-with-lease`**
- A bare lease trusts `refs/remotes/origin/<branch>`, shared by every worktree: a sibling's fetch makes it silently overwrite their push (#9487). Pin it (`loom-daemon push-lease pin-flag`)
- Merge mode (`loom-daemon branch-update strategy`, #10771): never force at all

### Preventing Merge Conflicts

To minimize conflicts in the first place:

1. **Sync frequently**: before significant work, update from `origin/main` as in Option 1
2. **Keep PRs small**: smaller PRs = fewer conflicts = faster merges
3. **Communicate**: on shared areas, coordinate with other builders
4. **Sync before PR** — a required gate (#7668): `builder-pr.md` § "Pre-Push
   Rebase: Sync with `origin/main`", run immediately before `git push` / opening the PR.

## Claiming Workflow (Parallel Mode)

A queue scan and a parallel dispatch use the same [claim guard and issue lease](../SKILL.md#argument-handling). A losing manual queue scan can select the next eligible candidate. A numbered dispatch reports its refusal and ends. Before taking additional queue work, honor any stop signal from your coordinator (`signal.sh check "$AGENT_ID"`).

## Installed Loom files

### Never run `resync-installed.sh` against main; mirror inside your worktree (#4563, #11291)

**Do not run `./.loom/scripts/resync-installed.sh` bare or with `--allow-worktree`
mid-issue**: it resolves installed `.loom/` against the **primary** checkout, so
from the issue worktree (`$WORKTREE_ROOT_DIR/issue-<N>`; root default
`.loom/worktrees`) it writes into **main** (invisible in your
`git status`; `check-main-clean.sh` quarantines it). A refusal (exit `1`) means
stop. `--output` does not help either: it stages a copy of the *primary's*
`defaults/`, not your unmerged edits.

In `2AMLogic/loom` the installed mirrors are tracked and CI requires them current
before merge (`check-hooks-defaults-parity.sh`, `check-dangling-links.sh`). So when your diff touches one, update it by hand
**inside your worktree** (paths via `$WORKTREE_ABS`):

- `defaults/hooks/X.sh` -> `cp -p defaults/hooks/X.sh .loom/hooks/X.sh`
- new `defaults/docs/X.md` -> `ln -s ../../defaults/docs/X.md .loom/docs/X.md`
- roles, scripts: `.loom/roles`, `.loom/scripts` are directory symlinks; nothing to do
- skill copies: `loom-daemon generate-agent-skills`

Then run the parity scripts above. Consumer repos: next section.

### Never fix an installed Loom file in place (consumer repos)

Outside `2AMLogic/loom` itself, `.loom/hooks|scripts|roles|docs|bin/` and
`.claude/commands/loom/` are resync-refreshed copies of Loom's `defaults/`. An
in-place fix there is reverted by the next resync — or, if you *added* the file,
orphaned with no upstream counterpart — silently, after your PR merges. Only two
dispositions are valid:

1. **Upstream it** — PR `2AMLogic/loom`'s `defaults/<same relative path>`; the
   fix returns via the normal `chore: resync installed Loom surfaces` commit.
2. **Pin it** — add the path to that repo's `.loom/resync-ignore`, with a comment
   saying why and which upstream PR retires the pin if it is temporary.

**The tell is a fix you are re-applying because a resync reverted it.** Meeting
that a second time means only upstreaming or pinning will make it stick — change
strategy, do not repeat the edit. Adding a file under those prefixes needs the
same decision made explicitly, not by default. Full rule:
`.loom/docs/repo-owned-files.md`.
