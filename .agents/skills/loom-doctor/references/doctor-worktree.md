<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/doctor-worktree.md for skill loom-doctor.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Doctor — PR Worktree Isolation, Occupied Yield & Scope Discipline

> **Reference file for [`doctor.md`](../SKILL.md)**.

## CRITICAL: PR Branch Isolation (Always Use a Worktree)

**Never run `gh pr checkout <N>` in the orchestrator's main worktree.** Doing so switches the orchestrator's `HEAD` to the PR branch and can leave behind untracked files from the PR when you switch back — see issue #3358 for a concrete incident.

### Occupied worktree: yield, never reset (#9401)

After `lease pr claim` succeeds and **before** `worktree.sh`/`pr-worktree.sh`,
`gh pr checkout`, a snapshot or any reset: if the PR's worktree already exists,
look for a live process whose cwd is inside it and is not your own session (an
in-session Doctor may hold it with no lease). Any line printed = occupied:

```bash
WT="$(cd "${WORKTREE_PATH:?Run the metadata check below first}" 2>/dev/null && pwd -P)"; S="${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}"
for p in $([ -n "$WT" ] && pgrep -u "$(id -u)"); do
  c=$(readlink "/proc/$p/cwd" 2>/dev/null || lsof -a -p "$p" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')
  case "$c" in "$WT"|"$WT"/*) q=$p; while [ "${q:-1}" -gt 1 ] && [ "$q" != "$S" ]; do q=$(ps -o ppid= -p "$q" | tr -d ' '); done
    [ "$q" = "$S" ] || ps -o pid=,command= -p "$p";; esac
done
```

**Occupied → yield**: `lease pr release`, drop any `loom:treating` you added,
post `Doctor yielding: live process in <WT> (pid <pid>: <command>) with no PR
lease; worktree left untouched.` and stop — no snapshot, reset or checkout.
**Cannot probe** (no `pgrep`, or neither `/proc` nor `lsof`): treat a dirty
worktree as occupied; a clean one may proceed.

Run the selection below in Bash from the primary checkout. Set `PR_NUMBER`
to the claimed PR number. Resolve its base repository from the primary
checkout's origin and retain `PR_REPO` for subsequent forge reads. A failed read, invalid head ref or
repository identity, or cross-repository flag that contradicts that identity
stops selection before any worktree or checkout action.

Only a verified same-repository `feature/issue-N` branch can use the issue
worktree. Use the dedicated PR helper for other verified heads. Stop if the
helper reports a collision or otherwise fails.

```bash
# PR worktree selection
unset WORKTREE_PR WORKTREE_ABS ISSUE_NUM WORKTREE_PATH
[[ "$PR_NUMBER" =~ ^[0-9]+$ ]] || exit 1
ORIGIN_URL=$(git remote get-url origin) || exit 1
PR_REPO=$(gh repo view "$ORIGIN_URL" --json url --jq '.url | sub("^https?://"; "")') || exit 1
[[ "$PR_REPO" =~ ^([[:alnum:].-]+/)?[[:alnum:]_.-]+/[[:alnum:]_.-]+$ ]] || exit 1
BASE_OWNER="${PR_REPO%/*}"
BASE_REPO="${BASE_OWNER##*/}/${PR_REPO##*/}"
PR_HEAD=$(gh pr view "$PR_NUMBER" --repo "$PR_REPO" \
  --json isCrossRepository,headRefName,headRepository) || exit 1
PR_BRANCH=$(jq -ers --arg base "$BASE_REPO" '
  select(length == 1) | .[0]
  | select((.isCrossRepository | type) == "boolean")
  | . as $pr
  | .headRepository.nameWithOwner | strings
  | select(test("^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,99}/[a-zA-Z0-9_.][a-zA-Z0-9_.-]{0,99}\\z"))
  | select((split("/")[1]) as $repo | $repo != "." and $repo != "..")
  | select(((ascii_downcase) != ($base | ascii_downcase)) == $pr.isCrossRepository)
  | $pr.headRefName | strings | select(test("[[:cntrl:]]") | not)
' <<<"$PR_HEAD") || exit 1
git check-ref-format "refs/heads/$PR_BRANCH" || exit 1
source ./.loom/scripts/lib/worktree-root.sh || exit 1
WORKTREE_ROOT_DIR=$(loom_worktree_root "$(pwd -P)") || exit 1
if jq -e '.isCrossRepository == false' <<<"$PR_HEAD" >/dev/null &&
   [[ "$PR_BRANCH" =~ ^feature/issue-([0-9]+)$ ]]; then
  ISSUE_NUM="${BASH_REMATCH[1]}"
  WORKTREE_PATH="$WORKTREE_ROOT_DIR/issue-$ISSUE_NUM"
else
  WORKTREE_PATH="$WORKTREE_ROOT_DIR/pr-$PR_NUMBER"
fi
```

Run the occupied-worktree check above for `WORKTREE_PATH` before continuing.
Use the same shell, still in the primary checkout.

```bash
if [[ -n "${ISSUE_NUM:-}" ]]; then
  GH_REPO="$PR_REPO" ./.loom/scripts/worktree.sh "$ISSUE_NUM" || exit 1
  cd "${WORKTREE_PATH:?}" || exit 1
  gh pr checkout "$PR_NUMBER" --repo "$PR_REPO" || exit 1
else
  GH_REPO="$PR_REPO" ./.loom/scripts/pr-worktree.sh "$PR_NUMBER" || exit 1
  cd "${WORKTREE_PATH:?}" || exit 1
  git symbolic-ref -q --short HEAD >/dev/null || exit 1
fi
WORKTREE_ABS=$(pwd -P) || exit 1
WORKTREE_PR="$PR_NUMBER"
# End PR worktree selection
```

Both worktree paths get a `.loom-managed` sentinel and are auto-cleaned by `merge-pr.sh` on merge.

**Detached `pr-<N>` is read-only for Doctor (#14403).** If `pr-worktree.sh` exits `0` but leaves `pr-<N>` **detached** (the PR's branch is checked out in the primary clone), do not edit or commit there: a plain `git push` cannot land from a detached HEAD, and a commit on it has no surviving ref once the worktree is removed. Stop, release the PR lease and `loom:treating`, and route or park the PR instead (same review-only rule as `judge.md`).

Detect it with a command, not by reading the helper's output (a caller may have suppressed it): after `pr-worktree.sh` returns, `git -C .loom/worktrees/pr-<N> symbolic-ref -q --short HEAD` exits non-zero when `pr-<N>` is detached. A detached HEAD equals the PR head sha, so "Verify the pin" does not catch it.

### Expected worktree state after setup (#4823)

For a `feature/issue-<N>` branch, `worktree.sh <N>` fetches `origin/feature/issue-<N>`
first: if that remote branch already exists (the normal case for a Doctor cycle —
the Builder already pushed it and opened the PR), the worktree's local branch is
created **tracking that remote branch**, not branched fresh from
`origin/$DEFAULT_BRANCH`. So after `worktree.sh <ISSUE_NUM>` returns, the worktree
HEAD should already equal the PR's current head commit:

```bash
git -C .loom/worktrees/issue-<ISSUE_NUM> rev-parse HEAD
gh pr view <PR_NUMBER> --json headRefOid --jq '.headRefOid'
# the two commit SHAs above should match
```

A mismatch means this worktree can be stale or have independent commits.
Verify the named branch and exact forge head before advancing it.

**Run the check, don't just eyeball it (#6257).** `worktree.sh <ISSUE_NUM>`'s own
"directory already exists" fast path now performs this same fetch-and-compare and
prints a warning on drift, but a Doctor session that reuses an already-`cd`'d
worktree from an earlier phase of the same sweep (no fresh `worktree.sh` call in
between) does not get that warning re-run. Verify explicitly, immediately before
making any edits — **pin the worktree path once into `WORKTREE_ABS` and use
`git -C "$WORKTREE_ABS" ...` for every check, never a bare `git status`/`git
rev-parse` relying on an earlier `cd`**, which silently redirects later commands
meant for another directory (#6373: a Judge reported a worktree and the main
checkout clean from one `cd`'d `git status`):

```bash
WORKTREE_ABS="$(pwd -P)"   # already in the isolated worktree; PR_NUMBER names the PR
PR_HEAD=$(gh pr view "$PR_NUMBER" --json headRefName,headRefOid,isCrossRepository) || exit 1
PR_HEAD_REF=$(jq -er '.headRefName | strings | select(length > 0)' <<<"$PR_HEAD") || exit 1
PR_HEAD_SHA=$(jq -er '.headRefOid | strings | select(test("^[0-9a-f]{40}$"))' <<<"$PR_HEAD") || exit 1
[ "${CLAIM_HEAD_SHA:-$PR_HEAD_SHA}" = "$PR_HEAD_SHA" ] || { echo 'PR head moved. Re-evaluate the PR.'; exit 1; }
WT_HEAD_SHA=$(git -C "$WORKTREE_ABS" rev-parse HEAD) || exit 1
WT_STATUS=$(git -C "$WORKTREE_ABS" status --porcelain) || exit 1
WT_BRANCH=$(git -C "$WORKTREE_ABS" symbolic-ref --quiet --short HEAD || true)

ISSUE_NUM=
if jq -e '.isCrossRepository == false' <<<"$PR_HEAD" >/dev/null &&
   [[ "$PR_HEAD_REF" =~ ^feature/issue-([0-9]+)$ ]] && [ -n "$WT_BRANCH" ]; then
    [ "$WT_BRANCH" = "$PR_HEAD_REF" ] || { echo 'Unexpected local branch. Stop recovery.'; exit 1; }
    ISSUE_NUM="${PR_HEAD_REF#feature/issue-}"
fi
if [ -n "$WT_STATUS" ]; then
    if [ -n "$ISSUE_NUM" ]; then
        (cd "$WORKTREE_ABS" && ./.loom/scripts/worktree.sh snapshot "$ISSUE_NUM" --include-untracked) || exit 1
    fi
    echo 'Preserve the dirty worktree and stop recovery.'
    exit 1
fi

if [ -n "$ISSUE_NUM" ]; then
    PR_TRACKING_REF="refs/remotes/origin/$PR_HEAD_REF"
    WT_UPSTREAM=$(git -C "$WORKTREE_ABS" rev-parse --symbolic-full-name '@{upstream}' 2>/dev/null || true)
    if [ "$WT_HEAD_SHA" != "$PR_HEAD_SHA" ] || [ "$WT_UPSTREAM" != "$PR_TRACKING_REF" ]; then
        git -C "$WORKTREE_ABS" fetch --no-tags origin "+refs/heads/$PR_HEAD_REF:$PR_TRACKING_REF" || exit 1
        FETCHED_SHA=$(git -C "$WORKTREE_ABS" rev-parse --verify 'FETCH_HEAD^{commit}') || exit 1
        CURRENT_SHA=$(gh pr view "$PR_NUMBER" --json headRefOid --jq '.headRefOid') || exit 1
        [ "$FETCHED_SHA" = "$PR_HEAD_SHA" ] && [ "$CURRENT_SHA" = "$PR_HEAD_SHA" ] || {
            echo 'Fetched branch or current PR head differs from the pinned head. Stop recovery.'
            exit 1
        }
        git -C "$WORKTREE_ABS" merge-base --is-ancestor HEAD "$FETCHED_SHA" || {
            echo 'Preserve the local commits before recovery.'
            exit 1
        }
        WT_STATUS=$(git -C "$WORKTREE_ABS" status --porcelain) || exit 1
        [ -z "$WT_STATUS" ] || exit 1
        git -C "$WORKTREE_ABS" merge --ff-only "$FETCHED_SHA" || exit 1
        [ "$(git -C "$WORKTREE_ABS" rev-parse --verify "$PR_TRACKING_REF")" = "$FETCHED_SHA" ] || exit 1
        git -C "$WORKTREE_ABS" branch --set-upstream-to="$PR_TRACKING_REF" "$PR_HEAD_REF" || exit 1
    fi
fi

WT_HEAD_SHA=$(git -C "$WORKTREE_ABS" rev-parse HEAD) || exit 1
WT_STATUS=$(git -C "$WORKTREE_ABS" status --porcelain) || exit 1
[ "$WT_HEAD_SHA" = "$PR_HEAD_SHA" ] && [ -z "$WT_STATUS" ] || exit 1
```

Proceed with editing once the final checks pass. The recovery uses the fetched
commit object that matches both forge reads and sets tracking only after a
successful fast-forward. The `+` refreshes only the named remote-tracking ref when its
cache is stale. The local branch advances by fast-forward after verification.

For a dirty worktree, the refusal is the disposition: the snapshot (when one was
taken) preserved the WIP as a patch under
`<worktree-root>/.snapshots/issue-<N>-<UTC-timestamp>.patch`. In the PR comment
name only the relative `.snapshots/issue-<N>-<UTC-timestamp>.patch` under the
managed worktree root; keep the absolute path (the helper's `patchPath` output
carries the workstation username and directory layout) and the patch contents
local, never pasted into the PR. Then stop, release the PR lease
and `loom:treating`, and park the PR instead (same shape as the
detached-`pr-<N>` read-only rule, #14403).

For a fork or a nonstandard head, use the existing `pr-worktree.sh` route and
check the exact head and clean state there. The named `origin` recovery
applies only to the matching same-repository issue branch. If the dedicated
checkout already has local changes or commits, preserve it before refreshing.
The detached-checkout rules above still apply.

For divergence, leave the local tip in place and report it. In a separately
authorized manual recovery, preserve the old tip under a named backup ref and
save any worktree changes first. Fetch and verify the named remote branch
against the current forge head again before using `git reset --hard` to that
verified commit and setting its upstream.

If you also need to state that the main checkout is clean (e.g. after
resolving a contamination scare), name `$WORKTREE_ABS` and the main-checkout
path explicitly in that claim, and check the main checkout with
`./.loom/scripts/check-main-clean.sh` — never a second bare `git status` in
the same session.

### Never use bare `git stash` for ad-hoc WIP (#4821)

`refs/stash` is **one stack shared across every linked worktree of the
repo**, so a concurrent Builder or Doctor in another worktree can pop or drop
**your** stash entry (or you theirs), silently swapping or discarding
uncommitted work (kicad-tools PRs #4524/#4526).

**Use `./.loom/scripts/worktree.sh snapshot <issue-number>` instead** — it
writes your WIP as a patch file under
`<worktree-root>/.snapshots/issue-<N>-<timestamp>.patch`, scoped to your own
worktree, so there is no shared stack to collide on.

**For a "clean baseline vs. my diff" comparison** `snapshot` is *not* enough
(it does not reset the working tree). Use
`./.loom/scripts/worktree.sh stash-push <issue-number>`, run the baseline
check, then `./.loom/scripts/worktree.sh stash-pop <issue-number>` (#5217).
It anchors your WIP to a **per-issue** ref (`refs/loom/stash-baseline/issue-<N>`),
never `refs/stash`, so no concurrent builder's stash can land between your
push and pop — and, unlike raw `git stash pop`, it does not trip the
`stash-scope` ask that would stall a headless sweep.

**Enforced (#5754):** with a second managed worktree active, a raw stash
*create* (`git stash`, `push`, `save`) is **denied** by the guard; the deny is
lossless and names the exact replacement command, so rerun with it.
`git stash pop` / `drop` / `clear` stay an *ask*, not a deny, on purpose —
once WIP is on `refs/stash`, popping it is the only way to get it back.

---

## CRITICAL: Scope Discipline

Tie each hunk to the review finding, CI failure or conflict you are repairing. Include necessary tests, fixtures or documentation. Leave unrelated refactoring and pre-existing defects outside the patch. Report a separate finding with evidence.

### Never fix an installed Loom file in place (consumer repos)

Outside `2AMLogic/loom` itself, `.loom/hooks|scripts|roles|docs|bin/` and
`.claude/commands/loom/` are resync-refreshed copies of Loom's `defaults/`. An
in-place fix there is reverted by the next resync — or, if you *added* the file,
orphaned with no upstream counterpart — silently, after the PR merges. Only two
dispositions are valid:

1. **Upstream it** — PR `2AMLogic/loom`'s `defaults/<same relative path>`; the
   fix returns via the normal `chore: resync installed Loom surfaces` commit.
2. **Pin it** — add the path to that repo's `.loom/resync-ignore`, with a comment
   saying why and which upstream PR retires the pin if it is temporary.

**The tell is a fix being re-applied because a resync reverted it** (a
`restore … reverted by resync` commit subject). Meeting that a second time means
only upstreaming or pinning will make it stick — change strategy, do not repeat
the edit. A file added under those prefixes needs the same decision made
explicitly, not by default. Full rule: `.loom/docs/repo-owned-files.md`.

### Resync PR whose findings are all in upstream-matching files (#16050)

On a resync PR (`chore: resync installed Loom surfaces` or the daemon's `chore(loom): resync installed Loom to v`, #17039), a finding in a file byte-identical to the upstream release is neither fixed here, pinned, nor routed to the operator: file it upstream and hand the PR back (operator rulings 2026-11-29 and 2026-12-06). The proof and the hand-back are in:

| File | Load when |
|---|---|
| [`resync-pr-upstream-defects.md`](./resync-pr-upstream-defects.md) | The PR title begins `chore: resync installed Loom surfaces` or `chore(loom): resync installed Loom to v` and a finding sits in a copied Loom file |

### Scope Verification

Review the staged hunks in the verified PR worktree. For each one, identify the finding, CI failure or conflict that it fixes or tests. Would the finding still be fixed and verified with this hunk removed? Unstage unrelated changes and preserve other contributors’ work.
