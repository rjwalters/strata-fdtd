<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/judge-worktree.md for skill loom-judge.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Judge — PR Branch Isolation & Worktree-Aware Code Access

> **Reference file for [`judge.md`](../SKILL.md)**.

## CRITICAL: PR Branch Isolation (Always Use a Worktree)

**Never run `gh pr checkout <N>` in the orchestrator's main worktree.** Doing so switches the orchestrator's `HEAD` to the PR branch and can leave behind untracked files from the PR when you switch back — see issue #3358 for a concrete incident. This applies to every checkout call site in this document: fallback-queue evaluation, DIRTY-PR automated-rebase attempts, trivial-fix commits, and any ad-hoc `gh pr checkout` you run while reviewing.

Run [Before Running `gh pr checkout`](#before-running-gh-pr-checkout) for every PR.
Only a verified same-repository issue branch can reuse its existing builder
worktree. For all other verified heads, use `./.loom/scripts/pr-worktree.sh <PR_NUMBER>`.

**Honor the helper result.** Exit `0` means `pr-<N>` is ready. A nonzero exit
ends selection. On a collision, keep the named holder untouched and use
`git merge-tree` or `gh pr diff` for read-only evidence if needed. If the
primary clone holds the PR branch, the helper creates a detached `pr-<N>` at
the PR head. Use it for review, record its SHA in the verdict, and leave it
unmodified. **Never** invent a `judge-*` or `review-*` directory or use
raw `git worktree add` or bare `gh pr checkout` to continue after a refusal.

The helper writes a `.loom-managed` sentinel for merge cleanup.

---

## Worktree-Aware Code Access

**CRITICAL: When a sweep runs the judge phase for an issue it also built, the builder worktree at `.loom/worktrees/issue-N` still exists. Running `gh pr checkout` will fail because the branch is already checked out in that worktree.**

### Before Running `gh pr checkout`

Run the selection below in Bash from the primary checkout. Set `PR_NUMBER`
to the PR number and `PR_REPO` to the checkout's origin repository
(`OWNER/REPO`, or `HOST/OWNER/REPO` on GitHub Enterprise). Use the same
repository for subsequent Forge reads. A failed read, invalid head ref or
repository identity, or cross-repository flag that contradicts that identity
stops selection before any worktree or checkout action.

On a verified same-repository issue branch, reuse an existing worktree and
verify it below. For other verified heads and when the issue checkout is
absent, enter the dedicated PR worktree only after the helper succeeds.

```bash
# PR worktree selection
unset WORKTREE_PR WORKTREE_ABS ISSUE_NUM
[[ "$PR_NUMBER" =~ ^[0-9]+$ ]] || exit 1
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
fi

if [[ -n "${ISSUE_NUM:-}" && -d "$WORKTREE_ROOT_DIR/issue-$ISSUE_NUM" ]]; then
    cd "$WORKTREE_ROOT_DIR/issue-$ISSUE_NUM" || exit 1
else
    GH_REPO="$PR_REPO" ./.loom/scripts/pr-worktree.sh "$PR_NUMBER" || exit 1
    cd "$WORKTREE_ROOT_DIR/pr-$PR_NUMBER" || exit 1
fi
WORKTREE_ABS=$(pwd -P) || exit 1
WORKTREE_PR="$PR_NUMBER"
# End PR worktree selection
```

### Verify the Worktree Matches the PR Before Using It (#6257)

**Reusing an existing builder worktree is a `cd`, not a checkout — nothing about it re-verifies the worktree still reflects the PR.** A worktree left behind by an earlier Builder/Judge/Doctor pass can drift: local `HEAD` can sit behind the PR's actual pushed tip (a later push from another session never pulled into this copy), leftover uncommitted WIP from an interrupted session can still be sitting in the tree, and (per #6095/#6100) the branch's upstream tracking ref can be pointed at the wrong remote branch. `worktree.sh`'s upstream-tracking correction and drift check run on its own invocation — **not** automatically just because you `cd` into a directory that already exists, so do not assume either already happened.

Immediately after the `cd` above, before any evaluation touches the code —
**pin the worktree path once into `WORKTREE_ABS` and use `git -C
"$WORKTREE_ABS" ...` for every check below, never a bare `git status`/`git
rev-parse` that relies on the `cd` still being in effect.** A `cd` earlier in
the same shell session persists for every command that follows it in that
session, including a later, unrelated command you intended for a *different*
directory (e.g. the main checkout) — that silent redirection is exactly what
made a prior Judge falsely report both a worktree and the main checkout clean
from a single `cd`'d `git status` (#6373). `-C` makes the target directory
explicit in the command itself, so it can't be hijacked by a stale `cd`:

```bash
WORKTREE_ABS="$(pwd -P)"   # already in the isolated worktree; PR_NUMBER names the PR
PR_HEAD=$(gh pr view "$PR_NUMBER" --json headRefName,headRefOid,isCrossRepository) || exit 1
PR_HEAD_REF=$(jq -er '.headRefName | strings | select(length > 0)' <<<"$PR_HEAD") || exit 1
PR_HEAD_SHA=$(jq -er '.headRefOid | strings | select(test("^[0-9a-f]{40}$"))' <<<"$PR_HEAD") || exit 1
[ "${REVIEW_HEAD_SHA:?restore the recorded review head}" = "$PR_HEAD_SHA" ] || { echo 'PR head moved. Re-evaluate the PR.'; exit 1; }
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

Proceed with reviewing once the final checks pass. The recovery uses the fetched
commit object that matches both forge reads and sets tracking only after a
successful fast-forward. The `+` refreshes only the named remote-tracking ref when its
cache is stale. The local branch advances by fast-forward after verification.

For a dirty worktree, the refusal is the disposition: the snapshot (when one was
taken) preserved the WIP as a patch under
`<worktree-root>/.snapshots/issue-<N>-<UTC-timestamp>.patch`. Post a PR comment
ending with `<!-- loom:judge-note -->` (#13222 — an unmarked note trips the
Stale-Read Gate if you approve after read-only review); when a snapshot exists,
name only the relative `.snapshots/issue-<N>-<UTC-timestamp>.patch` under the
managed worktree root, keeping the absolute path (the helper's `patchPath`
output carries the workstation username and directory layout) and the patch
contents local, never pasted into the PR. Then fall back to read-only
review (`gh pr diff` / `git merge-tree`) per "PR Branch Isolation", or park the
PR per [judge-env-gap.md](./judge-env-gap.md).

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

If your evaluation also needs to state that the main checkout is clean (e.g.
confirming a contamination scare is resolved), name `$WORKTREE_ABS` and the
main-checkout path explicitly in that claim, and check the main checkout with
`./.loom/scripts/check-main-clean.sh` — never a second bare `git status` in
the same session.

### Why This Matters

When the sweep orchestrator drives an issue through Builder → Judge, the builder worktree persists. The branch `feature/issue-N` is already checked out there, so `gh pr checkout` fails with:

```
fatal: 'feature/issue-N' is already used by worktree at '.../issue-N'
```

Using the existing worktree directly is faster and avoids this error entirely.

### Worktree Scope

This check applies everywhere the judge would run `gh pr checkout`:
- **Step 5** of the evaluation process (primary code access)
- **Rebase workflows** (DIRTY merge state)
- **Trivial fix workflows** (when fixing minor issues directly)
