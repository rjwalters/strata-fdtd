# Pre-merge tree checks (`merge.treeChecks`, #10026)

PR CI tests "base + PR". It never tests "base + PR + every sibling PR that
merged since", so two PRs that each touch a shared surface (two migrations
taking the same numeric prefix, an exhaustive switch or mirrored vocabulary a
sibling extended) are green alone and red together; the collision surfaces only
on the push-to-main run, one merge too late.

`merge-pr.sh` is the one sanctioned merge path and the only point that can see
the real merge tree, so a repo may declare cheap checks to run against it.

## Configure

In `.loom/config.json`:

```json
{
  "merge": {
    "treeChecks": ["scripts/check-migration-prefixes.sh", "npm run typecheck"],
    "treeChecksTimeoutSecs": 120
  }
}
```

- **Unset or `[]`: strict no-op.** No daemon call, no fetch, no worktree, no comment.
- Each entry runs through `sh -c`, in order, with the merge tree as cwd. The
  first failure stops the run. `treeChecksTimeoutSecs` (default 120) bounds each
  check; a timeout is a failure.
- The environment is scrubbed to `PATH`, `HOME`, `CI=1` and
  `LOOM_MERGE_TREE_CHECK=1`: no forge tokens reach a check. Commands come from
  the repo's own committed config, trusted like any other config.
- `merge-pr.sh` takes one snapshot of the **merging checkout's** tree-check
  settings and passes it to the daemon. Edits to the PR's copy of
  `.loom/config.json` cannot disable the gate. A check that
  runs a repo script runs **the merge tree's** copy of it, i.e. the PR's code,
  on the host doing the merge, with that user's `HOME`. That is the same trust
  a Judge gives a PR when it runs its tests locally; do not opt in a repo that
  takes PRs from authors you would not run code from.

## What happens

`loom-daemon merge-pr tree-checks` fetches the base branch and `refs/pull/<N>/head`,
verifies the fetched head is the head being merged, builds the merge tree
(`git merge-tree --write-tree`, base + PR head), extracts it into a temporary
directory (removed on every exit path) and runs the checks there. The primary
checkout and issue worktrees are never touched.

| Result | Behaviour |
|---|---|
| all pass | merge proceeds |
| a check fails | `merge-pr.sh` exits non-zero before the merge API is called, prints the check's real output, and posts a PR comment naming the failing check |
| tree cannot be built / check cannot run (fetch failure, conflict, head moved, missing or older `loom-daemon`, malformed config) | refused, fail closed |
| `--allow-red-tree` | for a **failing** check: warns and records an audit comment, then proceeds (like `--allow-unapproved`). It does not override a gate that cannot run |
| `--dry-run` | reports the would-block; posts no comment |

With checks configured, the retry loop allows one merge attempt per pass.
If the forge reports that the base moved and the PR is still unmerged,
`merge-pr.sh` exits 5. For a merge already in progress (HTTP 405), it
waits and checks whether the concurrent merge finished. If the PR is still
unmerged, it exits 5. Re-run `merge-pr.sh` to fetch the current base and run
the checks before another merge attempt.

A GitHub App permission 403 makes the merge helper repeat the request with
a stronger credential, inside that one attempt. With checks configured, the
same checks run against the current base before each repeat. Another request
requires a passing check or a `--allow-red-tree` override, unchanged tree-check
settings, and a final PR read that matches the checked branch and commit.
`merge-pr.sh` exits 5 if any of those conditions cannot be verified, including
when the daemon cannot report the checked base SHA. The override and any failure
to post its audit comment are printed to stderr.

The forge request pins the head SHA only. The base can still move after the
initial checks or after a retry's final PR read, before the request reaches
the forge.

## What belongs in the gate

Only checks that **must see the merge tree** and **finish in seconds**: prefix
or uniqueness collisions, exhaustive-switch/vocabulary parity, a typecheck. The
full test suite stays on the push-to-main run; every merge pays this gate's
latency, and a slow gate stalls the queue.

## Dependencies must exist where `merge-pr.sh` runs

A merge tree is a clean extract, so untracked dependency directories are absent.
If the checkout running `merge-pr.sh` has a `node_modules/`, it is symlinked into
the temp tree, which is what makes `npm run typecheck`-style steps work. So
`node_modules` (or whatever your checks need on `PATH`) **must already exist
wherever `merge-pr.sh` runs** (loom-ui#1042). A check that cannot find its tools
fails, and the merge is refused.

Because the gate is opt-in per repo, there is no daemon version floor for repos
that do not set `merge.treeChecks`; once set, a host whose `loom-daemon`
predates the `tree-checks` verb refuses merges until it is rolled.
