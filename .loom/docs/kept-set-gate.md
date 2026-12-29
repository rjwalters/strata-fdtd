# The protected-file (kept-set) gate

A PR that changes a **protected file** merges only with approvals from two
different runtimes, or an operator's release, at the head being merged. #17672
puts that rule into code, in two steps so that no script reaches a host before
the daemon it needs.

**Enforced by this daemon:**

- `loom-daemon forge merge-queue step` asks the gate before it enqueues a PR.
  It reports `reason=kept_set` for a recorded hold,
  `reason=kept_set_unavailable` when it needs to retry a read or write, and
  `reason=head_moved` when the new head must be evaluated. The queue's required
  check also enforces the gate.
- `loom-daemon merge-pr kept-set` answers the same question for a caller.

**Not yet enforced:** `merge-pr.sh` does not call the gate, so a direct merge
still relies on Champion's prompt. The call, its prompts and its daemon version
floor follow once the fleet runs a release that carries the verb.

The ruling is #16708 / #16712.

## What is protected

The list is `KEPT_SET` in
`loom-daemon/src/fleet_sync/workspace_resync/waiver.rs`, the same one as
`KEPT_SET_PATTERNS` in `champion-pr-merge.md`: the merge gate and its prompts,
guard hooks, credential and token selection, installers and updaters, worktree
and branch deletion, label schema, migrations. Both the new and the **previous**
name of a renamed file count. No config narrows the list.

The patterns are broad on purpose (`*guard*`, `*account*`), and they match
against the whole path, so in a consumer repo a product file such as
`src/account_page.ts` is protected too.

## What lets a protected PR merge

Checked in this order, at the exact head SHA being enqueued or asked about:

| Basis | What it needs |
|---|---|
| `operator-release` | An operator's comment (not merely a trusted account) recording a release of this head (below), or of a head this one was reached from only by clean merges of the base branch |
| `resync-waiver` | `forge resync-waiver` finds the PR a byte-exact Loom resync (#13096) |
| `additive-migrations` | An opted-in `additiveMigrations` class clears the PR, and migrations are its only protected files (#13102) |
| `two-runtimes` | Two Judge approvals of this head, bound to sessions on different runtimes (`forge distinct-runtime-approvals`, #16709), and no permission increase |

A permission increase (`forge grant-widening`) is the operator's alone: it is
asked before either waiver, over the whole diff, and two approvals do not lift
it. Unreadable permission evidence waives nothing. The migrations class comes
from the dispatcher's policy (none when that is unresolved). Neither waiver is
available on Gitea. An approval of an older head never counts. A PR with
no protected file is admitted without any of these reads.

`loom:auto-merge-ok` and `--allow-unapproved` are **not** exceptions, and there
is no flag that skips the gate. It does not ask for the post-merge revert watch
(#16710) or `forge revert-safety`: Champion's full prompt still does, for its
own admission.

## What a refusal does

| Outcome | `merge-pr kept-set` | Written on the PR |
|---|---|---|
| Held: the evidence is not there, or the forge truncated the file list | exit `10`, `LOOM-KEPT-SET-HELD pr=N` | The hold, once per head |
| Unreadable: a read failed | exit `5`, `LOOM-KEPT-SET-UNREADABLE pr=N` | Nothing |
| The head moved | exit `3` | Nothing |

The hold is the ordinary Champion hold: `loom:blocked` beside `loom:pr`, a
reason-only park record, and a notice with a `champion:protected-merge` marker.
In that state the dispatcher sends a Judge on a runtime that has not approved
yet, and `--release-hold` accepts the PR. Another pass at the same head posts
nothing.

A hold the gate opened (`<!-- champion:kept-set-gate -->`) is the gate's to end:
when the evidence arrives, the next time the gate is asked it admits the PR and
clears it.
`loom-daemon champion-hold classify` prints `detail=kept-set` for one, which
marks it as such. On a hold Champion opened itself,
the gate only records the new head and Champion's release rules still apply.
A PR already parked for a dependency or by an operator keeps its existing park.
The queue removes the gate's label before posting the clearance, so a retry
can finish either write without clearing an independent hold.

Removing `loom:blocked` by hand does not satisfy the gate. The next time it is
asked it reads the evidence again and puts the label back.

## Releasing one as the operator

```bash
./.loom/scripts/merge-pr.sh <N> --release-hold
```

It records the release and merges. Where that flag is unavailable (Gitea), post
a comment with this line on its own, then run `merge-pr.sh <N>`:

```
<!-- champion:hold-released-by-operator head=<full head SHA> -->
```

The gate reads standalone release lines outside Markdown examples from an
operator's comment ([comment trust](comment-trust.md)). To carry the release
across a clean base merge, it verifies the merged parent's ancestry against
the base commit reported by the PR's forge.

**An operator release is the only way through** where two runtimes cannot
approve: an install whose Judges all run on one runtime, and any Gitea repo
(permission evidence is read only from GitHub, so it stays unproven there).

## The decision record

The queue comments what let a PR through, on enqueue and when an existing entry
receives a grant for its new head:

```
<!-- loom:merge-decision head=<sha> kept-set=<basis> -->
```

`<basis>` is `none` for a PR with no protected file, else a name from the table
above. Retrying the same grant is idempotent. A comment that could not be posted
is reported in the step's output.
