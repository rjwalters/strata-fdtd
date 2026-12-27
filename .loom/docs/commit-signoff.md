# Commit sign-off (DCO): roles never attest it

Some repositories require a [Developer Certificate of Origin](https://developercertificate.org/)
(DCO) sign-off on **every** commit: a `Signed-off-by: Name <email>` trailer,
produced by `git commit --signoff`. It is enforced by a required status check:
the DCO App's own `DCO` check, or a GitHub Actions job that verifies commit
trailers.

## Policy (operator ruling 2026-10-25, #13089)

**No role attests a DCO sign-off.** A `Signed-off-by:` trailer is a human's
certification of origin; an agent cannot give it. Builder, Doctor and every other
role therefore:

- never pass `--signoff` / `-s` (including on `--amend` and rebase re-authoring);
- never write a `Signed-off-by:` trailer by hand;
- **route to the operator instead.** When an agent-authored PR's base branch
  requires a **DCO gate** — a required check that the decision below ties to the
  DCO App or to a job that enforces the trailer — apply `loom:operator` with a
  comment saying an operator-signed replacement is needed, **before** any Judge or
  Doctor pass.

The `commit.signoff` knob in `.loom/config.json` and the `CONTRIBUTING.md` /
`DCO`-file heuristic that used to make the roles sign off are retired. A repo that
still sets `commit.signoff` gets no behavior change from it.

## A required check is a DCO gate only on evidence, never on its name

A required check **named** `dco` or `sign-?off` (case-insensitive) is only a
*candidate*. In one chip-design project, the required `signoff` job ran DRC
and LVS checks and passed on commits without a trailer. Routing on its name
sent the PR to `loom:operator` and left Judge's finding unresolved.

## Checking an open PR

Set `PR_NUMBER` to the open PR number. Run the command from its repository
checkout, or pass `--repo OWNER/REPO` to select the base repository. The
daemon returns `DCO_GATE=proceed` on Gitea so its existing handoff continues.
On GitHub it reads the base branch and current head. It matches each required context by
name and by its configured publisher (ruleset integration or classic branch
protection app). A requirement that accepts any publisher matches by name.

```bash
loom-daemon forge dco-gate "$PR_NUMBER"
```

| Evidence for a required context | Action |
|---|---|
| The DCO App publishes the matching run. | `DCO_GATE=operator`. Request an operator-signed replacement. |
| A matching run fails a sign-off verification step, or a failure annotation reports a missing or invalid sign-off. | `DCO_GATE=operator`. The check may cover earlier PR commits even when the current tip is signed or is a merge. |
| A matching run passes on an unsigned non-merge head. | This context permits unsigned work. Continue checking any other required contexts. |
| Current evidence for a candidate is inconclusive, including a pending run or an unrelated failure. | Consult the 15 most recent base commits, newest first. For each remaining candidate, a matching DCO App run or sign-off verification failure counts on any commit. A pass from another publisher counts only on an unsigned non-merge commit. |
| Reads succeed and no candidate establishes a DCO requirement. | `DCO_GATE=proceed`. Continue the handoff or repair. |
| A necessary forge read fails or returns unreadable data. | The command exits nonzero and reports the failed read. Pause the handoff and retry or report the error. |

The daemon uses Git’s trailer parser to determine whether a commit carries a
`Signed-off-by:` trailer. Only a trailer in that block counts.

A failed step named `DCO check` is ambiguous. The daemon looks for a failure
annotation identifying a trailer defect. A GPG signature error that mentions
a valid `Signed-off-by` trailer leaves the DCO requirement undecided.
A warning or notice about DCO metadata supplies no failure evidence. If CI
assessment independently finds a job log that explicitly requires a missing
`Signed-off-by:` trailer, use the same operator handoff.

## Routing recipe

```bash
gh pr edit <PR> --add-label "loom:operator"
./.loom/scripts/post-comment.sh <PR> --body "DCO required: agent-authored commits carry no sign-off (operator ruling 2026-10-25, #13089). An operator-signed replacement PR is needed."
```

The operator signs the work off and opens the replacement; the agent PR is closed.
