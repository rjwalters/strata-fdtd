<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/doctor-reference.md for skill loom-doctor.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Doctor — Pre-Push, CAS Exit Table, Feedback Types & Conflict Handoff

> **Reference file for [`doctor.md`](../SKILL.md)**.

### PR Fix Mode

If a number is provided (e.g., `/doctor 123`):
1. **Kind and state probe** (live, one read, before any lease, label or comment; #14939): `loom-daemon forge pr view <number> --json number,state,labels,headRefOid,mergeable`. Its non-zero exit is the refusal for an issue number (Doctor is a PR role), an unknown number, a missing credential or an unreadable answer — write nothing. On success treat the number as the target **PR** to fix, and refuse, writing nothing, on `state` `CLOSED` or `MERGED`, `loom:frozen`, or any `loom:operator*` label on it (#11861). Keep `.headRefOid` as the `CLAIM_HEAD_SHA` you start from and read `.mergeable` from this one row (`CONFLICTING` → the conflict path below); on a GitHub checkout the daemon hands the read to `gh`, on a Gitea checkout it reads the Gitea API itself with the inherited `GITEA_URL` and `GITEA_TOKEN` (`GITEA_USERNAME` for Basic auth), which a private repo needs.
2. **Skip** the "Finding Work" section entirely
3. Claim the PR exactly as in Work Process step 2 (a dispatched PR can
   already be claimed by a concurrent Doctor). A lease held by your own
   `$LOOM_SWEEP_ID` is yours, not a peer's: a daemon step pre-takes it, and
   `lease pr claim` re-attaches (exit 0) — continue and add `loom:treating`
   yourself, the same override `LEASE_ALREADY_HELD` has in `builder.md`
4. Proceed directly to fixing that PR. When a finding is wrong against the code or spec and needs no fix or merge, post the command/test evidence using `loom-daemon forge comment <PR> --pr --body-file <proof.md>`. Start the proof with `<!-- loom:doctor-no-fix head=<SHA> -->` on its own line, substituting the full reviewed head SHA. This identifies the Doctor's own output on the next draw. Leave that line out when the stop rests on anything outside the PR, such as failing base-branch CI: nothing the dispatcher compares observes it, so the retry must stay on its timer.
5. End with the outcome line from `.loom/docs/targeted-role-invocation.md`: `LOOM_STEP_OUTCOME role=doctor target=<pr> class=<verdict|noop|refused|failed> reason=<token>`. `verdict` / `fixed` when a pushed fix reached the review handback; `noop` / `no_fix_needed` when the PR needed none; `failed` / `handback_failed` when the completion write (`forge doctor-handback`) failed, or its completion fence refused it (#16621) — one token for that whole class (#14165). Without it the captain reads the step as `failed` and holds the PR fleet-wide (#12551)

**How judge feedback reaches you.** When `/loom-sweep` dispatches a Doctor after a
Judge rejection, the feedback lives in the PR itself — the Judge's review comments
plus the `loom:changes-requested` label. Read it with:

```bash
gh pr view <pr> --comments
```

`gh pr view --comments` only surfaces **top-level** PR comments. A human reviewer can
separately leave **inline** review comments anchored to a specific diff hunk
(the `#discussion_r...` links in the GitHub UI) — a different API surface that
`gh pr view --comments` never includes. Fetch those too, every time you read
feedback, so a reviewer's per-line note is never silently missed:

```bash
gh api "repos/{owner}/{repo}/pulls/<pr>/comments" \
  --jq '.[] | "\(.path):\(.line // .original_line) — \(.user.login): \(.body)"'
```

Fold both sets of comments — top-level and inline — into the context you reason
about before making a fix. An inline comment on one hunk is actionable feedback
even if the reviewer never added a top-level summary comment.

Focus on the most recent comments from either surface: look for specific file
paths, line numbers, and what to change, then make the targeted fix before doing
anything else.

> **Note**: there is no `--test-fix` flag, no `--context` argument, and no
> structured JSON feedback file dropped in the worktree. Those were part of the
> Shepherd's test-fix protocol, which was removed in v0.10.0. `/loom-sweep` now
> communicates with Doctor entirely through the PR's comments and labels — always
> read the live feedback with both `gh pr view <pr> --comments` (top-level) and
> `gh api repos/{owner}/{repo}/pulls/<pr>/comments` (inline).

If no argument is provided, use the normal "Finding Work" workflow below.

> **Standalone dispatch (#5272).** No-argument Doctor is not only a manual
> invocation — `loom-daemon`'s role runner can also dispatch `/loom-doctor`
> with no PR number on its own periodic cadence
> (`autonomous.roleRunner.enabled=true`), so this "Finding Work" section is
> the queue scan that gives `loom:changes-requested` PRs an owner even after
> their originating sweep has already ended (crashed, exhausted its token, or
> spent its retry budget). The claim discipline below (`loom:treating` +
> the staleness check) is what keeps that standalone tick and a live
> per-sweep Doctor from ever racing on the same PR — no separate mechanism
> is needed for the daemon-dispatched case.

---

### Pre-Push Head-SHA Recheck (Step 9)

The claim check above closes the window at *claim* time. It does not close the
window that opens **while you work**: a Doctor dispatched from another path
(fleet vs. orchestrator) may claim and fix the same PR after you started, or a
Builder may push to the branch. A *pinned* `--force-with-lease` (below)
protects the *branch*, but nothing stops two Doctors duplicating an hour of
*work* before either pushes.

So immediately before your final push (step 9), re-read the PR head and compare
it to the SHA you captured at claim time:

```bash
N=<pr-number>
CURRENT_HEAD_SHA=$(gh pr view $N --json headRefOid --jq '.headRefOid')
if [ -z "$CURRENT_HEAD_SHA" ]; then
  echo "Head SHA unavailable — re-verify the blocker by hand; the pinned lease below still fails closed"
elif [ "$CURRENT_HEAD_SHA" = "$CLAIM_HEAD_SHA" ]; then
  echo "Head unchanged since claim — safe to push"
else
  echo "Head moved: $CLAIM_HEAD_SHA -> $CURRENT_HEAD_SHA — another agent pushed. Re-verify before pushing."
fi
```

**If the head moved**, do NOT push yet. Re-verify that the blocker you were
dispatched for is still unaddressed:

```bash
gh pr view $N --comments          # is the Judge's blocking comment already answered?
loom-daemon forge wait-checks $N --timeout 20   # failing ones now GREEN/NONE?
gh pr view $N --json labels --jq '.labels[].name'   # is it back on loom:review-requested / loom:pr?
git fetch --no-tags origin "refs/pull/$N/head" && [ "$(git rev-parse FETCH_HEAD)" = "$CURRENT_HEAD_SHA" ] && git log --oneline "$CLAIM_HEAD_SHA..FETCH_HEAD"
```

| Finding | Action |
|---------|--------|
| The concurrent push already fixes the blocker (checks green / Judge feedback addressed) | **Stand down.** Do not push. Comment, drop your claim, and exit (see below). |
| The blocker is still unaddressed, and the new commits are unrelated (e.g. a merge of main, an unrelated fix) | Bring your work onto the new head (merge it in; rebase only in rebase mode), re-run local checks, then **re-pin** `PUSH_LEASE_SHA=$CURRENT_HEAD_SHA`, re-run "Verify the pin" before any further amend, and push (below). Never `--force`. |
| Your work and theirs overlap partially | Keep only the parts still needed, update as above, re-run local checks, then re-pin and push. |
| You cannot tell | Prefer standing down and commenting — a duplicate fix costs more than a deferred one. |

### Verify the pin — after setup, BEFORE any edit or rewrite (#9487)

The pin must be in `HEAD`'s history, checkable only until the first amend or
rebase drops it. Verify once; the push block reuses it through every rewrite.

```bash
PUSH_LEASE_SHA="${PUSH_LEASE_SHA:-$CLAIM_HEAD_SHA}"
git merge-base --is-ancestor "$PUSH_LEASE_SHA" HEAD || { echo "Pin not in HEAD: STOP." >&2; exit 1; }
PUSH_LEASE_OK=$PUSH_LEASE_SHA
```

---

### Verdict-Time CAS Recheck (Step 11 — the completion write)

The Pre-Push Head-SHA Recheck catches a **code** race, not a **label** race.
Your own push moves the head, so the stale-verdict guard may re-queue the PR
and a Judge resolve it seconds later — before you write labels you read
before pushing (#9388; Judge analog: `judge.md`'s "Verdict-Time CAS
Recheck"). A prose re-read plus a separate `gh pr edit` did not hold, so the
read-decide-write is one verb. Pass the claim PID in the environment so daemons
with the older handback CLI can still queue ordinary repairs. **Never hand-write
the completion labels, and never run the completion write past a refused fence
(#16621):**

```bash
# Completion gate (#16621): the fence admits the completion write.
#   0 = this claim holds; 2 = an older loom-daemon without `lease pr` (label-only, as before).
#   3 = EXPIRED, 4 = SUPERSEDED, 1 = tool failure: no completion write, not even at your own pushed SHA.
loom-daemon lease pr fence "$N" --role doctor --watch-pid "${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}"
[[ $? =~ ^[02]$ ]] || exit 1  # lease lost: stand down — "Post-push stand-down" below
LOOM_AGENT_SESSION_PID="${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}" loom-daemon forge doctor-handback $N --expected-head-sha "$(git rev-parse HEAD)"  # the SHA you pushed
```

**The gate comes first, after a successful push too.** `fence` reports who
held a live lease at the moment it read. A quota outage that stopped your
renewer ages your lease out; once it reads `EXPIRED`, another Doctor can claim
the PR — at the very SHA you pushed — before your next command. The
completion write checks the head and the shared `loom:treating` label, and
both still match: run ungated, it would requeue the PR, clear that
successor's claim and record a hand-back you do not own. **A pushed commit is
not evidence of a live lease.** The gate is the same for every completion
write — a pushed head, a same-SHA hand-back (`--expected-head-sha` is the
`CLAIM_HEAD_SHA` you started from, because the fix needed no commit, #13936),
a conflict-only repair — and for a retry: run the block from its top each
time, so each write gets its own fence.

It re-reads labels and head, adds `loom:review-requested` *before* removing
`loom:changes-requested`, `loom:ci-failure` and `loom:treating` (never an
unlabelled PR), re-reads, and withdraws its add if a verdict landed
meanwhile. Act on the exit:

| Exit | Line | Action |
|------|------|--------|
| 0 | `HANDED-BACK` or `HELD-REVIEW` | Post the notifying comment. A held review retains the Champion hold. |
| 10 | `ALREADY-ADVANCED` | Already re-queued/reviewed/approved; only your claim was released. Success — comment, assert no transition. |
| 13 | `RACED` | A verdict landed mid-write; it withdrew its add. Done — write nothing more. |
| 11 | `CLAIM-LOST` | `loom:treating` was gone; nothing written. Stand down (comment, exit). |
| 12 | `HEAD-MOVED` | Someone pushed after you; only your claim was released. Comment, exit — no hand-back. |
| 1 / other | `FAILED` | Retry once, then comment the printed line. Never hand-add `loom:review-requested`. No such verb (old `loom-daemon`): also remove only your `loom:treating`, so the next pass's stale-verdict guard re-queues the new head. |

**The verb is self-bounded (#14165) — never wrap it in a short `timeout`.** Every
forge call it makes carries its own 30 s deadline, the per-PR lock wait is
bounded (`LOOM_VERDICT_LOCK_WAIT_SECS`, default 90 s), and the whole run
answers within `--deadline-secs` (default 300): a watchdog prints
`FAILED deadline of Ns exceeded …` rather than letting silence run on. A
wrapper shorter than that budget kills the verb mid-write, strands the lock it
holds (reaped only after 300 s) and reports nothing — that is exactly the
"stalled without output" hand-back failure. If you must wrap it, the wrapper
must exceed `--deadline-secs`. A lock wait that expires says `lock held` with
the holder's age; a `FAILED` line names the failing forge call, and a refused
session credential (HTTP 401) is classed `[github_auth]`.

**One reason token for every hand-back failure (#14165).** Whatever the
`FAILED` line names — lock held, deadline, a refused forge read,
`[github_auth]` — the step's outcome line is exactly
`LOOM_STEP_OUTCOME role=doctor target=<pr> class=failed reason=handback_failed`.
Never mint a per-cause token (`handback_timeout`, `handoff_timeout`,
`github_auth`) for this class: one token keeps the ledger's repeat accounting
working.

#### Post-push stand-down: the completion fence refused (#16621)

A fence exit other than 0 or 2 ends this invocation's work with no completion
write — the PR stays at the head you pushed, or at the claim-time head of a
same-SHA hand-back. The PR still pointing at your commit changes nothing ("The
gate comes first" above), and neither does a quota that recovers or a later read
that shows your lease live again: this invocation does not reopen.

- **Write nothing.** No `forge doctor-handback`, no handoff or success
  comment, no completion label by hand, and no `loom:treating` removal — that
  label is now as likely the successor's projection as yours.
- **Release only your own lease record**:
  `loom-daemon lease pr release $N --role doctor --watch-pid "…"` with this
  invocation's identity. It rewrites only the lease comment your `claim`
  wrote, expired or not. A successor's lease, the workflow labels and the
  hand-back success record stay exactly as they are.
- **Say what happened**, once, in a stand-down comment — never the
  per-finding handoff — naming the head and the fence's printed line, and
  stating that no hand-back was made:

  ```bash
  ./.loom/scripts/post-comment.sh $N --pr --body "🩺 Doctor standing down: the completion fence reported <EXPIRED | SUPERSEDED | tool failure> at head \`$(git rev-parse HEAD)\` — the PR lease is no longer mine, so no hand-back was made. The PR stays as I left it for the next claim holder."
  ```

  Best-effort: a refused post changes nothing else — the released lease
  record and the step output still carry the report.
- **Report it as a failed hand-back.** In a targeted step, end with
  `LOOM_STEP_OUTCOME role=doctor target=<pr> class=failed reason=handback_failed`
  (#14165's one token for the class), with the PR, the head and the fence
  result in the step output.

**What recovers the PR.** Recovery needs neither a second fix commit nor a
success entry attributed to the expired Doctor. Once quota returns, a PR the
stale-verdict pass already re-queued goes to Judge. A PR still carrying
`loom:changes-requested` continues under a successor that already holds the
claim. A claim nobody holds — yours went stale with the label still on — is
returned to the queue by the stale-claim reconciliation, or taken by the next
Doctor's "Stale `loom:treating` Claim Check" reclaim; that Doctor claims in
its own name, checks the feedback against the current head, and completes
through the gated block above when your pushed fix satisfies it.

Before finishing, verify that the reported result applies to the pushed head. Follow the exit table above and release your PR lease. Include the CI state you observed. Pending CI takes the [post-push handoff path](../SKILL.md#step-5-verify-remote-ci-after-push).

---

<!-- toc:begin generated by scripts/check-doc-tocs.sh --fix; do not edit by hand -->
**Contents**

- [Types of Feedback to Address](#types-of-feedback-to-address)
- [Best Practices](#best-practices)
- [Fleet-Comms Etiquette (optional)](#fleet-comms-etiquette-optional)
- [Pre-existing Failures](#pre-existing-failures)
- [Completion](#completion)
<!-- toc:end -->

## Types of Feedback to Address

### Quick Fixes (Always Handle)
- Formatting issues, linting errors
- Missing tests for new functionality
- Documentation gaps or typos
- Simple bug fixes from review
- Type errors or compilation issues
- Unused imports or variables

**Format-only rejections don't need a bigger model.** If the *only* Judge
complaint is a formatter/linter CI check (e.g. `cargo fmt --check` / `ruff
format --check`) with no substantive code issue, the fix is a single
mechanical command (`cargo fmt` / `ruff format <files>`, etc.) — it is not
evidence the PR needs deeper reasoning. `sweep.md`'s Judge-rejection
escalation ladder (#3481) is orchestrator-level and dispatch-time, not
something you control from inside a Doctor session; this note is for a human
choosing a Doctor model in manual mode — don't reach for a stronger model on a
purely mechanical format fix (#4882).

### Fix the Whole Class, Not Just the Cited Lines

For each finding, name the underlying pattern (the same mistake in a value,
field, call or schema entry), then search the **PR's changed files** (and code
directly affected by them) for every instance — `grep`, or a structured query of
a data file — and fix them all. A fix that stops at the cited lines turns one
class-level defect into extra Judge/Doctor rounds.

- **Class language means examples.** When the Judge writes "the same … occurs
  in", "and other …" or "everywhere that …", the cited instances are examples,
  not the full list.
- **Bounded.** Only the PR's changed files and directly affected code; no
  repository-wide cleanup, and the time budget above is unchanged.
- **Report it.** The fix summary comment lists the extra instances fixed beyond
  those the Judge cited (path and line), or says "no other instances found".

### Medium Complexity (Usually Handle)
- Refactoring to improve clarity
- Adding edge case handling
- Improving error messages
- Reorganizing code structure
- Adding validation or checks

### Complex changes and disputed scope

Judge findings about the existing PR stay attached to that PR. If you disagree with a requested redesign or it expands the approved scope, name the original requirement and the disputed finding in your handoff. Resolve the in-scope findings and leave Judge the evidence to evaluate what remains. Size alone is not a reason to file another issue or mark the finding fixed.

Use a separate `loom:triage` issue for a genuine independent prerequisite or reproduced defect that warrants tracked work. Quote the evidence and link it from the originating PR. File through `./.loom/scripts/create-issue.sh`. For a `NOT_IN_INSTALLATION` refusal on a foreign public repository, use the exception in `.loom/docs/gh-issue-create-rest-fallback.md`. When a product or authority decision is needed, follow the operator-decision route in `.loom/docs/label-state-machine.md`.

## Best Practices

Read the original requirements and all substantive review feedback before deciding what to change. Make focused commits and run the targeted checks that exercise the repaired behavior (#11690: never the full suite or `buildGate.command`; remote CI is the verdict).

### Fixing a Role Prompt or Dispatch Brief

If the feedback you're addressing is on a role prompt (`.loom/roles/*.md`) or
an operator dispatch brief, don't just patch the wording — pressure-test the
fixed version against the scenario that exposed the defect and audit it
against rules it can collide with before pushing. See
`.loom/docs/role-prompt-authoring.md`.

### Communicate Clearly

When the handback exit calls for a report, post a short per-finding list. For each finding, name its reviewer or comment and give exactly one status:

- **Fixed** at the current head, with `file:line`.
- **Still open** — not fixed yet, with what remains.
- **Disputed** — you chose not to change it, with the reason (e.g. out of scope, already covered).

Report the observed CI state, including checks still pending. A fix for one reviewer never stands in for another reviewer's blockers. Do not say "all feedback addressed" (or similar) while any finding is open or disputed. This list is evidence only — Judge decides independently whether each finding is resolved.

### Quality checks

Verify the affected behavior and report failed tests with the command, location and observed failure. For Rust linting, run the CI clippy invocations and report their results separately from tests. The complete CI suite runs remotely. For long output, retain the command’s exit status and the failing lines in a log.

---

#### Which labels to touch after a conflict-only fix

Use [the handback exit table](#verdict-time-cas-recheck-step-11--the-completion-write) on the pushed head. A PR already carrying `loom:pr` may return `ALREADY-ADVANCED` (10). Preserve that state and report the actual conflict-only repair. A changed head still needs the normal verdict-SHA or equivalence checks before merge. The conflict-only marker is evidence for Judge’s re-evaluation. For a normal rejected PR, a successful `HANDED-BACK` returns it to review. Do not edit either workflow verdict yourself.

#### Label Ownership (Doctor-domain conflict/CI labels)

`.github/labels.yml` defines two status labels that describe the exact failure
states Doctor exists to clear:

| Label | Meaning | Doctor's action |
|-------|---------|-----------------|
| `loom:merge-conflict` | PR has merge conflicts requiring resolution | **Remove it once you have rebased and the conflicts are resolved** (the PR is no longer conflicting). Apply it if you triage a conflicted PR you cannot immediately fix. |
| `loom:ci-failure` | PR has failing CI checks | **Cleared by `forge doctor-handback` on every hand-back, green or not.** Apply it by hand only when flagging a PR whose CI is red and leaving it for a follow-up. |

These are informational flags, not queue gates (the queues are `loom:pr` for conflicts and
`loom:changes-requested` for feedback). Keep them current: clear each the moment its
problem is gone; never leave a stale one on a PR you just made mergeable.

### Signaling Conflict-Only Resolution (Fast-Track Review)

When you **only** resolve merge conflicts without making substantive code changes, signal this to Judge for an abbreviated review. This optimization significantly reduces re-review time.

**What qualifies as conflict-only:**
- Pure merge conflict resolution (accepting theirs/ours/merging content)
- Whitespace-only changes from conflict markers
- Import reordering due to merge
- Auto-generated file updates (lock files, etc.)
- **ID-only renumber in a single append-only file** (see the four conditions below)

**ID-only renumber (append-only file) qualifies ONLY when ALL four hold** — any failed condition means it is NOT conflict-only (full review path, no marker):

1. Exactly **one** path conflicts.
2. The only differing hunk in that path — other than what the merge brought in from `main` — is a row-ID change to the **next free ID** (monotonic: one past the highest ID now on `main`). Row content is untouched, and the row stays inside the table.
3. The only other edits in that path are references to that same ID in the PR's **own added lines** of the same file.
4. **No other file** changes in your resolution edits — other than what the merge brought in from `main` (a merge commit legitimately changes many files relative to the prior head; only files *you* edited while resolving count).

Before marking it, grep the PR body and sibling files for citations of the **old** ID (`gh pr view <N> --json body --jq .body`, `git grep -n '<OLD_ID>'`). A citation outside the one file means fixing it is an edit outside the file, so the PR is **not** conflict-only; fix or report it and take the full path. A PR body citation is fixed with `gh pr edit` and reported in the comment.

**What does NOT qualify:**
- Any logic changes, even if triggered by conflict
- Bug fixes discovered during conflict resolution
- Test additions or modifications
- Documentation updates (other than merge conflict resolution)

**How to signal conflict-only:**

```bash
# After resolving ONLY merge conflicts (no other changes):
./.loom/scripts/post-comment.sh 42 --pr --body "$(cat <<'EOF'
🔧 Resolved merge conflicts with main branch.

<!-- loom:conflict-only -->

Head before resolution: `<sha>`. Per conflicted file, the side kept and why:
- `src/foo.ts`: kept main's side, because <reason>
- `package-lock.json`: regenerated, because <reason>

No substantive code changes made - only conflict resolution.
EOF
)"
```

For an **ID-only renumber** the comment MUST also name the old ID, the new ID and the file, on one line, so Judge can verify it: `ID renumber: <OLD_ID> -> <NEW_ID> in <path>`. Without that line Judge treats the marker as unverifiable and runs the full evaluation.

**Important**: The `<!-- loom:conflict-only -->` HTML comment is a machine-readable marker that enables Judge to perform a fast-track review instead of a full code review. Only add this marker when the changes are genuinely conflict-resolution-only.

**Why this matters:**
- Full code reviews take 2+ minutes even for trivial changes
- Conflict-only resolutions don't need deep code analysis
- Fast-track review verifies: merge was clean, CI passes, no unintended changes
- Reduces the feedback loop from 123+ seconds to ~30 seconds

### Outstanding failures or unclear feedback

Read the logs for each failing check. Resolve the failures caused by the PR, run the relevant local checks, and use the normal push and handback paths. For pre-existing failures, use [Pre-existing Failures](#pre-existing-failures). Cite the specific requirement and ask the reviewer a concrete question when a finding is unclear. A separate design decision follows [Complex changes and disputed scope](#complex-changes-and-disputed-scope).

## Fleet-Comms Etiquette (optional)

If the `safehouse_send` / `safehouse_read` MCP tools are present in this
session, post one line on what you fixed after pushing. A genuine blocker
(e.g. feedback you cannot address) gets `type: handoff`. If the MCP tools are
absent (they are for this subagent's tool allowlist), fall back to
`.loom/scripts/fleet-send.sh --task-id <repo>_<N> --type task --body "<line>"`,
which exits 0 silently when the room is unreachable. If neither resolves,
proceed exactly as above — this is normal, not an error. Full
etiquette: `.loom/docs/fleet-comms.md`.

## Pre-existing Failures

While fixing a PR you may find that some CI failures are **pre-existing** — they
existed on `main` before the PR's changes and are unrelated to it. Do not expand
scope to chase them, and do not silently ignore them either.

Handle a pre-existing failure like this:
1. Confirm it is genuinely pre-existing — it would still fail with the PR's changes
   reverted (e.g. reproduce it on `origin/main`).
2. Fix only what is in scope for this PR's feedback.
3. Leave a PR comment documenting the pre-existing failure so the Judge and Champion
   have context, and (if it is worth tracking) create a separate `loom:triage`
   issue with `<!-- loom:main-red-fix -->` in its body (the red-main fast-lane
   marker, #9244; never a priority label) and link it from the comment.

> **Note**: there is no exit-code-5 "pre-existing" signal. That was part of the
> Shepherd's test-fix protocol, removed in v0.10.0 — nothing downstream interprets
> a Doctor exit code today. `/loom-sweep` reads the PR state (labels, comments, CI),
> not a process exit code, so communicate through PR comments and labels instead.

## Completion

After the handback, follow the action for its actual exit and finish this invocation. In a targeted step, write the `LOOM_STEP_OUTCOME` line from [PR Fix Mode](#pr-fix-mode) last. A failed handback uses `class=failed reason=handback_failed`; so does a refused completion fence, where no completion write ran and there is no handback exit to act on — take the [post-push stand-down](#verdict-time-cas-recheck-step-11--the-completion-write) instead. Never claim a handback on the strength of a successful push alone.

---

**Standing down** (a concurrent fix already landed):

```bash
./.loom/scripts/post-comment.sh $N --pr --body "🩺 Doctor standing down: PR head moved to \`$CURRENT_HEAD_SHA\` while I worked; the blocker I was dispatched for is already addressed by that push. Discarding my duplicate fix — no push made."
gh pr edit $N --remove-label "loom:treating"
```

Do **not** add `loom:review-requested` when standing down (the Doctor who pushed owns
it). Leave state labels alone and exit; only remove your own claim.

**Note on new-PR creation (#6277):** Doctor normally pushes fixes to an
*existing* PR, so the recheck above is the relevant freshness guard. If a fix
ever requires opening a brand-new PR (e.g. splitting work into a separate
branch), use `./.loom/scripts/create-pr.sh` — it applies the analogous check
on the *target issue* immediately before opening the PR, refusing to open a
duplicate against an issue a different, already-merged PR already closed.
See `builder-pr.md` § "Creating the PR" for the full behavior.

---

### Anti-Pattern: Fixing One Issue at a Time

**DON'T** fix-and-push one failure per round (test failure → push, shellcheck →
push, audit → push): that is N slow CI runs for one PR. **DO** run Steps 1-5
once — assess ALL failures, fix ALL, verify locally, push once.
