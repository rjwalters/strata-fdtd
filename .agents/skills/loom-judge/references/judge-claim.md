<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/judge-claim.md for skill loom-judge.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Judge — Cached Reads, Claim Arbitration, CAS Recheck, Verdict Markers & Fallback Queue

> **Reference file for [`judge.md`](../SKILL.md)**.

### Cached Forge Reads (`gh-cached`)

Concurrent Judges, sweep-dispatched Judges, and the 5-minute cron tick all
share **one** personal `gh` rate-limit budget (#4665), and they re-poll the
same queue listing over and over. Route those repeated reads through the
short-TTL cache wrapper; leave every correctness-critical read on plain `gh`.

Resolve the wrapper **once**, at the start of the session (immediately after
the environment check above):

```bash
# Falls back to plain `gh` when the wrapper is absent or its Python runtime is
# broken — the same probe merge-pr.sh uses. Nothing below depends on the cache
# existing; it is a budget optimization, never a correctness mechanism.
GH_READ="gh"
_ghc="$(git rev-parse --show-toplevel 2>/dev/null)/.loom/scripts/gh-cached"
if [[ -x "$_ghc" ]] && "$_ghc" --version >/dev/null 2>&1; then GH_READ="$_ghc"; fi
```

**Route through `$GH_READ` (cached, 30s TTL):**

- `gh pr list --label="loom:review-requested" …` — the primary queue, at every
  occurrence in Label Workflow, Primary Queue step 1, and [the fallback queue](./judge-fallback.md).
- The fallback queue's unlabeled-PR listing (`gh pr list --state=open …`).
- `gh issue list --search …` when repairing a PR description.

**Writes stay literal `gh` (or `post-verdict.sh`, which calls it) — then clear
the cache.** Never wrap `gh pr comment` / `gh pr edit` / `post-verdict.sh` in
`"$GH_READ"`: the destructive-command guard hooks pattern-match the *literal*
command text (e.g. the hard deny on `gh pr comment --body @path`, added after
that shape destroyed a Judge review on PR #4457), and a wrapped form slips
past them. Instead, drop the cache right
after your own mutation so your next cached read cannot return your own
pre-write state:

```bash
# After the guarded verdict command in Label Workflow succeeds:
"$GH_READ" --clear-cache   # local /tmp sweep — zero API cost
```

**Keep on plain `gh` (deliberately uncached — do NOT wrap these):**

| Read | Why it must be live |
|---|---|
| Pre-Iteration Environment Check (`gh repo view`) | Liveness probe — a cached success hides a broken environment |
| Stale `loom:reviewing` Claim Check (`claim-staleness.sh`: claim timeline + comment reads) | Claim arbitration — 30s of staleness is exactly the window a competing claim lands in (the script makes these reads itself; never re-issue them through the cache) |
| **Verdict-Time CAS Recheck** (`gh pr view $N --json labels`) | The entire mechanism is "observe writes that landed *during* my review"; a cached label set defeats it |
| `loom-daemon forge wait-checks` / `gh pr checks` + `gh pr view --json mergeStateStatus` before a verdict | Verdict gating — never approve on a stale green |

`gh pr checks` and `gh repo view` are passthrough inside the wrapper anyway, so
those two hold even if wrapped by accident; the rest rely on this list.

Full policy, TTL/invalidation semantics, and the manual verification steps:
`.loom/docs/gh-cached.md` (source: `defaults/docs/gh-cached.md`).

---

### PR Lease (Step 2, #9401)

A label is not a mutex: adding one already present is a silent no-op, so two
Judges could both "hold" `loom:reviewing` (#10994). `lease pr claim` publishes
a role-keyed lease comment (a Doctor's never contends), orders live leases by
comment id, and renews yours while your session lives
(`lease-record.md` § "PR-phase leases"). Same `--watch-pid` every call.

- **claim** exit **0** = held: add `loom:reviewing` (**2** = an older
  `loom-daemon` without `lease pr`: label alone, as before). **4** = a peer's
  live lease wins (a lost race posts your yield record), **5** = unreadable,
  any other code (**1** = `loom-daemon` failed to start) = unknown: never
  "label-only" — stand down before any worktree or label action; next PR.
- **fence** is in the Verdict-Time CAS Recheck below and before every push.
- **release** after the verdict write or any stand-down:
  `loom-daemon lease pr release <n> --role judge --watch-pid …`
  (pending CI: `--skip-reason ci-pending`).

### Verdict-Time CAS Recheck (MANDATORY immediately before every verdict-label write)

The Stale Claim Check above closes the race window at **claim time** (step 2).
It does not close the window that opens **while you review**: a full
evaluation (rebase, tests, CI wait) can run several minutes, and GitHub's
label API has no compare-and-swap — two Judges can each pass their own claim
check and then both still write a verdict label, because nothing re-validates
the PR's label state in between claim and write. This is exactly what
happened in the PR #4560 incident (2026-07-30): Judge B's approval write
landed 8 minutes into Judge A's still-fresh `loom:reviewing` claim, leaving
the PR carrying `loom:pr` **and** `loom:changes-requested` simultaneously
until Judge A manually corrected it — a state that would have let Champion
auto-merge a PR with an open rejection (see the mutual-exclusion invariant in
`.github/labels.yml`).

**Immediately before running ANY verdict-label-writing command in this
document** — the primary approve/reject write (Label Workflow, Step 6), the
DIRTY/merge-conflict fallback writes, the CI-failure rejection, the fast-track
approval, the minor-PR-description-fix approval, and the trivial-fix approval
— re-read the PR's current labels one more time:

```bash
: "${N:?claimed PR number required}"
# MUST be plain `gh` — NEVER "$GH_READ", and never a value carried over from an
# earlier read in this session. This recheck exists to observe label writes that
# landed WHILE you were reviewing; answering it from a 30s-old cache entry (or
# from memory) reinstates exactly the race it closes. See "Cached Forge Reads".
# One read serves both arms: the label state AND the head SHA your verdict is
# about to be stamped with (#5686).
# Lease fence first (row 2 below).
loom-daemon lease pr fence $N --role judge --watch-pid "${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}"; [[ $? =~ ^[02]$ ]] || { echo "CLAIM LOST" >&2; exit 1; }
CURRENT=$(gh pr view $N --json labels,headRefOid,baseRefOid) || exit 1
CURRENT_LABELS=$(printf '%s\n' "$CURRENT" | jq -r '[.labels[].name] | join(",")')
VERDICT_SHA=$(jq -er '.headRefOid | strings | select(test("^[0-9a-f]{40}$"))' <<<"$CURRENT") || exit 1
VERDICT_BASE_SHA=$(printf '%s\n' "$CURRENT" | jq -r '.baseRefOid')
```

Then decide:

| Condition | Verdict | Action |
|-----------|---------|--------|
| `loom:reviewing` is still present (your claim intact), neither `loom:pr` nor `loom:changes-requested` has appeared, **and** `$VERDICT_SHA` equals the head SHA you actually reviewed | **Safe** | Proceed with the verdict write as planned, stamping `$VERDICT_SHA` into the verdict comment's marker (see "Verdict SHA Marker" below). |
| The lease fence printed `CLAIM LOST`, or `loom:reviewing` was removed or replaced (e.g. reclaimed as stale by another Judge while you were still working) | **Claim lost** | **ABORT.** Discard your verdict — do not write any label. Post a short standing-down note ([judge-verdicts.md](./judge-verdicts.md) has the template). Do NOT re-add `loom:reviewing`. |
| The live head differs from the pinned review head (including the protected proof's head) | **Tree moved (#5686)** | **ABORT.** Discard the verdict. While you own the claim, drop only `loom:reviewing`, then release the lease and report `refused` / `head_moved`. [judge-verdicts.md](./judge-verdicts.md) has the note. |
| A verdict label (`loom:pr` or `loom:changes-requested`) is already present that you did not just write — except the `loom:pr` an independent second review was drawn for (Argument Handling step 2, #16709): it is not a race while it is still the only verdict label and `$VERDICT_SHA` is still the head that review checked | **Raced** | **ABORT.** Another Judge's verdict landed first. Discard your verdict and post a short note citing the label you observed — do NOT overwrite their verdict, even if you disagree with it (raise disagreement as a plain PR comment, not a second label write). |
| The `gh pr view` call fails or returns empty | **Unknown — fail safe** | Treat as raced/claim-lost: do NOT write the verdict. Retry the recheck once; if it still fails, abort and note the API failure rather than guessing. |

Use the `REVIEW_HEAD_SHA` captured before step 4b for both full reviews and docs-only approvals. A changed head requires a fresh evaluation from the start.

For a lost claim, a raced verdict or a moved head, use the marked standing-down notes in [judge-verdicts.md](./judge-verdicts.md).

**Pre-approval checklist** (verify before executing approval commands):
- [ ] I am posting my verdict through `./.loom/scripts/post-verdict.sh`, NOT a
      bare `gh pr comment`, NOT a bare `gh pr edit --add-label "loom:pr"`,
      and NOT `gh pr review` — it is the sole merge-gating writer (#12136)
- [ ] I understand `gh pr review --approve` WILL fail with "cannot approve your own PR"
- [ ] All CI checks pass (verified via `loom-daemon forge wait-checks`)
- [ ] I checked `gh pr view --json mergeStateStatus` for `CLEAN` or `BEHIND`. I review a `BEHIND` head as-is without pushing. On a strict base, the merge waits for `merge-pr.sh` to update the branch. [BEHIND guidance](./judge-merge-conflicts.md#behind-review-as-is-12063)
- [ ] I will NEVER call `gh pr review` in any form
- [ ] `post-verdict.sh` exited 0 (it applied the verdict label; on exit 8, follow its recovery instructions)
- [ ] If my review body came from a scratch file, the filename is namespaced by
      the PR/issue number (`review-<N>.md`, never a fixed name like
      `review.md` — wave subagents share one scratchpad, #6381), I passed it
      via `--body-file <path>` (`post-verdict.sh` also accepts `-` for stdin) —
      NEVER `--body @<path>` / `@-` (see the anti-pattern warning above —
      `post-verdict.sh` refuses those, and any empty, `-` or under-20-char
      body, #9258; do not rely on that as the review step) — and I re-fetched the posted comment (`gh pr view
      <number> --comments` or `gh api .../issues/<number>/comments`) to verify
      it renders my actual review prose, not a literal path string
- [ ] I passed the SHA from the Verdict-Time CAS Recheck above as
      `post-verdict.sh`'s third argument — the script stamps the
      `<!-- loom:verdict-sha ... -->` marker itself (see "Verdict SHA Marker"
      below); I do not need to (and should not) type the marker by hand

### Verdict SHA Marker (MANDATORY on every verdict comment)

A review verdict is a statement about **a specific tree**, not about a PR.
`loom:changes-requested` means "*this* code needs changes"; `loom:pr` means
"*this* code is approved". Neither claim survives the head SHA moving — but
before #5686 the *label* did, because nothing recorded which tree it covered.

**Incident this closes (rjwalters/repo#192, 2026-08-08)**: a correct
`loom:changes-requested` survived a rebase+force-push that made CI green, and
nothing re-queued the PR until an operator cleared the label by hand. The
inverse is the direction to fear: a `loom:pr` approval that survives a
force-push lets Champion auto-merge a tree **nobody approved**.

**Canonical spelling**: the marker's `verdict=` token is `approved` or
`changes-requested`; `post-verdict.sh` accepts and writes only those. Readers
(the staleness guard, `extract_latest_verdict_sha`) are lenient and also
tolerate `approve` / `request-changes` in a hand-posted marker (#12104) — never
emit those spellings yourself.

Use the [verdict writer in Label Workflow](../SKILL.md#label-workflow) for every merge-gating decision (#6382). Every **approval** also passes
`--review-started "$REVIEW_STARTED"` and one `--issue-body-sha "N=$HASH"` per linked issue
(the [Stale-Read Gate](./judge-reference.md#stale-read-gate-12614), #12614). `$VERDICT_SHA` is the `headRefOid` read
in the Verdict-Time CAS Recheck immediately above the write; `post-verdict.sh`
appends the marker itself —

```
<!-- loom:verdict-sha sha=<sha> verdict=approved -->
```

(or `verdict=changes-requested`; those two tokens are the only spellings you
emit) — so it is never typed as prose and cannot be dropped by mistake.

**This applies to EVERY verdict-label write, in this file and its sub-skills**,
not just the two in Label Workflow: the DIRTY/merge-conflict rejection, the
CI-failure rejection, the fast-track approval, the docs-only fast-path
approval, the minor-PR-description-fix approval, and the trivial-fix approval.
A verdict written without a marker is `UNVERIFIABLE` to every consumer — it
fails **safe** (kept, never force-cleared), so an unmarked stale approval keeps
exactly the pre-#5686 danger. Do not hand-write the comment for "just this
one" site.

**A markerless approval is lost work that HARD-STALLS the PR** (#12136): the
backstops (the Stale-Verdict Sweep below, `loom-daemon`'s
`reconcile_pr_verdicts`) re-queue it, never anchor it (#9258), because neither
knows which tree you reviewed. It never merges until re-posted through
`post-verdict.sh`. Bypassing it is never a shortcut.

**Only stamp genuine verdicts.** Stand-down notes, progress comments,
fallback-queue notes, and the stale-verdict notice itself are not verdicts and
must NOT carry this marker — stamping one would make a non-verdict look like a
verdict about the current tree.

The incident this closes, the lenient-reader spellings (#12104), the measured
marker-drop rate behind the backstops (#6319), and the distinct
`<!-- loom:ac-verified ... -->` marker: [judge-verdicts.md](./judge-verdicts.md)
(background; the rule above is complete without it).

### Stale-Verdict Sweep (run BEFORE the primary queue, every pass)

The marker above only helps if something acts on it. A PR whose verdict has
gone stale is, by construction, **not** in your primary queue — it carries
`loom:pr` or `loom:changes-requested`, not `loom:review-requested` — so
nothing would ever look at it again. Sweep those two queues first:

```bash
# Report-and-act gate; one call per candidate PR. Exit codes:
#   0 = FRESH (verdict matches current head), 10 = no verdict label,
#   11 = UNVERIFIABLE (no marker AND could not anchor — fail safe, kept),
#   12 = STALE (head moved, or an unmarked approval, #9258; re-queued on --clear),
#   13 = ANCHORED (unmarked changes-requested only; stamped at current head, #6319),
#   1 = gh/env error.
UNANCHORED=""; ANCHORED=""
for PR in $("$GH_READ" pr list --state=open --limit 200 --json number,labels \
    --jq '.[] | select([.labels[].name] | any(. == "loom:pr" or . == "loom:changes-requested")) | select(any(.labels[]?.name; . == "loom:frozen" or . == "loom:operator") | not) | .number'); do
  ./.loom/scripts/verdict-staleness-guard.sh "$PR" --clear --anchor
  case "$?" in
    13) ANCHORED="$ANCHORED #$PR" ;;
    11) UNANCHORED="$UNANCHORED #$PR" ;;
  esac
done
[ -n "$ANCHORED" ] && echo "ANCHORED (marker was missing, stamped at current head):$ANCHORED"
[ -n "$UNANCHORED" ] && echo "UNVERIFIABLE (still unanchored — do NOT trust these verdicts):$UNANCHORED"
```

**Do not write `|| true` here (#6319).** That is what this loop used to do,
and it discarded the one outcome that looks like success and is not:
`UNVERIFIABLE` means a verdict label is standing that *nothing can ever
invalidate*. Passing `--anchor` fixes most of them (the guard stamps the
marker on a rejection, writing no labels; an unmarked *approval* is STALE
and re-queued, never anchored, #9258), and the residual `11`s are exactly the PRs an operator
needs named — typically ones on a `loom:blocked` / `loom:operator` /
`loom:frozen` hold, where the guard deliberately declines to comment.

The guard removes the stale verdict label (plus its per-tree companions
`loom:ci-failure` / `loom:merge-conflict`), adds `loom:review-requested`, and
posts a comment naming the old and new SHAs so the transition is auditable
rather than a silent label flip. It refuses to clear a PR carrying
`loom:blocked` / `loom:operator` / `loom:frozen` — those are deliberate
holds, and un-parking them is not yours (or the guard's) to do; it still
reports `STALE` so you know not to trust the verdict. One hold is Champion's
own — `loom:pr` + `loom:blocked` with a standing `champion:hold-state` record
— and there the guard retires the stale approval and re-queues the PR with
`loom:blocked` left on (#15867): that is review work, served to you as
described under "Label Workflow" (review it normally, leave the hold on).

**Any head-SHA change invalidates the verdict** — there is deliberately no
force-push-vs-fast-forward detector. For a statement about a tree, an appended
commit is as much "not the tree I reviewed" as a rebase is.

**A PR the guard re-queues is now ordinary `loom:review-requested` work** —
pick it up through the normal primary queue on this same pass, with a full
fresh evaluation. Do not carry over any conclusion from the cleared verdict.

**Daemon backstop**: `loom-daemon`'s `claim_reconciliation` pass runs the same
decision (`reconcile_pr_verdicts`) on its periodic tick, so a stale verdict is
cleared even when no Judge pass happens to run. It also runs the same
anchoring remediation and counts every `UNVERIFIABLE` verdict it sees, so an
unmarked verdict cannot survive more than one tick unanchored (#6319; kill
switch `LOOM_VERDICT_ANCHOR=0`). This sweep is the fast path, not the only
path — see `daemon-reference.md` → "Stale-verdict reconciliation".

**This is a distinct concern from the stand-down/claim logic above.** Claim
staleness asks "is the *reviewer* still alive?"; verdict staleness asks "is
the *tree* still the one that was reviewed?". Do not conflate them, and do not
change the stand-down behavior to accommodate this sweep.

## Independent Second Review (#16709)

**Independent second review (#16709).** A protected PR (Champion's `loom:pr` + `loom:blocked` hold in `champion:protected-merge state=waiting` at the live head) needs two dispatch-bound approvals of one head from two different runtimes, and the daemon draws a Judge step for a held `loom:pr` PR whose proof is still incomplete on a runtime not yet counted. When `loom:pr` stands without `loom:review-requested`, run `loom-daemon forge verdict-proof <n> --protected-second-review`. It checks the dispatcher's own uncapped waiting-hold predicate and exits `10` (`LOOM-VERDICT-PROOF INCOMPLETE … head=<sha> runtimes=<list> <awaiting-second-runtime|no-attributed-approval>…`) only when this runtime may claim that protected review right now (either `awaiting-second-runtime` with `$LOOM_RUNTIME` absent from `<list>`, or `no-attributed-approval` with `runtimes=none` for the first dispatch-bound review of a waiting hold): claim exactly as step 2 (PR lease, then add `loom:reviewing`), review `<sha>` (the live head), and post through `post-verdict.sh`, whose gate posts a different-runtime (or first bound) approval of the same head instead of deduping it. Changes requested are posted as usual. Exit `0` (`NOOP`) keeps the no-op (`noop` / `already_judged`). Exit `1` (`UNREAD`, a forge read that could not answer) or an unsupported invocation (`2`, older daemon) is a failed probe, not a completed eligibility decision: report `failed` / `probe_failed`. Only a daemon-dispatched Judge counts toward the proof: an approval counts only when a daemon Judge step lease on the PR records the session and runtime, so an in-session run reviews for the record but never completes it.
