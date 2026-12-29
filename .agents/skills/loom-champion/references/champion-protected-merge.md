<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-protected-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Champion: Protected-Merge Safeguards (#16712)

A sub-step of [`champion-pr-merge.md`](./champion-pr-merge.md), asked from two places:
the `merge-risk` criterion's "Self-release" step 1, when the PR touches the kept set, and the
`critical-files` criterion's check-loop, for a critical-file hit no carve-out or class cleared.
Define the functions below once per pass, before the criteria run. The evaluation returns a decision for the two criteria. The hold recorder updates the dispatcher when an existing hold changes disposition.

## The ruling

Operator ruling (rjwalters, 2026-12-03, #16708): kept-set and critical-file merges stop going
through the operator. Automatic safeguards replace the human merge:

- **Before the merge**: two independent Judge approvals of the current head from **different
  runtimes** (#16709), and **all required CI green** on that head.
- **After the merge**: a watch on required `main` CI that **reverts automatically** on a red
  result traced to the merge (#16710).
- **The one human class**: a change that **widens** a credential's, App's or token's grant.
  It is defined mechanically, by `loom-daemon forge grant-widening` (below), never by judgement.
  Narrowing and equivalent grants, and refactors of the gate and its hooks, are not in it.
- A critical-file change takes this path only when it is **additive or cleanly revertible**,
  because the revert watch is its safeguard. `loom-daemon forge revert-safety` decides that per
  file; a change whose reversal it cannot establish waits for rework or evidence.

Everything else is unchanged. The kept set still disqualifies every
`champion.standingAuthorizations` class and every self-release at any confidence; this path is
a separate admission, not a class. Repo-declared critical paths
(`champion.extraCriticalPaths`), an operator-named release condition, and the ratification
hold (its own keys, `champion-ratification-hold.md`) are not touched by it. `judge-approval`,
`mergeable`, `recency` and `ci-green` still run and gate the merge as before.

## Order (each step can only stop the admission)

1. **Head pinned.** The head this pass judged (`headRefOid` of "0. PR facts"); a moved head
   waits.
2. **Permission increase → operator.** `loom-daemon forge grant-widening <pr> --head <sha>`.
   Exit 1 is the human class: `PROTECTED_MERGE_RESULT=OPERATOR`, with every reason it printed.
   It runs first, so a widening is named even when other evidence is missing, and a mixed diff
   with any increase goes to the operator. Exit 3 (unreadable evidence), clap's 2 (a daemon
   without the verb) or anything else defers: `WAIT`.
3. **Reversal established.** `loom-daemon forge revert-safety <pr> --head <sha>` over every
   changed file. Anything but exit 0 waits, naming the file and why (a non-additive migration,
   a label-schema removal, a workflow with changed execution, unreadable evidence).
4. **All required CI green on the head.** At least one CI context must be required by the base branch.
   A missing, pending, failed or cancelled result waits. Queue authorization is issued after admission.
5. **Two runtime-attributed Judge approvals** of this head (#16709), through the seam below.
   Missing waits; #16709 owns dispatching the second Judge.
6. **Head re-read.** CI and approvals were read against the live PR; a head that moved since
   step 1 waits.
7. **Revert watch registered** for this PR head (#16710), through the seam below, last, so only
   an admitted head is registered. The watch ties the registration to the landed commit,
   direct or merge-queue. Failure waits. A private seat cannot register one: see
   "In a private seat" below.

All seven hold: `PROTECTED_MERGE_RESULT=ADMIT`. The merge must then land **this** head: Step 3
runs with `EXPECTED_HEAD=$PROTECTED_MERGE_HEAD`, so `merge-pr.sh --expected-head` (direct) or
`forge merge-queue step --approved-sha` (queue) refuses a head pushed after the admission.

## Seams to the sibling slices

`#16709` and `#16710` are built in parallel with this file. Their interfaces are consumed
through **these two functions only**; nothing else here knows their shape. Until a daemon that
serves the verb is installed, the call exits non-zero (clap's 2 for an unknown subcommand) and
the PR keeps its hold with a reason naming the missing safeguard, so this path is inert, never
open, before both land.

```bash
# 0 = two trusted approvals of <pr> at <head>, each attributed to the Judge session that ran
# it, on two different runtimes (#16709). Anything else: not proven.
protected_merge_judge_evidence() {
  loom-daemon forge distinct-runtime-approvals "$1" --head "$2" >/dev/null 2>&1
}

# 0 = the post-merge required-CI watch (#16710) holds a registration for <pr> at <head>; it
# reverts the landed commit automatically on a confirmed red. Anything else: not registered.
# 3 with the matching typed line (kept in PM_WATCH_OUT): this private seat has no daemon
# control socket, so the step belongs on a host checkout.
protected_merge_register_watch() {
  PM_WATCH_OUT=$(loom-daemon main-ci-watch register --pr "$1" --head "$2" 2>/dev/null)
}
```

## The evaluation

```bash
# One snapshot at the PR's head. wait-checks reconciles the configured CI contexts
# with their reported results and excludes the queue authorization issued after admission.
protected_merge_required_ci_green() {
  local out
  if out=$(loom-daemon forge wait-checks "$1" --required-only --require-configured --timeout 0) &&
     [ "$out" = "LOOM-CHECKS-GREEN $2" ]; then
    return 0
  fi
  PM_CI_WHY="required CI incomplete: ${out:-unreadable}"
  return 1
}

# A same-head hold notice predating these safeguards needs one assessment. Record
# the current disposition once per change within that hold episode. The dispatcher
# may retry a waiting hold; only the normal merge criteria can release it.
protected_merge_record_hold() {
  local pr="$1" kind="$2" head="$3" result="$4" facts="$5" state marker update prior
  case "$result" in WAIT) state=waiting ;; OPERATOR) state=operator ;; *) state=independent ;; esac
  marker="<!-- champion:protected-merge state=$state head=$head -->"
  update="<!-- champion:protected-assessment kind=$kind -->"
  prior=$(jq -er --arg start "<!-- champion:$kind-hold -->" --arg update "$update" '
    [.comments[].body] as $b
    | ([$b | to_entries[] | select(.value | startswith($start)) | .key] | last) as $i
    | select($i != null)
    | [$b[$i:][] | select(startswith($start) or ((split("\n") | first) == $update))
         | split("\n")[] | select(startswith("<!-- champion:protected-merge state="))]
    | last // "legacy"' <<<"$facts") || return 1
  [ "$prior" = "$marker" ] || ./.loom/scripts/post-comment.sh "$pr" --pr --body "$update
$marker
Champion rechecked the $kind hold at \`$head\`. Its protected-merge status is $state."
}

# protected_merge_eval <pr> <head>: sets PROTECTED_MERGE_RESULT (ADMIT | OPERATOR | WAIT),
# PROTECTED_MERGE_WHY (one line, for the hold notice), PROTECTED_MERGE_RECORD (the evidence,
# for the pre-merge comment) and PROTECTED_MERGE_HEAD. Evaluated once per PR head per pass:
# both criteria may ask, and the watch must not be registered twice.
protected_merge_eval() {
  local pr="$1" head="$2" out rc now reasons PM_WATCH_OUT=""
  if [ "${PROTECTED_MERGE_KEY:-}" = "$pr@$head" ]; then return 0; fi
  PROTECTED_MERGE_KEY="$pr@$head"; PROTECTED_MERGE_HEAD="$head"
  PROTECTED_MERGE_RESULT=WAIT; PROTECTED_MERGE_WHY=""; PROTECTED_MERGE_RECORD=""
  PROTECTED_MERGE_PLACEMENT=""
  case "$head" in
    ""|*[!0-9a-f]*) PROTECTED_MERGE_WHY="no pinned head SHA"; return 0 ;;
  esac

  out=$(loom-daemon forge grant-widening "$pr" --head "$head" 2>/dev/null); rc=$?
  reasons=$(printf '%s\n' "$out" | sed -n 's/^GRANT_WIDENING_REASON=//p' | paste -sd ';' -)
  case "$rc" in
    0) ;;
    1) PROTECTED_MERGE_RESULT=OPERATOR
       PROTECTED_MERGE_WHY="permission increase: ${reasons:-unnamed}"; return 0 ;;
    *) PROTECTED_MERGE_WHY="grant evidence unreadable (forge grant-widening exit $rc${reasons:+: $reasons})"; return 0 ;;
  esac

  out=$(loom-daemon forge revert-safety "$pr" --head "$head" 2>/dev/null); rc=$?
  if [ "$rc" -ne 0 ]; then
    reasons=$(printf '%s\n' "$out" | sed -n 's/^REVERT_SAFETY_UNPROVEN=//p' | paste -sd ';' -)
    PROTECTED_MERGE_WHY="reversal not established (forge revert-safety exit $rc${reasons:+: $reasons})"; return 0
  fi

  protected_merge_required_ci_green "$pr" "$head" || { PROTECTED_MERGE_WHY="$PM_CI_WHY"; return 0; }

  protected_merge_judge_evidence "$pr" "$head" ||
    { PROTECTED_MERGE_WHY="awaiting two Judge approvals of $head from different runtimes (#16709)"; return 0; }

  now=$(gh pr view "$pr" --json headRefOid -q .headRefOid 2>/dev/null)
  [ "$now" = "$head" ] || { PROTECTED_MERGE_WHY="head moved: $head -> ${now:-unreadable}"; return 0; }

  protected_merge_register_watch "$pr" "$head"; rc=$?
  if [ "$rc" -ne 0 ]; then
    PROTECTED_MERGE_WHY="post-merge revert watch not registered (#16710)"
    if [ "$rc $PM_WATCH_OUT" = "3 LOOM-MAIN-CI-WATCH REFUSED pr=$pr head=$head reason=host_checkout_required" ]; then
      PROTECTED_MERGE_PLACEMENT=host_checkout_required
      PROTECTED_MERGE_WHY="every other safeguard passed; the revert watch needs a host checkout, where the dispatcher places the next step (#16710)"
      echo "CHAMPION-HOST-CHECKOUT-REQUIRED pr=$pr head=$head"
    fi
    return 0
  fi

  PROTECTED_MERGE_RESULT=ADMIT
  PROTECTED_MERGE_RECORD="head \`$head\`: no grant widened (\`forge grant-widening\`); every file additive or revertible (\`forge revert-safety\`); all required CI green; two runtime-attributed Judge approvals (#16709); revert watch registered (#16710)"
}

# protected_merge_admits_critical <file> <pr>: the `critical-files` check-loop's question.
# The head is this pass's pinned one (EXPECTED_HEAD, else "0. PR facts"); 0 only on ADMIT.
# Every path evaluates: the caller reads the result and reason on failure, and a batch pass
# must not leave the previous PR's there.
protected_merge_admits_critical() {
  local head key why=""
  head=${EXPECTED_HEAD:-}
  if [ -z "$head" ]; then
    if key=$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null) && [ -n "$key" ]; then
      key=$(printf '%s\n' "$key" | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-12)
      head=$(jq -r '.headRefOid // empty' "/tmp/loom-champion/$key/facts-pr-$2.json" 2>/dev/null)
    else
      why="repository lookup failed"
    fi
  fi
  protected_merge_eval "$2" "$head"   # an empty head is WAIT, with no forge read
  [ -z "$why" ] || PROTECTED_MERGE_WHY=$why
  [ "$PROTECTED_MERGE_RESULT" = ADMIT ]
}
```

## In a private seat

A private-clone session has no daemon control socket, so it can merge ordinary PRs but can never
register the revert watch. There `main-ci-watch register` exits 3, the evaluation is `WAIT` with
`PROTECTED_MERGE_PLACEMENT=host_checkout_required`, and it prints
`CHAMPION-HOST-CHECKOUT-REQUIRED pr=<N> head=<sha>`. Do everything `WAIT` does below, including
the hold notice or assessment with `state=waiting`: that marker is what makes the dispatcher
place this PR's next Champion step on a host checkout, at this head only. Then end a `--pr` step
`outcome=requeued reason=host_checkout_required`, **not** `held`: `held` would put the retry on the
hold ladder, although the PR waits for nothing but the right seat. Never merge it from here, and
never look for another way to register the watch.

## What each result does

| Result | `merge-risk` (kept set) | `critical-files` |
|---|---|---|
| `ADMIT` | **PASS**, like a self-release: on a held PR set `RELEASE_REASON="protected-merge safeguards (#16712)"`, `MERGE_BLOCKED_BY_HOLD=false` and the reversal block; Step 2 carries `PROTECTED_MERGE_BLOCK` | **PASS** for that file, `PASS (protected-merge safeguards, #16712): <file>`; an open hold episode closes through the ordinary PASS row |
| `OPERATOR` | hold as today; the hold bullet is `Permission increase (human approval, #16712): $PROTECTED_MERGE_WHY` and the notice carries `<!-- champion:protected-merge state=operator head=<sha> -->` | FAIL and the durable hold as today; the notice carries the same line and marker |
| `WAIT` | hold as today; the bullet is `Awaiting automatic safeguards (#16712): $PROTECTED_MERGE_WHY — Champion rechecks for evidence or rework that establishes safe reversal`, marker `state=waiting` | FAIL and the durable hold; the notice carries the same line and marker |

The markers let the census count the two kinds apart: `state=operator` is the human class,
`state=waiting` is a PR the automatic safeguards will admit once their evidence exists. Both
keep the existing `--release-hold` path: an operator may still release either by hand.

The daemon sends an unclassified legacy merge-risk or critical-file hold to Champion to
assess it. While its trusted notice records `waiting`, CI and watch availability can change
at the same head, so the dispatcher keeps re-evaluation eligible. If the current approval
lacks runtime attribution, it requests the first bound Judge review, then excludes that
runtime when requesting the second. Ratification and independent holds retain their own
release conditions. On `ADMIT`, record the decision like a pass
(`loom-daemon park-record decision --pr <pr> --outcome pass --confidence 1`) and build the
Step 2 block:

```bash
PROTECTED_MERGE_BLOCK="<!-- champion:protected-merge state=admitted head=$PROTECTED_MERGE_HEAD -->
**Protected merge (#16712)**: $PROTECTED_MERGE_RECORD. A confirmed red required \`main\` run on the landed commit is reverted automatically (#16710); the operator can still revert or reopen after the merge.
"
```

## Fail closed

Every step's failure is `WAIT` except a proven widening, which is `OPERATOR`. A missing
`loom-daemon` verb (a daemon older than this file, or a sibling not yet merged), an
unreadable forge read, a `gh` error and a moved head are all `WAIT`: the PR keeps today's hold
and nothing merges on absent evidence.
