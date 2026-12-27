<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/guide-unblocking-pr.md for skill loom-guide.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Guide — PR Unblocking, Stack Roots & Awaiting-Revision Parks

> **Reference file for [`guide.md`](../SKILL.md)** (companion to [`guide-unblocking.md`](./guide-unblocking.md)).

## Unblocking: PRs, Stack Roots & Awaiting-Revision Parks

### Unblocking Pull Requests (#8925)

Load the full PR sweep from
`.loom/docs/park-record.md#the-unblock-sweeps-pr-side-functions`. Run
`check_and_unblock_prs` to restore the review lane or hand cleared and
reason-only conflicting parks to Doctor.

### Stack Roots: a chain whose root cannot progress (#15970)

**This is the one place the root-ownership rule is written.** Champion's
`champion-pr-merge.md` → "Part 1c" points here and does only its own half: it
never merges a stack member, and it posts one notice per chain on the root.

A stack is a chain of open PRs, each targeting the previous one's branch.
Nothing in it can merge until its **root** — the PR based on the default
branch, or on a branch no open PR heads — lands. When the root is a draft,
carries no label any role's queue reads, or conflicts with its base, the
whole chain waits forever while the repo reads as quiet: zero ready issues,
a set of Champion holds, nobody's item. On 2026-11-29 two repos sat three
days like that (twelve and eight PRs). The landing mechanics already exist
(`merge-pr.sh` retargets each child as its parent merges); what was missing
is an owner for the root. **Guide is that owner.** Run this once per triage
cycle, right after `check_and_unblock_prs`.

`loom-daemon forge pr-stack --roots` finds every such chain in one read and
prints one line per stack: the root and its head sha, the members, the lines
off the default branch, and the root's `root_state` (`draft`, `unlabelled`,
`conflicting`; `ok` when none) with its `lane`. **Guide acts once per chain
per root head sha**; a second pass is a silent skip. A resolver that did not
run (any exit but 0 or 5; a worker binary without `pr-stack` exits 2) prints
`Guide: stack-root check unavailable` instead: repeat that line in the cycle
summary — it says stranded stacks were **not checked**, which is not the same
as there being none (#16814).

| Root `lane=` | Meaning | Guide |
|---|---|---|
| `unowned` | No label gives the root an owner — `draft` / `unlabelled` / `conflicting` are its only obstacles | **Act**, below |
| `frozen`, `external` | Hard exclusion (`hard-exclusion-labels.sh`) | Nothing — never comment, never relabel |
| `held` | `loom:blocked` / `loom:operator` (or a retired name): a decision is pending | Nothing — the unblock sweep or the operator owns it |
| `review`, `approved`, `changes-requested`, `claimed` | Already in a lane | Nothing — it is moving — **unless the root is a draft**: no lane owner un-drafts it, so Guide runs `gh pr ready` and comments once, and writes **no label** (the lane stays) |

Acting on an `unowned` root, in order: mark a draft ready (`gh pr ready`),
then route it — to **Doctor** (`loom:changes-requested` + `loom:merge-conflict`,
the existing conflict-handoff pair, only where `loom-daemon park-record
guide-conflict-route` answers `enabled`) when it is `conflicting`, otherwise
to **review** (`loom:review-requested`, so Judge takes the chain root-first).
When Guide must not or cannot do one of those steps — the root is a fork's
branch (`fork=1`), a write fails, or conflict routing answers anything but
`enabled` — the chain becomes **one ranked decision on the root**
(`loom-daemon operator-decision apply`, per `label-state-machine.md` →
"Routing to a human"): never a bare `loom:operator`, never one per member.

```bash
# pr_stack_field <LINE> <KEY> — one `key=value` field of a LOOM-PR-STACK
# line (every value is one shell word). The same parser as champion-pr-merge.md.
pr_stack_field() {
  printf '%s\n' "$1" | tr ' ' '\n' | sed -n "s/^$2=//p" | head -n 1
}

# stack_root_body_has <ROOT> <NEEDLE> — does the root's description contain
# NEEDLE? Asks after the operator-decision start marker (one hold per decision).
stack_root_body_has() {
  "$GH_READ" pr view "$1" --json body --jq .body | grep -qF -- "$2"
}

# stack_root_has_marker <ROOT> <MARKER> — does the root carry a comment that
# STARTS with MARKER? A raw comment grep, like Champion's: it only suppresses
# a repeat, it grants nothing (#5371: startswith, not a quote).
stack_root_has_marker() {
  [ "$("$GH_READ" pr view "$1" --json comments --jq "[.comments[].body] | any(startswith(\"$2\"))")" = "true" ]
}

# guide_stack_root_decide <ROOT> <MEMBERS> <WHY> <STEP> — the ONE operator ask
# per chain: a ranked decision on the root (label-state-machine.md → "Routing
# to a human"; apply writes the decision block, then loom:operator). A root
# that already carries a decision is left alone: never a second hold on it.
guide_stack_root_decide() {
  local root="$1" members="$2" why="$3" step="$4"
  if stack_root_body_has "$root" "loom:operator-decision:start"; then
    echo "stack root #$root already carries an operator decision — no second ask"; return 0
  fi
  jq -n --arg root "$root" --arg members "$members" --arg why "$why" --arg step "$step" \
    '{question: ("Should #" + $root + ", the root of a " + $members + "-PR stack, be moved forward by hand?"),
      context: ("#" + $root + " is " + $why + ". Guide could not " + $step + ", and nothing in the stack can merge until this root lands."),
      options: [
        {id: "a", label: "Fix the root by hand and send it to review",
         why: "Unblocks every member at once; costs the operator the one step Guide could not do."},
        {id: "b", label: "Close the root and its stack",
         why: "Ends the wait if the work is abandoned; worst when the work is wanted, since every member leaves the queue."}],
      recommended: "a",
      context_links: ["#" + $root]}' \
    | loom-daemon operator-decision apply "$root" --input - >/dev/null \
    && echo "stack root #$root: operator decision filed — $step"
}

# guide_stack_root <LINE> — act ONCE per chain per root head sha on one
# LOOM-PR-STACK line. Idempotent: an act marker on the root stops a re-act
# after someone undid the labels; a decision block stops a second ask; and a
# root that has left the `unowned` lane (the usual result of acting) is
# skipped by the lane check alone. Prints what it did; silent on a repeat.
guide_stack_root() {
  local line="$1" root head lane state members base fork route marker where
  root=$(pr_stack_field "$line" root); head=$(pr_stack_field "$line" root_head)
  lane=$(pr_stack_field "$line" lane); state=$(pr_stack_field "$line" root_state)
  members=$(pr_stack_field "$line" members); base=$(pr_stack_field "$line" root_base)
  fork=$(pr_stack_field "$line" fork)
  [ -n "$root" ] && [ -n "$head" ] && [ -n "$state" ] || { echo "stack-root line unreadable — skipping"; return 0; }
  # Who may act: an unowned root with any obstacle; a root already in a lane
  # only for a draft (nobody in that lane un-drafts it). Anything else is
  # held / frozen / external, or moving — and Champion's notice uses this same gate.
  case "$lane" in
    unowned) [ "$state" != ok ] || return 0 ;;
    review|approved|changes-requested|claimed) case "$state" in *draft*) ;; *) return 0 ;; esac ;;
    *) return 0 ;;
  esac
  marker="<!-- loom:guide-stack-root root=$root head=$head -->"
  stack_root_has_marker "$root" "$marker" && { echo "stack root #$root already handled at this head"; return 0; }
  [ "$fork" = 1 ] && { guide_stack_root_decide "$root" "$members" "$state" "act on a fork's branch ($base)"; return 0; }
  case "$state" in
    *draft*) gh pr ready "$root" 2>/dev/null || { guide_stack_root_decide "$root" "$members" "$state" "mark it ready (gh pr ready failed)"; return 0; } ;;
  esac
  if [ "$lane" != unowned ]; then
    # Un-drafted; the lane already has its owner, so no label is written.
    ./.loom/scripts/post-comment.sh "$root" --pr --body "$marker
**Guide: stack root marked ready** — $members open PRs are stacked on #$root, which was still a draft in its \`$lane\` lane. It is ready for review now; the lane's owner continues from here and no label was changed."
    "$GH_READ" --clear-cache
    echo "stack root #$root: draft -> ready (lane $lane kept)"
    return 0
  fi
  case "$state" in
    *conflicting*)
      route=$(loom-daemon park-record guide-conflict-route --base-ref "$base" 2>/dev/null)
      if [ "$route" != enabled ]; then
        guide_stack_root_decide "$root" "$members" "$state" "route it to Doctor (conflict routing answered: ${route:-nothing})"
        return 0
      fi
      gh pr edit "$root" --add-label "loom:changes-requested" --add-label "loom:merge-conflict" \
        || { guide_stack_root_decide "$root" "$members" "$state" "route it to Doctor (the label write failed)"; return 0; }
      where="Doctor, with the conflict" ;;
    *)
      gh pr edit "$root" --add-label "loom:review-requested" \
        || { guide_stack_root_decide "$root" "$members" "$state" "send it to review (the label write failed)"; return 0; }
      where="review, root-first" ;;
  esac
  ./.loom/scripts/post-comment.sh "$root" --pr --body "$marker
**Guide: stack root moved forward** — $members open PRs are stacked on #$root, which could not progress ($state). It is ready for review and goes to $where now; the chain lands bottom-up as \`merge-pr.sh\` retargets each base after its parent merges. Members need no action while the root is in review."
  "$GH_READ" --clear-cache   # your own write must not be masked by your own cache
  echo "stack root #$root: $state -> $where"
}

# The sweep: one resolver read, then one act per stranded chain. Rows are
# acted on only when the resolver answers (exit 0); an empty answer is a
# quiet "no stranded roots". An unanswered resolver (exit 5) prints nothing,
# so the cycle simply skips. Any other non-zero exit means the check never
# ran (a worker binary without `pr-stack` exits 2): say so in one line
# rather than read as quiet (#16814).
guide_stack_roots() {
  local line rows rc=0
  rows=$(loom-daemon forge pr-stack --roots 2>/dev/null) || rc=$?
  case "$rc" in
    0) [ -z "$rows" ] || while IFS= read -r line; do guide_stack_root "$line"; done <<<"$rows" ;;
    5) : ;;
    *) echo "Guide: stack-root check unavailable (loom-daemon forge pr-stack --roots exited $rc) — stranded stacks were not checked this cycle" ;;
  esac
}
```

### Awaiting-Revision Parks → Revise Path (#10936)

A `loom:blocked` **issue** whose park names no blocker and whose reason is only
"awaiting (Architect) revision" / "awaiting a design epic" is read by no role:
this sweep needs a named blocker, Curator's queues exclude `loom:blocked`. Move
it onto the revise path Curator already handles ([Revising a Champion send-back](../../loom-curator/references/curator-dependencies.md#revising-a-champion-send-back-10753-11860)) — no new label. `convert_awaiting_revision_parks`
runs right after `check_and_unblock`; it converts in one step (remove
`loom:blocked`, add `loom:triage`, strip the park record, post the revision ask)
and leaves **alone** anything that:

- names any `Blocked by:` ref (open or cross-repo; the normal sweep owns it) or
  whose reason is not an awaiting-revision/design-epic one;
- carries `loom:operator`, `loom:frozen`, `loom:building`, `loom:curating`, or a
  `<!-- loom:permanent-block` marker (`has_permanent_block`);
- has a park record whose `at=` is more than 5 min older than the latest
  `loom:blocked` application (the block was re-applied for another reason);
- is a pull request (`gh issue list` never returns one, and PRs are not converted).

```bash
awaiting_revision_park() {  # $1=body [$2=ISO time of latest loom:blocked label]; 0 = convertible
  local body="$1" blocked_at="${2:-}" rec reason at a b
  rec=$(grep -E '^[[:space:]]*<!-- loom:park ' <<<"$body" | tail -1)
  [ -n "$rec" ] || return 1
  grep -qE 'Blocked by:[*_[:space:]]*\(unstated\)' <<<"$rec" || return 1  # any named ref => normal sweep
  reason=$(sed -nE 's/.* reason="([^"]*)".*/\1/p' <<<"$rec")
  # A bare revision request must stand alone: “awaiting revision <sha>” waits for a commit.
  # The “revision of the <noun>” shape is end-anchored: “revision of the issue
  # tracker config” (#15050) is an evidence wait, not a revise-path park.
  grep -qiE '^[[:space:]]*awaiting[[:space:]]+((an?|the)[[:space:]]+)?revision[.!]?[[:space:]]*$' <<<"$reason" ||
    grep -qiwE 'awaiting[[:space:]]+((an?|the)[[:space:]]+)?(((architect|proposal)[[:space:]]+revisions?|design[[:space:]]+epics?)|revisions?[[:space:]]+of[[:space:]]+(the|this)[[:space:]]+(proposal|scope|issue)[[:space:]]*[.!]?[[:space:]]*$)' <<<"$reason" || return 1
  if [ -n "$blocked_at" ]; then
    at=$(sed -nE 's/.* at=([^ ]+).*/\1/p' <<<"$rec")
    a=$(date -u -d "$at" +%s 2>/dev/null || date -u -j -f %Y-%m-%dT%H:%M:%SZ "$at" +%s 2>/dev/null) || return 1
    b=$(date -u -d "$blocked_at" +%s 2>/dev/null || date -u -j -f %Y-%m-%dT%H:%M:%SZ "$blocked_at" +%s 2>/dev/null) || return 1
    [ "$a" -ge $((b - 300)) ] || return 1  # stale record: block re-applied since
  fi
  return 0
}

release_due_transient_parks() {
  # #13606: a park written with `park-record apply --transient <cause>` carries
  # its own retry time. Releasing it needs no dependency and no person.
  # Preventing: capacity refusals (batch_no_capacity) parked as a plain reason
  # never released, stranding seven issues on 2026-11-05.
  # Only the LAST park record counts (a later blocker/reason park supersedes it);
  # a legacy park (`transient` null) is never touched here.
  "$GH_READ" issue list --label "loom:blocked" --state open --limit 1000 --json number,body,labels \
    | jq -c '.[] | select(any(.labels[]?.name; IN("loom:operator","loom:frozen","loom:building","loom:curating")) | not)' \
    | while read -r issue; do
    local number body recs t cause attempt first_at age_days
    number=$(jq -r '.number' <<<"$issue"); body=$(jq -r '.body // ""' <<<"$issue")
    grep -q 'transient=' <<<"$body" || continue   # cheap body check before any API call
    recs=$(loom-daemon park-record parse --json <<<"$body") || continue
    t=$(jq -c '.records | last | .transient // empty' <<<"$recs")
    [ -n "$t" ] || continue                                  # last record is not transient
    cause=$(jq -r '.cause' <<<"$t"); attempt=$(jq -r '.attempt' <<<"$t")
    # `due` is computed by the daemon (transient_due): a missing/garbled `until` is due.
    [ "$(jq -r '.due' <<<"$t")" = "true" ] || continue       # unexpired: leave alone
    [ "$(has_permanent_block "$number")" = "true" ] && continue
    [ "$(has_restore_note "$number")" = "true" ] && continue

    # Escalate once at attempt >= 6 or park age >= 7 days: a comment, never a hold.
    # Age runs from the start of the TRAILING chain (last attempt==1 record for the
    # cause): apply.rs resets the chain after TRANSIENT_CHAIN_RESET_SECS, so older
    # records from a prior chain must not count (#13615).
    first_at=$(jq -r --arg c "$cause" '[.records[] | select(.transient.cause == $c)] | (map(.transient.attempt == 1) | rindex(true) // 0) as $i | .[$i].at // empty' <<<"$recs")
    age_days=0
    if [ -n "$first_at" ]; then
      local fe; fe=$(date -u -d "$first_at" +%s 2>/dev/null || date -u -j -f %Y-%m-%dT%H:%M:%SZ "$first_at" +%s 2>/dev/null) \
        && age_days=$(( ($(date -u +%s) - fe) / 86400 ))
    fi
    if [ "$(jq -r '.escalate' <<<"$t")" = "true" ] || [ "$age_days" -ge 7 ]; then
      local esc="<!-- loom:transient-escalated cause=$cause -->"   # one per issue+cause
      if [ "$(loom-daemon forge trusted-comments --fetch "$number" --with-body 2>/dev/null | jq -r --arg m "$esc" 'any(.[]; (.body // "") | contains($m))')" != "true" ]; then
        ./.loom/scripts/post-comment.sh "$number" --body "**Guide: transient park not clearing** — \`$cause\` has refused $attempt time(s) over ~${age_days}d. Retrying continues at the 24 h cap; no hold is added. A person may want to look at the cause itself.
$esc"
      fi
    fi

    # A transient expiry also clears only the block on a split tracker.
    # Only exit 1 establishes that an issue is eligible for restoration.
    local split_rc=0
    loom-daemon forge parent split-state --parent "$number" >/dev/null 2>&1 || split_rc=$?
    if [ "$split_rc" = 1 ] && [ "$(was_previously_approved "$number")" = "true" ]; then
      gh issue edit "$number" --remove-label "loom:blocked" --add-label "loom:issue" || continue
    else
      gh issue edit "$number" --remove-label "loom:blocked" || continue
    fi
    ./.loom/scripts/post-comment.sh "$number" --body "🔓 **Unblocked**: transient park \`$cause\` (attempt $attempt) reached its retry time. The park record stays in the body so a re-park counts attempt $((attempt + 1))."
    echo "Released transient park #$number cause=$cause attempt=$attempt"
  done
}

convert_awaiting_revision_parks() {
  "$GH_READ" issue list --label "loom:blocked" --state open --limit 1000 --json number,title,body,labels \
    | jq -c '.[] | select(any(.labels[]?.name; IN("loom:operator","loom:frozen","loom:building","loom:curating")) | not)' \
    | while read -r issue; do
    local number title body blocked_at newbody H
    number=$(jq -r '.number' <<<"$issue"); title=$(jq -r '.title' <<<"$issue"); body=$(jq -r '.body // ""' <<<"$issue")
    awaiting_revision_park "$body" || continue   # cheap body check before any API call
    [ "$(has_permanent_block "$number")" = "true" ] && continue
    blocked_at=$(gh api --paginate "repos/{owner}/{repo}/issues/${number}/events?per_page=100" \
      --jq '.[] | select(.event=="labeled" and .label.name=="loom:blocked") | .created_at' | tail -1)
    awaiting_revision_park "$body" "$blocked_at" || continue
    newbody=$(grep -vE '^[[:space:]]*<!-- loom:park .* -->[[:space:]]*$' <<<"$body")
    gh issue edit "$number" --body "$newbody" && gh issue edit "$number" --remove-label "loom:blocked" --add-label "loom:triage" || continue
    # Curator keys on the hash of the CURRENT title + body (curator-dependencies.md "Revising a Champion send-back")
    H=$(printf '%s\n%s' "$title" "$newbody" | { sha256sum 2>/dev/null || shasum -a 256; } | cut -c1-16)
    ./.loom/scripts/post-comment.sh "$number" --body "**Guide: NEEDS REVISION** — this issue was parked only as awaiting a revision/design epic, with no named blocker, so no role would act on it. Moved to the revise path (\`loom:triage\`, park record removed). Curator: revise the body per the park reason, or split/close/decide per \`curator-dependencies.md\` \"Revising a Champion send-back\".
<!-- champion:revise:body-$H -->"
    echo "Converted #$number to revise path: $title"
  done
}
```

Use the guarded procedure above for each recheck. Its result accounts for open implementation PRs, the latest park record and prior approval before restoring a label.

### PR Dependencies

For issues that depend on PRs (not just issues), check the merged state:

```bash
# Check if a PR is merged
pr_state=$(gh pr view "$pr_number" --json state,mergedAt --jq '.state')
# MERGED = resolved, OPEN or CLOSED (without merge) = not resolved
```

### When NOT to Unblock

- If `parse_dependencies` prints nothing for an issue, skip only its
  dependency-based unblock (#15528). Continue the other sweep checks above.
- If any dependency is still OPEN → Keep blocked
- **If a linked implementation PR is still OPEN with `loom:changes-requested`,
  `loom:blocked`, or `loom:operator` → Keep blocked, even if every
  body-declared dependency has closed** (`has_superseding_block`, #4634,
  extended #7267) — the body dependency being resolved is necessary but not
  sufficient
- **If a linked implementation PR is still OPEN with `mergeable ==
  "CONFLICTING"` or `mergeStateStatus` in (`DIRTY`, `CONFLICTING`) → Keep
  blocked**, regardless of its labels (`has_superseding_block`, #7267) — a PR
  in that state cannot currently land no matter what
- **If the body's newest park record is a non-transient `Blocked by:
  (unstated)` one written after the resolved blocker records → Keep blocked**
  (#16111) — that reason-only record is the current hold; the closed blockers
  under it are history
- If issue was blocked for non-dependency reasons → Check comments for context
- **PR-side (#10937)**: a standing Champion hold (`loom-daemon champion-hold
  classify` → `state=champion-hold`) is a human evidence gate: never unblock it
  because a recorded `Blocked by` closed
- **PR-side (#8925)**: `pr_has_superseding_block` true → keep blocked, even if
  every declared blocker closed; a `loom:blocked` that is a policy hold, not a
  dependency wait (an operator/quarantine call) → leave it, do not write a
  park record for it
