<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 11 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

### Step 5: Unblock Dependent Issues

After verifying issue closure, check for blocked issues that can now be unblocked.

**Run this only for issues in Step 4's `READY_TO_UNBLOCK` list.** Carry
`LINKED_ISSUES` and `READY_TO_UNBLOCK` from that step into the check below.
A dependent can name several issues from this merge. Each must pass Step 4
even when another one triggered the scan.

**Epic-aware dependency check (#5211).** This is *the* call site named first
under "Affected Files" in issue #5211 — the bare `state != CLOSED` read below
was the exact check that ran during the incident. For every `Blocked by /
Depends on / Requires` reference on a `loom:blocked` issue, run
`champion-common.md` → "Epic-Aware Blocker Check" (`extract_blocker_refs` →
`parse_blocker_ref` → Step 2 classification — read that section now if any such
reference is found; it also covers cross-repo `owner/repo#N` references, not
just bare `#N`) instead of a bare `gh issue view $dep --json state` read. Act on
`EPIC_BLOCK_STATE` per this table:

| `EPIC_BLOCK_STATE` | Effect on unblocking `#$blocked` |
|---|---|
| `not-epic` | Unchanged — plain `state` check applies (`OPEN` keeps it blocked, `CLOSED` does not) |
| `resolved` | Epic already closed — dependency satisfied, does not keep it blocked |
| `blocked-not-started` / `blocked-in-progress` | Genuine, unresolved blocker — keeps `#$blocked` blocked, same as before this section existed |
| `epic-complete-unpromoted` | **Do not treat this reference as a live block.** Run `champion-common.md` Step 4 with `DEPENDENT_ISSUE="$blocked"` (idempotent flag → bounded escalation) and let the *other* dependencies decide whether `#$blocked` unblocks — an issue whose only remaining obstacle is an epic whose `loom:epic-phase` children have all closed no longer stays blocked forever via this path |

Only `epic-complete-unpromoted` changes behavior here — the common
`blocked-not-started` / `blocked-in-progress` / `not-epic` cases keep blocking
exactly as before, so the correct common case is not weakened.

**Hold, restore vs. grant (#15942, #15950, #16115).** "All dependencies
resolved" is necessary, never sufficient: the `ALL_RESOLVED=true` branch below
runs the same four gates, in the same order, as `guide.md` →
`check_and_unblock`.

1. **Reason-only park (#16111).** Resolved `Blocked by` records are not the
   whole park: when the body also carries a park record naming no blocker
   (`blocker == null`, not `transient`) with a later `at=` than every resolved
   blocker, that later record is what the park is for now, and only a role or
   a human lifts it. Guide's `check_and_unblock` reads it first and keeps the
   hold (2am#8896); Step 5 without this gate lifted `loom:blocked` — and, on a
   previously approved issue, restored `loom:issue` — when a *later* blocker's
   PR merged over such a park (#16115). The jq verdict over
   `loom-daemon park-record parse --json <<<"$BLOCKED_BODY"` is inlined
   verbatim from `guide.md` → `check_and_unblock`
   (`test-champion-pr-merge-unblock-gates.sh` pins it byte-identical to
   Guide's); `hold` leaves `loom:blocked` in place — a skip line, no label
   edit, no comment, gates 2–4 unrun. An undated, unparseable or `transient`
   record never holds, and an unreadable `--json` is no hold signal: gates
   2–4 still apply.
2. **Superseding block (#4634/#7267).** An issue whose Builder opened a closing
   PR that then went `loom:changes-requested`, `loom:blocked` or
   `loom:operator`, or `CONFLICTING`/`DIRTY`, may be parked on a prerequisite;
   when that merges, the body dependency has resolved but `loom:blocked` is
   *currently* correct for a different reason. Guide's `has_superseding_block`
   leaves the hold on; Step 5 without it cleared the hold — and,
   because such an issue carried `loom:issue` before it was built, restored it
   — under a PR that could not land (#15950). `has_superseding_block "$blocked"`
   is inlined verbatim from [Superseding Block Check](../../loom-guide/references/guide-unblocking.md#superseding-block-check-4634-extended-7267)
   (`test-champion-pr-merge-unblock-gates.sh` pins the two copies
   byte-identical); `true` leaves `loom:blocked` in place — no label edit, no
   comment, gates 3–4 unrun.
3. **Split parent (#13635).** A tracker whose children are all closed is not
   work; `loom:issue` in its history can be an operator's accidental
   add/remove, so approval archaeology alone would promote it to a Builder.
   `loom-daemon forge parent split-state --parent "$blocked"`: exit `1` (not
   split) continues; any other exit removes only `loom:blocked` (fail closed).
4. **Restore vs. grant.** Lifting `loom:blocked` never by itself grants
   `loom:issue`: an issue parked by the Curator *before* approval
   (`by=curator`, no `points:N`, no Champion evaluation) would otherwise jump
   straight into the Builder queue. `was_previously_approved "$blocked"` is
   inlined verbatim from [Approval Archaeology](../../loom-guide/references/guide-unblocking.md#approval-archaeology-restore-vs-dont-grant) (same
   byte-identity pin): `true` restores `loom:issue`; `false` removes only
   `loom:blocked` and the issue re-enters curation/approval.

```bash
PR_NUMBER=$1
CLOSED_ISSUE=$2

echo "Checking for issues blocked by #$CLOSED_ISSUE..."

# Find issues with loom:blocked that reference the closed issue.
# Tolerant of markdown emphasis/colon between the phrase and #N (e.g.
# "**Blocked by:** judge-approval (reason)") — #4508.
# Cached ("$GH_READ") — a backlog scan, not a merge gate.
BLOCKED_ISSUES=$("$GH_READ" issue list --label "loom:blocked" --state open --limit 500 --json number,body,labels \
  --jq ".[] | select(any(.labels[]?.name; . == \"loom:frozen\") | not) | select(.body | test(\"(Blocked by|Depends on|Requires)[*_:[:space:]]*#$CLOSED_ISSUE\"; \"i\")) | .number")

if [ -z "$BLOCKED_ISSUES" ]; then
  echo "No issues found blocked by #$CLOSED_ISSUE"
  exit 0
fi

# guide-unblocking.md → "Superseding Block Check", inlined VERBATIM so Step 5 and Guide's
# check_and_unblock cannot diverge on what "blocked for another reason" means
# (#15950): edit both copies together; test-champion-pr-merge-unblock-gates.sh
# fails on any drift.
has_superseding_block() {
  local number="$1"
  # Any PR that would close this issue (Closes #N / closingIssuesReferences)
  # still OPEN is a superseding, CURRENT block reason — regardless of what
  # the body's Dependencies section says — when ANY of the following holds:
  #   1. it carries loom:changes-requested, loom:blocked or loom:operator
  #      (a Champion hold or a human decision is pending), or
  #   2. mergeable == "CONFLICTING", or mergeStateStatus is "DIRTY" or
  #      "CONFLICTING" (it cannot currently land no matter what its labels
  #      say).
  # An open PR with no review-state label yet (still being built) and a
  # clean merge state is conservatively treated as NOT superseding here;
  # `check_and_unblock` still applies its own gates afterward.
  local pr_numbers
  pr_numbers=$(gh issue view "$number" --json closedByPullRequestsReferences \
    --jq '.closedByPullRequestsReferences[].number' 2>/dev/null)

  for pr in $pr_numbers; do
    local pr_json
    pr_json=$(gh pr view "$pr" --json state,labels,mergeable,mergeStateStatus 2>/dev/null) || continue
    # NOTE: `printf '%s\n' "$VAR" | jq`, never `echo "$VAR" | jq` — zsh's
    # `echo` builtin reinterprets `\n`/`\t` escapes by default, which
    # corrupts captured `gh --json` output before jq ever parses it (#5094).
    local pr_state=$(printf '%s\n' "$pr_json" | jq -r '.state')
    if [ "$pr_state" != "OPEN" ]; then
      continue
    fi
    local pr_blocked=$(printf '%s\n' "$pr_json" | jq -r \
      '[.labels[].name] | any(. == "loom:changes-requested" or . == "loom:blocked" or . == "loom:operator")')
    if [ "$pr_blocked" = "true" ]; then
      echo "true"
      return
    fi
    local pr_mergeable=$(printf '%s\n' "$pr_json" | jq -r '.mergeable')
    local pr_merge_state=$(printf '%s\n' "$pr_json" | jq -r '.mergeStateStatus')
    if [ "$pr_mergeable" = "CONFLICTING" ] || [ "$pr_merge_state" = "DIRTY" ] || [ "$pr_merge_state" = "CONFLICTING" ]; then
      echo "true"
      return
    fi
  done

  echo "false"
}

# guide-unblocking.md → "Approval Archaeology", inlined VERBATIM so Step 5 and Guide's
# check_and_unblock cannot diverge on what "previously approved" means
# (#15942): edit both copies together; test-champion-pr-merge-unblock-gates.sh
# fails on any drift.
was_previously_approved() {
  local number="$1"
  # True if `loom:issue` appears anywhere in the issue's label event history.
  # Per-issue /events + --paginate (#8742: repo-wide walk = ~300 calls on a
  # miss, ~6-day horizon); ascending; existence-only, so `head -1` suffices.
  [ -n "$(gh api --paginate "repos/{owner}/{repo}/issues/${number}/events?per_page=100" \
    --jq ".[] | select(.event == \"labeled\" and .label.name == \"loom:issue\") | 1" 2>/dev/null | head -1)" ] && echo true || echo false
}

for blocked in $BLOCKED_ISSUES; do
  echo "Checking if #$blocked can be unblocked..."

  # Permanent block (#8742), before the cycle walk: guide.md's
  # has_permanent_block sources (trusted comments + trusted-author body).
  PB=$(loom-daemon forge trusted-comments --fetch "$blocked" --with-body 2>/dev/null) || continue
  if jq -e 'any(.[]; (.body // "") | test("(^|\n)[ \t]*<!-- loom:permanent-block -->[ \t\r]*(\n|$)"))' <<<"$PB" >/dev/null; then
    echo "  #$blocked: permanent block, skipped"; continue
  fi

  # Get the issue body to check ALL dependencies
  BLOCKED_BODY=$("$GH_READ" issue view "$blocked" --json body --jq '.body')

  # Extract all referenced dependencies — cross-repo aware (#5211). Use
  # `extract_blocker_refs` from champion-common.md → "Epic-Aware Blocker Check"
  # Step 1: it generalizes the old two-stage `#N`-only pipeline (#4508) to ALSO
  # capture an optional `owner/repo` prefix ahead of the `#N`, so a cross-repo
  # epic blocker (the downstream-repo#101 → tool-repo#202 incident shape) is not
  # misread as same-repo. It stays tolerant of markdown emphasis/colon and
  # extracts every reference on a dependency line. An empty ALL_DEPS here would
  # silently remove loom:blocked with no confirmation gate, so under-parsing is
  # the highest-severity failure mode.
  ALL_DEPS=$(extract_blocker_refs "$BLOCKED_BODY")

  # owner/repo this Champion is running in — the fallback for bare `#N` refs.
  # Derived from the git remote with zero API calls; NOT `gh repo view --json
  # nameWithOwner`, which is GraphQL-backed and fails first under the exhaustion
  # this path must survive.
  THIS_REPO=$(git remote get-url origin 2>/dev/null \
    | sed -E 's#^(git@[^:]+:|https?://[^/]+/)##; s#\.git$##')

  # Check whether ALL dependencies are now resolved. For each reference, run the
  # shared Epic-Aware Blocker Check (champion-common.md Step 1→2) instead of a
  # bare `state != CLOSED` read, so an epic whose loom:epic-phase children have
  # all closed (but which is itself still open) is not treated as a live block.
  ALL_RESOLVED=true
  for ref in $ALL_DEPS; do
    parse_blocker_ref "$ref" "$THIS_REPO" || continue
    if grep -Fxiq "$BLOCKER_REPO" <<<"$THIS_REPO" && grep -Fxq "$BLOCKER_NUM" <<<"${LINKED_ISSUES:?run Step 4 first}" &&
       [[ " ${READY_TO_UNBLOCK?run Step 4 first} " != *" $BLOCKER_NUM "* ]]; then
      ALL_RESOLVED=false
      break
    fi
    # Run champion-common.md → "Epic-Aware Blocker Check" Step 2 for
    # BLOCKER_REPO/BLOCKER_NUM here — it sets EPIC_BLOCK_STATE.
    case "$EPIC_BLOCK_STATE" in
      resolved)
        : ;;  # epic already closed — dependency satisfied
      epic-complete-unpromoted)
        # All loom:epic-phase children closed but the epic itself still open:
        # the trap state (#5211). Do NOT treat this reference as a live block —
        # run champion-common.md Step 4 (idempotent flag → bounded escalation)
        # with DEPENDENT_ISSUE="$blocked", and let the other deps decide.
        DEPENDENT_ISSUE="$blocked"
        echo "  #$blocked: epic blocker $BLOCKER_REPO#$BLOCKER_NUM appears complete — not gating (see champion-common.md Step 4)"
        ;;
      blocked-not-started|blocked-in-progress)
        echo "  Still blocked: epic dependency $BLOCKER_REPO#$BLOCKER_NUM still has open (or no) phase children"
        ALL_RESOLVED=false
        break ;;
      *)
        # not-epic (or unclassified): the original plain state check. Plain `gh`
        # — NOT "$GH_READ": a stale CLOSED here removes `loom:blocked` from a
        # still-blocked issue, the highest-severity failure mode in this block.
        DEP_STATE=$(gh issue view "$BLOCKER_NUM" --repo "$BLOCKER_REPO" --json state --jq '.state' 2>/dev/null)
        if [ "$DEP_STATE" != "CLOSED" ]; then
          echo "  Still blocked: dependency $BLOCKER_REPO#$BLOCKER_NUM is still open"
          ALL_RESOLVED=false
          break
        fi ;;
    esac
  done

  # "Still blocked" is only a valid conclusion if waiting can ever end. Run the
  # bounded, cross-repo cycle detector on exactly this branch (#5213) — see
  # "Dependency-cycle detection" below for why it is gated here and nowhere else.
  if [ "$ALL_RESOLVED" = false ]; then
    # Second gate, before the walk: a cycle already surfaced on this issue is a
    # human's to break, and re-walking it every pass buys nothing. One cached
    # label read (backlog observation, not arbitration) replaces up to
    # --max-nodes forge reads. Cached("$GH_READ") — see "Cached forge reads".
    OP_HOLDS=$(loom-daemon labels list --property operator_gate --with-retired 2>/dev/null || echo loom:operator); export OP_HOLDS  # champion-common.md "Hold set"
    ALREADY_ROUTED=$("$GH_READ" issue view "$blocked" --json labels \
      --jq '($ENV.OP_HOLDS | split("\n")) as $o | [.labels[].name | select(IN($o[]))] | first // empty')

    if [ -z "$ALREADY_ROUTED" ]; then
      CYCLE_RC=0
      ./.loom/scripts/detect-dependency-cycle.sh --issue "$blocked" --report || CYCLE_RC=$?
      if [ "$CYCLE_RC" -eq 1 ]; then
        echo "  Dependency CYCLE on #$blocked — surfaced and routed to loom:operator; not re-deriving 'still blocked'"
      fi
    fi
  fi

  if [ "$ALL_RESOLVED" = true ]; then
    # Reason-only park gate (#16111): resolved `Blocked by` records are not
    # the whole park when a record naming no blocker (`blocker == null`,
    # not `transient`) was written AFTER them. That later record is what the
    # park is for now, and only a role or a human lifts it (2am#8896:
    # `attended: telemetry store`, parked 14:08 over blockers closed at
    # 10:09). Newest `at=` wins, compared as parsed timestamps in the daemon's
    # own `2026-11-30T14:08:39Z` shape, never line order. An undated or
    # unparseable `at` counts for nothing, so an older leftover `(unstated)`
    # record never holds (#14683); a `--transient` record keeps its own
    # release path. Unreadable or non-JSON => no hold signal (the gates below
    # still apply).
    #
    # guide.md → check_and_unblock's reason-only park gate: the jq verdict is
    # inlined VERBATIM (#16115): edit both copies together;
    # test-champion-pr-merge-unblock-gates.sh fails on any drift.
    #
    # `if / elif / else`, not `continue`: this branch is also eval'd
    # standalone (outside its loop) by test-champion-pr-merge-unblock-gates.sh,
    # where a bare `continue` errors and falls through into the gates below.
    reason_park=$(loom-daemon park-record parse --json <<<"$BLOCKED_BODY" 2>/dev/null | jq -r '
        def ts: .at // "" | try fromdateiso8601 catch empty;
        ([.records[]? | select(.blocker == null and .transient == null) | ts] | max) as $r
        | ([.records[]? | select(.blocker != null) | ts] | max) as $b
        | if $r != null and ($b == null or $r > $b) then "hold" else "clear" end') || reason_park=''
    if [ "$reason_park" = hold ]; then
      echo "  Skipped #$blocked (body dependency resolved, but a newer reason-only park record remains — leaving loom:blocked)"
    # Superseding-block gate (#4634/#7267): a resolved body dependency is NOT
    # sufficient on its own — a closing PR that is still OPEN and blocked,
    # operator-held or unmergeable keeps the hold, with no label edit and no
    # comment.
    elif [ "$(has_superseding_block "$blocked")" = "true" ]; then
      echo "  Skipped #$blocked (body dependency resolved, but a linked PR is still open and blocked — leaving loom:blocked)"
    else
      echo "  All dependencies resolved - unblocking #$blocked"
      # Resolved lifts `loom:blocked`; it never by itself grants `loom:issue`.
      # guide.md → check_and_unblock's remaining gates, in its order (#15942).
      #
      # Split-parent gate (#13635): a tracker whose children are all closed is
      # not work. `loom:issue` in its history can be an operator's accidental
      # add/remove, so approval archaeology alone would promote it to a Builder.
      # Exit 0 = split + all closed; 1 = not split; anything else = unreadable,
      # which fails closed (no promotion).
      split_out=$(loom-daemon forge parent split-state --parent "$blocked" 2>/dev/null); split_rc=$?
      if [ "$split_rc" != "1" ]; then
        gh issue edit "$blocked" --remove-label "loom:blocked"
        if [ "$split_rc" = "0" ]; then
          echo "  #$blocked: split parent, children all closed - loom:blocked removed, loom:issue NOT restored"
          ./.loom/scripts/post-comment.sh "$blocked" --body "**Unblocked** by PR #$PR_NUMBER (resolved #$CLOSED_ISSUE): dependencies resolved, and this is a split tracker whose children are all closed (${split_out#SPLIT_ALL_CLOSED }). Not restoring \`loom:issue\`: the children carry the code, so a Builder has nothing to build. It re-enters intake/curation, where Curator can close it as already covered.

---
*Automated by Champion role*"
        else
          echo "  #$blocked: children unreadable - loom:blocked removed, loom:issue NOT restored (fail closed)"
          ./.loom/scripts/post-comment.sh "$blocked" --body "**Unblocked** by PR #$PR_NUMBER (resolved #$CLOSED_ISSUE). Could not read this issue's children, so \`loom:issue\` was not restored (fail closed); it re-enters intake/curation.

---
*Automated by Champion role*"
        fi
      elif [ "$(was_previously_approved "$blocked")" = "true" ]; then
        # Approval archaeology: only an issue that carried `loom:issue` before it
        # was blocked may have it RESTORED. Restoring re-queues it as approved.
        gh issue edit "$blocked" --remove-label "loom:blocked" --add-label "loom:issue"
        ./.loom/scripts/post-comment.sh "$blocked" --body "**Unblocked** by PR #$PR_NUMBER (resolved #$CLOSED_ISSUE). Restored \`loom:issue\` (previously approved). Ready for implementation.

---
*Automated by Champion role*"
      else
        # Blocked pre-approval (e.g. Curator-blocked): NOT promoted into the
        # Builder queue — just clear loom:blocked and let it re-enter
        # curation/approval.
        echo "  #$blocked: not previously approved - loom:blocked removed, no loom:issue (re-enters curation/approval)"
        gh issue edit "$blocked" --remove-label "loom:blocked"
        ./.loom/scripts/post-comment.sh "$blocked" --body "**Unblocked** by PR #$PR_NUMBER (resolved #$CLOSED_ISSUE). Blocked before approval, so it re-enters curation/approval (\`loom:issue\` needs human/Champion approval).

---
*Automated by Champion role*"
      fi
    fi
  fi
done
```

#### Dependency-cycle detection (#5213)

**Why this exists.** Everything above is **single-hop and same-repo**: it asks "is
the issue named in `Blocked by: #N` closed yet?". That question has no reachable
answer when the declared dependencies form a **cycle** — A waits on B, B waits on
A — so the loop above re-derives `Still blocked` on every pass, forever, and
nothing in either issue's text makes the cycle visible. The motivating incident
ran for weeks across two repos before an operator found it by hand.

**`./.loom/scripts/detect-dependency-cycle.sh --issue <N> [--repo <owner/repo>]`**
closes that gap. It walks the same `(Blocked by|Depends on|Requires)` vocabulary
this file already parses — but **N hops instead of one**, and **across repos**,
following `owner/repo#N` and issue-URL references as well as bare `#N`. Exit codes
mirror `check-duplicate.sh`: **0** = no cycle within the bounds, **1** = cycle
detected, **2** = error. Read the marker lines on stdout (`CYCLE_PATH:`,
`CYCLE_NODES:`, `CYCLE_FINGERPRINT:`, `SEARCH_TRUNCATED:`, `UNREADABLE:`) rather
than re-deriving anything yourself.

| Property | How the script guarantees it |
|---|---|
| **Bounded cost** | Hard caps on hops (`--max-depth`, default 4), distinct issues fetched (`--max-nodes`, default 25) and edges examined (`--max-steps`, default 500); each issue is fetched at most once per run; reads go through `gh-cached`. A fired bound prints `SEARCH_TRUNCATED:`. |
| **Not on every pass** | Two gates precede it. (1) It is invoked **only** on the `ALL_RESOLVED=false` branch above — i.e. only once the cheap single-hop check has already concluded "still blocked",. (2) An issue already carrying `loom:operator` is skipped outright — a human already owns it. |
| **Surfaced, not silent** | `--report` posts **one** comment naming every node in the cycle and adds `loom:operator`. Breaking a cycle means deciding which declared edge is wrong or which side ships a partial first — a human decision Champion is not entitled to make. |
| **Idempotent** | The comment carries `<!-- champion:dep-cycle:<fingerprint> -->`, fingerprinted on the cycle's **node set** (sorted), so the same cycle discovered from either side collapses to one identity and is commented once; a genuinely different cycle still gets its own comment. |
| **Fail-safe** | A `CLOSED` node ends that branch of the walk (a resolved edge cannot deadlock anyone), an unreadable cross-repo issue is reported as `UNREADABLE:` rather than crashing, and without `--report` the script is strictly read-only. |

Do **not** remove `loom:blocked` when a cycle is found — the issue genuinely is
blocked. The change is that a human now owns it (`loom:operator`) instead of
Champion re-deriving the same dead conclusion on the next pass.

**A cycle is not the same finding as a completed-but-unpromoted epic.** If an
"Epic-Aware Blocker Check" section is present in `champion-common.md`, run it
**first** and let the cycle detector see only what survives it: a blocker whose
epic has in substance already shipped is a *resolvable* edge that the epic check
clears on its own, and reporting it as a deadlock would put a human in front of an
issue that needed no human. The two checks answer different questions — "has this
blocker actually finished?" versus "can this blocker ever finish?" — and the
detector is the fallback for the second, which only arises once the first has said
no. They share no state and no marker (`champion:epic-block:*` vs.
`champion:dep-cycle:*`), so either can land, be edited, or be removed without
touching the other.

### Step 5.5: Create Follow-on Issues

After a successful merge, file a follow-on only for a reproduced defect, a demonstrated blocking prerequisite, or an explicit request from a trusted operator to track specific remaining work. Check the merged revision and the linked issue. A TODO in a fixture, an `Out of Scope` or `Deferred` section, a phase heading and a non-blocking review suggestion can stay in the PR. A comment from an outside author is a lead to verify. The merge proceeds independently of this step.

Where to look for leads: markers the diff adds (`TODO`, `FIXME`, `HACK`), PR-body sections (`Follow-on`, `Deferred`, `Out of Scope`), and inline review notes, which the PR-facts read does not include (`<number>` is the merged PR): `gh api "repos/{owner}/{repo}/pulls/<number>/comments" --paginate --jq '.[] | "\(.user.login) (\(.author_association)) \(.path):\(.line // .original_line): \(.body)"'`. An inline note counts as an operator's request only when its author is trusted (`.loom/docs/comment-trust.md`). Each is a lead, not evidence: verify it against the merged revision, the linked issue's scope and existing coverage before filing. Finding nothing to file is a valid result.

If the evidence establishes no new work, finish here. Otherwise search open and closed issues for the specific behavior and `Follow-on from PR #N`. Reuse existing coverage. If the search fails, record the unfiled finding and the failed lookup in the completion output. For an uncovered case, prepare a title and body file stating what was observed, how to reproduce or verify it, and how it blocks the requested outcome. Cite the PR and put `Follow-on from PR #N` on its own line. Keep related findings together.

Only after that review set `FOLLOWON_TITLE` and `FOLLOWON_BODY_FILE` for this PR. Leave both unset when there is nothing to file. Run the filing block only in this merge's shell context, with the merged PR's number as `$1`; it ignores any inherited `PR_NUMBER`.

```bash
(
  PR_NUMBER=$1
  [[ "$PR_NUMBER" =~ ^[0-9]+$ ]] || exit 1
  [ -n "${FOLLOWON_TITLE:-}" ] && [ -s "${FOLLOWON_BODY_FILE:-}" ] || exit 0
  grep -Fxq "Follow-on from PR #$PR_NUMBER" "$FOLLOWON_BODY_FILE" || exit 1
  url=$(./.loom/scripts/create-issue.sh --title "$FOLLOWON_TITLE" \
    --body-file "$FOLLOWON_BODY_FILE" --label loom:triage) || exit 1
  ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "Follow-on filed for the verified remaining work: $url"
)
```

---
