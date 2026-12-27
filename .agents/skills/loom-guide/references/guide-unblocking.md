<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/guide-unblocking.md for skill loom-guide.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Guide — Unblocking Blocked Issues

> **Reference file for [`guide.md`](../SKILL.md)** (PR unblocking, stack roots, and awaiting-revision parks are in [`guide-unblocking-pr.md`](./guide-unblocking-pr.md)).

## Unblocking: Resolve Dependency Blocks

**Run every 15-30 minutes** to check if blocked issues can be unblocked when their dependencies resolve.

### Problem: Stuck Blocked Issues (and PRs, #8925)

When an issue OR pull request is marked `loom:blocked` due to a dependency, it
may stay blocked indefinitely even after the dependency resolves, leaving
ready work stuck and needing manual intervention.

`gh issue list` never returns a pull request, so `check_and_unblock` runs a
second enumeration, `check_and_unblock_prs` (below), rather than folding PRs
into the issue query; a PR clears to a review-lane label, never to
`loom:issue` (#8925).

### Check Blocked Issues

For each `loom:blocked` issue, check if all dependencies have resolved:

```bash
# Get all blocked issues
# --limit: gh defaults to 30 (#10553)
"$GH_READ" issue list --label "loom:blocked" --search "-label:loom:frozen" --state open --limit 1000 --json number,title,body

# For each issue:
# Parse body dependencies; unblock when all are closed
```

**A dependency stated only in a comment cannot be read here (#8925)** — this
routine reads the BODY only. Record the blocker as a **park record**
(`loom-daemon park-record render`; `.loom/docs/park-record.md`); its
`Blocked by: #N` / `OWNER/REPO#N` line already matches `parse_dependencies`.

### Dependency Parsing

Recognize these patterns in issue bodies. The phrase forms tolerate markdown
emphasis (`*`/`_`) and an optional colon between the phrase and the first
`#N` — e.g. `**Blocked by:** #1 (reason), #3 (reason)` — and every `#N` on a
matched line is captured, not just the first (#4508):

| Pattern | Example |
|---------|---------|
| Explicit blocker | `Blocked by #123`, `**Blocked by:** #123` |
| Depends on | `Depends on #123`, `_Depends on_ #123` |
| Requires | `Requires #123` |
| Task list (unchecked only) | `- [ ] #123: Description` — a checked `- [x] #123` records done work, not a gate (#7973) |
| Park record (wins) | `<!-- loom:park Blocked by: #123 ... -->` — when present, ONLY these lines are gates; unchecked acceptance-criterion `- [ ] #N` lines in the same body are not (#13414) |

```bash
parse_dependencies() {
  local body="$1"
  # Park record wins (#13414): a body carrying `<!-- loom:park ... -->` names its
  # gates there; ordinary `- [ ] #N` acceptance criteria must not count.
  # Read it through the daemon's code-masked parser (#13895): a marker demoted
  # to an inline code span (`park-record retract`) declares nothing, and a body
  # whose only park record was demoted must not fall through to the generic
  # patterns below, which cannot see code spans. Exit 1 = no live record
  # (e.g. every marker demoted): zero gates; exit 0 with empty output = a live
  # record with no stated blocker. Any other daemon failure keeps the legacy
  # grep path.
  if grep -q 'loom:park' <<<"$body"; then
    local park_deps prc
    park_deps=$(loom-daemon park-record parse <<<"$body") && prc=0 || prc=$?
    case "$prc" in
      0) printf '%s\n' "$park_deps"; return ;;
      1) return ;;
    esac
    grep -E '^[[:space:]]*<!-- loom:park [*_:[:space:]]*Blocked by' <<<"$body" \
      | sed -E 's/^[[:space:]]*<!-- loom:park //; s/ by=.*//' \
      | grep -oE '([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#[0-9]+' | sed 's/^#//' | sort -u
    return
  fi
  # Two-stage parse (#4508): select dependency lines (checkbox UNCHECKED-only,
  # #7973), then extract every N / OWNER/REPO#N. The sed stage between them
  # is the #14732/#14750 parent-reference rule, identical to
  # champion-common.md's extract_blocker_refs: a reference introduced by
  # `Part of` (case-insensitive, optionally followed by the one bounded word
  # `Epic` — Loom's generated `Part of Epic #N` vocabulary) names the issue's
  # PARENT, not a blocker, and is masked before extraction. The bound is
  # deliberate: no wider word run, so "Part of issue #2" and prose keep the
  # established whole-line capture. It keys off the introducing phrase, never
  # the number, so a parent genuinely declared again as a dependency still
  # counts. This branch only — the park-record branch above keeps its own
  # precedence (#13414).
  echo "$body" \
    | grep -E '(Blocked by|Depends on|Requires|\- \[ \])[*_:[:space:]]*([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#[0-9]+' \
    | sed -E 's/[Pp][Aa][Rr][Tt] [Oo][Ff][*_:.[:space:]]*([Ee][Pp][Ii][Cc][*_:.[:space:]]*)?([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)?#[0-9]+/ /g' \
    | grep -oE '([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#[0-9]+' | sed 's/^#//' | sort -u
}
```

### Approval Archaeology (restore vs. don't grant)

Only issues that previously carried `loom:issue` may have it restored (see the
Label Gate Policy exception above). Read the label event history; if never
applied, the issue was blocked pre-approval and must **not** be promoted into
the Builder queue.

```bash
was_previously_approved() {
  local number="$1"
  # True if `loom:issue` appears anywhere in the issue's label event history.
  # Per-issue /events + --paginate (#8742: repo-wide walk = ~300 calls on a
  # miss, ~6-day horizon); ascending; existence-only, so `head -1` suffices.
  [ -n "$(gh api --paginate "repos/{owner}/{repo}/issues/${number}/events?per_page=100" \
    --jq ".[] | select(.event == \"labeled\" and .label.name == \"loom:issue\") | 1" 2>/dev/null | head -1)" ] && echo true || echo false
}
```

### Superseding Block Check (#4634, extended #7267)

A body-declared "Depends on #N" can go stale once the issue moves further
through the lifecycle after it was written — e.g. `loom:blocked` gets
re-applied later for a completely different, *current* reason (an
implementation PR hitting the Doctor-cycle cap, a fresh block comment) while
the original body dependency has long since closed. Trusting only the body
dependency caused a live flip-flop loop on #4492 (Curator repeatedly stripped
`loom:blocked` while PR #4519 sat open with `loom:changes-requested`).

**#7267 extension**: the original check above only looked at the linked PR's
*labels*. It missed a linked PR's *merge state* — `mergeable ==
"CONFLICTING"` or `mergeStateStatus` in (`DIRTY`, `CONFLICTING`), which
the [When Dependencies Complete](../../loom-curator/references/curator-dependencies.md#when-dependencies-complete) check has always also treated as
an independent, sufficient block signal — and it missed `loom:operator` (a
Champion merge-risk hold: a human decision is pending on that PR, so
restoring `loom:issue` and re-queuing the issue for a **new** Builder is
premature no matter how "mergeable" the PR looks). Because Guide's narrower
check and Curator's fuller check no longer agreed on what counts as a
superseding block, Guide's automated "Unblocked" pass and Curator's
dependency re-check disagreed and flip-flopped `loom:blocked` on issue #6925
against its own implementing PR #7246 (`loom:pr`+`loom:operator`,
`mergeable=CONFLICTING`/`mergeStateStatus=DIRTY`) — four times in ~4 hours.
The function below folds in both signals so the two checks cannot diverge on
the case that actually occurred; `loom:operator` is intentionally checked
**unconditionally** here (not only when the merge state is also bad) even
though `curator.md` treats a bare `loom:operator` as insufficient for its
lower-stakes action (#6939/#6317) — restoring `loom:issue` re-queues a
brand-new Builder, so this check is deliberately a superset of Curator's.

**Before unblocking on a resolved body dependency, always run this check
first.** It is the primary, mechanical gate — not a heuristic — and it
overrides a fully-resolved body dependency:

```bash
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
```

**Secondary heuristic (fragile, optional defense-in-depth, does NOT override
the primary gate above):** if the primary check found no linked PR at all,
scan recent comments for the most recent explicit `loom:blocked`
justification (e.g. "doctor cycle exhausted", "Sweep coordination: blocking",
"Champion: re-blocking") and confirm that specific condition has since
cleared — not just that the body's stated dependency closed. Treat this as a
soft signal only; when in doubt, leave `loom:blocked` in place for a human or
a later pass to sort out.

### Unblocking Logic

For the **issue dependency check** (#15528), run `parse_dependencies "$body"`
even when working by hand. It reads ordinary declarations such as
`Depends on #962` and unchecked dependency boxes. For park records it uses
`loom-daemon park-record parse`. Pass only the printed dependencies to
`resolve_dep_states`. Proceed through the remaining gates only when the resolver
reports all dependencies resolved and `deps_fully_resolved` confirms every ref.

If `parse_dependencies` prints nothing, skip the dependency-based label edit
and “Unblocked” comment for that issue. On #8698, a checked box and two park
reasons cited closed issue #8674, but neither park declared it as a blocker.
Never fill an empty result from a checked box, `reason="..."` or other prose.
Continue the PR evidence check, awaiting-revision conversion and due transient
park release under their own rules below.

A **newer reason-only park record is the current hold (#16111)**. Resolved
`Blocked by` records are not the whole park when the body also carries a record
naming no blocker (`blocker == null`, not `transient`) with a **later** `at=`:
that later record is what the park is for now — a step only a role or a human
can finish — and `check_and_unblock` leaves `loom:blocked` in place, with a
kept-parked line and no comment. On 2am#8896, `reason="attended: telemetry
store"` (14:08) was written over blockers that closed at 10:09; the sweep read
only the closed blockers, restored `loom:issue` and dispatched a Builder about
hourly. The comparison is newest-`at=`-wins over parsed timestamps (the
daemon's `2026-11-30T14:08:39Z` shape), never line order. A record that is
undated, unparseable, or `--transient` (its own release path) counts for
nothing, so an **older** leftover `(unstated)` record — a released daemon hold,
a superseded Curator park (#14683) — never holds: the newer `Blocked by` record
wins and the sweep lifts when those blockers close. The PR side reads the same
signal through `pr_has_superseding_block` (`additional-park-record-*`).

Permanent block (#8742): `<!-- loom:permanent-block -->` (own line; quoted prose
doesn't count) counts from a trusted comment, or the body **only if its author is trusted** (`--with-body`). Champion
and `check_and_unblock_prs` check the same. Removing `loom:blocked` ⇒ audit comment.

```bash
has_permanent_block() {  # unreadable => true
  local t; t=$(loom-daemon forge trusted-comments --fetch "$1" --with-body 2>/dev/null) || { echo true; return; }
  jq -e 'any(.[]; (.body // "") | test("(^|\n)[ \t]*<!-- loom:permanent-block -->[ \t\r]*(\n|$)"))' <<<"$t" >/dev/null && echo true || echo false
}

has_restore_note() {  # #13414: latest trusted comment is a Champion/operator hold-restore note; unreadable => true
  local t; t=$(loom-daemon forge trusted-comments --fetch "$1" --with-body 2>/dev/null) || { echo true; return; }
  jq -e '(. | last | .body // "") | test("(^|\n)[ \t]*<!-- loom:hold-restored -->[ \t\r]*(\n|$)")' <<<"$t" >/dev/null && echo true || echo false
}

resolve_dep_states() {
  # #14710: every dependency's state comes from ONE daemon-side resolver, not
  # per-dep inline `gh issue view` reads. `dep-recheck-fingerprint dep-states`
  # reads each ref live, bound to its qualified OWNER/REPO#N, and fails
  # closed: an open draft, an unreadable read (failed/empty/shed), or an
  # answer naming a different repo or number all leave that dependency
  # unresolved. (On 2026-11-19 the inline loop read the cross-repo draft
  # example-org/tool-repo#630 as resolved and lifted a hold that was still live.) A
  # daemon failure — including an old binary without the subcommand — also
  # answers false: the hold is preserved, never guessed off. Output: line 1
  # `true`/`false` (all deps terminal?), line 2 the space-joined resolved
  # refs for the unblock announcement, both read through the daemon's
  # eval-safe KEY=VALUE quoting. `RESOLVED` is the closed subset (#15193):
  # it is announcement text only and never evidence that the hold may lift —
  # lift only on `ALL_RESOLVED=true` AND the `deps_fully_resolved` set gate.
  local out ALL_RESOLVED="" RESOLVED=""
  out=$(loom-daemon dep-recheck-fingerprint dep-states --refs "$1" 2>/dev/null) || out=""
  eval "$(printf '%s\n' "$out" | grep -E '^(ALL_RESOLVED|RESOLVED)=')" || true
  [ "$ALL_RESOLVED" = "true" ] || ALL_RESOLVED=false
  printf '%s\n%s\n' "$ALL_RESOLVED" "$RESOLVED"
}

deps_fully_resolved() {
  # #15193: the all-or-nothing gate. A park record set is robust to stale
  # citations of closed blockers ONLY if the hold lifts when EVERY cited
  # dependency is resolved — a verdict naming just the closed subset (three
  # of five children on a split tracker, say) must leave it parked. Both
  # lists are normalised the same way — whitespace-split (`parse_dependencies`
  # emits one ref per line, the daemon's `RESOLVED` one space-joined line)
  # and a leading `#` dropped from same-repo refs (`#104` -> `104`;
  # cross-repo OWNER/REPO#N tokens already match on both sides) — then the
  # deps side is filtered against the resolved set: any open, unknown, or
  # dropped dependency survives it, as does every dep against an empty
  # resolved list, and answers false. Fail closed, no label write, no
  # comment.
  local missing
  missing=$(printf '%s\n' "$1" | tr -s '[:space:]' '\n' | sed -e '/^$/d' -e 's/^#\([0-9][0-9]*\)$/\1/' \
    | grep -vxF -f <(printf '%s\n' "$2" | tr -s '[:space:]' '\n' | sed -e '/^$/d' -e 's/^#\([0-9][0-9]*\)$/\1/')) || true
  [ -z "$missing" ]
}

check_and_unblock() {
  # --limit: gh defaults to 30 (#10553)
  local blocked_limit=1000 blocked_json blocked_count
  # loom:frozen is dropped in the loop below.
  blocked_json=$("$GH_READ" issue list --label "loom:blocked" --state open --limit "$blocked_limit" --json number,body,title,labels)
  blocked_count=$(printf '%s\n' "$blocked_json" | jq 'length')
  if [ "$blocked_count" -ge "$blocked_limit" ]; then
    echo "WARNING: loom:blocked listing hit --limit $blocked_limit; truncated" >&2
  fi
  printf '%s\n' "$blocked_json" | jq -c '.[] | select(any(.labels[]?.name; . == "loom:frozen") | not)' | while read -r issue; do
    local number=$(printf '%s\n' "$issue" | jq -r '.number')
    local body=$(printf '%s\n' "$issue" | jq -r '.body')
    local title=$(printf '%s\n' "$issue" | jq -r '.title')

    [ "$(has_permanent_block "$number")" = "true" ] && continue  # #8742
    [ "$(has_restore_note "$number")" = "true" ] && continue  # #13414: Champion/operator restored the hold

    local deps=$(parse_dependencies "$body")

    if [ -z "$deps" ]; then
      # No parseable dependencies - skip
      continue
    fi

    # #14710: binding-verified, fail-closed dependency resolution — see
    # resolve_dep_states above. (An open cross-repo draft PR among the deps
    # answers false here; the hold survives.)
    local dep_verdict
    dep_verdict=$(resolve_dep_states "$deps")
    local all_resolved=$(printf '%s\n' "$dep_verdict" | sed -n '1p')
    local resolved_deps=$(printf '%s\n' "$dep_verdict" | sed -n '2p')

    # #15193: all-or-nothing gate, deliberately INDEPENDENT of the
    # `all_resolved` flag above — a misread verdict (or a Guide copying the
    # closed subset `RESOLVED` list into the announcement and restoring on
    # it) must not lift the hold. `resolved_deps` is announcement text only;
    # every parsed dependency has to be in it, or the issue stays parked
    # with no label write and no comment.
    deps_fully_resolved "$deps" "$resolved_deps" || continue

    if [ "$all_resolved" = true ]; then
      # Reason-only park gate (#16111): resolved `Blocked by` records are not
      # the whole park when a record naming no blocker (`blocker == null`,
      # not `transient`) was written AFTER them. That later record is what the
      # park is for now, and only a role or a human lifts it (2am#8896:
      # `attended: telemetry store`, parked 14:08 over blockers closed at
      # 10:09, was re-released hourly). Newest `at=` wins, compared as parsed
      # timestamps in the daemon's own `2026-11-30T14:08:39Z` shape, never
      # line order. An undated or unparseable `at` counts for nothing, so an
      # older leftover `(unstated)` record never holds (#14683); a
      # `--transient` record keeps its own release path. Unreadable or
      # non-JSON => no hold signal (the gates below still apply).
      local reason_park
      reason_park=$(loom-daemon park-record parse --json <<<"$body" 2>/dev/null | jq -r '
        def ts: .at // "" | try fromdateiso8601 catch empty;
        ([.records[]? | select(.blocker == null and .transient == null) | ts] | max) as $r
        | ([.records[]? | select(.blocker != null) | ts] | max) as $b
        | if $r != null and ($b == null or $r > $b) then "hold" else "clear" end') || reason_park=''
      if [ "$reason_park" = hold ]; then
        echo "Skipped #$number (body dependency resolved, but a newer reason-only park record remains — leaving loom:blocked): $title"
        continue
      fi

      # Superseding-block gate (#4634): a resolved body dependency is NOT
      # sufficient on its own — check whether a linked implementation PR is
      # still open with a blocking review state before trusting it.
      if [ "$(has_superseding_block "$number")" = "true" ]; then
        echo "Skipped #$number (body dependency resolved, but a linked PR is still open and blocked — leaving loom:blocked): $title"
        continue
      fi

      # Label gate: only RESTORE loom:issue if the issue was approved before it
      # was blocked. An issue blocked pre-approval (e.g. Curator-blocked) must
      # NOT be promoted into the Builder queue — just clear loom:blocked and let
      # it re-enter the curation/approval flow.
      # Split-parent gate (#13635): a tracker whose children are all closed is
      # not work. `loom:issue` in its history can be an operator's accidental
      # add/remove, so approval archaeology alone would promote it to a Builder.
      # Exit 0 = split + all closed; 1 = not split; anything else = unreadable,
      # which fails closed (no promotion).
      split_out=$(loom-daemon forge parent split-state --parent "$number" 2>/dev/null); split_rc=$?
      if [ "$split_rc" != "1" ]; then
        gh issue edit "$number" --remove-label "loom:blocked"
        if [ "$split_rc" = "0" ]; then
          ./.loom/scripts/post-comment.sh "$number" --body "🔓 **Unblocked**: Dependencies resolved ($resolved_deps), and this is a split tracker whose children are all closed (${split_out#SPLIT_ALL_CLOSED }). Not restoring \`loom:issue\`: the children carry the code, so a Builder has nothing to build. It re-enters intake/curation, where Curator can close it as already covered."
          echo "Unblocked #$number (split parent, children all closed; no loom:issue): $title"
        else
          ./.loom/scripts/post-comment.sh "$number" --body "🔓 **Unblocked**: Dependencies resolved ($resolved_deps). Could not read this issue's children, so \`loom:issue\` was not restored (fail closed); it re-enters intake/curation."
          echo "Unblocked #$number (children unreadable; no loom:issue): $title"
        fi
      elif [ "$(was_previously_approved "$number")" = "true" ]; then
        gh issue edit "$number" --remove-label "loom:blocked" --add-label "loom:issue"
        ./.loom/scripts/post-comment.sh "$number" --body "🔓 **Unblocked**: Dependencies resolved ($resolved_deps). Restored \`loom:issue\` (previously approved). Ready for implementation."
        echo "Unblocked #$number (restored loom:issue): $title"
      else
        gh issue edit "$number" --remove-label "loom:blocked"
        ./.loom/scripts/post-comment.sh "$number" --body "🔓 **Unblocked**: Dependencies resolved ($resolved_deps). Blocked before approval, so it re-enters curation/approval (\`loom:issue\` needs human/Champion approval)."
        echo "Unblocked #$number (back to curation, not approved): $title"
      fi
    fi
  done

  # Pull requests (#8925): a SEPARATE enumeration (`gh issue list` never
  # surfaces a PR) — see "Problem: Stuck Blocked Issues".
  check_and_unblock_prs
  guide_stack_roots                # #15970: a stack whose root cannot progress -> the root gets an owner
  convert_awaiting_revision_parks  # #10936: unnamed awaiting-revision parks -> revise path
  release_due_transient_parks      # #13606: expired `--transient` parks release by `until`
}
```
