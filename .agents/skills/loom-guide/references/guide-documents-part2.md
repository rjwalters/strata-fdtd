<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/guide-documents.md for skill loom-guide.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 2 of 6** of [`guide-documents.md`](./guide-documents.md).

```bash
# #6097 BUG, DO NOT REINTRODUCE: bumping `--limit` on the closed-issue query
# (#6086 raised it 200 -> 1000, believing 1000 was "well above realistic
# per-window volume") is not a durable fix — this repo's actual 30-day
# closed-issue count (1156, verified 2026-08-12 via `gh api search/issues`
# total_count, see #6096/#6097) already exceeded the raised cap within days.
# Any single fixed `--limit` is eventually outrun by review-cadence/role-count
# growth, and `gh issue list` never reports how many items truly matched the
# query, so a truncated 1000-row fetch and a genuinely-complete one are
# INDISTINGUISHABLE from its output alone — that ambiguity, not the specific
# number 1000, was the real bug. The two helpers below make correctness
# independent of any specific constant: `fetch_closed_issues_complete()` asks
# the search API's `total_count` field (the ground truth `gh issue list`
# doesn't expose) for the window's real size, and only if that exceeds the
# safety cap does it recursively bisect the date range until every
# sub-window is provably under the cap, merging the halves back together
# (deduped by number, since both halves share the boundary date). A
# self-check inside it also compares what was actually fetched against
# `total_count` for the *exact* window queried — not merely "count ==
# --limit", which cannot distinguish "truncated" from "the window
# legitimately closed exactly 1000 issues" — so any residual truncation is
# caught and logged instead of silently dropped (#6097 AC2).
_work_log_search_total_count() {
  # True count of items within a search range, via the search API's
  # `total_count` field. Echoes "-1" (never fails the caller) when the count
  # could not be determined — callers must treat that as "unknown", not
  # "zero". `-X GET` is REQUIRED: `gh api` silently switches its default HTTP
  # method to POST once any `-f`/`-F` flag is present, and `search/issues`
  # only accepts GET — a bare `-f q=...` 404s instead of searching. Resolves
  # `owner/repo` locally from the git remote (never `gh repo view --json
  # nameWithOwner`, which is GraphQL-backed and fails first under quota
  # exhaustion — #4659, and sweep.md's "Resolve the repository locally"
  # rule), mirroring check-duplicate.sh's `get_repo_nwo()` parse.
  #
  # `predicate` (#6144) generalizes this beyond the issue-side-only original:
  # it takes the search predicate as a second, optional argument — defaults
  # to `is:issue is:closed` (the original, issue-side behavior, unchanged for
  # every existing caller) so `fetch_closed_issues_complete()` needs no
  # changes. `_fetch_complete pr` passes `is:pr is:merged` instead —
  # GitHub's search API unifies issues and PRs under the same `search/issues`
  # endpoint, so no separate endpoint or `_pr` companion function is needed,
  # only a different predicate string.
  local search_range="$1"
  local predicate="${2:-is:issue is:closed}"
  # #13923: the repo is the one derived from the docs worktree (`GUIDE_REPO`),
  # never the cwd's remote — see the pin note in Step 1.
  local repo_nwo="${GUIDE_REPO:-}"
  if [ -z "$repo_nwo" ]; then
    echo "-1"
    return
  fi
  "$GH_READ" api -X GET search/issues \
    -f "q=repo:$repo_nwo $predicate $search_range" \
    --jq '.total_count' 2>/dev/null || echo "-1"
}

_fetch_complete() {
  # Fetch EVERY item of <kind> in [start, end) — end empty means open-ended,
  # ">=start" — without truncation, no matter how large the window's true
  # volume is. `depth` only guards a degenerate/malformed window from
  # recursing forever; it is never expected to bind in normal operation.
  #
  # One mechanism, two kinds (#6097 issue side, #6144 PR side — the PR side
  # was first written as a line-for-line copy). `fetch_closed_issues_complete`
  # and `fetch_merged_prs_complete` below are thin wrappers; a fix to the
  # bisection, the BSD/GNU `date` fallbacks or the depth cap is made here once.
  #
  #   kind=issue: closed:<range>, predicate `is:issue is:closed`,
  #               `gh issue list --state closed`, fields number,title,closedAt
  #   kind=pr:    merged:<range>, predicate `is:pr is:merged`,
  #               `gh pr list --state merged`, fields
  #               number,title,mergedAt,headRefName
  #
  # `headRefName` MUST stay in the PR field list — jq cannot filter on a field
  # gh was not asked to return, and `.headRefName` would silently be null
  # (update_work_log()'s `$GUIDE_DOCS_PR_EXCLUDE` filter depends on it).
  local kind="$1" start="$2" end="$3" depth="${4:-0}" safety_cap=1000
  local date_field predicate gh_noun gh_state json_fields label issue_ref
  case "$kind" in
    issue)
      date_field="closed"; predicate="is:issue is:closed"; gh_noun="issue"
      gh_state="closed"; json_fields="number,title,closedAt"
      label="closed-issue"; issue_ref="#6097" ;;
    pr)
      date_field="merged"; predicate="is:pr is:merged"; gh_noun="pr"
      gh_state="merged"; json_fields="number,title,mergedAt,headRefName"
      label="merged-PR"; issue_ref="#6144" ;;
    *)
      echo "_fetch_complete: unknown kind '$kind' (expected issue|pr)" >&2
      return 1 ;;
  esac

  local search_range
  if [ -n "$end" ]; then
    search_range="${date_field}:${start}..${end}"
  else
    search_range="${date_field}:>=${start}"
  fi

  local true_count
  true_count=$(_work_log_search_total_count "$search_range" "$predicate")

  if [ "$true_count" -gt "$safety_cap" ] 2>/dev/null && [ "$depth" -lt 10 ]; then
    # This window alone would truncate a single bounded fetch no matter how
    # large `--limit` is set — bisect by date and recurse on each half.
    local end_resolved start_epoch end_epoch
    end_resolved="${end:-$(date -u +%Y-%m-%d)}"
    start_epoch=$(date -u -d "$start" +%s 2>/dev/null || date -u -j -f %Y-%m-%d "$start" +%s)
    end_epoch=$(date -u -d "$end_resolved" +%s 2>/dev/null || date -u -j -f %Y-%m-%d "$end_resolved" +%s)

    if [ $(( (end_epoch - start_epoch) / 86400 )) -ge 2 ]; then
      local mid_epoch mid_date left right
      mid_epoch=$(( (start_epoch + end_epoch) / 2 ))
      mid_date=$(date -u -d "@$mid_epoch" +%Y-%m-%d 2>/dev/null || date -u -r "$mid_epoch" +%Y-%m-%d)
      left=$(_fetch_complete "$kind" "$start" "$mid_date" $((depth + 1)))
      right=$(_fetch_complete "$kind" "$mid_date" "$end" $((depth + 1)))
      # Merge via process substitution, NOT `--argjson` — a wide window's
      # halves can each be hundreds of KB of JSON, and passing that through
      # `--argjson`'s command-line argument blows past the OS `ARG_MAX` and
      # fails with "Argument list too long" (observed while validating this
      # fix against this repo's real 30-day volume, #6097).
      jq -c -s '.[0] + .[1] | unique_by(.number)' \
        <(printf '%s\n' "$left") <(printf '%s\n' "$right")
      return 0
    fi
    # Already down to a single day and still over the cap (or the depth cap
    # was hit first): fall through to the plain fetch below and let the
    # self-check warn — a >1000-in-one-day volume is implausible but must not
    # fail silently if it ever happens.
  fi

  local batch fetched_count
  batch=$("$GH_READ" "$gh_noun" list --state "$gh_state" --search "$search_range" --limit "$safety_cap" \
    --json "$json_fields")
  fetched_count=$(printf '%s\n' "$batch" | jq 'length')

  # #6097 AC2 self-check: compare the fetch against the search API's own
  # total_count for this EXACT window, not against `--limit`. A mismatch is
  # unambiguous evidence of truncation. Silent when total_count itself was
  # unavailable (-1) — that is "unknown", not "confirmed truncated".
  if [ "$true_count" -ge 0 ] 2>/dev/null && [ "$fetched_count" -ne "$true_count" ]; then
    echo "WARNING: $label fetch for window [$start, ${end:-now}) returned $fetched_count of $true_count (search API total_count) -- possible truncation, see $issue_ref." >&2
  fi

  printf '%s\n' "$batch"
}

fetch_closed_issues_complete() {
  _fetch_complete issue "$@"
}

# #6144 BUG, DO NOT REINTRODUCE: the PR-side candidate fetch used to end with
# a flat `gh pr list --state merged --search "merged:>=$since" --limit 1000`,
# with only a `count == 1000` stderr warning as a self-check — a strictly
# weaker signal than `total_count` because it cannot distinguish "truncated"
# from "the window legitimately merged exactly 1000 PRs". This repo's actual
# 30-day merged-PR count (1348, verified 2026-08-13 via `gh api search/issues`
# total_count) exceeded the cap for real, silently dropping 348 PRs the exact
# same way #6097 hit on the issue side. This wrapper routes through the same
# `_fetch_complete` bisection as `fetch_closed_issues_complete()`.
fetch_merged_prs_complete() {
  _fetch_complete pr "$@"
}

# #14116: per-file opt-out. `guide.docsMaintenance.skipDocs` is a JSON array of
# file names ("WORK_LOG.md" / "WORK_PLAN.md"); a listed file is neither created
# nor updated. Absent/`[]`/non-array/unreadable config = nothing skipped (today's
# behaviour); entries other than the two document names never match. No env
# override. $1 = the document name; returns 0 when it is skipped.
docs_maintenance_skipped() {
  jq -r '(.guide.docsMaintenance.skipDocs // []) | if type == "array" then .[] | strings else empty end' \
    .loom/config.json 2>/dev/null | grep -Fxq -- "$1"
}

# #13760: the exact canonical lines this tick publishes, composed mechanically
# from the verified candidate arrays ($new_prs / $new_issues) — the same text
# verify_work_log_provenance() gates below and the pass then writes verbatim.
# Grouping by date happens at write time; the gate needs only the lines
# themselves. Entry format is the renderer's: `- **PR #N**: Title` and
# `- **Issue #N** (closed): Title`.
#
# #16151 WITHHELD TITLES: $3 (optional) is a space-separated list of closed
# issue numbers whose title must not be published (the #8589 redaction rule
# in Step 2; update_work_log() passes $WORK_LOG_WITHHELD_TITLES). Each listed
# issue is rendered as the ONE fixed row carrying the literal
# `[title redacted]` in place of the title —
# `- **Issue #N** (closed): [title redacted]` — never a paraphrase, so the
# closure is still recorded (number and state, no text from the title)
# instead of the whole row being dropped and re-decided every tick. PR rows
# never take it. An absent or empty $3 renders every title verbatim.
# REDACTION LOCKSTEP: the literal below is the ONLY text
# verify_work_log_provenance() accepts in place of a closed issue's title,
# and the same literal Judge's docs_only_fast_path_worklog_check()
# (judge-docs-only-fast-path.md) accepts — change all three together.
compose_work_log_delta() {
  local prs="$1" issues="$2" withheld="${3:-}"
  printf '%s\n' "$prs" | jq -r '.[] | "- **PR #\(.number)**: \(.title)"'
  printf '%s\n' "$issues" | jq -r --arg withheld " $withheld " '.[]
    | . as $i
    | if ($withheld | split(" ") | index($i.number | tostring)) != null
      then "- **Issue #\($i.number)** (closed): [title redacted]"
      else "- **Issue #\($i.number)** (closed): \($i.title)" end'
}

# #13760 PROVENANCE GATE, DO NOT REMOVE: a Guide backfill once wrote another
# repository's merged history into WORK_LOG.md (sg13g2-vco#311 carried 61
# entries above that repo's highest number, verbatim titles from
# sg13g2-comparator). Every canonical entry line in $1 — the exact lines this
# tick is about to publish — must match the pinned repo's own forge state:
# the number must exist there, with the right kind (merged PR vs issue), in
# the right state (a PR merged, an issue closed), under exactly the title the
# renderer emits. A foreign listing's numbers can all exist under unrelated
# titles, so existence alone is NOT enough; a wrong kind (an issue recorded as
# a PR), a wrong state (an open PR, an open issue), and a title mismatch fail
# the same way. An unreadable item fails closed. One
# foreign/missing/wrong-kind/wrong-state/mismatched entry refuses the WHOLE
# delta (no partial writes). Distinct numbers are READ once each, but every
# record is VERIFIED: a repeated number's later records (a duplicate with a
# different title or kind included) are checked against the cached fetch, not
# skipped. Zero entries passes (nothing to verify — a no-op tick).
#
# TITLE ESCAPING LOCKSTEP: the renderer emits titles verbatim from the
# listing JSON's `.title`, so this gate compares verbatim too. The ONE
# exception is the withheld-title literal below (#16151). If the renderer
# ever applies any other escaping or redaction, the SAME transformation must
# be applied here in the same change — an unmirrored escaping fails closed
# and WORK_LOG.md stops updating.
#
# WITHHELD TITLES (#16151): a closed issue whose title must not be published
# (the #8589 host-identifier rule) is recorded by compose_work_log_delta()
# as the one fixed row `- **Issue #N** (closed): [title redacted]` instead of
# being dropped — a dropped row left the closure unrecorded and was
# re-decided every tick. This gate accepts that literal IN PLACE OF the title
# for an ISSUE record only, and only after the same number/kind/state checks
# as a verbatim row: the number must be a real closed issue of $GUIDE_REPO.
# Nothing else stands in for a title: the literal with any trailing text, a
# paraphrase, or a free-text description is simply not the forge title and is
# refused as a title mismatch, and a PR row carrying it is refused the same
# way (PR titles are out of scope, #16151). No title text is present in the
# row, so there is nothing of the withheld title to compare — or to leak.
#
# REPOSITORY METADATA CANNOT OVERRIDE THE TARGET BINDING: if an entry itself
# names a repository (`owner/other#N` qualifier), that identity must be the
# pinned `$GUIDE_REPO` — refused even when the number and title coincide with
# a real target item.
verify_work_log_provenance() {
  local delta="$1" line body mid num stated kind rest got got_title got_is_pr got_state got_merged bad=0
  local -A fetched=()
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    case "$line" in
      "- **PR "*) kind=pr ;;
      "- **Issue "*) kind=issue ;;
      *) continue ;;
    esac
    body="${line#- **}"
    mid="${body#* }"; mid="${mid%%\*\**}"
    num="${mid##*\#}"
    case "$num" in
      ''|*[!0-9]*) echo "provenance: unparseable WORK_LOG entry: $line" >&2; bad=1; continue ;;
    esac
    stated="${mid%%#*}"; stated="${stated%/}"
    if [ -n "$stated" ] && [ "$stated" != "$GUIDE_REPO" ]; then
      echo "provenance: entry claims repository $stated, not the pinned $GUIDE_REPO: $line" >&2
      bad=1; continue
    fi
    # One forge read per DISTINCT number, cached as the fetched tuple; every
    # record for that number — including a later duplicate with a different
    # title or kind — is still verified against the cached tuple (#14532).
    # $GH_READ (the 30 s-TTL cache) is deliberate here, unlike judge.md's
    # live reads: the cache key includes the repo path, so it cannot cross
    # repositories, and the read doubles as the per-number dedup.
    if [ -z "${fetched[$num]:-}" ]; then
      got="$("$GH_READ" api "repos/$GUIDE_REPO/issues/$num" --jq '"\(.title)\t\(.pull_request != null)\t\(.state)\t\((.pull_request.merged_at != null))"' 2>/dev/null)" || got=""
      if [ -z "$got" ]; then
        echo "provenance: cannot fetch #$num from $GUIDE_REPO" >&2; bad=1; continue
      fi
      fetched[$num]="$got"
    fi
    got="${fetched[$num]}"
    IFS=$'\t' read -r got_title got_is_pr got_state got_merged <<<"$got"
    if [ "$kind" = pr ]; then
      rest="${body#*\*\*: }"
      if [ "$got_is_pr" != "true" ]; then
        echo "provenance: #$num in $GUIDE_REPO is not a PR but the entry records one: $line" >&2
        bad=1; continue
      fi
      if [ "$got_merged" != "true" ]; then
        echo "provenance: #$num in $GUIDE_REPO is not a merged PR (open or closed unmerged) but the entry records one: $line" >&2
        bad=1; continue
      fi
    else
      rest="${body#*\*\* }"; rest="${rest#*\(closed\): }"
      if [ "$got_is_pr" != "false" ]; then
        echo "provenance: #$num in $GUIDE_REPO is not an issue but the entry records one: $line" >&2
        bad=1; continue
      fi
      if [ "$got_state" != "closed" ]; then
        echo "provenance: #$num in $GUIDE_REPO is not closed but the entry records a closed issue: $line" >&2
        bad=1; continue
      fi
    fi
    # #16151: the withheld-title literal replaces a CLOSED ISSUE's title; the
    # number/kind/state checks above already ran for this row, and no title
    # text is present to compare. Anything else falls through to the verbatim
    # comparison below.
    if [ "$kind" = issue ] && [ "$rest" = '[title redacted]' ]; then
      continue
    fi
    if [ "$rest" != "$got_title" ]; then
      echo "provenance: #$num title mismatch in $GUIDE_REPO (entry '$rest', forge '$got_title')" >&2
      bad=1
    fi
  done < <(printf '%s\n' "$delta")
  return "$bad"
}

update_work_log() {
  # #14116: a repo that opted out of WORK_LOG.md via
  # `guide.docsMaintenance.skipDocs` gets no create and no update, so return
  # before any forge query. Non-zero = "nothing written", like the debounce.
  if docs_maintenance_skipped WORK_LOG.md; then
    echo "WORK_LOG.md is listed in guide.docsMaintenance.skipDocs — skipping (no create, no update)."
    return 1
  fi

  # Neither PRs nor issues are filtered by a number watermark anymore — see
  # the #5516 (PR) and #5539 (issue) comments below. `work_log_max_issue()` /
  # `work_log_max_pr()` are not called here at all; presence checks against
  # the committed WORK_LOG.md decide what is new for both.

  # #5516 BUG, DO NOT REINTRODUCE: PR numbers increase in CREATION order, not
  # MERGE order — a lower-numbered PR can sit in review/Doctor longer than a
  # higher-numbered PR that merges first (observed: #5507 opened before, but
  # merged after, #5509). A pure `.number > $last_pr` filter drops that PR
  # PERMANENTLY the instant the watermark passes its number, because
  # `> $last_pr` can never become true for it again. So PR candidates below
  # are NOT filtered by number at all — they are bounded by merge *date*, and
  # kept/dropped via a presence check against the committed WORK_LOG.md
  # (Option 1 of #5516's Suggested Fix) instead of a watermark comparison.
  #
  # Widen the window by date, not just count: a fixed `--limit 50` can still
  # push an out-of-order PR out of the query entirely once 50 other PRs merge
  # after it before this phase's next tick. `merged:>=$since` bounds the
  # query by calendar time instead, so an out-of-order PR stays reachable for
  # as long as it is plausible for one to sit in review — 30 days is a
  # generous ceiling for Doctor/review dwell time. Shared below with the
  # issue-side `closed:>=$since` query (#5539) for the same reason: a flat
  # `--limit 50` on closed issues can push an out-of-order closure out of the
  # query too.
  local since
  since=$(date -u -d "${WORK_LOG_LOOKBACK_DAYS} days ago" +%Y-%m-%d 2>/dev/null || date -u -v-"${WORK_LOG_LOOKBACK_DAYS}"d +%Y-%m-%d)

  # Get merged-PR candidates in the window, minus this phase's own docs PRs.
  #
  # #6144 BUG, DO NOT REINTRODUCE: this used to end with a flat `gh pr list
  # --state merged --search "merged:>=$since" --limit 1000` (raised from 200
  # by #6086, on the belief that 1000 was "well above realistic per-window
  # merge volume"). It was not — this repo's actual 30-day merged-PR count
  # (1348, verified 2026-08-13) already exceeded it, silently truncating the
  # fetch the exact same way #6086 did at the lower threshold, and the same
  # way #6097 hit on the issue side. `fetch_merged_prs_complete()` (defined
  # above `update_work_log()`) replaces the fixed-`--limit` fetch: it checks
  # the search API's `total_count` for the window and only bisects the date
  # range when that count actually exceeds the safety cap, so correctness no
  # longer depends on outguessing this repo's volume. Kept as a separate
  # `_raw` variable (pre-filter) so a future self-check on the aggregate
  # result can still see the true fetched size — filtering out this phase's
  # own docs PRs first would understate it.
  local candidate_prs_raw
  candidate_prs_raw=$(fetch_merged_prs_complete "$since" "")
  local candidate_prs
  candidate_prs=$(printf '%s\n' "$candidate_prs_raw" \
    | jq -c "[.[] | select(($GUIDE_DOCS_PR_EXCLUDE) | not)] | sort_by(.mergedAt) | reverse")

  # Presence check (#5516 fix): keep a candidate only if "PR #<N>" is not
  # already literally recorded anywhere in the work-docs set (the active
  # WORK_LOG.md or a `work_log/` archive, #16197) — not whether its number is
  # above some watermark. This correctly KEEPS an out-of-order PR whose
  # number is below every previously-recorded PR but was itself never
  # written, and correctly DROPS anything (in or out of order, including
  # docs PRs already excluded above) that a prior tick already recorded.
  local new_prs="[]"
  while IFS= read -r pr_json; do
    [ -z "$pr_json" ] && continue
    local n
    n=$(printf '%s' "$pr_json" | jq -r '.number')
    if ! work_log_has_pr "$n"; then
      new_prs=$(printf '%s\n' "$new_prs" | jq -c --argjson pr "$pr_json" '. + [$pr]')
    elif [ "$WORK_LOG_FOUND_IN" = archive ]; then
      # Recorded only in a rotated-out archive (#16197). Not re-appended; the
      # active-file hit is the ordinary already-recorded case and stays silent.
      echo "WORK_LOG: PR #$n is already recorded in a work_log/ archive; not re-appending."
    fi
  done < <(printf '%s\n' "$candidate_prs" | jq -c '.[]')

  # #5539 BUG, DO NOT REINTRODUCE: issues do not reliably CLOSE in number
  # order either — a lower-numbered issue can stay open (blocked, deferred,
  # reopened) longer than a higher-numbered issue that closes first
  # (observed: 30 out-of-order-closed issues silently dropped from
  # WORK_LOG.md). A pure `.number > $last_issue` filter drops that issue
  # PERMANENTLY the instant the watermark passes its number, because
  # `> $last_issue` can never become true for it again — the exact #5516
  # failure shape, just on the issue side. So issue candidates below are NOT
  # filtered by number at all — they are bounded by close *date*, and
  # kept/dropped via a presence check against the committed WORK_LOG.md
  # (mirroring #5516's Option 1 fix) instead of a watermark comparison.
  #
  # Widen the window by date, not just count: `closed:>=$since` bounds the
  # query by calendar time (same 30-day `$since` computed above for PRs), so
  # an out-of-order issue stays reachable for as long as it is plausible for
  # one to sit open after a lower-numbered sibling closes.
  #
  # #6097 BUG, DO NOT REINTRODUCE: this used to end with a flat `--limit
  # 1000` (raised from 200 by #6086, on the belief that 1000 was "a safety
  # cap well above realistic per-window closed-issue volume"). It was not —
  # this repo's actual 30-day closed-issue count (1156, verified
  # 2026-08-12) already exceeded it, silently truncating the fetch the exact
  # same way #6086 did at the lower threshold. A plain `--limit` bump alone
  # can never be a permanent fix for this query: this repo's closed-issue
  # volume is high enough, and growing with review cadence/role count, that
  # ANY fixed constant will eventually be outrun again, and `gh issue list`
  # gives no signal that it happened. `fetch_closed_issues_complete()`
  # (defined above `update_work_log()`) replaces the fixed-`--limit` fetch:
  # it checks the search API's `total_count` for the window and only
  # bisects the date range when that count actually exceeds the safety cap,
  # so correctness no longer depends on outguessing this repo's volume.
  local candidate_issues
  candidate_issues=$(fetch_closed_issues_complete "$since" "" | jq -c 'sort_by(.closedAt) | reverse')

  # Presence check (#5539 fix, mirroring #5516's work_log_has_pr): keep a
  # candidate only if "Issue #<N>" is not already literally recorded
  # anywhere in the work-docs set (the active WORK_LOG.md or a `work_log/`
  # archive, #16197) — not whether its number is above some watermark. This
  # correctly KEEPS an out-of-order issue whose number is below every
  # previously-recorded issue but was itself never written, and correctly
  # DROPS anything (in or out of order) that a prior tick already recorded.
  local new_issues="[]"
  while IFS= read -r issue_json; do
    [ -z "$issue_json" ] && continue
    local n
    n=$(printf '%s' "$issue_json" | jq -r '.number')
    if ! work_log_has_issue "$n"; then
      new_issues=$(printf '%s\n' "$new_issues" | jq -c --argjson issue "$issue_json" '. + [$issue]')
    elif [ "$WORK_LOG_FOUND_IN" = archive ]; then
      # Recorded only in a rotated-out archive (#16197): a re-closed issue
      # whose latest close is inside the lookback but whose first close's row
      # has already been rotated out. Not re-appended — a second row here is
      # exactly what wedges `rotate_work_log()`'s conservation dry run.
      echo "WORK_LOG: issue #$n is already recorded in a work_log/ archive; not re-appending."
    fi
  done < <(printf '%s\n' "$candidate_issues" | jq -c '.[]')

  # If nothing new, skip. NOTE: `printf '%s\n' "$VAR" | jq`, never `echo "$VAR"
  # | jq` — zsh's `echo` builtin reinterprets `\n`/`\t` escapes by default,
  # corrupting captured `gh --json` output before jq ever parses it (#5094).
  # A tick whose only merged-PR candidates in the window are this phase's own
  # docs PRs, or PRs already recorded, lands HERE — `new_prs` is empty after
  # the exclusion/presence-check, so the phase reports "current" and returns
  # 1, and (with WORK_PLAN/README also unchanged) Step 5's `git diff --cached
  # --quiet` finds nothing to commit and creates no PR.
  local total_new
  total_new=$(( $(printf '%s\n' "$new_prs" | jq 'length') + $(printf '%s\n' "$new_issues" | jq 'length') ))
  if [ "$total_new" -eq 0 ]; then
    echo "No new merged PRs or closed issues. WORK_LOG.md is current."
    return 1
  fi

  # WORK_LOG debounce (#6133), DO NOT REINTRODUCE per-delta writes: before
  # this, ANY single new merged PR or closed issue (`total_new >= 1`) was
  # write-worthy on its own, so a steady stream of ordinary, individually
  # unremarkable merges each produced their own `docs: Guide document
  # maintenance update` PR on whichever tick first noticed them — observed
  # as 4 near-identical WORK_LOG-only docs PRs merged in ~3h for ~20 total
  # net lines (#6088-#6091). Unlike WORK_PLAN's periodic full-regenerate
  # (#5890/#5929, Step 3), WORK_LOG is append-only/event-driven — entries
  # never need to be correct "as of right now", only recorded before this
  # tick's presence-check window ages them out — so *batching* several
  # ticks' worth of accumulated entries into one write is the natural fit,
  # rather than gating a regenerated snapshot the way WORK_PLAN does. Two
  # knobs, evaluated together (mirrors `LOOM_WORK_PLAN_DEBOUNCE_SECS`'s
  # shape, plus an entry-count escape hatch WORK_PLAN has no equivalent of,
  # since a "diff" is binary for WORK_PLAN but WORK_LOG has a natural
  # "how much is pending" signal):
  #   - `workLogMinEntries` (default 1000): once the pending delta
  #     reaches this size, write IMMEDIATELY, debounce window or not. The
  #     default is a backstop for an extraordinary burst, not a routine
  #     trigger: at the earlier default of 5 a busy repo reached it within
  #     a tick or two, so the window below rarely applied (69 docs PRs in
  #     7 days on Loom's own repo, 30% of its merges). No entry is lost by
  #     waiting: the lookback is WORK_LOG_LOOKBACK_DAYS (30 days).
  #   - `LOOM_WORK_LOG_DEBOUNCE_SECS` (default 86400 = 24h, so about one
  #     docs PR per repo per day): below the
  #     min-entries threshold, a pending delta waits until at least this
  #     long has elapsed since WORK_LOG.md was last actually WRITTEN by a
  #     merged docs-maintenance PR, via `last_work_log_write_epoch()`
  #     (defined above) — the same forge-history anchor strategy as
  #     `last_work_plan_write_epoch()`, so nothing gitignored resets on a
  #     fresh checkout. The same length as
  #     `LOOM_WORK_PLAN_DEBOUNCE_SECS`'s default, so both files normally
  #     publish in one PR. The forge holds the live state meanwhile.
  # `LOOM_WORK_LOG_DEBOUNCE_NOW` is a test seam only (mirrors
  # `LOOM_WORK_PLAN_DEBOUNCE_NOW`) — never set it in normal operation.
  #
  # #6327: the debounce window is also overridable via
  # `guide.docsMaintenance.workLogDebounceSecs` in `.loom/config.json` —
  # mirrors the `guide.docsMaintenance.poolPressureThreshold`/
  # `poolPressureMaxDeferSecs` config-read pattern (#6141) below in Step 4b.
  # Precedence env var > config > default: `LOOM_WORK_LOG_DEBOUNCE_SECS`, if
  # set, always wins (preserves the existing test seam); otherwise the config
  # value is used if present; otherwise the 86400s default. A fleet operator
  # scaling dispatcher count up can widen this per-repo without hand-exporting
  # env vars into every host's role-runner environment.
  local debounce_secs min_entries
  debounce_secs="${LOOM_WORK_LOG_DEBOUNCE_SECS:-$(jq -r '.guide.docsMaintenance.workLogDebounceSecs // 86400' .loom/config.json 2>/dev/null)}"
  [ -n "$debounce_secs" ] || debounce_secs=86400
  min_entries="${LOOM_WORK_LOG_MIN_ENTRIES:-}"
  if [ -z "$min_entries" ]; then
    min_entries="$(jq -Rrs '
      . as $config
      | fromjson
      | select(.guide.docsMaintenance.workLogMinEntries | type == "number")
      # Preserve JSON string tokens while quoting raw numeric lexemes. jq 1.6
      # otherwise rounds numbers before we can check for a fraction.
      | $config
      | gsub("(?<quoted>\"(?:[^\"\\\\]|\\\\.)*\")|(?<number>-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)";
          if .number then (.number | tojson) else .quoted end)
      | fromjson
      | .guide.docsMaintenance.workLogMinEntries
      | strings
      | capture("^(?<whole>[0-9]+)(?:\\.(?<fraction>[0-9]+))?(?:[eE](?<exponent>[+-]?[0-9]+))?$")
      | (.fraction // "") as $fraction
      | (.whole + $fraction | sub("^0+"; "")) as $digits
      | select($digits != "")
      | ((.exponent // "0" | sub("^\\+"; "") | tonumber) - ($fraction | length)) as $shift
      | (($digits | length) + $shift) as $width
      # Bash compares signed integers. Bound the decimal width before padding.
      | select($width > 0 and $width <= 19)
      | if $shift >= 0 then
          $digits + ("0" * $shift // "")
        else
          select($digits[$width:] | test("^0+$")) | $digits[:$width]
        end
    ' .loom/config.json 2>/dev/null)" || min_entries=""
    if ! [ "$min_entries" -gt 0 ] 2>/dev/null; then
      min_entries=1000
    fi
  fi

  if [ "$total_new" -lt "$min_entries" ]; then
    local last_merged_epoch now_epoch elapsed
    last_merged_epoch="$(last_work_log_write_epoch)"
    now_epoch="${LOOM_WORK_LOG_DEBOUNCE_NOW:-$(date -u +%s)}"
    elapsed=$(( now_epoch - last_merged_epoch ))

    if [ "$last_merged_epoch" -gt 0 ] && [ "$elapsed" -lt "$debounce_secs" ]; then
      echo "WORK_LOG.md has $total_new pending entr(ies) (< ${min_entries}-entry threshold), and only ${elapsed}s since WORK_LOG.md was last written (< ${debounce_secs}s debounce) — batching for a later tick."
      return 1
    fi
  fi

  # #13760 PROVENANCE GATE, DO NOT REMOVE: before anything can be written,
  # compose the exact canonical lines this tick would publish and verify every
  # reference against the pinned repo — the number exists there, the kind
  # matches, the title matches (or the row is the withheld-title literal for
  # a closed issue listed in $WORK_LOG_WITHHELD_TITLES, #16151) — mirroring
  # the same gate Judge applies independently to the resulting docs PR. Any
  # foreign/missing/wrong-kind/mismatched/unreadable entry refuses the WHOLE
  # delta (fail closed, no partial writes) and names it on stderr; write ONLY
  # the verified lines.
  local delta
  delta="$(compose_work_log_delta "$new_prs" "$new_issues" "${WORK_LOG_WITHHELD_TITLES:-}")"
  if ! verify_work_log_provenance "$delta"; then
    echo "WORK_LOG.md NOT written: provenance check failed (fail closed) — see the provenance: lines above for the offending entries." >&2
    return 1
  fi

  # Group entries by date and prepend them to "$DOCS_WT/WORK_LOG.md" (below the
  # header/comment block and `## Archives` index, under the `## Entries`
  # heading, above the newest existing `### ` section; when a file has no
  # `## Entries` heading, add one after the index first (#15271)).
  # Format: ### YYYY-MM-DD
  #         - **PR #N**: Title
  #         - **Issue #N** (closed): Title
  #         - **Issue #N** (closed): [title redacted]   (withheld title, #16151)
  #
  # Append ONLY the verified delta above — the exact lines
  # `compose_work_log_delta` produced and `verify_work_log_provenance` passed
  # — never hand-add a docs PR the filter above removed, and never "helpfully"
  # log this tick's own PR. A withheld-title row is written exactly as
  # composed — the literal and nothing after it, never the title — and never
  # dropped: the row IS the record of the closure.
  #
  # Write with the Edit/Write tool against the ABSOLUTE "$DOCS_WT/WORK_LOG.md"
  # path — a repo-relative `WORK_LOG.md` resolves to the main checkout and is
  # denied by the worktree-isolation guards (see "Where This Phase Writes").
  #
  # No side-car state to update: the newly-written entries themselves are
  # what the next tick reads back from WORK_LOG.md — PR filtering via the
  # `work_log_has_pr` presence check (#5516), issue filtering via the
  # `work_log_has_issue` presence check (#5539), which a `[title redacted]`
  # row satisfies like any other. Excluded docs PRs are simply
  # never written, so they are re-queried and re-filtered every tick no
  # matter how long they sit outside WORK_LOG.md — harmless either way.

  return 0
}
```

Set `guide.docsMaintenance.workLogMinEntries` in `.loom/config.json` to a
positive JSON integer that the shell can compare. An absent or invalid setting
falls back to 1000. A nonempty `LOOM_WORK_LOG_MIN_ENTRIES` still takes precedence.

For example, loom-ui could set `workLogMinEntries` to 12 and
`workLogDebounceSecs` to 7200. Thirty minutes after a known Guide merge that
touched WORK_LOG, six pending records would wait, and 12 would be eligible.
A smaller delta becomes eligible two hours after that merge, on the next
eligible Guide pass. WORK_PLAN keeps its own window, except that a changed plan
also publishes with any WORK_LOG write (see "WORK_PLAN debounce" in Step 3).

**Entry format** (grouped by date, newest first):

```markdown
### 2026-01-31

- **PR #1803**: Fix Rust clippy errors across loom-daemon and loom-api
- **PR #1780**: Fix biome lint errors across quickstarts and src/lib
- **Issue #1770** (closed): Stale heartbeat messages from previous phase
- **Issue #1769** (closed): [title redacted]
```

The last row is the withheld-title shape (#16151): the exact literal and
nothing after it, written in place of a closed issue's title that must not be
published — never instead of the row.
