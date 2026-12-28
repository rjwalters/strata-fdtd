<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/guide-documents.md for skill loom-guide.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 4 of 6** of [`guide-documents.md`](./guide-documents.md).

```bash
# #14785 open-PR linkage — the Guide-side mirror of native Builder
# admission's OPEN_PR leg (`loom-daemon forge check-claim`: the closes-graph
# ∪ #6216 timeline phrase probe, plus leg 0's exact-branch match in
# worktree_ops/linked_pr_listing.rs). Reads the open-PR inventory JSON on
# stdin and emits ONE sorted JSON array of (linked issue, linking PR) rows:
# {"issue":N,"pr":P,"stage":S}.
#
# An open PR is linked to issue N when
#   - it is in N's closes-graph (`closingIssuesReferences`), or
#   - its body references N with a #6216 linking phrase — Closes/Fixes/
#     Resolves #N, Part of #N, Contributes to #N: case-insensitive,
#     tolerant of markdown emphasis/colon between phrase and #N,
#     word-bounded on both sides. A bare "#N" mention is NOT a link
#     (#8940), and neither is `Part of Epic #N` — the one bounded `Epic`
#     word makes the reference name the issue's PARENT (b89d38d1e's rule),
#     and the native phrase filter rejects it the same way, or
#   - its head is the exact Builder branch `feature/issue-N` in this
#     repository (`worktree_ops::naming::BRANCH_PREFIX`); a
#     cross-repository (fork) PR's head is never this repo's builder branch.
# The scan pattern is the jq/Oniguruma rendering of the Rust
# `LINKAGE_PHRASE` constant (worktree_ops/gh.rs, `[[:space:]]` for `\s`);
# test-guide-work-plan-ready-open-pr-exclude.sh pins the two in lockstep so
# they cannot drift apart.
#
# `stage` summarizes the PR's own state for the listing section, in this
# precedence: held (`loom:operator`/`loom:blocked`) > approved (`loom:pr`)
# > fix in progress (`loom:treating`) > changes requested (`loom:changes-requested`)
# > in review (`loom:review-requested`) > draft (`isDraft`) > unlabeled.
open_pr_linkage_rows() {
  jq -c '
    [ .[] | . as $pr |
      [ ($pr.closingIssuesReferences // [])[].number // empty,
        (($pr.body // "")
          | [scan("(?i)(?:^|[^0-9A-Za-z])(?:(clos(?:e|es|ed)|fix(?:es|ed)?|resolv(?:e|es|ed))|(part[[:space:]]+of|contributes[[:space:]]+to))[*_:[:space:]]*#([0-9]+)")]
          | .[] | .[2] | select(. != null)
          | select(startswith("0") | not) | tonumber),
        (if ($pr.isCrossRepository // false) then empty
         else ($pr.headRefName // "")
              | select(test("^feature/issue-[0-9]+$"))
              | sub("^feature/issue-"; "")
              | select(startswith("0") | not) | tonumber
         end) ]
      | unique | .[]
      | {issue: ., pr: $pr.number,
         stage: (if any($pr.labels[]?.name; . == "loom:operator" or . == "loom:blocked") then "held"
                 elif any($pr.labels[]?.name; . == "loom:pr") then "approved"
                 elif any($pr.labels[]?.name; . == "loom:treating") then "fix in progress"
                 elif any($pr.labels[]?.name; . == "loom:changes-requested") then "changes requested"
                 elif any($pr.labels[]?.name; . == "loom:review-requested") then "in review"
                 elif ($pr.isDraft // false) then "draft"
                 else "unlabeled" end)} ]
    | sort_by(.issue, .pr)'
}

# #14785: the ` — open PR #8001 (approved), #8004 (draft)` suffix the
# "Issues with Open PRs (Not Dispatchable)" section renders for issue $1,
# from the open_pr_linkage_rows() array on stdin. Empty output when nothing
# links $1. PR-number-sorted, so the section is deterministic (#6993).
# Called by BOTH render_plan_body() and verify_plan_provenance() — one
# definition, so the gate cannot drift from the render (#13384 discipline).
open_pr_annotation() {
  jq -r --argjson n "$1" '
    [ .[] | select(.issue == $n) ] | sort_by(.pr)
    | if length == 0 then empty
      else " — open PR" + (if length > 1 then "s" else "" end) + " "
           + (map("#\(.pr) (\(.stage))") | join(", "))
      end'
}

# #15325: the hold suffix an Approved / Operator Attention PR row carries.
# Reads ONE PR object (needs `.labels` and `.body`) on stdin. Empty output when
# the PR carries neither `loom:operator` nor `loom:blocked` — an unheld row is
# byte-identical to what it always was, and a park record on an unheld PR is
# stale and ignored. A held PR gets ` *(held)*`, or ` *(held: <reason>)*` when
# `loom-daemon park-record parse --json` (the daemon parser, which already
# ignores markers demoted to code spans, #13895) yields a live record: the LAST
# record's `reason`, else ` blocked by #N` from its blocker. The reason is PR
# body free text, so it is flattened to one line, stripped of Markdown/HTML
# metacharacters and capped at 160 characters. Nothing is inferred from the
# title or other prose, and any parse failure degrades to bare ` *(held)*`.
# No clock reads: output depends on the PR object alone (#6993).
# Called by BOTH render_plan_body() and verify_plan_provenance() — one
# definition, so the gate cannot drift from the render (#14785 pattern).
approved_hold_suffix() {
  local pr recs out
  pr="$(cat)"
  printf '%s' "$pr" | jq -e 'any(.labels[]?.name; . == "loom:operator" or . == "loom:blocked")' >/dev/null 2>&1 || return 0
  recs="$(printf '%s' "$pr" | jq -r '.body // ""' | loom-daemon park-record parse --json 2>/dev/null)" || recs=""
  [ -n "$recs" ] || recs='{}'
  out="$(printf '%s' "$recs" | jq -r '
    def clean: tostring
      | gsub("[\\r\\n\\t]+"; " ") | gsub("`"; "\u0027") | gsub("\\|"; "/") | gsub("_"; "-")
      | gsub("[*<>\\[\\]\\\\]"; "") | gsub("\\s+"; " ") | sub("^ "; "") | sub(" $"; "");
    (.records // [] | last // {}) as $r
    | (($r.reason // "") | if type == "string" then clean else "" end) as $why
    | (if ($r.blocker | type) == "number" and $r.blocker > 0
       then "blocked by "
            + (if ($r.blocker_repo | type) == "string" and ($r.blocker_repo | test("^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$"))
               then $r.blocker_repo else "" end)
            + "#" + ($r.blocker | tostring)
       else "" end) as $blk
    | (if $why != "" then $why else $blk end)
    | if length > 160 then .[0:159] + "…" else . end
    | if . == "" then " *(held)*" else " *(held: " + (sub(" $"; "")) + ")*" end' 2>/dev/null)" || out=""
  printf '%s' "${out:- *(held)*}"
}

# #17930: the draft suffix an Approved / Operator Attention PR row carries
# AFTER approved_hold_suffix(). Reads ONE PR object (needs `.isDraft`) on
# stdin. Empty output unless the PR is a draft — a non-draft row is
# byte-identical to what it always was, and a missing flag is not a draft.
# A draft gets ` *(draft: not queued)*` because the Champion queue
# (`loom-daemon pr-queue --role champion`, pr_planning.rs `ordered_queue()`)
# drops drafts, so an unmarked draft row under a blurb that queues every
# unmarked PR was false. Reads the forge's own draft flag only — never the
# title or other prose — and empty input (the PR is not in the fetch) yields
# nothing: jq 1.6 exits 0 on zero-byte input under `-e`, so the presence
# check is the shell's, not jq's (#14575). No clock reads: output depends on
# the PR object alone (#6993).
# Called by BOTH render_plan_body() and verify_plan_provenance() — one
# definition, so the gate cannot drift from the render (#14785 pattern).
approved_draft_suffix() {
  local pr
  pr="$(cat)"
  [[ "$pr" =~ [^[:space:]] ]] || return 0
  printf '%s' "$pr" | jq -e '.isDraft == true' >/dev/null 2>&1 || return 0
  printf ' *(draft: not queued)*'
}

# Render the plan body EXACTLY as it will be written between the markers —
# headings, blurbs, blank lines and all. `render_plan_body` is the single
# source of truth for that region's shape.
render_plan_body() {
  # $1 = heading, $2 = blurb (may be empty), $3 = body (may be empty)
  section() {
    printf '## %s\n' "$1"
    [ -n "$2" ] && printf '\n%s\n' "$2"
    printf '\n%s\n' "${3:-_None._}"
  }
  # Bullet count of a section body ("" -> 0), for the Backlog Balance table.
  count() { [ -z "$1" ] && printf '0' || printf '%s\n' "$1" | grep -c '^- '; }

  # #6993, DO NOT DROP THE `sort_by(.number)`: every list below is piped
  # through an explicit `sort_by(.number)` before bullets are formatted.
  # GitHub's search-backed listings are NOT stably ordered — two items whose
  # default ordering key ties (labeled within the same second, or split across
  # a pagination boundary) can swap positions between two otherwise-identical
  # queries with ZERO underlying state change. `update_work_plan()` compares
  # `render_plan_body()`'s output byte-for-byte against the committed region
  # (correctly — see the #5413 note there), so an unsorted render makes pure
  # reorder noise indistinguishable from a genuine label-state change, and
  # every ordering flip becomes a real docs-maintenance PR whose entire
  # content is a cosmetic swap (PR #6988 merged exactly such a 2-line diff).
  # Sorting on the issue/PR number — a stable, content-derived key — removes
  # the nondeterminism at the source. It changes only the ORDER within a
  # section, never which items appear in it.
  local held vimp imp ready building review approved curated proposals epics
  # #13908: `loom:frozen` is not the only hold. The priority, proposal and
  # epic queries below filtered `loom:frozen` alone, so an issue carrying any
  # other registry hold (`loom:blocked`, `loom:operator`, retired names until
  # `labels migrate`, #11795) rendered as takeable work with no indication it
  # is held. Held entries stay in place — a `## Blocked` section was rejected
  # as a bigger surface that reshapes the byte-for-byte-checked region — but
  # gain a ` *(held)*` suffix, the convention ` *(curated)*` / ` *(hermit)*`
  # already set. The set is the registry's full hold list (`$hold_q`, hoisted
  # above its first consumer; literal fallback only when the daemon call
  # fails, as before), never a hardcoded label list, and `loom:frozen` stays
  # fully excluded by each query's own select(). gh's jq flag cannot bind jq
  # variables, so the hold set rides inline as a JSON array literal (built by
  # jq itself, so it stays well-formed whatever the registry returns) inside
  # a suffix expression appended to each query's jq program.
  local ready_json hold_q hold_names held_sfx op_q
  hold_q=$(loom-daemon labels list --property hold --with-retired 2>/dev/null || printf 'loom:blocked\nloom:operator\nloom:frozen')
  hold_names=$(printf '%s' "$hold_q" | jq -Rsc 'split("\n") | map(select(length > 0))')
  held_sfx=' + (if any(.labels[]?.name; . as $n | '"$hold_names"' | index($n)) then " *(held)*" else "" end)'
  op_q=$(loom-daemon labels list --property operator_gate --with-retired 2>/dev/null || echo loom:operator)
  # #11103: the two priority levels, one section each.
  vimp=$("$GH_READ" issue list --label "loom:very-important" --state open --limit 200 --json number,title,labels \
    --jq 'sort_by(.number) | .[] | select(any(.labels[]?.name; . == "loom:frozen") | not) | "- **#\(.number)**: \(.title)"'"$held_sfx")
  imp=$("$GH_READ" issue list --label "loom:important" --state open --limit 200 --json number,title,labels \
    --jq 'sort_by(.number) | .[] | select(any(.labels[]?.name; . == "loom:frozen") | not) | "- **#\(.number)**: \(.title)"'"$held_sfx")
  # #7008/#7071: `ready` excludes every hold (registry sets, retired names
  # included until `labels migrate`, #11795) and loom:building, the same way
  # "Finding Work" does; `building` excludes the operator holds.
  #
  # #7083/#14785: `ready_json` is fetched here as raw JSON (not pre-formatted
  # bullets) because it still needs one more filter below — issues carrying
  # an open linked PR are not dispatchable (native admission's OPEN_PR leg,
  # #14785; previously only loom:pr merge-pending ones, #7083) — but that
  # exclusion set can only be derived once the open-PR inventory (fetched
  # further down) is in hand, so the final bullet-formatted `ready` is
  # assembled after it.
  ready_json=$("$GH_READ" issue list --label "loom:issue" --search "-label:loom:building $(sed 's/^/-label:/' <<<"$hold_q" | tr '\n' ' ')" --state open --limit 200 --json number,title \
    --jq 'sort_by(.number)')
  building=$("$GH_READ" issue list --label "loom:building" --search "$(sed 's/^/-label:/' <<<"$op_q" | tr '\n' ' ') -label:loom:frozen" --state open --limit 200 --json number,title \
    --jq 'sort_by(.number) | .[] | "- **#\(.number)**: \(.title)"')
  # #5930/#6457: PRs carrying `loom:operator` are Judge-approved work stuck on
  # a human merge-risk-hold decision — folded into the generated region (see
  # the "#5930, DO NOT put a hand-written narrative section outside the
  # markers" note above) so it is exactly as (non-)volatile as every other
  # section here, and so it is included FIRST since it is the single
  # highest-priority thing an operator can act on. `held` is derived from
  # `approved`'s already-fetched PR list (filtered on `loom:operator` label
  # membership) rather than a second independently-cached/independently
  # search-indexed `gh pr list --label "loom:operator"` query, so the two can
  # never disagree about which open `loom:pr` PRs also carry `loom:operator`
  # (#6457 — a PR labeled `loom:operator` moments before generation could
  # appear in "Approved" but be silently omitted from the Pileup section).
  #
  # #6993: `pr_inventory` is sorted ONCE here, at the source, so BOTH the
  # `approved` and the `held` renders below inherit the same deterministic
  # order without either derivation needing its own sort (and without
  # reintroducing a second query, which #6457 removed on purpose).
  #
  # #14785: this ONE bounded open-PR inventory — broadened from the
  # `pr list --label "loom:pr"` fetch `approved_json` used to issue (#7083)
  # to every open PR — now also feeds the Ready open-PR-admission filter
  # below. Native Builder admission (`loom-daemon forge check-claim` →
  # `OPEN_PR #X`) refuses an issue on ANY open linked PR at ANY stage —
  # closes-graph, #6216 body phrase, or exact `feature/issue-N` branch —
  # not only `loom:pr`-labeled merge-pending ones, so Ready (operator
  # ruling 2026-11-23, option a) must subtract the wider set or it keeps
  # counting work a Builder cannot claim. `approved_json` stays a jq filter
  # of this single fetch (label + not frozen), so the Approved/held renders
  # are byte-identical to the labelled query and the #6457/#6993
  # one-query/one-sort invariants hold (byte-identical only while the repo has
  # <=200 open PRs: the 200 limit now spans ALL open PRs, so past that the
  # Approved/held sections can under-report; the truncation note renders in the
  # Issues-with-Open-PRs blurb). A failed read fails the whole
  # classification visibly — the note below lands in the rendered section
  # and update_work_plan() refuses to write over it — rather than silently
  # rendering an unfiltered Ready. The signal is IN BAND (the rendered body
  # carries the unreadable note): render_plan_body() runs in a $(...) subshell
  # in update_work_plan(), so a flag variable set here would never reach the
  # caller. Do not replace this with a cross-function global.
  local pr_inventory inventory_ok=1
  pr_inventory=$("$GH_READ" pr list --state open --limit 200 \
    --json number,title,labels,isDraft,headRefName,isCrossRepository,body,closingIssuesReferences \
    --jq 'sort_by(.number)') || { pr_inventory="[]"; inventory_ok=""; }
  if [ -n "$inventory_ok" ] && ! printf '%s' "$pr_inventory" | jq -e -s 'length == 1 and (.[0] | type == "array")' >/dev/null 2>&1; then
    pr_inventory="[]"; inventory_ok=""
  fi
  local inventory_note=""
  if [ -z "$inventory_ok" ]; then
    inventory_note="_Open-PR inventory unreadable — Ready is NOT net of open-PR admission this tick (native admission still applies at claim time)._ <!-- loom:inventory-unreadable -->"
  elif [ "$(printf '%s' "$pr_inventory" | jq 'length')" -ge 200 ]; then
    inventory_note="_Open-PR inventory hit its 200-PR read limit — open-PR linkage below may be incomplete._"
  fi
  local approved_json
  approved_json=$(printf '%s' "$pr_inventory" | jq -c \
    '[.[] | select(any(.labels[]?.name; . == "loom:pr")) | select(any(.labels[]?.name; . == "loom:frozen") | not)]')
  # #16147: `review` — the "PRs Awaiting Review" section AND its
  # `| PRs awaiting review | N |` count — is the third jq filter of this one
  # inventory, not its own search-backed labelled `gh pr list` query. That
  # query resolves through GitHub's search index, which was measured missing
  # an open PR entirely (the unlabelled listing returned 4 open PRs, the
  # labelled search 3, seconds apart), so a live, labelled PR silently
  # vanished from the section and from the count meant to disclose it — and
  # a hand-restored row was erased again by the next byte-for-byte
  # regeneration. Same guarantees as before (#14099): the label select, the
  # frozen exclusion and the `$held_sfx` suffix; the inventory's one
  # number-sort (#6993) is inherited, not repeated. An unreadable inventory
  # renders it empty behind the inventory-unreadable note, which already
  # makes update_work_plan() refuse to write.
  review=$(printf '%s' "$pr_inventory" | jq -r \
    '.[] | select(any(.labels[]?.name; . == "loom:review-requested")) | select(any(.labels[]?.name; . == "loom:frozen") | not) | "- **#\(.number)**: \(.title)"'"$held_sfx")
  # #13928: surface the closes-graph this query already fetched — a
  # merge-pending PR bullet annotates the issues it closes ("— closes #N"),
  # the single fact that explains why those issues are absent from "Ready"
  # below. Derived from $approved_json alone (no new forge query, the #6457
  # discipline); a PR with empty closingIssuesReferences renders exactly as
  # before. `held` bullets stay unchanged.
  #
  # #15325: a held approval (`loom:operator`/`loom:blocked`) is not queued for
  # Champion auto-merge, so its row — under Approved AND Operator Attention —
  # carries approved_hold_suffix() (` *(held)*` / ` *(held: <reason>)*`, the
  # reason from the PR's live park record). The suffixes are computed once per
  # marked PR into `row_sfx_json` ({"<number>": "<suffix>"}; an unmarked PR has
  # no entry, so its row is unchanged) and both lists below stay jq pipelines
  # over the one `$approved_json`. verify_plan_provenance() calls the same helpers.
  #
  # #17930: a draft is not queued either (the Champion queue drops drafts), so
  # a draft row carries approved_draft_suffix() (` *(draft: not queued)*`)
  # AFTER the hold marker: held, with its reason if any, then draft. The loop
  # therefore visits every held OR draft PR and `row_sfx_json` holds each
  # one's complete row suffix; a PR that is neither has no entry and its row
  # is byte-identical to before. Operator Attention still lists held PRs only
  # (the `held` select reads labels alone), so a draft without a hold never
  # lands there; a held draft's row picks up the draft marker by the same
  # lookup, so both sections show the same two facts.
  local row_sfx_json='{}' mk_json mk_sfx
  while IFS= read -r mk_json; do
    [ -n "$mk_json" ] || continue
    mk_sfx="$(approved_hold_suffix <<<"$mk_json")$(approved_draft_suffix <<<"$mk_json")"
    row_sfx_json="$(jq -c --arg n "$(jq -r '.number' <<<"$mk_json")" --arg s "$mk_sfx" '. + {($n): $s}' <<<"$row_sfx_json")"
  done <<<"$(printf '%s' "$approved_json" | jq -c '.[] | select(([(.labels // [])[].name] | index("loom:operator") or index("loom:blocked")) or .isDraft == true)')"
  approved=$(printf '%s' "$approved_json" | \
    jq -r --argjson sfx "$row_sfx_json" '.[] | ([(.closingIssuesReferences // [])[].number] | sort) as $closes | "- **#\(.number)**: \(.title)" + (if ($closes | length) > 0 then " — closes " + ($closes | map("#" + tostring) | join(", ")) else "" end) + ($sfx[(.number | tostring)] // "")')
  held=$(printf '%s' "$approved_json" | jq -r '.[] | select([(.labels // [])[].name] | index("loom:operator") or index("loom:blocked")) | "- **#\(.number)**: \(.title)"')
  # #15325: the held rows keep the plain jq derivation above (a standalone,
  # self-contained filter); each row then gains the same suffix its Approved
  # row carries, looked up by PR number in `row_sfx_json`.
  local held_row held_n held_out=""
  while IFS= read -r held_row; do
    [ -n "$held_row" ] || continue
    held_n="${held_row#- **#}"; held_n="${held_n%%\**}"
    held_out+="${held_row}$(jq -r --arg n "$held_n" '.[$n] // ""' <<<"$row_sfx_json")"$'\n'
  done <<<"$held"
  held="${held_out%$'\n'}"
  # #14785: the linked-issue set now comes from the full inventory via
  # open_pr_linkage_rows() — the same closes-graph ∪ #6216-phrase ∪
  # exact-branch union the native OPEN_PR admission leg uses — instead of
  # `approved_json`'s closes-graph alone (#7083, which kept mid-review and
  # partial-PR issues listed as dispatchable). ONE derivation feeds both the
  # Ready filter and the listing section below, so the section, the count
  # and the filter can never disagree. When the inventory read failed the
  # rows are empty and Ready renders unfiltered (fail-open, matching the
  # native guard's ProbeFailed contract) with the visible note above.
  local openpr_rows_json
  openpr_rows_json="$(printf '%s' "$pr_inventory" | open_pr_linkage_rows)"
  local pr_linked_issues
  pr_linked_issues=$(printf '%s' "$openpr_rows_json" | jq -c 'map(.issue) | unique')
  ready=$(printf '%s' "$ready_json" | jq -r --argjson excl "$pr_linked_issues" \
    '.[] | select((.number as $n | $excl | index($n)) | not) | "- **#\(.number)**: \(.title)"')
  # #14785: the "Issues with Open PRs (Not Dispatchable)" listing — every
  # Ready candidate the filter above removed, shown with the open PR that
  # holds it and that PR's stage, so the held-back work stays visible in the
  # plan instead of vanishing from it. Iterates ready_json's number-sorted
  # order; open_pr_annotation() sorts the PRs, so the section is
  # deterministic (#6993). Only ready_json members are listed — an issue
  # carrying `loom:building` or a hold renders in its own section.
  local openpr_listed="" n ann title
  while IFS= read -r n; do
    [ -n "$n" ] || continue
    ann="$(printf '%s' "$openpr_rows_json" | open_pr_annotation "$n")"
    [ -n "$ann" ] || continue
    title="$(printf '%s' "$ready_json" | jq -r --argjson n "$n" 'first(.[] | select(.number == $n)).title // ""')"
    openpr_listed+="- **#${n}**: ${title}${ann}"$'\n'
  done <<<"$(printf '%s' "$ready_json" | jq -r '.[].number')"
  openpr_listed="${openpr_listed%$'\n'}"
  curated=$("$GH_READ" issue list --label "loom:curated" --state open --limit 200 --json number,title,labels \
    --jq 'sort_by(.number) | .[] | select(any(.labels[]?.name; . == "loom:frozen") | not) | "- **#\(.number)**: \(.title) *(curated)*"'"$held_sfx")
  local architect hermit
  architect=$("$GH_READ" issue list --label "loom:architect" --state open --limit 200 --json number,title,labels \
    --jq 'sort_by(.number) | .[] | select(any(.labels[]?.name; . == "loom:frozen") | not) | "- **#\(.number)**: \(.title) *(architect)*"'"$held_sfx")
  hermit=$("$GH_READ" issue list --label "loom:hermit" --state open --limit 200 --json number,title,labels \
    --jq 'sort_by(.number) | .[] | select(any(.labels[]?.name; . == "loom:frozen") | not) | "- **#\(.number)**: \(.title) *(hermit)*"'"$held_sfx")
  proposals="${architect}${architect:+${hermit:+$'\n'}}${hermit}"
  epics=$("$GH_READ" issue list --label "loom:epic" --state open --limit 200 --json number,title,labels \
    --jq 'sort_by(.number) | .[] | select(any(.labels[]?.name; . == "loom:frozen") | not) | "- **#\(.number)**: \(.title)"'"$held_sfx")

  # #15201: an issue whose only stage label is a hold renders nowhere — every
  # hold is excluded from Ready, and the *(held)* suffix above can only
  # annotate a bullet that already exists — so a parked issue vanished from
  # the roadmap. Backlog Balance says how many it is not listing: held on any
  # registry hold except `loom:frozen`, carrying none of the six labels
  # that render a bullet above, and not already under In Progress (that query
  # is `loom:building` minus the operator gates, so `loom:blocked`+
  # `loom:building` is listed there and `loom:operator`+`loom:building` is
  # not). One cached listing per hold label — `--label` cannot say "any
  # hold" (gh ANDs labels) — unioned by number. A count, never a
  # listing: a `## Blocked` section stays rejected (#13908).
  local bucket_names op_names held_unbucketed_json held_unbucketed
  bucket_names='["loom:very-important","loom:important","loom:curated","loom:architect","loom:hermit","loom:epic"]'
  op_names=$(printf '%s' "$op_q" | jq -Rsc 'split("\n") | map(select(length > 0))')
  held_unbucketed_json="$(
    printf '%s\n' "$hold_q" | sed '/^loom:frozen$/d' | while IFS= read -r h; do
      # loom:frozen is excluded: sed above drops it from the hold list (#11743).
      "$GH_READ" issue list --label "$h" --state open --limit 200 --json number,labels \
        --jq 'sort_by(.number)'
    done | jq -s 'add // [] | unique_by(.number)')"
  held_unbucketed=$(printf '%s' "$held_unbucketed_json" | jq --argjson hold "$hold_names" \
    --argjson bucket "$bucket_names" --argjson op "$op_names" '[.[] | select(
      (any(.labels[]?.name; . == "loom:frozen") | not) and
      any(.labels[]?.name; . as $n | $hold | index($n)) and
      (any(.labels[]?.name; . as $n | $bucket | index($n)) | not) and
      ((any(.labels[]?.name; . == "loom:building") | not) or any(.labels[]?.name; . as $n | $op | index($n))))] | length')

  section "Operator Attention: Merge-Risk-Hold Pileup" \
    "Judge-approved PRs under a hold (\`loom:blocked\` or \`loom:operator\`) — a human merge decision, or the prerequisite shown, is missing." \
    "$held"
  echo
  section "Very Important" "\`loom:very-important\` (one counts per workspace); every stage takes these first." "$vimp"
  echo
  section "Important" "\`loom:important\`; taken before unlabelled work." "$imp"
  echo
  section "Ready" "Human-approved issues (\`loom:issue\`) ready for implementation — excluding held (\`loom:blocked\`/\`loom:operator\`/\`loom:frozen\`), \`loom:building\`, and issues with an open linked PR (native admission \`OPEN_PR\`; listed under Issues with Open PRs)." "$ready"
  echo
  section "Issues with Open PRs (Not Dispatchable)" \
    "\`loom:issue\` issues an open linked PR already holds — native admission would refuse them (\`OPEN_PR\`); listed with the PR and its stage, not counted above.${inventory_note:+ $inventory_note}" \
    "$openpr_listed"
  echo
  section "In Progress" "Issues currently being built (\`loom:building\`)." "$building"
  echo
  section "PRs Awaiting Review" "PRs waiting on Judge (\`loom:review-requested\`)." "$review"
  echo
  section "Approved (Awaiting Merge)" "PRs that passed review (\`loom:pr\`); unmarked PRs are queued for Champion auto-merge, PRs marked \`*(held …)*\` are not (the hold decides), and PRs marked \`*(draft: not queued)*\` are drafts the Champion queue skips." "$approved"
  echo
  section "Proposed" "Issues carrying \`loom:curated\`." "$curated"
  echo
  section "Proposed (Architect / Hermit)" "" "$proposals"
  echo
  section "Epics" "" "$epics"
  echo
  # Derived from the same variables — no extra forge queries, and it can never
  # disagree with the sections above the way a hand-maintained table would.
  section "Backlog Balance" "" "$(printf '%s\n' \
    '| Bucket | Count |' \
    '|------|-------|' \
    "| Operator merge-risk holds | $(count "$held") |" \
    "| Very important | $(count "$vimp") |" \
    "| Important | $(count "$imp") |" \
    "| Ready (\`loom:issue\`, net of holds/building/open-linked-PRs) | $(count "$ready") |" \
    "| In Progress (\`loom:building\`) | $(count "$building") |" \
    "| Held, no other bucket | ${held_unbucketed:-0} |" \
    "| PRs awaiting review | $(count "$review") |" \
    "| Approved PRs awaiting merge | $(count "$approved") |" \
    "| Curated | $(count "$curated") |" \
    "| Architect / Hermit proposals | $(count "$proposals") |" \
    "| Active epics | $(count "$epics") |")"
}

```

Load the plan update and provenance functions in the same shell.
