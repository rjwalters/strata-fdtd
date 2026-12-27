<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 8 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

## Held-PR Census (report every pass, #6720)

A hold is invisible unless someone counts them. The 21-deep pile above was found
only because an operator inspected PR labels by hand. Run this once per Champion
pass — one `gh pr list` call — and put its output in the completion summary
(`champion-common.md` → "Completion Report").

**Counts every Champion hold kind (#6879).** The query keys on the label pair
`loom:pr` + `loom:blocked` (#11861), not on a marker, so critical-file holds
([`champion-critical-file-hold.md`](./champion-critical-file-hold.md)) and
ratification holds ([`champion-ratification-hold.md`](./champion-ratification-hold.md),
#12992) count too; read "Merge-risk holds" (kept for dashboard continuity) as
"Champion-held PRs".
A pre-#11861 hold still on `loom:operator` (not yet migrated by `labels migrate
--holds`) is counted by the second query.

**A hand-released hold is listed, not dropped (#11416).** A merge-risk hold
whose `loom:blocked` a human removed is released (precheck (e)) and merges
next tick unless the `critical-files`, `mergeable`, `recency` and `ci-green` criteria block it; a critical-file one waits for the
protected-merge safeguards, or for the operator when `forge grant-widening` finds a grant widening
(`champion-critical-file-hold.md`, #9016, #16712); a ratification
one is released when both trusted reviewer keys approve the current head, or when a trusted person posts the `clear the hold —` instruction
(`champion-ratification-hold.md`, #12992) — the label's absence never releases
it, so `RELEASED` keys on its latest marker being
`champion:ratification-release-respected` (a still-standing marker gets the
label re-armed by the precheck, not listed). Either way the
PR no longer carries the label, so `RELEASED` below lists every open `loom:pr`
PR still bearing a hold marker without it — never silently plain approved
(a critical-file or ratification hold whose last family marker is `-cleared`
was auto-cleared, not listed; a released ratification hold — last marker
`ratification-release-respected`, #14117 — IS listed, since "only a human
releases this, then merges by hand" is exactly its design). A sticky hold
missing its label with no removal on record gets the label back
(precheck), so it stays in `HELD_COUNT`.

```bash
# Cached ("$GH_READ") — an observation scan, never a merge gate.
# `--label` ANDs: loom:pr + loom:blocked is Champion's hold (#11861). A held
# PR out at Doctor keeps loom:blocked beside loom:changes-requested; it is
# counted with its standing marker (a Doctor-cycle-cap park has none).
#
# #13930 degraded census: every "$GH_READ" call is bounded by gh-cached's
# LOOM_GH_TIMEOUT_S — a stalled query fails fast (exit 124, diagnostic on
# stderr) instead of hanging this pass. Any failed census read — the two
# bulk holds queries, the at-Doctor count, or the released list (#14011) —
# contributes nothing and raises HELD_STRUCTURAL_UNAVAILABLE; the Per-PR
# Digest below then marks structural fields unavailable instead of silently
# dropping the digest.
# Never issue a second bulk `pr list` to "recover" — the deliberate
# single-read pin stands; a degraded digest beats a duplicated census read.
HELD_JSON=""
HELD_STRUCTURAL_UNAVAILABLE=0
for H in loom:blocked loom:operator; do
  if ! H_OUT=$("$GH_READ" pr list --label "loom:pr" --label "$H" --search "-label:loom:frozen" \
      --state open --limit 500 --json number,title,createdAt,updatedAt,mergeable,labels,mergeStateStatus,headRefOid,files); then
    HELD_STRUCTURAL_UNAVAILABLE=1   # census query stalled/failed (#13930) — degrade, don't hang
    continue
  fi
  HELD_JSON="${HELD_JSON}${H_OUT}
"
done
HELD_JSON=$(printf '%s' "$HELD_JSON" | jq -s 'add // [] | unique_by(.number)')
# Same marker set as Step 1's $HOLD_TABLE below (#13885) and RELEASED's
# per-kind selectors (#13875) — extend all three together when a hold kind is
# added. Each kind's "no longer standing" markers: merge-risk clears via a
# contains() block (embedded in the pre-merge comment), critical-file and
# ratification clear/release via standalone notices (the same set doctor.md's
# CHAMPION_HELD_CONFLICT uses).
# #14117: a marker being present is not that hold standing — count the PR
# when ANY kind stands (per kind, the hold marker's latest comment index
# must outdate the kind's latest cleared/released notice: the MR_STANDS
# rindex idiom from champion-critical-file-hold.md). The previous selector
# excluded a PR on ANY cleared marker, dropping a held PR whose *other*
# hold still stands.
if ! HELD_AT_DOCTOR=$("$GH_READ" pr list --label "loom:changes-requested" --label "loom:blocked" --state open --limit 500 --json number,labels,comments \
  --jq '[.[] | select(any(.labels[]?.name; . == "loom:frozen") | not) | select(
      ([.comments[].body] | (map(startswith("<!-- champion:merge-risk-hold -->")) | rindex(true)) as $h | (map(contains("<!-- champion:merge-risk-hold-cleared -->")) | rindex(true)) as $c | $h != null and ($c == null or $h > $c))
      or ([.comments[].body] | (map(startswith("<!-- champion:critical-file-hold -->")) | rindex(true)) as $h | (map(startswith("<!-- champion:critical-file-hold-cleared -->")) | rindex(true)) as $c | $h != null and ($c == null or $h > $c))
      or ([.comments[].body] | (map(startswith("<!-- champion:ratification-hold -->")) | rindex(true)) as $h | (map(startswith("<!-- champion:ratification-hold-cleared -->") or startswith("<!-- champion:ratification-release-respected -->")) | rindex(true)) as $c | $h != null and ($c == null or $h > $c)))] | length'); then
  HELD_STRUCTURAL_UNAVAILABLE=1   # the at-Doctor read stalled too (#14011) — the 0 below is degraded, not a fact
  HELD_AT_DOCTOR=0   # never feed a failed read's partial stdout to the arithmetic
fi
HELD_AT_DOCTOR=${HELD_AT_DOCTOR:-0}   # a bounded-but-failed read degrades to 0, never breaks the arithmetic (#13930)

HELD_COUNT=$(( $(printf '%s\n' "$HELD_JSON" | jq 'length') + HELD_AT_DOCTOR ))
HELD_CONFLICTING=$(printf '%s\n' "$HELD_JSON" | jq '[.[] | select(.mergeable == "CONFLICTING")] | length')
# Oldest by PR creation — the age of the head of the pile.
OLDEST_CREATED=$(printf '%s\n' "$HELD_JSON" | jq -r 'min_by(.createdAt) | .createdAt // empty')
if [ -n "$OLDEST_CREATED" ]; then
  OLDEST_TS=$(date -u -j -f "%Y-%m-%dT%H:%M:%SZ" "$OLDEST_CREATED" +%s 2>/dev/null || \
              date -d "$OLDEST_CREATED" +%s 2>/dev/null)
  OLDEST_DAYS=$(( ($(date +%s) - OLDEST_TS) / 86400 ))
else
  OLDEST_DAYS=0
fi

HELD_NOTE=""
[ "$HELD_STRUCTURAL_UNAVAILABLE" = 1 ] && HELD_NOTE=" — census read stalled: enumeration may be partial, structural fields unavailable (#13930)"
echo "Merge-risk holds: $HELD_COUNT open PR(s) — $HELD_CONFLICTING conflicting, $HELD_AT_DOCTOR out at Doctor, oldest ${OLDEST_DAYS}d${HELD_NOTE}"
# #14117: the ratification family is listed here too — its released state is
# a LATEST `ratification-release-respected` marker (the one hold kind whose
# design is "only a human releases this, then merges by hand"); a ratification
# hold whose last family marker is `-cleared` was auto-cleared, not listed.
# #16698: enumerate open `loom:pr` candidates via bounded, paginated REST pages
# (filtering ordinary issues and blocked/operator/frozen PRs before reading any
# comments), then read each surviving PR's trusted comments across all comment
# pages via `loom-daemon forge trusted-comments --fetch N`. Replaces the bulk
# GraphQL `pr list --json number,comments` query (HTTP 502 on 152+ PRs) and
# evaluates release markers chronologically on trusted comments only. Any
# failed candidate or comment page discards the partial list and raises
# HELD_STRUCTURAL_UNAVAILABLE (#14011).
RELEASED=""
RELEASED_OK=1
RELEASED_CANDIDATES=""
RELEASED_PAGE=1
while :; do
  # Count the full REST page for pagination, including loom:frozen PRs.
  # RELEASED_PAGE_NUMS filters them out before any comment fetch.
  if ! RELEASED_PAGE_JSON=$("$GH_READ" api "repos/{owner}/{repo}/issues?state=open&labels=loom:pr&per_page=100&page=$RELEASED_PAGE"); then
    RELEASED_OK=0
    break
  fi
  if ! RELEASED_PAGE_COUNT=$(printf '%s\n' "$RELEASED_PAGE_JSON" | jq -r 'if type == "array" then length else error("expected array") end' 2>/dev/null); then
    RELEASED_OK=0
    break
  fi
  case "$RELEASED_PAGE_COUNT" in
    ''|*[!0-9]*) RELEASED_OK=0; break ;;
  esac
  if ! RELEASED_PAGE_NUMS=$(printf '%s\n' "$RELEASED_PAGE_JSON" | jq -r '.[] | select(.pull_request != null and (any(.labels[]?.name; . == "loom:blocked" or . == "loom:operator" or . == "loom:frozen") | not)) | .number | select(type == "number" and . == floor)' 2>/dev/null); then
    RELEASED_OK=0
    break
  fi
  if [ -n "$RELEASED_PAGE_NUMS" ]; then
    RELEASED_CANDIDATES="${RELEASED_CANDIDATES}${RELEASED_PAGE_NUMS}
"
  fi
  if [ "$RELEASED_PAGE_COUNT" -lt 100 ]; then break; fi
  RELEASED_PAGE=$((RELEASED_PAGE + 1))
done
if [ "$RELEASED_OK" = 1 ]; then
  RELEASED_CANDIDATES=$(printf '%s' "$RELEASED_CANDIDATES" | awk 'NF && !seen[$0]++')
  for RELEASED_PR in $RELEASED_CANDIDATES; do
    if ! RELEASED_COMMENTS=$(loom-daemon forge trusted-comments --fetch "$RELEASED_PR" </dev/null); then
      RELEASED_OK=0
      break
    fi
    if ! RELEASED_MATCH=$(printf '%s\n' "$RELEASED_COMMENTS" | jq -r '
      if type != "array" then error("expected array") else
        [.[].body // ""] | "<!-- champion:critical-file-hold" as $cf |
        (any(.[]; startswith("<!-- champion:merge-risk-hold -->"))
          or ([.[] | select(startswith($cf))] | last // "" | startswith($cf + " -->"))
          or ([.[] | select(startswith("<!-- champion:ratification-hold") or startswith("<!-- champion:ratification-release-respected"))] | last // "" | startswith("<!-- champion:ratification-release-respected -->")))
      end' 2>/dev/null); then
      RELEASED_OK=0
      break
    fi
    case "$RELEASED_MATCH" in
      true)  RELEASED="${RELEASED:+$RELEASED }#$RELEASED_PR" ;;
      false) ;;
      *)     RELEASED_OK=0; break ;;
    esac
  done
fi
if [ "$RELEASED_OK" != 1 ]; then
  HELD_STRUCTURAL_UNAVAILABLE=1   # a candidate or comment page failed (#14011, #16698) — "none" below may be an artifact, not a fact
  RELEASED=""   # never echo a failed read's partial list
fi
echo "Released holds, not yet merged: ${RELEASED:-none}"
```

**Report it even when it is zero** — the command above already emits
`Merge-risk holds: 0 open PR(s) — 0 conflicting, 0 out at Doctor, oldest 0d` for
an empty set (and `Released holds, not yet merged: none`); copy both verbatim rather than omitting them. A line that
only appears when something is wrong is a line nobody learns to read; the point
is that a *growing* pile shows up in the ordinary summary. Never state these
numbers from memory or a previous pass — run the query in the pass you report
it in.

**This pile can masquerade as work starvation to the daemon's work finder
(#4123 open-PR guard, distinct from #5715's CPU/load starvation brake).** Each
held PR is still an *open* linked PR, so the guard correctly declines to
re-dispatch its issue every tick — a growing `HELD_COUNT` is the
operator-facing symptom of the backlog that shows up daemon-side as a run of
`pr-open-skip` counts with little else moving. The fix in both views is the
same: clear the operator holds (merge or close), not tune a dispatch knob. See
daemon-reference.md's "`pr-open-skip` (open-PR dispatch guard, #4123)".

### Per-PR Digest (durable across passes, #6851)

The aggregate line answers "how big is the pile", not "which PRs, and why"
(#6848: a human found 19 held PRs by hand despite a growing count in every
transcript). Extend the *same* pass (reusing `$HELD_JSON` from
above — no second `gh pr list` call) into a **per-PR digest** (PR number, hold
reason, `mergeable` status, base-staleness), persisted **durably across
passes** under the same idempotency-marker convention already used for
`champion:merge-risk-hold` / `champion:held-pr-conflict-notice` /
`champion:stale-pr-notice` above: a single pinned tracking issue this pass
**edits in place**, never a fresh comment or issue every tick. That tracking
issue is **singleton state** — exactly one open digest per install, and the
only actor that reads it is the one that can create a second one (#13876) —
so Step 0 reconciles duplicates and Step 2 re-checks before creating; the
Step 0 reconcile (closing Champion's own duplicate digest losers, nothing
else) is the narrow, bookkeeping-only exception to Champion's close authority
and does not widen `champion-issue-promo.md` Step 4's premise-false close
gate.

**Step 0 — locate the existing digest issue and read its current body
(#7020).** Step 1 below needs the *previous* pass's digest body to carry a
per-PR conflict-duration clock forward across ticks — `gh pr view` only ever
reports the *current* `mergeable` value, never how long it has read
`CONFLICTING`, so the only durable place to keep "since when" is the digest
issue Champion already overwrites every pass:

```bash
DIGEST_TITLE="Champion: Merge-Risk Hold Digest"
DIGEST_MARKER="<!-- champion:merge-risk-hold-digest -->"

# Cached ("$GH_READ") — locating the digest issue is itself an observation,
# same rule as the follow-on-issue duplicate search elsewhere in this role.
#
# Marker-tagged matches always win over marker-less ones, whatever the
# issue-number ordering. When NO title match carries the marker — e.g. a
# digest issue predating the marker convention — fall back to
# the oldest (lowest-numbered) open title match instead of returning empty
# and letting a duplicate get created (#7338).
DIGEST_LIST=$("$GH_READ" issue list --search "\"$DIGEST_TITLE\" in:title" \
  --state open --json number,body --limit 10)
DIGEST_ISSUE=$(printf '%s\n' "$DIGEST_LIST" | jq -r \
  "([.[] | select(.body | startswith(\"$DIGEST_MARKER\"))] as \$tagged | if (\$tagged | length) > 0 then (\$tagged | min_by(.number)) else min_by(.number) end) | .number // empty")

# #13876 — reconcile duplicates here, where they are already visible. Two
# concurrent passes can both read DIGEST_ISSUE empty and both create a digest
# (Step 2's recheck narrows that window but cannot close it), and selection
# above is deterministic, so every OTHER marker-tagged match is a write-frozen
# loser: never read, never updated, still open, possibly pinned, drifting
# further from reality while still looking like the digest. Point each loser
# at the winner once (marker-guarded, so a close that failed and retried next
# pass does not re-comment), unpin it, and close it "not planned" — closing
# Champion's own duplicate bookkeeping artifact here is the narrow exception
# named in the intro, NOT new close authority. Marker-less matches (the
# #7338 fallback candidates) are never touched. Unpin is best-effort like
# the pin in Step 2; a failed close just retried next pass.
DIGEST_WINNER=$(printf '%s\n' "$DIGEST_LIST" | jq -r \
  "[.[] | select(.body | startswith(\"$DIGEST_MARKER\"))] | min_by(.number) | .number // empty")
if [ -n "$DIGEST_WINNER" ]; then
  for DIGEST_LOSER in $(printf '%s\n' "$DIGEST_LIST" | jq -r \
      "[.[] | select(.body | startswith(\"$DIGEST_MARKER\")) | select(.number != $DIGEST_WINNER) | .number] | .[]"); do
    if ! "$GH_READ" issue view "$DIGEST_LOSER" --json comments \
        --jq "any(.comments[].body; startswith(\"<!-- champion:digest-duplicate-of:\"))" | grep -q true; then
      ./.loom/scripts/post-comment.sh "$DIGEST_LOSER" --body "<!-- champion:digest-duplicate-of:$DIGEST_WINNER -->
Duplicate \`$DIGEST_TITLE\` issue created by a concurrent Champion pass (#13876): both passes found no digest open and both created one. The live digest is #$DIGEST_WINNER — it is edited in place every pass. This duplicate is closed and will not be updated.

*Automated by Champion role*"
    fi
    gh issue unpin "$DIGEST_LOSER" 2>/dev/null || true   # best-effort, like the pin in Step 2
    gh issue close "$DIGEST_LOSER" --reason "not planned"
  done
fi

if [ -n "$DIGEST_ISSUE" ]; then
  OLD_DIGEST_BODY=$("$GH_READ" issue view "$DIGEST_ISSUE" --json body --jq '.body')
else
  OLD_DIGEST_BODY=""
fi
```

**Step 1 — per-PR hold reason, and conflict-duration tracking (#7020).**
`$HELD_JSON` carries `mergeable` and out-at-Doctor state, not *why* the PR was
held or *how long* it has been `CONFLICTING`. Read the reason from the PR's own
hold comment via the `$HOLD_TABLE` below — one `(kind, hold marker, cleared/released test)` row per
hold kind: the merge-risk marker of the `merge-risk` criterion, the
critical-file marker of the `critical-files` and `ci-green` criteria (#6879),
and the ratification marker (#12992, #13885, #13875 — its notice has carried
a `**Ratification by merge**` reason bullet since #13875; an older notice's
reason is built from its backticked file list). The winner is the latest marker
among the kinds that still STAND — per kind, standing means the hold marker's
latest comment outdates the kind's latest cleared/released notice (the
`MR_STANDS` rindex idiom from `champion-critical-file-hold.md`; #14117) — so a
cleared kind never beats a standing one posted earlier; a hold comment whose
marker is not in the table is reported as
an unknown marker, never as an unrecorded reason. One cached read per held PR, never a second
bulk `gh pr list`. Conflict duration rides a per-PR
`<!-- champion:conflict-since:PR=<n> TS=<iso> -->` marker carried forward from
`$OLD_DIGEST_BODY` (Step 0). The clock resets on the first conflict and after
any clean tick between two episodes: a `MERGEABLE` pass never writes the marker for that PR.

**Step 1b — base-staleness, in the same loop (#8552).** A held PR's approval
and CI stay valid while its base moves, so rot is otherwise found at merge
time. Run
[`champion-held-pr-staleness.md`](./champion-held-pr-staleness.md)'s per-PR tick
here: from `$HELD_JSON`'s `mergeStateStatus`/`headRefOid`/`files` plus local
read-only `git`, it sets `$BASE_STALENESS` for this row and comments only on a
`DIRTY` PR — no label, no route, no rebase. Skip Step 1b entirely when
`$HELD_STRUCTURAL_UNAVAILABLE=1` (#13930 degraded census): its inputs are the
census's structural fields, and the loop above already renders the Base cell
as "structural fields unavailable: census read stalled".

```bash
# #13885: hold kinds are a TABLE of (kind, hold marker, cleared/released
# test) rows — the one place a hold kind is registered for this digest, so
# adding one is a single edit. #12992 added the ratification kind; merge-risk
# and critical-file share the axis-bullet rule. #14117: the third field is
# the per-kind "no longer standing" jq test the selection below applies —
# a marker being present is not that hold standing; the kind's latest hold
# marker must outdate its latest cleared/released notice (the MR_STANDS
# rindex idiom). The cleared-marker asymmetry is deliberate: merge-risk's
# cleared marker is embedded in the pre-merge comment (contains), the other
# kinds' notices are standalone (startswith).
HOLD_TABLE=(
  "merge-risk|<!-- champion:merge-risk-hold -->|contains(\"<!-- champion:merge-risk-hold-cleared -->\")"
  "critical-file|<!-- champion:critical-file-hold -->|startswith(\"<!-- champion:critical-file-hold-cleared -->\")"
  "ratification|<!-- champion:ratification-hold -->|startswith(\"<!-- champion:ratification-hold-cleared -->\") or startswith(\"<!-- champion:ratification-release-respected -->\")"
)
CONFLICT_SINCE_PREFIX="<!-- champion:conflict-since:PR="
# The table's bare hold markers as a JSON array — lets the fallback below
# tell "a marker this table does not know" from "a known kind whose hold is
# cleared" (#14117).
KNOWN_MARKERS_JSON=$(printf '%s\n' "${HOLD_TABLE[@]}" | cut -d'|' -f2 | jq -R . | jq -s -c .)
ROT_THRESHOLD_DAYS=3   # continuously CONFLICTING at least this long -> "rotting"
DIGEST_ROWS=""
CONFLICT_SINCE_MARKERS=""
HELD_ROTTING=0
# #11103: priority held PRs sort to the top (very-important first), marked ⭐⭐ / ⭐.
LVL='[.labels[].name] | if index("loom:very-important") then 2 elif index("loom:important") then 1 else 0 end'
for PR_NUM in $(printf '%s\n' "$HELD_JSON" | jq -r "sort_by(-($LVL)) | .[].number"); do
  ROW=$(printf '%s\n' "$HELD_JSON" | jq -c --argjson n "$PR_NUM" '.[] | select(.number == $n)')
  STAR=$(case "$(jq -r "$LVL" <<<"$ROW")" in 2) echo '⭐⭐ ';; 1) echo '⭐ ';; esac)
  PR_MERGEABLE=$(jq -r '.mergeable' <<<"$ROW")
  AT_DOCTOR=$(jq -e '[.labels[].name] | index("loom:changes-requested")' <<<"$ROW" >/dev/null && echo true || echo false)

  # Cached ("$GH_READ") — an observation read, same rule as the aggregate
  # query above: this digest never gates a merge decision. ONE comment read
  # per held PR; the hold kind is the latest STANDING kind in $HOLD_TABLE —
  # per kind, the hold marker's latest index must outdate the kind's latest
  # cleared/released notice (the MR_STANDS rindex idiom), so a cleared kind
  # never beats a standing one posted earlier (#14117). A held PR's
  # loom:blocked means at least one kind stands; if the table finds none,
  # the fallback below reports the anomaly.
  COMMENTS=$("$GH_READ" pr view "$PR_NUM" --json comments --jq '[.comments[].body]')
  HOLD_KIND=""; HOLD_BODY=""; WINNING_IDX=-1
  for TABLE_ENTRY in "${HOLD_TABLE[@]}"; do
    KIND="${TABLE_ENTRY%%|*}"; T="${TABLE_ENTRY#*|}"
    MARKER="${T%%|*}"; CLEAR="${T#*|}"
    IDX=$(jq --arg m "$MARKER" 'to_entries | map(select(.value | startswith($m))) | last | .key // -1' <<<"$COMMENTS")
    [ "$IDX" -ge 0 ] || continue
    STANDS=$(jq --arg m "$MARKER" '(map(startswith($m)) | rindex(true)) as $h | (map('"$CLEAR"') | rindex(true)) as $c | $h != null and ($c == null or $h > $c)' <<<"$COMMENTS")
    if [ "$STANDS" = true ] && [ "$IDX" -gt "$WINNING_IDX" ]; then
      WINNING_IDX=$IDX; HOLD_KIND=$KIND
      HOLD_BODY=$(jq -r --argjson i "$IDX" '.[$i]' <<<"$COMMENTS")
    fi
  done
  if [ -z "$HOLD_KIND" ]; then
    # Three distinct fallbacks (#13885, #14117): a held PR should always
    # carry a STANDING champion hold, but distinguish HOW this table failed.
    # A hold comment whose marker is NOT in $HOLD_TABLE means this prompt
    # predates a hold kind — name the marker so the reader knows which table
    # entry is missing. A known kind whose every marker is cleared/released
    # while loom:blocked persists is reported as such (#14117) — the table
    # found no standing kind, so naming the cleared marker as "unknown"
    # would be wrong. No champion hold comment at all is the real anomaly.
    UNKNOWN_MARKER=$(jq -r --argjson known "$KNOWN_MARKERS_JSON" 'map(select(test("^<!-- champion:[a-z0-9-]+-hold -->") and (([. as $b | $known[] as $k | select($b | startswith($k))] | length) == 0))) | last // ""' <<<"$COMMENTS" \
      | head -1 | sed -nE 's/^(<!-- champion:[a-z0-9-]+-hold -->).*/\1/p')
    KNOWN_HOLD_PRESENT=$(jq --argjson known "$KNOWN_MARKERS_JSON" '([.[] as $b | $known[] as $k | $b | startswith($k)] | any)' <<<"$COMMENTS")
    if [ -n "$UNKNOWN_MARKER" ]; then
      REASON="unknown hold marker $UNKNOWN_MARKER (digest prompt needs updating)"
    elif [ "$KNOWN_HOLD_PRESENT" = true ]; then
      REASON="no standing hold — every known hold marker on this PR is cleared/released (#14117)"
    else
      REASON="reason unrecorded (no champion hold marker found)"
    fi
  else
    case "$HOLD_KIND" in
      ratification)
        # The ratification notice (#12992) has carried a leading
        # "- **Ratification by merge**: ..." reason bullet since #13875 —
        # read it like the other kinds. Notices posted before then have no
        # axis bullet, only a backticked file list — build the reason from
        # that (#13885): fixed text plus the first declared file.
        REASON=$(printf '%s\n' "$HOLD_BODY" | grep -m1 -E '^- \*\*.+\*\*:' | sed 's/^- //')
        if [ -z "$REASON" ]; then
          FIRST_FILE=$(printf '%s\n' "$HOLD_BODY" | grep -m1 -E '^- `' | sed -E 's/^- `([^`]+)`.*/\1/')
          if [ -n "$FIRST_FILE" ]; then
            REASON="ratification hold — merging ratifies; operator approves ($FIRST_FILE)"
          else
            REASON="ratification hold (file bullet not parseable)"
          fi
        fi
        ;;
      *)
        # The merge-risk and critical-file hold templates share this one
        # required line shape: "- **<AXIS or CRITERION NAME>**: <CONCERN>".
        REASON=$(printf '%s\n' "$HOLD_BODY" | grep -m1 -E '^- \*\*.+\*\*:' | sed 's/^- //')
        [ -z "$REASON" ] && REASON="hold marker present, reason bullet not parseable"
        ;;
    esac
  fi

  STATUS="$PR_MERGEABLE"
  if [ "$HELD_STRUCTURAL_UNAVAILABLE" = 1 ]; then
    # #13930 degraded census: the bulk read failed/expired, so this row's
    # structural fields (mergeable, mergeStateStatus, headRefOid, files)
    # cannot be rendered. Mark them in the digest body instead of dropping
    # the digest — the reason column still comes from the per-PR comment
    # read above. Carry any prior conflict-since marker forward untouched:
    # this pass cannot re-evaluate mergeable, and forgetting the marker
    # would reset the rot clock (#7020) once the census recovers.
    STATUS="structural fields unavailable: census read stalled"
    BASE_STALENESS="structural fields unavailable: census read stalled"
    PRIOR_MARKER=$(printf '%s\n' "$OLD_DIGEST_BODY" | grep -o "${CONFLICT_SINCE_PREFIX}${PR_NUM} TS=[0-9TZ:-]* -->" | head -1)
    if [ -n "$PRIOR_MARKER" ]; then
      CONFLICT_SINCE_MARKERS="${CONFLICT_SINCE_MARKERS}${PRIOR_MARKER}
"
    fi
  elif [ "$PR_MERGEABLE" = "CONFLICTING" ]; then
    # Reuse the prior pass's since-timestamp for THIS PR if one exists in
    # $OLD_DIGEST_BODY (Step 0); otherwise this is a fresh conflict episode
    # and the clock starts now. Never accumulates rot time across a
    # MERGEABLE gap (#7020) — see the note above.
    PRIOR_SINCE=$(printf '%s\n' "$OLD_DIGEST_BODY" | grep -o "${CONFLICT_SINCE_PREFIX}${PR_NUM} TS=[0-9TZ:-]*" | head -1 | sed -E 's/.*TS=//')
    if [ -n "$PRIOR_SINCE" ]; then
      CONFLICT_SINCE="$PRIOR_SINCE"
    else
      CONFLICT_SINCE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    fi
    SINCE_TS=$(date -u -j -f "%Y-%m-%dT%H:%M:%SZ" "$CONFLICT_SINCE" +%s 2>/dev/null || \
               date -d "$CONFLICT_SINCE" +%s 2>/dev/null)
    CONFLICT_DAYS=$(( ($(date +%s) - SINCE_TS) / 86400 ))
    STATUS="${STATUS} since ${CONFLICT_SINCE}, ${CONFLICT_DAYS}d"
    [ "$CONFLICT_DAYS" -ge "$ROT_THRESHOLD_DAYS" ] && HELD_ROTTING=$((HELD_ROTTING + 1))
    CONFLICT_SINCE_MARKERS="${CONFLICT_SINCE_MARKERS}${CONFLICT_SINCE_PREFIX}${PR_NUM} TS=${CONFLICT_SINCE} -->
"
  fi
  [ "$AT_DOCTOR" = true ] && STATUS="$STATUS, out at Doctor"
  # Step 1b sets $BASE_STALENESS (champion-held-pr-staleness.md).
  DIGEST_ROWS="${DIGEST_ROWS}| ${STAR}#$PR_NUM | $REASON | $STATUS | $BASE_STALENESS |
"
done
HELD_CONFLICTING_CLEAN=$((HELD_CONFLICTING - HELD_ROTTING))
```

**`ROT_THRESHOLD_DAYS=3` is deliberately not the `recency` criterion's 24h staleness
window**: staleness is *time since the PR was touched*; rotting is *how long one
conflict has sat unresolved*, tracked only by the digest (nothing routes on
it). It splits "held, clean" (`$HELD_CONFLICTING_CLEAN`) from "held, rotting"
(`$HELD_ROTTING`) in the aggregate line below.

**Step 1c — aged bare sequencing holds (#17035).** A bare `loom:sequenced`
label — the label with no trusted `<!-- loom:sequence … -->` marker — is a
human hold (`merge-sequencing.md` (workspace `.loom/docs/merge-sequencing.md`)):
the merge-sequencing pass never releases it, and the work finder passes the
PR over as `sequenced` before it reaches Judge. Nothing else said when such a
hold had outlived its subject, so on one repository a stacked PR sat held for
33 hours after the parent it named had merged.
`loom-daemon merge-pr aged-holds` lists those holds for this digest. It is **read-only**: it
changes no label and no review state, the hold stays a hold until a human
lifts `loom:sequenced`, and once they do the PR is no longer listed — its row
disappears from this digest on the next refresh. A hold qualifies once it is
older than the sequencing stall window (`LOOM_MERGE_SEQUENCE_STALL_HOURS`,
12 h by default), **and** either the predecessor named in the PR body
(`Stacked on #N`) has merged or closed, **or** its base branch was
force-pushed during the hold. A fresh hold, an unrelated `#N` mention and an
ordinary fast-forward of the base never qualify. A failed run is `unreadable`,
never zero.

```bash
AGED_EVAL_NOTE=""
AGED_TABLE="| _none_ | _none_ | _none_ | _none_ |"
if ! AGED_JSON=$(loom-daemon merge-pr aged-holds </dev/null 2>/dev/null); then
  AGED_COUNT_LINE="Aged bare sequencing holds: unreadable (loom-daemon merge-pr aged-holds failed)"
elif AGED_COUNT=$(jq -es 'select(length == 1) | .[0]
    | select(all(.holds, .unreadable, .evidence_unreadable; type == "array"))
    | .holds | length' <<<"$AGED_JSON" 2>/dev/null); then
  AGED_COUNT_LINE="Aged bare sequencing holds: $AGED_COUNT open PR(s)"
  AGED_EVAL_NOTE=$(printf '%s\n' "$AGED_JSON" | jq -r '
    ([.unreadable[], .evidence_unreadable[]] | unique) as $n
    | if ($n | length) == 0 then "" else "Not fully evaluated — a read failed, so this list may be short: " + ($n | map("#\(.)") | join(", ")) end')
  AGED_ROWS=$(printf '%s\n' "$AGED_JSON" | jq -r '
    .holds[] | "| #\(.pr) | bare `loom:sequenced` for \(.age_hours)h, since \(.since) — \([.reasons[].evidence] | join("; ")) | \(.labels | if length == 0 then "no stage label" else join(", ") end) | `\(.base)` |"')
  if [ -n "$AGED_ROWS" ]; then AGED_TABLE="$AGED_ROWS"; fi
else
  AGED_COUNT_LINE="Aged bare sequencing holds: unreadable (invalid scan report)"
fi
echo "$AGED_COUNT_LINE"
```

A digest refresh never touches `loom:sequenced` or a review label: the verb
makes only `GET` reads, and Step 2 writes the digest issue's body alone.

**Step 2 — write the digest to a durable tracking issue, and pin it.** Champion
edits this issue's **body** in place every pass (not a comment thread) — the
current pile belongs at the top of the issue, not buried in a comment
scrollback. `$DIGEST_ISSUE` came from Step 0 (or from the pre-create recheck
below, when Step 0 read empty and a concurrent pass created the digest in
between, #13876); this step only builds the new
body (including the hidden `champion:conflict-since` markers Step 1 collected,
which is how the clock survives into the *next* pass) and writes it:

```bash
DIGEST_TABLE="${DIGEST_ROWS:-| _none_ | _none_ | _none_ | _none_ |
}"
# #13930 degraded census: the digest is STILL written when the bulk read
# failed/expired — with the banner below, so the marker lives in the digest
# body itself rather than a missing digest.
DIGEST_DEGRADED_NOTE=""
if [ "$HELD_STRUCTURAL_UNAVAILABLE" = 1 ]; then
  DIGEST_DEGRADED_NOTE="**Census degraded (#13930)**: structural fields unavailable: census read stalled — a census query failed or expired (bounded by gh-cached's \`LOOM_GH_TIMEOUT_S\`); the enumeration below may be PARTIAL."
fi
DIGEST_BODY="$DIGEST_MARKER
# Merge-Risk Hold Digest

Auto-maintained by Champion's Held-PR Census (#6720, #6851, #7020). This
issue's body is **overwritten in place every pass** — it is never appended
to, and it is **not a work item**: do not curate, build, or promote it.

**Last updated**: $(date -u +%Y-%m-%dT%H:%M:%SZ)
**Aggregate**: Merge-risk holds: $HELD_COUNT open PR(s) — $HELD_CONFLICTING conflicting ($HELD_ROTTING rotting >=${ROT_THRESHOLD_DAYS}d, $HELD_CONFLICTING_CLEAN clean), $HELD_AT_DOCTOR out at Doctor, oldest ${OLDEST_DAYS}d${HELD_NOTE}
**Released, not yet merged**: ${RELEASED:-none}
${DIGEST_DEGRADED_NOTE:+
$DIGEST_DEGRADED_NOTE
}
| PR | Hold reason | Status | Base |
|---|---|---|---|
$DIGEST_TABLE
**Aged bare sequencing holds**: ${AGED_COUNT_LINE#*: }
${AGED_EVAL_NOTE:+
$AGED_EVAL_NOTE
}

A bare \`loom:sequenced\` label is a human hold that only a human lifts. Each
row is one older than the sequencing stall window whose named predecessor
merged or closed, or whose base branch was force-pushed during the hold.
Nothing here is released automatically: remove \`loom:sequenced\` yourself, or
leave it, and the row leaves this digest with the label.

| PR | Hold reason | Status | Base |
|---|---|---|---|
$AGED_TABLE
$CONFLICT_SINCE_MARKERS---
*Automated by Champion role*"

# #13876 — re-check immediately before creating. The digest is singleton
# state, and the only actor that reads it is the one that can create a
# second one: two passes can both read Step 0's DIGEST_ISSUE empty. Re-run
# the title search UNCACHED (gh, not $GH_READ — Step 0's read may be a
# cache hit from before the other pass's create landed) with the same
# selector; a number now means the other pass won the race — adopt it and
# take the edit branch below instead of creating. Same recheck shape as the
# verdict-time recheck in champion-issue-promo.md: it narrows the race
# window, and Step 0's reconcile repairs what still slips through.
if [ -z "$DIGEST_ISSUE" ]; then
  DIGEST_ISSUE=$(gh issue list --search "\"$DIGEST_TITLE\" in:title" \
    --state open --json number,body --limit 10 \
    --jq "([.[] | select(.body | startswith(\"$DIGEST_MARKER\"))] as \$tagged | if (\$tagged | length) > 0 then (\$tagged | min_by(.number)) else min_by(.number) end) | .number // empty")
fi
if [ -z "$DIGEST_ISSUE" ]; then
  # Creation-time label only: it marks the new issue as not-work for anyone
  # reading labels, and no `loom:issue` / `loom:curated` / `loom:pr` search
  # can ever match it, while it stays a normal, findable OPEN issue for a
  # human or Guide to read directly. It is NOT what keeps roles off the
  # digest. The daemon knows the digest by identity (this exact title, or a
  # body starting with the marker, from an author its comment-trust rules
  # believe: a fleet App, a repo insider), and for that issue it dispatches
  # no step and intake adds no `loom:triage`, with or without the label
  # (#17660). So a maintainer may remove `loom:blocked` (the digest is
  # informational, not a hold), and a refresh never puts it back: the edit
  # branch below writes the body, and the pin is the only other write.
  DIGEST_URL=$(./.loom/scripts/create-issue.sh --title "$DIGEST_TITLE" --body "$DIGEST_BODY" --label "loom:blocked")
  DIGEST_ISSUE="${DIGEST_URL##*/}"
else
  gh issue edit "$DIGEST_ISSUE" --body "$DIGEST_BODY"
  DIGEST_URL="https://github.com/$(gh repo view --json nameWithOwner --jq .nameWithOwner)/issues/$DIGEST_ISSUE"
fi
gh issue pin "$DIGEST_ISSUE" 2>/dev/null || true   # #8083: self-healing, best-effort
"$GH_READ" --clear-cache   # your own write must not be masked by your own cache
echo "Merge-risk hold digest updated: $DIGEST_URL"
```

**Report it even when it is zero** — an empty `$HELD_JSON` still writes the
digest with a single `_none_` row; a fresh "Last updated" is itself the signal
that the census ran. That includes the #13930 degraded case: a census read
that failed or expired still writes the digest — with the "structural fields
unavailable: census read stalled" markers — never a silently dropped digest.
Step 1c's line is reported the same way, every pass: `0 open PR(s)` when none
qualifies, `unreadable` when the scan failed — never nothing.

**Never let this block a merge decision.** The digest is a read-only summary
of state this pass already computed for other reasons (`$HELD_JSON`, plus one
cached comment read per held PR) — it changes no label and touches no Safety
Criterion, and Step 1b's `DIRTY` notice is its only PR comment, itself
detection-only. Step 1c's `aged-holds` scan is read-only the same way: it
makes only `GET` reads, so a refresh leaves `loom:sequenced` and every review
label exactly as it found them. If writing or pinning it fails (rate limit,
transient API
error, GitHub's 3-pin cap), log and continue; it never blocks or alters
the `judge-approval`, `merge-risk`, `critical-files`, `mergeable`, `recency` and `ci-green` criteria evaluation for any PR.

---

## Auto-Merge Workflow

### Step 1: Verify Safety Criteria

For each candidate PR, check ALL safety criteria in order. If any criterion fails, skip to rejection workflow.

**One branch, not a skip (#6720)**: if the `merge-risk` criterion sets
`MERGE_BLOCKED_BY_HOLD=true`, this PR does **not** merge and Steps 2-3 do not
run — but it is not dropped from the pass either. Run the **Held-PR Health
Pass** (the `mergeable`, `recency` and `ci-green` criteria for reporting and routing), then continue to the next
PR in the queue.
