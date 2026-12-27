#!/usr/bin/env bash
# Exercises the published Guide functions with an inert forge and persistent label state.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DOC="$HERE/../../docs/park-record.md"
for fn in check_and_unblock_prs pr_has_superseding_block pr_trusted_marker pr_conflict_snapshot pr_has_reason_only_park pr_park_episode route_parked_pr_conflict previous_review_label; do
  eval "$(sed -n "/^$fn() {\$/,/^}\$/p" "$DOC")"
done
# #15193: the PR twin's all-or-nothing gate, shared with guide.md's issue side.
eval "$(sed -n "/^deps_fully_resolved() {\$/,/^}\$/p" "$HERE/../../.claude/commands/loom/guide-unblocking.md")"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cd "$TMP"
mkdir -p .loom/scripts
if [ -n "${LOOM_GUIDE_FIXTURE_DAEMON:-}" ]; then
  mkdir -p .loom-project
  export LOOM_CONFIG_DEFAULTS_FILE=''
  unset LOOM_WORK_FINDER
  printf '%s\n' '{"autonomous":{"workFinder":{"enabled":true}}}' > .loom/config.json
fi
export COMMENTS="$TMP/comments"
export GH_READ=gh
: > "$COMMENTS"
: > edits
cat > .loom/scripts/post-comment.sh <<'SH'
#!/usr/bin/env bash
jq -nc --argjson pr "$1" --arg body "$4" '{pr:$pr,body:$body}' >> "$COMMENTS"
SH
chmod +x .loom/scripts/post-comment.sh
fixture_head=1111111111111111111111111111111111111111
fixture_base=2222222222222222222222222222222222222222

set_labels() {
  jq -c --argjson number "$1" --argjson labels "$2" 'map(if .number == $number then .labels = $labels else . end)' rows.json > next.json
  mv next.json rows.json
}
labels_of() { jq -c --argjson n "$1" '.[] | select(.number == $n) | .labels' rows.json; }
expect_label() { labels_of "$1" | jq -e --arg name "$2" 'index($name) != null' >/dev/null; }
must_fail() {
  local result=0
  "$@" || result=$?
  if [ "$result" -ne 1 ]; then
    printf 'Expected exit 1 but got %s for %s\n' "$result" "$*" >&2
    exit 1
  fi
}
reset_rows() {
  jq -nc '[range(1;25) | . as $n | {number:.,body:(
      if $n == 17 then "<!-- loom:capability=host-sudo -->\npark-17"
      else ("park-" + tostring) end),
    labels:(["loom:blocked"] +
      (if $n==1 then ["loom:ci-failure"]
       elif $n==5 then ["loom:operator"]
       elif $n==6 then ["loom:frozen"]
       else ["loom:review-requested"] end))}]' > rows.json
  : > "$COMMENTS"
  : > edits
  rm -f episode failed-once-10 failed-once-24 .loom-project/project.json
  jq -nc '{pr:21,body:"<!-- loom:permanent-block -->\nDo not lift."}' >> "$COMMENTS"
  jq -nc '{pr:22,body:"<!-- loom:hold-restored -->\nHold restored by operator."}' >> "$COMMENTS"
}

gh() {
  local n labels status mergeable op row base_ref
  case "$1 $2" in
    'pr list') jq -c '[.[] | select(.labels|index("loom:blocked"))|.labels |= map({name:.})]' rows.json ;;
    'pr view')
      n=$3
      row=$(jq -c --argjson n "$n" '.[] | select(.number==$n)' rows.json)
      status=DIRTY; mergeable=CONFLICTING; base_ref=main
      if [ "$n" = 3 ]; then status=CLEAN; mergeable=MERGEABLE; fi
      if [ "$n" = 8 ] || [ "$n" = 23 ]; then status=UNKNOWN; mergeable=UNKNOWN; fi
      base_ref=${FIXTURE_BASE_REF-$base_ref}
      if [ "${STACK_AFTER_ADD:-}" = "$n" ] && grep -Eq "^$n --add-label" edits; then
        base_ref=feature/issue-42
      fi
      jq -c --arg head "$fixture_head" --arg base "$fixture_base" --arg branch "$base_ref" --arg ms "$status" --arg m "$mergeable" '
        .labels |= map({name:.})|. + {state:"OPEN",headRefOid:$head,baseRefOid:$base,baseRefName:$branch,isDraft:false,
        mergeable:$m,mergeStateStatus:$ms,reviewDecision:""}' <<<"$row" ;;
    'pr edit')
      n=$3; op=$4
      printf '%s %s\n' "$n" "$op" >> edits
      labels=$(labels_of "$n")
      case "$op" in
        --add-label)
          labels=$(jq -c '. + ["loom:changes-requested","loom:merge-conflict"]|unique' <<<"$labels")
          if [ "$n" = 11 ]; then labels=$(jq -c '. + ["loom:frozen"]' <<<"$labels"); fi
          if [ "${RECREATE_FOR:-}" = "$n" ]; then printf 'unlabeled 801\nlabeled 802\n' > episode; fi
          set_labels "$n" "$labels" ;;
        --remove-label)
          if [ "$n" = 10 ] && [ ! -f failed-once-10 ]; then touch failed-once-10; return 1; fi
          if [ "$n" = 24 ] && [ ! -f failed-once-24 ]; then touch failed-once-24; return 1; fi
          if [ "$5" = loom:review-requested ] && [ "$7" = loom:blocked ]; then
            labels=$(jq -c '. - ["loom:blocked","loom:review-requested"]' <<<"$labels")
            set_labels "$n" "$labels"
          else
            return 1
          fi ;;
        *) return 1 ;;
      esac ;;
    'api --paginate')
      if [ "${FIXTURE_EVENTS:-}" = unreadable ]; then return 1; fi
      printf 'labeled 800\n'
      if [ -f episode ]; then cat episode; fi ;;
    *) return 1 ;;
  esac
}

loom-daemon() {
  local body
  case "$1 $2" in
    'park-record parse')
      body=$(cat)
      case "$body" in
        park-2|park-3|park-20|park-21|park-22|park-23|park-24|*'park-17')
          printf '%s\n' '{"records":[{"blocker":null,"by":"judge","at":"2026-10-29T22:50:00Z","reason":"Judge log read failed with 401"}]}' ;;
        park-12)
          printf '%s\n' '{"records":[{"blocker":null,"by":"human","at":"2026-10-29T22:50:00Z","reason":"Wait for operator"}]}' ;;
        park-13)
          printf '%s\n' '{"records":[{"blocker":null,"by":"judge","at":"2026-10-29T22:50:00Z","reason":"ci-gate"}]}' ;;
        park-14)
          printf '%s\n' '{"records":[{"blocker":null,"by":"sweep","at":"2026-10-29T22:50:00Z","reason":"doctor cycle exhausted"}]}' ;;
        park-15)
          printf '%s\n' '{"records":[{"blocker":null,"by":"champion","at":"2026-10-29T22:50:00Z","reason":"champion merge-risk hold"}]}' ;;
        park-16)
          printf '%s\n' '{"records":[{"blocker":null,"by":"judge","at":"2026-10-29T22:50:00Z","transient":"capacity:batch","reason":"transient"}]}' ;;
        park-18)
          printf '%s\n' '{"records":[{"blocker":null,"by":"judge","at":"2026-10-29T22:50:00Z","reason":"first"},{"blocker":null,"by":"doctor","at":"2026-10-30T07:03:00Z","reason":"second"}]}' ;;
        park-19)
          printf '%s\n' '{"records":[{"blocker":null,"by":"judge","at":"2026-10-29T22:50:00Z","reason":"first"},{"blocker":null,"by":"human","at":"2026-10-30T07:03:00Z","reason":"hold"}]}' ;;
        park-4) printf '%s\n' '{"records":[{"blocker":521}]}' ;;
        *) printf '%s\n' '{"records":[{"blocker":520}]}' ;;
      esac ;;
    'park-record guide-conflict-route')
      if [ -n "${LOOM_GUIDE_FIXTURE_DAEMON:-}" ]; then
        "$LOOM_GUIDE_FIXTURE_DAEMON" "$@"
        return
      fi
      if [[ "$4" =~ ^feature/(issue|harness-ops)-[0-9]+$ ]]; then
        echo stacked
      elif [ "${FIXTURE_POLICY:-}" = unreadable ]; then
        return 1
      elif [ "${LOOM_REVIEW_CONFLICT_RECONCILE:-}" = off ] ||
        [ "${FIXTURE_POLICY:-}" = disabled ] ||
        { [ "${FIXTURE_POLICY:-}" = recheck ] && [ -s edits ]; }; then
        echo disabled
      else
        echo enabled
      fi ;;
    'forge trusted-comments') jq -s --argjson n "$4" '[.[] | select(.pr == $n)]' "$COMMENTS" ;;
    'champion-hold classify')
      if [ "$4" = 7 ]; then
        printf 'LOOM-CHAMPION-HOLD state=champion-hold pr=7 detail=critical-file\n'
      elif [ "$4" = 20 ]; then
        printf 'LOOM-CHAMPION-HOLD state=champion-hold pr=20 detail=ratification\n'
      else
        printf 'LOOM-CHAMPION-HOLD state=foreign-park pr=%s detail=-\n' "$4"
      fi ;;
    *) return 1 ;;
  esac
}

resolve_dep_states() {
  if [ "$1" = 520 ]; then printf 'true\n#520\n'; else printf 'false\n\n'; fi
}

# Disabled conflict routing keeps both named and reason-only parks and posts one notice.
reset_rows
LOOM_REVIEW_CONFLICT_RECONCILE=off check_and_unblock_prs
expect_label 1 loom:blocked
expect_label 2 loom:blocked
test ! -s edits
jq -es 'any(.[]; .pr==1 and (.body | contains("conflict-route-disabled")))' "$COMMENTS" >/dev/null
jq -es 'any(.[]; .pr==2 and (.body | contains("conflict-route-disabled")))' "$COMMENTS" >/dev/null
# Repeat pass is idempotent (no duplicate conflict-route-disabled notice).
LOOM_REVIEW_CONFLICT_RECONCILE=off check_and_unblock_prs
jq -es '[.[] | select(.pr==2 and (.body | contains("conflict-route-disabled")))] | length == 1' "$COMMENTS" >/dev/null

# One pass routes cleared named parks (1, 9) and eligible reason-only conflicts (2, 18) directly to Doctor.
reset_rows
check_and_unblock_prs
for n in 1 2 9 18; do
  must_fail expect_label "$n" loom:blocked
  must_fail expect_label "$n" loom:review-requested
  expect_label "$n" loom:changes-requested
  expect_label "$n" loom:merge-conflict
done
expect_label 1 loom:ci-failure
for n in 3 4 5 6 7 8 10 11 12 13 14 15 16 17 19 20 21 22 23 24; do expect_label "$n" loom:blocked; done
must_fail grep -Eq '^(3|4|5|6|7|8|12|13|14|15|16|17|19|20|21|22|23) ' edits
must_fail grep -Eq '^11 --remove-label' edits
jq -es 'all(.[]; .pr != 6)' "$COMMENTS" >/dev/null

# Second pass finishes interrupted transitions (10 named, 24 reason-only) and stays idempotent.
check_and_unblock_prs
for n in 10 24; do
  must_fail expect_label "$n" loom:blocked
  must_fail expect_label "$n" loom:review-requested
  expect_label "$n" loom:changes-requested
  expect_label "$n" loom:merge-conflict
done
jq -es '[.[] | select(.body | startswith("<!-- loom:guide-conflict-handoff")) | .pr] | sort == [1,2,9,10,11,18,24]' "$COMMENTS" >/dev/null
jq -es 'all(.[]; (.body | startswith("<!-- loom:guide-conflict-handoff") | not) or (.body|contains("Doctor") and contains("loom:merge-conflict")))' "$COMMENTS" >/dev/null
# Third pass is a no-op (no duplicate comments).
before_comments=$(wc -l < "$COMMENTS")
check_and_unblock_prs
test "$(wc -l < "$COMMENTS")" -eq "$before_comments"

# The interrupted Doctor pair is only resumable with this episode's first-line record.
for kind in quoted stale; do
  reset_rows
  set_labels 9 '["loom:blocked","loom:review-requested","loom:changes-requested","loom:merge-conflict"]'
  park_hash=$(printf 'park-9' | git hash-object --stdin)
  marker="<!-- loom:guide-conflict-handoff head=$fixture_head park=$park_hash event=800 -->"
  if [ "$kind" = quoted ]; then
    marker=$(printf 'Example only. Do not lift the park.\n```text\n%s\n```' "$marker")
  else
    printf 'unlabeled 801\nlabeled 802\n' > episode
  fi
  jq -nc --arg body "$marker" '{pr:9,body:$body}' >> "$COMMENTS"
  check_and_unblock_prs 9
  expect_label 9 loom:blocked
  test ! -s edits
done

# Both native branch families are protected, as is a missing base.
for branch in feature/issue-42 feature/harness-ops-42 ''; do
  reset_rows
  FIXTURE_BASE_REF="$branch" check_and_unblock_prs 9
  expect_label 9 loom:blocked
  test ! -s edits
done
reset_rows
FIXTURE_BASE_REF=feature/issue-42-extra check_and_unblock_prs 9
must_fail expect_label 9 loom:blocked

# A re-park during the edit has the same head, body, base and visible labels.
reset_rows
RECREATE_FOR=9 check_and_unblock_prs 9
expect_label 9 loom:blocked
grep -Eq '^9 --add-label' edits
must_fail grep -Eq '^9 --remove-label' edits

reset_rows
STACK_AFTER_ADD=9 check_and_unblock_prs 9
expect_label 9 loom:blocked
must_fail grep -Eq '^9 --remove-label' edits

for policy in disabled unreadable recheck; do
  reset_rows
  if [ -n "${LOOM_GUIDE_FIXTURE_DAEMON:-}" ]; then
    case "$policy" in
      disabled) printf '%s\n' '{"autonomous":{"workFinder":{"enabled":false},"roleRunner":{"roles":["guide"]}}}' > .loom-project/project.json ;;
      unreadable) printf '%s\n' '{unreadable' > .loom-project/project.json ;;
      recheck) continue ;;
    esac
  fi
  FIXTURE_POLICY="$policy" check_and_unblock_prs 9
  expect_label 9 loom:blocked
  must_fail grep -Eq '^9 --remove-label' edits
  if [ "$policy" != recheck ]; then test ! -s edits; fi
done

reset_rows
FIXTURE_EVENTS=unreadable check_and_unblock_prs 9
expect_label 9 loom:blocked
test ! -s edits

# #15206: route_parked_pr_conflict's pre-write re-check applies the
# deps_fully_resolved set gate — a `true` verdict naming only a subset of the
# parsed deps keeps the park; the full list still lifts it.
reset_rows
park_hash=$(printf 'park-9' | git hash-object --stdin)
snapshot=$(gh pr view 9 --json state,body,labels,mergeable,mergeStateStatus,reviewDecision,headRefOid,baseRefOid,baseRefName,isDraft)
handoff="<!-- loom:guide-conflict-handoff head=$fixture_head park=$park_hash event=800 -->"
resolve_dep_states() { printf 'true\n#520\n'; }
must_fail route_parked_pr_conflict 9 "$snapshot" '[]' "$handoff" '520 521' 800
expect_label 9 loom:blocked
must_fail grep -Eq '^9 --remove-label' edits
resolve_dep_states() { printf 'true\n#520 #521\n'; }
route_parked_pr_conflict 9 "$snapshot" '[]' "$handoff" '520 521' 800
must_fail expect_label 9 loom:blocked
resolve_dep_states() {
  if [ "$1" = 520 ]; then printf 'true\n#520\n'; else printf 'false\n\n'; fi
}
printf '%s\n' 'All conflict handoff assertions passed'
