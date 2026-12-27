#!/usr/bin/env bash
# test-post-verdict-gate.sh - post-verdict.sh end to end against the REAL
# `loom-daemon forge verdict-gate` / `verdict-labels` (#10581), with a stateful
# stub `gh` that models one PR's comments and labels.
#
# Covers #10581's test plan:
#   - same-head contradiction (changes-requested, then approve) is refused
#   - the same with an --overrules-prior rationale is allowed
#   - loom:ci-failure blocks an approve
#   - label exclusivity after each verdict
#   - a label write failure after the post exits non-zero with a repair hint
#   - a head that moved since the changes-requested verdict approves normally
#   - a second identical verdict at the same head is deduped (no 2nd comment)
#   - a review-feedback gate state of UNKNOWN posts nothing, even with a
#     --reviews-reconciled text — for a plain read failure (#15781) as for a
#     timeout (#13927)
#   - #15992: a posted verdict the re-read does not list yet (the forge's
#     read-after-write lag) is re-read, never re-posted, and never advised to be
#   - #16004: a lag the REAL verb waited out is answered `STABLE listed-after=N`
#     and recorded by the script, and the verdict still goes live
#   - #16539: a `Part of OWNER/REPO#N` link names an issue in ANOTHER repository,
#     read there (REST body and comments, GraphQL edits) and named so in a
#     refusal; local and foreign issue 42 are independent targets, a bare
#     `N=HASH` stays local and `OWNER/REPO#N=HASH` is the qualified form
#   - #16709: every verdict records its runtime and session; a second approval
#     of the same head from another runtime is posted (not deduped) and
#     `forge verdict-proof` reads the pair back as COMPLETE only when each
#     session matches the daemon's App-authored Judge step lease naming that
#     runtime; recent or concurrent attended approvals cannot suppress a
#     dispatched approval that adds evidence. One shell forging a second runtime (env override, or a
#     hand-written record), a same-runtime repeat, a legacy record, a stale
#     head, labels that did not go live and a superseding changes-requested
#     leave it INCOMPLETE
#
# test-post-verdict.sh pins the shell wiring with a mock daemon; the decision
# rules are unit-tested in loom-daemon/src/verdict_gate/tests.rs. This suite is
# the evidence the two halves agree.

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"
POST_VERDICT="$SCRIPTS_DIR/post-verdict.sh"
# shellcheck source=lib/write-scope-fixture.sh
source "$TEST_DIR/lib/write-scope-fixture.sh"
# shellcheck source=lib/require-daemon-bin.sh
source "$TEST_DIR/lib/require-daemon-bin.sh"
loom_test_require_daemon_bin "$SCRIPTS_DIR" "forge"

PASSED=0
FAILED=0
pass() { PASSED=$((PASSED + 1)); echo "  PASS: $1"; }
fail() { FAILED=$((FAILED + 1)); echo "  FAIL: $1"; [[ -n "${2:-}" ]] && printf '    %s\n' "$2"; }
check() { if [[ "$2" == "$3" ]]; then pass "$1"; else fail "$1" "expected '$2', got '$3'"; fi; }
contains() { if [[ "$2" == *"$3"* ]]; then pass "$1"; else fail "$1" "missing '$3' in: ${2:0:600}"; fi; }
lacks() { if [[ "$2" != *"$3"* ]]; then pass "$1"; else fail "$1" "unexpected '$3' in: ${2:0:600}"; fi; }

command -v jq >/dev/null 2>&1 || { echo "FATAL: jq is required" >&2; exit 2; }

STUB_DIR="$(mktemp -d)"
trap 'rm -rf "$STUB_DIR" 2>/dev/null || true' EXIT
export LOOM_TEST_STUB_DIR="$STUB_DIR"
export LOOM_VERDICT_LOCK_DIR="$STUB_DIR/locks"
unset LOOM_PICK_JOURNAL
# #12714: the review start is the dispatch epoch in the sweep id, not the agent's word.
export LOOM_SWEEP_ID="step-judge-1-$(date +%s)"

# --- Stateful stub gh: one PR (owner/repo), comments.json + labels.txt -------
cat > "$STUB_DIR/gh" <<'STUB'
#!/usr/bin/env bash
D="$LOOM_TEST_STUB_DIR"
args=("$@")
method=GET path="" body="" jqf="" adds=()
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    -X) method="${args[i + 1]}" ;;
    -f) case "${args[i + 1]}" in
          labels\[\]=*) adds+=("${args[i + 1]#labels[]=}") ;;
          body=*) body="${args[i + 1]#body=}" ;;
        esac ;;
    --jq) jqf="${args[i + 1]}" ;;
    --body) body="${args[i + 1]}" ;;
    repos/*) path="${args[i]}" ;;
  esac
done
if [[ "${1:-}" == "api" ]]; then
  # #16539: every REST read, for assertions on which repository was asked.
  [[ "$method" == GET && -n "$path" ]] && echo "$path" >> "$D/rest.log"
  # the #10485 final head compare reads exactly pulls/<N> (not /reviews, /comments)
  # (#16709: `forge verdict-proof` reads the same object without --jq, as JSON.)
  if [[ "$method" == GET && "${path%%\?*}" =~ ^repos/owner/repo/pulls/[0-9]+$ ]]; then
    if [[ "$path" == *verify=* && -f "$D/fail-next-head-read" ]]; then
      rm "$D/fail-next-head-read"
      touch "$D/head-read-failed"
      echo "HTTP 503" >&2
      exit 1
    fi
    if [[ "$jqf" == '.head.sha' ]]; then
      cat "$D/cur-sha"
    else
      printf '{"state":"%s","head":{"sha":"%s"},"labels":%s}\n' \
        "$(cat "$D/pull-state")" "$(cat "$D/cur-sha")" "$(jq -R '{name: .}' < "$D/labels.txt" | jq -sc .)"
    fi
    if [[ "$path" == *verify=* && -f "$D/push-after-head-check" ]]; then
      mv "$D/push-after-head-check" "$D/cur-sha"
    fi
    exit 0
  fi
  # #13927: a wedged formal-reviews read — the reconciliation gate's fetch
  # never writes and never exits on its own.
  [[ -f "$D/rev-hang" && "$path" == *"/reviews"* ]] && sleep 30
  # #15781: a FAILED formal-reviews read on both transports (REST here, the
  # #15009 GraphQL fallback below) — the gate's non-timeout UNKNOWN.
  [[ -f "$D/rev-fail" && "$path" == *"/reviews"* ]] && { echo "HTTP 502" >&2; exit 1; }
  case "$method $path" in
    "GET repos/owner/repo/issues/"*/comments|"GET repos/owner/repo/issues/"*/comments\?*)
      # #15992: the forge accepted a write, but the NEXT listing read still answers without it.
      if [[ -f "$D/lag-one-read" ]]; then rm -f "$D/lag-one-read"; jq --argjson id "$(cat "$D/lagged-id")" 'map(select(.id != $id))' "$D/comments.json"; exit 0; fi
      if [[ -n "$jqf" ]]; then jq -c "$jqf" "$D/comments.json"; else cat "$D/comments.json"; fi
      exit 0 ;;
    "GET repos/owner/repo/issues/"*/labels\?*)
      [[ -f "$D/labels-read-fail" ]] && { echo "HTTP 502" >&2; exit 1; }
      if [[ "$path" == *verify=* && -f "$D/push-before-label-retry" ]]; then
        mv "$D/push-before-label-retry" "$D/push-after-head-check"
      fi
      if [[ "$path" == *verify=* && -f "$D/fail-head-after-readback" && -f "$D/rejection-landed" ]]; then
        mv "$D/fail-head-after-readback" "$D/fail-next-head-read"
      fi
      # Honour a server-side --jq like the real gh (#15185: the legacy
      # read-back asks for '.[].name').
      jq -R '{name: .}' < "$D/labels.txt" | jq -s . | if [[ "$jqf" == ".[].name" ]]; then jq -r "$jqf"; else cat; fi; exit 0 ;;
    "POST repos/owner/repo/issues/"*/labels)
      echo "$method $path" >> "$D/label-writes.log"
      [[ -f "$D/labels-post-fail" || -f "$D/labels-write-fail" ]] && { echo "gh: Forbidden (HTTP 403)" >&2; exit 1; }
      if [[ " ${adds[*]} " == *" loom:review-requested "* && -f "$D/lose-all-queue-adds" ]]; then
        echo '[]'
        exit 0
      fi
      if [[ " ${adds[*]} " == *" loom:review-requested "* && -f "$D/lose-queue-add-once" ]]; then
        mv "$D/lose-queue-add-once" "$D/queue-add-dropped"
        echo '[]'
        exit 0
      fi
      if [[ " ${adds[*]} " == *" loom:pr "* && -f "$D/reject-on-approval-label" ]]; then
        rm "$D/reject-on-approval-label"
        jq --arg sha "$(cat "$D/cur-sha")" --arg t "$(date -u +%Y-%m-%dT%H:%M:%SZ)" '
          . + [{id: (.[-1].id + 1), body: "<!-- loom:verdict-sha sha=\($sha) verdict=changes-requested -->",
                created_at: $t, user: {login: "rival-judge", type: "User"}, author_association: "MEMBER"}]
        ' "$D/comments.json" > "$D/c.tmp" && mv "$D/c.tmp" "$D/comments.json"
        echo loom:changes-requested > "$D/labels.txt"
        touch "$D/rejection-landed"
      fi
      for l in "${adds[@]}"; do grep -qxF "$l" "$D/labels.txt" || echo "$l" >> "$D/labels.txt"; done
      echo '[]'; exit 0 ;;
    "GET repos/owner/repo/pulls/"*/reviews\?*)
      if [[ -f "$D/formal-reviews.json" ]]; then
        jq -r "$jqf" "$D/formal-reviews.json"
      fi
      exit 0 ;;
    "GET repos/owner/repo/issues/"[0-9]*)
      # #12614: the PR / linked-issue objects the stale-read check re-reads.
      n="${path##*/}"
      [[ -f "$D/issue-$n-read-fail" ]] && { echo "HTTP 502" >&2; exit 1; }
      [[ -f "$D/issue-$n.json" ]] && { cat "$D/issue-$n.json"; exit 0; }
      echo '{"body":""}'; exit 0 ;;
    # #16539: a PR linking owner/upstream#42 reads the issue from owner/upstream.
    "GET repos/owner/upstream/issues/"*/comments)
      [[ -f "$D/foreign-comments-read-fail" ]] && { echo "HTTP 502" >&2; exit 1; }
      if [[ -f "$D/foreign-comments.json" ]]; then cat "$D/foreign-comments.json"; else echo '[]'; fi; exit 0 ;;
    "GET repos/owner/upstream/issues/"[0-9]*)
      n="${path##*/}"
      [[ -f "$D/foreign-issue-$n-read-fail" ]] && { echo "HTTP 502" >&2; exit 1; }
      [[ -f "$D/foreign-issue-$n.json" ]] && { cat "$D/foreign-issue-$n.json"; exit 0; }
      echo "HTTP 404" >&2; exit 1 ;;
    "PATCH repos/owner/repo/issues/comments/"*)
      [[ -f "$D/lose-approval-confirmation" ]] && { echo '{}'; exit 0; }
      jq --argjson id "${path##*/}" --arg body "$body" \
        'map(if .id == $id then .body = $body else . end)' "$D/comments.json" > "$D/c.tmp" &&
        mv "$D/c.tmp" "$D/comments.json" &&
        jq --argjson id "${path##*/}" '.[] | select(.id == $id)' "$D/comments.json"
      exit $? ;;
    "DELETE repos/owner/repo/issues/comments/"*)
      jq --argjson id "${path##*/}" 'map(select(.id != $id))' "$D/comments.json" > "$D/c.tmp" && mv "$D/c.tmp" "$D/comments.json"; exit 0 ;;
    "DELETE repos/owner/repo/issues/"*/labels/*)
      echo "$method $path" >> "$D/label-writes.log"
      [[ -f "$D/labels-write-fail" ]] && { echo "HTTP 403" >&2; exit 1; }
      l="${path##*/}"; l="${l//%3A/:}"
      if [[ "$l" == loom:pr ]]; then
        if [[ -f "$D/lose-approval-delete-once" ]]; then
          mv "$D/lose-approval-delete-once" "$D/approval-delete-dropped"
          exit 0
        fi
        if [[ -f "$D/approve-before-delete" ]]; then
          rm "$D/approve-before-delete"
          # The approval finished after the rejection repair's last read.
          jq --arg sha "$(cat "$D/cur-sha")" '. + [{id: (.[-1].id + 1),
            body: "<!-- loom:verdict-runtime runtime=codex session=other-judge -->\n<!-- loom:verdict-sha sha=\($sha) verdict=approved -->",
            created_at: (now | todateiso8601), user: {login: "rival"}, author_association: "MEMBER"}]' \
            "$D/comments.json" > "$D/c.tmp" && mv "$D/c.tmp" "$D/comments.json"
          echo loom:pr > "$D/labels.txt"
        fi
      fi
      if [[ "$l" == loom:changes-requested && -f "$D/reject-before-delete" ]]; then
        # The other host finishes its rejection after the repair's last read.
        mv "$D/reject-before-delete" "$D/rejection-landed"
        jq --arg sha "$(cat "$D/cur-sha")" '. + [{id: (.[-1].id + 1),
          body: "<!-- loom:verdict-sha sha=\($sha) verdict=changes-requested -->",
          created_at: (now | todateiso8601), user: {login: "rival"}, author_association: "MEMBER"}]' \
          "$D/comments.json" > "$D/c.tmp" && mv "$D/c.tmp" "$D/comments.json"
        echo loom:changes-requested > "$D/labels.txt"
      fi
      if [[ "$l" == loom:review-requested ]]; then
        echo "$l" >> "$D/queue-removals.log"
        [[ -f "$D/lose-all-queue-removals" ]] && exit 0
        if [[ -f "$D/lose-queue-removal" ]]; then
          rm "$D/lose-queue-removal"
          exit 0
        fi
      fi
      grep -qxF "$l" "$D/labels.txt" || { echo "HTTP 404" >&2; exit 1; }
      grep -vxF "$l" "$D/labels.txt" > "$D/labels.tmp"; mv "$D/labels.tmp" "$D/labels.txt"; exit 0 ;;
  esac
  # The #7647 review gate's reads: a clean, empty review state.
  if [[ "${2:-}" == "graphql" && "$*" == *userContentEdits* ]]; then
    # #12714: the linked issue's body-edit history. #16539: record which
    # repository (o=, n=) and issue (i=) it was asked about, and answer for
    # the other repository from its own fixture.
    qo="" qn="" qi=""
    for ((k = 0; k < ${#args[@]}; k++)); do
      case "${args[k]}" in o=*) qo="${args[k]#o=}" ;; n=*) qn="${args[k]#n=}" ;; i=*) qi="${args[k]#i=}" ;; esac
    done
    echo "$qo/$qn#$qi" >> "$D/edits-queries.log"
    if [[ "$qn" == upstream ]]; then
      [[ -f "$D/foreign-edits-read-fail" ]] && { echo "HTTP 502" >&2; exit 1; }
      if [[ -f "$D/foreign-edits.json" ]]; then cat "$D/foreign-edits.json"; else
        echo '{"data":{"repository":{"issueOrPullRequest":{"userContentEdits":{"nodes":[]}}}}}'; fi
      exit 0
    fi
    if [[ -f "$D/edits-read-fail" ]]; then echo "HTTP 502" >&2; exit 1; fi
    if [[ -f "$D/edits.json" ]]; then cat "$D/edits.json"; else
      echo '{"data":{"repository":{"issueOrPullRequest":{"userContentEdits":{"nodes":[]}}}}}'; fi
    exit 0
  fi
  if [[ "${2:-}" == "graphql" ]]; then
    # #15781: the #15009 GraphQL reviews fallback failing too (reviewThreads is
    # a different subject and keeps answering).
    [[ -f "$D/rev-fail" && "$*" == *"reviews(first"* ]] && { echo "HTTP 502" >&2; exit 1; }
    printf '{"data":{"repository":{"pullRequest":{"reviewThreads":{"pageInfo":{"hasNextPage":false,"endCursor":null},"nodes":[]}}}}}\n'
  fi
  exit 0
fi
if [[ "${1:-} ${2:-}" == "repo view" ]]; then echo "owner/repo"; exit 0; fi
# The legacy changes-requested path (#10581 round 2): one `gh pr edit`.
if [[ "${1:-} ${2:-}" == "pr edit" ]]; then
  [[ -f "$D/labels-write-fail" ]] && { echo "HTTP 403" >&2; exit 1; }
  for ((i = 3; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
      --add-label) grep -qxF "${args[i + 1]}" "$D/labels.txt" || echo "${args[i + 1]}" >> "$D/labels.txt" ;;
      --remove-label) grep -vxF "${args[i + 1]}" "$D/labels.txt" > "$D/labels.tmp"; mv "$D/labels.tmp" "$D/labels.txt" ;;
    esac
  done
  exit 0
fi
if [[ "${1:-} ${2:-}" == "issue comment" ]]; then
  [[ -f "$D/post-delay" ]] && sleep 2
  # A rival Judge on ANOTHER host passed its gate read before either of us wrote
  # (the host lock cannot order it); its comment lands just before ours.
  if [[ -f "$D/rival-verdict" ]]; then
    jq --arg b "rival review
<!-- loom:verdict-runtime runtime=codex session=attended-session -->
<!-- loom:verdict-sha sha=$(cat "$D/cur-sha") verdict=$(cat "$D/rival-verdict") -->" --arg t "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      '. + [{id: ((map(.id // 0) | max // 0) + 1), body: $b, created_at: $t, user: {login: "rival-judge", type: "User"}, author_association: "MEMBER"}]' \
      "$D/comments.json" > "$D/c.tmp" && mv "$D/c.tmp" "$D/comments.json"
  fi
  echo "$3" >> "$D/posted.log"
  jq --arg b "$body" --arg t "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    '. + [{id: ((map(.id // 0) | max // 0) + 1), body: $b, created_at: $t, user: {login: "a-judge", type: "User"}, author_association: "MEMBER"}]' \
    "$D/comments.json" > "$D/c.tmp" && mv "$D/c.tmp" "$D/comments.json"
  if [[ -f "$D/hold-on-comment" ]]; then
    cat "$D/hold-on-comment" >> "$D/labels.txt"
    rm "$D/hold-on-comment"
  fi
  # #15992: with comments-lag set, this write is accepted but the next listing read answers without it (read-after-write lag); the read after that lists it.
  if [[ -f "$D/comments-lag" ]]; then jq -r '.[-1].id' "$D/comments.json" > "$D/lagged-id"; touch "$D/lag-one-read"; fi
  echo "https://github.com/owner/repo/pull/$3#issuecomment-1"; exit 0
fi
echo "stub gh: unhandled: $*" >&2
exit 3
STUB
chmod +x "$STUB_DIR/gh"
export PATH="$STUB_DIR:$PATH"

# The comment goes through the daemon chokepoint (#9865: the only comment
# path); this self-daemon lands it on the stub gh as `issue comment`. The gate
# and label verbs are the real binary's, through LOOM_DAEMON_BIN.
cat > "$STUB_DIR/self-daemon" <<'SELF'
#!/usr/bin/env bash
if [[ "${1:-} ${2:-}" == "forge comment" ]]; then
  _n="$3"; shift 3; _repo=""; _body=""
  while [[ $# -gt 0 ]]; do
    case "$1" in --repo) _repo="$2"; shift 2 ;; --body) _body="$2"; shift 2 ;; *) shift ;; esac
  done
  exec gh issue comment "$_n" --repo "$_repo" --body "$_body"
fi
# The ordinary writer cases exercise comment arbitration in verdict-gate.
# Keep their review-feedback gate focused on formal reviews and inline threads.
# Direct approval repair invokes the real daemon for comment filtering.
if [[ "${1:-} ${2:-}" == "forge trusted-comments" ]]; then
  if [[ -f "$LOOM_TEST_STUB_DIR/real-comment-feedback" ]]; then
    exec "$LOOM_DAEMON_BIN" "$@"
  fi
  cat >/dev/null
  echo '[]'
  exit 0
fi
exit 127
SELF
chmod +x "$STUB_DIR/self-daemon"
export LOOM_DAEMON_SELF_BIN="$STUB_DIR/self-daemon"
# #10485: approvals also pass the exact-head CI gate. Its reader is not under
# test here, so a wrapper answers `forge wait-checks` GREEN on the SHA under test
# (cur-sha) and hands every other verb to the real binary.
REAL_DAEMON="${LOOM_DAEMON_BIN:-loom-daemon}"
cat > "$STUB_DIR/daemon" <<WRAP
#!/usr/bin/env bash
if [[ "\${1:-} \${2:-}" == "forge wait-checks" ]]; then
  if [[ -f "$STUB_DIR/ci-answer" ]]; then cat "$STUB_DIR/ci-answer"; else echo "LOOM-CHECKS-GREEN \$(cat "$STUB_DIR/cur-sha")"; fi
  exit 0
fi
# #13055: approvals are gated on a live Judge lease; the caller holds it here.
if [[ "\${1:-} \${2:-}" == "lease pr" ]]; then
  if [[ -f "$STUB_DIR/real-lease-check" ]]; then
    export LOOM_LEASE_HOST_ID=doctor-fixture LOOM_LEASE_PUBLISH_HOSTNAME=1 LOOM_SWEEP_RUN_ID="\$LOOM_SWEEP_ID"
  elif [[ "\${3:-}" == "check" ]]; then
    echo "PR_LEASE_STATE=held-self"
    exit 0
  fi
fi
# Push while the writer is reconciling comments, after its pre-post head check.
if [[ "\${1:-} \${2:-}" == "forge verdict-reconcile" && "\${3:-}" != "--help" && -f "$STUB_DIR/push-on-reconcile" ]]; then
  mv "$STUB_DIR/push-on-reconcile" "$STUB_DIR/cur-sha"
fi
# #15992: a scripted answer for the cross-host reconcile ("<exit code> <answer line>"), for the
# one outcome the stub gh's lag models only with a real 20 s wait: the comment never listed.
# reconcile-answer.N answers the Nth call of the current case, reconcile-answer the rest;
# with no script the real verb runs.
if [[ "\${1:-} \${2:-}" == "forge verdict-reconcile" && "\${3:-}" != "--help" && -f "$STUB_DIR/reconcile-answer" ]]; then
  N=\$(( \$(cat "$STUB_DIR/reconcile-calls" 2>/dev/null || echo 0) + 1 )); echo "\$N" > "$STUB_DIR/reconcile-calls"
  F="$STUB_DIR/reconcile-answer"; [[ -f "\$F.\$N" ]] && F="\$F.\$N"
  read -r rc line < "\$F"; echo "\$line"; exit "\$rc"
fi
exec "$REAL_DAEMON" "\$@"
WRAP
chmod +x "$STUB_DIR/daemon"
export LOOM_DAEMON_BIN="$STUB_DIR/daemon"
write_scope_register "$STUB_DIR/checkout" owner/repo
ln -s "$SCRIPTS_DIR" "$STUB_DIR/checkout/.loom/scripts"
cd "$STUB_DIR/checkout" || exit 2

HEAD=846ed44c14e7dd4e87bf17efb554bca0d57c05b2
printf %s "$HEAD" > "$STUB_DIR/cur-sha"
MOVED=ed058db8c14e7dd4e87bf17efb554bca0d57c05b
OVERRULE="the flaky check was re-run green on this head; the size concern was withdrawn upstream"

# state COMMENTS_JSON LABEL...
state() {
  printf '%s' "$1" > "$STUB_DIR/comments.json"; shift
  printf '%s\n' "$@" | sed '/^$/d' > "$STUB_DIR/labels.txt"
  echo open > "$STUB_DIR/pull-state"
  rm -f "$STUB_DIR/label-writes.log"
  rm -f "$STUB_DIR"/labels-*-fail "$STUB_DIR/posted.log" "$STUB_DIR/rival-verdict" "$STUB_DIR"/reconcile-answer* "$STUB_DIR/reconcile-calls" "$STUB_DIR/comments-lag" "$STUB_DIR/lag-one-read" "$STUB_DIR/lagged-id" "$STUB_DIR/rest.log" "$STUB_DIR/edits-queries.log"
}
cr_at() { # a trusted changes-requested marker for $1, posted $2 seconds ago
  local t; t="$(date -u -d "@$(($(date +%s) - $2))" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "$(($(date +%s) - $2))" +%Y-%m-%dT%H:%M:%SZ)"
  jq -n --arg s "$1" --arg t "$t" \
    '[{body: ("Changes requested.\n\n<!-- loom:verdict-sha sha=" + $s + " verdict=changes-requested -->"), created_at: $t, user: {login: "a-judge", type: "User"}, author_association: "MEMBER"}]'
}
lease_rec() { # id session runtime [login type]
  jq -n --argjson id "$1" --arg s "$2" --arg r "$3" --arg l "${4:-loom-fleet-dispatch[bot]}" --arg ty "${5:-Bot}" \
    '{id: $id, body: ("<!-- loom:pr-lease-released role=judge host=host-a sweep=" + $s + " step=judge runtime=" + $r + " -->\nreleased"), created_at: "2026-01-01T00:00:00Z", user: {login: $l, type: $ty}, author_association: "NONE"}'
}
pv() { printf %s "$3" > "$STUB_DIR/cur-sha"; OUT="$("$POST_VERDICT" "$@" 2>&1)"; RC=$?; LABELS="$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"; POSTED="$(cat "$STUB_DIR/posted.log" 2>/dev/null)"; }

echo "Testing post-verdict.sh + forge verdict-gate/verdict-labels (#10581)..."

echo "== same-head contradiction is refused (the #10578 shape) =="
state "$(cr_at "$HEAD" 360)" loom:changes-requested loom:reviewing
pv 10578 approved "$HEAD" --body "Approved: covered by the new tests."
check "exit 7" 7 "$RC"
contains "names the overrule flag" "$OUT" "--overrules-prior"
check "nothing posted" "" "$POSTED"
contains "labels untouched" "$LABELS" "loom:changes-requested"

echo "== same-head contradiction with an overrule rationale is allowed =="
state "$(cr_at "$HEAD" 3600)" loom:changes-requested loom:reviewing
pv 10578 approved "$HEAD" --body "Approved: covered by the new tests." --overrules-prior "$OVERRULE"
check "exit 0" 0 "$RC"
check "comment posted" 10578 "$POSTED"
check "exactly loom:pr survives" "loom:pr " "$LABELS"

echo "== loom:ci-failure blocks an approve =="
state "[]" loom:review-requested loom:ci-failure
pv 10579 approved "$HEAD" --body "Approved: covered by the new tests."
check "exit 7" 7 "$RC"
contains "names the label" "$OUT" "loom:ci-failure"
check "nothing posted" "" "$POSTED"

echo "== a moved head approves normally; approve is exclusive =="
state "$(cr_at "$MOVED" 60)" loom:changes-requested loom:reviewing loom:review-requested loom:important
pv 10580 approved "$HEAD" --body "Approved: covered by the new tests."
check "exit 0" 0 "$RC"
check "loom:pr only, unrelated labels kept" "loom:important loom:pr " "$LABELS"

echo "== changes-requested is exclusive, keeps loom:ci-failure =="
state "[]" loom:pr loom:reviewing loom:ci-failure
pv 10581 changes-requested "$HEAD" --body "Please fix the failing unit test."
check "exit 0" 0 "$RC"
check "loom:changes-requested, never with loom:pr" "loom:ci-failure loom:changes-requested " "$LABELS"

echo "== a second identical verdict at the same head is deduped =="
rm -f "$STUB_DIR/posted.log"   # keep the first verdict's comment; reset only the post log
pv 10581 changes-requested "$HEAD" --body "Please fix (second Judge)."
check "exit 0" 0 "$RC"
check "no second comment" "" "$POSTED"
contains "says why" "$OUT" "not posting a duplicate"
check "one verdict comment on the PR" 1 "$(jq length "$STUB_DIR/comments.json")"
contains "labels still applied" "$LABELS" "loom:changes-requested"

echo "== label write failure after the post is loud (#10605) =="
state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/labels-write-fail"
pv 10605 approved "$HEAD" --body "Approved: covered by the new tests."
check "exit 8" 8 "$RC"
check "the comment was posted" 10605 "$POSTED"
contains "repair command" "$OUT" "Repair: loom-daemon forge verdict-labels 10605 --repo owner/repo --verdict approved --expected-head-sha $HEAD --repair"
read -r -a approval_repair <<< "$(sed -n 's/^Repair: //p' <<< "$OUT")"
rm -f "$STUB_DIR/labels-write-fail"
# A forged rejection must not prevent repair of the real approval.
jq --arg sha "$HEAD" '. + [{id: (.[-1].id + 1), user: {login: "outsider", type: "User"},
  author_association: "NONE", body: "<!-- loom:verdict-sha sha=\($sha) verdict=changes-requested -->"}]' \
  "$STUB_DIR/comments.json" > "$STUB_DIR/c.tmp" && mv "$STUB_DIR/c.tmp" "$STUB_DIR/comments.json"
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "repair succeeds despite an untrusted rejection" 0 "$?"
check "repair applies approval labels" "loom:pr " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

echo "== a later protected-review claim supersedes a same-head approval repair =="
APPROVAL_COMMENTS="$(cat "$STUB_DIR/comments.json")"
state "$(jq --arg t "$(date -u +%Y-%m-%dT%H:%M:%SZ)" '
  . + [{id: (.[-1].id + 1), user: {login: "peer", type: "User"}, author_association: "MEMBER",
        created_at: $t, updated_at: $t,
        body: "<!-- loom:pr-lease role=judge host=host-b sweep=step-judge-10605-2 step=judge runtime=codex -->"}]
' <<< "$APPROVAL_COMMENTS")" loom:blocked loom:pr loom:reviewing
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "repair yields to the second Judge" 1 "$?"
contains "repair names the newer claim" "$(cat "$STUB_DIR/repair.out")" "later Judge or Doctor claim"
check "repair preserves the protected hold and new claim" "loom:blocked loom:pr loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
state "$APPROVAL_COMMENTS" loom:pr

echo "== an approval saved while open cannot be repaired after the PR closes =="
state "$APPROVAL_COMMENTS" loom:review-requested loom:reviewing
echo closed > "$STUB_DIR/pull-state"
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "closed PR refuses the saved approval" 1 "$?"
contains "repair names the closed PR" "$(cat "$STUB_DIR/repair.out")" "the PR is not open"
check "closed PR retains its review labels" "loom:review-requested loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
check "repair makes no label mutations on the closed PR" "" "$(cat "$STUB_DIR/label-writes.log" 2>/dev/null)"

echo "== a formal review blocks delayed approval repair =="
state "$APPROVAL_COMMENTS" loom:review-requested loom:reviewing
jq -n --arg sha "$HEAD" '[{
  id: 7001, state: "CHANGES_REQUESTED", commit_id: $sha, submitted_at: "2026-01-01T00:00:00Z",
  author_association: "MEMBER", user: {login: "formal-reviewer"}, body: "Please resolve this finding."
}]' > "$STUB_DIR/formal-reviews.json"
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "repair cannot activate the old approval" 1 "$?"
contains "repair names the blocking review feedback" "$(cat "$STUB_DIR/repair.out")" "review feedback is BLOCKING"
check "repair leaves the review queued" "loom:review-requested loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
rm "$STUB_DIR/formal-reviews.json"
touch "$STUB_DIR/rev-fail"
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "repair refuses an unreadable feedback gate" 1 "$?"
check "unreadable feedback preserves the queue" "loom:review-requested loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
rm "$STUB_DIR/rev-fail"

echo "== saved approval rechecks exact-head CI and the inputs the Judge reviewed =="
for status in RED TIMEOUT; do
  state "$APPROVAL_COMMENTS" loom:review-requested loom:reviewing
  echo "LOOM-CHECKS-$status $HEAD" > "$STUB_DIR/ci-answer"
  "$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
  check "repair refuses $status CI" 1 "$?"
  contains "repair checked current CI" "$(cat "$STUB_DIR/repair.out")" "LOOM-CHECKS-$status"
  check "$status leaves the review queued" "loom:review-requested loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
done
rm "$STUB_DIR/ci-answer"
state "$APPROVAL_COMMENTS" loom:review-requested loom:reviewing loom:ci-failure
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "repair refuses a new CI failure label" 1 "$?"
check "CI label and review queue stay intact" "loom:review-requested loom:reviewing loom:ci-failure " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

echo "== approval and rejection repairs honor live operator holds =="
for hold in loom:frozen loom:operator-action; do
  state "$APPROVAL_COMMENTS" loom:review-requested loom:reviewing "$hold"
  "$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
  check "saved approval refuses $hold" 1 "$?"
  contains "repair names the live hold" "$(cat "$STUB_DIR/repair.out")" "frozen or held by the operator"
  check "approval repair preserves $hold and its queue" "loom:review-requested loom:reviewing $hold " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
done
state '[]' loom:pr loom:reviewing
touch "$STUB_DIR/labels-post-fail"
pv 10605 changes-requested "$HEAD" --body "Please fix the failing unit test."
check "rejection awaiting repair was posted" 8 "$RC"
read -r -a rejection_repair <<< "$(sed -n 's/^Repair: //p' <<< "$OUT")"
REJECTION_COMMENTS="$(cat "$STUB_DIR/comments.json")"
state "$REJECTION_COMMENTS" loom:pr loom:reviewing loom:frozen
"$LOOM_DAEMON_BIN" "${rejection_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "a frozen PR refuses the saved rejection" 1 "$?"
check "rejection repair preserves the frozen workflow" "loom:pr loom:reviewing loom:frozen " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

echo "== a saved rejection that races a successful approval restores the winning label =="
state "$REJECTION_COMMENTS" loom:pr loom:reviewing
touch "$STUB_DIR/approve-before-delete"
"$LOOM_DAEMON_BIN" "${rejection_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "the superseded rejection repair exits 1" 1 "$?"
contains "the repair reports the newer approval" "$(cat "$STUB_DIR/repair.out")" "is approved"
check "the concurrent approval remains actionable" "loom:pr " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

state '[]' loom:review-requested loom:reviewing
echo '{"body":"Closes #50"}' > "$STUB_DIR/issue-10605.json"
echo '{"body":"Original requirement"}' > "$STUB_DIR/issue-50.json"
touch "$STUB_DIR/labels-post-fail"
pv 10605 approved "$HEAD" --body "Approved against the original requirement." --issue-body-sha "50=$(printf %s 'Original requirement' | sha256sum | cut -d' ' -f1)"
check "review of the linked requirement was posted" 8 "$RC"
rm "$STUB_DIR/labels-post-fail"
echo '{"body":"Changed requirement"}' > "$STUB_DIR/issue-50.json"
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "saved approval refuses the changed linked issue" 1 "$?"
contains "the gate compared the original body hash" "$(cat "$STUB_DIR/repair.out")" "body changed"
check "changed requirement remains queued for review" "loom:review-requested loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
rm "$STUB_DIR/issue-10605.json" "$STUB_DIR/issue-50.json"

echo "== a saved approval is bound to the PR's declaration as well as the issue body =="
state '[]' loom:review-requested loom:reviewing
echo '{"body":"Part of #50"}' > "$STUB_DIR/issue-10605.json"
echo '{"body":"Original requirement"}' > "$STUB_DIR/issue-50.json"
touch "$STUB_DIR/labels-post-fail"
pv 10605 approved "$HEAD" --body "Approved against the original requirement." --issue-body-sha "50=$(printf %s 'Original requirement' | sha256sum | cut -d' ' -f1)"
check "the partial implementation approval awaits repair" 8 "$RC"
rm "$STUB_DIR/labels-post-fail"
for declaration in 'Closes #50' ''; do
  jq -n --arg body "$declaration" '{body: $body}' > "$STUB_DIR/issue-10605.json"
  "$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
  check "repair refuses declaration ${declaration:-removed}" 1 "$?"
  contains "repair names the changed requirements" "$(cat "$STUB_DIR/repair.out")" "linked requirements changed"
  check "the pending review stays queued" "loom:review-requested loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
done
# The stub PR lives in owner/repo; spell it with different case (GitHub names are case-insensitive).
stub_repo_cased="$(printf '%s' "owner/repo" | tr '[:lower:]' '[:upper:]')"
jq -n --arg body "Contributes to ${stub_repo_cased}#50" '{body: $body}' > "$STUB_DIR/issue-10605.json"
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "an equivalent partial declaration still repairs" 0 "$?"
check "the equivalent declaration allows a standing approval" "loom:pr " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
rm "$STUB_DIR/issue-10605.json" "$STUB_DIR/issue-50.json"

state "$(jq 'map(.body |= sub(",\"declarations\":\\[\\]"; ""))' <<<"$APPROVAL_COMMENTS")" loom:review-requested
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "an older snapshot with no linked issues can still be repaired" 0 "$?"
check "the older unlinked approval is restored" "loom:pr " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

state "$(cr_at "$HEAD" 360 | jq '.[0].id = 1')" loom:changes-requested loom:reviewing
touch "$STUB_DIR/labels-post-fail" "$STUB_DIR/real-comment-feedback"
pv 10605 approved "$HEAD" --body "Approved because the original findings were resolved." \
  --overrules-prior "$OVERRULE" --reviews-reconciled "Review comment 1 is resolved by rerunning the previously failing test at this head."
check "an explicit overrule awaiting repair was posted" 8 "$RC"
contains "the original review reconciled the blocking comment" "$(jq -r '.[-1].body' "$STUB_DIR/comments.json")" "reconciled=yes"
rm "$STUB_DIR/labels-post-fail" "$STUB_DIR/real-comment-feedback"
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "the saved approval retains its original overrule" 0 "$?"
check "the overrule repair verifies the approval label" "loom:pr " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

state "$(jq 'map(.body |= (split("\n") | map(select(startswith("<!-- loom:review-inputs ") | not)) | join("\n")))' <<<"$APPROVAL_COMMENTS")" loom:review-requested loom:reviewing
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "an approval without original review inputs requires a fresh review" 1 "$?"
check "legacy approval leaves the review queued" "loom:review-requested loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

echo "== a saved approval that raced a rejection restores the Doctor queue =="
state "$APPROVAL_COMMENTS" loom:review-requested loom:reviewing
touch "$STUB_DIR/reject-before-delete"
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "repair reports that the newer verdict won" 1 "$?"
contains "repair ran post-label arbitration" "$(cat "$STUB_DIR/repair.out")" "SUPERSEDED"
check "Doctor sees the concurrent rejection" "loom:changes-requested " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
rm -f "$STUB_DIR/rejection-landed"
echo "== a deduped Judge retries the normal writer under its current lease =="
RETRY_TIME="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RETRY_SWEEP="step-judge-10605-$(date +%s)"
state "$(jq --arg sha "$HEAD" --arg t "$RETRY_TIME" --arg sweep "$RETRY_SWEEP" '
  .[:1] | .[0].created_at = $t
  | .[0].body |= (sub("loom:verdict-runtime-pending"; "loom:verdict-runtime") + "\n<!-- loom:verdict-runtime runtime=codex session=earlier-review -->")
  | . + [{id: (.[-1].id + 1), body: "<!-- loom:pr-lease role=judge host=doctor-fixture sweep=\($sweep) step=judge runtime=codex -->",
          created_at: $t, updated_at: $t, user: {login: "loom-fleet-dispatch[bot]", type: "Bot"}, author_association: "NONE"}]
' <<< "$APPROVAL_COMMENTS")" loom:review-requested loom:reviewing
touch "$STUB_DIR/real-lease-check" "$STUB_DIR/labels-write-fail"
LOOM_RUNTIME=codex LOOM_SWEEP_ID="$RETRY_SWEEP" pv 10605 approved "$HEAD" --body "Approved: covered by the new tests."
check "deduped label failure exits 8" 8 "$RC"
contains "retry uses the ordinary writer and the active lease" "$OUT" "Retry the same post-verdict.sh command while you still hold the live Judge lease"
lacks "deduped caller gets no repair for another Judge's verdict" "$OUT" "--repair"
check "deduped attempt posts no comment" "" "$POSTED"
rm "$STUB_DIR/labels-write-fail"
LOOM_RUNTIME=codex LOOM_SWEEP_ID="step-judge-10605-1" pv 10605 approved "$HEAD" --body "Approved: covered by the new tests."
check "a peer cannot perform the retry" 10 "$RC"
check "peer leaves review requested" "loom:review-requested loom:reviewing " "$LABELS"
LOOM_RUNTIME=codex LOOM_SWEEP_ID="$RETRY_SWEEP" pv 10605 approved "$HEAD" --body "Approved: covered by the new tests."
check "lease holder repairs labels by retrying" 0 "$RC"
check "retry posts no duplicate" "" "$POSTED"
check "retry activates the approval" "loom:pr " "$LABELS"
rm "$STUB_DIR/real-lease-check"
state "$APPROVAL_COMMENTS" loom:pr

# Leave a different verdict on exactly the same SHA, then try the saved hint.
pv 10605 changes-requested "$HEAD" --body "Please fix the failing unit test."
check "newer rejection posts successfully" 0 "$RC"
"$LOOM_DAEMON_BIN" "${approval_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
check "delayed approval repair is refused" 1 "$?"
contains "repair names the newer verdict" "$(cat "$STUB_DIR/repair.out")" "is changes-requested"
check "repair preserves rejection labels" "loom:changes-requested " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

echo "== same-head CI recovery supersedes the old CI-only rejection repair =="
state "[]" loom:review-requested
touch "$STUB_DIR/labels-write-fail"
pv 10606 changes-requested "$HEAD" --body $'Changes Requested - CI Failing\n\n<!-- loom:ci-gate-only -->'
check "CI verdict posted with an unverified label transition" 8 "$RC"
read -r -a ci_repair <<< "$(sed -n 's/^Repair: //p' <<< "$OUT")"
RECOVERED_COMMENTS="$(jq --arg sha "$HEAD" '
  . + [{id: (.[-1].id + 1), user: {login: "reconciler", type: "User"}, author_association: "MEMBER",
        body: "<!-- loom:ci-gate-recovery sha=\($sha) -->\n**CI gate cleared**"}]
' "$STUB_DIR/comments.json")"
for labels in loom:ci-failure,loom:changes-requested loom:review-requested; do
  IFS=, read -r -a recovery_labels <<< "$labels"
  state "$RECOVERED_COMMENTS" "${recovery_labels[@]}"
  "$LOOM_DAEMON_BIN" "${ci_repair[@]:1}" > "$STUB_DIR/repair.out" 2>&1
  check "repair yields to CI recovery ($labels)" 1 "$?"
  contains "repair names the newer requeue" "$(cat "$STUB_DIR/repair.out")" "CI recovery returned"
  check "recovery labels stay intact" "${labels//,/ } " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
done

echo "== a failed label add leaves the queue/claim labels in place =="
state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/labels-post-fail"
pv 10607 approved "$HEAD" --body "Approved: covered by the new tests."
check "exit 8" 8 "$RC"
contains "queue label kept" "$LABELS" "loom:review-requested"
contains "claim label kept" "$LABELS" "loom:reviewing"

echo "== the overrule rationale is published in the approval =="
state "$(cr_at "$HEAD" 360)" loom:changes-requested loom:reviewing
pv 10608 approved "$HEAD" --body "Approved: covered by the new tests." --overrules-prior "$OVERRULE"
check "exit 0" 0 "$RC"
contains "rationale in the posted body" "$(jq -r '.[-1].body' "$STUB_DIR/comments.json")" "$OVERRULE"

echo "== an unreadable label state never passes an approval =="
state "[]" loom:review-requested
touch "$STUB_DIR/labels-read-fail"
pv 10606 approved "$HEAD" --body "Approved: covered by the new tests."
check "exit 7" 7 "$RC"
check "nothing posted" "" "$POSTED"

echo "== concurrent identical callers post at most one verdict (#10581) =="
state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/post-delay"
"$POST_VERDICT" 10700 changes-requested "$HEAD" --body "Please fix the failing test (A)." >/dev/null 2>&1 &
PA=$!
"$POST_VERDICT" 10700 changes-requested "$HEAD" --body "Please fix the failing test (B)." >/dev/null 2>&1 &
PB=$!
wait "$PA"; RA=$?; wait "$PB"; RB=$?
rm -f "$STUB_DIR/post-delay"
check "both callers exit 0" "0 0" "$RA $RB"
check "one verdict comment on the PR" 1 "$(jq length "$STUB_DIR/comments.json")"
check "lock released" "" "$(ls "$STUB_DIR/locks" 2>/dev/null)"

echo "== a stale approval cannot interleave with a rival verdict (#10581) =="
state "[]" loom:review-requested loom:reviewing
printf %s "$HEAD" > "$STUB_DIR/cur-sha"
mkdir -p "$STUB_DIR/locks/owner_repo-10701"   # a verdict transaction in flight
"$POST_VERDICT" 10701 approved "$HEAD" --body "Approved: covered by the new tests." >/dev/null 2>&1 &
PA=$!
sleep 2
check "approval waits on the lock, posts nothing" "" "$(cat "$STUB_DIR/posted.log" 2>/dev/null)"
printf '%s' "$(cr_at "$HEAD" 1)" > "$STUB_DIR/comments.json"   # the rival's rejection lands meanwhile
printf 'loom:changes-requested\n' > "$STUB_DIR/labels.txt"
rmdir "$STUB_DIR/locks/owner_repo-10701"
wait "$PA"; RA=$?
check "approval re-gated under the lock and refused" 7 "$RA"
contains "labels still the rejection's" "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")" "loom:changes-requested"
check "nothing posted by the approval" "" "$(cat "$STUB_DIR/posted.log" 2>/dev/null)"

echo "== a held lock fails closed =="
state "[]" loom:review-requested
mkdir -p "$STUB_DIR/locks/owner_repo-10702"
LOOM_VERDICT_LOCK_WAIT_SECS=2 pv 10702 approved "$HEAD" --body "Approved: covered by the new tests."
check "exit 9" 9 "$RC"
check "nothing posted" "" "$POSTED"
check "foreign lock left alone" yes "$([[ -d "$STUB_DIR/locks/owner_repo-10702" ]] && echo yes)"
rmdir "$STUB_DIR/locks/owner_repo-10702"

# A binary that predates the #10581 verbs, answering the way an older clap
# build does (exit 2, "unrecognized subcommand"); every other verb is the real one.
cat > "$STUB_DIR/old-daemon" <<OLD
#!/usr/bin/env bash
case "\${1:-} \${2:-}" in
  "--version "*) echo "loom-daemon 0.19.870 (pre-10581)"; exit 0 ;;
  "forge wait-checks") echo "LOOM-CHECKS-GREEN \$(cat "$STUB_DIR/cur-sha")"; exit 0 ;;
  "lease pr") echo "PR_LEASE_STATE=held-self"; exit 0 ;;  # #13055: the caller holds the Judge lease
  "forge verdict-"*) printf "error: unrecognized subcommand '%s'\n\nUsage: loom-daemon forge <COMMAND>\n" "\$2" >&2; exit 2 ;;
esac
exec "$REAL_DAEMON" "\$@"
OLD
chmod +x "$STUB_DIR/old-daemon"

echo "== a daemon without the verdict verbs posts an approval on the legacy path (round 4) =="
state "[]" loom:review-requested loom:reviewing loom:changes-requested loom:ci-failure
LOOM_DAEMON_BIN="$STUB_DIR/old-daemon" pv 10720 approved "$HEAD" --body "Approved: covered by the new tests."
check "exit 0 (the legacy approval posts)" 0 "$RC"
contains "loud warning" "$OUT" "legacy path"
contains "names the binary" "$OUT" "$STUB_DIR/old-daemon"
contains "names its --version" "$OUT" "loom-daemon 0.19.870 (pre-10581)"
contains "names the missing verbs" "$OUT" "forge verdict-lock forge verdict-gate forge verdict-labels forge verdict-reconcile"
contains "says roll the daemon" "$OUT" "roll loom-daemon to a build that includes #10684"
check "comment posted" 10720 "$POSTED"
contains "verdict marker on the posted body" "$(jq -r '.[-1].body' "$STUB_DIR/comments.json")" "verdict=approved -->"
check "loom:pr added; loom:changes-requested and loom:ci-failure left alone" "loom:changes-requested loom:ci-failure loom:pr " "$LABELS"
contains "a rival rejection's label survives, so merge-pr.sh's #8112 guard sees the contradiction" "$LABELS" "loom:changes-requested"
check "no lock taken" "" "$(ls "$STUB_DIR/locks" 2>/dev/null)"

echo "== the legacy path refuses either verdict on a moved head =="
state "[]" loom:review-requested
printf %s "$HEAD" > "$STUB_DIR/cur-sha"
for verdict in approved changes-requested; do
  OUT="$(LOOM_DAEMON_BIN="$STUB_DIR/old-daemon" "$POST_VERDICT" 10723 "$verdict" "$MOVED" --body "Reviewed the previous head." 2>&1)"; RC=$?
  check "$verdict: exit 5" 5 "$RC"
  check "$verdict: nothing posted" "" "$(cat "$STUB_DIR/posted.log" 2>/dev/null)"
  check "$verdict: labels untouched" "loom:review-requested " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
done

echo "== a daemon without the verdict verbs still posts changes-requested (legacy path) =="
state "[]" loom:pr loom:reviewing loom:review-requested loom:ci-failure
LOOM_DAEMON_BIN="$STUB_DIR/old-daemon" pv 10721 changes-requested "$HEAD" --body "Please fix the failing unit test."
check "exit 0" 0 "$RC"
contains "loud warning" "$OUT" "legacy path"
check "comment posted" 10721 "$POSTED"
contains "verdict marker on the posted body" "$(jq -r '.[-1].body' "$STUB_DIR/comments.json")" "verdict=changes-requested -->"
check "exclusive changes-requested labels, loom:ci-failure kept" "loom:ci-failure loom:changes-requested " "$LABELS"

echo "== the legacy path's label failure is loud (exit 8, upgrade guidance) =="
state "[]" loom:pr loom:reviewing
touch "$STUB_DIR/labels-write-fail"
LOOM_DAEMON_BIN="$STUB_DIR/old-daemon" pv 10722 changes-requested "$HEAD" --body "Please fix the failing unit test."
check "exit 8" 8 "$RC"
check "the comment was posted" 10722 "$POSTED"
contains "repair requires an update" "$OUT" "Update loom-daemon to a version with verdict-labels --repair"
lacks "no command the old binary would reject" "$OUT" "Repair: loom-daemon"

# A mixed installation has the verdict gate and reconcile, but its label
# writer advertises only the telemetry --sha. That writer must never be used.
cat > "$STUB_DIR/unfenced-daemon" <<'UNFENCED'
#!/usr/bin/env bash
# Optionally exercise the verdict verbs from the actual supported release.
if [[ -n "${LOOM_TEST_COMPAT_DAEMON_BIN:-}" && "${1:-} ${2:-}" == "forge verdict-"* && "${2:-}" != verdict-body-check ]]; then
  if [[ "$2" == verdict-reconcile && "${3:-}" != --help && -f "$LOOM_TEST_STUB_DIR/reconcile-answer" ]]; then
    exec "$LOOM_TEST_STUB_DIR/daemon" "$@"
  fi
  exec "$LOOM_TEST_COMPAT_DAEMON_BIN" "$@"
fi
if [[ "${1:-} ${2:-}" == "forge verdict-labels" ]]; then
  if [[ "${3:-}" == --help ]]; then
    echo '      --sha <SHA>  record the head in the pick journal'
    exit 0
  fi
  echo 'called the unfenced label writer' >> "$LOOM_TEST_STUB_DIR/unfenced-writes"
  exit 1
fi
if [[ "${1:-} ${2:-} ${3:-}" == "forge verdict-reconcile --help" ]]; then
  echo 'Usage: loom-daemon forge verdict-reconcile [OPTIONS]'
  exit 0
fi
exec "$LOOM_TEST_STUB_DIR/daemon" "$@"
UNFENCED
chmod +x "$STUB_DIR/unfenced-daemon"

echo "== a hold applied as the verdict is posted prevents any label write =="
for writer in daemon unfenced-daemon; do
  for hold in loom:frozen loom:operator-action; do
    state '[]' loom:review-requested loom:reviewing
    echo "$hold" > "$STUB_DIR/hold-on-comment"
    LOOM_DAEMON_BIN="$STUB_DIR/$writer" pv 10605 approved "$HEAD" --body "Approved: reviewed before the hold was applied."
    check "$writer: publication refuses $hold" 8 "$RC"
    check "$writer: $hold landed after the comment" 10605 "$POSTED"
    check "$writer: $hold preserves the review queue" "loom:review-requested loom:reviewing $hold " "$LABELS"
    check "$writer: no label mutations under $hold" "" "$(cat "$STUB_DIR/label-writes.log" 2>/dev/null)"
  done
done

echo "== compatibility verdict retries a lost deletion at the reviewed head =="
state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/lose-queue-removal"
rm -f "$STUB_DIR/queue-removals.log"
LOOM_PICK_JOURNAL="$STUB_DIR/stable-journal" LOOM_DAEMON_BIN="$STUB_DIR/unfenced-daemon" pv 10725 approved "$HEAD" --body "Approved: covered by the new tests."
check "verified transition exits 0" 0 "$RC"
check "the lost removal was retried once" 2 "$(wc -l < "$STUB_DIR/queue-removals.log" | tr -d ' ')"
check "only loom:pr survives" "loom:pr " "$LABELS"
check "one verdict comment" 1 "$(jq length "$STUB_DIR/comments.json")"
check "verified compatibility verdict records Applied on the reviewed head" 1 "$(jq -s --arg head "$HEAD" '
  map(select(.kind == "applied" and .number == 10725 and .is_pr
             and .action == "approved" and .by == "verdict-labels" and .head_sha == $head)) | length
' "$STUB_DIR/stable-journal")"

echo "== a persistent deletion failure stops after bounded retries =="
state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/lose-all-queue-removals"
rm -f "$STUB_DIR/queue-removals.log"
LOOM_DAEMON_BIN="$STUB_DIR/unfenced-daemon" pv 10726 approved "$HEAD" --body "Approved: covered by the new tests."
check "unverified transition exits 8" 8 "$RC"
check "the compatibility writer attempted the removal three times" 3 "$(wc -l < "$STUB_DIR/queue-removals.log" | tr -d ' ')"
contains "the remaining label is named" "$OUT" "loom:review-requested is still present"
lacks "no unsupported repair command is printed" "$OUT" "Repair: loom-daemon"
rm -f "$STUB_DIR/lose-all-queue-removals"

echo "== a push after compatibility label verification keeps the new head queued =="
state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/lose-queue-removal"
rm -f "$STUB_DIR/queue-removals.log"
printf %s "$MOVED" > "$STUB_DIR/push-before-label-retry"
LOOM_PICK_JOURNAL="$STUB_DIR/moved-journal" LOOM_DAEMON_BIN="$STUB_DIR/unfenced-daemon" pv 10724 approved "$HEAD" --body "Approved: covered by the new tests."
check "unverified transition exits 8" 8 "$RC"
check "head advanced between read-back and retry" "$MOVED" "$(cat "$STUB_DIR/cur-sha")"
contains "new head retains the review request" "$LABELS" "loom:review-requested "
check "no removal retried on the new head" 1 "$(wc -l < "$STUB_DIR/queue-removals.log" | tr -d ' ')"
check "failed transition never records Applied" 0 "$(jq -s 'map(select(.kind == "applied")) | length' "$STUB_DIR/moved-journal")"
check "unfenced label retries were bypassed" "" "$(cat "$STUB_DIR/unfenced-writes" 2>/dev/null)"

echo "== cross-host race: a rival changes-requested lands after our gate read (#10581) =="
state "[]" loom:review-requested loom:reviewing
printf changes-requested > "$STUB_DIR/rival-verdict"
pv 10710 approved "$HEAD" --body "Approved: covered by the new tests."
check "the losing approval exits 7" 7 "$RC"
contains "says it was superseded" "$OUT" "SUPERSEDED"
check "only the changes-requested label remains" "loom:changes-requested " "$LABELS"
LAST="$(jq -r '.[-1].body' "$STUB_DIR/comments.json")"
contains "newest marker is changes-requested" "$LAST" "verdict=changes-requested -->"

echo "== a rival rejection wins even if the final approval head read fails =="
for writer in daemon unfenced-daemon; do
  for final_read in ok unavailable; do
    state "[]" loom:review-requested loom:reviewing
    touch "$STUB_DIR/reject-on-approval-label"
    [[ "$final_read" == unavailable ]] && touch "$STUB_DIR/fail-head-after-readback"
    LOOM_DAEMON_BIN="$STUB_DIR/$writer" pv 10710 approved "$HEAD" --body "Approved: covered by the new tests."
    check "$writer, $final_read: superseded approval exits 7" 7 "$RC"
    check "$writer, $final_read: only the rejection label remains" "loom:changes-requested " "$LABELS"
    if [[ "$final_read" == unavailable && ! -f "$STUB_DIR/head-read-failed" ]]; then
      fail "$writer: the fixture did not fail the head read"
    fi
    rm -f "$STUB_DIR/rejection-landed" "$STUB_DIR/head-read-failed"
  done
done

echo "== cross-host race: a rival approval lands after our changes-requested gate read =="
state "[]" loom:review-requested loom:reviewing
printf approved > "$STUB_DIR/rival-verdict"
pv 10711 changes-requested "$HEAD" --body "Please fix the failing unit test."
check "changes-requested exits 0" 0 "$RC"
check "changes-requested labels, never loom:pr" "loom:changes-requested " "$LABELS"

echo "== cross-host race: an identical approval lands first (lower comment id) =="
RACE_SESSION="step-judge-10713-$(date +%s)"
for dispatch in attended dispatched; do
  fixture="[]"
  if [[ "$dispatch" == dispatched ]]; then
    fixture="$(jq -n --argjson lease "$(lease_rec 1 "$RACE_SESSION" codex)" '[$lease]')"
  fi
  state "$fixture" loom:review-requested loom:reviewing
  printf approved > "$STUB_DIR/rival-verdict"
  LOOM_RUNTIME=codex LOOM_SWEEP_ID="$RACE_SESSION" pv 10713 approved "$HEAD" --body "Approved: covered by the new tests."
  check "$dispatch: the duplicate exits 0" 0 "$RC"
  contains "$dispatch: says it landed first" "$OUT" "landed first"
  check "$dispatch: only the earlier approval survives" rival-judge "$(jq -r '.[] | select(.body | contains("verdict=approved -->")) | .user.login' "$STUB_DIR/comments.json")"
  check "$dispatch: the duplicate touched no labels" "loom:review-requested loom:reviewing " "$LABELS"
done

echo "== cross-host race: an identical changes-requested lands first =="
state "[]" loom:review-requested loom:reviewing
printf changes-requested > "$STUB_DIR/rival-verdict"
pv 10714 changes-requested "$HEAD" --body "Please fix the failing unit test."
check "the duplicate exits 0" 0 "$RC"
check "exactly one changes-requested comment stands" 1 "$(jq '[.[] | select(.body | contains("verdict=changes-requested -->"))] | length' "$STUB_DIR/comments.json")"

echo "== no race: an unrelated earlier verdict at another head changes nothing =="
state "$(cr_at "$MOVED" 60)" loom:review-requested loom:reviewing
pv 10712 approved "$HEAD" --body "Approved: covered by the new tests."
check "exit 0" 0 "$RC"
check "loom:pr only" "loom:pr " "$LABELS"

echo "== #9258: a body that is no rationale is refused by the real forge verdict-body-check =="
printf '@-' > "$STUB_DIR/body-at-dash"; printf '@/tmp/x' > "$STUB_DIR/body-at-path"
for spelling in "--body -" "--body    " "--body @-" "--body-file $STUB_DIR/body-at-dash" "--body-file $STUB_DIR/body-at-path" "--body Approved."; do
  state "[]" loom:review-requested loom:reviewing
  read -r flag value <<< "$spelling"; [[ "$spelling" == "--body    " ]] && value="   "
  pv 10900 approved "$HEAD" "$flag" "$value"
  check "$spelling: exit 2" 2 "$RC"
  check "$spelling: nothing posted" "" "$POSTED"
  check "$spelling: labels untouched" "loom:review-requested loom:reviewing " "$LABELS"
done
state "[]" loom:review-requested loom:reviewing
OUT="$(printf '@-' | "$POST_VERDICT" 10901 approved "$HEAD" --body-file - 2>&1)"; RC=$?
check "--body-file - (stdin '@-'): exit 2" 2 "$RC"
contains "--body-file - (stdin '@-'): names the lone @ token" "$OUT" "lone '@' token"
check "--body-file - (stdin '@-'): nothing posted" "" "$(cat "$STUB_DIR/posted.log" 2>/dev/null)"
state "[]" loom:review-requested loom:reviewing
pv 10902 approved "$HEAD" --body "@reviewer this looks good because the tests cover the fix"
check "@mention prose still posts" 0 "$RC"
check "@mention prose: comment posted" 10902 "$POSTED"

echo "== #12614: an approval against a stale read of the spec is refused =="
NOW_T="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
PAST_T="$(date -u -d '@'"$(($(date +%s) - 3600))" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "$(($(date +%s) - 3600))" +%Y-%m-%dT%H:%M:%SZ)"
OP_COMMENT="$(jq -n --arg t "$NOW_T" '[{id: 4242, body: "rescoped: review against the new body", created_at: $t, html_url: "https://example/c/4242", user: {login: "the-operator", type: "User"}, author_association: "OWNER"}]')"
echo '{"body":"Closes #50"}' > "$STUB_DIR/issue-12614.json"
echo '{"body":"the design as reviewed"}' > "$STUB_DIR/issue-50.json"
OLD_HASH="$(printf %s 'the design as reviewed' | sha256sum | cut -d' ' -f1)"

state "$OP_COMMENT" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T"
check "operator comment after start: exit 7" 7 "$RC"
contains "names the comment id and author" "$OUT" "comment 4242 by the-operator"
check "operator comment: nothing posted" "" "$POSTED"

state "$OP_COMMENT" loom:review-requested loom:reviewing
pv 12614 changes-requested "$HEAD" --body "Changes requested: see the spec." --review-started "$PAST_T"
check "changes-requested is never refused by it" 0 "$RC"

# #13134: --acknowledged-comment is forwarded and excuses only the listed id.
state "$OP_COMMENT" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --acknowledged-comment 4242
check "acknowledged comment id: exit 0" 0 "$RC"
check "acknowledged comment id: posted" 12614 "$POSTED"
state "$OP_COMMENT" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --acknowledged-comment 9999
check "acknowledging a different id still refuses: exit 7" 7 "$RC"
contains "refusal names the remedy flag" "$OUT" "--acknowledged-comment"
state "$OP_COMMENT" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --acknowledged-comment 4242 --issue-body-sha "50=$(printf %s 'stale body' | sha256sum | cut -d' ' -f1)"
check "acknowledged id never excuses a body-hash mismatch: exit 7" 7 "$RC"

# #12714: the start comes from the dispatch, so omitting or lying about the flag cannot hide a comment.
DISPATCH_T="$(($(date +%s) - 3600))"
state "$OP_COMMENT" loom:review-requested loom:reviewing
LOOM_SWEEP_ID="step-judge-1-$DISPATCH_T" pv 12614 approved "$HEAD" --body "Approved: covered by the new tests."
check "no --review-started, dispatch before the comment: exit 7" 7 "$RC"
contains "no flag: names the comment" "$OUT" "comment 4242 by the-operator"
state "$OP_COMMENT" loom:review-requested loom:reviewing
LOOM_SWEEP_ID="step-judge-1-$DISPATCH_T" pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
check "a late --review-started cannot hide the comment: exit 7" 7 "$RC"
state "[]" loom:review-requested loom:reviewing
OUT="$(env -u LOOM_SWEEP_ID "$POST_VERDICT" 12614 approved "$HEAD" --body "Approved: covered by the new tests." 2>&1)"; RC=$?
check "no resolvable start: exit 7" 7 "$RC"
contains "no resolvable start: says so" "$OUT" "no review start time"

state "[]" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "50=$OLD_HASH"
check "issue body unchanged: exit 0" 0 "$RC"
check "issue body unchanged: posted" 12614 "$POSTED"

# #13600: a hash of the raw `gh --jq .body` output (trailing newline kept) is accepted.
NL_HASH="$(printf '%s\n' 'the design as reviewed' | sha256sum | cut -d' ' -f1)"
state "[]" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "50=$NL_HASH"
check "trailing-newline body hash: exit 0" 0 "$RC"
check "trailing-newline body hash: posted" 12614 "$POSTED"

# #13992: a body that itself ends in a newline makes `gh api --jq .body |
# sha256sum` hash TWO trailing newlines; that form is accepted too.
echo '{"body":"the design as reviewed\n"}' > "$STUB_DIR/issue-50.json"
NL2_HASH="$(printf '%s\n\n' 'the design as reviewed' | sha256sum | cut -d' ' -f1)"
state "[]" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "50=$NL2_HASH"
check "double-newline body hash (body itself ends in newline): exit 0" 0 "$RC"
check "double-newline body hash: posted" 12614 "$POSTED"

echo '{"body":"rescoped to a daemon-only design"}' > "$STUB_DIR/issue-50.json"
state "[]" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "50=$OLD_HASH"
check "issue body rescoped: exit 7" 7 "$RC"
contains "names the issue" "$OUT" "issue #50's body changed"
contains "refusal says what was hashed" "$OUT" "trailing newlines trimmed"
contains "refusal shows the recipe" "$OUT" "sha256sum"
check "issue body rescoped: nothing posted" "" "$POSTED"

echo '{"body":"the design as reviewed"}' > "$STUB_DIR/issue-50.json"
cat > "$STUB_DIR/edits.json" <<EDITS
{"data":{"repository":{"issueOrPullRequest":{"userContentEdits":{"nodes":[{"editedAt":"$NOW_T","editor":{"login":"the-operator","__typename":"User"}}]}}}}}
EDITS
state "[]" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T"
check "human body edit after start (PR body links Closes #50): exit 7" 7 "$RC"
contains "names the edit" "$OUT" "issue #50's body was edited by the-operator"
rm -f "$STUB_DIR/edits.json"

touch "$STUB_DIR/issue-50-read-fail"
state "[]" loom:review-requested loom:reviewing
pv 12614 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "50=$OLD_HASH"
check "unreadable PR/issue state fails closed: exit 7" 7 "$RC"
rm -f "$STUB_DIR/issue-50-read-fail"

echo "== #16539: a linked issue in ANOTHER repository is checked there =="
# The PR links owner/upstream#42. The consumer's issue 42 has a different body,
# so its hash identifies a read from the wrong repository.
FOREIGN_BODY="the design as tracked upstream"
FOREIGN_HASH="$(printf %s "$FOREIGN_BODY" | sha256sum | cut -d' ' -f1)"
LOCAL_BODY="the consumer's own design"
LOCAL_HASH="$(printf %s "$LOCAL_BODY" | sha256sum | cut -d' ' -f1)"
printf '{"body":"%s"}' "$FOREIGN_BODY" > "$STUB_DIR/foreign-issue-42.json"
printf '{"body":"%s"}' "$LOCAL_BODY" > "$STUB_DIR/issue-42.json"
reads() { grep -cxF "$1" "$STUB_DIR/rest.log" 2>/dev/null || true; }
edits_for() { grep -cxF "$1" "$STUB_DIR/edits-queries.log" 2>/dev/null || true; }

jq -Rs '{body: .}' > "$STUB_DIR/issue-16539.json" <<'PR_BODY'
Tracked as owner/upstream#42 (child of owner/upstream#7)

Example: `Part of owner/upstream#8` beside the real Part of owner/upstream#42.

~~~text
Closes owner/upstream#9
~~~

Part of owner/-repo#42
PR_BODY
state "[]" loom:review-requested loom:reviewing
pv 16539 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T"
check "foreign-only link, no hash: exit 0" 0 "$RC"
check "foreign-only link: posted" 16539 "$POSTED"
check "foreign body read through its own REST path" 1 "$(reads "repos/owner/upstream/issues/42")"
check "foreign comments read through its own REST path" 1 "$(reads "repos/owner/upstream/issues/42/comments")"
check "foreign edits asked for its own owner, repository and number" 1 "$(edits_for "owner/upstream#42")"
check "the consumer's own issue 42 is not read for a foreign-only link" 0 "$(reads "repos/owner/repo/issues/42")"
check "an incidental 'Tracked as' / 'child of' mention is not a link" 0 "$(edits_for "owner/upstream#7")"
check "nothing is read upstream for the incidental mention" 0 "$(reads "repos/owner/upstream/issues/7")"
check "inline example causes no issue read" 0 "$(reads "repos/owner/upstream/issues/8")"
check "fenced example causes no issue read" 0 "$(reads "repos/owner/upstream/issues/9")"
check "link with malformed slug causes no issue read" 0 "$(reads "repos/owner/-repo/issues/42")"

cp "$STUB_DIR/issue-16539.json" "$STUB_DIR/issue-16540.json"
state "[]" loom:review-requested loom:reviewing
pv 16540 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "owner/upstream#42=$FOREIGN_HASH"
check "foreign link with its matching qualified hash: exit 0" 0 "$RC"
check "foreign link with its matching qualified hash: posted" 16540 "$POSTED"
check "a link and a flag for the same foreign issue read it once" 1 "$(reads "repos/owner/upstream/issues/42")"
check "a link and a flag for the same foreign issue ask for its edits once" 1 "$(edits_for "owner/upstream#42")"
check "no local issue read for a qualified flag" 0 "$(reads "repos/owner/repo/issues/42")"

echo '{"body":"Closes #42\nPart of owner/upstream#42"}' > "$STUB_DIR/issue-16541.json"
state "[]" loom:review-requested loom:reviewing
pv 16541 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "42=$LOCAL_HASH" --issue-body-sha "owner/upstream#42=$FOREIGN_HASH"
check "a PR linking local and foreign issue 42 checks both: exit 0" 0 "$RC"
check "local and foreign issue 42: posted" 16541 "$POSTED"
check "local issue 42 read in the consumer" 1 "$(reads "repos/owner/repo/issues/42")"
check "foreign issue 42 read upstream" 1 "$(reads "repos/owner/upstream/issues/42")"
check "local edits asked of the consumer" 1 "$(edits_for "owner/repo#42")"
check "foreign edits asked upstream" 1 "$(edits_for "owner/upstream#42")"
check "the bare hash was matched against the consumer's body, the qualified one upstream" 0 "$RC"

state "[]" loom:review-requested loom:reviewing
pv 16542 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "42=$FOREIGN_HASH"
check "the foreign body's hash under the bare key does not match the consumer's issue 42: exit 7" 7 "$RC"
contains "names the local issue by its bare number" "$OUT" "issue #42's body changed"
contains "the local recipe names the consumer's placeholder repository" "$OUT" "api repos/OWNER/REPO/issues/42 --jq .body"
lacks "the local recipe does not name upstream" "$OUT" "repos/owner/upstream/issues/42"
check "nothing posted for the mismatched local hash" "" "$POSTED"

state "[]" loom:review-requested loom:reviewing
pv 16543 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "owner/upstream#42=$LOCAL_HASH"
check "the consumer body's hash under the qualified key does not match upstream: exit 7" 7 "$RC"
contains "names the foreign issue by repository and number" "$OUT" "issue owner/upstream#42's body changed"
contains "the foreign recipe names upstream's repository" "$OUT" "api repos/owner/upstream/issues/42 --jq .body"
lacks "the foreign refusal is not about the local issue" "$OUT" "issue #42"
check "nothing posted for the mismatched foreign hash" "" "$POSTED"

echo '{"body":"No linked issue here; the work is tracked elsewhere."}' > "$STUB_DIR/issue-16544.json"
state "[]" loom:review-requested loom:reviewing
pv 16544 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "owner/upstream#42=$FOREIGN_HASH"
check "a hash-only qualified reference still reads the foreign issue: exit 0" 0 "$RC"
check "hash-only qualified reference: posted" 16544 "$POSTED"
check "hash-only qualified reference read upstream's body" 1 "$(reads "repos/owner/upstream/issues/42")"
check "hash-only qualified reference read upstream's comments" 1 "$(reads "repos/owner/upstream/issues/42/comments")"

for bad in "-owner/repo#42=$FOREIGN_HASH" "owner/..#42=$FOREIGN_HASH" "owner#42=$FOREIGN_HASH" "owner/example-org/tool#42=$FOREIGN_HASH" "owner/upstream#x=$FOREIGN_HASH" "owner/upstream#42"; do
  state "[]" loom:review-requested loom:reviewing
  pv 16545 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "$bad"
  check "malformed qualified key '$bad': exit 7" 7 "$RC"
  contains "malformed qualified key '$bad': names both accepted forms" "$OUT" "must be N=HASH or OWNER/REPO#N=HASH"
  check "malformed qualified key '$bad': nothing posted" "" "$POSTED"
  lacks "malformed qualified key '$bad': no linked issue read" "$(cat "$STUB_DIR/rest.log" 2>/dev/null)" "/issues/42"
  check "malformed qualified key '$bad': no issue edit query" "" "$(cat "$STUB_DIR/edits-queries.log" 2>/dev/null)"
done

# Bare keys keep their local meaning: the consumer's issue 42, nothing upstream.
echo '{"body":"Closes #42"}' > "$STUB_DIR/issue-16546.json"
for key in "42=$LOCAL_HASH" "#42=$LOCAL_HASH"; do
  state "[]" loom:review-requested loom:reviewing
  pv 16546 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --issue-body-sha "$key"
  check "bare key '$key' keeps its local meaning: exit 0" 0 "$RC"
  check "bare key '$key': read the consumer's issue 42" 1 "$(reads "repos/owner/repo/issues/42")"
  check "bare key '$key': nothing read upstream" 0 "$(reads "repos/owner/upstream/issues/42")"
done

# The refusal cases, each on the foreign fixture alone.
echo '{"body":"Part of owner/upstream#42"}' > "$STUB_DIR/issue-16547.json"
mv "$STUB_DIR/foreign-issue-42.json" "$STUB_DIR/foreign-issue-42.saved"
state "[]" loom:review-requested loom:reviewing
pv 16547 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T"
check "a foreign issue that does not exist: exit 7" 7 "$RC"
contains "a missing foreign issue is named by repository and number" "$OUT" "issue owner/upstream#42's body, edit history or comments could not be read"
check "nothing posted for a missing foreign issue" "" "$POSTED"
mv "$STUB_DIR/foreign-issue-42.saved" "$STUB_DIR/foreign-issue-42.json"

state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/foreign-comments-read-fail"
pv 16547 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T"
rm -f "$STUB_DIR/foreign-comments-read-fail"
check "unreadable foreign comments: exit 7" 7 "$RC"
contains "unreadable foreign comments name the foreign issue" "$OUT" "issue owner/upstream#42's body, edit history or comments could not be read"

state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/foreign-edits-read-fail"
pv 16547 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T"
rm -f "$STUB_DIR/foreign-edits-read-fail"
check "unreadable foreign edit history: exit 7" 7 "$RC"
contains "unreadable foreign edit history names the foreign issue" "$OUT" "issue owner/upstream#42's body, edit history or comments could not be read"
check "nothing posted for an unreadable foreign edit history" "" "$POSTED"

cat > "$STUB_DIR/foreign-edits.json" <<EDITS
{"data":{"repository":{"issueOrPullRequest":{"userContentEdits":{"nodes":[{"editedAt":"$NOW_T","editor":{"login":"the-operator","__typename":"User"}}]}}}}}
EDITS
state "[]" loom:review-requested loom:reviewing
pv 16547 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T"
check "a human edit of the foreign body after the start: exit 7" 7 "$RC"
contains "names the foreign edit" "$OUT" "issue owner/upstream#42's body was edited by the-operator"
rm -f "$STUB_DIR/foreign-edits.json"

jq -n --arg t "$NOW_T" '[{id: 4343, body: "rescoped upstream: review against the new body", created_at: $t, html_url: "https://example/upstream/c/4343", user: {login: "the-operator", type: "User"}, author_association: "OWNER"}]' > "$STUB_DIR/foreign-comments.json"
state "[]" loom:review-requested loom:reviewing
pv 16547 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T"
check "an unacknowledged trusted human comment on the foreign issue: exit 7" 7 "$RC"
contains "names the foreign comment" "$OUT" "a human comment landed on issue owner/upstream#42 after this review started"
contains "names the foreign comment id and author" "$OUT" "comment 4343 by the-operator"
check "nothing posted over an unacknowledged foreign comment" "" "$POSTED"
state "[]" loom:review-requested loom:reviewing
pv 16547 approved "$HEAD" --body "Approved: covered by the new tests." --review-started "$PAST_T" --acknowledged-comment 4343
check "the same foreign comment acknowledged: exit 0" 0 "$RC"
check "the acknowledged foreign comment lets the approval post" 16547 "$POSTED"
rm -f "$STUB_DIR/foreign-comments.json"
rm -f "$STUB_DIR"/issue-16539.json "$STUB_DIR"/issue-1654[0-7].json "$STUB_DIR/issue-42.json" "$STUB_DIR/foreign-issue-42.json"

echo "== a non-timeout UNKNOWN review-feedback state is refused even with --reviews-reconciled (#15781) =="
# The T5 shape of test-review-feedback-reconciliation.sh: BOTH formal-review
# transports fail (REST, then the #15009 GraphQL fallback), so nothing was read
# and the gate answers a plain UNKNOWN with REVIEW_FEEDBACK_TIMED_OUT=0. No
# finding exists, so the id-citation check has nothing to demand; before #15781
# that let any 40+ character --reviews-reconciled text carry an approval over a
# review state nobody read.
RECONCILED_TEXT="The review feedback was addressed in an earlier push; nothing outstanding remains to fix."
state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/rev-fail"
pv 15781 approved "$HEAD" --body "Approved: covered by the new tests." --reviews-reconciled "$RECONCILED_TEXT"
rm -f "$STUB_DIR/rev-fail"
check "exit 3" 3 "$RC"
contains "the gate reported UNKNOWN" "$OUT" "REVIEW_FEEDBACK_STATE=UNKNOWN"
contains "not a timeout" "$OUT" "REVIEW_FEEDBACK_TIMED_OUT=0"
contains "refusal names the UNKNOWN state" "$OUT" "gate state is UNKNOWN"
contains "refusal says it is not dispositionable" "$OUT" "--reviews-reconciled cannot disposition"
contains "refusal says to retry or park" "$OUT" "park the PR"
check "not the timeout wording" "" "$(grep -o "TIMED OUT" <<<"$OUT" || true)"
check "nothing posted" "" "$POSTED"
contains "claim labels kept" "$LABELS" "loom:review-requested"

# Without the text the same refusal stands, and it no longer offers the text as
# the way past an unread state.
state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/rev-fail"
pv 15782 approved "$HEAD" --body "Approved: covered by the new tests."
rm -f "$STUB_DIR/rev-fail"
check "no text: exit 3" 3 "$RC"
contains "no text: still not dispositionable" "$OUT" "--reviews-reconciled cannot disposition"
check "no text: nothing posted" "" "$POSTED"
contains "no text: claim labels kept" "$LABELS" "loom:review-requested"

echo "== an exit code that disagrees with the gate's printed state is an UNKNOWN too (#15781) =="
# The exit code is authoritative and the printed state a cross-check; when the
# two disagree post-verdict.sh derives UNKNOWN itself. No real gate emits the
# mismatch, so an isolated copy of the script runs against a gate that prints
# CLEAR and exits 12.
ISOLATED="$STUB_DIR/isolated"
mkdir -p "$ISOLATED"
cp "$POST_VERDICT" "$ISOLATED/post-verdict.sh"
cp -R "$SCRIPTS_DIR/lib" "$ISOLATED/lib"
cat > "$ISOLATED/check-review-feedback.sh" <<'MISMATCH'
#!/usr/bin/env bash
# A mangled gate answer: exit 12 (UNKNOWN) under a printed CLEAR state.
echo "REVIEW_FEEDBACK_STATE=CLEAR"
echo "REVIEW_FEEDBACK_TIMED_OUT=0"
exit 12
MISMATCH
chmod +x "$ISOLATED/check-review-feedback.sh"
state "[]" loom:review-requested loom:reviewing
OUT="$("$ISOLATED/post-verdict.sh" 15783 approved "$HEAD" --body "Approved: covered by the new tests." --reviews-reconciled "$RECONCILED_TEXT" 2>&1)"; RC=$?
check "exit 3" 3 "$RC"
contains "refusal names the UNKNOWN state" "$OUT" "gate state is UNKNOWN"
contains "refusal says it is not dispositionable" "$OUT" "--reviews-reconciled cannot disposition"
check "nothing posted" "" "$(cat "$STUB_DIR/posted.log" 2>/dev/null)"
contains "claim labels kept" "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")" "loom:review-requested"
echo "== #15992: a posted verdict the re-read does not list yet is never posted again =="
# The reconcile's read SUCCEEDED and did not list the comment it just posted (the forge's
# read-after-write lag, PR #14046). The comment IS on the forge, so the old advice — re-run
# this command — is exactly wrong: the re-run's dedupe read is as blind and posts a duplicate.
NOT_VISIBLE="1 LOOM-VERDICT-RECONCILE UNREAD OWN-NOT-VISIBLE nonce=abc the verdict comment was posted but is not yet visible in a re-read that succeeded"
state "[]" loom:review-requested loom:reviewing
echo "$NOT_VISIBLE" > "$STUB_DIR/reconcile-answer"
pv 15992 approved "$HEAD" --body "Approved: covered by the new tests."
check "approval: exit 8, not live" 8 "$RC"
check "approval: the verdict comment was posted exactly once" 15992 "$POSTED"
check "approval: no loom:pr, queue labels untouched" "loom:review-requested loom:reviewing " "$LABELS"
NONCE="$(jq -r '.[-1].body' "$STUB_DIR/comments.json" | grep -o 'loom:verdict-nonce=[0-9-]*' | cut -d= -f2)"
contains "says the comment IS posted, naming its nonce" "$OUT" "approved verdict on PR #15992 IS POSTED (comment nonce $NONCE)"
contains "echoes the verb's own answer" "$OUT" "OWN-NOT-VISIBLE nonce=abc"
contains "forbids posting it again" "$OUT" "do NOT post it again"
contains "says the approval is not live" "$OUT" "The approval is NOT live (no loom:pr applied). Do NOT re-run this command now"
contains "says why a re-run is wrong" "$OUT" "inside the lag its dedupe read is just as blind and would post a duplicate verdict comment"
contains "says how long to wait" "$OUT" "Wait ~2 min"
contains "gives the reconcile to run, with the gate's counts and the nonce" "$OUT" "loom-daemon forge verdict-reconcile 15992 --repo owner/repo --verdict approved --sha $HEAD --seen-opposite 0 --seen-same-max-id 0 --nonce $NONCE &&"
contains "gives the labels to run only after it" "$OUT" "loom-daemon forge verdict-labels 15992 --repo owner/repo --verdict approved"
lacks "no longer prescribes a re-run" "$OUT" "Re-run this command"
check "the reconcile ran once" 1 "$(cat "$STUB_DIR/reconcile-calls")"

echo "== #15992: the same lag after the label write withdraws loom:pr and still forbids a re-run =="
state "[]" loom:review-requested loom:reviewing
echo "0 LOOM-VERDICT-RECONCILE STABLE" > "$STUB_DIR/reconcile-answer"
echo "$NOT_VISIBLE" > "$STUB_DIR/reconcile-answer.2"   # the post-label re-read is the blind one
pv 15993 approved "$HEAD" --body "Approved: covered by the new tests."
check "post-label: exit 8" 8 "$RC"
check "post-label: the verdict comment was posted exactly once" 15993 "$POSTED"
contains "post-label: says the comment IS posted" "$OUT" "approved verdict on PR #15993 IS POSTED"
contains "post-label: announces the withdrawal and forbids the re-run" "$OUT" "loom:pr was withdrawn; the approval is NOT live. Do NOT re-run this command now"
contains "post-label: gives the reconcile to run" "$OUT" "forge verdict-reconcile 15993 --repo owner/repo --verdict approved"
check "post-label: review requeued after withdrawal" "loom:review-requested " "$LABELS"
lacks "post-label: no re-run advice" "$OUT" "Re-run this command"

echo "== #15992: a changes-requested the re-read does not list yet still gets its (safe) label =="
state "[]" loom:pr loom:reviewing loom:review-requested
echo "$NOT_VISIBLE" > "$STUB_DIR/reconcile-answer"
pv 15994 changes-requested "$HEAD" --body "Please fix the failing unit test."
check "changes-requested: exit 0" 0 "$RC"
check "changes-requested: posted exactly once" 15994 "$POSTED"
contains "changes-requested: says the comment IS posted" "$OUT" "changes-requested verdict on PR #15994 IS POSTED"
check "changes-requested: its label, the safe side" "loom:changes-requested " "$LABELS"
lacks "changes-requested: no re-run advice" "$OUT" "Re-run this command"

echo "== #15992 end to end: a comment the first re-read after the post does not list is waited for, never re-posted =="
# The stub gh accepts the post but leaves it out of the very next listing. The REAL
# verdict-reconcile re-reads after one backoff (20 s), lists it, and the approval goes live
# in this one invocation — where the old verb answered UNREAD at once and the Judge re-ran.
state "[]" loom:review-requested loom:reviewing
touch "$STUB_DIR/comments-lag"
pv 15996 approved "$HEAD" --body "Approved: covered by the new tests."
check "the post was made lagging" 1 "$(cat "$STUB_DIR/lagged-id")"
check "the lag covered exactly the first re-read" yes "$([[ ! -f "$STUB_DIR/lag-one-read" ]] && echo yes)"
check "exit 0: the approval went live once the comment was listed" 0 "$RC"
check "posted exactly once" 15996 "$POSTED"
check "loom:pr only" "loom:pr " "$LABELS"
lacks "nothing to repair" "$OUT" "IS POSTED"
# #16004: the REAL verb answers that waited-out lag as `STABLE listed-after=2` (a
# suffix the STABLE arm still matches), and the script records the lag on stderr.
contains "records the lag the real verb waited out, naming the read" "$OUT" "approved verdict comment on PR #15996 was listed only on read 2 of the post-write reconcile (read-after-write lag on the forge, #16004)"
check "exactly one lag line: the post-label re-read listed it at once" 1 "$(grep -c 'was listed only on read' <<<"$OUT")"

# #16709 round 2: an approval counts only when the Judge step lease the daemon
# pre-claimed (App-authored, `step=judge runtime=R`) names its session.
JUDGE_A="step-judge-16709-$(date +%s)"
JUDGE_B="step-judge-16709-$(( $(date +%s) + 1 ))"
JUDGE_C="step-judge-16709-$(( $(date +%s) + 3 ))"
proof() { PROOF="$("$LOOM_DAEMON_BIN" forge verdict-proof 16709 --repo owner/repo --sha "${1:-$HEAD}" 2>&1)"; PRC=$?; }

echo "== #16709: one shell forging a second runtime stays INCOMPLETE =="
state "$(jq -n --argjson a "$(lease_rec 1 "$JUDGE_A" claude)" '[$a]')" loom:review-requested loom:reviewing
LOOM_RUNTIME=claude LOOM_SWEEP_ID="$JUDGE_A" pv 16709 approved "$HEAD" --body "Approved: covered by the new tests."
check "dispatched approval: exit 0" 0 "$RC"
rm -f "$STUB_DIR/posted.log"
printf 'loom:review-requested\nloom:reviewing\n' > "$STUB_DIR/labels.txt"
# The same process re-runs the writer under an invented runtime and session.
LOOM_RUNTIME=codex LOOM_SWEEP_ID="$JUDGE_B" pv 16709 approved "$HEAD" --body "Approved again, claiming another runtime."
check "env override: the gate still posts it" 16709 "$POSTED"
proof
check "env override: proof stays exit 10" 10 "$PRC"
contains "env override: one runtime short" "$PROOF" "runtimes=claude awaiting-second-runtime"
contains "env override: the invented session is named unbound" "$PROOF" "no matching daemon dispatch record count for nothing: $JUDGE_B"
# A raw comment fabricating the daemon's record from the shared human login.
jq --argjson f "$(lease_rec 99 "$JUDGE_B" codex a-judge User)" '. + [$f]' "$STUB_DIR/comments.json" > "$STUB_DIR/c.tmp" && mv "$STUB_DIR/c.tmp" "$STUB_DIR/comments.json"
proof
check "hand-written record: proof stays exit 10" 10 "$PRC"

echo "== #16709: a verdict records the runtime and session that rendered it =="
state "$(jq -n --argjson a "$(lease_rec 1 "$JUDGE_A" claude)" --argjson b "$(lease_rec 2 "$JUDGE_B" codex)" '[$a, $b]')" loom:review-requested loom:reviewing
LOOM_RUNTIME=claude LOOM_SWEEP_ID="$JUDGE_A" pv 16709 approved "$HEAD" --body "Approved: covered by the new tests."
check "first approval: exit 0" 0 "$RC"
contains "the runtime line names runtime and session" "$(jq -r '.[-1].body' "$STUB_DIR/comments.json")" "<!-- loom:verdict-runtime runtime=claude session=$JUDGE_A -->"
contains "the verdict marker is unchanged" "$(jq -r '.[-1].body' "$STUB_DIR/comments.json")" "<!-- loom:verdict-sha sha=$HEAD verdict=approved -->"
proof
check "one approval: proof exit 10" 10 "$PRC"
contains "one approval: waits for a second runtime" "$PROOF" "INCOMPLETE repo=owner/repo pr=16709 head=$HEAD runtimes=claude awaiting-second-runtime"

echo "== #16709: a same-runtime repeat is still deduped and proves nothing more =="
rm -f "$STUB_DIR/posted.log"
printf 'loom:review-requested\nloom:reviewing\n' > "$STUB_DIR/labels.txt"
LOOM_RUNTIME=claude LOOM_SWEEP_ID="$JUDGE_C" pv 16709 approved "$HEAD" --body "Approved again on the same runtime."
check "same runtime: exit 0" 0 "$RC"
check "same runtime: no second comment" "" "$POSTED"
contains "same runtime: says why" "$OUT" "not posting a duplicate"
printf 'loom:pr\n' > "$STUB_DIR/labels.txt"
proof
check "same runtime: proof still exit 10" 10 "$PRC"

echo "== #16709: the second review starts from the first approval's labels =="
WAITING="$(jq --arg sha "$HEAD" '. + [{
  id: 4, author_association: "MEMBER",
  body: "<!-- champion:merge-risk-hold -->\n<!-- champion:hold-state head=\($sha) -->\n<!-- champion:protected-merge state=waiting head=\($sha) -->"
}]' "$STUB_DIR/comments.json")"
ATTENDED="$(jq --arg sha "$HEAD" '. + [{
  id: 5, author_association: "MEMBER", user: {login: "attended-judge", type: "User"},
  created_at: (now - 60 | todateiso8601),
  body: "<!-- loom:verdict-runtime runtime=codex session=attended-session -->\n<!-- loom:verdict-sha sha=\($sha) verdict=approved -->"
}]' <<<"$WAITING")"
for writer in daemon unfenced-daemon; do
  state "$WAITING" loom:pr loom:blocked loom:reviewing
  touch "$STUB_DIR/labels-post-fail"
  echo "0 LOOM-VERDICT-RECONCILE STABLE" > "$STUB_DIR/reconcile-answer"
  echo "1 LOOM-VERDICT-RECONCILE UNREAD" > "$STUB_DIR/reconcile-answer.2"
  LOOM_DAEMON_BIN="$STUB_DIR/$writer" LOOM_RUNTIME=codex LOOM_SWEEP_ID="$JUDGE_B" pv 16709 approved "$HEAD" --body "Independent second review on the protected head."
  check "$writer: definitive label denial exits 8" 8 "$RC"
  check "$writer: a denied add needs no post-label arbitration" 1 "$(cat "$STUB_DIR/reconcile-calls")"
  check "$writer: first Judge approval and hold survive" "loom:pr loom:blocked loom:reviewing " "$LABELS"
  proof
  check "$writer: a denied second approval supplies no proof" 10 "$PRC"
  contains "$writer: the first approval still stands" "$PROOF" "runtimes=claude awaiting-second-runtime"
  if [[ -n "${LOOM_TEST_COMPAT_DAEMON_BIN:-}" ]]; then
    LOOM_DAEMON_BIN="$LOOM_TEST_COMPAT_DAEMON_BIN" proof
    check "$writer: the released proof reader also excludes the pending approval" 10 "$PRC"
  fi
done
state "$WAITING" loom:pr loom:blocked loom:reviewing
LOOM_DAEMON_BIN="$STUB_DIR/unfenced-daemon" LOOM_RUNTIME=codex LOOM_SWEEP_ID="$JUDGE_B" pv 16709 approved "$HEAD" --body "Independent second review on the protected head."
check "compatibility writer publishes a successful second approval" 0 "$RC"
proof
check "the proof counts a published compatibility approval" 0 "$PRC"
contains "the published approval counts the original dispatch" "$PROOF" "codex:$JUDGE_B@5"
state "$WAITING" loom:pr loom:blocked loom:reviewing
touch "$STUB_DIR/lose-queue-add-once" "$STUB_DIR/lose-approval-delete-once"
echo "0 LOOM-VERDICT-RECONCILE STABLE" > "$STUB_DIR/reconcile-answer"
echo "1 LOOM-VERDICT-RECONCILE UNREAD" > "$STUB_DIR/reconcile-answer.2"
LOOM_RUNTIME=codex LOOM_SWEEP_ID="$JUDGE_B" pv 16709 approved "$HEAD" --body "Independent second review on the protected head."
check "unconfirmed second approval exits 8" 8 "$RC"
check "the first queue restoration was lost" yes "$(test -f "$STUB_DIR/queue-add-dropped" && echo yes)"
check "the first withdrawal DELETE was lost" yes "$(test -f "$STUB_DIR/approval-delete-dropped" && echo yes)"
check "withdrawal leaves a Judge queue beside the hold" "loom:blocked loom:review-requested " "$LABELS"
proof
check "Champion cannot count a withdrawn second approval" 10 "$PRC"

state "$WAITING" loom:pr loom:blocked loom:reviewing
touch "$STUB_DIR/lose-all-queue-adds"
echo "0 LOOM-VERDICT-RECONCILE STABLE" > "$STUB_DIR/reconcile-answer"
echo "1 LOOM-VERDICT-RECONCILE UNREAD" > "$STUB_DIR/reconcile-answer.2"
LOOM_RUNTIME=codex LOOM_SWEEP_ID="$JUDGE_B" pv 16709 approved "$HEAD" --body "Independent second review on the protected head."
check "lost queue additions fail the writer" 8 "$RC"
contains "the writer reports the unconfirmed withdrawal" "$OUT" "could NOT be withdrawn with a verified review queue"
check "the writer keeps the first approval when all queue additions are lost" "loom:pr loom:blocked " "$LABELS"
proof
check "Champion still needs a successful second approval" 10 "$PRC"
contains "only the first review counts" "$PROOF" "runtimes=claude awaiting-second-runtime"
rm "$STUB_DIR/lose-all-queue-adds"

for writer in daemon unfenced-daemon; do
  state "$WAITING" loom:pr loom:blocked loom:reviewing
  touch "$STUB_DIR/lose-approval-confirmation"
  LOOM_DAEMON_BIN="$STUB_DIR/$writer" LOOM_RUNTIME=codex LOOM_SWEEP_ID="$JUDGE_B" pv 16709 approved "$HEAD" --body "Independent second review on the protected head."
  check "$writer: an acknowledged but unconfirmed comment update fails the writer" 8 "$RC"
  contains "$writer: the writer names the unconfirmed update" "$OUT" "could not verify the approval comment update"
  check "$writer: the PR returns to review beside the hold" "loom:blocked loom:review-requested " "$LABELS"
  proof
  check "$writer: Champion cannot use the pending runtime after a lost update" 10 "$PRC"
  rm "$STUB_DIR/lose-approval-confirmation"
done
# A second Judge checked out HEAD, then someone pushed MOVED. Try the stale
# rejection and run each profile's documented label edit as the owning Judge.
for profile in judge.md minimal/judge.md; do
  state "$WAITING" loom:pr loom:blocked loom:reviewing
  printf %s "$MOVED" > "$STUB_DIR/cur-sha"
  "$POST_VERDICT" 16709 changes-requested "$HEAD" --body "Found a defect on the old head." > "$STUB_DIR/verdict.out" 2>&1
  check "$profile: stale rejection refused" 5 "$?"
  check "$profile: previous verdict and hold intact" "$WAITING" "$(cat "$STUB_DIR/comments.json")"
  check "$profile: no verdict labels applied" "loom:pr loom:blocked loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

  # Extract the edit arguments from the mismatch branch without evaluating prose.
  branch=$(grep -F 'On any head mismatch' "$SCRIPTS_DIR/../roles/$profile")
  contains "$profile: release after the owned edit" "$branch" 'while owned, then release'
  contains "$profile: moved head outcome" "$branch" '`refused` / `head_moved`'
  edit=$(sed -nE 's/.*`gh pr edit <PR> ([^`]+)`.*/\1/p' <<<"$branch")
  read -r -a edit_args <<< "$edit"
  gh pr edit 16709 "${edit_args[@]}"
  check "$profile: only the claim label was removed" "loom:pr loom:blocked " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
done

# Both callers pass the pre-post check. The first writes its rejection at HEAD;
# the duplicate reuses its existing approval. Neither may relabel MOVED.
state "$WAITING" loom:pr loom:blocked loom:reviewing
printf %s "$MOVED" > "$STUB_DIR/push-on-reconcile"
LOOM_RUNTIME=codex LOOM_SWEEP_ID="$JUDGE_B" pv 16709 changes-requested "$HEAD" --body "Found a defect on the reviewed head."
check "push during rejection reconciliation: label transition refused" 8 "$RC"
check "the protected verdict and hold survive" "loom:pr loom:blocked loom:reviewing " "$LABELS"
check "the posted rejection names only the reviewed head" "$HEAD" "$(jq -r '.[-1].body | capture("verdict-sha sha=(?<sha>[0-9a-f]+) verdict=changes-requested").sha' "$STUB_DIR/comments.json")"

state "$WAITING" loom:review-requested loom:reviewing
printf %s "$MOVED" > "$STUB_DIR/push-on-reconcile"
LOOM_RUNTIME=claude LOOM_SWEEP_ID="$JUDGE_C" pv 16709 approved "$HEAD" --body "Duplicate review of the previous head."
check "push during duplicate reconciliation: label transition refused" 8 "$RC"
check "the new head stays queued" "loom:review-requested loom:reviewing " "$LABELS"
check "the duplicate posted no comment" "" "$POSTED"

# A delayed manual repair cannot bypass the guard by omitting the reviewed SHA.
"$LOOM_DAEMON_BIN" forge verdict-labels 16709 --repo owner/repo --verdict approved > "$STUB_DIR/repair.out" 2>&1
check "unqualified repair refused" 2 "$?"
"$LOOM_DAEMON_BIN" forge verdict-labels 16709 --repo owner/repo --verdict approved --expected-head-sha "$HEAD" --repair > "$STUB_DIR/repair.out" 2>&1
check "repair at the old head refused" 1 "$?"
check "repair preserves the new head's queue" "loom:review-requested loom:reviewing " "$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"

for scenario in no-rival attended-approval concurrent-approval; do
  fixture="$WAITING"; approval_id=5
  if [[ "$scenario" == attended-approval ]]; then
    fixture="$ATTENDED"; approval_id=6
  fi
  state "$fixture" loom:pr loom:blocked loom:reviewing
  if [[ "$scenario" == concurrent-approval ]]; then
    printf approved > "$STUB_DIR/rival-verdict"
    approval_id=6
  fi
  LOOM_RUNTIME=codex LOOM_SWEEP_ID="$JUDGE_B" pv 16709 approved "$HEAD" --body "Approved: an independent second review."
  check "$scenario: verdict exit 0" 0 "$RC"
  check "$scenario: dispatched approval posted" 16709 "$POSTED"
  check "$scenario: protected labels stand" "loom:pr loom:blocked " "$LABELS"
  proof
  check "$scenario: proof exit 0" 0 "$PRC"
  contains "$scenario: both runtimes counted" "$PROOF" "COMPLETE repo=owner/repo pr=16709 head=$HEAD runtimes=claude,codex"
  contains "$scenario: proof names both dispatches" "$PROOF" "claude:$JUDGE_A@3,codex:$JUDGE_B@$approval_id"
done
# A different runtime on the newest comment does not create work after the
# counted approvals complete the proof.
COMPLETED="$(jq --arg sha "$HEAD" '. + [{
  id: 7, author_association: "MEMBER", user: {login: "attended-judge", type: "User"},
  created_at: (now - 60 | todateiso8601),
  body: "<!-- loom:verdict-runtime runtime=opencode session=attended-session -->\n<!-- loom:verdict-sha sha=\($sha) verdict=approved -->"
}]' "$STUB_DIR/comments.json")"
state "$COMPLETED" loom:pr loom:blocked loom:reviewing
LOOM_RUNTIME=codex LOOM_SWEEP_ID="$JUDGE_B" pv 16709 approved "$HEAD" --body "Approved again in the same dispatch."
check "counted runtime retry: verdict exit 0" 0 "$RC"
check "counted runtime retry: no new approval" "" "$POSTED"
proof
check "counted runtime retry: proof stays complete" 0 "$PRC"
# #16712's Champion seam: the same verb as `distinct-runtime-approvals <pr> --head S`, repo from the checkout.
"$LOOM_DAEMON_BIN" forge distinct-runtime-approvals 16709 --head "$HEAD" >/dev/null 2>&1
check "Champion seam: distinct-runtime-approvals exits 0" 0 "$?"
"$LOOM_DAEMON_BIN" forge distinct-runtime-approvals 16709 --head "$MOVED" >/dev/null 2>&1
check "Champion seam: another head is not proven" 10 "$?"
# An approval whose label transition did not hold (post-verdict exit 8) proves nothing.
printf 'loom:review-requested\n' > "$STUB_DIR/labels.txt"
proof
check "labels not approved: proof exit 10" 10 "$PRC"
contains "labels not approved: named" "$PROOF" "labels-not-approved"
printf 'loom:pr\n' > "$STUB_DIR/labels.txt"

echo "== #16709: a stale head leaves the proof incomplete =="
printf %s "$MOVED" > "$STUB_DIR/cur-sha"
proof "$HEAD"
check "moved head: proof exit 10" 10 "$PRC"
contains "moved head: named stale" "$PROOF" "stale-head"
printf %s "$HEAD" > "$STUB_DIR/cur-sha"

echo "== #16709: a superseding changes-requested voids the pair =="
LOOM_RUNTIME=opencode LOOM_SWEEP_ID="step-judge-16709-$(( $(date +%s) + 2 ))" pv 16709 changes-requested "$HEAD" --body "Please fix the failing unit test."
check "rejection: exit 0" 0 "$RC"
proof
check "superseded: proof exit 10" 10 "$PRC"
contains "superseded: named" "$PROOF" "superseded"

echo "== #16709: a legacy approval counts for nothing; an unset runtime is recorded unknown =="
state "$(jq -n --arg s "$HEAD" '[{id: 1, body: ("LGTM\n\n<!-- loom:verdict-sha sha=" + $s + " verdict=approved -->"), created_at: "2026-01-01T00:00:00Z", user: {login: "a-judge", type: "User"}, author_association: "MEMBER"}]')" loom:review-requested
env -u LOOM_RUNTIME LOOM_SWEEP_ID="$JUDGE_A" "$POST_VERDICT" 16710 approved "$HEAD" --body "Approved: covered by the new tests." >/dev/null 2>&1
contains "unset runtime: recorded unknown" "$(jq -r '.[-1].body' "$STUB_DIR/comments.json")" "<!-- loom:verdict-runtime runtime=unknown session=$JUDGE_A -->"
PROOF="$("$LOOM_DAEMON_BIN" forge verdict-proof 16710 --repo owner/repo 2>&1)"; PRC=$?
check "legacy + unknown: proof exit 10" 10 "$PRC"
contains "legacy + unknown: nothing attributed" "$PROOF" "no-attributed-approval"

echo "== #16709: a body carrying its own runtime line is refused =="
state "[]" loom:review-requested
LOOM_RUNTIME=codex pv 16711 approved "$HEAD" --body "Approved. <!-- loom:verdict-runtime runtime=codex session=x -->"
check "forged line: exit 2" 2 "$RC"
check "forged line: nothing posted" "" "$POSTED"

echo "== a hung review read refuses with distinct timeout wording (#13927) =="
# The gate's formal-reviews fetch wedges (never returns). The approval must be
# refused promptly with wording that names the TIMEOUT — distinct from a
# generic UNKNOWN — and --reviews-reconciled must not be offered as a way past
# it (nothing was read, so there is nothing to disposition).
state "[]" loom:review-requested loom:reviewing
printf %s "$HEAD" > "$STUB_DIR/cur-sha"
touch "$STUB_DIR/rev-hang"
set +e
OUT="$(LOOM_FORGE_REVIEW_READ_TIMEOUT=1 "$POST_VERDICT" 10578 approved "$HEAD" --body "Approved: covered by the new tests." 2>&1)"
RC=$?
set -e
rm -f "$STUB_DIR/rev-hang"
POSTED="$(cat "$STUB_DIR/posted.log" 2>/dev/null || true)"
LABELS="$(tr '\n' ' ' < "$STUB_DIR/labels.txt")"
check "exit 3" 3 "$RC"
contains "refusal names the timeout" "$OUT" "TIMED OUT"
contains "refusal says it is not dispositionable" "$OUT" "--reviews-reconciled cannot disposition"
check "nothing posted" "" "$POSTED"
contains "claim labels kept" "$LABELS" "loom:review-requested"

echo ""
echo "test-post-verdict-gate: $PASSED passed, $FAILED failed"
[[ "$FAILED" -eq 0 ]]
