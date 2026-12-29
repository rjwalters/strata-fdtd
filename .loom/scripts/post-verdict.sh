#!/usr/bin/env bash
# post-verdict.sh — post a Judge (or Judge-equivalent) verdict comment with
# its mandatory `loom:verdict-sha` marker appended by the script itself,
# rather than typed as prose (#6382).
#
# Why this exists: `verdict-staleness-guard.sh` (#5686) binds a review
# verdict to the tree it was rendered against via a
#
#     <!-- loom:verdict-sha sha=<head-sha> verdict=approved|changes-requested -->
#
# marker on the terminal verdict comment. Before this script, every
# verdict-posting call site in judge.md typed that marker as literal prose in
# a `gh pr comment --body "..."` heredoc — around twenty near-identical call
# sites (#6382's Curator count). judge.md itself records the failure mode
# (#6319): the marker was measured dropped on roughly one verdict in four,
# by the same identity, in the same session — a compliance rate, not a stale
# prompt. Per verdict-staleness-guard.sh's own contract a MISSING marker
# fails safe (UNVERIFIABLE, exit 11, verdict kept) — so a dropped marker does
# not fail loudly, it silently opts that PR out of staleness protection until
# a later anchor pass or a human notices.
#
# This script makes the marker part of the POSTING MECHANISM instead of the
# PROSE: the caller passes the verdict SHA as an argument, and the marker is
# appended unconditionally — there is no code path that posts a verdict
# comment without one.
#
# VERDICT GATE AND LABEL TRANSITION (#10581)
#
# Before posting, `loom-daemon forge verdict-gate` reads the PR's trusted
# comments and labels. An approval is REFUSED (exit 7, nothing posted) while
# `loom:ci-failure` is on the PR, when the newest verdict marker at this same
# head is changes-requested (unless --overrules-prior explains why each point
# no longer blocks), or when either read fails. A second verdict identical to
# one posted at the same head in the last 10 minutes (two concurrent Judges) is
# DEDUPED: no second comment, the labels are still applied. After posting,
# `loom-daemon forge verdict-labels` applies the base transition itself (approve:
# +loom:pr, -loom:changes-requested -loom:ci-failure -loom:reviewing
# -loom:review-requested; changes-requested: +loom:changes-requested, -loom:pr
# -loom:reviewing -loom:review-requested), verifies it, and on failure this
# script exits 8 with recovery instructions — a verdict comment never silently
# lacks its label (#10605). Companion labels a verdict ADDS (loom:ci-failure,
# loom:merge-conflict on a changes-requested) stay with the caller.
#
# READ-AFTER-WRITE LAG (#15992): right after the post, a re-read of the PR's
# comments can succeed and still not list the new comment. `verdict-reconcile`
# re-reads with a bounded backoff for it; if it is still not listed, this
# script exits 8 saying the verdict IS posted and naming the two verdict verbs
# to run a little later — never a re-run of this command, whose dedupe read
# would be just as blind and would post a duplicate verdict comment.
#
# RUNTIME RECORD (#16709): every verdict comment also carries
#
#     <!-- loom:verdict-runtime runtime=<LOOM_RUNTIME> session=<LOOM_SWEEP_ID> -->
#
# appended here beside the verdict marker (a separate line: the verdict
# marker's shape is matched byte-for-byte by its readers and stays unchanged).
# A value that is unset or not a plain token is written `unknown`. A body that
# already carries a runtime line is refused (exit 2): only this script writes
# it. `loom-daemon forge verdict-proof` reads these back to tell whether two
# different runtimes approved the same head (the protected-merge evidence of
# #16708). A same-head approval from a different, known runtime is not
# deduped as a repeat; the ordinary single-Judge path is otherwise unchanged.
#
# What this script deliberately does NOT do: decide FRESH/STALE/
# UNVERIFIABLE — that reasoning, and the marker FORMAT it depends on, stays
# single-sourced in verdict-staleness-guard.sh; this script's job is only to
# guarantee that whatever marker DOES get posted matches what that guard
# parses (pinned by test-post-verdict.sh, which checks byte-for-byte
# agreement with verdict-staleness-guard.sh's own MARKER_TEST/MARKER_CAPTURE
# regexes — see that script for why this must never become a second, silently
# diverging definition of the marker format).
#
# FORMAL-REVIEW RECONCILIATION GATE (#7647)
#
# Every `approved` verdict — from the full evaluation AND from every fast path
# (Docs-Only, conflict-only fast-track, minor-description-fix, trivial-fix),
# because they all post through this one script — first runs
# `check-review-feedback.sh`, which ingests the PR's formal reviews
# (`pulls/{n}/reviews`, fully paginated) and inline review threads
# (`pulls/{n}/comments` + GraphQL `reviewThreads`). If anything is outstanding,
# the approval comment is REFUSED (exit 3) unless the caller supplies
# `--reviews-reconciled TEXT` explaining which findings were fixed, superseded,
# or remain blocking. That text, and the gate's own counts, are appended to the
# posted comment, so a reconciliation is always auditable on the forge rather
# than asserted in a transcript. If the read did not complete — gate state
# UNKNOWN, whatever the cause — the approval is refused outright and NO text
# dispositions it (#15781; see "EVERY UNKNOWN IS NON-DISPOSITIONABLE" below).
#
# This is the mechanism half of #7647: reading `pulls/reviews` before approving
# stops being something an agent must remember (kicad-tools#5369 approved a PR
# over an unresolved same-head CHANGES_REQUESTED review it had never read) and
# becomes a precondition of the posting mechanism itself — the same move #6382
# made for the verdict-sha marker.
#
# Every READ failure fails closed (an unread review state is never evidence of
# "no blockers"). The single exception is a gate script that is not installed
# at all: that is an install defect that says nothing about this PR, and
# failing closed on it would stall every approval on every host until someone
# resynced — so it degrades to the pre-#7647 behaviour with a loud stderr
# warning and a `state=gate-unavailable` reconciliation marker on the comment.
#
# WALL-CLOCK BOUND (#13927): every forge read the gate makes runs under a hard
# budget (LOOM_FORGE_REVIEW_READ_TIMEOUT, default 60s; 0 disables) — on a
# loaded multi-sweep host a fraction of `gh` invocations block indefinitely
# rather than erroring, and an unbounded read inside a command substitution
# wedged this script (and the Judge behind it) forever.
#
# EVERY UNKNOWN IS NON-DISPOSITIONABLE (#13927, #15781): a gate state of
# UNKNOWN — a wall-clock timeout, a failed or truncated read, an exit code
# that disagrees with the printed state, a missing dependency, any cause — is
# a review state nobody read, so there are no findings to disposition.
# `--reviews-reconciled` CANNOT clear it, however long the text: retry the
# verdict, or park the PR.
#
# The direct `gh api` calls this script itself makes — the final head compare
# (#10485) and the loom:pr-withdrawal DELETE (#10581) — run under the same
# budget (#14169): on expiry they fall to their existing unreadable/failed
# paths (the exit-5 verdict refusal; the NOT-withdrawn announcement) after a
# stderr line names the timed-out read. Both verdicts require a readable head.
#
# EXACT-HEAD ALL-CI GATE (#10485)
#
# Every `approved` verdict (fast paths included, same single chokepoint) also
# requires every check on the exact reviewed head to be settled green. After the
# review gate, this runs `loom-daemon forge wait-checks <pr> --timeout 20` (bounded
# snapshot; override: LOOM_POST_VERDICT_CI_TIMEOUT; the one status reader, never a second policy here) and branches on
# its first output LINE, never its exit code: GREEN proceeds; NONE proceeds
# (the reader's zero-row settle: no required contexts, ~3 empty polls, so the
# timeout must stay >= the ~10 s settle window; 0 would read as TIMEOUT);
# RED (any failing check, required or not; cancelled, timed_out,
# action_required, stale and startup_failure count as failing; success,
# neutral and skipped count as green; no check is exempt by name — a
# `(warn-only)` ci-daily job counts like any other, which is why that
# workflow tolerates the job's measurement at step level and reports it as a
# warning, ci-principles.md #17812) refuses with exit 6; TIMEOUT (pending,
# or empty with required contexts, e.g. approval-required workflows), ERROR,
# HEAD-MOVED, a head other than <sha>, no sentinel (older/missing daemon) or a
# failed head read all refuse with exit 5. Immediately before either verdict
# writes a comment or applies a deduped verdict, verify that the PR is open,
# permits verdict writes and is still at <sha>. A failed check exits 5.
#
# Usage:
#   post-verdict.sh <pr-number> <approved|changes-requested> <sha> \
#       (--body TEXT | --body-file PATH) [--reviews-reconciled TEXT] \
#       [--overrules-prior TEXT] [--review-started RFC3339] \
#       [--issue-body-sha N=HASH|OWNER/REPO#N=HASH]... [--acknowledged-comment ID]...
#
#   PATH may be "-" to read the body from stdin.
#
#   Aliases (exact, lowercase): `approve` -> approved, `request-changes` ->
#   changes-requested. Anything else is rejected (exit 2).
#
#   --reviews-reconciled TEXT   Explicit disposition of the outstanding formal
#       reviews / inline threads that check-review-feedback.sh reported. Must
#       cite every blocking review id it named, and it never clears an UNKNOWN
#       gate state (#15781: nothing was read, so there is nothing to
#       disposition). On `changes-requested` the
#       gate does not run, so the text is not checked; it is appended to the
#       posted comment as a "Review reconciliation" note (#14392) rather than
#       silently dropped.
#
#   --overrules-prior TEXT   Approvals only: why each point of a changes-requested
#       verdict at this SAME head no longer blocks (at least 40 chars). Without
#       it such an approval is refused (#10581); with no new push, the usual
#       answer is to wait for the Doctor rather than to overrule.
#
#   --review-started RFC3339   Approvals only (#12614): when this review began
#       (capture `date -u +%Y-%m-%dT%H:%M:%SZ` when you claim the PR). The gate
#       refuses the approval when a trusted human comment on the PR or a linked
#       issue is newer, a human edited a linked issue body after it, or a body
#       no longer matches its --issue-body-sha; the refusal (exit 7) names the
#       comment or edit. The gate's start is the dispatch epoch in $LOOM_SWEEP_ID
#       (or the PR's judge lease); this value can only move it earlier (#12714),
#       so a retry in the same dispatch is refused again: re-review against the
#       current spec and either end without a verdict (a fresh dispatch approves)
#       or post changes-requested. With no start resolvable at all (no epoch, no
#       lease, no flag) the approval is refused.
#
#   --acknowledged-comment ID   Approvals only (#13134), repeatable: a PR or
#       issue comment id the Judge re-read and confirmed spec-neutral (the
#       refusal names the id). Excluded from the stale-read comment check
#       only: it never excuses a body edit, an --issue-body-sha mismatch or an
#       unlisted comment. Use it only after confirming the body hash is
#       unchanged.
#
#   --issue-body-sha N=HASH   (repeatable) Issue N's body as you reviewed it:
#       `printf %s "$(gh api repos/OWNER/REPO/issues/N --jq .body)" | sha256sum | cut -d' ' -f1`.
#       A bare N is an issue in the PR's own repository. `OWNER/REPO#N=HASH`
#       names an issue in ANOTHER repository (#16539) — the one a
#       `Part of OWNER/REPO#N` link tracks the work in; the gate reads that
#       link there on its own, so hash the body under its qualified key and
#       pass the whole assignment as one double-quoted argument.
#
# Output: whatever `gh pr comment` prints on success (the comment URL) —
# unchanged, so a caller parsing that output needs no change.
#
# Exit codes:
#   0 - comment posted
#   1 - the `gh pr comment` call failed
#   2 - invalid arguments (bad PR number, verdict token, or SHA; missing body,
#       or one forge verdict-body-check refuses: empty, -, @-, @path, too short)
#   3 - approval refused by the formal-review reconciliation gate (#7647),
#       including ANY gate state UNKNOWN — a read that TIMED OUT (#13927) or
#       that failed, truncated or mismatched for any other reason (#15781):
#       retry or park; --reviews-reconciled cannot clear an UNKNOWN
#   5 - the PR moved, closed, acquired a hold or could not be verified;
#       also an approval with unsettled or unverifiable CI on <sha> (#10485).
#       No verdict was posted and no verdict labels were applied.
#   6 - approval refused, a check on <sha> is red (#10485), required or not.
#   4 - refused: the PR's repo is not one this installation may write to
#       (loom_write_repo, lib/forge-helpers.sh, #9548); nothing was posted
#   7 - refused by the verdict gate (#10581): loom:ci-failure on an approval,
#       a same-head changes-requested verdict not overruled, an unread PR
#       state, or a gate that gave no answer; nothing was posted
#   8 - the comment is posted (or deduped) but the label transition did not
#       hold, or the live head changed after the comment. A label repair must
#       verify the reviewed head and the newest trusted verdict (#10581).
#   9 - the per-PR verdict lock is held by another verdict transaction on
#       this host (loom-daemon forge verdict-lock, #10581); nothing was posted
#  10 - approval refused, the caller does not hold a live Judge lease on the PR
#       (loom-daemon lease pr check, #13055): its reclaim was refused, it was
#       displaced, or the state is unreadable. Stand down: do NOT retry, release
#       the lease; nothing was posted. This lease check applies only to approvals.
#  75 - DEFERRED (#17578): the fleet captain's content-creation budget said to
#       wait for the writer identity's permit and none came within the bounded
#       wait (`loom-daemon forge comment` exits 75). Nothing was posted and no
#       verdict labels were applied; retry on a later pass.
#
#   A resolved loom-daemon without the #10581 verdict verbs (a capability
#   probe, not a version guess) takes the legacy path for either verdict: the
#   pre-#10581 posting plus a `gh pr edit` label flip, with a loud warning
#   naming the binary and its --version. Its exits are 0 / 1 / 5 / 8 above.
#
# NOTE: GitHub-specific (uses `gh pr comment`), like create-pr.sh /
# merge-pr.sh. On a Gitea forge, post the equivalent comment via that forge's
# own CLI and append the identical marker by hand.

set -uo pipefail; export LOOM_GH_SANCTIONED_SCRIPT=1

usage() {
  # Print the whole leading comment block (line 2 to the first non-comment
  # line). A hard-coded line range fell behind the header and cut --help off
  # mid-sentence at exit code 8 (#12692).
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]:-$0}"
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 3 ]]; then
  echo "post-verdict.sh: usage: post-verdict.sh <pr-number> <approved|changes-requested> <sha> (--body TEXT | --body-file PATH)" >&2
  exit 2
fi

PR="$1"
VERDICT="$2"
SHA="$3"
shift 3

# Accept the natural imperatives; everything downstream sees canonical values.
case "$VERDICT" in
  approve) VERDICT="approved" ;;
  request-changes) VERDICT="changes-requested" ;;
esac

BODY=""
BODY_FILE=""
HAVE_BODY=false
RECONCILED="" OVERRULE="" REVIEW_STARTED="" ISSUE_HASHES=() ACKED=()

# A saved approval re-enters the normal writer with its original verdict
# comment and review inputs. The gate reads these from the trusted thread.
REPAIR=false
REPAIR_ID=""
if [[ "$VERDICT" == approved && "$#" -eq 1 && "$1" == --repair ]]; then
  REPAIR=true
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --body)
      BODY="${2:-}"
      HAVE_BODY=true
      shift 2
      ;;
    --body-file)
      BODY_FILE="${2:-}"
      shift 2
      ;;
    --reviews-reconciled) RECONCILED="${2:-}"; shift 2 ;;
    --overrules-prior) OVERRULE="${2:-}"; shift 2 ;;
    --review-started) REVIEW_STARTED="${2:-}"; shift 2 ;;
    --issue-body-sha) ISSUE_HASHES+=("${2:-}"); shift 2 ;;
    --acknowledged-comment) ACKED+=("${2:-}"); shift 2 ;;
    *)
      echo "post-verdict.sh: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$PR" || ! "$PR" =~ ^[0-9]+$ ]]; then
  echo "post-verdict.sh: a numeric PR number is required, got: '$PR'" >&2
  exit 2
fi

if [[ "$VERDICT" != "approved" && "$VERDICT" != "changes-requested" ]]; then
  echo "post-verdict.sh: verdict must be 'approved' or 'changes-requested', got: '$VERDICT'" >&2
  exit 2
fi

# A short (abbreviated) SHA is accepted defensively, matching
# verdict-staleness-guard.sh's own MARKER_TEST regex — the roles always stamp
# the full headRefOid, but nothing here should silently reject a hand-typed
# abbreviation that the guard would still parse correctly.
if [[ ! "$SHA" =~ ^[0-9a-f]{7,40}$ ]]; then
  echo "post-verdict.sh: sha must be a 7-40 char lowercase hex string, got: '$SHA'" >&2
  exit 2
fi

if [[ -n "$BODY_FILE" ]] && [[ "$HAVE_BODY" == "true" ]]; then
  echo "post-verdict.sh: --body and --body-file are mutually exclusive" >&2
  exit 2
fi

if [[ -n "$BODY_FILE" ]]; then
  if [[ "$BODY_FILE" == "-" ]]; then
    BODY="$(cat)"
  elif [[ -r "$BODY_FILE" ]]; then
    BODY="$(cat "$BODY_FILE")"
  else
    echo "post-verdict.sh: cannot read --body-file: $BODY_FILE" >&2
    exit 2
  fi
fi

check_verdict_body() {
  [[ -n "$BODY" ]] || { echo "post-verdict.sh: --body or --body-file is required (and must be non-empty)" >&2; exit 2; }
  # #16709: the runtime record is the script's to write, never the body's.
  if [[ "$BODY" == *"<!-- loom:review-inputs "* ]]; then
    echo "post-verdict.sh: the approval gate supplies the review inputs." >&2
    exit 2
  fi
  if [[ "$BODY" == *"<!-- loom:verdict-runtime"* ]]; then
    echo "post-verdict.sh: refusing to post: the body carries a loom:verdict-runtime line; this script appends the runtime record itself (#16709). Remove it and retry." >&2
    exit 2
  fi
  # Is the body a rationale at all? (#9258) `gh pr comment --body @path` / `--body
  # @-` post the literal string (PR #4457 lost a review that way; #9258 merged on an
  # approval whose whole body was `@-`). The Bash guard matches literal command text
  # and cannot see this call, and `--body-file` content was never checked, so every
  # body spelling goes through `loom-daemon forge verdict-body-check`
  # (loom_daemon::verdict_body): empty, `-`, a lone `@`-token or under 20
  # non-whitespace chars is refused here; this script owns none of those rules. A
  # binary WITHOUT the verb (the #10581 capability-probe posture) keeps a degraded
  # shell refusal of a lone `-`/`@`-token (never weaker than pre-#9258), loudly; one
  # that has the verb but gives no answer refuses an approval (fail closed).
  VB_OUT="$(printf '%s' "$BODY" | "${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-body-check 2>&1)"; VB_RC=$?
  case "$VB_RC:$VB_OUT" in
    "0:LOOM-VERDICT-BODY OK"*) ;;
    "1:LOOM-VERDICT-BODY REJECT"*) echo "post-verdict.sh: refusing to post: ${VB_OUT#LOOM-VERDICT-BODY REJECT } (#9258). Nothing was posted; write the rationale to a file and pass --body-file <path>." >&2; exit 2 ;;
    *) "${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-body-check --help >/dev/null 2>&1 && [[ "$VERDICT" == approved ]] && { echo "post-verdict.sh: REFUSING to post an approval: 'forge verdict-body-check' gave no answer: ${VB_OUT:0:300} (#9258). Nothing was posted." >&2; exit 2; }
       [[ "$BODY" =~ ^[[:space:]]*(-|@[^[:space:]]*)[[:space:]]*$ ]] && { echo "post-verdict.sh: refusing to post: the body is a lone '-' or '@' token, which reads nothing (#9258; degraded check, 'forge verdict-body-check' unavailable). Nothing was posted; write the rationale to a file and pass --body-file <path>." >&2; exit 2; }
       echo "post-verdict.sh: WARNING — verdict body check unavailable (${VB_OUT:0:200}); posting with only the degraded lone-token check. Roll loom-daemon to a build with 'forge verdict-body-check' (#9258)." >&2 ;;
  esac
}
if [[ "$REPAIR" != true ]]; then check_verdict_body; fi

# --- Formal-review reconciliation gate (#7647) -----------------------------
# Runs on APPROVALS ONLY — a changes-requested verdict cannot merge anything,
# so gating it would add forge reads for no safety gain. Because every approval
# path in judge.md posts through this script, gating here covers the fast paths
# too, without each of them having to opt in.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

REVIEW_GATE="$SCRIPT_DIR/check-review-feedback.sh"
RECONCILIATION_MARKER=""
RECONCILIATION_NOTE=""

if [[ "$VERDICT" == "approved" ]]; then
  if [[ ! -x "$REVIEW_GATE" ]]; then
    if [[ "$REPAIR" == true ]]; then
      echo "post-verdict.sh: saved approval requires the review-feedback gate." >&2
      exit 3
    fi
    # The gate script is not installed next to this one. That is an INSTALL
    # defect, not an unread review — and it is the one case where failing
    # closed would be worse than the disease: it would stall every approval on
    # every host until someone resynced, for a condition that says nothing
    # about this PR's review state. Degrade to the pre-#7647 behaviour, but
    # loudly and with a marker, so the gap is visible on the forge record
    # instead of silent. Every REAL read failure below still fails closed.
    echo "post-verdict.sh: WARNING — $REVIEW_GATE is missing or not executable; posting this approval WITHOUT formal-review reconciliation (#7647). Run ./.loom/scripts/resync-installed.sh from the primary checkout." >&2
    RECONCILIATION_MARKER="<!-- loom:review-reconciliation state=gate-unavailable reviews=0 blocking_current=0 blocking_older=0 inline_unresolved=0 source=none reconciled=no -->"
    GATE_SKIPPED=true
  fi
fi

if [[ "$VERDICT" == "approved" && "${GATE_SKIPPED:-false}" != "true" ]]; then
  GATE_REPO=()
  if [[ "$REPAIR" == true ]]; then GATE_REPO=(--repo "${LOOM_REPO:?missing repair repository}"); fi
  GATE_OUT="$("$REVIEW_GATE" ${GATE_REPO[@]+"${GATE_REPO[@]}"} --number "$PR" --head-sha "$SHA" --quiet 2>&1)"
  GATE_RC=$?

  gate_field() {
    # Reads one KEY=VALUE line from the gate's output. The gate emits only
    # enum tokens, integers, SHAs, id lists and paths it created itself — but
    # parse rather than `eval` anyway: nothing here needs to execute.
    printf '%s\n' "$GATE_OUT" \
      | grep -m1 "^$1=" \
      | sed -e "s/^$1=//" -e 's/^"//' -e 's/"$//'
  }

  # The EXIT CODE is authoritative; the printed state is a cross-check. If the
  # two disagree (a truncated or mangled read), fail closed on UNKNOWN rather
  # than believing whichever one happens to be friendlier.
  case "$GATE_RC" in
    0) GATE_STATE_FROM_RC="CLEAR" ;;
    10) GATE_STATE_FROM_RC="BLOCKING" ;;
    11) GATE_STATE_FROM_RC="NEEDS_RECONCILIATION" ;;
    *) GATE_STATE_FROM_RC="UNKNOWN" ;;
  esac
  GATE_STATE="$(gate_field REVIEW_FEEDBACK_STATE)"
  if [[ "$GATE_STATE" != "$GATE_STATE_FROM_RC" ]]; then
    GATE_STATE="UNKNOWN"
  fi
  if [[ "$REPAIR" == true && "$GATE_STATE" != CLEAR ]]; then
    echo "post-verdict.sh: review feedback is $GATE_STATE; a fresh Judge review is required." >&2
    exit 3
  fi
  GATE_REVIEWS="$(gate_field REVIEWS_TOTAL)"
  GATE_BLOCK_CURRENT="$(gate_field REVIEWS_BLOCKING_CURRENT_HEAD)"
  GATE_BLOCK_OLDER="$(gate_field REVIEWS_BLOCKING_OLDER_HEAD)"
  GATE_INLINE_UNRESOLVED="$(gate_field INLINE_THREADS_UNRESOLVED)"
  GATE_SOURCE="$(gate_field INLINE_RESOLUTION_SOURCE)"
  GATE_BLOCKING_IDS="$(gate_field REVIEW_BLOCKING_IDS)"
  GATE_INLINE_BLOCKING_IDS="$(gate_field INLINE_BLOCKING_IDS)"
  GATE_FINDINGS_FILE="$(gate_field REVIEW_FEEDBACK_FINDINGS_FILE)"
  GATE_TIMED_OUT="$(gate_field REVIEW_FEEDBACK_TIMED_OUT)"
  # Formal-review ids and unresolved-inline-thread ids are both "things a
  # BLOCKING/NEEDS_RECONCILIATION disposition must cite" — an inline-thread-only
  # block must not be waved through with a citation that only ever names formal
  # review ids (#7647 follow-up: the original cut only wired the formal half).
  # `read -ra` both trims and collapses whitespace, so two empty inputs collapse
  # to a genuinely empty string rather than a single stray space.
  read -ra _gate_all_ids <<< "$GATE_BLOCKING_IDS $GATE_INLINE_BLOCKING_IDS"
  # `${arr[*]+...}` rather than a bare `"${_gate_all_ids[*]}"`: under `set -u`,
  # bash < 4.4 calls an EMPTY array's expansion an unbound variable and aborts.
  # macOS ships 3.2.57 and will not ship newer. Both id strings are empty exactly
  # when nothing is blocking -- the CLEAR path -- so the unguarded form failed on
  # the common case and worked only when the PR had problems (#7783).
  GATE_ALL_BLOCKING_IDS="${_gate_all_ids[*]+${_gate_all_ids[*]}}"

  # EVERY UNKNOWN is non-dispositionable (#13927, #15781): nothing was read,
  # so there are no findings to disposition — `--reviews-reconciled` must NOT
  # be able to wave it through the way it can a read that completed with
  # outstanding findings. That holds for a wall-clock timeout and for every
  # other cause alike (a failed read, truncated pagination, an exit code that
  # disagrees with the printed state, a missing dependency): an UNKNOWN
  # reports no blocking ids, so the citation check below would have nothing to
  # demand and any 40-character sentence would carry an approval over a review
  # state nobody read. The Judge retries or parks the PR; it never asserts
  # anything about an unread review state.
  if [[ "$GATE_TIMED_OUT" == "1" || "$GATE_STATE" == "UNKNOWN" ]]; then
    if [[ "$GATE_TIMED_OUT" == "1" ]]; then
      {
        echo "post-verdict.sh: REFUSING to post an approval — the review-feedback read TIMED OUT (#13927): the gate's forge reads did not complete within their wall-clock budget."
        printf '%s\n' "$GATE_OUT" | sed 's/^/  /'
        echo
        echo "Nothing was posted. Retry the verdict once host load subsides (the wedge is transient),"
        echo "or park the PR rather than blocking on it. --reviews-reconciled cannot disposition a read"
        echo "that never completed. If timeouts persist, raise LOOM_FORGE_REVIEW_READ_TIMEOUT (default 60s)."
      } >&2
    else
      {
        echo "post-verdict.sh: REFUSING to post an approval — the review-feedback gate state is UNKNOWN (#7647): the read did not complete, so the review state was not established."
        printf '%s\n' "$GATE_OUT" | sed 's/^/  /'
        if [[ -n "$GATE_FINDINGS_FILE" && -r "$GATE_FINDINGS_FILE" ]]; then
          sed 's/^/  /' "$GATE_FINDINGS_FILE"
        fi
        echo
        echo "Nothing was posted. Retry the verdict once the read completes, or park the PR"
        echo "rather than blocking on it. --reviews-reconciled cannot disposition a review"
        echo "state that was not read (#15781)."
      } >&2
    fi
    exit 3
  fi

  if [[ "$GATE_STATE" == "CLEAR" ]]; then
    RECONCILIATION_MARKER="<!-- loom:review-reconciliation state=clear reviews=${GATE_REVIEWS:-0} blocking_current=0 blocking_older=0 inline_unresolved=0 source=${GATE_SOURCE:-none} reconciled=n/a -->"
  else
    # Something a COMPLETED read found is outstanding (BLOCKING or
    # NEEDS_RECONCILIATION — an incomplete read was refused above). This is
    # NOT evidence of "no blockers" — refuse unless the caller dispositions
    # it explicitly.
    if [[ -z "$RECONCILED" ]]; then
      {
        echo "post-verdict.sh: REFUSING to post an approval — formal-review reconciliation gate: $GATE_STATE (#7647)"
        echo
        if [[ -n "$GATE_FINDINGS_FILE" && -r "$GATE_FINDINGS_FILE" ]]; then
          sed 's/^/  /' "$GATE_FINDINGS_FILE"
        else
          printf '%s\n' "$GATE_OUT" | sed 's/^/  /'
        fi
        echo
        echo "Reconcile each finding above against the current tree, then re-run with:"
        echo "  --reviews-reconciled \"<which findings were fixed / superseded / remain blocking, citing review/thread ids${GATE_ALL_BLOCKING_IDS:+: $GATE_ALL_BLOCKING_IDS}>\""
        echo "An UNKNOWN state means the read itself failed — re-run the gate before asserting anything about it."
        echo "Never dismiss a review to clear this gate, and never assert a resolution you did not verify."
      } >&2
      exit 3
    fi

    if [[ "${#RECONCILED}" -lt 40 ]]; then
      echo "post-verdict.sh: --reviews-reconciled must actually explain the disposition (got ${#RECONCILED} chars). Name each finding and whether it was fixed, superseded, or remains blocking." >&2
      exit 3
    fi

    # A BLOCKING state names concrete review/thread ids; the disposition must
    # cite each one — formal review ids AND unresolved inline-thread ids alike
    # (#7647 follow-up) — so "reconciled" cannot be a blanket sentence that
    # never read the findings. The match is boundary-anchored, not a bare
    # substring: an unanchored match would let a short id spuriously match
    # inside an unrelated longer number/opaque token. Quoting "$id" inside the
    # =~ pattern keeps it literal, so ids containing regex metacharacters
    # cannot corrupt the match.
    MISSING_IDS=""
    for id in $GATE_ALL_BLOCKING_IDS; do
      if [[ "$RECONCILED" =~ (^|[^[:alnum:]])"$id"($|[^[:alnum:]]) ]]; then
        :
      else
        MISSING_IDS="${MISSING_IDS:+$MISSING_IDS }$id"
      fi
    done
    if [[ -n "$MISSING_IDS" ]]; then
      echo "post-verdict.sh: REFUSING to post an approval — --reviews-reconciled does not address review/thread id(s): $MISSING_IDS (#7647)" >&2
      echo "Cite each blocking review/thread id and state what happened to its request." >&2
      exit 3
    fi

    GATE_STATE_TOKEN="$(printf '%s' "$GATE_STATE" | tr 'A-Z' 'a-z')"
    RECONCILIATION_MARKER="<!-- loom:review-reconciliation state=$GATE_STATE_TOKEN reviews=${GATE_REVIEWS:-0} blocking_current=${GATE_BLOCK_CURRENT:-0} blocking_older=${GATE_BLOCK_OLDER:-0} inline_unresolved=${GATE_INLINE_UNRESOLVED:-0} source=${GATE_SOURCE:-none} reconciled=yes -->"
    RECONCILIATION_NOTE="---

**Formal review reconciliation (#7647)** — \`check-review-feedback.sh\` reported **$GATE_STATE**: ${GATE_REVIEWS:-0} formal review(s) and comment verdict(s), ${GATE_BLOCK_CURRENT:-0} outstanding at this head, ${GATE_BLOCK_OLDER:-0} at an older head, ${GATE_INLINE_UNRESOLVED:-0} unresolved inline thread(s) (resolution source: ${GATE_SOURCE:-none}).

$RECONCILED"
  fi
elif [[ -n "$RECONCILED" ]]; then
  # changes-requested (#14392): no review-feedback gate runs for this verdict, but
  # a re-review still needs its per-finding disposition on the forge. Append the
  # caller's text as a note instead of accepting the flag and dropping it. No
  # loom:review-reconciliation marker: that marker records a gate result and
  # nothing was gated here. This branch is also reached by an approval whose gate
  # was skipped (check-review-feedback.sh missing): say so rather than claiming
  # that no gate runs for the verdict.
  if [[ "$VERDICT" == "approved" ]]; then
    NOT_GATED_REASON="check-review-feedback.sh was unavailable — see the gate-unavailable marker and warning above"
  else
    NOT_GATED_REASON="no gate runs for a changes-requested verdict"
  fi
  RECONCILIATION_NOTE="---

**Review reconciliation (#14392)** — disposition of earlier findings, supplied by the reviewer (not gate-checked: $NOT_GATED_REASON):

$RECONCILED"
fi

# --- Exact-head all-CI gate (#10485) ---------------------------------------
# Approvals only. Fails closed on EVERY unread/unsettled state; the daemon's
# wait-checks reader is the sole status policy (non-required red is RED there).
# stderr is merged into stdout: the reader prints the sentinel first, then any
# failing-check detail lines.
# requires-daemon: forge >= 0.19.707   #10330 added `forge wait-checks` (PR #10351, first shipped in 0.19.707). Approvals only: an older or absent binary prints no sentinel, so the gate refuses the approval (exit 5) naming this floor. Changes-requested verdicts never reach this call.
REPO=""
if [[ "$VERDICT" == "approved" ]]; then
  REPO="$(source "$SCRIPT_DIR/lib/forge-helpers.sh" && loom_write_repo "${LOOM_REPO:-}")" || { echo "post-verdict.sh: not posting the verdict on PR #$PR: loom-daemon forge may-write refused the repo (#9548)" >&2; exit 4; }
  CI_OUT="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge wait-checks "$PR" --repo "$REPO" --timeout "${LOOM_POST_VERDICT_CI_TIMEOUT:-20}" 2>&1)" || true
  CI_FIRST="${CI_OUT%%$'\n'*}"
  CI_TOKEN="${CI_FIRST%% *}"
  CI_SHA="$(printf '%s' "$CI_FIRST" | awk '{print $2}')"
  CI_DETAIL=""
  [[ "$CI_OUT" == *$'\n'* ]] && CI_DETAIL="${CI_OUT#*$'\n'}"
  ci_refuse() {
    {
      echo "post-verdict.sh: REFUSING to post an approval — exact-head CI gate: $1 (#10485)"
      [[ -n "$CI_FIRST" ]] && echo "  reader: ${CI_FIRST:0:500}"
      [[ -n "$CI_DETAIL" ]] && printf '%s\n' "${CI_DETAIL:0:4000}" | sed 's/^/  /'
      echo "$2"
    } >&2
    # Telemetry (#13274): journal the refusal (5 = incomplete, 6 = red) for the
    # step's pass.verdict. Best-effort: an older daemon or a failed write
    # never changes the exit code, and nothing is posted.
    "${LOOM_DAEMON_BIN:-loom-daemon}" forge journal-ci-refusal "$PR" \
      --class "$([[ "$3" -eq 6 ]] && echo ci_red || echo ci_incomplete)" \
      ${CI_SHA:+--head "$CI_SHA"} >/dev/null 2>&1 || true
    exit "$3"
  }
  PENDING_NEXT="Nothing was posted. Do NOT add loom:pr: release your claim, leave loom:review-requested, and re-evaluate once CI settles on this head."
  case "$CI_TOKEN" in
    LOOM-CHECKS-GREEN|LOOM-CHECKS-NONE) [[ -n "$CI_SHA" && "$CI_SHA" == "$SHA"* ]] || ci_refuse "checks were read for ${CI_SHA:-an unknown head}, not the reviewed head $SHA" "$PENDING_NEXT" 5 ;;
    LOOM-CHECKS-RED) ci_refuse "a check on $SHA is failing (required or not — an all-CI policy refuses both)" "Nothing was posted. Follow judge.md \"When CI Fails\" / judge-ci-red.md (readable job log, named test, flake route) before any changes-requested (loom:ci-failure); if the only failure is an external approval-required workflow, point at the operator rather than the Doctor." 6 ;;
    LOOM-CHECKS-TIMEOUT|LOOM-CHECKS-NO-RUN) ci_refuse "checks on $SHA are pending (or empty while contexts are required; NO-RUN = no Actions run at all, likely a skip-CI marker, #11389)" "$PENDING_NEXT" 5 ;;
    LOOM-CHECKS-HEAD-MOVED) ci_refuse "the PR head moved during inspection" "$PENDING_NEXT" 5 ;;
    LOOM-CHECKS-ERROR) ci_refuse "the checks could not be read" "$PENDING_NEXT" 5 ;;
    *) ci_refuse "no checks sentinel from '${LOOM_DAEMON_BIN:-loom-daemon} forge wait-checks' (missing daemon, or older than 0.19.707?) — an unread CI state is never green. Run ./.loom/scripts/resync-installed.sh / roll loom-daemon" "$PENDING_NEXT" 5 ;;
  esac
fi

# --- Judge lease gate (#13055) ----------------------------------------------
# Approvals only. A Judge whose `lease pr claim` / reclaim was refused (stand
# down) must not land an approval. `check`, not `fence`: fence exits 0 on "no
# evidence either way", which is exactly the refused-reclaim case. Parse the
# PR_LEASE_STATE= line; check exits 0 for free AND held-self. Only held-self
# proceeds; free / held-peer / unknown / no line refuse (exit 10). A binary
# without `lease pr` exits 2 (lease-record.md "Older binaries"): warn, proceed.
if [[ "$VERDICT" == "approved" && "$REPAIR" != true ]]; then
  LEASE_RC=0
  LEASE_OUT="$("${LOOM_DAEMON_BIN:-loom-daemon}" lease pr check "$PR" --role judge --watch-pid "${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}" 2>&1)" || LEASE_RC=$?
  if [[ "$LEASE_RC" -eq 2 ]]; then
    echo "post-verdict.sh: WARNING — '${LOOM_DAEMON_BIN:-loom-daemon} lease pr check' is unavailable (older binary); not gating the approval on the Judge lease (#13055)" >&2
  else
    LEASE_STATE="$(printf '%s\n' "$LEASE_OUT" | sed -n 's/^PR_LEASE_STATE=\([a-z-]*\).*/\1/p' | head -n1)"
    if [[ "$LEASE_STATE" != "held-self" ]]; then
      LEASE_CLAIM_HINT=""
      if [[ "$LEASE_STATE" == "free" ]]; then
        LEASE_CLAIM_HINT=" (if no lease was claimed before reviewing, a Judge session must claim one first: loom-daemon lease pr claim $PR --role judge --watch-pid \"\${LOOM_AGENT_SESSION_PID:-\${CLAUDE_PID:-\$PPID}}\")"
      elif [[ "$LEASE_STATE" == "deferred" ]]; then
        # #17576: a dispatched step that started on the captain's grant; its
        # lease comment is the daemon's to write, once the fleet's write gate
        # admits it. Nothing for this session to claim: wait for the record.
        LEASE_CLAIM_HINT=" (#17576: this step's lease comment is still waiting at the fleet captain's write gate and the daemon writes it; retry once 'loom-daemon lease pr check $PR --role judge' reports held-self)"
      fi
      echo "post-verdict.sh: REFUSING to post an approval on PR #$PR — the caller does not hold a live Judge lease (PR_LEASE_STATE=${LEASE_STATE:-unknown}, exit $LEASE_RC) (#13055)${LEASE_CLAIM_HINT}. Nothing was posted. Stand down: do NOT retry; release the lease with the gate-refused reason so the no-verdict backstop holds the PR only briefly (loom-daemon lease pr release $PR --role judge --watch-pid ... --skip-reason gate-refused:lease)." >&2
      exit 10
    fi
  fi
fi

# --- The marker is appended HERE, never accepted as part of $BODY ----------
# This is the entire point of the script: omission becomes structurally
# impossible instead of a matter of remembering to type it. Format must stay
# byte-identical to verdict-staleness-guard.sh's MARKER_TEST/MARKER_CAPTURE.
FULL_BODY="$BODY"
if [[ -n "$RECONCILIATION_NOTE" ]]; then
  FULL_BODY="$FULL_BODY

$RECONCILIATION_NOTE"
fi
if [[ -n "$OVERRULE" ]]; then FULL_BODY="$FULL_BODY"$'\n\n---\n\n**Overrules prior verdict (#10581)** — '"$OVERRULE"; fi
if [[ -n "$RECONCILIATION_MARKER" ]]; then
  FULL_BODY="$FULL_BODY

$RECONCILIATION_MARKER"
fi
# Per-call token (#10581): lets verdict-reconcile find THIS caller's comment among
# identical concurrent ones; cleared below when the gate dedupes (nothing posted).
NONCE="$(date +%s%N)-$$-$RANDOM"
# #16709: which runtime, in which session, rendered this verdict. The daemon
# pins LOOM_RUNTIME on a dispatched session and LOOM_SWEEP_ID names it; an
# unset or malformed value is recorded as `unknown` (never attributable).
verdict_runtime_token() {
  if [[ "$1" =~ ^[A-Za-z0-9._:-]{1,128}$ ]]; then printf '%s' "$1"; else printf 'unknown'; fi
}
RUNTIME_MARKER="<!-- loom:verdict-runtime runtime=$(verdict_runtime_token "${LOOM_RUNTIME:-}") session=$(verdict_runtime_token "${LOOM_SWEEP_ID:-}") -->"
POSTED_RUNTIME_MARKER="$RUNTIME_MARKER"
if [[ "$VERDICT" == approved ]]; then
  POSTED_RUNTIME_MARKER="${RUNTIME_MARKER/loom:verdict-runtime /loom:verdict-runtime-pending }"
fi


# Loom writes only to repos it manages (#9548): vet the target, then name it
# explicitly, so gh's preference for an `upstream` remote cannot redirect the
# verdict onto another project's PR with the same number. forge-helpers.sh is
# sourced inside the command substitution because it turns on `set -e`.
# (An approval already vetted it above, before the CI read.)
[[ -n "$REPO" ]] || REPO="$(source "$SCRIPT_DIR/lib/forge-helpers.sh" && loom_write_repo "${LOOM_REPO:-}")" || { echo "post-verdict.sh: not posting the verdict on PR #$PR: loom-daemon forge may-write refused the repo (#9548)" >&2; exit 4; }
# Serialize the per-PR verdict transaction (#10581): the final head compare, gate,
# post and labels run under one host lock (loom-daemon forge verdict-lock), taken
# before the head compare so that compare sits immediately before the write. A
# rival verdict cannot land between this caller's gate read and its writes, and
# two identical callers cannot both pass the dedupe read. Fail closed (exit 9).
# Host-local: independent hosts share no lock, so the final step below
# (verdict-reconcile) re-reads the forge and arbitrates a cross-host race.
#
# Capability probe first (#10581): the verdict verbs are asked for by name on the
# binary that will run them, so the answer never depends on a version number
# (which cannot name the release a PR lands in). A binary without them (scripts
# rolled ahead of the daemon; in the loom repo .loom/scripts symlinks into
# defaults/scripts, so a `git pull` is a script roll, possibly ahead of the daemon
# release) posts either verdict on the legacy path below: the pre-#10581 posting
# plus a label write (for an approval, exactly the one main's Judge prompt makes),
# so a script roll never stalls the fleet's approvals. It takes no lock, so exit 9
# keeps meaning "the lock is held".
MISSING_VERBS=""
for verb in verdict-lock verdict-gate verdict-labels verdict-reconcile; do
  "${LOOM_DAEMON_BIN:-loom-daemon}" forge "$verb" --help >/dev/null 2>&1 || MISSING_VERBS="$MISSING_VERBS forge $verb"
done
CONFIRM_APPROVAL=false
if [[ -n "$MISSING_VERBS" ]]; then
  if [[ "$REPAIR" == true ]]; then echo "Approval repair requires the verdict gate and reconciliation verbs." >&2; exit 8; fi
  BIN_VERSION="$("${LOOM_DAEMON_BIN:-loom-daemon}" --version 2>/dev/null)" || BIN_VERSION=""
  WHY="the daemon binary $(command -v "${LOOM_DAEMON_BIN:-loom-daemon}" || echo "${LOOM_DAEMON_BIN:-loom-daemon} (not found)") (version: ${BIN_VERSION%%$'\n'*}) lacks${MISSING_VERBS} (#10581)"
  echo "post-verdict.sh: WARNING — $WHY. Posting the $VERDICT verdict on PR #$PR on the legacy path (no verdict gate, lock, cross-host arbitration or exclusive verdict-label gating); roll loom-daemon to a build that includes #10684 to get them." >&2
else
  if [[ "$VERDICT" == approved ]]; then
    RECONCILE_HELP="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-reconcile --help 2>/dev/null)" || RECONCILE_HELP=""
    if [[ "$RECONCILE_HELP" == *--confirm-approval* ]]; then
      CONFIRM_APPROVAL=true
    fi
  fi
  "${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-lock acquire "$PR" --repo "$REPO" || { echo "post-verdict.sh: could not take the per-PR verdict lock: another verdict transaction on PR #$PR holds it on this host (or the lock directory is unwritable); nothing was posted (#10581). Retry on a later pass." >&2; exit 9; }
  trap '"${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-lock release "$PR" --repo "$REPO"' EXIT

  # Decide whether to post, dedupe or refuse before the final head read.
  GATE_MODE=()
  if [[ "$REPAIR" == true ]]; then GATE_MODE=(--repair); fi
  VG_RC=0; VG_OUT="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-gate "$PR" ${GATE_MODE[@]+"${GATE_MODE[@]}"} --repo "$REPO" --verdict "$VERDICT" --sha "$SHA" --overrules-prior "$OVERRULE" ${REVIEW_STARTED:+--review-started "$REVIEW_STARTED"} ${ISSUE_HASHES[@]+"${ISSUE_HASHES[@]/#/--issue-body-sha=}"} ${ACKED[@]+"${ACKED[@]/#/--acknowledged-comment=}"} 2>&1)" || VG_RC=$?
  case "$VG_RC:$VG_OUT" in
    "0:LOOM-VERDICT-GATE PROCEED"*) ;;
    "10:LOOM-VERDICT-GATE DEDUPE"*) NONCE="" ;;
    "3:LOOM-VERDICT-GATE REFUSE"*) echo "post-verdict.sh: REFUSING to post the $VERDICT verdict on PR #$PR — nothing was posted: $VG_OUT" >&2; exit 7 ;;
    *) if [[ "$REPAIR" == true ]]; then echo "post-verdict.sh: approval repair refused: ${VG_OUT:0:500}" >&2; exit 8; fi
       [[ "$VERDICT" == "approved" ]] && { echo "post-verdict.sh: REFUSING to post an approval on PR #$PR: '${LOOM_DAEMON_BIN:-loom-daemon} forge verdict-gate' gave no answer (missing or older daemon?): ${VG_OUT:0:500}. An unrun gate is never a pass; roll loom-daemon / run ./.loom/scripts/resync-installed.sh." >&2; exit 7; }
       echo "post-verdict.sh: WARNING — verdict gate unavailable (${VG_OUT:0:200}); posting the changes-requested verdict anyway" >&2 ;;
  esac
  if [[ "$REPAIR" == true ]]; then
    if [[ "$VG_OUT" =~ ^LOOM-VERDICT-GATE\ PROCEED\ repair-id=([0-9]+)\ repair-nonce=([[:alnum:]-]+)\ seen-opposite=([0-9]+)\ seen-same-max-id=([0-9]+)$ ]]; then
      REPAIR_ID="${BASH_REMATCH[1]}" NONCE="${BASH_REMATCH[2]}"
    else
      echo "post-verdict.sh: could not bind the saved approval to its original review." >&2
      exit 8
    fi
  elif [[ "$VERDICT" == approved && -n "$NONCE" ]]; then
    # Older daemons do not supply this line. Such comments require a fresh
    # review if recovery later needs evidence that was never recorded.
    INPUTS_LINE="${VG_OUT##*$'\n'}"
    if [[ "$INPUTS_LINE" == '<!-- loom:review-inputs '*' -->' ]]; then
      FULL_BODY="$FULL_BODY"$'\n\n'"$INPUTS_LINE"
    fi
  fi
fi
# Resolve an abbreviated review SHA once. All later writes use the full pin,
# including when comment reconciliation takes long enough for a push to land.
source "$SCRIPT_DIR/lib/forge-helpers.sh"
PINNED_HEAD="$(forge_reviewed_head "$REPO" "$PR" "$SHA")" || exit 5
# #9774: through the shared transport (never a bare `gh pr comment`), so the
# verdict posts via the daemon chokepoint when a binary resolves — dashboard
# footer included — and via the gh ladder when it does not.
if [[ "$REPAIR" == true ]]; then
  echo "post-verdict.sh: resuming approval comment $REPAIR_ID on PR #$PR at $PINNED_HEAD" >&2
elif [[ -n "$NONCE" ]]; then
  FULL_BODY="$FULL_BODY

<!-- loom:verdict-nonce=$NONCE -->
$POSTED_RUNTIME_MARKER
<!-- loom:verdict-sha sha=$SHA verdict=$VERDICT -->"
  _pv_rc=0; forge_gh_comment_rl_safe "$REPO" "$PR" "$FULL_BODY" 1 || _pv_rc=$?
  # 75 (#17578): the captain said to wait; nothing was posted. Retryable.
  [[ "$_pv_rc" -ne 75 ]] || { echo "post-verdict.sh: DEFERRED — the fleet captain's content-creation budget said to wait; no verdict was posted on PR #$PR. Retry on a later pass." >&2; exit 75; }
  [[ "$_pv_rc" -eq 0 ]] || exit 1
else
  echo "post-verdict.sh: not posting a duplicate verdict on PR #$PR (applying its labels only): $VG_OUT" >&2
fi
label_repair() {
  echo "loom-daemon forge verdict-labels $PR --repo $REPO --verdict $1 --expected-head-sha $PINNED_HEAD --repair"
}

write_verdict_at_head() {
  # The permission ladder can retry with another credential. Check the head
  # inside each attempt so even that retry remains bound to the review.
  # shellcheck disable=SC2016 # The attempted command expands its own arguments.
  forge_cmd_perm_safe bash -c '
    source "$0"
    repo=$1 pr=$2 pin=$3 required=$4
    shift 4
    forge_reviewed_head "$repo" "$pr" "$pin" "$required" >/dev/null || exit 125
    _forge_review_read_run gh "$@"
  ' "$SCRIPT_DIR/lib/forge-helpers.sh" "$REPO" "$PR" "$PINNED_HEAD" "$@"
}

write_labels_at_head() {
  write_verdict_at_head "" "$@" >/dev/null
}

# With an older arbitrating daemon, promote the runtime in the shell.
# Match the trusted comment this transaction posted, keep its footer, and
# require the verified approval labels at the PATCH.
confirm_compat_approval() {
  local records record id body verified
  records="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge trusted-comments --fetch "$PR" --repo "$REPO")" || return 1
  record="$(jq -ce --arg posted "$FULL_BODY" '
    map(select(.body | strings | . == $posted or startswith($posted + "\n")))
    | select(length == 1) | .[0]
  ' <<< "$records")" || return 1
  id="$(jq -er '.id | numbers' <<< "$record")" || return 1
  [[ "$id" =~ ^[0-9]+$ ]] || return 1
  # A sentinel preserves the dashboard footer's trailing newline.
  body="$(jq -jr '.body + "\u0001"' <<< "$record")" || return 1
  body="${body%$'\x01'}"
  body="${body/"$POSTED_RUNTIME_MARKER"/"$RUNTIME_MARKER"}"
  verified="$(write_verdict_at_head approved api -X PATCH "repos/$REPO/issues/comments/$id" -f "body=$body")" || return 1
  jq -e --arg body "$body" '.body == $body' <<< "$verified" >/dev/null
}

# A successful label API call can still be lost. Confirm the queue before
# removing the unverified approval, including on a protected PR with only a hold.
restore_review_queue() {
  local endpoint="repos/$REPO/issues/$PR/labels" attempt names
  for attempt in 1 2 3; do
    write_labels_at_head api -X POST "$endpoint" -f 'labels[]=loom:review-requested' || true
    names="$(_forge_review_read_run gh api "$endpoint?per_page=100&verify=$$-$RANDOM-$attempt" --jq '.[].name')" || continue
    if grep -Fxq loom:review-requested <<<"$names"; then return 0; fi
  done
  return 1
}

withdraw_approval() {
  if [[ "$VL_HELP" == *--withdraw-approval* ]]; then
    "${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-labels "$PR" --repo "$REPO" \
      --verdict approved --expected-head-sha "$PINNED_HEAD" --withdraw-approval
    return $?
  fi
  local endpoint="repos/$REPO/issues/$PR/labels" attempt names rc
  for attempt in 1 2 3; do
    restore_review_queue || return 1
    forge_reviewed_head "$REPO" "$PR" "$PINNED_HEAD" >/dev/null || return 1
    rc=0
    _forge_review_read_run gh api -X DELETE "$endpoint/loom%3Apr" >/dev/null 2>&1 || rc=$?
    if [[ "$rc" -eq 124 ]]; then
      echo "post-verdict.sh: removing loom:pr timed out after ${LOOM_FORGE_REVIEW_READ_TIMEOUT:-60}s (#14169)." >&2
    fi
    names="$(_forge_review_read_run gh api "$endpoint?per_page=100&verify=$$-$RANDOM-$attempt" --jq '.[].name')" || continue
    if grep -Fxq loom:review-requested <<<"$names" && ! grep -Fxq loom:pr <<<"$names"; then
      forge_reviewed_head "$REPO" "$PR" "$PINNED_HEAD" >/dev/null
      return $?
    fi
  done
  return 1
}

# Older binaries still provide arbitration, but their label writer retries
# without checking the head. Keep the bounded retry with a head check on
# each write, and retry only the removals that the read-back still sees.
apply_compat_labels() {
  local verdict="$1" add l names attempt
  local endpoint="repos/$REPO/issues/$PR/labels"
  local -a remove edit pending=()
  if [[ "$verdict" == "approved" ]]; then
    add=loom:pr
    remove=(loom:review-requested loom:reviewing)
    # Without arbitration, leave a rival rejection visible to the merge guard.
    [[ -z "$MISSING_VERBS" ]] && remove+=(loom:changes-requested loom:ci-failure)
  else
    add=loom:changes-requested
    remove=(loom:pr loom:review-requested loom:reviewing)
  fi
  if [[ -n "$MISSING_VERBS" ]]; then
    edit=(--add-label "$add")
    for l in "${remove[@]}"; do edit+=(--remove-label "$l"); done
    write_labels_at_head pr edit "$PR" --repo "$REPO" "${edit[@]}" || return 1
  else
    # Add the new verdict before removing queue labels. A DELETE for an absent
    # label returns 404, so the final read-back verifies every removal.
    local add_error add_rc=0
    local denial_status='(^HTTP |\(HTTP )(400|401|403|404|405|410|422|429)([):]|$)'
    add_error="$(write_labels_at_head api -X POST "$endpoint" -f "labels[]=$add" 2>&1)" || add_rc=$?
    if [[ "$add_rc" -ne 0 ]]; then
      printf '%s\n' "$add_error" >&2
      if [[ "$add_rc" -eq 125 || "${add_error##*$'\n'}" =~ $denial_status ]]; then LABELS_UNCHANGED=true; fi
      return 1
    fi
    pending=("${remove[@]}")
  fi
  for attempt in 1 2 3; do
    for l in "${pending[@]}"; do
      write_labels_at_head api -X DELETE "$endpoint/${l//:/%3A}" 2>/dev/null || true
    done
    # A lost removal can leave the queue label beside the verdict (#15185).
    # Bypass the label cache and check the head again after reading back.
    names="$(_forge_review_read_run gh api "$endpoint?per_page=100&verify=$RANDOM-$RANDOM-$$" --jq '.[].name' 2>/dev/null)" || {
      echo "post-verdict.sh: the labels of PR #$PR could not be read back to verify the $verdict label transition." >&2
      return 1
    }
    forge_reviewed_head "$REPO" "$PR" "$PINNED_HEAD" >/dev/null || return 1
    pending=()
    for l in "${remove[@]}"; do
      if grep -Fxq "$l" <<<"$names"; then pending+=("$l"); fi
    done
    if ! grep -Fxq "$add" <<<"$names"; then
      echo "post-verdict.sh: after the $verdict verdict on PR #$PR, label $add is missing." >&2
      break
    fi
    (( ${#pending[@]} == 0 )) && return 0
    # The pre-arbitration legacy path has only its single gh pr edit.
    [[ -z "$MISSING_VERBS" && "$attempt" -lt 3 ]] || break
    sleep 0.4
  done
  for l in "${pending[@]}"; do
    echo "post-verdict.sh: after the $verdict verdict on PR #$PR, label $l is still present." >&2
  done
  return 1
}

VL_HELP="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-labels --help 2>/dev/null)" || VL_HELP=""

if [[ "$REPAIR" == true && "$VL_HELP" != *--posted-comment-id* ]]; then
  echo "post-verdict.sh: the label writer cannot fence this saved approval." >&2
  exit 8
fi

record_compat_verdict() {
  local journal="${LOOM_PICK_JOURNAL:-}" line
  [[ "$journal" == /* ]] || return 0
  [[ ! -f "$journal" || "$(wc -c < "$journal")" -le 1048576 ]] || return 0
  # The older verdict-labels verb would record this Applied entry itself.
  line="$(jq -cn --arg pr "$PR" --arg action "${1//-/_}" --arg head "$PINNED_HEAD" '
    {kind: "applied", at: (now | todateiso8601), number: ($pr | tonumber),
     is_pr: true, action: $action, by: "verdict-labels", head_sha: $head}
  ')" || return 0
  (umask 077; printf '%s\n' "$line" >> "$journal") 2>/dev/null || true
}

LABELS_UNCHANGED=false
apply_verdict_labels() {
  local verdict="$1" detail
  local -a repair_pin=()
  if [[ "$REPAIR" == true && "$verdict" == approved ]]; then
    repair_pin=(--posted-comment-id "$REPAIR_ID")
  fi
  if [[ "$VL_HELP" == *--expected-head-sha* && -z "$MISSING_VERBS" ]]; then
    detail="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-labels "$PR" --repo "$REPO" --verdict "$verdict" --expected-head-sha "$PINNED_HEAD" ${repair_pin[@]+"${repair_pin[@]}"} 2>&1)" && return 0
    if [[ "${detail%%$'\n'*}" == "LOOM-VERDICT-LABELS UNCHANGED" ]]; then LABELS_UNCHANGED=true; fi
    printf '%s\n' "${detail%%Repair:*}" >&2
  elif apply_compat_labels "$verdict"; then
    record_compat_verdict "$verdict"
    return 0
  fi
  return 1
}

label_transition_failed() {
  local verdict="$1"
  printf 'post-verdict.sh: the %s verdict on PR #%s is posted, but its label transition did not verify (#10581).\n' "$verdict" "$PR" >&2
  if [[ "$verdict" == approved && -z "$NONCE" ]]; then
    # The verdict belongs to an earlier review, but the live claim belongs to
    # this caller. A delayed repair of that comment must yield to this claim.
    echo "Retry the same post-verdict.sh command while you still hold the live Judge lease. It rechecks the lease, head, CI and review feedback before reusing the existing approval." >&2
  elif [[ "$VL_HELP" == *--repair* && ( "$verdict" != approved || "$VL_HELP" == *--posted-comment-id* ) ]]; then
    printf 'Repair: %s\n' "$(label_repair "$verdict")" >&2
  else
    echo "Update loom-daemon to a version with verdict-labels --repair before repairing the posted verdict." >&2
  fi
}

if [[ -n "$MISSING_VERBS" ]]; then
  # This path predates arbitration and cannot publish independent-review evidence.
  apply_verdict_labels "$VERDICT" || { label_transition_failed "$VERDICT"; exit 8; }
  exit 0
fi

# Cross-host arbitration (#10581), BEFORE any label moves: the lock above orders
# callers on THIS host only, so two hosts can both pass the gate read before either
# writes. Re-read the forge now that the writes are visible: changes-requested
# beats an approval, and of two identical verdicts the lowest comment id stands
# (the other withdraws its comment). An approval stays non-actionable (no loom:pr)
# until this succeeds, so an unreadable arbitration never leaves one live.
# An approval that lost a cross-host race: post the superseding marker, flip the
# labels to changes-requested, exit 7. Used before AND after the label write.
superseded_approval() {
  forge_reviewed_head "$REPO" "$PR" "$PINNED_HEAD" >/dev/null || exit 8
  if [[ "$REPAIR" == true ]]; then
    # The fenced label transition reconciles a newer rejection after a partial repair.
    echo "post-verdict.sh: the saved approval on PR #$PR was SUPERSEDED by a concurrent changes-requested verdict: $1" >&2
    exit 7
  fi
  forge_gh_comment_rl_safe "$REPO" "$PR" "**Approval superseded (#10581)** — $1. A changes-requested verdict at this same head landed concurrently from another Judge; changes-requested wins. Read it, and re-review after the next push.

<!-- loom:verdict-sha sha=$SHA verdict=changes-requested -->" 1 || true
  apply_verdict_labels changes-requested || { label_transition_failed changes-requested; exit 8; }
  echo "post-verdict.sh: the approval on PR #$PR was SUPERSEDED by a concurrent changes-requested verdict at the same head; it does not stand: $1" >&2
  exit 7
}
# #15992: the reconcile re-read SUCCEEDED and did not list this caller's own
# verdict comment, even after the verb's bounded re-reads — the forge's
# read-after-write lag (a listing read right after the post can still come
# back without it). The comment IS on the forge, so re-running this command is
# exactly wrong: inside the lag its dedupe read is just as blind, returns
# PROCEED, and posts a second identical verdict (PR #14046 got two). The
# remedy is the verdict verbs alone, once the lag clears: the reconcile first
# (it withdraws a duplicate, or reports a superseding verdict), and the labels
# only when it exits 0. $1 = the verb's answer, $2 = what became of the approval.
own_verdict_not_visible() {
  printf 'post-verdict.sh: the %s verdict on PR #%s IS POSTED (comment nonce %s) — do NOT post it again. A re-read of the PR'"'"'s comments succeeded but did not list it yet (#15992, read-after-write lag on the forge): %s\n' "$VERDICT" "$PR" "$NONCE" "${1:0:300}" >&2
  echo "$2. Do NOT re-run this command now: inside the lag its dedupe read is just as blind and would post a duplicate verdict comment. Wait ~2 min, then run only these (the labels only when the reconcile exits 0):" >&2
  if [[ "$VL_HELP" != *--repair* || ( "$VERDICT" == approved && "$VL_HELP" != *--posted-comment-id* ) ]]; then
    echo "Update loom-daemon to a version with verdict-labels --repair before running these commands." >&2
  fi
  printf '  loom-daemon forge verdict-reconcile %s --repo %s --verdict %s --sha %s --seen-opposite %s --seen-same-max-id %s --nonce %s &&\n  %s\n' "$PR" "$REPO" "$VERDICT" "$SHA" "$SEEN_OPP" "$SEEN_SAME" "$NONCE" "$(label_repair "$VERDICT")" >&2
}
# #16004: the forge's read-after-write lag (#15992) that CLEARED inside the verb's
# bounded re-reads — the re-read listed this caller's own verdict comment only on
# read N ≥ 2. The verb's answer is then a plain STABLE / PREVAILS plus a
# ` listed-after=N` suffix, so without this line the lag would leave no trace in
# the transcript and OWN_VISIBILITY_* would stay sized from one incident.
# $1 = the verb's answer, $2 = which reconcile gave it. Prints nothing without
# the suffix, and never changes the outcome: the verdict proceeds as before.
listed_after_lag() {
  [[ "$1" =~ listed-after=([0-9]+) ]] || return 0
  echo "post-verdict.sh: the $VERDICT verdict comment on PR #$PR was listed only on read ${BASH_REMATCH[1]} of the $2 reconcile (read-after-write lag on the forge, #16004)" >&2
}
SEEN_OPP=0 SEEN_SAME=0; [[ "$VG_OUT" =~ seen-opposite=([0-9]+) ]] && SEEN_OPP="${BASH_REMATCH[1]}"; [[ "$VG_OUT" =~ seen-same-max-id=([0-9]+) ]] && SEEN_SAME="${BASH_REMATCH[1]}"
RC_RC=0; RC_OUT="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-reconcile "$PR" --repo "$REPO" --verdict "$VERDICT" --sha "$SHA" --seen-opposite "$SEEN_OPP" --seen-same-max-id "$SEEN_SAME" --nonce "$NONCE" 2>&1)" || RC_RC=$?
case "$RC_RC:$RC_OUT" in
  "0:LOOM-VERDICT-RECONCILE STABLE"*|"0:LOOM-VERDICT-RECONCILE PREVAILS"*) listed_after_lag "$RC_OUT" "post-write" ;; # PREVAILS: our labels below win over a rival approval's
  "12:LOOM-VERDICT-RECONCILE DUPLICATE"*)
     if [[ "$REPAIR" == true ]]; then echo "post-verdict.sh: saved approval was a duplicate and was withdrawn." >&2; exit 8; fi
     echo "post-verdict.sh: an identical $VERDICT verdict landed first on PR #$PR at $SHA; this duplicate comment was withdrawn and no labels were touched (#10581): $RC_OUT" >&2; exit 0 ;;
  "11:LOOM-VERDICT-RECONCILE SUPERSEDED"*) superseded_approval "$RC_OUT" ;;
  # Same UNREAD family as a failed read below, but the comment IS posted: never advise re-running this command for it (#15992).
  "1:LOOM-VERDICT-RECONCILE UNREAD OWN-NOT-VISIBLE"*)
     if [[ "$VERDICT" == "approved" ]]; then own_verdict_not_visible "$RC_OUT" "The approval is NOT live (no loom:pr applied)"; exit 8; fi
     own_verdict_not_visible "$RC_OUT" "Its changes-requested label is applied below (the safe side); the cross-host arbitration itself is still pending" ;; # changes-requested: labels below, the safe side
  *) printf 'post-verdict.sh: %s verdict on PR #%s posted, but the cross-host reconcile was unconfirmed (#10581): %s\n' "$VERDICT" "$PR" "${RC_OUT:0:300}" >&2
     if [[ "$VERDICT" == "approved" ]]; then
       echo "This approval is NOT live. Arbitration did not finish." >&2
       label_transition_failed "$VERDICT"
       exit 8
     fi ;; # changes-requested: labels below, the safe side
esac
LABELS_RC=0
apply_verdict_labels "$VERDICT" || LABELS_RC=$?
# Post-label re-arbitration (#10581): the reconcile above ran BEFORE the label
# write, and another host can post a changes-requested verdict in between. Re-read
# after the attempt even if verification failed, because the writes may already
# have removed a rival's changes-requested label. Restore a superseding rejection
# at the pinned head. If arbitration is unreadable, withdraw the unconfirmed
# approval at that head.
if [[ "$VERDICT" == "approved" && "$LABELS_UNCHANGED" != true ]]; then
  CONFIRM_ARGS=()
  if [[ "$CONFIRM_APPROVAL" == true && "$LABELS_RC" -eq 0 && -n "$NONCE" ]]; then
    CONFIRM_ARGS=(--confirm-approval)
  fi
  RC2_RC=0; RC2_OUT="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge verdict-reconcile "$PR" --repo "$REPO" --verdict "$VERDICT" --sha "$PINNED_HEAD" --seen-opposite "$SEEN_OPP" --seen-same-max-id "$SEEN_SAME" --nonce "$NONCE" ${CONFIRM_ARGS[@]+"${CONFIRM_ARGS[@]}"} 2>&1)" || RC2_RC=$?
  if [[ "$CONFIRM_APPROVAL" == false && "$LABELS_RC" -eq 0 && -n "$NONCE" &&
        "$RC2_RC:$RC2_OUT" == "0:LOOM-VERDICT-RECONCILE STABLE"* ]] && ! confirm_compat_approval; then
    RC2_RC=1
    RC2_OUT="LOOM-VERDICT-RECONCILE UNREAD could not verify the approval comment update"
  fi
  case "$RC2_RC:$RC2_OUT" in
    "0:LOOM-VERDICT-RECONCILE STABLE"*|"12:LOOM-VERDICT-RECONCILE DUPLICATE"*) listed_after_lag "$RC2_OUT" "post-label" ;;
    "11:LOOM-VERDICT-RECONCILE SUPERSEDED"*) superseded_approval "$RC2_OUT" ;;
    *) WITHDRAWN="loom:pr was withdrawn; the approval is NOT live"
       if ! withdraw_approval; then
         WITHDRAWN="loom:pr could NOT be withdrawn with a verified review queue. Verify the PR head and latest trusted verdict before correcting labels"
       fi
       if [[ "$RC2_OUT" == "LOOM-VERDICT-RECONCILE UNREAD OWN-NOT-VISIBLE"* ]]; then
         # #15992: the approval comment IS posted (this re-read succeeded without listing it), so the remedy is the verdict verbs later — never this command again.
         own_verdict_not_visible "$RC2_OUT" "$WITHDRAWN"
       else
         echo "post-verdict.sh: the approval on PR #$PR was posted, but post-label re-arbitration was unconfirmed (#10581): ${RC2_OUT:0:300}. $WITHDRAWN." >&2
         label_transition_failed "$VERDICT"
       fi
       exit 8 ;;
  esac
fi
if [[ "$LABELS_RC" -ne 0 ]]; then
  label_transition_failed "$VERDICT"
  exit 8
fi

# --- Release the Judge lease once the verdict is posted (#13264) ------------
# Best-effort: a subagent can skip the prompt's release step, and a surviving
# Judge lease blocks the Doctor's `lease pr claim` (exit 7) until it expires.
# Never fails the verdict: an older binary (exit 2) or any error only warns.
# A saved approval is fenced to the original comment. Its caller owns no lease.
[[ "$REPAIR" == true ]] && exit 0
REL_RC=0
REL_OUT="$("${LOOM_DAEMON_BIN:-loom-daemon}" lease pr release "$PR" --role judge --watch-pid "${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}" 2>&1)" || REL_RC=$?
if [[ "$REL_RC" -ne 0 ]]; then
  echo "post-verdict.sh: WARNING — the $VERDICT verdict on PR #$PR is posted, but releasing the Judge lease failed (exit $REL_RC): ${REL_OUT:0:200}. Release it yourself: loom-daemon lease pr release $PR --role judge --watch-pid ..." >&2
fi
