#!/usr/bin/env bash
# classify-ac-verification.sh - Champion's out-of-band acceptance-criteria gate
# (#6883).
#
# WHY THIS EXISTS
#
# Champion's "Step 4: Verify Issue Auto-Close" converts "PR merged" into "issue
# done". That inference is sound when every acceptance criterion is something CI
# can check. It is UNSOUND when a criterion names a verification the suite
# structurally cannot perform -- a live external source, a real scheduled run,
# or an observation over time. In the incident behind #6883 a filter silently
# dropped items, the regression test FABRICATED the external payload the fix
# assumed, the suite went green, Champion closed the issue, and the item kept
# being dropped on the very next real run. The AC had said, close to verbatim,
# "confirm the dropped item is processed on the next real run" -- and nothing in
# the pipeline noticed that step had never been performed.
#
# This script is the mechanical half of the fix: it reads an issue body, finds
# its acceptance-criteria checklist, and classifies each item as CI-checkable or
# as requiring out-of-band verification, using a fixed, documented phrase
# vocabulary (below) rather than unstructured judgment. It then looks for the
# `<!-- loom:ac-verified sha=<head> -->` evidence marker that a Builder, author,
# or Judge posts to assert the out-of-band step was actually performed.
#
# The prose contract this enforces lives in
# `defaults/.claude/commands/loom/champion-pr-merge.md`, Step 4 -> "Out-of-Band
# Acceptance-Criteria Gate". Keep the OUT_OF_BAND_PHRASES vocabulary below in
# sync with the phrase list documented there -- this is the enforcement side,
# that doc is the human-readable side.
#
# ASYMMETRY OF THE TWO ERROR DIRECTIONS (why the vocabulary is tuned the way it
# is). A false NEGATIVE reproduces the exact incident: an unmet criterion is
# closed out silently and nobody ever learns. A false POSITIVE leaves an issue
# open with a comment naming the criterion, which any human -- or a one-line
# evidence marker -- clears in seconds. The costs are not symmetric, so where a
# phrase is genuinely ambiguous this vocabulary keeps it. What it does NOT do is
# reach for bare words (`live`, `real`, `run`, `verify`, `production`), which
# appear in ordinary engineering prose constantly and would flag nearly every
# issue -- same instruction-shaped-fragment discipline warn-operator-gated.sh
# applies to its own PHRASES vocabulary.
#
# Usage:
#   # Forge mode (what Champion runs):
#   classify-ac-verification.sh --issue <N> [--pr <N>] [--repo <nwo>] [--head-sha <sha>]
#
#   # Hermetic mode (what the tests drive; no forge calls):
#   classify-ac-verification.sh --body-file <path> [--evidence-file <path>] [--head-sha <sha>]
#
# Options:
#   --issue <N>          Issue whose acceptance criteria are classified (forge mode).
#   --pr <N>             PR being merged. Supplies the head SHA the marker must
#                        carry, and its body+comments are searched for the marker
#                        alongside the issue's.
#   --repo <nwo>         Repo owner/name (optional; defaults to the current repo).
#   --head-sha <sha>     Override the head SHA the marker is checked against.
#                        Required in hermetic mode when an evidence file is given.
#   --body-file <path>   Read the issue body from a file instead of the forge.
#   --evidence-file <path>  Read trusted evidence bodies from a file. Callers
#                        exclude route and hold notices before joining bodies.
#   --help,-h            Show this help.
#
# Output (stdout, one tab-separated line per OUT-OF-BAND criterion; silent when
# there are none):
#   <matched phrase>\t<criterion text, whitespace-normalized across wrapped lines>
#
# Exit codes:
#   0  CLEAR         - an AC checklist was found; no item requires out-of-band
#                      verification. Champion closes as it always has.
#   10 NO-AC         - no acceptance-criteria checklist found at all. Champion's
#                      existing purely-mechanical Step 4 behavior is unchanged --
#                      this is the common case and must stay a no-op.
#   11 SATISFIED     - out-of-band criteria found AND a current-SHA
#                      `loom:ac-verified` marker is present. Champion closes.
#   12 UNVERIFIED    - out-of-band criteria found and NO marker. The daemon HOLDS
#                      the close (reopening if GitHub already auto-closed) and
#                      comments, quoting the criteria printed on stdout.
#   13 STALE-MARKER  - out-of-band criteria found; the daemon HOLDS: the marker
#                      exists but its SHA is not the PR's head. The evidence
#                      describes a tree that is not the one being merged.
#   1  ERROR         - usage / precondition / processing failure: NO VERDICT.
#                      The classifier could not run, which says nothing about the
#                      issue: the post-merge close check leaves it as found,
#                      records a WARNING and retries on a later pass (#17154).
#                      "Could not run" is not "the criteria are met", and a hold
#                      needs a verdict.

set -uo pipefail

# Colors (skip when not a TTY).
if [[ -t 2 ]]; then
    RED='\033[0;31m'; NC='\033[0m'
else
    RED=''; NC=''
fi
err() { echo -e "${RED}ERROR: $1${NC}" >&2; }

show_help() {
    sed -n '2,80p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# ---- out-of-band phrase vocabulary (extracted by tests) ----
#
# Instruction-shaped fragments, matched case-insensitively against ONE
# acceptance-criterion item (the bullet plus its wrapped continuation lines,
# joined and whitespace-normalized) with a word boundary on BOTH sides: start
# of item or any non-[a-z0-9] character before the phrase, and end of item or
# any non-[a-z0-9] character after it -- the item is already lowercased, and no
# phrase contains regex metacharacters. So "reproduction run" / "preproduction
# run" do NOT match 'production run' (#13900), and neither does the phrase
# inside a longer word -- "Production runtime", "the real runner" (#17510) --
# while "production run" at item start, "Production run:" and "(production
# run)" still do. The accepted extensions past the phrase are its listed
# inflections (_ac_phrase_inflected_re): a plural `s` for a noun phrase
# (`next runs`, `real pages`, `on real runs`), and the verb forms of a verb
# phrase (`manually confirmed`, `manually verifying`, `live running`), each
# reported under the vocabulary phrase. `_` is a boundary
# character, not an excluded one: a phrase in underscore emphasis (`_next
# run_`) matches (#14004), and so does one after a snake_case identifier
# (`nightly_live run` -- accepted edge, #14004). Grouped by the three failure
# shapes #6883 names; the groups are documentation only -- matching iterates
# the array in declared order so the reported phrase is deterministic for a
# criterion that matches more than one.
#
# DELIBERATELY EXCLUDED bare words, and why: `live` ("live reload"), `real`
# ("real-world example"), `run` ("run the test suite"), `verify` ("verify the
# output"), `production` ("production build"), `manual` ("manual page"),
# `observe` ("observe the invariant"), `end-to-end` (an end-to-end *test* is
# ordinarily CI-checkable). Each of those appears in ordinary acceptance-criteria
# prose constantly; a bare-substring vocabulary built from them would flag
# essentially every issue and train Champion's readers to ignore the gate.
OUT_OF_BAND_PHRASES=(
    # (1) requires a live external source
    'live verification'
    'live run'
    'live source'
    'live site'
    'against the live'
    'against production'
    'production run'
    'real response'
    'real page'
    'real api'
    # (2) requires a real scheduled run
    'real run'
    'next run'
    'scheduled run'
    'cron run'
    # (3) requires an observation over time
    'over the next'
    'observed over'
    'observe over'
    'over a period'
    'in the wild'
    # (4) explicitly declared out-of-band / manual by the author
    'out-of-band'
    'out of band'
    'manual verification'
    'manually verify'
    'verify manually'
    'manually confirm'
)

# Whole-item exemptions from that vocabulary: the `out-of-band` ABSENCE
# DECLARATIONS. An item that states the absence of out-of-band checks is
# classified CI-checkable. Each is applied to the item's entire text -- after
# bullet/checkbox stripping, case-folding and removing ` * _ emphasis
# characters -- and each is anchored and whole-item on purpose: any additional
# text in the same item, and any other phrasing, still goes through the
# vocabulary unchanged.
#
# The absence term (AC_ABSENCE_TERM, #17510) is `none`, `n/a` or
# `not applicable` -- three spellings of "there is no out-of-band step", each of
# which held a merged issue open for saying so.
#
# - OUT_OF_BAND_NONE_RE (#16385): the declaration with its clause,
#   `out-of-band: none; all criteria are ci-checkable` (optional `,`/`.`/`;`
#   after the term, optional trailing `.`), optionally extended by the one
#   clause that leaves it a statement of absence, `or reproducible with the
#   command in the issue` (#17510). Without it the group-4 phrase
#   `out-of-band` matched, and Champion held the close on a fully CI-verified
#   issue (kicad-tools #10971).
# - OUT_OF_BAND_NONE_BARE_RE (#16871): the declaration on its own,
#   `out-of-band: none` (optional whitespace after the colon, one optional
#   trailing `,`/`.`/`;`). The same statement without the clause matched
#   `out-of-band`, and sixteen merged klayout-tools issues were held open and
#   sent to `loom:operator` for a step nobody needed to perform
#   (klayout-tools #9102).
AC_ABSENCE_TERM='(none|n/a|not applicable)'
OUT_OF_BAND_NONE_RE="^out-of-band:[[:space:]]*${AC_ABSENCE_TERM}([,.;][[:space:]]*|[[:space:]]+)all[[:space:]]+criteria[[:space:]]+are[[:space:]]+ci-checkable([[:space:]]+or[[:space:]]+reproducible[[:space:]]+with[[:space:]]+the[[:space:]]+command[[:space:]]+in[[:space:]]+the[[:space:]]+issue)?\.?$"
OUT_OF_BAND_NONE_BARE_RE="^out-of-band:[[:space:]]*${AC_ABSENCE_TERM}[,.;]?$"

# ---- contextual exemptions ----
#
# Quoted wording after a documentation change ends at its closing delimiter.
# Without a delimiter, only the complete PR-opening description from
# klayout-tools #7882 and its short forms exempt the wording.
# shellcheck disable=SC2016 # the backticks delimit Markdown code spans
AC_DOC_CHANGE_RE='^(the (readme(\.md)?|documentation|workflow header comment)( and (blocks/readme\.md|`[^`]+`))?( \([^)]*\))? (is|are) updated to say )'
# shellcheck disable=SC2016 # the backticks delimit Markdown code spans
AC_REPORTED_WORDING_RE='("[^"]*"|`[^`]*`|the scheduled run (proposes|opens) (manifest changes as )?(a|one|exactly one) pr( and a human still reviews/merges)?\.?$)'

# #17273 uses "real runs" to describe the merge path's non-dry-run behavior.
# Require the complete audit-comment assertion: the standalone excerpt, the
# merge path as subject, or the source-file assertion with its flag and output
# clauses. An actor, a dependent clause or a trailing qualification can change
# the meaning. Keep the prefix in the scan so other vocabulary still matches.
# shellcheck disable=SC2016 # the backticks delimit Markdown code spans
AC_AUDIT_COMMENT_RE='^(the merge path |`[a-z0-9_./-]+\.rs` exposes repeatable `--[^`]+`, prints `[^`]+` naming the flag\(s\) and overridden context\(s\), and )?posts the audit comment on real runs\.?$'

# The inflections a vocabulary phrase accepts before its trailing word
# boundary. The boundary stops a phrase matching inside a longer word, so each
# accepted inflection is listed: a noun phrase takes its plural `s`; a verb
# phrase takes its whole verb paradigm, because the pre-#17510 leading-only
# match caught `manually confirmed`, `manually verifying` and `live running`,
# and losing them would close an issue with a genuine manual step (#17511).
#   - `... run` phrases: `runs`, `running` (`Confirmed during live running of
#     the service`). Only the whole word `running`: `runner`, `runners` and
#     `runtime` still fail the trailing boundary.
#   - `manually confirm`: `confirms`, `confirmed`, `confirming`.
#   - `manually verify` / `verify manually`: `verifies`, `verified`,
#     `verifying`.
#   - `observe over`: `observes`, `observing` (`observed over` is its own entry).
# Print the regex fragment; the phrase itself has no regex metacharacters.
_ac_phrase_inflected_re() {
    local phrase="$1"
    case "$phrase" in
        *' run') printf '%s' "${phrase}(s|ning)?" ;;
        'manually confirm') printf '%s' "${phrase}(s|ed|ing)?" ;;
        'manually verify') printf '%s' 'manually verif(y|ies|ied|ying)' ;;
        'verify manually') printf '%s' 'verif(y|ies|ied|ying) manually' ;;
        'observe over') printf '%s' 'observ(e|es|ing) over' ;;
        *) printf '%s' "${phrase}s?" ;;
    esac
}

# Print the first matching phrase in vocabulary order. Return 0 on match,
# 1 on no match, and 2 on a processing error.
_ac_out_of_band_phrase_match() {
    local item="$1" phrase phrase_re lower_item norm scan
    lower_item="$(printf '%s' "$item" | tr '[:upper:]' '[:lower:]')" || return 2
    norm="$(printf '%s' "$lower_item" | tr -d '`*_')" || return 2
    if [[ "$norm" =~ $OUT_OF_BAND_NONE_RE || "$norm" =~ $OUT_OF_BAND_NONE_BARE_RE ]]; then
        return 1
    fi
    scan="$(printf '%s\n' "$lower_item" | sed -E "s@${AC_DOC_CHANGE_RE}${AC_REPORTED_WORDING_RE}@\1 @")" || return 2
    if [[ "$lower_item" =~ $AC_AUDIT_COMMENT_RE ]]; then
        scan="${lower_item%real runs*}"
    fi
    for phrase in "${OUT_OF_BAND_PHRASES[@]}"; do
        phrase_re="$(_ac_phrase_inflected_re "$phrase")" || return 2
        if [[ "$scan" =~ (^|[^a-z0-9])${phrase_re}([^a-z0-9]|$) ]]; then
            printf '%s' "$phrase" || return 2
            return 0
        fi
    done
    return 1
}

# ---- acceptance-criteria checklist extraction (extracted by tests) ----
#
# An "acceptance-criteria checklist" is: every markdown task-list item
# (`- [ ]` / `- [x]` / `* [ ]`, any indentation) that appears under a heading
# whose text contains "acceptance criteria" (case-insensitive), up to the next
# heading of ANY level. This deliberately covers the several headings this fleet
# actually emits -- "## Acceptance Criteria", "## Suggested acceptance criteria",
# "### Sharpened Acceptance Criteria" -- and deliberately does NOT sweep every
# checkbox in the body: `## Test Plan` and `## Dependencies` checklists are other
# roles' machinery (Judge's test-plan posture is explicitly non-blocking) and
# folding them in here would hold issues on steps this gate has no standing to
# gate. A body with no such heading yields no items at all -> exit 10.
#
# A criterion's text is its bullet line plus every following line that is not
# blank, not a new task-list item, and not a heading -- markdown's own wrapped-
# continuation shape, which the Curator's own sharpened ACs use heavily. Lines
# are joined with single spaces and whitespace-collapsed so the reported text is
# one greppable line.
#
# CHECKED BOXES ARE NOT EVIDENCE. A `- [x]` item is classified exactly like
# `- [ ]`. The incident this gate closes is precisely a case where the author who
# checked the box was the person whose assumption was untested; a checkbox
# carries no author, no timestamp, and no tree binding. The `loom:ac-verified`
# marker does carry all three, and it is the only thing that satisfies this gate.
_extract_ac_items() {
    local body="$1"
    printf '%s\n' "$body" | awk '
        function flush() {
            if (buf != "") {
                gsub(/[[:space:]]+/, " ", buf)
                sub(/^ /, "", buf); sub(/ $/, "", buf)
                if (buf != "") print buf
            }
            buf = ""
        }
        # Heading: enter/leave the AC section, and always terminate a pending
        # item. `#+` rather than `#{1,6}` -- interval expressions are not
        # portable across every awk this fleet runs on, and no markdown line
        # starting with seven or more `#` is anything but a heading anyway.
        /^[[:space:]]*#+[[:space:]]/ {
            flush()
            heading = tolower($0)
            in_ac = (heading ~ /acceptance criteria/) ? 1 : 0
            next
        }
        in_ac == 0 { next }
        # New task-list item.
        /^[[:space:]]*[-*][[:space:]]+\[[ xX]\]/ {
            flush()
            line = $0
            sub(/^[[:space:]]*[-*][[:space:]]+\[[ xX]\][[:space:]]*/, "", line)
            buf = line
            next
        }
        # Blank line ends the current item.
        /^[[:space:]]*$/ { flush(); next }
        # Any other non-blank line continues the current item (wrapped bullet).
        { if (buf != "") buf = buf " " $0 }
        END { flush() }
    '
}

# ---- evidence marker (extracted by tests) ----
#
# `<!-- loom:ac-verified sha=<head> -->`, modeled on judge.md's
# `<!-- loom:verdict-sha sha=... verdict=... -->` (#5686) and anchored the same
# way extract-capability-markers.sh anchors its own (the #4840 anchoring
# rule): the full `<!-- ... -->` comment form with a HEX sha, so prose that
# merely quotes the syntax with a `<head>` placeholder can never be mistaken for
# a live marker. Prints every marker SHA found, one per line.
_extract_ac_verified_shas() {
    local markers rc
    markers="$(grep -oiE '<!--[[:space:]]*loom:ac-verified[[:space:]]+sha=[0-9a-fA-F]{7,40}[[:space:]]*-->' <<<"$1")"
    rc=$?
    case "$rc" in
        0) ;;
        1) return 0 ;; # grep found no markers
        *) return "$rc" ;;
    esac
    printf '%s\n' "$markers" \
        | sed -E 's/.*[sS][hH][aA]=([0-9a-fA-F]{7,40}).*/\1/' \
        | tr '[:upper:]' '[:lower:]'
}

# ---- core (extracted by tests) ----
# Classify $BODY against $EVIDENCE/$HEAD_SHA. Prints out-of-band criteria to
# stdout; returns the exit code documented in the header.
_classify_ac() {
    local items item phrase rc report=""

    items="$(_extract_ac_items "$BODY")" || return 1
    if [[ -z "$items" ]]; then
        return 10
    fi

    while IFS= read -r item; do
        [[ -n "$item" ]] || continue
        phrase="$(_ac_out_of_band_phrase_match "$item")"
        rc=$?
        case "$rc" in
            0) report+="$phrase"$'\t'"$item"$'\n' ;;
            1) ;;
            *) return 1 ;;
        esac
    done <<<"$items"

    if [[ -z "$report" ]]; then
        return 0
    fi

    local marker_shas head_sha sha verdict=12
    marker_shas="$(_extract_ac_verified_shas "$EVIDENCE")" || return 1
    if [[ -n "$marker_shas" ]]; then
        verdict=13
        head_sha="$(printf '%s' "$HEAD_SHA" | tr '[:upper:]' '[:lower:]')" || return 1
        while IFS= read -r sha; do
            # Accept an abbreviated SHA in either direction.
            if [[ -n "$head_sha" && -n "$sha" && ( "$head_sha" == "$sha"* || "$sha" == "$head_sha"* ) ]]; then
                verdict=11
                break
            fi
        done <<<"$marker_shas"
    fi
    printf '%s' "$report" || return 1
    return "$verdict"
}

# Filter whole records before flattening the trusted listing. A route or hold
# notice quotes criteria, and older notices can contain a literal marker.
_fetch_ac_evidence() {
    # requires-daemon: forge optional   An unavailable trust filter supplies no evidence.
    "${LOOM_DAEMON_BIN:-loom-daemon}" forge trusted-comments --fetch "$@" 2>/dev/null |
        jq -r '.[] | .body | strings |
            select(startswith("<!-- loom:ac-route ") or startswith("<!-- champion:ac-hold ") | not)'
}

# ---- arg parsing ----
ISSUE=""
PR=""
REPO_NWO=""
HEAD_SHA=""
BODY_FILE=""
EVIDENCE_FILE=""
BODY=""
EVIDENCE=""

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --issue)         ISSUE="${2:-}"; shift 2 ;;
            --pr)            PR="${2:-}"; shift 2 ;;
            --repo)          REPO_NWO="${2:-}"; shift 2 ;;
            --head-sha)      HEAD_SHA="${2:-}"; shift 2 ;;
            --body-file)     BODY_FILE="${2:-}"; shift 2 ;;
            --evidence-file) EVIDENCE_FILE="${2:-}"; shift 2 ;;
            --help|-h)       show_help; exit 0 ;;
            --*)             err "Unknown flag: $1"; exit 1 ;;
            *)               err "Unexpected argument: $1"; exit 1 ;;
        esac
    done

    if [[ -n "$BODY_FILE" ]]; then
        if [[ ! -f "$BODY_FILE" ]]; then
            err "--body-file not found: $BODY_FILE"
            exit 1
        fi
        BODY="$(cat "$BODY_FILE")" || exit 1
        if [[ -n "$EVIDENCE_FILE" ]]; then
            if [[ ! -f "$EVIDENCE_FILE" ]]; then
                err "--evidence-file not found: $EVIDENCE_FILE"
                exit 1
            fi
            EVIDENCE="$(cat "$EVIDENCE_FILE")" || exit 1
        fi
    elif [[ -n "$ISSUE" ]]; then
        REPO_ARGS=()
        [[ -n "$REPO_NWO" ]] && REPO_ARGS=(--repo "$REPO_NWO")

        BODY="$(gh issue view "$ISSUE" "${REPO_ARGS[@]}" --json body -q '.body' 2>/dev/null)" || {
            err "could not read issue #$ISSUE"
            exit 1
        }
        # Evidence may live on the issue's comments OR on the merged PR (body or
        # comments), and counts only from a TRUSTED author (#9548: an outsider's
        # marker is prose; the PR body only when the PR's author is trusted).
        EVIDENCE="$(_fetch_ac_evidence "$ISSUE" "${REPO_ARGS[@]}" || echo '')"
        if [[ -n "$PR" ]]; then
            EVIDENCE="$EVIDENCE
$(_fetch_ac_evidence "$PR" --with-body "${REPO_ARGS[@]}" || echo '')"
            if [[ -z "$HEAD_SHA" ]]; then
                HEAD_SHA="$(gh pr view "$PR" "${REPO_ARGS[@]}" --json headRefOid -q '.headRefOid' 2>/dev/null || echo '')"
            fi
        fi
    else
        err "Usage: classify-ac-verification.sh --issue <N> [--pr <N>] [--repo <nwo>] | --body-file <path> [--evidence-file <path>] [--head-sha <sha>]"
        exit 1
    fi

    _classify_ac
    exit $?
fi
