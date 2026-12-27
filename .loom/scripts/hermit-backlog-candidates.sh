#!/usr/bin/env bash
# hermit-backlog-candidates.sh - Threshold gate and candidate filter for Hermit
# Backlog-Pruning Mode (issue #17266).
#
# Resolves hermit.backlogPrune.{threshold,maxPerPass,mode} via `loom-daemon
# config get` (falling back to lib/config-resolver.sh and safe defaults), reads
# open non-PR issues and open PRs via REST (`gh api --paginate`, never GraphQL),
# and emits a JSON payload of eligible lowest-value pruning candidates sorted
# oldest-updated_at first.
#
# requires-daemon: config optional   falls back to lib/config-resolver.sh / defaults when loom-daemon is absent or predates `config get`
# requires-daemon: forge optional   a digest marker is ignored if its author cannot be verified by `forge trusted-comments`
#
# Usage:
#   hermit-backlog-candidates.sh [--issues-file <path>] [--prs-file <path>] [--repo <owner/repo>]
#   hermit-backlog-candidates.sh --help
#
# Environment overrides (useful for offline unit testing):
#   HERMIT_BACKLOG_PRUNE_THRESHOLD     Non-negative int (default: 100; 0 disables)
#   HERMIT_BACKLOG_PRUNE_MAX_PER_PASS  Positive int (default: 5)
#   HERMIT_BACKLOG_PRUNE_MODE          "propose" (default) or "close"; any other
#                                      value fails closed to "propose"
#
# Exit codes:
#   0 - Backlog-Pruning Mode active (threshold > 0 and open_count >= threshold);
#       structured JSON emitted on stdout.
#   1 - Disabled (threshold == 0) or open_count < threshold; status on stderr,
#       nothing on stdout. Hermit should proceed with normal code-bloat pass.
#   2 - Error (bad args, missing jq, failed open-issue or open-PR fetch, invalid
#       JSON). Fail-closed: nothing emitted on stdout, diagnostic on stderr.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

if [[ -r "$SCRIPT_DIR/lib/repo-root.sh" ]]; then
    # shellcheck source=lib/repo-root.sh
    source "$SCRIPT_DIR/lib/repo-root.sh"
fi
if [[ -r "$SCRIPT_DIR/lib/locate-daemon-bin.sh" ]]; then
    # shellcheck source=lib/locate-daemon-bin.sh
    source "$SCRIPT_DIR/lib/locate-daemon-bin.sh"
fi
if [[ -r "$SCRIPT_DIR/lib/config-resolver.sh" ]]; then
    # shellcheck source=lib/config-resolver.sh
    source "$SCRIPT_DIR/lib/config-resolver.sh"
fi

DEFAULT_THRESHOLD=100
DEFAULT_MAX_PER_PASS=5
DEFAULT_MODE="propose"

ISSUES_FILE=""
PRS_FILE=""
REPO_NWO=""

usage() {
    sed -n '/^# Usage:/,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --issues-file)
            [[ $# -ge 2 ]] || { echo "hermit-backlog-candidates: --issues-file requires a path" >&2; exit 2; }
            ISSUES_FILE="$2"
            shift 2
            ;;
        --prs-file)
            [[ $# -ge 2 ]] || { echo "hermit-backlog-candidates: --prs-file requires a path" >&2; exit 2; }
            PRS_FILE="$2"
            shift 2
            ;;
        --repo)
            [[ $# -ge 2 ]] || { echo "hermit-backlog-candidates: --repo requires owner/repo" >&2; exit 2; }
            REPO_NWO="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "hermit-backlog-candidates: unknown argument '$1' (try --help)" >&2
            exit 2
            ;;
    esac
done

if ! command -v jq >/dev/null 2>&1; then
    echo "hermit-backlog-candidates: required tool 'jq' not found on PATH" >&2
    exit 2
fi

if declare -F _find_repo_root >/dev/null 2>&1; then
    REPO_ROOT="$(_find_repo_root 2>/dev/null || pwd)"
else
    REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
fi

DAEMON_BIN=""
if declare -F loom_locate_daemon_bin >/dev/null 2>&1; then
    DAEMON_BIN="$(LOOM_LOCATE_DAEMON_BIN_QUIET=1 loom_locate_daemon_bin "$REPO_ROOT" 2>/dev/null || true)"
elif command -v loom-daemon >/dev/null 2>&1; then
    DAEMON_BIN="$(command -v loom-daemon)"
fi
# The digest author check runs from REPO_ROOT, so a relative path must not move.
if [[ "$DAEMON_BIN" == */* && "$DAEMON_BIN" != /* ]]; then
    DAEMON_BIN="$PWD/$DAEMON_BIN"
fi

# resolve_config_key <dotted.key> <default> <env_override>
resolve_config_key() {
    local key="$1" default_val="$2" env_val="${3:-}"
    if [[ -n "$env_val" ]]; then
        printf '%s\n' "$env_val"
        return 0
    fi

    local raw="" rc=0 found="" val=""
    if [[ -n "$DAEMON_BIN" && -x "$DAEMON_BIN" ]]; then
        raw="$("$DAEMON_BIN" config get --workspace "$REPO_ROOT" "$key" 2>/dev/null)" || rc=$?
        if [[ "$rc" -eq 0 || "$rc" -eq 1 ]] && [[ -n "$raw" ]] \
            && jq -e 'type == "object" and has("found")' >/dev/null 2>&1 <<<"$raw"; then
            found="$(jq -r 'if .found == true then "true" else "false" end' <<<"$raw" 2>/dev/null || echo "false")"
            if [[ "$found" == "true" ]]; then
                val="$(jq -r 'if (.value | type) == "string" or (.value | type) == "number" or (.value | type) == "boolean" then (.value | tostring) else "" end' <<<"$raw" 2>/dev/null || true)"
                if [[ -n "$val" ]]; then
                    printf '%s\n' "$val"
                    return 0
                fi
            fi
            printf '%s\n' "$default_val"
            return 0
        fi
    fi

    if declare -F loom_config_get >/dev/null 2>&1; then
        local fallback_val=""
        if fallback_val="$(loom_config_get "$REPO_ROOT" "$key" "$default_val" 2>/dev/null)" && [[ -n "$fallback_val" ]]; then
            printf '%s\n' "$fallback_val"
            return 0
        fi
    fi

    printf '%s\n' "$default_val"
}

raw_threshold="$(resolve_config_key "hermit.backlogPrune.threshold" "$DEFAULT_THRESHOLD" "${HERMIT_BACKLOG_PRUNE_THRESHOLD:-}")"
if [[ "$raw_threshold" =~ ^[0-9]+$ ]]; then
    THRESHOLD=$((10#$raw_threshold))
else
    echo "hermit-backlog-candidates: invalid hermit.backlogPrune.threshold '$raw_threshold'; defaulting to $DEFAULT_THRESHOLD" >&2
    THRESHOLD="$DEFAULT_THRESHOLD"
fi

raw_max_per_pass="$(resolve_config_key "hermit.backlogPrune.maxPerPass" "$DEFAULT_MAX_PER_PASS" "${HERMIT_BACKLOG_PRUNE_MAX_PER_PASS:-}")"
if [[ "$raw_max_per_pass" =~ ^[0-9]+$ ]] && (( 10#$raw_max_per_pass > 0 )); then
    MAX_PER_PASS=$((10#$raw_max_per_pass))
else
    echo "hermit-backlog-candidates: invalid hermit.backlogPrune.maxPerPass '$raw_max_per_pass'; defaulting to $DEFAULT_MAX_PER_PASS" >&2
    MAX_PER_PASS="$DEFAULT_MAX_PER_PASS"
fi

raw_mode="$(resolve_config_key "hermit.backlogPrune.mode" "$DEFAULT_MODE" "${HERMIT_BACKLOG_PRUNE_MODE:-}")"
case "$raw_mode" in
    propose|close)
        MODE="$raw_mode"
        ;;
    *)
        echo "hermit-backlog-candidates: unrecognized hermit.backlogPrune.mode '$raw_mode'; failing closed to '$DEFAULT_MODE'" >&2
        MODE="$DEFAULT_MODE"
        ;;
esac

if (( THRESHOLD == 0 )); then
    echo "hermit-backlog-candidates: backlog-pruning mode disabled (hermit.backlogPrune.threshold=0)" >&2
    exit 1
fi

get_repo_nwo() {
    if [[ -n "$REPO_NWO" ]]; then
        printf '%s\n' "$REPO_NWO"
        return 0
    fi
    local url nwo
    if ! url="$(git -C "$REPO_ROOT" remote get-url origin 2>&1)"; then
        echo "hermit-backlog-candidates: failed to resolve origin remote URL: $url" >&2
        return 1
    fi
    url="${url%.git}"
    url="${url%/}"
    nwo="$(printf '%s' "$url" | grep -oE '[^/:]+/[^/]+$')" || true
    if [[ -z "$nwo" ]]; then
        echo "hermit-backlog-candidates: could not parse owner/repo from remote URL: $url" >&2
        return 1
    fi
    printf '%s\n' "$nwo"
}

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

RAW_ISSUES="$WORK_DIR/raw-issues.json"
FLAT_ISSUES="$WORK_DIR/issues.json"
RAW_PRS="$WORK_DIR/raw-prs.json"
FLAT_PRS="$WORK_DIR/prs.json"

RESOLVED_NWO=""
resolve_nwo_once() {
    if [[ -z "$RESOLVED_NWO" ]]; then
        if ! RESOLVED_NWO="$(get_repo_nwo)"; then
            exit 2
        fi
    fi
}

# Fetch or load open issues (REST-first, multi-page array flattening, exclude PRs).
if [[ -n "$ISSUES_FILE" ]]; then
    if [[ ! -f "$ISSUES_FILE" || ! -r "$ISSUES_FILE" ]]; then
        echo "hermit-backlog-candidates: issues file not readable: $ISSUES_FILE" >&2
        exit 2
    fi
    ISSUES_SRC="$ISSUES_FILE"
else
    if ! command -v gh >/dev/null 2>&1; then
        echo "hermit-backlog-candidates: required tool 'gh' not found on PATH" >&2
        exit 2
    fi
    resolve_nwo_once
    if ! gh api --paginate "repos/${RESOLVED_NWO}/issues?state=open&per_page=100" >"$RAW_ISSUES" 2>"$WORK_DIR/gh-issues.err"; then
        # REST /issues also returns PRs: they are dropped by the `.pull_request == null` jq pass below (#9929).
        echo "hermit-backlog-candidates: failed to fetch open issues via REST: $(cat "$WORK_DIR/gh-issues.err")" >&2
        exit 2
    fi
    ISSUES_SRC="$RAW_ISSUES"
fi

if ! jq -s 'map(if type == "array" then . else [.] end) | add // [] | [.[] | select(type == "object" and .pull_request == null and (.number | type) == "number")]' \
    "$ISSUES_SRC" >"$FLAT_ISSUES" 2>"$WORK_DIR/jq-issues.err"; then
    echo "hermit-backlog-candidates: failed to parse open issues JSON: $(cat "$WORK_DIR/jq-issues.err")" >&2
    exit 2
fi

OPEN_COUNT="$(jq 'length' "$FLAT_ISSUES")"
if (( OPEN_COUNT < THRESHOLD )); then
    echo "hermit-backlog-candidates: open issue count ($OPEN_COUNT) is below threshold ($THRESHOLD); skipping backlog-pruning mode" >&2
    exit 1
fi

# Fetch or load open PRs (REST-first, fail-closed on any error).
if [[ -n "$PRS_FILE" ]]; then
    if [[ ! -f "$PRS_FILE" || ! -r "$PRS_FILE" ]]; then
        echo "hermit-backlog-candidates: open-PR file not readable (fail-closed): $PRS_FILE" >&2
        exit 2
    fi
    PRS_SRC="$PRS_FILE"
else
    if ! command -v gh >/dev/null 2>&1; then
        echo "hermit-backlog-candidates: required tool 'gh' not found on PATH (fail-closed)" >&2
        exit 2
    fi
    resolve_nwo_once
    if ! gh api --paginate "repos/${RESOLVED_NWO}/pulls?state=open&per_page=100" >"$RAW_PRS" 2>"$WORK_DIR/gh-prs.err"; then
        echo "hermit-backlog-candidates: failed to fetch open PRs via REST (fail-closed): $(cat "$WORK_DIR/gh-prs.err")" >&2
        exit 2
    fi
    PRS_SRC="$RAW_PRS"
fi

if ! jq -s 'map(if type == "array" then . else [.] end) | add // [] | [.[] | select(type == "object")]' \
    "$PRS_SRC" >"$FLAT_PRS" 2>"$WORK_DIR/jq-prs.err"; then
    echo "hermit-backlog-candidates: failed to parse open PRs JSON (fail-closed): $(cat "$WORK_DIR/jq-prs.err")" >&2
    exit 2
fi

# File-only callers may have neither --repo nor an origin. Bare references
# still resolve in that case.
if [[ -z "$RESOLVED_NWO" ]]; then
    RESOLVED_NWO="$(get_repo_nwo 2>/dev/null || true)"
fi

# Authenticate only rows with Champion's leading marker. Keep the REST author
# metadata intact for the daemon's trust policy, which it reads from its working
# directory: run it in the selected project, not wherever the caller stands.
MARKED_ISSUES="$WORK_DIR/marked-issues.json"
jq -c 'map(select(.body | strings | startswith("<!-- champion:merge-risk-hold-digest -->"))) | select(length > 0)' \
    "$FLAT_ISSUES" >"$MARKED_ISSUES"
TRUSTED_DIGEST_NUMS='[]'
if [[ -s "$MARKED_ISSUES" ]]; then
    if [[ -z "$DAEMON_BIN" ]] || ! TRUSTED_DIGEST_NUMS="$( (cd "$REPO_ROOT" && "$DAEMON_BIN" forge trusted-comments) <"$MARKED_ISSUES" | jq -ce 'map(.number)')"; then
        echo "hermit-backlog-candidates: could not verify digest authors; ignoring digest markers" >&2
        TRUSTED_DIGEST_NUMS='[]'
    fi
fi

# Filter protected issues, open-PR-linked issues, and dependencies cited by
# protected open issues; emit sorted candidate list.
jq -n \
    --slurpfile issues "$FLAT_ISSUES" \
    --slurpfile prs "$FLAT_PRS" \
    --arg repo "$RESOLVED_NWO" \
    --argjson trusted_digests "$TRUSTED_DIGEST_NUMS" \
    --argjson threshold "$THRESHOLD" \
    --argjson max_per_pass "$MAX_PER_PASS" \
    --arg mode "$MODE" \
    '
    def protected_labels:
        [
            "loom:building",
            "loom:important",
            "loom:very-important",
            "loom:epic",
            "loom:epic-phase",
            "loom:frozen",
            "loom:operator",
            "loom:operator-only",
            "loom:evaluating",
            "loom:curating",
            "loom:blocked"
        ];

    def issue_label_names:
        [ (.labels // [])[]
          | if type == "object" then (.name // empty)
            elif type == "string" then .
            else empty
            end
        ];

    def is_this_repo: ascii_downcase == ($repo | ascii_downcase);

    def extract_keyword_nums($kw):
        "(?:[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)?#[0-9]+\\b" as $ref
        | "(?:[ \\t]*,[ \\t]*(?:and[ \\t]+)?|[ \\t]+and[ \\t]+)" as $separator
        | ("(?:" + $kw + ")[*_`]*[ \\t]*:?[*_`]*[ \\t]*") as $keyword
        | ($ref + "(?:" + $separator + $ref + ")*") as $list
        # Consume standalone refs whole (e.g. owner/fixes#33). Only a list
        # introduced by a keyword produces a capture.
        | [ tostring
            | scan("\\b(?:" + $ref + "|" + $keyword + "(" + $list + "))"; "i")
            | .[0] | strings | scan($ref) | split("#")
            | select(.[0] == "" or (.[0] | is_this_repo))
            | .[1] | tonumber
          ];

    def pr_linked_issue_nums:
        [ .[]
          | (
              ((.title // "") | extract_keyword_nums("close[sd]?|fix(?:e[sd])?|resolve[sd]?"))
              + ((.body // "") | extract_keyword_nums("close[sd]?|fix(?:e[sd])?|resolve[sd]?"))
              + [ ((.head.ref // "") | scan("(?:^|/)issue-([0-9]+)(?:[-/]|$)"; "i") | .[0] | tonumber) ]
              + [ ((.closingIssuesReferences // .closing_issues_references // [])[]?
                   | if type != "object" then .
                     elif .repository.owner.login == null
                       or ("\(.repository.owner.login)/\(.repository.name)" | is_this_repo) then .number
                     else empty
                     end
                   | select(type == "number")) ]
            )[]
        ] | unique;

    def dep_issue_nums:
        ((.body // "") | extract_keyword_nums("blocked[ \\t]+by|depends[ \\t]+on|requires"));

    def num_set:
        reduce .[] as $n ({}; .[$n | tostring] = true);

    ($issues[0] // []) as $all_issues
    | ($prs[0] // []) as $all_prs
    | (protected_labels | reduce .[] as $l ({}; .[$l] = true)) as $prot_label_set
    | ($all_prs | pr_linked_issue_nums | num_set) as $pr_linked_set
    | [ $all_issues[]
        | select(
            ($pr_linked_set[.number | tostring] // false)
            or (issue_label_names | any($prot_label_set[.] // false))
          )
      ] as $directly_protected
    | (([ $directly_protected[] | .number ] + $trusted_digests) | num_set) as $direct_set
    | ([ $directly_protected[] | dep_issue_nums[] ] | num_set) as $dep_set
    | [ $all_issues[]
        | select(
            ($direct_set[.number | tostring] // false)
            or ($dep_set[.number | tostring] // false)
          )
      ] as $protected_issues
    | ( [ $all_issues[]
          | select(
              (($direct_set[.number | tostring] // false) | not)
              and (($dep_set[.number | tostring] // false) | not)
            )
        ]
        | sort_by(.updated_at // "", .number)
        | map({
            number: .number,
            title: (.title // ""),
            created_at: (.created_at // ""),
            updated_at: (.updated_at // ""),
            labels: issue_label_names,
            comments: (
                if (.comments | type) == "number" then .comments
                elif (.comments | type) == "array" then (.comments | length)
                else 0
                end
            ),
            url: (.html_url // .url // "")
        })
      ) as $candidates
    | {
        open_count: ($all_issues | length),
        protected_count: ($protected_issues | length),
        eligible_count: ($candidates | length),
        threshold: $threshold,
        mode: $mode,
        max_per_pass: $max_per_pass,
        candidates: $candidates
      }
    '
