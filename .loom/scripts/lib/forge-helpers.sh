#!/usr/bin/env bash
# forge-helpers.sh - Forge-agnostic helpers for shell scripts
#
# Provides forge detection and API dispatch functions that allow
# Loom's shell scripts to work with both GitHub and Gitea.
#
# Usage:
#   source "$(dirname "${BASH_SOURCE[0]}")/lib/forge-helpers.sh"
#   forge_detect   # sets FORGE_TYPE to "github" or "gitea"
#
# Environment Variables:
#   LOOM_FORGE_TYPE              - Override forge detection ("github" or "gitea")
#   GITEA_TOKEN                  - API token / password for Gitea authentication
#   GITEA_URL                    - Base URL for Gitea instance (e.g. "https://gitea.example.com")
#   GITEA_USERNAME               - If set, use HTTP Basic Auth (username + password)
#                                  instead of token auth. Password is taken from
#                                  GITEA_TOKEN. Requires an https:// URL unless
#                                  LOOM_ALLOW_INSECURE_BASIC_AUTH=1.
#   LOOM_ALLOW_INSECURE_BASIC_AUTH - Set to 1 to permit Basic Auth over http://
#                                    (not recommended; for air-gapped LAN only).
#
# Forge detection priority:
#   1. LOOM_FORGE_TYPE env var
#   2. Resolved config (config-resolver tier chain) forge.type (if not "auto")
#   3. Auto-detect from git remote origin URL
#   4. Default to "github"
#
# Config root resolution (#4062, decision recorded in epic #4081): the
# resolved-config root is $REPO_ROOT (env) > $WORKSPACE_ROOT (env) > the
# CANONICAL repo root via `git rev-parse --git-common-dir` — never the
# worktree CWD. This mirrors spawn-claude.sh's #3938 precedent: forge auth is
# exactly the kind of thing that must not silently resolve against the wrong
# (worktree-local) directory.

set -euo pipefail

# ${BASH_SOURCE[0]:-$0} (not bare ${BASH_SOURCE[0]}) -- the bash+zsh-portable
# self-path idiom from #3680. Slash commands (champion-reference.md,
# champion-pr-merge.md) `source` this file DIRECTLY into the invoking shell
# via an absolute path, which on macOS is often zsh (the Bash tool's default
# shell). Under zsh, BASH_SOURCE is unset, so a bare ${BASH_SOURCE[0]}
# resolves to the shell's CWD instead of this lib dir and the source below
# fails (zsh sets $0 to the sourced file's own path, which recovers it).
_LOOM_FORGE_HELPERS_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
# shellcheck source=./config-resolver.sh
source "$_LOOM_FORGE_HELPERS_LIB_DIR/config-resolver.sh"
# shellcheck source=./locate-daemon-bin.sh
source "$_LOOM_FORGE_HELPERS_LIB_DIR/locate-daemon-bin.sh"
# shellcheck source=./bounded-run.sh
# bounded_run (#13927): the formal-review reads at the bottom of this file
# run `gh` under a hard wall-clock budget, because on a loaded multi-sweep
# host a fraction of `gh` invocations block indefinitely rather than erroring
# and an unbounded read inside a command substitution wedges the whole verdict
# chain (see lib/bounded-run.sh's header for the signal-deferral mechanics).
# A missing lib is an install defect that must not break the dozens of
# unrelated scripts sourcing this file: the review reads then degrade to the
# unbounded pre-#13927 behaviour via _forge_review_read_run's guard.
if [[ -f "$_LOOM_FORGE_HELPERS_LIB_DIR/bounded-run.sh" ]]; then
  source "$_LOOM_FORGE_HELPERS_LIB_DIR/bounded-run.sh"
fi

# --- Forge Detection ---

# Global forge state (set by forge_detect)
FORGE_TYPE=""
_GITEA_BASE_URL=""
_GITEA_TOKEN=""
_GITEA_USERNAME=""

# _forge_config_root -> echoes the root to resolve config from.
# Precedence: $REPO_ROOT (env) > $WORKSPACE_ROOT (env) > canonical repo root
# via `git rev-parse --git-common-dir` (parent of the common .git dir — works
# identically from the main checkout or any linked worktree) > "." as a last
# resort when git itself is unavailable (e.g. not inside a git repo).
_forge_config_root() {
  if [[ -n "${REPO_ROOT:-}" ]]; then
    echo "$REPO_ROOT"
    return 0
  fi
  if [[ -n "${WORKSPACE_ROOT:-}" ]]; then
    echo "$WORKSPACE_ROOT"
    return 0
  fi

  local git_common_dir
  if git_common_dir="$(git rev-parse --git-common-dir 2>/dev/null)"; then
    if [[ "$git_common_dir" != /* ]]; then
      git_common_dir="$(cd "$git_common_dir" && pwd)"
    fi
    dirname "$git_common_dir"
    return 0
  fi

  echo "."
}

# _forge_resolve_config <root> -> the resolved effective config JSON, or the
# resolver's own status with one diagnostic line on stderr (#15793).
#
# The shared loom_resolve_config_checked (#15873), under this file's own name
# so the diagnostic keeps naming forge-helpers. loom_resolve_config fails only
# when jq itself does (a missing jq soft-fails to '{}'), and jq's raw stderr
# ("Argument list too long") names neither the failed step nor the root:
# create-issue.sh exited 126 with nothing to act on. Fail closed -- never fall
# back to '{}' or "auto".
_forge_resolve_config() {
  loom_resolve_config_checked "$1" "forge-helpers"
}

# Detect forge type from environment, config, or remote URL.
# Sets FORGE_TYPE to "github" or "gitea".
# For Gitea, also sets _GITEA_BASE_URL and _GITEA_TOKEN.
forge_detect() {
  # Already detected
  if [[ -n "$FORGE_TYPE" ]]; then
    return 0
  fi

  # 1. Environment variable override
  local env_val="${LOOM_FORGE_TYPE:-}"
  if [[ -n "$env_val" ]]; then
    local env_lower
    env_lower=$(echo "$env_val" | tr '[:upper:]' '[:lower:]')
    case "$env_lower" in
      github) FORGE_TYPE="github"; return 0 ;;
      gitea)  _load_gitea_config || return $?; FORGE_TYPE="gitea"; return 0 ;;
    esac
  fi

  # Resolve the merged effective config ONCE per invocation (config-resolver,
  # #4062) and reuse it below for both the forge.type check and the
  # forge.gitea.url autodetect fallback — never re-merge the tier chain per
  # key within a single call.
  local _forge_root _forge_cfg
  _forge_root=$(_forge_config_root)
  _forge_cfg=$(_forge_resolve_config "$_forge_root") || return $?

  # 2. Resolved config — forge.type (if not "auto")
  if command -v jq >/dev/null 2>&1; then
    local config_type
    config_type=$(echo "$_forge_cfg" | jq -r '.forge.type // "auto"' 2>/dev/null || echo "auto")
    local config_lower
    config_lower=$(echo "$config_type" | tr '[:upper:]' '[:lower:]')
    case "$config_lower" in
      github) FORGE_TYPE="github"; return 0 ;;
      gitea)  _load_gitea_config || return $?; FORGE_TYPE="gitea"; return 0 ;;
    esac
  fi

  # 3. Auto-detect from git remote URL
  local remote_url
  remote_url=$(git remote get-url origin 2>/dev/null || echo "")
  if [[ -n "$remote_url" ]]; then
    local host
    host=$(_extract_host "$remote_url")
    if [[ "$host" == "github.com" ]]; then
      FORGE_TYPE="github"
      return 0
    fi
    # Check if host matches configured Gitea URL
    if command -v jq >/dev/null 2>&1; then
      local gitea_url
      gitea_url=$(echo "$_forge_cfg" | jq -r '.forge.gitea.url // ""' 2>/dev/null || echo "")
      if [[ -n "$gitea_url" ]]; then
        local gitea_host
        gitea_host=$(_extract_host "$gitea_url")
        if [[ "$host" == "$gitea_host" ]]; then
          _load_gitea_config || return $?
          FORGE_TYPE="gitea"
          return 0
        fi
      fi
    fi
  fi

  # 4. Default to GitHub
  FORGE_TYPE="github"
}

# Extract hostname from a URL (SSH or HTTPS)
_extract_host() {
  local url="$1"
  # SSH: git@host:owner/repo.git
  if [[ "$url" =~ ^git@([^:]+): ]]; then
    echo "${BASH_REMATCH[1]}"
    return
  fi
  # HTTPS: https://host/...
  if [[ "$url" =~ ^https?://([^/]+) ]]; then
    echo "${BASH_REMATCH[1]}"
    return
  fi
  echo ""
}

# Load Gitea configuration (URL, token/password, and optional username for Basic Auth)
_load_gitea_config() {
  # Token: env var first, then config
  _GITEA_TOKEN="${GITEA_TOKEN:-}"

  # URL: env var first, then config
  _GITEA_BASE_URL="${GITEA_URL:-}"

  # Username: env var first, then config. When set, switches to HTTP Basic Auth.
  _GITEA_USERNAME="${GITEA_USERNAME:-}"

  # Resolve the merged effective config ONCE (config-resolver, #4062) — only
  # when at least one of the three env vars above didn't already win, and
  # only once regardless of how many of the three keys are still missing.
  if [[ -z "$_GITEA_TOKEN" || -z "$_GITEA_BASE_URL" || -z "$_GITEA_USERNAME" ]] && command -v jq >/dev/null 2>&1; then
    local _forge_root _forge_cfg
    _forge_root=$(_forge_config_root)
    _forge_cfg=$(_forge_resolve_config "$_forge_root") || return $?

    if [[ -z "$_GITEA_TOKEN" ]]; then
      _GITEA_TOKEN=$(echo "$_forge_cfg" | jq -r '.forge.gitea.token // ""' 2>/dev/null || echo "")
    fi
    if [[ -z "$_GITEA_BASE_URL" ]]; then
      _GITEA_BASE_URL=$(echo "$_forge_cfg" | jq -r '.forge.gitea.url // ""' 2>/dev/null || echo "")
    fi
    if [[ -z "$_GITEA_USERNAME" ]]; then
      _GITEA_USERNAME=$(echo "$_forge_cfg" | jq -r '.forge.gitea.username // ""' 2>/dev/null || echo "")
    fi
  fi

  _GITEA_BASE_URL="${_GITEA_BASE_URL%/}"  # strip trailing slash
}

# Validate the Gitea Basic Auth configuration. Refuses http:// URLs when a
# username is set (since Basic Auth over plaintext would leak the password)
# unless LOOM_ALLOW_INSECURE_BASIC_AUTH=1 is explicitly exported.
# Returns 0 if the configuration is safe to use, 1 (with stderr message) otherwise.
# Does not log the password or username.
_gitea_validate_basic_auth() {
  if [[ -z "$_GITEA_USERNAME" ]]; then
    return 0
  fi
  # Username with ':' would corrupt the Basic-Auth user:pass split (RFC 7617).
  if [[ "$_GITEA_USERNAME" == *:* ]]; then
    echo "Error: GITEA_USERNAME may not contain ':' (HTTP Basic Auth disallows colons in usernames)." >&2
    return 1
  fi
  if [[ "$_GITEA_BASE_URL" == http://* ]]; then
    if [[ "${LOOM_ALLOW_INSECURE_BASIC_AUTH:-}" != "1" ]]; then
      echo "Error: Gitea Basic Auth requires HTTPS to avoid leaking credentials." >&2
      echo "       Set forge.gitea.url (or GITEA_URL) to an https:// URL, or set" >&2
      echo "       LOOM_ALLOW_INSECURE_BASIC_AUTH=1 to override (not recommended)." >&2
      return 1
    fi
  fi
  return 0
}

# --- Gitea API Helper ---

# _gitea_auth_cfg -> curl config line carrying the Gitea credential (values
# escaped for a double-quoted config string; backslash/quote escaped, CR/LF
# stripped). Used with `curl --config <(_gitea_auth_cfg)` so credentials never
# reach curl's argv (#10463).
_gitea_auth_cfg() {
  local t="${_GITEA_TOKEN//[$'\r\n']/}" u="${_GITEA_USERNAME//[$'\r\n']/}"
  t="${t//\\/\\\\}"; t="${t//\"/\\\"}"; u="${u//\\/\\\\}"; u="${u//\"/\\\"}"
  if [[ -n "$u" ]]; then printf 'user = "%s:%s"\n' "$u" "$t"; else printf 'header = "Authorization: token %s"\n' "$t"; fi
}

# Make a Gitea API request using curl.
# Usage: gitea_api METHOD path [curl-args...]
# Returns: response body on stdout, exit code 0 on 2xx, 1 on error
gitea_api() {
  local method="$1"
  local path="$2"
  shift 2

  if [[ -z "$_GITEA_BASE_URL" ]]; then
    echo "Error: Gitea base URL not configured" >&2
    return 1
  fi
  if [[ -z "$_GITEA_TOKEN" ]]; then
    # In Basic Auth mode, the "token" field carries the password.
    if [[ -n "$_GITEA_USERNAME" ]]; then
      echo "Error: Gitea password (GITEA_TOKEN / forge.gitea.token) not configured" >&2
    else
      echo "Error: Gitea token not configured" >&2
    fi
    return 1
  fi

  # Enforce HTTPS guard if Basic Auth is in use.
  if ! _gitea_validate_basic_auth; then
    return 1
  fi

  local url="${_GITEA_BASE_URL}/api/v1/${path#/}"
  local http_code
  local response

  # Basic Auth (username set) or token auth; credential rides a curl config, not argv.
  response=$(curl -s -w "\n%{http_code}" \
    -X "$method" \
    --config <(_gitea_auth_cfg) \
    -H "Content-Type: application/json" \
    -H "Accept: application/json" \
    "$@" \
    "$url" 2>/dev/null)

  http_code=$(echo "$response" | tail -1)
  local body
  body=$(echo "$response" | sed '$d')

  if [[ "$http_code" -ge 200 && "$http_code" -lt 300 ]]; then
    echo "$body"
    return 0
  else
    echo "$body" >&2
    return 1
  fi
}

# --- Gitea lease-record reads (#14941) ---
#
# The Builder lease (`sweep-lease-publish.sh` / `sweep-lease-renew.sh`) lists
# an issue's comments, reads its state and PATCHes its own comment. Gitea's
# REST paths for these are GitHub-shaped (`repos/{o}/{r}/issues/{n}/comments`,
# `repos/{o}/{r}/issues/comments/{id}`), so the lease scripts reuse their
# GitHub request shapes through `gitea_api` on a Gitea checkout and never
# reach for `gh`. Callers must have run `forge_detect` (FORGE_TYPE=gitea).

# forge_gitea_issue_comments NWO ISSUE -> one JSON array holding EVERY comment
# of the issue, oldest first, in Gitea's REST shape. Gitea's issue-comment list
# takes `since`/`before` only and is not paginated, so one GET is the whole
# listing. Returns 1 when it cannot be read or is not an array, so an error
# document is never mistaken for "no comments".
forge_gitea_issue_comments() {
  local chunk
  chunk="$(gitea_api GET "repos/$1/issues/$2/comments")" || return 1
  jq -ec 'if type == "array" then . else empty end' <<< "$chunk"
}

# forge_gitea_issue_state NWO ISSUE -> `open` / `closed` (empty + exit 1 when
# the state cannot be read).
forge_gitea_issue_state() {
  local body
  body="$(gitea_api GET "repos/$1/issues/$2")" || return 1
  jq -er '.state // empty' <<< "$body"
}

# forge_gitea_self_login -> the login the configured Gitea credential
# authenticates as (`GET /user`). Gitea reports no `author_association`, so
# this is the identity a lease record written with this host's own credential
# is attributed to: the Gitea reading of comment-trust's "this daemon's own
# identity" rule (`loom-daemon forge trusted-comments --self-login`).
forge_gitea_self_login() {
  local body
  body="$(gitea_api GET user)" || return 1
  jq -er '.login // empty' <<< "$body"
}

# --- Owner/Repo Helpers ---

# Extract owner and repo from NWO (name-with-owner) string.
# Usage: forge_split_nwo "owner/repo"
# Outputs: sets FORGE_OWNER and FORGE_REPO
forge_split_nwo() {
  local nwo="$1"
  FORGE_OWNER="${nwo%%/*}"
  FORGE_REPO="${nwo#*/}"
}

# --- Forge-Dispatched Operations ---

# forge_detect_merge_method() (#7754) lives in the sibling module below.
# shellcheck source=./forge-merge-method.sh
source "$_LOOM_FORGE_HELPERS_LIB_DIR/forge-merge-method.sh"

# Merge a PR via the forge API.
# Usage: forge_merge_pr NWO PR_NUMBER [EXPECTED_HEAD_SHA] [MERGE_METHOD]
# GitHub: PUT /repos/{nwo}/pulls/{n}/merge with merge_method=<MERGE_METHOD>
# Gitea: POST /repos/{owner}/{repo}/pulls/{n}/merge with Do=<MERGE_METHOD>
#
# MERGE_METHOD (optional, #7754): one of "merge"/"squash"/"rebase". Defaults
# to "merge" (merge commit, #9105) when omitted, for any caller that has
# not been updated to pass a detected method (e.g. via
# forge_detect_merge_method). Callers that need to respect a target
# repo's actual allowed strategies MUST pass this explicitly.
#
# EXPECTED_HEAD_SHA (optional, #5579): an optimistic-concurrency precondition —
# the SHA the PR's head branch must currently match for the merge to proceed.
# Without it, both forges will happily merge whatever the CURRENT head
# is at the moment the request lands, even if it has commits the caller never
# saw approved (silently stranding them — squash-merge makes this invisible to
# an ancestry check afterward, since the new squash commit is not a descendant
# of the stranded commits either way). Pass the freshest possible head-SHA read
# (never a cached one) immediately before calling this.
#
# GitHub: REST's optional `sha` field. Verified (GitHub's public OpenAPI spec,
# 2026-08-07) to fail with HTTP 409 and message "Head branch was modified.
# Review and try the merge again." on a mismatch — a DIFFERENT string from the
# existing "Base branch was modified" retry case handled elsewhere in
# merge-pr.sh; callers must not conflate the two (that one means "rebase onto
# base and retry"; this one means "the approved diff moved out from under us,
# do not retry-and-merge-anyway").
#
# Gitea: the `head_commit_id` field on MergePullRequestOption (confirmed
# present via Gitea/Forgejo's published swagger.v1.json and upstream
# services/pull/merge_prepare.go, 2026-08-07). A mismatch raises
# ErrSHADoesNotMatch, which routers/api/v1/repo/pull.go maps to HTTP 409 with
# message "head out of date".
forge_merge_pr() {
  local nwo="$1" pr_number="$2"
  # #9548: refuse (and name the vetted repo) unless this installation may write there.
  local expected_head_sha="${3:-}" merge_method="${4:-merge}"; nwo="$(loom_write_repo "$nwo")" || return 1
  # #18111: merge.treeChecks must pass again before a credential retry's PUT.
  local _LOOM_PERM_RETRY_GUARD=""
  if [[ -n "${LOOM_MERGE_RETRY_GUARD:-}" ]]; then
    _LOOM_PERM_RETRY_GUARD="$LOOM_MERGE_RETRY_GUARD --head-sha $(printf '%q' "$expected_head_sha")"
  fi

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    if [[ -n "$expected_head_sha" ]]; then
      gitea_api POST "repos/$FORGE_OWNER/$FORGE_REPO/pulls/$pr_number/merge" \
        -d "$(jq -nc --arg method "$merge_method" --arg sha "$expected_head_sha" \
          '{"Do":$method,"delete_branch_after_merge":false,"head_commit_id":$sha}')"
    else
      gitea_api POST "repos/$FORGE_OWNER/$FORGE_REPO/pulls/$pr_number/merge" \
        -d "$(jq -nc --arg method "$merge_method" '{"Do":$method,"delete_branch_after_merge":false}')"
    fi
  else
    # Routed through the #6074 permission ladder (#6752): a stale/scope-limited
    # App installation token 403s this PUT with "Resource not accessible by
    # integration", which is recoverable with a stronger credential -- the
    # failure that killed the merge of PR #6751 on 2026-08-22. Every other
    # failure (409 head-mismatch, "Base branch was modified", 405 merge in
    # progress) carries no such signature and falls through unretried, so the
    # callers' existing substring classifiers are unaffected.
    if [[ -n "$expected_head_sha" ]]; then
      forge_gh_perm_safe api "repos/$nwo/pulls/$pr_number/merge" \
        -X PUT \
        -f merge_method="$merge_method" \
        -f sha="$expected_head_sha" 2>&1
    else
      forge_gh_perm_safe api "repos/$nwo/pulls/$pr_number/merge" \
        -X PUT \
        -f merge_method="$merge_method" 2>&1
    fi
  fi
}

# Update a PR branch from its base for sweep overlap revalidation.
# Usage: forge_update_branch NWO PR_NUMBER
forge_update_branch() {
  local nwo="$1" pr_number="$2" snapshot head sha head_lc nwo_lc
  if [[ "$FORGE_TYPE" != gitea && "$FORGE_TYPE" != github ]]; then
    echo "Unsupported forge for branch update: $FORGE_TYPE" >&2
    return 1
  fi
  nwo="$(loom_write_repo "$nwo")" || return 1
  snapshot="$(forge_get_pr_nocache "$nwo" "$pr_number")" || return 1
  if ! head="$(jq -er '.head.repo.full_name | strings' <<<"$snapshot")" ||
     [[ ! "$head" =~ ^[[:alnum:]_.-]+/[[:alnum:]_.-]+$ ]]; then
    echo "Cannot establish which repository owns the head of $nwo#$pr_number." >&2
    return 1
  fi
  if [[ "$FORGE_TYPE" == github ]]; then
    sha="$(jq -r '.head.sha | strings' <<<"$snapshot")" || return 1
    forge_update_branch_pinned "$nwo" "$pr_number" "$head" "$sha"
    return $?
  fi
  head_lc="$(printf '%s' "$head" | tr '[:upper:]' '[:lower:]')"
  nwo_lc="$(printf '%s' "$nwo" | tr '[:upper:]' '[:lower:]')"
  if [[ "$head_lc" != "$nwo_lc" ]]; then
    loom_write_repo "$head" >/dev/null || return 1
  fi
  forge_split_nwo "$nwo"
  gitea_api POST "repos/$FORGE_OWNER/$FORGE_REPO/pulls/$pr_number/update"
}

# Update a GitHub PR at the caller's expected SHA. Strict-base recovery
# passes its original gated head here directly. A distinct helper means
# older installed files cannot silently drop that pin (#17231).
forge_update_branch_pinned() {
  local base="${1:-}" pr="${2:-}" head="${3:-}" sha="${4:-}" head_lc base_lc
  if [[ "$FORGE_TYPE" != github || -z "$base" || -z "$head" || ! "$sha" =~ ^[0-9a-f]{40}$ ]]; then
    echo "A pinned branch update requires GitHub, both repositories, and the gated head SHA." >&2
    return 1
  fi
  base="$(loom_write_repo "$base")" || return 1
  head_lc="$(printf '%s' "$head" | tr '[:upper:]' '[:lower:]')"
  base_lc="$(printf '%s' "$base" | tr '[:upper:]' '[:lower:]')"
  if [[ "$head_lc" != "$base_lc" ]]; then
    loom_write_repo "$head" >/dev/null || return 1
  fi
  forge_gh_perm_safe api "repos/$base/pulls/$pr/update-branch" -X PUT -f expected_head_sha="$sha" 2>&1
}

# Get PR details.
# Usage: forge_get_pr NWO PR_NUMBER
# Returns JSON with .state, .merged, .head.ref, .title, .mergeable
# On failure stderr carries the forge's own error (#9192) -- silence it at the
# call site (`2>/dev/null`) if unwanted; the helper no longer discards it.
forge_get_pr() {
  local nwo="$1" pr_number="$2" gh_cmd="${3:-gh}"
  if [[ "$FORGE_TYPE" == "gitea" ]]; then forge_split_nwo "$nwo"; gitea_api GET "repos/$FORGE_OWNER/$FORGE_REPO/pulls/$pr_number"; else "$gh_cmd" api "repos/$nwo/pulls/$pr_number"; fi; }

# Get PR details without cache (for race-condition rechecks).
# Usage: forge_get_pr_nocache NWO PR_NUMBER [GH_CMD]
# Like forge_get_pr, stderr is NOT discarded (#9192): a 401 / rate-limit 403 /
# 404 reaches the caller, which can hand it to forge_fetch_error_cause. Every
# recheck caller in merge-pr.sh silences it itself (`2>/dev/null || echo '{}'`).
forge_get_pr_nocache() {
  local nwo="$1" pr_number="$2" gh_cmd="${3:-gh}"
  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    # Gitea has no caching layer like gh-cached
    forge_get_pr "$nwo" "$pr_number"
  elif [[ "$(basename "$gh_cmd")" == "gh" ]]; then
    # Plain `gh` has no --no-cache flag (it's a gh-cached wrapper flag). Plain
    # `gh api` is already uncached, so calling it without --no-cache preserves
    # the no-cache intent. Passing --no-cache to plain gh fails on the unknown
    # flag, and with 2>/dev/null the error is swallowed and callers substitute
    # '{}', silently breaking merge verification and race-condition rechecks
    # whenever gh-cached is absent (issue #3547).
    "$gh_cmd" api "repos/$nwo/pulls/$pr_number"
  else
    # gh-cached wrapper: --no-cache bypasses its cache layer as intended.
    "$gh_cmd" --no-cache api "repos/$nwo/pulls/$pr_number"
  fi
}

# forge_fetch_error_cause STDERR [BODY] -> one line naming the HTTP status, what
# it means for the operator, and the forge's own message (#9192). A bare "could
# not fetch" made a 401 (re-authenticate), a rate-limit 403 (wait for the reset)
# and a 404 (fix the reference) indistinguishable; worse, `gh auth status` also
# reports a rate-limited token as "invalid". A rate-limit 403 names the
# authenticated user ID, which a bad credential cannot -- so it is classified as
# a rate limit (is_rate_limit_error) BEFORE the generic 403 arm. Token-shaped
# strings are redacted and the message is capped at 300 chars.
forge_fetch_error_cause() {
  local all="$1 $2" code msg; code=$(grep -oE 'HTTP [0-9]{3}' <<<"$all" | head -1 | cut -c6- || true); [[ -n "$code" ]] || code=$(jq -r '.status // empty' <<<"$2" 2>/dev/null || true)
  msg=$(jq -r '.message // empty' <<<"$2" 2>/dev/null || true); [[ -n "$msg" ]] || msg=$(jq -r '.message // empty' <<<"$1" 2>/dev/null || true); msg=$(printf '%s' "${msg:-$1}" | tr '\n' ' ' | sed -E 's/(gh[opsur]_|github_pat_)[A-Za-z0-9_]+/<redacted>/g' | cut -c1-300)
  if is_rate_limit_error "$all" || [[ "$code" == 429 ]]; then printf 'HTTP %s rate limit -- the credential DID authenticate (do not re-authenticate); wait for the reset' "${code:-403}"
  elif [[ "$code" == 401 ]]; then printf 'HTTP 401 auth failure -- the credential is invalid or expired; re-authenticate'
  elif [[ "$code" == 403 ]]; then printf 'HTTP 403 forbidden (not a rate limit) -- the credential lacks access to this repository'
  elif [[ "$code" == 404 ]]; then printf 'HTTP 404 not found -- the PR does not exist in this repository, or the credential cannot see the repository'
  elif is_forge_transient_error "$all"; then printf 'transient forge/network failure%s -- retry' "${code:+ (HTTP $code)}"
  else printf 'HTTP %s' "${code:-status unknown}"; fi; printf ': %s' "${msg:-<no message from the forge>}"
}

# Get an issue's open/closed state.
# Usage: forge_get_issue_state NWO ISSUE_NUMBER [GH_CMD]
# Returns on stdout: "OPEN" or "CLOSED". On any lookup failure or an
# unrecognized/empty state value, prints nothing and returns exit code 1.
#
# Fail-unsafe-to-preserve contract (#4186): this is used to gate destructive
# cleanup (e.g. merge-pr.sh's worktree removal), so callers MUST treat a
# non-zero return (empty stdout) as "assume the issue might still be open"
# and preserve whatever resource the check gates — never assume CLOSED on a
# lookup failure. This function only ever reports CLOSED when the forge
# unambiguously says so.
forge_get_issue_state() {
  local nwo="$1"
  local issue_number="$2"
  local gh_cmd="${3:-gh}"
  local raw_state=""

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    raw_state=$(gitea_api GET "repos/$FORGE_OWNER/$FORGE_REPO/issues/$issue_number" 2>/dev/null \
      | jq -r '.state // empty' 2>/dev/null) || true
  else
    raw_state=$("$gh_cmd" api "repos/$nwo/issues/$issue_number" --jq '.state // empty' 2>/dev/null) || true
  fi

  case "$(echo "$raw_state" | tr '[:lower:]' '[:upper:]')" in
    OPEN)
      echo "OPEN"
      ;;
    CLOSED)
      echo "CLOSED"
      ;;
    *)
      return 1
      ;;
  esac
}

# Check if repo auto-deletes branches on merge.
# Usage: forge_check_auto_delete NWO
# Returns: "true" or "false" on stdout
forge_check_auto_delete() {
  local nwo="$1"
  local gh_cmd="${2:-gh}"

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    local repo_json
    repo_json=$(gitea_api GET "repos/$FORGE_OWNER/$FORGE_REPO" 2>/dev/null) || {
      echo "false"
      return
    }
    echo "$repo_json" | jq -r '.default_delete_branch_after_merge // false'
  else
    "$gh_cmd" api "repos/$nwo" --jq '.delete_branch_on_merge' 2>/dev/null || echo "false"
  fi
}

# url_encode_path_segment VALUE -> VALUE, safe to interpolate into an API URL
# path. Percent-encodes (as UTF-8 bytes) everything outside RFC 3986's
# unreserved set `[A-Za-z0-9._~-]`, per `/`-delimited segment.
#
# A branch name is forge-derived, and while git's ref-format forbids `..` (so
# there is no path traversal here), it permits URL metacharacters — a name
# containing `?`, `#` or `%` interpolated raw silently addresses a DIFFERENT
# endpoint than the caller asked for (#9109). Encoding closes that.
#
# The `/` SEPARATORS are deliberately preserved rather than encoded: both
# endpoints this feeds route on literal slashes (GitHub's
# `git/refs/heads/<a>/<b>`, Gitea's `branches/*` wildcard), so `%2F` would
# break every ordinary `feature/issue-N` name. Only the characters WITHIN each
# segment are encoded, which is what the metacharacter problem is about.
#
# jq (a hard dependency of this lib already) rather than a bash character loop:
# `@uri` is exactly the RFC 3986 encoder and handles multi-byte input without
# locale juggling.
url_encode_path_segment() { printf '%s' "${1:-}" | jq -sRr 'split("/") | map(@uri) | join("/")'; }

# Delete a remote branch.
# Usage: forge_delete_branch NWO BRANCH_NAME
# GitHub: DELETE /repos/{nwo}/git/refs/heads/{branch}
# Gitea: DELETE /repos/{owner}/{repo}/branches/{branch}
forge_delete_branch() {
  # Declaration and assignment are separate statements sharing one physical
  # line.
  local nwo="$1" branch; branch="$(url_encode_path_segment "$2")"

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    gitea_api DELETE "repos/$FORGE_OWNER/$FORGE_REPO/branches/$branch" 2>/dev/null
  else
    gh api "repos/$nwo/git/refs/heads/$branch" -X DELETE 2>/dev/null
  fi
}

# forge_auto_merge / forge_check_auto_merge_allowed were RETIRED by #8427.
# They armed the forge's server-side auto-merge (GitHub
# enablePullRequestAutoMerge / Gitea merge_when_checks_succeed), which is gated
# only by the ruleset's REQUIRED checks and never re-reads `loom:pr` or the
# non-required suites (PR #8220). No Loom merge path arms one since #8410:
# `merge-pr.sh --auto` waits for check-runs and merges in-process. A human who
# deliberately wants a queued GitHub merge can use the operator-only
# `loom-daemon forge auto-merge` (see its --help for the caveat); do NOT
# reintroduce an arming helper here.

# --- CI Status Helpers ---

# Distinguished exit code forge_get_check_runs returns when the forge's own
# response makes clear the failure is a genuine HTTP 404 ("no such
# resource"), as opposed to any other failure (network blip, 5xx, auth,
# rate-limit). Callers that poll this function (merge-pr.sh's
# `_wait_for_checks_then_sync_merge()` and its UNSTABLE-fallback sibling) use
# this to tell "this repo has no check-runs to wait for" (e.g. GitHub Actions
# disabled, #6389) apart from a transient fetch failure that should keep
# polling. Any other nonzero return remains the generic "transient failure"
# signal (return 1) so existing bounded-poll behavior is unchanged.
FORGE_CHECK_RUNS_RC_NOT_FOUND=44

# Distinguished exit code forge_get_check_runs returns when the read came back
# SHORT: the forge's own `total_count` says N check-runs exist for this commit
# and fewer than N rows were actually retrieved (#8895). This is a fail-closed
# signal, not a fetch failure — the rollup on hand is a strict SUBSET of the
# commit's checks, and every consumer uses it to answer "is anything still
# pending / is a required check failing", a question a subset can only answer
# wrongly. Callers that poll (merge-pr.sh's `_wait_for_checks_then_sync_merge`)
# treat any nonzero rc as "not settled yet", so returning this instead of the
# partial JSON keeps a truncated read from ever being read as settlement.
FORGE_CHECK_RUNS_RC_TRUNCATED=45

# jq filter mapping ONE page of Gitea commit statuses to GitHub check-run rows,
# as NDJSON — the per-page shape _forge_gitea_paginate emits (#8987).
# Gitea status: pending, success, error, failure, warning.
# GitHub check run: status=completed/queued/in_progress, conclusion=success/…
_FORGE_GITEA_CHECK_RUN_JQ='.[] | {
  name: .context,
  status: (if .status == "pending" then "queued" else "completed" end),
  conclusion: (if .status == "success" then "success"
               elif .status == "failure" or .status == "error" then "failure"
               elif .status == "warning" then "neutral"
               else null end),
  html_url: .target_url
} | tojson'

# Get CI check runs for a commit.
# Usage: forge_get_check_runs NWO COMMIT_SHA
# GitHub: GET /repos/{nwo}/commits/{sha}/check-runs (fully paginated)
# Gitea: GET /repos/{owner}/{repo}/commits/{sha}/statuses (mapped to check-run shape)
#
# Return codes: 0 success (JSON on stdout); $FORGE_CHECK_RUNS_RC_NOT_FOUND
# (44) on a confirmed HTTP 404 (GitHub only — see below);
# $FORGE_CHECK_RUNS_RC_TRUNCATED (45) on a short read (GitHub only — Gitea's
# statuses endpoint publishes no independent count to compare against, so the
# Gitea branch's equivalent guarantee is exhaustive pagination that returns
# nonzero rather than a short list, #8987); 1 for any other failure.
forge_get_check_runs() {
  local nwo="$1"
  local commit="$2"

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    # Page to exhaustion (#8987). This used to be ONE unpaginated request, which
    # Gitea caps at DEFAULT_PAGING_NUM (30) / MAX_RESPONSE_ITEMS (50) — the same
    # truncation class as #8895 — and its total_count came from `length` of the
    # rows that arrived, so a truncated read looked self-consistent and no
    # short-read check could ever fire. _forge_gitea_paginate returns nonzero on
    # ANY page failure or page-cap trip instead of reporting a short list, so
    # total_count below counts a COMPLETE read. (Gitea's own CombinedStatus
    # total_count is itself len() of one fetched page, so it is not a usable
    # independent cross-check the way GitHub's is.)
    local rows
    rows=$(_forge_gitea_paginate \
      "repos/$FORGE_OWNER/$FORGE_REPO/commits/$commit/statuses" \
      "$_FORGE_GITEA_CHECK_RUN_JQ") || return 1
    printf '%s\n' "$rows" | jq -cs '{total_count: length, check_runs: .}'
  else
    # Capture stdout and stderr into separate temp files so a non-2xx
    # response's HTTP status (which `gh api` reports only on stderr, as
    # "... (HTTP <code>)") can be inspected without disturbing the JSON
    # payload on success (#6389).
    #
    # `per_page=100` + `--paginate` (#8895): GitHub's default page size for
    # this endpoint is 30, and one head in this repo already produces 39
    # check-runs — so an unpaginated read silently hid 9 of them from
    # merge-pr.sh --auto's settle-wait, both from its pending count and from
    # its failed-required classification. Since #8410 that settle-wait is the
    # ONLY check-settling mechanism, so the hidden rows were a live
    # merge-on-unsettled-CI gap. `--paginate` follows the Link header, so the
    # rows retrieved no longer depend on how many checks a repo happens to
    # have; the count check further down fails closed if they ever do again.
    local out_file err_file rc=0
    out_file=$(mktemp); err_file=$(mktemp)
    gh api "repos/$nwo/commits/$commit/check-runs?per_page=100" --paginate \
      --header "Accept: application/vnd.github+json" \
      --jq '{total_count: (.total_count // 0), check_runs: [(.check_runs // [])[] | {name: .name, status: .status, conclusion: .conclusion, html_url: .html_url, check_suite_id: .check_suite.id}]}' \
      >"$out_file" 2>"$err_file" || rc=$?

    if [[ $rc -ne 0 ]]; then
      if grep -q "HTTP 404" "$err_file" 2>/dev/null; then
        rm -f "$out_file" "$err_file"
        return "$FORGE_CHECK_RUNS_RC_NOT_FOUND"
      fi
      rm -f "$out_file" "$err_file"
      return 1
    fi

    # `--jq` runs per page, so a multi-page read leaves ONE reshaped object per
    # page on stdout — fold them into a single rollup (total_count is repeated
    # identically on every page; `max` is the conservative pick for the
    # short-read check below). An empty stdout from a `gh` that exited 0 is not
    # an authoritative "this commit has no checks": treat it as a transient
    # failure, the same way a nonzero exit is treated.
    local merged=""; [[ -s "$out_file" ]] && merged=$(jq -cs --arg nwo "$nwo" --arg sha "$commit" '{total_count: ([.[].total_count // 0] | max // 0), check_runs: [.[] | (.check_runs // [])[]], repository: $nwo, head_sha: $sha}' "$out_file" 2>/dev/null)
    rm -f "$out_file" "$err_file"
    [[ -n "$merged" ]] || return 1

    # Fail closed on a short read (#8895): the forge told us how many
    # check-runs exist for this commit and we hold fewer. Refuse to answer
    # rather than answer from a subset — see FORGE_CHECK_RUNS_RC_TRUNCATED.
    if [[ "$(jq -r '(.check_runs | length) < (.total_count // 0)' <<<"$merged")" == "true" ]]; then
      echo "forge_get_check_runs: truncated read for $commit — got $(jq -r '"\(.check_runs | length) of \(.total_count)"' <<<"$merged") check-runs; failing closed" >&2
      return "$FORGE_CHECK_RUNS_RC_TRUNCATED"
    fi
    printf '%s\n' "$merged"
  fi
}

# Get combined commit status.
# Usage: forge_get_commit_status NWO COMMIT_SHA
# Both forges support GET /repos/{nwo}/commits/{sha}/status
forge_get_commit_status() {
  local nwo="$1"
  local commit="$2"

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    local status_json
    status_json=$(gitea_api GET "repos/$FORGE_OWNER/$FORGE_REPO/commits/$commit/status" 2>/dev/null) || {
      echo '{"state": "unknown", "statuses": []}'
      return 0
    }
    # Map Gitea's "warning" state to "pending" for compatibility
    echo "$status_json" | jq '{
      state: (if .state == "warning" then "pending" else .state end),
      statuses: [(.statuses // [])[] | {
        context: .context,
        state: .state,
        target_url: .target_url
      }]
    }'
  else
    gh api "repos/$nwo/commits/$commit/status" \
      --header "Accept: application/vnd.github+json" \
      --jq '{
        state: .state,
        statuses: [.statuses[] | {
          context: .context,
          state: .state,
          target_url: .target_url
        }]
      }' 2>/dev/null
  fi
}

# Get GitHub Actions workflow runs (or the Gitea Actions equivalent) for a
# commit, independent of the Checks API.
# Usage: forge_get_workflow_runs NWO COMMIT_SHA
# Returns JSON: {"workflow_runs": [{"name", "status", "conclusion", "event" (GitHub only)}]}
#
# Why this exists (#5495): the Checks API (forge_get_check_runs, above) only
# ever reports check-runs that already exist -- a workflow_run that is still
# `queued` and has not yet dispatched a single job has ZERO check-runs, so it
# is completely invisible to analyze_status()'s counts. If a handful of
# other, faster/independent workflows for the same commit have already
# completed, `success > 0 && pending == 0` was satisfied and the overall
# status was reported as "success" even though the primary CI workflow
# hadn't run a single job yet. This helper queries workflow-run state
# directly (not check-run state) so a still-queued/in_progress run can be
# folded into the pending count regardless of how many check-runs exist.
#
# GitHub: GET /repos/{nwo}/actions/runs?head_sha={sha} -- authoritative,
#   filtered server-side by head_sha.
# Gitea: GET /repos/{owner}/{repo}/actions/tasks -- Gitea's Actions task-list
#   API has no head_sha filter, so this filters client-side over the
#   (default first page of) returned tasks. This is best-effort: a commit
#   whose task fell off the first page would not be found, degrading back to
#   the pre-#5495 behavior for that commit rather than failing loudly. Any
#   fetch/parse failure returns an empty list the same way, so callers can
#   treat "no signal" identically to "definitely not pending" -- deliberately
#   fail-open here (unlike e.g. forge_get_issue_state's fail-unsafe contract)
#   because this only ever *adds* to the pending count; a false negative just
#   reproduces the exact false-success bug this helper exists to fix, never
#   a new failure mode.
forge_get_workflow_runs() {
  local nwo="$1"
  local commit="$2"

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    # Full pagination + fail closed (#9879): a CI feed that errors or trips
    # the page cap must read as "unknown", never as an empty success — a
    # merge gate reads empty as "no runs", which is a false green. The
    # optional page-shape arg: this endpoint wraps its array in an object
    # (default `length` counts keys and stops after page 1).
    local runs_lines
    [[ "$commit" =~ ^[0-9a-fA-F]{40}$ ]] || { echo "forge_get_workflow_runs: not a commit SHA: $commit" >&2; return 1; }
    runs_lines=$(_forge_gitea_paginate \
        "repos/$FORGE_OWNER/$FORGE_REPO/actions/tasks" \
        '.workflow_runs[]? | select(.head_sha == "'"$commit"'") | {name: (.name // .display_title // "workflow"), status: .status, conclusion: (.conclusion // null)}' \
        '.workflow_runs | length') \
        || { echo "forge_get_workflow_runs: Gitea CI feed unreadable — failing closed, not empty (#9879)" >&2; return 1; }
    # No matching runs on any page: runs_lines is empty and jq -s reads no
    # documents -> {"workflow_runs": []} — the honest empty success.
    printf '%s\n' "$runs_lines" | jq -s '{workflow_runs: .}' || return 1
  else
    local runs_json
    runs_json=$(gh api "repos/$nwo/actions/runs?head_sha=$commit&per_page=100" \
      --header "Accept: application/vnd.github+json" 2>/dev/null) || {
      echo '{"workflow_runs": []}'
      return 0
    }
    echo "$runs_json" | jq '{
      workflow_runs: [(.workflow_runs // [])[] | {
        name: .name,
        status: .status, event: .event,
        conclusion: .conclusion
      }]
    }' 2>/dev/null || echo '{"workflow_runs": []}'
  fi
}

# --- PR Listing Helpers ---

# Get PR body.
# Usage: forge_get_pr_body NWO PR_NUMBER
forge_get_pr_body() {
  local nwo="$1"
  local pr_number="$2"

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    gitea_api GET "repos/$FORGE_OWNER/$FORGE_REPO/pulls/$pr_number" 2>/dev/null | jq -r '.body // ""'
  else
    gh pr view "$pr_number" --json body --jq '.body // ""' 2>/dev/null || echo ""
  fi
}

# Get issue numbers that a PR will close when merged.
#
# Usage: forge_pr_close_targets PR_NUMBER [GH_CMD]
# Outputs: One issue number per line on stdout, sorted and de-duplicated.
#
# GitHub: Uses GraphQL `closingIssuesReferences` via `gh pr view`. This is
#   GitHub's authoritative parse of the PR body — it correctly handles case
#   sensitivity, word boundaries, and the full list of closing keywords
#   (close/closes/closed, fix/fixes/fixed, resolve/resolves/resolved).
#   Measured per-surface behavior (#15058): fenced code blocks and inline code
#   spans are ignored, while blockquoted lines and full issue URLs ARE parsed
#   (and close on merge) — see defaults/docs/issue-pr-linking.md. It also
#   follows GitHub's own rule that "Updates #N", "See #N",
#   and "References #N" do NOT close the issue.
#   Neither branch is negation-aware: "does not fix #N" reads exactly like
#   "fixes #N" (#1057). A caller about to ACT on a candidate re-checks it with
#   `loom-daemon merge-pr-refs has-unnegated-closing-ref --issue N` (text on
#   stdin), as Champion Step 4 does before unblocking dependents.
#
# Gitea: The Gitea API does not expose an equivalent of closingIssuesReferences,
#   so this falls back to a word-boundary regex over the PR body. The regex
#   only matches the canonical closing keywords (case-insensitive), so plain
#   `Updates #N` is correctly ignored. The substring trap (e.g. `Discloses #N`)
#   is also avoided thanks to the leading `\b`. Note that this is a syntactic
#   approximation — it does not strip fenced code blocks or quoted text.
#
# This helper replaces the brittle `grep -Eo "(Closes|Fixes|Resolves) #[0-9]+"`
# that previously appeared in Champion's "Verify Issue Auto-Close" step. That
# regex silently misclassified `Updates #N` (and various substring traps) as
# closing references, causing Champion to manually close tracking issues that
# were intentionally left open. See issue #3267 for the full history.
forge_pr_close_targets() {
  local pr_number="$1"
  local gh_cmd="${2:-gh}"

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    # Gitea fallback: word-boundary regex over the PR body.
    # We need the NWO to fetch the body; assume the caller's working repo.
    local nwo
    nwo=$(forge_get_repo_nwo "$gh_cmd") || return 0
    local body
    body=$(forge_get_pr_body "$nwo" "$pr_number")
    # Fenced code blocks and blockquoted lines are prose, not intent (#9879):
    # a `Closes #N` inside a ``` / ~~~ fence or after `>` must not count as a
    # landing closer. Measured (#15058): GitHub's API-computed
    # closingIssuesReferences AGREES on fences (ignored) but DISAGREES on
    # blockquotes (parsed — PR #12122), so this strip is deliberately stricter
    # than GitHub for a blockquoted closer; aligning it is out of scope there.
    # Negation (`Refs #N`, "not closing") stays with the daemon's
    # has-unnegated-closing-ref cross-check.
    # `|| true` neutralizes grep's exit-1 (no match) under `set -e`.
    { printf '%s\n' "$body" \
        | awk '/^[[:space:]]*(```|~~~)/ { infence = !infence; next } infence { next } /^[[:space:]]*>/ { next } { print }' \
        | grep -Eoi '\b(close[sd]?|fix(e[sd])?|resolve[sd]?)\b[[:space:]]+#[0-9]+' \
        | grep -Eo '[0-9]+' \
        | sort -un; } || true
  else
    { "$gh_cmd" pr view "$pr_number" --json closingIssuesReferences \
        --jq '.closingIssuesReferences[].number' 2>/dev/null \
        | sort -un; } || true
  fi
}

# ---------------------------------------------------------------------------
# GraphQL-exhaustion REST fallback for label/comment/state mutations (#4856).
#
# `gh issue edit`, `gh issue comment`, `gh issue reopen`, and `gh pr comment`
# are GraphQL-backed mutations. During a long sweep, GraphQL quota (5000/hr,
# shared across every agent + tool) can exhaust while REST quota still has
# headroom -- the same independent-quota fact the read-side fallback in
# `check-duplicate.sh` and merge-pr.sh's #4447 auto-merge-enable fallback
# already rely on. Before this fix, the best-effort mutating call sites in
# merge-pr.sh (partial-increment label reset, premature-auto-close reopen,
# stacked-child deferral comment) simply swallowed a rate-limit rejection
# with the same generic warning as any other failure, silently dropping the
# label/comment update instead of retrying over REST -- the exact incident
# reported in #4856 (an orchestrator working around it by hand with raw
# `gh api` DELETE/POST/PATCH calls).
#
# is_rate_limit_error() reuses the exact five-signature table from
# check-duplicate.sh's is_rate_limit_error() (itself mirrored from
# loom-daemon/src/rate_limit_breaker.rs's RATE_LIMIT_SIGNATURES) rather than
# deriving a new one. The GraphQL and REST phrasings are NOT substrings of
# each other -- "already" breaks the contiguous "api rate limit exceeded"
# match -- so both are listed. GitHub-only helpers: every call site below is
# already gated on `[[ "$FORGE_TYPE" == "github" ]]` by its caller, mirroring
# the existing `_reset_partial_increment_labels` / `_auto_reconcile_stacked_children`
# gating in merge-pr.sh, so no Gitea branch is needed here.
#
# #5047 extended this same table + fallback shape to issue *creation*
# (`forge_gh_create_issue_rl_safe`, below) -- the one filing mutation #4856
# left uncovered, since #4856 was scoped to labels/comments/reopen on
# already-existing issues.
is_rate_limit_error() {
  local text
  text=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  case "$text" in
    *"api rate limit exceeded"*) return 0 ;;
    *"api rate limit already exceeded"*) return 0 ;;
    *"secondary rate limit"*) return 0 ;;
    *"abuse detection mechanism"*) return 0 ;;
    *"was submitted too quickly"*) return 0 ;;
  esac
  return 1
}

# ---------------------------------------------------------------------------
# GitHub App installation-token permission-scope 403 escalation (#6074).
#
# A GitHub App installation token is minted with the permissions the
# installation held AT MINT TIME and then reused from an on-disk cache for up
# to ~1h. So there is a window -- after a permission grant has already
# propagated on GitHub's side, before the cached token ages out -- where one
# write scope is present and another is not. Observed live 2026-08-12
# (example-org/fleet-repo#304): a Builder's `git push` SUCCEEDED (Contents:write was in
# the cached token) and the very next `gh pr create` returned
#
#     HTTP 403: Resource not accessible by integration
#
# because Pull-requests:write was not. The sweep died with no PR, the issue
# stayed ready, the daemon re-dispatched it, and the next Builder rebuilt the
# identical work -- one full duplicate build per pass, plus an orphaned
# pushed-but-PR-less `feature/issue-*` branch (tool-repo#205 rebuilt 3+
# times before a human opened the PR by hand).
#
# This is a DIFFERENT failure from both neighbours it is easy to conflate with:
#
#   * NOT rate-limit exhaustion. `is_rate_limit_error` (above) and the sweep's
#     "anything else is NOT exhaustion" rule both stay exactly as they are --
#     a REST retry with the same token 403s identically. The remedy here is a
#     different CREDENTIAL, not a different transport.
#   * NOT a mint failure. `run_with_github_app` (credential_preflight.rs)
#     already falls back to ambient `gh` auth when the token cannot be minted
#     AT ALL. Here the mint succeeded; the token is valid and simply carries a
#     stale permission set, so nothing upstream notices.
#
# The ladder below is therefore deliberately narrow -- it fires ONLY on this
# one signature, and each rung is a strictly stronger credential:
#
#   1. the ambient credential (whatever `gh` already resolves)
#   2. a FORCE-MINTED installation token (bypasses the ~1h cache, so an
#      already-propagated grant is picked up immediately instead of waited out)
#   3. a personal token -- `LOOM_PERSONAL_GH_TOKEN` if set, else the operator's
#      own `gh auth login` credential, reached by dropping the daemon-owned
#      `GH_CONFIG_DIR`/`GH_TOKEN` that shadow it (#4458)
#
# Every other failure -- including a 403 that is a genuine permission
# misconfiguration on a personal token, or a 404, or a rate limit -- falls
# straight through unretried, exactly as before.
#
# #6752 widened the ladder from "`gh` invocations" to "any command whose
# credential comes from the environment". The merge itself was the hole: on
# 2026-08-22 `merge-pr.sh --auto` on PR #6751 died with the exact
# integration-403 above, because BOTH of its merge writes bypassed this ladder
# -- the native `loom-daemon forge auto-merge` (its own Rust code path) and the
# shell `forge_merge_pr` REST PUT. The orchestrator recovered by hand with
# `unset GH_CONFIG_DIR`, i.e. rung 3, done manually. `forge_cmd_perm_safe`
# below is the same ladder with the `gh` literal lifted out, so the native
# subcommand escalates through the identical rungs (`loom-daemon forge` shells
# out to `gh`, so it reads the same GH_TOKEN/GH_CONFIG_DIR the rungs swap);
# `forge_gh_perm_safe` is now just its `gh`-prefixed spelling.

# is_app_permission_error <text> -> 0 when the text carries GitHub's
# App-installation permission-scope rejection. Matched on the distinctive
# "not accessible by integration" phrase (GitHub's wording for "this
# credential is an App installation that lacks the required permission"),
# which no rate-limit or generic-auth message contains.
is_app_permission_error() {
  local text
  text=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  case "$text" in
    *"not accessible by integration"*) return 0 ;;
  esac
  return 1
}

# ---------------------------------------------------------------------------
# Forge-transient (outage) vs. credential/permission fault discrimination
# (issue #6425).
#
# Incident, 2026-08-17: during a confirmed GitHub partial outage (Issues API
# and Git ops degraded per githubstatus; the fleet's own claim_reconciliation
# logged `HTTP 503: No server is currently available`), two sweeps hit forge
# WRITE failures and wrote a confident CREDENTIAL diagnosis into their
# operator-facing summaries -- "this needs operator attention, not a retry ...
# the GitHub App installation token lacking write permission" -- with an
# explicit "Action needed from you" line. Both were wrong: the first PR merged
# normally 17 minutes later with no permission change, and the second repo's
# writes resumed once GitHub recovered. One of the two summaries even recorded
# that `gh api /user` ALSO 403'd on the same token (a signal that should have
# pointed at an outage, since a permission-SCOPE gap does not usually take
# down an unrelated read) and still concluded "permissions".
#
# The fix is two functions, used together by every write call site / summary
# writer that would otherwise assert a credential diagnosis:
#
#   is_forge_transient_error <text>       -> 0 when the text is an outage
#       signature (5xx, "No server is currently available", a network reset)
#       that no retry-with-a-different-credential can fix; the correct
#       response is "retry later", never an operator action item.
#
#   forge_write_permission_confirmed <write_error_text>
#                                          -> 0 ONLY when there is POSITIVE
#       evidence of a genuine, scoped permission fault: the write's own error
#       is not itself a forge-transient signature, AND a cheap read
#       (`gh api /rate_limit`) on the SAME credential context succeeds. A
#       failing read is evidence of a broader outage/token problem, not a
#       narrow scope gap, so it does NOT confirm a permission fault -- return
#       1, the same as when the read is never run.
#
# Every caller (sweep.md's merge/write-failure narration, forge_gh_perm_safe's
# ladder callers) must treat "not confirmed" as "forge writes failing
# (possible GitHub incident) -- will retry", and must NEVER emit a "needs
# operator attention" / permission diagnosis without citing that the
# confirmation check ran and returned positive evidence. See sweep.md, "Forge
# write failure diagnosis (#6425)".

# is_forge_transient_error <text> -> 0 when the text is an outage-shaped
# signature: an HTTP 5xx status, GitHub's own "No server is currently
# available to service your request" 503 wording, a Bad
# Gateway/Service-Unavailable/Gateway-Timeout phrase, or a connection-level
# reset/refusal. These are NEVER a permission fault (a scope gap 403s
# instantly and consistently; it does not surface as a 5xx or a dropped
# connection), and retrying with a different credential cannot fix a 5xx
# either -- the only correct remedy is "wait and retry the same call".
#
# Anchored on "http 5xx" (not a bare "500"/"502"/... substring) so an
# unrelated numeral in the text -- an issue/PR number, a byte count -- cannot
# false-positive; `gh` itself always renders forge HTTP failures as
# "HTTP <code>: <message>".
is_forge_transient_error() {
  local text
  text=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  case "$text" in
    *"http 500"*|*"http 502"*|*"http 503"*|*"http 504"*) return 0 ;;
    *"internal server error"*) return 0 ;;
    *"bad gateway"*) return 0 ;;
    *"service unavailable"*) return 0 ;;
    *"gateway timeout"*) return 0 ;;
    *"no server is currently available"*) return 0 ;;
    *"connection reset"*) return 0 ;;
    *"econnreset"*) return 0 ;;
    *"econnrefused"*) return 0 ;;
    *"connection refused"*) return 0 ;;
  esac
  return 1
}

# forge_write_permission_confirmed <write_error_text> -> 0 only with positive
# evidence of a genuine credential/permission fault; 1 (not confirmed)
# otherwise -- including when the read probe itself fails, which is evidence
# of an outage rather than a scoped permission gap. Callers must NOT assert a
# permission diagnosis unless this returns 0.
#
# The probe is `gh api /rate_limit`: cheap, side-effect-free, and answerable
# by any authenticated token regardless of its installation scopes (issue
# guidance's own suggested check, alongside the equivalent `gh api /user`).
forge_write_permission_confirmed() {
  local write_error="$1"

  # A forge-transient signature is never a permission fault, regardless of
  # what the read probe does -- short-circuit without spending the API call.
  if is_forge_transient_error "$write_error"; then
    return 1
  fi

  local read_rc=0
  gh api /rate_limit >/dev/null 2>&1 || read_rc=$?
  if [[ $read_rc -ne 0 ]]; then
    # The read ALSO failed on the same credential -- broader outage/token
    # problem, not a scoped write-only gap. Do not confirm.
    return 1
  fi

  # The read succeeded while the write failed on a non-transient error --
  # positive evidence of a genuine, scoped permission fault.
  return 0
}

# _forge_nwo_from_url URL -> echoes owner/repo parsed from a git remote URL, or
# prints nothing and returns 1. The shell twin of the Rust
# `forge_cmd::parse_remote_url` contract (#9548, #15624): a recognised scheme
# (https, http, ssh, git; case-insensitive) or the scp form `user@host:o/r`,
# a non-empty host, and EXACTLY two path segments after stripping a trailing
# `.git` and `/`. It never invents an owner from a hostname or a local path --
# `/srv/git/widgets.git`, `https://github.com/only-owner` and a sub-path
# install (`https://host/gitea/o/r`) all fail closed (#15628). Callers must
# treat a failed parse as "unknown repository", not fall back to a looser guess.
_forge_nwo_from_url() {
  local url="${1:-}" scheme rest authority path
  url="${url#"${url%%[![:space:]]*}"}"
  url="${url%"${url##*[![:space:]]}"}"
  url="${url%/}"
  url="${url%.git}"
  url="${url%/}"
  [[ -n "$url" ]] || return 1
  if [[ "$url" == *://* ]]; then
    scheme=$(printf '%s' "${url%%://*}" | tr '[:upper:]' '[:lower:]')
    case "$scheme" in
      https|http|ssh|git) ;;
      *) return 1 ;;
    esac
    rest="${url#*://}"
    [[ "$rest" == */* ]] || return 1
    authority="${rest%%/*}"
    path="${rest#*/}"
    [[ -n "${authority##*@}" ]] || return 1
  elif [[ "$url" =~ ^[^/@:[:space:]]+@([^/:[:space:]]+):(.*)$ ]]; then
    path="${BASH_REMATCH[2]}"
  else
    return 1
  fi
  [[ "$path" =~ ^([^/[:space:]]+)/([^/[:space:]]+)$ ]] || return 1
  printf '%s/%s' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
}

# _forge_nwo_from_remote -> echoes owner/repo parsed from `git remote get-url
# origin`, with ZERO API calls. Deliberately NOT forge_get_repo_nwo(), whose
# GitHub branch tries `gh repo view` first -- that is GraphQL-backed, so it can
# fail for unrelated reasons in the middle of the very recovery path that
# exists because a `gh` call just failed (#4659's lesson, applied here).
_forge_nwo_from_remote() {
  # Prefer the CONFIGURED url: `git remote get-url` applies url.<base>.insteadOf
  # transport rewrites (e.g. a local bare repo), which is not forge identity and
  # would parse as "unknown repository". Fall back to get-url if it fails to parse.
  local remote_url nwo
  remote_url=$(git config --get remote.origin.url 2>/dev/null || echo "")
  if [[ -n "$remote_url" ]] && nwo=$(_forge_nwo_from_url "$remote_url"); then
    printf '%s' "$nwo"
    return 0
  fi
  remote_url=$(git remote get-url origin 2>/dev/null || echo "")
  [[ -n "$remote_url" ]] || return 1
  _forge_nwo_from_url "$remote_url"
}

# loom_write_repo [OWNER/REPO] -> Loom writes only to repos it manages (#9548).
# Prints the OWNER/REPO a comment, label edit, merge or lease write may name
# (callers pass it as --repo / repos/OWNER/REPO), or the reason on stderr and
# returns 1. With no argument the target is what gh resolves from this
# checkout, which must be its origin: gh prefers an `upstream` remote, so a fork
# checkout would otherwise write to the upstream project. The decision is
# `loom-daemon forge may-write` (loom-daemon/src/write_scope.rs: managed repo +
# the credential has WRITE). See .loom/docs/comment-trust.md.
# requires-daemon: forge optional   With no binary, or one predating `may-write` (any exit but 0/1, or 0 without OWNER/REPO on stdout), the fallback allows a write only when the checkout's ONLY remote is origin, only to origin, and GH_REPO is unset or origin: it cannot check permission, but it cannot reach any repository but the one this Loom checkout was cloned from.
loom_write_repo() {
  local want="${1:-}" out rc=0 err origin; err="$(mktemp)"; origin="$(_forge_nwo_from_remote)" || origin=""
  if [[ -n "$want" ]]; then out="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge may-write --repo "$want" 2>"$err")" || rc=$?; else out="$("${LOOM_DAEMON_BIN:-loom-daemon}" forge may-write 2>"$err")" || rc=$?; fi
  [[ $rc -ne 1 ]] || { echo "write-scope: refusing the write: $(cat "$err")" >&2; rm -f "$err"; return 1; }; rm -f "$err"; [[ $rc -ne 0 || "$out" != */* ]] || { printf '%s\n' "$out"; return 0; }
  if [[ -n "$origin" && "$(git remote 2>/dev/null)" == "origin" && ( -z "$want" || "$want" == "$origin" ) && ( -z "${GH_REPO:-}" || "$GH_REPO" == "$origin" ) ]]; then printf '%s\n' "$origin"; return 0; fi
  echo "write-scope: refusing the write${want:+ to $want}: loom-daemon forge may-write is unavailable, and without it only a checkout whose one remote is origin may write, and only to origin${origin:+ ($origin)}" >&2; return 1
}

# _forge_gh_app_fresh_token <owner/repo> -> echoes a FRESHLY minted
# installation token (cache bypassed), or returns 1 when no GitHub App is
# configured on this host / the mint failed. Returning 1 is the common,
# expected case (most hosts have no App), and simply skips rung 2.
#
# LOOM_GITHUB_APP_SCRIPT overrides the minter's path (same test-seam
# convention as LOOM_GITHUB_APP_CACHE_DIR in github-app-token.sh itself).
_forge_gh_app_fresh_token() {
  local nwo="$1" script resp
  script="${LOOM_GITHUB_APP_SCRIPT:-$_LOOM_FORGE_HELPERS_LIB_DIR/github-app-token.sh}"
  [[ -n "$nwo" && -r "$script" ]] || return 1
  command -v jq >/dev/null 2>&1 || return 1
  resp=$(bash "$script" get-token --force "$nwo" 2>/dev/null) || return 1
  [[ "$(printf '%s' "$resp" | jq -r '.status // empty' 2>/dev/null)" == "ok" ]] || return 1
  local token
  token=$(printf '%s' "$resp" | jq -r '.token // empty' 2>/dev/null)
  [[ -n "$token" ]] || return 1
  printf '%s' "$token"
}

# _forge_cmd_attempt <mode> <token> <stdout_file> <stderr_file> <cmd> [args...]
# Runs one rung of the ladder for an ARBITRARY command. `env` (not a bash
# var-assignment prefix) does the credential swap so the override is
# unambiguously in the child's environment and nowhere else -- this shell's own
# env is never mutated.
#
# The command need not be `gh` itself (#6752): `loom-daemon forge …` shells out
# to `gh` internally and therefore resolves its credential from exactly the same
# `GH_TOKEN` / `GH_CONFIG_DIR` / `GITHUB_TOKEN` environment, so swapping those
# for the child escalates the native path identically to the shell path.
_forge_cmd_attempt() {
  local mode="$1" token="$2" out_file="$3" err_file="$4"
  shift 4
  local rc=0
  case "$mode" in
    ambient)
      "$@" >"$out_file" 2>"$err_file" || rc=$?
      ;;
    app-token)
      env GH_TOKEN="$token" "$@" >"$out_file" 2>"$err_file" || rc=$?
      ;;
    personal-token)
      env -u GITHUB_TOKEN -u GH_CONFIG_DIR GH_TOKEN="$token" "$@" >"$out_file" 2>"$err_file" || rc=$?
      ;;
    personal-ambient)
      env -u GH_TOKEN -u GITHUB_TOKEN -u GH_CONFIG_DIR "$@" >"$out_file" 2>"$err_file" || rc=$?
      ;;
  esac
  return "$rc"
}

# Run `<cmd> <args...>`, escalating the credential on -- and ONLY on -- an
# App-installation permission-scope 403 (#6074, generalized beyond `gh` by
# #6752). The command's own exit code is preserved verbatim on every rung, so a
# caller that assigns meaning to specific codes (`loom-daemon forge auto-merge`
# exits 3 = forge declined, 4 = head-SHA mismatch) still sees them: neither
# carries the integration-403 signature, so neither is ever retried.
#
# Usage: forge_cmd_perm_safe loom-daemon forge auto-merge 42 --method squash
# Stdout: the wrapped call's stdout.
# Returns the last attempt's exit code; stderr carries the last attempt's error
# text so an outer rate-limit/head-mismatch check still sees what it said.
# A caller whose write was gated on something that can go stale sets
# _LOOM_PERM_RETRY_GUARD (#18111): that command must pass immediately before
# every repeat, or the ladder stops without sending it.
_forge_cmd_retry() {
  if [[ -n "${_LOOM_PERM_RETRY_GUARD:-}" ]]; then
    # The guard is its own operation: it must not inherit the write's booking.
    if ! (unset LOOM_GH_BOOKED LOOM_GH_SANCTIONED_SCRIPT; eval "$_LOOM_PERM_RETRY_GUARD") >/dev/null 2>&1 </dev/null; then
      # The merge loop's moved-base wording: it holds (exit 5) on every executor.
      echo "Base branch was modified or could not be re-verified; credential retry not sent." >"$3"
      : >"$4"
      return 1
    fi
  fi
  _forge_cmd_attempt "$@"
}

# Read the settings once and emit only the config that tree-checks consumes.
# Empty output means checks are unset or empty. A bad read fails closed.
_forge_tree_checks_config() {
  jq -cs '
    if length == 1 then .[0] else error("expected one config document") end
    | .merge
    | select(.treeChecks != null and .treeChecks != [])
    | {merge: {treeChecks, treeChecksTimeoutSecs}}
  ' "$1"
}

# _forge_tree_checks_retry_guard CONFIG SNAPSHOT NWO PR BASE_REF CMD...
# Check the captured settings, then verify they are still live and read the PR
# last so a base advance or retarget during the checks holds the retry (#18111).
# fd 9 is merge-pr.sh's stderr, even when the executor captures helper output.
_forge_tree_checks_retry_guard() {
  local config="$1" snapshot="$2" nwo="$3" pr="$4" base_ref="$5"
  local result receipt verdict base_sha live_config pr_json
  shift 5
  { true >&9; } 2>/dev/null || exec 9>/dev/null
  if ! result="$("$@" --report-base-sha <<<"$snapshot" 2>&9)"; then
    [[ -z "$result" ]] || printf '%s\n' "$result" >&9
    return 1
  fi
  [[ "$result" == *$'\n'* ]] || return 1
  receipt="${result%%$'\n'*}"
  verdict="${result#*$'\n'}"
  [[ "$receipt" =~ ^LOOM-TREE-CHECKS-BASE\ ([0-9a-f]{40}|[0-9a-f]{64})$ ]] || return 1
  base_sha="${BASH_REMATCH[1]}"
  case "$verdict" in
    LOOM-TREE-CHECKS-CLEAN) ;;
    LOOM-TREE-CHECKS-BYPASSED*) printf 'WARNING: credential retry: %s\n' "$verdict" >&9 ;;
    *) return 1 ;;
  esac
  live_config="$(_forge_tree_checks_config "$config")" || return 1
  [[ -n "$snapshot" && "$live_config" == "$snapshot" ]] || return 1
  pr_json="$(forge_get_pr_nocache "$nwo" "$pr" "${GH:-gh}")" || return 1
  # Slurp: jq 1.6 `-e` exits 0 on an empty read; require exactly one document.
  jq -es --arg ref "$base_ref" --arg sha "$base_sha" \
    'length == 1 and (.[0] | .base.ref == $ref and .base.sha == $sha)' <<<"$pr_json" >/dev/null
}

forge_cmd_perm_safe() {
  local out_file err_file rc=0
  out_file=$(mktemp)
  err_file=$(mktemp)

  _forge_cmd_attempt ambient "" "$out_file" "$err_file" "$@" || rc=$?

  if [[ $rc -ne 0 ]] && is_app_permission_error "$(cat "$err_file" "$out_file" 2>/dev/null)"; then
    local nwo token
    nwo=$(_forge_nwo_from_remote || echo "")

    # Rung 2: force a fresh installation-token mint, bypassing the ~1h cache.
    if token=$(_forge_gh_app_fresh_token "$nwo"); then
      echo "forge: 403 'not accessible by integration' — retrying with a freshly minted installation token (#6074)" >&2
      rc=0
      _forge_cmd_retry app-token "$token" "$out_file" "$err_file" "$@" || rc=$?
    fi

    # Rung 3: a personal token. Only worth trying when it is actually a
    # DIFFERENT credential from rung 1 -- with no App-delivered token in the
    # environment, `personal-ambient` would re-run rung 1 verbatim.
    if [[ $rc -ne 0 ]] && is_app_permission_error "$(cat "$err_file" "$out_file" 2>/dev/null)"; then
      if [[ -n "${LOOM_PERSONAL_GH_TOKEN:-}" ]]; then
        echo "forge: still 403 after a fresh mint — falling back to LOOM_PERSONAL_GH_TOKEN (#6074)" >&2
        rc=0
        _forge_cmd_retry personal-token "$LOOM_PERSONAL_GH_TOKEN" "$out_file" "$err_file" "$@" || rc=$?
      elif [[ -n "${GH_CONFIG_DIR:-}${GH_TOKEN:-}${GITHUB_TOKEN:-}" ]]; then
        echo "forge: still 403 after a fresh mint — falling back to the ambient personal gh credential (#6074)" >&2
        rc=0
        _forge_cmd_retry personal-ambient "" "$out_file" "$err_file" "$@" || rc=$?
      fi
    fi
  fi

  local out err
  out=$(cat "$out_file" 2>/dev/null || true)
  err=$(cat "$err_file" 2>/dev/null || true)
  rm -f "$out_file" "$err_file"

  if [[ -n "$out" ]]; then
    printf '%s\n' "$out"
  fi
  if [[ $rc -ne 0 && -n "$err" ]]; then
    printf '%s\n' "$err" >&2
  fi
  return "$rc"
}

# Run `gh <args...>` through the same ladder (#6074). Every write call site that
# a Builder depends on (PR create, issue comment, label edit) routes through
# this; it is a thin `gh`-prefixed spelling of forge_cmd_perm_safe, so the two
# stay behaviourally identical by construction.
#
# Usage: forge_gh_perm_safe pr create --title T --body B ...
# Stdout: the wrapped call's stdout (e.g. the new PR's URL).
# Returns the last attempt's exit code; stderr carries the last attempt's
# error text so an outer rate-limit check still sees what `gh` actually said.
forge_gh_perm_safe() {
  LOOM_GH_SANCTIONED_SCRIPT=1 forge_cmd_perm_safe gh "$@"
}

# Post a comment on an issue OR a pull request through the daemon's comment
# chokepoint (`loom-daemon forge comment`, #9818), which owns the posting
# semantics and the dashboard footer (#9774). There is no gh fallback (#9865):
# a comment posted without the daemon would ship unfootered, which is exactly
# what #9774 exists to prevent, so a missing binary is a loud failure.
# Usage: forge_gh_comment_rl_safe NWO NUMBER BODY [IS_PR]
# Returns 0 on success, 1 on failure (daemon stderr or the minimum-version
# message on stderr), or 75 when the daemon deferred the comment because the
# fleet captain's content-creation budget said to wait (#17578): nothing was
# posted and the caller may retry later.
forge_gh_comment_rl_safe() {
  local nwo="$1" number="$2" body="$3" is_pr="${4:-0}" rc=0
  nwo="$(loom_write_repo "$nwo")" || return 1  # #9548
  local self_bin="${LOOM_DAEMON_SELF_BIN:-$(loom_resolve_self_daemon_bin "$(git rev-parse --show-toplevel 2>/dev/null || pwd)" 2>/dev/null || true)}"
  if [[ -z "$self_bin" ]]; then
    echo "comment posting requires loom-daemon >= 0.19.598 (#9865)" >&2
    return 1
  fi
  local daemon_args=(forge comment "$number" --repo "$nwo" --body "$body")
  [[ "$is_pr" == "1" ]] && daemon_args+=(--pr)
  "$self_bin" "${daemon_args[@]}" >/dev/null || rc=$?
  # #17578: the captain's budget said to wait — nothing was posted; the
  # caller's "retry later" (EX_TEMPFAIL), never a failure.
  [[ "$rc" -ne 75 ]] || return 75
  [[ "$rc" -eq 0 ]] || return 1
  return 0
}

# Reopen a closed issue via `gh issue reopen`, falling back to a REST PATCH
# (state=open) on a GraphQL rate-limit rejection.
# Usage: forge_gh_reopen_issue_rl_safe NWO ISSUE_NUMBER
forge_gh_reopen_issue_rl_safe() {
  local nwo="$1" issue_num="$2"
  local out; nwo="$(loom_write_repo "$nwo")" || return 1  # #9548
  if out=$(gh issue reopen "$issue_num" --repo "$nwo" 2>&1); then
    return 0
  fi
  if is_rate_limit_error "$out"; then
    if gh api "repos/$nwo/issues/$issue_num" -X PATCH -f state=open >/dev/null 2>&1; then
      return 0
    fi
    echo "gh issue reopen rate-limited on #$issue_num, and the REST fallback also failed: $out" >&2
    return 1
  fi
  echo "$out" >&2
  return 1
}

# Swap one label for another on an issue via `gh issue edit --remove-label
# --add-label`, falling back to two REST calls (DELETE the old label, POST
# the new one) on a GraphQL rate-limit rejection. The label name is
# percent-encoded for the DELETE path segment (GitHub labels commonly contain
# `:`, e.g. `loom:building`, which must be encoded as `%3A`).
# Usage: forge_gh_swap_label_rl_safe NWO ISSUE_NUMBER REMOVE_LABEL ADD_LABEL
forge_gh_swap_label_rl_safe() {
  local nwo="$1" issue_num="$2" remove_label="$3" add_label="$4"
  local out; nwo="$(loom_write_repo "$nwo")" || return 1  # #9548
  if out=$(forge_gh_perm_safe issue edit "$issue_num" --repo "$nwo" \
      --remove-label "$remove_label" --add-label "$add_label" 2>&1); then
    return 0
  fi
  if is_rate_limit_error "$out"; then
    local encoded_remove ok=true
    encoded_remove="${remove_label//:/%3A}"
    gh api "repos/$nwo/issues/$issue_num/labels/$encoded_remove" -X DELETE >/dev/null 2>&1 || ok=false
    gh api "repos/$nwo/issues/$issue_num/labels" -f "labels[]=$add_label" >/dev/null 2>&1 || ok=false
    if [[ "$ok" == "true" ]]; then
      return 0
    fi
    echo "gh issue edit (label swap) rate-limited on #$issue_num, and the REST fallback also failed: $out" >&2
    return 1
  fi
  echo "$out" >&2
  return 1
}

# Remove a single label from an issue via `gh issue edit --remove-label`,
# falling back to a REST DELETE on a GraphQL rate-limit rejection. Mirrors
# forge_gh_swap_label_rl_safe's REST-fallback shape (#4856) minus the
# add-label half — used where the target issue is closed and should NOT be
# returned to any queue (#6199: stripping an orphaned `loom:building` claim
# from an issue a merge just closed, as opposed to the swap-to-`loom:issue`
# case for a still-open partial-increment issue).
# Idempotent: `gh issue edit --remove-label` on a label the issue does not
# carry, and the REST DELETE fallback on the same, both succeed as no-ops.
# Usage: forge_gh_remove_label_rl_safe NWO ISSUE_NUMBER LABEL
forge_gh_remove_label_rl_safe() {
  local nwo="$1" issue_num="$2" label="$3"
  local out; nwo="$(loom_write_repo "$nwo")" || return 1  # #9548
  if out=$(forge_gh_perm_safe issue edit "$issue_num" --repo "$nwo" \
      --remove-label "$label" 2>&1); then
    return 0
  fi
  if is_rate_limit_error "$out"; then
    local encoded_label
    encoded_label="${label//:/%3A}"
    if gh api "repos/$nwo/issues/$issue_num/labels/$encoded_label" -X DELETE >/dev/null 2>&1; then
      return 0
    fi
    echo "gh issue edit (label remove) rate-limited on #$issue_num, and the REST fallback also failed: $out" >&2
    return 1
  fi
  echo "$out" >&2
  return 1
}

# File a NEW issue via `gh issue create`, falling back to a single REST POST
# to `repos/{nwo}/issues` on a GraphQL rate-limit rejection (#5047).
#
# `gh issue create` is GraphQL-backed, so every issue-filing role (Architect,
# Auditor, Curator decomposition, Builder decomposition, Doctor, Hermit,
# Judge) died outright once the GraphQL pool exhausted -- even though the
# independent REST pool routinely sits ~99% unused at that moment (observed
# 2026-08-03: core 19/5000 consumed vs graphql 1378/5000). Comments, labels
# and state already had REST fallbacks (#4856, above); creation did not.
#
# **Labels are applied atomically with creation on BOTH paths** -- `--label`
# on the primary path, a `labels` array in the same POST body on the REST
# path. Never degrade this to create-then-label: that doubles the request
# count under exactly the conditions where requests are scarce, and can
# half-fail, leaving an unlabelled issue that no role's queue query finds.
#
# NWO may be the empty string, meaning "the repo of the current working
# directory". Since #9548 that is resolved by `loom_write_repo` before anything
# is filed: to the checkout's origin, and only when gh resolves there too, the
# repo is managed here, and the credential can write it. Both paths then name
# that repo explicitly. The `{owner}/{repo}` placeholder this used to prefer is
# expanded by gh from an `upstream` remote ahead of `origin`, so it is no
# longer reached. The resolution itself makes no GraphQL call (git config plus
# a cached REST probe), which keeps #4659's reason for avoiding
# `gh repo view --json nameWithOwner` intact.
#
# This is the single-sourced recipe referenced by the role prompts that file
# issues (architect.md, auditor.md, builder-complexity.md, builder-pr.md,
# curator.md, doctor.md, hermit.md, hermit-patterns.md, judge.md) -- via the
# executable wrapper `create-issue.sh`. Update this function, not each
# prompt, if the recipe needs to change.
#
# Usage: forge_gh_create_issue_rl_safe NWO TITLE BODY [LABEL...]
# Stdout: the new issue's URL (both paths).
# Returns 0 on success (either path), 1 on failure (message on stderr).
#
# NEVER returns silently (#8289). "No URL and no error text" was a reachable
# outcome here, reproduced with a stubbed forge on 2026-09-19 in three shapes,
# all of which leave the caller unable to tell a refusal from a crash:
#   1. `gh issue create` exits non-zero with EMPTY stderr (killed by a signal,
#      OOM, a wrapper that exits without writing) -> `echo "$err" >&2` printed
#      one BLANK LINE and returned 1.
#   2. it exits non-zero with its error text on STDOUT instead -> that text
#      was captured into $out and dropped on the failure path; stderr empty.
#   3. it exits ZERO with empty stdout -> the caller was handed an empty
#      "URL" and a success return, i.e. a filing that silently did nothing.
# All three now land on one always-populated error line, which quotes the
# forge's own text when there is any and synthesizes one (exit code + stray
# stdout) when there is not. (3) returns 1 rather than a bogus success, and
# the message says the issue MAY exist: "created but URL not reported" and
# "not created" are indistinguishable from here, so a caller must LOOK before
# retrying rather than blind-retry into a real duplicate.
#
# Implemented as two MODIFIED lines, no added ones, on purpose: a "never
# silent" guarantee belongs at the point of failure, not in a sibling module
# the one caller would have to remember to route through.
forge_gh_create_issue_rl_safe() {
  local nwo="$1" title="$2" body="$3"; nwo="$(loom_write_repo "$nwo")" || return 1  # #9548
  shift 3
  local labels=("$@")

  # loom_write_repo always yields a repo (#9548), so it is named unconditionally.
  local -a create_args=(--title "$title" --body "$body" --repo "$nwo")
  local label
  for label in "${labels[@]+"${labels[@]}"}"; do
    create_args+=(--label "$label")
  done

  # Capture stdout (the issue URL) separately from stderr (the error text the
  # rate-limit signature table is matched against), so a successful create
  # never returns gh's progress chatter as the URL.
  # t0 bounds the #9714 duplicate probe: taken BEFORE the attempt, minus skew.
  local err_file out err rc=0 t0; t0=$(jq -nr 'now - 60 | todate')
  err_file=$(mktemp)
  out=$(forge_gh_perm_safe issue create "${create_args[@]}" 2>"$err_file") || rc=$?
  err=$(cat "$err_file" 2>/dev/null || true)
  rm -f "$err_file"

  # The `-n "$out"` half is load-bearing (#8289): exit 0 with empty stdout is
  # NOT a success to pass on -- it hands the caller an empty "URL" and a zero
  # return, i.e. a filing that silently did nothing. Falling through instead
  # lands on the final, always-populated error line below.
  if [[ $rc -eq 0 && -n "${out//[[:space:]]/}" ]]; then
    printf '%s\n' "$out"
    return 0
  fi

  # #9714: a server error ("Something went wrong while executing your query",
  # HTTP 502/503/504) also falls back -- but unlike a rate-limit rejection,
  # which is refused BEFORE execution, the mutation may have committed. So
  # first reconcile against the non-search, DB-consistent issue listing (the
  # search index lags creation by exactly the window that matters): an
  # exact-title non-PR issue since t0 is adopted; an unreadable listing, or a
  # FULL first page with no match (the original may be on page two), means NO
  # POST. An empty t0 (jq failure) yields `since=`, which the forge rejects ->
  # also no POST. Empty stderr / invalid JSON / signals never get here; they
  # keep the #8289 "MAY exist" message below. is_rate_limit_error is shared
  # by every #4856 fallback, so the server-error table stays local.
  local server_err=0; grep -qiE 'something went wrong while executing your query|HTTP 50[234]' <<<"$err" && server_err=1
  if is_rate_limit_error "$err" || [[ $server_err -eq 1 ]]; then
    local rest_path="repos/$nwo/issues" listing hit payload labels_json
    if ! is_rate_limit_error "$err"; then
      if ! listing=$(gh api "$rest_path?state=all&sort=created&direction=desc&per_page=20&since=$t0" 2>/dev/null) \
          || ! hit=$(jq -r --arg t "$title" 'def tr: gsub("^\\s+|\\s+$"; ""); map(select(.pull_request == null and (.title | tr) == ($t | tr)))[0].html_url // (if length >= 20 then error("full page") else empty end)' <<<"$listing" 2>/dev/null); then
        echo "gh issue create hit a server error, and the duplicate probe failed or could not prove absence, so no REST retry was made. The issue MAY exist; check the forge before re-filing rather than blind-retrying. ($err)" >&2
        return 1
      fi
      [[ -n "$hit" ]] && { printf '%s\n' "$hit"; return 0; }
    fi
    # One POST carries title + body + labels together. `--input -` takes the
    # JSON body on stdin, which also sidesteps the guard false positive where
    # a heredoc body containing `>=` is classified as a Bash redirect.
    labels_json=$(jq -nc '$ARGS.positional' --args "${labels[@]+"${labels[@]}"}")
    payload=$(jq -n --arg t "$title" --arg b "$body" --argjson l "$labels_json" \
      '{title: $t, body: $b, labels: $l}')
    if out=$(printf '%s' "$payload" \
        | gh api --method POST "$rest_path" --input - --jq '.html_url' 2>/dev/null); then
      printf '%s\n' "$out"
      return 0
    fi
    echo "gh issue create failed ($err), and the REST fallback also failed." >&2
    return 1
  fi

  # The forge's own words when it gave any; otherwise a message synthesized
  # from what we DO know -- exit code, plus whatever it wrote to stdout (an
  # error routed to the wrong stream, or the empty "URL" of the exit-0 case
  # above). `$err` is command-substituted, so a stderr of nothing but a
  # newline arrives here as the empty string and takes the default too. This
  # line is never allowed to print nothing: that WAS the silent exit (#8289).
  echo "${err:-gh issue create produced no error text (exit $rc) and no usable issue URL (stdout: ${out:-<empty>}) -- killed, or a wrapper that failed silently? The issue MAY exist; check the forge before re-filing rather than blind-retrying.}" >&2
  return 1
}

# --- Formal review / inline review-comment ingestion (#7647) ----------------
#
# The three helpers below are the ONLY supported way to read a PR's formal
# review state. They exist because the pre-#7647 `forge_get_pr_reviews` made a
# single unpaginated request, emitted `.[].body` only, and swallowed every
# error as empty output — three separate ways to conclude "no blockers" from a
# read that never established it. That shape is what let a Judge approve
# kicad-tools#5369 over an unresolved same-head CHANGES_REQUESTED review it had
# never read.
#
# Contract for all three:
#   - FULL pagination. A truncated read is a failure, never a short result.
#   - COMPLETE records (NDJSON, one compact JSON object per line) — never bare
#     bodies: review id, state, commit/head association and timestamps are what
#     make a finding auditable against the current tree.
#   - FAIL CLOSED. Any read error returns non-zero with NO output. Callers must
#     branch on the exit code; empty stdout on its own never means "clean".
#
# Old bodies-only behaviour is one jq away for any caller that genuinely wants
# it: `forge_get_pr_reviews "$nwo" "$n" | jq -r 'select(.body != "") | .body'`.
#
# Wall-clock bound (#13927): every GitHub-branch read below runs `gh` under
# bounded_run with this budget. Override: LOOM_FORGE_REVIEW_READ_TIMEOUT
# (seconds). 0 restores the unbounded pre-#13927 behaviour. A timed-out read
# exits 124 (bounded_run normalizes to GNU timeout's code); callers treat any
# non-zero as fail-closed, and 124 specifically means "timed out", never
# "no reviews".
_LOOM_FORGE_REVIEW_READ_TIMEOUT="${LOOM_FORGE_REVIEW_READ_TIMEOUT:-60}"

# Run ONE review-read gh invocation under that budget (#13927). Preserves the
# `$gh_cmd` pass-through: tests stub it with a path, and `timeout`/bounded_run
# exec a path fine. Degrades to the plain unbounded call when the budget is 0
# or bounded-run.sh is absent (see the sourcing note at the top of this file).
# The override is RE-RESOLVED per call so `LOOM_FORGE_REVIEW_READ_TIMEOUT=1
# <script>` (tests, one-off loaded-host runs) is honored, not just a value
# present when this file was sourced.
_forge_review_read_run() {
  _LOOM_FORGE_REVIEW_READ_TIMEOUT="${LOOM_FORGE_REVIEW_READ_TIMEOUT:-60}"
  if [[ "$_LOOM_FORGE_REVIEW_READ_TIMEOUT" == "0" ]] \
    || ! declare -F bounded_run > /dev/null 2>&1; then
    "$@"
    return $?
  fi
  bounded_run "$_LOOM_FORGE_REVIEW_READ_TIMEOUT" "$@"
}

# Print the matching full head of an open PR that permits verdict writes.
# The compatibility writer calls this again before every mutation.
forge_reviewed_head() {
  local repo="$1" pr="$2" expected="$3" require_approval="${4:-}"
  local pull snapshot live open held approved rc=0
  pull="$(_forge_review_read_run gh api "repos/$repo/pulls/$pr?verify=$RANDOM-$RANDOM-$$" 2>/dev/null)" || rc=$?
  if [[ "$rc" -eq 124 ]]; then
    echo "forge: the final head read (gh api repos/$repo/pulls/$pr) timed out after ${LOOM_FORGE_REVIEW_READ_TIMEOUT:-60}s (LOOM_FORGE_REVIEW_READ_TIMEOUT, #14169)." >&2
  fi
  if [[ "$rc" -ne 0 ]] || ! snapshot="$(jq -er '
    select(.head.sha | strings | test("^[0-9a-f]{40}$"))
    | select(.labels | type == "array" and all(.[]; .name | type == "string" and test("\\S")))
    | [.head.sha, (.state == "open"),
       any(.labels[].name; . == "loom:frozen" or startswith("loom:operator")),
       (any(.labels[].name; . == "loom:pr") and
        (any(.labels[].name; IN("loom:review-requested", "loom:reviewing", "loom:changes-requested", "loom:ci-failure")) | not))]
    | @tsv
  ' <<< "$pull")"; then
    echo "forge: could not read the live PR head and labels for PR #$pr." >&2
    return 1
  fi
  IFS=$'\t' read -r live open held approved <<< "$snapshot"
  if [[ "$live" != "$expected"* ]]; then
    echo "forge: PR head moved to $live after review of $expected." >&2
    return 1
  fi
  if [[ "$open" != true || "$held" != false ]]; then
    echo "forge: PR #$pr is closed, frozen or held by the operator." >&2
    return 1
  fi
  if [[ "$require_approval" == approved && "$approved" != true ]]; then
    echo "forge: PR #$pr does not have a verified approval label transition." >&2
    return 1
  fi
  echo "$live"
}

# jq filter shared by both forges' review reads. Emits one compact JSON record
# per review. Gitea spells two states differently (REQUEST_CHANGES / COMMENT);
# they are normalized to GitHub's vocabulary so callers reconcile against one
# enum. Any other/unrecognized state is passed through verbatim so a caller can
# fail closed on it rather than silently treating it as benign.
_FORGE_REVIEW_RECORD_JQ='.[] | {
  id: (.id // 0),
  state: ((.state // "UNKNOWN") | ascii_upcase
          | if . == "REQUEST_CHANGES" then "CHANGES_REQUESTED"
            elif . == "COMMENT" then "COMMENTED"
            else . end),
  commit_id: (.commit_id // ""),
  submitted_at: (.submitted_at // ""),
  author: (.user.login // ""),
  body: (.body // "")
} | tojson'

# jq filter for inline (diff-anchored) review comments. `position == null` is
# GitHub for "this comment is anchored to a line that no longer exists in the
# current diff" — i.e. an OUTDATED finding, which needs explicit disposition,
# not automatic dismissal.
_FORGE_REVIEW_COMMENT_RECORD_JQ='.[] | {
  id: (.id // 0),
  review_id: (.pull_request_review_id // 0),
  in_reply_to_id: (.in_reply_to_id // 0),
  commit_id: (.commit_id // ""),
  original_commit_id: (.original_commit_id // ""),
  path: (.path // ""),
  outdated: (.position == null),
  author: (.user.login // ""),
  body: (.body // "")
} | tojson'

# GraphQL fallback for forge_get_pr_reviews' GitHub branch (#15009): a
# paginated pullRequest.reviews read mapped onto the identical record shape
# the REST path emits, so a REST reader shed (#14739) cannot turn the gate's
# one single-transport input into an automatic UNKNOWN while GraphQL still
# serves (the inline-thread read already had both paths). Called ONLY after a
# FAILED REST read — never after a 124, which must reach the caller as "timed
# out" and must not spend a second wall-clock budget (#13927). Fails closed
# exactly like the REST path: any gh failure, a GraphQL-level `errors`
# payload, a page missing the reviews connection / pageInfo / nodes, or a
# hasNextPage without a usable cursor is a non-zero return with NO output.
_forge_get_pr_reviews_github_graphql() {
  local nwo="$1"
  local pr_number="$2"
  local gh_cmd="${3:-gh}"

  forge_split_nwo "$nwo"

  local query='query($owner:String!,$repo:String!,$pr:Int!,$cursor:String){
    repository(owner:$owner,name:$repo){
      pullRequest(number:$pr){
        reviews(first:100,after:$cursor){
          pageInfo{hasNextPage endCursor}
          nodes{
            databaseId
            state
            commit{oid}
            submittedAt
            author{login}
            body
          }
        }
      }
    }
  }'

  local cursor="" page=0 response rc records="" page_records has_next
  while :; do
    page=$((page + 1))
    if [[ $page -gt 50 ]]; then
      echo "forge_get_pr_reviews: exceeded 50 GraphQL pages — refusing to report a truncated review list" >&2
      return 1
    fi

    if [[ -z "$cursor" ]]; then
      response=$(_forge_review_read_run "$gh_cmd" api graphql -f query="$query" \
        -F owner="$FORGE_OWNER" -F repo="$FORGE_REPO" -F pr="$pr_number")
    else
      response=$(_forge_review_read_run "$gh_cmd" api graphql -f query="$query" \
        -F owner="$FORGE_OWNER" -F repo="$FORGE_REPO" -F pr="$pr_number" \
        -F cursor="$cursor")
    fi
    rc=$?
    if [[ "$rc" -eq 124 ]]; then
      echo "forge_get_pr_reviews: the GraphQL review read timed out (#13927)" >&2
      return 124
    fi
    [[ "$rc" -ne 0 ]] && return 1

    # A GraphQL-level error rides a 200 with an `errors` key; a partial-data
    # response must not pass for a complete page.
    if printf '%s' "$response" | jq -e '.errors' > /dev/null 2>&1; then
      echo "forge_get_pr_reviews: GraphQL response carried errors — review read failed" >&2
      return 1
    fi

    # Structural guard: reviews + pageInfo + nodes must all be present. A
    # shape without them is a truncated/errored page, and guessing
    # "complete" is how a partial read becomes a false CLEAR.
    if ! printf '%s' "$response" \
      | jq -e '.data.repository.pullRequest.reviews
               | type == "object" and has("pageInfo") and has("nodes")' > /dev/null 2>&1; then
      echo "forge_get_pr_reviews: GraphQL page lacked the reviews/pageInfo shape — treating the read as incomplete" >&2
      return 1
    fi

    page_records=$(printf '%s' "$response" \
      | jq -c '.data.repository.pullRequest.reviews.nodes[] | {
          id: (.databaseId // 0),
          state: ((.state // "UNKNOWN") | ascii_upcase
                  | if . == "REQUEST_CHANGES" then "CHANGES_REQUESTED"
                    elif . == "COMMENT" then "COMMENTED"
                    else . end),
          commit_id: (.commit.oid // ""),
          submitted_at: (.submittedAt // ""),
          author: (.author.login // ""),
          body: (.body // "")
        }') || return 1
    # Buffered, not streamed: the fail-closed contract is NO output on a
    # failed read, and a page-2 failure must not leave page 1's records
    # looking like an answer.
    [[ -n "$page_records" ]] && records+="$page_records"$'\n'

    has_next=$(printf '%s' "$response" \
      | jq -r '.data.repository.pullRequest.reviews.pageInfo.hasNextPage') || return 1
    if [[ "$has_next" == "false" ]]; then
      break
    fi
    if [[ "$has_next" != "true" ]]; then
      echo "forge_get_pr_reviews: hasNextPage was not a boolean — treating the read as incomplete" >&2
      return 1
    fi
    cursor=$(printf '%s' "$response" \
      | jq -r '.data.repository.pullRequest.reviews.pageInfo.endCursor') || return 1
    if [[ -z "$cursor" || "$cursor" == "null" ]]; then
      echo "forge_get_pr_reviews: hasNextPage without a usable endCursor — treating the read as incomplete" >&2
      return 1
    fi
  done

  [[ -n "$records" ]] && printf '%s' "$records"
  return 0
}

# Get a PR's formal reviews as complete, fully-paginated NDJSON records.
#
# Usage: forge_get_pr_reviews NWO PR_NUMBER [GH_CMD]
# Output: one JSON object per line —
#   {"id":…,"state":"APPROVED|CHANGES_REQUESTED|COMMENTED|DISMISSED|PENDING|…",
#    "commit_id":"…","submitted_at":"…","author":"…","body":"…"}
# Exit: 0 on a complete read (including a genuinely empty review list),
#       non-zero on ANY read/pagination failure (fail closed),
#       124 when the read exceeded LOOM_FORGE_REVIEW_READ_TIMEOUT (#13927).
#
# GitHub: GET /repos/{nwo}/pulls/{n}/reviews — and, when that REST read FAILS
#   (non-zero, non-124), a paginated GraphQL pullRequest.reviews fallback
#   (#15009) emitting the identical record shape, so a REST reader shed
#   (#14739) cannot turn every approval into UNKNOWN while GraphQL serves. A
#   timed-out read is NEVER retried through the fallback: 124 reaches the
#   caller, and the #13927 wall-clock bound holds.
# Gitea: paginated GET /repos/{o}/{r}/pulls/{n}/reviews (unchanged).
# Always plain `gh` (never a cache wrapper): this read gates a verdict, and the
# review that landed 20 seconds ago is exactly the one a cache would hide.
forge_get_pr_reviews() {
  local nwo="$1"
  local pr_number="$2"
  local gh_cmd="${3:-gh}"

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    _forge_gitea_paginate "repos/$FORGE_OWNER/$FORGE_REPO/pulls/$pr_number/reviews" \
      "$_FORGE_REVIEW_RECORD_JQ"
    return $?
  fi

  local out rc
  out=$(_forge_review_read_run "$gh_cmd" api "repos/$nwo/pulls/$pr_number/reviews?per_page=100" --paginate \
    --jq "$_FORGE_REVIEW_RECORD_JQ")
  rc=$?
  if [[ "$rc" -eq 0 ]]; then
    # Byte-identical to the pre-#15009 stream: the record lines, and nothing
    # else — command substitution ate the trailing newline, so put one back
    # only when there were records at all.
    [[ -n "$out" ]] && printf '%s\n' "$out"
    return 0
  fi
  if [[ "$rc" -eq 124 ]]; then
    return 124
  fi
  echo "forge_get_pr_reviews: REST review read failed (rc $rc) — falling back to the GraphQL transport (#15009)" >&2
  _forge_get_pr_reviews_github_graphql "$nwo" "$pr_number" "$gh_cmd"
  return $?
}

# GraphQL fallback for forge_get_pr_conversation_comments (#15025): a paginated
# pullRequest.comments read, the sibling of the #15009 reviews fallback above.
# Called ONLY after a FAILED REST read — never after a 124 (#13927).
#
# Output shape: ONE JSON array of REST-shaped comment objects
# ({id, user:{login,type}, author_association, body, created_at}). The only
# consumer is `loom-daemon forge trusted-comments`, which authenticates on the
# author, and the gate's verdict jq reads `.id` / `.user.login`. GraphQL says
# "this author is an App" with `author.__typename == "Bot"` where REST says
# `user.type == "Bot"`; the mapping carries that signal into `user.type` so the
# trust verdict is the same on either transport. A deleted (null) author maps
# to `user:null`, which no trust rule accepts.
#
# Fails closed exactly like the reviews fallback: any gh failure, a GraphQL
# `errors` payload, a page missing the comments connection / pageInfo / nodes,
# a non-boolean hasNextPage, or a hasNextPage without a cursor is a non-zero
# return with NO output. A genuinely empty list is `[]` (rc 0), which is how a
# complete zero-comment read is told apart from a read that never happened.
_forge_get_pr_conversation_comments_github_graphql() {
  local nwo="$1"
  local pr_number="$2"
  local gh_cmd="${3:-gh}"

  forge_split_nwo "$nwo"

  local query='query($owner:String!,$repo:String!,$pr:Int!,$cursor:String){
    repository(owner:$owner,name:$repo){
      pullRequest(number:$pr){
        comments(first:100,after:$cursor){
          pageInfo{hasNextPage endCursor}
          nodes{
            databaseId
            author{login __typename}
            authorAssociation
            body
            createdAt
          }
        }
      }
    }
  }'

  local cursor="" page=0 response rc records="" page_records has_next
  while :; do
    page=$((page + 1))
    if [[ $page -gt 50 ]]; then
      echo "forge_get_pr_conversation_comments: exceeded 50 GraphQL pages — refusing to report a truncated comment list" >&2
      return 1
    fi

    if [[ -z "$cursor" ]]; then
      response=$(_forge_review_read_run "$gh_cmd" api graphql -f query="$query" \
        -F owner="$FORGE_OWNER" -F repo="$FORGE_REPO" -F pr="$pr_number")
    else
      response=$(_forge_review_read_run "$gh_cmd" api graphql -f query="$query" \
        -F owner="$FORGE_OWNER" -F repo="$FORGE_REPO" -F pr="$pr_number" \
        -F cursor="$cursor")
    fi
    rc=$?
    if [[ "$rc" -eq 124 ]]; then
      echo "forge_get_pr_conversation_comments: the GraphQL comment read timed out (#13927)" >&2
      return 124
    fi
    [[ "$rc" -ne 0 ]] && return 1

    if printf '%s' "$response" | jq -e '.errors' > /dev/null 2>&1; then
      echo "forge_get_pr_conversation_comments: GraphQL response carried errors — comment read failed" >&2
      return 1
    fi

    if ! printf '%s' "$response" \
      | jq -e '.data.repository.pullRequest.comments
               | type == "object" and has("pageInfo") and (.nodes | type == "array")' > /dev/null 2>&1; then
      echo "forge_get_pr_conversation_comments: GraphQL page lacked the comments/pageInfo shape — treating the read as incomplete" >&2
      return 1
    fi

    page_records=$(printf '%s' "$response" \
      | jq -c '.data.repository.pullRequest.comments.nodes[]
          | select(. != null)
          | {
              id: (.databaseId // 0),
              user: (if .author == null then null
                     else {login: (.author.login // ""),
                           type: (if .author.__typename == "Bot" then "Bot" else "User" end)}
                     end),
              author_association: (.authorAssociation // "NONE"),
              body: (.body // ""),
              created_at: (.createdAt // "")
            }') || return 1
    # Buffered, not streamed: a page-2 failure must not leave page 1's records
    # looking like an answer.
    [[ -n "$page_records" ]] && records+="$page_records"$'\n'

    has_next=$(printf '%s' "$response" \
      | jq -r '.data.repository.pullRequest.comments.pageInfo.hasNextPage') || return 1
    if [[ "$has_next" == "false" ]]; then
      break
    fi
    if [[ "$has_next" != "true" ]]; then
      echo "forge_get_pr_conversation_comments: hasNextPage was not a boolean — treating the read as incomplete" >&2
      return 1
    fi
    cursor=$(printf '%s' "$response" \
      | jq -r '.data.repository.pullRequest.comments.pageInfo.endCursor') || return 1
    if [[ -z "$cursor" || "$cursor" == "null" ]]; then
      echo "forge_get_pr_conversation_comments: hasNextPage without a usable endCursor — treating the read as incomplete" >&2
      return 1
    fi
  done

  if [[ -n "$records" ]]; then
    printf '%s' "$records" | jq -s -c '.' || return 1
  else
    printf '[]\n'
  fi
  return 0
}

# Get a PR's conversation (issue) comments, fully paginated, for the verdict
# trust filter (#12475, #15025).
#
# Usage: forge_get_pr_conversation_comments NWO PR_NUMBER [GH_CMD]
# Output: the comment listing as JSON — on the REST path exactly what
#   `gh api --paginate` streams (one array per page, concatenated); on the
#   GraphQL fallback ONE array of REST-shaped objects (see the fallback above).
#   `forge trusted-comments` accepts both.
# Exit: 0 on a complete read (including a genuinely empty list), non-zero on
#       ANY read/pagination failure (fail closed), 124 when the read exceeded
#       LOOM_FORGE_REVIEW_READ_TIMEOUT (#13927) — a timeout is never retried
#       through the fallback.
# Always plain `gh` (never a cache wrapper): this read gates a verdict.
forge_get_pr_conversation_comments() {
  local nwo="$1"
  local pr_number="$2"
  local gh_cmd="${3:-gh}"

  local out rc
  out=$(_forge_review_read_run "$gh_cmd" api "repos/$nwo/issues/$pr_number/comments?per_page=100" --paginate 2> /dev/null)
  rc=$?
  if [[ "$rc" -eq 0 ]]; then
    printf '%s\n' "$out"
    return 0
  fi
  if [[ "$rc" -eq 124 ]]; then
    return 124
  fi
  echo "forge_get_pr_conversation_comments: REST comment read failed (rc $rc) — falling back to the GraphQL transport (#15025)" >&2
  _forge_get_pr_conversation_comments_github_graphql "$nwo" "$pr_number" "$gh_cmd"
  return $?
}

# Get a PR's INLINE review comments (diff-anchored), fully paginated.
#
# Usage: forge_get_pr_review_comments NWO PR_NUMBER [GH_CMD]
# Output: one JSON object per line (see _FORGE_REVIEW_COMMENT_RECORD_JQ).
# Exit: 0 on a complete read, non-zero on ANY failure (fail closed);
#       124 when the GitHub-branch read timed out (#13927).
#
# GitHub: GET /repos/{nwo}/pulls/{n}/comments — a DIFFERENT endpoint from
#   /issues/{n}/comments (general PR conversation). Both exist; reading only the
#   issue-comments one is precisely the #7647 blind spot.
# Gitea: has no flat per-PR inline-comment endpoint, so the comments are
#   collected per review (GET /pulls/{n}/reviews/{id}/comments).
forge_get_pr_review_comments() {
  local nwo="$1"
  local pr_number="$2"
  local gh_cmd="${3:-gh}"

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    forge_split_nwo "$nwo"
    local review_ids review_id
    review_ids=$(forge_get_pr_reviews "$nwo" "$pr_number" | jq -r '.id') || return 1
    local id
    for id in $review_ids; do
      [[ "$id" =~ ^[0-9]+$ ]] || return 1
      review_id="$id"
      _forge_gitea_paginate \
        "repos/$FORGE_OWNER/$FORGE_REPO/pulls/$pr_number/reviews/$review_id/comments" \
        "$_FORGE_REVIEW_COMMENT_RECORD_JQ" || return 1
    done
    return 0
  fi

  _forge_review_read_run "$gh_cmd" api "repos/$nwo/pulls/$pr_number/comments?per_page=100" --paginate \
    --jq "$_FORGE_REVIEW_COMMENT_RECORD_JQ"
}

# Get a PR's review THREADS with their actual resolution state.
#
# Usage: forge_get_pr_review_threads NWO PR_NUMBER [GH_CMD]
# Output: one JSON object per line —
#   {"id":"…","is_resolved":true|false,"is_outdated":true|false,
#    "path":"…","author":"…","body":"…"}
# Exit: 0 on a complete read, 2 when the forge has no supported
#       thread-resolution interface (caller must fall back and fail closed on
#       the unknown resolution state — NOT treat it as resolved), 1 on failure
#       (including a per-page timeout, #13927: a bounded_run 124 is folded
#       into 1 here — callers already fall back on any non-zero).
#
# Resolution state is GraphQL-only on GitHub (REST exposes no `isResolved`), so
# this is the one read here that cannot use the REST pool. `gh api graphql` dies
# under GraphQL exhaustion — hence exit 1/2 being explicitly distinguishable so
# the caller degrades to "resolution unknown" rather than "nothing unresolved".
forge_get_pr_review_threads() {
  local nwo="$1"
  local pr_number="$2"
  local gh_cmd="${3:-gh}"

  if [[ "$FORGE_TYPE" != "github" ]]; then
    return 2
  fi

  forge_split_nwo "$nwo"

  local query='query($owner:String!,$repo:String!,$pr:Int!,$cursor:String){
    repository(owner:$owner,name:$repo){
      pullRequest(number:$pr){
        reviewThreads(first:100,after:$cursor){
          pageInfo{hasNextPage endCursor}
          nodes{
            id isResolved isOutdated
            comments(first:1){nodes{path author{login} body}}
          }
        }
      }
    }
  }'

  local cursor="" page=0 response threads has_next
  while :; do
    page=$((page + 1))
    if [[ $page -gt 50 ]]; then
      echo "forge_get_pr_review_threads: exceeded 50 pages — refusing to report a truncated thread list" >&2
      return 1
    fi

    if [[ -z "$cursor" ]]; then
      response=$(_forge_review_read_run "$gh_cmd" api graphql -f query="$query" \
        -F owner="$FORGE_OWNER" -F repo="$FORGE_REPO" -F pr="$pr_number") || return 1
    else
      response=$(_forge_review_read_run "$gh_cmd" api graphql -f query="$query" \
        -F owner="$FORGE_OWNER" -F repo="$FORGE_REPO" -F pr="$pr_number" \
        -F cursor="$cursor") || return 1
    fi

    threads=$(printf '%s' "$response" \
      | jq -c '.data.repository.pullRequest.reviewThreads.nodes[] | {
          id: .id,
          is_resolved: (.isResolved // false),
          is_outdated: (.isOutdated // false),
          path: (.comments.nodes[0].path // ""),
          author: (.comments.nodes[0].author.login // ""),
          body: (.comments.nodes[0].body // "")
        }') || return 1
    [[ -n "$threads" ]] && printf '%s\n' "$threads"

    has_next=$(printf '%s' "$response" \
      | jq -r '.data.repository.pullRequest.reviewThreads.pageInfo.hasNextPage') || return 1
    [[ "$has_next" != "true" ]] && break
    cursor=$(printf '%s' "$response" \
      | jq -r '.data.repository.pullRequest.reviewThreads.pageInfo.endCursor') || return 1
    [[ -z "$cursor" || "$cursor" == "null" ]] && return 1
  done

  return 0
}

# Page a Gitea list endpoint to exhaustion, applying JQ_FILTER to each page.
# Usage: _forge_gitea_paginate PATH JQ_FILTER [PAGE_LEN_JQ]
# Exit: 0 on a complete read, non-zero on any page failure or page-cap trip.
# PAGE_LEN_JQ computes one page's item count for the not-full-page stop rule;
# the default `length` fits a bare-array page. Endpoints that wrap the array
# in an object pass their own — e.g. the Actions-tasks page is an object
# whose `workflow_runs` holds the items, so `length` would count the object's
# keys (1) and end pagination after page 1 (#9879).
_forge_gitea_paginate() {
  local path="$1"
  local jq_filter="$2"
  local page_len_jq="${3:-length}"
  local limit=50 page=0 batch count sep

  while :; do
    page=$((page + 1))
    if [[ $page -gt 50 ]]; then
      echo "_forge_gitea_paginate: exceeded 50 pages for $path — refusing to report a truncated list" >&2
      return 1
    fi
    sep="?"
    [[ "$path" == *"?"* ]] && sep="&"
    batch=$(gitea_api GET "${path}${sep}limit=${limit}&page=${page}") || return 1
    count=$(printf '%s' "$batch" | jq "$page_len_jq") || return 1
    [[ "$count" =~ ^[0-9]+$ ]] || return 1
    if [[ "$count" -gt 0 ]]; then
      printf '%s' "$batch" | jq -r "$jq_filter" || return 1
    fi
    [[ "$count" -lt "$limit" ]] && break
  done

  return 0
}

# Get repo NWO (name with owner).
# Usage: forge_get_repo_nwo [GH_CMD]
# Returns "owner/repo" on stdout.
forge_get_repo_nwo() {
  local gh_cmd="${1:-gh}"
  local nwo

  if [[ "$FORGE_TYPE" == "gitea" ]]; then
    # Parse from git remote URL
    local remote_url
    remote_url=$(git remote get-url origin 2>/dev/null || echo "")
    if [[ -n "$remote_url" ]]; then
      nwo=$(_forge_nwo_from_url "$remote_url") || return 1
      echo "$nwo"
      return 0
    fi
    return 1
  else
    # GitHub: try gh repo view, fallback to git remote
    nwo=$("$gh_cmd" repo view --json nameWithOwner --jq '.nameWithOwner' 2>/dev/null) && [[ -n "$nwo" ]] && echo "$nwo" && return 0
    nwo=$(_forge_nwo_from_url "$(git remote get-url origin 2>/dev/null)") && [[ -n "$nwo" ]] && echo "$nwo" && return 0
    return 1
  fi
}
