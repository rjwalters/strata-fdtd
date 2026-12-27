#!/usr/bin/env bash
# test-resolve-config-checked.sh - Regression tests for carrying #15793's
# config-resolution diagnostic to the six bare `loom_resolve_config` call
# sites (#15873).
#
# loom_resolve_config fails only when jq itself does. Called bare inside a
# `$( )`, that failure took three shapes depending on the caller's errexit
# context: exit with jq's status and nothing naming the step or the root;
# carry on with an empty config; or, in github-app-token.sh, report the App as
# not configured, which every caller treats as "fall back to ambient (personal)
# auth". A guard or a documented best-effort read may soft-fail on purpose; a
# CLI, the role validator and the App token helper may not.
#
# loom_resolve_config_checked <root> <prefix> lifts #15796's
# _forge_resolve_config into config-resolver.sh: one diagnostic line naming
# the status and the root, the resolver's status returned, nothing on stdout.
# Each caller then states what the status means (`exit`/`return` at the four
# hard sites, `|| true` at the two best-effort ones).
#
# The stub jq here fails ONLY the resolver's final merge -- the per-tier reads
# go to the real jq -- which is #15793's shape (a stale installed copy passing
# the tiers through argv) and lets the JSON envelopes github-app-token.sh
# emits still be produced, so their status field can be asserted.
#
# This file tests:
#   1. the wrapper: success is the resolver's own output and silent; failure
#      is one diagnostic line + the resolver's status, under `set -e` and in
#      an `||` context; an unset/empty root or prefix does not trip `set -u`;
#   2. forge-helpers.sh keeps its "forge-helpers:" prefix through the helper;
#   3. the hard sites validate-roles.sh, loom-start.sh --dry-run and
#      loom-status.sh --json exit with the resolver's status and emit exactly
#      one diagnostic line naming the root;
#   4. github-app-token.sh never reports a failed resolve as
#      "not_configured": the CLI envelopes say "error" with the reason, and
#      github_app_configured / github_app_get_token return the resolver's
#      status, never 1, before any API call;
#   5. the best-effort sites archive-transcripts.sh and
#      loom_mcp_worker_personas keep their fallback (disabled / empty pool,
#      exit 0) and add the line;
#   6. with the real jq, the hard sites are unchanged (they succeed).
#
# Usage:
#   ./.loom/scripts/tests/test-resolve-config-checked.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

RESOLVER_LIB="$SCRIPTS_DIR/lib/config-resolver.sh"
FORGE_HELPERS_LIB="$SCRIPTS_DIR/lib/forge-helpers.sh"
GH_APP_LIB="$SCRIPTS_DIR/lib/github-app-token.sh"
MCP_CONFIG_LIB="$SCRIPTS_DIR/lib/mcp-config.sh"
VALIDATE_ROLES_SH="$SCRIPTS_DIR/validate-roles.sh"
LOOM_START_SH="$SCRIPTS_DIR/cli/loom-start.sh"
LOOM_STATUS_SH="$SCRIPTS_DIR/cli/loom-status.sh"
ARCHIVE_SH="$SCRIPTS_DIR/archive-transcripts.sh"

# shellcheck source=lib/assert.sh
source "$SCRIPT_DIR/lib/assert.sh"

if ! command -v jq >/dev/null 2>&1; then
    echo "jq not found on PATH -- skipping test-resolve-config-checked.sh"
    exit 0
fi
REAL_JQ="$(command -v jq)"

# The host's own App identity / archive / persona settings must not reach the
# children: every leg below resolves its config from the fixture workspace.
unset LOOM_GITHUB_APP_ID LOOM_GITHUB_APP_KEY_PATH LOOM_TRANSCRIPT_ARCHIVE LOOM_SAFEHOUSE_WORKER_PERSONAS

# shellcheck disable=SC2329,SC2317  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resolve-config-checked.XXXXXX")"
trap cleanup EXIT

# --- stub jq: present, real for everything but the resolver's merge ---------
STUB_BIN="$WORKDIR/stub-bin"
mkdir -p "$STUB_BIN"
{
    printf '#!/usr/bin/env bash\n'
    cat <<'STUB'
# Fails ONLY the resolver's final merge; every other call goes to the real jq.
prefix='reduce .[] as $t'
for arg in "$@"; do
  if [[ "${arg#"$prefix"}" != "$arg" ]]; then
    echo "stub jq: merge refused" >&2
    exit 126
  fi
done
STUB
    printf 'exec "%s" "$@"\n' "$REAL_JQ"
} >"$STUB_BIN/jq"
chmod +x "$STUB_BIN/jq"

# --- stub deps: loom-start.sh's `command -v` checks, and a curl that fails
# loudly if any leg reaches the GitHub API -----------------------------------
DEP_BIN="$WORKDIR/dep-bin"
mkdir -p "$DEP_BIN"
printf '#!/usr/bin/env bash\nexit 1\n' >"$DEP_BIN/tmux"
printf '#!/usr/bin/env bash\nexit 0\n' >"$DEP_BIN/claude"
printf '#!/usr/bin/env bash\necho "curl must not be reached" >&2\nexit 99\n' >"$DEP_BIN/curl"
chmod +x "$DEP_BIN/tmux" "$DEP_BIN/claude" "$DEP_BIN/curl"

# --- fixture: a git workspace with one terminal in the legacy tier ----------
# Every script under test reaches its resolve with a valid config in place, so
# a failure below is the resolver's, not a malformed or missing tier's.
WS="$(mktemp -d "${TMPDIR:-/tmp}/resolve-checked-ws.XXXXXX")"
mkdir -p "$WS/.loom"
cat >"$WS/.loom/config.json" <<'EOF'
{"terminals": [{"id": "t1", "name": "Builder", "roleConfig": {"roleFile": "builder.md"}}]}
EOF
git -C "$WS" init -q
WS="$(cd "$WS" && pwd -P)"

# JQ_MODE selects which jq (and deps) the children see: "stub" puts the stub
# bin first on PATH, "real" leaves the host's jq in place. The stub deps are
# always present so loom-start.sh's dependency check passes on any host.
JQ_MODE=stub
_child_path() {
    if [[ "$JQ_MODE" == "real" ]]; then
        printf '%s' "$DEP_BIN:$PATH"
    else
        printf '%s' "$STUB_BIN:$DEP_BIN:$PATH"
    fi
}

RUN_RC=0
RUN_OUT=""
RUN_ERR=""

# _run <cmd> [args...] -> the command with the child PATH, the private-defaults
# tier off and REPO_ROOT=<WS>, cwd=<WS>. Leaves the status in RUN_RC, stdout in
# RUN_OUT and stderr in RUN_ERR.
_run() {
    RUN_RC=0
    RUN_OUT="$(
        cd "$WS" && PATH="$(_child_path)" LOOM_CONFIG_DEFAULTS_FILE='' REPO_ROOT="$WS" "$@" 2>"$WORKDIR/stderr.txt"
    )" || RUN_RC=$?
    RUN_ERR="$(cat "$WORKDIR/stderr.txt")"
}

# _lib_run <errexit|checked> <lib> <body> -> a child bash that sources <lib>
# under `set -euo pipefail` and evals <body> with the same child PATH and
# REPO_ROOT=<WS>. "errexit" runs the body as a plain statement; "checked" runs
# it as `|| rc=$?` (errexit suspended -- the shape of every `if`/`||` caller)
# and reports `_GH_APP_LAST_ERROR` on stderr as a `last_error=[...]` line.
# Same RUN_* contract as _run.
_lib_run() {
    local mode="$1" lib="$2" body="$3"
    RUN_RC=0
    RUN_OUT="$(
        cd "$WORKDIR" && PATH="$(_child_path)" LOOM_CONFIG_DEFAULTS_FILE='' REPO_ROOT="$WS" bash -c '
            set -euo pipefail
            source "$1"
            shift
            mode="$1"
            shift
            rc=0
            if [[ "$mode" == errexit ]]; then
                eval "$1"
            else
                eval "$1" || rc=$?
                printf "rc=%s\nlast_error=[%s]\n" "$rc" "${_GH_APP_LAST_ERROR:-}" >&2
            fi
            exit "$rc"
        ' _ "$lib" "$mode" "$body" 2>"$WORKDIR/stderr.txt"
    )" || RUN_RC=$?
    RUN_ERR="$(cat "$WORKDIR/stderr.txt")"
}

# _has_line <text> <line> -> 0 when <line> is a whole line of <text>
_has_line() {
    local line
    while IFS= read -r line; do
        if [[ "$line" == "$2" ]]; then return 0; fi
    done <<<"$1"
    return 1
}

# _count_diag <text> -> how many lines of <text> are the wrapper's diagnostic
# (the `last_error=[...]` line _lib_run adds mentions the same words without
# the `<prefix>: ` shape, and must not count)
_count_diag() {
    local n=0 line
    while IFS= read -r line; do
        if [[ "$line" == *": config resolution failed (rc="* ]]; then n=$((n + 1)); fi
    done <<<"$1"
    echo "$n"
}

DIAG_SUFFIX='; resync .loom/scripts or check jq'

# _assert_diag_line <label> <prefix> -> the last run's stderr holds the whole
# diagnostic line for <prefix>: the step, the status and the workspace root.
_assert_diag_line() {
    local label="$1" prefix="$2"
    assert_eq "1" "$(_count_diag "$RUN_ERR")" "$label: exactly one diagnostic line"
    if _has_line "$RUN_ERR" "$prefix: config resolution failed (rc=126) for $WS$DIAG_SUFFIX"; then
        pass "$label: the line names the step, the status and the root"
    else
        fail "$label: the line names the step, the status and the root (stderr: $RUN_ERR)"
    fi
}

# _assert_no_api <label> -> the last run never reached the GitHub API
_assert_no_api() {
    assert_not_contains "$RUN_ERR" "curl must not be reached" "$1: no API call was made"
}

# --- 1. The wrapper ---------------------------------------------------------
echo "Testing loom_resolve_config_checked..."

JQ_MODE=stub
_lib_run checked "$RESOLVER_LIB" 'loom_resolve_config "$REPO_ROOT"'
assert_eq "126" "$RUN_RC" "precondition: the stub jq makes a bare loom_resolve_config fail"

_lib_run checked "$RESOLVER_LIB" 'loom_resolve_config_checked "$REPO_ROOT" probe'
assert_eq "126" "$RUN_RC" "checked wrapper in an || context: returns the resolver's status"
assert_eq "" "$RUN_OUT" "checked wrapper in an || context: nothing on stdout"
_assert_diag_line "checked wrapper in an || context" probe
assert_contains "$RUN_ERR" "stub jq: merge refused" "checked wrapper: the resolver's own stderr is kept"

_lib_run errexit "$RESOLVER_LIB" 'loom_resolve_config_checked "$REPO_ROOT" probe'
assert_eq "126" "$RUN_RC" "checked wrapper under set -e: exits with the resolver's status"
_assert_diag_line "checked wrapper under set -e" probe

_lib_run checked "$RESOLVER_LIB" 'loom_resolve_config_checked "$REPO_ROOT"'
assert_eq "126" "$RUN_RC" "no prefix: returns the resolver's status"
if _has_line "$RUN_ERR" "config-resolver: config resolution failed (rc=126) for $WS$DIAG_SUFFIX"; then
    pass "no prefix: the line falls back to the resolver's own name"
else
    fail "no prefix: the line falls back to the resolver's own name (stderr: $RUN_ERR)"
fi

_lib_run checked "$RESOLVER_LIB" 'loom_resolve_config_checked "" probe'
assert_eq "126" "$RUN_RC" "empty root under the stub: returns the resolver's status"
if _has_line "$RUN_ERR" "probe: config resolution failed (rc=126) for <empty>$DIAG_SUFFIX"; then
    pass "empty root under the stub: the line names the root as <empty>"
else
    fail "empty root under the stub: the line names the root as <empty> (stderr: $RUN_ERR)"
fi

_lib_run checked "$RESOLVER_LIB" 'loom_resolve_config_checked'
assert_eq "126" "$RUN_RC" "unset root and prefix under the stub: no unbound-variable error"
assert_eq "1" "$(_count_diag "$RUN_ERR")" "unset root and prefix under the stub: one diagnostic line"

JQ_MODE=real
_lib_run checked "$RESOLVER_LIB" 'loom_resolve_config "$REPO_ROOT"'
assert_eq "0" "$RUN_RC" "real jq: the resolver succeeds against the fixture"
RESOLVED="$RUN_OUT"
assert_contains "$RESOLVED" '"t1"' "real jq: the resolver sees the fixture terminal"

_lib_run checked "$RESOLVER_LIB" 'loom_resolve_config_checked "$REPO_ROOT" probe'
assert_eq "0" "$RUN_RC" "real jq: the wrapper succeeds"
assert_eq "$RESOLVED" "$RUN_OUT" "real jq: the wrapper echoes the resolver's output unchanged"
assert_eq "0" "$(_count_diag "$RUN_ERR")" "real jq: the wrapper prints no diagnostic"

_lib_run checked "$RESOLVER_LIB" 'loom_resolve_config ""'
assert_eq "0" "$RUN_RC" "real jq: the resolver accepts an empty root"
EMPTY_RESOLVED="$RUN_OUT"

_lib_run checked "$RESOLVER_LIB" 'loom_resolve_config_checked "" probe'
assert_eq "0" "$RUN_RC" "real jq: the wrapper passes an empty root through as the resolver's own result, not a failure"
assert_eq "$EMPTY_RESOLVED" "$RUN_OUT" "real jq: an empty root resolves exactly as the bare resolver does"
assert_eq "0" "$(_count_diag "$RUN_ERR")" "real jq: an empty root prints no diagnostic"

# --- 2. forge-helpers.sh delegates and keeps its prefix ---------------------
echo ""
echo "Testing _forge_resolve_config through the shared wrapper..."

JQ_MODE=stub
_lib_run checked "$FORGE_HELPERS_LIB" '_forge_resolve_config "$REPO_ROOT"'
assert_eq "126" "$RUN_RC" "_forge_resolve_config: returns the resolver's status"
assert_eq "" "$RUN_OUT" "_forge_resolve_config: nothing on stdout"
_assert_diag_line "_forge_resolve_config" forge-helpers

JQ_MODE=real
_lib_run checked "$FORGE_HELPERS_LIB" '_forge_resolve_config "$REPO_ROOT"'
assert_eq "0" "$RUN_RC" "real jq: _forge_resolve_config succeeds"
assert_eq "$RESOLVED" "$RUN_OUT" "real jq: _forge_resolve_config echoes the resolver's output unchanged"

# --- 3. The hard sites ------------------------------------------------------
echo ""
echo "Testing the hard sites when config resolution fails..."

JQ_MODE=stub
_run bash "$VALIDATE_ROLES_SH" --json
assert_eq "126" "$RUN_RC" "validate-roles.sh --json: exits with the resolver's status"
assert_eq "" "$RUN_OUT" "validate-roles.sh --json: emits no JSON verdict over a failed resolve"
_assert_diag_line "validate-roles.sh --json" validate-roles

_run bash "$VALIDATE_ROLES_SH"
assert_eq "126" "$RUN_RC" "validate-roles.sh: exits with the resolver's status"
assert_not_contains "$RUN_OUT" "terminals" "validate-roles.sh: does not report a failed resolve as \"no terminals\""
_assert_diag_line "validate-roles.sh" validate-roles

_run bash "$LOOM_START_SH" --dry-run
assert_eq "126" "$RUN_RC" "loom-start.sh --dry-run: exits with the resolver's status"
assert_not_contains "$RUN_OUT" "terminals" "loom-start.sh --dry-run: does not report a failed resolve as \"no terminals\""
_assert_diag_line "loom-start.sh --dry-run" loom-start

_run bash "$LOOM_STATUS_SH" --json
assert_eq "126" "$RUN_RC" "loom-status.sh --json: exits with the resolver's status"
assert_eq "" "$RUN_OUT" "loom-status.sh --json: emits no status payload over a failed resolve"
_assert_diag_line "loom-status.sh --json" loom-status

# --- 4. github-app-token.sh never falls back on a failed resolve ------------
echo ""
echo "Testing github-app-token.sh when config resolution fails..."

_lib_run errexit "$GH_APP_LIB" 'github_app_configured acme'
assert_eq "126" "$RUN_RC" "github_app_configured under set -e: exits with the resolver's status"
_assert_diag_line "github_app_configured under set -e" github-app-token

_lib_run checked "$GH_APP_LIB" 'github_app_configured acme'
assert_eq "126" "$RUN_RC" "github_app_configured acme in an || context: returns the resolver's status, never 1"
assert_contains "$RUN_ERR" "last_error=[config resolution failed (rc=126) for $WS" \
    "github_app_configured acme in an || context: the reason names the failed resolve"
assert_not_contains "$RUN_ERR" "not configured" "github_app_configured acme in an || context: is not reported as \"not configured\""
_assert_diag_line "github_app_configured acme in an || context" github-app-token
_assert_no_api "github_app_configured acme in an || context"

_lib_run checked "$GH_APP_LIB" 'github_app_configured'
assert_eq "126" "$RUN_RC" "github_app_configured without an owner in an || context: returns the resolver's status"
assert_not_contains "$RUN_ERR" "not configured" "github_app_configured without an owner: is not reported as \"not configured\""
_assert_diag_line "github_app_configured without an owner" github-app-token

_lib_run checked "$GH_APP_LIB" 'github_app_get_token acme/repo'
assert_eq "126" "$RUN_RC" "github_app_get_token in an || context: returns the resolver's status, never 1"
assert_eq "" "$RUN_OUT" "github_app_get_token in an || context: no token on stdout"
assert_contains "$RUN_ERR" "last_error=[config resolution failed (rc=126) for $WS" \
    "github_app_get_token in an || context: the reason names the failed resolve"
_assert_diag_line "github_app_get_token in an || context" github-app-token
_assert_no_api "github_app_get_token in an || context"

_lib_run checked "$GH_APP_LIB" 'github_app_jwt'
assert_eq "126" "$RUN_RC" "github_app_jwt in an || context: returns the resolver's status"
_assert_diag_line "github_app_jwt in an || context" github-app-token

# The executable CLI always answers through a JSON envelope. A failed resolve
# is an "error" with its reason -- never "not_configured", the status the
# daemon reads as "no App here, use ambient auth".
for cmd in "get-token acme/repo" "status" "scoped-token acme/repo"; do
    # shellcheck disable=SC2086  # the subcommand and its argument are one word each
    _run bash "$GH_APP_LIB" $cmd
    assert_eq "0" "$RUN_RC" "github-app-token.sh $cmd: still exits 0 with an envelope"
    assert_eq "error" "$(printf '%s' "$RUN_OUT" | jq -r '.status')" \
        "github-app-token.sh $cmd: the envelope says error, not not_configured"
    assert_contains "$RUN_OUT" "config resolution failed (rc=126) for $WS" \
        "github-app-token.sh $cmd: the envelope carries the failed resolve and its root"
    _assert_diag_line "github-app-token.sh $cmd" github-app-token
    _assert_no_api "github-app-token.sh $cmd"
done

# --- 5. The best-effort sites keep their fallback ---------------------------
echo ""
echo "Testing the best-effort sites when config resolution fails..."

_run bash "$ARCHIVE_SH" --dry-run
assert_eq "0" "$RUN_RC" "archive-transcripts.sh: a failed resolve is still the disabled default"
assert_eq "" "$RUN_OUT" "archive-transcripts.sh: disabled -> silent no-op"
_assert_diag_line "archive-transcripts.sh" archive-transcripts
_assert_no_api "archive-transcripts.sh"

_lib_run errexit "$MCP_CONFIG_LIB" 'loom_mcp_worker_personas "$REPO_ROOT"'
assert_eq "0" "$RUN_RC" "loom_mcp_worker_personas under set -e: still exits 0"
assert_eq "" "$RUN_OUT" "loom_mcp_worker_personas under set -e: an empty pool"
_assert_diag_line "loom_mcp_worker_personas under set -e" mcp-config

_lib_run errexit "$MCP_CONFIG_LIB" 'pool="$(loom_mcp_worker_personas "$REPO_ROOT")"; printf "pool=[%s]\n" "$pool"'
assert_eq "0" "$RUN_RC" "loom_mcp_worker_personas through \$( ) (spawn-claude.sh's shape): still exits 0"
assert_eq "pool=[]" "$RUN_OUT" "loom_mcp_worker_personas through \$( ): an empty pool"
_assert_diag_line "loom_mcp_worker_personas through \$( )" mcp-config

# --- 6. Real jq: the hard sites are unchanged -------------------------------
echo ""
echo "Testing the hard sites with the real jq..."

JQ_MODE=real
_run bash "$VALIDATE_ROLES_SH" --json
assert_eq "0" "$RUN_RC" "real jq: validate-roles.sh --json succeeds"
assert_contains "$RUN_OUT" "builder" "real jq: validate-roles.sh --json reads the fixture's role"

_run bash "$LOOM_STATUS_SH" --json
assert_eq "0" "$RUN_RC" "real jq: loom-status.sh --json succeeds"
assert_contains "$RUN_OUT" '"t1"' "real jq: loom-status.sh --json lists the fixture terminal"
assert_eq "0" "$(_count_diag "$RUN_ERR")" "real jq: loom-status.sh prints no diagnostic"

_run bash "$LOOM_START_SH" --dry-run
assert_eq "0" "$RUN_RC" "real jq: loom-start.sh --dry-run succeeds"
assert_contains "$RUN_OUT" "t1" "real jq: loom-start.sh --dry-run lists the fixture terminal"
assert_eq "0" "$(_count_diag "$RUN_ERR")" "real jq: loom-start.sh prints no diagnostic"

_run bash "$GH_APP_LIB" status
assert_eq "0" "$RUN_RC" "real jq: github-app-token.sh status exits 0"
assert_eq "not_configured" "$(printf '%s' "$RUN_OUT" | jq -r '.status')" \
    "real jq: with no App configured anywhere the envelope is still not_configured"

echo ""
if [[ "$TESTS_FAILED" -eq 0 ]]; then
    echo -e "${GREEN}All tests passed! ($TESTS_PASSED/$TESTS_RUN)${NC}"
    exit 0
else
    echo -e "${RED}$TESTS_FAILED test(s) failed ($TESTS_PASSED/$TESTS_RUN passed)${NC}"
    exit 1
fi
