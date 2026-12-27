#!/bin/bash
# check-shutdown.sh - Check for shutdown signals
#
# Usage:
#   ./.loom/scripts/check-shutdown.sh           # Check global shutdown signal
#   ./.loom/scripts/check-shutdown.sh <issue>   # Also check issue-specific abort
#
# Exit codes:
#   0 - Shutdown signal detected (should exit gracefully)
#   1 - No shutdown signal (continue normally)
#
# OPERATOR-MANUAL TOOL (not invoked by any current in-repo caller, #5277).
# This script originally backed the Bash "shepherd" orchestration loop, which
# was removed in v0.10.0 (docs/migration/v0.10.0-shepherd-deprecation.md) --
# the Rust `loom-daemon` checks `.loom/stop-shepherds` directly
# (`agent_session::spawn`) instead of shelling out here. It is kept, not
# deleted, because CHANGELOG.md's v0.10.0 daemon-port entry explicitly
# preserves its "name, flags, and graceful `gh`-fallback contract" as a
# supported operator surface: run it by hand, or from a custom orchestration
# script, to check the two live shutdown signals it still reads correctly --
# the global `.loom/stop-shepherds` file and the per-issue `loom:abort`
# label -- both of which remain part of the current label/signal taxonomy.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The usage record below is sourced and called in a SUBSHELL, so nothing in the
# optional helper can end this script before the signals are read. An in-shell
# `source ... ||` does not give that: under `set -e`, bash 3.2 (this shebang on
# macOS) exits on a `source` of a missing file even inside `if` or `||`, so an
# install carrying the helper without a library the helper sources itself went
# straight to exit 1 with the global stop marker present. The helper defines
# nothing this script uses afterwards.

# Usage record (#17622): this is an operator-manual tool with no in-repo
# caller, so each run leaves one line in a host-local journal through
# `loom-daemon script-invocation record`. Best-effort and silent: with no
# daemon, an older one or an unwritable journal, this script's output and exit
# code are the same.
# shellcheck source=lib/script-helper.sh
if [[ -r "$SCRIPT_DIR/lib/script-helper.sh" ]]; then
    (source "$SCRIPT_DIR/lib/script-helper.sh" && loom_record_script_invocation "check-shutdown.sh") >/dev/null 2>&1 || true
fi

# Forge-agnostic issue/PR operations via the native `loom-daemon forge`
# subcommand (port of the retired `loom-forge`). GitHub: passthrough to `gh`.
# Gitea: declines (exit 3), degrading to the `gh` fallback. Fall back to `gh`
# when loom-daemon is absent so a bare workspace still works.
if command -v loom-daemon &>/dev/null; then
    FORGE="loom-daemon forge"
else
    FORGE="gh"
fi

# Navigate to repository root (handle being called from worktree)
# shellcheck source=lib/repo-root.sh
source "$SCRIPT_DIR/lib/repo-root.sh"
REPO_ROOT="$(_find_repo_root 2>/dev/null || echo "$PWD")"

# Handle worktrees - find the main workspace. Only a LINKED worktree has
# another checkout to look in. A `.git` file alone does not make one: a
# submodule and a `--separate-git-dir` repo have it in their primary checkout,
# and the marker lives in that checkout itself.
MAIN_WORKSPACE="$REPO_ROOT"
if [ -f "$REPO_ROOT/.git" ]; then
    LINKED_MAIN="$(_find_linked_worktree_main "$REPO_ROOT" || true)"
    if [ -n "$LINKED_MAIN" ]; then
        MAIN_WORKSPACE="$LINKED_MAIN"
    fi
fi

LOOM_DIR="$MAIN_WORKSPACE/.loom"
ISSUE_NUMBER="${1:-}"

# Check for global shutdown signal
if [ -f "$LOOM_DIR/stop-shepherds" ]; then
    echo "SHUTDOWN:global"
    exit 0
fi

# Check for issue-specific abort (if issue number provided)
if [ -n "$ISSUE_NUMBER" ]; then
    LABELS=$($FORGE issue view "$ISSUE_NUMBER" --json labels --jq '.labels[].name' 2>/dev/null || echo "")
    if grep -q "loom:abort" <<< "$LABELS"; then
        echo "SHUTDOWN:abort:$ISSUE_NUMBER"
        exit 0
    fi
fi

# No shutdown signal
exit 1
