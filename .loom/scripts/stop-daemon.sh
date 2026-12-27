#!/usr/bin/env bash
# Thin wrapper — delegates to the Loom CLI (.loom/bin/loom stop).
# Kept for backwards compatibility with the legacy ./loom.sh entry point.
#
# The historical daemon.sh was removed in #3432; `.loom/bin/loom stop`
# (tmux agent pool graceful shutdown) is the working replacement.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/repo-root.sh
source "$SCRIPT_DIR/lib/repo-root.sh"

# Find the repository root by looking for the .loom directory (handles
# worktrees and the symlinked defaults/scripts source layout).
REPO_ROOT="$(_find_workspace_root_from || true)"
LOOM_BIN="$REPO_ROOT/.loom/bin/loom"

if [[ -z "$REPO_ROOT" || ! -x "$LOOM_BIN" ]]; then
    echo "Error: Loom CLI not found (expected at .loom/bin/loom)" >&2
    echo "Is Loom installed in this repository?" >&2
    exit 1
fi

exec "$LOOM_BIN" stop "$@"
