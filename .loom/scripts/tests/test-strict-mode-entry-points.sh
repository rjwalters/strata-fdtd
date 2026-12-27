#!/usr/bin/env bash
# test-strict-mode-entry-points.sh — pins the shell options of the nine
# entry points moved to `set -euo pipefail` in #17626, and the two shapes that
# change made unsafe to reintroduce.
#
# Before #17626 these nine ran under `set -e` alone. The scan that motivated
# the change (ShellCheck 0.12.0, SC2337) reported 11 further findings once
# pipefail was switched on in them: an early-exiting `grep -q` closing the
# pipe on a producer that still has data to write makes the pipeline report
# the producer's SIGPIPE (141) instead of grep's answer. CI's ShellCheck pin
# predates SC2337, so this suite is the guard that keeps those pipelines out.
#
# Three of the nine use `#!/bin/bash`, which selects stock bash 3.2 on macOS,
# where `"${arr[@]}"` on an EMPTY array is an unbound-variable error under
# `set -u`. worktree.sh passes two optional-flag arrays that are empty without
# `--json`, so those expansions are pinned to the `${a[@]+"${a[@]}"}` form.
#
# Coverage:
#   1. Each of the nine entry points enables errexit, nounset and pipefail.
#   2. None of them pipes a producer into an early-exiting grep
#      (-q, -m or -L): the SC2337 shape.
#   3. worktree.sh's optional-flag arrays keep the bash 3.2 safe expansion.
#   4. worktree.sh and cleanup-branches.sh with no arguments, through their
#      actual shebangs (check-shutdown.sh has its own no-argument suite).
#   5. A failure while reading a log line reaches dev-daemon.sh's caller.
#   6. dev-daemon.sh and daemon-headless.sh start the daemon with HOME unset,
#      and report the caller's LOOM_SOCKET_PATH when one is supplied.
#   6. `worktree.sh --check` with HOME unset and no loom-daemon: nounset must
#      not turn the daemon locator's home-relative lookup into exit 1, which
#      is the verb's "primary checkout" answer.
#
# Layout (#17775): this suite ships into an installing repo as
# .loom/scripts/tests/, where $REPO_ROOT is the CONSUMER's root. Five of the
# nine entry points ship beside the suite and are checked in every layout. The
# four daemon launchers live at the Loom repo root's scripts/, which is never
# installed, and a consumer's own scripts/ may hold unrelated files of the
# same names, so their checks (and the launcher sections, coverage 5 and 6 on
# dev-daemon.sh / daemon-headless.sh) run only where this suite is Loom's own
# defaults/scripts/tests/ copy and are SKIPped with a notice everywhere else.
#
# Usage:
#   ./.loom/scripts/tests/test-strict-mode-entry-points.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$SCRIPTS_DIR/../.." && pwd)"

source "$SCRIPT_DIR/lib/assert.sh"

# Shipped into an installing repo as .loom/scripts/: checked in every layout.
ENTRY_POINTS=(
    "$SCRIPTS_DIR/worktree.sh"
    "$SCRIPTS_DIR/pr-worktree.sh"
    "$SCRIPTS_DIR/docs-worktree.sh"
    "$SCRIPTS_DIR/cleanup-branches.sh"
    "$SCRIPTS_DIR/check-shutdown.sh"
)

# Loom's own repo-root launchers, which never ship. They are checked only
# where this suite is Loom's own defaults/scripts/tests/ copy -- `-ef`, so the
# repo's `.loom/scripts -> ../defaults/scripts` link counts as that too -- and
# never because a consumer's scripts/ happens to hold files of these names.
REPO_ROOT_ENTRY_POINTS=(
    "$REPO_ROOT/scripts/dev-daemon.sh"
    "$REPO_ROOT/scripts/daemon-headless.sh"
    "$REPO_ROOT/scripts/start-daemon.sh"
    "$REPO_ROOT/scripts/stop-daemon.sh"
)
SOURCE_TREE=0
if [[ "$SCRIPTS_DIR" -ef "$REPO_ROOT/defaults/scripts" ]]; then
    SOURCE_TREE=1
    ENTRY_POINTS+=("${REPO_ROOT_ENTRY_POINTS[@]}")
fi

# Optional-flag arrays in worktree.sh that are EMPTY without --json, and the
# call sites that expand them.
OPTIONAL_FLAG_ARRAYS='flags|WT_QUIET_FLAGS'

for script in "${ENTRY_POINTS[@]}"; do
    name="$(basename "$script")"
    [[ -r "$script" ]] || { echo "FATAL: $script not readable" >&2; exit 2; }
    assert_grep '^set -euo pipefail' "$script" "$name enables errexit, nounset and pipefail"
    # Whole-line comments may quote the retired shape while explaining why it
    # went, so only code lines count.
    hits="$(grep -nE '\|[[:space:]]*grep[[:space:]][^|]*-[a-zA-Z]*[qmL]' "$script" | grep -vE '^[0-9]+:[[:space:]]*#' || true)"
    assert_eq "" "$hits" "$name does not pipe a producer into an early-exiting grep (-q/-m/-L)"
done

assert_no_grep "(^|[[:space:]])\"\\$\{(${OPTIONAL_FLAG_ARRAYS})\[@\]\}\"" "$SCRIPTS_DIR/worktree.sh" \
    "worktree.sh never expands an optional-flag array unguarded (bash 3.2 + nounset, #17626)"
assert_grep "\\$\{(${OPTIONAL_FLAG_ARRAYS})\[@\]\+\"\\$\{(${OPTIONAL_FLAG_ARRAYS})\[@\]\}\"\}" "$SCRIPTS_DIR/worktree.sh" \
    "worktree.sh passes its optional flags through the bash 3.2 safe expansion"

scratch="$(mktemp -d "${TMPDIR:-/tmp}/loom-strict-mode.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
git init -q -b main "$scratch/repo"
cd "$scratch/repo"
output="$("$SCRIPTS_DIR/worktree.sh")"
assert_contains "$output" "Loom Worktree Helper" "worktree.sh with no arguments prints help"
output="$("$SCRIPTS_DIR/cleanup-branches.sh")"
assert_contains "$output" "No feature branches found" "cleanup-branches.sh accepts an empty repository"

# `worktree.sh --check` answers 0 (linked worktree) / 1 (primary checkout) /
# 2 (no implementation), and a caller branches on it. With no loom-daemon it
# runs on loom-tools; on the way there the locator looks under
# ${LOOM_DAEMON_BIN_DIR:-$HOME/.local/bin}. With HOME unset that lookup is
# skipped: under nounset it used to end the script with exit 1 before the
# tools binary was ever asked, from a linked worktree too.
git -c user.email=t@t -c user.name=t commit -q --allow-empty -m init
git worktree add -q --detach "$scratch/linked"
mkdir -p "$scratch/tools"
cat > "$scratch/tools/loom-tools" <<'STUB'
#!/bin/sh
echo "$*" >> "$TOOLS_LOG"
[ "$1" = "worktree-check" ] || exit 64
[ "${2:-}" = "--help" ] && exit 0
# The native check's answer: a linked worktree's .git is a file.
[ -f "$PWD/.git" ] && exit 0
exit 1
STUB
chmod +x "$scratch/tools/loom-tools"

# check_without_home <checkout> [VAR=value...] -> sets rc, output and tools_calls.
check_without_home() {
    local checkout="$1"; shift
    rc=0
    : > "$scratch/tools.log"
    output="$(cd "$checkout" && env -i PATH="/usr/bin:/bin" TOOLS_LOG="$scratch/tools.log" "$@" \
        "$SCRIPTS_DIR/worktree.sh" --check 2>&1)" || rc=$?
    tools_calls="$(tr '\n' ';' < "$scratch/tools.log")"
}

check_without_home "$scratch/linked" LOOM_TOOLS_BIN="$scratch/tools/loom-tools"
assert_eq "0" "$rc" "worktree.sh --check, HOME unset: a linked worktree is still reported as one (exit 0)"
assert_eq "worktree-check --help;worktree-check;" "$tools_calls" \
    "worktree.sh --check, HOME unset: the loom-tools fallback is still asked"
assert_not_contains "$output" "unbound variable" \
    "worktree.sh --check, HOME unset: no unbound-variable abort"
check_without_home "$scratch/repo" LOOM_TOOLS_BIN="$scratch/tools/loom-tools"
assert_eq "1" "$rc" "worktree.sh --check, HOME unset: the primary checkout still answers 1"
assert_eq "worktree-check --help;worktree-check;" "$tools_calls" \
    "worktree.sh --check, HOME unset: that 1 is the implementation's answer, not an abort"
check_without_home "$scratch/linked"
assert_eq "2" "$rc" "worktree.sh --check, HOME unset: no implementation is exit 2, never an answer"
assert_contains "$output" "loom-daemon not found" \
    "worktree.sh --check, HOME unset: the missing implementation is named"

# Everything below reads the repo-root launchers, which an installed copy of
# this suite does not have (see Layout, above).
if [[ "$SOURCE_TREE" -eq 0 ]]; then
    echo ""
    echo "SKIP: the repo-root launcher checks are source-tree-only (scripts/dev-daemon.sh, scripts/daemon-headless.sh, scripts/start-daemon.sh and scripts/stop-daemon.sh are not shipped into an installed repo); the installed entry point checks ran"
    echo ""
    echo "────────────────────────────────"
    echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
    [[ $TESTS_FAILED -gt 0 ]] && exit 1
    exit 0
fi

# Both daemon launchers only REPORT the socket path; the daemon resolves its
# own. Building that path from an unguarded $HOME ended both launchers under
# nounset before they started anything, with the caller's LOOM_SOCKET_PATH set
# too. Each is run through its own shebang with a recording start helper and a
# finite monitor log.
launch="$scratch/launch"
mkdir -p "$launch/scripts" "$launch/bin" "$launch/.loom"
printf '#!/bin/sh\nexit 0\n' > "$launch/scripts/clean-tmux.sh"
printf '#!/bin/sh\nexit 0\n' > "$launch/scripts/stop-daemon.sh"
printf '#!/bin/sh\necho started >> start.log\necho "$$" > .loom/.daemon.pid\n' > "$launch/scripts/start-daemon.sh"
printf '#!/bin/sh\necho "monitor fixture"\n' > "$launch/bin/tail"
printf '#!/bin/sh\nexit 0\n' > "$launch/bin/clear"
printf '#!/bin/sh\nexit 0\n' > "$launch/bin/sleep"
chmod +x "$launch"/scripts/*.sh "$launch"/bin/*

# launch_daemon <launcher> [VAR=value...] -> sets rc, output and starts (the
# number of times the start helper ran).
launch_daemon() {
    local launcher="$1"; shift
    rc=0
    rm -f "$launch/start.log" "$launch/.loom/.daemon.pid"
    output="$(cd "$launch" && env -i PATH="$launch/bin:/usr/bin:/bin" TERM=xterm "$@" \
        "$REPO_ROOT/scripts/$launcher" 2>&1)" || rc=$?
    starts=0
    if [[ -f "$launch/start.log" ]]; then
        starts="$(grep -c . "$launch/start.log")"
    fi
}

for launcher in dev-daemon.sh daemon-headless.sh; do
    launch_daemon "$launcher" LOOM_SOCKET_PATH="/explicit/fixture.sock"
    assert_eq "0" "$rc" "$launcher, HOME unset, explicit socket: exits 0"
    assert_eq "1" "$starts" "$launcher, HOME unset, explicit socket: the daemon is started once"
    assert_contains "$output" "Socket: /explicit/fixture.sock" \
        "$launcher, HOME unset, explicit socket: the caller's socket is the one reported"
    assert_not_contains "$output" "unbound variable" \
        "$launcher, HOME unset, explicit socket: no unbound-variable abort"

    launch_daemon "$launcher"
    assert_eq "0" "$rc" "$launcher, HOME and socket unset: exits 0"
    assert_eq "1" "$starts" "$launcher, HOME and socket unset: the daemon is started once"
    assert_contains "$output" "Socket: unknown" \
        "$launcher, HOME and socket unset: the socket is reported as unknown"

    launch_daemon "$launcher" HOME="/fixture home" LOOM_SOCKET_PATH="/explicit/fixture.sock"
    assert_contains "$output" "Socket: /explicit/fixture.sock" \
        "$launcher, HOME set: the caller's socket still wins"
    assert_not_contains "$output" "/fixture home/.loom" \
        "$launcher, HOME set, explicit socket: the home default is not reported"

    launch_daemon "$launcher" HOME="/fixture home"
    assert_eq "1" "$starts" "$launcher, HOME set, no explicit socket: the daemon is started once"
    assert_contains "$output" "Socket: /fixture home/.loom/" \
        "$launcher, HOME set, no explicit socket: the home default is reported"
done

# Exercise the monitor with a finite log and no running daemon. The startup
# clock read succeeds. The next read, inside the background reader, fails.
mkdir -p scripts bin .loom
printf '#!/bin/sh\nexit 0\n' > scripts/clean-tmux.sh
printf '#!/bin/sh\necho "$$" > .loom/.daemon.pid\n' > scripts/start-daemon.sh
printf '#!/bin/sh\necho "monitor fixture"\n' > bin/tail
cat > bin/date <<'STUB'
#!/bin/sh
if [ -f clock-started ]; then
    exit 42
fi
touch clock-started
echo 100
STUB
chmod +x scripts/*.sh bin/*
rc=0
TERM=xterm PATH="$PWD/bin:$PATH" "$REPO_ROOT/scripts/dev-daemon.sh" > "$scratch/monitor.log" 2>&1 || rc=$?
assert_eq "42" "$rc" "dev-daemon.sh propagates the log reader's failure"

echo
echo "────────────────────────────────"
echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]] || exit 1
