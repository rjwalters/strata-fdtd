#!/usr/bin/env bash
# test-check-shutdown.sh — Tests for check-shutdown.sh (#17626)
#
# check-shutdown.sh is an operator-manual tool with a two-value contract:
# exit 0 and print the signal when one is present, exit 1 and print nothing
# when none is. It runs under `set -euo pipefail`, and its shebang is
# `#!/bin/bash`, which selects stock bash 3.2 on macOS, so the no-argument and
# no-signal paths are exercised through that shebang (the script is exec'd,
# never `bash script`).
#
# Coverage:
#   1. Strict mode is enabled, and no `... | grep -q` producer pipe remains
#      (an early-exiting grep under pipefail SIGPIPEs its producer, #17626).
#   2. No argument, no signal: exit 1, silent.
#   3. No argument, global stop marker: "SHUTDOWN:global", exit 0.
#   4. With an issue argument the global marker still wins.
#   5. Issue argument, loom:abort label: "SHUTDOWN:abort:<N>", exit 0.
#   6. Issue argument, no loom:abort label: exit 1, silent.
#   7. The same paths with the usage-record helper (#17622) installed, so its
#      block really runs under strict mode: one record per run, and a recorder
#      that fails changes neither the output nor the exit code.
#   8. No argument, from a linked worktree of a main checkout whose path
#      contains spaces: the marker lives in the main checkout and is still found.
#   9. Installs whose usage-record helper cannot finish: the helper without
#      the daemon locator it sources (bash 3.2 exits on that `source` under
#      `set -e`), and a helper that ends the shell running it, while sourced
#      and while called. The marker is still reported and the exit codes hold.
#  10. No argument, from a PRIMARY checkout whose .git is a file (a submodule,
#      a --separate-git-dir repo): the marker in that checkout is found, with
#      and without a caller-supplied root, and from a linked worktree of the
#      submodule.
#
# Hermetic: a throwaway git repo carrying two install shapes of the script (a
# partial one with only lib/repo-root.sh, and a full one with the usage-record
# helper too), plus a stub `loom-daemon` whose `forge` passthrough is a stub
# `gh` and whose `script-invocation record` is a log line. No network, no live
# forge, and never the host's installed daemon (the stub is pinned through
# LOOM_DAEMON_SELF_BIN, the first tier every resolver honours).
#
# Usage:
#   ./.loom/scripts/tests/test-check-shutdown.sh

set -euo pipefail

# Each invocation must discover its fixture from the working directory.
unset LOOM_PROJECT_ROOT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

SHUTDOWN_SH="$SCRIPTS_DIR/check-shutdown.sh"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

[[ -r "$SHUTDOWN_SH" ]] || { echo "FATAL: $SHUTDOWN_SH not readable" >&2; exit 2; }

# --- 1. Static pins -----------------------------------------------------------
assert_grep '^set -euo pipefail$' "$SHUTDOWN_SH" \
    "check-shutdown.sh enables errexit, nounset and pipefail"
assert_no_grep '\|[[:space:]]*grep[[:space:]][^|]*-[a-zA-Z]*q' "$SHUTDOWN_SH" \
    "no pipeline feeds an early-exiting grep -q (the pipefail SIGPIPE race, #17626)"
assert_no_grep '^ISSUE_NUMBER="\$1"$' "$SHUTDOWN_SH" \
    "the optional issue argument is read with a default, so nounset cannot abort a no-argument run"

# --- Fixture -----------------------------------------------------------------
TMP="$(mktemp -d "${TMPDIR:-/tmp}/loom-check-shutdown.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

git init -q -b main "$TMP/proj"
git -C "$TMP/proj" -c user.email=t@t -c user.name=t commit -q --allow-empty -m init
mkdir -p "$TMP/proj/.loom/scripts/lib" "$TMP/bin"

# Install shape 1 (partial): the script and only the root resolver, as a
# stale or stripped install has it. The usage-record helper is absent there.
cp "$SHUTDOWN_SH" "$TMP/proj/.loom/scripts/check-shutdown.sh"
cp "$SCRIPTS_DIR/lib/repo-root.sh" "$TMP/proj/.loom/scripts/lib/repo-root.sh"

# Install shape 2 (full): the same script with the usage-record helper (#17622)
# beside it, so its block is sourced and really runs under strict mode.
mkdir -p "$TMP/proj/.loom-full/scripts/lib"
for lib in repo-root.sh script-helper.sh locate-daemon-bin.sh; do
    [[ -r "$SCRIPTS_DIR/lib/$lib" ]] || { echo "FATAL: $SCRIPTS_DIR/lib/$lib not readable" >&2; exit 2; }
done
cp "$SHUTDOWN_SH" "$TMP/proj/.loom-full/scripts/check-shutdown.sh"
cp "$SCRIPTS_DIR/lib/repo-root.sh" "$SCRIPTS_DIR/lib/script-helper.sh" \
   "$SCRIPTS_DIR/lib/locate-daemon-bin.sh" "$TMP/proj/.loom-full/scripts/lib/"

# `loom-daemon forge` is a passthrough to `gh` on GitHub; the stub mirrors that.
cat > "$TMP/bin/gh" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$GH_STUB_LABELS"
STUB
# `script-invocation record` appends to a log and answers RECORD_STUB_RC, so the
# best-effort contract is driven with a recorder that succeeds and one that fails.
cat > "$TMP/bin/loom-daemon" <<'STUB'
#!/usr/bin/env bash
if [[ "${1:-}" == "script-invocation" && "${2:-}" == "record" ]]; then
    [[ -n "${RECORD_LOG:-}" ]] && printf '%s\n' "$*" >> "$RECORD_LOG"
    [[ "${RECORD_STUB_NOISE:-}" == "1" ]] && echo "journal unwritable" >&2
    exit "${RECORD_STUB_RC:-0}"
fi
[[ "${1:-}" == "forge" ]] || { echo "unexpected loom-daemon invocation: $*" >&2; exit 1; }
shift
exec "$GH_STUB" "$@"
STUB
chmod +x "$TMP/bin/gh" "$TMP/bin/loom-daemon"

RECORD_LOG_PATH="$TMP/records.log"

# _invoke <install-dir-name> <stub-labels> [args...] -> sets RC, OUT and RECORDS
# (the record log's contents for this run alone, or empty when none was written).
_invoke() {
    local install="$1" labels="$2"; shift 2
    RC=0
    rm -f "$RECORD_LOG_PATH"
    OUT="$(cd "$TMP/proj" && GH_STUB="$TMP/bin/gh" GH_STUB_LABELS="$labels" \
        RECORD_LOG="$RECORD_LOG_PATH" RECORD_STUB_RC="${RECORD_STUB_RC:-0}" \
        RECORD_STUB_NOISE="${RECORD_STUB_NOISE:-0}" PATH="$TMP/bin:$PATH" \
        exec env ${LOOM_PIN_DAEMON:+LOOM_DAEMON_SELF_BIN="$TMP/bin/loom-daemon"} \
            "./$install/scripts/check-shutdown.sh" "$@" 2>&1)" || RC=$?
    RECORDS=""
    [[ -f "$RECORD_LOG_PATH" ]] && RECORDS="$(tr '\n' ';' < "$RECORD_LOG_PATH")"
    return 0
}

# run_shutdown <stub-labels> [args...] -> sets RC and OUT (partial install)
run_shutdown() {
    LOOM_PIN_DAEMON="" _invoke .loom "$@"
}

# run_shutdown_full <stub-labels> [args...] -> sets RC, OUT and RECORDS (full
# install). The recorder's daemon is the stub, pinned through the self-bin
# override, so the host's installed daemon is never consulted.
run_shutdown_full() {
    LOOM_PIN_DAEMON=1 _invoke .loom-full "$@"
}

MARKER="$TMP/proj/.loom/stop-shepherds"

# --- 2. No argument, no signal ------------------------------------------------
run_shutdown ""
assert_eq "1" "$RC" "no argument and no signal exits 1"
assert_eq "" "$OUT" "no argument and no signal prints nothing"

# --- 3. No argument, global marker -------------------------------------------
touch "$MARKER"
run_shutdown ""
assert_eq "0" "$RC" "no argument with the global stop marker exits 0"
assert_eq "SHUTDOWN:global" "$OUT" "no argument with the global stop marker prints SHUTDOWN:global"

# --- 4. Argument, global marker ------------------------------------------------
run_shutdown "" 4242
assert_eq "0" "$RC" "an issue argument with the global stop marker exits 0"
assert_eq "SHUTDOWN:global" "$OUT" "the global stop marker is reported before the per-issue label is read"
rm -f "$MARKER"

# --- 5. Argument, loom:abort label --------------------------------------------
run_shutdown $'loom:abort\nloom:issue' 4242
assert_eq "0" "$RC" "an issue carrying loom:abort exits 0"
assert_eq "SHUTDOWN:abort:4242" "$OUT" "an issue carrying loom:abort prints SHUTDOWN:abort:<N>"

# --- 6. Argument, no loom:abort label -----------------------------------------
run_shutdown $'loom:issue' 4242
assert_eq "1" "$RC" "an issue without loom:abort exits 1"
assert_eq "" "$OUT" "an issue without loom:abort prints nothing"

# --- 7. Full install: the usage-record block runs under strict mode --------------
# Without the helper the block is skipped, as in cases 2-6: nothing is recorded.
rm -f "$MARKER"
run_shutdown ""
assert_eq "" "$RECORDS" \
    "a partial install without the usage-record helper records nothing"

run_shutdown_full ""
assert_eq "1" "$RC" "full install: no argument and no signal still exits 1"
assert_eq "" "$OUT" "full install: no argument and no signal still prints nothing"
assert_eq "script-invocation record --script check-shutdown.sh;" "$RECORDS" \
    "full install: exactly one usage record names the shipped script"

touch "$MARKER"
run_shutdown_full ""
assert_eq "0" "$RC" "full install: the global stop marker still exits 0"
assert_eq "SHUTDOWN:global" "$OUT" "full install: the global stop marker still prints SHUTDOWN:global"
assert_eq "script-invocation record --script check-shutdown.sh;" "$RECORDS" \
    "full install: the signal path records the run once too"

run_shutdown_full "" 4242
assert_eq "SHUTDOWN:global" "$OUT" "full install: the global marker still wins over an issue argument"
rm -f "$MARKER"

run_shutdown_full $'loom:abort\nloom:issue' 4242
assert_eq "0" "$RC" "full install: an issue carrying loom:abort exits 0"
assert_eq "SHUTDOWN:abort:4242" "$OUT" "full install: an issue carrying loom:abort prints SHUTDOWN:abort:<N>"

# The record is best-effort: a recorder that fails, noisily, changes nothing.
RECORD_STUB_RC=1 RECORD_STUB_NOISE=1 run_shutdown_full ""
assert_eq "1" "$RC" "a failing recorder leaves the no-signal exit code at 1"
assert_eq "" "$OUT" "a failing recorder leaves the no-signal run silent"
touch "$MARKER"
RECORD_STUB_RC=1 RECORD_STUB_NOISE=1 run_shutdown_full ""
assert_eq "0" "$RC" "a failing recorder leaves the signal exit code at 0"
assert_eq "SHUTDOWN:global" "$OUT" "a failing recorder leaves the signal output intact"
rm -f "$MARKER"

# --- 9. A usage-record helper that cannot finish never hides a signal ----------
# The record is optional, so whatever happens inside the helper, the signals
# are still read. Three install shapes beside the absent-helper one (cases 2-6)
# and the complete one (case 7):
#   .loom-no-locator  the real helper without lib/locate-daemon-bin.sh, which
#                     it sources. Under `set -e`, bash 3.2 exits on a `source`
#                     of a missing file even inside `||`, so there the helper
#                     ended the script before the marker check.
#   .loom-exit-source / .loom-exit-call
#                     a helper that ends the shell running it, at source time
#                     and inside the call: the same failure on any bash.
install_shape() { # <dir-name>
    mkdir -p "$TMP/proj/$1/scripts/lib"
    cp "$SHUTDOWN_SH" "$TMP/proj/$1/scripts/check-shutdown.sh"
    cp "$SCRIPTS_DIR/lib/repo-root.sh" "$TMP/proj/$1/scripts/lib/repo-root.sh"
}
install_shape .loom-no-locator
cp "$SCRIPTS_DIR/lib/script-helper.sh" "$TMP/proj/.loom-no-locator/scripts/lib/"
install_shape .loom-exit-source
printf '%s\n' 'echo "helper noise"; exit 7' > "$TMP/proj/.loom-exit-source/scripts/lib/script-helper.sh"
install_shape .loom-exit-call
printf '%s\n' 'loom_record_script_invocation() { echo "helper noise"; exit 7; }' \
    > "$TMP/proj/.loom-exit-call/scripts/lib/script-helper.sh"

for shape in .loom-no-locator .loom-exit-source .loom-exit-call; do
    rm -f "$MARKER"
    LOOM_PIN_DAEMON="" _invoke "$shape" ""
    assert_eq "1|" "$RC|$OUT" "$shape: no argument and no signal still exits 1, silent"
    assert_eq "" "$RECORDS" "$shape: nothing is recorded"
    touch "$MARKER"
    LOOM_PIN_DAEMON="" _invoke "$shape" ""
    assert_eq "0|SHUTDOWN:global" "$RC|$OUT" "$shape: the global stop marker is still reported"
    rm -f "$MARKER"
    LOOM_PIN_DAEMON="" _invoke "$shape" $'loom:abort\nloom:issue' 4242
    assert_eq "0|SHUTDOWN:abort:4242" "$RC|$OUT" "$shape: an issue carrying loom:abort is still reported"
done

# --- 8. Linked worktree of a main checkout whose path contains spaces ----------
# The global marker lives in the MAIN checkout's .loom. From a linked worktree
# the script has to resolve that checkout, and its path must survive whole:
# the first column of the default `git worktree list` stops at the first space.
SPACED_MAIN="$TMP/main with spaces"
SPACED_LINKED="$TMP/linked wt"
git init -q -b main "$SPACED_MAIN"
git -C "$SPACED_MAIN" -c user.email=t@t -c user.name=t commit -q --allow-empty -m init
git -C "$SPACED_MAIN" worktree add -q --detach "$SPACED_LINKED"
for root in "$SPACED_MAIN" "$SPACED_LINKED"; do
    mkdir -p "$root/.loom/scripts/lib"
    cp "$SHUTDOWN_SH" "$root/.loom/scripts/check-shutdown.sh"
    cp "$SCRIPTS_DIR/lib/repo-root.sh" "$root/.loom/scripts/lib/repo-root.sh"
done

# run_in <checkout> [args...] -> sets RC and OUT (that checkout's own copy)
run_in() {
    local root="$1"; shift
    RC=0
    OUT="$(cd "$root" && GH_STUB="$TMP/bin/gh" GH_STUB_LABELS="" PATH="$TMP/bin:$PATH" \
        exec ./.loom/scripts/check-shutdown.sh "$@" 2>&1)" || RC=$?
    return 0
}

run_in "$SPACED_LINKED"
assert_eq "1" "$RC" "linked worktree, spaced main path, no signal: exits 1"
assert_eq "" "$OUT" "linked worktree, spaced main path, no signal: prints nothing"

touch "$SPACED_MAIN/.loom/stop-shepherds"
run_in "$SPACED_MAIN"
assert_eq "SHUTDOWN:global" "$OUT" "spaced main checkout: the global stop marker is reported"
run_in "$SPACED_LINKED"
assert_eq "0" "$RC" "linked worktree, spaced main path: the main checkout's stop marker exits 0"
assert_eq "SHUTDOWN:global" "$OUT" \
    "linked worktree, spaced main path: the main checkout's stop marker prints SHUTDOWN:global"
run_in "$SPACED_LINKED" 4242
assert_eq "SHUTDOWN:global" "$OUT" \
    "linked worktree, spaced main path: the marker still wins over an issue argument"

# A caller's GIT_DIR and GIT_WORK_TREE (a git hook, a wrapper) describe the
# linked worktree; they must not redirect the probe of the main checkout.
GIT_DIR="$(git -C "$SPACED_LINKED" rev-parse --absolute-git-dir)"
export GIT_DIR GIT_WORK_TREE="$SPACED_LINKED"
run_in "$SPACED_LINKED"
unset GIT_DIR GIT_WORK_TREE
assert_eq "0|SHUTDOWN:global" "$RC|$OUT" \
    "linked worktree with GIT_DIR and GIT_WORK_TREE set: the main checkout's stop marker is reported"

# --- 10. A primary checkout whose .git is a FILE --------------------------------
# A submodule and a `git init --separate-git-dir` repo keep their metadata
# elsewhere, so their PRIMARY checkout has a `.git` file, as a linked worktree
# does. The marker lives in that checkout. The first record of `git worktree
# list` names the metadata directory there, so reading the main workspace from
# it looked for the marker where no checkout is.
install_partial() {
    mkdir -p "$1/.loom/scripts/lib"
    cp "$SHUTDOWN_SH" "$1/.loom/scripts/check-shutdown.sh"
    cp "$SCRIPTS_DIR/lib/repo-root.sh" "$1/.loom/scripts/lib/repo-root.sh"
}
SEP_CHECKOUT="$TMP/separate checkout"
git init -q -b main --separate-git-dir "$TMP/separate meta" "$SEP_CHECKOUT"
git -C "$SEP_CHECKOUT" -c user.email=t@t -c user.name=t commit -q --allow-empty -m init
git init -q -b main "$TMP/component src"
git -C "$TMP/component src" -c user.email=t@t -c user.name=t commit -q --allow-empty -m init
git init -q -b main "$TMP/consumer"
git -C "$TMP/consumer" -c protocol.file.allow=always submodule add -q "$TMP/component src" component >/dev/null 2>&1
SUB_CHECKOUT="$TMP/consumer/component"
SUB_LINKED="$TMP/component linked"
git -C "$SUB_CHECKOUT" worktree add -q --detach "$SUB_LINKED"
[[ -f "$SEP_CHECKOUT/.git" && -f "$SUB_CHECKOUT/.git" && -f "$SUB_LINKED/.git" ]] \
    || { echo "FATAL: fixture checkouts do not carry a .git file" >&2; exit 2; }
install_partial "$SEP_CHECKOUT"
install_partial "$SUB_CHECKOUT"
install_partial "$SUB_LINKED"

# A caller-supplied root that is a plain directory inside a linked worktree is
# used as it is: only a worktree ROOT is redirected to the main checkout.
NESTED_ROOT="$SUB_LINKED/nested project"
mkdir -p "$NESTED_ROOT/.loom"
touch "$NESTED_ROOT/.loom/stop-shepherds"
export LOOM_PROJECT_ROOT="$NESTED_ROOT"
run_in "$SUB_LINKED"
unset LOOM_PROJECT_ROOT
assert_eq "SHUTDOWN:global" "$OUT" \
    "caller root nested in a linked worktree: that root's own marker is reported"

for spec in "separate git dir|$SEP_CHECKOUT" "submodule|$SUB_CHECKOUT"; do
    kind="${spec%%|*}"; checkout="${spec#*|}"
    run_in "$checkout"
    assert_eq "1" "$RC" "$kind, primary checkout, no signal: exits 1"
    assert_eq "" "$OUT" "$kind, primary checkout, no signal: prints nothing"
    touch "$checkout/.loom/stop-shepherds"
    run_in "$checkout"
    assert_eq "0" "$RC" "$kind, primary checkout: its own stop marker exits 0"
    assert_eq "SHUTDOWN:global" "$OUT" "$kind, primary checkout: its own stop marker prints SHUTDOWN:global"
    export LOOM_PROJECT_ROOT="$checkout"
    run_in "$checkout"
    unset LOOM_PROJECT_ROOT
    assert_eq "SHUTDOWN:global" "$OUT" "$kind, primary checkout, caller-supplied root: the marker is reported"
done

# The submodule records its work tree, so a linked worktree of it still reaches
# the submodule checkout's marker.
run_in "$SUB_LINKED"
assert_eq "0" "$RC" "linked worktree of a submodule: the submodule checkout's stop marker exits 0"
assert_eq "SHUTDOWN:global" "$OUT" \
    "linked worktree of a submodule: the submodule checkout's stop marker prints SHUTDOWN:global"

echo
echo "────────────────────────────────"
echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]] || exit 1
