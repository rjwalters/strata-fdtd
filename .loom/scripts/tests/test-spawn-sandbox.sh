#!/usr/bin/env bash
# test-spawn-sandbox.sh - the Landlock launcher wiring in the spawn scripts
# (#17187, phase 2 of #17182; the launcher is `loom-daemon sandbox exec`, #17185).
#
# Covers lib/sandbox-wrap.sh and its two callers, against a fake daemon (the
# real launcher is unit- and integration-tested in Rust):
#   - flag off (the default, and LOOM_SWEEP_SANDBOX=0 over a config that says on):
#     spawn-codex's argv is byte-identical to the no-lib argv, and nothing is
#     printed;
#   - flag on, from a linked worktree: argv begins with `<daemon> sandbox exec
#     --worktree <wt> ... -- codex`, and the claude harness runs under the stub;
#   - env beats config, config beats the default;
#   - a primary checkout is not wrapped and says so (`status=skipped`);
#   - a daemon without `sandbox exec` refuses with 78 rather than run unconfined.
#
# Usage:
#   ./.loom/scripts/tests/test-spawn-sandbox.sh

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"

# Not the caller's session (#15140): scrub what a dispatched Builder exports.
unset LOOM_ROLE LOOM_MODEL LOOM_RUNTIME LOOM_DAEMON_BIN LOOM_WORKTREE_PATH \
    LOOM_SWEEP_SANDBOX LOOM_GUARD_SCRATCH_ROOT CODEX_HOME CLAUDE_CONFIG_DIR \
    LOOM_DAEMON_SELF_BIN

# shellcheck source=lib/assert.sh
source "$TEST_DIR/lib/assert.sh"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/bin" "$WORK/home"

# A repo with a linked worktree: the worktree is a valid sandbox target, the
# repo root (a primary checkout) is not.
REPO="$WORK/repo"
LINKED="$WORK/linked"
git init -q "$REPO"
git -C "$REPO" -c user.email=t@t -c user.name=t commit -q --allow-empty -m init
git -C "$REPO" worktree add -q "$LINKED" -b linked
mkdir -p "$REPO/.loom"
ln -s "$SCRIPTS_DIR" "$REPO/.loom/scripts"
echo '{}' >"$REPO/.loom/config.json"

# Fake daemon: `sandbox exec --help` answers 0; a real `sandbox exec` records
# its argv and execs the command after `--`. Every other verb exits 0.
cat >"$WORK/bin/fake-loom-daemon" <<'FAKE'
#!/usr/bin/env bash
if [[ "${1:-}" == "--version" ]]; then echo "loom-daemon 0.0.0-test"; exit 0; fi
if [[ "${1:-}" == "sandbox" && "${2:-}" == "exec" ]]; then
    [[ "${3:-}" == "--help" ]] && exit "${FAKE_SANDBOX_HELP_RC:-0}"
    echo "$*" >>"$FAKE_CALLS"
    echo "# LOOM_SANDBOX status=enforced abi=3 ruleset=fakedigest" >&2
    shift 2
    while [[ $# -gt 0 && "$1" != "--" ]]; do shift; done
    shift
    exec "$@"
fi
exit 0
FAKE
chmod +x "$WORK/bin/fake-loom-daemon"
cat >"$WORK/bin/claude" <<'FAKE'
#!/usr/bin/env bash
echo "stub-claude ran: $*"
FAKE
chmod +x "$WORK/bin/claude"
printf '#!/usr/bin/env bash\necho "stub-codex ran"\n' >"$WORK/bin/codex"
chmod +x "$WORK/bin/codex"

# has|lacks|eq <message> <haystack|expected> <needle|actual>: message-first
# wrappers over lib/assert.sh's (value, value, message) helpers.
has() { assert_contains "$2" "$3" "$1"; }
lacks() { assert_not_contains "$2" "$3" "$1"; }
eq() { assert_eq "$2" "$3" "$1"; }

set_config() { printf '{"runtimes":{"sandbox":{"enabled":%s}}}\n' "$1" >"$REPO/.loom/config.json"; }

# run_codex <cwd> [VAR=val ...] -> would-exec line on stdout; stderr to $WORK/err
run_codex() {
    local cwd="$1"
    shift
    (cd "$cwd" && env HOME="$WORK/home" LOOM_WORKSPACE="$REPO" \
        LOOM_DAEMON_SELF_BIN="$WORK/bin/fake-loom-daemon" FAKE_CALLS="$WORK/calls" \
        LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_SPAWN_NO_EXPORT=1 \
        PATH="$WORK/bin:$PATH" "$@" \
        bash "$SCRIPTS_DIR/spawn-codex.sh" -p "hello" 2>"$WORK/err")
}

run_claude() {
    local cwd="$1"
    shift
    (cd "$cwd" && env HOME="$WORK/home" LOOM_WORKSPACE="$REPO" \
        LOOM_DAEMON_SELF_BIN="$WORK/bin/fake-loom-daemon" LOOM_DAEMON_BIN="$WORK/bin/fake-loom-daemon" \
        FAKE_CALLS="$WORK/calls" LOOM_SWEEP_NICE=0 LOOM_SPAWN_NO_EXPORT=1 \
        CLAUDE_CODE_OAUTH_TOKEN=fake LOOM_SWEEP_CONTAINERIZED=0 LOOM_SWEEP_CPU_QUOTA=0 \
        LOOM_SWEEP_INHIBIT_SLEEP=0 PATH="$WORK/bin:$PATH" "$@" \
        bash "$SCRIPTS_DIR/spawn-claude.sh" -p ping 2>"$WORK/err")
}

echo ""
echo "Testing the sandbox flag is off by default (codex argv)..."
set_config false
: >"$WORK/calls"
off_out="$(run_codex "$LINKED")"
has "flag off: the harness is still codex" "$off_out" "would-exec: codex exec"
lacks "flag off: no launcher in the argv" "$off_out" "sandbox exec"
lacks "flag off: no LOOM_SANDBOX line" "$(cat "$WORK/err")" "LOOM_SANDBOX"

echo ""
echo "Testing config on wraps the codex argv from a linked worktree..."
set_config true
on_out="$(run_codex "$LINKED")"
has "flag on: argv begins with the launcher" "$on_out" \
    "would-exec: $WORK/bin/fake-loom-daemon sandbox exec --worktree $(cd "$LINKED" && pwd -P)"
has "flag on: the launcher's -- precedes codex" "$on_out" " -- codex exec"
has "flag on: the scratch root is granted" "$on_out" \
    "--scratch $WORK/home/.cache/loom/session-scratch"
tail_of_on="${on_out#*" -- "}"
eq "flag on: everything after -- is the flag-off argv" \
    "${off_out#*would-exec: }" "$tail_of_on"

echo ""
echo "Testing env beats config..."
off_env="$(run_codex "$LINKED" LOOM_SWEEP_SANDBOX=0)"
lacks "LOOM_SWEEP_SANDBOX=0 over config on: not wrapped" "$off_env" "sandbox exec"
set_config false
on_env="$(run_codex "$LINKED" LOOM_SWEEP_SANDBOX=1)"
has "LOOM_SWEEP_SANDBOX=1 over config off: wrapped" "$on_env" "sandbox exec --worktree"

echo ""
echo "Testing guards.scratchRoot is honoured when the flag is set via env..."
printf '{"guards":{"scratchRoot":"%s"}}\n' "$WORK/custom-scratch" >"$REPO/.loom/config.json"
scratch_env="$(run_codex "$LINKED" LOOM_SWEEP_SANDBOX=1)"
has "env flag on: config guards.scratchRoot is granted" "$scratch_env" \
    "--scratch $WORK/custom-scratch"
lacks "env flag on: the default scratch root is not used" "$scratch_env" \
    "--scratch $WORK/home/.cache/loom/session-scratch"

echo ""
echo "Testing a primary checkout is skipped, with a marker..."
set_config true
skip_out="$(run_codex "$REPO")"
lacks "primary checkout: not wrapped" "$skip_out" "sandbox exec"
has "primary checkout: the skip is on stderr" "$(cat "$WORK/err")" \
    "# LOOM_SANDBOX status=skipped reason=no-linked-worktree"

echo ""
echo "Testing a daemon without 'sandbox exec' refuses (78), never unconfined..."
run_codex "$LINKED" FAKE_SANDBOX_HELP_RC=2 >"$WORK/out" 2>/dev/null
eq "codex: exit 78" "78" "$?"
has "codex: the refusal names the flag" "$(cat "$WORK/err")" "LOOM_SWEEP_SANDBOX"

echo ""
echo "Testing spawn-claude.sh runs the harness under the launcher when on..."
set_config false
: >"$WORK/calls"
claude_off="$(run_claude "$LINKED")"
has "flag off: claude runs" "$claude_off" "stub-claude ran"
eq "flag off: the launcher is never called" "0" "$(wc -l <"$WORK/calls" | tr -d ' ')"

set_config true
: >"$WORK/calls"
claude_on="$(run_claude "$LINKED")"
has "flag on: claude still runs" "$claude_on" "stub-claude ran"
has "flag on: launcher called with the worktree" "$(cat "$WORK/calls")" \
    "sandbox exec --worktree $(cd "$LINKED" && pwd -P)"
has "flag on: the launcher's marker reaches stderr" "$(cat "$WORK/err")" \
    "# LOOM_SANDBOX status=enforced"

run_claude "$LINKED" FAKE_SANDBOX_HELP_RC=2 >/dev/null
eq "claude: a daemon without sandbox exec refuses with 78" "78" "$?"

echo ""
echo "Tests run: $TESTS_RUN, passed: $TESTS_PASSED, failed: $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]] || exit 1
echo "All tests passed"
