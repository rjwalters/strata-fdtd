#!/usr/bin/env bash
# test-spawn-sandbox-fallback.sh - the missing-lib fallback stub of
# `loom_sandbox_wrap` in spawn-claude.sh and spawn-codex.sh (#17322).
#
# An installed tree not yet resynced has the spawn scripts but no
# lib/sandbox-wrap.sh. The stub must fail closed (78) for an operator who turned
# the sandbox on by the env flag OR by `runtimes.sandbox.enabled`, and pass
# (exit 0, empty SANDBOX_WRAP) whenever the flag is off or cannot be read:
#   - env flag on, lib missing: refuse (unchanged);
#   - config on, lib missing, lib/config-resolver.sh present: refuse;
#   - config off: pass;
#   - config on but lib/config-resolver.sh also missing: pass (unknown; codex only,
#     spawn-claude.sh fails earlier without the resolver);
#   - env flag off over config on: pass (env beats config).
#
# Usage:
#   ./.loom/scripts/tests/test-spawn-sandbox-fallback.sh

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"

unset LOOM_ROLE LOOM_MODEL LOOM_RUNTIME LOOM_DAEMON_BIN LOOM_WORKTREE_PATH \
    LOOM_SWEEP_SANDBOX LOOM_GUARD_SCRATCH_ROOT CODEX_HOME CLAUDE_CONFIG_DIR \
    LOOM_DAEMON_SELF_BIN

# shellcheck source=lib/assert.sh
source "$TEST_DIR/lib/assert.sh"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/bin" "$WORK/home"

# A resynced-halfway scripts tree: everything but the tests, and no
# lib/sandbox-wrap.sh. (tar, so the tests directory is never copied.)
TREE="$WORK/tree"
mkdir -p "$TREE/scripts"
(cd "$SCRIPTS_DIR" && tar --exclude=./tests -cf - .) | (cd "$TREE/scripts" && tar -xf -)
rm -f "$TREE/scripts/lib/sandbox-wrap.sh"

REPO="$WORK/repo"
git init -q "$REPO"
git -C "$REPO" -c user.email=t@t -c user.name=t commit -q --allow-empty -m init
mkdir -p "$REPO/.loom"

cat >"$WORK/bin/claude" <<'FAKE'
#!/usr/bin/env bash
echo "stub-claude ran: $*"
FAKE
printf '#!/usr/bin/env bash\necho "stub-codex ran"\n' >"$WORK/bin/codex"
printf '#!/usr/bin/env bash\nif [[ "${1:-}" == "--version" ]]; then echo "loom-daemon 0.0.0-test"; fi\nexit 0\n' >"$WORK/bin/fake-loom-daemon"
chmod +x "$WORK/bin/claude" "$WORK/bin/codex" "$WORK/bin/fake-loom-daemon"

has() { assert_contains "$2" "$3" "$1"; }
lacks() { assert_not_contains "$2" "$3" "$1"; }
eq() { assert_eq "$2" "$3" "$1"; }

set_config() { printf '{"runtimes":{"sandbox":{"enabled":%s}}}\n' "$1" >"$REPO/.loom/config.json"; }

# run_codex|run_claude [VAR=val ...] -> RC and $WORK/out, $WORK/err
run_codex() {
    (cd "$REPO" && env HOME="$WORK/home" LOOM_WORKSPACE="$REPO" \
        LOOM_DAEMON_SELF_BIN="$WORK/bin/fake-loom-daemon" \
        LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_SPAWN_NO_EXPORT=1 \
        PATH="$WORK/bin:$PATH" "$@" \
        bash "$TREE/scripts/spawn-codex.sh" -p "hello" >"$WORK/out" 2>"$WORK/err")
}

run_claude() {
    (cd "$REPO" && env HOME="$WORK/home" LOOM_WORKSPACE="$REPO" \
        LOOM_DAEMON_SELF_BIN="$WORK/bin/fake-loom-daemon" LOOM_DAEMON_BIN="$WORK/bin/fake-loom-daemon" \
        LOOM_SWEEP_NICE=0 LOOM_SPAWN_NO_EXPORT=1 \
        CLAUDE_CODE_OAUTH_TOKEN=fake LOOM_SWEEP_CONTAINERIZED=0 LOOM_SWEEP_CPU_QUOTA=0 \
        LOOM_SWEEP_INHIBIT_SLEEP=0 PATH="$WORK/bin:$PATH" "$@" \
        bash "$TREE/scripts/spawn-claude.sh" -p ping >"$WORK/out" 2>"$WORK/err")
}

for harness in codex claude; do
    run="run_$harness"
    echo ""
    echo "Testing the $harness fallback stub (lib/sandbox-wrap.sh missing)..."

    set_config false
    $run
    eq "$harness: config off: passes" "0" "$?"
    lacks "$harness: config off: no refusal" "$(cat "$WORK/err")" "sandbox-wrap:"

    set_config true
    $run
    eq "$harness: config on, resolver present: refuses (78)" "78" "$?"
    has "$harness: config on: the refusal is on stderr" "$(cat "$WORK/err")" \
        "sandbox-wrap: LOOM_SWEEP_SANDBOX is on but lib/sandbox-wrap.sh is missing"

    $run LOOM_SWEEP_SANDBOX=0
    eq "$harness: env off over config on: passes" "0" "$?"

    set_config false
    $run LOOM_SWEEP_SANDBOX=1
    eq "$harness: env on over config off: refuses (78)" "78" "$?"

    # spawn-claude.sh itself dies earlier (lib/mcp-config.sh) without
    # lib/config-resolver.sh, so the resolver-missing case is reachable through
    # spawn-codex.sh only.
    if [[ "$harness" == codex ]]; then
        set_config true
        mv "$TREE/scripts/lib/config-resolver.sh" "$TREE/scripts/lib/config-resolver.sh.off"
        $run
        eq "$harness: config on, resolver missing: passes (unknown)" "0" "$?"
        $run LOOM_SWEEP_SANDBOX=1
        eq "$harness: env on, resolver missing: still refuses (78)" "78" "$?"
        mv "$TREE/scripts/lib/config-resolver.sh.off" "$TREE/scripts/lib/config-resolver.sh"
    fi
done

echo ""
echo "Tests run: $TESTS_RUN, passed: $TESTS_PASSED, failed: $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]] || exit 1
echo "All tests passed"
