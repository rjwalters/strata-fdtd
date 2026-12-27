#!/usr/bin/env bash
# test-spawn-claude-pinned-seat.sh — the launcher's Claude seat draw must be
# the ONLY draw (#15975).
#
# `loom-daemon spawn-worker` now draws an unpinned Claude launch's seat
# itself, before the preflight is accepted, and hands it to spawn-claude.sh
# as that launch's explicit credential (CLAUDE_CODE_OAUTH_TOKEN +
# LOOM_TOKEN_NAME), so the accepted `loom.runtime.preflight` span can name
# the seat. The adapter's own selection block is gated on exactly those two
# names being empty, so it takes its existing "explicit credential" skip and
# must never reach `tokens select` a second time — a second draw could hand
# the child a seat the preflight and run spans do not name (#15334's Judge
# finding 5, for Codex).
#
# Contract under test (bare-metal dispatch, containment OFF):
#   1. Handed a pinned credential, spawn-claude.sh launches on it and never
#      selects: a daemon that answers every command but a real `tokens
#      select` proves it, and the adapter's own selection log line is absent.
#   2. Control: with nothing pinned, the same adapter does reach the
#      selector, and the refusing daemon fails the launch closed (78).
#   3. A resume pin (#14981) is still enforced on a pinned credential: the
#      launch proceeds when the pin names the pinned account and refuses
#      when it names another — the shape the launcher's pinned draw produces
#      is the former.
#   4. On a mixed host, a fresh pin reaches the stock selector and launches
#      on the exact host-direct account, including dot and hyphen prefixes.
#
# What is real here: spawn-claude.sh itself, with a real `loom-daemon` behind
# a shim that refuses only a real selection. What is stubbed: `claude` (it
# records the environment it was started with).
#
# Split out of test-spawn-claude.sh as its own suite, like the #10413 suite
# (test-spawn-claude-ambient-scrub.sh).
#
# Style matches test-spawn-claude-ambient-scrub.sh — plain bash, hand-rolled
# assertions.
#
# Usage:
#   ./.loom/scripts/tests/test-spawn-claude-pinned-seat.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULTS_DIR="$(cd "$SCRIPTS_DIR/.." && pwd)"
REPO_ROOT="$(cd "$DEFAULTS_DIR/.." && pwd)"

# Pin THIS checkout's own binary (same rationale as test-spawn-claude.sh).
DAEMON_BIN=""
for _candidate in \
    "${CARGO_TARGET_DIR:+$CARGO_TARGET_DIR/release/loom-daemon}" \
    "${CARGO_TARGET_DIR:+$CARGO_TARGET_DIR/debug/loom-daemon}" \
    "$REPO_ROOT/target/release/loom-daemon" \
    "$REPO_ROOT/target/debug/loom-daemon"; do
    if [[ -n "$_candidate" && -x "$_candidate" ]] \
        && "$_candidate" tokens select --help >/dev/null 2>&1; then
        DAEMON_BIN="$_candidate"
        break
    fi
done
if [[ -z "$DAEMON_BIN" ]]; then
    echo "FAIL: no built loom-daemon with 'tokens select' (cargo build -p loom-daemon first)" >&2
    exit 1
fi

export LOOM_SWEEP_INFLIGHT_SWEEPS=1
export LOOM_SWEEP_CPU_QUOTA=0

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# Local assert_contains kept: takes (needle, haystack, msg); shared helper is (haystack, needle, msg).
assert_contains() {
    if [[ "$2" == *"$1"* ]]; then pass "$3"; else fail "$3"; echo "    Expected to contain: '$1'"; echo "    In: '$2'"; fi
}
# Local assert_not_contains kept: takes (needle, haystack, msg); shared helper is (haystack, needle, msg).
assert_not_contains() {
    if [[ "$2" != *"$1"* ]]; then pass "$3"; else fail "$3"; echo "    Expected NOT to contain: '$1'"; echo "    In: '$2'"; fi
}

echo "==========================================="
echo "test-spawn-claude-pinned-seat.sh (#15975)"
echo "==========================================="

PINNED_TOKEN="sk-ant-oat01-fake-launcher-drawn-token-15975"
OTHER_TOKEN="sk-ant-oat01-fake-other-account-token-15975"

WS="$(mktemp -d)"
mkdir -p "$WS/.loom/tokens"
chmod 700 "$WS/.loom/tokens"
echo -n "$PINNED_TOKEN" > "$WS/.loom/tokens/acct.token"
echo -n "$OTHER_TOKEN" > "$WS/.loom/tokens/other.token"
chmod 600 "$WS/.loom/tokens/"*.token
ln -s "$SCRIPTS_DIR" "$WS/.loom/scripts"
# Containment OFF: bare-metal dispatch execs the (stubbed) claude directly,
# so the stub's recorded env IS the child's spawn environment.
echo '{"runtimes": {"containment": {"enabled": false}}}' > "$WS/.loom/config.json"

STUBS="$(mktemp -d)"
trap 'rm -rf "$WS" "$STUBS"' EXIT

cat > "$STUBS/claude" <<STUB
#!/usr/bin/env bash
env > "$STUBS/claude-env.txt"
echo "stub-claude ran"
STUB
chmod +x "$STUBS/claude"

# A daemon that answers everything but a real selection: the capability
# probes (`tokens select --help`) pass through, and any other `tokens select`
# is a second draw the adapter must never make under a pin.
cat > "$STUBS/loom-daemon" <<NODRAW
#!/usr/bin/env bash
case "\$*" in
    "tokens select --help") exec "$DAEMON_BIN" "\$@" ;;
    "tokens select"*) echo "refusing daemon: a second draw: \$*" >&2; exit 99 ;;
    *) exec "$DAEMON_BIN" "\$@" ;;
esac
NODRAW
chmod +x "$STUBS/loom-daemon"

# Run spawn-claude.sh with a clean slate for every credential variable that
# decides the path under test; extra KEY=VALUE pairs come in as arguments.
run_spawn() {
    rm -f "$STUBS/claude-env.txt"
    env -u CLAUDE_CODE_OAUTH_TOKEN -u LOOM_SPAWN_NO_EXPORT \
        -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN -u LOOM_TOKEN_NAME \
        -u LOOM_RESUME_ACCOUNT -u LOOM_RESUME_SESSION_STORE \
        -u LOOM_SWEEP_CREDENTIAL_PROXY -u LOOM_SWEEP_CONTAINERIZED -u LOOM_SPAWN_CONTAINERIZED \
        LOOM_WORKSPACE="$WS" LOOM_DAEMON_BIN="$STUBS/loom-daemon" \
        LOOM_SHARED_TOKENS_DIR="$STUBS/no-shared-pool" \
        PATH="$STUBS:$PATH" "$@" \
        "$SCRIPTS_DIR/spawn-claude.sh" -p "ping" 2>&1
}

child_env() {
    cat "$STUBS/claude-env.txt" 2>/dev/null || true
}
child_env_has() { grep -qxF -- "$1" <<<"$(child_env)"; }

# ------------------------------------------------------------------ TC1
echo ""
echo "A pinned credential is the only seat: the adapter never selects..."
rm -f "$STUBS/claude-env.txt"
set +e
out="$(run_spawn CLAUDE_CODE_OAUTH_TOKEN="$PINNED_TOKEN" LOOM_TOKEN_NAME=acct)"
rc=$?
set -e

assert_contains "stub-claude ran" "$out" "the pinned spawn reaches claude"
if [[ $rc -eq 0 ]]; then pass "the pinned spawn exits 0"; else fail "the pinned spawn exits 0 (got $rc)"; fi
assert_not_contains "refusing daemon: a second draw" "$out" \
    "spawn-claude.sh never reaches tokens select when handed a pinned credential"
assert_not_contains "using OAuth account" "$out" \
    "the adapter's own selection block, its log line included, is skipped"
assert_not_contains "# LOOM_ACCOUNT" "$out" \
    "the adapter writes no account marker of its own under a pin"
if child_env_has "CLAUDE_CODE_OAUTH_TOKEN=$PINNED_TOKEN"; then pass "the child carries the pinned credential untouched"; else fail "the child carries the pinned credential untouched"; fi
if child_env_has "LOOM_TOKEN_NAME=acct"; then pass "the child carries the pinned seat's name"; else fail "the child carries the pinned seat's name"; fi

# ------------------------------------------------------------------ TC2
echo ""
echo "Control: with nothing pinned, the adapter does select..."
rm -f "$STUBS/claude-env.txt"
set +e
out="$(run_spawn)"
rc=$?
set -e

assert_contains "refusing daemon: a second draw: tokens select" "$out" \
    "an unpinned launch reaches tokens select"
assert_contains "Token selection failed" "$out" "the refused selection is reported as the failure"
if [[ $rc -eq 78 ]]; then pass "a failed selection exits EX_CONFIG (78)"; else fail "a failed selection exits EX_CONFIG (78) (got $rc)"; fi
assert_not_contains "stub-claude ran" "$out" "a failed selection launches nothing"
if [[ ! -e "$STUBS/claude-env.txt" ]]; then pass "claude was never started"; else fail "claude was never started"; fi

# ------------------------------------------------------------------ TC3
echo ""
echo "A resume pin is still enforced on a pinned credential..."
rm -f "$STUBS/claude-env.txt"
set +e
out="$(run_spawn CLAUDE_CODE_OAUTH_TOKEN="$PINNED_TOKEN" LOOM_TOKEN_NAME=acct LOOM_RESUME_ACCOUNT=acct)"
rc=$?
set -e
assert_contains "stub-claude ran" "$out" "a pin naming the pinned account proceeds"
if [[ $rc -eq 0 ]]; then pass "the matching pin exits 0"; else fail "the matching pin exits 0 (got $rc)"; fi
assert_not_contains "refusing daemon: a second draw" "$out" \
    "the matching pin draws nothing either"

rm -f "$STUBS/claude-env.txt"
set +e
out="$(run_spawn CLAUDE_CODE_OAUTH_TOKEN="$PINNED_TOKEN" LOOM_TOKEN_NAME=acct LOOM_RESUME_ACCOUNT=other)"
rc=$?
set -e
assert_contains "resume pinned to account 'other' but this launch runs as 'acct'" "$out" \
    "a pin naming another account is refused, never silently ignored"
if [[ $rc -eq 78 ]]; then pass "the mismatched pin exits EX_CONFIG (78)"; else fail "the mismatched pin exits EX_CONFIG (78) (got $rc)"; fi
assert_not_contains "stub-claude ran" "$out" "the mismatched pin launches nothing"
assert_not_contains "refusing daemon: a second draw" "$out" \
    "the mismatched pin is refused before any draw"

echo ""
echo "A fresh mixed-host pin reaches the stock selector..."
mkdir -p "$STUBS/seats/other" "$STUBS/shared-pool" "$STUBS/mixed-workspace/.loom"
chmod 700 "$STUBS/shared-pool"
ln -s "$SCRIPTS_DIR" "$STUBS/mixed-workspace/.loom/scripts"
cp "$WS/.loom/config.json" "$STUBS/mixed-workspace/.loom/config.json"
echo '{}' > "$STUBS/seats/other/.session-managed.json"
echo -n "$OTHER_TOKEN" > "$STUBS/shared-pool/other.token"
for account in .night -night; do
    echo -n "$PINNED_TOKEN" > "$STUBS/shared-pool/$account.token"
    chmod 600 "$STUBS/shared-pool/$account.token"
    out="$(run_spawn LOOM_WORKSPACE="$STUBS/mixed-workspace" \
        LOOM_DAEMON_BIN="$DAEMON_BIN" LOOM_CLAUDE_SEAT_ROOT="$STUBS/seats" \
        LOOM_SHARED_TOKENS_DIR="$STUBS/shared-pool" LOOM_RESUME_ACCOUNT="$account")" || true
    assert_contains "stub-claude ran" "$out" "a fresh pin to $account reaches Claude"
    if child_env_has "LOOM_TOKEN_NAME=$account"; then
        pass "the stock selector honors $account on a mixed host"
    else
        fail "the stock selector honors $account on a mixed host"
    fi
done

echo ""
echo "==================================="
echo "Tests run:    $TESTS_RUN"
echo -e "Tests passed: ${GREEN}$TESTS_PASSED${NC}"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "Tests failed: ${RED}$TESTS_FAILED${NC}"
    exit 1
fi
echo "All tests passed."
