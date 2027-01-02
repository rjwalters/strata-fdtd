#!/usr/bin/env bash
# test-token-cache-affinity.sh — a concurrent-session retry must leave the
# saturated account healthy and draw a sibling. Repository affinity (#18122)
# would otherwise select the same account again. The wrapper still unsets
# LOOM_ROLE (#8146) in case a role-scoped preference returns.
#
# Run against the checkout's selector when available. A stub records what
# the wrapper passed and covers the same contract on shell-only hosts.
#
# Usage:
#   ./.loom/scripts/tests/test-token-cache-affinity.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Self-relative: the subject ships alongside this suite, so this resolves in
# both the source tree (defaults/scripts/) and an installed repo
# (.loom/scripts/) without a hardcoded REPO_ROOT path.
SCRIPTS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WRAPPER="$SCRIPTS_DIR/claude-wrapper.sh"

# shellcheck source=lib/assert.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"


# Local assert_contains kept: takes (needle, haystack, msg); shared helper is (haystack, needle, msg).
assert_contains() {
    local needle="$1" haystack="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" == *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg"
        echo "    Expected to contain: '$needle'"
        echo "    In: '$haystack'"
    fi
}

# Local assert_not_contains kept: takes (needle, haystack, msg); shared helper is (haystack, needle, msg).
assert_not_contains() {
    local needle="$1" haystack="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" != *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg"
        echo "    Expected NOT to contain: '$needle'"
        echo "    In: '$haystack'"
    fi
}

echo "==================================="
echo "test-token-cache-affinity.sh (#8146)"
echo "==================================="

if [[ ! -f "$WRAPPER" ]]; then
    echo "SKIP: claude-wrapper.sh not found at $WRAPPER (not shipped into this layout)" >&2
    exit 0
fi

# ============================================================
# Section 1: source-level invariant
# ============================================================
#
# Cheap, layout-independent, and it is the assertion that names the defect:
# every `tokens select` the wrapper issues must be prefixed with
# `env -u LOOM_ROLE`. Runs even where no loom-daemon binary is available.

echo ""
echo "Testing claude-wrapper.sh 'tokens select' invocations (#8146)..."

# An *invocation* is a line that actually runs the subcommand (it carries
# `--workspace`); a bare `tokens select` mention elsewhere in the file is
# prose in a comment. Every invocation must carry the `env -u LOOM_ROLE`
# prefix, so a future call site added without it fails here.
invocations="$(grep -c 'tokens select --workspace' "$WRAPPER" || true)"
unguarded="$(grep 'tokens select --workspace' "$WRAPPER" | grep -cv 'env -u LOOM_ROLE' || true)"
# One call site since #8818 folded the three rotation helpers' identical
# selection tails into `_select_rotation_account`.
assert_eq "1" "$invocations" \
    "claude-wrapper.sh issues 'tokens select' from exactly one shared call site (#8146, #8818)"
assert_eq "0" "$unguarded" \
    "no 'tokens select' invocation runs without the env -u LOOM_ROLE prefix (#8146)"

# ============================================================
# Section 2: behavioural regression — reselect_account_no_mark
# ============================================================
#
# Drive the real wrapper through a real concurrent-session-limit fault with
# LOOM_ROLE exported, and assert the `tokens select` the rotation issues does
# NOT see it. A stub `loom-daemon` records the presence/absence of LOOM_ROLE
# for every `tokens select` call; a stub `claude` produces the fault.

echo ""
echo "Testing reselect_account_no_mark() is not steered by an inherited LOOM_ROLE (#8146)..."

AFF_WS="$(mktemp -d)"
AFF_STUB="$(mktemp -d)"
AFF_ROLE_LOG="$(mktemp)"
AFF_POOL="$(mktemp -d)"
trap 'rm -rf "$AFF_WS" "$AFF_STUB" "$AFF_POOL"; rm -f "$AFF_ROLE_LOG"' EXIT

mkdir -p "$AFF_WS/.loom/tokens"
chmod 700 "$AFF_WS/.loom/tokens"
printf '%s' "tok-alpha" > "$AFF_WS/.loom/tokens/alpha.token"
printf '%s' "tok-beta"  > "$AFF_WS/.loom/tokens/beta.token"
chmod 600 "$AFF_WS/.loom/tokens/"*.token

# Make alpha the first eligible account regardless of the rotation epoch.
# With spreadTopN=1 the selector must exclude alpha before applying the cap.
printf 'alpha|available\nbeta|available\n' > "$AFF_WS/.loom/tokens/.ranking"
selector=""
for candidate in "${LOOM_TEST_SELF_DAEMON:-}" \
    "${CARGO_TARGET_DIR:-$SCRIPTS_DIR/../../target}/release/loom-daemon" \
    "${CARGO_TARGET_DIR:-$SCRIPTS_DIR/../../target}/debug/loom-daemon"; do
    if [[ -x "$candidate" ]]; then
        selector="$candidate"
        break
    fi
done

cat > "$AFF_STUB/loom-daemon" <<STUB
#!/usr/bin/env bash
if [[ "\$*" == *tok-alpha* ]]; then echo TOKEN_IN_ARGV >> "$AFF_ROLE_LOG"; fi
if [[ "\$1" == "tokens" && "\$2" == "mark-bad" ]]; then
    echo MARK_BAD >> "$AFF_ROLE_LOG"
fi
if [[ "\$1" == "tokens" && "\$2" == "select" && "\$3" != "--help" ]]; then
    if [[ -n "\${LOOM_ROLE+set}" ]]; then
        printf 'LOOM_ROLE_PRESENT=%s\n' "\${LOOM_ROLE}" >> "$AFF_ROLE_LOG"
    else
        printf 'LOOM_ROLE_ABSENT\n' >> "$AFF_ROLE_LOG"
    fi
    printf 'ROTATE_FROM=%s\n' "\${LOOM_TOKEN_ROTATE_FROM:-}" >> "$AFF_ROLE_LOG"
    # A wrapper released before #18122 makes this call without the history.
    if [[ -n "\${LEGACY_WRAPPER:-}" ]]; then
        unset LOOM_TOKEN_ROTATE_FROM LOOM_TOKEN_ROTATE_HISTORY
    fi
    if [[ -n "\${TEST_SELECTOR:-}" ]]; then exec "\$TEST_SELECTOR" "\$@"; fi
    [[ "\${LOOM_TOKEN_ROTATE_FROM:-}" == alpha ]] || exit 78
    printf "export CLAUDE_CODE_OAUTH_TOKEN='tok-beta'\n"
    printf "export LOOM_TOKEN_NAME='beta'\n"
    printf "LOOM_TOKEN_MODE='random'\n"
    exit 0
fi
if [[ "\$1" == tokens && -n "\${TEST_SELECTOR:-}" ]]; then exec "\$TEST_SELECTOR" "\$@"; fi
exit 0
STUB
chmod +x "$AFF_STUB/loom-daemon"

# Stub Claude only has room on the specified account. Track actual attempts
# by fixture name, including the initial draw without LOOM_TOKEN_NAME.
cat > "$AFF_STUB/claude" <<'STUB'
#!/usr/bin/env bash
case " $* " in
  *" -p "*) ;;
  *) exit 0 ;;
esac
if [[ -n "${LOOM_TOKEN_ROTATE_HISTORY:-}${_rotation_history:-}${LOOM_TOKEN_ROTATE_FROM:-}" ]]; then
    echo LEAKED_HISTORY >> "$ATTEMPTS"
fi
account="${CLAUDE_CODE_OAUTH_TOKEN#tok-}"
printf '%s\n' "$account" >> "$ATTEMPTS"
if [[ "$account" != "$FREE_ACCOUNT" ]]; then
    echo "Error: maximum number of concurrent sessions reached for this account"
    exit 1
fi
echo "stub-claude success"
exit 0
STUB
chmod +x "$AFF_STUB/claude"
# The wrapper's reachability probe should never contact the live API.
printf '#!/usr/bin/env bash\nexit 0\n' > "$AFF_STUB/curl"
chmod +x "$AFF_STUB/curl"

# Arguments are the free account, window size, ranking cap, initial name
# (empty for an unnamed launch), and session retry budget.
run_wrapper() {
    : > "$AFF_STUB/attempts"
    wrapper_status=0
    TEST_SELECTOR="$selector" \
    ATTEMPTS="$AFF_STUB/attempts" \
    FREE_ACCOUNT="$1" \
    LOOM_RUNTIME=claude \
    LOOM_CLAUDE_SEAT_ROOT="" \
    LOOM_CLAUDE_HOST_SELECTS_ACCOUNT="" \
    LOOM_SHARED_TOKENS_DIR="$AFF_POOL" \
    LOOM_TOKEN_ACTIVE_WINDOW_SIZE="$2" \
    LOOM_TOKEN_ACTIVE_WINDOW_ROTATE_SECS=4000000000 \
    LOOM_TOKEN_SPREAD_TOP_N="$3" \
    LOOM_REPO_AFFINITY_SLUG=a/c \
    LOOM_WORKSPACE="$AFF_WS" \
    LOOM_TOKEN_NAME="$4" \
    CLAUDE_CODE_OAUTH_TOKEN="tok-alpha" \
    LOOM_DAEMON_BIN="$AFF_STUB/loom-daemon" \
    LOOM_DAEMON_SELF_BIN="${selector:-$AFF_STUB/loom-daemon}" \
    LOOM_ROLE="judge" \
    LOOM_MAX_RETRIES=1 \
    LOOM_MAX_SESSION_LIMIT_RETRIES="$5" \
    LOOM_SESSION_LIMIT_BACKOFF=0 \
    LOOM_SHEPHERD_TASK_ID="test-cache-affinity" \
    LOOM_STARTUP_MONITOR_WINDOW=1 \
    PATH="$AFF_STUB:$PATH" \
        bash "$WRAPPER" -p "ping" >"$AFF_STUB/output" 2>&1 || wrapper_status=$?
    attempts="$(paste -sd, "$AFF_STUB/attempts")"
}

run_wrapper beta 4 1 alpha 1

role_log="$(cat "$AFF_ROLE_LOG" 2>/dev/null || true)"

assert_contains "LOOM_ROLE_ABSENT" "$role_log" \
    "the rotation's 'tokens select' ran with LOOM_ROLE unset (#8146)"
assert_not_contains "LOOM_ROLE_PRESENT" "$role_log" \
    "an inherited LOOM_ROLE never reaches a rotation 'tokens select' (#8146)"
assert_contains "ROTATE_FROM=alpha" "$role_log" \
    "a concurrent-session retry excludes the saturated account (#18122)"
assert_eq "0" "$wrapper_status" "the wrapper completes on the sibling account"

if [[ -n "$selector" ]]; then
    # At epoch zero a/c picks the first of two. With only the current
    # exclusion the wrapper would bounce alpha -> beta -> alpha.
    printf '%s' "tok-gamma" > "$AFF_WS/.loom/tokens/gamma.token"
    printf 'gamma|available\n' >> "$AFF_WS/.loom/tokens/.ranking"
    run_wrapper gamma 4 0 alpha 2
    assert_eq "alpha,beta,gamma" "$attempts" "affinity visits the free third account"
    assert_eq "0" "$wrapper_status" "the third account succeeds within two swaps"

    # The initial draw consumed cursor 0. Selecting from a shrinking pool
    # must reach beta even though cursor 1 selects gamma first.
    printf '1' > "$AFF_WS/.loom/tokens/.rotation_cursor"
    run_wrapper beta 0 0 alpha 2
    assert_eq "alpha,gamma,beta" "$attempts" "cursor rotation also visits every account"
    assert_eq "0" "$wrapper_status" "the third account succeeds with the window disabled"

    # An older installed wrapper must still leave a saturated account when
    # the daemon is upgraded first, wherever the host cursor stands.
    for cursor in 0 1 2; do
        printf '%s' "$cursor" > "$AFF_WS/.loom/tokens/.rotation_cursor"
        LEGACY_WRAPPER=1 run_wrapper gamma 4 0 alpha 3
        assert_eq "0" "$wrapper_status" "an older wrapper reaches gamma from cursor $cursor ($attempts)"
        assert_not_contains "alpha,alpha" "$attempts" "an older wrapper leaves alpha from cursor $cursor"
    done

    # Retries stay on the operator's accounts, with or without the window.
    # Gamma is free but not allowed, and no ranking is in play.
    mv "$AFF_WS/.loom/tokens/.ranking" "$AFF_STUB/ranking"
    for window in 4 0; do
        printf 'alpha\n' > "$AFF_WS/.loom/tokens/.allowlist"
        run_wrapper gamma "$window" 0 alpha 2
        assert_eq "1" "$wrapper_status" "a saturated pin fails (window $window)"
        assert_eq "alpha" "$attempts" "a one-account pin has no alternative (window $window)"
        printf 'alpha\nbeta\n' > "$AFF_WS/.loom/tokens/.allowlist"
        run_wrapper gamma "$window" 0 alpha 2
        assert_eq "alpha,beta,alpha" "$attempts" "a two-account pin revisits only its own (window $window)"
    done
    rm "$AFF_WS/.loom/tokens/.allowlist"
    mv "$AFF_STUB/ranking" "$AFF_WS/.loom/tokens/.ranking"

    # Capped and uncapped fresh rankings must also keep retries within a
    # usable `tokens pin set` allowlist, while unpinned capped rankings keep
    # spilling over past the saturated account.
    for window in 4 0; do
        LOOM_SHARED_TOKENS_DIR="$AFF_POOL" "$selector" tokens pin set alpha --workspace "$AFF_WS" >/dev/null
        for cap in 1 0; do
            printf '0' > "$AFF_WS/.loom/tokens/.rotation_cursor"
            run_wrapper gamma "$window" "$cap" alpha 2
            assert_eq "1" "$wrapper_status" "ranked pin 'alpha' refuses outside accounts (window $window, cap $cap)"
            assert_eq "alpha" "$attempts" "ranked one-account pin stays on alpha (window $window, cap $cap)"
        done
        LOOM_SHARED_TOKENS_DIR="$AFF_POOL" "$selector" tokens pin set alpha beta --workspace "$AFF_WS" >/dev/null
        for cap in 2 1 0; do
            printf '0' > "$AFF_WS/.loom/tokens/.rotation_cursor"
            run_wrapper gamma "$window" "$cap" alpha 2
            assert_eq "1" "$wrapper_status" "ranked pin 'alpha beta' never widens to gamma (window $window, cap $cap)"
            assert_eq "alpha,beta,alpha" "$attempts" "ranked two-account pin revisits sibling after full pass (window $window, cap $cap)"
        done
        LOOM_SHARED_TOKENS_DIR="$AFF_POOL" "$selector" tokens unpin --workspace "$AFF_WS" >/dev/null
        printf '0' > "$AFF_WS/.loom/tokens/.rotation_cursor"
        run_wrapper gamma "$window" 1 alpha 2
        assert_eq "0" "$wrapper_status" "unpinned spreadTopN=1 spills over to gamma (window $window)"
    done

    # A Git checkout must ignore the obsolete name in its retired pool.
    git init -q "$AFF_WS"
    mv "$AFF_WS/.loom/tokens/alpha.token" "$AFF_WS/.loom/tokens/obsolete.token"
    printf 'tok-alpha\n' > "$AFF_POOL/alpha.token"
    printf 'tok-beta\n' > "$AFF_POOL/beta.token"
    printf 'alpha|available\nbeta|available\n' > "$AFF_POOL/.ranking"
    run_wrapper beta 4 1 "" 1
    assert_eq "alpha,beta" "$attempts" "an unnamed shared credential leaves alpha on the first retry"
    assert_eq "0" "$wrapper_status" "the retired pool cannot steer the retry"
    assert_not_contains "obsolete" "$(cat "$AFF_ROLE_LOG")" "the retired account is never used"
    assert_not_contains "TOKEN_IN_ARGV" "$(cat "$AFF_ROLE_LOG")" "lookup keeps the token out of argv"
    assert_not_contains "tok-alpha" "$(cat "$AFF_STUB/output")" "the wrapper never logs the token"
    assert_not_contains "tail=…" "$(cat "$AFF_STUB/output")" "diagnostics omit even a token suffix"

    # A single registered seat makes the host responsible for all rotation,
    # even when that seat is exhausted and both eligible accounts run locally.
    # Alpha must return the fault to the host. The next fresh launch must
    # reach beta in the same epoch without poisoning alpha's health.
    mkdir -p "$AFF_STUB/seats/gamma"
    echo '{}' > "$AFF_STUB/seats/gamma/.session-managed.json"
    printf 'tok-gamma\n' > "$AFF_POOL/gamma.token"
    printf 'gamma|exhausted\n' >> "$AFF_POOL/.ranking"
    printf '0' > "$AFF_POOL/.rotation_cursor"
    ln -s "$SCRIPTS_DIR" "$AFF_WS/.loom/scripts"
    echo '{"runtimes":{"containment":{"enabled":false}}}' > "$AFF_WS/.loom/config.json"
    : > "$AFF_STUB/attempts"
    run_mixed_host() {
        env -i HOME="$AFF_STUB" TMPDIR="${TMPDIR:-/tmp}" PATH="$AFF_STUB:$PATH" \
            LOOM_CLAUDE_SEAT_ROOT="$AFF_STUB/seats" LOOM_SHARED_TOKENS_DIR="$AFF_POOL" \
            LOOM_WORKSPACE="$AFF_WS" LOOM_DAEMON_BIN="$selector" LOOM_DAEMON_SELF_BIN="$selector" \
            LOOM_REPO_AFFINITY_SLUG=a/c LOOM_TOKEN_ACTIVE_WINDOW_ROTATE_SECS=4000000000 \
            LOOM_TOKEN_ACTIVE_WINDOW_SIZE=4 LOOM_TOKEN_SPREAD_TOP_N=0 LOOM_RUNTIME=claude \
            LOOM_SWEEP_INFLIGHT_SWEEPS=1 LOOM_SWEEP_CPU_QUOTA=0 LOOM_STARTUP_MONITOR_WINDOW=1 \
            LOOM_MAX_RETRIES=1 LOOM_SESSION_LIMIT_BACKOFF=0 LOOM_SHEPHERD_TASK_ID=test-mixed-host \
            ATTEMPTS="$AFF_STUB/attempts" FREE_ACCOUNT=beta \
            "$SCRIPTS_DIR/spawn-claude.sh" --use-wrapper -p "ping" >"$AFF_STUB/output" 2>&1
    }
    first_status=0
    run_mixed_host || first_status=$?
    assert_eq "1" "$first_status" "a mixed host returns the capacity fault to dispatch"
    assert_eq "alpha" "$(cat "$AFF_STUB/attempts")" "the wrapper cannot switch seats itself"
    second_status=0
    run_mixed_host || second_status=$?
    assert_eq "alpha,beta" "$(paste -sd, "$AFF_STUB/attempts")" "the next dispatch advances to beta"
    assert_eq "0" "$second_status" "beta succeeds without waiting for the epoch to change"
    assert_eq "" "$(cat "$AFF_POOL/.bad_tokens" 2>/dev/null || true)" "capacity leaves both accounts healthy"

    # Uniform `.token` file eligibility across symlink-to-regular (`alpha.token`
    # pointing outside the pool/repo), regular (`beta.token`), writerless FIFO
    # (`z.token`), and symlink-to-FIFO (`z_link.token`): neither FIFO blocks,
    # and once `alpha` is drawn, `--pin-account alpha`, `tokens current-name`,
    # and unnamed wrapper session-limit retry (`alpha -> beta`) all succeed.
    rm -rf "$AFF_STUB/seats" "$AFF_POOL/gamma.token"
    mkdir -p "$AFF_STUB/external-secrets"
    printf 'tok-alpha\n' > "$AFF_STUB/external-secrets/alpha-cred"
    rm -f "$AFF_POOL/alpha.token"
    ln -s "$AFF_STUB/external-secrets/alpha-cred" "$AFF_POOL/alpha.token"
    mkfifo "$AFF_POOL/z.token"
    ln -s "$AFF_POOL/z.token" "$AFF_POOL/z_link.token"
    printf 'alpha|available\nbeta|available\nz|available\nz_link|available\n' > "$AFF_POOL/.ranking"

    drawn_json="$(LOOM_SHARED_TOKENS_DIR="$AFF_POOL" LOOM_CLAUDE_SEAT_ROOT="" \
        LOOM_REPO_AFFINITY_SLUG=a/c LOOM_TOKEN_ACTIVE_WINDOW_SIZE=4 \
        LOOM_TOKEN_ACTIVE_WINDOW_ROTATE_SECS=4000000000 \
        "$selector" tokens select --workspace "$AFF_WS")"
    assert_contains '"name":"alpha"' "$drawn_json" \
        "fresh ranked draw selects symlinked regular alpha.token without hanging on FIFOs"
    assert_contains '"mode":"ranked"' "$drawn_json" \
        "fresh ranked draw reports ranked mode for symlinked regular alpha.token"

    pin_status=0
    pinned_json="$(LOOM_SHARED_TOKENS_DIR="$AFF_POOL" \
        "$selector" tokens select --workspace "$AFF_WS" --pin-account alpha)" || pin_status=$?
    assert_eq "0" "$pin_status" "--pin-account alpha succeeds for symlinked regular alpha.token"
    assert_contains '"name":"alpha"' "$pinned_json" \
        "--pin-account alpha resolves symlinked alpha.token"
    assert_contains '"mode":"pinned"' "$pinned_json" \
        "--pin-account alpha reports pinned mode for symlinked alpha.token"

    current_name="$(LOOM_SHARED_TOKENS_DIR="$AFF_POOL" CLAUDE_CODE_OAUTH_TOKEN="tok-alpha" \
        "$selector" tokens current-name --workspace "$AFF_WS")"
    assert_eq "alpha" "$current_name" \
        "tokens current-name resolves symlinked regular alpha.token without blocking on FIFOs"

    run_wrapper beta 4 1 "" 1
    assert_eq "0" "$wrapper_status" \
        "unnamed wrapper retry succeeds across symlinked alpha.token -> regular beta.token"
    assert_eq "alpha,beta" "$attempts" \
        "unnamed wrapper retry identifies symlinked alpha.token and rotates to beta"
    rm -f "$AFF_POOL/z_link.token" "$AFF_POOL/z.token"
fi
assert_not_contains "MARK_BAD" "$(cat "$AFF_ROLE_LOG")" \
    "a concurrent-session limit never calls tokens mark-bad"

# ============================================================
# Summary
# ============================================================

echo ""
echo "==================================="
echo "Tests run:    $TESTS_RUN"
echo -e "Tests passed: ${GREEN}$TESTS_PASSED${NC}"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "Tests failed: ${RED}$TESTS_FAILED${NC}"
    exit 1
fi
echo "All tests passed."
