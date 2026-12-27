#!/usr/bin/env bash
# Headless execution stage of spawn-codex.sh. On bare metal the launcher
# runs this stage inside the step's scope. The CLI, capture writer, resume
# watcher and post-exit readers all inherit the same memory budget.
# "$@" is the prepared invocation (including its sandbox or session transport).
set -euo pipefail

_lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    # A scoped launch crosses an exec boundary. Keep the adapter's private
    # settings out of the CLI environment, including in nested launches.
    export -n _stderr_file _reply_format _capture_id _capture_bin _cli_start_marker
    export -n CODEX_SESSION_EXEC CODEX_SESSION_CONTAINER CODEX_PROFILE_NAME SANDBOX_MODE
    export -n EFFECTIVE_MODEL CODEX_DROP_PINNED_MODEL CODEX_DROPPED_MODEL APPLIED_EFFORT APPLIED_TIER
    # shellcheck source=./locate-daemon-bin.sh
    source "$_lib_dir/locate-daemon-bin.sh"
    log_info() { printf '\033[0;34m[%s]\033[0m %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >&2; }
    log_warn() { printf '\033[1;33m[%s] WARN\033[0m %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >&2; }
fi

# Live session-id capture (#10830): a roll needs the id while the session is
# still running, not after it exits. `loom-daemon agent-resume capture-codex`
# watches the capture below and writes LOOM_RESUME_HANDLE_FILE as soon as the
# `session id:` line lands; it ends with this script ($$). It can outlive this
# script by one poll, so nothing it leaves running may hold a private account's
# lease (LOOM_PRIVATE_LEASE_FD), or the next dispatch on that account is refused:
#   * `exec`, so the backgrounded subshell BECOMES the watcher. Without it bash
#     keeps that subshell waiting on the watcher, and the subshell holds the
#     lease whatever the watcher's own redirections say.
#   * The watcher closes the descriptor LOOM_PRIVATE_LEASE_FD names as its first
#     act. Do not add `N>&-` here instead: on an `exec`, bash 3.2 keeps a saved
#     copy of the descriptor open in the new process.
# The handle path is consumed once the watcher is forked, so it is unset on the
# same line: a nested spawn's watcher would overwrite this session's handle.
[[ -z "${LOOM_RESUME_HANDLE_FILE:-}" ]] || LOOM_CODEX_SANDBOX_MODE="${SANDBOX_MODE:-}" exec "$(loom_resolve_self_daemon_bin)" agent-resume capture-codex --stderr-file "$_stderr_file" --handle-file "$LOOM_RESUME_HANDLE_FILE" --watch-pid $$ --codex-home "${CODEX_HOME:-}" --account "${CODEX_PROFILE_NAME:-}" --container "${CODEX_SESSION_CONTAINER:-}" </dev/null >/dev/null 2>&1 & unset LOOM_RESUME_HANDLE_FILE

set +e
case "$_reply_format" in
    capture) echo "$_cli_start_marker stdout_capture=$_capture_id capture_lines=1" >&2 ;;
    text)    echo "$_cli_start_marker output_format=text completion_id=$_capture_id" >&2 ;;
    json)    echo "$_cli_start_marker output_format=json" >&2 ;;
    *)       echo "$_cli_start_marker" >&2 ;;
esac
if [[ "$CODEX_SESSION_EXEC" == "true" ]]; then
    # Wait for the host itself. It owns the stdout relay, heartbeats and the
    # worker cleanup acknowledgement, including when the caller stops reading.
    _session_cancelled=0
    trap '_wait_interrupted=true; _session_cancelled=143; : > "$_stderr_file.cancel"' TERM INT HUP
    LOOM_SESSION_STDERR_FILE="$_stderr_file" "$@" </dev/null &
    _session_pid=$!
    while true; do
        _wait_interrupted=false
        wait "$_session_pid"; _exit_code=$?
        [[ "$_wait_interrupted" == true ]] || break
    done
    [[ "$_session_cancelled" -eq 0 ]] || _exit_code="$_session_cancelled"
    trap - TERM INT HUP
elif [[ "$_reply_format" == capture ]]; then
    "$_capture_bin" session-exec capture-codex --id "$_capture_id" --monitor "$_stderr_file" \
        -- "$@" </dev/null
    _exit_code=$?
else
    # Send stderr straight to tee and pass the final reply through fd 3 to
    # the caller's original stdout. Preserve the CLI's own exit status.
    { "$@" </dev/null 2>&1 1>&3 3>&- | tee "$_stderr_file" >&2; } 3>&1
    _exit_code=${PIPESTATUS[0]}
fi
if [[ "$_exit_code" -eq 0 ]]; then
    if [[ "$_reply_format" == text ]]; then
        printf '\n# LOOM_CODEX_TEXT_END %s\n' "$_capture_id" >&2
    elif [[ "$_reply_format" == capture && "$CODEX_SESSION_EXEC" == true ]]; then
        printf '# LOOM_CODEX_STDOUT_END %s\n' "$_capture_id" >&2
    fi
fi
set -e

# --- Session / transcript / cost reporting (contract points 1, 2 and 4) ---
# `session id: <uuid>` is the transcript join key. The durable per-session JSONL
# is `$CODEX_HOME/sessions/<YYYY>/<MM>/<DD>/rollout-<ts>-<session-id>.jsonl`;
# resolve the concrete path when the session dir is reachable, and fall back to
# reporting just the id when it is not (e.g. `--ephemeral`, or ambient auth
# whose CODEX_HOME this script never set).
# The read is line-anchored: only a line that IS the banner (after leading
# whitespace) is a launch, the same rule as the daemon's
# `usage_source::codex_session_banner`. A banner quoted mid-line in a message
# block is data about a launch, not evidence of one.
_session_id="$(
    grep -aoE '^[[:space:]]*session id:[[:space:]]*[0-9a-fA-F-]{8,}' "$_stderr_file" 2>/dev/null \
    | head -1 | sed -E 's/^[[:space:]]*session id:[[:space:]]*//' || true
)"
if [[ -n "$_session_id" ]]; then
    log_info "spawn-codex: session=$_session_id"
    _sessions_root="${CODEX_HOME:-$HOME/.codex}/sessions"
    _transcript=""
    if [[ -d "$_sessions_root" ]]; then
        _transcript="$(
            find "$_sessions_root" -type f -name "*${_session_id}*.jsonl" 2>/dev/null \
            | head -1 || true
        )"
    fi
    if [[ -n "$_transcript" ]]; then
        log_info "spawn-codex: transcript=$_transcript"
    else
        log_info "spawn-codex: transcript=unresolved (session $_session_id; searched $_sessions_root)"
    fi
else
    log_info "spawn-codex: transcript=unresolved (no 'session id:' line in codex output)"
fi

# `tokens used` is followed by the count on the NEXT line. This is an aggregate
# per-session signal, not the per-turn usage the Claude transcript carries — the
# durable JSONL above is the higher-fidelity source once mapped (Phase 4).
_tokens_used="$(
    grep -aA1 '^tokens used' "$_stderr_file" 2>/dev/null \
    | tail -1 | tr -d ' ,' | grep -aE '^[0-9]+$' || true
)"
if [[ -n "$_tokens_used" ]]; then
    log_info "spawn-codex: tokens_used=$_tokens_used"
fi

# Stable, bounded terminal feedback for the daemon. The classifier remains the
# single source of truth; this adapter only packages its result with the
# provider/account attribution already selected for this child. Raw output is
# neither included in this record nor persisted by the health layer.
#
# v2 (#8277) adds `model=` so a class-scoped MODEL_CREDITS_EXHAUSTED mark
# (#8058 Phase 2, `class_cooldowns`) has a producer: `EFFECTIVE_MODEL` is the
# same value already threaded into token selection above, sanitized to the
# same charset `account=` uses, plus `@` for a suffixed ID — Loom's own
# `model@effort` rung grammar (#3702, the same suffix the #5028 check above
# strips with `${EFFECTIVE_MODEL%%@*}`) or a pinned `model@date`. Anything
# else, or no model at all, becomes the `none` sentinel, which the daemon
# parser treats identically to a v1 record with no model field (fail-safe:
# account-wide, never a fabricated class). The suffix is NOT stripped here:
# `tokens_pool::health::model_class_of` collapses it onto the bare model's
# class daemon-side (#8380), so the record stays a faithful report of what
# was actually pinned and classification keeps happening in exactly one place.
#
# The field reports the model that was ACTUALLY IN FLIGHT, which is not always
# `EFFECTIVE_MODEL`: the #5499 ChatGPT-plan guard above may set
# CODEX_DROP_PINNED_MODEL, in which case the `-m`/`--model` flag was stripped
# from the invocation and the account's own default model ran instead. Naming
# the dropped model in `model=` here would pin a class-scoped
# credit-exhaustion hold on a class that never ran — and, worse, leave the
# class that DID run selectable. We cannot know the account's default from
# here, so that case reports `none` and takes the account-wide path, which is
# the fail-safe direction #8058 requires. The dropped pin is NOT lost,
# though: #14121 emits it as `requested_model=` on a v3 record, so a
# configured-but-ignored model is visible in the record itself without
# reading the guard's WARN lines.
_classifier_lib="${_lib_dir}/classify-error.sh"
if [[ -f "$_classifier_lib" ]]; then
    # shellcheck source=./classify-error.sh
    source "$_classifier_lib"
    _classifier_input="$(tail -c 65536 "$_stderr_file" 2>/dev/null || true)"
    _terminal_category="$(classify_error "$_classifier_input" "$_exit_code" codex)"
    # #10003: an exit-0 session whose sandbox refused every shell command
    # did no work, so report SANDBOX_UNAVAILABLE rather than SUCCESS. The
    # rule is `loom-daemon codex-sandbox-noop`'s. Only its exit 0 plus a line
    # means a no-op, so an older binary keeps the shared classifier's verdict.
    # The exit code still passes through unchanged (the adapter contract).
    if [[ "$_exit_code" -eq 0 && "$_terminal_category" == "SUCCESS" ]] \
        && declare -F loom_resolve_self_daemon_bin >/dev/null \
        && _noop_detail="$("$(loom_resolve_self_daemon_bin)" codex-sandbox-noop "$_stderr_file" 2>/dev/null)" \
        && [[ -n "$_noop_detail" ]]; then
        _terminal_category="SANDBOX_UNAVAILABLE"
        log_warn "spawn-codex: exited 0 but the sandbox refused every shell command ($_noop_detail); reporting SANDBOX_UNAVAILABLE (#10003)"
        printf '# LOOM_RUNTIME_NOOP runtime=codex reason=sandbox-unavailable %s\n' "$_noop_detail" >&2
    fi
    _terminal_account="${LOOM_ACCOUNT_NAME:-${CODEX_PROFILE_NAME:-unknown}}"
    [[ "$_terminal_account" =~ ^[A-Za-z0-9._-]+$ ]] || _terminal_account="unknown"
    # `none` when nothing was pinned, when the #5499 guard stripped the pin
    # before exec (the account's own default ran and we cannot name it), or
    # when the value is not record-safe — all three fail safe to account-wide.
    _terminal_model="${EFFECTIVE_MODEL:-none}"
    [[ "${CODEX_DROP_PINNED_MODEL:-false}" != "true" && "$_terminal_model" =~ ^[A-Za-z0-9._@-]+$ ]] || _terminal_model="none"
    # #14121: a dropped pin is named in `requested_model=` on a v3 record (7
    # fields); without a drop the record stays v2 (6 fields), byte-for-byte
    # unchanged. `model=` stays `none` in both (the #8058 fail-safe above);
    # the daemon parser accepts both arities, and an older daemon fails
    # closed on v3 — degrading to "no health mutation", the same safe
    # direction this record already takes for a dropped pin.
    _terminal_version="v=2"
    _terminal_requested_field=""
    if [[ "${CODEX_DROP_PINNED_MODEL:-false}" == "true" \
        && "${CODEX_DROPPED_MODEL:-}" =~ ^[A-Za-z0-9._@-]+$ ]]; then
        _terminal_version="v=3"
        _terminal_requested_field=" requested_model=${CODEX_DROPPED_MODEL}"
    fi
    # #14141: the launch settings actually applied ride on a v4 record —
    # `effort=` and `tier=` (each `none` when unset), appended after
    # `model=`/`requested_model=`. A launch that applied NEITHER keeps the
    # v2/v3 record byte-for-byte, so the new fields only exist when there is
    # something to report; an older daemon fails closed on v4 (no health
    # mutation, the same safe direction as v3). Values that are not
    # record-safe report `none`.
    _terminal_effort="${APPLIED_EFFORT:-none}"
    [[ "$_terminal_effort" =~ ^[A-Za-z0-9._-]+$ ]] || _terminal_effort="none"
    _terminal_tier="${APPLIED_TIER:-none}"
    [[ "$_terminal_tier" =~ ^[A-Za-z0-9._-]+$ ]] || _terminal_tier="none"
    if [[ "$_terminal_effort" != "none" || "$_terminal_tier" != "none" ]]; then
        _terminal_version="v=4"
        _terminal_requested_field="${_terminal_requested_field} effort=${_terminal_effort} tier=${_terminal_tier}"
    fi
    case "$_terminal_category" in
        # MODEL_CREDITS_EXHAUSTED (#5687) is listed so the allowlist stays a
        # complete mirror of the classifier's category set. The `codex` table
        # emits no credit-exhaustion pattern of its own today, so this arm is
        # unreachable for provider=codex — but an allowlist that silently drops
        # a valid category is exactly how terminal feedback goes missing.
        SUCCESS|TOKEN_EXPIRED|TOKEN_EXHAUSTED|MODEL_CREDITS_EXHAUSTED|RECOVERABLE|TIMEOUT|FATAL|CWD_DELETED|MODEL_REFUSAL|SESSION_LIMIT|SANDBOX_UNAVAILABLE)
            printf '# LOOM_TERMINAL_RESULT %s provider=codex account=%s category=%s exit_code=%s model=%s%s\n' \
                "$_terminal_version" "$_terminal_account" "$_terminal_category" \
                "$_exit_code" "$_terminal_model" "$_terminal_requested_field" >&2
            ;;
        *)
            log_warn "spawn-codex: classifier returned an invalid category; terminal feedback omitted"
            ;;
    esac
fi

exit "$_exit_code"
