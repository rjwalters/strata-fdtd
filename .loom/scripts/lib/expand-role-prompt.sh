#!/usr/bin/env bash
# expand-role-prompt.sh — Shared `/loom:<role> [args]` expander and capability-tier
# prompt profile resolver (`LOOM_PROMPT_PROFILE=stock|slim-tools|minimal|freehand|auto`
# or `.loom/config.json` `runtimes.promptProfile` / `runtimes.rolePromptProfiles.<role>`;
# unset everywhere means `auto`, which only changes a `/loom:<role>` launch whose role
# has a minimal contract — every other launch keeps `stock`, #17713)
# across shell-based runtime adapters (`spawn-claude.sh`, `spawn-codex.sh`,
# `spawn-freehand.sh`, `spawn-generic.sh`; issues #17331 / #17339).
#
# requires-daemon: expand-prompt optional   #17339 — native Rust prompt-profile resolver & expander; degrades cleanly to pure shell/python fallback when binary is absent or predates `expand-prompt`.

_LOOM_EXPAND_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_LOOM_EXPAND_PROMPT_BIN_STATE=""
_LOOM_EXPAND_PROMPT_BIN_PATH=""

# Resolve and cache a `loom-daemon` binary supporting `expand-prompt` (if available).
_loom_expand_prompt_bin() {
    local repo_root="${1:-.}"
    # Do not cache across caller overrides of LOOM_DAEMON_SELF_BIN / LOOM_DAEMON_BIN in test suites.
    local pin_key="${LOOM_DAEMON_SELF_BIN:-}|${LOOM_DAEMON_BIN:-}"
    if [[ "$_LOOM_EXPAND_PROMPT_BIN_STATE" == "checked:$pin_key" ]]; then
        [[ -n "$_LOOM_EXPAND_PROMPT_BIN_PATH" ]] || return 1
        printf '%s' "$_LOOM_EXPAND_PROMPT_BIN_PATH"
        return 0
    fi
    _LOOM_EXPAND_PROMPT_BIN_STATE="checked:$pin_key"
    _LOOM_EXPAND_PROMPT_BIN_PATH=""

    local cand=""
    if [[ -n "${LOOM_DAEMON_SELF_BIN:-}" && -x "${LOOM_DAEMON_SELF_BIN}" ]]; then
        cand="$LOOM_DAEMON_SELF_BIN"
    elif [[ -n "${LOOM_DAEMON_BIN:-}" ]]; then
        [[ -x "$LOOM_DAEMON_BIN" ]] && cand="$LOOM_DAEMON_BIN"
    else
        if ! declare -F loom_locate_daemon_bin >/dev/null 2>&1 && [[ -f "$_LOOM_EXPAND_LIB_DIR/locate-daemon-bin.sh" ]]; then
            # shellcheck source=locate-daemon-bin.sh
            source "$_LOOM_EXPAND_LIB_DIR/locate-daemon-bin.sh" 2>/dev/null || true
        fi
        if declare -F loom_locate_daemon_bin >/dev/null 2>&1; then
            cand="$(loom_locate_daemon_bin "$repo_root" 2>/dev/null || true)"
        fi
    fi

    if [[ -n "$cand" && -x "$cand" ]] && "$cand" expand-prompt --help >/dev/null 2>&1; then
        _LOOM_EXPAND_PROMPT_BIN_PATH="$cand"
        printf '%s' "$cand"
        return 0
    fi
    return 1
}

# Canonicalize a raw role token (matching `loom-daemon/src/runtime_admission`).
loom_canonical_role_name() {
    local role
    role="$(printf '%s' "${1:-}" | tr '[:upper:]_' '[:lower:]-')"
    case "$role" in
        issue-curator) printf 'curator' ;;
        code-review-specialist|ratification-ee|ratification-market) printf 'judge' ;;
        development-worker) printf 'builder' ;;
        pr-fixer) printf 'doctor' ;;
        *) printf '%s' "$role" ;;
    esac
}

# Extract raw role name from a `/loom:<role> [args]` prompt string (or empty if not a role invocation).
loom_extract_prompt_role() {
    local prompt="${1:-}"
    if [[ "$prompt" != /loom:* ]]; then
        return 0
    fi
    local rest="${prompt#/loom:}"
    printf '%s' "${rest%%[[:space:]]*}"
}

# Resolve requested prompt profile with precedence:
#   1. Explicit non-empty `LOOM_PROMPT_PROFILE` env var
#   2. `runtimes.rolePromptProfiles.<canonical_role>` in merged Loom config tiers
#   3. `runtimes.promptProfile` in merged Loom config tiers
#   4. `"auto"` (default; zero jq fork when no config mentions promptProfile). Whether
#      `auto` changes a launch is `loom_resolve_effective_prompt_profile`'s decision.
loom_read_configured_prompt_profile() {
    local repo_root="${1:-.}"
    local raw_role="${2:-${LOOM_ROLE:-}}"

    if [[ -n "${LOOM_PROMPT_PROFILE:-}" ]]; then
        printf '%s' "$LOOM_PROMPT_PROFILE"
        return 0
    fi

    local has_key=false
    local tier_file
    for tier_file in \
        "${LOOM_CONFIG_DEFAULTS_FILE:-${HOME:+$HOME/.local/share/loom/config/defaults.json}}" \
        "$repo_root/.loom/config.json" \
        "$repo_root/.loom-project/project.json" \
        "$repo_root/.loom-local/fleet-repo.json" \
        "$repo_root/.loom-local/local.json"; do
        if [[ -n "$tier_file" && -f "$tier_file" ]] && grep -q 'promptProfile\|rolePromptProfiles' "$tier_file" 2>/dev/null; then
            has_key=true
            break
        fi
    done

    if [[ "$has_key" == "false" ]]; then
        printf 'auto'
        return 0
    fi

    local dbin=""
    if dbin="$(_loom_expand_prompt_bin "$repo_root")"; then
        local out=""
        if out="$(LOOM_PROMPT_PROFILE="" "$dbin" expand-prompt --workspace="$repo_root" resolve --configured-only ${raw_role:+--role="$raw_role"} 2>/dev/null)" && [[ -n "$out" ]]; then
            printf '%s' "$out"
            return 0
        fi
    fi

    if ! declare -F loom_config_get >/dev/null 2>&1 && [[ -f "$_LOOM_EXPAND_LIB_DIR/config-resolver.sh" ]]; then
        # shellcheck source=config-resolver.sh
        source "$_LOOM_EXPAND_LIB_DIR/config-resolver.sh"
    fi

    if declare -F loom_config_get >/dev/null 2>&1; then
        local canon val=""
        if [[ -n "$raw_role" ]]; then
            canon="$(loom_canonical_role_name "$raw_role")"
            val="$(loom_config_get "$repo_root" "runtimes.rolePromptProfiles.$canon" "")"
        fi
        if [[ -z "$val" ]]; then
            val="$(loom_config_get "$repo_root" "runtimes.promptProfile" "")"
        fi
        if [[ -n "$val" ]]; then
            printf '%s' "$val"
            return 0
        fi
    fi

    printf 'auto'
}

# Whether `$2` is a `/loom:<role>` launch whose role has a minimal contract under
# `$1` (matching `loom-daemon`'s `has_minimal_contract`). `auto` applies only to
# these (#17713): no prompt, a free-form prompt, `/loom:sweep*` and a role without a
# contract all keep `stock`.
loom_prompt_has_minimal_contract() {
    local repo_root="${1:-${LOOM_WORKSPACE:-.}}"
    local role
    role="$(loom_extract_prompt_role "${2:-}")"
    [[ -n "$role" ]] || return 1
    role="$(loom_canonical_role_name "$role")"
    case "$role" in sweep*) return 1 ;; esac
    local candidate
    for candidate in \
        "$repo_root/.loom-project/roles/minimal/$role.md" \
        "$repo_root/.loom-project/roles-minimal/$role.md" \
        "$repo_root/.loom/roles/minimal/$role.md" \
        "$repo_root/.loom/roles-minimal/$role.md" \
        "$repo_root/defaults/roles/minimal/$role.md" \
        "$repo_root/defaults/roles-minimal/$role.md"; do
        [[ -f "$candidate" ]] && return 0
    done
    return 1
}

# Classify a model id/alias into "frontier" or "executor" based on paired
# empirical tier-reversal evidence (arXiv:2612.02442 & docs/research/scaffolding-ablation-2026-12.md).
loom_classify_model_tier() {
    local m
    m="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
    case "$m" in
        *opus*|*fable*|*astra*)
            printf 'frontier'
            ;;
        *sonnet*|*haiku*|*sol*|*flash*|*neon*|*glm*)
            printf 'executor'
            ;;
        *)
            # Default unspecified model (e.g. Claude default Opus or Codex default Astra) to frontier
            printf 'frontier'
            ;;
    esac
}

# Resolve effective profile (`stock`, `slim-tools`, `minimal`, or `freehand`) from requested
# profile (`$1`), runtime (`$2`), model (`$3`), prompt (`$4`), and the workspace root that
# holds the role contracts (`$5`, default `$LOOM_WORKSPACE`).
# Note: `/loom:sweep*` orchestrator invocations stay out of `--disable-slash-commands`
# and `Bash`-only `freehand` mode because `/loom:sweep` spawns `Task` subagents.
# Note: `auto` is `stock` unless `$4` is a `/loom:<role>` launch whose role has a minimal
# contract under `$5` (#17713), so it never strips tools from a launch it cannot shorten.
loom_resolve_effective_prompt_profile() {
    local requested="${1:-${LOOM_PROMPT_PROFILE:-auto}}"
    local runtime="${2:-claude}"
    local model="${3:-}"
    local prompt="${4:-}"
    local repo_root="${5:-${LOOM_WORKSPACE:-.}}"

    requested="$(printf '%s' "$requested" | tr '[:upper:]_' '[:lower:]-')"
    local prompt_lower
    prompt_lower="$(printf '%s' "$prompt" | tr '[:upper:]' '[:lower:]')"
    if [[ "$prompt_lower" == /loom:sweep* ]]; then
        printf 'stock'
        return 0
    fi
    # Decided here, ahead of any daemon delegation, so an older `loom-daemon` cannot
    # strip tools from a launch `auto` has no contract for.
    if [[ "$requested" == "auto" ]] && ! loom_prompt_has_minimal_contract "$repo_root" "$prompt"; then
        printf 'stock'
        return 0
    fi
    local dbin=""
    if dbin="$(_loom_expand_prompt_bin "${LOOM_WORKSPACE:-.}")"; then
        local out=""
        if out="$("$dbin" expand-prompt ${5:+--workspace="$5"} resolve --requested="$requested" --runtime="$runtime" ${model:+--model="$model"} ${prompt:+--prompt="$prompt"} 2>/dev/null)" && [[ -n "$out" ]]; then
            printf '%s' "$out"
            return 0
        fi
    fi
    if [[ "$requested" != "" && "$requested" != "stock" && "$requested" != "default" ]] && ! command -v python3 >/dev/null 2>&1; then
        echo "[expand-role-prompt] warning: python3 not found on PATH; degrading promptProfile='$requested' to 'stock'" >&2
        printf 'stock'
        return 0
    fi

    case "$requested" in
        ""|stock|default)
            printf 'stock'
            ;;
        slim-tools|slim-tools-only)
            if [[ "$runtime" == "claude" ]]; then
                printf 'slim-tools'
            else
                printf 'stock'
            fi
            ;;
        minimal)
            printf 'minimal'
            ;;
        freehand)
            if [[ "$runtime" == "claude" || "$runtime" == "freehand" ]]; then
                printf 'freehand'
            else
                printf 'minimal'
            fi
            ;;
        auto)
            local tier
            tier="$(loom_classify_model_tier "$model")"
            if [[ "$tier" == "frontier" && ( "$runtime" == "claude" || "$runtime" == "freehand" ) ]]; then
                printf 'freehand'
            else
                printf 'minimal'
            fi
            ;;
        *)
            printf 'stock'
            ;;
    esac
}

# Emit the 1-line truthful wall-clock time-budget header when LOOM_STEP_TIMEOUT_SECS > 0 (#17334).
loom_format_time_budget_header() {
    local t_raw="${LOOM_STEP_TIMEOUT_SECS:-}"
    local s_raw="${LOOM_STEP_STARTED_UTC:-}"
    local d_raw="${LOOM_STEP_DEADLINE_UTC:-}"
    t_raw="${t_raw#"${t_raw%%[![:space:]]*}"}"
    t_raw="${t_raw%"${t_raw##*[![:space:]]}"}"
    [[ "$t_raw" =~ ^[0-9]+$ ]] || return 0
    (( 10#$t_raw > 0 )) || return 0
    local secs=$(( 10#$t_raw ))
    if [[ -n "$s_raw" && -n "$d_raw" ]]; then
        printf 'Time budget: %ds hard timeout (started %s, deadline %s). Pace exploration and verification to finish cleanly before the deadline.' "$secs" "$s_raw" "$d_raw"
    elif [[ -n "$d_raw" ]]; then
        printf 'Time budget: %ds hard timeout (deadline %s). Pace exploration and verification to finish cleanly before the deadline.' "$secs" "$d_raw"
    else
        printf 'Time budget: %ds hard timeout. Pace exploration and verification to finish cleanly before the deadline.' "$secs"
    fi
}

loom_expand_role_prompt() {
    local prompt="$1"
    local repo_root="$2"
    local profile
    profile="$(printf '%s' "${3:-${LOOM_PROMPT_PROFILE:-auto}}" | tr '[:upper:]_' '[:lower:]-')"

    local prompt_lower
    prompt_lower="$(printf '%s' "$prompt" | tr '[:upper:]' '[:lower:]')"
    if [[ "$prompt" != /loom:* || "$prompt_lower" == /loom:sweep* ]]; then
        printf '%s' "$prompt"
        return 0
    fi
    # `auto` only swaps in a contract the role has. Without one it is `stock`,
    # time-budget header included (#17713). Decided here, ahead of any daemon
    # delegation, so an older `loom-daemon` cannot add the header.
    if [[ "$profile" == "auto" ]] && ! loom_prompt_has_minimal_contract "$repo_root" "$prompt"; then
        profile="stock"
    fi

    local dbin=""
    if dbin="$(_loom_expand_prompt_bin "$repo_root")"; then
        local out=""
        if out="$("$dbin" expand-prompt --workspace="$repo_root" expand --profile="$profile" --prompt="$prompt" 2>/dev/null)"; then
            printf '%s' "$out"
            return 0
        fi
    fi

    if ! command -v python3 >/dev/null 2>&1; then
        echo "[expand-role-prompt] warning: python3 not found on PATH; returning unexpanded stock prompt" >&2
        printf '%s' "$prompt"
        return 0
    fi

    local rest="${prompt#/loom:}"
    local raw_role="${rest%%[[:space:]]*}"
    local args=""
    if [[ "$rest" == *[[:space:]]* ]]; then
        args="${rest#*[[:space:]]}"
        args="${args#"${args%%[![:space:]]*}"}"
        args="${args%"${args##*[![:space:]]}"}"
    fi

    local role
    role="$(loom_canonical_role_name "$raw_role")"

    local candidate=""
    if [[ "$profile" == "minimal" || "$profile" == "freehand" || "$profile" == "auto" ]]; then
        for p in \
            "$repo_root/.loom-project/roles/minimal/$role.md" \
            "$repo_root/.loom-project/roles-minimal/$role.md" \
            "$repo_root/.loom/roles/minimal/$role.md" \
            "$repo_root/.loom/roles-minimal/$role.md" \
            "$repo_root/defaults/roles/minimal/$role.md" \
            "$repo_root/defaults/roles-minimal/$role.md"; do
            if [[ -f "$p" ]]; then
                candidate="$p"
                break
            fi
        done
    fi

    if [[ -z "$candidate" ]]; then
        for p in \
            "$repo_root/.loom-project/roles/$role.md" \
            "$repo_root/.loom/roles/$role.md" \
            "$repo_root/defaults/roles/$role.md"; do
            if [[ -f "$p" ]]; then
                candidate="$p"
                break
            fi
        done
    fi

    if [[ -z "$candidate" ]]; then
        printf '%s' "$prompt"
        return 0
    fi

    # Wrap with the exact invocation statement (`worker_spawn/prompt.rs` #11863)
    # so `orphan_process_reaper.rs` (`cmdline.contains("/loom:")`) and
    # `live_claim.rs` continue recognizing live processes by argv.
    python3 - "$candidate" "$raw_role" "$args" "$profile" <<'PY'
import os, pathlib, sys
cand, raw_role, args, profile = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
if not args:
    inv = f"This session was invoked as `/loom:{raw_role}`, with no argument."
else:
    inv = f"This session was invoked as `/loom:{raw_role} {args}`, with the argument `{args}`."
budget_line = ""
if profile not in ("", "stock", "default"):
    t_raw = (os.environ.get("LOOM_STEP_TIMEOUT_SECS") or "").strip()
    if t_raw.isdigit() and int(t_raw) > 0:
        s_raw = (os.environ.get("LOOM_STEP_STARTED_UTC") or "").strip()
        d_raw = (os.environ.get("LOOM_STEP_DEADLINE_UTC") or "").strip()
        if s_raw and d_raw:
            budget_line = f"\nTime budget: {int(t_raw)}s hard timeout (started {s_raw}, deadline {d_raw}). Pace exploration and verification to finish cleanly before the deadline."
        elif d_raw:
            budget_line = f"\nTime budget: {int(t_raw)}s hard timeout (deadline {d_raw}). Pace exploration and verification to finish cleanly before the deadline."
        else:
            budget_line = f"\nTime budget: {int(t_raw)}s hard timeout. Pace exploration and verification to finish cleanly before the deadline."
body = pathlib.Path(cand).read_text(encoding="utf-8").replace("$ARGUMENTS", args).rstrip("\n")
print(f"{inv}{budget_line}\n\n{body}\n\n{inv}", end="")
PY
}
