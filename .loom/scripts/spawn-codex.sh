#!/usr/bin/env bash
# spawn-codex.sh - Runtime adapter #2: the OpenAI Codex CLI worker runner.
#
# This is the Codex sibling of `spawn-claude.sh`, sitting behind the same
# `spawn-worker.sh` dispatch seam: `LOOM_RUNTIME=codex` (or `.loom/config.json`
# -> `runtimes.default = "codex"`) makes the dispatcher exec THIS script with
# every argument forwarded verbatim. It implements contract point 1 (Spawn) of
# `.loom/docs/runtime-adapters.md` against the Codex CLI's headless mode.
#
# Attribution: this adapter is a PORT of the Codex worker support built in the
# gpeyton/loom fork by Graham Peyton (fork PRs #15/#16/#20/#40), restructured to
# land behind upstream's runtime-adapter contract (epic #4167, Phase 2, issue
# #4468). It is a design port, not a cherry-pick: the auth chain is deliberately
# narrowed to `CODEX_HOME` profile passthrough (no provider-aware token pool —
# that is Phase 4), and the sandbox default is inverted from the fork's
# full-access posture (see "Sandbox mapping" below).
#
# Trust boundary: `defaults/docs/guardrail-parity-codex.md` is the required
# guardrail-parity document for this adapter (contract point 6). Read it before
# promoting Codex beyond tier-2 — Codex 0.146.0 DOES expose a `hooks.json`
# `pre_tool_use` event, but Loom does not wire into it yet (see gap 1 in that
# doc), so Loom's guard hooks do not fire for a Codex worker today.
#
# Production sandbox posture (issue #4478, decided 2026-07-31): read-only
# default, with Builder-role-only escalation to workspace-write (+
# LOOM_CODEX_NETWORK=1 for push access) — no fleet-wide danger-full-access.
# See guardrail-parity-codex.md § "Promotion gate" for the full decision and
# its relationship to the hooks/worktreeIsolation evidence gate above.
#
# ---------------------------------------------------------------------------
# Minimum supported Codex CLI version: 0.146.0
#
#   Every flag and config key below was verified against `codex exec --help` on
#   codex-cli 0.146.0 (2026-07-29). The Codex CLI surface churns between
#   releases; if a future Codex renames or removes any of these, bump this pin
#   and re-verify:
#     - `codex exec "<prompt>"`               non-interactive run
#     - `-m <model>` / `--model <model>`      model selection
#     - `-s <mode>` / `--sandbox <mode>`      read-only|workspace-write|danger-full-access
#     - `--skip-git-repo-check`               allow running outside a git repo
#     - `-c <key=value>`                      config override (TOML-parsed value)
#
#   Flags the fork's runner used that DO NOT EXIST on `codex exec` 0.146.0:
#     - `--full-auto`            (absent; `-s workspace-write` is the replacement)
#     - `-a/--ask-for-approval`  (top-level only; `codex exec` is always
#                                 non-interactive, so approvals never gate it)
#   `--dangerously-bypass-approvals-and-sandbox` still exists but this adapter
#   prefers `-s danger-full-access`, which is the same sandbox posture without
#   also waiving Codex's hook-trust prompt.
#
#   IMPORTANT — `-p` collision: on `codex exec`, `-p` means `--profile`, NOT
#   "prompt". Loom's runner-neutral convention is `-p "<prompt>"`, so this
#   script CONSUMES `-p`/`--prompt` and re-delivers the value as `codex exec`'s
#   positional PROMPT argument. `-p` is therefore never forwarded to codex. To
#   select a Codex config profile, pass the long form `--profile <name>`, which
#   passes through untouched.
# ---------------------------------------------------------------------------
#
# Live-CLI behaviors this adapter handles (observed on 0.146.0, issue #4468):
#
#   1. Stdin. `codex exec` reads stdin whenever stdin is not a TTY, printing
#      "Reading additional input from stdin..." and appending it as a `<stdin>`
#      block to the prompt. Under Loom dispatch stdin is a pipe nobody writes
#      to, so the child would block forever. This script ALWAYS redirects the
#      child's stdin from /dev/null — the prompt is delivered positionally, so
#      stdin has no job to do.
#   2. Git-repo trust check. `codex exec` refuses to run outside a git repo
#      ("Not inside a trusted directory and --skip-git-repo-check was not
#      specified.", exit 1). Worktree dispatch is fine (a worktree IS a git
#      dir), so `--skip-git-repo-check` is injected ONLY when the cwd is
#      genuinely not inside a work tree — never unconditionally, because the
#      check is a real guardrail for scratch-dir dispatch.
#   3. Stream split. `codex exec` writes ONLY the agent's final message to
#      stdout. Everything else — the banner (`model:`, `sandbox:`,
#      `session id: <uuid>`), the `user`/`codex` message blocks, and
#      `tokens used\n<N>` — goes to STDERR. (The issue's intel described these
#      as stdout; the live CLI disagrees, so this adapter reads them from
#      stderr.) To report the transcript join key without disturbing the
#      caller's stdout, the child's stderr is tee'd through a temp file while
#      stdout passes straight through untouched.
#   4. Transcript. The durable per-session JSONL lives at
#      `$CODEX_HOME/sessions/<YYYY>/<MM>/<DD>/rollout-<ts>-<session-id>.jsonl`.
#      The `session id:` banner line is the join key (contract point 2); this
#      script resolves and logs the concrete path when it can find it.
#
# Contract point 1 (Spawn) interface conformance:
#
#   | Facet                | Codex mapping                                      |
#   |----------------------|----------------------------------------------------|
#   | Args passthrough     | unknown args accumulate and are forwarded verbatim; |
#   |                      | `--` forwards the remainder                        |
#   | Prompt delivery      | `-p`/`--prompt` -> `codex exec "<prompt>"` positional |
#   | Model tier env       | `LOOM_MODEL` -> `-m <v>`; explicit `-m`/`--model` wins |
#   | Effort tier env      | `LOOM_EFFORT` -> `-c model_reasoning_effort=<v>`   |
#   |                      | (codex exec has no `--effort` flag)                |
#   | Missing-credential   | exit **78** (EX_CONFIG) when an EXPLICITLY requested |
#   |                      | Codex profile has no usable `auth.json`            |
#   | Runtime-missing      | exit **127** when `codex` is not on PATH (matches   |
#   |                      | spawn-claude.sh; 78 is reserved for config errors  |
#   |                      | and unknown-runtime dispatch)                      |
#   | Observability        | one `spawn-codex: model=<v>` line, one              |
#   |                      | `spawn-codex: sandbox=<mode> source=<where>` line, |
#   |                      | plus profile/session/transcript/tokens lines       |
#
# Auth (CODEX_HOME profile passthrough — NO token pool in this phase):
#   Precedence, highest first:
#     1. `LOOM_CODEX_HOME` — pins one profile directory explicitly.
#     2. A pre-set `CODEX_HOME` in the environment — honored verbatim.
#     3. `LOOM_CODEX_PROFILE` — a bare account name resolved under the profile
#        root (`LOOM_CODEX_PROFILE_ROOT`, default `~/.loom/codex-profiles`), so
#        `LOOM_CODEX_PROFILE=alice` -> `~/.loom/codex-profiles/alice`.
#     4. Ambient auth — nothing is set, and the Codex CLI resolves its own
#        default `~/.codex` login state (`codex login`).
#   Tiers 1-3 are an ASSIGNMENT, never a copy: the selected directory becomes
#   `CODEX_HOME` and Codex reads `$CODEX_HOME/auth.json` in place. Nothing under
#   `.loom/` ever holds a copy of `auth.json`.
#   An explicitly-requested profile (tiers 1-3) with no usable `auth.json`
#   (regular, non-empty, readable) exits **78** rather than silently degrading
#   to a different account — the contract's missing-credential facet. Tier 4 is
#   not a "request", so ambient auth never fails here; Codex reports its own
#   auth error (a `401 Unauthorized` stream error, classified TOKEN_EXPIRED).
#   Logging discipline: only ever the profile DIRECTORY NAME is logged — never
#   the full path's contents and never a byte of `auth.json`.
#
# Sandbox mapping (SAFETY-CRITICAL — read guardrail-parity-codex.md):
#   Codex's sandbox is the ONLY enforced guard for a Loom-spawned Codex worker
#   (Codex has no hook system, so `guard-destructive.sh` /
#   `guard-worktree-paths.sh` never run). This adapter therefore defaults to the
#   most restrictive mode and requires an explicit signal to widen it.
#   Precedence, highest first:
#     0. A session-container dispatch (see "Session-exec mode" below) runs
#        `-s danger-full-access` whatever was requested: bubblewrap cannot
#        start inside the container, and the operator ruled (2026-10-03,
#        issue #9979) that the hardened container is the boundary. The
#        requested mode is still logged. LOOM_CODEX_CONTAINER_SANDBOX=codex
#        opts back into the requested mode.
#     1. An explicit `-s`/`--sandbox` in the passthrough args.
#     2. `LOOM_CODEX_SANDBOX` (read-only|workspace-write|danger-full-access).
#     3. Loom's runner-neutral `--dangerously-skip-permissions` convention ->
#        `workspace-write` (writes confined to the workspace; NOT full access).
#     4. Default: `read-only`.
#   DELIBERATE DIVERGENCE FROM THE FORK: the fork maps skip-permissions to
#   `--dangerously-bypass-approvals-and-sandbox` (no sandbox at all), reasoning
#   that Claude already runs unattended with full tool access. Upstream declines
#   that mapping because Claude's unattended posture is backstopped by PreToolUse
#   guards that Codex cannot run — so "same flag, same posture" would be a
#   strictly weaker trust boundary, not parity. `workspace-write` is the closest
#   honest analogue of `guard-worktree-paths.sh`'s intent. Operators who want the
#   fork's posture opt in explicitly with
#   `LOOM_CODEX_SANDBOX=danger-full-access`.
#   Network: `workspace-write` blocks outbound network by default, so a Codex
#   worker cannot `git push` or call `gh`. `LOOM_CODEX_NETWORK=1` adds
#   `-c sandbox_workspace_write.network_access=true` (workspace-write only).
#
# Containment scope (issue #16272):
#   A bare-metal `codex` runs inside a transient `systemd-run --user --scope`
#   under loom-agents.slice (`loom-agent-<pid>-<rand>.scope`, MemoryMax +
#   OOMPolicy=continue) — the scope spawn-claude.sh has always run `claude`
#   in, built by the one shared helper `lib/agent-scope.sh` — so a run that
#   outgrows its memory dies inside its own cgroup instead of inside the
#   daemon's (#16270). Headless capture and its metadata readers share that
#   scope with the CLI. `LOOM_AGENT_SCOPE=0` turns it off. With no reachable
#   systemd --user manager (macOS, a bare SSH login) the launch falls back to
#   today's plain exec, with a warning. A session-container dispatch is not
#   wrapped: the hardened container is the boundary (#9979).
#
# Session-exec mode (issue #6926, Epic #6896 Phase 2):
#   A Codex profile ADOPTED by `loom-daemon accounts session start <name>`
#   (issue #6925) is owned exclusively by that account's long-lived
#   `loom-worker-session` container (ADR-0017 Decision 1's ownership rule) —
#   no ambient host-direct process, including a bare-metal `codex exec`, may
#   touch its CODEX_HOME volume once adopted. This adapter detects adoption
#   via the SAME on-disk sentinel `loom-daemon` writes
#   (`$CODEX_HOME/.session-managed.json`, `session_lifecycle.rs`'s
#   `SESSION_MARKER_FILE`) and, when present, dispatches headlessly with
#   `docker exec <container> codex exec ...` INSTEAD of running `codex`
#   bare-metal — never `tmux send-keys` (that TUI-driving path is
#   `session attach`'s alone, operator-only, per
#   `docker/session/README.md`'s "Two ways to interact"). The container name
#   follows the fixed `loom-codex-session-<name>` convention
#   `session_lifecycle::container_name` owns. A non-adopted profile (the
#   common case, and every bare-metal profile today) has no marker file, so
#   this mode never engages and dispatch stays byte-for-byte unchanged —
#   the regression-free default this issue's acceptance criteria require.
#
#   Gated by `LOOM_CODEX_SESSION_EXEC` (never a hardcoded default):
#     auto (default) — engage only when the marker file is present.
#     0               — force bare-metal even for an adopted profile (escape
#                        hatch).
#     1               — force session-exec even with no marker file (a test
#                        double, or a profile adopted by other tooling).
#   An adopted profile has NO interactive dispatch path here: this script
#   exits 78 rather than running an interactive `codex` against a
#   container-owned volume from the host. Use
#   `loom-daemon accounts session attach <name>` for interactive/re-auth
#   access instead. The session container must already be running (`session
#   start <name>`); an adopted-but-stopped container exits 78 naming the fix
#   rather than surfacing a raw `docker exec` error.
#
# Usage:
#   .loom/scripts/spawn-codex.sh -p "your prompt"
#   LOOM_RUNTIME=codex .loom/scripts/spawn-worker.sh -p "your prompt"
#   LOOM_CODEX_SANDBOX=workspace-write LOOM_CODEX_NETWORK=1 \
#       .loom/scripts/spawn-codex.sh -p "..." --dangerously-skip-permissions
#   .loom/scripts/spawn-codex.sh                 # interactive (bare `codex`)
#
# Env vars:
#   LOOM_MODEL           Model passed as `codex -m <value>`. Lowest priority: an
#                        explicit `-m`/`--model` in the passthrough args wins.
#                        When neither is set, NO model flag is emitted and the
#                        Codex CLI/profile default is preserved (Phase-2
#                        model-mapping minimalism — logical tier -> model ID
#                        resolution is epic #4167 Phase 4).
#   LOOM_CODEX_MODEL     Static per-adapter default model, used only when
#                        neither an explicit flag nor LOOM_MODEL is present.
#                        Unset by default (no `-m` emitted).
#   LOOM_CODEX_MODEL_CHECK  Set to 0 to disable the Claude-shaped-model refusal
#                        below (issue #5028). Default on (`1`).
#   LOOM_CODEX_AUTH_MODE_CHECK  Set to 0 to disable the ChatGPT-plan pinned-
#                        model guard below (issue #5499): on a ChatGPT-plan
#                        profile an explicitly pinned model is kept only when
#                        the account's own catalog (`codex debug models`)
#                        lists it (#14121); otherwise it is dropped with a
#                        warning rather than launched into a guaranteed 400.
#                        Default on (`1`).
#   LOOM_EFFORT          Reasoning effort, mapped to
#                        `-c model_reasoning_effort=<value>`. Skipped when an
#                        explicit `-c model_reasoning_effort=` override is
#                        already present in the passthrough args.
#   LOOM_SERVICE_TIER    Runtime-neutral speed tier (issue #14141), mapped to
#                        `-c service_tier=<id>` (the tier ids come from
#                        `codex debug models` -> `service_tiers[].id`).
#                        `fast` is shorthand for the catalog's `priority` id;
#                        `standard`/`default` emit nothing; any other value is
#                        passed through verbatim as a catalog id. Skipped when
#                        an explicit `-c service_tier=` is already present in
#                        the passthrough args. Empty = unset.
#   LOOM_CODEX_SANDBOX   read-only | workspace-write | danger-full-access.
#                        Overrides the skip-permissions mapping and the default.
#   LOOM_CODEX_NETWORK   When 1 and the effective sandbox is workspace-write,
#                        adds `-c sandbox_workspace_write.network_access=true`.
#   LOOM_CODEX_CONTAINER_SANDBOX  off (default) | codex. Session-container
#                        dispatch only: `off` runs Codex with its sandbox off
#                        because the hardened container is the boundary
#                        (issue #9979); `codex` keeps the requested sandbox
#                        (needs a userns-capable container profile).
#   LOOM_CODEX_SESSION_DOCKER  Docker binary used to read the session
#                        container's posture labels (test seam; default
#                        `docker`, and not consulted at all in
#                        LOOM_CODEX_NO_EXEC preview mode unless set).
#   LOOM_CODEX_HOME      Pins one CODEX_HOME profile directory (auth tier 1).
#   CODEX_HOME           Honored verbatim if pre-set (auth tier 2).
#   LOOM_CODEX_PROFILE   Bare profile/account name resolved under the profile
#                        root (auth tier 3).
#   LOOM_CODEX_PROFILE_ROOT  Profile root for LOOM_CODEX_PROFILE. Default
#                        `~/.loom/codex-profiles`.
#   LOOM_CODEX_SESSION_EXEC  auto (default) | 0 | 1 — session-exec mode gate
#                        (issue #6926). See "Session-exec mode" above.
#   LOOM_SPAWN_NO_EXPORT If set, skip ALL auth resolution (mirrors
#                        spawn-claude.sh) — the caller already prepared the env.
#   LOOM_WORKSPACE       Override repo-root detection (config lookups).
#   LOOM_CODEX_NO_CAPTURE  If set, `exec codex` directly instead of running it
#                        as a child with stderr tee'd. Preserves the pid but
#                        forfeits session-id / transcript / token reporting.
#   LOOM_CODEX_NO_EXEC   Test/CI hook: print the argv this script WOULD run
#                        (prefixed `spawn-codex would-exec:`) and exit 0. Never
#                        touches the real CLI. Does not change production
#                        behavior.
#   LOOM_SWEEP_NICENESS / LOOM_SWEEP_NICE / LOOM_SWEEP_TASKPOLICY_CLASS
#                        Scheduling priority, applied by this runner exactly the
#                        way spawn-claude.sh applies it (issue #4233 — priority
#                        is a per-runner policy, never the dispatcher's).
#   LOOM_ROLE            The acting role (builder/doctor/judge/... or their
#                        development-worker/pr-fixer/sweep-lifecycle aliases),
#                        used ONLY by the managed-hook mutable-role preflight
#                        below. `loom-daemon` sets this for every admitted
#                        dispatch (sweep child or role-runner tick, issue
#                        #4768); an UNSET or unrecognized value is treated as
#                        read-only, NOT fail-closed — see that preflight's
#                        comments for why this is deliberate today.

set -euo pipefail

# --- Logging helpers (match spawn-claude.sh / spawn-worker.sh convention) ---
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${BLUE}[$(date -u '+%Y-%m-%dT%H:%M:%SZ')]${NC} $*" >&2; }
log_warn() { echo -e "${YELLOW}[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] WARN${NC} $*" >&2; }
log_error() { echo -e "${RED}[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] ERROR${NC} $*" >&2; }

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${_SCRIPT_DIR}/lib/locate-daemon-bin.sh" ]]; then
    # shellcheck source=./lib/locate-daemon-bin.sh
    source "${_SCRIPT_DIR}/lib/locate-daemon-bin.sh"
fi
# The project-root resolver (lib/repo-root.sh, #16397), for _resolve_workspace's
# fallback below. Best-effort: with the lib absent that fallback is the cwd.
if [[ -f "${_SCRIPT_DIR}/lib/repo-root.sh" ]]; then
    # shellcheck source=./lib/repo-root.sh
    source "${_SCRIPT_DIR}/lib/repo-root.sh" 2>/dev/null || true
fi

# --- Repo root resolution (handles worktrees; mirrors spawn-claude.sh) ---
_resolve_workspace() {
    if [[ -n "${LOOM_WORKSPACE:-}" ]]; then
        printf '%s\n' "$LOOM_WORKSPACE"
        return
    fi

    local git_common_dir
    if git_common_dir="$(git rev-parse --git-common-dir 2>/dev/null)"; then
        if [[ ! "$git_common_dir" = /* ]]; then
            git_common_dir="$(cd "$git_common_dir" && pwd)"
        fi
        printf '%s\n' "$(dirname "$git_common_dir")"
        return
    fi

    # Not a git checkout: the project root from lib/repo-root.sh ($LOOM_PROJECT_ROOT,
    # else the cwd's git root), else the cwd — never this script's own location,
    # which in a linked install is the Loom payload (#16420).
    _find_repo_root 2>/dev/null || echo "$PWD"
}

WORKSPACE="$(_resolve_workspace)"

# --- Sweep/role-runner scheduling priority (issue #4233) ---
# Applied HERE, in the runner, not in spawn-worker.sh — the dispatcher only
# `exec`s, which preserves the pid, so a runner-level re-exec still covers every
# process the dispatch would otherwise have spawned, with no double-apply. Same
# `LOOM_SWEEP_NICED` sentinel and same precedence chain spawn-claude.sh uses
# (env > config > default 10); `LOOM_SWEEP_NICE=0` disables the mechanism.
if [[ -z "${LOOM_SWEEP_NICED:-}" && "${LOOM_SWEEP_NICE:-1}" != "0" ]]; then
    _sweep_niceness="${LOOM_SWEEP_NICENESS:-}"
    _sweep_taskpolicy_class="${LOOM_SWEEP_TASKPOLICY_CLASS:-}"
    _sweep_config_lib="${_SCRIPT_DIR}/lib/config-resolver.sh"
    if [[ ( -z "$_sweep_niceness" || -z "$_sweep_taskpolicy_class" ) \
          && -f "$_sweep_config_lib" ]]; then
        # shellcheck source=./lib/config-resolver.sh
        source "$_sweep_config_lib"
        [[ -z "$_sweep_niceness" ]] \
            && _sweep_niceness="$(loom_config_get "$WORKSPACE" "autonomous.spawnNiceness" "")"
        [[ -z "$_sweep_taskpolicy_class" ]] \
            && _sweep_taskpolicy_class="$(loom_config_get "$WORKSPACE" "autonomous.spawnTaskpolicyClass" "")"
    fi
    : "${_sweep_niceness:=10}"

    if [[ -n "$_sweep_taskpolicy_class" ]] && command -v taskpolicy >/dev/null 2>&1; then
        if taskpolicy -c "$_sweep_taskpolicy_class" -p $$ >/dev/null 2>&1; then
            log_info "spawn-codex: applied taskpolicy -c $_sweep_taskpolicy_class (issue #4233)"
        else
            log_warn "spawn-codex: taskpolicy -c $_sweep_taskpolicy_class failed (non-fatal, continuing at default policy class)"
        fi
    fi

    if [[ "$_sweep_niceness" != "0" ]] && command -v nice >/dev/null 2>&1; then
        export LOOM_SWEEP_NICED=1
        log_info "spawn-codex: re-exec at nice -n $_sweep_niceness (issue #4233; LOOM_SWEEP_NICE=0 to disable)"
        exec nice -n "$_sweep_niceness" "$0" "$@"
    fi
fi

# --- Daemon self-claim marker visibility (mirrors spawn-claude.sh) ---
log_info "spawn-codex: LOOM_SWEEP_CLAIM_OWNED=${LOOM_SWEEP_CLAIM_OWNED:-unset}"

# --- Argument parsing ---
# Buckets:
#   PROMPT            prompt text extracted from -p/--prompt (exec mode)
#   PASSTHROUGH_ARGS  everything else, forwarded to codex verbatim
PROMPT=""
HAS_PROMPT=false
SKIP_PERMISSIONS=false
HAS_MODEL_ARG=false
EXPLICIT_MODEL=""
HAS_SANDBOX_ARG=false
EXPLICIT_SANDBOX=""
HAS_EFFORT_OVERRIDE=false
# #14141: an explicit `-c service_tier=` wins over LOOM_SERVICE_TIER; the
# explicit effort/tier VALUES are kept so the terminal record can name them.
HAS_TIER_OVERRIDE=false
EXPLICIT_EFFORT_VALUE=""
EXPLICIT_TIER_VALUE=""
GENERIC_EFFORT=""
HAS_SKIP_GIT_CHECK_ARG=false
PASSTHROUGH_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--prompt)
            if [[ $# -lt 2 ]]; then
                log_error "$1 requires a value"
                exit 78  # EX_CONFIG
            fi
            PROMPT="$2"
            HAS_PROMPT=true
            shift 2
            ;;
        -p=*|--prompt=*)
            PROMPT="${1#*=}"
            HAS_PROMPT=true
            shift
            ;;
        --dangerously-skip-permissions)
            # Loom's runner-neutral skip-permissions convention. Consumed here
            # (codex does not understand this Claude-specific flag) and mapped
            # to a Codex sandbox mode below.
            SKIP_PERMISSIONS=true
            shift
            ;;
        --effort)
            if [[ $# -lt 2 ]]; then
                log_error "$1 requires a value"
                exit 78
            fi
            GENERIC_EFFORT="$2"
            shift 2
            ;;
        --effort=*)
            GENERIC_EFFORT="${1#--effort=}"
            shift
            ;;
        --use-wrapper)
            # Generic daemon retry convention. Codex already owns retry
            # behavior; consume the convention instead of forwarding it.
            shift
            ;;
        -m|--model)
            if [[ $# -lt 2 ]]; then
                log_error "$1 requires a value"
                exit 78  # EX_CONFIG
            fi
            HAS_MODEL_ARG=true
            EXPLICIT_MODEL="$2"
            PASSTHROUGH_ARGS+=("$1" "$2")
            shift 2
            ;;
        -m=*|--model=*)
            HAS_MODEL_ARG=true
            EXPLICIT_MODEL="${1#*=}"
            PASSTHROUGH_ARGS+=("$1")
            shift
            ;;
        -s|--sandbox)
            if [[ $# -lt 2 ]]; then
                log_error "$1 requires a value"
                exit 78  # EX_CONFIG
            fi
            HAS_SANDBOX_ARG=true
            EXPLICIT_SANDBOX="$2"
            # Held aside, not forwarded yet: a session-container dispatch
            # replaces it (issue #9979, see "Session container boundary").
            SANDBOX_ARGS=("$1" "$2")
            shift 2
            ;;
        -s=*|--sandbox=*)
            HAS_SANDBOX_ARG=true
            EXPLICIT_SANDBOX="${1#*=}"
            SANDBOX_ARGS=("$1")
            shift
            ;;
        --dangerously-bypass-approvals-and-sandbox)
            # Codex's own no-sandbox flag. Treated as an explicit sandbox
            # decision so this script never ALSO injects `-s <mode>` (which
            # Codex would reject as conflicting).
            HAS_SANDBOX_ARG=true
            EXPLICIT_SANDBOX="danger-full-access"
            SANDBOX_ARGS=("$1")
            shift
            ;;
        --skip-git-repo-check)
            HAS_SKIP_GIT_CHECK_ARG=true
            PASSTHROUGH_ARGS+=("$1")
            shift
            ;;
        -c|--config)
            PASSTHROUGH_ARGS+=("$1")
            if [[ $# -ge 2 ]]; then
                case "$2" in
                    model_reasoning_effort=*) HAS_EFFORT_OVERRIDE=true; EXPLICIT_EFFORT_VALUE="${2#model_reasoning_effort=}" ;;
                    service_tier=*) HAS_TIER_OVERRIDE=true; EXPLICIT_TIER_VALUE="${2#service_tier=}" ;;
                esac
                PASSTHROUGH_ARGS+=("$2")
                shift 2
            else
                shift
            fi
            ;;
        -c=*|--config=*)
            config_assignment="${1#*=}"
            case "$config_assignment" in
                *model_reasoning_effort=*)
                    # Keep mixed-key text out of the legacy service_tier arm below.
                    # Only the assignment key itself can override effort.
                    if [[ "$config_assignment" == model_reasoning_effort=* ]]; then
                        HAS_EFFORT_OVERRIDE=true
                        EXPLICIT_EFFORT_VALUE="${config_assignment#model_reasoning_effort=}"
                    fi
                    ;;
                *service_tier=*) HAS_TIER_OVERRIDE=true; EXPLICIT_TIER_VALUE="${1##*service_tier=}" ;;
            esac
            PASSTHROUGH_ARGS+=("$1")
            shift
            ;;
        --help|-h)
            # macOS-safe: `sed '$d'` (delete last line) instead of the GNU-only
            # `head -n -1`, matching spawn-worker.sh's help renderer.
            sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' \
                | sed '$d'
            exit 0
            ;;
        --)
            shift
            PASSTHROUGH_ARGS+=("$@")
            break
            ;;
        *)
            PASSTHROUGH_ARGS+=("$1")
            shift
            ;;
    esac
done
# Codex's hook-trust waiver comes only from Loom's sealed-registration vetting (#10102), never from a caller.
[[ " ${PASSTHROUGH_ARGS[*]-} " != *" --dangerously-bypass-hook-trust"* ]] || { log_error "A caller may not pass Codex's hook-trust waiver; spawn-codex.sh adds it only for a vetted sealed registration (issue #10102)."; exit 78; }

# --- Roll resume (issue #10830) ---
# A daemon roll resumes a paused session with `codex exec resume <id> <prompt>`
# (docs/design/daemon-roll-pause-resume.md). The caller passes
# LOOM_RESUME_SESSION_ID + LOOM_RESUME_PROMPT and pins the session's account
# with LOOM_CODEX_HOME, because the rollout lives in that account's CODEX_HOME
# (and, session-managed, in that account's container). `loom-daemon
# agent-resume codex-prompt` checks all three and prints the prompt.
if [[ -n "${LOOM_RESUME_SESSION_ID:-}" ]]; then
    PROMPT="$("$(loom_resolve_self_daemon_bin)" agent-resume codex-prompt)" || { log_error "spawn-codex: cannot build the resume launch (loom-daemon agent-resume codex-prompt, #10830)"; exit 78; }
    HAS_PROMPT=true
fi

# --- Model selection (mirrors spawn-claude.sh's #3477 precedence) ---
# Precedence: explicit -m/--model > LOOM_MODEL > LOOM_CODEX_MODEL (the adapter's
# static default, unset by default) > nothing (Codex CLI/profile default).
# Exactly one structured `spawn-codex: model=<value>` line per spawn.
#
# Phase-2 minimalism (issue #4468): there is NO logical-tier -> model-ID table
# here. Loom's logical tiers (`opus`, `sonnet`, `fable`) are Claude names; the
# `sweep.modelAliases` indirection that would map them onto
# OpenAI model IDs is epic #4167 Phase 4. Until then LOOM_MODEL is forwarded
# verbatim and the adapter's static default is "whatever the profile already
# chose", which is the operator's own selection.
#
# `model@effort` rung grammar (#8387): split on the first `@`. Only the base is
# ever forwarded as `-m`; the suffix is the LOWEST-priority effort source,
# routed below as `-c model_reasoning_effort=` (explicit -c > --effort >
# LOOM_EFFORT > suffix). Empty base -> falls through to the next source;
# empty suffix -> no effort. An explicit `-m foo@high` in args is left unchanged.
MODEL_SUFFIX_EFFORT=""; _m_base=""
[[ "$HAS_MODEL_ARG" == "true" ]] || for _m_src in LOOM_MODEL LOOM_CODEX_MODEL; do
    _m_val="${!_m_src:-}"; _m_base="${_m_val%%@*}"; MODEL_SUFFIX_EFFORT="${_m_base:+${_m_val:${#_m_base}+1}}"
    [[ "$_m_val" != *@* ]] || log_info "spawn-codex: split $_m_src='$_m_val' -> model=${_m_base:-<empty; ignored, falls through to the default-model path>} effort=${MODEL_SUFFIX_EFFORT:-none} (lowest-precedence effort source)"
    [[ -z "$_m_base" ]] || break
done
EFFECTIVE_MODEL=""
if [[ "$HAS_MODEL_ARG" == "true" ]]; then
    [[ -z "${LOOM_MODEL:-}" ]] || log_info "spawn-codex: explicit -m/--model in args wins over LOOM_MODEL='$LOOM_MODEL'"
    EFFECTIVE_MODEL="$EXPLICIT_MODEL"
    log_info "spawn-codex: model=${EXPLICIT_MODEL:-default} (from -m/--model arg)"
elif [[ -n "$_m_base" ]]; then
    EFFECTIVE_MODEL="$_m_base"
    PASSTHROUGH_ARGS+=(-m "$_m_base")
    log_info "spawn-codex: model=$_m_base (from $_m_src)"
else
    log_info "spawn-codex: model=default"
fi

# --- Claude-shaped model refusal (issue #5028, follow-up to #5001 AC2/AC3) ---
# The daemon-native role runner independently refuses this same conflict
# (`loom-daemon/src/sweep_registry/model.rs::model_runtime_mismatch`) before
# ever shelling out, but any OTHER caller that pins a model onto this runtime
# (sweep dispatch, a hand-run `LOOM_RUNTIME=codex`) reaches this adapter
# directly with no daemon preflight in front of it. Loom's logical Claude
# tiers/aliases (`opus`, `opusplan`, `sonnet`, `haiku`, `fable`) and any
# `claude*`-prefixed pinned ID are never valid on Codex's wire — the CLI 400s
# on them. Catching it here, before any auth/dispatch work, means a
# misconfigured caller fails fast and names the fix instead of burning an
# entire session on a doomed spawn. Escape hatch: LOOM_CODEX_MODEL_CHECK=0
# (e.g. if a future Codex model is genuinely named something like
# "sonnet-mini").
if [[ -n "$EFFECTIVE_MODEL" && "${LOOM_CODEX_MODEL_CHECK:-1}" != "0" ]]; then
    _model_base="${EFFECTIVE_MODEL%%@*}"
    _model_key="$(printf '%s' "$_model_base" | tr '[:upper:]' '[:lower:]')"
    case "$_model_key" in
        opus | opusplan | sonnet | haiku | fable | claude*)
            log_error "spawn-codex: refusing Claude-shaped model '$EFFECTIVE_MODEL' on the Codex runtime (#5028)."
            log_error "This model/runtime combination is guaranteed to fail on the wire (HTTP 400)."
            log_error "Fix one of:"
            log_error "  - set autonomous.roleRunner.roleModels.<role> to a Codex-valid model in .loom/config.json"
            log_error "  - set autonomous.roleRunner.roleModels.<role> to \"default\" to pass through to the Codex CLI's own default model (#7894) -- the guaranteed-working shape on any seat (a ChatGPT-plan seat also accepts a model its own catalog lists; see \`codex debug models\`)"
            log_error "  - set LOOM_MODEL / LOOM_CODEX_MODEL to a Codex-valid model for this invocation"
            log_error "  - point this role/runtime binding back at Claude (unset runtimes.roles.<role> / LOOM_RUNTIME_<ROLE>)"
            log_error "Escape hatch: LOOM_CODEX_MODEL_CHECK=0 (only if this really is a valid Codex model name)."
            exit 78 # EX_CONFIG
            ;;
    esac
fi

# --- Effort selection ---
# `codex exec` has no `--effort` flag; the equivalent knob is the
# `model_reasoning_effort` config key. Mirrors the model precedence: an explicit
# `-c model_reasoning_effort=` in the passthrough args wins, then --effort, then
# LOOM_EFFORT, then a `model@effort` suffix (#8387), then nothing (no override
# emitted, CLI default preserved).
# APPLIED_EFFORT / APPLIED_TIER (#14141) are the values actually in force after
# the precedence below, for the step log and the LOOM_TERMINAL_RESULT record.
APPLIED_EFFORT=""
APPLIED_TIER=""
if [[ "$HAS_EFFORT_OVERRIDE" == "true" ]]; then
    APPLIED_EFFORT="$EXPLICIT_EFFORT_VALUE"
    [[ -z "${LOOM_EFFORT:-}" ]] || log_info "spawn-codex: explicit -c model_reasoning_effort= wins over LOOM_EFFORT='$LOOM_EFFORT'"
elif [[ -n "$GENERIC_EFFORT" ]]; then
    PASSTHROUGH_ARGS+=(-c "model_reasoning_effort=$GENERIC_EFFORT")
    APPLIED_EFFORT="$GENERIC_EFFORT"
    log_info "spawn-codex: effort=$GENERIC_EFFORT (from --effort)"
elif [[ -n "${LOOM_EFFORT:-}" ]]; then
    PASSTHROUGH_ARGS+=(-c "model_reasoning_effort=$LOOM_EFFORT")
    APPLIED_EFFORT="$LOOM_EFFORT"
    log_info "spawn-codex: effort=$LOOM_EFFORT (from LOOM_EFFORT)"
elif [[ -n "$MODEL_SUFFIX_EFFORT" ]]; then
    PASSTHROUGH_ARGS+=(-c "model_reasoning_effort=$MODEL_SUFFIX_EFFORT")
    APPLIED_EFFORT="$MODEL_SUFFIX_EFFORT"
    log_info "spawn-codex: effort=$MODEL_SUFFIX_EFFORT (from model@effort suffix)"
fi

# --- Service-tier / speed selection (issue #14141) ---
# `codex exec` has no tier flag; the knob is the `service_tier` config key (a
# catalog id from `codex debug models` -> `service_tiers[].id`, e.g. `priority`,
# shown as "Fast"). Precedence: explicit `-c service_tier=` in the passthrough
# args > LOOM_SERVICE_TIER > nothing (no override, the profile's tier applies).
# `fast` is the runtime-neutral shorthand for `priority`; `standard`/`default`
# mean "the default tier" and emit nothing. Empty LOOM_SERVICE_TIER is unset.
if [[ "$HAS_TIER_OVERRIDE" == "true" ]]; then
    APPLIED_TIER="$EXPLICIT_TIER_VALUE"
    [[ -z "${LOOM_SERVICE_TIER:-}" ]] || log_info "spawn-codex: explicit -c service_tier= wins over LOOM_SERVICE_TIER='$LOOM_SERVICE_TIER'"
elif [[ -n "${LOOM_SERVICE_TIER:-}" ]]; then
    _tier_norm="$(printf '%s' "$LOOM_SERVICE_TIER" | tr '[:upper:]' '[:lower:]')"
    case "$_tier_norm" in
        standard|default)
            log_info "spawn-codex: service_tier=standard (default tier; no override emitted, from LOOM_SERVICE_TIER=$LOOM_SERVICE_TIER)"
            ;;
        *)
            [[ "$_tier_norm" != "fast" ]] || _tier_norm="priority"
            if [[ "$_tier_norm" =~ ^[a-z0-9._-]+$ ]]; then
                PASSTHROUGH_ARGS+=(-c "service_tier=$_tier_norm")
                APPLIED_TIER="$_tier_norm"
                log_info "spawn-codex: service_tier=$_tier_norm (from LOOM_SERVICE_TIER=$LOOM_SERVICE_TIER)"
            else
                log_warn "spawn-codex: LOOM_SERVICE_TIER='$LOOM_SERVICE_TIER' is not a valid tier id; ignoring it"
            fi
            ;;
    esac
fi

# --- Sandbox mapping (SAFETY-CRITICAL; see header + guardrail-parity-codex.md) ---
VALID_SANDBOX_MODES="read-only workspace-write danger-full-access"
SANDBOX_MODE=""
SANDBOX_SOURCE=""
if [[ "$HAS_SANDBOX_ARG" == "true" ]]; then
    SANDBOX_MODE="${EXPLICIT_SANDBOX:-unknown}"
    SANDBOX_SOURCE="explicit-arg"
    if [[ -n "${LOOM_CODEX_SANDBOX:-}" ]]; then
        log_info "spawn-codex: explicit sandbox arg wins over LOOM_CODEX_SANDBOX='$LOOM_CODEX_SANDBOX'"
    fi
elif [[ -n "${LOOM_CODEX_SANDBOX:-}" ]]; then
    SANDBOX_MODE="$LOOM_CODEX_SANDBOX"
    SANDBOX_SOURCE="LOOM_CODEX_SANDBOX"
    if [[ " $VALID_SANDBOX_MODES " != *" $SANDBOX_MODE "* ]]; then
        log_error "Invalid LOOM_CODEX_SANDBOX='$SANDBOX_MODE'."
        log_error "Valid modes: $VALID_SANDBOX_MODES."
        exit 78  # EX_CONFIG
    fi
    SANDBOX_ARGS=(-s "$SANDBOX_MODE")
elif [[ "$SKIP_PERMISSIONS" == "true" ]]; then
    # Loom's skip-permissions convention maps to workspace-write, NOT full
    # access — see the header's "DELIBERATE DIVERGENCE FROM THE FORK".
    SANDBOX_MODE="workspace-write"
    SANDBOX_SOURCE="loom-skip-permissions-convention"
    SANDBOX_ARGS=(-s "$SANDBOX_MODE")
else
    SANDBOX_MODE="read-only"
    SANDBOX_SOURCE="adapter-default"
    SANDBOX_ARGS=(-s "$SANDBOX_MODE")
fi
log_info "spawn-codex: sandbox=$SANDBOX_MODE source=$SANDBOX_SOURCE"

# Outbound network inside a workspace-write sandbox is OFF in Codex by default,
# which blocks `git push` / `gh` for a Builder-equivalent worker. Opt in
# explicitly; a no-op (with a warning) under any other sandbox mode.
if [[ "${LOOM_CODEX_NETWORK:-}" == "1" ]]; then
    if [[ "$SANDBOX_MODE" == "workspace-write" ]]; then
        PASSTHROUGH_ARGS+=(-c "sandbox_workspace_write.network_access=true")
        log_info "spawn-codex: network=enabled (workspace-write + LOOM_CODEX_NETWORK=1)"
    else
        log_warn "spawn-codex: LOOM_CODEX_NETWORK=1 has no effect under sandbox=$SANDBOX_MODE (the network_access key is read only for workspace-write)"
    fi
fi

# --- Git-repo trust check (live-CLI behavior 2) ---
# `codex exec` refuses to run outside a git work tree. Worktrees ARE work trees,
# so dispatch into `.loom/worktrees/issue-N` needs nothing. Inject
# `--skip-git-repo-check` ONLY when the cwd is genuinely not inside one, so the
# guardrail keeps applying wherever it can.
if [[ "$HAS_SKIP_GIT_CHECK_ARG" != "true" ]]; then
    if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        log_info "spawn-codex: cwd is inside a git work tree — leaving Codex's trusted-directory check enabled"
    else
        PASSTHROUGH_ARGS+=(--skip-git-repo-check)
        log_warn "spawn-codex: cwd '$PWD' is not inside a git work tree — injecting --skip-git-repo-check (Codex would otherwise refuse to start)"
    fi
fi

# --- Account provider resolution (issue #5609, design D8) ---
# Reads THIS runtime's own manifest (defaults/runtimes/codex.json)'s
# "accountProvider" field so the pool `tokens select --provider` dispatches
# into is a property of the runtime manifest, not a value hardcoded in this
# script -- an operator can locally repoint it by editing
# .loom/runtimes/codex.json without touching this script. Resolution mirrors
# check-runtime-capabilities.sh's precedence: an on-disk
# <repo>/.loom/runtimes/<name>.json wins over the defaults/runtimes/ fallback
# next to this script. A missing file, missing field, or missing `jq` all
# fall open to "claude" (never fail closed) -- design D8's "a missing
# accountProvider on an un-resynced install must default to claude". Mirrors
# the identical helper in spawn-claude.sh; each spawn adapter stays a
# self-contained sibling rather than sourcing a shared lib for one lookup.
_loom_account_provider_for_runtime() {
    local runtime_name="$1" manifest=""
    if [[ -f "${WORKSPACE}/.loom/runtimes/${runtime_name}.json" ]]; then
        manifest="${WORKSPACE}/.loom/runtimes/${runtime_name}.json"
    elif [[ -f "${_SCRIPT_DIR}/../runtimes/${runtime_name}.json" ]]; then
        manifest="${_SCRIPT_DIR}/../runtimes/${runtime_name}.json"
    fi
    if [[ -z "$manifest" ]] || ! command -v jq >/dev/null 2>&1; then
        printf '%s\n' "claude"
        return
    fi
    local provider
    provider="$(jq -r '.accountProvider // "claude"' "$manifest" 2>/dev/null)"
    case "$provider" in
        "" | null) provider="claude" ;;
    esac
    printf '%s\n' "$provider"
}

# --- Auth: CODEX_HOME profile passthrough (see header) ---
CODEX_PROFILE_NAME=""
if [[ -z "${LOOM_CODEX_NO_EXEC:-}" && -n "${LOOM_PRIVATE_LEASE_FD:-}" ]]; then
    "$(loom_resolve_self_daemon_bin)" private-workspace check-adapter || exit 78
fi
# A managed headless dispatch with no explicit pin uses the provider-aware
# selector. This fails closed when every profile is disabled, cooling down,
# or awaiting reauthentication; it never falls back to ambient ~/.codex.
if [[ "$HAS_PROMPT" == "true" && -z "${LOOM_SPAWN_NO_EXPORT:-}" && -z "${LOOM_CODEX_NO_EXEC:-}" \
      && -z "${LOOM_CODEX_HOME:-}" \
      && -z "${CODEX_HOME:-}" && -z "${LOOM_CODEX_PROFILE:-}" ]]; then
    if ! declare -F loom_locate_daemon_bin >/dev/null 2>&1; then
        log_error "Provider-aware account selection support is not installed."
        exit 78
    fi
    _daemon_bin="$(loom_locate_daemon_bin "$WORKSPACE")"
    if [[ -z "$_daemon_bin" ]] \
        || ! { _select_help="$("$_daemon_bin" tokens select --help 2>&1)" && grep -q -- '--provider' <<< "$_select_help"; }; then
        log_error "No loom-daemon binary supporting provider-aware account selection was found."
        exit 78
    fi
    _account_provider="$(_loom_account_provider_for_runtime codex)"
    _selection_stderr_file="$(mktemp)"
    _selection_output=""
    # #8277: narrow selection to the model about to be dispatched, so an
    # account held only for a DIFFERENT class-scoped MODEL_CREDITS_EXHAUSTED
    # mark (#8058 Phase 2) stays selectable. `EFFECTIVE_MODEL` was already
    # resolved above (model-selection block); an unrecognized value is not
    # an error on the daemon side, it just degrades to class-less selection.
    # shellcheck disable=SC2086  # ${VAR:+...} is a deliberate word-split:
    # it expands to the two-token `--model <value>`, or to nothing at all.
    # A model name cannot contain whitespace (validated above).
    if ! _selection_output="$("$_daemon_bin" tokens select --provider "$_account_provider" \
        --workspace "$WORKSPACE" --export ${EFFECTIVE_MODEL:+--model "$EFFECTIVE_MODEL"} 2>"$_selection_stderr_file")"; then
        log_error "Codex account selection failed:"
        cat "$_selection_stderr_file" >&2 || true
        rm -f "$_selection_stderr_file"
        exit 78
    fi
    cat "$_selection_stderr_file" >&2 || true
    rm -f "$_selection_stderr_file"
    eval "$_selection_output"
fi
_requested_home=""
_requested_source=""
if [[ -n "${LOOM_CODEX_HOME:-}" ]]; then
    _requested_home="${LOOM_CODEX_HOME%/}"
    _requested_source="LOOM_CODEX_HOME"
elif [[ -n "${CODEX_HOME:-}" ]]; then
    _requested_home="${CODEX_HOME%/}"
    _requested_source="CODEX_HOME"
elif [[ -n "${LOOM_CODEX_PROFILE:-}" ]]; then
    _profile_root="${LOOM_CODEX_PROFILE_ROOT:-$HOME/.loom/codex-profiles}"
    _requested_home="${_profile_root%/}/${LOOM_CODEX_PROFILE}"
    _requested_source="LOOM_CODEX_PROFILE"
fi

# requires-daemon: private-workspace >= 0.19.337  Private adapter refusal before model probes.
if [[ -z "${LOOM_CODEX_NO_EXEC:-}" ]]; then
    for _guard_home in "${_requested_home:-$HOME/.codex}" "${LOOM_SPAWN_NO_EXPORT:+${CODEX_HOME:-$HOME/.codex}}"; do
        [[ -d "$_guard_home" ]] || continue
        _guard_home="$(cd -P -- "$_guard_home" && pwd -P)" || exit 78
        if [[ -f "${_guard_home%/*}/.private-sessions/${_guard_home##*/}/workspace.json" ]]; then
            _guard_daemon="$(loom_resolve_self_daemon_bin)"
            loom_daemon_version_preflight private-workspace "$_guard_daemon"
            "$_guard_daemon" private-workspace check-adapter --profile "$_guard_home" || exit 78
        fi
    done
fi
if [[ -n "${LOOM_SPAWN_NO_EXPORT:-}" ]]; then
    log_info "spawn-codex: LOOM_SPAWN_NO_EXPORT set — skipping CODEX_HOME resolution"
else
    if [[ -n "$_requested_home" ]]; then
        _auth_candidate="${_requested_home}/auth.json"
        if [[ -f "$_auth_candidate" && -r "$_auth_candidate" && -s "$_auth_candidate" ]]; then
            export CODEX_HOME="$_requested_home"
            CODEX_PROFILE_NAME="${LOOM_ACCOUNT_NAME:-$(basename "$_requested_home")}"
            # Directory NAME only — never the path contents, never auth.json.
            log_info "spawn-codex: using Codex profile '$CODEX_PROFILE_NAME' (source=$_requested_source)"
            echo "# LOOM_ACCOUNT name=$CODEX_PROFILE_NAME" >&2
        else
            log_error "Codex profile requested via $_requested_source has no usable auth.json."
            log_error "Expected a regular, non-empty, readable file at <profile>/auth.json."
            log_error "Provision the profile with:"
            log_error "  CODEX_HOME=$_requested_home codex login"
            log_error "Or unset $_requested_source to fall back to the Codex CLI's own"
            log_error "default login state (~/.codex)."
            exit 78  # EX_CONFIG
        fi
    else
        log_info "spawn-codex: no Codex profile requested — using the Codex CLI's ambient login state (~/.codex)"
    fi
fi

# --- Session-exec mode detection (issue #6926, Epic #6896 Phase 2) ---
# See the header's "Session-exec mode" section for the full contract. Only
# meaningful when a Codex profile was actually resolved above (CODEX_HOME
# set) — ambient auth (tier 4) is never adopted by `session start`, so it is
# always bare-metal.
CODEX_SESSION_EXEC=false
CODEX_SESSION_CONTAINER=""
if [[ -n "${CODEX_HOME:-}" ]]; then
    _session_exec_pref="${LOOM_CODEX_SESSION_EXEC:-auto}"
    case "$_session_exec_pref" in
        auto|0|1) ;;
        *)
            log_error "Invalid LOOM_CODEX_SESSION_EXEC='$_session_exec_pref'. Valid values: auto (default), 0, 1."
            exit 78  # EX_CONFIG
            ;;
    esac

    # The exact sentinel `session_lifecycle::mark_session_managed` writes on
    # first `loom-daemon accounts session start <name>` — reading the ACTUAL
    # adoption fact recorded on disk, never guessed from a naming convention.
    _session_marker="${CODEX_HOME}/.session-managed.json"
    if [[ "$_session_exec_pref" == "0" ]]; then
        if [[ -f "$_session_marker" ]]; then
            log_warn "spawn-codex: profile '$CODEX_PROFILE_NAME' is session-managed but LOOM_CODEX_SESSION_EXEC=0 forces bare-metal dispatch — this can race a concurrently-running session container's own auth-refresh chain (ADR-0017 Decision 1)."
        fi
    elif [[ "$_session_exec_pref" == "1" || -f "$_session_marker" ]]; then
        CODEX_SESSION_EXEC=true
        # Fixed naming convention `session_lifecycle::container_name` owns —
        # a pure string format with no other moving parts to keep in sync.
        CODEX_SESSION_CONTAINER="loom-codex-session-${CODEX_PROFILE_NAME}"
        if [[ "$_session_exec_pref" == "1" && ! -f "$_session_marker" ]]; then
            log_warn "spawn-codex: LOOM_CODEX_SESSION_EXEC=1 forces session-exec mode though '$_session_marker' is absent (profile not adopted by \`loom-daemon accounts session start\`)"
        fi
        log_info "spawn-codex: profile '$CODEX_PROFILE_NAME' is session-managed — dispatching headlessly via docker exec $CODEX_SESSION_CONTAINER (issue #6926); never tmux send-keys"
    fi
fi

if [[ "$CODEX_SESSION_EXEC" == "true" && "$HAS_PROMPT" != "true" ]]; then
    log_error "Profile '$CODEX_PROFILE_NAME' is session-managed; an interactive host-direct Codex run is not permitted against an adopted profile (ADR-0017 Decision 1)."
    log_error "For interactive re-authentication, use: loom-daemon accounts session attach $CODEX_PROFILE_NAME"
    exit 78  # EX_CONFIG
fi

# The floor a session-exec refusal names, read back from THIS file's own
# `requires-daemon: session-exec >= <version>` marker (the first of them; both
# name the same floor) rather than a second copy of the version, so the floor a
# refusal quotes and the floor scripts/check-daemon-subcommand-versions.sh
# enforces are the same string (#15879, #15986). The read is
# lib/locate-daemon-bin.sh's `_loom_daemon_declared_floor`, the one marker
# parser with that gate's full whitespace grammar (#15995). Prints nothing when
# the marker is missing or unreadable, and — the lib is sourced only when
# present — when there is no parser to ask; each case degrades to the
# version-less wording, never a `set -e` abort on the refusal path.
_codex_session_exec_floor() {
    declare -F _loom_daemon_declared_floor >/dev/null 2>&1 || return 0
    _loom_daemon_declared_floor "${BASH_SOURCE[0]}" session-exec
}

# --- Session container boundary (issue #9979; operator ruling 2026-10-03) ---
# Codex's read-only / workspace-write sandbox is bubblewrap, and bubblewrap
# needs an unprivileged user namespace. A session container cannot create
# one: Docker's default seccomp profile denies unshare(CLONE_NEWUSER) without
# CAP_SYS_ADMIN, and on Ubuntu 24.04 hosts
# (`kernel.apparmor_restrict_unprivileged_userns=1`) AppArmor strips the
# capabilities bwrap needs inside the namespace even with seccomp disabled.
# Every shell command a containerized Codex role ran therefore failed with
# `bwrap: No permissions to create a new namespace`, and the role exited 0
# having done nothing.
#
# The operator ruled that THE CONTAINER IS THE BOUNDARY for Codex: inside a
# session container Codex runs with its own sandbox off (`-s
# danger-full-access`), and the container is hardened to carry that weight
# (`--cap-drop ALL`, `no-new-privileges`, Docker's default seccomp/AppArmor,
# only the registered repositories mounted, no Claude-pool or personal gh
# credentials; see session_lifecycle.rs and
# defaults/docs/guardrail-parity-codex.md § "Session containers").
#
# Because the container is now the only boundary, this adapter refuses to drop
# the sandbox in a container that does not carry that hardening: a host-mode
# session container must have been created with the
# `loom.session-posture=container-boundary-v1` label (containers created
# before this change mounted the whole checkout parent and the Claude token
# pool, so they exit 78 here until recreated). Private-clone containers
# (`loom.workspace-mode=private-clone`) were already created with this posture.
#
# Escape hatch: LOOM_CODEX_CONTAINER_SANDBOX=codex keeps the requested Codex
# sandbox inside the container — only useful on a host whose session
# containers have been given a user-namespace-capable seccomp/AppArmor
# profile, which no Loom default does.
#
# The decision itself — read the container's labels AND its actual HostConfig,
# refuse (78) an unhardened or drifted container (incl. unfrozen or stale profile
# controls), decide whether the dispatch's GH_CONFIG_DIR is mounted in it — lives in the daemon
# (`loom-daemon session-exec posture`, session_exec/posture.rs), which prints
# `mode=<m> sandbox=<s> gh=<forward|skip>`. In argv-preview mode
# (LOOM_CODEX_NO_EXEC) docker is never touched unless a test names one through
# LOOM_CODEX_SESSION_DOCKER; with no docker at all, the binary check below
# exits 127 and the sandbox is left as requested.
# requires-daemon: session-exec >= 0.19.316  `posture` arrived with #9979; an older binary fails closed (78).
SESSION_EXTRA_ENV=()
if [[ "$CODEX_SESSION_EXEC" == "true" ]]; then
    _posture_docker="${LOOM_CODEX_SESSION_DOCKER:-}"
    [[ -n "$_posture_docker" || -n "${LOOM_CODEX_NO_EXEC:-}" ]] || _posture_docker="docker"
    if [[ -z "$_posture_docker" ]]; then
        _posture="mode=unverified-preview sandbox=danger-full-access gh=forward"
    elif ! command -v "$_posture_docker" >/dev/null 2>&1; then
        _posture="mode=docker-unavailable sandbox=$SANDBOX_MODE gh=skip"
    elif ! _posture="$("${LOOM_DAEMON_SELF_BIN:-loom-daemon}" session-exec posture --docker "$_posture_docker" \
        --container "$CODEX_SESSION_CONTAINER" --profile "$CODEX_PROFILE_NAME" --codex-home "$CODEX_HOME" --requested "$SANDBOX_MODE")"; then
        _session_exec_floor="$(_codex_session_exec_floor)"
        log_error "Refusing to dispatch into $CODEX_SESSION_CONTAINER (see above; a loom-daemon predating #9979 has no 'session-exec posture'${_session_exec_floor:+; session-exec requires loom-daemon >= $_session_exec_floor} — update Loom)."
        exit 78  # EX_CONFIG
    fi
    read -r _posture_mode _posture_sandbox _posture_gh <<< "$_posture"
    log_info "spawn-codex: container=$CODEX_SESSION_CONTAINER posture=${_posture_mode#mode=}"
    if [[ "${_posture_sandbox#sandbox=}" != "$SANDBOX_MODE" ]]; then
        SANDBOX_SOURCE="session-container-boundary requested=$SANDBOX_MODE via $SANDBOX_SOURCE"
        SANDBOX_MODE="${_posture_sandbox#sandbox=}"
        SANDBOX_ARGS=(-s "$SANDBOX_MODE")
        SESSION_BOUNDARY="its session container ($CODEX_SESSION_CONTAINER, issue #9979)"
        log_info "spawn-codex: sandbox=$SANDBOX_MODE source=$SANDBOX_SOURCE"
    fi
    [[ "$_posture_gh" != "gh=forward" || -z "${GH_CONFIG_DIR:-}" ]] || SESSION_EXTRA_ENV=(--env GH_CONFIG_DIR)
fi
# `codex exec resume` takes no -s/--sandbox: the same mode rides on -c (#10830).
[[ -z "${LOOM_RESUME_SESSION_ID:-}" || "${SANDBOX_ARGS[0]:-}" == --dangerously-bypass-approvals-and-sandbox ]] || SANDBOX_ARGS=(-c "sandbox_mode=\"$SANDBOX_MODE\"")
PASSTHROUGH_ARGS+=(${SANDBOX_ARGS[@]+"${SANDBOX_ARGS[@]}"})

# --- ChatGPT-plan auth-mode guard for a pinned model (issues #5499, #14121) ---
# A Codex profile authenticated via a ChatGPT PLAN (interactive `codex login`)
# does not accept arbitrary model pins. Current codex-cli (0.168+) accepts a
# pinned model only when the ACCOUNT'S OWN CATALOG lists it — the per-account
# list `codex debug models` exposes, each entry with its reasoning levels and
# service tiers. A pin the catalog does not list is rejected on the wire with
# a 400 `invalid_request_error`: "The '<model>' model is not supported when
# using Codex with a ChatGPT account." The Claude-shaped-model refusal above
# cannot catch this: `gpt-5-codex` is correctly Codex-family, so it passes
# that check — the real incompatibility is model vs the account's catalog,
# and nothing before this point has verified it.
#
# Detected here, AFTER CODEX_HOME is resolved and BEFORE the CLI is ever
# dispatched, via `codex login status`'s own designed-for-this wording
# ("Logged in using ChatGPT" vs "Logged in using an API key") — never by
# opening or parsing `auth.json` itself, which Loom treats as opaque mutable
# state owned by Codex (see account_lifecycle.rs's module doc). On a ChatGPT
# plan the pinned model is KEPT when the account's catalog lists it (#14121)
# and DROPPED otherwise — with a warning — rather than launching a doomed
# invocation. The drop remains a warn-and-drop, not a hard refusal (unlike
# the Claude-shaped-model check): the pin is a now-provably-wrong REQUEST,
# not a malformed one, and dropping it lets the scheduled role/sweep still
# run productively on the account's own default instead of dying every
# cadence tick. A dropped pin is reported as `requested_model=` on the step's
# v3 terminal record (#14121), so a configured-but-ignored model is visible
# downstream without reading these WARN lines.
#
# Skipped entirely under LOOM_CODEX_NO_EXEC (argv-preview mode promises to
# "never touch the real CLI") and when no model is pinned at all (nothing to
# drop). Both probes — `login status` and the catalog read — are bounded to
# 10s via bounded-run.sh, the same budget account_lifecycle.rs's
# `codex login status` call uses, so a wedged CLI cannot hang a spawn. The
# catalog read is cached per profile (first line = epoch seconds of the
# read, then one slug per line; TTL 1h) in the profile's CODEX_HOME; a
# failed or unparseable read is never cached as "empty" — the next spawn
# re-probes. Under session-exec the probe runs inside the container and no
# cache is kept (a host-side write into an adopted profile's CODEX_HOME is
# exactly the CODEX_HOME access the ownership rule forbids). Escape hatch:
# LOOM_CODEX_AUTH_MODE_CHECK=0.
CODEX_DROP_PINNED_MODEL=false
# The model that was requested but dropped, reported as `requested_model=` on
# the v3 terminal record (#14121). Empty when nothing was dropped.
CODEX_DROPPED_MODEL=""
# For a session-managed profile the probe runs INSIDE the account's container
# (issue #8518): a host-direct `codex login status` against an adopted
# profile is exactly the host-side CODEX_HOME access the ownership rule
# forbids, and it would read the host's default login state, not the
# account's. Same read-only, bounded probe account_lifecycle.rs uses.
_codex_program=codex
if [[ "${LOOM_2AM_REPLAY:-}" == "admit-v1" ]]; then
    # The verifier checks this executable in the same protected bundle as
    # this adapter. A host Codex on PATH must never receive the replay.
    _codex_program="${_SCRIPT_DIR%/*}/bin/codex"
fi
# Build the per-launch containment scope once (issue #16272). Called before the
# first Codex invocation of any kind (model-selection probes included), so the
# probes and the final command share one memory policy.
LOOM_AGENT_SCOPE_WRAP=()
_agent_scope_ready=false
_codex_scope_init() {
    [[ "$_agent_scope_ready" == "true" ]] && return 0
    _agent_scope_ready=true
    if [[ "$CODEX_SESSION_EXEC" != "true" ]]; then
        _agent_scope_lib="${_SCRIPT_DIR}/lib/agent-scope.sh"
        if [[ -f "$_agent_scope_lib" ]]; then
            # shellcheck source=./lib/agent-scope.sh
            source "$_agent_scope_lib"
            loom_agent_scope_wrap "spawn-codex" "$_codex_program" "$WORKSPACE"
            loom_agent_scope_report "spawn-codex"
            # The unit name is baked into the wrap; left in the environment it
            # would make a nested spawn reuse, and collide with, this launch's.
            unset LOOM_AGENT_SCOPE_UNIT
        else
            log_warn "spawn-codex: lib/agent-scope.sh not found; running with NO scope, so codex is not memory-contained (issue #16272)"
        fi
    fi
}
# Run the probe AND its output consumer under the same memory and time limits.
# The program on stdin emits only a model-selection result. A separate unit
# avoids colliding with the launcher's final exec.
_codex_probe() {
    local arg wrap=()
    for arg in ${LOOM_AGENT_SCOPE_WRAP[@]+"${LOOM_AGENT_SCOPE_WRAP[@]}"}; do
        case "$arg" in
            --unit=*) wrap+=("--unit=loom-agent-probe-$$-${RANDOM}${RANDOM}.scope") ;;
            *) wrap+=("$arg") ;;
        esac
    done
    bounded_run 10 ${wrap[@]+"${wrap[@]}"} "$BASH" -o pipefail -s -- "$@" 2>/dev/null
}
_codex_bin=("$_codex_program")
_codex_catalog_cache="${CODEX_HOME:-$HOME/.codex}/.loom-model-catalog.txt"
if [[ "$CODEX_SESSION_EXEC" == true ]]; then
    _codex_bin=(docker exec "$CODEX_SESSION_CONTAINER" codex)
    _codex_catalog_cache=""  # the container owns the profile
fi
_codex_login_plan() {
    _codex_probe "${_codex_bin[@]}" <<'LOGIN'
# Drain stdout AND stderr. An early grep -q could give the CLI SIGPIPE.
"$@" login status </dev/null 2>&1 | grep -iF 'logged in using chatgpt' >/dev/null
status=("${PIPESTATUS[@]}")
(( status[0] == 0 )) || exit "${status[0]}"
if (( status[1] == 0 )); then echo chatgpt; fi
LOGIN
}
_codex_check_catalog() {
    _codex_probe "$1" "$_codex_catalog_cache" "${_codex_bin[@]}" <<'CATALOG'
exec 2>/dev/null  # only the catalog decision leaves this probe
model=$1 cache=$2
shift 2
if [[ -n "$cache" ]] && read -r ts <"$cache" && [[ "$ts" =~ ^[0-9]+$ ]] && (( $(date +%s) - ts < 3600 )); then
    slugs=$(tail -n +2 "$cache") || exit 1
else
    # Parse the complete JSON in the scope. Cache only a successful, nonempty
    # result. pipefail rejects a failed CLI even if it wrote valid-looking JSON.
    slugs=$("$@" debug models </dev/null | jq -r '(.models // [])[].slug' | grep -E '^[A-Za-z0-9._-]+$') || exit 1
    [[ -n "$slugs" ]] || exit 1
    if [[ -n "$cache" ]] && tmp=$(mktemp "${cache}.XXXXXX"); then
        { date +%s && printf '%s\n' "$slugs"; } >"$tmp" && mv -f "$tmp" "$cache" || rm -f "$tmp"
    fi
fi
[[ -n "$slugs" ]] || exit 1
if grep -Fx -- "$model" <<<"$slugs" >/dev/null; then echo listed; else echo unlisted; fi
CATALOG
}
# The supervisor pins replay's model. Every invocation of the replay CLI
# must follow the mandatory hook check below, including authentication probes.
if [[ "${LOOM_2AM_REPLAY:-}" != "admit-v1" && -n "$EFFECTIVE_MODEL" && -z "${LOOM_CODEX_NO_EXEC:-}" \
      && "${LOOM_CODEX_AUTH_MODE_CHECK:-1}" != "0" ]] \
    && command -v "${_codex_bin[0]}" >/dev/null 2>&1; then
    _auth_mode_bounded_run_lib="${_SCRIPT_DIR}/lib/bounded-run.sh"
    if [[ -f "$_auth_mode_bounded_run_lib" ]]; then
        # shellcheck source=./lib/bounded-run.sh
        source "$_auth_mode_bounded_run_lib"
        _codex_scope_init
        _login_plan="$(_codex_login_plan)"
        if [[ "$_login_plan" == chatgpt ]]; then
            _codex_pin_base="${EFFECTIVE_MODEL%%@*}"   # the catalog lists the base of a model@effort pin
            _catalog_result="$(_codex_check_catalog "$_codex_pin_base")" || _catalog_result=unreadable
            if [[ "$_catalog_result" == listed ]]; then
                log_info "spawn-codex: ChatGPT-plan profile: pinned model '$_codex_pin_base' is listed in this account's catalog — keeping the pin (issue #14121)"
            else
                CODEX_DROPPED_MODEL="$EFFECTIVE_MODEL"
                if [[ "$_catalog_result" != unlisted ]]; then
                    log_warn "spawn-codex: this Codex profile is authenticated via a ChatGPT plan, and this account's catalog could not be read — dropping the pinned model '$EFFECTIVE_MODEL' rather than risking a doomed invocation (issues #5499, #14121)."
                else
                    log_warn "spawn-codex: this Codex profile is authenticated via a ChatGPT plan, and this account's catalog does not list '$_codex_pin_base' (issue #14121)."
                fi
                log_warn "spawn-codex: dropping the pinned model '$EFFECTIVE_MODEL' rather than launching a doomed invocation — the CLI 400s with \"model is not supported when using Codex with a ChatGPT account\"."
                log_warn "spawn-codex: fix by pinning a model this account's catalog lists (see \`codex debug models\`), omitting autonomous.roleRunner.roleModels/LOOM_MODEL/LOOM_CODEX_MODEL for this role/profile, or pointing it at an API-key-authenticated profile. Escape hatch: LOOM_CODEX_AUTH_MODE_CHECK=0."
                CODEX_DROP_PINNED_MODEL=true
            fi
        fi
    fi
fi
unset -f _codex_probe _codex_login_plan _codex_check_catalog

# --- Managed hook readiness / trust preflight (issue #4495) ---
#
# Loom's guard intent is enforced for Codex through a managed `pre_tool_use`
# hook installed into the SELECTED profile's CODEX_HOME (see
# provision-codex-hooks.sh and defaults/hooks/guard-codex-bridge.sh). That hook
# is the only mechanism that gives a Codex worker managed-worktree confinement,
# destructive-command blocking, and Loom workflow interception.
#
# Roles are therefore split by whether they mutate:
#
#   MUTABLE roles (builder, doctor) MUST prove the managed hook is installed at
#   the expected version, pinned, that THIS workspace has a readable bridge for
#   the workspace-independent entry to run (#9390), and that the profile has
#   established Codex hook trust. Any failure exits 78
#   BEFORE the CLI starts.
#
#   Trust has exactly one substitute: a SEALED registration (issue #10102).
#   Inside a hardened session container whose posture is `host` (read-only,
#   byte-identical profile controls), `verify --allow-sealed` may find that the
#   only hook source Codex would load is Loom's own entry: nothing else in
#   hooks.json or config.toml, nothing in the checkout's `.codex/`, nothing in
#   this launch's argv, and the container's copies are the vetted bytes. Then,
#   and only then, this adapter passes `--dangerously-bypass-hook-trust` (with
#   plugins off, since their hooks can't be vetted). That waiver is what #4495
#   forbade. What changed is that the container is the boundary (#10014), the
#   controls are sealed read-only binds, and their bytes are proven. The rule
#   is in tokens_pool/codex_hooks_seal.rs. Anything Loom didn't write means
#   no waiver, and recorded trust is required as before.
#
#   A PRIVATE-CLONE session (issue #8787) is the one case where this host-side
#   check would inspect the wrong bridge and the wrong workspace; there the
#   identical obligation is proven inside the session instead. See the
#   `verified-in-private-session` branch below for why that is a relocation
#   rather than a bypass.
#
#   READ-ONLY roles keep the existing conservative sandbox fallback, but the
#   audit line states explicitly that hook parity was unavailable. They are
#   never reported as Builder-capable; capability truth lives in
#   defaults/runtimes/codex.json, which stays `partial` until the evidence gate
#   in #4495 is satisfied.
#
# The audit line names the profile DIRECTORY NAME and the readiness verdict
# only — never a profile path's contents and never a byte of auth.json.
LOOM_CODEX_MUTABLE_ROLES="builder doctor"
# GUARDED roles (#9390) do not write the repository, so they keep the read-only
# sandbox, but they act with merge (champion) or verdict (judge) authority on
# the forge, which is what Loom's guards police. They need the same proven hook
# and fail closed the same way. The runtime preference and account selection
# skip unready shared seats for these and the mutable roles
# (runtime_preference::codex_guard). This verifies the seat at launch.
LOOM_CODEX_GUARDED_ROLES="champion judge"
_hook_role="$(printf '%s' "${LOOM_ROLE:-}" | tr '[:upper:]_' '[:lower:]-')"
case "$_hook_role" in
    development-worker) _hook_role="builder" ;;
    pr-fixer)           _hook_role="doctor" ;;
    # A full `/loom:sweep` dispatch is modelled daemon-side as one
    # "sweep-lifecycle" launch, admitted against Builder's (strongest
    # lifecycle) capability requirements (see loom-daemon's
    # runtime_admission.rs module doc) — it runs the Builder/Doctor phases
    # in-process, so it needs the same mutable-role hook-trust preflight
    # `builder`/`doctor` get. `loom-daemon` sets `LOOM_ROLE=sweep-lifecycle`
    # for every daemon-dispatched sweep child (issue #4768).
    sweep-lifecycle)   _hook_role="builder" ;;
esac

_hook_role_is_mutable=false
[[ -n "$_hook_role" && " $LOOM_CODEX_MUTABLE_ROLES " == *" $_hook_role "* ]] && _hook_role_is_mutable=true || true
[[ -n "$_hook_role" && " $LOOM_CODEX_GUARDED_ROLES " == *" $_hook_role "* ]] && _hook_required=true || _hook_required="$_hook_role_is_mutable"

_hook_provisioner="${_SCRIPT_DIR}/provision-codex-hooks.sh"
_hook_status="unknown"
_hook_reason=""
_hook_trust_bypass="never"

if [[ "${LOOM_2AM_REPLAY:-}" == "admit-v1" ]]; then
    if [[ "$CODEX_SESSION_EXEC" == "true" || -z "${CODEX_HOME:-}" || -z "${LOOM_DAEMON_SELF_BIN:-}" ]]; then
        log_error "Replay requires its reserved host profile and packaged verifier."
        exit 78
    fi
    # Replay's seal is mandatory even when the profile has recorded trust.
    # Use the daemon pinned by the selector rather than a checkout helper.
    _hook_verify_out="$("$LOOM_DAEMON_SELF_BIN" codex-hooks verify \
        --codex-home "$CODEX_HOME" --runtime-codex-home "$CODEX_HOME" \
        --allow-sealed --cwd "$PWD" --json -- ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"} 2>/dev/null)" || {
        _hook_reason="$(jq -r '.reason // empty' <<< "$_hook_verify_out" 2>/dev/null)" || _hook_reason=""
        log_error "Replay hook verification failed${_hook_reason:+: $_hook_reason}."
        exit 78
    }
    if ! jq -e '.ready == true and .bypassHookTrust == true' <<< "$_hook_verify_out" >/dev/null 2>&1; then
        log_error "Replay requires a sealed managed hook verdict."
        exit 78
    fi
    _hook_status="ready"; _hook_trust_bypass="sealed"
    _hook_reason="replay boundary and protected managed hook verified"
elif [[ -n "${LOOM_PRIVATE_LEASE_FD:-}" && "$CODEX_SESSION_EXEC" == "true" ]]; then
    # Private-clone session (issue #8787). The managed hook this launch runs
    # under is NOT the one this check would look at: it is registered in the
    # account profile for `/workspace/repo`, naming the image-owned bridge at
    # /opt/loom/private-control/hooks/guard-codex-bridge.sh — a path that does
    # not exist on this host at all, so verifying it HERE would evaluate the
    # wrong bridge against the wrong workspace and refuse a session that is in
    # fact enforcing.
    #
    # This is a RELOCATION of the check, not a waiver of it, and it is not a
    # flag anyone can set to skip enforcement:
    #
    #   * `LOOM_PRIVATE_LEASE_FD` names an inherited file descriptor, not a
    #     value. `loom-daemon session-exec host` re-opens it and proves it is a
    #     genuine exclusive flock on the selected account's own lock inode
    #     before it will do anything, and refuses a non-private launch outright
    #     once a lease is inherited.
    #   * The same daemon path rechecks the bound loom-private-control-v1
    #     identity (issue #8839) on the exact container being launched, and
    #     `loom-daemon private-workspace execute` re-admits the role IN the
    #     container immediately before exec — refusing a mutable role unless
    #     the managed registration names the sealed image-owned bridge, the
    #     profile's control files are read-only mount points, and this profile
    #     has established Codex hook trust. That is a strictly stronger form of
    #     exactly the obligation checked below.
    #
    # This script never passes the trust waiver (#10102) for a private-clone
    # session: the clone's project layers are only visible inside the
    # container, so `private-workspace execute` vets them there and adds
    # `--dangerously-bypass-hook-trust` itself, for a sealed registration only
    # (#14105). Recorded trust works as before.
    _hook_status="verified-in-private-session"; _hook_reason="proven inside the account's private session, against the image-owned bridge for /workspace/repo (#8787)"
elif [[ ! -x "$_hook_provisioner" && ! -r "$_hook_provisioner" ]]; then
    _hook_status="unavailable"
    _hook_reason="provision-codex-hooks.sh is not installed next to this adapter"
elif [[ -z "${CODEX_HOME:-}" ]]; then
    # Ambient auth (tier 4): Loom never provisions into the operator's own
    # ~/.codex, so there is no managed hook to verify.
    _hook_status="unavailable"
    _hook_reason="ambient Codex login state (no Loom-managed profile selected)"
else
    _hook_verify_out=""
    # Codex keys hook trust by the hooks.json path under the CODEX_HOME it runs
    # with, so name where THIS launch runs, never the derived default (#9390).
    _hook_runtime_home="/home/loom/.codex-profile"
    [[ "$CODEX_SESSION_EXEC" == "true" ]] || _hook_runtime_home="$(cd -P -- "$CODEX_HOME" 2>/dev/null && pwd -P)" || _hook_runtime_home="$CODEX_HOME"
    # The Docker seal (#10102) needs hardened host-mode posture so verify
    # can check the container's copies, and jq to read the waiver verdict.
    _hook_seal=()
    if command -v jq >/dev/null 2>&1; then
        if [[ "$CODEX_SESSION_EXEC" == "true" && "${_posture_mode:-}" == "mode=host" ]]; then
            _hook_seal=(--allow-sealed --cwd "$PWD" --container "$CODEX_SESSION_CONTAINER" --docker "$_posture_docker" -- ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})
        fi
    fi
    _hook_verify() { bash "$_hook_provisioner" verify --codex-home "$CODEX_HOME" --workspace "$WORKSPACE" --runtime-codex-home "$_hook_runtime_home" --json "$@" 2>/dev/null; }
    _hook_rc=0; _hook_verify_out="$(_hook_verify ${_hook_seal[@]+"${_hook_seal[@]}"})" || _hook_rc=$?
    # A daemon predating #10102 rejects --allow-sealed (clap exits 2): judge on recorded trust alone.
    [[ $_hook_rc -ne 2 || ${#_hook_seal[@]} -eq 0 ]] || { _hook_seal=(); _hook_rc=0; _hook_verify_out="$(_hook_verify)" || _hook_rc=$?; }
    [[ $_hook_rc -eq 0 ]] && _hook_status="ready" || _hook_status="not-ready"
    if [[ -n "$_hook_verify_out" ]] && command -v jq >/dev/null 2>&1; then
        _hook_reason="$(printf '%s' "$_hook_verify_out" | jq -r '.reason // empty' 2>/dev/null)" || _hook_reason=""
    fi
    # Ready on a seal means ready only WITH the waiver (verify proved the container's copies).
    [[ "$_hook_status" != "ready" || ${#_hook_seal[@]} -eq 0 || "$(printf '%s' "$_hook_verify_out" | jq -r .bypassHookTrust 2>/dev/null)" != "true" ]] || _hook_trust_bypass="sealed"
fi

log_info "spawn-codex: hooks=$_hook_status role=${_hook_role:-unset} mutable=$_hook_role_is_mutable required=$_hook_required trust-bypass=$_hook_trust_bypass${_hook_reason:+ reason=\"$_hook_reason\"}"

if [[ "$_hook_required" == "true" && "$_hook_status" != "ready" && "$_hook_status" != "verified-in-private-session" ]]; then
    log_error "Role '$_hook_role' mutates the repository or merges/issues verdicts, but Loom's managed Codex pre_tool_use hook is not ready (status=$_hook_status)."
    [[ -n "$_hook_reason" ]] && log_error "  reason: $_hook_reason"
    log_error "Without it a Codex worker runs with NO managed-worktree confinement, NO destructive-command blocking, and NO Loom workflow interception."
    log_error "Provision the profile, then retry (the trust waiver is used only for a sealed registration in a hardened session container, #10102):"
    log_error "  .loom/scripts/provision-codex-hooks.sh install --all-profiles --workspace $WORKSPACE"
    log_error "  session-managed: restart the session so its read-only binds see the new files (no trust prompt once sealed); bare metal: accept the hook-trust prompt once per profile (guardrail-parity-codex.md)"
    log_error "  .loom/scripts/provision-codex-hooks.sh verify --all-profiles --workspace $WORKSPACE --json"
    exit 78  # EX_CONFIG
fi

if [[ "$_hook_required" != "true" && "$_hook_status" != "ready" && "$_hook_status" != "verified-in-private-session" ]]; then
    log_warn "spawn-codex: hook parity unavailable — this session's only boundary is ${SESSION_BOUNDARY:-the Codex sandbox (${SANDBOX_MODE})}. Read-only roles may proceed; this session is NOT Builder-capable."
fi

# --- Assemble the codex invocation ---
# Non-interactive (prompt present): `codex exec [flags] "<prompt>"`.
# Interactive (no prompt):          `codex [flags]`.
CODEX_ARGS=()
# Resume (#10830): `codex exec resume [flags] <session-id> <prompt>`.
[[ "$HAS_PROMPT" != "true" ]] || CODEX_ARGS+=(exec ${LOOM_RESUME_SESSION_ID:+resume})
# Only for a sealed registration whose every hook source was vetted above (#10102).
[[ "$_hook_trust_bypass" != "sealed" ]] || CODEX_ARGS+=(--dangerously-bypass-hook-trust -c features.plugins=false)
if [[ "$CODEX_DROP_PINNED_MODEL" == "true" ]]; then
    # Issue #5499: strip the pinned `-m`/`--model` (both the two-token and
    # `=`-joined single-token forms) that the ChatGPT-plan guard above decided
    # not to forward. Filtered here, not skipped at push-time, so every OTHER
    # passthrough arg (sandbox, effort, `-c` overrides, `--skip-git-repo-check`)
    # is preserved unchanged regardless of where in PASSTHROUGH_ARGS the model
    # flag landed.
    _codex_filtered_args=()
    _codex_skip_next_arg=false
    for _codex_arg in ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}; do
        if [[ "$_codex_skip_next_arg" == "true" ]]; then
            _codex_skip_next_arg=false
            continue
        fi
        case "$_codex_arg" in
            -m | --model)
                _codex_skip_next_arg=true
                continue
                ;;
            -m=* | --model=*)
                continue
                ;;
        esac
        _codex_filtered_args+=("$_codex_arg")
    done
    CODEX_ARGS+=(${_codex_filtered_args[@]+"${_codex_filtered_args[@]}"})
else
    CODEX_ARGS+=(${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})
fi
# Capture only the terminal stdout line of a plain Champion run. Structured
# mode already identifies the reply, and older hosts can attest a text run's
# successful exit without buffering or rewriting the CLI's output.
_reply_format=""
if [[ "$HAS_PROMPT" == true && -z "${LOOM_CODEX_NO_CAPTURE:-}" && -z "${LOOM_CODEX_NO_EXEC:-}" ]] &&
    [[ "$_hook_role" == champion || "$PROMPT" == "/loom:champion "* ]]; then
    _reply_format=capture
    for _arg in ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"}; do
        case "$_arg" in --json|--experimental-json) _reply_format=json ;; esac
    done
fi
# Replay already received the exact prompt checked by the stage.
if [[ "$HAS_PROMPT" == "true" && "${LOOM_2AM_REPLAY:-}" != "admit-v1" && -f "${_SCRIPT_DIR}/lib/expand-role-prompt.sh" ]]; then
    # shellcheck source=lib/expand-role-prompt.sh
    source "${_SCRIPT_DIR}/lib/expand-role-prompt.sh"
    # A resume continues the role's session, so it resolves as that role does.
    _codex_prof_prompt="$PROMPT"
    [[ -z "${LOOM_RESUME_SESSION_ID:-}" || -z "${LOOM_ROLE:-}" ]] || _codex_prof_prompt="/loom:$LOOM_ROLE"
    _codex_prof_role="$(loom_extract_prompt_role "$_codex_prof_prompt")"
    _codex_prof_req="$(loom_read_configured_prompt_profile "${WORKSPACE:-$(pwd)}" "$_codex_prof_role")"
    _codex_prof_eff="$(loom_resolve_effective_prompt_profile "$_codex_prof_req" "codex" "${EFFECTIVE_MODEL:-${EXPLICIT_MODEL:-${LOOM_MODEL:-}}}" "$_codex_prof_prompt" "${WORKSPACE:-$(pwd)}")"
    if [[ "$_codex_prof_eff" == "minimal" ]]; then
        _codex_prof_text="$(loom_expand_role_prompt "$_codex_prof_prompt" "${WORKSPACE:-$(pwd)}" "minimal")"
        # The short contract replaces the role's skill, so Codex is not offered
        # the loom-* skills (#17934): `skills.config`, the counterpart of
        # spawn-claude.sh's --disable-slash-commands.
        if [[ "$_codex_prof_text" != "$_codex_prof_prompt" ]] && loom_prompt_has_minimal_contract "${WORKSPACE:-$(pwd)}" "$_codex_prof_prompt"; then
            if [[ -n "${LOOM_PRIVATE_LEASE_FD:-}" || "${_posture_mode:-}" == "mode=private-clone" ]]; then
                # The clone's own worker adds the option; an older image ignores this.
                SESSION_EXTRA_ENV+=(--env LOOM_CODEX_ROLE_SKILLS=off)
            else
                # Merged with the caller's own skill rules, which Codex would
                # otherwise lose. A daemon without the action keeps the skills.
                # requires-daemon: expand-prompt optional   #17934 — see above.
                _codex_skills=""
                if _codex_skills_bin="$(_loom_expand_prompt_bin "${WORKSPACE:-$(pwd)}")"; then
                    _codex_skills="$("$_codex_skills_bin" expand-prompt --workspace="${WORKSPACE:-$(pwd)}" codex-skills -- ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"} 2>/dev/null)" || _codex_skills=""
                fi
                [[ -z "$_codex_skills" ]] || CODEX_ARGS+=(-c "$_codex_skills")
            fi
        fi
        [[ -n "${LOOM_RESUME_SESSION_ID:-}" ]] || PROMPT="$_codex_prof_text"
    fi
    unset _codex_prof_prompt _codex_prof_role _codex_prof_req _codex_prof_eff _codex_prof_text _codex_skills _codex_skills_bin
fi
if [[ "$HAS_PROMPT" == "true" ]]; then
    # The replay selector admits one literal prompt, including strings that
    # look like CLI options. Deliver it after the verified options.
    [[ "${LOOM_2AM_REPLAY:-}" != "admit-v1" ]] || CODEX_ARGS+=(--)
    CODEX_ARGS+=(${LOOM_RESUME_SESSION_ID:+"$LOOM_RESUME_SESSION_ID"} "$PROMPT")
fi
# The resume identity is consumed (argv above); a nested spawn must not inherit it (#10830).
unset LOOM_RESUME_SESSION_ID LOOM_RESUME_PROMPT

if [[ "$_reply_format" == capture ]]; then
    _capture_id="$$-$RANDOM-$RANDOM-$RANDOM"
    # requires-daemon: session-exec optional — older hosts use completion-bound text.
    if [[ "$CODEX_SESSION_EXEC" == true ]]; then
        "${LOOM_DAEMON_SELF_BIN:-loom-daemon}" session-exec host --codex-stdout-id probe --help >/dev/null 2>&1 || _reply_format=text
    else
        _capture_bin="$(loom_resolve_self_daemon_bin 2>/dev/null)" || _capture_bin=""
        if [[ -z "$_capture_bin" ]] || ! "$_capture_bin" session-exec capture-codex --help >/dev/null 2>&1; then
            _reply_format=text
        fi
    fi
fi

# --- Session-exec invocation assembly (issue #6926) ---
# Bare-metal: `codex <CODEX_ARGS...>`. Session-exec: `docker exec <container>
# codex <CODEX_ARGS...>` — the exact shape docker/session/README.md's
# "Headless dispatch" section documents, never `tmux send-keys`.
if [[ "$CODEX_SESSION_EXEC" == "true" ]]; then
    # -e CARGO_INCREMENTAL=0 (issue #8456, parent #8453 §1): `docker exec`
    # does NOT inherit this script's environment, so the value the
    # daemon-side dispatcher injects for bare-metal dispatch would be
    # stripped at the container boundary — carry it across explicitly, the
    # same way spawn-claude.sh's containment env does. sccache cannot cache
    # an incrementally-compiled crate, and cargo keys incremental session
    # state by the crate's absolute source path, so it is orphaned disk the
    # moment a worktree goes away. An inline `CARGO_INCREMENTAL=1 cargo …`
    # prefix still outranks it per-invocation.
    #
    # --workdir "$PWD" (issue #8518): `docker exec` also does NOT inherit
    # this script's cwd — without it Codex starts in the image's WORKDIR
    # (/home/loom), which is neither a repository nor a trusted project, and
    # every dispatch dies with "Not inside a trusted directory". The mount
    # contract (docker/worker/MOUNT-CONTRACT.md §1) guarantees the host path
    # exists byte-identically inside the container, so $PWD is valid there.
    # LOOM_WORKSPACE and the Loom context vars below are forwarded
    # explicitly for the same reason; host HOME/PATH/CODEX_HOME and ambient
    # provider credentials are deliberately NOT forwarded — the container
    # owns its own CODEX_HOME (ADR-0017 Decision 1).
    CODEX_INVOKE=("${LOOM_DAEMON_SELF_BIN:-loom-daemon}" session-exec host --container "$CODEX_SESSION_CONTAINER" --workdir "$PWD" --env "LOOM_WORKSPACE=$WORKSPACE" --env CARGO_INCREMENTAL=0 ${SESSION_EXTRA_ENV[@]+"${SESSION_EXTRA_ENV[@]}"} --owner-pid "$PPID")
    # Commit identity: the session image has no global git config, so without
    # one `git commit` in the container fails ("Author identity unknown"). Carry
    # the identity git resolves HERE (what a Claude worker on this host commits
    # under) as GIT_AUTHOR_*/GIT_COMMITTER_*; a value already exported wins,
    # and with none configured nothing is forwarded (the commit still refuses).
    if _git_ident_name="$(git config --get user.name 2>/dev/null)" && [[ -n "$_git_ident_name" ]]; then
        : "${GIT_AUTHOR_NAME:=$_git_ident_name}" "${GIT_COMMITTER_NAME:=$_git_ident_name}"
    fi
    if _git_ident_email="$(git config --get user.email 2>/dev/null)" && [[ -n "$_git_ident_email" ]]; then
        : "${GIT_AUTHOR_EMAIL:=$_git_ident_email}" "${GIT_COMMITTER_EMAIL:=$_git_ident_email}"
    fi
    # LOOM_SWEEP_LEASE_RENEW_DISPATCHED and LOOM_LEASE_HOST_ID travel with
    # LOOM_SWEEP_CLAIM_OWNED: together they let the session recognise the lease
    # its dispatcher published as its own (`lease ensure`, sweep-lease-fence.sh).
    # LOOM_LEASE_PUBLISH_HOSTNAME travels with LOOM_LEASE_HOST_ID (#13998):
    # when the host opted into raw publishing, the session must publish and
    # compare the same raw form -- without it the session derives the opaque
    # id instead and reads its own lease as a peer's (fails closed).
    # LOOM_PICK_JOURNAL rides as the HOST path on purpose (#17083): the
    # container cannot reach it, so `session-exec host` points the session at
    # its own copy of the file and appends that copy to the host's once the
    # run exits. Forwarding it by any other name would strand the session's
    # journal writes (a Judge's `forge verdict-labels --sha`) inside the
    # container.
    for _v in LOOM_ROLE LOOM_RUNTIME LOOM_TERMINAL_ID LOOM_SWEEP_ID LOOM_WORKTREE_PATH LOOM_WORKTREE_ROOT LOOM_PROJECT_ROOT LOOM_SWEEP_CLAIM_OWNED LOOM_SWEEP_LEASE_RENEW_DISPATCHED GIT_AUTHOR_NAME GIT_AUTHOR_EMAIL GIT_COMMITTER_NAME GIT_COMMITTER_EMAIL LOOM_ACCOUNT_NAME LOOM_ACCOUNT_PROVIDER LOOM_DAEMON_ITEM_ID LOOM_HOST_ID LOOM_LEASE_HOST_ID LOOM_LEASE_PUBLISH_HOSTNAME LOOM_ROLE_PR_LEASE_FILE LOOM_PICK_JOURNAL LOOM_ROLL_PAUSE_DIR LOOM_ROLL_PAUSE_BIN LOOM_MERGE_QUEUE_BROKER_REQUIRED CARGO_PROFILE_DEV_DEBUG CARGO_PROFILE_TEST_DEBUG; do [[ -n "${!_v:-}" ]] && CODEX_INVOKE+=(--env "$_v=${!_v}"); done
    [[ "$_reply_format" != capture ]] || CODEX_INVOKE+=(--codex-stdout-id "$_capture_id")
    CODEX_INVOKE+=(--)
fi
CODEX_INVOKE+=("$_codex_program" ${CODEX_ARGS[@]+"${CODEX_ARGS[@]}"})

# Landlock write confinement (#17187, phase 2 of #17182), opt-in:
# `runtimes.sandbox.enabled` (env `LOOM_SWEEP_SANDBOX`). Bare-metal dispatch
# only: a session-exec dispatch runs `codex` inside its own container, which is
# that boundary (the launcher would only confine the `docker exec` client).
# Off (the default): SANDBOX_WRAP stays empty and CODEX_INVOKE is unchanged.
# shellcheck source=lib/sandbox-wrap.sh
if [[ -r "${_SCRIPT_DIR}/lib/sandbox-wrap.sh" ]]; then
    source "${_SCRIPT_DIR}/lib/sandbox-wrap.sh"
else
    # An installed tree not yet resynced has no lib/sandbox-wrap.sh: fail soft
    # (no wrap) so the refusal paths and exit codes below stay as designed. An
    # operator who turned the sandbox on, by the env flag or by
    # `runtimes.sandbox.enabled`, still must not get an unconfined session
    # (#17322). The config tier is read only when lib/config-resolver.sh is
    # readable and the read succeeds: refuse (78) on a positive read, pass on
    # unknown, as lib/sandbox-wrap.sh treats an unreadable config as off. Kept
    # inline: the lib is the thing that may be missing.
    loom_sandbox_wrap() {
        local _sb_flag="${LOOM_SWEEP_SANDBOX:-}" _sb_resolver="${_SCRIPT_DIR}/lib/config-resolver.sh"
        SANDBOX_WRAP=()
        if [[ -z "$_sb_flag" && -r "$_sb_resolver" ]]; then
            # Subshell: sourcing the resolver must not leak into this script.
            _sb_flag="$(source "$_sb_resolver" 2>/dev/null &&
                loom_config_get "${1:-}" "runtimes.sandbox.enabled" "" 2>/dev/null)" || _sb_flag=""
        fi
        case "$_sb_flag" in
            1 | true | yes)
                echo "sandbox-wrap: LOOM_SWEEP_SANDBOX is on but lib/sandbox-wrap.sh is missing; update Loom (resync) or disable the sandbox." >&2
                return 78 ;;
        esac
        return 0
    }
fi
if [[ "$CODEX_SESSION_EXEC" != "true" ]]; then
    loom_sandbox_wrap "$WORKSPACE" || { log_error "spawn-codex: sandbox launcher unavailable (see above)"; exit 78; }
    CODEX_INVOKE=(${SANDBOX_WRAP[@]+"${SANDBOX_WRAP[@]}"} "${CODEX_INVOKE[@]}")
fi

# --- Test/CI hook: surface the resolved argv without touching the real CLI ---
# Checked BEFORE the binary check so the mocked test can assert argv assembly on
# a host with no `codex` (or `docker`) installed at all.
if [[ -n "${LOOM_CODEX_NO_EXEC:-}" ]]; then
    echo "# LOOM_CLI_START runtime=codex" >&2
    echo "spawn-codex would-exec: ${CODEX_INVOKE[*]}"
    exit 0
fi

# --- Binary check ---
# requires-daemon: session-exec >= 0.19.316 Feature-probed for session profiles (#8773).
# Exit 127 (not 78): 78/EX_CONFIG is reserved for configuration errors,
# including spawn-worker.sh's unknown-runtime dispatch failure. A missing
# runtime binary is the contract's "Runtime-missing" facet, which
# spawn-claude.sh answers with 127.
[[ "$CODEX_SESSION_EXEC" != "true" ]] || "${LOOM_DAEMON_SELF_BIN:-loom-daemon}" session-exec protocol >/dev/null 2>&1 || { _session_exec_floor="$(_codex_session_exec_floor)"; log_error "Session dispatch requires an updated loom-daemon${_session_exec_floor:+ (>= $_session_exec_floor)} with session-exec supervision; update Loom before retrying."; exit 78; }
if [[ "${LOOM_2AM_REPLAY:-}" == "admit-v1" && ! -x "$_codex_program" ]]; then
    log_error "Replay requires its packaged Codex executable."
    exit 78
fi
if [[ "$CODEX_SESSION_EXEC" != "true" ]] && ! command -v "$_codex_program" >/dev/null 2>&1; then
    log_error "'codex' command not found in PATH. Install the OpenAI Codex CLI (>= 0.146.0), e.g.: curl -fsSL https://chatgpt.com/codex/install.sh | sh"
    exit 127
fi

# --- Per-launch containment scope (issue #16272) ---
# See the header's "Containment scope". Built here, after the test hook and
# the binary check. Enter it at dispatch, once the execution mode is known.
_codex_scope_init

# --- Dispatch ---
# A managed launch reaches Codex only after session-exec admits the worker.
_cli_transport=direct
[[ "$CODEX_SESSION_EXEC" != "true" ]] || _cli_transport=session-exec
_cli_start_marker="# LOOM_CLI_START runtime=codex transport=$_cli_transport"

# Interactive runs (no prompt) and an explicit LOOM_CODEX_NO_CAPTURE keep a
# plain pid-preserving `exec`. Note stdin is NOT redirected in the interactive
# case — an operator at the keyboard needs it. A prompt run with
# LOOM_CODEX_NO_CAPTURE is headless, so it gets /dev/null like the capture path.
if [[ "$HAS_PROMPT" != "true" || -n "${LOOM_CODEX_NO_CAPTURE:-}" ]]; then
    echo "$_cli_start_marker" >&2; [[ "$HAS_PROMPT" == "true" ]] && exec </dev/null
    exec ${LOOM_AGENT_SCOPE_WRAP[@]+"${LOOM_AGENT_SCOPE_WRAP[@]}"} "${CODEX_INVOKE[@]}"
fi

# The launcher owns cleanup even if the step's memory limit kills the
# capture process. All transcript data is written and read inside the scope.
_stderr_file="$(mktemp -t loom-spawn-codex.XXXXXXXXXXXX 2>/dev/null || mktemp)"
trap 'rm -f "$_stderr_file" "$_stderr_file.cancel"' EXIT
_headless="$_SCRIPT_DIR/lib/spawn-codex-headless.sh"
if [[ -n "${LOOM_AGENT_SCOPE_WRAP[0]:-}" ]]; then
    export _stderr_file _reply_format _capture_id _capture_bin _cli_start_marker
    export CODEX_SESSION_EXEC CODEX_SESSION_CONTAINER CODEX_PROFILE_NAME SANDBOX_MODE
    export EFFECTIVE_MODEL CODEX_DROP_PINNED_MODEL CODEX_DROPPED_MODEL APPLIED_EFFORT APPLIED_TIER
    "${LOOM_AGENT_SCOPE_WRAP[@]}" "$BASH" "$_headless" "${CODEX_INVOKE[@]}"
    exit $?
fi
# Stay in this process for the session host's cancellation trap.
# shellcheck source=./lib/spawn-codex-headless.sh
source "$_headless" "${CODEX_INVOKE[@]}"
