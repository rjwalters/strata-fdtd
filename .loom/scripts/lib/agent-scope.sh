#!/usr/bin/env bash
# agent-scope.sh — the per-launch `systemd-run --user --scope` wrapper shared
# by every agent launcher (issue #16272, parent #16270).
#
# WHY THIS EXISTS. A role run that is not put in a cgroup of its own runs in
# whatever cgroup launched it — on a systemd host, `loom-daemon.service`
# itself. An OpenCode run whose memory grows without bound is then a
# candidate for the kernel's global OOM killer among the daemon's own
# processes, and takes the daemon down with it (#16270). `spawn-claude.sh`
# has put `claude` in a transient scope since #5111/#6129
# (`loom-agents.slice`, `loom-agent-<pid>-<rand>.scope`), with `MemoryMax`
# from #11094 and `OOMPolicy=continue` from #11076. This file is that block,
# extracted so `spawn-codex.sh` and `spawn-generic.sh` get the same scope
# from ONE implementation rather than a copy of it. The Rust native-harness
# arm (`loom-daemon/src/worker_spawn/agent_scope.rs`) builds the same argv
# for OpenCode / Pi / Kimi, which are exec'd directly and never pass through
# a shell launcher.
#
# Source this file (do not exec). It uses the caller's `log_info` /
# `log_warn` (and `log_error` on the Claude nested path). Defines:
#
#   loom_agent_scope_wrap <tag> <cli> <workspace> [--claude-limits] [-p PROP=VALUE ...]
#       Probes this host for a working `systemd-run --user --scope` and, when
#       it has one, sets LOOM_AGENT_SCOPE_WRAP to the argv prefix for the
#       CLI or its capture stage. Headless Codex starts the capture stage in
#       the scope so the CLI and transcript processing share one limit.
#
#       `<tag>` prefixes the log lines (the launcher's own name, e.g.
#       `spawn-codex`). `<cli>` is the executable name or path. Claude builds
#       its scope before choosing its wrapper and passes an empty `<cli>`.
#       `<workspace>` is the resolved repository root for the memory policy
#       and peak history, even when the CLI starts in a subdirectory.
#       `--claude-limits` retains Claude's OOM group and task limit (#17367).
#       Claude passes its CPUQuota and optional RuntimeMaxSec as additional
#       `-p PROP=VALUE` arguments. Nested, that RuntimeMaxSec becomes a
#       `loom-daemon agent-deadline` prefix (loom_agent_scope_nested_deadline); returns 1, after
#       a log_error, when it cannot be enforced, and the caller must refuse.
#
#       Sets:
#         LOOM_AGENT_SCOPE_WRAP      the argv prefix; EMPTY when this launch
#                                    gets no scope (nested: the deadline
#                                    prefix, or empty without a ceiling)
#         LOOM_AGENT_SCOPE_OUTCOME   enforced | unnamed | probe-failed |
#                                   no-systemd | nested | disabled (empty if the
#                                   CLI cannot be executed)
#         LOOM_AGENT_SCOPE_UNIT_NAME the unit name, for `enforced` only
#
#       Logs the MemoryMax decision itself (launcher-neutral) and nothing
#       about the outcome: a launcher with wording of its own renders that
#       from LOOM_AGENT_SCOPE_OUTCOME (spawn-claude.sh keeps its #5111
#       lines), the rest call loom_agent_scope_report.
#
#   loom_agent_scope_report <tag>
#       Logs the outcome in the shared wording: one info line when a scope
#       is enforced, one warning on every fallback path.
#
# Properties, in argv order:
#   -p OOMPolicy=continue    (#11076) systemd's default (stop) tears down the
#                            WHOLE scope when the kernel OOM-kills any one
#                            child (a `git`, a `rustc`). With `continue` only
#                            the offending command fails and the agent reacts.
#                            Claude upgrades to kill when MemoryMax is set
#                            and systemd accepts it (#17367).
#   <the launcher's own -p arguments>
#   -p MemoryMax=<n>M        (#11094) `loom-daemon ram-scope-limit` sizes it
#                            from the per-repo peak history the daemon keeps,
#                            so an over-budget build dies INSIDE its own
#                            cgroup instead of by the global OOM killer. Its
#                            stderr is one `ram-scope-limit: …` line naming
#                            the source that decided, so it is kept (#12246).
#                            requires-daemon: ram-scope-limit optional   #11094 — exit 0 apply, 3 rejected by a systemd probe (memory controller not delegated?), anything else (an older binary, none found) no limit, which is the pre-#11094 behaviour.
#   -p MemorySwapMax=0       (#16271) a scope at its MemoryMax is killed, not
#                            swapped; probed on its own and dropped if rejected.
#   -p TasksMax=<n>        (#17367) daemon-probed task limit for Claude.
#
# Naming (issue #6129): `--unit=loom-agent-<pid>-<rand>.scope` under
# `--slice=loom-agents.slice`, so an operator — and loom-daemon-quiesce.sh —
# enumerates every agent scope as one group, and the daemon's peak sampler
# (`ram_peaks`) finds it. The pid is this launcher's own, stable across a
# `nice` re-exec; the random suffix guards a pid reused within a tick.
# `LOOM_AGENT_SCOPE_UNIT` names the unit instead (the daemon's roll/resume
# re-enters the session's existing scope). That variable is read, never
# written: whether it travels on to the CLI is the launcher's call
# (spawn-claude.sh drops it before exec so a nested spawn cannot collide).
#
# THREE-WAY outcome, not two (issue #6129): naming is an ergonomics layer
# over the functional containment, so a host that rejects `--unit=` /
# `--slice=` (an old systemd-run, a policy forbidding named transient units)
# is re-probed with the unnamed form. Quiesce finds that scope by its
# description. If both probes fail, the worker runs unscoped with a warning,
# as on hosts without a user manager (macOS, a bare SSH login).
#
# Env:
#   LOOM_AGENT_SCOPE=0      Off switch: no scope, one info line. For a host
#                           on which the wrapper itself misbehaves.
#   LOOM_AGENT_SCOPE_UNIT   See Naming.
#   LOOM_SYSTEMD_FORCE=1    TEST-ONLY seam owned by lib/systemd-user.sh.

_loom_agent_scope_lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

loom_agent_scope_report() {
    local tag="$1"
    case "$LOOM_AGENT_SCOPE_OUTCOME" in
        enforced)
            log_info "$tag: scope enforced via systemd --user scope unit=$LOOM_AGENT_SCOPE_UNIT_NAME slice=loom-agents.slice (issue #16272)" ;;
        unnamed)
            log_warn "$tag: scope enforced via an UNNAMED systemd --user scope — this host rejected --unit=/--slice= (loom-daemon-quiesce.sh finds this scope by its 'Loom agent' description)" ;;
        probe-failed)
            log_warn "$tag: systemd-run --user --scope probe failed; this launch runs with NO scope, so it is not memory-contained (issue #16272)" ;;
        no-systemd)
            log_warn "$tag: systemd-run --user is unavailable on this host; this launch runs with NO scope, so it is not memory-contained (issue #16272)" ;;
        nested)
            log_info "$tag: already inside a Loom agent scope; staying in it so the parent's resource budget covers this launch (issue #16272)" ;;
        disabled)
            log_info "$tag: agent scope disabled (LOOM_AGENT_SCOPE=0, issue #16272)" ;;
    esac
}

# Recognize an existing scope from the process's actual cgroup ancestry.
# Named Loom scopes predate the fixed description; systemd-assigned names
# (and custom unit names) use the same description check as quiesce.
# LOOM_AGENT_SCOPE_CGROUP_FILE is a test seam.
loom_agent_scope_inside_scope() {
    local _line _path _unit _description
    while IFS= read -r _line; do
        _path="${_line#*:*:}"
        while [[ -n "$_path" ]]; do
            _unit="${_path##*/}"
            case "$_unit" in
                loom-agent-*.scope) LOOM_AGENT_SCOPE_PARENT_UNIT="$_unit"; return 0 ;;
                *.scope)
                    # shellcheck source=./bounded-run.sh
                    source "$_loom_agent_scope_lib_dir/bounded-run.sh"
                    if _description="$(bounded_run 5 systemctl --user show --property=Description -- "$_unit" </dev/null 2>/dev/null)" \
                        && [[ "$_description" == 'Description=Loom agent' ]]; then
                        LOOM_AGENT_SCOPE_PARENT_UNIT="$_unit"
                        return 0
                    fi ;;
            esac
            [[ "$_path" == */* ]] || break
            _path="${_path%/*}"
        done
    done 2>/dev/null < "${LOOM_AGENT_SCOPE_CGROUP_FILE:-/proc/self/cgroup}"
    return 1
}

# A nested launch's RuntimeMaxSec=<secs> (Claude's wall-clock ceiling). The
# enclosing scope is already running, and systemd accepts RuntimeMaxSec only at
# scope creation, so this launch runs under `loom-daemon agent-deadline`,
# counted from its own start. That ends every descendant, including the tool
# commands Claude starts in process groups of their own: TERM, then KILL after
# the grace period (systemd's default 90s stop timeout). Expiry exits 124.
# Sets LOOM_AGENT_SCOPE_WRAP. Returns 1 (fail closed, with an error) when the
# ceiling cannot be enforced.
# requires-daemon: agent-deadline optional   #16272 — only a nested launch with a ceiling needs it; a binary without it refuses that launch.
loom_agent_scope_nested_deadline() {
    local tag="$1" workspace="$2" _a _secs="" _bin _grace="${LOOM_AGENT_SCOPE_DEADLINE_GRACE_SECS:-90}"
    shift 2
    for _a in "$@"; do [[ "$_a" == RuntimeMaxSec=* ]] && _secs="${_a#RuntimeMaxSec=}"; done
    [[ -n "$_secs" ]] || return 0
    # shellcheck source=./locate-daemon-bin.sh
    source "$_loom_agent_scope_lib_dir/locate-daemon-bin.sh"
    _bin="$(loom_daemon_self_bin_override 2>/dev/null || loom_locate_daemon_bin "$workspace" 2>/dev/null || true)"
    if [[ "$_secs" =~ ^[0-9]+$ && "$_grace" =~ ^[0-9]+$ ]] && ((10#$_secs > 0 && 10#$_grace > 0)) \
        && [[ -n "$_bin" ]] \
        && "$_bin" agent-deadline --secs 5 --grace-secs 1 -- true >/dev/null 2>&1; then
        LOOM_AGENT_SCOPE_WRAP=("$_bin" agent-deadline --secs "$((10#$_secs))" --grace-secs "$((10#$_grace))" --)
        log_info "$tag: nested in $LOOM_AGENT_SCOPE_PARENT_UNIT, which cannot take RuntimeMaxSec while running; this launch's whole process tree gets a $((10#$_secs))s wall-clock deadline from its start (TERM, then KILL after $((10#$_grace))s; exit 124; issue #16272)"
        return 0
    fi
    log_error "$tag: refusing to launch: the wall-clock ceiling RuntimeMaxSec=$_secs (grace ${_grace}s) cannot be enforced on this nested launch, because the value is invalid or no loom-daemon with a working agent-deadline subcommand (Linux only) was found (issue #16272)"
    return 1
}

# Apply Claude's `-p K=V` limits to the enclosing Loom scope when it has no
# CPU quota yet. Best effort: a refusal is logged and the launch proceeds.
loom_agent_scope_tighten_parent() {
    local tag="$1" workspace="$2"
    shift 2
    local _unit="$LOOM_AGENT_SCOPE_PARENT_UNIT" _quota _props=() _a _bin _tasks
    # shellcheck source=./bounded-run.sh
    source "$_loom_agent_scope_lib_dir/bounded-run.sh"
    # shellcheck source=./locate-daemon-bin.sh
    source "$_loom_agent_scope_lib_dir/locate-daemon-bin.sh"
    _quota="$(bounded_run 5 systemctl --user show --property=CPUQuotaPerSecUSec --value -- "$_unit" </dev/null 2>/dev/null)" \
        || { log_warn "$tag: could not read the CPU quota of the enclosing scope $_unit; this launch's CPU and task limits are NOT applied to it (issue #16272)"; return 0; }
    [[ "$_quota" == infinity || -z "$_quota" ]] || return 0
    for _a in "$@"; do
        case "$_a" in
            # systemd accepts RuntimeMaxSec only while a scope is being
            # created and refuses the whole set-property call over it, so it
            # stays out of this batch: loom_agent_scope_nested_deadline
            # enforces it on this launch's own process tree instead.
            -p|RuntimeMaxSec=*) ;;
            *) _props+=("$_a") ;;
        esac
    done
    _bin="$(loom_daemon_self_bin_override 2>/dev/null || loom_locate_daemon_bin "$workspace" 2>/dev/null || true)"
    if [[ -n "$_bin" ]] && _tasks="$("$_bin" tasks-scope-limit --probe 2>/dev/null)" \
        && [[ "$_tasks" =~ ^[1-9][0-9]*$ ]]; then
        _props+=("TasksMax=${_tasks}")
    fi
    ((${#_props[@]})) || return 0
    if bounded_run 10 systemctl --user set-property --runtime -- "$_unit" "${_props[@]}" </dev/null >/dev/null 2>&1; then
        log_info "$tag: applied ${_props[*]} to the enclosing scope $_unit; its MemoryMax is kept (issue #16272)"
    else
        log_warn "$tag: could not apply ${_props[*]} to the enclosing scope $_unit; this launch keeps only the parent's limits (issue #16272)"
    fi
}

# LOOM_AGENT_SCOPE_WRAP is this library's documented side channel (see the
# header): written here, prepended to the launcher's final exec by callers in
# other files that the linter cannot see from this one.
# shellcheck disable=SC2034

loom_agent_scope_wrap() {
    local tag="$1" cli="$2" workspace="$3"
    shift 3
    local claude_limits=0
    if [[ "${1:-}" == --claude-limits ]]; then
        claude_limits=1
        shift
    fi
    LOOM_AGENT_SCOPE_WRAP=()
    LOOM_AGENT_SCOPE_OUTCOME=""
    LOOM_AGENT_SCOPE_UNIT_NAME=""

    if [[ "${LOOM_AGENT_SCOPE:-1}" == "0" ]]; then
        LOOM_AGENT_SCOPE_OUTCOME="disabled"
        return 0
    fi

    # Already inside a Loom agent scope (a sweep's worker launching a nested
    # worker): stay in it. A sibling scope would escape the parent's CPUQuota,
    # RuntimeMaxSec and MemoryMax, so the parent's budget must cover the child.
    LOOM_AGENT_SCOPE_PARENT_UNIT=""
    if loom_agent_scope_inside_scope; then
        LOOM_AGENT_SCOPE_OUTCOME="nested"
        # A parent that only supplied a memory scope (generic, Codex, native)
        # carries none of Claude's CPU, lifetime or task limits. Apply them to
        # that scope: the parent's MemoryMax stays, and the child's limits
        # are enforced as well. A parent that already has a CPUQuota is a
        # Claude scope and is left alone. Claude's wall-clock ceiling is
        # enforced on its own process tree under every parent kind.
        if [[ "$claude_limits" == 1 && -n "$LOOM_AGENT_SCOPE_PARENT_UNIT" ]]; then
            loom_agent_scope_nested_deadline "$tag" "$workspace" "$@" || return 1
            loom_agent_scope_tighten_parent "$tag" "$workspace" "$@"
        fi
        return 0
    fi

    # systemd-run reports exit 1 when it cannot execute the CLI. Leave
    # that launch to the caller so a missing CLI or a permission error
    # retains the shell's normal 127 or 126.
    if [[ -n "$cli" ]]; then
        local executable="$cli"
        if [[ "$cli" != */* ]]; then
            executable="$(type -P -- "$cli")" || executable=""
        fi
        [[ -f "$executable" && -x "$executable" ]] || return 0
    fi

    # shellcheck source=./systemd-user.sh
    source "$_loom_agent_scope_lib_dir/systemd-user.sh"
    if ! systemd_user_client_available systemd-run; then
        LOOM_AGENT_SCOPE_OUTCOME="no-systemd"
        return 0
    fi

    # MemoryMax (#11094): see the header. `requires-daemon: … optional`
    # means any non-0/3 exit leaves the scope unlimited, exactly as before.
    # shellcheck source=./locate-daemon-bin.sh
    source "$_loom_agent_scope_lib_dir/locate-daemon-bin.sh"
    local _mem_bin _mem_rc=0 _mem_max_mb
    # The self pin first, as the launcher that called us resolves it: the memory
    # policy must come from the executable that launched the worker.
    _mem_bin="$(loom_daemon_self_bin_override 2>/dev/null || loom_locate_daemon_bin "$workspace" 2>/dev/null || true)"
    _mem_max_mb="$([[ -n "$_mem_bin" ]] && "$_mem_bin" ram-scope-limit --workspace "$workspace" --probe)" || _mem_rc=$?
    local _oom_policy=continue
    if [[ "$claude_limits" == 1 && "$_mem_rc:$_mem_max_mb" == 0:[0-9]* ]]; then
        if systemd-run --user --scope --quiet -p "OOMPolicy=kill" -- true >/dev/null 2>&1; then
            _oom_policy="kill"
            log_info "$tag: scope OOMPolicy=kill (memory.oom.group=1; whole-scope atomic OOM kill alongside MemoryMax; issue #17367)"
        else
            log_warn "$tag: systemd rejected OOMPolicy=kill; falling back to OOMPolicy=continue (issue #17367)"
        fi
    fi

    local _props=(-p "OOMPolicy=${_oom_policy}" "$@")
    case "$_mem_rc:$_mem_max_mb" in
        0:[0-9]*) _props+=(-p "MemoryMax=${_mem_max_mb}M")
            log_info "$tag: scope MemoryMax=${_mem_max_mb}M (autonomous.agentMemoryMax=off or LOOM_SWEEP_MEMORY_MAX=0 disables; issue #11094)" ;;
        3:[0-9]*) log_warn "$tag: MemoryMax=${_mem_max_mb}M rejected by systemd (memory controller not delegated?); scope runs without a memory limit (issue #11094)" ;;
    esac

    # MemorySwapMax=0 (#16271): a scope that runs into its MemoryMax must be
    # killed, not swapped out — on a host with swap an unbounded scope would
    # otherwise push everyone else's pages into swap first. Probed on its own:
    # the scope probes below share this props array, so an unprobed property a
    # host rejects (cgroup v1 without swap accounting, a memory controller that
    # is not delegated) would fail BOTH probes and cost that host its CPUQuota
    # and OOMPolicy=continue as well.
    if systemd-run --user --scope --quiet -p "MemorySwapMax=0" -- true >/dev/null 2>&1; then
        _props+=(-p "MemorySwapMax=0")
    else
        log_warn "$tag: systemd rejected MemorySwapMax=0 (no swap accounting, or the memory controller is not delegated); the scope may use swap (issue #16271)"
    fi

    # requires-daemon: tasks-scope-limit optional   #17367 — an older binary omits TasksMax.
    local _tasks_max
    if [[ "$claude_limits" == 1 && -n "$_mem_bin" ]] \
        && _tasks_max="$("$_mem_bin" tasks-scope-limit --probe)" \
        && [[ "$_tasks_max" =~ ^[1-9][0-9]*$ ]]; then
        _props+=(-p "TasksMax=${_tasks_max}")
        log_info "$tag: scope TasksMax=${_tasks_max} (issue #17367)"
    fi

    # oom_score_adj (#16271): the kernel's OOM killer adds it to a process's
    # badness, so the higher a process's value the sooner it dies. The daemon's
    # unit holds 100 (daemon_start::render); this puts the agent at 200 so a
    # starved host kills the agent before the daemon that would relaunch it. An
    # unprivileged process may only RAISE its own value, and a child inherits
    # its parent's, so the raise belongs here: an agent spawned by a daemon at
    # 100 would otherwise sit level with it.
    local _oom_adj
    _oom_adj="$(cat /proc/self/oom_score_adj 2>/dev/null || echo 200)"
    if [[ "$_oom_adj" =~ ^-?[0-9]+$ ]] && (( _oom_adj < 200 )); then
        if echo 200 >/proc/self/oom_score_adj 2>/dev/null; then
            log_info "$tag: scope oom_score_adj=200 (daemon at 100; a starved host kills the agent first; issue #16271)"
        else
            log_warn "$tag: could not raise oom_score_adj to 200; under memory pressure the agent is not preferred over the daemon (issue #16271)"
        fi
    fi

    # A separate random suffix on the PROBE unit's own name keeps it from
    # ever colliding with the real unit this launch will create, however
    # quickly systemd garbage-collects the probe scope.
    local _slice="loom-agents.slice"
    local _unit="${LOOM_AGENT_SCOPE_UNIT:-loom-agent-$$-${RANDOM}${RANDOM}.scope}"
    local _probe_unit="loom-agent-probe-$$-${RANDOM}${RANDOM}.scope"
    local _scope_props=(--slice="$_slice")

    # Quiesce matches this description exactly. The default can expose the prompt in the CLI argv.
    local _scope_cmd=(systemd-run --user --scope --quiet "--description=Loom agent")
    # systemd 258 expands environment references in scope argv by default.
    # Ask the local runner's option parser so older runners keep their scope.
    if systemd-run --expand-environment=no --version >/dev/null 2>&1; then
        _scope_cmd+=(--expand-environment=no)
    fi

    # Probe with a trivial `true` first: a real scope create + teardown, so a
    # host that rejects the properties above (the "cpu" or "memory" controller
    # not delegated to the user manager) is detected here rather than by
    # replacing this process with a failing `systemd-run` at the real exec.
    if "${_scope_cmd[@]}" --unit="$_probe_unit" "${_scope_props[@]}" "${_props[@]}" -- true >/dev/null 2>&1; then
        LOOM_AGENT_SCOPE_WRAP=("${_scope_cmd[@]}" --unit="$_unit" "${_scope_props[@]}" "${_props[@]}" --)
        LOOM_AGENT_SCOPE_OUTCOME="enforced"
        LOOM_AGENT_SCOPE_UNIT_NAME="$_unit"
    elif "${_scope_cmd[@]}" "${_props[@]}" -- true >/dev/null 2>&1; then
        LOOM_AGENT_SCOPE_WRAP=("${_scope_cmd[@]}" "${_props[@]}" --)
        LOOM_AGENT_SCOPE_OUTCOME="unnamed"
    else
        LOOM_AGENT_SCOPE_OUTCOME="probe-failed"
    fi
    # systemd-run resolves the executable itself (first PATH hit by file mode)
    # and reports its own exit 1 when exec fails. `env` uses execvp, so lookup
    # falls through a stale entry point and 126/127 keep their meaning; it
    # execs in place, so the CLI's own status and pid are unchanged.
    if [[ -n "$cli" && -n "${LOOM_AGENT_SCOPE_WRAP[0]:-}" ]]; then
        LOOM_AGENT_SCOPE_WRAP+=(env --)
    fi
}
