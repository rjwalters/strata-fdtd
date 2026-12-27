#!/usr/bin/env bash
# config-resolver.sh — single resolver over the config tier chain (#4039,
# Epic #3835 Phase 2).
#
# Source this file (do not exec). Defines:
#
#   loom_resolve_config <repo_root>
#       Echoes the merged effective config JSON (compact, one line) for
#       repo_root, deep-merging the tier chain lowest to highest precedence.
#
#   loom_resolve_config_checked <repo_root> [prefix]
#       The same, for callers that cannot carry on without the config: on a
#       resolver failure, one diagnostic line (status + root) on stderr and
#       the resolver's status returned (#15873). See its own header.
#
#   loom_config_get <repo_root> <dotted.path> [default]
#       Echoes the value at a dotted key path (e.g.
#       "autonomous.workFinder.enabled") within the resolved effective
#       config, or `default` (empty string if omitted) when absent.
#
# Tier precedence (lowest -> highest; a higher tier overrides a lower one,
# key-by-key, via a recursive JSON merge — this is exactly jq's `*`
# operator, so the merge below IS the spec, not an approximation of it):
#
#   1. Private/shared defaults — $LOOM_CONFIG_DEFAULTS_FILE, else
#      ~/.local/share/loom/config/defaults.json. A no-op tier on every host
#      until Epic #3835 Phase 3 ships (the file doesn't exist yet anywhere).
#   2. Legacy    <repo_root>/.loom/config.json         — today's status quo.
#   3. Tracked   <repo_root>/.loom-project/project.json — new in #4039.
#   4. Fleet     <repo_root>/.loom-local/fleet-repo.json — the per-repo fleet
#                tier (#11738), written by the daemon's fleet sync from the
#                fleet store's repos[].config; beats the committed config.
#   5. Ignored   <repo_root>/.loom-local/local.json     — new in #4039.
#
# A missing/malformed file at ANY tier soft-fails to `{}` for that tier (it
# contributes nothing to the merge) — this never aborts the calling script.
# So does a file holding anything but exactly one JSON object, such as two
# concatenated objects (#15452).
# See docs/design/config-resolution-tiers.md for the full design and the
# `.loom-project/project.json` schema.
#
# Requires `jq`. When jq is unavailable, resolution soft-fails to '{}' (the
# same "all tiers absent" result callers already treat as fine) rather than
# erroring the caller.
#
# Mirrors loom-daemon/src/config_resolver.rs key-for-key so a shared fixture
# tree resolves identically from both languages (conformance test, fixture at
# defaults/scripts/tests/fixtures/config_resolver/). A third implementation,
# loom_tools/common/config_resolver.py, was part of this contract until #4970
# retired the Python `loom-tools` package.

LOOM_CONFIG_LEGACY_REL=".loom/config.json"
LOOM_CONFIG_PROJECT_REL=".loom-project/project.json"
LOOM_CONFIG_LOCAL_REL=".loom-local/local.json"
_LOOM_CONFIG_DEFAULTS_DEFAULT_REL=".local/share/loom/config/defaults.json"

# jq filter that accepts one tier, always run as `jq -c -s`: the slurped input
# is the tier's top-level values, so a tier contributes its content only when
# it is exactly one JSON object. Empty input, a non-object top level, and
# several top-level values (#15452) all give {}. Without the slurp, jq runs a
# filter once per value, and a file holding two objects yielded two objects
# for one tier -- both of which the merge then took. Malformed JSON still
# exits non-zero; the readers map that to {} as well.
_LOOM_CONFIG_TIER_FILTER='if length == 1 and (.[0] | type) == "object" then .[0] else {} end'

# _loom_config_private_defaults_path -> echoes the resolved private-defaults
# path honoring $LOOM_CONFIG_DEFAULTS_FILE. Echoes nothing when the env var
# is explicitly set to empty (tier disabled) or when $HOME is unset. The
# echoed path may not exist on disk — the caller's soft-read handles that.
_loom_config_private_defaults_path() {
    if [[ -n "${LOOM_CONFIG_DEFAULTS_FILE+set}" ]]; then
        # Explicitly set (possibly empty) -- empty disables the tier.
        echo -n "$LOOM_CONFIG_DEFAULTS_FILE"
        return 0
    fi
    if [[ -n "${HOME:-}" ]]; then
        echo "$HOME/$_LOOM_CONFIG_DEFAULTS_DEFAULT_REL"
    fi
}

# _loom_config_soft_read <path> -> echoes the file's JSON when it holds
# exactly one JSON object; echoes '{}' for a missing path, an unreadable
# file, malformed JSON, a non-object top level, or several top-level values.
# Never fails the caller.
_loom_config_soft_read() {
    local path="$1"
    if [[ -z "$path" ]] || [[ ! -f "$path" ]] || ! command -v jq >/dev/null 2>&1; then
        echo '{}'
        return 0
    fi
    local parsed
    if ! parsed=$(jq -c -s "$_LOOM_CONFIG_TIER_FILTER" "$path" 2>/dev/null); then
        echo '{}'
        return 0
    fi
    echo "$parsed"
}

# _loom_config_tracked_read <repo_root> <rel> -> like _loom_config_soft_read
# for a tracked tier, but reads the file from origin/HEAD (#10352) when
# repo_root is a git toplevel whose HEAD is a strict ancestor of origin/HEAD
# and <rel> has no local modification against HEAD -- a stale main checkout
# must not silently govern config. Any other case (non-git, no origin/HEAD,
# diverged, local edit) reads the working copy exactly as before. Mirrors
# default_branch_tier_text in loom-daemon/src/config_resolver.rs.
_loom_config_tracked_read() {
    local root="$1" rel="$2" top head remote text parsed
    if ! command -v jq >/dev/null 2>&1; then
        echo '{}'
        return 0
    fi
    if top=$(git -C "$root" rev-parse --show-toplevel 2>/dev/null) \
        && [[ "$(cd "$top" && pwd -P)" == "$(cd "$root" && pwd -P)" ]] \
        && head=$(git -C "$root" rev-parse --verify -q HEAD 2>/dev/null) \
        && remote=$(git -C "$root" rev-parse --verify -q origin/HEAD 2>/dev/null) \
        && [[ "$head" != "$remote" ]] \
        && git -C "$root" merge-base --is-ancestor HEAD origin/HEAD 2>/dev/null \
        && git -C "$root" diff --quiet HEAD -- "$rel" 2>/dev/null \
        && { [[ ! -e "$root/$rel" ]] || git -C "$root" cat-file -e "HEAD:$rel" 2>/dev/null; }; then
        text=$(git -C "$root" show "origin/HEAD:$rel" 2>/dev/null || true)
        if [[ -n "$text" ]] && parsed=$(printf '%s' "$text" | jq -c -s "$_LOOM_CONFIG_TIER_FILTER" 2>/dev/null); then
            echo "$parsed"
        else
            echo '{}'
        fi
        return 0
    fi
    _loom_config_soft_read "$root/$rel"
}

# loom_resolve_config <repo_root>
#
# Echoes the merged effective config JSON (compact, one line) by
# deep-merging the tier chain low -> high precedence.
loom_resolve_config() {
    local repo_root="$1"

    if ! command -v jq >/dev/null 2>&1; then
        echo '{}'
        return 0
    fi

    local defaults_path
    defaults_path=$(_loom_config_private_defaults_path)

    local tier_defaults tier_legacy tier_project tier_fleet tier_local
    tier_defaults=$(_loom_config_soft_read "$defaults_path")
    tier_legacy=$(_loom_config_tracked_read "$repo_root" "$LOOM_CONFIG_LEGACY_REL")
    tier_project=$(_loom_config_tracked_read "$repo_root" "$LOOM_CONFIG_PROJECT_REL")
    tier_fleet=$(_loom_config_soft_read "$repo_root/.loom-local/fleet-repo.json")
    tier_local=$(_loom_config_soft_read "$repo_root/$LOOM_CONFIG_LOCAL_REL")

    # Stream the tiers (low -> high precedence) to jq on stdin, never as
    # `--argjson` argv: Linux caps each argv string at MAX_ARG_STRLEN
    # (128 KiB) on execve, so a tier past that size failed with "Argument
    # list too long" (#15313). `printf` is a builtin, so no exec limit applies.
    printf '%s\n' "$tier_defaults" "$tier_legacy" "$tier_project" "$tier_fleet" "$tier_local" \
        | jq -c -s 'reduce .[] as $t ({}; . * $t)'
}

# loom_resolve_config_checked <repo_root> [prefix]
#
# loom_resolve_config for callers that cannot carry on without the config
# (#15793, #15873). On success it is the resolver itself: the same JSON on
# stdout, nothing on stderr. When the resolver fails (nonzero -- only jq
# itself makes it fail; a missing jq or a bad tier soft-fails), it prints
# exactly one diagnostic line to stderr,
#
#   <prefix>: config resolution failed (rc=<status>) for <root>; resync .loom/scripts or check jq
#
# leaves the resolver's own stderr (jq's) alone, and returns that status with
# nothing on stdout. A bare `$(loom_resolve_config ...)` gave the same failure
# three context-dependent shapes -- an exit with nothing naming the step, an
# empty config carried on with, or an App read as "not configured" -- so the
# caller states what the status means at the call site: `exit`/`return` for a
# hard site, `|| true` for a documented best-effort read. Never fall back to
# `{}` or a default here. <prefix> names the calling script in the diagnostic
# and defaults to this file's own name; an empty <repo_root> is the resolver's
# to interpret (`{}`) and is reported as `<empty>`.
loom_resolve_config_checked() {
    local repo_root="${1:-}" prefix="${2:-config-resolver}" cfg rc=0
    cfg=$(loom_resolve_config "$repo_root") || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        echo "$prefix: config resolution failed (rc=$rc) for ${repo_root:-<empty>}; resync .loom/scripts or check jq" >&2
        return "$rc"
    fi
    printf '%s\n' "$cfg"
}

# loom_config_get <repo_root> <dotted.path> [default]
#
# Resolve a single value from the effective merged config by dotted key
# path (e.g. "autonomous.workFinder.enabled"). Echoes `default` (empty
# string if omitted) when the path is absent, non-scalar, or jq is missing.
#
# Failure contract (#15321): when `loom_resolve_config` itself fails (nonzero),
# the getter returns that same status with empty stdout and lets the resolver's
# diagnostic reach stderr -- it does NOT fall back to `default`. The fallback
# applies only to a successful resolution that lacks the key.
loom_config_get() {
    local repo_root="$1"
    local dotted="$2"
    local default_val="${3:-}"

    if ! command -v jq >/dev/null 2>&1; then
        echo "$default_val"
        return 0
    fi

    # Fail closed (#15321): a resolver failure is not "key absent". Return the
    # resolver's status with nothing on stdout (its diagnostic already went to
    # stderr) instead of falling through to `default_val` with status 0. The
    # explicit `|| rc=$?` keeps this correct under `set -e` and when the caller
    # tests the getter in an `if` condition (where `set -e` is suspended).
    local effective resolve_rc=0
    effective=$(loom_resolve_config "$repo_root") || resolve_rc=$?
    if [[ $resolve_rc -ne 0 ]]; then
        return "$resolve_rc"
    fi

    # `try ... catch empty` guards against `dotted` indexing through a
    # non-object at some segment (e.g. "a.b" where "a" is a scalar) --
    # getpath() would otherwise raise and jq would exit non-zero, which
    # (via the `value=$(...)` assignment below) would trip a caller's
    # `set -e` and abort the whole script. Soft-fail to `default_val`
    # instead, exactly like a missing path.
    local value
    value=$(echo "$effective" | jq -r --arg dotted "$dotted" '
        ($dotted | split(".")) as $path
        | try getpath($path) catch null
        | if . == null then empty else . end
    ' 2>/dev/null)

    if [[ -z "$value" ]]; then
        echo "$default_val"
    else
        echo "$value"
    fi
}
