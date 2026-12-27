#!/bin/bash

# verify-install.sh - Checksum manifest for Loom installation verification
#
# Generates and verifies a SHA-256 checksum manifest (.loom/manifest.json)
# to detect post-installation drift (modified or missing files).
#
# Usage:
#   verify-install.sh                    # Auto: verify if manifest exists, generate if not
#   verify-install.sh generate           # Generate manifest
#   verify-install.sh generate --quiet   # Generate without output
#   verify-install.sh verify             # Verify against manifest (human-readable)
#   verify-install.sh verify --json      # Verify (machine-readable JSON)
#   verify-install.sh verify --quiet     # Verify (exit code only)
#   verify-install.sh --help             # Show help

set -euo pipefail

# Colors for output (only when stdout is a TTY)
if [[ -t 1 ]]; then
    RED='\033[0;31m'
    GREEN='\033[0;32m'
    YELLOW='\033[1;33m'
    BLUE='\033[0;34m'
    BOLD='\033[1m'
    NC='\033[0m'
else
    RED=''
    GREEN=''
    YELLOW=''
    BLUE=''
    BOLD=''
    NC=''
fi

# Exit codes
EXIT_OK=0
EXIT_DRIFT=1
EXIT_BAD_ARGS=2
EXIT_NO_MANIFEST=3
EXIT_ENV_ERROR=4
EXIT_SCHEMA_OUTDATED=5
EXIT_DANGLING_LINKS=6

# Manifest schema version.
#   v1: whole-file hash of every tracked path; file list derived from a
#       hard-coded directory walk (captured sibling-installer files).
#   v2 (issue #3600): file list derived from .loom/install-metadata.json
#       "installed_files" (Loom's ownership record, as the installer wrote
#       it); the top-level CLAUDE.md entry is hashed over its
#       <!-- BEGIN/END LOOM ORCHESTRATION --> region
#       only (recorded as "region": "loom-block"), so sibling edits outside
#       the Loom block no longer report drift. The list is not complete:
#       resync-installed.sh prunes retired entries (#14012) but never adds the
#       files a later release ships, so a file only that script delivered is
#       Loom-owned, unlisted, and not drift-tracked here (#15745).
#       An optional "links" map (issue #16391) records the managed directory
#       symlinks of a linked install (".loom/scripts": {"target": "..."}),
#       read from install-metadata.json's "installed_links"; it is omitted
#       entirely for a copy-mode install, whose manifest is unchanged.
# cmd_verify refuses to compare a manifest whose version != MANIFEST_VERSION
# and instructs the caller to regenerate, rather than reporting false drift.
MANIFEST_VERSION=2

# Loom section markers in the top-level CLAUDE.md (mirrors
# loom-daemon/src/init/scaffolding.rs LOOM_SECTION_START / LOOM_SECTION_END).
LOOM_SECTION_START='<!-- BEGIN LOOM ORCHESTRATION -->'
LOOM_SECTION_END='<!-- END LOOM ORCHESTRATION -->'

# Loom section markers in the top-level AGENTS.md (mirrors
# loom-daemon/src/init/scaffolding.rs AGENTS_SECTION_START / AGENTS_SECTION_END).
# A separate marker pair so CLAUDE.md and AGENTS.md regions never collide (#4479).
AGENTS_SECTION_START='<!-- BEGIN LOOM ORCHESTRATION (AGENTS) -->'
AGENTS_SECTION_END='<!-- END LOOM ORCHESTRATION (AGENTS) -->'

# The installation this command generates for or verifies, through the shared
# resolver: $LOOM_PROJECT_ROOT, else the cwd's git root (a linked worktree
# resolves to itself). Works from any subdirectory.
# shellcheck source=lib/repo-root.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/repo-root.sh"
project_root() {
    _find_repo_root && return 0
    echo "Error: no project root: not in a git repository and LOOM_PROJECT_ROOT is not set" >&2
    return 1
}

# Detect SHA-256 command (portable across macOS/Linux)
detect_sha_cmd() {
    if command -v shasum &>/dev/null; then
        echo "shasum -a 256"
    elif command -v sha256sum &>/dev/null; then
        echo "sha256sum"
    else
        echo "Error: No SHA-256 command found (need shasum or sha256sum)" >&2
        return 1
    fi
}

# Compute SHA-256 of a file, output just the hash. The file is read through
# standard input, never named on the command line: for a name that needs
# escaping (it contains a newline or a backslash), shasum and sha256sum
# prefix their output line with a backslash, which would reach the manifest
# as an invalid JSON escape (#16865).
compute_sha256() {
    local file="$1"
    $SHA_CMD < "$file" | awk '{print $1}'
}

# Show help
show_help() {
    cat <<EOF
${BLUE}verify-install.sh - Loom installation checksum manifest${NC}

${BOLD}USAGE:${NC}
    verify-install.sh                    Auto: verify or generate
    verify-install.sh generate           Generate manifest
    verify-install.sh generate --quiet   Generate without output
    verify-install.sh verify             Verify against manifest
    verify-install.sh verify --json      Machine-readable output
    verify-install.sh verify --quiet     Exit code only
    verify-install.sh check-links        Check intra-repo links resolve (#4097)
    verify-install.sh check-links --quiet  Exit code only
    verify-install.sh --help             Show this help

${BOLD}DESCRIPTION:${NC}
    Generates a SHA-256 checksum manifest (.loom/manifest.json) of all
    Loom-owned installation files. The manifest can then be used to
    detect post-installation drift (modified or missing files).

${BOLD}TRACKED FILE SET:${NC}
    The file list is derived from .loom/install-metadata.json
    "installed_files" (Loom's ownership record, as the installer wrote
    it) intersected with the files actually present on disk. The list is
    not complete: resync-installed.sh prunes retired entries (#14012) but
    never adds the files a later release ships, so a file only that script
    delivered is Loom-owned, unlisted, and not drift-tracked (#15745). Files a
    sibling installer added (e.g. .claude/agents/<other-tool>-*.md) are never
    tracked. When the metadata file is absent (pre-#3450 installs), a legacy
    directory walk is used instead, with a stderr warning.

    The top-level CLAUDE.md and AGENTS.md are hashed over their
    ${LOOM_SECTION_START} ... ${LOOM_SECTION_END}
    (and the AGENTS-specific) marker region only, so sibling edits outside
    the Loom block do not report drift. All other files are hashed whole.

    verify mode also asserts each region-scoped file's BEGIN/END marker
    pair is well-formed (exactly one of each, in order) independent of the
    hash comparison, so a missing, duplicated, or malformed marker pair is
    always flagged -- even one baked into the manifest at generate time.

    verify also fails on an installed_files entry for a Loom-shipped path
    (.loom/{hooks,scripts,roles,docs,runtimes,bin}/*, .claude/commands/loom/*,
    the biome configs) that has no file on disk. Install-once files and the
    runtime denylist below are never flagged for being absent.

    Linked installs (issue #16391): a managed directory delivered as a
    symlink (.loom/scripts -> /opt/agent-tools/loom/stable/scripts) is
    recorded in install-metadata.json "installed_links" instead of as files.
    generate writes it to an optional "links" map in the manifest (so a
    linked consumer with an empty installed_files still generates), and
    verify requires each one to be a symlink, to point where it was recorded
    to point, not to dangle, and to resolve to a directory -- a missing,
    repointed, dangling, or non-directory link target is drift. Files reached
    through such a link are never hashed or walked -- and only through such a
    link: a symlinked directory install-metadata.json does not record (a
    copy-mode repo pointing .claude/commands at its own .agents/commands) is
    the consumer's own, so the files beneath it are hashed and
    presence-checked like any other (#16726).

${BOLD}NOT TRACKED (runtime/user/merge-target files):${NC}
    .loom/config.json              Local terminal config
    .loom/daemon-state.json        Daemon runtime state
    .loom/manifest.json            This manifest
    .loom/install-metadata.json    Install ownership record
    .loom/progress/                Shepherd progress
    .loom/worktrees/               Git worktrees
    .gitignore                     Consumer-merged ignore rules
    package.json                   Project package config

${BOLD}EXIT CODES:${NC}
    0    generate succeeded, or verify found no drift
    1    verify found modified, missing, marker-malformed, or listed-but-absent
         files, or a broken managed symlink (missing, repointed, dangling)
    2    Invalid arguments
    3    Manifest not found (verify mode)
    4    Environment error (not a git repo, no SHA command, or check-links
         could not extract the link targets)
    5    Manifest schema outdated (verify mode) — run generate
    6    Dangling intra-repo link(s) found (check-links mode)

${BOLD}EXAMPLES:${NC}
    # After installation, generate a manifest
    ./.loom/scripts/verify-install.sh generate

    # Later, check for drift
    ./.loom/scripts/verify-install.sh verify

    # In CI, check exit code only
    ./.loom/scripts/verify-install.sh verify --quiet
    echo \$?  # 0 = clean, 1 = drift

    # Check that every installed .md file's intra-repo links resolve
    ./.loom/scripts/verify-install.sh check-links
EOF
}

# Return the region-scoped-hashing tag for merge-target root docs, empty string
# for every other path (whole-file hashing). Only the repo-root CLAUDE.md and
# AGENTS.md are merge targets (their Loom-managed marker block is hashed, so
# consumer edits outside it don't report drift); .loom/CLAUDE.md and
# .loom/AGENTS.md are fully Loom-owned and hashed whole (#4479).
region_for_path() {
    if [[ "$1" == "CLAUDE.md" ]]; then
        echo "loom-block"
    elif [[ "$1" == "AGENTS.md" ]]; then
        echo "loom-block-agents"
    else
        echo ""
    fi
}

# Runtime / user-mutable / merge-target files that Loom installs (so they
# appear in install-metadata.json) but must NOT be checksum-tracked: verifying
# them would report drift on every legitimate consumer edit. Returns 0 (match)
# for paths to exclude from the tracked set.
is_untracked_runtime_file() {
    case "$1" in
        .loom/config.json) return 0 ;;
        .loom/daemon-state.json) return 0 ;;
        .loom/manifest.json) return 0 ;;
        .loom/install-metadata.json) return 0 ;;
        .loom/progress/*) return 0 ;;
        .loom/worktrees/*) return 0 ;;
        .gitignore) return 0 ;;
        package.json) return 0 ;;
        *) return 1 ;;
    esac
}

# Loom-shipped paths: the surfaces resync-installed.sh re-copies from defaults/
# on every run -- its pure-copy surfaces, plus .claude/commands/loom/, the
# surface the report behind #15714 named. An entry for one of these with no
# file on disk is a defect that tooling repairs -- resync restores a file
# still shipped and prunes an entry retired upstream -- so `verify` fails on
# it (#15714). Everything else (install-once files such as .github/workflows/*,
# .codex/config.toml, .claude/settings.json, root CLAUDE.md) is the consumer's
# to keep or delete after install and resync never touches those entries, so
# their absence is never flagged. The runtime denylist above is honored by the
# caller.
is_loom_shipped_path() {
    case "$1" in
        .loom/hooks/*|.loom/scripts/*|.loom/roles/*|.loom/docs/*|.loom/runtimes/*|.loom/bin/*|.loom/biome.jsonc|.claude/biome.jsonc|.claude/commands/loom/*)
            return 0
            ;;
        *) return 1
            ;;
    esac
}

# JSON-escape a string per RFC 8259 (backslash, double quote, and all U+0001..
# U+001F control characters) using bash builtins only so `generate` has no hard
# jq dependency and still emits valid JSON for any filesystem path.
json_escape_string() {
    local j="$1" c ch
    j="${j//\\/\\\\}"
    j="${j//\"/\\\"}"
    j="${j//$'\b'/\\b}"
    j="${j//$'\f'/\\f}"
    j="${j//$'\n'/\\n}"
    j="${j//$'\r'/\\r}"
    j="${j//$'\t'/\\t}"
    for c in 01 02 03 04 05 06 07 0b 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f; do
        printf -v ch "\\x$c"
        j="${j//"$ch"/\\u00$c}"
    done
    printf '%s' "$j"
}

# The structural reader for .loom/install-metadata.json -- file list, managed
# links and top-level fields -- is shared with the installer-side helpers in
# scripts/install/manifest.sh (#16787), so it lives in a library beside this
# script rather than inline here.
# shellcheck source=lib/install-metadata-json.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/install-metadata-json.sh"

# Parse the "installed_files" JSON array from install-metadata.json into
# NUL-delimited target-relative paths.
parse_installed_files_nul() {
    _parse_metadata_json files "$1"
}

# Parse the "installed_links" array from install-metadata.json (linked
# installs, issue #16391) into NUL-delimited "<path>\0<target>\0" pairs.
# Absent or empty field (every copy-mode install) -> no output.
parse_installed_links_nul() {
    _parse_metadata_json links "$1"
}

# Read a top-level string field from install-metadata.json structurally.
read_metadata_string() {
    _parse_metadata_json field "$1" "$2"
}

# Return 0 when <repo-relative path> is a strict descendant of a directory
# recorded in install-metadata.json "installed_links" -- i.e. it is reached
# through a managed link (issue #16391), which `verify` checks as a link and
# whose files belong to the host install, not to this repo's manifest. The
# recorded link paths are those load_managed_links put in MANAGED_LINK_PATHS.
#
# Only a RECORDED link exempts, and nothing here probes the filesystem for
# symlinks: a directory link the consumer owns (a copy-mode repo pointing
# .claude/commands at its own .agents/commands) is not a managed install.
# Asking "is some ancestor a symlink?" instead skipped such a file from both
# the checksum manifest and the missing-file check (#16726).
has_managed_link_ancestor() {
    local rel="$1"
    rel="${rel#./}"
    rel="${rel%/}"
    [[ -n "$rel" && "$rel" != "/" && "$rel" != "." && ${#MANAGED_LINK_PATHS[@]} -gt 0 ]] || return 1
    local link_path
    for link_path in "${MANAGED_LINK_PATHS[@]}"; do
        link_path="${link_path#./}"
        link_path="${link_path%/}"
        [[ -n "$link_path" ]] || continue
        [[ "$rel" == "$link_path"/* ]] && return 0
    done
    return 1
}

# Load the link paths install-metadata.json "installed_links" records into the
# MANAGED_LINK_PATHS array, read from the NUL-delimited parse so a path with
# whitespace or a newline survives intact (#16677). Empty for a copy-mode
# install and when the metadata is absent.
MANAGED_LINK_PATHS=()
load_managed_links() {
    local root="$1"
    local metadata_path="$root/.loom/install-metadata.json"
    local lp lt
    MANAGED_LINK_PATHS=()
    [[ -f "$metadata_path" ]] || return 0
    while IFS= read -r -d '' lp && IFS= read -r -d '' lt; do
        [[ -n "$lp" ]] && MANAGED_LINK_PATHS+=("$lp")
    done < <(parse_installed_links_nul "$metadata_path")
    return 0
}

# `find` below a walked directory of collect_tracked_files_walk, printing
# NUL-separated matches. A directory that is itself a symlink (linked install,
# issue #16391) is never walked: the files behind it belong to the shared host
# install the link points at, not to this repo's manifest.
find_under() {
    local root="$1" dir="$2"
    shift 2
    [[ -L "$root/$dir" ]] && return 0
    find "$root/$dir" "$@" -print0 2>/dev/null || true
}

# Emit NUL-delimited sorted unique strings from arguments (portable across
# Linux and macOS without GNU-only `sort -z`).
#
# The shell-only branch (neither jq nor python3) must sort with `sort`, which
# only knows newline-terminated records; passing the arguments as lines cut a
# path at each embedded newline (#16865). It first applies an order-preserving
# escape -- newline becomes 0x0B 0x01, 0x0B becomes 0x0B 0x02 -- so no line
# contains a newline and a C-locale `sort -u` orders the escaped lines exactly
# as it orders the original bytes: 0x0B is newline's successor in byte order,
# so each escape lands where the byte it replaced would sort. Decoding goes
# through a third marker (0x0B 0x03) so that undoing one escape cannot forge
# the other.
emit_sorted_unique_nul() {
    [[ $# -eq 0 ]] && return 0
    if command -v jq &>/dev/null; then
        printf '%s\0' "$@" | jq -Rsj 'split("\u0000")[:-1] | unique[] | (., "\u0000")'
        return 0
    fi
    if command -v python3 &>/dev/null; then
        printf '%s\0' "$@" | python3 -c '
import sys
paths = sys.stdin.buffer.read().split(b"\0")[:-1]
for path in sorted(set(paths)):
    sys.stdout.buffer.write(path + b"\0")
'
        return 0
    fi
    local nl=$'\n' esc=$'\x0b' item
    local mark_nl="$esc"$'\x01' mark_esc="$esc"$'\x02' held="$esc"$'\x03'
    local encoded=()
    for item in "$@"; do
        item=${item//"$esc"/$mark_esc}
        encoded+=("${item//"$nl"/$mark_nl}")
    done
    # C locale throughout: byte order for `sort`, and for `read`, which in a
    # multibyte locale treats a truncated character ending a line as
    # incomplete and swallows the newline after it.
    (
        export LC_ALL=C
        printf '%s\n' "${encoded[@]}" | sort -u |
            while IFS= read -r item; do
                item=${item//"$mark_esc"/$held}
                item=${item//"$mark_nl"/$nl}
                item=${item//"$held"/$esc}
                printf '%s\0' "$item"
            done
    )
}

# Legacy fallback: hard-coded directory walk (pre-#3450 installs, or when
# install-metadata.json is absent/empty). This is the historical behavior and
# intentionally still captures .claude/agents/*.md by glob — it is only reached
# when Loom's ownership manifest is unavailable.
collect_tracked_files_walk() {
    local root="$1"
    local files=()

    # .loom/roles/*.md and *.json
    while IFS= read -r -d '' f; do
        files+=("${f#"$root"/}")
    done < <(find_under "$root" .loom/roles -maxdepth 1 -type f \( -name "*.md" -o -name "*.json" \))

    # .loom/scripts/* (recursive, all files)
    while IFS= read -r -d '' f; do
        files+=("${f#"$root"/}")
    done < <(find_under "$root" .loom/scripts -type f)

    # .loom/docs/*
    while IFS= read -r -d '' f; do
        files+=("${f#"$root"/}")
    done < <(find_under "$root" .loom/docs -type f)

    # .claude/commands/loom/*.md
    while IFS= read -r -d '' f; do
        files+=("${f#"$root"/}")
    done < <(find_under "$root" .claude/commands/loom -maxdepth 1 -type f -name "*.md")

    # .claude/agents/*.md
    while IFS= read -r -d '' f; do
        files+=("${f#"$root"/}")
    done < <(find_under "$root" .claude/agents -maxdepth 1 -type f -name "*.md")

    # .claude/settings.json
    if [[ -f "$root/.claude/settings.json" ]]; then
        files+=(".claude/settings.json")
    fi

    # .github/labels.yml
    if [[ -f "$root/.github/labels.yml" ]]; then
        files+=(".github/labels.yml")
    fi

    # .github/ISSUE_TEMPLATE/*
    while IFS= read -r -d '' f; do
        files+=("${f#"$root"/}")
    done < <(find "$root/.github/ISSUE_TEMPLATE" -type f -print0 2>/dev/null || true)

    # .github/workflows/ - no workflows installed by default
    # (label-external-issues.yml moved to optional in #3098)

    # Top-level docs
    if [[ -f "$root/CLAUDE.md" ]]; then
        files+=("CLAUDE.md")
    fi
    if [[ -f "$root/AGENTS.md" ]]; then
        files+=("AGENTS.md")
    fi
    if [[ -f "$root/.loom/CLAUDE.md" ]]; then
        files+=(".loom/CLAUDE.md")
    fi
    if [[ -f "$root/.loom/AGENTS.md" ]]; then
        files+=(".loom/AGENTS.md")
    fi
    if [[ -f "$root/.loom/README.md" ]]; then
        files+=(".loom/README.md")
    fi

    # CLI wrapper
    if [[ -f "$root/loom" ]]; then
        files+=("loom")
    fi

    # Output sorted, NUL-delimited
    [[ ${#files[@]} -eq 0 ]] && return 0
    emit_sorted_unique_nul "${files[@]}"
}

# Return 0 if install-metadata.json records at least one managed symlink.
has_tracked_links() {
    local root="$1"
    local metadata_path="$root/.loom/install-metadata.json"
    [[ -f "$metadata_path" ]] || return 1
    local lp lt
    if IFS= read -r -d '' lp < <(parse_installed_links_nul "$metadata_path") && [[ -n "$lp" ]]; then
        return 0
    fi
    return 1
}

# Collect all tracked file paths (relative to repo root), NUL-delimited, sorted.
#
# Primary path (issue #3600): derive the list from .loom/install-metadata.json
# "installed_files" (Loom's ownership record, as the installer wrote it and
# not complete -- resync-installed.sh never extends it, #15745), intersected
# with files present on disk and minus the runtime/merge-target denylist. This
# means files a sibling installer added (e.g. Anvil's
# .claude/agents/anvil-*.md) never enter the manifest. Falls back to the legacy
# directory walk (with a warning) when the metadata is absent or yields no
# usable entries.
#
# Linked install (issue #16391): an installed_files entry reached through a
# managed link RECORDED in "installed_links" is skipped -- `[[ -f ]]` is TRUE
# through the link, and hashing would read the host install's copy. When the
# metadata records managed links, an empty file set is a final answer (the
# links are what `verify` checks), not a pre-#3450 install to walk. A
# symlinked directory the metadata does NOT record exempts nothing
# (#16726): has_managed_link_ancestor.
collect_tracked_files_nul() {
    local root="$1"
    local metadata_path="$root/.loom/install-metadata.json"

    local files=()
    local had_installed=false
    if [[ -f "$metadata_path" ]]; then
        load_managed_links "$root"
        local rel
        while IFS= read -r -d '' rel; do
            [[ -z "$rel" ]] && continue
            had_installed=true
            is_untracked_runtime_file "$rel" && continue
            has_managed_link_ancestor "$rel" && continue
            # Nothing to hash for an entry with no file; `verify` reports
            # those separately when the path is Loom-shipped (#15714).
            [[ -f "$root/$rel" ]] || continue
            files+=("$rel")
        done < <(parse_installed_files_nul "$metadata_path")

        if [[ "$had_installed" == "true" && ${#files[@]} -gt 0 ]]; then
            emit_sorted_unique_nul "${files[@]}"
            return 0
        fi
    fi

    if has_tracked_links "$root"; then
        return 0
    fi

    # Fallback: metadata missing or empty (pre-#3450 install).
    echo "Warning: .loom/install-metadata.json missing or has no installed_files;" \
          "falling back to legacy directory walk (pre-#3450 install?)." \
          "Sibling-installer files may be captured; re-run install to refresh metadata." >&2
    collect_tracked_files_walk "$root"
}

# Collect the managed directory symlinks a linked install recorded
# (issue #16391) as NUL-delimited "<path>\0<target>\0" pairs, in file order.
# Empty for every copy-mode install (no "installed_links" field).
collect_tracked_links_nul() {
    local root="$1"
    local metadata_path="$root/.loom/install-metadata.json"
    [[ -f "$metadata_path" ]] || return 0
    parse_installed_links_nul "$metadata_path"
}

# ----------------------------------------------------------------------------
# Intra-repo link checker (issue #4097)
#
# Loom-installed markdown files link to other Loom-installed files (role
# siblings, `.loom/docs/*`, etc.). A packaging gap — a target referenced by a
# shipped file but never itself shipped (e.g. `defaults/roles/` missing
# `judge-reference.md`) — is invisible to the checksum manifest above, which
# only verifies files that WERE installed against themselves. This check
# resolves every intra-repo link found in every installed `.md` file against
# the install root and fails if any target is missing, so a packaging gap
# surfaces at install time instead of in a downstream consumer audit.
#
# Two reference forms are checked (see #4097's inventory — a `](...)`-only
# regex misses the second form entirely):
#   1. Markdown links:        [text](target)
#   2. Backtick-only paths:   `.loom/docs/build-gate.md` (no [...]() wrapper;
#      written relative to the install root, e.g. `.loom/roles/foo.md`,
#      `.claude/commands/loom/foo.md`).
#
# External links (http(s)://, mailto:), pure in-page anchors (#foo), and
# anchors on an otherwise-resolved target (#anchor suffix) are not checked —
# only the intra-repo filesystem path.
# ----------------------------------------------------------------------------

# Emit the numeric file ID on its own line, then any unfenced lines that
# contain the requested delimiter. A candidate always contains punctuation,
# so it cannot be mistaken for an ID. Filenames never enter this stream.
emit_link_candidates() {
    local delimiter="$1" n=0 rel
    shift
    # Keep the 1-based ID with its relative path, even through NUL-delimited
    # batches split by xargs to fit the host's argument limit.
    for rel in "$@"; do
        n=$((n + 1))
        printf '%s/%s\0' "$n" "$rel"
    done | xargs -0 -n 200 awk -v delimiter="$delimiter" '
        BEGIN {
            for (i = 1; i < ARGC; i++) {
                slash = index(ARGV[i], "/")
                file = "./" substr(ARGV[i], slash + 1)
                file_numbers[file] = substr(ARGV[i], 1, slash - 1)
                ARGV[i] = file
            }
        }
        FNR == 1 { infence = 0; print file_numbers[FILENAME] }
        /^[[:space:]]*(```|~~~)/ { infence = 1 - infence; next }
        !infence && index($0, delimiter) { print }
    '
}

# A document can have zero links of either form. Keep actual grep errors.
grep_link_lines() {
    local status=0
    grep "$@" || status=$?
    [[ $status -le 1 ]] || return "$status"
}

# Emit "<file number><TAB><target>". Keep grep's native range and word
# semantics in the caller's locale for both forms, including backtick paths
# such as `.loom/docs/café.md` in locales where é collates within [A-Za-z].
emit_link_targets() (
    cd -- "$1" || return 1
    shift
    # Keep file IDs through both matchers. A stable sort groups the results by
    # file, preserving Markdown links before backtick paths and the original
    # order within each form.
    {
        emit_link_candidates '](' "$@" |
            grep_link_lines -aoE -e '^[0-9]+$' -e '\]\([^)]+\)' || return $?
        emit_link_candidates '`.' "$@" |
            grep_link_lines -aviw create |
            grep_link_lines -aoE -e '^[0-9]+$' -e '`\.(loom|claude|codex|github)/[A-Za-z0-9_./-]+\.md(#[A-Za-z0-9_-]+)?`'
    } | LC_ALL=C awk '
        /^[0-9]+$/ { file_id = $0; next }
        /^`/ { print file_id "\t" substr($0, 2, length($0) - 2); next }
        {
            target = substr($0, 3, length($0) - 3)
            sub(/ "[^"]*"$/, "", target)
            print file_id "\t" target
        }
    ' | LC_ALL=C sort -s -k1,1n
)

# Resolve a single `target` (as found in `source_rel`, a repo-root-relative
# path) against `root`. Returns 0 if it resolves, 1 if it's dangling.
resolve_link_target() {
    local root="$1" source_rel="$2" target="$3"

    case "$target" in
        http://*|https://*|mailto:*|"") return 0 ;;   # external / empty
        \#*) return 0 ;;                               # pure in-page anchor
    esac

    target="${target%%#*}"          # strip a trailing #anchor fragment
    [[ -z "$target" ]] && return 0  # was anchor-only

    local resolved
    if [[ "$target" == /* ]]; then
        # Root-relative (rare, but handle it rather than mis-resolving it).
        resolved="$root$target"
    elif [[ "$target" == .loom/* || "$target" == .claude/* || "$target" == .codex/* || "$target" == .github/* ]]; then
        # Backtick-only references (and some markdown links) are written
        # relative to the install root, not the source file's directory —
        # they mirror the *installed* path, e.g. `.loom/docs/build-gate.md`.
        resolved="$root/$target"
    else
        # A true relative markdown link — resolve from the source file's dir.
        local src_dir
        src_dir="$(dirname "$root/$source_rel")"
        resolved="$src_dir/$target"
    fi

    # A directory target is satisfied if anything lives beneath it.
    if [[ -d "$resolved" ]]; then
        # `-L` (issue #16391): a managed directory reached through a symlink
        # (linked install) is a directory to the shell but a symlink to `find`,
        # which without -L reports the link itself and descends into nothing --
        # so every directory target behind a link read as dangling.
        [[ -n "$(find -L "$resolved" -type f -print -quit 2>/dev/null)" ]]
        return $?
    fi

    [[ -e "$resolved" ]]
}

# Check every intra-repo link in every installed .md file. Prints a summary
# (unless --quiet) and returns EXIT_OK, EXIT_DANGLING_LINKS, or
# EXIT_ENV_ERROR when the link targets cannot be extracted (no link is
# reported as dangling or resolved on a failed extraction).
cmd_check_links() {
    local quiet="${1:-}"
    local root
    root=$(project_root) || return $EXIT_ENV_ERROR

    # The files to check, in collect order. An array rather than a stream so
    # that each extracted link record can name its file by position
    # (emit_link_targets).
    local dangling=()
    local checked=0
    local md_files=()
    local rel
    while IFS= read -r -d '' rel; do
        [[ -z "$rel" ]] && continue
        [[ "$rel" == *.md ]] || continue
        [[ -f "$root/$rel" ]] || continue
        checked=$((checked + 1))
        md_files+=("$rel")
    done < <(collect_tracked_files_nul "$root")

    if [[ ${#md_files[@]} -gt 0 ]]; then
        local records status=0
        records=$(mktemp "${TMPDIR:-/tmp}/loom-check-links.XXXXXX") || {
            echo "Error: cannot create a temporary file under ${TMPDIR:-/tmp} for the link check" >&2
            return $EXIT_ENV_ERROR
        }
        emit_link_targets "$root" "${md_files[@]}" > "$records" || status=$?
        if [[ "$status" -eq 0 ]]; then
            # C locale for `read` (as in emit_sorted_unique_nul): in a
            # multibyte locale a truncated character ending a line reads as
            # incomplete, and the newline after it is swallowed into the record.
            local LC_ALL=C
            local line idx target
            while IFS= read -r line; do
                idx="${line%%$'\t'*}"
                target="${line#*$'\t'}"
                resolve_link_target "$root" "${md_files[idx-1]}" "$target" \
                    || dangling+=("${md_files[idx-1]} -> $target")
            done < "$records"
        fi
        rm -f -- "$records"
        if [[ "$status" -ne 0 ]]; then
            echo "Error: could not extract the intra-repo link targets (exit $status); no link was checked" >&2
            return $EXIT_ENV_ERROR
        fi
    fi

    if [[ ${#dangling[@]} -eq 0 ]]; then
        if [[ "$quiet" != "--quiet" ]]; then
            echo -e "${GREEN}✓ All intra-repo links resolve${NC} ($checked file(s) checked)"
        fi
        return $EXIT_OK
    fi

    if [[ "$quiet" != "--quiet" ]]; then
        echo -e "${RED}✗ ${#dangling[@]} dangling link(s) found:${NC}" >&2
        local d
        for d in "${dangling[@]}"; do
            echo "  $d" >&2
        done
    fi
    return $EXIT_DANGLING_LINKS
}

# Emit the hashable bytes for an entry to stdout, honoring region rules.
# For region "loom-block", emit only the CLAUDE.md Loom marker region
# (inclusive); for "loom-block-agents", the AGENTS.md marker region. For
# whole-file entries, cat the file verbatim.
emit_hashable_content() {
    local full_path="$1"
    local region="$2"
    if [[ "$region" == "loom-block" ]]; then
        sed -n "/${LOOM_SECTION_START}/,/${LOOM_SECTION_END}/p" "$full_path"
    elif [[ "$region" == "loom-block-agents" ]]; then
        sed -n "/${AGENTS_SECTION_START}/,/${AGENTS_SECTION_END}/p" "$full_path"
    else
        cat "$full_path"
    fi
}

# Compute "<sha256> <byte-size>" for an entry, honoring the region rule.
# Whole-file entries hash the raw file bytes (identical to `shasum`); region
# entries hash the extracted marker block. Both generate and verify call this,
# so the two sides always agree.
compute_entry_digest() {
    local full_path="$1"
    local region="$2"
    local sha size
    if [[ -n "$region" ]]; then
        local block
        block=$(emit_hashable_content "$full_path" "$region")
        sha=$(printf '%s' "$block" | $SHA_CMD | awk '{print $1}')
        size=$(printf '%s' "$block" | wc -c | tr -d '[:space:]')
    else
        sha=$(compute_sha256 "$full_path")
        size=$(wc -c < "$full_path" | tr -d '[:space:]')
    fi
    # Trailing newline is required: callers use `read`, which returns non-zero
    # on EOF-without-newline and would abort under `set -e`.
    printf '%s %s\n' "$sha" "$size"
}

# Return "<BEGIN>\t<END>" for a region name, or empty for an unrecognized one.
# Single source of truth for the region->marker-pair mapping, shared by
# emit_hashable_content (implicitly, via the two branches above) and
# check_marker_integrity below.
markers_for_region() {
    case "$1" in
        loom-block) printf '%s\t%s\n' "$LOOM_SECTION_START" "$LOOM_SECTION_END" ;;
        loom-block-agents) printf '%s\t%s\n' "$AGENTS_SECTION_START" "$AGENTS_SECTION_END" ;;
        *) return 1 ;;
    esac
}

# Assert a managed marker block is well-formed: exactly one BEGIN and one END
# marker, BEGIN preceding END. This is deliberately INDEPENDENT of hash-based
# drift detection (issue #6195): a file whose markers are already missing,
# duplicated, or out of order at `generate` time bakes that malformed
# extraction into the manifest's recorded hash, so a hash-only comparison can
# never flag it -- every later `verify` against the same still-malformed file
# reports a clean match. Running this structural check against the current
# on-disk file every time closes that gap. Prints nothing on success; prints a
# one-line problem description on failure. Returns 0/1 accordingly.
check_marker_integrity() {
    local full_path="$1"
    local begin="$2"
    local end="$3"

    local begin_count end_count
    begin_count=$(grep -Fc -- "$begin" "$full_path" 2>/dev/null || true)
    end_count=$(grep -Fc -- "$end" "$full_path" 2>/dev/null || true)
    begin_count=${begin_count:-0}
    end_count=${end_count:-0}

    if [[ "$begin_count" -eq 0 && "$end_count" -eq 0 ]]; then
        echo "missing marker block (no BEGIN or END marker found)"
        return 1
    elif [[ "$begin_count" -eq 0 ]]; then
        echo "missing BEGIN marker (END marker present with no matching BEGIN)"
        return 1
    elif [[ "$end_count" -eq 0 ]]; then
        echo "missing END marker (BEGIN marker present with no matching END)"
        return 1
    elif [[ "$begin_count" -gt 1 || "$end_count" -gt 1 ]]; then
        echo "duplicated marker(s) (${begin_count}x BEGIN, ${end_count}x END -- expected exactly 1 of each)"
        return 1
    fi

    local begin_line end_line
    begin_line=$(grep -Fn -- "$begin" "$full_path" | head -1 | cut -d: -f1)
    end_line=$(grep -Fn -- "$end" "$full_path" | head -1 | cut -d: -f1)
    if [[ "$begin_line" -ge "$end_line" ]]; then
        echo "malformed order (END marker at line $end_line appears at or before BEGIN marker at line $begin_line)"
        return 1
    fi

    return 0
}

# Generate manifest
cmd_generate() {
    local quiet=false
    if [[ "${1:-}" == "--quiet" ]]; then
        quiet=true
    fi

    local root
    root=$(project_root) || exit $EXIT_ENV_ERROR

    local manifest_path="$root/.loom/manifest.json"
    local tmp_path="${manifest_path}.tmp"

    # Ensure .loom directory exists
    mkdir -p "$root/.loom"

    # Collect files into an array via NUL-delimited stream so paths with
    # spaces, brackets, quotes, pipes, or control characters stay intact.
    local tracked_files=()
    local rel_path
    while IFS= read -r -d '' rel_path; do
        [[ -z "$rel_path" ]] && continue
        tracked_files+=("$rel_path")
    done < <(collect_tracked_files_nul "$root")

    # Collect the managed directory symlinks of a linked install (issue
    # #16391) into parallel arrays; empty for every copy-mode install.
    local link_paths=() link_targets=()
    local lp lt
    while IFS= read -r -d '' lp && IFS= read -r -d '' lt; do
        [[ -z "$lp" ]] && continue
        link_paths+=("$lp")
        link_targets+=("$lt")
    done < <(collect_tracked_links_nul "$root")

    # A linked consumer may legitimately have no hashable file at all (an
    # empty installed_files), so only "no files AND no links" is an error.
    if [[ ${#tracked_files[@]} -eq 0 && ${#link_paths[@]} -eq 0 ]]; then
        echo "Error: No tracked files found. Is Loom installed?" >&2
        exit $EXIT_ENV_ERROR
    fi

    local file_count=${#tracked_files[@]}
    local link_count=${#link_paths[@]}
    local generated_at
    generated_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)

    # Detect loom version and commit from install-metadata.json — the
    # authoritative, non-prompt-injected record of what is installed. Before
    # #8147 the version was read out of root CLAUDE.md's `**Loom Version**`
    # header; that header no longer exists (a per-release token in a
    # prompt-prefix-injected file invalidated every agent's cached prefix on
    # every bump), so install-metadata.json is the only source now. It is
    # written at install time and refreshed by resync-installed.sh, so it is
    # also fresher than the header ever was.
    local loom_version=""
    local loom_commit=""
    if [[ -f "$root/.loom/install-metadata.json" ]]; then
        loom_version=$(read_metadata_string "$root/.loom/install-metadata.json" "loom_version")
        loom_commit=$(read_metadata_string "$root/.loom/install-metadata.json" "loom_commit")
    fi

    # Build JSON using printf + full RFC 8259 string escaping (no jq dependency for generate)
    {
        printf '{\n'
        printf '  "version": %d,\n' "$MANIFEST_VERSION"
        printf '  "generated_at": "%s",\n' "$(json_escape_string "$generated_at")"
        printf '  "loom_version": "%s",\n' "$(json_escape_string "$loom_version")"
        printf '  "loom_commit": "%s",\n' "$(json_escape_string "$loom_commit")"
        printf '  "file_count": %d,\n' "$file_count"
        printf '  "files": {\n'

        local first=true
        if [[ $file_count -gt 0 ]]; then
        for rel_path in "${tracked_files[@]}"; do
            local full_path="$root/$rel_path"

            if [[ ! -f "$full_path" ]]; then
                continue
            fi

            local region
            region=$(region_for_path "$rel_path")
            local sha256 size
            read -r sha256 size < <(compute_entry_digest "$full_path" "$region")

            if [[ "$first" == "true" ]]; then
                first=false
            else
                printf ',\n'
            fi

            local json_path
            json_path=$(json_escape_string "$rel_path")

            printf '    "%s": {\n' "$json_path"
            printf '      "sha256": "%s",\n' "$sha256"
            printf '      "size": %s' "$size"
            if [[ -n "$region" ]]; then
                printf ',\n      "region": "%s"\n' "$(json_escape_string "$region")"
            else
                printf '\n'
            fi
            printf '    }'
        done
        fi

        printf '\n  }'
        # Linked install (issue #16391): an optional "links" map after "files".
        # Omitted entirely when empty, so a copy-mode manifest is byte-for-byte
        # what it was.
        if [[ $link_count -gt 0 ]]; then
            printf ',\n  "links": {\n'
            local first_link=true i json_path json_target
            for ((i = 0; i < link_count; i++)); do
                if [[ "$first_link" == "true" ]]; then
                    first_link=false
                else
                    printf ',\n'
                fi
                json_path=$(json_escape_string "${link_paths[$i]}")
                json_target=$(json_escape_string "${link_targets[$i]}")
                printf '    "%s": {\n      "target": "%s"\n    }' "$json_path" "$json_target"
            done
            printf '\n  }'
        fi
        printf '\n}\n'
    } > "$tmp_path"

    # Atomic write
    mv "$tmp_path" "$manifest_path"

    if [[ "$quiet" != "true" ]]; then
        echo -e "${GREEN}Manifest generated: .loom/manifest.json${NC}"
        echo -e "  Files tracked: ${BOLD}$file_count${NC}"
        if [[ $link_count -gt 0 ]]; then
            echo -e "  Links tracked: ${BOLD}$link_count${NC} (managed directory symlinks)"
        fi
        echo -e "  Generated at: $generated_at"
    fi

    exit $EXIT_OK
}

# Verify against manifest
cmd_verify() {
    local output_mode="human"
    if [[ "${1:-}" == "--json" ]]; then
        output_mode="json"
    elif [[ "${1:-}" == "--quiet" ]]; then
        output_mode="quiet"
    fi

    local root
    root=$(project_root) || exit $EXIT_ENV_ERROR

    local manifest_path="$root/.loom/manifest.json"

    if [[ ! -f "$manifest_path" ]]; then
        if [[ "$output_mode" == "json" ]]; then
            printf '{"status": "error", "error": "manifest_not_found"}\n'
        elif [[ "$output_mode" != "quiet" ]]; then
            echo -e "${RED}Error: Manifest not found at .loom/manifest.json${NC}" >&2
            echo "Run 'verify-install.sh generate' to create one." >&2
        fi
        exit $EXIT_NO_MANIFEST
    fi

    # Requires jq for parsing manifest
    if ! command -v jq &>/dev/null; then
        echo "Error: jq is required for verify mode" >&2
        exit $EXIT_ENV_ERROR
    fi

    # Schema-version gate (issue #3600). A manifest written by an older
    # verify-install.sh uses a different file-set / hashing contract (v1:
    # directory walk + whole-file CLAUDE.md hash). Comparing against it would
    # report false drift, so refuse and instruct the caller to regenerate.
    local manifest_schema
    manifest_schema=$(jq -r '.version // 0' "$manifest_path")
    if [[ "$manifest_schema" != "$MANIFEST_VERSION" ]]; then
        if [[ "$output_mode" == "json" ]]; then
            printf '{"status": "error", "error": "manifest_schema_outdated", "manifest_version": %s, "expected_version": %s}\n' \
                "${manifest_schema:-0}" "$MANIFEST_VERSION"
        elif [[ "$output_mode" != "quiet" ]]; then
            echo -e "${YELLOW}manifest schema outdated (found v${manifest_schema}, expected v${MANIFEST_VERSION}) — run 'verify-install.sh generate'${NC}" >&2
        fi
        exit $EXIT_SCHEMA_OUTDATED
    fi

    # Read manifest metadata
    local manifest_generated_at
    manifest_generated_at=$(jq -r '.generated_at // ""' "$manifest_path")
    local manifest_loom_version
    manifest_loom_version=$(jq -r '.loom_version // ""' "$manifest_path")
    local total_tracked
    total_tracked=$(jq '.file_count // 0' "$manifest_path")
    [[ "$total_tracked" =~ ^[0-9]+$ ]] || total_tracked=0

    # Iterate over manifest files, check each. Keep every field in its own
    # indexed array (never packed with `|`) so arbitrary path characters
    # including `|` and `"` survive intact into both human and JSON reports.
    local ok_count=0
    local modified_paths=() modified_exp_sha=() modified_act_sha=() modified_exp_size=() modified_act_size=()
    local missing_paths=() missing_exp_sha=() missing_exp_size=()
    local marker_paths=() marker_problems=()

    local rel_path
    while IFS= read -r -d '' rel_path; do
        [[ -z "$rel_path" ]] && continue
        local full_path="$root/$rel_path"

        local expected_sha256
        expected_sha256=$(jq -r --arg p "$rel_path" '.files[$p].sha256 // ""' "$manifest_path")
        local expected_size
        expected_size=$(jq -r --arg p "$rel_path" '.files[$p].size // 0' "$manifest_path")
        [[ "$expected_size" =~ ^[0-9]+$ ]] || expected_size=0
        # Per-entry region marker (issue #3600). Absent → whole-file hashing.
        local region
        region=$(jq -r --arg p "$rel_path" '.files[$p].region // ""' "$manifest_path")

        if [[ ! -f "$full_path" ]]; then
            missing_paths+=("$rel_path")
            missing_exp_sha+=("$expected_sha256")
            missing_exp_size+=("$expected_size")
            continue
        fi

        # Structural marker-integrity check (issue #6195). Independent of the
        # hash comparisons below: a file whose markers were ALREADY missing,
        # duplicated, or out of order when `generate` last ran bakes that
        # malformed extraction into the recorded hash, so a hash-only
        # comparison can never flag it on a later verify against the same
        # still-malformed file. This runs against the current file every time,
        # regardless of what the manifest recorded.
        if [[ -n "$region" ]]; then
            local region_markers region_begin region_end marker_problem
            if region_markers=$(markers_for_region "$region" 2>/dev/null); then
                IFS=$'\t' read -r region_begin region_end <<< "$region_markers"
                marker_problem=""
                if ! marker_problem=$(check_marker_integrity "$full_path" "$region_begin" "$region_end"); then
                    marker_paths+=("$rel_path")
                    marker_problems+=("$marker_problem")
                fi
            fi
        fi

        # A region-scoped entry whose Loom marker block is now absent is real
        # drift (the block was removed), even though the file still exists.
        if [[ "$region" == "loom-block" ]] \
            && ! grep -q "$LOOM_SECTION_START" "$full_path" 2>/dev/null; then
            modified_paths+=("$rel_path")
            modified_exp_sha+=("$expected_sha256")
            modified_act_sha+=("missing-loom-markers")
            modified_exp_size+=("$expected_size")
            modified_act_size+=("0")
            continue
        fi

        local actual_sha256 actual_size
        read -r actual_sha256 actual_size < <(compute_entry_digest "$full_path" "$region")
        [[ "$actual_size" =~ ^[0-9]+$ ]] || actual_size=0

        if [[ "$actual_sha256" != "$expected_sha256" ]]; then
            modified_paths+=("$rel_path")
            modified_exp_sha+=("$expected_sha256")
            modified_act_sha+=("$actual_sha256")
            modified_exp_size+=("$expected_size")
            modified_act_size+=("$actual_size")
        else
            ok_count=$((ok_count + 1))
        fi
    done < <(jq -j '(.files // {}) | keys[] | (., "\u0000")' "$manifest_path" 2>/dev/null || true)

    # Installed-but-absent entries (#15714). The loop above can only compare
    # what `generate` tracked, and `generate` skips an installed_files entry
    # whose file is missing -- so a manifest still listing a retired
    # .claude/commands/loom/*.md verified as ALL FILES MATCH. Read the
    # ownership manifest directly: a Loom-shipped entry with no file on disk
    # is drift (is_loom_shipped_path; the runtime denylist and install-once
    # files are exempt). An install with no metadata is not checked.
    local uninstalled=()
    local metadata_path="$root/.loom/install-metadata.json"
    if [[ -f "$metadata_path" ]]; then
        load_managed_links "$root"
        local shipped_rel
        while IFS= read -r -d '' shipped_rel; do
            [[ -z "$shipped_rel" ]] && continue
            is_untracked_runtime_file "$shipped_rel" && continue
            is_loom_shipped_path "$shipped_rel" || continue
            # Delivered through a managed link RECORDED in installed_links
            # (issue #16391): the link is checked below, as a link -- never as
            # a file reached through it. A symlinked directory the metadata
            # does not record exempts nothing (#16726).
            has_managed_link_ancestor "$shipped_rel" && continue
            [[ -f "$root/$shipped_rel" ]] && continue
            uninstalled+=("$shipped_rel")
        done < <(parse_installed_files_nul "$metadata_path")
    fi

    # Managed directory symlinks (linked install, issue #16391, #16677). Every
    # link `generate` recorded must be a symlink, point where it was recorded
    # to point, not dangle (`-e`), and resolve to a directory (`-d` -- a
    # regular file at the same target path passes `-e` but is drift). Any link
    # install-metadata.json still records but the manifest does not carry is
    # checked too, so a broken or deleted link is reported even before the
    # manifest is regenerated.
    local link_fail_paths=() link_fail_problems=() link_fail_expected=() link_fail_actual=()
    local manifest_link_paths=()
    local link_path link_expected link_actual
    while IFS= read -r -d '' link_path && IFS= read -r -d '' link_expected; do
        [[ -z "$link_path" ]] && continue
        manifest_link_paths+=("$link_path")
        if [[ ! -L "$root/$link_path" ]]; then
            link_fail_paths+=("$link_path")
            if [[ -e "$root/$link_path" ]]; then
                link_fail_problems+=("replaced by a real path (no longer a symlink)")
            else
                link_fail_problems+=("missing (no symlink on disk)")
            fi
            link_fail_expected+=("$link_expected")
            link_fail_actual+=("-")
            continue
        fi
        link_actual="$(readlink "$root/$link_path"; printf .)"
        link_actual="${link_actual%.}"
        link_actual="${link_actual%$'\n'}"
        if [[ "$link_actual" != "$link_expected" ]]; then
            link_fail_paths+=("$link_path")
            link_fail_problems+=("repointed (readlink target differs)")
            link_fail_expected+=("$link_expected")
            link_fail_actual+=("$link_actual")
            continue
        fi
        if [[ ! -e "$root/$link_path" ]]; then
            link_fail_paths+=("$link_path")
            link_fail_problems+=("dangling (target does not exist)")
            link_fail_expected+=("$link_expected")
            link_fail_actual+=("$link_actual")
        elif [[ ! -d "$root/$link_path" ]]; then
            link_fail_paths+=("$link_path")
            link_fail_problems+=("not a directory (target is not a directory)")
            link_fail_expected+=("$link_expected")
            link_fail_actual+=("$link_actual")
        fi
    done < <(jq -j '(.links // {}) | to_entries[] | (.key, "\u0000", (if (.value.target | type) == "string" then .value.target else "" end), "\u0000")' "$manifest_path" 2>/dev/null || true)

    while IFS= read -r -d '' link_path && IFS= read -r -d '' link_expected; do
        [[ -z "$link_path" ]] && continue
        # Already checked above when the manifest carries it.
        local already_checked=false seen_lp
        if [[ ${#manifest_link_paths[@]} -gt 0 ]]; then
            for seen_lp in "${manifest_link_paths[@]}"; do
                if [[ "$seen_lp" == "$link_path" ]]; then
                    already_checked=true
                    break
                fi
            done
        fi
        [[ "$already_checked" == "true" ]] && continue
        if [[ ! -L "$root/$link_path" ]]; then
            link_fail_paths+=("$link_path")
            if [[ -e "$root/$link_path" ]]; then
                link_fail_problems+=("replaced by a real path (no longer a symlink; not in manifest yet)")
            else
                link_fail_problems+=("missing (no symlink on disk; not in manifest yet)")
            fi
            link_fail_expected+=("$link_expected")
            link_fail_actual+=("-")
            continue
        fi
        link_actual="$(readlink "$root/$link_path"; printf .)"
        link_actual="${link_actual%.}"
        link_actual="${link_actual%$'\n'}"
        if [[ "$link_actual" != "$link_expected" ]]; then
            link_fail_paths+=("$link_path")
            link_fail_problems+=("repointed (readlink target differs; not in manifest yet)")
            link_fail_expected+=("$link_expected")
            link_fail_actual+=("$link_actual")
        elif [[ ! -e "$root/$link_path" ]]; then
            link_fail_paths+=("$link_path")
            link_fail_problems+=("dangling (target does not exist; not in manifest yet)")
            link_fail_expected+=("$link_expected")
            link_fail_actual+=("$link_actual")
        elif [[ ! -d "$root/$link_path" ]]; then
            link_fail_paths+=("$link_path")
            link_fail_problems+=("not a directory (target is not a directory; not in manifest yet)")
            link_fail_expected+=("$link_expected")
            link_fail_actual+=("$link_actual")
        fi
    done < <(collect_tracked_links_nul "$root")

    local modified_count=${#modified_paths[@]}
    local missing_count=${#missing_paths[@]}
    local marker_integrity_count=${#marker_paths[@]}
    local uninstalled_count=${#uninstalled[@]}
    local link_failure_count=${#link_fail_paths[@]}
    local status="ok"
    local exit_code=$EXIT_OK

    if [[ $modified_count -gt 0 ]] || [[ $missing_count -gt 0 ]] || [[ $marker_integrity_count -gt 0 ]] || [[ $uninstalled_count -gt 0 ]] || [[ $link_failure_count -gt 0 ]]; then
        status="drift"
        exit_code=$EXIT_DRIFT
    fi

    # Output results
    case "$output_mode" in
        json)
            local modified_json="[]" missing_json="[]" marker_json="[]" uninstalled_json="[]" links_json="[]"
            local i obj items=()

            if [[ $modified_count -gt 0 ]]; then
                items=()
                for ((i = 0; i < modified_count; i++)); do
                    obj=$(jq -cn \
                        --arg path "${modified_paths[$i]}" \
                        --arg expected_sha256 "${modified_exp_sha[$i]}" \
                        --arg actual_sha256 "${modified_act_sha[$i]}" \
                        --argjson expected_size "${modified_exp_size[$i]}" \
                        --argjson actual_size "${modified_act_size[$i]}" \
                        '{path: $path, expected_sha256: $expected_sha256, actual_sha256: $actual_sha256, expected_size: $expected_size, actual_size: $actual_size}')
                    items+=("$obj")
                done
                modified_json=$(printf '%s\n' "${items[@]}" | jq -s '.')
            fi

            if [[ $missing_count -gt 0 ]]; then
                items=()
                for ((i = 0; i < missing_count; i++)); do
                    obj=$(jq -cn \
                        --arg path "${missing_paths[$i]}" \
                        --arg expected_sha256 "${missing_exp_sha[$i]}" \
                        --argjson expected_size "${missing_exp_size[$i]}" \
                        '{path: $path, expected_sha256: $expected_sha256, expected_size: $expected_size}')
                    items+=("$obj")
                done
                missing_json=$(printf '%s\n' "${items[@]}" | jq -s '.')
            fi

            if [[ $marker_integrity_count -gt 0 ]]; then
                items=()
                for ((i = 0; i < marker_integrity_count; i++)); do
                    obj=$(jq -cn \
                        --arg path "${marker_paths[$i]}" \
                        --arg problem "${marker_problems[$i]}" \
                        '{path: $path, problem: $problem}')
                    items+=("$obj")
                done
                marker_json=$(printf '%s\n' "${items[@]}" | jq -s '.')
            fi

            if [[ $uninstalled_count -gt 0 ]]; then
                items=()
                for ((i = 0; i < uninstalled_count; i++)); do
                    obj=$(jq -cn --arg path "${uninstalled[$i]}" '{path: $path}')
                    items+=("$obj")
                done
                uninstalled_json=$(printf '%s\n' "${items[@]}" | jq -s '.')
            fi

            if [[ $link_failure_count -gt 0 ]]; then
                items=()
                for ((i = 0; i < link_failure_count; i++)); do
                    obj=$(jq -cn \
                        --arg path "${link_fail_paths[$i]}" \
                        --arg problem "${link_fail_problems[$i]}" \
                        --arg expected_target "${link_fail_expected[$i]}" \
                        --arg actual_target "${link_fail_actual[$i]}" \
                        '{path: $path, problem: $problem, expected_target: $expected_target, actual_target: $actual_target}')
                    items+=("$obj")
                done
                links_json=$(printf '%s\n' "${items[@]}" | jq -s '.')
            fi

            # A findings array can outgrow the 128 KiB Linux allows one execve
            # argument (MAX_ARG_STRLEN), so none of them may ride in as
            # `--argjson`: a large report died with "Argument list too long"
            # and nothing on stdout (#16903). Feed them to jq on stdin, in
            # field order; `printf` is a builtin, so no exec limit applies.
            printf '%s\n' "$modified_json" "$missing_json" "$marker_json" "$uninstalled_json" "$links_json" \
                | jq -s \
                    --arg status "$status" \
                    --arg manifest_generated_at "$manifest_generated_at" \
                    --arg loom_version "$manifest_loom_version" \
                    --argjson total_tracked "$total_tracked" \
                    --argjson ok "$ok_count" \
                    '{
                        status: $status,
                        manifest_generated_at: $manifest_generated_at,
                        loom_version: $loom_version,
                        total_tracked: $total_tracked,
                        ok: $ok,
                        modified: .[0],
                        missing: .[1],
                        marker_integrity: .[2],
                        uninstalled: .[3],
                        links: .[4]
                    }'
            ;;

        human)
            echo -e "${BOLD}Loom Installation Verification${NC}"
            echo "==============================="
            echo -e "Manifest: .loom/manifest.json"
            echo -e "Generated: $manifest_generated_at"
            echo -e "Files tracked: $total_tracked"
            echo ""
            echo "Results:"
            echo -e "  OK:        ${GREEN}$ok_count files match${NC}"

            if [[ $modified_count -gt 0 ]]; then
                echo -e "  MODIFIED:  ${YELLOW}$modified_count files changed${NC}"
            fi
            if [[ $missing_count -gt 0 ]]; then
                echo -e "  MISSING:   ${RED}$missing_count files removed${NC}"
            fi
            if [[ $marker_integrity_count -gt 0 ]]; then
                echo -e "  MARKERS:   ${RED}$marker_integrity_count managed-block marker issue(s)${NC}"
            fi
            if [[ $uninstalled_count -gt 0 ]]; then
                echo -e "  UNINSTALLED: ${RED}$uninstalled_count installed_files entries name no file${NC}"
            fi
            if [[ $link_failure_count -gt 0 ]]; then
                echo -e "  LINKS:     ${RED}$link_failure_count managed symlink(s) broken${NC}"
            fi

            local i
            if [[ $modified_count -gt 0 ]]; then
                echo ""
                echo "Modified files:"
                for ((i = 0; i < modified_count; i++)); do
                    echo -e "  ${YELLOW}${modified_paths[$i]}${NC} (sha256 mismatch)"
                done
            fi

            if [[ $missing_count -gt 0 ]]; then
                echo ""
                echo "Missing files:"
                for ((i = 0; i < missing_count; i++)); do
                    echo -e "  ${RED}${missing_paths[$i]}${NC}"
                done
            fi

            if [[ $marker_integrity_count -gt 0 ]]; then
                echo ""
                echo "Managed-block marker issues:"
                for ((i = 0; i < marker_integrity_count; i++)); do
                    echo -e "  ${RED}${marker_paths[$i]}${NC}: ${marker_problems[$i]}"
                done
            fi

            if [[ $uninstalled_count -gt 0 ]]; then
                echo ""
                echo "install-metadata.json entries with no file (Loom-shipped paths, absent on disk):"
                for ((i = 0; i < uninstalled_count; i++)); do
                    echo -e "  ${RED}${uninstalled[$i]}${NC}"
                done
                echo "Fix: ./.loom/scripts/resync-installed.sh restores a file still shipped and prunes an entry retired upstream."
            fi

            if [[ $link_failure_count -gt 0 ]]; then
                echo ""
                echo "Broken managed directory symlinks (linked install):"
                for ((i = 0; i < link_failure_count; i++)); do
                    local path="${link_fail_paths[$i]}"
                    local problem="${link_fail_problems[$i]}"
                    local exp="${link_fail_expected[$i]}"
                    local act="${link_fail_actual[$i]}"
                    echo -e "  ${RED}$path${NC}: $problem"
                    [[ -n "$exp" && "$exp" != "-" ]] && echo "    recorded target: $exp"
                    [[ -n "$act" && "$act" != "-" ]] && echo "    actual target:   $act"
                done
                echo "Fix: re-run the linked install so the link is recreated where it was recorded to point."
            fi

            echo ""
            if [[ "$status" == "ok" ]]; then
                echo -e "Status: ${GREEN}ALL FILES MATCH${NC}"
            else
                echo -e "Status: ${RED}DRIFT DETECTED${NC} ($modified_count modified, $missing_count missing, $marker_integrity_count marker issue(s), $uninstalled_count uninstalled, $link_failure_count broken link(s))"
            fi
            ;;

        quiet)
            # No output, just exit code
            ;;
    esac

    exit $exit_code
}

# Main
main() {
    # Validate environment
    SHA_CMD=$(detect_sha_cmd) || exit $EXIT_ENV_ERROR

    # Parse command
    local command="${1:-}"

    case "$command" in
        generate)
            shift
            cmd_generate "${1:-}"
            ;;
        verify)
            shift
            cmd_verify "${1:-}"
            ;;
        check-links)
            shift
            cmd_check_links "${1:-}"
            ;;
        --help|-h|help)
            show_help
            exit $EXIT_OK
            ;;
        "")
            # Auto mode: verify if manifest exists, generate if not.
            # Self-heal: an outdated-schema manifest is regenerated rather than
            # verified, giving consumers a hands-free upgrade path (issue #3600).
            local root
            root=$(project_root) || exit $EXIT_ENV_ERROR
            if [[ -f "$root/.loom/manifest.json" ]]; then
                # Lightweight, jq-free schema read so auto mode stays robust.
                local auto_schema
                auto_schema=$(grep -o '"version"[[:space:]]*:[[:space:]]*[0-9]\{1,\}' \
                    "$root/.loom/manifest.json" | grep -o '[0-9]\{1,\}$' | head -1 || true)
                if [[ "$auto_schema" != "$MANIFEST_VERSION" ]]; then
                    cmd_generate
                else
                    cmd_verify
                fi
            else
                cmd_generate
            fi
            ;;
        *)
            echo -e "${RED}Error: Unknown command '$command'${NC}" >&2
            echo "Run 'verify-install.sh --help' for usage" >&2
            exit $EXIT_BAD_ARGS
            ;;
    esac
}

main "$@"
