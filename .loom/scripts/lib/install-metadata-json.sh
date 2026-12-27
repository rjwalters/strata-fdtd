#!/usr/bin/env bash
# install-metadata-json.sh — structural reader for .loom/install-metadata.json,
# and the source inventory that decides which files a Loom source ships.
#
# Source this file (do not exec). It defines functions only: no side effects
# at source time. _parse_metadata_json is the manifest reader described below;
# the loom_source_* functions at the end are the shipped-file inventory
# (#17592) that resync-installed.sh and land-resync-commit.sh share.
#
# Three consumers read the same file and must agree on what it says:
#   * defaults/scripts/verify-install.sh (installed into every consumer repo)
#     -- the checksum manifest's file list and managed-link map;
#   * scripts/install/manifest.sh (source checkout only) -- the uninstaller's
#     removal list, the installer's reconciliation check and the stale-entry
#     sweep, through _parse_installed_files / _parse_installed_links;
#   * defaults/scripts/resync-installed.sh -- the linked-mode gate's `mode`,
#     `link_root`, `channel`, numeric `layout_version` and `links` string
#     array (#17125).
# They used to carry a parser each, and the installer's jq-less half was a
# naive scan that truncated on `[`, `]` or an escaped quote inside a path
# (#16787). One parser, in one place, next to the script that ships it.

# Structural JSON parser for .loom/install-metadata.json.
# Usage:
#   _parse_metadata_json files <metadata_path>        -> NUL-delimited paths
#   _parse_metadata_json links <metadata_path>        -> NUL-delimited path\0target\0 pairs
#   _parse_metadata_json field <metadata_path> <key>  -> top-level string value (no trailing newline)
#   _parse_metadata_json number <metadata_path> <key> -> top-level number value (no trailing newline)
#   _parse_metadata_json strings <metadata_path> <key> -> NUL-delimited strings of a top-level string array
#   field and number answer nothing unless the top-level value is of that type.
#
# Uses jq when available, python3 as first fallback, and a recursive-descent
# structural awk JSON parser as last fallback so `generate` works even on a
# bare host without jq or python3 while never truncating on `[`, `]`, `}`, `,`,
# or escaped quotes inside path strings (issue #16677).
_parse_metadata_json() {
    local mode="$1" metadata_path="$2" field_key="${3:-}"
    [[ -f "$metadata_path" ]] || return 0

    if command -v jq &>/dev/null; then
        case "$mode" in
            files)
                jq -j '(.installed_files // [])[] | select(type == "string" and length > 0) | (., "\u0000")' \
                    "$metadata_path" 2>/dev/null || true
                ;;
            links)
                jq -j '(.installed_links // [])[] | select(type == "object" and ((.path // "") | type == "string") and (.path // "") != "") | (.path, "\u0000", (if (.target | type) == "string" then .target else "" end), "\u0000")' \
                    "$metadata_path" 2>/dev/null || true
                ;;
            field)
                jq -j --arg k "$field_key" 'if (.[$k] | type) == "string" then .[$k] else "" end' \
                    "$metadata_path" 2>/dev/null || true
                ;;
            number)
                jq -j --arg k "$field_key" 'if (.[$k] | type) == "number" then .[$k] else "" end' \
                    "$metadata_path" 2>/dev/null || true
                ;;
            strings)
                jq -j --arg k "$field_key" '(.[$k] | select(type == "array") | .[] | select(type == "string" and length > 0)) | (., "\u0000")' \
                    "$metadata_path" 2>/dev/null || true
                ;;
        esac
        return 0
    fi

    if command -v python3 &>/dev/null; then
        python3 - "$mode" "$metadata_path" "$field_key" <<'PY' 2>/dev/null || true
import json, sys

mode, path, key = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    with open(path, "r", encoding="utf-8", errors="surrogateescape") as fh:
        data = json.load(fh)
except Exception:
    sys.exit(0)

if not isinstance(data, dict):
    sys.exit(0)

out = sys.stdout.buffer
def write_bytes(s):
    out.write(s.encode("utf-8", errors="surrogateescape"))

if mode == "files":
    items = data.get("installed_files")
    if isinstance(items, list):
        for item in items:
            if isinstance(item, str) and item:
                write_bytes(item)
                out.write(b"\x00")
elif mode == "links":
    items = data.get("installed_links")
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                p = item.get("path")
                t = item.get("target")
                if isinstance(p, str) and p:
                    write_bytes(p)
                    out.write(b"\x00")
                    write_bytes(t if isinstance(t, str) else "")
                    out.write(b"\x00")
elif mode == "field":
    v = data.get(key)
    if isinstance(v, str):
        write_bytes(v)
elif mode == "number":
    v = data.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        write_bytes(json.dumps(v))
elif mode == "strings":
    items = data.get(key)
    if isinstance(items, list):
        for item in items:
            if isinstance(item, str) and item:
                write_bytes(item)
                out.write(b"\x00")
PY
        return 0
    fi

    # Pure-awk recursive-descent structural JSON fallback (RFC 8259 string/object/array grammar).
    awk -v mode="$mode" -v field_key="$field_key" '
        function skip_ws() {
            while (pos <= slen) {
                c = substr(src, pos, 1)
                if (c == " " || c == "\t" || c == "\n" || c == "\r") pos++
                else break
            }
        }
        function hexval(ch,    i) {
            i = index("0123456789abcdef", tolower(ch))
            return (i > 0) ? (i - 1) : -1
        }
        function parse_string(    res, ch, esc, h1, h2, h3, h4, cp) {
            if (substr(src, pos, 1) != "\"") { ok = 0; return "" }
            pos++
            res = ""
            while (pos <= slen) {
                ch = substr(src, pos, 1)
                pos++
                if (ch == "\"") return res
                if (ch == "\\") {
                    if (pos > slen) { ok = 0; return "" }
                    esc = substr(src, pos, 1)
                    pos++
                    if (esc == "\"" || esc == "\\" || esc == "/") res = res esc
                    else if (esc == "b") res = res "\b"
                    else if (esc == "f") res = res "\f"
                    else if (esc == "n") res = res "\n"
                    else if (esc == "r") res = res "\r"
                    else if (esc == "t") res = res "\t"
                    else if (esc == "u" && pos + 3 <= slen) {
                        h1 = hexval(substr(src, pos, 1))
                        h2 = hexval(substr(src, pos + 1, 1))
                        h3 = hexval(substr(src, pos + 2, 1))
                        h4 = hexval(substr(src, pos + 3, 1))
                        pos += 4
                        if (h1 >= 0 && h2 >= 0 && h3 >= 0 && h4 >= 0) {
                            cp = ((h1 * 16 + h2) * 16 + h3) * 16 + h4
                            if (cp > 0 && cp < 128) res = res sprintf("%c", cp)
                            else if (cp >= 128 && cp < 2048) {
                                res = res sprintf("%c%c", 192 + int(cp / 64), 128 + (cp % 64))
                            } else if (cp >= 2048) {
                                res = res sprintf("%c%c%c", 224 + int(cp / 4096), 128 + int((cp % 4096) / 64), 128 + (cp % 64))
                            }
                        }
                    } else {
                        res = res esc
                    }
                } else {
                    res = res ch
                }
            }
            ok = 0
            return ""
        }
        function skip_value(    ch) {
            skip_ws()
            if (!ok || pos > slen) { ok = 0; return }
            ch = substr(src, pos, 1)
            if (ch == "\"") {
                parse_string()
            } else if (ch == "{") {
                pos++
                skip_ws()
                if (substr(src, pos, 1) == "}") { pos++; return }
                while (ok && pos <= slen) {
                    skip_ws()
                    parse_string()
                    skip_ws()
                    if (substr(src, pos, 1) != ":") { ok = 0; return }
                    pos++
                    skip_value()
                    skip_ws()
                    ch = substr(src, pos, 1)
                    if (ch == ",") { pos++; continue }
                    if (ch == "}") { pos++; return }
                    ok = 0; return
                }
            } else if (ch == "[") {
                pos++
                skip_ws()
                if (substr(src, pos, 1) == "]") { pos++; return }
                while (ok && pos <= slen) {
                    skip_value()
                    skip_ws()
                    ch = substr(src, pos, 1)
                    if (ch == ",") { pos++; continue }
                    if (ch == "]") { pos++; return }
                    ok = 0; return
                }
            } else {
                while (pos <= slen) {
                    ch = substr(src, pos, 1)
                    if (ch == "," || ch == "}" || ch == "]" || ch == " " || ch == "\t" || ch == "\n" || ch == "\r") break
                    pos++
                }
            }
        }
        function emit_string_array(    ch, s) {
            skip_ws()
            if (substr(src, pos, 1) != "[") { skip_value(); return }
            pos++
            skip_ws()
            if (substr(src, pos, 1) == "]") { pos++; return }
            while (ok && pos <= slen) {
                skip_ws()
                if (substr(src, pos, 1) == "\"") {
                    s = parse_string()
                    if (ok && s != "") printf "%s%c", s, 0
                } else {
                    skip_value()
                }
                skip_ws()
                ch = substr(src, pos, 1)
                if (ch == ",") { pos++; continue }
                if (ch == "]") { pos++; return }
                ok = 0; return
            }
        }
        function parse_number(    start, ch) {
            ch = substr(src, pos, 1)
            if (ch != "-" && (ch < "0" || ch > "9")) return ""
            start = pos
            while (pos <= slen && index("0123456789.eE+-", substr(src, pos, 1)) > 0) pos++
            return substr(src, start, pos - start)
        }
        function emit_link_object(    ch, k, p, t) {
            skip_ws()
            if (substr(src, pos, 1) != "{") { skip_value(); return }
            pos++
            p = ""; t = ""
            skip_ws()
            if (substr(src, pos, 1) == "}") { pos++; return }
            while (ok && pos <= slen) {
                skip_ws()
                k = parse_string()
                skip_ws()
                if (substr(src, pos, 1) != ":") { ok = 0; return }
                pos++
                skip_ws()
                if (k == "path" && substr(src, pos, 1) == "\"") {
                    p = parse_string()
                } else if (k == "target" && substr(src, pos, 1) == "\"") {
                    t = parse_string()
                } else {
                    skip_value()
                }
                skip_ws()
                ch = substr(src, pos, 1)
                if (ch == ",") { pos++; continue }
                if (ch == "}") { pos++; break }
                ok = 0; return
            }
            if (ok && p != "") printf "%s%c%s%c", p, 0, t, 0
        }
        function emit_links_array(    ch) {
            skip_ws()
            if (substr(src, pos, 1) != "[") { skip_value(); return }
            pos++
            skip_ws()
            if (substr(src, pos, 1) == "]") { pos++; return }
            while (ok && pos <= slen) {
                emit_link_object()
                skip_ws()
                ch = substr(src, pos, 1)
                if (ch == ",") { pos++; continue }
                if (ch == "]") { pos++; return }
                ok = 0; return
            }
        }
        { src = src $0 "\n" }
        END {
            slen = length(src)
            pos = 1
            ok = 1
            skip_ws()
            if (substr(src, pos, 1) != "{") exit
            pos++
            skip_ws()
            if (substr(src, pos, 1) == "}") exit
            while (ok && pos <= slen) {
                skip_ws()
                k = parse_string()
                skip_ws()
                if (!ok || substr(src, pos, 1) != ":") exit
                pos++
                skip_ws()
                if (mode == "files" && k == "installed_files") {
                    emit_string_array()
                } else if (mode == "links" && k == "installed_links") {
                    emit_links_array()
                } else if (mode == "strings" && k == field_key) {
                    emit_string_array()
                } else if (mode == "field" && k == field_key && substr(src, pos, 1) == "\"") {
                    v = parse_string()
                    if (ok) printf "%s", v
                    exit
                } else if (mode == "number" && k == field_key) {
                    v = parse_number()
                    if (ok && v != "") printf "%s", v
                    exit
                } else {
                    skip_value()
                }
                skip_ws()
                ch = substr(src, pos, 1)
                if (ch == ",") { pos++; continue }
                if (ch == "}") break
                exit
            }
        }
    ' "$metadata_path" 2>/dev/null || true
}

# ---------- source inventory: what a Loom source ships (#17583, #17592) ----------
#
# ONE definition of "the source ships this file", shared by every stage that
# decides what Loom owns. resync-installed.sh's copy walks enumerate with
# loom_source_surface_files; its untracked-path audit, its staging recipe and
# its hook-registration preview ask loom_source_ships about an installed path;
# land-resync-commit.sh asks loom_source_ships before it commits an untracked
# installed path in a Loom source checkout. A Git-backed source ships what its
# index tracks, never an untracked or ignored file lying beside it, so a
# consumer's own file at the installed path is never recommended for staging
# or committed. A release tree (no Git) keeps the installer's find walks.
#
# Callers set LOOM_SOURCE_ROOT (a physical path, as from `pwd -P`) and
# LOOM_SOURCE_MODE (from loom_source_mode). In git mode they call
# loom_source_index_load once, before the first installed surface changes.
# Bash 3.2 compatible: no associative arrays.

_loom_source_err() {
    if declare -F err >/dev/null 2>&1; then
        err "$*"
    else
        printf 'ERROR: %s\n' "$*" >&2
    fi
}

# Git against the source, with repository-local variables (GIT_DIR,
# GIT_INDEX_FILE, ... inherited from a calling hook) removed so -C decides.
loom_source_git() (
    local vars
    vars="$(git rev-parse --local-env-vars)" || return 1
    # Git emits one variable name per line; split into names.
    # shellcheck disable=SC2086
    unset $vars || return 1
    git -C "$LOOM_SOURCE_ROOT" "$@"
)

# A checkout (including a linked worktree) owns its index. For a source
# nested below a checkout, use the index only if it tracks Loom's resync
# script there. An unpacked release in a consumer's TMPDIR has no such entry.
# Prints git or find.
loom_source_mode() {
    local d="$LOOM_SOURCE_ROOT" git_root tracked
    local anchor=defaults/scripts/resync-installed.sh

    # Locate the nearest metadata first. Git's stderr (including GIT_TRACE)
    # stays on stderr; only its stdout is a path. An unreadable .git, or one
    # Git walked past, is a broken checkout rather than a release tree.
    while [[ ! -e "$d/.git" && ! -L "$d/.git" ]]; do
        if [[ "$d" == / ]]; then
            printf 'find'
            return 0
        fi
        d="$(dirname "$d")"
    done
    if ! git_root="$(loom_source_git rev-parse --show-toplevel)" || [[ ! "$d" -ef "$git_root" ]]; then
        _loom_source_err "The Loom source $LOOM_SOURCE_ROOT has Git metadata ($d/.git), but Git could not resolve its checkout root."
        _loom_source_err "Refusing to ship every file on disk under $LOOM_SOURCE_ROOT/defaults instead of what Git tracks (#17583). Fix the checkout or point --source at a healthy clone."
        return 1
    fi
    if [[ "$LOOM_SOURCE_ROOT" -ef "$git_root" ]]; then
        printf 'git'
        return 0
    fi

    # In a vendored checkout the script can also be staged for deletion:
    # it still identifies the committed source.
    tracked="$(loom_source_git ls-files -- "$anchor")" || return 1
    if [[ -z "$tracked" ]]; then
        tracked="$(loom_source_git diff --cached --name-only -- "$anchor")" || return 1
    fi
    if [[ -n "$tracked" ]]; then
        printf 'git'
    else
        printf 'find'
    fi
}

# Snapshot the index into LOOM_SOURCE_TRACKED_PATHS (paths relative to
# LOOM_SOURCE_ROOT). Keep paths NUL-delimited on the pipe and literal in the
# array.
loom_source_index_load() {
    local index entry path previous=""
    LOOM_SOURCE_TRACKED_PATHS=()
    LOOM_SOURCE_SHIPPED=$'\n'
    LOOM_SOURCE_SHIPPED_LOADED=$'\n'

    # With its index file gone Git lists nothing, successfully: a populated
    # checkout would then ship nothing and a stale install would be reported
    # in sync. A new repository (no HEAD yet) and an index that exists but is
    # empty are both real empty listings.
    index="$(loom_source_git rev-parse --git-path index)" || {
        _loom_source_err "Could not locate the index of the Loom source checkout $LOOM_SOURCE_ROOT."
        return 1
    }
    [[ "$index" == /* ]] || index="$LOOM_SOURCE_ROOT/$index"
    if [[ ! -e "$index" ]] \
        && loom_source_git rev-parse -q --verify 'HEAD^{tree}' >/dev/null \
        && [[ -n "$(loom_source_git ls-tree HEAD)" ]]; then
        _loom_source_err "The Loom source checkout $LOOM_SOURCE_ROOT has commits but no index ($index), so Git cannot say which files it ships."
        _loom_source_err "Refusing to sync from it (#17592). Rebuild the index from HEAD (git -C <checkout> reset) or point --source at a healthy clone."
        return 1
    fi

    while IFS= read -r -d '' entry; do
        case "$entry" in
            '') _loom_source_err "Could not enumerate the tracked files under $LOOM_SOURCE_ROOT."; return 1 ;;
            100644\ *|100755\ *|120000\ *) path="${entry#*$'\t'}" ;;
            *) continue ;; # e.g. a submodule, not a shipped file
        esac
        # ls-files emits consecutive entries for unmerged paths.
        [[ "$path" != "$previous" ]] && LOOM_SOURCE_TRACKED_PATHS+=("$path")
        previous="$path"
    done < <(loom_source_git ls-files --stage -z -- . || printf '\0')
}

# loom_source_tracked_under <prefix relative to LOOM_SOURCE_ROOT>
loom_source_tracked_under() {
    local prefix="$1/" path
    for path in ${LOOM_SOURCE_TRACKED_PATHS[@]+"${LOOM_SOURCE_TRACKED_PATHS[@]}"}; do
        if [[ "$path" == "$prefix"* ]]; then
            printf '%s\0' "$path"
        fi
    done
}

loom_source_dir_is_unlinked() {
    local dir="$1"
    while [[ "$dir" == "$LOOM_SOURCE_ROOT/"* ]]; do
        [[ ! -L "$dir" ]] || return 1
        dir="${dir%/*}"
    done
}

# loom_source_rel_path <src> [one|all]
#   Resolve a regular file inside the source to its path relative to
#   LOOM_SOURCE_ROOT. Lineage checks use one hop (#5222); inventory checks
#   follow the complete link chain to validate the bytes that cp would read.
#   cd -P also resolves intermediate directories.
loom_source_rel_path() (
    local CDPATH='' src="$1" links="${2:-one}" name="${1##*/}" target
    [[ -f "$src" ]] || return 1
    cd -P -- "${src%/*}" || return 1
    while [[ -L "$name" ]]; do
        # Keep trailing newlines in the link value across command substitution.
        target="$(readlink "./$name" && printf .)" || return 1
        target="${target%$'\n.'}"
        if [[ "$target" == */* ]]; then
            cd -P -- "${target%/*}/" || return 1
        fi
        name="${target##*/}"
        [[ "$links" == all || ! -L "$name" ]] || return 1
    done
    local phys="${PWD%/}/$name"
    [[ "$phys" == "$LOOM_SOURCE_ROOT/"* ]] || return 1
    printf '%s' "${phys#"$LOOM_SOURCE_ROOT/"}"
)

# For a tracked link, require the resolved regular file to be indexed too.
loom_source_link_is_shipped() {
    local target path
    target="$(loom_source_rel_path "$1" all && printf .)" || return 1
    target="${target%.}"
    for path in ${LOOM_SOURCE_TRACKED_PATHS[@]+"${LOOM_SOURCE_TRACKED_PATHS[@]}"}; do
        [[ "$target" == "$path" ]] && return 0
    done
    return 1
}

# loom_source_surface_files <dir> <hooks|scripts|tree>
#   Emit (NUL-delimited, absolute) the files the source ships under <dir>.
#   A release tree retains the installer walks. Git supplies the names in a
#   checkout, including a linked or vendored one. Top-level hooks exclude
#   dotfiles and subdirectories, scripts never dereference links, and generic
#   trees include shipped file links (roles linking to commands, #5222).
loom_source_surface_files() {
    local dir="$1" kind="$2" src path rel prefix="${1#"$LOOM_SOURCE_ROOT/"}"
    if [[ "$LOOM_SOURCE_MODE" == find ]]; then
        [[ -d "$dir" ]] || return 0
        case "$kind" in
            hooks)
                for src in "$dir/"*.sh; do
                    [[ -f "$src" ]] && printf '%s\0' "$src"
                done ;;
            scripts) find "$dir" -type f -print0 | sort -z ;;
            tree) find -L "$dir" -type f -print0 2>/dev/null | sort -z ;;
        esac
        return 0
    fi
    while IFS= read -r -d '' path; do
        rel="${path#"$prefix/"}"
        if [[ "$kind" == hooks && ( "$rel" == .* || "$rel" == */* || "$rel" != *.sh ) ]]; then
            continue
        fi
        src="$LOOM_SOURCE_ROOT/$path"
        [[ -f "$src" ]] || continue
        loom_source_dir_is_unlinked "${src%/*}" || continue
        if [[ -L "$src" ]]; then
            [[ "$kind" != scripts ]] || continue
            loom_source_link_is_shipped "$src" || continue
        fi
        printf '%s\0' "$src"
    done < <(loom_source_tracked_under "$prefix")
}

# loom_source_installed_origin <installed path relative to the target root>
#   Map an installed path on a walked surface to the source directory the copy
#   walk reads, the walk's kind, and the source file. Sets
#   LOOM_SOURCE_ORIGIN_DIR, LOOM_SOURCE_ORIGIN_KIND and LOOM_SOURCE_ORIGIN_FILE;
#   returns 1 for a path on no walked surface. A hook subdirectory other than
#   tests/ is not walked by resync; it gets the generic tree eligibility.
loom_source_installed_origin() {
    local p="$1" dir kind rest
    case "$p" in
        .loom/hooks/tests/?*) dir=hooks/tests kind=tree rest="${p#.loom/hooks/tests/}" ;;
        .loom/hooks/*/?*) dir=hooks kind=tree rest="${p#.loom/hooks/}" ;;
        .loom/hooks/?*) dir=hooks kind=hooks rest="${p#.loom/hooks/}" ;;
        .loom/scripts/?*) dir=scripts kind=scripts rest="${p#.loom/scripts/}" ;;
        .loom/roles/?*|.loom/docs/?*|.loom/runtimes/?*)
            rest="${p#.loom/*/}"
            dir="${p#.loom/}"
            dir="${dir%%/*}"
            kind=tree ;;
        .loom/bin/?*) dir=.loom/bin kind=tree rest="${p#.loom/bin/}" ;;
        .claude/commands/loom/?*) dir=.claude/commands/loom kind=tree rest="${p#.claude/commands/loom/}" ;;
        .claude/agents/?*) dir=.claude/agents kind=tree rest="${p#.claude/agents/}" ;;
        *) return 1 ;;
    esac
    LOOM_SOURCE_ORIGIN_DIR="$LOOM_SOURCE_ROOT/defaults/$dir"
    LOOM_SOURCE_ORIGIN_KIND="$kind"
    LOOM_SOURCE_ORIGIN_FILE="$LOOM_SOURCE_ORIGIN_DIR/$rest"
}

# loom_source_ships <installed path relative to the target root>
#   True only when the copy walk for that path's surface emits its source
#   file: membership in loom_source_surface_files, cached once per surface.
#   %q keeps each cached name on one line whatever bytes it holds.
loom_source_ships() {
    loom_source_installed_origin "$1" || return 1
    local kind="$LOOM_SOURCE_ORIGIN_KIND" dir="$LOOM_SOURCE_ORIGIN_DIR" key q f entries=""
    [[ -n "${LOOM_SOURCE_SHIPPED-}" ]] || LOOM_SOURCE_SHIPPED=$'\n'
    [[ -n "${LOOM_SOURCE_SHIPPED_LOADED-}" ]] || LOOM_SOURCE_SHIPPED_LOADED=$'\n'
    printf -v key '%q' "$kind $dir"
    if [[ "$LOOM_SOURCE_SHIPPED_LOADED" != *$'\n'"$key"$'\n'* ]]; then
        while IFS= read -r -d '' f; do
            printf -v q '%q' "$kind $f"
            entries+="$q"$'\n'
        done < <(loom_source_surface_files "$dir" "$kind")
        LOOM_SOURCE_SHIPPED+="$entries"
        LOOM_SOURCE_SHIPPED_LOADED+="$key"$'\n'
    fi
    printf -v q '%q' "$kind $LOOM_SOURCE_ORIGIN_FILE"
    [[ "$LOOM_SOURCE_SHIPPED" == *$'\n'"$q"$'\n'* ]]
}
