#!/usr/bin/env bash
# test-verify-install-newline-paths.sh - Regression tests for verify-install.sh
# on installed paths that contain a newline (issue #16865).
#
# verify-install.sh failed twice on such a path:
#
#   1. compute_sha256 hashed the file by NAME (`$SHA_CMD "$file"`). For a
#      name that needs escaping, `shasum -a 256` and `sha256sum` both prefix
#      their output line with a backslash, so `awk '{print $1}'` returned
#      "\<hash>" and generate wrote an invalid JSON escape into the manifest.
#   2. With neither jq nor python3 on PATH, the shell-only branch of
#      emit_sorted_unique_nul sorted newline-terminated lines, which cut the
#      path into fragments. generate skipped each fragment as "not a file":
#      the manifest omitted the file, file_count counted the fragments, and
#      verify kept reporting success after the file's content changed.
#
# Test strategy: seed a temp git repo whose install-metadata.json lists a
# plain file, a file whose name contains a newline, and a file under a
# directory whose name contains a newline. For each tool configuration (jq;
# python3 without jq; neither) and each SHA-256 command the host has,
# generate a manifest and assert it parses, carries the expected keys and
# count, verifies clean, and reports drift once the content changes. A
# configuration is produced by hiding tools behind a restricted PATH
# directory of symlinks; nothing is uninstalled or replaced.
#
# Like test-verify-install-scope.sh, this suite resolves its subject the way
# each layout lays it out: the installed `.loom/scripts/verify-install.sh`
# first, then the `defaults/scripts/` source copy (#6194).
#
# Usage:
#   bash .loom/scripts/tests/test-verify-install-newline-paths.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [[ -f "$REPO_ROOT/.loom/scripts/verify-install.sh" ]]; then
    VERIFY_SCRIPT="$REPO_ROOT/.loom/scripts/verify-install.sh"
else
    VERIFY_SCRIPT="$REPO_ROOT/defaults/scripts/verify-install.sh"
fi

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

assert_eq() {
    local expected="$1" actual="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$expected" == "$actual" ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (expected '$expected', got '$actual')"
    fi
}

assert_contains() {
    local haystack="$1" needle="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" == *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (missing '$needle')"
        echo "$haystack" | sed 's/^/      /'
    fi
}

# assert_pass <exit-status> <msg> [detail]: pass when the status is 0.
assert_pass() {
    local rc="$1" msg="$2" detail="${3:-}"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$rc" == "0" ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg"
        if [[ -n "$detail" ]]; then
            printf '%s\n' "$detail" | sed 's/^/      /'
        fi
    fi
}

if [[ ! -f "$VERIFY_SCRIPT" ]]; then
    echo "ERROR: $VERIFY_SCRIPT not found" >&2
    exit 1
fi
# jq is required twice over: by verify mode itself, and here as the parser
# that judges what generate wrote.
if ! command -v jq &>/dev/null; then
    echo "SKIP: jq not available (required by verify-install.sh verify mode)" >&2
    exit 0
fi

unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE

NL=$'\n'
SOH=$'\x01'
VT=$'\x0b'
TAB=$'\t'
FF=$'\xff'

# Two of the tracked paths contain a newline: one in the file name, one
# inside a directory name.
PLAIN_FILE=".claude/commands/loom/example.md"
NL_NAME_FILE=".claude/commands/loom/two${NL}lines.md"
NL_DIR_FILE=".claude/commands/loom/multi${NL}line/nested.md"
TRACKED=("$PLAIN_FILE" "$NL_NAME_FILE" "$NL_DIR_FILE")
TRACKED_DESC=(
    "the plain file"
    "the file whose name contains a newline"
    "the file under a directory whose name contains a newline"
)
EXPECTED_COUNT=${#TRACKED[@]}

FIXTURE_ROOT=""
cleanup() {
    if [[ -n "$FIXTURE_ROOT" ]]; then
        rm -rf -- "$FIXTURE_ROOT"
    fi
}
trap cleanup EXIT

FIXTURE_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/loom-vnewline-suite.XXXXXX") || exit 1
if [[ ! -d "$FIXTURE_ROOT" || ! -w "$FIXTURE_ROOT" || ! -x "$FIXTURE_ROOT" ]]; then
    printf 'ERROR: could not allocate the fixture root directory (%s)\n' "${TMPDIR:-/tmp}" >&2
    exit 1
fi

allocate_fixture() {
    local template="$FIXTURE_ROOT/$1.XXXXXX" dir
    if ! dir=$(mktemp -d "$template") || [[ ! -d "$dir" || ! -w "$dir" || ! -x "$dir" ]]; then
        printf 'ERROR: could not allocate fixture directory (%s)\n' "$template" >&2
        return 1
    fi
    printf '%s\n' "$dir"
}

# Seed a temp git repo with the three tracked files and an
# install-metadata.json listing them. Prints the repo path.
seed_repo() {
    local tmp
    tmp=$(allocate_fixture loom-vnewline) || return 1
    (
        cd "$tmp" || exit 1
        git init -q .
        mkdir -p .loom ".claude/commands/loom/multi${NL}line"
        printf 'plain\n' > "$PLAIN_FILE"
        printf 'two lines\n' > "$NL_NAME_FILE"
        printf 'nested\n' > "$NL_DIR_FILE"
        cat > .loom/install-metadata.json <<'EOF'
{
  "loom_version": "0.20.96",
  "loom_commit": "f826e04",
  "installed_files": [
    ".claude/commands/loom/example.md",
    ".claude/commands/loom/two\nlines.md",
    ".claude/commands/loom/multi\nline/nested.md"
  ]
}
EOF
    ) || return 1
    echo "$tmp"
}

# make_bin <fixture-name> <tool>...: create a directory of symlinks holding
# the named tools plus every utility verify-install.sh needs apart from jq
# and python3, and print its path. A tool that is not installed is left out.
# Exporting PATH to this directory hides everything else on the host. git is
# one of those utilities: the root is resolved through lib/repo-root.sh, which
# asks git for the cwd's toplevel.
make_bin() {
    local name="$1"
    shift
    local bin tool path
    bin=$(allocate_fixture "loom-vnewline-$name") || return 1
    for tool in bash sh awk cat date dirname git grep head mv printf rm sed sort tr wc mkdir find "$@"; do
        path=$(command -v "$tool" 2>/dev/null) || continue
        ln -s "$path" "$bin/$tool"
    done
    printf '%s\n' "$bin"
}

# True when <tool> resolves with PATH=<dir>.
resolves_under() {
    ( export PATH="$1"; command -v "$2" >/dev/null 2>&1 )
}

# Space-separated names among <tool>... that resolve with PATH=<dir>, in
# argument order; prints nothing when none does.
exposed_tools() {
    local dir="$1" tool found=""
    shift
    for tool in "$@"; do
        if resolves_under "$dir" "$tool"; then
            found="${found:+$found }$tool"
        fi
    done
    printf '%s' "${found}"
}

# Digest of a file's content, read through standard input so the value does
# not depend on how the tool prints this particular file name.
digest_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum < "$1" | awk '{print $1}'
    else
        shasum -a 256 < "$1" | awk '{print $1}'
    fi
}

# ---------------------------------------------------------------------------
# Unit: emit_sorted_unique_nul with neither jq nor python3 on PATH.
#
# The function is lifted out of the script by name (as test-verify-install-
# scope.sh does for has_managed_link_ancestor) so it runs exactly as shipped.
# The expected output is hand-derived byte order (LC_ALL=C) with duplicates
# removed: 0x01 < newline < 0x0B < '!' < '-' < '.' < '\' < 'a' < 't' < 0xFF.
# 0x0B alone and the pair 0x0B 0x01 are inputs so that an escape keyed on
# those bytes without escaping them itself would reorder or corrupt them.
# ---------------------------------------------------------------------------
echo "Unit: emit_sorted_unique_nul keeps newline-containing arguments intact (shell-only)"
EMIT_FN=$(awk '/^emit_sorted_unique_nul\(\) \{/ { grab=1 } grab { print } grab && /^}/ { exit }' "$VERIFY_SCRIPT")
if [[ -z "$EMIT_FN" ]]; then
    echo "FATAL: emit_sorted_unique_nul not found in $VERIFY_SCRIPT" >&2
    exit 1
fi
SHELL_BIN=$(make_bin shell-only) || exit 1
assert_eq "" "$(exposed_tools "$SHELL_BIN" jq python3)" "Unit: the restricted PATH exposes neither jq nor python3"
UNIT_DIR=$(allocate_fixture loom-vnewline-unit) || exit 1
UNIT_INPUT=(
    "a" "a${NL}z" "a" "a${NL}z" "a!" "a${VT}"
    "a${VT}${SOH}b" "a${NL}" "${NL}" "${SOH}ctrl"
    "tab${TAB}here" "\\" "${FF}" "" "-dash" ".loom/b" ".loom/a${NL}b"
)
UNIT_EXPECTED=(
    "" "${SOH}ctrl" "${NL}" "-dash" ".loom/a${NL}b" ".loom/b" "\\"
    "a" "a${NL}" "a${NL}z" "a${VT}" "a${VT}${SOH}b" "a!" "tab${TAB}here" "${FF}"
)
( export PATH="$SHELL_BIN"; eval "$EMIT_FN"; emit_sorted_unique_nul "${UNIT_INPUT[@]}" ) > "$UNIT_DIR/actual"
assert_eq "0" "$?" "Unit: emit_sorted_unique_nul exits 0 without jq/python3"
printf '%s\0' "${UNIT_EXPECTED[@]}" > "$UNIT_DIR/expected"
cmp -s "$UNIT_DIR/expected" "$UNIT_DIR/actual"
UNIT_CMP=$?
if [[ "$UNIT_CMP" -eq 0 ]]; then
    assert_pass 0 "Unit: output is the byte-sorted unique arguments, NUL-delimited"
else
    UNIT_DETAIL="expected (hex): $(od -An -v -tx1 < "$UNIT_DIR/expected" | tr -s ' \n' ' ')
actual (hex):   $(od -An -v -tx1 < "$UNIT_DIR/actual" | tr -s ' \n' ' ')"
    assert_pass 1 "Unit: output is the byte-sorted unique arguments, NUL-delimited" "$UNIT_DETAIL"
fi
echo ""

# ---------------------------------------------------------------------------
# Round trips: generate + verify per tool configuration and SHA-256 command.
# ---------------------------------------------------------------------------
for sha_tool in shasum sha256sum; do
    if ! command -v "$sha_tool" >/dev/null 2>&1; then
        echo "SKIP: $sha_tool is not installed on this host; its round trip needs it on PATH"
        echo ""
        continue
    fi
    other_sha_tool=shasum
    [[ "$sha_tool" == "shasum" ]] && other_sha_tool=sha256sum

    for cfg in jq python3 shell; do
        case "$cfg" in
            jq) cfg_tools=(jq python3) ;;
            python3)
                if ! command -v python3 >/dev/null 2>&1; then
                    echo "SKIP: python3 is not installed on this host; skipping the python3 configuration"
                    echo ""
                    continue
                fi
                cfg_tools=(python3)
                ;;
            shell) cfg_tools=() ;;
        esac
        label="[$sha_tool, $cfg]"
        echo "Round trip: $sha_tool, $cfg configuration"

        GEN_BIN=$(make_bin "gen-$sha_tool-$cfg" "$sha_tool" ${cfg_tools[@]+"${cfg_tools[@]}"}) || exit 1
        if [[ "$cfg" == "jq" ]]; then
            VERIFY_BIN="$GEN_BIN"
        else
            VERIFY_BIN=$(make_bin "verify-$sha_tool-$cfg" "$sha_tool" jq ${cfg_tools[@]+"${cfg_tools[@]}"}) || exit 1
        fi

        # Controls: each restricted PATH really is the configuration claimed.
        assert_eq "" "$(exposed_tools "$GEN_BIN" "$other_sha_tool")" \
            "$label: the generate PATH hides $other_sha_tool, so detect_sha_cmd selects $sha_tool"
        assert_eq "${cfg_tools[*]-}" "$(exposed_tools "$GEN_BIN" jq python3)" \
            "$label: the generate PATH exposes exactly [${cfg_tools[*]-none}] of jq and python3"
        assert_eq "jq" "$(exposed_tools "$VERIFY_BIN" jq)" "$label: the verify PATH exposes jq"

        REPO=$(seed_repo) || exit 1

        # generate
        ( cd "$REPO" && env PATH="$GEN_BIN" bash "$VERIFY_SCRIPT" generate --quiet ) 2>"$GEN_BIN/generate.err"
        gen_rc=$?
        assert_eq "0" "$gen_rc" "$label: generate exits 0"
        if [[ "$gen_rc" != "0" ]]; then
            sed 's/^/      /' "$GEN_BIN/generate.err"
        fi
        MANIFEST_PATH="$REPO/.loom/manifest.json"
        MANIFEST=$(cat "$MANIFEST_PATH" 2>/dev/null)
        jq -e . "$MANIFEST_PATH" >/dev/null 2>&1
        assert_pass "$?" "$label: generate writes parseable JSON (jq -e .)" "$(head -40 "$MANIFEST_PATH" 2>/dev/null)"
        assert_eq "$EXPECTED_COUNT" "$(jq '.file_count' "$MANIFEST_PATH" 2>/dev/null)" \
            "$label: file_count is $EXPECTED_COUNT"
        assert_eq "$EXPECTED_COUNT" "$(jq '(.files // {}) | length' "$MANIFEST_PATH" 2>/dev/null)" \
            "$label: files lists $EXPECTED_COUNT entries"
        assert_contains "$MANIFEST" '".claude/commands/loom/two\nlines.md": {' \
            "$label: the newline in the file name is written as a JSON escape"
        for i in "${!TRACKED[@]}"; do
            rel="${TRACKED[$i]}"
            desc="${TRACKED_DESC[$i]}"
            assert_eq "true" "$(jq --arg p "$rel" '(.files // {}) | has($p)' "$MANIFEST_PATH" 2>/dev/null)" \
                "$label: the manifest has an entry for $desc"
            assert_eq "$(digest_of "$REPO/$rel")" \
                "$(jq -r --arg p "$rel" '.files[$p].sha256 // ""' "$MANIFEST_PATH" 2>/dev/null)" \
                "$label: $desc records the digest of its content"
            assert_eq "$(wc -c < "$REPO/$rel" | tr -d '[:space:]')" \
                "$(jq -r --arg p "$rel" '.files[$p].size // ""' "$MANIFEST_PATH" 2>/dev/null)" \
                "$label: $desc records its byte size"
        done

        # verify on the original contents
        ( cd "$REPO" && env PATH="$VERIFY_BIN" bash "$VERIFY_SCRIPT" verify --quiet ) >/dev/null 2>&1
        assert_eq "0" "$?" "$label: verify exits 0 on the original contents"
        JSON_OUT=$( cd "$REPO" && env PATH="$VERIFY_BIN" bash "$VERIFY_SCRIPT" verify --json 2>&1 )
        assert_eq "0" "$?" "$label: verify --json exits 0 on the original contents"
        assert_eq "ok" "$(printf '%s' "$JSON_OUT" | jq -r '.status' 2>/dev/null)" \
            "$label: verify --json reports status ok"
        assert_eq "$EXPECTED_COUNT" "$(printf '%s' "$JSON_OUT" | jq '.ok' 2>/dev/null)" \
            "$label: verify --json counts all $EXPECTED_COUNT files as matching"

        # verify after the content of the newline-named file changes
        printf 'tampered\n' >> "$REPO/$NL_NAME_FILE"
        ( cd "$REPO" && env PATH="$VERIFY_BIN" bash "$VERIFY_SCRIPT" verify --quiet ) >/dev/null 2>&1
        assert_eq "1" "$?" "$label: verify exits 1 after the newline-named file's content changes"
        JSON_OUT=$( cd "$REPO" && env PATH="$VERIFY_BIN" bash "$VERIFY_SCRIPT" verify --json 2>&1 )
        assert_eq "1" "$?" "$label: verify --json exits 1 after the content change"
        assert_eq "drift" "$(printf '%s' "$JSON_OUT" | jq -r '.status' 2>/dev/null)" \
            "$label: verify --json reports status drift"
        assert_eq '[".claude/commands/loom/two\nlines.md"]' "$(printf '%s' "$JSON_OUT" | jq -c '[.modified[].path]' 2>/dev/null)" \
            "$label: the report names the newline-named file"
        echo ""
    done
done

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo "==============================="
echo "Tests run:    $TESTS_RUN"
echo -e "Tests passed: ${GREEN}$TESTS_PASSED${NC}"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "Tests failed: ${RED}$TESTS_FAILED${NC}"
    exit 1
fi
if [[ $TESTS_RUN -eq 0 ]]; then
    echo "SKIP: no tool configuration could be exercised on this host"
    exit 0
fi
echo "All tests passed."
exit 0
