#!/usr/bin/env bash
# test-verify-install-check-links-fds.sh - regression tests for verify-install.sh
# check-links on a large install (issue #17482).
#
# check-links used to extract the link targets of each installed .md file
# through a process substitution of its own, inside the loop over the files.
# bash 3.2.57 (stock macOS) keeps the descriptor of each such substitution
# open for the rest of the loop, so the checker held one more descriptor per
# file: at the macOS default of 256 the 248th file exhausted them, after which
# the check read garbage — on macOS the shell died with SIGTRAP (libmalloc
# free-block corruption), and the installer reported the crash as "Some
# intra-repo links in installed files are dangling". The checker now batches
# its inputs and keeps a fixed number of descriptors open.
#
# Test strategy: seed a temp git repo whose install-metadata.json lists a
# synthetic 603-file install (601 numbered docs spread over three install
# directories, one doc whose name contains a space, one whose name contains
# a newline), each doc carrying a relative link, an install-rooted link and
# a backtick-only path that must resolve, links that must be skipped
# (external, in-page anchor, a `Create` tutorial line, a fenced block), and
# optionally one dangling link. Then:
#   1. check-links passes under `ulimit -n 64` and reports every file.
#   2. Nothing grows with the file count: the most descriptors the checker
#      shell holds at any point is the same for 603 files as for 1 (a DEBUG
#      trap planted through BASH_ENV samples /dev/fd), and its awk passes are
#      a handful rather than two per file (a logging awk shim first on PATH).
#   3. A dangling link in the first, the last and every hundredth doc, and in
#      each oddly named doc, is reported against its own file; nothing inside
#      a fence or on a Create line is.
#
# The macOS crash itself is not reproduced, and does not need to be: on any
# bash 3.2 the old form fails checks 1 and 2 (on Linux bash 3.2.57 it held
# 609 descriptors for 601 files and, under `ulimit -n 64`, stopped after 51
# files with a false pass). bash 5 closes each descriptor, and there only the
# awk-pass half of check 2 fails for it.
#
# Like test-verify-install-scope.sh, this suite resolves its subject the way
# each layout lays it out: the installed `.loom/scripts/verify-install.sh`
# first, then the `defaults/scripts/` source copy (#6194).
#
# Usage:
#   bash .loom/scripts/tests/test-verify-install-check-links-fds.sh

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
YELLOW='\033[1;33m'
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
        printf '%s\n' "$haystack" | tail -20 | sed 's/^/      /'
    fi
}

assert_not_contains() {
    local haystack="$1" needle="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" != *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (found unexpected '$needle')"
    fi
}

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
            printf '%s\n' "$detail" | tail -20 | sed 's/^/      /'
        fi
    fi
}

if [[ ! -f "$VERIFY_SCRIPT" ]]; then
    echo "ERROR: $VERIFY_SCRIPT not found" >&2
    exit 1
fi

unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1

NL=$'\n'
DOCS=601
# Added to every tree of more than one doc, so a large tree also carries a
# file name with a space and one with a newline.
DOC_SPACE=".loom/docs/with space.md"
DOC_NL=".loom/docs/two${NL}lines.md"
LARGE_FILES=$((DOCS + 2))
DANGLING_EVERY=100
# Docs 1, 101, ... take a dangling link, and so do both oddly named docs.
DANGLING_TOTAL=$(( (DOCS - 1) / DANGLING_EVERY + 3 ))

WORKDIR=""
cleanup() {
    if [[ -n "$WORKDIR" ]]; then
        rm -rf -- "$WORKDIR"
    fi
}
trap cleanup EXIT

WORKDIR=$(mktemp -d "${TMPDIR:-/tmp}/loom-vchecklinks.XXXXXX")
if [[ ! -d "$WORKDIR" || ! -w "$WORKDIR" || ! -x "$WORKDIR" ]]; then
    printf 'ERROR: could not allocate the fixture root directory (%s)\n' "${TMPDIR:-/tmp}" >&2
    exit 1
fi

# doc_path <n>: the tracked path of numbered doc n, round-robin over the
# three directories an install ships markdown to.
doc_path() {
    local n
    n=$(printf '%03d' "$1")
    case $(( $1 % 3 )) in
        0) printf '.loom/docs/%s.md' "d$n" ;;
        1) printf '.loom/docs/sub/deep/%s.md' "d$n" ;;
        *) printf '.claude/commands/loom/%s.md' "d$n" ;;
    esac
}

# write_doc <repo> <rel> <prefix-of-relative-target> [<dangling-target>]
write_doc() {
    local repo="$1" rel="$2" up="$3" broken="${4:-}"
    mkdir -p "$repo/${rel%/*}"
    {
        echo "Relative: [sibling](${up}target.md)"
        echo "Rooted: [guide](.loom/docs/target.md)"
        echo "Backtick: \`.loom/docs/target.md\` and \`.loom/docs/target.md#anchor\`"
        echo "Skipped: [ext](https://example.com/x) [m](mailto:a@b.c) [l](#local)"
        echo "Create \`.loom/docs/placeholder.md\`: a tutorial line, not a link."
        echo "Placeholder: \`.loom/roles/*.md\` and \`.loom/roles/<name>.md\`"
        printf '```markdown\n[fenced](FENCED-MISSING.md) and `.loom/docs/fenced-missing.md`\n```\n'
        if [[ -n "$broken" ]]; then
            echo "Broken: [gone]($broken)"
        fi
    } > "$repo/$rel"
}

# seed_tree <repo> <docs> <dangling-every>: a git repo holding an install of
# <docs> numbered docs. With a non-zero <dangling-every>, every doc whose
# 1-based number is 1 modulo it gets a dangling link, and so do the two oddly
# named docs.
seed_tree() {
    local repo="$1" docs="$2" every="$3"
    local i rel up broken pad
    local entries=() planted=""
    mkdir -p "$repo/.loom/docs"
    git -C "$repo" init -q
    echo "target" > "$repo/.loom/docs/target.md"
    if [[ "$every" -gt 0 ]]; then
        planted=1
    fi
    for ((i = 1; i <= docs; i++)); do
        rel=$(doc_path "$i")
        case "$rel" in
            .claude/*) up="../../../.loom/docs/" ;;
            .loom/docs/sub/*) up="../../" ;;
            *) up="" ;;
        esac
        broken=""
        if [[ "$every" -gt 0 && $(( (i - 1) % every )) -eq 0 ]]; then
            pad=$(printf '%03d' "$i")
            broken="missing-${pad}.md"
        fi
        write_doc "$repo" "$rel" "$up" "$broken"
        entries+=("$rel")
    done
    if [[ "$docs" -gt 1 ]]; then
        write_doc "$repo" "$DOC_SPACE" "" "${planted:+missing space.md}"
        write_doc "$repo" "$DOC_NL" "" "${planted:+missing newline.md}"
        entries+=("$DOC_SPACE" "$DOC_NL")
    fi
    {
        printf '{\n  "loom_version": "0.20.146",\n  "loom_commit": "deadbee",\n  "installed_files": [\n'
        for ((i = 0; i < ${#entries[@]}; i++)); do
            if [[ "$i" -gt 0 ]]; then
                printf ',\n'
            fi
            printf '    "%s"' "${entries[i]//$NL/\\n}"
        done
        printf '\n  ]\n}\n'
    } > "$repo/.loom/install-metadata.json"
}

# run_checker <repo> [VAR=value ...]: check-links in <repo>; RC and OUT hold
# the exit status and the merged output.
run_checker() {
    local repo="$1"
    shift
    OUT=$(cd "$repo" && env "$@" bash "$VERIFY_SCRIPT" check-links 2>&1)
    RC=$?
}

# run_checker_limited <repo>: the same under `ulimit -n 64`. A host whose hard
# limit is below that keeps its stricter limit; the point is the ceiling.
run_checker_limited() {
    local repo="$1"
    OUT=$(cd "$repo" && { ulimit -n 64 2>/dev/null || true; } && bash "$VERIFY_SCRIPT" check-links 2>&1)
    RC=$?
}

lines_in() {
    wc -l < "$1" | tr -d '[:space:]'
}

# In a UTF-8 locale the accented letters belong to the adjacent identifier.
# The same locale treats the punctuation around a tutorial instruction as
# word boundaries. Only its backtick path is exempt.
UTF8_LOCALE=$(locale -a | awk 'tolower($0) ~ /utf-?8$/ { print; exit }')
if [[ -n "$UTF8_LOCALE" ]]; then
    WORDS="$WORKDIR/words"
    git init -q "$WORDS" || exit 1
    mkdir -p "$WORDS/.loom/docs"
    cat > "$WORDS/.loom/docs/words.md" <<'EOF'
The `createÉquipe` command reads `.loom/docs/missing.md`.
The `écreate` command reads `.loom/docs/other.md`.
EOF
    run_checker "$WORDS" LC_ALL="$UTF8_LOCALE"
    assert_eq 6 "$RC" "missing links on UTF-8 lines fail the check"
    assert_contains "$OUT" ".loom/docs/words.md -> .loom/docs/missing.md" "an accented suffix preserves the backtick link"
    assert_contains "$OUT" ".loom/docs/words.md -> .loom/docs/other.md" "an accented prefix preserves the backtick link"
    printf '«CrEaTe» `.loom/docs/tutorial.md`.\n' > "$WORDS/.loom/docs/words.md"
    run_checker "$WORDS" LC_ALL="$UTF8_LOCALE"
    assert_pass "$RC" "a file containing only a tutorial instruction passes" "$OUT"
    printf 'Create `.loom/docs/tutorial.md` using [this template](template.md).\n' > "$WORDS/.loom/docs/words.md"
    run_checker "$WORDS" LC_ALL="$UTF8_LOCALE"
    assert_contains "$OUT" ".loom/docs/words.md -> template.md" "the tutorial's Markdown link is still checked"
else
    echo "SKIP: standalone Create in UTF-8 prose requires an installed UTF-8 locale"
fi

# The original backtick matcher uses grep ranges in the caller's collation.
# C excludes é. In locales such as glibc en_US.UTF-8, [A-Za-z] includes it.
ACCENTS="$WORKDIR/accents"
git init -q "$ACCENTS" || exit 1
mkdir -p "$ACCENTS/.loom/docs"
printf '%s\n' '{"installed_files":[".loom/docs/guide.md"]}' > "$ACCENTS/.loom/install-metadata.json"
printf '%s\n' 'Read `.loom/docs/café.md`.' > "$ACCENTS/.loom/docs/guide.md"
run_checker "$ACCENTS" LC_ALL=C
assert_pass "$RC" "the C locale excludes the accented backtick path" "$OUT"

collating_locale=""
while IFS= read -r candidate; do
    if printf '%s\n' é | LC_ALL="$candidate" grep -qxE '[A-Za-z]'; then
        collating_locale="$candidate"
        break
    fi
done < <(printf '%s\n' "${LC_ALL:-${LC_COLLATE:-${LANG:-C}}}"; locale -a)
if [[ -n "$collating_locale" ]]; then
    run_checker "$ACCENTS" LC_ALL="$collating_locale"
    assert_eq 6 "$RC" "a missing accented backtick path fails in $collating_locale"
    assert_contains "$OUT" ".loom/docs/guide.md -> .loom/docs/café.md" "the accented target is named"
    touch "$ACCENTS/.loom/docs/café.md"
    run_checker "$ACCENTS" LC_ALL="$collating_locale"
    assert_pass "$RC" "the accented path resolves once the target exists" "$OUT"
else
    echo "SKIP: no installed locale includes é in grep's [A-Za-z] range"
fi

# Some awks are byte-oriented even in a UTF-8 locale. Exercise the fence rule
# when the caller's awk treats U+2003 (EM SPACE) as whitespace.
if [[ -n "$UTF8_LOCALE" ]] && printf '\342\200\203\n' |
    LC_ALL="$UTF8_LOCALE" awk '$0 !~ /^[[:space:]]$/ { exit 1 }'; then
    FENCES="$WORKDIR/fences"
    git init -q "$FENCES" || exit 1
    mkdir -p "$FENCES/.loom/docs"
    printf '%s\n' $'    \342\200\203```markdown' '    example text' '    ```' '' \
        '[Required reference](missing.md)' > "$FENCES/.loom/docs/fences.md"
    run_checker "$FENCES" LC_ALL="$UTF8_LOCALE"
    assert_eq 6 "$RC" "a missing link after a UTF-8-indented fence fails the check"
    assert_contains "$OUT" ".loom/docs/fences.md -> missing.md" "the link after the fence is checked"
else
    echo "SKIP: Unicode fence indentation requires a UTF-8 locale and awk support for U+2003"
fi

# On Linux a 512 KiB stack reduces ARG_MAX to 128 KiB. Exercise both a
# repeated checkout prefix and a batch whose relative names alone exceed it.
run_checker_small_stack() {
    OUT=$(
        cd "$1" || exit 1
        if [[ "$OSTYPE" == linux* ]]; then ulimit -s 512 || exit 1; fi
        bash "$VERIFY_SCRIPT" check-links 2>&1
    )
    RC=$?
}

segment=$(printf '%0225d' 0)
deep="$segment/$segment/$segment"
for layout in long-checkout long-operands; do
    repo="$WORKDIR/$layout"
    docs=".loom/docs"
    if [[ "$layout" == long-checkout ]]; then
        repo="$repo/$deep"
    else
        docs="$docs/$deep"
    fi
    mkdir -p "$repo/$docs" || exit 1
    git -C "$repo" init -q || exit 1
    for ((i = 1; i <= 200; i++)); do
        printf '[first](1.md)\n' > "$repo/$docs/$i.md" || exit 1
    done
    run_checker_small_stack "$repo/$docs"
    assert_pass "$RC" "$layout fits the host argument limit" "$OUT"
    assert_contains "$OUT" "(200 file(s) checked)" "$layout checks every file from a subdirectory"

    # The summary counts input files. Break the shared link to prove each
    # file also made it through extraction, including the final batch.
    mv "$repo/$docs/1.md" "$repo/$docs/201.md" || exit 1
    run_checker_small_stack "$repo/$docs"
    assert_eq 6 "$RC" "$layout reports the missing target"
    assert_contains "$OUT" "200 dangling link(s) found" "$layout resolves a link from each of the 200 files"
done

# ---------------------------------------------------------------------------
echo "Large install: a clean $LARGE_FILES-file tree passes under ulimit -n 64"
BIG_CLEAN="$WORKDIR/big-clean"
seed_tree "$BIG_CLEAN" "$DOCS" 0
run_checker_limited "$BIG_CLEAN"
assert_pass "$RC" "check-links exits 0 under ulimit -n 64" "$OUT"
assert_contains "$OUT" "All intra-repo links resolve ($LARGE_FILES file(s) checked)" \
    "every one of the $LARGE_FILES files was checked, oddly named ones included"
echo ""

# ---------------------------------------------------------------------------
echo "Growth: nothing the checker opens scales with the file count"
SMALL="$WORKDIR/small"
seed_tree "$SMALL" 1 0

# An awk shim first on PATH logs every pass, then gets out of the way.
REAL_AWK=$(command -v awk)
SHIM="$WORKDIR/awk-shim"
mkdir -p "$SHIM"
cat > "$SHIM/awk" <<'EOF'
#!/bin/sh
printf 'awk\n' >> "$CLFDS_AWK_LOG"
exec "$CLFDS_REAL_AWK" "$@"
EOF
chmod +x "$SHIM/awk"

# verify-install.sh sets no trap of its own, so traps planted through BASH_ENV
# survive into the check. functrace hands the DEBUG trap to every function;
# it samples /dev/fd before each command, and the EXIT trap reports the
# high-water mark: a descriptor held per file is open right there, in the
# checker itself rather than in a child.
PROBE="$WORKDIR/fd-probe.sh"
cat > "$PROBE" <<'EOF'
FD_MAX=0
_clfds_fdmax() {
    set -- /dev/fd/*
    if [ "$#" -gt "$FD_MAX" ]; then
        FD_MAX=$#
    fi
    return 0
}
set -o functrace
trap _clfds_fdmax DEBUG
trap 'printf "%s\n" "$FD_MAX" > "$CLFDS_FD_OUT"' EXIT
EOF

AWK_BIG="$WORKDIR/awk-big.log"
AWK_SMALL="$WORKDIR/awk-small.log"
FD_BIG="$WORKDIR/fd-big.txt"
FD_SMALL="$WORKDIR/fd-small.txt"
: > "$AWK_BIG"
: > "$AWK_SMALL"
: > "$FD_BIG"
: > "$FD_SMALL"

run_checker "$BIG_CLEAN" PATH="$SHIM:$PATH" CLFDS_AWK_LOG="$AWK_BIG" CLFDS_REAL_AWK="$REAL_AWK" \
    BASH_ENV="$PROBE" CLFDS_FD_OUT="$FD_BIG"
assert_pass "$RC" "check-links exits 0 with the awk shim and the descriptor probe in place" "$OUT"
assert_contains "$OUT" "($LARGE_FILES file(s) checked)" "the large tree was fully checked"
run_checker "$SMALL" PATH="$SHIM:$PATH" CLFDS_AWK_LOG="$AWK_SMALL" CLFDS_REAL_AWK="$REAL_AWK" \
    BASH_ENV="$PROBE" CLFDS_FD_OUT="$FD_SMALL"
assert_pass "$RC" "check-links exits 0 on the one-file tree" "$OUT"
assert_contains "$OUT" "(1 file(s) checked)" "the one-file tree was fully checked"

AWK_BIG_N=$(lines_in "$AWK_BIG")
AWK_SMALL_N=$(lines_in "$AWK_SMALL")
FD_BIG_N=$(cat "$FD_BIG")
FD_SMALL_N=$(cat "$FD_SMALL")
echo "  awk passes: $AWK_SMALL_N for 1 file, $AWK_BIG_N for $LARGE_FILES files; descriptors held at peak: $FD_SMALL_N and $FD_BIG_N"

# One awk pass per file was the old form (two, in fact). The bound allows one
# pass per twenty files; batching keeps it far lower.
if [[ "$AWK_BIG_N" -gt 0 && $(( AWK_BIG_N * 20 )) -lt "$LARGE_FILES" ]]; then
    assert_pass 0 "awk passes stay a handful for $LARGE_FILES files ($AWK_BIG_N), not two per file"
else
    assert_pass 1 "awk passes stay a handful for $LARGE_FILES files ($AWK_BIG_N), not two per file"
fi

if [[ "$FD_SMALL_N" -ge 3 ]]; then
    assert_eq "$FD_SMALL_N" "$FD_BIG_N" \
        "the checker holds no more descriptors at peak after $LARGE_FILES files than after 1"
else
    echo -e "  ${YELLOW}SKIP${NC}: /dev/fd does not list the shell's descriptors on this host"
fi
echo ""

# ---------------------------------------------------------------------------
echo "Large install with dangling links: each is reported against its own file"
BIG_DANGLING="$WORKDIR/big-dangling"
seed_tree "$BIG_DANGLING" "$DOCS" "$DANGLING_EVERY"
run_checker_limited "$BIG_DANGLING"
assert_eq "6" "$RC" "check-links exits 6 under ulimit -n 64"
assert_contains "$OUT" "$DANGLING_TOTAL dangling link(s) found" "exactly the $DANGLING_TOTAL planted dangling links are counted"
i=0
while (( i < DOCS )); do
    rel=$(doc_path $((i + 1)))
    pad=$(printf '%03d' "$((i + 1))")
    assert_contains "$OUT" "  $rel -> missing-${pad}.md" "doc $((i + 1)) -> its own dangling target"
    i=$((i + DANGLING_EVERY))
done
assert_contains "$OUT" "  $DOC_SPACE -> missing space.md" "the doc whose name contains a space -> its dangling target"
assert_contains "$OUT" "  $DOC_NL -> missing newline.md" "the doc whose name contains a newline -> its dangling target, as one entry"
assert_not_contains "$OUT" "FENCED-MISSING.md" "a link inside a fence is not reported"
assert_not_contains "$OUT" "fenced-missing.md" "a backtick path inside a fence is not reported"
assert_not_contains "$OUT" "placeholder.md" "a Create tutorial line is not reported"
assert_eq "$DANGLING_TOTAL" "$(printf '%s\n' "$OUT" | grep -c ' -> missing')" "no other link is reported"
echo ""

# ---------------------------------------------------------------------------
echo "==============================="
echo "Tests run:    $TESTS_RUN"
echo -e "Tests passed: ${GREEN}$TESTS_PASSED${NC}"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "Tests failed: ${RED}$TESTS_FAILED${NC}"
    exit 1
fi
echo "All tests passed."
exit 0
