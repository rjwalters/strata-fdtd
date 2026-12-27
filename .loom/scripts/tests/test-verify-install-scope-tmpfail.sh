#!/usr/bin/env bash
# An allocation failure must stop the verifier suite before it uses the caller.
set -euo pipefail

suite="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/test-verify-install-scope.sh"
command -v jq >/dev/null || { echo 'SKIP: jq is required'; exit 0; }
scratch=$(command mktemp -d "${TMPDIR:-/tmp}/loom-allocation.XXXXXX")
[[ -d "$scratch" ]]
scratch=$(cd "$scratch" && pwd)
trap 'rm -rf -- "$scratch"' EXIT
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export TMPDIR="$scratch/temporary files"
mkdir -p "$TMPDIR" "$scratch/caller"
cd "$scratch/caller"
git init -q
git config user.name 'Fixture owner'
git config user.email 'fixture@example.invalid'
echo 'tracked sentinel' > CLAUDE.md
git add CLAUDE.md
git commit -qm 'Seed caller'
echo 'local edit' >> CLAUDE.md
echo 'untracked sentinel' > local.txt

snapshot() {
    git rev-parse HEAD
    git status --porcelain=v1 --untracked-files=all
    git diff --binary HEAD
    git hash-object local.txt
    git config --local --null --list
}
snapshot > "$scratch/before"

# Log only fixture requests. Delegate mktemp calls from the verifier itself.
# An exported function works even on hosts with a noexec temporary directory.
export scratch
mktemp() {
    case "${*: -1}" in
        */loom-vscope.XXXXXX|*/loom-vscope-fb.XXXXXX|*/loom-vlinked.XXXXXX|*/loom-vlinked-host.XXXXXX|*/loom-vlinked-other.XXXXXX) ;;
        *) command mktemp "$@"; return ;;
    esac
    printf '%s\n' "${*: -1}" >> "$scratch/calls"
    if [[ $(wc -l < "$scratch/calls") -eq $fail_at ]]; then
        case "$mode" in
            file) printf '%s\n' "$scratch/plain-file"; return 0 ;;
            empty) return 0 ;;
            error) return 1 ;;
            error-with-path) command mktemp "$@"; return 1 ;;
        esac
    fi
    command mktemp "$@"
}
export -f mktemp

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

check_failure() {
    export fail_at="$1" mode="$2"
    local expected_calls="$3"
    : > "$scratch/calls"
    if bash "$suite" > "$scratch/output" 2>&1; then
        fail "$mode at allocation $fail_at returned success"
    fi
    snapshot > "$scratch/after"
    cmp "$scratch/before" "$scratch/after" || fail "$mode changed the caller"
    grep -q 'could not allocate fixture directory' "$scratch/output" ||
        fail "missing allocation diagnostic ($mode, allocation $fail_at)"
    [[ $(wc -l < "$scratch/calls") -eq $expected_calls ]] ||
        fail "unexpected number of allocations ($mode, allocation $fail_at)"
}

touch "$scratch/plain-file"
check_failure 1 file 1

# Discover every fixture call on the happy path: ordinary, fallback, nested,
# and the linked-install templates.
export fail_at=0 mode=pass
: > "$scratch/calls"
bash "$suite" > "$scratch/output" 2>&1 || { cat "$scratch/output" >&2; exit 1; }
count=$(wc -l < "$scratch/calls")
fallback=$(awk '/\/loom-vscope-fb\.XXXXXX$/ { print NR; exit }' "$scratch/calls")
[[ $count -gt 1 && -n "$fallback" ]] || fail 'missing ordinary or fallback fixture'
for linked in loom-vlinked loom-vlinked-host loom-vlinked-other; do
    grep -Fxq "$TMPDIR/$linked.XXXXXX" "$scratch/calls" || fail "missing $linked fixture"
done
for ((i=1; i<=count; i++)); do
    check_failure "$i" error "$i"
done
check_failure 1 empty 1
check_failure "$fallback" empty "$fallback"
check_failure "$fallback" file "$fallback"
check_failure 1 error-with-path 1
TMPDIR="$scratch/missing" check_failure 0 pass 1
echo "PASS: all $count fixture allocations stop on failure and preserve the caller"
