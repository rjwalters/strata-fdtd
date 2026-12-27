#!/usr/bin/env bash
# Exercise the attended sweep's brief recipe and the commit trailers Git reads.
set -euo pipefail

root="$(cd -P "$(dirname "$0")/../.." && pwd)"
# Installed tests live under .loom; their prompts live at the repository root.
if [[ ${root##*/} == .loom ]]; then
    root=${root%/*}
fi
commands="$root/.claude/commands/loom"
recipe=$(awk '
    /^\*\*Commit attribution for attended Builder and Doctor Tasks/ { section = 1 }
    section && /^```bash$/ { code = 1; next }
    code && /^```$/ { exit }
    code { print }
' "$commands/sweep-execution-model.md")
[[ -n "$recipe" ]] || { echo 'Missing attended dispatch recipe' >&2; exit 1; }

# Each lifecycle entry point must pass the recipe's output in its own brief.
check_site() {
    local file=$1 start=$2 end=$3
    sed -n "/^$start/,/^$end/p" "$commands/$file" |
        grep -F 'Commit attribution for attended Builder and Doctor Tasks' >/dev/null || {
            echo "Missing attribution in $file at $start" >&2
            exit 1
        }
}
check_site sweep-wave-lifecycle.md '### 4[.] Builder' '### 5[.]'
check_site sweep-wave-lifecycle.md '### 6[.] Doctor' '### 7[.]'
check_site sweep-mode-c-lifecycle.md '#### C1b[.]' '#### C1c[.]'

repo=$(mktemp -d)
trap 'rm -rf "$repo"' EXIT
git init -q "$repo"
cd "$repo"
git config user.name Fixture
git config user.email fixture@example.invalid

session_coauthor='Co-authored-by: Claude Opus 5.5 <noreply@anthropic.com>'
check_dispatch() {
    local role=$1 task_model=$2 expected=$3 brief actual
    brief=$(task_model="$task_model" session_coauthor="$session_coauthor" bash -eu -c "$recipe")
    [[ "$brief" == "$expected" ]]
    git commit -qm "$role fixture" -m "$(printf 'Loom-Issue: owner/repo#1\n%s' "$brief")" --allow-empty
    actual=$(git log -1 --format='%(trailers:key=Co-authored-by,valueonly)')
    [[ "$actual" == "${expected#*: }" ]]
    [[ $(git log -1 --format='%(trailers:key=Loom-Issue,valueonly)') == owner/repo#1 ]]
    printf '%s -> %s\n' "$role" "$actual"
}

check_dispatch Builder sonnet 'Co-authored-by: Claude sonnet <noreply@anthropic.com>'
check_dispatch Doctor haiku 'Co-authored-by: Claude haiku <noreply@anthropic.com>'
check_dispatch Builder '' "$session_coauthor"
check_dispatch Doctor '' "$session_coauthor"
