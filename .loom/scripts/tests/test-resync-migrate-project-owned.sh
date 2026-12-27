#!/usr/bin/env bash
# test-resync-migrate-project-owned.sh - resync-installed.sh moves a repo's
# own hooks and roles out of the Loom-managed directories (#16396)
#
# THE FAILURE MODE THIS GUARDS AGAINST
#
# `.loom/hooks/` and `.loom/roles/` are Loom-managed, yet a repo keeps its own
# files there: `post-worktree.sh` (run by worktree.sh), a customized copy of
# guard-readonly-dirs.sh.template, a custom role. A linked install (epic
# #16387) replaces both directories with read-only symlinks, which cannot hold
# them. Their home is the consumer-owned `.loom-project/hooks|roles/`, which
# every resolver reads first; resync moves them there so the layout is right
# whether or not the repo is ever linked.
#
# The move must be safe on the fleet-wide updater path, so this suite pins:
#   1. an unshipped hook and a custom role move; a shipped hook does not;
#   2. a second run moves nothing (idempotent);
#   3. an identical copy already at the new location -> the legacy one is
#      dropped; a DIFFERENT one -> both kept, nothing overwritten, said aloud;
#   4. --dry-run previews and writes nothing;
#   5. a file Loom retired upstream is removed, not adopted as the repo's;
#   6. a symlinked managed directory is left whole — nothing written into it;
#   7. a PINNED file stays (a pin is a per-path contract), and its pin is
#      still live;
#   8. a file a `.claude/settings.json` command names by path stays (move it
#      and a guard silently stops firing), along with its potential helpers.
#
# Split out of test-resync-installed.sh rather than grown in place; the
# fixture below is a trimmed copy of that file's make_fixture().
#
# Usage:
#   ./.loom/scripts/tests/test-resync-migrate-project-owned.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPERS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPT="$HELPERS_DIR/resync-installed.sh"

# shellcheck source=tests/lib/assert.sh
source "$SCRIPT_DIR/lib/assert.sh"

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resync-project-owned.XXXXXX")"
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT

export GIT_AUTHOR_NAME="test" GIT_AUTHOR_EMAIL="test@example.com"
export GIT_COMMITTER_NAME="test" GIT_COMMITTER_EMAIL="test@example.com"
# Keep the user-scope provisioning at the bottom of the script off this host.
export LOOM_RESYNC_SKIP_USER_SCOPE=1

# --- fixture builder ----------------------------------------------------------
# defaults/ ships hooks/guard.sh and roles/builder.md, so any other top-level
# file in .loom/hooks or .loom/roles is the repo's own.
make_fixture() {
    local repo="$WORKDIR/repo"
    rm -rf "$repo"
    mkdir -p "$repo/defaults/hooks" "$repo/defaults/roles" "$repo/defaults/scripts/lib" \
             "$repo/.loom/hooks" "$repo/.loom/roles" "$repo/.loom/scripts/lib"
    git -C "$repo" init -q
    printf '%s\n' hooks/guard.sh roles/builder.md > "$repo/defaults/.loom-hook-role-files"

    printf 'A\n' > "$repo/defaults/hooks/guard.sh"
    printf 'shipped role\n' > "$repo/defaults/roles/builder.md"
    printf 'S\n' > "$repo/defaults/scripts/foo.sh"
    printf 'L\n' > "$repo/defaults/scripts/lib/bar.sh"
    chmod +x "$repo/defaults/hooks/guard.sh" "$repo/defaults/scripts/foo.sh" \
             "$repo/defaults/scripts/lib/bar.sh"

    printf 'A\n' > "$repo/.loom/hooks/guard.sh"
    printf 'shipped role\n' > "$repo/.loom/roles/builder.md"
    printf 'S\n' > "$repo/.loom/scripts/foo.sh"

    printf '{\n  "version": "9.9.9"\n}\n' > "$repo/package.json"
    printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "loom_source": "%s",\n  "installed_files": []\n}\n' \
        "$repo" > "$repo/.loom/install-metadata.json"

    git -C "$repo" add -A >/dev/null 2>&1
    git -C "$repo" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
    echo "$repo"
}

run_resync() { (cd "$1" && bash "$SCRIPT" ${2:-} 2>&1); }

echo "Test group 1: an unshipped hook and a custom role move; a shipped hook stays"
REPO="$(make_fixture)"
printf '#!/bin/bash\n# repo hook\n' > "$REPO/.loom/hooks/post-worktree.sh"
chmod +x "$REPO/.loom/hooks/post-worktree.sh"
printf 'custom role\n' > "$REPO/.loom/roles/my-role.md"
printf '{"suggestedModel":"opus"}\n' > "$REPO/.loom/roles/my-role.json"
OUT="$(run_resync "$REPO")"
RC=$?
if [[ $RC -eq 0 ]]; then
    pass "resync exits 0 after migrating"
else
    fail "resync should exit 0 after migrating (got $RC); out=$OUT"
fi
if [[ -x "$REPO/.loom-project/hooks/post-worktree.sh" && ! -e "$REPO/.loom/hooks/post-worktree.sh" ]]; then
    pass "the repo hook moved to .loom-project/hooks/ with its +x bit"
else
    fail "the repo hook did not move (new=$([[ -e "$REPO/.loom-project/hooks/post-worktree.sh" ]] && echo y || echo n) legacy=$([[ -e "$REPO/.loom/hooks/post-worktree.sh" ]] && echo y || echo n))"
fi
if [[ "$(cat "$REPO/.loom-project/hooks/post-worktree.sh")" == $'#!/bin/bash\n# repo hook' ]]; then
    pass "the moved hook is byte-for-byte the same file"
else
    fail "the moved hook's content changed: $(cat "$REPO/.loom-project/hooks/post-worktree.sh")"
fi
if [[ -f "$REPO/.loom-project/roles/my-role.md" && -f "$REPO/.loom-project/roles/my-role.json" \
      && ! -e "$REPO/.loom/roles/my-role.md" && ! -e "$REPO/.loom/roles/my-role.json" ]]; then
    pass "the custom role (.md and .json) moved to .loom-project/roles/"
else
    fail "the custom role did not move"
fi
if [[ -f "$REPO/.loom/hooks/guard.sh" && ! -e "$REPO/.loom-project/hooks/guard.sh" ]]; then
    pass "a hook Loom ships stays in .loom/hooks/"
else
    fail "a shipped hook was moved or removed"
fi
if [[ -f "$REPO/.loom/roles/builder.md" && ! -e "$REPO/.loom-project/roles/builder.md" ]]; then
    pass "a role Loom ships stays in .loom/roles/"
else
    fail "a shipped role was moved or removed"
fi
if grep -q "moved     .loom/hooks/post-worktree.sh" <<<"$OUT" \
    && grep -q "moved     .loom/roles/my-role.md" <<<"$OUT" \
    && grep -q "moved     .loom/roles/my-role.json" <<<"$OUT"; then
    pass "each move is reported, naming both paths"
else
    fail "the moves were not reported; out=$OUT"
fi

echo "Test group 2: a second run moves nothing (idempotent)"
OUT2="$(run_resync "$REPO")"
RC2=$?
if [[ $RC2 -eq 0 ]] && ! grep -q "moved     " <<<"$OUT2"; then
    pass "the second run reports no move and exits 0"
else
    fail "the second run moved something or failed (rc=$RC2); out=$OUT2"
fi
if [[ -x "$REPO/.loom-project/hooks/post-worktree.sh" && -f "$REPO/.loom-project/roles/my-role.md" \
      && ! -e "$REPO/.loom/hooks/post-worktree.sh" ]]; then
    pass "the layout after the second run is unchanged"
else
    fail "the second run changed the layout"
fi
if git -C "$REPO" status --porcelain | grep -q '^?? .loom-project/'; then
    pass "the new location is left for the repo to commit (it is consumer-owned, not a resync surface)"
else
    fail "expected .loom-project/ to show up as the repo's own untracked change"
fi

echo "Test group 3: both locations present"
# 3a: identical copies -> the legacy one is dropped, so one file answers.
REPO3="$(make_fixture)"
printf 'same\n' > "$REPO3/.loom/hooks/post-worktree.sh"
mkdir -p "$REPO3/.loom-project/hooks"
printf 'same\n' > "$REPO3/.loom-project/hooks/post-worktree.sh"
OUT3="$(run_resync "$REPO3")"
if [[ ! -e "$REPO3/.loom/hooks/post-worktree.sh" && "$(cat "$REPO3/.loom-project/hooks/post-worktree.sh")" == "same" ]] \
    && grep -q "removed   .loom/hooks/post-worktree.sh .*identical copy" <<<"$OUT3"; then
    pass "identical copies: the legacy one is dropped and reported"
else
    fail "identical copies: expected the legacy copy dropped (legacy=$([[ -e "$REPO3/.loom/hooks/post-worktree.sh" ]] && echo y || echo n)); out=$OUT3"
fi
# 3b: differing copies -> both kept, nothing overwritten, said aloud.
REPO3B="$(make_fixture)"
printf 'legacy edit\n' > "$REPO3B/.loom/hooks/post-worktree.sh"
mkdir -p "$REPO3B/.loom-project/hooks"
printf 'newer edit\n' > "$REPO3B/.loom-project/hooks/post-worktree.sh"
OUT3B="$(run_resync "$REPO3B")"
RC3B=$?
if [[ "$(cat "$REPO3B/.loom/hooks/post-worktree.sh")" == "legacy edit" \
      && "$(cat "$REPO3B/.loom-project/hooks/post-worktree.sh")" == "newer edit" ]]; then
    pass "differing copies: both are kept, nothing overwritten"
else
    fail "differing copies: a copy was changed or removed"
fi
if grep -q "DIFFERENT file is already at .loom-project/hooks/post-worktree.sh" <<<"$OUT3B" \
    && ! grep -q "moved     .loom/hooks/post-worktree.sh" <<<"$OUT3B"; then
    pass "differing copies: the standoff is reported, not counted as a move"
else
    fail "differing copies: the standoff was not reported; out=$OUT3B"
fi
if [[ $RC3B -eq 0 ]]; then
    pass "differing copies: the run still succeeds (the legacy copy still resolves)"
else
    fail "differing copies: expected exit 0, got $RC3B"
fi

echo "Test group 4: --dry-run previews the move and writes nothing"
REPO4="$(make_fixture)"
printf '#!/bin/bash\n# repo hook\n' > "$REPO4/.loom/hooks/post-worktree.sh"
OUT4="$(run_resync "$REPO4" --dry-run)"
RC4=$?
if grep -q "would move    .loom/hooks/post-worktree.sh" <<<"$OUT4"; then
    pass "--dry-run reports the move it would make"
else
    fail "--dry-run did not report the move; out=$OUT4"
fi
if [[ -f "$REPO4/.loom/hooks/post-worktree.sh" && ! -e "$REPO4/.loom-project" ]]; then
    pass "--dry-run moved nothing"
else
    fail "--dry-run wrote to disk"
fi
if [[ $RC4 -eq 2 ]]; then
    pass "--dry-run exits 2: there is a change to apply"
else
    fail "--dry-run expected exit 2 with a pending move, got $RC4"
fi

echo "Test group 5: a file Loom retired upstream is removed, not adopted"
REPO5="$(make_fixture)"
printf 'retired long ago\n' > "$REPO5/.loom/hooks/old-loom-hook.sh"
printf '# hooks retired from defaults/\nhooks/old-loom-hook.sh\n' > "$REPO5/defaults/.loom-retired.list"
OUT5="$(run_resync "$REPO5")"
if [[ ! -e "$REPO5/.loom/hooks/old-loom-hook.sh" && ! -e "$REPO5/.loom-project/hooks/old-loom-hook.sh" ]] \
    && grep -q "removed   hooks/old-loom-hook.sh" <<<"$OUT5"; then
    pass "the retired hook is removed as retired, and never migrated"
else
    fail "the retired hook was migrated or left behind (legacy=$([[ -e "$REPO5/.loom/hooks/old-loom-hook.sh" ]] && echo y || echo n) new=$([[ -e "$REPO5/.loom-project/hooks/old-loom-hook.sh" ]] && echo y || echo n)); out=$OUT5"
fi

echo "Test group 6: a symlinked managed directory is left whole"
REPO6="$(make_fixture)"
LINK_TARGET="$WORKDIR/link-root/hooks"
mkdir -p "$LINK_TARGET"
printf "%s\n" "not this repo's" > "$LINK_TARGET/post-worktree.sh"
rm -rf "$REPO6/.loom/hooks"
ln -s "$LINK_TARGET" "$REPO6/.loom/hooks"
OUT6="$(run_resync "$REPO6")"
if [[ -L "$REPO6/.loom/hooks" && -f "$LINK_TARGET/post-worktree.sh" \
      && "$(cat "$LINK_TARGET/post-worktree.sh")" == "not this repo's" \
      && ! -e "$REPO6/.loom-project/hooks/post-worktree.sh" ]]; then
    pass "the migration leaves the linked directory alone (nothing moved out, nothing created for it)"
else
    fail "the migration touched the linked directory"
fi
if ! grep -q "moved     .loom/hooks/" <<<"$OUT6"; then
    pass "no hook move is reported for a linked directory"
else
    fail "a move was reported for a linked directory; out=$OUT6"
fi

echo "Test group 7: a pinned file stays — a pin is a per-path contract"
# A retired hook the repo pinned to keep its fork of is wired to that path by
# name; moving it would break the wiring and leave the pin dead.
REPO7="$(make_fixture)"
printf 'fork\n' > "$REPO7/.loom/hooks/pinned.sh"
printf 'hooks/pinned.sh\n' > "$REPO7/.loom/resync-ignore"
git -C "$REPO7" add .loom/hooks/pinned.sh .loom/resync-ignore >/dev/null 2>&1
OUT7="$(run_resync "$REPO7")"
if [[ -f "$REPO7/.loom/hooks/pinned.sh" && ! -e "$REPO7/.loom-project/hooks/pinned.sh" ]] \
    && grep -q "skipped   .loom/hooks/pinned.sh .*pinned in .loom/resync-ignore" <<<"$OUT7" \
    && ! grep -q "moved     .loom/hooks/pinned.sh" <<<"$OUT7"; then
    pass "a pinned hook is left in place and named, not moved"
else
    fail "a pinned hook was moved or not named (legacy=$([[ -e "$REPO7/.loom/hooks/pinned.sh" ]] && echo y || echo n)); out=$OUT7"
fi
if ! grep -q "pin had no effect: 'hooks/pinned.sh'" <<<"$OUT7"; then
    pass "the pin still counts as live (its file is still where the pin says)"
else
    fail "the pin on an unmoved file was reported dead; out=$OUT7"
fi

echo "Test group 8: a file a settings command names by path stays"
# The readonly-dirs template wires its copy by literal path; move the file and
# that command points at nothing — a guard that silently stops firing.
REPO8="$(make_fixture)"
printf '#!/bin/bash\n# customized\n' > "$REPO8/.loom/hooks/guard-readonly-dirs.sh"
printf '#!/bin/bash\n# nothing names this\n' > "$REPO8/.loom/hooks/post-worktree.sh"
mkdir -p "$REPO8/.claude"
printf '{"hooks":{"PreToolUse":[{"matcher":"Edit|Write","hooks":[{"type":"command","command":".loom/hooks/guard-readonly-dirs.sh"}]}]}}\n' \
    > "$REPO8/.claude/settings.json"
OUT8="$(run_resync "$REPO8")"
if [[ -f "$REPO8/.loom/hooks/guard-readonly-dirs.sh" && ! -e "$REPO8/.loom-project/hooks/guard-readonly-dirs.sh" ]] \
    && grep -q "skipped   .loom/hooks/guard-readonly-dirs.sh .*named by a command in .claude/settings.json" <<<"$OUT8"; then
    pass "the hook a settings command names is left in place and named"
else
    fail "the hook a settings command names was moved or not named; out=$OUT8"
fi
if [[ -f "$REPO8/.loom/hooks/post-worktree.sh" && ! -e "$REPO8/.loom-project/hooks/post-worktree.sh" ]]; then
    pass "the retained hook keeps its sibling in the same directory"
else
    fail "the retained hook lost its sibling"
fi

echo "Test group 9: the release inventory covers the tracked top-level hooks and roles"
SOURCE_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [[ -f "$SOURCE_ROOT/loom-daemon/Cargo.toml" ]]; then
    if git -C "$SOURCE_ROOT" ls-files ':(top,glob)defaults/hooks/*' ':(top,glob)defaults/roles/*' \
            | sed 's#^defaults/##' | diff -u "$SOURCE_ROOT/defaults/.loom-hook-role-files" -; then
        pass "release inventory matches the shipped names, including role symlinks"
    else
        fail "update defaults/.loom-hook-role-files to match the shipped hooks and roles"
    fi
fi

echo "Test group 10: incomplete sources cannot establish migration ownership"
REPO10="$(make_fixture)"
printf 'installed guard\n' > "$REPO10/.loom/hooks/roll-pause.sh"
printf 'hooks/roll-pause.sh\n' >> "$REPO10/defaults/.loom-hook-role-files"
printf 'previously installed\n' > "$REPO10/.loom/roles/old-role.md"
printf 'custom role\n' > "$REPO10/.loom/roles/custom.md"
printf '{"installed_files":[".loom/roles/old-role.md"]}\n' > "$REPO10/.loom/install-metadata.json"
OUT10="$(run_resync "$REPO10")"
if [[ $? -eq 0 && -f "$REPO10/.loom/hooks/guard.sh" && -f "$REPO10/.loom/hooks/roll-pause.sh" \
      && ! -e "$REPO10/.loom-project/hooks" ]]; then
    pass "a partially populated hook source leaves installed guards in place"
else
    fail "a partial source moved an installed hook; out=$OUT10"
fi
if [[ -f "$REPO10/.loom/roles/old-role.md" && ! -e "$REPO10/.loom-project/roles/old-role.md" \
      && -f "$REPO10/.loom-project/roles/custom.md" ]]; then
    pass "a complete role source migrates only files the previous install did not own"
else
    fail "role ownership was misclassified; out=$OUT10"
fi
rm "$REPO10/defaults/.loom-hook-role-files"
printf 'another custom role\n' > "$REPO10/.loom/roles/another.md"
OUT10="$(run_resync "$REPO10" --dry-run)"
if [[ -f "$REPO10/.loom/roles/another.md" && "$OUT10" != *"would move"* ]]; then
    pass "a source without the inventory proposes no moves"
else
    fail "a source without an inventory proposed a move; out=$OUT10"
fi

echo "Test group 11: only regular files with identical permissions can be deduplicated"
REPO="$(make_fixture)"
mkdir -p "$REPO"/.loom-project/{hooks,roles}
printf 'custom role\n' > "$REPO/.loom/roles/team.md"
ln -s ../../.loom/roles/team.md "$REPO/.loom-project/roles/team.md"
printf 'other role\n' > "$REPO/.loom/roles/other.md"
ln -s missing "$REPO/.loom-project/roles/other.md"
printf 'run hook\n' > "$REPO/.loom/hooks/post-worktree.sh"
cp "$REPO/.loom/hooks/post-worktree.sh" "$REPO/.loom-project/hooks/post-worktree.sh"
chmod 755 "$REPO/.loom/hooks/post-worktree.sh"
chmod 644 "$REPO/.loom-project/hooks/post-worktree.sh"
OUT="$(run_resync "$REPO")"
if [[ $? == 0 && -f "$REPO/.loom/roles/team.md" && -L "$REPO/.loom-project/roles/team.md" &&
      -f "$REPO/.loom-project/roles/team.md" && -L "$REPO/.loom-project/roles/other.md" &&
      -f "$REPO/.loom/roles/other.md" && -x "$REPO/.loom/hooks/post-worktree.sh" &&
      ! -x "$REPO/.loom-project/hooks/post-worktree.sh" ]]; then
    pass "live and dangling destination links and differently executable files keep both entries"
else
    fail "migration lost a file or its mode; out=$OUT"
fi

rm -r "$REPO/.loom-project/roles"
ln -s ../.loom/roles "$REPO/.loom-project/roles"
OUT="$(run_resync "$REPO")"
if [[ $? == 0 && -f "$REPO/.loom/roles/team.md" && -L "$REPO/.loom-project/roles" ]]; then
    pass "a project directory pointing to the legacy directory preserves the only file"
else
    fail "migration wrote through a project directory link; out=$OUT"
fi

echo "Test group 12: command registrations and ignored local settings survive staged migration"
REPO="$(make_fixture)"
mkdir -p "$REPO/.claude/commands/loom"
printf 'registered role\n' > "$REPO/.loom/roles/team.md"
ln -s ../../../.loom/roles/team.md "$REPO/.claude/commands/loom/other.md"
mkdir -p "$REPO/.claude/commands/team/tools"
printf 'namespaced role\n' > "$REPO/.loom/roles/nested.md"
ln -s ../../../../.loom/roles/nested.md "$REPO/.claude/commands/team/tools/alias.md"
printf 'top-level role\n' > "$REPO/.loom/roles/top.md"
ln -s ../../.loom/roles/top.md "$REPO/.claude/commands/top.md"
printf 'local hook\n' > "$REPO/.loom/hooks/local.sh"
printf 'ordinary hook\n' > "$REPO/.loom/hooks/ordinary.sh"
printf 'ordinary role\n' > "$REPO/.loom/roles/ordinary.md"
printf '.claude/settings.local.json\n' >> "$REPO/.gitignore"
printf '{"command":".loom/hooks/local.sh"}\n' > "$REPO/.claude/settings.local.json"
git -C "$REPO" add .gitignore .claude/commands .loom/hooks .loom/roles
git -C "$REPO" commit -qm 'Register project role and hooks'
stage="$WORKDIR/staged"
OUT="$(cd "$REPO" && bash "$SCRIPT" --output "$stage" 2>&1)"
if [[ $? == 0 && -f "$stage/.loom/hooks/local.sh" && ! -e "$stage/.loom-project/hooks/local.sh" &&
      -f "$stage/.loom/hooks/ordinary.sh" && "$(cat "$stage/.claude/commands/loom/other.md")" == "registered role" &&
      "$OUT" == *"named by a command in .claude/settings.local.json"* ]]; then
    pass "staged resync honors primary local settings and the existing slash command"
else
    fail "staged migration lost a registration; out=$OUT"
fi
if [[ "$(cat "$stage/.claude/commands/team/tools/alias.md")" == "namespaced role" &&
      "$(cat "$stage/.claude/commands/top.md")" == "top-level role" ]]; then
    pass "commands in nested namespaces and at the top level retain their prompts"
else
    fail "staged migration broke a command link outside the loom namespace"
fi
recipe="$(sed -n '/git --literal-pathspecs add --/p' <<<"$OUT")"
if [[ "$recipe" == *"ordinary.md"* && "$recipe" != *"ordinary.sh"* && "$recipe" != *"local.sh"* ]]; then
    pass "the recipe stages an independent role and keeps the locally registered hook layout intact"
else
    fail "unexpected recipe: $recipe"
fi
OUT="$(run_resync "$REPO")"
if [[ $? == 0 && "$(cat "$REPO/.claude/commands/loom/other.md")" == "registered role" &&
      -f "$REPO/.loom/hooks/local.sh" && -f "$REPO/.loom/hooks/ordinary.sh" ]]; then
    pass "in-place migration agrees with staged migration"
else
    fail "in-place migration lost a registration; out=$OUT"
fi

echo "Test group 13: the printed staging recipe retains tracked hooks and roles"
REPO="$(make_fixture)"
printf '%s\n' '.loom-project/hooks/' '.loom-project/roles/private.md' >> "$REPO/.gitignore"
printf 'hook\n' > "$REPO/.loom/hooks/post-worktree.sh"
chmod +x "$REPO/.loom/hooks/post-worktree.sh"
printf 'private role\n' > "$REPO/.loom/roles/private.md"
printf 'ordinary role\n' > "$REPO/.loom/roles/ordinary.md"
git -C "$REPO" add .gitignore .loom/hooks .loom/roles
git -C "$REPO" commit -qm 'Track consumer files and ignore two destinations'
git -C "$REPO" config status.showUntrackedFiles no
stage="$WORKDIR/ignored-destinations"
OUT="$(cd "$REPO" && bash "$SCRIPT" --output "$stage" 2>&1)"
recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
if [[ -n "$recipe" ]] && (cd "$stage" && bash -c "$recipe"); then
    pass "the printed git add command succeeds in the staging worktree"
else
    fail "could not apply the staging recipe: $recipe"
fi
index_tree="$(git -C "$stage" write-tree)"
for path in hooks/post-worktree.sh roles/private.md; do
    original="$(git -C "$REPO" ls-tree HEAD -- ".loom/$path")"
    if [[ -n "$original" && "$original" == "$(git -C "$stage" ls-tree "$index_tree" -- ".loom/$path")" &&
          -f "$stage/.loom/$path" && "$OUT" == *"Git ignored destination .loom-project/$path"* ]]; then
        pass "$path keeps its tracked contents and mode, and resync reports the ignored destination"
    else
        fail "$path lost its tracked copy or resync did not report the ignored destination"
    fi
done
if [[ "$(git -C "$stage" show :.loom-project/roles/ordinary.md)" == "ordinary role" ]] &&
   ! git -C "$stage" ls-files --error-unmatch -- .loom/roles/ordinary.md >/dev/null 2>&1; then
    pass "the index contains the replacement for the ordinary role"
else
    fail "the ordinary role move was only partially staged"
fi

echo "Test group 14: a hook with repo-owned helpers and a role alias are not split"
REPO="$(make_fixture)"
mkdir -p "$REPO/.loom/hooks/lib"
printf '#!/bin/bash\nsource "$(dirname "$0")/lib/setup.sh"\n' > "$REPO/.loom/hooks/post-worktree.sh"
printf 'echo workspace-ready\n' > "$REPO/.loom/hooks/lib/setup.sh"
chmod +x "$REPO/.loom/hooks/post-worktree.sh"
printf 'team prompt\n' > "$REPO/.loom/roles/team.md"
ln -s team.md "$REPO/.loom/roles/qa.md"
before="$(bash "$REPO/.loom/hooks/post-worktree.sh" 2>&1)"
for pass in 1 2; do
    OUT="$(run_resync "$REPO")"
    after="$(bash "$REPO/.loom/hooks/post-worktree.sh" 2>&1)"
    if [[ "$before" == workspace-ready && "$after" == "$before" && ! -e "$REPO/.loom-project/hooks/post-worktree.sh" ]]; then
        pass "run $pass: the hook still runs with its helper"
    else
        fail "run $pass: the hook broke (before=$before after=$after)"
    fi
    if [[ "$(cat "$REPO/.loom/roles/qa.md" 2>/dev/null)" == "team prompt" && ! -e "$REPO/.loom-project/roles/team.md" ]]; then
        pass "run $pass: the role alias still opens its prompt"
    else
        fail "run $pass: the role alias dangles"
    fi
done
if [[ "$OUT" == *"subdirectory .loom/hooks/lib"* && "$OUT" == *"symlink .loom/roles/qa.md points at it"* ]]; then
    pass "resync names both kept files and why"
else
    fail "resync did not report the layout holds: $OUT"
fi

run_project_hook() {
    local hook="$1/.loom-project/hooks/post-worktree.sh"
    [[ -x "$hook" ]] || hook="$1/.loom/hooks/post-worktree.sh"
    "$hook"
}

echo "Test group 15: in-place hooks can still source their helpers"
for layout in pin settings file-link directory-link movable; do
    REPO="$(make_fixture)"
    hooks="$REPO/.loom/hooks"
    helper=setup.sh
    case "$layout" in
        pin) printf 'hooks/setup.sh\n' > "$REPO/.loom/resync-ignore" ;;
        settings)
            mkdir -p "$REPO/.claude"
            printf '{"command":".loom/hooks/setup.sh"}\n' > "$REPO/.claude/settings.local.json" ;;
        file-link) ln -s ../../setup.sh "$hooks/setup.sh" ;;
        directory-link)
            mkdir -p "$REPO/lib"
            ln -s ../../lib "$hooks/lib"
            helper=lib/setup.sh ;;
    esac
    printf 'echo workspace-ready\n' > "$hooks/$helper"
    printf '#!/bin/sh\n. "$(dirname "$0")/%s"\n' "$helper" > "$hooks/post-worktree.sh"
    chmod +x "$hooks/post-worktree.sh"
    git -C "$REPO" add -A
    git -C "$REPO" commit -qm "Install hook with $layout helper"
    before="$(run_project_hook "$REPO")"
    OUT="$(run_resync "$REPO")"
    if [[ $? == 0 && "$before" == workspace-ready && "$(run_project_hook "$REPO")" == "$before" ]]; then
        pass "$layout: the original hook still executes with its relative helper"
    else
        fail "$layout: resync split the hook from its helper"
    fi
    if [[ "$layout" == movable ]]; then
        if [[ -x "$REPO/.loom-project/hooks/post-worktree.sh" && ! -e "$hooks/setup.sh" ]]; then
            pass "a hook and its movable helper migrate together"
            recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
            if [[ "$OUT" != *"./.loom/scripts/land-resync-commit.sh"* && -n "$recipe" ]] &&
               (cd "$REPO" && bash -c "$recipe") &&
               git -C "$REPO" ls-files --error-unmatch -- .loom-project/hooks/{setup,post-worktree}.sh >/dev/null &&
               [[ -z "$(git -C "$REPO" ls-files -- .loom/hooks/{setup,post-worktree}.sh)" ]]; then
                pass "the in-place hint stages both halves of the hook moves"
            else
                fail "the in-place hint cannot stage the migrated hooks; out=$OUT"
            fi
        else
            fail "a movable layout was left behind"
        fi
    fi
    if [[ "$layout" == pin ]]; then
        if [[ "$OUT" == *"pinned in .loom/resync-ignore"* && "$OUT" != *"pin had no effect"* ]]; then
            pass "the helper's pin still applies"
        else
            fail "resync lost the helper's pin"
        fi
    fi
done

echo "Test group 16: apply staged resync back to checkouts with local hook helpers and aliases"
REPO="$(make_fixture)"
printf '#!/bin/sh\n. "$(dirname "$0")/lib/setup.sh"\n' > "$REPO/.loom/hooks/post-worktree.sh"
chmod +x "$REPO/.loom/hooks/post-worktree.sh"
printf 'team prompt\n' > "$REPO/.loom/roles/team.md"
printf 'standalone role\n' > "$REPO/.loom/roles/standalone.md"
printf 'locally pinned role\n' > "$REPO/.loom/roles/pinned.md"
printf '%s\n' '.loom/hooks/lib/' '.loom/roles/qa.md' >> "$REPO/.gitignore"
git -C "$REPO" add -A
git -C "$REPO" commit -qm 'Track hook and role entry points'
invoker="$WORKDIR/invoker"
git -C "$REPO" worktree add -qb invoking "$invoker"
# Each checkout supplies evidence absent from both the staging tree and the other checkout.
mkdir -p "$REPO/.loom/hooks/lib"
printf 'echo workspace-ready\n' > "$REPO/.loom/hooks/lib/setup.sh"
ln -s team.md "$invoker/.loom/roles/qa.md"
printf 'roles/pinned.md\n' > "$invoker/.loom/resync-ignore"
stage="$WORKDIR/local-layout-stage"
if [[ "$(run_project_hook "$REPO")" == workspace-ready && "$(cat "$invoker/.loom/roles/qa.md")" == "team prompt" ]]; then
    pass "the original hook and role alias both work before staging"
else
    fail "the local fixtures must work before staging"
fi
OUT="$(cd "$invoker" && bash "$SCRIPT" --output "$stage" 2>&1)"
stage_rc=$?
recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
if [[ $stage_rc == 0 && -n "$recipe" ]] && (cd "$stage" && bash -c "$recipe" && git commit -qm 'Resync consumer files') &&
   staged_commit="$(git -C "$stage" rev-parse HEAD)" &&
   git -C "$REPO" cherry-pick "$staged_commit" >/dev/null && git -C "$invoker" cherry-pick "$staged_commit" >/dev/null &&
   [[ "$(run_project_hook "$REPO")" == workspace-ready &&
      "$(cat "$invoker/.loom/roles/qa.md")" == "team prompt" &&
      "$(cat "$invoker/.loom/roles/pinned.md")" == "locally pinned role" &&
      "$(cat "$invoker/.loom-project/roles/standalone.md")" == "standalone role" ]]; then
    pass "applying the staging recipe preserves the hook in primary and the role alias in the invoking checkout"
else
    fail "applying the staging recipe broke a local entry point; out=$OUT"
fi

echo "Test group 17: the in-place staging recipe leaves ignored hooks and roles private"
REPO="$(make_fixture)"
printf '%s\n' '.loom/hooks/post-worktree.sh' '.loom/roles/local.md' >> "$REPO/.gitignore"
printf 'local hook\n' > "$REPO/.loom/hooks/post-worktree.sh"
printf 'local prompt\n' > "$REPO/.loom/roles/local.md"
printf 'tracked prompt\n' > "$REPO/.loom/roles/team.md"
git -C "$REPO" add -- .gitignore .loom/roles/team.md
git -C "$REPO" commit -qm 'Ignore local extensions and track the team role'
OUT="$(run_resync "$REPO")"
recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
if [[ -n "$recipe" ]] && (cd "$REPO" && bash -c "$recipe") &&
   [[ "$(git -C "$REPO" diff --cached --name-only -- .loom-project)" == ".loom-project/roles/team.md" ]]; then
    pass "the printed git add stages only the public role under .loom-project"
else
    fail "the printed git add did not preserve ignored local files: $recipe"
fi
for path in hooks/post-worktree.sh roles/local.md; do
    if [[ -f "$REPO/.loom/$path" && ! -e "$REPO/.loom-project/$path" ]] &&
       git -C "$REPO" check-ignore -q -- ".loom/$path"; then
        pass "the ignored $path stays at its working location"
    else
        fail "resync moved or exposed $path"
    fi
done

echo "Test group 18: hooks can still import a shipped helper from ../scripts"
REPO="$(make_fixture)"
for root in defaults .loom; do
    cp "$HELPERS_DIR/lib/canonical-path.sh" "$REPO/$root/scripts/lib/"
done
cat > "$REPO/.loom/hooks/post-worktree.sh" <<'HOOK'
#!/usr/bin/env bash
set -e
source "$(dirname "$0")/../scripts/lib/canonical-path.sh"
loom_canonical_path "$PWD"
HOOK
chmod +x "$REPO/.loom/hooks/post-worktree.sh"
git -C "$REPO" add -A
git -C "$REPO" commit -qm 'Use the shipped canonical path helper from a consumer hook'
stage="$WORKDIR/parent-helper-stage"
# The hook prints the CANONICAL path of its working directory. $TMPDIR can be
# reached through a symlink (macOS keeps its temp dirs under /var, which is
# /private/var), so the logical $REPO and $stage text is not what a correct
# hook prints there: expect `pwd -P` (#16817).
before="$(cd "$REPO" && run_project_hook "$REPO")"
if [[ "$before" == "$(cd "$REPO" && pwd -P)" ]] &&
   (cd "$REPO" && bash "$SCRIPT" --output "$stage") >/dev/null &&
   [[ "$(cd "$stage" && run_project_hook "$stage")" == "$(cd "$stage" && pwd -P)" ]] &&
   run_resync "$REPO" >/dev/null && [[ "$(cd "$REPO" && run_project_hook "$REPO")" == "$before" ]]; then
    pass "the hook resolves its shipped helper before migration, in staged output and after in-place resync"
else
    fail "migration broke the hook's import of the shipped library"
fi

echo "Test group 19: the staged commit retains tracked files and directory-local ignore rules"
for mode in in-place output; do
    REPO="$(make_fixture)"
    printf '*.md\n' > "$REPO/.loom/roles/.gitignore"
    printf '*.sh\n' > "$REPO/.loom/hooks/.gitignore"
    printf 'public role\n' > "$REPO/.loom/roles/team.md"
    printf '#!/bin/sh\n# The launcher also runs guard.sh.\necho team\n' > "$REPO/.loom/hooks/team.sh"
    chmod +x "$REPO/.loom/hooks/team.sh"
    printf 'private role\n' > "$REPO/.loom/roles/local.md"
    git -C "$REPO" add .loom/{hooks,roles}/.gitignore
    git -C "$REPO" add -f .loom/hooks/team.sh .loom/roles/team.md
    git -C "$REPO" commit -qm 'Track team extensions under local ignore rules'

    stage="$REPO"
    args=()
    if [[ "$mode" == output ]]; then
        stage="$WORKDIR/local-ignore-stage"
        args=(--output "$stage")
    fi
    rc=0
    OUT="$(cd "$REPO" && bash "$SCRIPT" "${args[@]}" 2>&1)" || rc=$?
    recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
    if [[ "$rc" == 0 && -n "$recipe" ]] && (cd "$stage" && bash -c "$recipe" && git commit -qm 'Migrate team extensions'); then
        for path in hooks/team.sh roles/team.md; do
            original="$(git -C "$stage" ls-tree --format='%(objectmode) %(objectname)' HEAD^ -- ".loom/$path")"
            actual="$(git -C "$stage" ls-tree --format='%(objectmode) %(objectname)' HEAD -- ".loom-project/$path")"
            if [[ -n "$original" && "$actual" == "$original" ]]; then
                pass "$mode: the commit retains the contents and mode of $path"
            else
                fail "$mode: committed $path differs (before '$original', after '$actual')"
            fi
        done
        if git -C "$stage" check-ignore -q .loom/roles/local.md &&
           git -C "$stage" check-ignore -q .loom/hooks/local.sh &&
           [[ -z "$(git -C "$stage" ls-files -- .loom-project/roles/local.md)" ]]; then
            pass "$mode: local files are still ignored after committing the migration"
        else
            fail "$mode: migration changed the scope of the ignore rules"
        fi
    else
        fail "$mode: could not commit the printed staging recipe: $recipe"
    fi
done

echo "Test group 20: the launcher can still run a wrapper around a shipped hook"
REPO="$(make_fixture)"
for root in defaults .loom; do
    cp "$HELPERS_DIR/../hooks/"{hook-wiring,methodology-inject}.sh "$REPO/$root/hooks/"
done
mkdir -p "$REPO/.loom/context/roles"
printf 'team fixture context\n' > "$REPO/.loom/context/roles/team.md"
printf '%s\n' hooks/hook-wiring.sh hooks/methodology-inject.sh >> "$REPO/defaults/.loom-hook-role-files"
cat > "$REPO/.loom/hooks/team-context.sh" <<'HOOK'
#!/bin/sh
export LOOM_ROLE=team
exec "$(dirname "$0")/methodology-inject.sh"
HOOK
chmod +x "$REPO/.loom/hooks/team-context.sh"
git -C "$REPO" add -A
git -C "$REPO" commit -qm 'Install a team wrapper around a shipped hook'
run_team_hook() {
    (cd "$1" && LOOM_HOME="$WORKDIR/machine" LOOM_PROJECT_ROOT="$1" \
        .loom/hooks/hook-wiring.sh UserPromptSubmit team-context.sh <<<'{"prompt":"fixture"}') |
        jq -er '.hookSpecificOutput.additionalContext | select(contains("team fixture context"))' >/dev/null
}
stage="$WORKDIR/shipped-hook-stage"
if run_team_hook "$REPO"; then
    pass "the wrapper works before resync"
else
    fail "the original wrapper failed"
fi
if (cd "$REPO" && bash "$SCRIPT" --output "$stage") >/dev/null && run_team_hook "$stage"; then
    pass "the staged launcher runs the wrapper and its shipped sibling"
else
    fail "staged resync broke the wrapper"
fi
if run_resync "$REPO" >/dev/null && run_team_hook "$REPO"; then
    pass "the in-place launcher runs the wrapper and its shipped sibling"
else
    fail "in-place resync broke the wrapper"
fi

echo "Test group 21: applying staged resync preserves checkout-local destinations"
REPO="$(make_fixture)"
printf '#!/bin/sh\necho tracked-hook\n' > "$REPO/.loom/hooks/team.sh"
chmod +x "$REPO/.loom/hooks/team.sh"
printf 'tracked-role\n' > "$REPO/.loom/roles/team.md"
printf 'unrelated\n' > "$REPO/.loom/roles/mobile.md"
printf 'tracked prompt\n' > "$REPO/.loom/roles/alternate.md"
printf 'tracked prompt\n' > "$REPO/.loom/roles/future.md"
printf 'locally documented\n' > "$REPO/.loom/roles/manual.md"
git -C "$REPO" add .loom
git -C "$REPO" commit -qm 'Track team extensions'
invoker="$WORKDIR/destination-invoker"
git -C "$REPO" worktree add -qb destination-test "$invoker"
mkdir -p "$REPO/.loom-project/hooks" "$invoker/.loom-project/roles"
printf '*\n' > "$REPO/.loom-project/hooks/.gitignore"
printf '#!/bin/sh\necho local-hook\n' > "$REPO/.loom-project/hooks/team.sh"
chmod +x "$REPO/.loom-project/hooks/team.sh"
printf 'team.md\nfuture.md\n' > "$invoker/.loom-project/roles/.gitignore"
printf 'other local prompt\n' > "$invoker/.loom-project/roles/alternate.md"
printf 'local-role\n' > "$invoker/.loom-project/roles/team.md"
printf '[manual]: </.loom/roles/manual.md>\nUse the [manual].\n' > "$invoker/LOCAL.markdown"
stage="$WORKDIR/destination-stage"
OUT="$(cd "$invoker" && bash "$SCRIPT" --output "$stage" 2>&1)"
recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
if [[ -n "$recipe" ]] && (cd "$stage" && bash -c "$recipe" && git commit -qm 'Apply staged resync') &&
   commit="$(git -C "$stage" rev-parse HEAD)" &&
   git -C "$REPO" merge --ff-only "$commit" >/dev/null && git -C "$invoker" merge --ff-only "$commit" >/dev/null &&
   [[ "$("$REPO/.loom-project/hooks/team.sh")" == local-hook &&
      "$(cat "$invoker/.loom-project/roles/team.md")" == local-role &&
      -f "$REPO/.loom/hooks/team.sh" && -f "$invoker/.loom/roles/team.md" &&
      "$(cat "$invoker/.loom-project/roles/alternate.md")" == "other local prompt" &&
      -f "$invoker/.loom/roles/alternate.md" && -f "$invoker/.loom/roles/future.md" &&
      -f "$invoker/.loom/roles/manual.md" && "$OUT" == *"LOCAL.markdown:1"* &&
      ! -e "$invoker/.loom-project/roles/future.md" && -f "$REPO/.loom-project/roles/mobile.md" ]]; then
    pass "fast-forwarding both checkouts preserves local overrides and migrates the independent role"
else
    fail "applying the staged commit lost a local override or its tracked legacy file"
fi

fixture_links_resolve() {
    local root="$1" document target
    shift
    while [[ $# -gt 0 ]]; do
        document="$1"
        target="$2"
        shift 2
        [[ -e "$root/$(dirname "$document")/$target" ]] && continue
        echo "$document -> $target"
        return 1
    done
}

assert_checker_clean() {
    [[ -f "$1" ]] || return 0
    if bash "$1" "$2" >/dev/null; then
        pass "$3: the source-tree dangling-link checker also passes"
    else
        fail "$3: the source-tree dangling-link checker found a dangling link"
    fi
}

echo "Test group 22: Markdown links into and out of role prompts survive resync"
checker="$HELPERS_DIR/../../scripts/check-dangling-links.sh"
for mode in output in-place; do
    REPO="$(make_fixture)"
    mkdir -p "$REPO/.loom/docs" "$REPO/guide"
    printf '[team](../.loom/roles/incoming.md#team)\n' > "$REPO/guide/README.md"
    printf 'team instructions\n' > "$REPO/.loom/roles/incoming.md"
    printf '[builder](builder.md), [handbook](../docs/handbook.md), [hook](../hooks/team.sh)\n' > "$REPO/.loom/roles/outgoing.md"
    printf 'team hook\n' > "$REPO/.loom/hooks/team.sh"
    printf 'handbook\n' > "$REPO/.loom/docs/handbook.md"
    printf '[external](https://example.org/) and [local](#local)\n' > "$REPO/.loom/roles/mobile.md"
    git -C "$REPO" add -A
    git -C "$REPO" commit -qm 'Link to and from custom role prompts'
    git -C "$REPO" config grep.column true
    links=(guide/README.md ../.loom/roles/incoming.md
        .loom/roles/outgoing.md builder.md
        .loom/roles/outgoing.md ../docs/handbook.md
        .loom/roles/outgoing.md ../hooks/team.sh)
    if dangling="$(fixture_links_resolve "$REPO" "${links[@]}")"; then
        pass "$mode: every fixture link resolves before resync"
    else
        fail "$mode: a fixture link is dangling before resync ($dangling)"
    fi
    target="$REPO"
    args=()
    if [[ "$mode" == output ]]; then
        target="$WORKDIR/markdown-stage"
        args=(--output "$target")
    fi
    rc=0
    OUT="$(cd "$REPO" && bash "$SCRIPT" "${args[@]}" 2>&1)" || rc=$?
    recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
    if [[ "$rc" == 0 && -n "$recipe" ]] &&
       (cd "$target" && bash -c "$recipe" && git commit -qm 'Resync with Markdown links') &&
       git -C "$REPO" merge --ff-only "$(git -C "$target" rev-parse HEAD)" >/dev/null &&
       dangling="$(fixture_links_resolve "$REPO" "${links[@]}")" &&
       [[ -f "$REPO/.loom-project/roles/mobile.md" && "$OUT" == *"guide/README.md"* &&
          "$OUT" == *"builder.md"* && "$OUT" == *"handbook.md"* ]]; then
        pass "$mode: keeps and reports the working Markdown links and moves the independent prompt"
    else
        fail "$mode: migration broke a Markdown link (${dangling:-none}), moved a linked prompt, or omitted its location"
    fi
    assert_checker_clean "$checker" "$REPO" "$mode"
done

registrations_resolve() {
    local root="$1"
    [[ "$(cat "$root/.agents/skills/team/SKILL.md" 2>/dev/null)" == "team prompt" &&
       "$(cat "$root/.claude/skills/team/SKILL.md" 2>/dev/null)" == "team prompt" &&
       "$(git -C "$root" -c core.hooksPath=.githooks hook run post-commit 2>&1)" == team-update ]] &&
    fixture_links_resolve "$root" README.md .loom/hooks/post-worktree.sh >/dev/null
}

echo "Test group 23: repository symlinks and README links to hooks and roles survive resync"
checker="$HELPERS_DIR/../../scripts/check-dangling-links.sh"
for mode in output in-place; do
    REPO="$(make_fixture)"
    mkdir -p "$REPO/.agents/skills/team" "$REPO/.claude/skills/team" "$REPO/.githooks"
    printf 'team prompt\n' > "$REPO/.loom/roles/team.md"
    printf '#!/bin/sh\necho team-update\n' > "$REPO/.loom/hooks/post-commit.sh"
    chmod +x "$REPO/.loom/hooks/post-commit.sh"
    printf 'docs hook\n' > "$REPO/.loom/hooks/post-worktree.sh"
    printf 'independent prompt\n' > "$REPO/.loom/roles/mobile.md"
    ln -s ../../../.loom/roles/team.md "$REPO/.agents/skills/team/SKILL.md"
    ln -s ../../../.loom/roles/team.md "$REPO/.claude/skills/team/SKILL.md"
    ln -s ../.loom/hooks/post-commit.sh "$REPO/.githooks/post-commit"
    printf '[hook](.loom/hooks/post-worktree.sh)\n' > "$REPO/README.md"
    git -C "$REPO" add -A
    git -C "$REPO" commit -qm 'Register roles and hooks through repository symlinks'
    if registrations_resolve "$REPO"; then
        pass "$mode: both skill entries, the hooks path and the README link resolve before resync"
    else
        fail "$mode: a fixture registration is broken before resync"
    fi
    target="$REPO"
    args=()
    if [[ "$mode" == output ]]; then
        target="$WORKDIR/symlink-stage"
        rm -rf "$target"
        args=(--output "$target")
    fi
    rc=0
    OUT="$(cd "$REPO" && bash "$SCRIPT" "${args[@]}" 2>&1)" || rc=$?
    recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
    if [[ "$rc" == 0 && -n "$recipe" ]] &&
       (cd "$target" && bash -c "$recipe" && git commit -qm 'Resync with registrations') &&
       git -C "$REPO" merge --ff-only "$(git -C "$target" rev-parse HEAD)" >/dev/null &&
       registrations_resolve "$REPO" && [[ -f "$REPO/.loom-project/roles/mobile.md" ]]; then
        pass "$mode: keeps symlink-registered targets, linked hooks and the README hook link, and moves the independent prompt"
    else
        fail "$mode: migration dangled a skill or hook symlink or a README link to a hook"
    fi
    assert_checker_clean "$checker" "$REPO" "$mode"
done

echo "Test group 24: links that spell a filename space as %20 survive resync"
for mode in output in-place; do
    REPO="$(make_fixture)"
    mkdir -p "$REPO/.loom/docs"
    printf '%s\n' '[Reviewer](.loom/roles/Team%20Reviewer.md#team)' > "$REPO/README.md"
    printf '# Team\n' > "$REPO/.loom/roles/Team Reviewer.md"
    printf '%s\n' '[Handbook](../docs/Team%20Handbook.md)' > "$REPO/.loom/roles/team.md"
    printf '# Handbook\n' > "$REPO/.loom/docs/Team Handbook.md"
    printf '# Independent role\n' > "$REPO/.loom/roles/mobile.md"
    git -C "$REPO" add -A
    git -C "$REPO" commit -qm 'Link to filenames containing spaces'
    target="$REPO"
    args=()
    if [[ "$mode" == output ]]; then
        target="$WORKDIR/encoded-stage"
        args=(--output "$target")
    fi
    OUT="$(cd "$REPO" && bash "$SCRIPT" "${args[@]}" 2>&1)"
    RC=$?
    if [[ "$mode" == output && "$RC" -eq 0 ]]; then
        recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
        if [[ -n "$recipe" ]] && (cd "$target" && bash -c "$recipe" && git commit -qm 'Resync with encoded links'); then
            git -C "$REPO" merge --ff-only "$(git -C "$target" rev-parse HEAD)" >/dev/null || RC=1
        else
            RC=1
        fi
    fi
    if [[ "$RC" -eq 0 && -f "$REPO/.loom/roles/Team Reviewer.md" && -f "$REPO/.loom/roles/team.md" &&
          -f "$REPO/.loom/docs/Team Handbook.md" && -f "$REPO/.loom-project/roles/mobile.md" &&
          ! -e "$REPO/.loom/roles/mobile.md" && ! -e "$REPO/.loom-project/roles/Team Reviewer.md" &&
          ! -e "$REPO/.loom-project/roles/team.md" && "$OUT" == *"README.md:1"* &&
          "$OUT" == *".loom/roles/team.md:1"* ]]; then
        pass "$mode: keeps and reports the encoded links into and out of role prompts and moves the independent prompt"
    else
        fail "$mode: migration broke an encoded link or omitted its location; out=$OUT"
    fi
done

echo "Test group 25: Git's active hooks directory survives resync with its helpers"
for mode in in-place output; do
    REPO="$(make_fixture)"
    printf '#!/bin/sh\n. "$(dirname "$0")/helper.sh"\n' > "$REPO/.loom/hooks/post-commit"
    printf 'echo post-commit-ran\n' > "$REPO/.loom/hooks/helper.sh"
    chmod +x "$REPO/.loom/hooks/post-commit"
    git -C "$REPO" add .loom/hooks
    git -C "$REPO" commit -qm 'Install a Git hook with a sibling helper'

    receiver="$REPO"
    if [[ "$mode" == output ]]; then
        receiver="$WORKDIR/git-hook-receiver"
        git -C "$REPO" worktree add -qb git-hook-test "$receiver"
        git -C "$REPO" config extensions.worktreeConfig true
        # Only the receiving worktree uses the hooks, through a directory alias.
        ln -s .loom/hooks "$receiver/.githooks"
        git -C "$receiver" config --worktree core.hooksPath .githooks
    else
        git -C "$REPO" config core.hooksPath .loom/hooks
    fi
    if marker="$(git -C "$receiver" hook run post-commit 2>&1)" && [[ "$marker" == post-commit-ran ]]; then
        pass "$mode: Git runs the hook and helper before resync"
    else
        fail "$mode: fixture hook failed before resync: $marker"
        continue
    fi

    if [[ "$mode" == output ]]; then
        stage="$WORKDIR/git-hook-stage"
        if (cd "$receiver" && bash "$SCRIPT" --output "$stage") >/dev/null &&
           git -C "$stage" add -A && git -C "$stage" commit -qm 'Apply staged resync' &&
           git -C "$stage" ls-files --error-unmatch -- .loom/hooks/{post-commit,helper.sh} >/dev/null &&
           git -C "$receiver" merge --ff-only "$(git -C "$stage" rev-parse HEAD)" >/dev/null; then
            pass "the staged commit retains both hook files and applies to the receiving worktree"
        else
            fail "the staged commit lost a hook file or could not be applied to the receiving worktree"
            continue
        fi
    elif ! run_resync "$REPO" >/dev/null; then
        fail "in-place resync failed"
        continue
    fi
    if marker="$(git -C "$receiver" hook run post-commit 2>&1)" && [[ "$marker" == post-commit-ran ]]; then
        pass "$mode: Git still runs the hook and its sibling helper after resync"
    else
        fail "$mode: Git hook failed after resync: $marker"
    fi
done

echo "Test group 26: receive hooks and hooks shared between worktrees survive resync"
# A relative core.hooksPath resolves from the Git directory for receive hooks.
REPO="$(make_fixture)"
printf '#!/bin/sh\n. "$(dirname "$0")/helper.sh"\n' > "$REPO/.loom/hooks/pre-receive"
printf 'echo pre-receive-ran >&2\n' > "$REPO/.loom/hooks/helper.sh"
chmod +x "$REPO/.loom/hooks/pre-receive"
git -C "$REPO" add .loom/hooks
git -C "$REPO" commit -qm 'Install a receive hook with a helper'
git -C "$REPO" config receive.denyCurrentBranch updateInstead
git -C "$REPO" config core.hooksPath ../.loom/hooks
clone="$WORKDIR/receive-clone"
rm -rf "$clone"
git clone -q "$REPO" "$clone"
push_out() {
    git -C "$clone" commit -q --allow-empty -m "push $1" &&
        git -C "$clone" push -q origin HEAD:refs/heads/receive-"$1" 2>&1
}
if [[ "$(push_out before)" == *pre-receive-ran* ]] && run_resync "$REPO" >/dev/null &&
   [[ "$(push_out after)" == *pre-receive-ran* ]]; then
    pass "in-place: a relative core.hooksPath keeps its receive hook and helper"
else
    fail "in-place: the receive hook stopped running after resync"
fi

# One checkout's worktree-specific hooks path names another checkout's directory.
REPO="$(make_fixture)"
printf '#!/bin/sh\n. "$(dirname "$0")/helper.sh"\n' > "$REPO/.loom/hooks/post-commit"
printf 'echo post-commit-ran\n' > "$REPO/.loom/hooks/helper.sh"
chmod +x "$REPO/.loom/hooks/post-commit"
git -C "$REPO" add .loom/hooks
git -C "$REPO" commit -qm 'Install a Git hook with a sibling helper'
linked="$WORKDIR/shared-hook-linked"
rm -rf "$linked" "$WORKDIR/shared-hook-stage"
git -C "$REPO" worktree add -qb shared-hook-test "$linked"
git -C "$REPO" config extensions.worktreeConfig true
git -C "$REPO" config --worktree core.hooksPath "$linked/.loom/hooks"
if [[ "$(git -C "$REPO" hook run post-commit 2>&1)" == post-commit-ran ]] &&
   (cd "$linked" && bash "$SCRIPT" --output "$WORKDIR/shared-hook-stage") >/dev/null &&
   git -C "$WORKDIR/shared-hook-stage" add -A &&
   git -C "$WORKDIR/shared-hook-stage" commit -qm 'Apply staged resync' &&
   git -C "$linked" merge --ff-only "$(git -C "$WORKDIR/shared-hook-stage" rev-parse HEAD)" >/dev/null &&
   [[ "$(git -C "$REPO" hook run post-commit 2>&1)" == post-commit-ran ]]; then
    pass "staged: a hooks directory named by another checkout keeps its files"
else
    fail "staged: the hook shared between worktrees stopped running"
fi

echo "Test group 27: a checkout-hook duplicate cannot strand a tracked role"
REPO="$(make_fixture)"
legacy=.loom/roles/team.md
replacement=.loom-project/roles/team.md
printf 'team role\n' > "$REPO/$legacy"
git -C "$REPO" add -- "$legacy"
git -C "$REPO" commit -qm 'Track the team role'
cat > "$REPO/.git/hooks/post-checkout" <<'HOOK'
#!/bin/sh
mkdir -p .loom-project/roles
cp .loom/roles/team.md .loom-project/roles/team.md
HOOK
chmod +x "$REPO/.git/hooks/post-checkout"
git -C "$REPO" config core.hooksPath "$REPO/.git/hooks"
stage="$WORKDIR/checkout-hook-duplicate"
OUT="$(cd "$REPO" && bash "$SCRIPT" --output "$stage" 2>&1)"
RC=$?
recipe="$(sed -n 's/^    \(git --literal-pathspecs add -- .*\)$/\1/p' <<<"$OUT")"
if [[ $RC -eq 0 && "$OUT" == *"migration path already dirty before resync"* \
    && "$OUT" == *"OUTSIDE the resync-managed surfaces"* && -n "$recipe" ]] \
    && (cd "$stage" && bash -c "$recipe" && git commit -qm 'Apply staged resync') \
    && [[ "$(git -C "$stage" show "HEAD:$legacy")" == 'team role' \
       && "$(git -C "$stage" status --porcelain -uall -- "$replacement")" == "?? $replacement" ]] \
    && cmp -s "$stage/$legacy" "$stage/$replacement"; then
    pass "applying the recipe keeps the role tracked and leaves the checkout-hook copy unstaged"
else
    fail "the recipe did not preserve the tracked role and the checkout-hook copy (rc=$RC, out=$OUT)"
fi

# --- summary -----------------------------------------------------------------
echo ""
echo "========================================"
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
echo "========================================"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "${RED}$TESTS_FAILED test(s) failed${NC}"
    exit 1
fi
echo -e "${GREEN}All tests passed${NC}"
exit 0
