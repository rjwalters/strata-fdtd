#!/usr/bin/env bash
# test-resync-installed-source.sh - resync-installed.sh's --source flag (#14677):
# an explicit defaults/ SOURCE checkout, the first and only resolution rung
# when given.
#
# Split out of test-resync-installed-output-staging.sh rather than grown in
# place. The scenario is the one #14677 reports: an agent confined to a
# managed worktree of a CONSUMER repo (no defaults/ tree, no sidecar it is
# allowed to write -- the gitignored .loom/loom-source-path lives only in the
# primary checkout and the worktree-isolation guard denies writing it) still
# needs to stage a complete resync via --output. --source names the Loom
# checkout explicitly, so the documented command works as written.
#
#   (1) --source + --output from a linked worktree stages from the named
#       checkout, never reading or writing the sidecar.
#   (2) An unusable --source (missing dir, or one with an empty defaults/) is
#       a hard error naming the path -- no fallthrough to the automatic rungs
#       or the daemon-payload fallback.
#   (3) SOURCE_ROOT follows from --source, so the version re-stamp reads the
#       given checkout, and a foreign source keeps the consumer (real-copy)
#       path -- no symlinks.
#   (4) #17583 -- a Git-backed --source that is dirty under
#       defaults/.agents/skills/ ships only what Git tracks there: an ignored
#       or untracked file belongs to that checkout and is neither previewed,
#       copied, nor printed in the commit recipe, while a reference the
#       consumer owns under the same tree stays byte-for-byte intact.
#
# Usage:
#   ./.loom/scripts/tests/test-resync-installed-source.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPERS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPT="$HELPERS_DIR/resync-installed.sh"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resync-source.XXXXXX")"
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT

export GIT_AUTHOR_NAME="test" GIT_AUTHOR_EMAIL="test@example.com"
export GIT_COMMITTER_NAME="test" GIT_COMMITTER_EMAIL="test@example.com"

# A Loom SOURCE checkout: defaults/hooks + defaults/scripts populated, and a
# root package.json whose version the #13592 re-stamp must read FROM THE GIVEN
# CHECKOUT (not from the consumer).
SRC="$WORKDIR/loom-src"
mkdir -p "$SRC/defaults/hooks" "$SRC/defaults/scripts"
git -C "$SRC" init -q -b main
printf 'NEW\n' > "$SRC/defaults/hooks/guard.sh"
chmod +x "$SRC/defaults/hooks/guard.sh"
printf 'tool\n' > "$SRC/defaults/scripts/tool.sh"
chmod +x "$SRC/defaults/scripts/tool.sh"
printf '{\n  "version": "9.9.9"\n}\n' > "$SRC/package.json"
git -C "$SRC" add -A >/dev/null 2>&1
git -C "$SRC" commit -qm "feat: source fixture" >/dev/null 2>&1

# A CONSUMER repo: installed .loom/ surfaces stale against the source, NO
# defaults/ tree, NO .loom/loom-source-path sidecar, no loom_source metadata
# field -- exactly the #14677 dead end. The install subject matches the
# routine-lineage pattern so the #7864 local-fix guard never gates the update.
CONS="$WORKDIR/consumer"
# `.loom/scripts/placeholder.sh` exists so the destination .loom/scripts/ dir
# is TRACKED and therefore present in the --output staging checkout (a plain
# empty dir would not be; the scripts walk is gated on the dir existing).
# It has no source counterpart, so resync must leave it alone.
mkdir -p "$CONS/.loom/hooks" "$CONS/.loom/scripts"
git -C "$CONS" init -q -b main
printf 'OLD\n' > "$CONS/.loom/hooks/guard.sh"
printf 'OLD\n' > "$CONS/.loom/scripts/placeholder.sh"
printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
    > "$CONS/.loom/install-metadata.json"
git -C "$CONS" add -A >/dev/null 2>&1
git -C "$CONS" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
CONS_MAIN_HEAD="$(git -C "$CONS" rev-parse HEAD)"

# A linked worktree in the consumer, one commit AHEAD of its main -- the
# documented place to run --output from (the #4563 restriction forbids
# writing to the primary from here).
WT="$WORKDIR/wt"
git -C "$CONS" worktree add -q -b feature/x "$WT" >/dev/null 2>&1
printf 'feature work\n' > "$WT/feature-file.txt"
git -C "$WT" add -A >/dev/null 2>&1
git -C "$WT" commit -qm "feat: an earlier commit on the feature branch" >/dev/null 2>&1
WT_HEAD="$(git -C "$WT" rev-parse HEAD)"

if [[ "$WT_HEAD" != "$CONS_MAIN_HEAD" ]]; then
    pass "fixture precondition: the consumer worktree's HEAD is ahead of the primary's"
else
    fail "fixture precondition unmet: the two HEADs are equal"
fi
if [[ ! -e "$CONS/.loom/loom-source-path" && ! -e "$WT/.loom/loom-source-path" ]]; then
    pass "fixture precondition: no loom-source-path sidecar anywhere"
else
    fail "fixture precondition unmet: a sidecar exists"
fi

# drop_staging <dir> -- unregister a staging worktree the script intentionally
# left behind (KEEP_STAGING_WORKTREE on a successful run).
drop_staging() {
    git -C "$CONS" worktree remove --force "$1" >/dev/null 2>&1 || rm -rf "$1"
}

meta_ver() { sed -n 's/.*"loom_version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$1" 2>/dev/null | head -1; }

# lists_path <recipe line> <repo-relative path>: is the path one of the
# recipe's own arguments (not a substring of another one)?
lists_path() { [[ " $1 " == *" $2 "* ]]; }

echo ""
echo "Test group 1: --source + --output from a linked worktree stages from the named checkout (#14677)"
STAGING1="$WORKDIR/staging1"
OUT1="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING1" --source "$SRC" 2>&1)"
RC1=$?
if [[ $RC1 -eq 0 ]]; then
    pass "(#14677) the run succeeds from the worktree"
else
    fail "(#14677) the run failed (rc=$RC1); out=$OUT1"
fi
if [[ "$(cat "$STAGING1/.loom/hooks/guard.sh" 2>/dev/null)" == "NEW" ]] \
    && [[ "$(cat "$STAGING1/.loom/scripts/tool.sh" 2>/dev/null)" == "tool" ]] \
    && [[ "$(cat "$STAGING1/.loom/scripts/placeholder.sh" 2>/dev/null)" == "OLD" ]] \
    && [[ "$(cat "$CONS/.loom/hooks/guard.sh")" == "OLD" ]] \
    && [[ "$(cat "$WT/.loom/hooks/guard.sh")" == "OLD" ]]; then
    pass "(#14677) the resync came from --source and landed in the staging worktree only"
else
    fail "(#14677) the staged tree does not reflect the named source; out=$OUT1"
fi
if [[ ! -e "$CONS/.loom/loom-source-path" && ! -e "$WT/.loom/loom-source-path" \
    && ! -e "$STAGING1/.loom/loom-source-path" ]]; then
    pass "(#14677) no .loom/loom-source-path sidecar was read or written anywhere"
else
    fail "(#14677) a sidecar appeared somewhere (primary/worktree/staging)"
fi
# The staging base is still the invoking worktree's HEAD (#9550 unaffected).
if [[ "$(git -C "$STAGING1" rev-parse HEAD 2>/dev/null)" == "$WT_HEAD" ]]; then
    pass "(#14677) --source does not change the --output staging base (#9550)"
else
    fail "(#14677) the staging base changed; out=$OUT1"
fi

echo ""
echo "Test group 2: a foreign --source keeps the consumer (real-copy) path -- no symlinks"
if [[ -f "$STAGING1/.loom/hooks/guard.sh" && ! -L "$STAGING1/.loom/hooks/guard.sh" ]] \
    && [[ -f "$STAGING1/.loom/scripts/tool.sh" && ! -L "$STAGING1/.loom/scripts/tool.sh" ]]; then
    pass "(#14677) staged surfaces are real file copies, not symlinks"
else
    fail "(#14677) a staged surface is missing or a symlink"
fi

echo ""
echo "Test group 3: the version re-stamp reads the given checkout (#14677, #13592)"
STAGING1_META_VER="$(meta_ver "$STAGING1/.loom/install-metadata.json")"
if [[ "$STAGING1_META_VER" == "9.9.9" ]]; then
    pass "(#14677) staging metadata carries the --source checkout's version"
else
    fail "(#14677) staging metadata version is '$STAGING1_META_VER', not 9.9.9"
fi
if [[ "$(meta_ver "$CONS/.loom/install-metadata.json")" == "0.0.0" ]] \
    && [[ "$(meta_ver "$WT/.loom/install-metadata.json")" == "0.0.0" ]]; then
    pass "(#14677) the primary and invoking worktree metadata still match their files"
else
    fail "(#14677) the --source stamp leaked outside the staging worktree"
fi
drop_staging "$STAGING1"

echo ""
echo "Test group 4: --source=<dir> is equivalent to --source <dir>"
STAGING2="$WORKDIR/staging2"
OUT2="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING2" --source="$SRC" 2>&1)"
RC2=$?
if [[ $RC2 -eq 0 ]] && [[ "$(cat "$STAGING2/.loom/hooks/guard.sh" 2>/dev/null)" == "NEW" ]]; then
    pass "(#14677) the --source=<dir> form stages the same resync"
else
    fail "(#14677) the --source=<dir> form did not work; out=$OUT2"
fi
drop_staging "$STAGING2"

echo ""
echo "Test group 5: a relative --source resolves against the invocation directory"
STAGING3="$WORKDIR/staging3"
OUT3="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING3" --source ../loom-src 2>&1)"
RC3=$?
if [[ $RC3 -eq 0 ]] && [[ "$(cat "$STAGING3/.loom/hooks/guard.sh" 2>/dev/null)" == "NEW" ]]; then
    pass "(#14677) a relative --source is anchored to the caller's directory"
else
    fail "(#14677) a relative --source did not resolve; out=$OUT3"
fi
drop_staging "$STAGING3"

echo ""
echo "Test group 6: an unusable --source is a hard error naming the path, with no residue"
# (a) a directory that does not exist at all
STAGING4="$WORKDIR/staging4"
OUT4="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING4" --source "$WORKDIR/no-such-loom" 2>&1)"
RC4=$?
if [[ $RC4 -eq 1 ]] && grep -q -- "--source is not a usable Loom source checkout" <<<"$OUT4" \
    && grep -q "$WORKDIR/no-such-loom" <<<"$OUT4" && [[ ! -e "$STAGING4" ]]; then
    pass "(#14677) a missing --source dir exits 1, names the path, leaves no staging worktree"
else
    fail "(#14677) a missing --source dir was not refused cleanly (rc=$RC4, exists=$([[ -e "$STAGING4" ]] && echo yes || echo no)); out=$OUT4"
fi
# (b) a directory that exists but carries only an EMPTY defaults/ (#6780 shape)
EMPTY_SRC="$WORKDIR/empty-src"
mkdir -p "$EMPTY_SRC/defaults"
STAGING5="$WORKDIR/staging5"
OUT5="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING5" --source "$EMPTY_SRC" 2>&1)"
RC5=$?
if [[ $RC5 -eq 1 ]] && grep -q -- "--source is not a usable Loom source checkout" <<<"$OUT5" \
    && grep -q "$EMPTY_SRC" <<<"$OUT5" && [[ ! -e "$STAGING5" ]]; then
    pass "(#14677) an empty-defaults --source is refused the same way"
else
    fail "(#14677) an empty-defaults --source was not refused cleanly (rc=$RC5); out=$OUT5"
fi
# (c) without --output too, and NEVER via the generic could-not-locate error
#     or the daemon-payload fallback: an explicit source must not fall through.
OUT6="$(cd "$CONS" && bash "$SCRIPT" --source "$WORKDIR/no-such-loom" 2>&1)"
RC6=$?
if [[ $RC6 -eq 1 ]] && grep -q -- "--source is not a usable Loom source checkout" <<<"$OUT6" \
    && ! grep -q "Could not locate a defaults/ source tree" <<<"$OUT6" \
    && ! grep -q "resync-payload" <<<"$OUT6"; then
    pass "(#14677) an unusable --source is a named refusal even without --output (no fallback)"
else
    fail "(#14677) an unusable --source fell through somewhere else (rc=$RC6); out=$OUT6"
fi
if [[ "$(cat "$CONS/.loom/hooks/guard.sh")" == "OLD" ]]; then
    pass "(#14677) the refused run changed nothing in the consumer"
else
    fail "(#14677) the refused run touched the consumer's installed files"
fi

echo ""
echo "Test group 7: --dry-run + --source previews without applying and leaves no residue"
STAGING6="$WORKDIR/staging6"
OUT7="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING6" --source "$SRC" --dry-run 2>&1)"
RC7=$?
if [[ $RC7 -eq 2 ]] && grep -q "guard.sh" <<<"$OUT7" && [[ ! -e "$STAGING6" ]]; then
    pass "(#14677) --dry-run reports the drift (exit 2) and auto-removes the staging worktree"
else
    fail "(#14677) --dry-run misbehaved (rc=$RC7, exists=$([[ -e "$STAGING6" ]] && echo yes || echo no)); out=$OUT7"
fi
if [[ "$(cat "$CONS/.loom/hooks/guard.sh")" == "OLD" ]]; then
    pass "(#14677) the preview applied nothing"
else
    fail "(#14677) the preview changed the consumer"
fi

echo ""
echo "Test group 8: --source alone from a linked worktree does not bypass the #4563 refusal"
OUT8="$(cd "$WT" && bash "$SCRIPT" --source "$SRC" 2>&1)"
RC8=$?
if [[ $RC8 -eq 1 ]] && grep -q "Refusing to run: invoked from a linked git worktree" <<<"$OUT8" \
    && [[ "$(cat "$CONS/.loom/hooks/guard.sh")" == "OLD" ]]; then
    pass "(#4563) --source alone still refuses from a linked worktree (writes would target the primary)"
else
    fail "(#4563) --source weakened the linked-worktree refusal (rc=$RC8); out=$OUT8"
fi

echo ""
echo "Test group 9: without --source, the consumer dead end is unchanged and now hints at --source"
STAGING7="$WORKDIR/staging7"
OUT9="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING7" 2>&1)"
RC9=$?
if [[ $RC9 -eq 1 ]] && grep -q "Could not locate a defaults/ source tree to sync from" <<<"$OUT9" \
    && grep -q -- "--source <loom-checkout>" <<<"$OUT9" && [[ ! -e "$STAGING7" ]]; then
    pass "(#14677) the no-source failure keeps its text, names --source, and leaves no residue"
else
    fail "(#14677) the no-source failure changed shape (rc=$RC9); out=$OUT9"
fi

echo ""
echo "Test group 10: a Git --source dirty under defaults/.agents/skills/ ships only what Git tracks (#17583)"
# The 2AMLogic/2am report: the source checkout carried local files under
# defaults/.agents/skills/ that Loom never shipped -- one IGNORED under the
# retired repo/references/ layout, one UNTRACKED beside a tracked reference
# inside a shipped loom-*/ (which is why a directory-name filter cannot draw
# the line). Everything a release actually carries is committed first.
DIRTY="$WORKDIR/loom-dirty"
mkdir -p "$DIRTY/defaults/hooks" "$DIRTY/defaults/scripts" \
         "$DIRTY/defaults/.agents/skills/loom-foo/references" \
         "$DIRTY/defaults/.agents/skills/repo/references"
printf 'NEW\n' > "$DIRTY/defaults/hooks/guard.sh"
printf 'tool\n' > "$DIRTY/defaults/scripts/tool.sh"
printf '{\n  "version": "9.9.9"\n}\n' > "$DIRTY/package.json"
printf '%s\n' "---" "name: loom-foo" "---" "<!-- loom-managed-skill -->" "shipped skill" \
    > "$DIRTY/defaults/.agents/skills/loom-foo/SKILL.md"
printf 'shipped reference\n' > "$DIRTY/defaults/.agents/skills/loom-foo/references/shipped.md"
printf 'defaults/.agents/skills/repo/\n' > "$DIRTY/.gitignore"
git -C "$DIRTY" init -q -b main
git -C "$DIRTY" add -A >/dev/null 2>&1
git -C "$DIRTY" commit -qm "feat: ship a generated skill and a reference" >/dev/null 2>&1
# Local to the checkout from here on: never committed, never shipped.
printf 'ignored local reference\n' > "$DIRTY/defaults/.agents/skills/repo/references/ignored.md"
printf 'untracked local reference\n' > "$DIRTY/defaults/.agents/skills/loom-foo/references/untracked.md"
DIRTY_STATUS="$(git -C "$DIRTY" status --porcelain --ignored -uall -- defaults/.agents/skills)"
if grep -q '^!! defaults/.agents/skills/repo/references/ignored.md$' <<<"$DIRTY_STATUS" \
    && grep -q '^?? defaults/.agents/skills/loom-foo/references/untracked.md$' <<<"$DIRTY_STATUS"; then
    pass "(#17583) fixture precondition: one reference is ignored, one untracked, in the source"
else
    fail "(#17583) fixture precondition unmet; status=$DIRTY_STATUS"
fi
STAGING8="$WORKDIR/staging8"
OUT10="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING8" --source "$DIRTY" --dry-run 2>&1)"
RC10=$?
if [[ $RC10 -eq 2 ]] \
    && grep -q "would create agents-skills/loom-foo/SKILL.md" <<<"$OUT10" \
    && grep -q "would create agents-skills/loom-foo/references/shipped.md" <<<"$OUT10" \
    && [[ "$OUT10" != *untracked.md* && "$OUT10" != *ignored.md* ]] \
    && [[ ! -e "$STAGING8" ]]; then
    pass "(#17583) the preview reports the shipped skill and reference, and neither local file"
else
    fail "(#17583) the preview misreported the skill surface (rc=$RC10); out=$OUT10"
fi
OUT="$(cd "$WT" && GIT_TRACE=1 bash "$SCRIPT" --output "$STAGING8" --source "$DIRTY" --dry-run 2>&1)"
RC=$?
if [[ $RC -eq 2 && "$OUT" == *"would create agents-skills/loom-foo/SKILL.md"* \
    && "$OUT" == *"would create agents-skills/loom-foo/references/shipped.md"* \
    && "$OUT" != *untracked.md* && "$OUT" != *ignored.md* && ! -e "$STAGING8" ]]; then
    pass "(#17583) Git trace output does not change source detection or preview"
else
    fail "(#17583) Git tracing changed the preview (rc=$RC); out=$OUT"
fi
# Shell completion supplies the trailing slash. It must select the same tracked files.
OUT11="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING8" --source "$DIRTY/" 2>&1)"
RC11=$?
if [[ $RC11 -eq 0 ]] \
    && cmp -s "$DIRTY/defaults/.agents/skills/loom-foo/SKILL.md" "$STAGING8/.agents/skills/loom-foo/SKILL.md" \
    && cmp -s "$DIRTY/defaults/.agents/skills/loom-foo/references/shipped.md" "$STAGING8/.agents/skills/loom-foo/references/shipped.md" \
    && [[ ! -e "$STAGING8/.agents/skills/loom-foo/references/untracked.md" ]] \
    && [[ ! -e "$STAGING8/.agents/skills/repo" ]]; then
    pass "(#17583) apply copies the tracked skill and reference; both local paths stay absent"
else
    fail "(#17583) the staged skill surface is wrong (rc=$RC11); out=$OUT11"
fi
# The recipe is an ALLOWLIST of this run's output (#9141). Apply it and read
# the index back: for the skill surface, exactly the two tracked paths.
RECIPE11="$(grep -E '^ *git --literal-pathspecs add -- ' <<<"$OUT11" | head -1)"
if [[ -n "$RECIPE11" ]] && lists_path "$RECIPE11" .agents/skills/loom-foo/SKILL.md \
    && lists_path "$RECIPE11" .agents/skills/loom-foo/references/shipped.md \
    && [[ "$RECIPE11" != *untracked.md* && "$RECIPE11" != *ignored.md* ]] \
    && [[ "$OUT11" != *"OUTSIDE the resync-managed surfaces"* ]] \
    && (cd "$STAGING8" && eval "$RECIPE11") \
    && cmp -s <(git -C "$STAGING8" diff --cached --name-only -z -- .agents) \
              <(printf '%s\0' .agents/skills/loom-foo/SKILL.md .agents/skills/loom-foo/references/shipped.md); then
    pass "(#17583) the printed git add names only the tracked skill paths for that surface"
else
    fail "(#17583) the commit recipe is wrong (recipe='$RECIPE11'); out=$OUT11"
fi
drop_staging "$STAGING8"

echo ""
echo "Test group 11: the same dirty --source leaves a consumer-owned reference intact (#17583)"
# The consumer already owns a reference under the retired layout -- at the
# very path the source keeps IGNORED, with different bytes, so nothing could
# hide behind equal content.
WT_OWNED="$WORKDIR/wt-owned"
git -C "$CONS" worktree add -q -b feature/owned "$WT_OWNED" >/dev/null 2>&1
mkdir -p "$WT_OWNED/.agents/skills/repo/references"
printf 'consumer-owned reference\n' > "$WT_OWNED/.agents/skills/repo/references/ignored.md"
git -C "$WT_OWNED" add -A >/dev/null 2>&1
git -C "$WT_OWNED" commit -qm "feat: a repo reference of our own" >/dev/null 2>&1
STAGING9="$WORKDIR/staging9"
OUT12="$(cd "$WT_OWNED" && bash "$SCRIPT" --output "$STAGING9" --source "$DIRTY" 2>&1)"
RC12=$?
if [[ $RC12 -eq 0 ]] \
    && cmp -s "$WT_OWNED/.agents/skills/repo/references/ignored.md" "$STAGING9/.agents/skills/repo/references/ignored.md" \
    && cmp -s "$DIRTY/defaults/.agents/skills/loom-foo/SKILL.md" "$STAGING9/.agents/skills/loom-foo/SKILL.md" \
    && cmp -s "$DIRTY/defaults/.agents/skills/loom-foo/references/shipped.md" "$STAGING9/.agents/skills/loom-foo/references/shipped.md" \
    && [[ "$(git -C "$STAGING9" status --porcelain -uall -- .agents/skills/repo)" == "" ]]; then
    pass "(#17583) the consumer's own reference is byte-for-byte intact and unreported as change"
else
    fail "(#17583) a consumer-owned reference was disturbed (rc=$RC12); out=$OUT12"
fi
if [[ ! -e "$STAGING9/.agents/skills/loom-foo/references/untracked.md" ]]; then
    pass "(#17583) the untracked source reference stays absent here too"
else
    fail "(#17583) the untracked source reference was copied beside a consumer-owned tree; out=$OUT12"
fi
RECIPE12="$(grep -E '^ *git --literal-pathspecs add -- ' <<<"$OUT12" | head -1)"
if [[ -n "$RECIPE12" ]] && lists_path "$RECIPE12" .agents/skills/loom-foo/SKILL.md \
    && [[ "$RECIPE12" != *".agents/skills/repo/"* && "$RECIPE12" != *untracked.md* ]]; then
    pass "(#17583) the commit recipe stages the shipped skill and nothing under the consumer's repo/"
else
    fail "(#17583) the commit recipe touched consumer-owned paths (recipe='$RECIPE12'); out=$OUT12"
fi
drop_staging "$STAGING9"

# shipped_none <out> <staging>: a refused run printed no recipe and left no
# staged skill file, least of all a local one from the source.
shipped_none() {
    [[ "$1" != *"git --literal-pathspecs add"* && "$1" != *untracked.md* && "$1" != *ignored.md* ]] \
        && [[ ! -e "$2/.agents/skills" ]]
}

echo ""
echo "Test group 12: a source whose .git names a gitdir that is gone fails closed (#17583)"
# A linked-worktree source whose main clone moved or was pruned: the `.git`
# FILE is there, Git cannot follow it. That is not a tarball tree.
DANGLING="$WORKDIR/loom-dangling"
mkdir -p "$DANGLING"
cp -R "$DIRTY/defaults" "$DIRTY/package.json" "$DANGLING/"
printf 'gitdir: %s\n' "$WORKDIR/moved-away/.git/worktrees/loom-dangling" > "$DANGLING/.git"
STAGING10="$WORKDIR/staging10"
OUT13="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING10" --source "$DANGLING" 2>&1)"
RC13=$?
if [[ $RC13 -ne 0 ]] && grep -q "has Git metadata" <<<"$OUT13" && shipped_none "$OUT13" "$STAGING10"; then
    pass "(#17583) a dangling .git file stops the run loudly and ships nothing"
else
    fail "(#17583) a dangling .git file fell back to shipping files on disk (rc=$RC13); out=$OUT13"
fi
drop_staging "$STAGING10"

# Direct apply must catch the same failure before it updates other surfaces.
OUT="$(cd "$CONS" && bash "$SCRIPT" --source "$DANGLING" 2>&1)"
RC=$?
if [[ $RC -eq 1 && "$OUT" == *"has Git metadata"* && ! -e "$CONS/.loom/.resync-in-progress" ]] \
    && [[ "$(cat "$CONS/.loom/hooks/guard.sh")" == OLD && ! -e "$CONS/.loom/scripts/tool.sh" ]]; then
    pass "(#17583) unreadable source metadata stops apply before the first write"
else
    fail "(#17583) apply with unreadable source metadata left a partial install (rc=$RC); out=$OUT"
fi

echo ""
echo "Test group 13: Git refusing the source (dubious ownership) fails closed (#17583)"
# A shared source owned by another account: Git refuses every command there.
# A PATH shim plays that refusal for the source only; the consumer's Git is real.
REAL_GIT="$(command -v git)"
SHIM="$WORKDIR/shim"
mkdir -p "$SHIM"
cat > "$SHIM/git" <<EOF
#!/bin/bash
if [[ "\${1:-}" == -C && "\${2:-}" == *loom-dirty* ]]; then
    echo "fatal: detected dubious ownership in repository at '\$2'" >&2
    exit 128
fi
exec "$REAL_GIT" "\$@"
EOF
chmod +x "$SHIM/git"
STAGING11="$WORKDIR/staging11"
OUT14="$(cd "$WT" && PATH="$SHIM:$PATH" bash "$SCRIPT" --output "$STAGING11" --source "$DIRTY" 2>&1)"
RC14=$?
if [[ $RC14 -ne 0 ]] && grep -q "dubious ownership" <<<"$OUT14" && shipped_none "$OUT14" "$STAGING11"; then
    pass "(#17583) a Git refusal on the source stops the run loudly and ships nothing"
else
    fail "(#17583) a Git refusal on the source fell back to shipping files on disk (rc=$RC14); out=$OUT14"
fi
drop_staging "$STAGING11"

# Git can resolve a checkout whose index is unreadable. Inventory must still
# finish successfully before apply writes any installed surface.
BAD_INDEX="$WORKDIR/loom-bad-index"
git clone -q "$DIRTY" "$BAD_INDEX" || exit 1
printf 'not a Git index\n' > "$BAD_INDEX/.git/index"
for skills in present absent; do
    if [[ "$skills" == absent ]]; then
        mv "$BAD_INDEX/defaults/.agents" "$BAD_INDEX/unused" || exit 1
    fi
    OUT="$(cd "$CONS" && bash "$SCRIPT" --source "$BAD_INDEX" 2>&1)"
    RC=$?
    if [[ $RC -eq 1 && "$OUT" == *"Could not enumerate the tracked files"* &&
          ! -e "$CONS/.loom/.resync-in-progress" && ! -e "$CONS/.agents/skills" &&
          "$(cat "$CONS/.loom/hooks/guard.sh")" == OLD && ! -e "$CONS/.loom/scripts/tool.sh" ]]; then
        pass "an unreadable source index fails before the first apply write (skills $skills)"
    else
        fail "unreadable inventory caused a partial apply (skills $skills, rc=$RC); out=$OUT"
    fi
done

# (#17592) With its index file gone Git lists nothing, successfully. A
# populated checkout must not then read as shipping nothing: the stale hook
# would be reported in sync and left in place. Both preview and apply stop.
NO_INDEX="$WORKDIR/loom-no-index"
git clone -q "$DIRTY" "$NO_INDEX" || exit 1
mv "$NO_INDEX/.git/index" "$WORKDIR/no-index.aside" || exit 1
for no_index_args in "--dry-run" "--quiet"; do
    OUT="$(cd "$CONS" && bash "$SCRIPT" --source "$NO_INDEX" "$no_index_args" 2>&1)"
    RC=$?
    if [[ $RC -eq 1 && "$OUT" == *"has commits but no index"* && "$OUT" != *"already in sync"* &&
          ! -e "$CONS/.loom/.resync-in-progress" && "$(cat "$CONS/.loom/hooks/guard.sh")" == OLD &&
          ! -e "$CONS/.loom/scripts/tool.sh" ]]; then
        pass "(#17592) a populated source with no index stops before syncing ($no_index_args)"
    else
        fail "(#17592) a missing source index was read as an empty listing ($no_index_args, rc=$RC); out=$OUT"
    fi
done
# A valid empty index and a newly initialized repository are real empty
# listings: neither is diagnosed as a missing index.
git -C "$NO_INDEX" read-tree --empty || exit 1
OUT="$(cd "$CONS" && bash "$SCRIPT" --source "$NO_INDEX" --dry-run 2>&1)"
RC=$?
if [[ $RC -ne 1 && "$OUT" != *"no index"* && "$(cat "$CONS/.loom/hooks/guard.sh")" == OLD ]]; then
    pass "(#17592) an existing empty index is an empty listing, not a missing index"
else
    fail "(#17592) an empty index was refused (rc=$RC); out=$OUT"
fi
NEW_REPO="$WORKDIR/loom-new-repo"
mkdir -p "$NEW_REPO/defaults/hooks"
git -C "$NEW_REPO" init -q -b main
printf 'NEW\n' > "$NEW_REPO/defaults/hooks/guard.sh"
printf '{\n  "version": "9.9.9"\n}\n' > "$NEW_REPO/package.json"
OUT="$(cd "$CONS" && bash "$SCRIPT" --source "$NEW_REPO" --dry-run 2>&1)"
RC=$?
if [[ $RC -ne 1 && "$OUT" != *"no index"* && "$(cat "$CONS/.loom/hooks/guard.sh")" == OLD ]]; then
    pass "(#17592) a newly initialized source (no commit, no index) is not diagnosed as a missing index"
else
    fail "(#17592) a newly initialized source was refused (rc=$RC); out=$OUT"
fi

echo ""
echo "Test group 14: a tracked symlink never ships what it points at (#17583)"
# A committed link to the checkout's IGNORED .env: the link path is tracked,
# the bytes behind it are not.
LINKED="$WORKDIR/loom-linked"
mkdir -p "$LINKED/defaults/hooks" "$LINKED/defaults/scripts" "$LINKED/defaults/.agents/skills/loom-foo/references"
printf 'NEW\n' > "$LINKED/defaults/hooks/guard.sh"
printf 'tool\n' > "$LINKED/defaults/scripts/tool.sh"
printf '{\n  "version": "9.9.9"\n}\n' > "$LINKED/package.json"
printf '%s\n' "---" "name: loom-foo" "---" "<!-- loom-managed-skill -->" "shipped skill" \
    > "$LINKED/defaults/.agents/skills/loom-foo/SKILL.md"
printf '.env\n' > "$LINKED/.gitignore"
printf 'LEAKED_SECRET=1\n' > "$LINKED/.env"
ln -s ../../../../../.env "$LINKED/defaults/.agents/skills/loom-foo/references/envlink.md"
git -C "$LINKED" init -q -b main
git -C "$LINKED" add -A >/dev/null 2>&1
git -C "$LINKED" commit -qm "feat: a skill with a linked reference" >/dev/null 2>&1
if [[ "$(git -C "$LINKED" ls-files -s -- defaults/.agents/skills/loom-foo/references/envlink.md)" == 120000* ]] \
    && [[ -z "$(git -C "$LINKED" ls-files -- .env)" ]]; then
    pass "(#17583) fixture precondition: the link is tracked, its .env target is not"
else
    fail "(#17583) fixture precondition unmet"
fi
STAGING12="$WORKDIR/staging12"
OUT15="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING12" --source "$LINKED" 2>&1)"
RC15=$?
if [[ $RC15 -eq 0 ]] \
    && cmp -s "$LINKED/defaults/.agents/skills/loom-foo/SKILL.md" "$STAGING12/.agents/skills/loom-foo/SKILL.md" \
    && [[ ! -e "$STAGING12/.agents/skills/loom-foo/references/envlink.md" && ! -L "$STAGING12/.agents/skills/loom-foo/references/envlink.md" ]] \
    && ! grep -rqs LEAKED_SECRET "$STAGING12/.agents" \
    && [[ "$OUT15" != *"LEAKED_SECRET"* ]] \
    && grep -qF "Not shipping defaults/.agents/skills/loom-foo/references/envlink.md" <<<"$OUT15"; then
    pass "(#17583) the linked .env is not shipped, and a warning names the skipped link"
else
    fail "(#17583) a tracked symlink shipped its target, or was skipped silently (rc=$RC15); out=$OUT15"
fi
drop_staging "$STAGING12"

# The same tracked skill is present through the link, but the source walk
# and the retirement pass must both skip a linked skills root.
mv "$LINKED/defaults/.agents/skills" "$LINKED/defaults/.agents/actual"
ln -s actual "$LINKED/defaults/.agents/skills"
OUT="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING12" --source "$LINKED" 2>&1)"
RC=$?
if [[ $RC -eq 0 && "$OUT" == *"defaults/.agents/skills is a symlink"* && ! -e "$STAGING12/.agents/skills" ]]; then
    pass "(#17583) the walk skips a linked skills root"
else
    fail "(#17583) resync followed a linked skills root (rc=$RC); out=$OUT"
fi
drop_staging "$STAGING12"

echo ""
echo "Test group 15: a source with no Git metadata at all still ships every file (#17583)"
# A tarball release tree: no `.git` anywhere, so there is no tracked set to
# honour and every file on disk is the release.
TARBALL="$WORKDIR/loom-tarball"
mkdir -p "$TARBALL"
cp -R "$DIRTY/defaults" "$DIRTY/package.json" "$TARBALL/"
printf '#!/usr/bin/env bash\n' > "$TARBALL/defaults/scripts/resync-installed.sh"
STAGING13="$WORKDIR/staging13"
OUT16="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING13" --source "$TARBALL" 2>&1)"
RC16=$?
if [[ $RC16 -eq 0 ]] \
    && cmp -s "$TARBALL/defaults/.agents/skills/loom-foo/SKILL.md" "$STAGING13/.agents/skills/loom-foo/SKILL.md" \
    && cmp -s "$TARBALL/defaults/.agents/skills/loom-foo/references/untracked.md" "$STAGING13/.agents/skills/loom-foo/references/untracked.md" \
    && cmp -s "$TARBALL/defaults/.agents/skills/repo/references/ignored.md" "$STAGING13/.agents/skills/repo/references/ignored.md"; then
    pass "(#17583) a tree with no Git metadata ships every file, as before"
else
    fail "(#17583) the no-Git tarball case changed (rc=$RC16); out=$OUT16"
fi

echo ""
echo "Test group 16: a release unpacked inside the consumer still reports skill drift (#17583)"
# Commit the staged installation with just one skill missing. The dry-run
# must report that file when unpacked in an untracked directory and in an
# ignored directory with the trailing slash the fleet drift gate supplies.
git -C "$STAGING13" add -A &&
    git -C "$STAGING13" restore --staged -- .agents/skills/loom-foo/SKILL.md &&
    git -C "$STAGING13" commit -qm "chore: install release with one missing skill" || exit 1
RELEASE="$CONS/unpacked release"
cp -R "$TARBALL" "$RELEASE"
for location in untracked ignored partially-tracked; do
    source_arg="$RELEASE"
    if [[ "$location" == ignored ]]; then
        printf '/unpacked release/\n' >> "$CONS/.git/info/exclude"
        source_arg="$RELEASE/"
    elif [[ "$location" == partially-tracked ]]; then
        git -C "$RELEASE" add -f -- defaults/.agents/skills/loom-foo/references/shipped.md &&
            git -C "$RELEASE" commit -qm "keep one unpacked reference" || exit 1
    fi
    OUT="$(cd "$STAGING13" && bash "$SCRIPT" --output "$WORKDIR/drift" --source "$source_arg" --dry-run 2>&1)"
    RC=$?
    if [[ $RC -eq 2 && "$OUT" == *"would create agents-skills/loom-foo/SKILL.md"* && ! -e "$WORKDIR/drift" ]]; then
        pass "(#17583) the drift gate sees the missing skill in the $location release directory"
    else
        fail "(#17583) drift lost for the $location release directory (rc=$RC); out=$OUT"
    fi
done
drop_staging "$STAGING13"

echo ""
echo "Test group 17: an enclosing repo that ships the Loom source supplies its tracked skill set"
# A vendored checkout has no .git of its own. Its resync script belongs to
# the enclosing repo, as do its shipped skills. Leave a local reference beside them.
VENDORED="$CONS/vendor/loom"
mkdir -p "$CONS/vendor"
cp -R "$TARBALL" "$VENDORED"
git -C "$VENDORED" add -- defaults/scripts defaults/hooks defaults/.agents/skills/loom-foo/SKILL.md
git -C "$VENDORED" commit -qm "vendor Loom"
for state in tracked staged-deletion; do
    if [[ "$state" == staged-deletion ]]; then
        git -C "$VENDORED" rm -q --cached -- defaults/scripts/resync-installed.sh || exit 1
    fi
    OUT="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING13" --source "$VENDORED" 2>&1)"
    RC=$?
    if [[ $RC -eq 0 ]] && cmp -s "$VENDORED/defaults/.agents/skills/loom-foo/SKILL.md" "$STAGING13/.agents/skills/loom-foo/SKILL.md" \
        && [[ ! -e "$STAGING13/.agents/skills/loom-foo/references" && ! -e "$STAGING13/.agents/skills/repo" ]]; then
        pass "(#17583) the vendored source ships only its tracked skill (resync script: $state)"
    else
        fail "(#17583) the vendored source lost its tracked boundary (resync script: $state, rc=$RC); out=$OUT"
    fi
    drop_staging "$STAGING13"
done

echo ""
echo "Test group 18: retirement uses the tracked source even with a sparse worktree (#17583)"
SPARSE="$WORKDIR/loom-sparse"
git clone -q "$DIRTY" "$SPARSE" &&
    git -C "$SPARSE" sparse-checkout set defaults/hooks defaults/scripts || exit 1
SKILL_ROOT="$SPARSE/defaults/.agents/skills"
mkdir -p "$SKILL_ROOT"
WT_SPARSE="$WORKDIR/wt-sparse"
git -C "$CONS" worktree add -q -b feature/sparse "$WT_SPARSE" "$WT_HEAD" || exit 1
# gen_skill <name> <body> -- a SKILL.md in the generator's shape: a closed
# frontmatter, then the marker as the next whole line. Only that shape proves a
# skill Loom's (#17962), so the fixture no longer uses a bare marker on line 1.
gen_skill() { printf -- '---\nname: %s\n---\n<!-- loom-managed-skill -->\n%s\n' "$1" "$2"; }
mkdir -p "$WT_SPARSE/.agents/skills/loom-foo" "$WT_SPARSE/.agents/skills/loom-retired"
git -C "$SPARSE" show HEAD:defaults/.agents/skills/loom-foo/SKILL.md > "$WT_SPARSE/.agents/skills/loom-foo/SKILL.md"
gen_skill loom-retired "retired skill" > "$WT_SPARSE/.agents/skills/loom-retired/SKILL.md"
cat > "$WT_SPARSE/.loom/install-metadata.json" <<'JSON'
{
  "loom_version": "0.0.0",
  "loom_commit": "old",
  "install_date": "2020-01-01",
  "installed_files": [
    ".agents/skills/loom-foo/SKILL.md",
    ".agents/skills/loom-retired/SKILL.md"
  ]
}
JSON
git -C "$WT_SPARSE" add -- .agents .loom/install-metadata.json &&
    git -C "$WT_SPARSE" commit -qm "install current and retired generated skills" || exit 1
if [[ "$(git -C "$SPARSE" ls-files -t -- defaults/.agents/skills/loom-foo/SKILL.md)" == \
    'S defaults/.agents/skills/loom-foo/SKILL.md' && ! -e "$SKILL_ROOT/loom-foo" ]]; then
    pass "(#17583) fixture precondition: the current skill is tracked, but absent on disk"
else
    fail "(#17583) sparse fixture precondition unmet"
fi

# A marker in an untracked SKILL.md must not turn an incomplete source into a
# valid source for retirement, even for a genuinely retired installed skill.
STAGING14="$WORKDIR/staging14"
for state in sparse local-marker; do
    if [[ "$state" == local-marker ]]; then
        mkdir -p "$SKILL_ROOT/loom-local"
        gen_skill loom-local "local skill" > "$SKILL_ROOT/loom-local/SKILL.md"
    fi
    OUT="$(cd "$WT_SPARSE" && bash "$SCRIPT" --output "$STAGING14" --source "$SPARSE" 2>&1)"
    RC=$?
    if [[ $RC -eq 0 && "$OUT" != *"retired generated skill"* && ! -e "$STAGING14/.agents/skills/loom-local" ]] \
        && cmp -s "$WT_SPARSE/.agents/skills/loom-foo/SKILL.md" "$STAGING14/.agents/skills/loom-foo/SKILL.md" \
        && cmp -s "$WT_SPARSE/.agents/skills/loom-retired/SKILL.md" "$STAGING14/.agents/skills/loom-retired/SKILL.md" \
        && [[ -z "$(git -C "$STAGING14" status --porcelain -- .agents/skills)" ]]; then
        pass "(#17583) no skill is retired without an eligible generated source skill ($state)"
    else
        fail "(#17583) incomplete source authorized retirement ($state, rc=$RC); out=$OUT"
    fi
    drop_staging "$STAGING14"
done

# Now ship one eligible generated skill. The tracked but absent skill must
# still survive, while an untracked old copy at the retired name does not
# prevent genuine retirement or leave a stale manifest entry.
git -C "$SPARSE" sparse-checkout set defaults/hooks defaults/scripts defaults/.agents/skills/loom-current || exit 1
mkdir -p "$SKILL_ROOT/loom-current" "$SKILL_ROOT/loom-retired"
gen_skill loom-current "current skill" > "$SKILL_ROOT/loom-current/SKILL.md"
gen_skill loom-retired "local old copy" > "$SKILL_ROOT/loom-retired/SKILL.md"
git -C "$SPARSE" add -- defaults/.agents/skills/loom-current/SKILL.md &&
    git -C "$SPARSE" commit -qm "ship a current generated skill" || exit 1
OUT="$(cd "$WT_SPARSE" && bash "$SCRIPT" --output "$STAGING14" --source "$SPARSE" --dry-run 2>&1)"
RC=$?
if [[ $RC -eq 2 && "$OUT" == *"would remove agents-skills/loom-retired/SKILL.md"* \
    && "$OUT" == *"would prune manifest entry .agents/skills/loom-retired/SKILL.md"* \
    && "$OUT" != *"would remove agents-skills/loom-foo/SKILL.md"* && ! -e "$STAGING14" ]]; then
    pass "(#17583) preview removes only the genuinely retired skill and its manifest entry"
else
    fail "(#17583) sparse-source retirement preview is wrong (rc=$RC); out=$OUT"
fi
OUT="$(cd "$WT_SPARSE" && bash "$SCRIPT" --output "$STAGING14" --source "$SPARSE" 2>&1)"
RC=$?
RECIPE="$(grep -E '^ *git --literal-pathspecs add -- ' <<<"$OUT" | head -1)"
if [[ $RC -eq 0 && -n "$RECIPE" && ! -e "$STAGING14/.agents/skills/loom-retired" ]] \
    && cmp -s "$WT_SPARSE/.agents/skills/loom-foo/SKILL.md" "$STAGING14/.agents/skills/loom-foo/SKILL.md" \
    && cmp -s "$SKILL_ROOT/loom-current/SKILL.md" "$STAGING14/.agents/skills/loom-current/SKILL.md" \
    && grep -qF '".agents/skills/loom-foo/SKILL.md"' "$STAGING14/.loom/install-metadata.json" \
    && ! grep -qF '".agents/skills/loom-retired/SKILL.md"' "$STAGING14/.loom/install-metadata.json" \
    && (cd "$STAGING14" && eval "$RECIPE") \
    && cmp -s <(git -C "$STAGING14" diff --cached --no-renames --name-status -z -- .agents) \
              <(printf '%s\0' A .agents/skills/loom-current/SKILL.md D .agents/skills/loom-retired/SKILL.md); then
    pass "(#17583) apply and staging preserve the sparse skill and retire only the unshipped skill"
else
    fail "(#17583) sparse-source removal, manifest or recipe is wrong (rc=$RC); out=$OUT"
fi
drop_staging "$STAGING14"

echo ""
echo "Test group 19: the source has its own Git context in a spawned agent (#17583)"
# The daemon pins Git to the invoking consumer worktree, including when the
# script addresses another repository with -C. An alternate index can also
# contain entries unrelated to the source, even at the same relative path.
CONSUMER_INDEX="$WORKDIR/consumer-index"
cp "$(git -C "$WT" rev-parse --path-format=absolute --git-path index)" "$CONSUMER_INDEX" || exit 1
GIT_INDEX_FILE="$CONSUMER_INDEX" git -C "$WT" update-index --add --cacheinfo \
    "100644,$(git -C "$WT" rev-parse HEAD:feature-file.txt),defaults/.agents/skills/loom-foo/references/untracked.md" || exit 1
CONSUMER_INDEX_TREE="$(GIT_INDEX_FILE="$CONSUMER_INDEX" git -C "$WT" write-tree)" || exit 1
STAGING15="$WORKDIR/staging15"
for context in launcher alternate-index; do
    if [[ "$context" == launcher ]]; then
        git_env=(GIT_DIR="$WT/.git" GIT_WORK_TREE="$WT")
    else
        git_env=(GIT_INDEX_FILE="$CONSUMER_INDEX")
    fi
    OUT="$(cd "$WT" && env "${git_env[@]}" bash "$SCRIPT" --output "$STAGING15" --source "$DIRTY" --dry-run 2>&1)"
    RC=$?
    if [[ $RC -eq 2 && "$OUT" == *"would create agents-skills/loom-foo/SKILL.md"* \
        && "$OUT" == *"would create agents-skills/loom-foo/references/shipped.md"* \
        && "$OUT" != *untracked.md* && "$OUT" != *ignored.md* && ! -e "$STAGING15" ]]; then
        pass "(#17583) the foreign source preview uses its own index ($context)"
    else
        fail "(#17583) the consumer Git context redirected the source preview ($context, rc=$RC); out=$OUT"
    fi
    drop_staging "$STAGING15"
done

# The vendored source's resync script is staged for deletion in the primary
# consumer index (group 17). The invoking worktree has a different index.
OUT="$(cd "$WT" && GIT_DIR="$WT/.git" GIT_WORK_TREE="$WT" GIT_INDEX_FILE="$CONSUMER_INDEX" \
    bash "$SCRIPT" --output "$STAGING15" --source "$VENDORED" --dry-run 2>&1)"
RC=$?
if [[ $RC -eq 2 && "$OUT" == *"would create agents-skills/loom-foo/SKILL.md"* \
    && "$OUT" != *untracked.md* && "$OUT" != *ignored.md* && ! -e "$STAGING15" ]]; then
    pass "(#17583) vendored-source detection uses the enclosing checkout's own index"
else
    fail "(#17583) the consumer Git context changed vendored-source detection (rc=$RC); out=$OUT"
fi
drop_staging "$STAGING15"

# The ignored release directory from group 16 is also below the primary.
# It has no tracked anchor and remains a release under the launcher pin.
OUT="$(cd "$WT" && GIT_DIR="$WT/.git" GIT_WORK_TREE="$WT" \
    bash "$SCRIPT" --output "$STAGING15" --source "$RELEASE/" --dry-run 2>&1)"
RC=$?
if [[ $RC -eq 2 && "$OUT" == *"would create agents-skills/loom-foo/SKILL.md"* \
    && "$OUT" == *"would create agents-skills/loom-foo/references/untracked.md"* \
    && ! -e "$STAGING15" ]]; then
    pass "(#17583) an unpacked release still previews its files under the launcher pin"
else
    fail "(#17583) the consumer Git context changed release detection (rc=$RC); out=$OUT"
fi
drop_staging "$STAGING15"

OUT="$(cd "$WT" && GIT_DIR="$WT/.git" GIT_WORK_TREE="$WT" GIT_INDEX_FILE="$CONSUMER_INDEX" \
    bash "$SCRIPT" --output "$STAGING15" --source "$DIRTY" 2>&1)"
RC=$?
RECIPE="$(grep -E '^ *git --literal-pathspecs add -- ' <<<"$OUT" | head -1)"
if [[ $RC -eq 0 && -n "$RECIPE" && "$(git -C "$STAGING15" rev-parse HEAD)" == "$WT_HEAD" ]] \
    && cmp -s "$DIRTY/defaults/.agents/skills/loom-foo/SKILL.md" "$STAGING15/.agents/skills/loom-foo/SKILL.md" \
    && cmp -s "$DIRTY/defaults/.agents/skills/loom-foo/references/shipped.md" "$STAGING15/.agents/skills/loom-foo/references/shipped.md" \
    && [[ ! -e "$STAGING15/.agents/skills/loom-foo/references/untracked.md" && ! -e "$STAGING15/.agents/skills/repo" ]] \
    && grep -qF "\"loom_commit\": \"$(git -C "$DIRTY" rev-parse HEAD)\"" "$STAGING15/.loom/install-metadata.json" \
    && [[ "$RECIPE" != *untracked.md* && "$RECIPE" != *ignored.md* ]] \
    && (cd "$STAGING15" && eval "$RECIPE") \
    && cmp -s <(git -C "$STAGING15" diff --cached --name-only -z -- .agents) \
              <(printf '%s\0' .agents/skills/loom-foo/SKILL.md .agents/skills/loom-foo/references/shipped.md) \
    && [[ "$(GIT_INDEX_FILE="$CONSUMER_INDEX" git -C "$WT" write-tree)" == "$CONSUMER_INDEX_TREE" ]] \
    && [[ -z "$(git -C "$WT" status --porcelain)" ]]; then
    pass "(#17583) pinned apply stages only source-tracked skills on the invoking HEAD"
else
    fail "(#17583) pinned apply used the wrong source or staging index (rc=$RC); out=$OUT"
fi
drop_staging "$STAGING15"

echo ""
echo "Test group 20: a Git source ships indexed hook, script and role paths (#17592)"
# Use a linked source WITHOUT skills, so these surfaces must establish their
# own source boundary. Keep the consumer's pre-existing placeholder script.
WALK_SOURCE="$WORKDIR/walk-source"
git -C "$SRC" worktree add -q --detach "$WALK_SOURCE" || exit 1
walk_defaults="$WALK_SOURCE/defaults"
mkdir -p "$walk_defaults/roles/guides" "$walk_defaults/docs" "$walk_defaults/.claude/commands/loom"
printf 'guide\n' > "$walk_defaults/roles/guides/example.md"
printf 'hidden hook\n' > "$walk_defaults/hooks/.local.sh"
ln -s tool.sh "$walk_defaults/scripts/tool-link.sh"
printf 'command\n' > "$walk_defaults/.claude/commands/loom/shared.md"
ln -s ../.claude/commands/loom/shared.md "$walk_defaults/roles/shipped.md"
ln -s local.md "$walk_defaults/roles/local-link.md"
printf '*.bak\n' > "$WALK_SOURCE/.gitignore"
git -C "$WALK_SOURCE" add -- defaults .gitignore || exit 1
printf 'edited working copy\n' > "$walk_defaults/.claude/commands/loom/shared.md"
mv "$walk_defaults/roles/guides" "$WALK_SOURCE/local-guides"
ln -s ../../local-guides "$walk_defaults/roles/guides"

walk_local=(hooks/local.sh scripts/local.sh.bak roles/local.md docs/local.md.bak)
for path in "${walk_local[@]}" scripts/placeholder.sh; do
    printf 'checkout only\n' > "$walk_defaults/$path"
done
mkdir -p "$WT/.loom/roles" "$WT/.loom/docs"
touch "$WT/.loom/roles/.keep" "$WT/.loom/docs/.keep"
git -C "$WT" add -- .loom/roles .loom/docs &&
    git -C "$WT" commit -qm "opt in to roles and docs" || exit 1

STAGING_WALK="$WORKDIR/staging-walk"
preview="$(cd "$WT" && bash "$SCRIPT" --source "$WALK_SOURCE/" --output "$STAGING_WALK" --dry-run 2>&1)"
preview_rc=$?
if [[ $preview_rc -eq 2 && ! -e "$STAGING_WALK" && "$preview" == *"would update hooks/guard.sh"* &&
      "$preview" == *"would create scripts/tool.sh"* && "$preview" == *"would create roles/shipped.md"* ]]; then
    pass "(#17592) preview reports the three shipped files"
else
    fail "(#17592) incomplete preview (rc=$preview_rc); out=$preview"
fi
applied="$(cd "$WT" && bash "$SCRIPT" --source "$WALK_SOURCE/" --output "$STAGING_WALK" 2>&1)"
apply_rc=$?
recipe="$(grep -E '^ *git --literal-pathspecs add -- ' <<<"$applied" | head -1)"
for path in "${walk_local[@]}" roles/local-link.md roles/guides/example.md hooks/.local.sh scripts/tool-link.sh; do
    if [[ "$preview" != *"would create $path"* && ! -e "$STAGING_WALK/.loom/$path" &&
          ! -L "$STAGING_WALK/.loom/$path" && "$recipe" != *".loom/$path"* ]]; then
        pass "(#17592) preview, apply and staging omit $path"
    else
        fail "(#17592) resync included $path"
    fi
done
if [[ $apply_rc -eq 0 && ! -L "$STAGING_WALK/.loom/roles/shipped.md" ]] &&
    cmp -s "$WT/.loom/scripts/placeholder.sh" "$STAGING_WALK/.loom/scripts/placeholder.sh" &&
    (cd "$STAGING_WALK" && eval "$recipe") &&
    cmp -s <(git -C "$STAGING_WALK" diff --cached --name-only -- .loom/hooks .loom/scripts .loom/roles .loom/docs) \
          <(printf '%s\n' .loom/hooks/guard.sh .loom/roles/shipped.md .loom/scripts/tool.sh) &&
    cmp -s "$walk_defaults/roles/shipped.md" "$STAGING_WALK/.loom/roles/shipped.md" &&
    cmp -s "$walk_defaults/scripts/tool.sh" "$STAGING_WALK/.loom/scripts/tool.sh" &&
    cmp -s "$walk_defaults/hooks/guard.sh" "$STAGING_WALK/.loom/hooks/guard.sh"; then
    pass "(#17592) the recipe stages exactly the shipped controls with working-tree contents"
else
    fail "(#17592) wrong staged files or contents (rc=$apply_rc); out=$applied"
fi
drop_staging "$STAGING_WALK"

# The same files in an unpacked release nested under an unrelated checkout
# come from the filesystem. No Git entry identifies this as a vendored source.
release_walk="$CONS/unpacked-walk"
mkdir -p "$release_walk"
cp -R "$walk_defaults" "$WALK_SOURCE/package.json" "$release_walk/" || exit 1
applied="$(cd "$WT" && bash "$SCRIPT" --source "$release_walk/" --output "$STAGING_WALK" 2>&1)"
apply_rc=$?
for path in "${walk_local[@]}"; do
    if [[ $apply_rc -eq 0 ]] && cmp -s "$release_walk/defaults/$path" "$STAGING_WALK/.loom/$path"; then
        pass "(#17592) the unpacked release installs $path"
    else
        fail "(#17592) release file missing (rc=$apply_rc): $path"
    fi
done
drop_staging "$STAGING_WALK"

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
