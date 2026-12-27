#!/usr/bin/env bash
# test-resync-installed-output-staging.sh - resync-installed.sh's --output
# staging worktree: which HEAD it is based on (#9550) and what its printed
# staging recipe is allowed to `git add` (#9141)
#
# Split out of test-resync-installed.sh rather than grown in place.
#
#   (1) #9550 -- --output creates a DETACHED staging worktree, and it was
#       always created at the PRIMARY checkout's HEAD. The documented use case
#       is running --output from a linked feature worktree (the #4563
#       restriction forbids writing to the primary from there), so when the
#       feature branch already carried commits the staged commit's parent was
#       not on that branch: it could not be fast-forwarded in, had to be
#       cherry-picked, and went dangling if the staging worktree was removed
#       first.
#   (2) #9141 -- the printed "turn this into a commit" recipe was
#       `git add -A -- . ':!<six credential paths>'`, an EXCLUSION list, which
#       stages every path nobody thought to list. That is the shape of command
#       behind commit a9da48c2, which swept a whole
#       `.loom/tokens.shadow-disabled-<ts>/` token-pool copy (21 live `.token`
#       files) into a resync commit because the exclusion named `.loom/tokens`
#       and the copy was its sibling.
#   (3) #15519 -- the allowlist was built from a "has a defaults/ counterpart
#       today" test, so it dropped two kinds of output the run had just
#       written into the staging worktree: a TRACKED file the run itself
#       retired (deleted, so no counterpart -- classified with the strays that
#       must never be committed, #6613) and `.loom/pricing.json` (on no
#       managed-surface list at all). Staging exactly what was printed left
#       them out of the commit, and a run touching only them reported its own
#       output as OUTSIDE the resync-managed surfaces.
#   (4) #17432 -- `.agents/hooks.json`, the Antigravity bridge registration
#       the run itself writes, was on no managed-surface list either, and on
#       a checkout tracking nothing under `.agents/` Git collapsed the new
#       directory to one `?? .agents/` entry that no exact entry could match.
#   (5) #17435 -- `.loom/AGENTS.md`, the guide the run backfills into an
#       install that never had one (#13576), was on neither staging
#       classifier: the recipe left out a file the run had just written and
#       the run reported it as outside the resync-managed surfaces.
#
# Usage:
#   ./.loom/scripts/tests/test-resync-installed-output-staging.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPERS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPT="$HELPERS_DIR/resync-installed.sh"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resync-output.XXXXXX")"
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT

export GIT_AUTHOR_NAME="test" GIT_AUTHOR_EMAIL="test@example.com"
export GIT_COMMITTER_NAME="test" GIT_COMMITTER_EMAIL="test@example.com"

# A dogfood repo (owns its own defaults/) on `main`, plus a linked worktree on
# `feature/x` whose branch is one commit AHEAD of main -- the exact shape #9550
# reports. `.loom/hooks/guard.sh` is stale against defaults/, so every resync
# below has real work to do; the install subject matches the routine-lineage
# pattern so the #7864 local-fix guard never gates it.
REPO="$WORKDIR/repo"
mkdir -p "$REPO/defaults/hooks" "$REPO/defaults/scripts" \
         "$REPO/.loom/hooks" "$REPO/.loom/scripts"
git -C "$REPO" init -q -b main
printf 'A\n' > "$REPO/defaults/hooks/guard.sh"
chmod +x "$REPO/defaults/hooks/guard.sh"
printf 'OLD\n' > "$REPO/.loom/hooks/guard.sh"
printf '{\n  "version": "9.9.9"\n}\n' > "$REPO/package.json"
printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
    > "$REPO/.loom/install-metadata.json"
git -C "$REPO" add -A >/dev/null 2>&1
git -C "$REPO" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
MAIN_HEAD="$(git -C "$REPO" rev-parse HEAD)"

WT="$WORKDIR/wt"
git -C "$REPO" worktree add -q -b feature/x "$WT" >/dev/null 2>&1
printf 'feature work\n' > "$WT/feature-file.txt"
git -C "$WT" add -A >/dev/null 2>&1
git -C "$WT" commit -qm "feat: an earlier commit on the feature branch" >/dev/null 2>&1
WT_HEAD="$(git -C "$WT" rev-parse HEAD)"

if [[ "$WT_HEAD" != "$MAIN_HEAD" ]]; then
    pass "fixture precondition: the invoking worktree's HEAD is ahead of the primary checkout's"
else
    fail "fixture precondition unmet: the two HEADs are equal, so this suite cannot tell them apart"
fi

# drop_staging <dir> -- unregister a staging worktree the script intentionally
# left behind (KEEP_STAGING_WORKTREE on a successful run).
drop_staging() {
    git -C "$REPO" worktree remove --force "$1" >/dev/null 2>&1 || rm -rf "$1"
}

echo ""
echo "Test group 1: --output from a linked worktree stages at THAT worktree's HEAD (#9550)"
STAGING1="$WORKDIR/staging1"
OUT1="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING1" 2>&1)"
RC1=$?
if [[ $RC1 -eq 0 ]]; then
    pass "(#9550) the run succeeds"
else
    fail "(#9550) the run failed (rc=$RC1); out=$OUT1"
fi
STAGING1_HEAD="$(git -C "$STAGING1" rev-parse HEAD 2>/dev/null || true)"
if [[ "$STAGING1_HEAD" == "$WT_HEAD" ]]; then
    pass "(#9550) the staging worktree is based on the invoking worktree's HEAD"
else
    fail "(#9550) staging HEAD '$STAGING1_HEAD' is not the invoking HEAD '$WT_HEAD' (primary was '$MAIN_HEAD')"
fi
# The point of basing it there: a commit made in the staging worktree
# fast-forwards onto the branch the operator ran it from.
if git -C "$REPO" merge-base --is-ancestor "$STAGING1_HEAD" "$WT_HEAD" 2>/dev/null; then
    pass "(#9550) a commit staged there fast-forwards onto the invoking branch"
else
    fail "(#9550) the staging base is not an ancestor of the invoking branch"
fi
if grep -q "based on $WT_HEAD" <<<"$OUT1" && grep -q "invoking checkout" <<<"$OUT1"; then
    pass "(#9550) the run states which HEAD the staging worktree was based on"
else
    fail "(#9550) the run did not state the staging base; out=$OUT1"
fi
if ! grep -q "cherry-pick" <<<"$OUT1"; then
    pass "(#9550) no cherry-pick hint when the base IS the invoking HEAD"
else
    fail "(#9550) a cherry-pick hint was printed for a fast-forwardable base; out=$OUT1"
fi
# The staged resync really happened in the staging worktree, and NOT in the
# primary checkout or the invoking worktree.
if [[ "$(cat "$STAGING1/.loom/hooks/guard.sh")" == "A" ]] \
    && [[ "$(cat "$REPO/.loom/hooks/guard.sh")" == "OLD" ]] \
    && [[ "$(cat "$WT/.loom/hooks/guard.sh")" == "OLD" ]]; then
    pass "(#6106) the resync landed in the staging worktree only"
else
    fail "(#6106) the resync escaped the staging worktree"
fi

echo ""
echo "Test group 2: the printed staging recipe is an allowlist, never an exclusion list (#9141)"
if grep -q "git --literal-pathspecs add -- " <<<"$OUT1"; then
    pass "(#9141) the recipe stages an explicit path list (\`git --literal-pathspecs add -- …\`)"
else
    fail "(#9141) the recipe does not use an explicit path list; out=$OUT1"
fi
if ! grep -q "git add -A" <<<"$OUT1"; then
    pass "(#9141) no \`git add -A\` anywhere in the printed next steps"
else
    fail "(#9141) the printed next steps still contain \`git add -A\`; out=$OUT1"
fi
if ! grep -q ":!" <<<"$OUT1"; then
    pass "(#9141) no \`:!\` exclusion pathspec anywhere in the printed next steps"
else
    fail "(#9141) the printed next steps still contain a \`:!\` exclusion list; out=$OUT1"
fi
# Everything on the allowlist must be a resync-managed surface -- in
# particular the feature branch's own file must not appear, even though a
# `git add -A` in that worktree would have picked up anything untracked.
ADD_LINE="$(grep -o 'git --literal-pathspecs add -- .*' <<<"$OUT1" | head -1 | sed 's/\x1b\[[0-9;]*m//g')"
if [[ -n "$ADD_LINE" ]] && grep -q '\.loom/hooks/guard\.sh' <<<"$ADD_LINE"; then
    pass "(#9141) the allowlist names the file this run actually wrote"
else
    fail "(#9141) the allowlist does not name the written file (line='$ADD_LINE')"
fi
if ! grep -q 'feature-file\.txt' <<<"$ADD_LINE"; then
    pass "(#9141) the allowlist carries no path outside the resync-managed surfaces"
else
    fail "(#9141) the allowlist swept in an unrelated path (line='$ADD_LINE')"
fi
# #13592: capture the staging worktree's stamp before it is dropped (group 8).
STAGING1_META_VER="$(sed -n 's/.*"loom_version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$STAGING1/.loom/install-metadata.json" 2>/dev/null | head -1)"
drop_staging "$STAGING1"

echo ""
echo "Test group 3: --base overrides the default and gets a cherry-pick hint (#9550)"
STAGING2="$WORKDIR/staging2"
OUT2="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING2" --base main 2>&1)"
RC2=$?
STAGING2_HEAD="$(git -C "$STAGING2" rev-parse HEAD 2>/dev/null || true)"
if [[ $RC2 -eq 0 ]] && [[ "$STAGING2_HEAD" == "$MAIN_HEAD" ]]; then
    pass "(#9550) --base <ref> bases the staging worktree on that ref"
else
    fail "(#9550) --base did not take effect (rc=$RC2, head='$STAGING2_HEAD'); out=$OUT2"
fi
if grep -q "cherry-pick" <<<"$OUT2" && grep -q "$WT_HEAD" <<<"$OUT2"; then
    pass "(#9550) the completion message suggests cherry-pick when the invoking branch is ahead"
else
    fail "(#9550) no cherry-pick hint for an explicitly-based staging worktree; out=$OUT2"
fi
drop_staging "$STAGING2"

echo ""
echo "Test group 4: LOOM_RESYNC_BASE is equivalent to --base (#9550)"
STAGING3="$WORKDIR/staging3"
OUT3="$(cd "$WT" && LOOM_RESYNC_BASE=main bash "$SCRIPT" --output "$STAGING3" 2>&1)"
if [[ "$(git -C "$STAGING3" rev-parse HEAD 2>/dev/null || true)" == "$MAIN_HEAD" ]]; then
    pass "(#9550) LOOM_RESYNC_BASE behaves exactly like --base"
else
    fail "(#9550) LOOM_RESYNC_BASE was ignored; out=$OUT3"
fi
drop_staging "$STAGING3"

echo ""
echo "Test group 5: an unresolvable --base is refused before anything is created (#9550)"
STAGING4="$WORKDIR/staging4"
OUT4="$(cd "$WT" && bash "$SCRIPT" --output "$STAGING4" --base no-such-ref 2>&1)"
RC4=$?
if [[ $RC4 -eq 1 ]] && grep -q "not a commit in this repository" <<<"$OUT4" && [[ ! -e "$STAGING4" ]]; then
    pass "(#9550) a bad --base exits 1, says why, and leaves no staging worktree behind"
else
    fail "(#9550) a bad --base was not refused cleanly (rc=$RC4, dir exists=$([[ -e "$STAGING4" ]] && echo yes || echo no)); out=$OUT4"
fi

echo ""
echo "Test group 6: --base without --output is reported, not silently ignored (#9550)"
OUT5="$(cd "$REPO" && bash "$SCRIPT" --dry-run --base main 2>&1)"
if grep -q "only used by --output" <<<"$OUT5"; then
    pass "(#9550) --base without --output warns"
else
    fail "(#9550) --base without --output was silently ignored; out=$OUT5"
fi

echo ""
echo "Test group 7: run from the PRIMARY checkout, the base is unchanged from pre-#9550 behaviour"
STAGING5="$WORKDIR/staging5"
OUT6="$(cd "$REPO" && bash "$SCRIPT" --output "$STAGING5" 2>&1)"
if [[ "$(git -C "$STAGING5" rev-parse HEAD 2>/dev/null || true)" == "$MAIN_HEAD" ]]; then
    pass "(#9550) invoking from the primary checkout still stages at the primary's HEAD"
else
    fail "(#9550) the primary-checkout case regressed; out=$OUT6"
fi
drop_staging "$STAGING5"

echo ""
echo "Test group 8: --output stamps install-metadata.json in the staging worktree ONLY (#13592)"
# STAGING1 (group 1) was a real resync: guard.sh changed, so the stamp ran.
# The primary checkout and the invoking worktree must still report the version
# whose files they actually carry (0.0.0), never the resync's target (9.9.9).
meta_ver() { sed -n 's/.*"loom_version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$1" 2>/dev/null | head -1; }
if [[ "$STAGING1_META_VER" == "9.9.9" ]]; then
    pass "(#13592) the staging worktree's metadata carries the target version"
else
    fail "(#13592) staging metadata not stamped to 9.9.9: '$STAGING1_META_VER'"
fi
if [[ "$(meta_ver "$REPO/.loom/install-metadata.json")" == "0.0.0" ]] \
    && [[ "$(meta_ver "$WT/.loom/install-metadata.json")" == "0.0.0" ]]; then
    pass "(#13592) the primary checkout and invoking worktree metadata still match their files"
else
    fail "(#13592) --output leaked the target stamp into the primary or invoking worktree"
fi
if git -C "$REPO" diff --quiet -- .loom/install-metadata.json; then
    pass "(#13592) the primary checkout's metadata is byte-identical to HEAD"
else
    fail "(#13592) the primary checkout's metadata was modified by an --output run"
fi

# lists_path <path-list> <path> -> succeeds when <path> is one whole
# space-separated word of <path-list> (a printed `git --literal-pathspecs add -- …` list).
lists_path() { [[ " $1 " == *" $2 "* ]]; }

# drop_staging_of <repo> <dir> -- drop_staging for a staging worktree that
# belongs to a repository other than $REPO.
drop_staging_of() {
    git -C "$1" worktree remove --force "$2" >/dev/null 2>&1 || rm -rf "$2"
}

echo ""
echo "Test group 9: the printed recipe stages this run's own retirement deletions and the rate card (#15519)"
#
# The reported shape: a CONSUMER repo (no defaults/ of its own) tracks an old
# rate card and the two scripts a later release retired; a separate minimal
# source supplies the new rate card and the retirement entries. Before
# #15519 the run deleted both scripts and updated the rate card, yet its
# recipe named none of the three, so staging exactly what it printed left them
# out of the commit and the next resync reported the same drift again. One
# retired hook rides along: a retirement maps to its destination by prefix,
# so a second prefix proves the fix is not specific to .loom/scripts/.
CONS="$WORKDIR/consumer"
SRC="$WORKDIR/source"
mkdir -p "$CONS/.loom/hooks" "$CONS/.loom/scripts/tests" "$CONS/.loom/docs" "$SRC/defaults/scripts"
git -C "$CONS" init -q -b main
printf 'OLD CARD\n' > "$CONS/.loom/pricing.json"
printf 'retired tool\n' > "$CONS/.loom/scripts/generate-agents-md.sh"
printf 'retired test\n' > "$CONS/.loom/scripts/tests/test-guide-unblock-merged-blocker.sh"
printf 'retired hook\n' > "$CONS/.loom/hooks/old-hook.sh"
# Retired names git would C-quote or that a space-joined recipe would split
# (review of #15530): a space, and a non-ASCII byte.
printf 'retired doc\n' > "$CONS/.loom/docs/old guide.md"
printf 'retired doc\n' > "$CONS/.loom/docs/café.md"
# Two retirements the run must hold back (group 10): a pinned fork, and a
# path whose installed copy is a symlink.
printf 'pinned fork\n' > "$CONS/.loom/scripts/pinned-tool.sh"
ln -s ../pricing.json "$CONS/.loom/scripts/linked-tool.sh"
printf 'scripts/pinned-tool.sh\n' > "$CONS/.loom/resync-ignore"
printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
    > "$CONS/.loom/install-metadata.json"
git -C "$CONS" add -A >/dev/null 2>&1
git -C "$CONS" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
git -C "$SRC" init -q -b main
printf '{\n  "version": "9.9.9"\n}\n' > "$SRC/package.json"
printf 'NEW CARD\n' > "$SRC/defaults/pricing.json"
printf 'shipped\n' > "$SRC/defaults/scripts/shipped.sh"
printf '%s\n' "scripts/generate-agents-md.sh" "scripts/tests/test-guide-unblock-merged-blocker.sh" \
    "hooks/old-hook.sh" "docs/old guide.md" "docs/café.md" "scripts/pinned-tool.sh" "scripts/linked-tool.sh" > "$SRC/defaults/.loom-retired.list"
git -C "$SRC" add -A >/dev/null 2>&1
git -C "$SRC" commit -qm "source" >/dev/null 2>&1
STAGING9="$WORKDIR/staging9"
OUT9="$(cd "$CONS" && bash "$SCRIPT" --source "$SRC" --output "$STAGING9" 2>&1)"
RC9=$?
if [[ $RC9 -eq 0 ]]; then
    pass "(#15519) the run succeeds against a separate --source"
else
    fail "(#15519) the run failed (rc=$RC9); out=$OUT9"
fi
if [[ ! -e "$STAGING9/.loom/scripts/generate-agents-md.sh" ]] \
    && [[ ! -e "$STAGING9/.loom/scripts/tests/test-guide-unblock-merged-blocker.sh" ]] \
    && [[ "$(cat "$STAGING9/.loom/pricing.json" 2>/dev/null)" == "NEW CARD" ]]; then
    pass "(#15519) the run itself deleted both retired scripts and updated the rate card in the staging worktree"
else
    fail "(#15519) the run did not leave the expected changes in the staging worktree; out=$OUT9"
fi
if [[ -z "$(git -C "$CONS" status --porcelain)" ]]; then
    pass "(#6106) the consumer's primary checkout is untouched"
else
    fail "(#6106) the consumer's primary checkout was dirtied by an --output run"
fi
RECIPE9="$(grep -E '^ *git --literal-pathspecs add -- ' <<<"$OUT9" | head -1)"
for p in .loom/scripts/generate-agents-md.sh \
         .loom/scripts/tests/test-guide-unblock-merged-blocker.sh \
         .loom/hooks/old-hook.sh \
         .loom/pricing.json; do
    if lists_path "$RECIPE9" "$p"; then
        pass "(#15519) the recipe names $p"
    else
        fail "(#15519) the recipe does not name $p (recipe='$RECIPE9')"
    fi
done
if ! grep -q "OUTSIDE the resync-managed surfaces" <<<"$OUT9"; then
    pass "(#15519) a run whose only changes are managed surfaces emits no outside-surfaces warning"
else
    fail "(#15519) the run reported its own output as outside the resync-managed surfaces; out=$OUT9"
fi
# The operator does exactly what the run printed -- nothing more.
if [[ -n "$RECIPE9" ]] && ( cd "$STAGING9" && eval "$RECIPE9" ); then
    pass "(#15519) the printed recipe applies cleanly in the staging worktree"
else
    fail "(#15519) the printed recipe could not be applied (recipe='$RECIPE9')"
fi
STAGED9="$(git -C "$STAGING9" -c core.quotepath=false diff --cached --name-status | tr '\t' ' ')"
for expected in "D .loom/scripts/generate-agents-md.sh" \
                "D .loom/scripts/tests/test-guide-unblock-merged-blocker.sh" \
                "D .loom/hooks/old-hook.sh" \
                "D .loom/docs/old guide.md" \
                "D .loom/docs/café.md" \
                "M .loom/pricing.json"; do
    if grep -qxF -- "$expected" <<<"$STAGED9"; then
        pass "(#15519) applying the recipe stages: $expected"
    else
        fail "(#15519) applying the recipe did not stage '$expected' (staged='$STAGED9')"
    fi
done
LEFT9="$(git -C "$STAGING9" diff --name-status)"
if [[ -z "$LEFT9" ]]; then
    pass "(#15519) nothing the run changed is left unstaged after applying the recipe"
else
    fail "(#15519) the recipe left resync output unstaged (left='$LEFT9')"
fi
if cmp -s <(git -C "$STAGING9" show :.loom/pricing.json) "$SRC/defaults/pricing.json"; then
    pass "(#15519) the staged rate card is byte-identical to the source rate card"
else
    fail "(#15519) the staged rate card differs from the source rate card"
fi

echo ""
echo "Test group 10: a pinned or symlink-skipped retirement creates no deletion to stage (#15519)"
# Group 9's source also lists a pinned fork and a symlinked path as retired.
# The retirement pass honors both guards, so neither file is deleted, neither
# shows up as a Git change, and the recipe names neither.
if [[ -f "$STAGING9/.loom/scripts/pinned-tool.sh" && -L "$STAGING9/.loom/scripts/linked-tool.sh" ]]; then
    pass "(#15519) both held retired files are still on disk in the staging worktree"
else
    fail "(#15519) a pinned or symlinked retirement was deleted (out=$OUT9)"
fi
if grep -qF "skipped   scripts/pinned-tool.sh (pinned in .loom/resync-ignore)" <<<"$OUT9" \
    && grep -qF "skipped   scripts/linked-tool.sh (symlink -> " <<<"$OUT9"; then
    pass "(#15519) the run reported both as skipped, not removed"
else
    fail "(#15519) the run did not report both held retirements as skipped; out=$OUT9"
fi
if ! lists_path "$RECIPE9" .loom/scripts/pinned-tool.sh \
    && ! lists_path "$RECIPE9" .loom/scripts/linked-tool.sh; then
    pass "(#15519) the recipe names neither held retirement"
else
    fail "(#15519) the recipe names a retirement the run never applied (recipe='$RECIPE9')"
fi
if [[ -z "$(git -C "$STAGING9" status --porcelain -- .loom/scripts/pinned-tool.sh .loom/scripts/linked-tool.sh)" ]]; then
    pass "(#15519) Git sees no change at either path -- there is no deletion to stage"
else
    fail "(#15519) Git reports a change at a path the retirement pass skipped"
fi
drop_staging_of "$CONS" "$STAGING9"

echo ""
echo "Test group 11: only a deletion THIS run made reaches the list; a stray and an older deletion stay out (#15519, #6613)"
#
# The same classifier feeds the loom-source-repo hint ("would be: git add
# -- …"), and there dirt the run did NOT make can already be on disk. The
# #6613 rule keeps a pure-copy-surface path with no defaults/ counterpart
# out of the list because it is a stray, not shipped payload. Recognizing this
# run's own retirements (group 9) must not let those strays in: the
# distinction is whether the retirement pass deleted the path just now.
DOG="$WORKDIR/dogfood"
mkdir -p "$DOG/defaults/hooks" "$DOG/defaults/scripts" "$DOG/.loom/hooks" "$DOG/.loom/scripts"
git -C "$DOG" init -q -b main
printf 'A\n' > "$DOG/defaults/hooks/guard.sh"
printf 'OLD\n' > "$DOG/.loom/hooks/guard.sh"
# Tracked installed payload: one script the run retires below ...
printf 'retired\n' > "$DOG/.loom/scripts/old-tool.sh"
# ... and one that is neither shipped nor retired.
printf 'gone\n' > "$DOG/.loom/scripts/deleted-before-run.sh"
printf 'scripts/old-tool.sh\n' > "$DOG/defaults/.loom-retired.list"
printf '{\n  "version": "9.9.9"\n}\n' > "$DOG/package.json"
printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
    > "$DOG/.loom/install-metadata.json"
git -C "$DOG" add -A >/dev/null 2>&1
git -C "$DOG" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
# Dirt the run did not make: a tracked script deleted before the run, and an
# untracked stray. Neither has a defaults/ counterpart or a retirement entry.
rm "$DOG/.loom/scripts/deleted-before-run.sh"
printf 'stray\n' > "$DOG/.loom/scripts/stray.sh"
OUT11="$(cd "$DOG" && bash "$SCRIPT" 2>&1)"
RC11=$?
if [[ $RC11 -eq 0 ]] && [[ ! -e "$DOG/.loom/scripts/old-tool.sh" ]]; then
    pass "(#15519) the run succeeds and retires the listed script"
else
    fail "(#15519) the run did not retire the listed script (rc=$RC11); out=$OUT11"
fi
HINT11="$(grep -o 'would be: git --literal-pathspecs add -- [^)]*' <<<"$OUT11" | head -1)"
if [[ -n "$HINT11" ]]; then
    pass "(#15519) the hint prints its path list (no non-resync dirt present)"
else
    fail "(#15519) the hint printed no path list; out=$OUT11"
fi
if lists_path "$HINT11" .loom/scripts/old-tool.sh; then
    pass "(#15519) the list names the deletion the run just made"
else
    fail "(#15519) the list omits the deletion the run just made (list='$HINT11')"
fi
for p in .loom/scripts/stray.sh .loom/scripts/deleted-before-run.sh; do
    if ! lists_path "$HINT11" "$p"; then
        pass "(#6613) the list leaves $p out"
    else
        fail "(#6613) the list swept in $p, which the run did not touch (list='$HINT11')"
    fi
done
if grep -q "no defaults/ counterpart today" <<<"$OUT11" \
    && grep -qF "    .loom/scripts/stray.sh" <<<"$OUT11" \
    && grep -qF "    .loom/scripts/deleted-before-run.sh" <<<"$OUT11"; then
    pass "(#6613) both are still reported as excluded, with the reason"
else
    fail "(#6613) the stray and the older deletion were not reported as excluded; out=$OUT11"
fi
# Staging exactly that list must take the new deletion and nothing of theirs.
LIST11="${HINT11#would be: git --literal-pathspecs add -- }"
read -r -a PATHS11 <<<"$LIST11"
if [[ "${#PATHS11[@]}" -gt 0 ]]; then
    git -C "$DOG" add -- "${PATHS11[@]}" >/dev/null 2>&1
fi
STAGED11="$(git -C "$DOG" diff --cached --name-status | tr '\t' ' ')"
if grep -qxF "D .loom/scripts/old-tool.sh" <<<"$STAGED11" \
    && ! grep -qE 'stray\.sh|deleted-before-run\.sh' <<<"$STAGED11"; then
    pass "(#15519) staging exactly that list takes the new deletion, and neither of the others"
else
    fail "(#15519) staging the list staged the wrong set (staged='$STAGED11')"
fi
if [[ "$(git -C "$DOG" status --porcelain -- .loom/scripts/stray.sh)" == "?? .loom/scripts/stray.sh" ]] \
    && [[ "$(git -C "$DOG" diff --name-status -- .loom/scripts/deleted-before-run.sh | tr '\t' ' ')" == "D .loom/scripts/deleted-before-run.sh" ]]; then
    pass "(#6613) the stray is still untracked and the older deletion still unstaged"
else
    fail "(#6613) staging the list consumed the stray or the older deletion"
fi

echo ""
echo "Test group 12: a .agents/hooks.json the run wrote reaches the recipe, in either checkout shape (#17432)"
#
# ensure_agents_hooks_json() registers the bridge the hooks walk installs, but
# the registration was on neither staging classifier, so the recipe left out a
# file the run had just written -- and, on a checkout tracking nothing under
# .agents/, Git folded the new directory into one `?? .agents/` entry that
# matched no surface at all, so the run warned about its own output too. An
# exact classifier entry alone cannot cover that second shape: the status
# read has to list the file itself.
AGY_SRC="$WORKDIR/agy-source"
mkdir -p "$AGY_SRC/defaults/hooks"
git -C "$AGY_SRC" init -q -b main
printf '{\n  "version": "9.9.9"\n}\n' > "$AGY_SRC/package.json"
printf '#!/usr/bin/env bash\necho agy guard\n' > "$AGY_SRC/defaults/hooks/guard-agy-bridge.sh"
chmod +x "$AGY_SRC/defaults/hooks/guard-agy-bridge.sh"
git -C "$AGY_SRC" add -A >/dev/null 2>&1
git -C "$AGY_SRC" commit -qm "source" >/dev/null 2>&1

# agy_consumer <name> -> a consumer repo (no bridge installed yet; one hook of
# its own so the hooks walk has a .loom/hooks/ to install into) whose base
# commit is left for the caller to finish; sets AGY.
agy_consumer() {
    AGY="$WORKDIR/$1"
    mkdir -p "$AGY/.loom/hooks"
    git -C "$AGY" init -q -b main
    printf '#!/usr/bin/env bash\necho mine\n' > "$AGY/.loom/hooks/mine.sh"
    printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
        > "$AGY/.loom/install-metadata.json"
}
agy_commit() {
    git -C "$AGY" add -A >/dev/null 2>&1
    git -C "$AGY" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
}
# agy_run -> resync AGY from AGY_SRC into a staging worktree at
# $AGY-staging; sets AGY_OUT, AGY_RC and AGY_RECIPE.
agy_run() {
    AGY_OUT="$(cd "$AGY" && bash "$SCRIPT" --source "$AGY_SRC" --output "$AGY-staging" 2>&1)"
    AGY_RC=$?
    AGY_RECIPE="$(grep -E '^ *git --literal-pathspecs add -- ' <<<"$AGY_OUT" | head -1)"
}
# agy_check <label> <status-letter> -- the recipe names the registration and
# nothing wider, the run did not report it as outside the surfaces, and doing
# exactly what the run printed stages it (git status letter <status-letter>)
# and leaves none of the run's output unstaged.
agy_check() {
    local label="$1" code="$2" staged left
    if [[ $AGY_RC -eq 0 ]]; then
        pass "(#17432) $label: the run succeeds"
    else
        fail "(#17432) $label: the run failed (rc=$AGY_RC); out=$AGY_OUT"
    fi
    if lists_path "$AGY_RECIPE" .agents/hooks.json && ! lists_path "$AGY_RECIPE" .agents/; then
        pass "(#17432) $label: the recipe stages the exact file .agents/hooks.json"
    else
        fail "(#17432) $label: the recipe does not name .agents/hooks.json exactly (recipe='$AGY_RECIPE')"
    fi
    if ! grep -q "OUTSIDE the resync-managed surfaces" <<<"$AGY_OUT"; then
        pass "(#17432) $label: the registration is not reported as outside the resync-managed surfaces"
    else
        fail "(#17432) $label: the run reported its own registration as outside the resync-managed surfaces; out=$AGY_OUT"
    fi
    if [[ -n "$AGY_RECIPE" ]] && ( cd "$AGY-staging" && eval "$AGY_RECIPE" ); then
        pass "(#17432) $label: the printed recipe applies cleanly in the staging worktree"
    else
        fail "(#17432) $label: the printed recipe could not be applied (recipe='$AGY_RECIPE')"
    fi
    staged="$(git -C "$AGY-staging" diff --cached --name-status | tr '\t' ' ')"
    if grep -qxF -- "$code .agents/hooks.json" <<<"$staged"; then
        pass "(#17432) $label: applying the recipe stages '$code .agents/hooks.json'"
    else
        fail "(#17432) $label: applying the recipe did not stage '$code .agents/hooks.json' (staged='$staged')"
    fi
    if git -C "$AGY-staging" show :.agents/hooks.json 2>/dev/null \
          | jq -e '.["loom-guards"].PreToolUse[0].hooks[0].command == "../.loom/hooks/guard-agy-bridge.sh"' >/dev/null 2>&1; then
        pass "(#17432) $label: the staged registration wires the bridge"
    else
        fail "(#17432) $label: the staged registration does not wire the bridge"
    fi
    left="$(git -C "$AGY-staging" status --porcelain | grep -vE '^[AMDR]  ' || true)"
    if [[ -z "$left" ]]; then
        pass "(#17432) $label: nothing the run wrote is left unstaged after applying the recipe"
    else
        fail "(#17432) $label: the recipe left resync output unstaged (left='$left')"
    fi
}

echo "--- 12a: first creation, with a file already tracked under .agents/"
agy_consumer agy-tracked-sibling
mkdir -p "$AGY/.agents"
printf 'team notes\n' > "$AGY/.agents/notes.md"
agy_commit
agy_run
if grep -qF "created   .agents/hooks.json" <<<"$AGY_OUT" && [[ -f "$AGY-staging/.agents/hooks.json" ]]; then
    pass "(#17432) 12a: the run created the registration in the staging worktree"
else
    fail "(#17432) 12a: the run did not create the registration; out=$AGY_OUT"
fi
if [[ "$(git -C "$AGY-staging" status --porcelain -- .agents)" == $'?? .agents/hooks.json' ]]; then
    pass "(#17432) 12a: Git reports the new registration as its own status entry"
else
    fail "(#17432) 12a: unexpected status under .agents/ (status=$(git -C "$AGY-staging" status --porcelain -- .agents))"
fi
agy_check "12a" A
drop_staging_of "$AGY" "$AGY-staging"

echo "--- 12b: first creation, with nothing tracked under .agents/"
agy_consumer agy-nothing-tracked
agy_commit
agy_run
if [[ -z "$(git -C "$AGY" ls-tree -r --name-only HEAD -- .agents)" ]]; then
    pass "(#17432) 12b: fixture precondition: the base commit tracks nothing under .agents/"
else
    fail "(#17432) 12b: fixture precondition unmet: the base commit already tracks a path under .agents/"
fi
if grep -qF "created   .agents/hooks.json" <<<"$AGY_OUT" && [[ -f "$AGY-staging/.agents/hooks.json" ]]; then
    pass "(#17432) 12b: the run created the registration in a staging worktree that had no .agents/"
else
    fail "(#17432) 12b: the run did not create the registration; out=$AGY_OUT"
fi
agy_check "12b" A
drop_staging_of "$AGY" "$AGY-staging"

echo "--- 12c: a tracked registration the run updates"
agy_consumer agy-updated
mkdir -p "$AGY/.agents"
cat > "$AGY/.agents/hooks.json" <<'JSON'
{
  "repo-skills-handoff": {
    "Stop": [{"type": "command", "command": "./handoff.sh"}]
  }
}
JSON
agy_commit
agy_run
if grep -qF "updated   .agents/hooks.json" <<<"$AGY_OUT"; then
    pass "(#17432) 12c: the run updated the tracked registration"
else
    fail "(#17432) 12c: the run did not report updating the tracked registration; out=$AGY_OUT"
fi
agy_check "12c" M
if git -C "$AGY-staging" show :.agents/hooks.json 2>/dev/null \
      | jq -e '.["repo-skills-handoff"].Stop[0].command == "./handoff.sh"' >/dev/null 2>&1; then
    pass "(#17432) 12c: the staged registration keeps the repo's own bundle beside loom-guards"
else
    fail "(#17432) 12c: the staged registration lost the repo's own bundle"
fi
drop_staging_of "$AGY" "$AGY-staging"

echo "--- 12d: consumer notes under the skills tree are foreign dirt even on first install"
SKILL=.agents/skills/loom-fixture/SKILL.md
NOTES=.agents/skills/team/notes.md
REFERENCES=${SKILL%/*}/references
REPORT="$REFERENCES/report[1].md"
ESCAPED="$REFERENCES/"'guide\notes.md'
mkdir -p "$AGY_SRC/defaults/$REFERENCES"
printf 'shipped reference\n' > "$AGY_SRC/defaults/$REPORT"
printf 'shipped guide\n' > "$AGY_SRC/defaults/$ESCAPED"
printf '%s\n' '<!-- loom-managed-skill -->' 'shipped skill' > "$AGY_SRC/defaults/$SKILL"
git --literal-pathspecs -C "$AGY_SRC" add -- "defaults/$SKILL" "defaults/$REPORT" "defaults/$ESCAPED"
git -C "$AGY_SRC" commit -qm "ship a generated skill"
agy_consumer agy-with-foreign-skill
agy_commit
cat > "$AGY/.git/hooks/post-checkout" <<'HOOK'
#!/usr/bin/env bash
mkdir -p .agents/skills/team .agents/skills/loom-fixture/references
printf 'consumer notes\n' > .agents/skills/team/notes.md
printf 'consumer report\n' > .agents/skills/loom-fixture/references/report1.md
HOOK
chmod +x "$AGY/.git/hooks/post-checkout"
git -C "$AGY" config core.hooksPath "$AGY/.git/hooks"
agy_run
if [[ $AGY_RC -eq 0 && "$AGY_OUT" == *"OUTSIDE the resync-managed surfaces"* ]] \
    && lists_path "$AGY_RECIPE" .agents/hooks.json && lists_path "$AGY_RECIPE" "$SKILL" \
    && lists_path "$AGY_RECIPE" .gitattributes \
    && ! lists_path "$AGY_RECIPE" "$NOTES"; then
    pass "the staging recipe includes the generated registration and skill and warns about the notes"
else
    fail "the generated files or consumer notes were classified incorrectly (rc=$AGY_RC, out=$AGY_OUT)"
fi
if [[ -n "$AGY_RECIPE" ]] && (cd "$AGY-staging" && eval "$AGY_RECIPE") \
    && cmp -s <(git -C "$AGY-staging" diff --cached --name-only -z -- .agents) \
              <(printf '%s\0' .agents/hooks.json "$SKILL" "$ESCAPED" "$REPORT") \
    && [[ "$(git -C "$AGY-staging" status --porcelain -uall -- "$NOTES")" == "?? $NOTES" \
        && "$(git -C "$AGY-staging" status --porcelain -- "$REFERENCES/report1.md")" == "?? $REFERENCES/report1.md" ]]; then
    pass "the recipe stages the literal report[1].md and leaves both consumer files untracked"
else
    fail "applying the recipe did not stage exactly the shipped files under .agents"
fi
drop_staging_of "$AGY" "$AGY-staging"

echo "--- 12e: pre-existing consumer notes suppress the direct resync landing hint"
agy_consumer agy-direct-with-notes
cp -R "$AGY_SRC/defaults" "$AGY/defaults"
cp "$AGY_SRC/package.json" "$AGY/package.json"
agy_commit
mkdir -p "$(dirname "$AGY/$NOTES")"
printf 'pre-existing consumer notes\n' > "$AGY/$NOTES"
AGY_OUT="$(cd "$AGY" && LOOM_RESYNC_SKIP_USER_SCOPE=1 bash "$SCRIPT" 2>&1)"
AGY_RC=$?
if [[ $AGY_RC -eq 0 && -f "$AGY/.agents/hooks.json" && -f "$AGY/$SKILL" \
    && "$AGY_OUT" != *"tree is dirty with only resync output"* \
    && "$(git -C "$AGY" status --porcelain -uall -- "$NOTES")" == "?? $NOTES" ]]; then
    pass "direct resync writes both generated files and leaves the notes outside its landing advice"
else
    fail "direct resync treated consumer notes as output (rc=$AGY_RC, out=$AGY_OUT)"
fi

echo "--- 12f: pinned files created by a checkout hook stay outside the recipe"
agy_consumer agy-pinned
AGENT=.claude/agents/loom-judge.md
LABELS=.github/labels.yml
mkdir -p "$AGY_SRC/defaults/.claude/agents" "$AGY_SRC/defaults/.github"
printf 'shipped agent\n' > "$AGY_SRC/defaults/$AGENT"
printf '# BEGIN LOOM LABELS\n[]\n# END LOOM LABELS\n' > "$AGY_SRC/defaults/$LABELS"
git -C "$AGY_SRC" add -- "defaults/$AGENT" "defaults/$LABELS"
git -C "$AGY_SRC" commit -qm "ship an agent and managed labels"
printf 'agents/loom-judge.md\n.github/labels.yml\n' > "$AGY/.loom/resync-ignore"
agy_commit
cat > "$AGY/.git/hooks/post-checkout" <<'HOOK'
#!/usr/bin/env bash
mkdir -p .claude/agents .github
printf 'consumer agent\n' > .claude/agents/loom-judge.md
printf 'consumer labels\n' > .github/labels.yml
HOOK
chmod +x "$AGY/.git/hooks/post-checkout"
git -C "$AGY" config core.hooksPath "$AGY/.git/hooks"
agy_run
if [[ $AGY_RC -eq 0 && "$AGY_OUT" == *"skipped   agents/loom-judge.md (pinned"* \
    && "$AGY_OUT" == *"skipped   .github/labels.yml (pinned"* \
    && "$AGY_OUT" == *"OUTSIDE the resync-managed surfaces"* ]] \
    && lists_path "$AGY_RECIPE" .agents/hooks.json \
    && (cd "$AGY-staging" && eval "$AGY_RECIPE") \
    && [[ "$(git -C "$AGY-staging" status --porcelain -uall -- "$AGENT" "$LABELS")" == "?? $AGENT"$'\n'"?? $LABELS" ]]; then
    pass "applying the recipe stages the wiring and leaves both skipped consumer files untracked"
else
    fail "the recipe misclassified pinned checkout-hook files (rc=$AGY_RC, out=$AGY_OUT)"
fi
drop_staging_of "$AGY" "$AGY-staging"

# Direct resync has no new checkout. Exercise the writer's pin decisions
# there too, including the installed spelling of a tree-walk pin.
agy_consumer agy-direct-pinned
cp -R "$AGY_SRC/defaults" "$AGY/defaults"
cp "$AGY_SRC/package.json" "$AGY/package.json"
mkdir -p "$AGY/.claude/agents" "$AGY/.github"
printf './.claude/agents/loom-judge.md\n.github/labels.yml\n' > "$AGY/.loom/resync-ignore"
cp "$AGY/defaults/$AGENT" "$AGY/$AGENT"
cp "$AGY/defaults/$LABELS" "$AGY/$LABELS"
agy_commit
printf 'local agent\n' > "$AGY/$AGENT"
printf 'local labels\n' > "$AGY/$LABELS"
AGY_OUT="$(cd "$AGY" && LOOM_RESYNC_SKIP_USER_SCOPE=1 bash "$SCRIPT" 2>&1)"
AGY_RC=$?
if [[ $AGY_RC -eq 0 && -f "$AGY/.agents/hooks.json" \
    && "$AGY_OUT" == *"skipped   agents/loom-judge.md (pinned"* \
    && "$AGY_OUT" == *"skipped   .github/labels.yml (pinned"* \
    && "$AGY_OUT" != *"tree is dirty with only resync output"* \
    && "$(cat "$AGY/$AGENT")" == 'local agent' && "$(cat "$AGY/$LABELS")" == 'local labels' ]]; then
    pass "direct resync preserves pinned tracked edits and omits its landing hint"
else
    fail "the direct resync treated skipped edits as its output (rc=$AGY_RC, out=$AGY_OUT)"
fi

echo "--- 12g: pre-existing staged changes suppress the complete commit recipe"
agy_consumer agy-existing-index
cp -R "$AGY_SRC/defaults" "$AGY/defaults"
cp "$AGY_SRC/package.json" "$AGY/package.json"
mkdir -p "$AGY/${SKILL%/*}"
printf '%s\n' '<!-- loom-managed-skill -->' 'old installed skill' > "$AGY/$SKILL"
agy_commit
cat > "$AGY/.git/hooks/post-checkout" <<'HOOK'
#!/usr/bin/env bash
set -eu
printf 'consumer note\n' > .agents/notes.md
printf '%s\n' '<!-- loom-managed-skill -->' 'staged intermediate' > .agents/skills/loom-fixture/SKILL.md
git add -- .agents/notes.md .agents/skills/loom-fixture/SKILL.md
git write-tree > "$FIXTURE_INDEX_TREE"
HOOK
chmod +x "$AGY/.git/hooks/post-checkout"
git -C "$AGY" config core.hooksPath "$AGY/.git/hooks"
AGY_OUT="$(cd "$AGY" && FIXTURE_INDEX_TREE="$WORKDIR/index-tree" bash "$SCRIPT" --force --output "$AGY-staging" 2>&1)"
AGY_RC=$?
if [[ $AGY_RC -eq 0 && "$AGY_OUT" == *"Commit recipe withheld"* && "$AGY_OUT" == *"diff --cached"* \
    && "$AGY_OUT" != *'git commit -m'* && "$AGY_OUT" != *'git --literal-pathspecs add --'* && "$AGY_OUT" != *'git push -u'* \
    && "$(git -C "$AGY-staging" write-tree)" == "$(cat "$WORKDIR/index-tree")" \
    && "$(git -C "$AGY-staging" show :.agents/notes.md)" == 'consumer note' \
    && "$(git -C "$AGY-staging" show ":$SKILL")" == *'staged intermediate' ]] \
    && cmp -s "$AGY-staging/$SKILL" "$AGY/defaults/$SKILL"; then
    pass "the operator can inspect the original index and the resynced working copy separately"
else
    fail "resync changed the existing index or offered to commit it (rc=$AGY_RC, out=$AGY_OUT)"
fi
drop_staging_of "$AGY" "$AGY-staging"

echo "--- 12h: the printed commit excludes cache dirt and subsequent branch checkout hook changes"
agy_consumer agy-cache
agy_commit
cat > "$AGY/.git/hooks/post-checkout" <<'HOOK'
#!/usr/bin/env bash
set -eu
if [[ "$1" =~ ^0+$ ]]; then
    mkdir -p cache
    for ((n=0; n<4000; n++)); do : > "cache/file$n"; done
else
    printf 'staged by branch checkout\n' > branch-note
    git add -- branch-note
fi
HOOK
chmod +x "$AGY/.git/hooks/post-checkout"
git -C "$AGY" config core.hooksPath "$AGY/.git/hooks"
agy_run
recipe="$(sed -n '/^    git /p' <<< "$AGY_OUT" | sed '/git push /d; /worktree remove /d')"
if [[ $AGY_RC -eq 0 && "$AGY_OUT" == *"OUTSIDE the resync-managed surfaces"* \
    && -f "$AGY-staging/cache/file3999" && -n "$AGY_RECIPE" ]] \
    && (cd "$AGY-staging" && bash -e -c "$recipe" > "$WORKDIR/cache-recipe.log" 2>&1) \
    && cmp -s <(git -C "$AGY-staging" show "HEAD:$SKILL") "$AGY_SRC/defaults/$SKILL" \
    && [[ -z "$(git -C "$AGY-staging" ls-tree -r HEAD -- cache branch-note)" \
        && "$(git -C "$AGY-staging" diff --cached --name-only)" == branch-note ]]; then
    pass "following the recipe commits the release, excludes all cache files and preserves the later staged note"
else
    fail "the full recipe committed unrelated changes or missed the release (rc=$AGY_RC, out=$AGY_OUT)"
fi
drop_staging_of "$AGY" "$AGY-staging"

echo ""
echo "Test group 13: a .loom/AGENTS.md the run backfilled reaches the recipe; a tracked copy and a neighbour's files stay out (#17435)"
#
# create_loom_agents_md_if_missing() (#13576) copies the guide into an
# install that never had one, but the path was on neither staging
# classifier: the recipe left out a file the run had just written, and the
# run reported it as outside the resync-managed surfaces. The guide is
# Loom-owned and byte-identical to the source template, so the recipe stages
# its exact path. A copy the repo already tracks may have local edits.
mkdir -p "$AGY_SRC/defaults/.loom"
printf '# Loom guide\nSynthetic template.\n' > "$AGY_SRC/defaults/.loom/AGENTS.md"
GUIDE=.loom/AGENTS.md
NEIGHBOR=.loom/AGENTS.local.md

# amd_consumer <name> -> a consumer with a root AGENTS.md (the backfill's
# precondition) and no .loom/AGENTS.md; sets AGY.
amd_consumer() {
    agy_consumer "$1"
    printf '# Agents\nSee .loom/AGENTS.md\n' > "$AGY/AGENTS.md"
}
# amd_unstaged <staging-dir> -- the entries a staging worktree still holds
# after its recipe was applied, other than what the recipe staged.
amd_unstaged() { git -C "$1" status --porcelain | grep -vE '^[AMDR]  ' || true; }

echo "--- 13a: the backfilled guide reaches the recipe, byte for byte"
amd_consumer amd-absent
agy_commit
agy_run
if [[ $AGY_RC -eq 0 ]] && grep -qF "created   $GUIDE" <<<"$AGY_OUT" && [[ -f "$AGY-staging/$GUIDE" ]]; then
    pass "(#17435) 13a: the run backfilled the guide in the staging worktree"
else
    fail "(#17435) 13a: the run did not backfill the guide (rc=$AGY_RC); out=$AGY_OUT"
fi
if [[ "$(git -C "$AGY-staging" status --porcelain -- "$GUIDE")" == "?? $GUIDE" ]]; then
    pass "(#17435) 13a: Git reports the new guide as its own status entry"
else
    fail "(#17435) 13a: unexpected status at the guide (status=$(git -C "$AGY-staging" status --porcelain -- "$GUIDE"))"
fi
if lists_path "$AGY_RECIPE" "$GUIDE" && ! lists_path "$AGY_RECIPE" .loom/; then
    pass "(#17435) 13a: the recipe stages the exact path .loom/AGENTS.md"
else
    fail "(#17435) 13a: the recipe does not name .loom/AGENTS.md exactly (recipe='$AGY_RECIPE')"
fi
if ! grep -q "OUTSIDE the resync-managed surfaces" <<<"$AGY_OUT"; then
    pass "(#17435) 13a: the guide is not reported as outside the resync-managed surfaces"
else
    fail "(#17435) 13a: the run reported its own guide as outside the resync-managed surfaces; out=$AGY_OUT"
fi
if [[ -n "$AGY_RECIPE" ]] && ( cd "$AGY-staging" && eval "$AGY_RECIPE" ); then
    pass "(#17435) 13a: the printed recipe applies cleanly in the staging worktree"
else
    fail "(#17435) 13a: the printed recipe could not be applied (recipe='$AGY_RECIPE')"
fi
if grep -qxF "A $GUIDE" <<<"$(git -C "$AGY-staging" diff --cached --name-status | tr '\t' ' ')"; then
    pass "(#17435) 13a: applying the recipe stages 'A .loom/AGENTS.md'"
else
    fail "(#17435) 13a: applying the recipe did not stage the guide (staged='$(git -C "$AGY-staging" diff --cached --name-status | tr '\t' ' ')')"
fi
if cmp -s <(git -C "$AGY-staging" show ":$GUIDE") "$AGY_SRC/defaults/$GUIDE"; then
    pass "(#17435) 13a: the staged guide is byte-identical to the source template"
else
    fail "(#17435) 13a: the staged guide differs from the source template"
fi
left="$(amd_unstaged "$AGY-staging")"
if [[ -z "$left" ]]; then
    pass "(#17435) 13a: nothing the run wrote is left unstaged after applying the recipe"
else
    fail "(#17435) 13a: the recipe left resync output unstaged (left='$left')"
fi
if [[ ! -e "$AGY/$GUIDE" ]]; then
    pass "(#6106) 13a: --output left the consumer's own checkout without the guide"
else
    fail "(#6106) 13a: --output wrote the guide into the consumer's own checkout"
fi
drop_staging_of "$AGY" "$AGY-staging"

echo "--- 13b: a tracked guide is preserved, and the recipe names none of it"
amd_consumer amd-tracked
printf 'TEAM GUIDE\n' > "$AGY/$GUIDE"
agy_commit
agy_run
if [[ "$(cat "$AGY-staging/$GUIDE")" == "TEAM GUIDE" ]] && ! grep -qE "(created|updated) +$GUIDE" <<<"$AGY_OUT"; then
    pass "(#13576) 13b: the run left the tracked guide byte-unchanged"
else
    fail "(#13576) 13b: the run touched the tracked guide; out=$AGY_OUT"
fi
if [[ -z "$(git -C "$AGY-staging" status --porcelain -- "$GUIDE")" ]]; then
    pass "(#13576) 13b: Git reports no change at the tracked guide"
else
    fail "(#13576) 13b: the tracked guide is dirty (status=$(git -C "$AGY-staging" status --porcelain -- "$GUIDE"))"
fi
if ! lists_path "$AGY_RECIPE" "$GUIDE"; then
    pass "(#17435) 13b: the recipe names no path the run did not touch"
else
    fail "(#17435) 13b: the recipe names the untouched tracked guide (recipe='$AGY_RECIPE')"
fi
if ! grep -q "OUTSIDE the resync-managed surfaces" <<<"$AGY_OUT"; then
    pass "(#17435) 13b: a run beside a tracked guide emits no outside-surfaces warning"
else
    fail "(#17435) 13b: the run reported something as outside the resync-managed surfaces; out=$AGY_OUT"
fi
if [[ -n "$AGY_RECIPE" ]] && ( cd "$AGY-staging" && eval "$AGY_RECIPE" ) \
    && [[ -z "$(amd_unstaged "$AGY-staging")" ]] \
    && git -C "$AGY-staging" diff --cached --quiet -- "$GUIDE" \
    && [[ "$(cat "$AGY-staging/$GUIDE")" == "TEAM GUIDE" ]]; then
    pass "(#17435) 13b: applying the recipe stages the run's other output and leaves the tracked guide alone"
else
    fail "(#17435) 13b: applying the recipe touched the tracked guide (left='$(amd_unstaged "$AGY-staging")')"
fi
drop_staging_of "$AGY" "$AGY-staging"

echo "--- 13b2: a root AGENTS.md only in the caller's checkout does not backfill the target tree (#17440)"
agy_consumer amd-caller-only
rm -f "$AGY/AGENTS.md"
agy_commit
printf '# Agents\nUntracked in the caller only\n' > "$AGY/AGENTS.md"
agy_run
if [[ $AGY_RC -eq 0 && ! -e "$AGY-staging/$GUIDE" && "$AGY_RECIPE" != *"$GUIDE"* ]]; then
    pass "(#17440) 13b2: no guide is created or staged for a target without a root AGENTS.md"
else
    fail "(#17440) 13b2: guide backfilled for the wrong tree (rc=$AGY_RC, recipe='$AGY_RECIPE')"
fi
drop_staging_of "$AGY" "$AGY-staging"

echo "--- 13c: a guide a checkout hook wrote, and a neighbour beside it, stay outside the recipe"
amd_consumer amd-hooked
agy_commit
cat > "$AGY/.git/hooks/post-checkout" <<'HOOK'
#!/usr/bin/env bash
printf 'HOOK GUIDE\n' > .loom/AGENTS.md
printf 'team notes\n' > .loom/AGENTS.local.md
HOOK
chmod +x "$AGY/.git/hooks/post-checkout"
git -C "$AGY" config core.hooksPath "$AGY/.git/hooks"
agy_run
if [[ $AGY_RC -eq 0 && "$(cat "$AGY-staging/$GUIDE")" == "HOOK GUIDE" ]]; then
    pass "(#17435) 13c: the run left the checkout hook's guide as written"
else
    fail "(#17435) 13c: the run did not leave the hook's guide alone (rc=$AGY_RC); out=$AGY_OUT"
fi
if ! lists_path "$AGY_RECIPE" "$GUIDE" && ! lists_path "$AGY_RECIPE" "$NEIGHBOR" \
    && grep -q "OUTSIDE the resync-managed surfaces" <<<"$AGY_OUT"; then
    pass "(#17435) 13c: neither the hook's guide nor its neighbour is in the recipe, and both are reported as outside the surfaces"
else
    fail "(#17435) 13c: the recipe or the warning misclassified the hook's files (recipe='$AGY_RECIPE'); out=$AGY_OUT"
fi
if [[ -n "$AGY_RECIPE" ]] && ( cd "$AGY-staging" && eval "$AGY_RECIPE" ) \
    && [[ "$(git -C "$AGY-staging" status --porcelain -- "$GUIDE" "$NEIGHBOR")" == "?? $NEIGHBOR"$'\n'"?? $GUIDE" ]]; then
    pass "(#17435) 13c: applying the recipe stages neither, and both stay untracked"
else
    fail "(#17435) 13c: applying the recipe consumed a file the run did not write (status=$(git -C "$AGY-staging" status --porcelain -- "$GUIDE" "$NEIGHBOR" | tr '\n' ';'))"
fi
drop_staging_of "$AGY" "$AGY-staging"

echo "--- 13d: the direct-run landing hint names the backfilled guide, and a neighbour's dirt withholds it"
# A direct run has no fresh checkout to inventory, so a neighbour the repo
# already held reaches the classifier itself: an exact entry for the guide
# must not admit the paths beside it. Each consumer gets one run -- dirt an
# earlier run left (an unchanged .agents/hooks.json) is not this run's output
# and would withhold the hint on its own.
amd_consumer amd-direct
cp -R "$AGY_SRC/defaults" "$AGY/defaults"
cp "$AGY_SRC/package.json" "$AGY/package.json"
agy_commit
AGY_OUT="$(cd "$AGY" && LOOM_RESYNC_SKIP_USER_SCOPE=1 bash "$SCRIPT" 2>&1)"
AGY_RC=$?
HINT="$(grep -o 'would be: git --literal-pathspecs add -- [^)]*' <<<"$AGY_OUT" | head -1)"
if [[ $AGY_RC -eq 0 && -f "$AGY/$GUIDE" && -n "$HINT" ]] && lists_path "$HINT" "$GUIDE"; then
    pass "(#17435) 13d: the direct-run landing hint names .loom/AGENTS.md"
else
    fail "(#17435) 13d: the direct-run landing hint does not name the backfilled guide (hint='$HINT'); out=$AGY_OUT"
fi
# #17440: the printed command must work for an unstamped install: it names the source.
CMD_LINE="$(sed 's/\x1b\[[0-9;]*m//g' <<<"$AGY_OUT" | grep -o '\./\.loom/scripts/land-resync-commit\.sh.*' | head -1)"
if [[ ! -e "$AGY/.loom/install-metadata.json" && "$CMD_LINE" == *" --source "* ]]; then
    pass "(#17440) 13d: the landing hint names --source for an unstamped install ($CMD_LINE)"
elif [[ -e "$AGY/.loom/install-metadata.json" ]]; then
    pass "(#17440) 13d: stamped install, hint needs no --source"
else
    fail "(#17440) 13d: unstamped install hint lacks --source (cmd='$CMD_LINE')"
fi
amd_consumer amd-direct-notes
cp -R "$AGY_SRC/defaults" "$AGY/defaults"
cp "$AGY_SRC/package.json" "$AGY/package.json"
agy_commit
printf 'team notes\n' > "$AGY/$NEIGHBOR"
AGY_OUT="$(cd "$AGY" && LOOM_RESYNC_SKIP_USER_SCOPE=1 bash "$SCRIPT" 2>&1)"
AGY_RC=$?
if [[ $AGY_RC -eq 0 && -f "$AGY/$GUIDE" && "$AGY_OUT" != *"tree is dirty with only resync output"* ]]; then
    pass "(#17435) 13d: a neighbour's untracked file withholds the landing hint"
else
    fail "(#17435) 13d: the hint was offered beside a neighbour's dirt (rc=$AGY_RC, out=$AGY_OUT)"
fi

echo "--- 13e: a direct resync preserves a dirty tracked guide and withholds the landing hint"
amd_consumer amd-direct-edited
cp -R "$AGY_SRC/defaults" "$AGY/defaults"
cp "$AGY_SRC/package.json" "$AGY/package.json"
printf 'committed guide\n' > "$AGY/$GUIDE"
agy_commit
# Even an operator edit that happens to match the template is not a backfill.
cp "$AGY_SRC/defaults/$GUIDE" "$AGY/$GUIDE"
AGY_OUT="$(cd "$AGY" && LOOM_RESYNC_SKIP_USER_SCOPE=1 bash "$SCRIPT" 2>&1)"
AGY_RC=$?
if [[ $AGY_RC -eq 0 && "$AGY_OUT" != *"tree is dirty with only resync output"* \
    && "$AGY_OUT" != *"./.loom/scripts/land-resync-commit.sh"* ]] \
    && cmp -s "$AGY/$GUIDE" "$AGY_SRC/defaults/$GUIDE" \
    && [[ "$(git -C "$AGY" status --porcelain -- "$GUIDE")" == " M $GUIDE" ]] \
    && git -C "$AGY" diff --cached --quiet; then
    pass "a dirty tracked guide stays unstaged and suppresses the direct-run landing hint"
else
    fail "direct run misclassified an existing guide edit (rc=$AGY_RC, out=$AGY_OUT)"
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
