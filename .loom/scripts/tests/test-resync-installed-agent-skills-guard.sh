#!/usr/bin/env bash
# test-resync-installed-agent-skills-guard.sh - marker-gated .agents/skills/
# resync in resync-installed.sh (#8673)
#
# Split out as its own file rather than grown into test-resync-installed.sh —
# same pattern as test-resync-installed-local-fix-guard.sh.
#
# Covers resync_agent_skills()'s marker gate: a destination
# .agents/skills/loom-<name>/SKILL.md WITHOUT the `<!-- loom-managed-skill -->`
# marker (consumer-authored, or a marker deliberately stripped to detach a
# file from generation) must be left alone and reported as skipped, never
# silently overwritten — the install-time counterpart of
# loom-daemon/src/init/scaffolding.rs's install_agent_skills(). A file that
# DOES carry the marker resyncs normally (ordinary sync_one() rules apply,
# including backfilling the whole surface when the destination directory does
# not exist yet at all — the same "unconditional" posture .loom/runtimes/ has,
# #4688).
#
# Group 6 adds #17583: the walk covers what Git TRACKS under
# defaults/.agents/skills/ in a Git-backed source, so a locally ignored or
# untracked file stays in the checkout — proven through the self-resync rung
# with every behavior above re-checked on that dirty source in the same run.
# (The explicit `--source` form is covered by
# test-resync-installed-source.sh.)
#
# Groups 8 and 9 add #17871: a `references/` page retires on its own while its
# skill stays shipped -- the marker proves it Loom's and nothing is shipped at
# its path, the same proofs that retire a SKILL.md -- while a page without the
# marker, a pinned page and a symlink beside it are the consumer's. And the
# command file plus the page generated from it leave one installed repo in one
# resync, the command through defaults/.loom-retired.list.
#
# Group 10 adds #17962: the marker proves Loom's only where the generator
# writes it -- a whole line on line 1 of a page, and right after the closed
# frontmatter of a SKILL.md. A note that merely quotes it, in a fence or
# mid-line, tracked or not, is the consumer's and survives; a CRLF copy of a
# genuine generated file still retires. Every fixture SKILL.md below has the
# generator's real shape (marked_skill) for that reason.
#
# Usage:
#   ./.loom/scripts/tests/test-resync-installed-agent-skills-guard.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPERS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPT="$HELPERS_DIR/resync-installed.sh"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resync-agentskills.XXXXXX")"
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT

export GIT_AUTHOR_NAME="test" GIT_AUTHOR_EMAIL="test@example.com"
export GIT_COMMITTER_NAME="test" GIT_COMMITTER_EMAIL="test@example.com"

MARK="<!-- loom-managed-skill -->"

# marked_skill <name> [body] -- a SKILL.md in the generator's shape: a closed
# frontmatter, then the marker as the next whole line.
marked_skill() {
    printf '%s\n' "---" "name: loom-$1" 'description: "fixture"' "---" "$MARK" "${2:-skill}"
}

# --- fixture builder (trimmed copy of test-resync-installed.sh's) -----------
make_fixture() {
    local repo="$WORKDIR/repo"
    rm -rf "$repo"
    mkdir -p "$repo/defaults/hooks" "$repo/defaults/scripts/lib" \
             "$repo/.loom/hooks" "$repo/.loom/scripts/lib" \
             "$repo/defaults/.agents/skills/loom-foo"
    git -C "$repo" init -q

    printf 'A\n' > "$repo/defaults/hooks/guard.sh"
    printf 'S\n' > "$repo/defaults/scripts/foo.sh"
    printf 'L\n' > "$repo/defaults/scripts/lib/bar.sh"
    chmod +x "$repo/defaults/hooks/guard.sh" "$repo/defaults/scripts/foo.sh" \
             "$repo/defaults/scripts/lib/bar.sh"

    printf '%s\n' "---" "name: loom-foo" 'description: "Foo"' "---" \
        "<!-- loom-managed-skill -->" "<!-- GENERATED FILE -->" "" "# Foo" "" "Body." \
        > "$repo/defaults/.agents/skills/loom-foo/SKILL.md"

    printf '{\n  "version": "9.9.9"\n}\n' > "$repo/package.json"
    printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "loom_source": "%s",\n  "installed_files": []\n}\n' \
        "$repo" > "$repo/.loom/install-metadata.json"

    git -C "$repo" add -A >/dev/null 2>&1
    git -C "$repo" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1

    echo "$repo"
}

# --- group 1: no destination at all -> backfilled (unconditional, like .loom/runtimes/) ---
echo "Test group 1: .agents/skills/ is backfilled when the destination does not exist yet (#8673)"
REPO="$(make_fixture)"
OUT="$(cd "$REPO" && bash "$SCRIPT" 2>&1)"
if [[ -f "$REPO/.agents/skills/loom-foo/SKILL.md" ]] && \
   diff -q "$REPO/defaults/.agents/skills/loom-foo/SKILL.md" "$REPO/.agents/skills/loom-foo/SKILL.md" >/dev/null 2>&1; then
    pass "(#8673) a missing .agents/skills/ tree is created from defaults/"
else
    fail "(#8673) .agents/skills/loom-foo/SKILL.md was not backfilled; out=$OUT"
fi

# --- group 2: destination carries the marker and differs -> updated normally ---
echo "Test group 2: a marker-carrying installed SKILL.md that has drifted is updated (#8673)"
REPO2="$(make_fixture)"
mkdir -p "$REPO2/.agents/skills/loom-foo"
printf '%s\n' "---" "name: loom-foo" 'description: "Foo"' "---" \
    "<!-- loom-managed-skill -->" "<!-- STALE -->" > "$REPO2/.agents/skills/loom-foo/SKILL.md"
OUT="$(cd "$REPO2" && bash "$SCRIPT" 2>&1)"
if diff -q "$REPO2/defaults/.agents/skills/loom-foo/SKILL.md" "$REPO2/.agents/skills/loom-foo/SKILL.md" >/dev/null 2>&1; then
    pass "(#8673) a stale marker-carrying installed SKILL.md is refreshed from defaults/"
else
    fail "(#8673) a stale marker-carrying installed SKILL.md was not refreshed; out=$OUT"
fi

# --- group 3: destination has NO marker -> left alone, reported as skipped ---
echo "Test group 3: an installed SKILL.md with no ownership marker is never overwritten (#8673)"
REPO3="$(make_fixture)"
mkdir -p "$REPO3/.agents/skills/loom-foo"
printf 'Hand-authored content — not Loom-generated.\n' > "$REPO3/.agents/skills/loom-foo/SKILL.md"
OUT="$(cd "$REPO3" && bash "$SCRIPT" 2>&1)"
if [[ "$(cat "$REPO3/.agents/skills/loom-foo/SKILL.md")" == "Hand-authored content — not Loom-generated." ]]; then
    pass "(#8673) a marker-less installed SKILL.md is left byte-for-byte untouched"
else
    fail "(#8673) a marker-less installed SKILL.md was overwritten; out=$OUT"
fi
if grep -q "skipped" <<<"$OUT" && grep -q "loom-managed-skill" <<<"$OUT"; then
    pass "(#8673) the skip is reported and names the marker"
else
    fail "(#8673) the skip was not reported with the marker name; out=$OUT"
fi

# --- group 4: retired generated skills are removed, ownership-gated (#12507) ---
echo "Test group 4: retired marker-carrying skills are removed; everything else is kept (#12507)"
REPO4="$(make_fixture)"
S4="$REPO4/.agents/skills"
mkdir -p "$S4/loom-foo" "$S4/loom-retired" "$S4/loom-detached" "$S4/loom-pinned" \
         "$S4/loom-extra" "$WORKDIR/ext-target" "$S4/custom"
cp "$REPO4/defaults/.agents/skills/loom-foo/SKILL.md" "$S4/loom-foo/SKILL.md"
marked_skill retired > "$S4/loom-retired/SKILL.md"
printf 'mine\n' > "$S4/loom-detached/SKILL.md"
marked_skill pinned > "$S4/loom-pinned/SKILL.md"
marked_skill extra > "$S4/loom-extra/SKILL.md"
printf 'notes\n' > "$S4/loom-extra/NOTES.md"
marked_skill custom > "$S4/custom/SKILL.md"
ln -s "$WORKDIR/ext-target" "$S4/loom-linkdir"
marked_skill linkdir > "$WORKDIR/ext-target/SKILL.md"
mkdir -p "$S4/loom-linkfile"
ln -s "$S4/loom-retired/SKILL.md" "$S4/loom-linkfile/SKILL.md"
printf 'agents-skills/loom-pinned/SKILL.md\n' > "$REPO4/.loom/resync-ignore"
git -C "$REPO4" add -A >/dev/null 2>&1; git -C "$REPO4" commit -qm fixture >/dev/null 2>&1

OUT="$(cd "$REPO4" && bash "$SCRIPT" --dry-run 2>&1)"
if [[ -f "$S4/loom-retired/SKILL.md" ]] && grep -q "would remove.*loom-retired" <<<"$OUT"; then
    pass "(#12507) --dry-run reports the retired skill and changes nothing"
else
    fail "(#12507) --dry-run behaved wrongly; out=$OUT"
fi

OUT="$(cd "$REPO4" && bash "$SCRIPT" 2>&1)"
if [[ ! -e "$S4/loom-retired" ]]; then
    pass "(#12507) retired marker-carrying skill and its now-empty dir are removed"
else
    fail "(#12507) retired skill not removed; out=$OUT"
fi
if [[ -f "$S4/loom-foo/SKILL.md" && -f "$S4/loom-detached/SKILL.md" && -f "$S4/loom-pinned/SKILL.md" \
   && -f "$S4/custom/SKILL.md" && -L "$S4/loom-linkdir" && -f "$WORKDIR/ext-target/SKILL.md" \
   && -L "$S4/loom-linkfile/SKILL.md" ]]; then
    pass "(#12507) current, detached, pinned, non-loom-, and symlinked skills are preserved"
else
    fail "(#12507) a preserved skill was removed; out=$OUT"
fi
if [[ ! -e "$S4/loom-extra/SKILL.md" && -f "$S4/loom-extra/NOTES.md" ]]; then
    pass "(#12507) a retired dir with extra files keeps the extra file (no rm -r)"
else
    fail "(#12507) retired dir with extra file handled wrongly; out=$OUT"
fi
OUT2="$(cd "$REPO4" && bash "$SCRIPT" 2>&1)"
if ! grep -q "retired generated skill" <<<"$OUT2" || ! grep -E "^ +removed .*loom-retired" <<<"$OUT2" >/dev/null; then
    pass "(#12507) a second resync does not remove anything again"
else
    fail "(#12507) second resync not idempotent; out=$OUT2"
fi

# invalid source: empty skills dir must not wipe installed skills
REPO5="$(make_fixture)"
mkdir -p "$REPO5/.agents/skills/loom-old"
marked_skill old > "$REPO5/.agents/skills/loom-old/SKILL.md"
rm -rf "$REPO5/defaults/.agents/skills/loom-foo"
git -C "$REPO5" add -A >/dev/null 2>&1; git -C "$REPO5" commit -qm fixture >/dev/null 2>&1
OUT="$(cd "$REPO5" && bash "$SCRIPT" 2>&1)"
if [[ -f "$REPO5/.agents/skills/loom-old/SKILL.md" ]]; then
    pass "(#12507) an empty source skill set never triggers removal"
else
    fail "(#12507) skills removed against an empty source; out=$OUT"
fi

# --- group 6: only Git-tracked skill files leave a dirty source checkout (#17583) ---
# Same shape as the 2AMLogic/2am report, on the self-resync rung: the checkout
# carries an IGNORED file under the retired repo/references/ layout and an
# UNTRACKED one beside a tracked reference inside a shipped skill.
echo "Test group 6: a dirty Git source ships only the skill files Git tracks (#17583)"
REPO6="$(make_fixture)"
mkdir -p "$REPO6/defaults/.agents/skills/loom-foo/references" "$REPO6/defaults/.agents/skills/repo/references"
printf 'shipped reference\n' > "$REPO6/defaults/.agents/skills/loom-foo/references/shipped.md"
git -C "$REPO6" add -A >/dev/null 2>&1
git -C "$REPO6" commit -qm "ship a reference" >/dev/null 2>&1
printf 'defaults/.agents/skills/repo/\n' > "$REPO6/.gitignore"
printf 'ignored\n' > "$REPO6/defaults/.agents/skills/repo/references/ignored.md"
printf 'untracked\n' > "$REPO6/defaults/.agents/skills/loom-foo/references/untracked.md"
# Installed state: a stale skill to refresh, a retired one to remove, and a
# reference the consumer owns at a path of its own. Only these are committed:
# `add -A` would track the untracked source file and void the fixture.
mkdir -p "$REPO6/.agents/skills/loom-foo" "$REPO6/.agents/skills/loom-retired" \
         "$REPO6/.agents/skills/repo/references"
# Stale: a prefix of the release's own file, so no line of it is a local fix.
head -n 6 "$REPO6/defaults/.agents/skills/loom-foo/SKILL.md" > "$REPO6/.agents/skills/loom-foo/SKILL.md"
marked_skill retired > "$REPO6/.agents/skills/loom-retired/SKILL.md"
printf 'consumer-owned\n' > "$REPO6/.agents/skills/repo/references/mine.md"
git -C "$REPO6" add -- .agents .gitignore >/dev/null 2>&1
git -C "$REPO6" commit -qm fixture >/dev/null 2>&1
DIRTY_STATUS="$(git -C "$REPO6" status --porcelain --ignored -uall -- defaults/.agents/skills)"
if grep -q '^!! defaults/.agents/skills/repo/references/ignored.md$' <<<"$DIRTY_STATUS" \
    && grep -q '^?? defaults/.agents/skills/loom-foo/references/untracked.md$' <<<"$DIRTY_STATUS"; then
    pass "(#17583) fixture precondition: one source reference is ignored, one untracked"
else
    fail "(#17583) fixture precondition unmet; status=$DIRTY_STATUS"
fi
OUT="$(cd "$REPO6" && bash "$SCRIPT" 2>&1)"
S6="$REPO6/.agents/skills"
if diff -q "$REPO6/defaults/.agents/skills/loom-foo/SKILL.md" "$S6/loom-foo/SKILL.md" >/dev/null 2>&1 \
    && cmp -s "$REPO6/defaults/.agents/skills/loom-foo/references/shipped.md" "$S6/loom-foo/references/shipped.md" \
    && [[ ! -e "$S6/loom-foo/references/untracked.md" ]] \
    && [[ ! -e "$S6/repo/references/ignored.md" ]] \
    && [[ "$OUT" != *untracked.md* && "$OUT" != *ignored.md* ]]; then
    pass "(#17583) the stale skill is refreshed and the tracked reference backfilled; neither local file is copied or reported"
else
    fail "(#17583) a local source file left the checkout, or a tracked one did not; out=$OUT"
fi
if [[ "$(cat "$S6/repo/references/mine.md" 2>/dev/null)" == "consumer-owned" ]]; then
    pass "(#17583) a consumer-owned reference under repo/ stays byte-for-byte intact"
else
    fail "(#17583) a consumer-owned reference was disturbed; out=$OUT"
fi
if [[ ! -e "$S6/loom-retired" ]] && grep -q "retired generated skill" <<<"$OUT"; then
    pass "(#12507) retirement still removes a marker-carrying skill with no source counterpart on a dirty source"
else
    fail "(#12507) retirement misbehaved on a dirty source; out=$OUT"
fi

# --- group 7: the direct-resync staging hint uses the same source boundary ---
echo "Test group 7: matching a checkout-local file does not make it resync output (#17583)"
REPO7="$(make_fixture)"
NOTES=.agents/skills/loom-foo/references/notes.md
printf '/defaults/%s\n' "$NOTES" >> "$REPO7/.gitignore"
git -C "$REPO7" add -- .gitignore &&
    git -C "$REPO7" commit -qm "ignore local notes" || exit 1

# Without foreign dirt, the ordinary direct-resync landing hint still works.
OUT="$(cd "$REPO7" && bash "$SCRIPT" 2>&1)"
RC=$?
if [[ $RC -eq 0 && "$OUT" == *"tree is dirty with only resync output"* \
    && "$OUT" == *"git --literal-pathspecs add --"*".agents/skills/loom-foo/SKILL.md"* ]]; then
    pass "(#17583) a clean source still suggests staging the backfilled generated skill"
else
    fail "(#17583) the clean-source staging hint is missing (rc=$RC); out=$OUT"
fi

# Simulate a checkout-local reference left under the installed skill by an
# earlier resync. Byte equality alone is insufficient to authorize staging.
mkdir -p "$(dirname "$REPO7/defaults/$NOTES")" "$(dirname "$REPO7/$NOTES")"
printf 'local notes\n' > "$REPO7/defaults/$NOTES"
cp "$REPO7/defaults/$NOTES" "$REPO7/$NOTES"
if [[ "$(git -C "$REPO7" status --porcelain --ignored -uall -- "defaults/$NOTES" "$NOTES")" == \
    "?? $NOTES"$'\n'"!! defaults/$NOTES" ]]; then
    pass "(#17583) fixture precondition: the matching source is ignored and installed copy untracked"
else
    fail "(#17583) staging hint fixture precondition unmet"
fi
OUT="$(cd "$REPO7" && bash "$SCRIPT" 2>&1)"
RC=$?
if [[ $RC -eq 0 && "$OUT" != *"tree is dirty with only resync output"* \
    && "$OUT" != *"git --literal-pathspecs add --"* && "$OUT" != *"land-resync-commit.sh"* ]] \
    && cmp -s "$REPO7/defaults/$NOTES" "$REPO7/$NOTES" \
    && [[ "$(git -C "$REPO7" status --porcelain -uall -- "$NOTES")" == "?? $NOTES" ]]; then
    pass "(#17583) the matching local file is untouched and suppresses the direct-resync landing hint"
else
    fail "(#17583) a checkout-local file was treated as resync output (rc=$RC); out=$OUT"
fi

# A tracked link is also ineligible for copying. The same classifier must
# withhold advice when the installed file equals its dereferenced contents.
REPO8="$(make_fixture)"
LINK=.agents/skills/loom-foo/references/link.md
mkdir -p "$(dirname "$REPO8/defaults/$LINK")" "$(dirname "$REPO8/$LINK")"
ln -s ../SKILL.md "$REPO8/defaults/$LINK"
git -C "$REPO8" add -- "defaults/$LINK" &&
    git -C "$REPO8" commit -qm "track a linked reference" || exit 1
cp "$REPO8/defaults/$LINK" "$REPO8/$LINK"
OUT="$(cd "$REPO8" && bash "$SCRIPT" 2>&1)"
RC=$?
if [[ $RC -eq 0 && "$OUT" == *"Not shipping defaults/$LINK"* \
    && "$OUT" != *"tree is dirty with only resync output"* && "$OUT" != *"git --literal-pathspecs add --"* ]] \
    && cmp -s "$REPO8/defaults/$LINK" "$REPO8/$LINK" \
    && [[ "$(git -C "$REPO8" status --porcelain -uall -- "$LINK")" == "?? $LINK" ]]; then
    pass "(#17583) a matching regular copy of a tracked source link stays outside the staging hint"
else
    fail "(#17583) a skipped source symlink authorized staging (rc=$RC); out=$OUT"
fi

# --- group 8: a retired references/ page goes while its skill stays (#17871) ---
# A sub-document can leave the command tree while the skill that bundled it
# stays shipped. Its generated page is then Loom's (marker) and no longer
# shipped, which is exactly what retires a whole SKILL.md, so it goes on the
# same three proofs. Anything the marker does not prove is the consumer's.
echo "Test group 8: a retired marker-carrying references/ page is removed; its skill and every unproven file stay (#17871)"
REPO9="$(make_fixture)"
S9="$REPO9/.agents/skills"
mkdir -p "$REPO9/defaults/.agents/skills/loom-foo/references" "$REPO9/defaults/.agents/skills/loom-odd"
printf 'shipped page\n' > "$REPO9/defaults/.agents/skills/loom-foo/references/current.md"
cp "$REPO9/defaults/.agents/skills/loom-foo/SKILL.md" "$REPO9/defaults/.agents/skills/loom-odd/SKILL.md"
git -C "$REPO9" add -A >/dev/null 2>&1; git -C "$REPO9" commit -qm "ship a page" >/dev/null 2>&1
mkdir -p "$S9/loom-foo/references" "$S9/loom-gone/references"
cp "$REPO9/defaults/.agents/skills/loom-foo/SKILL.md" "$S9/loom-foo/SKILL.md"
printf '%s\n%s\n' "$MARK" "<!-- GENERATED FILE -->" > "$S9/loom-foo/references/old-notes.md"
printf 'mine\n' > "$S9/loom-foo/references/mine.md"
printf '%s\n%s\n' "$MARK" "pinned" > "$S9/loom-foo/references/pinned.md"
ln -s "$S9/loom-foo/SKILL.md" "$S9/loom-foo/references/linked.md"
printf 'notes\n' > "$S9/loom-foo/NOTES.md"
# A shipped skill whose SKILL.md path is a directory holding a marked file.
mkdir -p "$S9/loom-odd/SKILL.md"
printf '%s\n%s\n' "$MARK" "the repo's own" > "$S9/loom-odd/SKILL.md/notes.txt"
marked_skill gone > "$S9/loom-gone/SKILL.md"
printf '%s\n%s\n' "$MARK" "gone page" > "$S9/loom-gone/references/x.md"
printf 'keep\n' > "$S9/loom-gone/keep.txt"
printf 'agents-skills/loom-foo/references/pinned.md\n' > "$REPO9/.loom/resync-ignore"
cat > "$REPO9/.loom/install-metadata.json" <<EOF
{
  "loom_version": "0.0.0",
  "loom_commit": "old",
  "install_date": "2020-01-01",
  "loom_source": "$REPO9",
  "installed_files": [
    ".agents/skills/loom-foo/SKILL.md",
    ".agents/skills/loom-foo/references/old-notes.md",
    ".agents/skills/loom-foo/references/pinned.md"
  ]
}
EOF
git -C "$REPO9" add -A >/dev/null 2>&1; git -C "$REPO9" commit -qm fixture >/dev/null 2>&1

OUT="$(cd "$REPO9" && bash "$SCRIPT" --dry-run 2>&1)"
if [[ -f "$S9/loom-foo/references/old-notes.md" && -f "$S9/loom-gone/SKILL.md" ]] \
   && grep -q "would remove.*agents-skills/loom-foo/references/old-notes.md " <<<"$OUT" \
   && grep -q "would remove.*agents-skills/loom-gone/references/x.md " <<<"$OUT" \
   && grep -q "would prune.*manifest entry .agents/skills/loom-foo/references/old-notes.md" <<<"$OUT"; then
    pass "(#17871) --dry-run names the retired pages and the manifest prune, and changes nothing"
else
    fail "(#17871) --dry-run behaved wrongly; out=$OUT"
fi
if ! grep -q "would remove.*agents-skills/loom-foo/references/pinned.md " <<<"$OUT" \
   && grep -q "skipped.*agents-skills/loom-foo/references/pinned.md" <<<"$OUT"; then
    pass "(#17871) --dry-run does not promise to remove a pinned page"
else
    fail "(#17871) --dry-run promised to remove a pinned page; out=$OUT"
fi

OUT="$(cd "$REPO9" && bash "$SCRIPT" 2>&1)"
if [[ ! -e "$S9/loom-foo/references/old-notes.md" && ! -e "$S9/loom-gone/references/x.md" ]] \
   && grep -q "removed.*agents-skills/loom-foo/references/old-notes.md .*(retired generated skill file, #17871)" <<<"$OUT"; then
    pass "(#17871) the retired pages are removed and reported"
else
    fail "(#17871) a retired page was not removed; out=$OUT"
fi
if [[ -f "$S9/loom-foo/SKILL.md" && -f "$S9/loom-foo/references/current.md" && -d "$S9/loom-foo/references" ]]; then
    pass "(#17871) the skill that still ships keeps its SKILL.md, its directory and its current page"
else
    fail "(#17871) the staying skill was disturbed; out=$OUT"
fi
if [[ "$(cat "$S9/loom-foo/references/mine.md")" == "mine" && -f "$S9/loom-foo/NOTES.md" ]]; then
    pass "(#17871) a page and a note without the marker are the consumer's and stay"
else
    fail "(#17871) a file without the marker was removed; out=$OUT"
fi
if [[ -L "$S9/loom-foo/references/linked.md" && -f "$S9/loom-foo/references/pinned.md" ]] \
   && grep -qx "pinned" "$S9/loom-foo/references/pinned.md"; then
    pass "(#17871) a symlink and a page pinned in .loom/resync-ignore stay"
else
    fail "(#17871) a symlink or a pinned page was removed; out=$OUT"
fi
if [[ -d "$S9/loom-odd/SKILL.md" ]] && grep -q "the repo's own" "$S9/loom-odd/SKILL.md/notes.txt"; then
    pass "(#17871) a skill whose SKILL.md path is a directory is the consumer's: nothing under it is retired"
else
    fail "(#17871) a skill with an odd SKILL.md path was touched; out=$OUT"
fi
if [[ ! -e "$S9/loom-gone/SKILL.md" && ! -d "$S9/loom-gone/references" && -f "$S9/loom-gone/keep.txt" && -d "$S9/loom-gone" ]]; then
    pass "(#17871) a retired skill loses its pages and its emptied references/ dir; an unproven file keeps the dir"
else
    fail "(#17871) a retired skill's directory was handled wrongly; out=$OUT"
fi
if grep -q "pruned.*manifest entry .agents/skills/loom-foo/references/old-notes.md" <<<"$OUT" \
   && grep -q '"\.agents/skills/loom-foo/references/pinned.md"' "$REPO9/.loom/install-metadata.json" \
   && ! grep -q 'old-notes.md' "$REPO9/.loom/install-metadata.json"; then
    pass "(#17871) the removed page's manifest entry is pruned; the pinned page's entry stays"
else
    fail "(#17871) manifest prune misbehaved; meta=$(cat "$REPO9/.loom/install-metadata.json")"
fi
OUT2="$(cd "$REPO9" && bash "$SCRIPT" 2>&1)"
if ! grep -q "retired generated skill file" <<<"$OUT2"; then
    pass "(#17871) a second resync removes no page again"
else
    fail "(#17871) second resync not idempotent; out=$OUT2"
fi

# A page the source tracks but lacks on disk (sparse checkout) is not retired,
# nor is one below a path the source now tracks as a symlink.
REPO11="$(make_fixture)"
SRC11="$REPO11/defaults/.agents/skills/loom-foo"
S11="$REPO11/.agents/skills/loom-foo"
mkdir -p "$SRC11/references" "$S11/references" "$S11/linked"
printf '%s\n%s\n' "$MARK" "sparse" > "$SRC11/references/sparse.md"
ln -s references "$SRC11/linked"
cp "$SRC11/SKILL.md" "$S11/SKILL.md"
cp "$SRC11/references/sparse.md" "$S11/references/sparse.md"
cp "$SRC11/references/sparse.md" "$S11/linked/sparse.md"
printf '%s\n%s\n' "$MARK" "untracked" > "$S11/references/untracked.md"
printf '{\n  "loom_version": "0.0.0",\n  "loom_source": "%s",\n  "installed_files": [\n    ".agents/skills/loom-foo/references/sparse.md"\n  ]\n}\n' \
    "$REPO11" > "$REPO11/.loom/install-metadata.json"
git -C "$REPO11" add -A >/dev/null 2>&1; git -C "$REPO11" commit -qm fixture >/dev/null 2>&1
git -C "$REPO11" update-index --skip-worktree defaults/.agents/skills/loom-foo/references/sparse.md
rm "$SRC11/references/sparse.md"
OUT="$(cd "$REPO11" && bash "$SCRIPT" 2>&1)"
if [[ -f "$S11/references/sparse.md" && ! -e "$S11/references/untracked.md" ]] \
   && grep -q '"\.agents/skills/loom-foo/references/sparse.md"' "$REPO11/.loom/install-metadata.json"; then
    pass "(#17871) a tracked page missing from a sparse source keeps its copy and manifest entry; an untracked one retires"
else
    fail "(#17871) a tracked-but-absent page was retired, or an untracked one kept; out=$OUT"
fi
if [[ -f "$S11/linked/sparse.md" ]]; then
    pass "(#17871) a page below a path the source tracks as a symlink stays"
else
    fail "(#17871) a page below a tracked symlink was retired; out=$OUT"
fi

# --- group 9: both old files of #17871 leave one installed repo together ---
# The command file goes through defaults/.loom-retired.list; the page
# generated from it goes through the marker. One resync must leave neither,
# and report both deletions as resync output a consumer's commit can stage.
echo "Test group 9: an installed repo that had the command and its generated page has neither after a resync (#17871)"
REPO10="$(make_fixture)"
S10="$REPO10/.agents/skills"
mkdir -p "$REPO10/.claude/commands/loom" "$REPO10/.agents/skills/loom-foo/references"
printf 'commands/loom/champion-epic-guard-invariants.md\n' > "$REPO10/defaults/.loom-retired.list"
cp "$REPO10/defaults/.agents/skills/loom-foo/SKILL.md" "$S10/loom-foo/SKILL.md"
printf -- '---\ndisable-model-invocation: true\n---\n# notes\n' > "$REPO10/.claude/commands/loom/champion-epic-guard-invariants.md"
printf '%s\n%s\n' "$MARK" "<!-- GENERATED FILE from champion-epic-guard-invariants.md -->" \
    > "$S10/loom-foo/references/champion-epic-guard-invariants.md"
printf 'mine\n' > "$S10/loom-foo/references/champion-epic.md"
git -C "$REPO10" add -A >/dev/null 2>&1; git -C "$REPO10" commit -qm fixture >/dev/null 2>&1

OUT="$(cd "$REPO10" && bash "$SCRIPT" 2>&1)"
if [[ ! -e "$REPO10/.claude/commands/loom/champion-epic-guard-invariants.md" \
   && ! -e "$S10/loom-foo/references/champion-epic-guard-invariants.md" ]]; then
    pass "(#17871) neither the retired command nor its generated page survives the resync"
else
    fail "(#17871) an old file survived the resync; out=$OUT"
fi
if grep -q "removed.*commands/loom/champion-epic-guard-invariants.md" <<<"$OUT" \
   && grep -q "removed.*agents-skills/loom-foo/references/champion-epic-guard-invariants.md" <<<"$OUT"; then
    pass "(#17871) both removals are reported"
else
    fail "(#17871) a removal went unreported; out=$OUT"
fi
if [[ -f "$S10/loom-foo/SKILL.md" && "$(cat "$S10/loom-foo/references/champion-epic.md")" == "mine" ]]; then
    pass "(#17871) the skill and the consumer's own page at a neighbouring name stay"
else
    fail "(#17871) the skill or a consumer page was disturbed; out=$OUT"
fi
if [[ "$OUT" == *"tree is dirty with only resync output"* && "$OUT" == *".claude/commands/loom/champion-epic-guard-invariants.md"* \
   && "$OUT" == *".agents/skills/loom-foo/references/champion-epic-guard-invariants.md"* ]]; then
    pass "(#17871) both deletions are offered as resync output to stage"
else
    fail "(#17871) the deletions were not offered as resync output; out=$OUT"
fi

# --- group 10: only the generator's position proves ownership (#17962) --------
# The marker anywhere in a file used to retire it. A page that quotes it in a
# fence, mid-line or as an indented line is the consumer's, tracked or not --
# and the untracked one is the one Git cannot give back -- and so is a SKILL.md
# of a skill the release never shipped, quoting it in its body or bare on line
# 1: the generator writes neither shape. A genuine generated SKILL.md and page,
# checked out with CRLF, still retire.
echo "Test group 10: a file that only quotes the marker survives, and a CRLF copy of a genuine one still retires (#17962)"
REPO12="$(make_fixture)"
S12="$REPO12/.agents/skills"
mkdir -p "$S12/loom-foo/references" "$S12/loom-gone/references" "$S12/loom-notes" "$S12/loom-bare"
cp "$REPO12/defaults/.agents/skills/loom-foo/SKILL.md" "$S12/loom-foo/SKILL.md"
printf '# Notes\n\nThe installer keys on\n\n```\n%s\n```\n' "$MARK" > "$S12/loom-foo/references/tracked.md"
printf '  %s\n' "$MARK" > "$S12/loom-foo/references/indented.md"
printf -- '---\nname: loom-notes\n---\n# Mine\n\n```\n%s\n```\n' "$MARK" > "$S12/loom-notes/SKILL.md"
printf '%s\n%s\n' "$MARK" 'bare on line 1, no frontmatter' > "$S12/loom-bare/SKILL.md"
# Genuine generated files, checked out Windows-style.
printf '%s\r\n' "---" "name: loom-gone" 'description: "gone"' "---" "$MARK" "old skill" > "$S12/loom-gone/SKILL.md"
printf '%s\r\n' "$MARK" "gone page" > "$S12/loom-gone/references/x.md"
git -C "$REPO12" add -- .agents/skills/loom-foo .agents/skills/loom-notes .agents/skills/loom-gone
git -C "$REPO12" commit -qm fixture >/dev/null 2>&1
# Untracked from here on: a mid-line quote, and the bare marker.
printf 'quoted %s here\n' "$MARK" > "$S12/loom-foo/references/untracked.md"

OUT="$(cd "$REPO12" && bash "$SCRIPT" --dry-run 2>&1)"
if grep -q "would remove agents-skills/loom-gone/SKILL.md " <<<"$OUT" \
    && grep -q "would remove agents-skills/loom-gone/references/x.md " <<<"$OUT" \
    && ! grep -qE "would remove .*(tracked|indented|untracked)\.md |would remove .*loom-(notes|bare)/" <<<"$OUT"; then
    pass "(#17962) --dry-run plans the two genuine CRLF removals and no file that only quotes the marker"
else
    fail "(#17962) --dry-run planned the wrong removals; out=$OUT"
fi

QUOTED=(loom-foo/references/tracked.md loom-foo/references/indented.md loom-foo/references/untracked.md loom-notes/SKILL.md loom-bare/SKILL.md)
BEFORE12="$WORKDIR/before12"
for path in "${QUOTED[@]}"; do
    mkdir -p "$BEFORE12/${path%/*}" && cp "$S12/$path" "$BEFORE12/$path" || exit 1
done
quoted_files_match() {
    local path
    for path in "${QUOTED[@]}"; do
        cmp -s "$BEFORE12/$path" "$S12/$path" || return 1
    done
}
OUT="$(cd "$REPO12" && bash "$SCRIPT" 2>&1)"
if [[ ! -e "$S12/loom-gone" ]] && grep -q "removed.*agents-skills/loom-gone/SKILL.md .*(retired generated skill, #12507)" <<<"$OUT"; then
    pass "(#17962) a genuine CRLF skill and its CRLF page are still removed"
else
    fail "(#17962) a genuine CRLF generated file was kept; out=$OUT"
fi
if [[ -f "$S12/loom-foo/SKILL.md" ]] && quoted_files_match; then
    pass "(#17962) tracked and untracked notes quoting the marker, and an unshipped SKILL.md quoting or bare-carrying it, are byte-for-byte intact"
else
    fail "(#17962) a file that only quotes the marker was removed or changed; out=$OUT"
fi
OUT2="$(cd "$REPO12" && bash "$SCRIPT" 2>&1)"
if ! grep -q "retired generated skill" <<<"$OUT2" && quoted_files_match; then
    pass "(#17962) a second resync removes none of them either"
else
    fail "(#17962) second resync not idempotent; out=$OUT2"
fi

# A nested SKILL.md is a page (marker on line 1), not a skill entry point, and
# a caller's `nocasematch` does not make an uppercase marker Loom's.
printf -- '---\nname: mine\n---\n%s\n' "$MARK" > "$S12/loom-foo/references/SKILL.md"
mkdir -p "$S12/loom-lower"
cp "$S12/loom-foo/references/SKILL.md" "$S12/loom-lower/skill.md"
printf '%s\n' "$MARK" | tr '[:lower:]' '[:upper:]' > "$S12/loom-foo/references/upper.md"
OUT="$(cd "$REPO12" && bash -O nocasematch "$SCRIPT" 2>&1)"
if [[ -f "$S12/loom-foo/references/SKILL.md" && -f "$S12/loom-lower/skill.md" && -f "$S12/loom-foo/references/upper.md" ]]; then
    pass "(#17962) nested and lowercase skill filenames and an uppercase marker survive under nocasematch"
else
    fail "(#17962) a nested or lowercase skill filename or an uppercase marker was retired; out=$OUT"
fi
printf '%s\n' "$MARK" > "$S12/loom-foo/references/SKILL.md"
OUT="$(cd "$REPO12" && bash "$SCRIPT" 2>&1)"
if [[ -f "$S12/loom-foo/references/SKILL.md" && -f "$S12/loom-foo/SKILL.md" ]]; then
    pass "(#17962) a nested SKILL.md is kept even with the marker on line 1: landing vouches for no such removal"
else
    fail "(#17962) a nested SKILL.md was removed; out=$OUT"
fi

# --- summary ------------------------------------------------------------
echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
if [[ "$TESTS_FAILED" -gt 0 ]]; then
    exit 1
fi
exit 0
