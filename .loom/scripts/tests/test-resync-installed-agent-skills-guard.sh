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
MARK="<!-- loom-managed-skill -->"
REPO4="$(make_fixture)"
S4="$REPO4/.agents/skills"
mkdir -p "$S4/loom-foo" "$S4/loom-retired" "$S4/loom-detached" "$S4/loom-pinned" \
         "$S4/loom-extra" "$WORKDIR/ext-target" "$S4/custom"
cp "$REPO4/defaults/.agents/skills/loom-foo/SKILL.md" "$S4/loom-foo/SKILL.md"
printf '%s\n%s\n' "---" "$MARK" > "$S4/loom-retired/SKILL.md"
printf 'mine\n' > "$S4/loom-detached/SKILL.md"
printf '%s\n%s\n' "---" "$MARK" > "$S4/loom-pinned/SKILL.md"
printf '%s\n%s\n' "---" "$MARK" > "$S4/loom-extra/SKILL.md"
printf 'notes\n' > "$S4/loom-extra/NOTES.md"
printf '%s\n%s\n' "---" "$MARK" > "$S4/custom/SKILL.md"
ln -s "$WORKDIR/ext-target" "$S4/loom-linkdir"
printf '%s\n' "---" "$MARK" > "$WORKDIR/ext-target/SKILL.md"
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
printf '%s\n%s\n' "---" "$MARK" > "$REPO5/.agents/skills/loom-old/SKILL.md"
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
printf '%s\n%s\n' "---" "$MARK" > "$REPO6/.agents/skills/loom-foo/SKILL.md"
printf '%s\n%s\n' "---" "$MARK" > "$REPO6/.agents/skills/loom-retired/SKILL.md"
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

# --- summary ------------------------------------------------------------
echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed"
if [[ "$TESTS_FAILED" -gt 0 ]]; then
    exit 1
fi
exit 0
