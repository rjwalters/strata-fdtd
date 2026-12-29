#!/usr/bin/env bash
# test-resync-installed-manifest-prune.sh - prune_stale_manifest_entries()
# drops stale install-metadata.json `installed_files` entries (#14012).
#
# When Loom retires a defaults/ file, remove_retired_files() deletes the
# installed copy but the installer-written manifest entry stayed behind, so
# the manifest over-claimed (16 stale entries observed in one consumer repo,
# stable across two commits). The prune reconciles `installed_files` against
# the live source tree at resync time: an entry is dropped only when it is a
# pure-copy-surface path, absent on disk, AND its defaults/ counterpart is
# gone upstream.
#
# This suite pins the four-way classification, because every wrong quadrant
# has a real cost:
#   - pruning a file that still exists on disk destroys the record of a
#     pinned fork (the consumer deliberately kept it);
#   - pruning an entry whose defaults/ counterpart still exists destroys the
#     installer's record of a file a later resync must be able to restore;
#   - leaving a genuinely retired entry in place is the original #14012 bug
#     (the manifest over-claims forever, and a one-off consumer prune only
#     helps until the next retirement lands);
#   - touching an install-once entry (.github/workflows/*) prunes a file
#     resync does not own and cannot re-verify.
#
# Groups 5-7 (#15475) extend the same reconcile to the three copy surfaces
# OUTSIDE the pure-copy classifier -- .claude/commands/loom/, .claude/agents/
# and the marker-gated .agents/skills/ -- where a retirement used to remove
# the file and keep the entry. The eligibility stays local to the prune: the
# shared classifier also decides which tracked deletions the commit advice
# stages, and a retired command's deletion must still be staged.
#
# Groups 8-9 (#15719) extend it once more to the four SINGLE-FILE copy
# surfaces -- the #5264 pair .claude/README.md and .github/CONFIGURATION.md,
# the .loom/README.md template (#15718) and the .loom/pricing.json rate card
# (#8177) -- whose per-file source mapping no tree walk covers.
#
# Groups 10-13 (#15478) pin the retirement the run itself performs. A retired
# file still on disk is removed before the prune classifies, so the apply
# prunes its entry; the preview, which removes nothing, has to name that same
# prune. A removal that fails leaves the file in place and keeps its entry,
# a listed file defaults/ still ships is a copy gap, not a retirement, and
# the parity holds in --output staging mode as well.
#
# Usage:
#   ./.loom/scripts/tests/test-resync-installed-manifest-prune.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPERS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPT="$HELPERS_DIR/resync-installed.sh"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resync-manifest-prune.XXXXXX")"
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT

export GIT_AUTHOR_NAME="test" GIT_AUTHOR_EMAIL="test@example.com"
export GIT_COMMITTER_NAME="test" GIT_COMMITTER_EMAIL="test@example.com"

META_REL=".loom/install-metadata.json"

# has_entry <repo> <path>  -- is <path> listed in installed_files?
has_entry() {
    jq -e --arg p "$2" '.installed_files | index($p) != null' "$1/$META_REL" >/dev/null 2>&1
}

# entry_count <repo>
entry_count() {
    jq -r '.installed_files | length' "$1/$META_REL" 2>/dev/null
}

# --- consumer fixture --------------------------------------------------------
#
# make_fixture <name>
#   A consumer repo resolved from a real source checkout via
#   .loom/loom-source-path (the standard consumer shape), seeded with the full
#   four-way classification in its manifest:
#
#   .loom/hooks/retired.sh      absent on disk, absent upstream   -> PRUNE
#   .loom/hooks/keeper.sh       present on disk, shipped         -> keep
#   .loom/docs/pinned-doc.md    locally deleted, still shipped,
#                               pinned in .loom/resync-ignore    -> keep
#   .loom/docs/restored-doc.md  locally deleted, still shipped,
#                               NOT pinned                       -> keep
#                               (resync restores the file before
#                               the prune runs)
#   .github/workflows/x.yml     absent on disk, install-once,
#                               not a pure-copy surface          -> keep
#
#   The commit subject is a routine install subject, not "fixture":
#   resync-installed.sh's local-fix guard (#7864) refuses to run over a
#   non-routine subject.
make_fixture() {
    local name="$1"
    local consumer="$WORKDIR/$name" src="$WORKDIR/$name-src"
    rm -rf "$consumer" "$src"

    mkdir -p "$src/defaults/hooks" "$src/defaults/docs"
    printf 'A\n' > "$src/defaults/hooks/keeper.sh"
    chmod +x "$src/defaults/hooks/keeper.sh"
    printf 'PINNED\n' > "$src/defaults/docs/pinned-doc.md"
    printf 'RESTORED\n' > "$src/defaults/docs/restored-doc.md"
    printf '{\n  "version": "1.2.3"\n}\n' > "$src/package.json"
    git -C "$src" init -q
    git -C "$src" add -A >/dev/null 2>&1
    git -C "$src" commit -qm "source" >/dev/null 2>&1

    mkdir -p "$consumer/.loom/hooks" "$consumer/.loom/scripts" "$consumer/.loom/docs"
    git -C "$consumer" init -q
    printf 'A\n' > "$consumer/.loom/hooks/keeper.sh"
    printf 'PINNED\n' > "$consumer/.loom/docs/pinned-doc.md"
    printf 'RESTORED\n' > "$consumer/.loom/docs/restored-doc.md"
    rm "$consumer/.loom/docs/pinned-doc.md" "$consumer/.loom/docs/restored-doc.md"
    printf 'docs/pinned-doc.md  # local fork: keep the deletion\n' > "$consumer/.loom/resync-ignore"
    printf '%s\n' "$src" > "$consumer/.loom/loom-source-path"
    printf '{\n  "loom_version": "0.19.100",\n  "loom_commit": "aaaaaaaabbbbbbbbccccccccddddddddeeeeeeee",\n  "install_date": "2020-01-01",\n  "loom_source": "%s",\n  "installed_files": [\n    ".loom/hooks/retired.sh",\n    ".loom/hooks/keeper.sh",\n    ".loom/docs/pinned-doc.md",\n    ".loom/docs/restored-doc.md",\n    ".github/workflows/x.yml"\n  ]\n}\n' \
        "$src" > "$consumer/$META_REL"
    git -C "$consumer" add -A >/dev/null 2>&1
    git -C "$consumer" commit -qm "chore: install Loom v0.19.100" >/dev/null 2>&1
    echo "$consumer"
}

# --- the copy surfaces outside .loom/ (#15475) --------------------------------
#
# resync also copies three surfaces the pure-copy classifier does not cover:
# .claude/commands/loom/ and .claude/agents/ (resync_tree) and the
# marker-gated .agents/skills/ (resync_agent_skills). A retirement there
# removed the installed file and kept its manifest entry -- the #14012
# over-claim, on the surfaces that classifier never reached. Each surface
# retires by its own rule, so the layered fixture carries one stale entry per
# rule next to every control that must NOT be pruned:
#
#   commands -- retired through defaults/.loom-retired.list
#     .claude/commands/loom/loom-iteration.md   on disk (tracked), retired  -> removed + PRUNE
#     .claude/commands/loom/loom-parent.md      already absent, retired     -> PRUNE
#     .claude/commands/loom/shipped.md          absent, still shipped       -> restored, keep
#     .claude/commands/loom/pinned.md           on disk, retired, pinned     -> keep
#     .claude/commands/loom/linked.md           a symlink                    -> keep
#   agents -- copied recursively, no retirement-list mapping
#     .claude/agents/retired-agent.md           absent, gone upstream        -> PRUNE
#     .claude/agents/shipped-missing.md         absent, still shipped        -> restored, keep
#   skills -- retire_agent_skills(), ownership proven by the marker
#     .agents/skills/loom-retired/SKILL.md      marked, no source            -> removed + PRUNE
#     .agents/skills/loom-gone/SKILL.md         absent before the run        -> keep (*)
#     .agents/skills/loom-detached/SKILL.md     no marker                    -> keep
#     .agents/skills/loom-pinned/SKILL.md       marked, pinned               -> keep
#     .agents/skills/loom-linkfile/SKILL.md     a symlink                    -> keep
#     .agents/skills/custom/SKILL.md             marked, but not a loom-* dir -> keep
#
#   (*) Nothing proves a pre-absent skill entry was Loom's: the marker lived
#       in the file, so only a removal this run is evidence.
SKILL_MARK="<!-- loom-managed-skill -->"
# marked_skill <name> [body] -- a SKILL.md in the generator's shape: a closed
# frontmatter, then the marker as the next whole line. Only that shape proves a
# skill Loom's (#17962); the old `---` + marker fixture is unclosed, which the
# generator never writes.
marked_skill() {
    printf -- '---\nname: loom-%s\n---\n%s\n%s\n' "$1" "$SKILL_MARK" "${2:-SHIPPED}"
}
EXTRA_ENTRIES=(
    ".claude/commands/loom/loom-iteration.md"
    ".claude/commands/loom/loom-parent.md"
    ".claude/commands/loom/shipped.md"
    ".claude/commands/loom/pinned.md"
    ".claude/commands/loom/linked.md"
    ".claude/agents/retired-agent.md"
    ".claude/agents/shipped-agent.md"
    ".claude/agents/shipped-missing.md"
    ".agents/skills/loom-foo/SKILL.md"
    ".agents/skills/loom-retired/SKILL.md"
    ".agents/skills/loom-gone/SKILL.md"
    ".agents/skills/loom-detached/SKILL.md"
    ".agents/skills/loom-pinned/SKILL.md"
    ".agents/skills/loom-linkfile/SKILL.md"
    ".agents/skills/custom/SKILL.md"
)
# What one apply run must leave in installed_files: the four entries
# make_fixture() keeps, plus every control above.
SURVIVORS=(
    ".claude/commands/loom/shipped.md"
    ".claude/commands/loom/pinned.md"
    ".claude/commands/loom/linked.md"
    ".claude/agents/shipped-agent.md"
    ".claude/agents/shipped-missing.md"
    ".agents/skills/loom-foo/SKILL.md"
    ".agents/skills/loom-gone/SKILL.md"
    ".agents/skills/loom-detached/SKILL.md"
    ".agents/skills/loom-pinned/SKILL.md"
    ".agents/skills/loom-linkfile/SKILL.md"
    ".agents/skills/custom/SKILL.md"
    ".github/workflows/x.yml"
    ".loom/docs/pinned-doc.md"
    ".loom/docs/restored-doc.md"
    ".loom/hooks/keeper.sh"
)
# What it must drop: the two reported commands, the agent, the skill, and
# make_fixture()'s own stale hook.
STALE_ENTRIES=(
    ".claude/commands/loom/loom-iteration.md"
    ".claude/commands/loom/loom-parent.md"
    ".claude/agents/retired-agent.md"
    ".agents/skills/loom-retired/SKILL.md"
    ".loom/hooks/retired.sh"
)
# The stale entries already absent before the run: for these the prune is the
# only pending change, so a --dry-run has to preview each one.
PENDING_PRUNES=(
    ".claude/commands/loom/loom-parent.md"
    ".claude/agents/retired-agent.md"
    ".loom/hooks/retired.sh"
)
SURVIVORS_SORTED="$(printf '%s\n' "${SURVIVORS[@]}" | sort)"
STALE_SORTED="$(printf '%s\n' "${STALE_ENTRIES[@]}" | sort)"

# add_extra_surfaces <consumer>
#   Layers the three surfaces onto a make_fixture() consumer (its source
#   checkout is read back from the sidecar make_fixture() wrote) and amends
#   the install commit, so the tree starts clean and the retired command is a
#   TRACKED file -- the deletion the commit advice has to stage.
add_extra_surfaces() {
    local consumer="$1" src cmd ag sk
    src="$(cat "$consumer/.loom/loom-source-path")"
    cmd="$consumer/.claude/commands/loom"
    ag="$consumer/.claude/agents"
    sk="$consumer/.agents/skills"

    mkdir -p "$src/defaults/.claude/commands/loom" "$src/defaults/.claude/agents" \
             "$src/defaults/.agents/skills/loom-foo"
    printf 'SHIPPED\n' > "$src/defaults/.claude/commands/loom/shipped.md"
    printf 'SHIPPED\n' > "$src/defaults/.claude/agents/shipped-agent.md"
    printf 'SHIPPED\n' > "$src/defaults/.claude/agents/shipped-missing.md"
    marked_skill foo > "$src/defaults/.agents/skills/loom-foo/SKILL.md"
    printf '%s\n' commands/loom/loom-iteration.md commands/loom/loom-parent.md \
        commands/loom/pinned.md commands/loom/linked.md > "$src/defaults/.loom-retired.list"
    git -C "$src" add -A >/dev/null 2>&1
    git -C "$src" commit -qm "extra surfaces" >/dev/null 2>&1

    mkdir -p "$cmd" "$ag" "$sk/loom-foo" "$sk/loom-retired" "$sk/loom-detached" \
             "$sk/loom-pinned" "$sk/loom-linkfile" "$sk/custom"
    printf 'ITERATION\n' > "$cmd/loom-iteration.md"
    printf 'PINNED\n' > "$cmd/pinned.md"
    ln -s ../../.claude/agents/shipped-agent.md "$cmd/linked.md"
    printf 'SHIPPED\n' > "$ag/shipped-agent.md"
    cp "$src/defaults/.agents/skills/loom-foo/SKILL.md" "$sk/loom-foo/SKILL.md"
    marked_skill retired > "$sk/loom-retired/SKILL.md"
    printf 'mine\n' > "$sk/loom-detached/SKILL.md"
    marked_skill pinned > "$sk/loom-pinned/SKILL.md"
    ln -s "$sk/loom-retired/SKILL.md" "$sk/loom-linkfile/SKILL.md"
    marked_skill custom > "$sk/custom/SKILL.md"
    printf '%s\n' commands/loom/pinned.md agents-skills/loom-pinned/SKILL.md >> "$consumer/.loom/resync-ignore"
    jq --argjson extra "$(printf '%s\n' "${EXTRA_ENTRIES[@]}" | jq -R . | jq -s .)" \
        '.installed_files += $extra' "$consumer/$META_REL" > "$consumer/$META_REL.extra"
    mv "$consumer/$META_REL.extra" "$consumer/$META_REL"
    git -C "$consumer" add -A >/dev/null 2>&1
    git -C "$consumer" commit -q --amend -m "chore: install Loom v0.19.100" >/dev/null 2>&1
}

# listed_entries <repo>  -- installed_files, one per line, sorted
listed_entries() {
    jq -r '.installed_files[]' "$1/$META_REL" 2>/dev/null | sort
}

# prune_paths <resync output>  -- every manifest entry the run pruned, sorted
prune_paths() {
    sed -n 's/^  .*pruned[^ ]* *manifest entry \([^ ]*\).*/\1/p' <<<"$1" | sort
}

# would_prune_paths <resync output>  -- the --dry-run counterpart
would_prune_paths() {
    sed -n 's/^  .*would prune[^ ]* manifest entry \([^ ]*\).*/\1/p' <<<"$1" | sort
}

# --- the single-file copy surfaces (#15719) -----------------------------------
#
# resync also copies four SINGLE-FILE surfaces that neither the pure-copy
# classifier nor the #15475 arms reach: the #5264 pair .claude/README.md and
# .github/CONFIGURATION.md, the .loom/README.md template (#15718, whose
# source NAME differs) and the .loom/pricing.json rate card (#8177, whose
# source is defaults/pricing.json, not under .loom/). All four are installer
# manifest entries (scripts/install/manifest.sh) and the first three retire
# through defaults/.loom-retired.list, so a retirement there removed the file
# and kept its entry exactly as the commands once did. Each maps to its own
# source file, so the prune's mapping has to name every one. One entry per
# surface, so the two fixtures split the quadrants between them:
#
#   retirements (what the prune drops)   on disk   upstream
#     .claude/README.md                  tracked   retired, listed  -> removed + PRUNE
#     .github/CONFIGURATION.md           tracked   retired, listed  -> removed + PRUNE
#     .loom/README.md                    absent    gone             -> PRUNE
#     .loom/pricing.json                 absent    gone             -> PRUNE
#
#   controls (everything kept)
#     .claude/README.md                  absent    still shipped     -> NOT restored (*), keep
#     .github/CONFIGURATION.md           tracked   retired, pinned   -> keep
#     .loom/README.md                    tracked   still shipped     -> keep
#     .loom/pricing.json                 absent    still shipped     -> restored (**), keep
#
#   (*) The #5264 pair is destination-gated: a consumer that never received
#       the file is not force-populated. Absent + shipped is a copy gap the
#       prune must not turn into a retirement (condition 3).
#   (**) The rate card is unconditional (#8177): absent + shipped is restored
#       by the sync, so its entry is kept by condition 2.
SINGLE_FILE_ENTRIES=(
    ".claude/README.md"
    ".github/CONFIGURATION.md"
    ".loom/README.md"
    ".loom/pricing.json"
)
# What one apply run must drop on the retirement fixture: the four single
# files plus make_fixture()'s own stale hook.
SINGLE_STALE_SORTED="$(printf '%s\n' "${SINGLE_FILE_ENTRIES[@]}" ".loom/hooks/retired.sh" | sort)"
# ...and what it must leave: make_fixture()'s four survivors.
SINGLE_SURVIVORS_SORTED="$(printf '%s\n' \
    ".loom/docs/pinned-doc.md" \
    ".loom/docs/restored-doc.md" \
    ".loom/hooks/keeper.sh" \
    ".github/workflows/x.yml" | sort)"
# Already absent before the run, so under --dry-run the prune is the only
# pending change for them and the preview has to name each one.
SINGLE_PENDING_PRUNES=(
    ".loom/README.md"
    ".loom/pricing.json"
)

# add_single_file_entries <consumer>  -- list the four surfaces in the manifest
add_single_file_entries() {
    jq --argjson extra "$(printf '%s\n' "${SINGLE_FILE_ENTRIES[@]}" | jq -R . | jq -s .)" \
        '.installed_files += $extra' "$1/$META_REL" > "$1/$META_REL.single"
    mv "$1/$META_REL.single" "$1/$META_REL"
}

# add_single_file_retired <consumer>
#   The retirement fixture: upstream has dropped all four. The #5264 pair is
#   still installed (tracked, so each deletion is the run's own output) and
#   listed in .loom-retired.list; the other two are already gone. The rate
#   card is deliberately UNlisted -- the prune reconciles against the live
#   source tree, not the list.
add_single_file_retired() {
    local consumer="$1" src
    src="$(cat "$consumer/.loom/loom-source-path")"
    printf '%s\n' .claude/README.md .github/CONFIGURATION.md .loom/README.md \
        > "$src/defaults/.loom-retired.list"
    git -C "$src" add -A >/dev/null 2>&1
    git -C "$src" commit -qm "retire single-file surfaces" >/dev/null 2>&1

    mkdir -p "$consumer/.claude" "$consumer/.github"
    printf 'README\n' > "$consumer/.claude/README.md"
    printf 'CONFIGURATION\n' > "$consumer/.github/CONFIGURATION.md"
    add_single_file_entries "$consumer"
    git -C "$consumer" add -A >/dev/null 2>&1
    git -C "$consumer" commit -q --amend -m "chore: install Loom v0.19.100" >/dev/null 2>&1
}

# add_single_file_kept <consumer>
#   The control fixture: the README, the template and the rate card still
#   ship upstream; only .github/CONFIGURATION.md has retired. The consumer is
#   missing both files a gate would leave missing, and has pinned the one
#   that retires. The installed template is byte-identical to its source so
#   the #7864 local-fix guard has nothing to say about it.
add_single_file_kept() {
    local consumer="$1" src
    src="$(cat "$consumer/.loom/loom-source-path")"
    mkdir -p "$src/defaults/.claude"
    printf 'SHIPPED README\n' > "$src/defaults/.claude/README.md"
    printf 'SHIPPED TEMPLATE\n' > "$src/defaults/.loom-README.md"
    printf '{"models": {}}\n' > "$src/defaults/pricing.json"
    printf '%s\n' .github/CONFIGURATION.md > "$src/defaults/.loom-retired.list"
    git -C "$src" add -A >/dev/null 2>&1
    git -C "$src" commit -qm "ship single-file surfaces" >/dev/null 2>&1

    mkdir -p "$consumer/.claude" "$consumer/.github" "$consumer/.loom"
    printf 'LOCAL FORK\n' > "$consumer/.github/CONFIGURATION.md"
    cp "$src/defaults/.loom-README.md" "$consumer/.loom/README.md"
    printf '%s\n' .github/CONFIGURATION.md >> "$consumer/.loom/resync-ignore"
    add_single_file_entries "$consumer"
    git -C "$consumer" add -A >/dev/null 2>&1
    git -C "$consumer" commit -q --amend -m "chore: install Loom v0.19.100" >/dev/null 2>&1
}

# --- (1) the prune itself -----------------------------------------------------
echo "Test group 1: a retired+absent manifest entry is pruned; every other quadrant is kept (#14012)"
REPO1="$(make_fixture prune-apply)"
OUT="$(cd "$REPO1" && bash "$SCRIPT" 2>&1)"
RC=$?
if [[ $RC -eq 0 ]]; then
    pass "(#14012) the resync run exits 0"
else
    fail "(#14012) the resync run exited $RC (out=$OUT)"
fi
if grep -q "manifest entry \.loom/hooks/retired\.sh" <<<"$OUT" && grep -q "retired upstream, #14012" <<<"$OUT"; then
    pass "(#14012) the prune is logged, naming the path and the reason"
else
    fail "(#14012) the prune was silent (out=$OUT)"
fi
if ! grep -q "retired\.sh" < <(jq -r '.installed_files[]' "$REPO1/$META_REL" 2>/dev/null); then
    pass "(#14012) the retired+absent entry is gone from installed_files"
else
    fail "(#14012) the retired+absent entry survived the prune"
fi
if has_entry "$REPO1" ".loom/hooks/keeper.sh"; then
    pass "(#14012) a present-on-disk entry is never pruned"
else
    fail "(#14012) a present-on-disk entry was pruned"
fi
if has_entry "$REPO1" ".loom/docs/pinned-doc.md"; then
    pass "(#14012) a shipped-but-locally-deleted (pinned) entry is never pruned"
else
    fail "(#14012) a shipped-but-locally-deleted entry was pruned"
fi
if has_entry "$REPO1" ".loom/docs/restored-doc.md"; then
    pass "(#14012) a shipped-but-locally-deleted (restored this run) entry is never pruned"
else
    fail "(#14012) an entry whose file the run restored was pruned"
fi
if [[ -f "$REPO1/.loom/docs/restored-doc.md" ]]; then
    pass "(#14012) the still-shipped deleted file was restored by the sync, not pruned away"
else
    fail "(#14012) the still-shipped deleted file was not restored"
fi
if has_entry "$REPO1" ".github/workflows/x.yml"; then
    pass "(#14012) an install-once entry outside the pure-copy surfaces is left untouched"
else
    fail "(#14012) an install-once entry was pruned"
fi
if [[ "$(entry_count "$REPO1")" == "4" ]]; then
    pass "(#14012) exactly the one stale entry was dropped (5 -> 4)"
else
    fail "(#14012) installed_files length is '$(entry_count "$REPO1")', expected 4"
fi

# --- (2) a run with nothing to prune is a byte-level no-op --------------------
#
# The #11680 contract: a resync that changed nothing must not touch the
# tracked manifest, or every host re-commits it forever. After the prune the
# manifest is consistent, so the next run must leave it byte-identical (the
# #11680 no-op keeps the volatile stamp fields; there is nothing left to
# prune).
echo ""
echo "Test group 2: a follow-up run with nothing to prune leaves the manifest byte-identical (#14012, #11680)"
BEFORE_CKSUM="$(cksum < "$REPO1/$META_REL")"
OUT2="$(cd "$REPO1" && bash "$SCRIPT" 2>&1)"
if [[ "$(cksum < "$REPO1/$META_REL")" == "$BEFORE_CKSUM" ]]; then
    pass "(#14012) the manifest is byte-identical after a run with nothing to prune"
else
    fail "(#14012) a no-prune run rewrote the manifest (#11680 churn)"
fi
if ! grep -q "pruned manifest entry" <<<"$OUT2"; then
    pass "(#14012) the follow-up run reports no prune"
else
    fail "(#14012) the follow-up run pruned something that should already be gone"
fi

# --- (3) --dry-run previews without writing ----------------------------------
echo ""
echo "Test group 3: --dry-run prints 'would prune' and does not modify the manifest (#14012)"
REPO3="$(make_fixture prune-dry-run)"
BEFORE="$(cat "$REPO3/$META_REL")"
OUT3="$(cd "$REPO3" && bash "$SCRIPT" --dry-run 2>&1)"
RC3=$?
if grep -q "would prune manifest entry .loom/hooks/retired\.sh" <<<"$OUT3"; then
    pass "(#14012) --dry-run previews the prune with the 'would prune' verb"
else
    fail "(#14012) --dry-run did not preview the prune (out=$OUT3)"
fi
if [[ "$(cat "$REPO3/$META_REL")" == "$BEFORE" ]]; then
    pass "(#14012) --dry-run left the manifest byte-identical"
else
    fail "(#14012) --dry-run MODIFIED the manifest"
fi
if [[ $RC3 -eq 2 ]]; then
    pass "(#14012) a pending prune is reported as drift (exit 2), not 'already in sync'"
else
    fail "(#14012) --dry-run with a pending prune exited $RC3, expected 2 (out=$OUT3)"
fi

# --- (4) the apply does exactly what the preview named -----------------------
#
# The plan is only useful to a consumer if it MATCHES: run the same fixture
# --dry-run, then for real, and assert both name the same single path.
echo ""
echo "Test group 4: the apply prunes exactly what the preview named (#14012)"
REPO4="$(make_fixture prune-match)"
PREVIEW="$(cd "$REPO4" && bash "$SCRIPT" --dry-run 2>&1 | sed -n 's/^  .*would prune[^ ]* manifest entry \([^ ]*\).*/\1/p')"
APPLY="$(cd "$REPO4" && bash "$SCRIPT" 2>&1 | sed -n 's/^  .*pruned[^ ]* *manifest entry \([^ ]*\).*/\1/p')"
if [[ -n "$PREVIEW" && "$PREVIEW" == "$APPLY" ]]; then
    pass "(#14012) preview and apply name the same path ('$PREVIEW')"
else
    fail "(#14012) preview named '$PREVIEW' but apply pruned '$APPLY'"
fi
if ! has_entry "$REPO4" ".loom/hooks/retired.sh" && [[ "$(entry_count "$REPO4")" == "4" ]]; then
    pass "(#14012) the apply dropped exactly the previewed entry"
else
    fail "(#14012) the apply did not drop exactly the previewed entry"
fi

# --- (5) the copy surfaces outside .loom/: one apply run ----------------------
echo ""
echo "Test group 5: one apply run reconciles retired commands, agents and generated skills, and keeps every control (#15475)"
REPO5="$(make_fixture extra-apply)"
add_extra_surfaces "$REPO5"
OUT5="$(cd "$REPO5" && bash "$SCRIPT" 2>&1)"
RC5=$?
if [[ $RC5 -eq 0 ]]; then
    pass "(#15475) the resync run exits 0"
else
    fail "(#15475) the resync run exited $RC5 (out=$OUT5)"
fi
# Both reported entries go in ONE run: one deletes the retired command, the
# other only finds it already absent.
if [[ ! -e "$REPO5/.claude/commands/loom/loom-iteration.md" ]] \
   && grep -q "removed.*commands/loom/loom-iteration\.md" <<<"$OUT5"; then
    pass "(#15475) the retired command still on disk is removed and reported"
else
    fail "(#15475) the retired command on disk was not removed (out=$OUT5)"
fi
if [[ "$(prune_paths "$OUT5")" == "$STALE_SORTED" ]]; then
    pass "(#15475) the run prunes exactly the stale command, agent and skill entries"
else
    fail "(#15475) pruned entries are: $(prune_paths "$OUT5" | tr '\n' ' ')"
fi
if [[ "$(listed_entries "$REPO5")" == "$SURVIVORS_SORTED" ]]; then
    pass "(#15475) installed_files is exactly the survivor list"
else
    fail "(#15475) installed_files differs: $(diff <(printf '%s\n' "$SURVIVORS_SORTED") <(listed_entries "$REPO5") | tr '\n' ' ')"
fi
# A still-shipped file missing locally is a copy gap, not a retirement: the
# walk restores it before the prune runs, and the entry stays.
if [[ "$(cat "$REPO5/.claude/commands/loom/shipped.md" 2>/dev/null)" == "SHIPPED" \
      && "$(cat "$REPO5/.claude/agents/shipped-missing.md" 2>/dev/null)" == "SHIPPED" ]]; then
    pass "(#15475) a still-shipped command and agent missing locally are restored, not pruned"
else
    fail "(#15475) a still-shipped file missing locally was not restored (out=$OUT5)"
fi
if [[ "$(cat "$REPO5/.claude/commands/loom/pinned.md" 2>/dev/null)" == "PINNED" \
      && -L "$REPO5/.claude/commands/loom/linked.md" ]]; then
    pass "(#15475) a pinned and a symlinked retired command are left in place"
else
    fail "(#15475) a pinned or symlinked retired command was removed (out=$OUT5)"
fi
# Generated skills: the marker-aware retirement pass is the only ownership
# evidence, so the removal and the prune travel together.
if [[ ! -e "$REPO5/.agents/skills/loom-retired" ]] \
   && grep -q "removed.*agents-skills/loom-retired/SKILL\.md.*retired generated skill" <<<"$OUT5"; then
    pass "(#15475) a marked retired skill is removed together with its now-empty dir"
else
    fail "(#15475) the marked retired skill was not removed (out=$OUT5)"
fi
if [[ "$(cat "$REPO5/.agents/skills/loom-detached/SKILL.md" 2>/dev/null)" == "mine" \
      && -f "$REPO5/.agents/skills/loom-pinned/SKILL.md" \
      && -L "$REPO5/.agents/skills/loom-linkfile/SKILL.md" \
      && -f "$REPO5/.agents/skills/custom/SKILL.md" ]]; then
    pass "(#15475) a detached, pinned, symlinked and non-loom-* skill are left in place"
else
    fail "(#15475) a skill the retirement pass does not own was removed (out=$OUT5)"
fi
if has_entry "$REPO5" ".agents/skills/loom-gone/SKILL.md"; then
    pass "(#15475) a skill entry already absent before the run is kept: no marker is left to prove it was Loom's"
else
    fail "(#15475) a pre-absent skill entry was pruned without ownership evidence"
fi

# --- (6) preview, apply, and a second apply on those surfaces -----------------
echo ""
echo "Test group 6: --dry-run previews the reconcile and changes nothing, the apply matches it, a second apply is a no-op (#15475)"
REPO6="$(make_fixture extra-preview)"
add_extra_surfaces "$REPO6"
BEFORE6="$(cat "$REPO6/$META_REL")"
OUT6="$(cd "$REPO6" && bash "$SCRIPT" --dry-run 2>&1)"
RC6=$?
if [[ $RC6 -eq 2 ]]; then
    pass "(#15475) a pending reconcile is drift: --dry-run exits 2"
else
    fail "(#15475) --dry-run exited $RC6, expected 2 (out=$OUT6)"
fi
if [[ "$(cat "$REPO6/$META_REL")" == "$BEFORE6" && -z "$(git -C "$REPO6" status --porcelain)" ]]; then
    pass "(#15475) --dry-run leaves the manifest and the whole tree byte-identical"
else
    fail "(#15475) --dry-run modified the tree: $(git -C "$REPO6" status --porcelain | tr '\n' ' ')"
fi
# Entries already absent before the run: the prune is the ONLY change pending
# for them, so the preview has to announce each one.
PREVIEW6="$(would_prune_paths "$OUT6")"
pending_seen=0
for entry in "${PENDING_PRUNES[@]}"; do
    grep -qxF -- "$entry" <<<"$PREVIEW6" && pending_seen=$((pending_seen + 1))
done
if [[ "$pending_seen" -eq "${#PENDING_PRUNES[@]}" ]]; then
    pass "(#15475) --dry-run previews the prune of every entry already absent before the run"
else
    fail "(#15475) --dry-run would prune: $(tr '\n' ' ' <<<"$PREVIEW6") (out=$OUT6)"
fi
if grep -q "would remove.*commands/loom/loom-iteration\.md" <<<"$OUT6" \
   && grep -q "would remove.*agents-skills/loom-retired/SKILL\.md" <<<"$OUT6"; then
    pass "(#15475) --dry-run previews both file removals"
else
    fail "(#15475) --dry-run did not preview the removals (out=$OUT6)"
fi
OUT6B="$(cd "$REPO6" && bash "$SCRIPT" 2>&1)"
# The preview must name the full set of pruned paths (#15478), and the apply
# must drop exactly the stale set.
if [[ "$(printf '%s\n' "$PREVIEW6" | sort)" == "$(prune_paths "$OUT6B")" \
      && "$(prune_paths "$OUT6B")" == "$STALE_SORTED" ]]; then
    pass "(#15475) the preview names the full pruned set, and the apply prunes exactly the stale set"
else
    fail "(#15475) preview='$(tr '\n' ' ' <<<"$PREVIEW6")' apply='$(prune_paths "$OUT6B" | tr '\n' ' ')'"
fi
if [[ "$(listed_entries "$REPO6")" == "$SURVIVORS_SORTED" \
      && ! -e "$REPO6/.claude/commands/loom/loom-iteration.md" \
      && ! -e "$REPO6/.agents/skills/loom-retired/SKILL.md" ]]; then
    pass "(#15475) the apply lands it: the survivor list, with both files removed"
else
    fail "(#15475) the apply did not land what the preview described (out=$OUT6B)"
fi
BEFORE6B="$(cat "$REPO6/$META_REL")"
OUT6C="$(cd "$REPO6" && bash "$SCRIPT" 2>&1)"
if [[ "$(cat "$REPO6/$META_REL")" == "$BEFORE6B" && -z "$(prune_paths "$OUT6C")" ]] \
   && ! grep -q "retired from defaults/, #5981\|retired generated skill" <<<"$OUT6C"; then
    pass "(#15475) a second apply leaves the manifest byte-identical and removes nothing"
else
    fail "(#15475) a second apply was not a no-op (out=$OUT6C)"
fi

# --- (7) the commit advice keeps staging a tracked command deletion -----------
#
# collect_resync_dirt() sends a pure-copy-surface path whose defaults/
# counterpart is gone to RESYNC_RETIRED_PATHS, which the advice never stages
# (#6613). That is right for an unlisted orphan under .loom/ and wrong for a
# retired command: its deletion IS resync output a consumer must commit. So
# the new eligibility lives in the prune alone and never in the shared
# classifier -- this pins that.
echo ""
echo "Test group 7: the --output commit advice still stages the tracked deletion of a retired command (#15475)"
REPO7="$(make_fixture extra-staging)"
add_extra_surfaces "$REPO7"
STAGE7="$WORKDIR/extra-staging-output"
OUT7="$(cd "$REPO7" && bash "$SCRIPT" --output "$STAGE7" 2>&1)"
RC7=$?
if [[ $RC7 -eq 0 ]]; then
    pass "(#15475) the --output apply exits 0"
else
    fail "(#15475) the --output apply exited $RC7 (out=$OUT7)"
fi
if [[ -f "$REPO7/.claude/commands/loom/loom-iteration.md" && ! -e "$STAGE7/.claude/commands/loom/loom-iteration.md" ]]; then
    pass "(#15475) the staged resync deleted the retired command in the staging worktree only"
else
    fail "(#15475) the staged deletion landed in the wrong tree (out=$OUT7)"
fi
# Every `git --literal-pathspecs add --` recipe the run printed (bold/reset codes stripped), with
# spaces around each path so the first and last are matched like the rest.
RECIPES7="$(sed -e $'s/\033\\[[0-9;]*m//g' <<<"$OUT7" | grep -o 'git --literal-pathspecs add -- .*' | tr '\n' ' ')"
if [[ -n "$RECIPES7" ]] \
   && grep -qF -- " .claude/commands/loom/loom-iteration.md " <<<" $RECIPES7 "; then
    pass "(#15475) the staging recipe names the tracked command deletion"
else
    fail "(#15475) the staging recipe dropped the command deletion (recipe='$RECIPES7' out=$OUT7)"
fi

# --- (8) the single-file surfaces: preview, apply, second apply ---------------
echo ""
echo "Test group 8: a retired single-file surface (README, CONFIGURATION, template, rate card) is pruned; --dry-run previews it; a second apply is a no-op (#15719)"
REPO8="$(make_fixture single-reconcile)"
add_single_file_retired "$REPO8"
BEFORE8="$(cat "$REPO8/$META_REL")"
OUT8="$(cd "$REPO8" && bash "$SCRIPT" --dry-run 2>&1)"
RC8=$?
if [[ $RC8 -eq 2 ]]; then
    pass "(#15719) a pending single-file reconcile is drift: --dry-run exits 2"
else
    fail "(#15719) --dry-run exited $RC8, expected 2 (out=$OUT8)"
fi
if [[ "$(cat "$REPO8/$META_REL")" == "$BEFORE8" && -z "$(git -C "$REPO8" status --porcelain)" ]]; then
    pass "(#15719) --dry-run leaves the manifest and the whole tree byte-identical"
else
    fail "(#15719) --dry-run modified the tree: $(git -C "$REPO8" status --porcelain | tr '\n' ' ')"
fi
# The template and the rate card are already absent: the prune is the ONLY
# change pending for them, so the preview has to announce each one. Before
# the fix neither surface was eligible at all, so the preview was silent.
PREVIEW8="$(would_prune_paths "$OUT8")"
pending8=0
for entry in "${SINGLE_PENDING_PRUNES[@]}"; do
    grep -qxF -- "$entry" <<<"$PREVIEW8" && pending8=$((pending8 + 1))
done
if [[ "$pending8" -eq "${#SINGLE_PENDING_PRUNES[@]}" ]]; then
    pass "(#15719) --dry-run previews the prune of every already-absent single-file entry"
else
    fail "(#15719) --dry-run would prune: $(tr '\n' ' ' <<<"$PREVIEW8") (out=$OUT8)"
fi
# The #5264 pair is still on disk at preview time (#15478, as in group 6):
# the preview names the removal, not the prune it will make possible.
if grep -q "would remove.*\.claude/README\.md" <<<"$OUT8" \
   && grep -q "would remove.*\.github/CONFIGURATION\.md" <<<"$OUT8"; then
    pass "(#15719) --dry-run previews the removal of both retired #5264 files"
else
    fail "(#15719) --dry-run did not preview the #5264 removals (out=$OUT8)"
fi
OUT8B="$(cd "$REPO8" && bash "$SCRIPT" 2>&1)"
RC8B=$?
if [[ $RC8B -eq 0 ]]; then
    pass "(#15719) the apply exits 0"
else
    fail "(#15719) the apply exited $RC8B (out=$OUT8B)"
fi
if grep -q "removed.*\.claude/README\.md.*retired from defaults/" <<<"$OUT8B" \
   && grep -q "removed.*\.github/CONFIGURATION\.md.*retired from defaults/" <<<"$OUT8B"; then
    pass "(#15719) the retired #5264 pair still on disk is removed and reported"
else
    fail "(#15719) the retired #5264 pair was not removed (out=$OUT8B)"
fi
if [[ "$(prune_paths "$OUT8B")" == "$SINGLE_STALE_SORTED" ]]; then
    pass "(#15719) the apply prunes exactly the four single-file entries and the stale hook"
else
    fail "(#15719) pruned entries are: $(prune_paths "$OUT8B" | tr '\n' ' ')"
fi
if [[ -z "$(comm -23 <(printf '%s\n' "$PREVIEW8") <(prune_paths "$OUT8B"))" ]]; then
    pass "(#15719) the apply prunes everything the preview named"
else
    fail "(#15719) preview='$(tr '\n' ' ' <<<"$PREVIEW8")' apply='$(prune_paths "$OUT8B" | tr '\n' ' ')'"
fi
if [[ "$(listed_entries "$REPO8")" == "$SINGLE_SURVIVORS_SORTED" ]]; then
    pass "(#15719) installed_files is exactly the survivor list"
else
    fail "(#15719) installed_files differs: $(diff <(printf '%s\n' "$SINGLE_SURVIVORS_SORTED") <(listed_entries "$REPO8") | tr '\n' ' ')"
fi
if [[ ! -e "$REPO8/.claude/README.md" && ! -e "$REPO8/.github/CONFIGURATION.md" ]]; then
    pass "(#15719) both retired #5264 files are gone from disk"
else
    fail "(#15719) a retired #5264 file survived the removal pass"
fi
BEFORE8C="$(cat "$REPO8/$META_REL")"
OUT8C="$(cd "$REPO8" && bash "$SCRIPT" 2>&1)"
if [[ "$(cat "$REPO8/$META_REL")" == "$BEFORE8C" && -z "$(prune_paths "$OUT8C")" ]] \
   && ! grep -q "retired from defaults/, #5981" <<<"$OUT8C"; then
    pass "(#15719) a second apply leaves the manifest byte-identical and removes nothing"
else
    fail "(#15719) a second apply was not a no-op (out=$OUT8C)"
fi

# --- (9) the single-file surfaces: every kept quadrant ------------------------
#
# Each of the three prune conditions gets one single-file entry that must
# stop it: a still-shipped source (condition 3, both gates), a file still on
# disk because the consumer pinned it (condition 2), and a file the sync
# restores before the prune runs (condition 2, after the restore).
echo ""
echo "Test group 9: a still-shipped, pinned, or restored single-file entry is never pruned (#15719)"
REPO9="$(make_fixture single-kept)"
add_single_file_kept "$REPO9"
OUT9="$(cd "$REPO9" && bash "$SCRIPT" 2>&1)"
RC9=$?
if [[ $RC9 -eq 0 ]]; then
    pass "(#15719) the resync run exits 0"
else
    fail "(#15719) the resync run exited $RC9 (out=$OUT9)"
fi
# make_fixture()'s own stale hook is pruned here as in group 1; what must
# NOT happen is any single-file entry joining it, or any file removal.
single_pruned9="$(comm -12 <(printf '%s\n' "${SINGLE_FILE_ENTRIES[@]}" | sort) <(prune_paths "$OUT9"))"
if [[ -z "$single_pruned9" ]] && ! grep -q "removed.*retired from defaults/" <<<"$OUT9"; then
    pass "(#15719) no single-file entry is pruned and no single-file surface is removed on the control fixture"
else
    fail "(#15719) the control fixture lost: $(tr '\n' ' ' <<<"$single_pruned9") (out=$OUT9)"
fi
kept9=0
for entry in "${SINGLE_FILE_ENTRIES[@]}"; do
    has_entry "$REPO9" "$entry" && kept9=$((kept9 + 1))
done
if [[ "$kept9" -eq "${#SINGLE_FILE_ENTRIES[@]}" ]]; then
    pass "(#15719) all four single-file entries are still listed"
else
    fail "(#15719) only $kept9 of ${#SINGLE_FILE_ENTRIES[@]} single-file entries survived: $(listed_entries "$REPO9" | tr '\n' ' ')"
fi
# Destination gate: a consumer that never got the file is not force-populated,
# and a copy gap is not a retirement.
if [[ ! -e "$REPO9/.claude/README.md" ]]; then
    pass "(#15719) a still-shipped README missing locally is left missing (destination-gated), and kept"
else
    fail "(#15719) the destination-gated README was force-populated"
fi
# The pin is honoured by the retirement pass, so the file survives and so
# does its entry.
if [[ "$(cat "$REPO9/.github/CONFIGURATION.md" 2>/dev/null)" == "LOCAL FORK" ]] \
   && grep -q "skipped.*\.github/CONFIGURATION\.md.*pinned" <<<"$OUT9"; then
    pass "(#15719) a pinned retired CONFIGURATION.md is left in place, and kept"
else
    fail "(#15719) the pinned retired CONFIGURATION.md was removed (out=$OUT9)"
fi
# Unconditional rate card: the sync restores it before the prune runs.
if [[ "$(cat "$REPO9/.loom/pricing.json" 2>/dev/null)" == '{"models": {}}' ]] \
   && grep -q "created.*\.loom/pricing\.json" <<<"$OUT9"; then
    pass "(#15719) a still-shipped rate card missing locally is restored, not pruned"
else
    fail "(#15719) the still-shipped rate card was not restored (out=$OUT9)"
fi
if [[ "$(cat "$REPO9/.loom/README.md" 2>/dev/null)" == "SHIPPED TEMPLATE" ]]; then
    pass "(#15719) the still-shipped .loom/README.md template is left in place"
else
    fail "(#15719) the .loom/README.md template was lost (out=$OUT9)"
fi
if has_entry "$REPO9" ".github/workflows/x.yml"; then
    pass "(#15719) an install-once entry is still untouched next to the single-file surfaces"
else
    fail "(#15719) an install-once entry was pruned"
fi

# --- (10) a retirement the same run performs: preview == apply ----------------
#
# remove_retired_files() only REPORTS under --dry-run and leaves the file in
# place, so when prune_stale_manifest_entries() classifies a moment later the
# file is still on disk and its entry looked present: the preview named the
# `would remove` but not the `would prune` the apply does for the same
# retirement, and counted one removal fewer (#15478).
#
# make_retired_fixture <name>
#   The consumer shape of make_fixture(), with exactly ONE pending change:
#   the retirement of an ordinary hook -- its source is gone from defaults/,
#   it is listed in defaults/.loom-retired.list, and its tracked installed
#   copy is still on disk and still listed in installed_files. Nothing else
#   drifts, so the summary counts are exact.
#
#   Two more retired-listed hooks ride along as controls. The retirement pass
#   skips both, so the prune must leave their entries alone while their files
#   survive: `pinned.sh` is pinned in .loom/resync-ignore, and `linked.sh` is
#   a dangling destination symlink.
make_retired_fixture() {
    local name="$1"
    local consumer="$WORKDIR/$name" src="$WORKDIR/$name-src"
    rm -rf "$consumer" "$src"

    mkdir -p "$src/defaults/hooks"
    printf 'A\n' > "$src/defaults/hooks/keeper.sh"
    chmod +x "$src/defaults/hooks/keeper.sh"
    printf '%s\n' hooks/old.sh hooks/pinned.sh hooks/linked.sh > "$src/defaults/.loom-retired.list"
    printf '{\n  "version": "1.2.3"\n}\n' > "$src/package.json"
    git -C "$src" init -q
    git -C "$src" add -A >/dev/null 2>&1
    git -C "$src" commit -qm "source" >/dev/null 2>&1

    mkdir -p "$consumer/.loom/hooks"
    git -C "$consumer" init -q
    printf 'A\n' > "$consumer/.loom/hooks/keeper.sh"
    printf 'OLD\n' > "$consumer/.loom/hooks/old.sh"
    printf 'PINNED\n' > "$consumer/.loom/hooks/pinned.sh"
    ln -s missing-target.sh "$consumer/.loom/hooks/linked.sh"
    printf '%s\n' hooks/pinned.sh > "$consumer/.loom/resync-ignore"
    printf '%s\n' "$src" > "$consumer/.loom/loom-source-path"
    printf '{\n  "loom_version": "0.19.100",\n  "loom_commit": "aaaaaaaabbbbbbbbccccccccddddddddeeeeeeee",\n  "install_date": "2020-01-01",\n  "loom_source": "%s",\n  "installed_files": [\n    ".loom/hooks/keeper.sh",\n    ".loom/hooks/old.sh",\n    ".loom/hooks/pinned.sh",\n    ".loom/hooks/linked.sh"\n  ]\n}\n' \
        "$src" > "$consumer/$META_REL"
    git -C "$consumer" add -A >/dev/null 2>&1
    git -C "$consumer" commit -qm "chore: install Loom v0.19.100" >/dev/null 2>&1
    echo "$consumer"
}

# summary_removed <resync output>  -- the removed count of the summary line,
#   read the same way for a preview ("2 would be removed") and an apply
#   ("2 removed")
summary_removed() {
    sed -n 's/^\[resync\] .*[0-9]* file(s) \(would be \)\{0,1\}updated, \([0-9]*\) \(would be \)\{0,1\}removed,.*/\2/p' <<<"$1"
}

# pruned_entries <resync output>  -- every manifest entry the run pruned or
#   would prune, sorted
pruned_entries() {
    sed -n 's/^  *\(would \)\{0,1\}prune[d]* *manifest entry \([^ ]*\).*/\2/p' <<<"$1" | sort
}

echo ""
echo "Test group 10: --dry-run previews and counts the prune of a retired file the same run would remove (#15478)"
REPO10="$(make_retired_fixture retire-preview)"
BEFORE10="$(cat "$REPO10/$META_REL")"
OUT10="$(cd "$REPO10" && bash "$SCRIPT" --dry-run 2>&1)"
RC10=$?
if [[ $RC10 -eq 2 ]]; then
    pass "(#15478) --dry-run exits 2: the retirement is drift"
else
    fail "(#15478) --dry-run exited $RC10, expected 2 (out=$OUT10)"
fi
if grep -q "would remove hooks/old\.sh" <<<"$OUT10"; then
    pass "(#15478) --dry-run previews the removal of the retired hook"
else
    fail "(#15478) --dry-run did not preview the removal (out=$OUT10)"
fi
if grep -q "would prune manifest entry \.loom/hooks/old\.sh" <<<"$OUT10"; then
    pass "(#15478) --dry-run previews the prune of that hook's manifest entry"
else
    fail "(#15478) --dry-run did not preview the prune (out=$OUT10)"
fi
if [[ "$(cat "$REPO10/$META_REL")" == "$BEFORE10" && -z "$(git -C "$REPO10" status --porcelain)" ]]; then
    pass "(#15478) --dry-run leaves the manifest and the whole tree byte-identical"
else
    fail "(#15478) --dry-run modified the tree: $(git -C "$REPO10" status --porcelain | tr '\n' ' ')"
fi
# The apply runs on the SAME fixture, straight after the preview that
# changed nothing: the two reports describe one retirement.
OUT10B="$(cd "$REPO10" && bash "$SCRIPT" 2>&1)"
RC10B=$?
if [[ $RC10B -eq 0 ]]; then
    pass "(#15478) the apply on the same fixture exits 0"
else
    fail "(#15478) the apply exited $RC10B (out=$OUT10B)"
fi
if grep -q "removed.*hooks/old\.sh.*retired from defaults/, #5981" <<<"$OUT10B" \
   && grep -q "pruned.*manifest entry \.loom/hooks/old\.sh" <<<"$OUT10B"; then
    pass "(#15478) the apply removes the hook and prunes its entry"
else
    fail "(#15478) the apply did not remove the hook and prune its entry (out=$OUT10B)"
fi
PREVIEW10_REMOVED="$(summary_removed "$OUT10")"
APPLY10_REMOVED="$(summary_removed "$OUT10B")"
if [[ -n "$PREVIEW10_REMOVED" && "$PREVIEW10_REMOVED" == "$APPLY10_REMOVED" ]]; then
    pass "(#15478) preview and apply report the same removed count ('$PREVIEW10_REMOVED')"
else
    fail "(#15478) removed count differs: preview '$PREVIEW10_REMOVED', apply '$APPLY10_REMOVED'"
fi
if [[ "$PREVIEW10_REMOVED" == "2" && "$APPLY10_REMOVED" == "2" ]]; then
    pass "(#15478) both count two removals for the one retirement: the file and its entry"
else
    fail "(#15478) removed count: preview '$PREVIEW10_REMOVED', apply '$APPLY10_REMOVED', expected 2 and 2"
fi
if [[ "$(pruned_entries "$OUT10")" == ".loom/hooks/old.sh" && "$(pruned_entries "$OUT10B")" == ".loom/hooks/old.sh" ]]; then
    pass "(#15478) preview and apply each prune exactly the retired hook's entry"
else
    fail "(#15478) pruned entries: preview '$(pruned_entries "$OUT10" | tr '\n' ' ')' apply '$(pruned_entries "$OUT10B" | tr '\n' ' ')'"
fi
if [[ ! -e "$REPO10/.loom/hooks/old.sh" ]] && ! has_entry "$REPO10" ".loom/hooks/old.sh"; then
    pass "(#15478) the hook is gone from disk and from installed_files"
else
    fail "(#15478) the hook or its entry survived the apply"
fi
if [[ "$(cat "$REPO10/.loom/hooks/pinned.sh" 2>/dev/null)" == "PINNED" && -L "$REPO10/.loom/hooks/linked.sh" ]] \
   && has_entry "$REPO10" ".loom/hooks/pinned.sh" && has_entry "$REPO10" ".loom/hooks/linked.sh"; then
    pass "(#15478) the pinned and the symlinked retired hook survive with their entries"
else
    fail "(#15478) a pinned or symlinked retired hook, or its entry, did not survive (out=$OUT10B)"
fi
if [[ "$(jq -r '.installed_files[]' "$REPO10/$META_REL" 2>/dev/null | sort | tr '\n' ' ')" \
      == ".loom/hooks/keeper.sh .loom/hooks/linked.sh .loom/hooks/pinned.sh " ]]; then
    pass "(#15478) installed_files is exactly the three survivors"
else
    fail "(#15478) installed_files is: $(jq -r '.installed_files[]' "$REPO10/$META_REL" 2>/dev/null | tr '\n' ' ')"
fi
# install-metadata.json is tracked, so a prune is commit-visible dirt: every
# tracked change the apply makes has to be one the preview announced.
if [[ "$(git -C "$REPO10" status --porcelain --untracked-files=no)" == $' D .loom/hooks/old.sh\n M .loom/install-metadata.json' ]]; then
    pass "(#15478) the apply's tracked changes are exactly the announced hook deletion and the manifest"
else
    fail "(#15478) tracked changes after the apply: $(git -C "$REPO10" status --porcelain --untracked-files=no | tr '\n' ' ')"
fi

# --- (11) a removal that fails keeps its entry --------------------------------
#
# The preview cannot foresee a failed removal, and the apply must not assume
# one: the retirement pass approved this hook, but `rm -f` cannot remove a
# directory, so the path is still on disk when the prune classifies and the
# entry has to stay. An entry is dropped on what the apply DID, never on what
# the retirement pass set out to do.
echo ""
echo "Test group 11: a retired file the apply fails to remove keeps its manifest entry (#15478)"
REPO11="$(make_retired_fixture retire-failure)"
rm "$REPO11/.loom/hooks/old.sh"
mkdir "$REPO11/.loom/hooks/old.sh"
printf 'INNER\n' > "$REPO11/.loom/hooks/old.sh/inner.txt"
git -C "$REPO11" add -A >/dev/null 2>&1
git -C "$REPO11" commit -q --amend -m "chore: install Loom v0.19.100" >/dev/null 2>&1
OUT11="$(cd "$REPO11" && bash "$SCRIPT" 2>&1)"
RC11=$?
if [[ $RC11 -eq 1 ]]; then
    pass "(#15478) the apply exits 1: the removal failed"
else
    fail "(#15478) the apply exited $RC11, expected 1 (out=$OUT11)"
fi
if grep -q "failed to remove retired file hooks/old\.sh" <<<"$OUT11"; then
    pass "(#15478) the failure is reported, naming the hook"
else
    fail "(#15478) the failed removal was not reported (out=$OUT11)"
fi
if [[ -z "$(pruned_entries "$OUT11")" ]]; then
    pass "(#15478) no manifest entry is pruned"
else
    fail "(#15478) the apply pruned: $(pruned_entries "$OUT11" | tr '\n' ' ')"
fi
if [[ -d "$REPO11/.loom/hooks/old.sh" ]] && has_entry "$REPO11" ".loom/hooks/old.sh"; then
    pass "(#15478) the path and its manifest entry are both left in place"
else
    fail "(#15478) the failed removal lost its path or its entry"
fi

# --- (12) a planned removal is still held to the upstream retirement -----------
#
# The --dry-run relaxation of the on-disk check must not loosen the other
# criterion: a listed hook whose source defaults/ still ships is removed by
# the retirement pass, but to the prune it is a copy gap, not a retirement,
# so neither run drops its entry.
echo ""
echo "Test group 12: a retired-listed hook that is still shipped upstream is removed, and its entry is kept (#15478)"
REPO12="$(make_retired_fixture retire-shipped)"
SRC12="$(cat "$REPO12/.loom/loom-source-path")"
printf 'SHIPPED\n' > "$SRC12/defaults/hooks/shipped.sh"
printf '%s\n' hooks/shipped.sh >> "$SRC12/defaults/.loom-retired.list"
git -C "$SRC12" add -A >/dev/null 2>&1
git -C "$SRC12" commit -qm "still-shipped listed hook" >/dev/null 2>&1
printf 'SHIPPED\n' > "$REPO12/.loom/hooks/shipped.sh"
jq '.installed_files += [".loom/hooks/shipped.sh"]' "$REPO12/$META_REL" > "$REPO12/$META_REL.extra"
mv "$REPO12/$META_REL.extra" "$REPO12/$META_REL"
git -C "$REPO12" add -A >/dev/null 2>&1
git -C "$REPO12" commit -q --amend -m "chore: install Loom v0.19.100" >/dev/null 2>&1
OUT12="$(cd "$REPO12" && bash "$SCRIPT" --dry-run 2>&1)"
OUT12B="$(cd "$REPO12" && bash "$SCRIPT" 2>&1)"
RC12B=$?
if grep -q "would remove hooks/shipped\.sh" <<<"$OUT12" \
   && ! grep -q "would prune manifest entry \.loom/hooks/shipped\.sh" <<<"$OUT12"; then
    pass "(#15478) --dry-run previews the removal but no prune for the still-shipped hook"
else
    fail "(#15478) --dry-run mishandled the still-shipped hook (out=$OUT12)"
fi
if [[ $RC12B -eq 0 ]] && grep -q "removed.*hooks/shipped\.sh.*retired from defaults/, #5981" <<<"$OUT12B" \
   && has_entry "$REPO12" ".loom/hooks/shipped.sh"; then
    pass "(#15478) the apply removes the still-shipped hook and keeps its entry"
else
    fail "(#15478) the apply mishandled the still-shipped hook (out=$OUT12B)"
fi
if [[ "$(pruned_entries "$OUT12")" == ".loom/hooks/old.sh" && "$(pruned_entries "$OUT12B")" == ".loom/hooks/old.sh" ]]; then
    pass "(#15478) preview and apply still prune exactly the retired hook's entry"
else
    fail "(#15478) pruned entries: preview '$(pruned_entries "$OUT12" | tr '\n' ' ')' apply '$(pruned_entries "$OUT12B" | tr '\n' ' ')'"
fi

# --- (13) the same parity in --output staging mode -----------------------------
#
# There WRITE_ROOT is the disposable staging worktree, not the consumer, so
# the recorded destination has to be relative to THAT root for the prune to
# match it against the manifest entry.
echo ""
echo "Test group 13: --output staging mode previews and applies the same prune (#15478)"
REPO13="$(make_retired_fixture retire-staging)"
STAGE13="$WORKDIR/retire-staging-output"
OUT13="$(cd "$REPO13" && bash "$SCRIPT" --dry-run --output "$STAGE13-dry" 2>&1)"
RC13=$?
OUT13B="$(cd "$REPO13" && bash "$SCRIPT" --output "$STAGE13" 2>&1)"
RC13B=$?
if [[ $RC13 -eq 2 ]] && grep -q "would prune manifest entry \.loom/hooks/old\.sh" <<<"$OUT13" \
   && [[ ! -e "$STAGE13-dry" && -z "$(git -C "$REPO13" status --porcelain)" ]]; then
    pass "(#15478) a staged --dry-run previews the prune and leaves no residue"
else
    fail "(#15478) the staged --dry-run exited $RC13 (out=$OUT13)"
fi
if [[ $RC13B -eq 0 && "$(pruned_entries "$OUT13")" == "$(pruned_entries "$OUT13B")" \
      && "$(summary_removed "$OUT13")" == "$(summary_removed "$OUT13B")" ]]; then
    pass "(#15478) the staged preview and apply name the same prune and removed count"
else
    fail "(#15478) staged preview '$(summary_removed "$OUT13")'/'$(pruned_entries "$OUT13" | tr '\n' ' ')' vs apply '$(summary_removed "$OUT13B")'/'$(pruned_entries "$OUT13B" | tr '\n' ' ')'"
fi
if [[ ! -e "$STAGE13/.loom/hooks/old.sh" ]] && ! has_entry "$STAGE13" ".loom/hooks/old.sh" \
   && [[ -f "$REPO13/.loom/hooks/old.sh" ]] && has_entry "$REPO13" ".loom/hooks/old.sh"; then
    pass "(#15478) the staged apply drops the hook and its entry in the staging worktree only"
else
    fail "(#15478) the staged apply landed in the wrong tree (out=$OUT13B)"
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
