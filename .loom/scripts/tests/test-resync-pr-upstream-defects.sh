#!/usr/bin/env bash
# test-resync-pr-upstream-defects.sh - Behavioral coverage for issue #16050.
#
# THE FAILURE MODE THIS GUARDS AGAINST
#
# On 2026-11-28 the same `chore: resync installed Loom surfaces` content drew
# opposite Judge verdicts in three consumer repos. One run verified every
# copied file against the upstream release and approved. Two requested changes
# for defects INSIDE upstream-matching installed files; Doctor correctly
# refused to edit installed copies (the next resync reverts that), routed both
# PRs to the operator, and they sat there until they conflicted with main.
# Operator ruling (2026-11-29): a defect in a file that matches upstream does
# not block a resync PR -- it is filed on 2AMLogic/loom and the PR is approved.
#
# WHAT THIS SUITE DOES
#
# resync-pr-upstream-defects.md ships the `resync_pr_scope()` classifier once;
# judge.md and doctor.md only carry a load gate pointing at it (#16060: an
# always-loaded section is a tax on every dispatch). Deliberately not a
# prose-existence assertion: this suite
#   1. extracts the classifier from the shared file and RUNS it on fixture
#      change lists (hermetic git fixtures, no forge),
#   2. asserts the generated skill twin matches it and that neither role
#      carries a second copy, so the roles cannot drift apart again. The twin
#      is every page generate-agent-skills emits for a role, in reading order:
#      once the page passes MAX_REF_BYTES it is split into -part2, -part3, ...
#      (#17988), and each part is still that twin,
#   3. asserts the classifier's surface table has not drifted from
#      land-resync-commit.sh's is_resync_surface_path() -- the same parity the
#      Rust resync_surface_parity_tests.rs already holds between the two
#      scripts -- so a surface added to one is a visible drift, not a gap,
#   4. runs the REAL resync-installed.sh dry-run the role text prescribes, from
#      a linked worktree, pinning the flags: --output is what makes a dry-run
#      legal there (#4563 refuses the bare form); exit 0 is the byte-match
#      verdict, and on exit 2 the listed would-update/would-remove/blocked
#      lines decide, because a manifest prune alone also exits 2 (#16286),
#   5. runs the recipe's own step 2 and rm, verbatim, with its one named scratch
#      parent bound to a fresh directory and an empty TMPDIR to read back
#      (#16243): the parent is gone afterwards on either exit code, nothing
#      anonymous is left behind, and the printed rc is still the dry-run's.
#
#   6. (#16491) runs the settings.json proof for real: a modified
#      .claude/settings.json is MANAGED only when the release's own installer,
#      replayed on the diff base, reproduces it; paired faithful/mixed
#      fixtures. (#17157) a hook pinned in .loom/resync-ignore is in the replay
#      like a byte-copy of the release's, and nothing else changes.
#
#   7. (#17039) runs the title trigger. The rule is loaded by the title, and
#      until 2026-12-06 it named the versionless form alone: Doctor declined
#      the waiver on four daemon-titled PRs and routed them to the operator.
#      The shipped resync_pr_title() is run on both forms and on lookalikes,
#      the recipe's own title step is run with gh stubbed, and a fixture PR
#      per title form gets the same waiver decision from the real classifier
#      and dry-run -- while a daemon-titled PR that fails either proof still
#      gets none.
#
#   8. (#17282) runs a removed generated skill through the classifier, paired
#      faithful/refused fixtures: retire_agent_skills() derives the retirement
#      (installed minus shipped, proven by the marker in the file), and
#      .loom-retired.list carries no entry for it (#16670), so the classifier
#      mirrors that predicate. A PR whose removal the release's own dry-run
#      names is then waived end to end; a hand-deleted consumer skill is not.
#
#   9. (#17293) holds the classifier's pin matching to the installer's own
#      is_ignored(), run on the same pin file: the installer honours an entry
#      with one leading "./" and then one leading ".loom/" stripped (#6515),
#      and the classifier compared it verbatim, so a ".loom/"-prefixed pin
#      held the installer back from retiring a skill while the classifier
#      read the deletion PAYLOAD. Paired with the real dry-run, which refuses
#      that removal at the base; end to end, the PR is no longer waived.
#
#  10. (#17295) runs the other pin call site against the same predicate:
#      resync_agent_skills() pins a skill as "agents-skills/<name>/SKILL.md",
#      a spelling _resync_hit never tried, so a pinned fork read PAYLOAD and
#      its hand overwrite was waived. Paired with the real dry-run, which
#      skips the pinned fork at the base; end to end, the PR is no longer
#      waived.
#
#  11. (#17896) runs a removed page beside a SKILL.md through the classifier
#      the same way: since #17871 retire_agent_skills() also deletes a
#      marker-carrying page the release no longer generates, under a skill
#      that still ships or not. The classifier vouches for it only where that
#      release's own installer defines the removal; a release from before
#      #17871, a page still shipped, a base copy that is not a marker-carrying
#      regular file, a skill the installer leaves alone, or a pin all refuse.
#
#  12. (#17987) gates the changed-file listing before the classifier: gh's own
#      exit status, a status and filename on every row, and a row count equal
#      to the PR's changed_files, checked by
#      the shipped resync_pr_listing and by the recipe's own step 1 run with gh
#      stubbed to fail part-way, to answer short, and to miscount. Until then
#      the listing was piped straight into the classifier, and a partial one
#      read RESYNC_PR_SCOPE=clean over the rows that did arrive.
#
# Usage: ./.loom/scripts/tests/test-resync-pr-upstream-defects.sh

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"

# Installed layout (.loom/scripts/tests -> two `..` to repo root) vs. this
# source repo (defaults/scripts/tests -> one `..`). Probe both (#6725).
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../../.claude/commands/loom" && pwd)"
    SKILLS_DIR="$(cd "$SCRIPTS_DIR/../../.agents/skills" && pwd)"
else
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../.claude/commands/loom" && pwd)"
    SKILLS_DIR="$(cd "$SCRIPTS_DIR/../.agents/skills" && pwd)"
fi
JUDGE_RAW_MD="$PROMPT_DIR/judge.md"
DOCTOR_RAW_MD="$PROMPT_DIR/doctor.md"
JUDGE_RAW_SKILL="$SKILLS_DIR/loom-judge/SKILL.md"
DOCTOR_RAW_SKILL="$SKILLS_DIR/loom-doctor/SKILL.md"
SHARED_MD="$PROMPT_DIR/resync-pr-upstream-defects.md"
JUDGE_SHARED_PAGE="$SKILLS_DIR/loom-judge/references/resync-pr-upstream-defects.md"
DOCTOR_SHARED_PAGE="$SKILLS_DIR/loom-doctor/references/resync-pr-upstream-defects.md"
LAND_RESYNC="$SCRIPTS_DIR/land-resync-commit.sh"
RESYNC="$SCRIPTS_DIR/resync-installed.sh"

source "$TEST_DIR/lib/assert.sh"

for f in "$JUDGE_RAW_MD" "$DOCTOR_RAW_MD" "$JUDGE_RAW_SKILL" "$DOCTOR_RAW_SKILL" "$SHARED_MD" "$JUDGE_SHARED_PAGE" "$DOCTOR_SHARED_PAGE" "$LAND_RESYNC" "$RESYNC"; do
    [[ -f "$f" ]] || { echo "FATAL: subject not found: $f" >&2; exit 1; }
done

# shared_pages <skill> -- every page generate-agent-skills emits for the shared
# reference under <skill>, in reading order: resync-pr-upstream-defects.md,
# then each part the generator split out of it once it passed MAX_REF_BYTES
# (-part2, -part3, ...; #17988), by number.
shared_pages() {
    local base="$SKILLS_DIR/$1/references/resync-pr-upstream-defects" f n
    echo "$base.md"
    for f in "$base"-part*.md; do
        [[ -f "$f" ]] || continue
        n="${f##*-part}"
        [[ "$n" =~ ^[0-9]+\.md$ ]] || continue
        printf '%s\t%s\n' "${n%.md}" "$f"
    done | sort -n | cut -f2
}

JUDGE_SECTION='## Mechanical Resync PRs in a Consumer Repo (#16050)'
DOCTOR_SECTION='### Resync PR whose findings are all in upstream-matching files (#16050)'

# fence_with <file> <marker> -- the first ```bash fence in <file> that contains
# <marker>, verbatim. Empty when there is none.
fence_with() {
    awk -v m="$2" '
        !infence && /^```bash$/ { infence = 1; hit = 0; buf = ""; next }
        infence && /^```$/ { if (hit) { printf "%s", buf; exit }; infence = 0; next }
        infence { if (index($0, m)) hit = 1; buf = buf $0 "\n" }
    ' "$1"
}

# section_of <file> <header line> -- from the header line (exclusive) up to the
# next heading of the same or a higher level.
section_of() {
    awk -v h="$2" '
        !insec && $0 == h { insec = 1; next }
        insec && /^## / { exit }
        insec && h ~ /^### / && /^### / { exit }
        insec { print }
    ' "$1"
}

# =====================================================================
# 1. Extract the shipped classifier and run it
# =====================================================================
echo "classifier"
SHARED_FN="$(fence_with "$SHARED_MD" 'resync_pr_scope() {')"
if [[ -z "$SHARED_FN" ]]; then
    echo "FATAL: could not extract resync_pr_scope() from resync-pr-upstream-defects.md" >&2
    exit 1
fi
pass "extracted the shipped resync_pr_scope() fence from resync-pr-upstream-defects.md"
if ! bash -n <(printf '%s' "$SHARED_FN"); then
    echo "FATAL: the shipped resync_pr_scope() block is not valid bash" >&2
    exit 1
fi
pass "the shipped resync_pr_scope() block parses as bash"
# shellcheck disable=SC1090
eval "$SHARED_FN"

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resync-pr.XXXXXX")"
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT
JUDGE_MD="$WORKDIR/judge-bundle.md"
DOCTOR_MD="$WORKDIR/doctor-bundle.md"
JUDGE_SKILL="$WORKDIR/judge-skill-bundle.md"
DOCTOR_SKILL="$WORKDIR/doctor-skill-bundle.md"
cp "$JUDGE_RAW_MD" "$JUDGE_MD"
cat "$DOCTOR_RAW_MD" "$PROMPT_DIR/doctor-worktree.md" "$PROMPT_DIR/doctor-resync-gate.md" > "$DOCTOR_MD"
cp "$JUDGE_RAW_SKILL" "$JUDGE_SKILL"
cat "$DOCTOR_RAW_SKILL" "$SKILLS_DIR/loom-doctor/references/doctor-worktree.md" "$SKILLS_DIR/loom-doctor/references/doctor-resync-gate.md" > "$DOCTOR_SKILL"
# The two skill twins, one bundle per role: every page shared_pages lists for
# it, in reading order, a blank line between pages. A fence is never split
# across pages (the generator keeps each fenced block whole), so a bundle reads
# as the one page the source is.
SHARED_SKILL="$WORKDIR/judge-shared-skill-bundle.md"
DOCTOR_SHARED_SKILL="$WORKDIR/doctor-shared-skill-bundle.md"
# bundle_pages -- stdin: one page path per line; stdout: their contents.
bundle_pages() { local f; while read -r f; do cat "$f"; echo; done; }
shared_pages loom-judge | bundle_pages > "$SHARED_SKILL"
shared_pages loom-doctor | bundle_pages > "$DOCTOR_SHARED_SKILL"
# The list is the page, then its parts by number, and nothing else that
# happens to share the stem: this tree's single page does not exercise that.
assert_eq "resync-pr-upstream-defects.md
resync-pr-upstream-defects-part2.md
resync-pr-upstream-defects-part10.md" "$(
    d="$WORKDIR/pages/loom-judge/references"; mkdir -p "$d"
    touch "$d/resync-pr-upstream-defects-part10.md" "$d/resync-pr-upstream-defects.md" \
          "$d/resync-pr-upstream-defects-partners.md" "$d/resync-pr-upstream-defects-part2.md"
    SKILLS_DIR="$WORKDIR/pages" shared_pages loom-judge | sed 's|.*/||')" "shared_pages lists the page, then its parts by number, and no other file"
export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.com
export GIT_COMMITTER_NAME=test GIT_COMMITTER_EMAIL=test@example.com

# A tree of the upstream release: what `tar -xz` of the Loom tarball gives
# you. defaults/roles/*.md are symlinks upstream, so the fixture mirrors that.
REL="$WORKDIR/release"
mkdir -p "$REL/defaults/hooks" "$REL/defaults/scripts/lib" "$REL/defaults/roles" \
         "$REL/defaults/docs" "$REL/defaults/.claude/commands/loom" \
         "$REL/defaults/.claude" "$REL/defaults/.github" "$REL/defaults/.agents/skills/loom-judge"
printf 'guard\n' > "$REL/defaults/hooks/guard.sh"
printf 'tool\n' > "$REL/defaults/scripts/tool.sh"
printf 'judge\n' > "$REL/defaults/.claude/commands/loom/judge.md"
ln -s ../.claude/commands/loom/judge.md "$REL/defaults/roles/judge.md"
printf 'skill\n' > "$REL/defaults/.agents/skills/loom-judge/SKILL.md"
printf 'doc\n' > "$REL/defaults/docs/d.md"
printf 'readme\n' > "$REL/defaults/.claude/README.md"
printf 'configuration\n' > "$REL/defaults/.github/CONFIGURATION.md"
printf '{}\n' > "$REL/defaults/pricing.json"
printf '# Retired payload files\nscripts/status.sh  # gone since v9\nhooks/old.sh\n' > "$REL/defaults/.loom-retired.list"

# The PR head: the directory the checked-out PR would be. .loom/resync-ignore
# is absent unless a case adds it.
HEADROOT="$WORKDIR/head"
mkdir -p "$HEADROOT/.loom"
git -C "$HEADROOT" init -q -b main
git -C "$HEADROOT" commit -q --allow-empty -m base
HTIP="$(git -C "$HEADROOT" rev-parse HEAD)"

# scope <head-root> <tsv> -- run the SHIPPED classifier over a change list
scope() { printf '%s\n' "$2" | resync_pr_scope "$REL" "$1" "" "$HTIP"; }
# last <scope-output> -- the classifier's final verdict word (clean|dirty)
last() { printf '%s\n' "$1" | tail -n1 | cut -d= -f2; }
# cls_of <scope-output> <path> -- the class the classifier gave <path>
cls_of() { grep -F "	$2" <<<"$1" | head -n1 | cut -f1; }

# A committed directory link may lead to a directory with no optional pin file.
# Git reports "dangling" for the full path in that case and for a broken pin link.
linked="$WORKDIR/linked-loom"
mkdir -p "$linked/managed" "$linked/.claude"
git -C "$linked" init -q -b main
ln -s managed "$linked/.loom"
printf 'managed\n' > "$linked/managed/README.md"
printf 'old\n' > "$linked/.claude/README.md"
git -C "$linked" add -A
git -C "$linked" commit -qm base
cp "$REL/defaults/.claude/README.md" "$linked/.claude/README.md"
git -C "$linked" commit -qam resync
readme_change=$'modified\t.claude/README.md'
linked_scope() { printf '%s\n' "$readme_change" | resync_pr_scope "$REL" "$linked" "" "$(git -C "$linked" rev-parse HEAD)"; }
OUT="$(linked_scope)"
assert_eq PAYLOAD "$(cls_of "$OUT" .claude/README.md)" "a linked .loom without a pin file leaves the README as payload"
assert_eq clean "$(last "$OUT")" "an absent optional pin file under a linked .loom stays clean"
ln -s missing "$linked/managed/resync-ignore"
git -C "$linked" add -f managed/resync-ignore
git -C "$linked" commit -qm "dangling pin link"
assert_eq dirty "$(last "$(linked_scope)")" "a dangling pin link under a linked .loom holds the proof"
printf '.claude/README.md\n' > "$linked/managed/missing"
git -C "$linked" add managed/missing
git -C "$linked" commit -qm "resolve pin link"
assert_eq REPO_OWNED "$(cls_of "$(linked_scope)" .claude/README.md)" "a resolved pin through both links still holds the README"

CLEAN=$'modified\t.loom/hooks/guard.sh\nadded\t.loom/scripts/tool.sh\nremoved\t.loom/scripts/status.sh\nremoved\t.loom/hooks/old.sh\nmodified\t.loom/roles/judge.md\nadded\t.agents/skills/loom-judge/SKILL.md\nmodified\t.claude/README.md\nmodified\t.github/CONFIGURATION.md\nmodified\t.loom/install-metadata.json\nmodified\t.gitignore\nadded\t.loom/AGENTS.md\nmodified\t.loom/CLAUDE.md'
OUT="$(scope "$HEADROOT" "$CLEAN")"
assert_eq clean "$(last "$OUT")" "a faithful resync diff is clean"
assert_eq PAYLOAD "$(cls_of "$OUT" .loom/hooks/guard.sh)" "modified file with a defaults/ counterpart -> PAYLOAD"
assert_eq PAYLOAD "$(cls_of "$OUT" .loom/scripts/tool.sh)" "added file with a defaults/ counterpart -> PAYLOAD"
assert_eq PAYLOAD "$(cls_of "$OUT" .loom/scripts/status.sh)" "removal named in defaults/.loom-retired.list (scripts/ form) -> PAYLOAD"
assert_eq PAYLOAD "$(cls_of "$OUT" .loom/hooks/old.sh)" "removal named in defaults/.loom-retired.list (hooks/ form) -> PAYLOAD"
assert_eq PAYLOAD "$(cls_of "$OUT" .loom/roles/judge.md)" "a role file that is a symlink upstream resolves to its target -> PAYLOAD"
assert_eq PAYLOAD "$(cls_of "$OUT" .agents/skills/loom-judge/SKILL.md)" "generated skill copy -> PAYLOAD"
assert_eq PAYLOAD "$(cls_of "$OUT" .claude/README.md)" "single-file payload -> PAYLOAD"
assert_eq MANAGED "$(cls_of "$OUT" .loom/install-metadata.json)" "install metadata -> MANAGED (read by hand, not dirty)"
assert_eq MANAGED "$(cls_of "$OUT" .gitignore)" ".gitignore -> MANAGED (read by hand, not dirty)"
assert_eq MANAGED "$(cls_of "$OUT" .loom/AGENTS.md)" "the guide the payload resync writes from defaults/.loom/AGENTS.md -> MANAGED"

# One file added to an otherwise faithful diff: <status>\t<path>\t<expected class>.
echo "classifier refuses"
REFUSED=(
    $'added\t.loom/hooks/post-worktree.sh\tOFF_SURFACE'              # a hook Loom never ships: the repo's
    $'modified\t.loom/roles/custom-role.md\tOFF_SURFACE'              # a local-only role
    $'modified\t.claude/commands/repo/x.md\tOFF_SURFACE'              # Repo Skills, not Loom's
    $'modified\t.claude/skills/repo/hooks/guard-destructive.sh\tOFF_SURFACE'
    $'modified\t.agents/skills/repo/SKILL.md\tOFF_SURFACE'
    $'modified\t.claude/settings.json\tOFF_SURFACE'                   # repo-owned; with no diff base nothing proves it (#16491 pairs below)
    $'modified\tsrc/design.v\tOFF_SURFACE'
    $'modified\t.github/workflows/ci.yml\tOFF_SURFACE'
    $'added\t.loom/config.json\tREPO_OWNED'
    $'added\t.loom/resync-ignore\tREPO_OWNED'
    $'modified\t.loom/resync-pin-base\tREPO_OWNED'
    $'added\t.loom/credentials.md\tREPO_OWNED'
    $'modified\t.loom-local/local.json\tREPO_OWNED'
    $'renamed\t.loom/scripts/new.sh\tOFF_SURFACE'                     # renamed without previous_filename fails closed (#17374)
    $'copied\t.claude/README.md\tOFF_SURFACE'
    $'changed\t.loom/hooks/guard.sh\tOFF_SURFACE'                     # a status the proof does not know
    $'removed\t.loom/hooks/post-worktree.sh\tOFF_SURFACE'             # a deletion that is not a listed retirement
    $'removed\t.gitignore\tOFF_SURFACE'
    $'removed\t.loom/scripts/tool.sh\tOFF_SURFACE'                    # still shipped upstream: not retired
    $'removed\t.loom/AGENTS.md\tOFF_SURFACE'                          # rendered by the resync, never removed by it
)
for case_line in "${REFUSED[@]}"; do
    tsv="${case_line%$'\t'*}" want="${case_line##*$'\t'}" path="${tsv#*$'\t'}"
    # A path appears once in a real change list; drop the clean-list row that
    # reuses this path so cls_of reads the case's own line.
    base="$(awk -F'\t' -v p="$path" '$2 != p' <<<"$CLEAN")"
    OUT="$(scope "$HEADROOT" "$base"$'\n'"$tsv")"
    assert_eq "$want" "$(cls_of "$OUT" "$path")" "$(printf '%s' "$tsv" | tr '\t' ' ') -> $want"
    assert_eq dirty "$(last "$OUT")" "$path makes the diff dirty"
done
# `.loom-local/*` is a pattern, never a glob of the caller's working directory:
# run from a directory that really has a populated .loom-local/ and the entry
# must still classify, not expand to those files.
mkdir -p "$WORKDIR/cwd/.loom-local"
printf '{}\n' > "$WORKDIR/cwd/.loom-local/local.json"
OUT="$(cd "$WORKDIR/cwd" && printf '%s\n' "$CLEAN"$'\nmodified\t.loom-local/anything.json' | resync_pr_scope "$REL" "$HEADROOT")"
assert_eq REPO_OWNED "$(cls_of "$OUT" .loom-local/anything.json)" "a .loom-local/ path is REPO_OWNED even when the cwd has a .loom-local/ to expand against"

# Fail closed on input it cannot read.
assert_eq dirty "$(last "$(printf '' | resync_pr_scope "$REL" "$HEADROOT")")" "empty change list -> dirty"
assert_eq dirty "$(last "$(printf '%s\n' .loom/hooks/guard.sh | resync_pr_scope "$REL" "$HEADROOT")")" "change list without a status column -> dirty"
assert_eq dirty "$(last "$(printf '%s\n' "$CLEAN" | resync_pr_scope "$WORKDIR/no-such-release" "$HEADROOT")")" "an unreadable release tree -> every file OFF_SURFACE -> dirty"

echo "pins are the repo's declaration, in either spelling (#6515)"
printf '# pins\n\ndocs/d.md\n' > "$HEADROOT/.loom/resync-ignore"
OUT="$(scope "$HEADROOT" "$CLEAN")"
assert_eq clean "$(last "$OUT")" "a pin for a file the diff does not touch stays clean"
printf '# pins\n\nhooks/guard.sh  # keep my local tweak\ndocs/d.md\n' > "$HEADROOT/.loom/resync-ignore"
OUT="$(scope "$HEADROOT" "$CLEAN")"
assert_eq REPO_OWNED "$(cls_of "$OUT" .loom/hooks/guard.sh)" ".loom/-relative pin, with a trailing comment -> REPO_OWNED"
assert_eq dirty "$(last "$OUT")" "a pinned file in the diff makes it dirty"
printf './.loom/hooks/guard.sh\n' > "$HEADROOT/.loom/resync-ignore"
assert_eq REPO_OWNED "$(cls_of "$(scope "$HEADROOT" "$CLEAN")" .loom/hooks/guard.sh)" "repo-relative ./ pin -> REPO_OWNED"
printf '.claude/README.md\n' > "$HEADROOT/.loom/resync-ignore"
assert_eq REPO_OWNED "$(cls_of "$(scope "$HEADROOT" "$CLEAN")" .claude/README.md)" "a pinned single-file payload -> REPO_OWNED (the resync skips it, so a change there is not its doing)"
printf '.gitignore\n' > "$HEADROOT/.loom/resync-ignore"
assert_eq REPO_OWNED "$(cls_of "$(scope "$HEADROOT" "$CLEAN")" .gitignore)" "a pinned MANAGED file -> REPO_OWNED"

# The installer's own pin predicate, extracted verbatim: every spelling it
# honours, the classifier honours too (#17293). installer_honours <pin-file>
# <rel> [<installed>] -- yes when is_ignored(), its IGNORE_FILE pointed at
# <pin-file>, holds the installer back from the rel (and, where the call site
# passes one, the installed path) it asks with.
IS_IGNORED="$(sed -n '/^is_ignored() {$/,/^}$/p' "$RESYNC")"
[[ -n "$IS_IGNORED" ]] || { echo "FATAL: could not read is_ignored() from $RESYNC" >&2; exit 1; }
installer_honours() { ( eval "$IS_IGNORED"; IGNORE_FILE="$1" is_ignored "${@:2}" ) && echo yes || echo no; }
# is_ignored() takes the entry verbatim and with one leading "./" and then one
# leading ".loom/" stripped (#6515). The classifier compared it verbatim alone,
# so a pin the installer honours did not hold the classifier back: for
# .claude/commands/loom/<name>.md it asks with "commands/loom/<name>.md", and
# a pin written ".loom/commands/loom/<name>.md" left the file PAYLOAD.
CMD=.claude/commands/loom/judge.md
assert_eq PAYLOAD "$(cls_of "$(scope "$HEADROOT" "$CLEAN"$'\nmodified\t'"$CMD")" "$CMD")" "a copied command file -> PAYLOAD"
printf '.loom/commands/loom/judge.md\n' > "$HEADROOT/.loom/resync-ignore"
assert_eq yes "$(installer_honours "$HEADROOT/.loom/resync-ignore" 'commands/loom/judge.md')" "fixture: the installer honours a .loom/-prefixed pin for the rel it asks with"
OUT="$(scope "$HEADROOT" "$CLEAN"$'\nmodified\t'"$CMD")"
assert_eq REPO_OWNED "$(cls_of "$OUT" "$CMD")" "a .loom/-prefixed pin in the installer's spelling -> REPO_OWNED"
assert_eq dirty "$(last "$OUT")" "and the diff is dirty"
# The strip stops where the installer's does: what remains must hold a "/", so
# ".loom/package.json" never reaches the root stub it asks for bare.
printf '.loom/package.json\n' > "$HEADROOT/.loom/resync-ignore"
assert_eq no "$(installer_honours "$HEADROOT/.loom/resync-ignore" 'package.json')" "fixture: the installer does not honour .loom/package.json for package.json"
assert_eq MANAGED "$(cls_of "$(scope "$HEADROOT" $'modified\tpackage.json')" package.json)" "so the classifier does not either: the root stub stays MANAGED"
printf 'package.json\n' > "$HEADROOT/.loom/resync-ignore"
assert_eq REPO_OWNED "$(cls_of "$(scope "$HEADROOT" $'modified\tpackage.json')" package.json)" "while the bare spelling pins it"
rm -f "$HEADROOT/.loom/resync-ignore"

# =====================================================================
# 1b. A modified .claude/settings.json is MANAGED only as the installer's wiring
# =====================================================================
# #16491: the file is repo-owned and no byte-copy of a defaults/ file, so the
# classifier replays the RELEASE's ensure_project_hook_wiring on the diff
# base's copy and compares the whole result with the head's, as JSON. The
# faithful head here is produced by that same installer (what an applying
# resync writes); every mixed head differs from it by exactly one thing.
echo "settings.json hook wiring (#16491)"
PROV=""
for cand in "$SCRIPTS_DIR/../../scripts/install/provision-hooks.sh" "$SCRIPTS_DIR/../scripts/install/provision-hooks.sh"; do
    [[ -f "$cand" ]] && { PROV="$cand"; break; }
done
if [[ -z "$PROV" ]] || ! command -v jq >/dev/null 2>&1; then
    echo "  SKIP: needs scripts/install/provision-hooks.sh (source checkout only) and jq"
else
    REL6="$WORKDIR/release6"
    mkdir -p "$REL6/scripts/install" "$REL6/defaults/hooks"
    cp "$PROV" "$REL6/scripts/install/provision-hooks.sh"
    for h in guard-destructive.sh guard-worktree-paths.sh gh-front-env.sh hook-wiring.sh; do
        printf '#!/usr/bin/env bash\n# %s as released\n' "$h" > "$REL6/defaults/hooks/$h"
        chmod +x "$REL6/defaults/hooks/$h"
    done

    # The consumer: base = existing settings with the repo's own permission and
    # hook; head = the same checkout after the installer wired the hooks it holds.
    HP="$WORKDIR/hp"
    mkdir -p "$HP/.claude" "$HP/.loom/hooks"
    git -C "$HP" init -q -b main
    cat > "$HP/.claude/settings.json" <<'JSON'
{
  "permissions": { "allow": ["Bash(git status:*)"] },
  "hooks": {
    "PreToolUse": [
      { "matcher": "Bash", "hooks": [ { "type": "command", "command": "./repo-own-guard.sh" } ] }
    ]
  }
}
JSON
    git -C "$HP" add -A >/dev/null 2>&1
    git -C "$HP" commit -qm "base" >/dev/null 2>&1
    BASE="$(git -C "$HP" rev-parse HEAD)"
    for h in guard-destructive.sh guard-worktree-paths.sh gh-front-env.sh hook-wiring.sh; do
        cp -p "$REL6/defaults/hooks/$h" "$HP/.loom/hooks/$h"
    done
    ( source "$PROV" && ensure_project_hook_wiring "$HP" ) >/dev/null 2>&1
    git -C "$HP" add -A >/dev/null 2>&1
    git -C "$HP" commit -qm "chore: resync installed Loom surfaces" >/dev/null 2>&1

    SETLIST=$'modified\t.loom/hooks/guard-destructive.sh\nmodified\t.loom/hooks/hook-wiring.sh\nmodified\t.claude/settings.json\nmodified\t.loom/install-metadata.json'
    # sw <root> <list> [<base>] -- the shipped classifier over <list>; the base
    # defaults to the fixture's, and an explicit empty one is passed through.
    sw() { printf '%s\n' "$2" | resync_pr_scope "${4:-$REL6}" "$1" "${3-$BASE}" "${3-$BASE}"; }
    # variant <name> <jq-filter> -- a copy of the faithful head with its settings
    # run through <jq-filter>: one difference from what the installer wrote.
    variant() {
        rm -rf "$WORKDIR/hp-$1"; cp -a "$HP" "$WORKDIR/hp-$1"
        jq "$2" "$HP/.claude/settings.json" > "$WORKDIR/hp-$1/.claude/settings.json"
    }

    assert_contains "$(<"$HP/.claude/settings.json")" '.loom/hooks/guard-destructive.sh' "fixture: the installer wired the hooks the head carries"
    assert_contains "$(<"$HP/.claude/settings.json")" 'repo-own-guard.sh' "fixture: the consumer's own hook survived the wiring"
    assert_contains "$(<"$HP/.claude/settings.json")" 'Bash(git status:*)' "fixture: the consumer's own permission survived the wiring"
    BEFORE="$(git -C "$HP" status --short; find "$HP" -path "$HP/.git" -prune -o -type f -exec cksum {} + | sort)"

    OUT="$(sw "$HP" "$SETLIST")"
    assert_eq MANAGED "$(cls_of "$OUT" .claude/settings.json)" "faithful installer wiring over existing settings -> MANAGED"
    assert_eq clean "$(last "$OUT")" "a faithful resync diff with that settings change is clean"
    AFTER="$(git -C "$HP" status --short; find "$HP" -path "$HP/.git" -prune -o -type f -exec cksum {} + | sort)"
    assert_eq "$BEFORE" "$AFTER" "the proof leaves the PR head checkout untouched"
    assert_eq "" "$(git -C "$HP" status --short)" "and git sees no change in it"

    # Not semantic: key order. Semantic: array order.
    rm -rf "$WORKDIR/hp-keys"; cp -a "$HP" "$WORKDIR/hp-keys"
    jq -S . "$HP/.claude/settings.json" > "$WORKDIR/hp-keys/.claude/settings.json"
    assert_eq MANAGED "$(cls_of "$(sw "$WORKDIR/hp-keys" "$SETLIST")" .claude/settings.json)" "key order is not a difference"
    variant order '.hooks.PreToolUse |= reverse'
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$WORKDIR/hp-order" "$SETLIST")" .claude/settings.json)" "array order is a difference"

    # One extra thing each, against the faithful head: all dirty.
    variant perm '.permissions.allow += ["Bash(rm:*)"]'
    variant hook '.hooks.Notification = [{"matcher":"","hooks":[{"type":"command","command":"./extra.sh"}]}]'
    variant cmd '.hooks.PreToolUse |= map(.hooks |= map(if (.command | contains(".loom/hooks/guard-destructive.sh")) then .command += " --extra" else . end))'
    variant tmo '.hooks.SessionStart |= map(.hooks |= map(if has("timeout") then .timeout = 600 else . end))'
    variant dropped '.hooks.PreToolUse |= map(select(.hooks | all((.command | contains(".loom/hooks/guard-worktree-paths.sh")) | not)))'
    variant tmoless '.hooks.SessionStart |= map(.hooks |= map(del(.timeout)))'
    for v in perm hook cmd tmo dropped tmoless; do
        OUT="$(sw "$WORKDIR/hp-$v" "$SETLIST")"
        assert_eq OFF_SURFACE "$(cls_of "$OUT" .claude/settings.json)" "$v: settings differ from the installer's wiring -> OFF_SURFACE"
        assert_eq dirty "$(last "$OUT")" "$v: the diff is dirty"
    done
    assert_contains "$(<"$WORKDIR/hp-tmo/.claude/settings.json")" '"timeout": 600' "fixture: the timeout variant really changed a timeout"

    # A script the head wires but does not carry verbatim, or does not carry.
    rm -rf "$WORKDIR/hp-edited"; cp -a "$HP" "$WORKDIR/hp-edited"
    printf '# local edit\n' >> "$WORKDIR/hp-edited/.loom/hooks/guard-worktree-paths.sh"
    OUT="$(sw "$WORKDIR/hp-edited" "$SETLIST")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .claude/settings.json)" "a wired script that differs from the release -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "and the diff is dirty"
    rm -rf "$WORKDIR/hp-gone"; cp -a "$HP" "$WORKDIR/hp-gone"
    rm -f "$WORKDIR/hp-gone/.loom/hooks/guard-worktree-paths.sh"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$WORKDIR/hp-gone" "$SETLIST")" .claude/settings.json)" "a wired script the head does not carry -> OFF_SURFACE"
    rm -rf "$WORKDIR/hp-launcher"; cp -a "$HP" "$WORKDIR/hp-launcher"
    printf '# local edit\n' >> "$WORKDIR/hp-launcher/.loom/hooks/hook-wiring.sh"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$WORKDIR/hp-launcher" "$SETLIST")" .claude/settings.json)" "a launcher that differs from the release -> OFF_SURFACE"
    rm -rf "$WORKDIR/hp-launcher-link"; cp -a "$HP" "$WORKDIR/hp-launcher-link"
    rm -f "$WORKDIR/hp-launcher-link/.loom/hooks/hook-wiring.sh"
    ln -s "$REL6/defaults/hooks/hook-wiring.sh" "$WORKDIR/hp-launcher-link/.loom/hooks/hook-wiring.sh"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$WORKDIR/hp-launcher-link" "$SETLIST")" .claude/settings.json)" "a symlinked launcher is not a regular file -> OFF_SURFACE"
    rm -rf "$WORKDIR/hp-nolauncher"; cp -a "$HP" "$WORKDIR/hp-nolauncher"
    rm -f "$WORKDIR/hp-nolauncher/.loom/hooks/hook-wiring.sh"
    assert_eq MANAGED "$(cls_of "$(sw "$WORKDIR/hp-nolauncher" "$SETLIST")" .claude/settings.json)" "an absent launcher is allowed (entries then run their scripts directly)"

    # A pinned hook is the repo's own (#17157): by construction not the release's
    # bytes, yet the installer wires any script on disk and renders the same
    # entry for it, so the replay includes it too.
    # pinned_copy <name> <from-dir> <pin> -- a copy of <from-dir> whose
    # .loom/resync-ignore holds <pin>, under a comment and blank lines.
    # The pin is read from the commits, as the installer saw it: committed at
    # HEAD, and present at a base that also carries the hook. PB_NOPIN=1 leaves
    # it out of the base, PB_NOHOOK=1 leaves the hook out, PB_UNCOMMITTED=1
    # leaves it in the checkout only. PB_PIN_LINK sets a relative link target
    # for the pin file. PB_BASE_HOOK carries a second hook unchanged.
    pinned_copy() {
        local hk="$WORKDIR/hp-$1" tree idx="$WORKDIR/pb-index" pin_path=.loom/resync-ignore target=""
        rm -rf "$hk"; mkdir -p "$hk"; cp -a "$2/." "$hk/"
        if [[ -n "${PB_PIN_LINK:-}" ]]; then
            target=".loom/$PB_PIN_LINK"
            mkdir -p "$hk/${target%/*}"
            ln -s "$PB_PIN_LINK" "$hk/$pin_path"
            if [[ ! -f "$hk/$target" ]]; then
                printf '# local overrides\n\n%s  # maintained here\n' "$3" > "$hk/$target"
            fi
        else
            printf '# local overrides\n\n%s  # maintained here\n' "$3" > "$hk/$pin_path"
        fi
        rm -f "$idx"; GIT_INDEX_FILE="$idx" git -C "$hk" read-tree "$BASE"
        [[ -n "${PB_NOPIN:-}" ]] || GIT_INDEX_FILE="$idx" git -C "$hk" add -f -- "$pin_path" ${target:+"$target"}
        [[ -n "${PB_NOHOOK:-}" ]] || GIT_INDEX_FILE="$idx" git -C "$hk" add -- .loom/hooks/guard-worktree-paths.sh
        if [[ -n "${PB_BASE_HOOK:-}" ]]; then
            GIT_INDEX_FILE="$idx" git -C "$hk" add -- "$PB_BASE_HOOK"
        fi
        tree="$(GIT_INDEX_FILE="$idx" git -C "$hk" write-tree)"
        git -C "$hk" -c user.name=t -c user.email=t@t commit-tree "$tree" -p "$BASE" -m "pinned base" > "$WORKDIR/hp-$1.base"
        if [[ -z "${PB_UNCOMMITTED:-}" ]]; then
            git -C "$hk" add -A >/dev/null 2>&1
            git -C "$hk" -c user.name=t -c user.email=t@t commit -qm "head" >/dev/null 2>&1
        fi
    }
    # swp <name> <list> -- sw over a pinned_copy fixture, against its own base.
    swp() { sw "$WORKDIR/hp-$1" "$2" "$(<"$WORKDIR/hp-$1.base")"; }
    for hookpin in hooks/guard-worktree-paths.sh .loom/hooks/guard-worktree-paths.sh; do
        pinned_copy pinned "$WORKDIR/hp-edited" "$hookpin"
        OUT="$(swp pinned "$SETLIST")"
        assert_eq MANAGED "$(cls_of "$OUT" .claude/settings.json)" "a wired script that differs from the release but is pinned ($hookpin) -> MANAGED"
        assert_eq clean "$(last "$OUT")" "$hookpin: the diff is clean"
    done
    # The installer also works through a committed `.loom -> managed` link, so
    # the pinned hook's mode is read through it in both commits.
    pinned_copy pinned-linked "$WORKDIR/hp-edited" hooks/guard-worktree-paths.sh
    hk="$WORKDIR/hp-pinned-linked"
    # relink <rev> -- print <rev> rewritten with .loom/ moved behind a link.
    relink() {
        local idx="$WORKDIR/link-index" mode oid path link tree
        rm -f "$idx"; GIT_INDEX_FILE="$idx" git -C "$hk" read-tree "$1"
        while IFS=$' \t' read -r mode _ oid path; do
            GIT_INDEX_FILE="$idx" git -C "$hk" update-index --force-remove "$path"
            GIT_INDEX_FILE="$idx" git -C "$hk" update-index --add --cacheinfo "$mode,$oid,managed/${path#.loom/}"
        done < <(git -C "$hk" ls-tree -r "$1" -- .loom)
        link="$(printf managed | git -C "$hk" hash-object -w --stdin)"
        GIT_INDEX_FILE="$idx" git -C "$hk" update-index --add --cacheinfo "120000,$link,.loom"
        tree="$(GIT_INDEX_FILE="$idx" git -C "$hk" write-tree)"
        git -C "$hk" -c user.name=t -c user.email=t@t commit-tree "$tree" -p "$BASE" -m linked
    }
    relink "$(<"$WORKDIR/hp-pinned-linked.base")" > "$WORKDIR/hp-pinned-linked.base"
    git -C "$hk" update-ref HEAD "$(relink HEAD)"
    mv "$hk/.loom" "$hk/managed"; ln -s managed "$hk/.loom"
    assert_eq MANAGED "$(cls_of "$(swp pinned-linked "$SETLIST")" .claude/settings.json)" "a pinned hook under a linked .loom -> MANAGED"
    pinned_copy pinned "$WORKDIR/hp-edited" hooks/guard-worktree-paths.sh
    # Simulate a release read error for this otherwise admissible pinned hook.
    # -ef, not ==: the classifier normalizes the release path, and REL6 holds a
    # "//" when TMPDIR ends in "/" (macOS, #18029).
    OUT="$(
        cmp() {
            if [[ "$3" -ef "$REL6/defaults/hooks/guard-worktree-paths.sh" ]]; then
                return 2
            fi
            command cmp "$@"
        }
        swp pinned "$SETLIST"
    )"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .claude/settings.json)" "a pin cannot excuse a failed release hook comparison"
    assert_eq dirty "$(last "$OUT")" "a comparison error holds the settings proof"
    # The proof must account for an unchanged, differing hook even when the
    # head settings omit its entry and another differing hook has a valid pin.
    variant incomplete 'del(.hooks.SessionStart)'
    printf '# unpinned repo copy\n' >> "$WORKDIR/hp-incomplete/.loom/hooks/gh-front-env.sh"
    printf '# pinned repo copy\n' >> "$WORKDIR/hp-incomplete/.loom/hooks/guard-worktree-paths.sh"
    PB_BASE_HOOK=.loom/hooks/gh-front-env.sh pinned_copy incomplete-settings "$WORKDIR/hp-incomplete" hooks/guard-worktree-paths.sh
    ERR="$WORKDIR/incomplete-settings.err"
    OUT="$(swp incomplete-settings "$SETLIST" 2>"$ERR")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .claude/settings.json)" "settings that omit a present, differing unpinned hook -> OFF_SURFACE"
    assert_contains "$(<"$ERR")" ".loom/hooks/gh-front-env.sh differs from the release" "the incomplete replay names the hook that failed provenance"

    PB_PIN_LINK=../config/pins.txt pinned_copy pinned-symlink "$WORKDIR/hp-edited" hooks/guard-worktree-paths.sh
    assert_eq yes "$(installer_honours "$WORKDIR/hp-pinned-symlink/.loom/resync-ignore" hooks/guard-worktree-paths.sh)" "the installer sees the pin in the symlink's target file"
    assert_eq MANAGED "$(cls_of "$(swp pinned-symlink "$SETLIST")" .claude/settings.json)" "a symlink to a committed regular pin file -> MANAGED"
    ln -sfn "$WORKDIR/hp-pinned/.loom/resync-ignore" "$WORKDIR/hp-pinned-symlink/.loom/resync-ignore"
    git -C "$WORKDIR/hp-pinned-symlink" add .loom/resync-ignore
    git -C "$WORKDIR/hp-pinned-symlink" -c user.name=t -c user.email=t@t commit -qm "pin link outside the tree"
    OUT="$(swp pinned-symlink "$SETLIST")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .claude/settings.json)" "a pin file resolving only outside the commit cannot supply provenance"
    assert_eq dirty "$(last "$OUT")" "a checkout-external pin link holds the scope proof"
    PB_PIN_LINK=hooks/guard-worktree-paths.sh pinned_copy pin-shaped-link "$WORKDIR/hp-edited" ""
    assert_eq no "$(installer_honours "$WORKDIR/hp-pin-shaped-link/.loom/resync-ignore" hooks/guard-worktree-paths.sh)" "the installer finds no pin in the linked hook script"
    assert_eq OFF_SURFACE "$(cls_of "$(swp pin-shaped-link "$SETLIST")" .claude/settings.json)" "a symlink whose target path looks like a pin supplies no pin"

    # The pin admits the script and nothing else: each extra still fails.
    pinned_copy pinned-perm "$WORKDIR/hp-pinned" hooks/guard-worktree-paths.sh
    jq '.permissions.allow += ["Bash(rm:*)"]' "$HP/.claude/settings.json" > "$WORKDIR/hp-pinned-perm/.claude/settings.json"
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-perm "$SETLIST")" .claude/settings.json)" "a pinned hook plus an extra permission -> OFF_SURFACE"
    pinned_copy pinned-hook "$WORKDIR/hp-pinned" hooks/guard-worktree-paths.sh
    jq '.hooks.Notification = [{"matcher":"","hooks":[{"type":"command","command":"./extra.sh"}]}]' "$HP/.claude/settings.json" > "$WORKDIR/hp-pinned-hook/.claude/settings.json"
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-hook "$SETLIST")" .claude/settings.json)" "a pinned hook plus an extra hook -> OFF_SURFACE"
    pinned_copy pinned-tmo "$WORKDIR/hp-pinned" hooks/guard-worktree-paths.sh
    jq '.hooks.PreToolUse |= map(.hooks |= map(if (.command | contains(".loom/hooks/guard-worktree-paths.sh")) then .timeout = 600 else . end))' "$HP/.claude/settings.json" > "$WORKDIR/hp-pinned-tmo/.claude/settings.json"
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-tmo "$SETLIST")" .claude/settings.json)" "a pinned hook plus an edited timeout -> OFF_SURFACE"
    # Absent from disk or a symlink, a pinned hook is not wired, as an unpinned
    # one is not; and the launcher stays the release's, pin or no pin.
    rm -rf "$WORKDIR/hp-pinned-gone"; cp -a "$WORKDIR/hp-pinned" "$WORKDIR/hp-pinned-gone"; cp "$WORKDIR/hp-pinned.base" "$WORKDIR/hp-pinned-gone.base"
    rm -f "$WORKDIR/hp-pinned-gone/.loom/hooks/guard-worktree-paths.sh"
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-gone "$SETLIST")" .claude/settings.json)" "a pinned hook the head does not carry -> OFF_SURFACE"
    rm -rf "$WORKDIR/hp-pinned-link"; cp -a "$WORKDIR/hp-pinned" "$WORKDIR/hp-pinned-link"; cp "$WORKDIR/hp-pinned.base" "$WORKDIR/hp-pinned-link.base"
    rm -f "$WORKDIR/hp-pinned-link/.loom/hooks/guard-worktree-paths.sh"
    ln -s "$REL6/defaults/hooks/guard-worktree-paths.sh" "$WORKDIR/hp-pinned-link/.loom/hooks/guard-worktree-paths.sh"
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-link "$SETLIST")" .claude/settings.json)" "a pinned hook that is a symlink -> OFF_SURFACE"
    pinned_copy pinned-launcher "$WORKDIR/hp-launcher" hooks/hook-wiring.sh
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-launcher "$SETLIST")" .claude/settings.json)" "a pinned launcher that differs from the release -> OFF_SURFACE"
    # A pin for something else admits nothing.
    pinned_copy pinned-other "$WORKDIR/hp-edited" hooks/post-worktree.sh
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-other "$SETLIST")" .claude/settings.json)" "a differing script that some other pin does not name -> OFF_SURFACE"
    # The proof reads the pin and the hook from the commits (#17200 review).
    PB_NOPIN=1 pinned_copy pinned-nobasepin "$WORKDIR/hp-edited" hooks/guard-worktree-paths.sh
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-nobasepin "$SETLIST")" .claude/settings.json)" "a pin the PR itself adds (absent at the base) -> OFF_SURFACE"
    PB_NOHOOK=1 pinned_copy pinned-nobasehook "$WORKDIR/hp-edited" hooks/guard-worktree-paths.sh
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-nobasehook "$SETLIST")" .claude/settings.json)" "an existing pin whose hook first appears in the PR -> OFF_SURFACE"
    PB_UNCOMMITTED=1 pinned_copy pinned-local "$WORKDIR/hp-edited" hooks/guard-worktree-paths.sh
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-local "$SETLIST")" .claude/settings.json)" "a pin file only in the checkout (not in HEAD) -> OFF_SURFACE"
    # Entries the installer does not honour for .loom/hooks/x.sh.
    pinned_copy pinned-double "$WORKDIR/hp-edited" .loom/.loom/hooks/guard-worktree-paths.sh
    assert_eq OFF_SURFACE "$(cls_of "$(swp pinned-double "$SETLIST")" .claude/settings.json)" "a .loom/.loom/ doubled pin -> OFF_SURFACE (the installer misses it)"
    # The named release's is_ignored() may trim only what the locale calls a
    # space (v0.20.182 does), so an entry padded with any other space admits
    # nothing, in any locale. ASCII whitespace is trimmed by every release.
    released_honours() { ( while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%%#*}"; line="${line#"${line%%[![:space:]]*}"}"; line="${line%"${line##*[![:space:]]}"}"
        [[ "$line" == "$2" ]] && exit 0; done <"$1"; exit 1 ) && echo yes || echo no; }
    unicode_locale="$(locale -a | awk 'tolower($0) ~ /utf-?8/ { print; exit }')"
    for pin_locale in C ${unicode_locale:+"$unicode_locale"}; do
        for space in $'\t' $'\xe2\x80\x83' $'\xe3\x80\x80' $'\xc2\xa0'; do
            expected_class=OFF_SURFACE; [[ "$space" == $'\t' ]] && expected_class=MANAGED
            pinned_copy pinned-space "$WORKDIR/hp-edited" "${space}hooks/guard-worktree-paths.sh${space}"
            space_bytes="$(LC_ALL=C printf '%q' "$space")"
            if [[ "$expected_class" == MANAGED || "$pin_locale" == C ]]; then
                expected_pin=no; [[ "$expected_class" == MANAGED ]] && expected_pin=yes
                assert_eq "$expected_pin" "$(export LC_ALL="$pin_locale"; released_honours "$WORKDIR/hp-pinned-space/.loom/resync-ignore" hooks/guard-worktree-paths.sh)" "a released installer reads pin whitespace $space_bytes in $pin_locale"
            fi
            assert_eq "$expected_class" "$(cls_of "$(LC_ALL="$pin_locale" swp pinned-space "$SETLIST")" .claude/settings.json)" "the replay admits only what every release honours: $space_bytes in $pin_locale"
        done
    done

    # Inputs it cannot read or parse.
    rm -rf "$WORKDIR/hp-bad"; cp -a "$HP" "$WORKDIR/hp-bad"
    printf '{ "hooks": ' > "$WORKDIR/hp-bad/.claude/settings.json"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$WORKDIR/hp-bad" "$SETLIST")" .claude/settings.json)" "invalid JSON at the head -> OFF_SURFACE"
    printf '[]\n' > "$WORKDIR/hp-bad/.claude/settings.json"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$WORKDIR/hp-bad" "$SETLIST")" .claude/settings.json)" "a head that is not a JSON object -> OFF_SURFACE"
    rm -f "$WORKDIR/hp-bad/.claude/settings.json"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$WORKDIR/hp-bad" "$SETLIST")" .claude/settings.json)" "settings unreadable at the head -> OFF_SURFACE"
    rm -rf "$WORKDIR/hp-link"; cp -a "$HP" "$WORKDIR/hp-link"
    mv "$WORKDIR/hp-link/.claude/settings.json" "$WORKDIR/hp-link/real.json"
    ln -s ../real.json "$WORKDIR/hp-link/.claude/settings.json"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$WORKDIR/hp-link" "$SETLIST")" .claude/settings.json)" "a symlinked settings file -> OFF_SURFACE"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$HP" "$SETLIST" "")" .claude/settings.json)" "no diff base given -> OFF_SURFACE"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$HP" "$SETLIST" "$(printf '0%.0s' {1..40})")" .claude/settings.json)" "a diff base the checkout does not have -> OFF_SURFACE"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$HP" "$SETLIST" "${BASE:0:12}")" .claude/settings.json)" "an abbreviated diff base is not a commit id -> OFF_SURFACE"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$HP" "$SETLIST" "--help")" .claude/settings.json)" "an option-shaped diff base -> OFF_SURFACE"
    rm -rf "$WORKDIR/hp-nobase"; cp -a "$HP" "$WORKDIR/hp-nobase"
    git -C "$WORKDIR/hp-nobase" rm -q --cached .claude/settings.json >/dev/null 2>&1
    git -C "$WORKDIR/hp-nobase" commit -qm "no settings" >/dev/null 2>&1
    NOBASE="$(git -C "$WORKDIR/hp-nobase" rev-parse HEAD)"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$WORKDIR/hp-nobase" "$SETLIST" "$NOBASE")" .claude/settings.json)" "settings absent at the diff base -> OFF_SURFACE"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$HP" "$SETLIST" "$BASE" "$WORKDIR/no-such-release")" .claude/settings.json)" "an unreadable release tree -> OFF_SURFACE"
    mkdir -p "$WORKDIR/release6-nolib/defaults/hooks"
    cp -p "$REL6"/defaults/hooks/* "$WORKDIR/release6-nolib/defaults/hooks/"
    assert_eq OFF_SURFACE "$(cls_of "$(sw "$HP" "$SETLIST" "$BASE" "$WORKDIR/release6-nolib")" .claude/settings.json)" "a release without the installer -> OFF_SURFACE"

    # The exception is for a MODIFIED settings file only.
    for st in added removed renamed copied changed; do
        OUT="$(sw "$HP" "${SETLIST/modified$'\t'.claude\/settings.json/$st$'\t'.claude/settings.json}")"
        assert_eq OFF_SURFACE "$(cls_of "$OUT" .claude/settings.json)" "settings.json $st -> OFF_SURFACE (outside the modified-file exception)"
        assert_eq dirty "$(last "$OUT")" "settings.json $st makes the diff dirty"
    done

    # A pin is the repo's declaration: it wins over the proof, in either spelling.
    mkdir -p "$WORKDIR/hp-pin"; cp -a "$HP/." "$WORKDIR/hp-pin/"
    for pin in .claude/settings.json settings.json; do
        printf '%s\n' "$pin" > "$WORKDIR/hp-pin/.loom/resync-ignore"
        OUT="$(sw "$WORKDIR/hp-pin" "$SETLIST")"
        assert_eq REPO_OWNED "$(cls_of "$OUT" .claude/settings.json)" "a pin ($pin) on the settings file -> REPO_OWNED"
        assert_eq dirty "$(last "$OUT")" "and the diff is dirty"
    done

    # Everything else a resync touches is unaffected by the exception.
    OUT="$(sw "$HP" "$SETLIST"$'\nmodified\t.claude/commands/repo/x.md')"
    assert_eq dirty "$(last "$OUT")" "a repo-owned file beside a faithful settings change still makes the diff dirty"
    assert_eq MANAGED "$(cls_of "$OUT" .claude/settings.json)" "and the settings file keeps its own class"
fi

# =====================================================================
# 1c. Installer wiring in .agents/hooks.json (#17377)
# =====================================================================
echo "agents/hooks.json wiring (#17377)"
if ! command -v jq >/dev/null 2>&1; then
    echo "  SKIP: needs jq"
else
    REL_AH="$WORKDIR/release-ah"
    mkdir -p "$REL_AH/defaults/scripts" "$REL_AH/defaults/hooks"
    cp "$RESYNC" "$REL_AH/defaults/scripts/resync-installed.sh"
    printf '#!/usr/bin/env bash\n# guard-agy-bridge.sh as released\n' > "$REL_AH/defaults/hooks/guard-agy-bridge.sh"
    chmod +x "$REL_AH/defaults/hooks/guard-agy-bridge.sh"

    # Case 1: First-time add (absent at base, created by installer)
    AH_ADD="$WORKDIR/ah-add"
    mkdir -p "$AH_ADD/.loom/hooks"
    git -C "$AH_ADD" init -q -b main
    printf 'readme\n' > "$AH_ADD/README.md"
    git -C "$AH_ADD" add -A >/dev/null 2>&1
    git -C "$AH_ADD" commit -qm "base" >/dev/null 2>&1
    AH_ADD_BASE="$(git -C "$AH_ADD" rev-parse HEAD)"
    cp -p "$REL_AH/defaults/hooks/guard-agy-bridge.sh" "$AH_ADD/.loom/hooks/guard-agy-bridge.sh"
    _resync_replay_agents_hooks "$REL_AH" "$AH_ADD" 0 >/dev/null
    git -C "$AH_ADD" add -A >/dev/null 2>&1
    git -C "$AH_ADD" commit -qm "chore: resync installed Loom surfaces" >/dev/null 2>&1

    assert_eq "" "$(_resync_replay_agents_hooks "$REL_AH" "$AH_ADD" 1)" "fixture: already-wired installer dry-run is a no-op after first-time add"
    BEFORE="$(git -C "$AH_ADD" status --short; find "$AH_ADD" -path "$AH_ADD/.git" -prune -o -type f -exec cksum {} + | sort)"
    OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_ADD" "$AH_ADD_BASE" "$AH_ADD_BASE")"
    assert_eq MANAGED "$(cls_of "$OUT" .agents/hooks.json)" "first-time add of .agents/hooks.json -> MANAGED"
    assert_eq clean "$(last "$OUT")" "first-time add of .agents/hooks.json as sole diff row -> clean"
    AFTER="$(git -C "$AH_ADD" status --short; find "$AH_ADD" -path "$AH_ADD/.git" -prune -o -type f -exec cksum {} + | sort)"
    assert_eq "$BEFORE" "$AFTER" "agents/hooks.json proof leaves the PR head checkout untouched"

    # Change only the Git mode so a proof based on the file bytes or working
    # tree permissions cannot mistake it for installer output.
    AH_EXEC="$WORKDIR/ah-executable"
    cp -a "$AH_ADD" "$AH_EXEC"
    AH_EXEC_BASE="$(git -C "$AH_EXEC" rev-parse HEAD)"
    git -C "$AH_EXEC" update-index --chmod=+x -- .agents/hooks.json
    git -C "$AH_EXEC" commit -qm "mark registration executable"
    OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_EXEC" "$AH_ADD_BASE" "$AH_ADD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "first-time registration committed executable -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "first-time registration committed executable -> dirty"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_EXEC" "$AH_EXEC_BASE" "$AH_EXEC_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "mode-only change to an existing registration -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "mode-only change to an existing registration -> dirty"

    # Git ignores an absent registration at the base. The head tracks the
    # exact installer JSON and, in the nested case, drops the ignore rule.
    for AH_IGNORE_FILE in .gitignore .agents/.gitignore; do
        AH_IGNORED="$WORKDIR/ah-ignored-${AH_IGNORE_FILE//\//-}"
        mkdir -p "$AH_IGNORED/.agents" "$AH_IGNORED/.loom/hooks"
        git -C "$AH_IGNORED" init -q -b main
        cp -p "$REL_AH/defaults/hooks/guard-agy-bridge.sh" "$AH_IGNORED/.loom/hooks/guard-agy-bridge.sh"
        AH_IGNORE_PATTERN=/.agents/hooks.json
        [[ "$AH_IGNORE_FILE" == .gitignore ]] || AH_IGNORE_PATTERN=/hooks.json
        printf '%s\n' "$AH_IGNORE_PATTERN" > "$AH_IGNORED/$AH_IGNORE_FILE"
        git -C "$AH_IGNORED" add -f -- "$AH_IGNORE_FILE" .loom/hooks/guard-agy-bridge.sh
        git -C "$AH_IGNORED" commit -qm "base with ignore rule"
        AH_IGNORED_BASE="$(git -C "$AH_IGNORED" rev-parse HEAD)"
        if _resync_replay_agents_hooks "$REL_AH" "$AH_IGNORED" 0 >/dev/null \
            && [[ ! -e "$AH_IGNORED/.agents/hooks.json" ]]; then
            pass "fixture: installer leaves registration ignored by $AH_IGNORE_FILE absent"
        else
            fail "fixture: installer did not skip registration ignored by $AH_IGNORE_FILE"
        fi
        cp "$AH_ADD/.agents/hooks.json" "$AH_IGNORED/.agents/hooks.json"
        git -C "$AH_IGNORED" add -f .agents/hooks.json
        if [[ "$AH_IGNORE_FILE" == .agents/.gitignore ]]; then
            git -C "$AH_IGNORED" rm -q "$AH_IGNORE_FILE"
        fi
        git -C "$AH_IGNORED" commit -qm "add registration"
        OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_IGNORED" "$AH_IGNORED_BASE" "$AH_IGNORED_BASE")"
        assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "add ignored at the base by $AH_IGNORE_FILE -> OFF_SURFACE"
        assert_eq dirty "$(last "$OUT")" "add ignored at the base by $AH_IGNORE_FILE -> dirty"
    done

    # Add with extra sibling key in head -> OFF_SURFACE & dirty
    rm -rf "$WORKDIR/ah-add-extra"; cp -a "$AH_ADD" "$WORKDIR/ah-add-extra"
    jq '. + {"extra": {}}' "$AH_ADD/.agents/hooks.json" > "$WORKDIR/ah-add-extra/.agents/hooks.json"
    OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-add-extra" "$AH_ADD_BASE" "$AH_ADD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "add with extra sibling key -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "add with extra sibling key -> dirty"

    # Case 2: Merge preserving a sibling bundle
    AH_MOD="$WORKDIR/ah-mod"
    mkdir -p "$AH_MOD/.agents" "$AH_MOD/.loom/hooks"
    git -C "$AH_MOD" init -q -b main
    cat > "$AH_MOD/.agents/hooks.json" <<'JSON'
{
  "count": 1,
  "repo-skills-handoff": {
    "Stop": [
      { "type": "command", "command": "./repo-handoff.sh" }
    ]
  }
}
JSON
    git -C "$AH_MOD" add -A >/dev/null 2>&1
    # A committed registration remains updatable even when it matches a rule.
    printf '/.agents/hooks.json\n' > "$AH_MOD/.gitignore"
    git -C "$AH_MOD" add .gitignore
    git -C "$AH_MOD" commit -qm "base" >/dev/null 2>&1
    AH_MOD_BASE="$(git -C "$AH_MOD" rev-parse HEAD)"
    cp -p "$REL_AH/defaults/hooks/guard-agy-bridge.sh" "$AH_MOD/.loom/hooks/guard-agy-bridge.sh"
    _resync_replay_agents_hooks "$REL_AH" "$AH_MOD" 0 >/dev/null
    git -C "$AH_MOD" add -A >/dev/null 2>&1
    git -C "$AH_MOD" commit -qm "chore: resync installed Loom surfaces" >/dev/null 2>&1

    assert_eq "" "$(_resync_replay_agents_hooks "$REL_AH" "$AH_MOD" 1)" "fixture: already-wired installer dry-run is a no-op after merge"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_MOD" "$AH_MOD_BASE" "$AH_MOD_BASE")"
    assert_eq MANAGED "$(cls_of "$OUT" .agents/hooks.json)" "merge preserving sibling bundle -> MANAGED"
    assert_eq clean "$(last "$OUT")" "merge preserving sibling bundle as sole diff row -> clean"

    # A faithful update preserves an executable mode already present at base.
    AH_EXEC_MOD="$WORKDIR/ah-mod-executable"
    cp -a "$AH_MOD" "$AH_EXEC_MOD"
    git -C "$AH_MOD" show "$AH_MOD_BASE:.agents/hooks.json" > "$AH_EXEC_MOD/.agents/hooks.json"
    chmod 0755 "$AH_EXEC_MOD/.agents/hooks.json"
    git -C "$AH_EXEC_MOD" add --chmod=+x -- .agents/hooks.json
    git -C "$AH_EXEC_MOD" commit -qm "executable base registration"
    AH_EXEC_MOD_BASE="$(git -C "$AH_EXEC_MOD" rev-parse HEAD)"
    _resync_replay_agents_hooks "$REL_AH" "$AH_EXEC_MOD" 0 >/dev/null
    git -C "$AH_EXEC_MOD" add -- .agents/hooks.json
    git -C "$AH_EXEC_MOD" commit -qm "update executable registration"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_EXEC_MOD" "$AH_EXEC_MOD_BASE" "$AH_EXEC_MOD_BASE")"
    assert_eq MANAGED "$(cls_of "$OUT" .agents/hooks.json)" "installer update preserving executable mode -> MANAGED"
    assert_eq clean "$(last "$OUT")" "installer update preserving executable mode -> clean"

    # Key order is not a difference
    rm -rf "$WORKDIR/ah-mod-keys"; cp -a "$AH_MOD" "$WORKDIR/ah-mod-keys"
    jq -S . "$AH_MOD/.agents/hooks.json" > "$WORKDIR/ah-mod-keys/.agents/hooks.json"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-mod-keys" "$AH_MOD_BASE" "$AH_MOD_BASE")"
    assert_eq MANAGED "$(cls_of "$OUT" .agents/hooks.json)" "agents/hooks.json: key order is not a difference"
    assert_eq clean "$(last "$OUT")" "agents/hooks.json: key order stays clean"

    # Simulate a failed copy over an existing file, even when run as root.
    # The PR head simply reformats the base, so comparing after a failed
    # replay would accept the old JSON without the required bundle.
    AH_REFORMAT="$WORKDIR/ah-mod-reformatted"
    cp -a "$AH_MOD" "$AH_REFORMAT"
    git -C "$AH_MOD" show "$AH_MOD_BASE:.agents/hooks.json" | jq -c . > "$AH_REFORMAT/.agents/hooks.json"
    with_failed_hooks_copy() (
        cp() {
            [[ "${2:-}" != */.agents/hooks.json ]] || return 1
            command cp "$@"
        }
        "$@"
    )
    AH_BEFORE="$(<"$AH_REFORMAT/.agents/hooks.json")"
    AH_COPY_RC=0
    AH_COPY_OUT="$(with_failed_hooks_copy _resync_replay_agents_hooks "$REL_AH" "$AH_REFORMAT" 0 2>&1)" || AH_COPY_RC=$?
    assert_contains "$AH_COPY_OUT" "failed to update .agents/hooks.json" "fixture: installer reached the failing copy"
    assert_eq 1 "$AH_COPY_RC" "fixture: a failed copy makes replay fail"
    assert_eq "$AH_BEFORE" "$(<"$AH_REFORMAT/.agents/hooks.json")" "fixture: the failed copy leaves the original JSON"
    assert_eq "" "$(find "$AH_REFORMAT/.agents" -name '.hooks.json.*' -print)" "fixture: the failed copy cleans up the staged file"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | with_failed_hooks_copy resync_pr_scope "$REL_AH" "$AH_REFORMAT" "$AH_MOD_BASE" "$AH_MOD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "failed installer copy -> OFF_SURFACE even when base and head JSON match"
    assert_eq dirty "$(last "$OUT")" "failed installer copy -> dirty"

    # Status 'added' when path already exists at diff base -> OFF_SURFACE & dirty
    OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_MOD" "$AH_MOD_BASE" "$AH_MOD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "status added when base already has .agents/hooks.json -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "status added when base already has .agents/hooks.json -> dirty"

    # Status 'modified' when path is absent at diff base -> OFF_SURFACE & dirty
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_ADD" "$AH_ADD_BASE" "$AH_ADD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "status modified when base lacks .agents/hooks.json -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "status modified when base lacks .agents/hooks.json -> dirty"

    # Tampered head variants: all OFF_SURFACE & dirty
    ah_variant() {
        rm -rf "$WORKDIR/ah-v-$1"; cp -a "$AH_MOD" "$WORKDIR/ah-v-$1"
        jq "$2" "$AH_MOD/.agents/hooks.json" > "$WORKDIR/ah-v-$1/.agents/hooks.json"
        OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-v-$1" "$AH_MOD_BASE" "$AH_MOD_BASE")"
        assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "agents/hooks.json $1 -> OFF_SURFACE"
        assert_eq dirty "$(last "$OUT")" "agents/hooks.json $1 -> dirty"
    }
    ah_variant edited-cmd '.["loom-guards"].Stop[0].command = "../.loom/hooks/evil.sh"'
    ah_variant extra-guard '.["loom-guards"].Stop += [{"type":"command","command":"./extra.sh"}]'
    ah_variant changed-sibling '.["repo-skills-handoff"].Stop[0].command = "./changed.sh"'
    ah_variant removed-sibling 'del(.["repo-skills-handoff"])'

    # Invalid / non-object JSON at head
    rm -rf "$WORKDIR/ah-badjson"; cp -a "$AH_MOD" "$WORKDIR/ah-badjson"
    printf '{not json\n' > "$WORKDIR/ah-badjson/.agents/hooks.json"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-badjson" "$AH_MOD_BASE" "$AH_MOD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "invalid JSON at head -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "invalid JSON at head -> dirty"

    # With a permissive parser the malformed sibling compares equal to the
    # installer's valid output. Exercise the same bytes on either side.
    AH_LEADING_ZERO="$WORKDIR/ah-leading-zero"
    cp -a "$AH_MOD" "$AH_LEADING_ZERO"
    sed 's/"count": 1,/"count": 01,/' "$AH_MOD/.agents/hooks.json" > "$AH_LEADING_ZERO/.agents/hooks.json"
    git -C "$AH_LEADING_ZERO" add -- .agents/hooks.json
    git -C "$AH_LEADING_ZERO" commit -qm "malformed numeric sibling"
    AH_INVALID_BASE="$(git -C "$AH_LEADING_ZERO" rev-parse HEAD)"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_LEADING_ZERO" "$AH_MOD_BASE" "$AH_MOD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "leading zero at head -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "leading zero at head -> dirty"

    cp "$AH_MOD/.agents/hooks.json" "$AH_LEADING_ZERO/.agents/hooks.json"
    git -C "$AH_LEADING_ZERO" add -- .agents/hooks.json
    git -C "$AH_LEADING_ZERO" commit -qm "correct malformed numeric sibling"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_LEADING_ZERO" "$AH_INVALID_BASE" "$AH_INVALID_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "leading zero at base -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "leading zero at base -> dirty"

    rm -rf "$WORKDIR/ah-array"; cp -a "$AH_MOD" "$WORKDIR/ah-array"
    printf '[]\n' > "$WORKDIR/ah-array/.agents/hooks.json"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-array" "$AH_MOD_BASE" "$AH_MOD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "non-object JSON at head -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "non-object JSON at head -> dirty"

    # Invalid / non-object JSON at base (for modified)
    AH_BADBASE="$WORKDIR/ah-badbase"
    mkdir -p "$AH_BADBASE/.agents" "$AH_BADBASE/.loom/hooks"
    git -C "$AH_BADBASE" init -q -b main
    printf '[]\n' > "$AH_BADBASE/.agents/hooks.json"
    git -C "$AH_BADBASE" add -A >/dev/null 2>&1
    git -C "$AH_BADBASE" commit -qm "base" >/dev/null 2>&1
    AH_BADBASE_SHA="$(git -C "$AH_BADBASE" rev-parse HEAD)"
    cp -p "$REL_AH/defaults/hooks/guard-agy-bridge.sh" "$AH_BADBASE/.loom/hooks/guard-agy-bridge.sh"
    cp "$AH_ADD/.agents/hooks.json" "$AH_BADBASE/.agents/hooks.json"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_BADBASE" "$AH_BADBASE_SHA" "$AH_BADBASE_SHA")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "non-object JSON at base -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "non-object JSON at base -> dirty"

    # The contents match a replay that processes each input object separately,
    # but a registration must be a single JSON document.
    AH_STREAM="$WORKDIR/ah-json-stream"
    cp -a "$AH_MOD" "$AH_STREAM"
    printf '{"first":1}\n{"second":2}\n' > "$AH_STREAM/.agents/hooks.json"
    git -C "$AH_STREAM" add -- .agents/hooks.json
    git -C "$AH_STREAM" commit -qm "base with two JSON objects"
    AH_STREAM_BASE="$(git -C "$AH_STREAM" rev-parse HEAD)"
    jq -n --slurpfile registration "$AH_ADD/.agents/hooks.json" \
        '({first: 1}, {second: 2}) + $registration[0]' > "$AH_STREAM/.agents/hooks.json"
    git -C "$AH_STREAM" add -- .agents/hooks.json
    git -C "$AH_STREAM" commit -qm "add hooks to both objects"
    OUT="$(printf 'modified\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_STREAM" "$AH_STREAM_BASE" "$AH_STREAM_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "stream of JSON objects -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "stream of JSON objects -> dirty"

    # Symlinked registration paths
    rm -rf "$WORKDIR/ah-symfile"; cp -a "$AH_ADD" "$WORKDIR/ah-symfile"
    mv "$WORKDIR/ah-symfile/.agents/hooks.json" "$WORKDIR/ah-symfile/real-hooks.json"
    ln -s ../real-hooks.json "$WORKDIR/ah-symfile/.agents/hooks.json"
    OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-symfile" "$AH_ADD_BASE" "$AH_ADD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "symlinked .agents/hooks.json -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "symlinked .agents/hooks.json -> dirty"

    rm -rf "$WORKDIR/ah-symdir"; cp -a "$AH_ADD" "$WORKDIR/ah-symdir"
    mv "$WORKDIR/ah-symdir/.agents" "$WORKDIR/ah-symdir/real-agents"
    ln -s real-agents "$WORKDIR/ah-symdir/.agents"
    OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-symdir" "$AH_ADD_BASE" "$AH_ADD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "symlinked .agents dir -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "symlinked .agents dir -> dirty"

    # Missing / unreadable diff base
    for badbase in "" "${AH_ADD_BASE:0:10}" "0000000000000000000000000000000000000000" "--all"; do
        OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$AH_ADD" "$badbase" "$badbase")"
        assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "agents/hooks.json bad diff base '$badbase' -> OFF_SURFACE"
        assert_eq dirty "$(last "$OUT")" "agents/hooks.json bad diff base '$badbase' -> dirty"
    done

    # Missing, mismatched, or symlinked bridge
    rm -rf "$WORKDIR/ah-nobridge"; cp -a "$AH_ADD" "$WORKDIR/ah-nobridge"
    rm -f "$WORKDIR/ah-nobridge/.loom/hooks/guard-agy-bridge.sh"
    OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-nobridge" "$AH_ADD_BASE" "$AH_ADD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "missing guard-agy-bridge.sh -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "missing guard-agy-bridge.sh -> dirty"

    rm -rf "$WORKDIR/ah-badbridge"; cp -a "$AH_ADD" "$WORKDIR/ah-badbridge"
    printf '# tampered\n' >> "$WORKDIR/ah-badbridge/.loom/hooks/guard-agy-bridge.sh"
    OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-badbridge" "$AH_ADD_BASE" "$AH_ADD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "mismatched guard-agy-bridge.sh -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "mismatched guard-agy-bridge.sh -> dirty"

    rm -rf "$WORKDIR/ah-symbridge"; cp -a "$AH_ADD" "$WORKDIR/ah-symbridge"
    mv "$WORKDIR/ah-symbridge/.loom/hooks/guard-agy-bridge.sh" "$WORKDIR/ah-symbridge/real-bridge.sh"
    ln -s ../../real-bridge.sh "$WORKDIR/ah-symbridge/.loom/hooks/guard-agy-bridge.sh"
    OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-symbridge" "$AH_ADD_BASE" "$AH_ADD_BASE")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "symlinked guard-agy-bridge.sh -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "symlinked guard-agy-bridge.sh -> dirty"

    # Removed registration (and non-add/modify statuses)
    for badst in removed renamed copied changed; do
        OUT="$(printf '%s\t.agents/hooks.json\n' "$badst" | resync_pr_scope "$REL_AH" "$AH_MOD" "$AH_MOD_BASE" "$AH_MOD_BASE")"
        assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/hooks.json)" "agents/hooks.json $badst -> OFF_SURFACE"
        assert_eq dirty "$(last "$OUT")" "agents/hooks.json $badst -> dirty"
    done

    # Pinned registration in every spelling honored by is_ignored(), including ./.loom/.agents/hooks.json
    for pin in '.agents/hooks.json' './.agents/hooks.json' '.loom/.agents/hooks.json' './.loom/.agents/hooks.json' 'hooks.json'; do
        rm -rf "$WORKDIR/ah-pin"; cp -a "$AH_ADD" "$WORKDIR/ah-pin"
        printf '%s\n' "$pin" > "$WORKDIR/ah-pin/.loom/resync-ignore"
        OUT="$(printf 'added\t.agents/hooks.json\n' | resync_pr_scope "$REL_AH" "$WORKDIR/ah-pin" "$AH_ADD_BASE" "$AH_ADD_BASE")"
        assert_eq REPO_OWNED "$(cls_of "$OUT" .agents/hooks.json)" "pinned .agents/hooks.json ($pin) -> REPO_OWNED"
        assert_eq dirty "$(last "$OUT")" "pinned .agents/hooks.json ($pin) -> dirty"
    done
fi

# =====================================================================
# 1d. The title trigger: both resync PR forms, and nothing else (#17039)
# =====================================================================
# The title only decides whether the rule is loaded; conditions 2 and 3
# decide whether it applies. Until 2026-12-06 the rule named the versionless
# title alone, so a daemon-titled PR with the very same bytes went to the
# operator. One predicate, shipped once, answers for both forms.
echo "title trigger (#17039)"
if ! declare -F resync_pr_title >/dev/null; then
    echo "FATAL: resync-pr-upstream-defects.md does not ship resync_pr_title()" >&2
    exit 1
fi
T_VERSIONLESS='chore: resync installed Loom surfaces'
T_DAEMON='chore(loom): resync installed Loom to v0.20.95'
for t in "$T_VERSIONLESS" 'chore: resync installed Loom surfaces (the base'"'"'s #14012 prune)' "$T_DAEMON"; do
    resync_pr_title "$t" && r=yes || r=no
    assert_eq yes "$r" "a resync PR title -> the rule loads: $t"
done
for t in 'feat: resync installed Loom to v9.9.9' \
         'chore(loom): Install Loom v0.20.59 orchestration framework' \
         'chore: install Loom v0.20.95' 'Bump Repo Skills 1.0.0 -> 2.0.0' \
         'fix: a change of our own' ''; do
    resync_pr_title "$t" && r=yes || r=no
    assert_eq no "$r" "not a resync PR title -> the rule is not loaded: '$t'"
done
resync_pr_title; assert_eq 1 "$?" "no title at all -> not a resync PR (fail closed)"

# =====================================================================
# 1e. A removed generated skill: derived, not listed (#17282)
# =====================================================================
# retire_agent_skills() (#12507) deletes an installed
# .agents/skills/loom-<name>/SKILL.md that carries the marker once the release
# stops shipping the skill, and defaults/.loom-retired.list carries no entry
# for it (#16670): ownership is proven by the marker in the file, so the set is
# derived, installed minus shipped. The `removed)` arm knew only the list, so
# a faithful resync PR crossing a role retirement read RESYNC_PR_SCOPE=dirty.
# The classifier mirrors the installer's predicate, and reads the marker where
# the installer did: in the copy at the diff base.
echo "removed generated skill (#17282)"
MARKER="$(sed -n 's/^AGENT_SKILL_MARKER="\(.*\)"$/\1/p' "$RESYNC")"
[[ -n "$MARKER" ]] || { echo "FATAL: could not read AGENT_SKILL_MARKER from $RESYNC" >&2; exit 1; }
assert_contains "$SHARED_FN" "$MARKER" "the classifier keys on the installer's own ownership marker"

# The release: a marker-carrying generated skill, no list entry for a retired
# one, and one skill it ships as a directory without a SKILL.md. Its
# installer is this repo's own, which since #17871 also removes a page beside
# a SKILL.md (#17896): the page cases below read that definition.
REL7="$WORKDIR/release7"
cp -a "$REL" "$REL7"
printf -- '---\nname: loom-judge\n---\n%s\njudge skill\n' "$MARKER" > "$REL7/defaults/.agents/skills/loom-judge/SKILL.md"
mkdir -p "$REL7/defaults/.agents/skills/loom-dir" "$REL7/defaults/.agents/skills/loom-judge/references" \
         "$REL7/defaults/scripts"
printf 'readme\n' > "$REL7/defaults/.agents/skills/loom-dir/README.md"
printf -- '%s\nshipped page\n' "$MARKER" > "$REL7/defaults/.agents/skills/loom-judge/references/shipped.md"
cp "$RESYNC" "$REL7/defaults/scripts/resync-installed.sh"
assert_eq yes "$(grep -qx 'retire_agent_skill_file() {' "$REL7/defaults/scripts/resync-installed.sh" && echo yes)" "fixture: this release's installer defines the page removal (#17871)"
assert_eq "" "$(grep -n 'skills' "$REL7/defaults/.loom-retired.list")" "fixture: the retired list names no skill (#16670)"

# The consumer, one release behind: a skill the release retires (loom-old),
# one it still ships (loom-judge), one it ships as a bare directory (loom-dir),
# a consumer-authored and a detached one (no marker: the installer never
# removes those), and a symlinked skill directory (#16390). The PR head is
# the installer's own retirement: the file gone, and the emptied directory.
# Beside them, pages (#17896): one of the skill that stays and one of the
# skill that goes, each carrying the marker; one under a skill that holds no
# SKILL.md at all; one the release still ships; a detached one; a symlink; and
# a page under a skill whose SKILL.md path holds a directory, or a symlink,
# which a page proof must refuse.
CS="$WORKDIR/c-skill"; HS="$WORKDIR/p-skill"
mkdir -p "$CS/.agents/skills/loom-old/references" "$CS/.agents/skills/loom-judge/references" \
         "$CS/.agents/skills/loom-dir" "$CS/.agents/skills/loom-mine" "$CS/.agents/skills/loom-detached" \
         "$CS/.agents/skills/elsewhere" "$CS/.agents/skills/loom-odd/SKILL.md" "$CS/.agents/skills/loom-odd/references" \
         "$CS/.agents/skills/loom-weird/references"
for n in loom-old loom-judge loom-dir; do
    printf -- '---\nname: %s\n---\n%s\nskill\n' "$n" "$MARKER" > "$CS/.agents/skills/$n/SKILL.md"
done
LOWER='.agents/skills/loom-lower/skill.md'
mkdir -p "$CS/${LOWER%/*}"
cp "$CS/.agents/skills/loom-old/SKILL.md" "$CS/$LOWER"
printf -- '---\nname: elsewhere\n---\n%s\nskill\n' "$MARKER" > "$CS/.agents/skills/elsewhere/SKILL.md"
printf 'mine\n' > "$CS/.agents/skills/loom-mine/SKILL.md"
printf 'detached\n' > "$CS/.agents/skills/loom-detached/SKILL.md"
ln -s elsewhere "$CS/.agents/skills/loom-linked"
printf -- '%s\njudge reference\n' "$MARKER" > "$CS/.agents/skills/loom-judge/references/judge-reference.md"
printf -- '%s\nold reference\n' "$MARKER" > "$CS/.agents/skills/loom-old/references/old-reference.md"
printf 'no marker here\n' > "$CS/.agents/skills/loom-judge/references/detached.md"
ln -s ../SKILL.md "$CS/.agents/skills/loom-judge/references/linked-page.md"
printf 'a directory where the SKILL.md should be\n' > "$CS/.agents/skills/loom-odd/SKILL.md/README.md"
printf -- '%s\nodd reference\n' "$MARKER" > "$CS/.agents/skills/loom-odd/references/odd-reference.md"
ln -s ../elsewhere/SKILL.md "$CS/.agents/skills/loom-weird/SKILL.md"
printf -- '%s\nweird reference\n' "$MARKER" > "$CS/.agents/skills/loom-weird/references/weird-reference.md"
mkdir -p "$CS/.agents/skills/loom-bare/references"
printf -- '%s\nbare reference\n' "$MARKER" > "$CS/.agents/skills/loom-bare/references/bare-reference.md"
# Names holding pathspec characters, each beside a marked sibling the name
# matches as a pattern; and a name git would display quoted.
for n in 'pg[1].md' 'st*.md' 'own[1].md'; do
    printf 'consumer page\n' > "$CS/.agents/skills/loom-judge/references/$n"
done
printf -- '%s\n' "$MARKER" > "$CS/.agents/skills/loom-judge/references/own[1].md"
for n in pg1.md star.md résumé.md; do
    printf -- '%s\n' "$MARKER" > "$CS/.agents/skills/loom-judge/references/$n"
done
git -C "$CS" init -q -b main
git -C "$CS" add -A >/dev/null 2>&1
git -C "$CS" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
git -C "$CS" worktree add -q --detach "$HS" main
git -C "$HS" rm -rq .agents/skills/loom-old "$LOWER"
git -C "$HS" commit -qm "$T_VERSIONLESS" >/dev/null 2>&1
SBASE="$(git -C "$HS" rev-parse main)"
# sk <tsv> [<base> [<release>]] -- the shipped classifier over <tsv>, read from
# the PR head; the base defaults to the fixture's, and an explicit empty one is
# passed through.
sk() { printf '%s\n' "$1" | resync_pr_scope "${3:-$REL7}" "$HS" "${2-$SBASE}" "${2-$SBASE}"; }
# sk_cls <tsv> <path> [<base> [<release>]] -- the class the classifier gave <path>.
sk_cls() { cls_of "$(sk "$1" "${3-$SBASE}" "${4:-$REL7}")" "$2"; }
OLD='.agents/skills/loom-old/SKILL.md'; RM_OLD=$'removed\t'"$OLD"
OUT="$(sk "$CLEAN"$'\nremoved\t'"$OLD")"
assert_eq PAYLOAD "$(cls_of "$OUT" "$OLD")" "a removed generated skill the release no longer ships, marker at the diff base -> PAYLOAD (derived, not listed)"
assert_eq clean "$(last "$OUT")" "and a faithful diff with that removal is clean"

# One removal the installer does not make, each against the fixture: the
# exception is the installer's whole predicate or none of it.
NOT_RETIRE=(
    $'removed\t.agents/skills/loom-judge/SKILL.md'       # the release still ships it
    $'removed\t.agents/skills/loom-dir/SKILL.md'          # the release ships the directory, without a SKILL.md
    $'removed\t.agents/skills/loom-mine/SKILL.md'         # consumer-authored: no marker at the base
    $'removed\t.agents/skills/loom-detached/SKILL.md'     # a generated one detached from generation: no marker
    $'removed\t.agents/skills/loom-linked/SKILL.md'       # a symlinked skill directory (#16390): the installer steps over it
    $'removed\t.agents/skills/repo/SKILL.md'              # not loom-*
    $'removed\t.agents/skills/elsewhere/SKILL.md'         # not loom-*, though it carries the marker at the base
    $'removed\t.agents/skills/loom-old/OTHER.md'          # nothing at the base: a page is proved on its base copy (#17896, below)
    $'removed\t.agents/skills/loom-old/sub/SKILL.md'      # a nested file named SKILL.md: the page walk is `! -name SKILL.md`
    $'modified\t.agents/skills/loom-old/SKILL.md'         # the exception is for a removal only
)
for tsv in "${NOT_RETIRE[@]}"; do
    p="${tsv#*$'\t'}"
    OUT="$(sk "$tsv")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" "$p")" "$(printf '%s' "$tsv" | tr '\t' ' ') -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "and it makes the diff dirty"
done

# Ownership is the marker's POSITION (#17962). The installer retires a SKILL.md
# only when the marker is the whole line right after its closed frontmatter,
# so a base copy that merely quotes it -- in a fence, mid-line, bare on line 1,
# after an unclosed `---`, or inside the frontmatter -- is the consumer's, and
# the classifier is no looser. A CRLF copy of the genuine shape still is Loom's.
# quote_shape <shape> -- a SKILL.md's bytes for each case.
quote_shape() {
    case "$1" in
        fence)    printf -- '---\nname: loom-old\n---\n# Mine\n\n```\n%s\n```\n' "$MARKER" ;;
        midline)  printf -- '---\nname: loom-old\n---\nsee %s here\n' "$MARKER" ;;
        bare)     printf '%s\n# Mine\n' "$MARKER" ;;
        unclosed) printf -- '---\n%s\n# Mine\n' "$MARKER" ;;
        inside)   printf -- '---\n%s\n---\n# Mine\n' "$MARKER" ;;
        genuine)  printf -- '---\nname: loom-old\n---\n%s\nskill\n' "$MARKER" ;;
        crlf)     printf -- '---\r\nname: loom-old\r\n---\r\n%s\r\nskill\r\n' "$MARKER" ;;
        upper)    quote_shape genuine | LC_ALL=C sed 's/loom-managed-skill/LOOM-MANAGED-SKILL/' ;;
        noeol)    printf -- '---\nname: loom-old\n---\n%s' "$MARKER" ;;
        # NUL after every byte, as UTF-16LE encodes ASCII: no literal marker.
        utf16)    quote_shape genuine | LC_ALL=C sed 's/./&~/g' | LC_ALL=C tr '~' '\000' ;;
        nul)      printf -- '---\nname: loom-old\n---\n<!-- loom-managed\000-skill -->\n' ;;
    esac
}
SBASE_QUOTED="$SBASE"
for shape in fence midline bare unclosed inside; do
    quote_shape "$shape" > "$CS/.agents/skills/loom-old/SKILL.md"
    git -C "$CS" add -- .agents/skills/loom-old/SKILL.md
    git -C "$CS" commit -qm "base copy that has the marker: $shape" >/dev/null 2>&1
    assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD" "$OLD" "$(git -C "$CS" rev-parse main)")" "a base copy whose marker is $shape -> OFF_SURFACE: the installer would keep it"
done
quote_shape crlf > "$CS/.agents/skills/loom-old/SKILL.md"
git -C "$CS" add -- .agents/skills/loom-old/SKILL.md
git -C "$CS" commit -qm "base copy: CRLF" >/dev/null 2>&1
assert_eq PAYLOAD "$(sk_cls "$RM_OLD" "$OLD" "$(git -C "$CS" rev-parse main)")" "a base copy in the generator's shape, checked out with CRLF -> PAYLOAD"
# The release side of the same rule: a release whose only SKILL.md quotes the
# marker ships no generated skill, so its installer retires nothing.
REL7_QUOTED="$WORKDIR/release7-quoted"; cp -a "$REL7" "$REL7_QUOTED"
quote_shape fence > "$REL7_QUOTED/defaults/.agents/skills/loom-judge/SKILL.md"
assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD" "$OLD" "$SBASE_QUOTED" "$REL7_QUOTED")" "a release whose only skill quotes the marker -> OFF_SURFACE"
quote_shape crlf > "$REL7_QUOTED/defaults/.agents/skills/loom-judge/SKILL.md"
assert_eq PAYLOAD "$(sk_cls "$RM_OLD" "$OLD" "$SBASE_QUOTED" "$REL7_QUOTED")" "a release whose one skill is a CRLF generated file -> PAYLOAD"

# One rule in three places. The installer, the landing script and this
# classifier each carry the predicate; extracted verbatim, they must agree on
# every shape, or one of them retires on less than the installer would.
INSTALLER_GENERATED="$(sed -n '/^agent_skill_is_generated() {$/,/^}$/p' "$RESYNC")"
LANDING_GENERATED="$(sed -n '/^generated_skill_md() {$/,/^}$/p' "$LAND_RESYNC")"
CLASSIFIER_GENERATED="$(printf '%s' "$SHARED_FN" | sed -n '/^_resync_generated() {$/,/^}$/p')"
for extracted in "$INSTALLER_GENERATED" "$LANDING_GENERATED" "$CLASSIFIER_GENERATED"; do
    [[ -n "$extracted" ]] || { echo "FATAL: could not read agent_skill_is_generated, generated_skill_md or _resync_generated" >&2; exit 1; }
done
# Each script's own marker constant goes with its function.
INSTALLER_MARKER="$(sed -n '/^AGENT_SKILL_MARKER=/p' "$RESYNC")"
LANDING_MARKER="$(sed -n '/^AGENT_SKILL_MARKER=/p' "$LAND_RESYNC")"
[[ -n "$INSTALLER_MARKER" && -n "$LANDING_MARKER" ]] || { echo "FATAL: could not read AGENT_SKILL_MARKER from every script" >&2; exit 1; }
for shape in fence midline bare unclosed inside genuine crlf noeol utf16 nul upper; do
    a="$(eval "$INSTALLER_MARKER"; eval "$INSTALLER_GENERATED"; quote_shape "$shape" | agent_skill_is_generated SKILL.md && echo yes || echo no)"
    b="$(eval "$LANDING_MARKER"; eval "$LANDING_GENERATED"; quote_shape "$shape" | generated_skill_md && echo yes || echo no)"
    c="$(eval "$CLASSIFIER_GENERATED"; quote_shape "$shape" | _resync_generated SKILL.md && echo yes || echo no)"
    assert_eq "$a" "$b" "the landing script and the installer agree on a SKILL.md whose marker is $shape"
    assert_eq "$a" "$c" "the classifier and the installer agree on a SKILL.md whose marker is $shape"
    a="$(eval "$INSTALLER_MARKER"; eval "$INSTALLER_GENERATED"; quote_shape "$shape" | agent_skill_is_generated page.md && echo yes || echo no)"
    b="$(eval "$LANDING_MARKER"; eval "$LANDING_GENERATED"; quote_shape "$shape" | generated_skill_md 1 && echo yes || echo no)"
    assert_eq "$a" "$b" "the landing script and the installer agree on a page whose marker is $shape"
done
assert_eq yes "$(eval "$INSTALLER_MARKER"; eval "$INSTALLER_GENERATED"; quote_shape genuine | agent_skill_is_generated SKILL.md && echo yes || echo no)" "fixture: the genuine shape is generated"
assert_eq no "$(eval "$INSTALLER_MARKER"; eval "$INSTALLER_GENERATED"; quote_shape fence | agent_skill_is_generated SKILL.md && echo yes || echo no)" "fixture: a fenced quote is not"
for shape in noeol:yes utf16:no nul:no; do
    assert_eq "${shape#*:}" "$(eval "$INSTALLER_MARKER"; eval "$INSTALLER_GENERATED"; quote_shape "${shape%:*}" | agent_skill_is_generated SKILL.md && echo yes || echo no)" "the installer's answer on ${shape%:*}, as the native predicate gives it"
done
# A caller's `nocasematch` must not widen the marker comparison.
assert_eq no "$(shopt -s nocasematch; eval "$INSTALLER_MARKER"; eval "$INSTALLER_GENERATED"; quote_shape upper | agent_skill_is_generated SKILL.md && echo yes || echo no)" "the installer rejects an uppercase marker under nocasematch"
assert_eq no "$(shopt -s nocasematch; eval "$LANDING_MARKER"; eval "$LANDING_GENERATED"; quote_shape upper | generated_skill_md && echo yes || echo no)" "the landing script rejects an uppercase marker under nocasematch"
assert_eq no "$(shopt -s nocasematch; eval "$CLASSIFIER_GENERATED"; quote_shape upper | _resync_generated SKILL.md && echo yes || echo no)" "the classifier rejects an uppercase marker under nocasematch"
# The same bytes under a lowercase filename are a page. Exercise the paths,
# since testing only the marker readers would bypass the filename checks.
# is_agent_skill_resync calls source_index_names under `!`, where a missing
# function's status 127 reads as "no" (#18075). So a function that cannot be
# read is fatal, and any other command these cases cannot find is recorded and
# asserted on after the last of them.
LANDING_UNFOUND="$WORKDIR/landing-unfound"
LANDING_SKILL_RESYNC='command_not_found_handle() { echo "$1" | tee -a "$LANDING_UNFOUND" >&2; return 127; }'
for fn in is_agent_skill_resync source_index_names checkout_keeps_bytes; do
    body="$(sed -n "/^$fn() {\$/,/^}\$/p" "$LAND_RESYNC")"
    [[ -n "$body" ]] || { echo "FATAL: could not read $fn from the landing script" >&2; exit 1; }
    LANDING_SKILL_RESYNC+=$'\n'"$body"
done
i="$(shopt -s nocasematch; eval "$INSTALLER_MARKER"; eval "$INSTALLER_GENERATED"
    agent_skill_is_generated "${LOWER##*/}" < "$CS/$LOWER" && echo yes || echo no)"
rm "$CS/$LOWER"
l="$(shopt -s nocasematch; set -o pipefail
    eval "$LANDING_MARKER"; eval "$LANDING_GENERATED"; eval "$LANDING_SKILL_RESYNC"
    REPO_ROOT="$CS" RELEASE_DEFAULTS="$REL7/defaults" SOURCE_OVERRIDE="" is_agent_skill_resync "$LOWER" ' D' && echo yes || echo no)"
git -C "$CS" restore -- "$LOWER"
c="$(shopt -s nocasematch; sk_cls $'removed\t'"$LOWER" "$LOWER")"
assert_eq no "$i" "the installer treats a lowercase skill.md as a page under nocasematch"
assert_eq "$i" "$l" "the landing script agrees with the installer about the lowercase filename"
assert_eq OFF_SURFACE "$c" "the classifier refuses the lowercase filename as a skill retirement"
# A blob far larger than any pipe buffer: the reader stops deciding after the
# marker, and must still not kill its producer with SIGPIPE under pipefail.
big_shape() { quote_shape genuine; head -c 1048576 /dev/zero | LC_ALL=C tr '\000' 'x'; }
BIG_REPO="$WORKDIR/big-blob"; git init -q "$BIG_REPO"
BIG_OID="$(big_shape | git -C "$BIG_REPO" hash-object -w --stdin)"
assert_eq 0 "$(set -o pipefail; eval "$LANDING_MARKER"; eval "$LANDING_GENERATED"; git -C "$BIG_REPO" cat-file blob "$BIG_OID" | generated_skill_md; echo $?)" "the landing pipeline accepts a genuine blob larger than the pipe"
assert_eq 0 "$(set -o pipefail; eval "$CLASSIFIER_GENERATED"; git -C "$BIG_REPO" cat-file blob "$BIG_OID" | _resync_generated SKILL.md; echo $?)" "the classifier pipeline accepts a genuine blob larger than the pipe"
big_shape > "$CS/.agents/skills/loom-old/SKILL.md"
git -C "$CS" add -- .agents/skills/loom-old/SKILL.md
git -C "$CS" commit -qm "base copy: larger than the pipe" >/dev/null 2>&1
assert_eq PAYLOAD "$(set -o pipefail; sk_cls "$RM_OLD" "$OLD" "$(git -C "$CS" rev-parse main)")" "a base copy larger than the pipe -> PAYLOAD under pipefail"
# A first line of 1 MiB is rejected in linear time, not stripped character by
# character: every reader, on every resync, sees every unshipped file.
long_line() { head -c 1048576 /dev/zero | LC_ALL=C tr '\000' 'x'; }
LONG_START=$SECONDS
for k in note.md SKILL.md; do
    assert_eq 1 "$(set -o pipefail; eval "$INSTALLER_MARKER"; eval "$INSTALLER_GENERATED"; long_line | agent_skill_is_generated "$k"; echo $?)" "the installer rejects a 1 MiB first line in $k"
done
assert_eq 1 "$(set -o pipefail; eval "$LANDING_MARKER"; eval "$LANDING_GENERATED"; long_line | generated_skill_md; echo $?)" "the landing script rejects a 1 MiB first line"
assert_eq 1 "$(set -o pipefail; eval "$CLASSIFIER_GENERATED"; long_line | _resync_generated SKILL.md; echo $?)" "the classifier rejects a 1 MiB first line"
assert_eq yes "$([[ $((SECONDS - LONG_START)) -lt 20 ]] && echo yes || echo no)" "the long-line cases finish quickly"
# A real checkout under working-tree-encoding: the blob has the generated shape,
# the file the installer reads does not, so neither blob reader vouches for it.
ENC="$WORKDIR/encoded"; git init -q "$ENC"
git -C "$ENC" config user.email t@example.com; git -C "$ENC" config user.name t
mkdir -p "$ENC/.agents/skills/loom-old"
echo '*.md text working-tree-encoding=UTF-16LE' > "$ENC/.gitattributes"
quote_shape genuine | iconv -f UTF-8 -t UTF-16LE > "$ENC/$OLD"
git -C "$ENC" add -A; git -C "$ENC" commit -qm base
rm "$ENC/$OLD"; git -C "$ENC" checkout -q -- "$OLD"
assert_eq 1 "$(eval "$INSTALLER_MARKER"; eval "$INSTALLER_GENERATED"; agent_skill_is_generated SKILL.md < "$ENC/$OLD"; echo $?)" "the installer keeps a UTF-16LE checkout"
assert_eq 0 "$(eval "$LANDING_MARKER"; eval "$LANDING_GENERATED"; git -C "$ENC" cat-file blob "HEAD:$OLD" | generated_skill_md; echo $?)" "its stored blob has the generated shape"
rm "$ENC/$OLD"
ENC_BASE="$(git -C "$ENC" rev-parse HEAD)"
check_skill_removal() {
    local base="$1" landing="$2" classifier="$3" scenario="$4"
    assert_eq "$landing" "$(eval "$LANDING_MARKER"; eval "$LANDING_GENERATED"; eval "$LANDING_SKILL_RESYNC"
        REPO_ROOT="$ENC" RELEASE_DEFAULTS="$REL7/defaults" SOURCE_OVERRIDE="" is_agent_skill_resync "$OLD" ' D' && echo yes || echo no)" "landing $scenario"
    assert_eq "$classifier" "$(_resync_retired_skill "$REL7" "$ENC" "$base" "$OLD" "" && echo yes || echo no)" "classifier $scenario"
}
check_skill_removal "$ENC_BASE" no no "refuses a checkout-converted skill"
printf '*.png -text\n' > "$ENC/.gitattributes"
check_skill_removal "$ENC_BASE" no no "still refuses after an unstaged attribute edit"
git -C "$ENC" rm -qf .gitattributes  # remove the rule from the index too
check_skill_removal "$ENC_BASE" no no "still refuses after the rule is removed from the index and worktree"

# The same blob in a commit without a conversion for this path. With HEAD
# now clean, only the classifier still reads the encoded base.
printf '*.png -text\n' > "$ENC/.gitattributes"
git -C "$ENC" add -- .gitattributes
git -C "$ENC" commit -qm "Keep only a PNG rule"
CLEAN_BASE="$(git -C "$ENC" rev-parse HEAD)"
assert_eq "$(git -C "$ENC" rev-parse "$ENC_BASE:$OLD")" "$(git -C "$ENC" rev-parse "$CLEAN_BASE:$OLD")" "the two commits store the same skill blob"
check_skill_removal "$ENC_BASE" yes no "uses its own blob's commit when HEAD and DIFF_BASE differ"
check_skill_removal "$CLEAN_BASE" yes yes "accepts the skill with only a PNG text rule"
for rule in 'working-tree-encoding=UTF-16LE' 'filter=local'; do
    printf '*.md %s\n' "$rule" > "$ENC/.git/info/attributes"
    check_skill_removal "$CLEAN_BASE" no no "refuses a local $rule conversion"
done
rm "$ENC/.git/info/attributes"
printf '*.png filter=lfs\n' > "$ENC/.gitattributes"
git -C "$ENC" commit -qm "Apply the filter only to PNGs" -- .gitattributes
CLEAN_BASE="$(git -C "$ENC" rev-parse HEAD)"
check_skill_removal "$CLEAN_BASE" yes yes "accepts the skill with only an unrelated PNG filter"
printf '*.md filter=local\n' > "$ENC/.gitattributes"
check_skill_removal "$CLEAN_BASE" no no "refuses a conversion added only in the worktree"

# Exercise the Git 2.38/2.39 interface even on newer CI hosts. Only the
# unavailable check-attr option is stubbed; both attribute reads use real Git.
LEGACY_GIT_BIN="$WORKDIR/git-pre-2.40"
mkdir -p "$LEGACY_GIT_BIN"
RESYNC_TEST_REAL_GIT="$(command -v git)"
export RESYNC_TEST_REAL_GIT
cat > "$LEGACY_GIT_BIN/git" <<'SH'
#!/usr/bin/env bash
if [[ " $* " == *' check-attr '* ]]; then
    for arg; do
        case "$arg" in --source|--source=*) exit 129 ;; esac
    done
fi
exec "$RESYNC_TEST_REAL_GIT" "$@"
SH
chmod +x "$LEGACY_GIT_BIN/git"
printf 'already staged\n' > "$ENC/note"
git -C "$ENC" add -- note
STAGED_TREE="$(git -C "$ENC" write-tree)"
PATH="$LEGACY_GIT_BIN:$PATH" check_skill_removal "$CLEAN_BASE" no no "honors checkout-only attributes on Git before 2.40"
git -C "$ENC" restore -- .gitattributes
PATH="$LEGACY_GIT_BIN:$PATH" check_skill_removal "$CLEAN_BASE" yes yes "accepts a genuine retirement on Git before 2.40"
PATH="$LEGACY_GIT_BIN:$PATH" check_skill_removal "$ENC_BASE" yes no "uses the selected commit's attributes on Git before 2.40"
assert_eq "$STAGED_TREE" "$(git -C "$ENC" write-tree)" "attribute proofs preserve the consumer's staged changes"
assert_eq "" "$(cat "$LANDING_UNFOUND" 2>/dev/null)" "the landing cases found every command they ran"

rm -rf "$REL7_QUOTED"

# Fail closed on a diff base it cannot read.
assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD" "$OLD" "")" "no diff base given -> OFF_SURFACE"
assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD" "$OLD" "${SBASE:0:12}")" "an abbreviated diff base -> OFF_SURFACE"
assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD" "$OLD" "$(printf '0%.0s' {1..40})")" "a diff base the checkout does not have -> OFF_SURFACE"
assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD" "$OLD" "--help")" "an option-shaped diff base -> OFF_SURFACE"

# Fail closed on a release that removes nothing: retire_agent_skills() does
# nothing unless the source set holds a marker-carrying skill (#12507), and is
# never reached without the surface.
REL7_NOMARKER="$WORKDIR/release7-nomarker"; cp -a "$REL7" "$REL7_NOMARKER"
printf 'judge skill\n' > "$REL7_NOMARKER/defaults/.agents/skills/loom-judge/SKILL.md"
assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD" "$OLD" "$SBASE" "$REL7_NOMARKER")" "a release with no marker-carrying skill -> OFF_SURFACE"
REL7_NOSKILLS="$WORKDIR/release7-noskills"; cp -a "$REL7" "$REL7_NOSKILLS"
rm -rf "$REL7_NOSKILLS/defaults/.agents/skills"
assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD" "$OLD" "$SBASE" "$REL7_NOSKILLS")" "a release without defaults/.agents/skills -> OFF_SURFACE"
assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD" "$OLD" "$SBASE" "$WORKDIR/no-such-release")" "an unreadable release tree -> OFF_SURFACE"

# A pin is the repo's declaration, in every spelling the installer reads:
# retire_agent_skills() asks is_ignored("agents-skills/<name>/SKILL.md"), which
# takes the entry verbatim and with one leading "./" and then one leading
# ".loom/" stripped (#6515). The classifier compared the entry verbatim alone,
# so a pin written ".loom/agents-skills/<name>/SKILL.md" held the installer
# back and not the classifier: a deletion the installer refuses to make read
# PAYLOAD, and the waiver covered it (#17293). Each spelling is proven on the
# installer's own predicate before the classifier is asked. With the spelling
# _resync_hit adds for a generated skill (#17295, below), every one of them
# now reads REPO_OWNED.
mkdir -p "$HS/.loom"
for pin in 'agents-skills/loom-old/SKILL.md' './agents-skills/loom-old/SKILL.md' \
           '.loom/agents-skills/loom-old/SKILL.md' './.loom/agents-skills/loom-old/SKILL.md'; do
    printf '%s\n' "$pin" > "$HS/.loom/resync-ignore"
    assert_eq yes "$(installer_honours "$HS/.loom/resync-ignore" 'agents-skills/loom-old/SKILL.md')" "fixture: the installer honours the pin ($pin) and does not retire the skill"
    OUT="$(sk "$RM_OLD")"
    assert_eq REPO_OWNED "$(cls_of "$OUT" "$OLD")" "a pin ($pin) on the retired skill -> REPO_OWNED: the repo's own, not PAYLOAD"
    assert_eq dirty "$(last "$OUT")" "and the diff is dirty"
done
printf '.agents/skills/loom-old/SKILL.md\n' > "$HS/.loom/resync-ignore"
assert_eq no "$(installer_honours "$HS/.loom/resync-ignore" 'agents-skills/loom-old/SKILL.md')" "fixture: the installer does not read the repo-relative spelling; the classifier is the stricter side there"
assert_eq REPO_OWNED "$(sk_cls "$RM_OLD" "$OLD")" "a repo-relative pin on the retired skill -> REPO_OWNED"
printf 'docs/d.md\n' > "$HS/.loom/resync-ignore"
assert_eq PAYLOAD "$(sk_cls "$RM_OLD" "$OLD")" "a pin on a file the diff does not touch leaves the removal PAYLOAD"
rm -f "$HS/.loom/resync-ignore"

# The same spelling, the other direction (#17295). resync_agent_skills()
# hands sync_one() "agents-skills/<name>/SKILL.md", the form its report prints,
# so a consumer who pins a forked skill that way keeps the installer off it.
# The REPO_OWNED check tried the repo-relative path and its ".agents/"-stripped
# form, never the installer's own spelling: the pinned fork read PAYLOAD, and
# a resync-titled PR that overwrote it by hand was waived. The consumer's
# loom-judge here is a fork of the one the release ships (one release behind
# in content); the PR head now replaces it with the release's bytes -- without
# the pin, the installer's own work.
JUDGE='.agents/skills/loom-judge/SKILL.md'
cp "$REL7/defaults/.agents/skills/loom-judge/SKILL.md" "$HS/$JUDGE"
git -C "$HS" add -- "$JUDGE"
git -C "$HS" commit -qm "$T_DAEMON" >/dev/null 2>&1
MOD_JUDGE=$'modified\t'"$JUDGE"
assert_eq PAYLOAD "$(sk_cls "$MOD_JUDGE" "$JUDGE")" "a copied skill the release ships -> PAYLOAD"
for pin in 'agents-skills/loom-judge/SKILL.md' './agents-skills/loom-judge/SKILL.md' \
           '.loom/agents-skills/loom-judge/SKILL.md' './.loom/agents-skills/loom-judge/SKILL.md'; do
    printf '%s\n' "$pin" > "$HS/.loom/resync-ignore"
    assert_eq yes "$(installer_honours "$HS/.loom/resync-ignore" 'agents-skills/loom-judge/SKILL.md')" "fixture: the installer honours the pin ($pin) and leaves the fork alone"
    OUT="$(sk "$MOD_JUDGE")"
    assert_eq REPO_OWNED "$(cls_of "$OUT" "$JUDGE")" "a modified generated skill under a pin ($pin) in the installer's spelling -> REPO_OWNED"
    assert_eq dirty "$(last "$OUT")" "and the diff is dirty"
done
printf 'agents-skills/loom-judge/SKILL.md\n' > "$HS/.loom/resync-ignore"
assert_eq REPO_OWNED "$(sk_cls $'added\t'"$JUDGE" "$JUDGE")" "the pin does not depend on the change's status: added -> REPO_OWNED"

# No other path gains the spelling: with that pin in place, each of these
# still reads as it does without it.
NO_NEEDLE=(
    $'added\t.agents/skills/loom-dir/README.md\tPAYLOAD'       # another skill the release ships: the resync's own work
    $'modified\t.claude/commands/loom/judge.md\tPAYLOAD'       # a surface whose installer spelling is a plain strip
    $'modified\t.loom/docs/d.md\tPAYLOAD'
    $'modified\t.agents/skills/loom-judge/OTHER.md\tOFF_SURFACE'   # a sibling of the pinned file
    $'added\t.agents/skills/loom-judge/sub/SKILL.md\tOFF_SURFACE'  # under it, not it
    $'modified\t.agents/skillsx/loom-judge/SKILL.md\tOFF_SURFACE'  # a like-named directory is not the surface
)
for case_line in "${NO_NEEDLE[@]}"; do
    tsv="${case_line%$'\t'*}" want="${case_line##*$'\t'}" path="${tsv#*$'\t'}"
    assert_eq "$want" "$(sk_cls "$tsv" "$path")" "under the installer-spelled pin, $(printf '%s' "$tsv" | tr '\t' ' ') still reads $want"
done
# The spelling maps a LEADING .agents/skills/ only: the same pin under sub/
# names nothing the installer asks for, so it pins nothing.
printf 'sub/agents-skills/loom-judge/SKILL.md\n' > "$HS/.loom/resync-ignore"
assert_eq OFF_SURFACE "$(sk_cls $'modified\tsub/.agents/skills/loom-judge/SKILL.md' sub/.agents/skills/loom-judge/SKILL.md)" "a pin matching only after a non-leading .agents/skills/ -> no needle"
rm -f "$HS/.loom/resync-ignore"
assert_eq "" "$(git -C "$HS" status --short)" "the proof leaves the PR head checkout untouched"

# ---------------------------------------------------------------------
# 1d'. A page beside a SKILL.md (#17896). Since #17871 retire_agent_skills()
# also deletes a marker-carrying file under a `loom-*` directory that the
# release no longer generates at that path, whether or not the skill still
# ships. The classifier vouches for that removal on the installer's own
# predicate and on the release's own installer declaring it.
# ---------------------------------------------------------------------
echo "removed generated skill page (#17896)"
PAGE='.agents/skills/loom-judge/references/judge-reference.md'; RM_PAGE=$'removed\t'"$PAGE"
OLD_PAGE='.agents/skills/loom-old/references/old-reference.md'; RM_OLD_PAGE=$'removed\t'"$OLD_PAGE"
assert_eq PAYLOAD "$(sk_cls "$RM_PAGE" "$PAGE")" "a removed page of a skill the release still ships, marker at the diff base -> PAYLOAD (derived, not listed)"
assert_eq clean "$(last "$(sk "$CLEAN"$'\n'"$RM_PAGE")")" "and a faithful diff with that removal is clean"
assert_eq PAYLOAD "$(sk_cls "$RM_OLD_PAGE" "$OLD_PAGE")" "a removed page of a skill the release retired whole -> PAYLOAD: the page pass runs before the SKILL.md's"
BARE_PAGE='.agents/skills/loom-bare/references/bare-reference.md'
assert_eq PAYLOAD "$(sk_cls $'removed\t'"$BARE_PAGE" "$BARE_PAGE")" "a removed page of a skill that holds no SKILL.md at the base -> PAYLOAD: only one that is something else turns the skill away"

# One removal the installer does not make, each against the fixture.
NOT_RETIRE_PAGE=(
    $'removed\t.agents/skills/loom-judge/references/shipped.md'          # the release still ships the page
    $'removed\t.agents/skills/loom-judge/references/detached.md'         # no marker at the base: consumer-authored or detached
    $'removed\t.agents/skills/loom-judge/references/linked-page.md'      # a symlink at the base: `find -type f` steps over it
    $'removed\t.agents/skills/loom-odd/references/odd-reference.md'      # its skill's SKILL.md path is a directory at the base: both installers leave that skill alone
    $'removed\t.agents/skills/loom-weird/references/weird-reference.md'  # its skill's SKILL.md path is a symlink at the base: the daemon's installer leaves it alone
    $'removed\t.agents/skills/loom-judge/references/absent.md'           # nothing at the base
    $'removed\t.agents/skills/loom-mine/references/mine.md'              # a consumer-authored skill: nothing there to prove
    $'removed\t.agents/skills/repo/references/x.md'                      # not loom-*
    $'modified\t.agents/skills/loom-judge/references/judge-reference.md' # the exception is for a removal only
)
for tsv in "${NOT_RETIRE_PAGE[@]}"; do
    p="${tsv#*$'\t'}"
    OUT="$(sk "$tsv")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" "$p")" "$(printf '%s' "$tsv" | tr '\t' ' ') -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "and it makes the diff dirty"
done

# Ownership is read from the removed page alone, its name taken literally.
for n in 'pg[1].md' 'st*.md'; do
    p=".agents/skills/loom-judge/references/$n"
    assert_eq OFF_SURFACE "$(sk_cls $'removed\t'"$p" "$p")" "an unmarked page ($n) with a marked sibling its name matches -> OFF_SURFACE"
done
for n in 'own[1].md' résumé.md; do
    p=".agents/skills/loom-judge/references/$n"
    assert_eq PAYLOAD "$(sk_cls $'removed\t'"$p" "$p")" "a marked page ($n) -> PAYLOAD"
    assert_eq 100644 "$(_resync_base_mode "$HS" "$SBASE" "$p")" "and its mode is read ($n)"
done
# An absent entry is an empty answer; a tree that cannot be read is a failure.
assert_eq "0:" "$(m="$(_resync_base_mode "$HS" "$SBASE" .agents/skills/loom-bare/SKILL.md)"; echo "$?:$m")" "an absent entry -> success, empty mode"
assert_eq "1:" "$(m="$(_resync_base_mode "$HS" "$(printf '0%.0s' {1..40})" "$PAGE")"; echo "$?:$m")" "a failed tree read -> failure, not absence"

# Fail closed on a diff base it cannot read: the page's regular file and its
# marker are both read there.
assert_eq OFF_SURFACE "$(sk_cls "$RM_PAGE" "$PAGE" "")" "no diff base given -> OFF_SURFACE"
assert_eq OFF_SURFACE "$(sk_cls "$RM_PAGE" "$PAGE" "${SBASE:0:12}")" "an abbreviated diff base -> OFF_SURFACE"
assert_eq OFF_SURFACE "$(sk_cls "$RM_PAGE" "$PAGE" "$(printf '0%.0s' {1..40})")" "a diff base the checkout does not have -> OFF_SURFACE"

# A release whose installer predates #17871 keeps every page, whatever its
# tree lacks: the same tree with the one function gone. The whole-skill
# removal was always that installer's, and is untouched.
REL7_OLD="$WORKDIR/release7-pre17871"; cp -a "$REL7" "$REL7_OLD"
sed '/^retire_agent_skill_file() {$/,/^}$/d' "$REL7/defaults/scripts/resync-installed.sh" > "$REL7_OLD/defaults/scripts/resync-installed.sh"
assert_eq no "$(grep -qx 'retire_agent_skill_file() {' "$REL7_OLD/defaults/scripts/resync-installed.sh" && echo yes || echo no)" "fixture: the older installer lacks the page removal"
assert_eq OFF_SURFACE "$(sk_cls "$RM_PAGE" "$PAGE" "$SBASE" "$REL7_OLD")" "a release whose installer predates #17871 -> OFF_SURFACE: it would keep the page"
assert_eq OFF_SURFACE "$(sk_cls "$RM_OLD_PAGE" "$OLD_PAGE" "$SBASE" "$REL7_OLD")" "the same for a page of a retired skill -> OFF_SURFACE"
assert_eq PAYLOAD "$(sk_cls "$RM_OLD" "$OLD" "$SBASE" "$REL7_OLD")" "while the whole-skill removal is that installer's own -> PAYLOAD"
REL7_NOINSTALLER="$WORKDIR/release7-noinstaller"; cp -a "$REL7" "$REL7_NOINSTALLER"
rm "$REL7_NOINSTALLER/defaults/scripts/resync-installed.sh"
assert_eq OFF_SURFACE "$(sk_cls "$RM_PAGE" "$PAGE" "$SBASE" "$REL7_NOINSTALLER")" "a release tree with no installer script -> OFF_SURFACE"
# And the gates the whole-skill removal already answers to.
assert_eq OFF_SURFACE "$(sk_cls "$RM_PAGE" "$PAGE" "$SBASE" "$REL7_NOMARKER")" "a release with no marker-carrying skill -> OFF_SURFACE"
assert_eq OFF_SURFACE "$(sk_cls "$RM_PAGE" "$PAGE" "$SBASE" "$REL7_NOSKILLS")" "a release without defaults/.agents/skills -> OFF_SURFACE"
assert_eq OFF_SURFACE "$(sk_cls "$RM_PAGE" "$PAGE" "$SBASE" "$WORKDIR/no-such-release")" "an unreadable release tree -> OFF_SURFACE"

# The installer's tracked-ancestor rule (agent_skill_is_tracked): a release
# that holds a link or a file where a directory of pages was keeps the pages
# below it, though neither names anything at the page's own path. Each release
# here is REL7 with one ancestor replaced. The removal is checked on its own
# and as the source of a rename whose destination matches the release.
HS_RN="$WORKDIR/head-ancestor-rename"; cp -a "$HS" "$HS_RN"
mkdir -p "$HS_RN/.loom/scripts"; printf 'payload\n' > "$HS_RN/.loom/scripts/moved.sh"
page_rename() {
    printf 'renamed\t.loom/scripts/moved.sh\t%s\n' "$PAGE" | resync_pr_scope "$1" "$HS_RN" "$SBASE" "$SBASE"
}
anc_release() {
    rm -rf "$WORKDIR/release7-anc"; cp -a "$REL7" "$WORKDIR/release7-anc"
    mkdir -p "$WORKDIR/release7-anc/defaults/scripts"
    printf 'payload\n' > "$WORKDIR/release7-anc/defaults/scripts/moved.sh"
}
anc_release
assert_eq PAYLOAD "$(cls_of "$(page_rename "$WORKDIR/release7-anc")" .loom/scripts/moved.sh)" "fixture: with real directories above it, a rename from a retired page -> PAYLOAD"
for anc in .agents/skills/loom-judge/references .agents/skills/loom-judge .agents/skills .agents; do
    for kind in link file; do
        anc_release
        at="$WORKDIR/release7-anc/defaults/$anc"
        mv "$at" "$WORKDIR/release7-anc/moved-aside"
        if [[ "$kind" == file ]]; then
            printf 'x\n' > "$at"
        else
            mkdir "$WORKDIR/release7-anc/empty-destination"
            ln -s "$WORKDIR/release7-anc/empty-destination" "$at"
        fi
        assert_eq OFF_SURFACE "$(sk_cls "$RM_PAGE" "$PAGE" "$SBASE" "$WORKDIR/release7-anc")" "a removed page below a release $kind at defaults/$anc -> OFF_SURFACE"
        assert_eq OFF_SURFACE "$(cls_of "$(page_rename "$WORKDIR/release7-anc")" .loom/scripts/moved.sh)" "a rename from a page below a release $kind at defaults/$anc -> OFF_SURFACE"
    done
done

# A pin keeps the page, in every spelling the installer reads. The installer's
# own retire_agent_skill_file(), extracted verbatim, decides: it passes
# is_ignored() the report label and the installed path.
# installer_keeps -- yes when it leaves the pinned page in place.
RETIRE_FILE="$(sed -n '/^retire_agent_skill_file() {$/,/^}$/p' "$RESYNC")"
[[ -n "$RETIRE_FILE" ]] || { echo "FATAL: could not read retire_agent_skill_file() from $RESYNC" >&2; exit 1; }
installer_keeps() {
    local root="$WORKDIR/keep" rel='loom-judge/references/judge-reference.md'
    mkdir -p "$root/.agents/skills/${rel%/*}" && printf 'page\n' > "$root/.agents/skills/$rel"
    # shellcheck disable=SC2034  # read by the two extracted installer functions
    (
        eval "$IS_IGNORED"; eval "$RETIRE_FILE"; note() { :; }
        IGNORE_FILE="$HS/.loom/resync-ignore" WRITE_ROOT="$root" DRY_RUN=0 N_SKIPPED=0 N_REMOVED=0
        YELLOW='' GREEN='' BOLD=''
        retire_agent_skill_file "$root/.agents/skills/$rel" "$rel" retired >/dev/null
    )
    [[ -f "$root/.agents/skills/$rel" ]] && echo yes || echo no
}
rm -f "$HS/.loom/resync-ignore"
assert_eq no "$(installer_keeps)" "fixture: unpinned, the installer removes the page"
for pin in '.agents/skills/loom-judge/references/judge-reference.md' \
           './.agents/skills/loom-judge/references/judge-reference.md' \
           'agents-skills/loom-judge/references/judge-reference.md' \
           './agents-skills/loom-judge/references/judge-reference.md' \
           '.loom/agents-skills/loom-judge/references/judge-reference.md' \
           './.loom/agents-skills/loom-judge/references/judge-reference.md'; do
    printf '%s\n' "$pin" > "$HS/.loom/resync-ignore"
    assert_eq yes "$(installer_keeps)" "fixture: the installer honours the pin ($pin) and keeps the page"
    OUT="$(sk "$RM_PAGE")"
    assert_eq REPO_OWNED "$(cls_of "$OUT" "$PAGE")" "a pin ($pin) on the removed page -> REPO_OWNED: the repo's own, not PAYLOAD"
    assert_eq dirty "$(last "$OUT")" "and the diff is dirty"
done
printf 'agents-skills/loom-judge/references/judge-reference.md\n' > "$HS/.loom/resync-ignore"
assert_eq REPO_OWNED "$(sk_cls $'added\t'"$PAGE" "$PAGE")" "the pin does not depend on the change's status: added -> REPO_OWNED"
rm -f "$HS/.loom/resync-ignore"
assert_eq "" "$(git -C "$HS" status --short)" "the proof leaves the PR head checkout untouched"

# A pin the target branch gained after the PR head was cut.
git -C "$CS" checkout -q -b pinned-target main
printf '%s\n' "$PAGE" > "$CS/.loom-pin" && mkdir -p "$CS/.loom" && mv "$CS/.loom-pin" "$CS/.loom/resync-ignore"
git -C "$CS" add -f .loom/resync-ignore && git -C "$CS" commit -qm "pin on target"
PINNED_TIP="$(git -C "$CS" rev-parse HEAD)"
git -C "$CS" checkout -q main
tip_scope() { printf '%s\n' "$RM_PAGE" | resync_pr_scope "$REL7" "$HS" "$SBASE" "$1"; }
assert_eq REPO_OWNED "$(cls_of "$(tip_scope "$PINNED_TIP")" "$PAGE")" "a pin on the target branch alone -> REPO_OWNED"

# The same pin where the target's `.loom` links to another tracked directory:
# ls-tree shows no .loom/resync-ignore, though the installer reads it there.
git -C "$CS" checkout -q -b linked-target main
git -C "$CS" rm -rq --ignore-unmatch .loom && rm -rf "$CS/.loom"
mkdir -p "$CS/loom-state" && printf '%s\n' "$PAGE" > "$CS/loom-state/resync-ignore"
ln -s loom-state "$CS/.loom"
git -C "$CS" add -f .loom loom-state && git -C "$CS" commit -qm "pin on target, behind a linked .loom"
LINKED_TIP="$(git -C "$CS" rev-parse HEAD)"
assert_eq "$PAGE" "$(cat "$CS/.loom/resync-ignore")" "fixture: the pin is readable through the linked .loom"
git -C "$CS" checkout -q main
OUT="$(tip_scope "$LINKED_TIP")"
assert_eq REPO_OWNED "$(cls_of "$OUT" "$PAGE")" "a target pin behind a linked .loom -> REPO_OWNED, never PAYLOAD"
assert_eq dirty "$(last "$OUT")" "and the diff is dirty"
for bad in "" 0000000000000000000000000000000000000000 main; do
    assert_eq OFF_SURFACE "$(cls_of "$(tip_scope "$bad")" "$PAGE")" "an unreadable target tip ('$bad') -> OFF_SURFACE"
    # Unread pins could name a modified payload file as much as a removed one.
    OUT="$(printf 'modified\t.loom/docs/d.md\n' | resync_pr_scope "$REL" "$HS" "$SBASE" "$bad")"
    assert_eq dirty "$(last "$OUT")" "an unreadable target tip ('$bad') -> a payload modification is dirty"
done
OUT="$(printf 'modified\t.loom/docs/d.md\n' | resync_pr_scope "$REL" "$HS" "$SBASE" "$SBASE")"
assert_eq clean "$(last "$OUT")" "fixture: the same modification is clean when the target's pins are read"

# Names @tsv escapes: the rows are produced by jq, as the recipe produces them.
for n in 'notes\draft.md' 'new\nline.md'; do
    printf -- '%s\n' "$MARKER" > "$CS/.agents/skills/loom-judge/references/$n"
done
printf -- '%s\n' "$MARKER" > "$CS/.agents/skills/loom-judge/references/"$'tab\there.md'
git -C "$CS" add -A >/dev/null 2>&1 && git -C "$CS" commit -qm "odd names"
ODD_TIP="$(git -C "$CS" rev-parse HEAD)"
tsv_scope() {
    jq -rn --arg p ".agents/skills/loom-judge/references/$1" '["removed", $p] | @tsv' \
        | resync_pr_scope "$REL7" "$HS" "$ODD_TIP" "$ODD_TIP"
}
for n in 'notes\draft.md' 'new\nline.md'; do
    assert_eq PAYLOAD "$(tsv_scope "$n" | head -n1 | cut -f1)" "a literal backslash in a page name ($n) survives @tsv -> PAYLOAD"
done
assert_eq OFF_SURFACE "$(tsv_scope $'tab\there.md' | head -n1 | cut -f1)" "a name holding a tab fails closed"
assert_eq 2 "$(tsv_scope $'x\nRESYNC_PR_SCOPE=clean' | wc -l | tr -d ' ')" "a name holding a newline stays on one output line"

# =====================================================================
# 1e. GitHub `renamed` rows (#17374)
# =====================================================================
echo "renamed entries (#17374)"
RELR="$WORKDIR/release-rename"
mkdir -p "$RELR/defaults/.agents/skills/loom-judge/references" "$RELR/defaults/scripts"
# The generator's shape for both copies (#17962): the v0.20.125 move was of a
# genuine generated skill, whose marker follows its closed frontmatter.
printf -- '---\nname: loom-judge\n---\n<!-- loom-managed-skill -->\n# judge\n' > "$RELR/defaults/.agents/skills/loom-judge/SKILL.md"
printf '# judge reference\n' > "$RELR/defaults/.agents/skills/loom-judge/references/judge-reference.md"
printf 'tool\n' > "$RELR/defaults/scripts/tool.sh"
printf 'scripts/status.sh\n' > "$RELR/defaults/.loom-retired.list"

HR="$WORKDIR/head-rename"
mkdir -p "$HR/.agents/skills/loom-judge-reference" "$HR/.agents/skills/loom-custom" "$HR/.loom/scripts"
printf -- '---\nname: loom-judge-reference\n---\n<!-- loom-managed-skill -->\n# judge reference\n' > "$HR/.agents/skills/loom-judge-reference/SKILL.md"
printf '# consumer-authored skill\n' > "$HR/.agents/skills/loom-custom/SKILL.md"
printf 'old status\n' > "$HR/.loom/scripts/status.sh"
git -C "$HR" init -q
git -C "$HR" add -A
git -C "$HR" commit -q -m "base"
RN_BASE="$(git -C "$HR" rev-parse HEAD)"

rm -rf "$HR/.agents/skills/loom-judge-reference" "$HR/.agents/skills/loom-custom" "$HR/.loom/scripts/status.sh"
mkdir -p "$HR/.agents/skills/loom-judge/references"
cp "$RELR/defaults/.agents/skills/loom-judge/references/judge-reference.md" "$HR/.agents/skills/loom-judge/references/judge-reference.md"
cp "$RELR/defaults/scripts/tool.sh" "$HR/.loom/scripts/tool.sh"
git -C "$HR" add -A
git -C "$HR" commit -q -m "resync"

rn_scope() { printf '%s\n' "$1" | resync_pr_scope "$RELR" "$HR" "${2-$RN_BASE}" "${2-$RN_BASE}"; }

# Exact v0.20.125 generated-skill move as the only row -> PAYLOAD and clean.
OUT="$(rn_scope $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t.agents/skills/loom-judge-reference/SKILL.md')"
assert_eq PAYLOAD "$(cls_of "$OUT" .agents/skills/loom-judge/references/judge-reference.md)" "valid generated-skill rename -> PAYLOAD"
assert_eq clean "$(last "$OUT")" "valid generated-skill rename as only row -> clean"

# Published jq input shape from the recipe, fed directly into resync_pr_scope.
if command -v jq >/dev/null 2>&1; then
    RN_JSON='[{"status":"renamed","filename":".agents/skills/loom-judge/references/judge-reference.md","previous_filename":".agents/skills/loom-judge-reference/SKILL.md"},{"status":"added","filename":".loom/scripts/tool.sh"}]'
    OUT="$(printf '%s' "$RN_JSON" | jq -r '.[] | [.status, .filename, (.previous_filename // empty)] | @tsv' | resync_pr_scope "$RELR" "$HR" "$RN_BASE" "$RN_BASE")"
    assert_eq PAYLOAD "$(cls_of "$OUT" .agents/skills/loom-judge/references/judge-reference.md)" "published jq recipe: renamed skill -> PAYLOAD"
    assert_eq PAYLOAD "$(cls_of "$OUT" .loom/scripts/tool.sh)" "published jq recipe: added file without previous_filename -> PAYLOAD"
    assert_eq clean "$(last "$OUT")" "published jq recipe: mixed renamed + added -> clean"
fi

# Listed retirement rename -> PAYLOAD and clean.
OUT="$(rn_scope $'renamed\t.loom/scripts/tool.sh\t.loom/scripts/status.sh')"
assert_eq PAYLOAD "$(cls_of "$OUT" .loom/scripts/tool.sh)" "listed retirement rename -> PAYLOAD"
assert_eq clean "$(last "$OUT")" "listed retirement rename -> clean"

# A byte-identical defaults file can still be excluded from the installed
# payload. The same membership rule applies whether GitHub pairs the retirement
# with an addition or reports the addition on its own.
printf '  .claude/commands/loom/internal.md  # Loom-only\n' > "$RELR/defaults/.loom-internal.list"
for dest in \
    .loom/hooks/example-context/universal.md \
    .loom/hooks/guard-readonly-dirs.sh.template \
    .loom/hooks/example-context/example.sh \
    .claude/commands/loom/internal.md; do
    src="${dest#.loom/}"
    mkdir -p "$RELR/defaults/$(dirname "$src")" "$HR/$(dirname "$dest")"
    printf 'release bytes\n' > "$RELR/defaults/$src"
    cp "$RELR/defaults/$src" "$HR/$dest"
    OUT="$(rn_scope "$(printf 'renamed\t%s\t.loom/scripts/status.sh' "$dest")")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" "$dest")" "rename to excluded payload ($dest) -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "rename to excluded payload ($dest) -> dirty"
    OUT="$(rn_scope "$(printf 'added\t%s' "$dest")")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" "$dest")" "addition to excluded payload ($dest) -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "addition to excluded payload ($dest) -> dirty"
done

for hook in hooks/guard.sh hooks/tests/test-hook.sh; do
    mkdir -p "$RELR/defaults/$(dirname "$hook")" "$HR/.loom/$(dirname "$hook")"
    printf 'release hook\n' > "$RELR/defaults/$hook"
    cp "$RELR/defaults/$hook" "$HR/.loom/$hook"
    OUT="$(rn_scope "$(printf 'renamed\t.loom/%s\t.loom/scripts/status.sh' "$hook")")"
    assert_eq PAYLOAD "$(cls_of "$OUT" ".loom/$hook")" "rename to installed hook ($hook) -> PAYLOAD"
    assert_eq clean "$(last "$OUT")" "rename to installed hook ($hook) -> clean"
done

# A listed retirement is matched at its installed path (scripts/status.sh ->
# .loom/scripts/status.sh); a repo-root namesake is the consumer's (#17378).
mkdir -p "$HR/scripts"; printf 'consumer\n' > "$HR/scripts/status.sh"
OUT="$(rn_scope $'renamed\t.loom/scripts/tool.sh\tscripts/status.sh')"
assert_eq OFF_SURFACE "$(cls_of "$OUT" .loom/scripts/tool.sh)" "rename from repo-root namesake of a listed retirement -> OFF_SURFACE"
assert_eq dirty "$(last "$OUT")" "rename from repo-root namesake of a listed retirement -> dirty"
OUT="$(printf 'removed\tscripts/status.sh\n' | resync_pr_scope "$RELR" "$HR" "$RN_BASE" "$RN_BASE")"
assert_eq OFF_SURFACE "$(cls_of "$OUT" scripts/status.sh)" "removal of repo-root namesake of a listed retirement -> OFF_SURFACE"
assert_eq dirty "$(last "$OUT")" "removal of repo-root namesake of a listed retirement -> dirty"
OUT="$(printf 'removed\t.loom/scripts/status.sh\n' | resync_pr_scope "$RELR" "$HR" "$RN_BASE" "$RN_BASE")"
assert_eq PAYLOAD "$(cls_of "$OUT" .loom/scripts/status.sh)" "removal of the installed path of a listed retirement -> PAYLOAD"
rm -rf "$HR/scripts"

# Rejection cases -> OFF_SURFACE and dirty.
for rn_case in \
    $'renamed\t.agents/skills/loom-judge/references/judge-reference.md' \
    $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t.agents/skills/loom-judge/references/judge-reference.md' \
    $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t/etc/passwd' \
    $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t../escape' \
    $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t.agents/skills/../loom-judge-reference/SKILL.md' \
    $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t.agents/skills/loom-custom/SKILL.md' \
    $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t.agents/skills/loom-judge/SKILL.md' \
    $'renamed\tsrc/design.v\t.loom/scripts/status.sh' \
    $'renamed\t.loom/scripts/unknown.sh\t.loom/scripts/status.sh'; do
    dest="$(awk -F'\t' '{print $2}' <<<"$rn_case")"
    OUT="$(rn_scope "$rn_case")"
    assert_eq OFF_SURFACE "$(cls_of "$OUT" "$dest")" "rejected rename ($(printf '%s' "$rn_case" | tr '\t' ' ')) -> OFF_SURFACE"
    assert_eq dirty "$(last "$OUT")" "rejected rename -> dirty"
done

# Missing DIFF_BASE leaves marker-proven skill rename unproven -> OFF_SURFACE, dirty.
OUT="$(rn_scope $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t.agents/skills/loom-judge-reference/SKILL.md' '')"
assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/skills/loom-judge/references/judge-reference.md)" "renamed retired skill without DIFF_BASE -> OFF_SURFACE"
assert_eq dirty "$(last "$OUT")" "renamed retired skill without DIFF_BASE -> dirty"

# Byte-different destination -> OFF_SURFACE, dirty.
printf '# drifted\n' > "$HR/.agents/skills/loom-judge/references/judge-reference.md"
OUT="$(rn_scope $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t.agents/skills/loom-judge-reference/SKILL.md')"
assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/skills/loom-judge/references/judge-reference.md)" "byte-different rename destination -> OFF_SURFACE"
assert_eq dirty "$(last "$OUT")" "byte-different rename destination -> dirty"

# Symlinked destination -> OFF_SURFACE, dirty.
ln -sf "$RELR/defaults/.agents/skills/loom-judge/references/judge-reference.md" "$HR/.agents/skills/loom-judge/references/judge-reference.md"
OUT="$(rn_scope $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t.agents/skills/loom-judge-reference/SKILL.md')"
assert_eq OFF_SURFACE "$(cls_of "$OUT" .agents/skills/loom-judge/references/judge-reference.md)" "symlinked rename destination -> OFF_SURFACE"
assert_eq dirty "$(last "$OUT")" "symlinked rename destination -> dirty"

# Restore faithful destination for pin & repo-owned checks.
rm -f "$HR/.agents/skills/loom-judge/references/judge-reference.md"
cp "$RELR/defaults/.agents/skills/loom-judge/references/judge-reference.md" "$HR/.agents/skills/loom-judge/references/judge-reference.md"

# Repo-owned path on either side -> REPO_OWNED, dirty.
OUT="$(rn_scope $'renamed\t.loom/config.json\t.loom/scripts/status.sh')"
assert_eq REPO_OWNED "$(cls_of "$OUT" .loom/config.json)" "repo-owned destination -> REPO_OWNED"
assert_eq dirty "$(last "$OUT")" "repo-owned destination -> dirty"
OUT="$(rn_scope $'renamed\t.loom/scripts/tool.sh\t.loom/config.json')"
assert_eq REPO_OWNED "$(cls_of "$OUT" .loom/scripts/tool.sh)" "repo-owned source -> REPO_OWNED"
assert_eq dirty "$(last "$OUT")" "repo-owned source -> dirty"

# Pins on destination or source, in repo-relative and installer spellings -> REPO_OWNED, dirty.
for pin in \
    '.agents/skills/loom-judge/references/judge-reference.md' \
    'agents-skills/loom-judge/references/judge-reference.md' \
    '.loom/agents-skills/loom-judge/references/judge-reference.md' \
    '.agents/skills/loom-judge-reference/SKILL.md' \
    'agents-skills/loom-judge-reference/SKILL.md' \
    '.loom/agents-skills/loom-judge-reference/SKILL.md'; do
    printf '%s\n' "$pin" > "$HR/.loom/resync-ignore"
    OUT="$(rn_scope $'renamed\t.agents/skills/loom-judge/references/judge-reference.md\t.agents/skills/loom-judge-reference/SKILL.md')"
    assert_eq REPO_OWNED "$(cls_of "$OUT" .agents/skills/loom-judge/references/judge-reference.md)" "pin ($pin) on rename -> REPO_OWNED"
    assert_eq dirty "$(last "$OUT")" "pin ($pin) on rename -> dirty"
done
rm -f "$HR/.loom/resync-ignore"

# =====================================================================
# 2. The two role copies, and the two skill twins, are the same code
# =====================================================================
echo "mirrors"
assert_eq "$SHARED_FN" "$(fence_with "$SHARED_SKILL" 'resync_pr_scope() {')" "the shared skill twin carries the same classifier"
assert_eq "$SHARED_FN" "$(fence_with "$DOCTOR_SHARED_SKILL" 'resync_pr_scope() {')" "the Doctor shared skill twin carries the same classifier"
assert_eq "" "$(fence_with "$JUDGE_MD" 'resync_pr_scope() {')$(fence_with "$DOCTOR_MD" 'resync_pr_scope() {')" "judge.md and doctor.md carry no copy of the classifier (one source, load-gated)"
assert_eq "" "$(fence_with "$JUDGE_MD" 'resync_pr_title() {')$(fence_with "$DOCTOR_MD" 'resync_pr_title() {')" "judge.md and doctor.md carry no copy of the title trigger (one source, load-gated)"

# links_to <page> <file name> -- <page> has a Markdown link whose destination
# is the sibling <file name> itself: bare or "./"-prefixed, with or without a
# "#fragment". The name in a label or in prose, or inside a longer destination
# (<file name>.old), takes a reader nowhere.
links_to() {
    local dest
    while IFS= read -r dest; do
        dest="${dest#']('}"
        dest="${dest%')'}"
        dest="${dest%%#*}"
        [[ "${dest#./}" == "$2" ]] && return 0
    done < <(grep -oE '\]\([^()[:space:]]+\)' "$1")
    return 1
}
# Pinned here because this tree's single page never needs a link.
for d in 'p-part2.md yes' './p-part2.md#a-heading yes' 'p-part2.md.old no' \
    'p-part2.md.old#a-heading no' 'old-p-part2.md no' 'gone/p-part2.md no'; do
    printf -- '- [p-part2.md](%s)\n' "${d% *}" > "$WORKDIR/link.md"
    assert_eq "${d##* }" "$(links_to "$WORKDIR/link.md" p-part2.md && echo yes || echo no)" "links_to: destination '${d% *}'"
done

# reach <skill> <heading line> -- a reader who opens
# resync-pr-upstream-defects.md reaches <heading line>: it is on that first
# page, or the first page links to the part holding it. The generator moves each
# contents-list link to the part its section was split onto and adds a split
# index to the first page (#17988), so a split must not strand the rule or a
# role's disposition on a page nothing points at.
reach() {
    local first hits page f
    first="$SKILLS_DIR/$1/references/resync-pr-upstream-defects.md"
    hits="$(while read -r f; do grep -qxF -- "$2" "$f" && echo "$f"; done < <(shared_pages "$1"))"
    assert_eq 1 "$(grep -c . <<<"$hits")" "$1: one generated page carries '$2'"
    page="$(head -n1 <<<"$hits")"
    linked=no
    [[ "$page" == "$first" ]] && linked=yes
    links_to "$first" "${page##*/}" && linked=yes
    assert_eq yes "$linked" "$1: the first page reaches '$2' directly or through a link"
}
reach loom-judge '## Rule and proof (Judge and Doctor)'
reach loom-judge '## Judge: approve'
reach loom-doctor '## Rule and proof (Judge and Doctor)'
reach loom-doctor '## Doctor: hand back with no push'

# The trigger and the role docs' own resync guards -- judge.md's "no
# automated update" guard (#16226, #16170) and doctor.md's drift gate
# (#16126) -- are one notion of a resync PR title: the pattern lists must
# stay equal, so a form added to one and not the other is a visible drift.
# alt <case-patterns> -- the alternatives of a case pattern list, sorted; the
# list's closing ")" is not an alternative.
alt() { tr '|' '\n' <<<"${1%)}" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//' | grep -v '^$' | sort | tr '\n' '|'; }
TRIGGER="$(sed -n 's/^  case "[$][{]1:-}" in \(.*\) return 0 ;; esac$/\1/p' <<<"$SHARED_FN")"
[[ -n "$TRIGGER" ]] || { echo "FATAL: could not read the patterns from resync_pr_title()" >&2; exit 1; }
GUARDS="$(grep -h -F 'case "$RS_TITLE" in' "$JUDGE_MD" "$DOCTOR_MD" \
    | sed -E 's/^[[:space:]]*case "[$]RS_TITLE" in //; s/\)[[:space:]]*$//' | sort -u)"
assert_eq yes "$( [[ -n "$GUARDS" && "$(wc -l <<<"$GUARDS")" -eq 1 ]] && echo yes || echo no )" "judge.md and doctor.md key every resync guard on the same pattern pair"
assert_eq "$(alt "$TRIGGER")" "$(alt "$GUARDS")" "the title trigger is that same pattern pair: a resync PR those guards protect is one this rule can waive"

# =====================================================================
# 3. Surface parity with land-resync-commit.sh
# =====================================================================
echo "surface parity"
# table_patterns <fn-src> -- every path pattern the classifier accepts as
# resync output, read from its own table lines.
table_patterns() {
    local map managed e
    map="$(sed -n "s/^  local map='\(.*\)'$/\1/p" <<<"$1")"
    managed="$(sed -n "s/^  local managed='\(.*\)'$/\1/p" <<<"$1")"
    if [[ -z "$map" || -z "$managed" ]]; then echo "FATAL: classifier table lines not found" >&2; return 1; fi
    {
        for e in $map; do e="${e%%:*}"; [[ "$e" == */ ]] && e="$e*"; printf '%s\n' "$e"; done
        # shellcheck disable=SC2086  # word-split the table on purpose
        printf '%s\n' $managed
    } | sort -u
}
# The first case arm of is_resync_surface_path(): one pattern list,
# `\`-continued, up to the `)` that closes it.
land_patterns() {
    awk '
        /^is_resync_surface_path\(\) \{$/ { infn = 1; next }
        infn && /^}/ { exit }
        infn && !incase && /case .* in$/ { incase = 1; next }
        incase {
            sub(/\\$/, "")
            if (index($0, ")")) { print substr($0, 1, index($0, ")") - 1); exit }
            print
        }' "$LAND_RESYNC" | tr '|' '\n' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//' | grep -v '^$' | sort -u
}
TABLE="$(table_patterns "$SHARED_FN")" || exit 1
LAND="$(land_patterns)"
[[ -n "$LAND" ]] || { echo "FATAL: could not read is_resync_surface_path() from $LAND_RESYNC" >&2; exit 1; }
# The two lists differ only as declared:
#  - Table-only: package.json is resync output that land-resync-commit.sh's
#    list does not name, for a documented reason: it is resync-installed.sh's
#    #4285 field edit.
#  - Land-only: .agents/hooks.json (#17432). The landing helper names the
#    candidate path before checking its content. The classifier checks content
#    via _resync_agents_hooks_wiring (#17377) outside its path table.
#  - .loom/AGENTS.md (#17435) used to be table-only too; both staging
#    classifiers name it now, so it must stay in BOTH lists.
EXTRAS=$'package.json'
PROVED=$'.agents/hooks.json'
assert_eq "$(grep -vxF -f <(printf '%s\n' "$PROVED") <<<"$LAND")" "$(grep -vxF -f <(printf '%s\n' "$EXTRAS") <<<"$TABLE")" "the classifier's surface table mirrors is_resync_surface_path() exactly, save the declared differences"
assert_eq "$(sort <<<"$EXTRAS")" "$(grep -xF -f <(printf '%s\n' "$EXTRAS") <<<"$TABLE" | sort)" "the classifier also knows the one path only resync-installed.sh writes"
assert_eq "$PROVED" "$(grep -xF -f <(printf '%s\n' "$PROVED") <<<"$LAND")" "land-resync-commit.sh names .agents/hooks.json as a candidate"
assert_eq yes "$(grep -qF '[[ "$p" == .agents/hooks.json ]]' <<<"$SHARED_FN" && echo yes || echo no)" "the classifier admits .agents/hooks.json through its wiring proof"
assert_eq "" "$(grep -xF -f <(printf '%s\n' "$PROVED") <<<"$TABLE")" "no table entry admits .agents/hooks.json without the proof"
assert_eq ".loom/AGENTS.md" "$(grep -xF -f <(printf '%s\n' ".loom/AGENTS.md") <<<"$LAND")" "land-resync-commit.sh names the backfilled guide .loom/AGENTS.md (#17435)"

# =====================================================================
# 4. The prose: each role carries the rule once, with its dispositions
# =====================================================================
echo "prose"
# flat <text> -- newlines folded to single spaces, so a prose assertion holds
# however the paragraph is re-wrapped (code fences are compared verbatim
# elsewhere, never flattened).
flat() { tr '\n' ' ' <<<"$1" | tr -s ' '; }
SEC="$(flat "$(cat "$SHARED_MD")")"
SSEC="$(flat "$(cat "$SHARED_SKILL")")"
DSEC="$(flat "$(cat "$DOCTOR_SHARED_SKILL")")"
JGATE="$(section_of "$JUDGE_MD" "$JUDGE_SECTION")"
DGATE="$(section_of "$DOCTOR_MD" "$DOCTOR_SECTION")"
JSGATE="$(section_of "$JUDGE_SKILL" "$JUDGE_SECTION")"
DSGATE="$(section_of "$DOCTOR_SKILL" "$DOCTOR_SECTION")"
[[ -n "$JGATE" ]] || { echo "FATAL: judge.md lacks '$JUDGE_SECTION'" >&2; exit 1; }
[[ -n "$DGATE" ]] || { echo "FATAL: doctor.md lacks '$DOCTOR_SECTION'" >&2; exit 1; }
pass "judge.md and doctor.md each carry their load gate"
assert_eq 1 "$(grep -cF "$JUDGE_SECTION" "$JUDGE_MD")" "the Judge gate appears once in judge.md"
assert_eq 1 "$(grep -cF "$DOCTOR_SECTION" "$DOCTOR_MD")" "the Doctor gate appears once in doctor.md"
# gate <name> <gate-section> -- one load gate, in a role file and in its skill
# twin (#17039): the table row alone must name both title forms (the sentence
# above it cannot carry a form for it), and so must that sentence.
gate() {
    local row rest needle
    row="$(grep -F -- '| [`resync-pr-upstream-defects.md`]' <<<"$2")"
    assert_eq yes "$( [[ -n "$row" && "$(wc -l <<<"$row")" -eq 1 ]] && echo yes || echo no )" "$1: one load-gate row names the shared file"
    rest="$(flat "${2//"$row"/}")"
    for needle in 'chore: resync installed Loom surfaces' 'chore(loom): resync installed Loom to v'; do
        assert_contains "$row" "$needle" "$1: the load-gate row names $needle"
        assert_contains "$rest" "$needle" "$1: the rule's sentence names $needle"
    done
}
gate judge.md "$JGATE"
gate doctor.md "$DGATE"
gate loom-judge/SKILL.md "$JSGATE"
gate loom-doctor/SKILL.md "$DSGATE"
# The gates stay small: the body lives in the shared file, not in the roles.
JUDGE_GATE_LINES=$(wc -l <<<"$(section_of "$JUDGE_MD" "$JUDGE_SECTION")")
assert_eq yes "$( ((JUDGE_GATE_LINES <= 12)) && echo yes || echo no )" "the Judge gate stays a few lines (load-gated, not always-loaded)"
DOCTOR_GATE_LINES=$(wc -l <<<"$(section_of "$DOCTOR_MD" "$DOCTOR_SECTION")")
assert_eq yes "$( ((DOCTOR_GATE_LINES <= 12)) && echo yes || echo no )" "the Doctor gate stays a few lines (load-gated, not always-loaded)"
assert_eq 1 "$(grep -c '^\*\*Load when\*\*' "$SHARED_MD")" "the shared file states its load trigger once"
assert_eq 1 "$(grep -cF '## Judge: approve' "$SHARED_MD")" "the shared file has one Judge disposition"
assert_eq 1 "$(grep -cF '## Doctor: hand back with no push' "$SHARED_MD")" "the shared file has one Doctor disposition"

for needle in 'RESYNC_PR_SCOPE=clean' 'repo-owned-files.md' '2AMLogic/loom' \
              'gh issue list -R 2AMLogic/loom --state all --search' \
              'create-issue.sh --repo 2AMLogic/loom --label loom:triage' \
              'no linked issue: intentional' '--reviews-reconciled' '--overrules-prior' \
              'doctor-handback' 'disputed' 'Do not route it to the operator' 'never pin the file' \
              'would prune manifest entry' 'ensure_project_hook_wiring' 'ensure_agents_hooks_json' 'DIFF_BASE' \
              'retire_agent_skills' 'loom-managed-skill' \
              'resync_agent_skills' 'agents-skills/<name>/SKILL.md' \
              'An added, removed or renamed settings file never qualifies'; do
    assert_contains "$SEC" "$needle" "resync-pr-upstream-defects.md: $needle"
    assert_contains "$SSEC" "$needle" "shared skill twin: $needle"
    assert_contains "$DSEC" "$needle" "Doctor shared skill twin: $needle"
done
# The trigger is stated for both title forms, once, in the shared file and each
# role's skill twin (#17039): in the load trigger and in condition 1, which is
# checked with the shipped predicate. The old carve-out -- the daemon's form
# "proven" elsewhere, so to be evaluated normally -- is what sent
# daemon-titled PRs to the operator; it must not come back.
load_when() { awk '/^\*\*Load when\*\*/ { on = 1 } on && /^$/ { exit } on' "$1"; }
condition_1() { awk '/^1\. The title begins/ { on = 1 } /^2\. / { exit } on' "$1"; }
for pair in "resync-pr-upstream-defects.md"$'\t'"$SHARED_MD" \
            "shared skill twin"$'\t'"$SHARED_SKILL" \
            "Doctor shared skill twin"$'\t'"$DOCTOR_SHARED_SKILL"; do
    n="${pair%%$'\t'*}" f="${pair#*$'\t'}"
    LW="$(flat "$(load_when "$f")")"; C1="$(flat "$(condition_1 "$f")")"
    [[ -n "$LW" && -n "$C1" ]] || { echo "FATAL: $n lost its load trigger or condition 1" >&2; exit 1; }
    for needle in 'chore: resync installed Loom surfaces' 'chore(loom): resync installed Loom to v'; do
        assert_contains "$LW" "$needle" "$n: the load trigger names $needle"
        assert_contains "$C1" "$needle" "$n: condition 1 names $needle"
    done
    assert_contains "$C1" 'resync_pr_title' "$n: condition 1 is checked with the shipped predicate"
done
assert_not_contains "$SEC" 'Evaluate it normally' "resync-pr-upstream-defects.md no longer sends the daemon's form to a normal review"
assert_not_contains "$SSEC" 'Evaluate it normally' "nor does the shared skill twin"
assert_not_contains "$DSEC" 'Evaluate it normally' "nor does the Doctor shared skill twin"
assert_contains "$SEC" '| `RESYNC_PR_TITLE=no` |' "the table says what a non-resync title means"
# The dry-run command the roles are told to run carries the flags part 5 pins.
JCMD="$(fence_with "$SHARED_MD" 'resync-installed.sh --dry-run')"
[[ -n "$JCMD" ]] || { echo "FATAL: the shared file does not prescribe the resync-installed.sh dry-run" >&2; exit 1; }
assert_contains "$JCMD" 'resync-installed.sh --dry-run --output' "prescribes --dry-run --output (the only form legal from a linked worktree)"
assert_contains "$JCMD" '--source "$REL"' "prescribes --source naming the release"
assert_contains "$JCMD" ".[] | [.status, .filename, (.previous_filename // empty)] | @tsv" "feeds the classifier status+path+previous_filename from the paginated files endpoint"
assert_contains "$JCMD" '--paginate' "fetches every page of the changed-file list"
assert_contains "$JCMD" 'repos/2AMLogic/loom/compare/main...$LOOM_COMMIT' "proves the release is in upstream main history"
assert_contains "$JCMD" 'resync_pr_scope "$REL" . "$DIFF_BASE" "$TARGET"' "hands the classifier the PR's diff base (#16491)"
assert_contains "$JCMD" '.merge_base_commit.sha' "takes the diff base as the merge base the file list is measured from"
# Run the recipe's base-ref lookup and fetch with a stub forge and real Git.
FETCH_RECIPE="$WORKDIR/fetch-target.sh"
sed -n '/^BASE_REF=/p; /git fetch -q origin/p' <<<"$JCMD" > "$FETCH_RECIPE"
FO="$WORKDIR/fetch-origin"; FC="$WORKDIR/fetch-clone"
git init -q -b main "$FO" && git -C "$FO" commit -q --allow-empty -m tagged && git -C "$FO" tag series
git -C "$FO" commit -q --allow-empty -m tip && git -C "$FO" branch series
git clone -q "$FO" "$FC"
fetched() (
    local base_ref="$1" lookup_status="${2:-0}"
    cd "$FC" || exit 1
    gh() {
        printf '%s\n' "$base_ref"
        return "$lookup_status"
    }
    TARGET=stale
    # shellcheck source=/dev/null
    PR_NUMBER=1 source "$FETCH_RECIPE" 2>/dev/null
    printf '%s:%s' "$?" "$TARGET"
)
assert_eq "0:$(git -C "$FO" rev-parse refs/heads/series)" "$(fetched series)" "the target is the branch, not a same-named tag"
assert_eq "0:" "$(fetched '')" "no base ref -> no target"
assert_eq "0:" "$(fetched no-such-branch)" "a missing base branch -> no target"
assert_eq "0:" "$(fetched series 1)" "a failed forge lookup clears even a nonempty base ref"
assert_contains "$JCMD" "repos/2AMLogic/loom/tarball/\$LOOM_COMMIT" "takes the release tree at the PR's own loom_commit"
# A clean verdict is bound to what was checked. The recipe's own scope lines
# run with a stub forge whose file listing -- read between the capture and the
# verdict -- first moves the PR or its destination, as a peer would.
SCOPE_RECIPE="$WORKDIR/scope-recipe.sh"
sed -n '/^HEAD_SHA=/,/^# 2\./{/^#/d;p;}' <<<"$JCMD" > "$SCOPE_RECIPE"
bound_scope() (
    local event="$1" o="$WORKDIR/bound-origin-$1" c="$WORKDIR/bound-clone-$1" state="$WORKDIR/bound-state-$1"
    git init -q -b main "$o" && git -C "$o" commit -q --allow-empty -m base && git -C "$o" branch other
    git clone -q "$o" "$c" && cd "$c" || exit 1
    printf '%s main\n' "$(git rev-parse HEAD)" > "$state"
    gh() {
        case "$*" in
            *'.head.sha + '*) [[ "$event" != unreadable ]] && cat "$state" ;;
            */files*)
                case "$event" in
                    pinned)
                        mkdir -p "$o/.loom" && printf '.loom/docs/d.md\n' > "$o/.loom/resync-ignore"
                        git -C "$o" add -f .loom/resync-ignore && git -C "$o" commit -qm pin ;;
                    retargeted) printf '%s other\n' "$(git -C "$c" rev-parse HEAD)" > "$state" ;;
                    pushed) printf '%040d main\n' 1 > "$state" ;;
                    deleted) git -C "$o" checkout -q other && git -C "$o" branch -q -D main ;;
                esac
                printf 'modified\t.loom/docs/d.md\n'
                [[ "$event" != failed ]] ;;
            */compare/*) git -C "$c" rev-parse HEAD ;;
            *.changed_files*) if [[ "$event" == short ]]; then echo 2; else echo 1; fi ;;
            *) echo main ;;
        esac
    }
    # shellcheck source=/dev/null
    PR_NUMBER=1 source "$SCOPE_RECIPE" 2>/dev/null
)
OUT="$(bound_scope none)"
assert_eq clean "$(last "$OUT")" "an unmoved PR and destination keep the recipe's clean verdict"
assert_eq PAYLOAD "$(cls_of "$OUT" .loom/docs/d.md)" "and its per-file lines"
for event in pinned retargeted pushed deleted unreadable; do
    OUT="$(bound_scope "$event")"
    assert_eq dirty "$(last "$OUT")" "the recipe's verdict is dirty when the read finds: $event"
    assert_eq 1 "$(grep -c '^RESYNC_PR_SCOPE=' <<<"$OUT")" "with one verdict line ($event)"
done
# The listing gate (#17987) stands in front of the same lines.
for event in failed short; do
    assert_eq "RESYNC_PR_SCOPE=dirty" "$(bound_scope "$event")" "a $event listing -> dirty alone through the whole step"
done

# Condition 1 is run, not eyeballed (#17039): the recipe reads the title
# through the shipped trigger and prints its verdict like the scope verdict.
assert_contains "$JCMD" 'resync_pr_title "$PR_TITLE"' "runs the shipped title trigger (condition 1)"
assert_contains "$JCMD" 'RESYNC_PR_TITLE=' "and prints its verdict beside RESYNC_PR_SCOPE="
# One named scratch parent, removed after the dry-run (#16243: the release tree
# is ~92 MB and a shared dispatch worker's TMPDIR is never swept between
# sessions). Its removal and the rc it prints are run for real in part 5.
assert_contains "$JCMD" 'SCRATCH=$(mktemp -d)' "names the one scratch parent, so the recipe can remove it"
assert_contains "$JCMD" 'tar -xz -C "$SCRATCH"' "extracts the release under the scratch parent"
assert_contains "$JCMD" '"$SCRATCH"/*/' "re-points REL at the extracted tree without losing the parent"
assert_contains "$JCMD" 'resync-installed.sh --dry-run --output "$SCRATCH/staging" --source "$REL"' "stages the dry-run under the scratch parent"
assert_contains "$JCMD" 'rm -rf "$SCRATCH"' "removes the scratch parent"
assert_not_contains "$JCMD" '"$(mktemp -d)' "every scratch directory the recipe creates is named (SCRATCH), so each can be removed"
assert_eq "$JCMD" "$(fence_with "$SHARED_SKILL" 'resync-installed.sh --dry-run')" "the shared skill twin prescribes the same dry-run"
assert_eq "$JCMD" "$(fence_with "$DOCTOR_SHARED_SKILL" 'resync-installed.sh --dry-run')" "the Doctor shared skill twin prescribes the same dry-run"
pass "the shared file pins the dry-run flags"

# recipe_title <title> -- the recipe's own title step, run as written with gh
# stubbed to answer <title>: both resync PR forms print yes, anything else
# no (#17039).
RECIPE_TITLE="$(sed -n '/^PR_TITLE=/p;/^resync_pr_title /p' <<<"$JCMD")"
[[ "$(printf '%s\n' "$RECIPE_TITLE" | wc -l)" -eq 2 ]] || { echo "FATAL: the recipe does not read the title through resync_pr_title" >&2; exit 1; }
mkdir -p "$WORKDIR/bin"
cat > "$WORKDIR/bin/gh" <<'STUB'
#!/usr/bin/env bash
# Stands in for `gh pr view <n> --json title --jq .title`: prints $STUB_TITLE.
printf '%s\n' "${STUB_TITLE-}"
STUB
chmod +x "$WORKDIR/bin/gh"
# The scope is the point: the stub reads these, and nothing outside this
# subshell sees them.
recipe_title() (
    # shellcheck disable=SC2030,SC2031
    export PATH="$WORKDIR/bin:$PATH" STUB_TITLE="$1" PR_NUMBER=1
    eval "$RECIPE_TITLE"
)
for t in "$T_VERSIONLESS" "$T_DAEMON"; do
    assert_eq "RESYNC_PR_TITLE=yes" "$(recipe_title "$t")" "the recipe's own title step accepts: $t"
done
for t in 'feat: resync installed Loom to v9.9.9' ''; do
    assert_eq "RESYNC_PR_TITLE=no" "$(recipe_title "$t")" "the recipe's own title step refuses: '$t'"
done

# The listing is gated before the classifier, never piped into it (#17987).
# Until 2026-12-28 step 1 ran `gh api .../files --paginate | resync_pr_scope`,
# and a pipeline's status is its last command's: a gh that failed part-way
# through its pages handed the classifier the rows that did arrive, all
# payload, and the recipe printed RESYNC_PR_SCOPE=clean over a PR whose other
# files it never saw. The Rust proof already held the row count to the PR's
# changed_files (waiver.rs); the recipe now does too. The gate is run on its
# own, then the recipe's own step 1 lines are run as written with gh stubbed
# to fail each way. The recipe is pasted step by step, so it inherits whatever
# pipefail the shell carries: the listing is read into a variable, and gh's
# own exit status is what counts.
echo "listing gate (#17987)"
declare -F resync_pr_listing >/dev/null || { echo "FATAL: the shipped fence carries no resync_pr_listing()" >&2; exit 1; }
RECIPE_SCOPE="$(sed -n '/^PR_CHANGED_FILES=/p;/^PR_FILES_RC=0; /p;/^if resync_pr_listing /p' <<<"$JCMD")"
[[ "$(printf '%s\n' "$RECIPE_SCOPE" | wc -l)" -eq 3 ]] || { echo "FATAL: the recipe does not gate its listing through resync_pr_listing" >&2; exit 1; }
assert_contains "$JCMD" '--jq .changed_files' "reads the PR's changed_files, the count the listing must number"
assert_eq 0 "$(grep -c '^gh api .*pulls/\$PR_NUMBER/files.* | resync_pr_scope' <<<"$JCMD")" "the listing is never piped straight from gh into the classifier"
pass "the recipe gates its listing through the shipped resync_pr_listing"
# listing <listing-status> <changed_files> <rows> -- the gate's own verdict.
listing() { resync_pr_listing "$1" "$2" <<<"$3" && echo complete || echo incomplete; }
ROWS3=$'modified\t.loom/hooks/guard.sh\nadded\t.loom/scripts/tool.sh\nremoved\t.loom/scripts/status.sh'
assert_eq complete "$(listing 0 3 "$ROWS3")" "gh exited 0 and the rows number changed_files -> complete"
assert_eq complete "$(listing 0 0 '')" "changed_files 0 with nothing listed -> complete (the classifier then reads the empty list as dirty, as before)"
assert_eq incomplete "$(listing 1 3 "$ROWS3")" "gh exited non-zero, every row emitted -> incomplete"
assert_eq incomplete "$(listing 0 4 "$ROWS3")" "fewer rows than changed_files -> incomplete"
assert_eq incomplete "$(listing 0 2 "$ROWS3")" "more rows than changed_files -> incomplete"
assert_eq incomplete "$(listing 0 '' "$ROWS3")" "changed_files empty -> incomplete"
assert_eq incomplete "$(listing 0 many "$ROWS3")" "changed_files not a number -> incomplete"
# A row the classifier would skip or misread must not count toward the total.
for row in $'modified\t' $'\t.loom/scripts/tool.sh' $'\t' $'renamed\t\t.loom/scripts/tool.sh' 'modified'; do
    assert_eq incomplete "$(listing 0 4 "$ROWS3"$'\n'"$row")" "unreadable row $(printf '%q' "$row") -> incomplete"
done
pass "resync_pr_listing fails closed on a failed, unreadable, short, long or uncounted listing"

# The recipe's own step 1, as written, with gh stubbed: the listing call is
# the one with --paginate and answers $STUB_FILES with $STUB_FILES_RC; any
# other call is the PR's changed_files and answers $STUB_CF with $STUB_CF_RC.
mkdir -p "$WORKDIR/bin-scope"
cat > "$WORKDIR/bin-scope/gh" <<'STUB'
#!/usr/bin/env bash
if [[ " $* " == *" --paginate "* ]]; then
    printf '%s' "$STUB_FILES"; exit "${STUB_FILES_RC:-0}"
fi
printf '%s\n' "$STUB_CF"; exit "${STUB_CF_RC:-0}"
STUB
chmod +x "$WORKDIR/bin-scope/gh"
# recipe_scope <changed_files> <changed_files-rc> <rows> <rows-rc> -- the
# recipe's step 1 from the head root, with REL, DIFF_BASE and TARGET bound.
# The final bound check (run above) passes its input through.
recipe_scope() (
    # shellcheck disable=SC2030,SC2031
    export PATH="$WORKDIR/bin-scope:$PATH" PR_NUMBER=1 REL DIFF_BASE TARGET HEAD_SHA='' BASE_REF=''
    export STUB_CF="$1" STUB_CF_RC="$2" STUB_FILES="$3" STUB_FILES_RC="$4"
    resync_pr_scope_bound() { cat; }
    cd "$HEADROOT" && TARGET="$(git rev-parse HEAD)" && eval "$RECIPE_SCOPE"
)
DIFF_BASE="$(printf '%040d' 0)"   # a full commit id; no row here reads it
OUT="$(recipe_scope 3 0 "$ROWS3" 0)"
assert_eq clean "$(last "$OUT")" "a complete listing of payload rows -> RESYNC_PR_SCOPE=clean"
assert_eq 3 "$(grep -c '^PAYLOAD' <<<"$OUT")" "and the classifier still names each file"
# A gh that fails after emitting every otherwise-clean row.
OUT="$(recipe_scope 3 0 "$ROWS3" 1)"
assert_eq "RESYNC_PR_SCOPE=dirty" "$OUT" "the listing exited non-zero -> dirty alone: no clean line, no per-file line"
# A gh that exits 0 with fewer rows than the PR's changed_files.
OUT="$(recipe_scope 4 0 "$ROWS3" 0)"
assert_eq "RESYNC_PR_SCOPE=dirty" "$OUT" "fewer rows than changed_files -> dirty alone"
# Both at once -- the issue's case: page 2 fails.
OUT="$(recipe_scope 4 0 "$ROWS3" 1)"
assert_eq "RESYNC_PR_SCOPE=dirty" "$OUT" "a partial listing that also failed -> dirty alone"
# A record with no filename: the counts agree, but the classifier would skip it.
OUT="$(recipe_scope 2 0 $'added\t.loom/scripts/tool.sh\nmodified\t' 0)"
assert_eq "RESYNC_PR_SCOPE=dirty" "$OUT" "a record with no filename -> dirty alone"
# changed_files unreadable: the call fails, or answers empty, or not a number.
OUT="$(recipe_scope '' 1 "$ROWS3" 0)"
assert_eq "RESYNC_PR_SCOPE=dirty" "$OUT" "changed_files: the call failed -> dirty alone"
OUT="$(recipe_scope '' 0 "$ROWS3" 0)"
assert_eq "RESYNC_PR_SCOPE=dirty" "$OUT" "changed_files: empty -> dirty alone"
OUT="$(recipe_scope many 0 "$ROWS3" 0)"
assert_eq "RESYNC_PR_SCOPE=dirty" "$OUT" "changed_files: not a number -> dirty alone"
pass "the recipe's own step 1 prints dirty, and only dirty, on a failed, partial or uncounted listing (#17987)"

# =====================================================================
# 5. The REAL resync-installed.sh dry-run, from a linked worktree
# =====================================================================
echo "dry-run flags"
# A consumer repo whose main is one release behind, and a linked worktree at
# the PR head (what pr-worktree.sh gives a Judge or Doctor). The release tree
# here is deliberately minimal: only the two surfaces the consumer carries,
# so the exit code below is about those files and nothing else.
REL5="$WORKDIR/release5"
mkdir -p "$REL5/defaults/hooks" "$REL5/defaults/scripts"
printf 'guard\n' > "$REL5/defaults/hooks/guard.sh"
printf 'tool\n' > "$REL5/defaults/scripts/tool.sh"
CONS="$WORKDIR/consumer"
mkdir -p "$CONS/.loom/hooks" "$CONS/.loom/scripts"
git -C "$CONS" init -q -b main
printf 'old\n' > "$CONS/.loom/hooks/guard.sh"
printf 'old\n' > "$CONS/.loom/scripts/tool.sh"
printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
    > "$CONS/.loom/install-metadata.json"
git -C "$CONS" add -A >/dev/null 2>&1
git -C "$CONS" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
PR="$WORKDIR/pr-9"
git -C "$CONS" worktree add -q --detach "$PR" main
printf 'guard\n' > "$PR/.loom/hooks/guard.sh"
printf 'tool\n' > "$PR/.loom/scripts/tool.sh"
git -C "$PR" add -A >/dev/null 2>&1
git -C "$PR" commit -qm "chore: resync installed Loom surfaces" >/dev/null 2>&1

# The exact shape the role text prescribes: --output a path that does not
# exist yet, --source the release tree, run from the PR head.
OUT_A="$(cd "$PR" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg-a" --source "$REL5" 2>&1)"; RC_A=$?
assert_eq 0 "$RC_A" "a PR head byte-identical to the release -> exit 0"
assert_contains "$OUT_A" "already in sync" "and the summary says so"
[[ ! -e "$WORKDIR/stg-a" ]]
pass "the dry-run's staging worktree is auto-removed (no residue)"
assert_eq "" "$(git -C "$CONS" status --short)" "the primary checkout is untouched"

# The recipe's own step 2 and rm, verbatim (#16243). recipe_tail <label> runs
# the block from its dry-run line to its end, from the PR head, with SCRATCH
# bound to a fresh directory standing in for the one step 0 made -- holding a
# file for the extracted release -- and REL bound to this fixture's release
# tree. The installed script path is swapped for the real one: the fixture
# consumer carries no copy. TMPDIR is an empty directory of our own, so any
# anonymous scratch the recipe leaves lands where it can be read back. Output
# goes to recipe-<label>.out; the two directories stay in RECIPE_SCRATCH and
# RECIPE_TMP for the caller. Exported, not merely assigned: the recipe reads
# them inside eval, and TMPDIR must reach mktemp as an environment variable
# whatever the caller's shell exports.
recipe_tail() {
    local tail_
    tail_="$(sed -n '/resync-installed.sh --dry-run/,$p' <<<"$JCMD")"
    tail_="${tail_/"./.loom/scripts/resync-installed.sh"/"bash $RESYNC"}"
    RECIPE_SCRATCH="$WORKDIR/scratch-$1"; RECIPE_TMP="$WORKDIR/tmp-$1"
    rm -rf "$RECIPE_SCRATCH" "$RECIPE_TMP"; mkdir -p "$RECIPE_SCRATCH" "$RECIPE_TMP"
    printf 'release\n' > "$RECIPE_SCRATCH/2AMLogic-loom-abc1234"
    ( cd "$PR" && export SCRATCH="$RECIPE_SCRATCH" REL="$REL5" TMPDIR="$RECIPE_TMP" && eval "$tail_" ) >"$WORKDIR/recipe-$1.out" 2>&1
}
recipe_tail sync
assert_eq "rc=0" "$(tail -n1 "$WORKDIR/recipe-sync.out")" "in sync: the recipe prints the dry-run's rc=0"
assert_eq yes "$( [[ ! -e "$RECIPE_SCRATCH" ]] && echo yes || echo no )" "and the scratch parent is gone"
assert_eq "" "$(ls -A "$RECIPE_TMP")" "and no anonymous scratch directory is left in TMPDIR"
pass "the recipe removes its scratch parent on the in-sync path (#16243)"

printf 'tool, hand-edited\n' > "$PR/.loom/scripts/tool.sh"
git -C "$PR" commit -qam "chore: resync installed Loom surfaces" >/dev/null 2>&1
OUT_B="$(cd "$PR" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg-b" --source "$REL5" 2>&1)"; RC_B=$?
assert_eq 2 "$RC_B" "a copied file that differs from the release -> exit 2"
assert_contains "$OUT_B" "would update scripts/tool.sh" "and the report names the file"
[[ ! -e "$WORKDIR/stg-b" ]]
pass "the refused dry-run leaves no staging worktree either"

recipe_tail drift
assert_eq "rc=2" "$(tail -n1 "$WORKDIR/recipe-drift.out")" "on drift: rc is still the dry-run's 2, not the rm's 0"
assert_eq yes "$( [[ ! -e "$RECIPE_SCRATCH" ]] && echo yes || echo no )" "and the scratch parent is gone on the failing path too"
assert_eq "" "$(ls -A "$RECIPE_TMP")" "and nothing is left in TMPDIR"
pass "the recipe removes its scratch parent on the drift path, and rc survives the rm (#16243)"

OUT_C="$(cd "$PR" && bash "$RESYNC" --dry-run --source "$REL5" 2>&1)"; RC_C=$?
assert_eq 1 "$RC_C" "the same dry-run WITHOUT --output is refused from the linked worktree (#4563)"
assert_contains "$OUT_C" "invoked from a linked git worktree" "and the refusal says why"

# Prune-only exit 2 (#16286): no copied file differs, but .loom/install-metadata.json
# names a file that is gone on disk and retired upstream. prune_stale_manifest_entries()
# counts that bookkeeping in N_REMOVED, so the dry-run exits 2 exactly as drift does;
# only the lines it lists tell the two apart. The recipe treats this one as proven.
printf 'tool\n' > "$PR/.loom/scripts/tool.sh"
printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": [".loom/scripts/gone.sh"]\n}\n' \
    > "$PR/.loom/install-metadata.json"
git -C "$PR" commit -qam "chore: resync installed Loom surfaces" >/dev/null 2>&1
OUT_P="$(cd "$PR" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg-p" --source "$REL5" 2>&1)"; RC_P=$?
assert_eq 2 "$RC_P" "no copied file differs, but a prunable manifest entry -> exit 2 (the prune counts in N_REMOVED, #16286)"
assert_contains "$OUT_P" "would prune manifest entry .loom/scripts/gone.sh" "and the report names the pruned entry"
assert_eq "" "$(grep -E '^  (would update|would remove|blocked)' <<<"$OUT_P")" "and no would update / would remove / blocked line names a file"
assert_contains "$OUT_P" "0 file(s) would be updated, 1 would be removed" "and the summary counters are U=0, R=1 (= the one prune line), the recipe's prune-only test"
assert_contains "$OUT_P" "0 blocked" "and B=0"
pass "prune-only exit 2 is told from drift by its lines, not its rc"
recipe_tail prune
assert_eq "rc=2" "$(tail -n1 "$WORKDIR/recipe-prune.out")" "the recipe prints the same rc=2 for prune-only as for drift: the exit code alone cannot separate them"

# Mixed: a prune AND a differing copied file is the blocking row -- `any` would
# update line, not `only` prune lines.
printf 'tool, hand-edited\n' > "$PR/.loom/scripts/tool.sh"
git -C "$PR" commit -qam "chore: resync installed Loom surfaces" >/dev/null 2>&1
OUT_M="$(cd "$PR" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg-m" --source "$REL5" 2>&1)"; RC_M=$?
assert_eq 2 "$RC_M" "mixed prune + drift -> exit 2"
assert_contains "$OUT_M" "would prune manifest entry .loom/scripts/gone.sh" "mixed: the prune is still listed"
assert_contains "$OUT_M" "would update scripts/tool.sh" "mixed: and so is the differing file, which keeps it blocking"

# would create only (#16292 review): a release file the PR head does not install is
# counted in N_UPDATED, so the dry-run exits 2 with U>0 -- blocking, not prune-only.
git -C "$PR" checkout -q HEAD~1 -- .loom/scripts/tool.sh 2>/dev/null
printf 'tool\n' > "$PR/.loom/scripts/tool.sh"
printf 'new\n' > "$REL5/defaults/scripts/newfile.sh"
git -C "$PR" commit -qam "chore: resync installed Loom surfaces" >/dev/null 2>&1
OUT_N="$(cd "$PR" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg-n" --source "$REL5" 2>&1)"; RC_N=$?
assert_eq 2 "$RC_N" "a missing release file -> exit 2"
assert_contains "$OUT_N" "would create" "it is listed as would create"
assert_not_contains "$OUT_N" "0 file(s) would be updated" "and U>0, so the counter test reads it as blocking"
rm -f "$REL5/defaults/scripts/newfile.sh"

# =====================================================================
# 6. Both title forms, one waiver decision (#17039)
# =====================================================================
# A fixture PR per title form: a consumer one release behind $REL5, and a
# linked worktree at a head carrying $REL5's two files, committed under that
# title. decide() is the table's first row run for real on it -- the shipped
# title trigger, the shipped classifier over the PR's changed files (what
# `gh api pulls/N/files` reports), then the real dry-run -- and names the
# first condition that fails, so each blocking case fails for its own reason.
# The compare status is not modelled (no forge here), and any exit 2 reads
# as blocking: the prune-only row is part 5's.
echo "both title forms (#17039)"
# pr_fixture <name> <title> -- the consumer repo c-<name> and its PR worktree
# p-<name>, both under $WORKDIR.
pr_fixture() {
    local c="$WORKDIR/c-$1" p="$WORKDIR/p-$1"
    mkdir -p "$c/.loom/hooks" "$c/.loom/scripts"
    git -C "$c" init -q -b main
    printf 'old\n' > "$c/.loom/hooks/guard.sh"
    printf 'old\n' > "$c/.loom/scripts/tool.sh"
    printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
        > "$c/.loom/install-metadata.json"
    git -C "$c" add -A >/dev/null 2>&1
    git -C "$c" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
    git -C "$c" worktree add -q --detach "$p" main
    cp "$REL5/defaults/hooks/guard.sh" "$p/.loom/hooks/guard.sh"
    cp "$REL5/defaults/scripts/tool.sh" "$p/.loom/scripts/tool.sh"
    git -C "$p" add -A >/dev/null 2>&1
    git -C "$p" commit -qm "$2" >/dev/null 2>&1
}
# decide <label> <title> <pr-worktree> [<release>] -- waived, or blocking: <condition>.
decide() {
    local out rc=0
    resync_pr_title "$2" || { echo "blocking: title"; return; }
    out="$(git -C "$3" diff --name-status main..HEAD \
            | awk -F'\t' '{ s = "changed"; if ($1 == "A") s = "added"; if ($1 == "M") s = "modified"; if ($1 == "D") s = "removed"; print s "\t" $2 }' \
            | resync_pr_scope "${4:-$REL5}" "$3" "$(git -C "$3" rev-parse main)" "$(git -C "$3" rev-parse main)")"
    [[ "$(last "$out")" == clean ]] || { echo "blocking: scope"; return; }
    ( cd "$3" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg6-$1" --source "${4:-$REL5}" ) >/dev/null 2>&1 || rc=$?
    [[ "$rc" -eq 0 ]] && echo waived || echo "blocking: bytes"
}
pr_fixture versionless "$T_VERSIONLESS"
pr_fixture daemon "$T_DAEMON"
D_VERSIONLESS="$(decide versionless "$T_VERSIONLESS" "$WORKDIR/p-versionless")"
D_DAEMON="$(decide daemon "$T_DAEMON" "$WORKDIR/p-daemon")"
assert_eq waived "$D_VERSIONLESS" "a faithful PR under the versionless title -> waived"
assert_eq waived "$D_DAEMON" "the same PR under the daemon's title -> waived"
assert_eq "$D_VERSIONLESS" "$D_DAEMON" "both title forms reach the same waiver decision"

# Under the daemon's title, either proof failing still blocks.
pr_fixture daemon-scope "$T_DAEMON"
mkdir -p "$WORKDIR/p-daemon-scope/src"
printf 'module top(); endmodule\n' > "$WORKDIR/p-daemon-scope/src/design.v"
git -C "$WORKDIR/p-daemon-scope" add -A >/dev/null 2>&1
git -C "$WORKDIR/p-daemon-scope" commit -qm "add design.v" >/dev/null 2>&1
assert_eq "blocking: scope" "$(decide daemon-scope "$T_DAEMON" "$WORKDIR/p-daemon-scope")" "daemon-titled, a repo-owned file in the diff -> no waiver (RESYNC_PR_SCOPE=dirty)"
pr_fixture daemon-bytes "$T_DAEMON"
printf 'tool, hand-edited\n' > "$WORKDIR/p-daemon-bytes/.loom/scripts/tool.sh"
git -C "$WORKDIR/p-daemon-bytes" commit -qam "$T_DAEMON" >/dev/null 2>&1
assert_eq "blocking: bytes" "$(decide daemon-bytes "$T_DAEMON" "$WORKDIR/p-daemon-bytes")" "daemon-titled, a copied file that differs from the release -> no waiver (dry-run 2)"
OUT_BYTES="$(cd "$WORKDIR/p-daemon-bytes" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg6-bytes" --source "$REL5" 2>&1)"
assert_contains "$OUT_BYTES" "would update scripts/tool.sh" "and it is the byte proof that names the file"

# The title is the trigger, nothing more: under any other title the rule is
# not loaded, however faithful the diff.
pr_fixture other 'feat: resync installed Loom to v9.9.9'
assert_eq "blocking: title" "$(decide other 'feat: resync installed Loom to v9.9.9' "$WORKDIR/p-other")" "a faithful resync diff under a non-resync title does not load the rule"

# =====================================================================
# 8. A faithful PR that retires a generated skill is waived (#17282)
# =====================================================================
# The case the issue reports: a consumer one release behind holds a skill the
# release retires, and its resync PR removes that skill -- a removal the
# retired list does not name -- beside the copied files. Until the classifier
# mirrored retire_agent_skills() that one line read OFF_SURFACE and the PR was
# blocked, with nothing for a consumer to fix. The fixture is proven to be the
# installer's work before it is decided: the release's own dry-run, run at the
# base, names the removal with its own verb. Then the table's first row
# decides as in part 6, against the release the PR resyncs to.
echo "retired skill PR (#17282)"
REL8="$WORKDIR/release8"
mkdir -p "$REL8/defaults/.agents/skills/loom-judge"
cp -a "$REL5/defaults/hooks" "$REL5/defaults/scripts" "$REL8/defaults/"
printf -- '---\nname: loom-judge\n---\n%s\njudge skill\n' "$MARKER" > "$REL8/defaults/.agents/skills/loom-judge/SKILL.md"
# skill_fixture <name> [<pin>] -- the consumer c-<name>, one release behind
# $REL8 and holding the skill it retires (loom-old, marker-carrying) and a
# stale copy of the one it ships; with <name> `mine`, a consumer-authored skill
# as well; with <pin>, a .loom/resync-ignore of exactly that line, committed at
# the base (a staged dry-run reads the pin from its worktree of that commit).
# The PR head p-<name> brings the copied files up to the release and removes
# loom-old -- and, with `mine`, the consumer's skill by hand.
skill_fixture() {
    local c="$WORKDIR/c-$1" p="$WORKDIR/p-$1"
    mkdir -p "$c/.loom/hooks" "$c/.loom/scripts" "$c/.agents/skills/loom-old" "$c/.agents/skills/loom-judge"
    git -C "$c" init -q -b main
    printf 'old\n' > "$c/.loom/hooks/guard.sh"
    printf 'old\n' > "$c/.loom/scripts/tool.sh"
    printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
        > "$c/.loom/install-metadata.json"
    printf -- '---\nname: loom-old\n---\n%s\nold skill\n' "$MARKER" > "$c/.agents/skills/loom-old/SKILL.md"
    printf -- '---\nname: loom-judge\n---\n%s\nold judge skill\n' "$MARKER" > "$c/.agents/skills/loom-judge/SKILL.md"
    [[ -z "${2:-}" ]] || printf '%s\n' "$2" > "$c/.loom/resync-ignore"
    if [[ "$1" == mine ]]; then
        mkdir -p "$c/.agents/skills/loom-mine"
        printf 'mine\n' > "$c/.agents/skills/loom-mine/SKILL.md"
    fi
    git -C "$c" add -A >/dev/null 2>&1
    git -C "$c" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
    git -C "$c" worktree add -q --detach "$p" main
    cp "$REL8/defaults/hooks/guard.sh" "$p/.loom/hooks/guard.sh"
    cp "$REL8/defaults/scripts/tool.sh" "$p/.loom/scripts/tool.sh"
    cp "$REL8/defaults/.agents/skills/loom-judge/SKILL.md" "$p/.agents/skills/loom-judge/SKILL.md"
    git -C "$p" rm -rq .agents/skills/loom-old
    [[ "$1" == mine ]] && git -C "$p" rm -rq .agents/skills/loom-mine
    git -C "$p" add -A >/dev/null 2>&1
    git -C "$p" commit -qm "$T_DAEMON" >/dev/null 2>&1
}

skill_fixture faithful
OUT_BASE="$(cd "$WORKDIR/c-faithful" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg8-base" --source "$REL8" 2>&1)"
assert_contains "$OUT_BASE" "would remove agents-skills/loom-old/SKILL.md" "fixture: the release's own dry-run at the base retires the skill"
assert_eq waived "$(decide faithful "$T_DAEMON" "$WORKDIR/p-faithful" "$REL8")" "a faithful PR that retires a generated skill -> waived (the daemon's title, the issue's case)"

# The bytes proof alone cannot tell that removal from a deletion of the repo's
# own: a hand-deleted consumer skill leaves nothing for the dry-run to report.
# The scope proof can: the installer never removes a skill without the marker.
skill_fixture mine
OUT_BASE="$(cd "$WORKDIR/c-mine" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg8-mine" --source "$REL8" 2>&1)"
assert_contains "$OUT_BASE" "would remove agents-skills/loom-old/SKILL.md" "fixture: the release retires the marker-carrying skill here too"
assert_not_contains "$OUT_BASE" "would remove agents-skills/loom-mine" "and never the consumer-authored one"
( cd "$WORKDIR/p-mine" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg8-minehead" --source "$REL8" ) >/dev/null 2>&1; RC_MINE=$?
assert_eq 0 "$RC_MINE" "at that head the dry-run exits 0: the bytes proof alone would wave a hand-deleted consumer skill through"
assert_eq "blocking: scope" "$(decide mine "$T_DAEMON" "$WORKDIR/p-mine" "$REL8")" "so the scope proof is what blocks it (RESYNC_PR_SCOPE=dirty)"

# =====================================================================
# 9. A PR that deletes a pinned generated skill is not waived (#17293)
# =====================================================================
# The installer honours a pin in more spellings than the classifier read:
# is_ignored("agents-skills/<name>/SKILL.md") also takes the entry with one
# leading "./" and then one leading ".loom/" stripped (#6515). Compared
# verbatim, ".loom/agents-skills/<name>/SKILL.md" held the installer back and
# not the classifier, which read the deletion PAYLOAD -- so this PR, a removal
# the release's own dry-run refuses to make, was waived. Condition 3 cannot
# tell it either: at the head the skill is already gone. The fixture is
# proven on the real installer before it is decided.
echo "pinned skill PR (#17293)"
skill_fixture pinned '.loom/agents-skills/loom-old/SKILL.md'
OUT_BASE="$(cd "$WORKDIR/c-pinned" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg9-base" --source "$REL8" 2>&1)"
assert_contains "$OUT_BASE" "skipped   agents-skills/loom-old/SKILL.md (pinned in .loom/resync-ignore)" "fixture: the release's own dry-run at the base refuses to retire the pinned skill"
assert_not_contains "$OUT_BASE" "would remove agents-skills/loom-old/SKILL.md" "and never names the removal"
( cd "$WORKDIR/p-pinned" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg9-head" --source "$REL8" ) >/dev/null 2>&1; RC_PINNED=$?
assert_eq 0 "$RC_PINNED" "at that head the dry-run exits 0: the bytes proof alone would wave the pinned skill's deletion through"
assert_eq "blocking: scope" "$(decide pinned "$T_DAEMON" "$WORKDIR/p-pinned" "$REL8")" "so the scope proof is what blocks it (RESYNC_PR_SCOPE=dirty)"

# =====================================================================
# 10. A PR that overwrites a pinned generated skill is not waived (#17295)
# =====================================================================
# The installer pins a generated skill as "agents-skills/<name>/SKILL.md", the
# rel its report prints. The classifier's pin check tried the repo-relative
# path and its ".agents/"-stripped form, never that spelling, so a pin in it
# held the installer back and not the classifier: this PR -- the release's
# bytes written over a forked, pinned skill by hand, a write the installer
# itself skips -- read RESYNC_PR_SCOPE=clean. The bytes proof cannot catch it
# either: at the head the file already matches the release. The fixture is
# proven on the real installer before it is decided.
echo "pinned skill PR (#17295)"
skill_fixture pinned-skill 'agents-skills/loom-judge/SKILL.md'
OUT_BASE="$(cd "$WORKDIR/c-pinned-skill" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg10-base" --source "$REL8" 2>&1)"
assert_contains "$OUT_BASE" "skipped   agents-skills/loom-judge/SKILL.md (pinned in .loom/resync-ignore)" "fixture: the release's own dry-run at the base leaves the pinned fork alone"
assert_not_contains "$OUT_BASE" "would update agents-skills/loom-judge/SKILL.md" "and never names the overwrite"
assert_contains "$OUT_BASE" "would remove agents-skills/loom-old/SKILL.md" "while it still retires the skill that is not pinned"
( cd "$WORKDIR/p-pinned-skill" && bash "$RESYNC" --dry-run --output "$WORKDIR/stg10-head" --source "$REL8" ) >/dev/null 2>&1; RC_PINNED_SKILL=$?
assert_eq 0 "$RC_PINNED_SKILL" "at that head the dry-run exits 0: the bytes proof alone would wave the overwrite through"
assert_eq "blocking: scope" "$(decide pinned-skill "$T_DAEMON" "$WORKDIR/p-pinned-skill" "$REL8")" "so the scope proof is what blocks it (RESYNC_PR_SCOPE=dirty)"

echo
echo "Ran $TESTS_RUN, failed $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]]
