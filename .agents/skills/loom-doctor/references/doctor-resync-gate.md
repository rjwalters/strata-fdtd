<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/doctor-resync-gate.md for skill loom-doctor.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Doctor — Resync Drift Gate (#16126)

> **Reference file for [`doctor.md`](../SKILL.md)**.

On any PR whose title begins `chore(loom): resync installed Loom to v` or `chore: resync installed Loom surfaces`, run this gate in **both** Step 9 (Pin the lease) and `PR Has Merge Conflicts` after `workflow-lint` and before `version-check-gate.sh`:

```bash
# Resync drift gate (#16126): on a resync PR the correct content of every installed file is DEFINED by the pinned release, so a conflict resolution that keeps both sides of an installed path is always wrong — and nothing else compares the installed tree against that release (one such PR passed every CI check with 1 of 60 installed files diverged). Keyed on the title, so any other PR only reads it. Runs on every push from such a PR, not only after a conflict: whether one happened is exactly the belief that failed. Re-derives the tree with the real dry-run (--output is the only form legal from a worktree, #4563; .loom/resync-ignore pins and installer-rendered files are skipped, never drift): its exit 0 = every installed file is the release's; 2 = differences, the lines above name them; anything else = the check could not run, and that blocks. Which differences block (#17732): only those on an installed path the PR changes. That set is the PR's own — the diff from the merge-base with the base plus every path any of the PR's own commits ever touched — so a repair that puts a file back to the base's older copy cannot shrink it. A difference on any other installed path (a gitignored unconditional output such as .claude/biome.jsonc, a file this PR never carried, a file stale at the base already) is the base's, not this PR's drift: reported above, never blocked. Fail closed: never treat silence as a pass. Which release (#17732): .loom/install-metadata.json's loom_commit, as before. Where the tree has no manifest (a consumer that gitignores it) the title names it, and only as an exact vX.Y.Z that is a tag of 2AMLogic/loom, used as that tag's commit; a title that names an exact version has to agree with a present manifest — two different releases block, this gate picks neither. The manifest is part of that tree (#16188): consumers carry `.loom/install-metadata.json merge=ours` (#4528), so a merge of the base into the branch keeps the branch's installed_files verbatim and brings back every entry a resync on the base pruned (#14012), with no file behind it. The dry-run is its own detector here too (it previews that prune, `would prune manifest entry <path>`, and exits 2), so the gate reads those lines back only to name the entries and say the remedy: no second, looser detector, because the prune keeps on purpose what "any entry with no file" would flag (install-once files, an already-absent generated skill). Everything the gate creates sits under one scratch parent (RS_TMP: the extracted release, with the --output staging parent beneath it), removed on the pass path and on every abort after its creation — the TMPDIR of a shared worker is never swept between sessions (#16171). The base is BASE_TIP, the tip the block this gate sits in already holds from branch-update apply; run on its own, the gate reads the PR's base branch and uses origin/<branch>.
RS_TITLE=$(gh pr view "$N" --json title --jq .title) || RS_TITLE=
[ -n "$RS_TITLE" ] || { echo "Aborting: cannot read the PR title, so cannot tell whether this is a resync PR. Do not push." >&2; exit 1; }
case "$RS_TITLE" in "chore(loom): resync installed Loom to v"*|"chore: resync installed Loom surfaces"*)
  RS_COMMIT=$(jq -r .loom_commit .loom/install-metadata.json 2>/dev/null) || RS_COMMIT=
  if [ -e .loom/install-metadata.json ]; then case "$RS_COMMIT" in ''|null) echo "Aborting: a resync PR, but .loom/install-metadata.json records no loom_commit — the pinned release is unknown. Do not push." >&2; exit 1 ;; esac; fi
  # The release the title names (#17732): an exact vX.Y.Z, and only once it resolves to a tag of 2AMLogic/loom (an annotated tag, through to its commit). Any other title names no version at all.
  RS_VER=; RS_TAGSHA=
  if [[ "$RS_TITLE" =~ ^chore\(loom\):\ resync\ installed\ Loom\ to\ v([0-9]+\.[0-9]+\.[0-9]+)$ || "$RS_TITLE" =~ ^chore:\ resync\ installed\ Loom\ surfaces\ to\ v([0-9]+\.[0-9]+\.[0-9]+)$ ]]; then
    RS_VER="v${BASH_REMATCH[1]}"; RS_REF="git/ref/tags/$RS_VER"; RS_HOPS=0
    while [ "$RS_HOPS" -lt 3 ]; do
      RS_HOPS=$((RS_HOPS + 1)); RS_OBJ=$(gh api "repos/2AMLogic/loom/$RS_REF" 2>/dev/null) || RS_OBJ=
      RS_SHA=$(printf '%s\n' "$RS_OBJ" | jq -r '.object.sha // empty' 2>/dev/null) || RS_SHA=
      RS_TYPE=$(printf '%s\n' "$RS_OBJ" | jq -r '.object.type // empty' 2>/dev/null) || RS_TYPE=
      case "$RS_TYPE" in
        commit) [[ "$RS_SHA" =~ ^[0-9a-f]{40}$ ]] && RS_TAGSHA="$RS_SHA"; break ;;
        tag) [[ "$RS_SHA" =~ ^[0-9a-f]{40}$ ]] || break; RS_REF="git/tags/$RS_SHA" ;;
        *) break ;;
      esac
    done
  fi
  if [ -z "$RS_COMMIT" ] || [ "$RS_COMMIT" = null ]; then
    # No manifest in the tree (one that is present but names no commit stopped above): the title's release is the pin.
    [ -n "$RS_TAGSHA" ] || { echo "Aborting: a resync PR with no .loom/install-metadata.json in the tree, and no release its title names that this gate can use${RS_VER:+ ($RS_VER is not a tag of 2AMLogic/loom)} — the pinned release is unknown. A resync PR on a repo that keeps no manifest must name its release in the title, as an exact vX.Y.Z that is a tag of 2AMLogic/loom. Do not push." >&2; exit 1; }
    RS_COMMIT="$RS_TAGSHA"
  elif [ -n "$RS_VER" ]; then
    [ -n "$RS_TAGSHA" ] || { echo "Aborting: a resync PR whose title names $RS_VER, which is not a tag of 2AMLogic/loom, while .loom/install-metadata.json pins $RS_COMMIT — the two cannot be shown to agree. Do not push." >&2; exit 1; }
    [ "$RS_TAGSHA" = "$RS_COMMIT" ] || { echo "Aborting: a resync PR whose title names $RS_VER (commit $RS_TAGSHA) while .loom/install-metadata.json pins $RS_COMMIT — two different releases, and this gate picks neither. Do not push." >&2; exit 1; }
  fi
  # The PR's own paths (#17732): what differs from the merge-base (the PR's file list) plus every path the PR's own commits ever touched, so a repair that takes the base's copy back cannot shrink the set.
  RS_BASE="${BASE_TIP:-}"; [ -n "$RS_BASE" ] || RS_BASE="origin/$(gh pr view "$N" --json baseRefName --jq .baseRefName 2>/dev/null)"
  RS_MB=$(git merge-base "$RS_BASE" HEAD 2>/dev/null) || RS_MB=
  [ -n "$RS_MB" ] || { echo "Aborting: resync drift gate cannot tell which paths are this PR's own (no merge-base between $RS_BASE and HEAD). Do not push." >&2; exit 1; }
  RS_PATHS=$( set -o pipefail; { git diff --name-only --no-renames "$RS_MB" HEAD && git log --first-parent --no-merges --no-renames --format= --name-only "$RS_MB"..HEAD; } | sort -u ) || RS_PATHS=
  [ -n "$RS_PATHS" ] || { echo "Aborting: resync drift gate cannot tell which paths are this PR's own (git names none between $RS_MB and HEAD). Do not push." >&2; exit 1; }
  RS_TMP=$(mktemp -d) || { echo "Aborting: resync drift gate could not get a scratch directory. Do not push." >&2; exit 1; }
  ( set -o pipefail; gh api "repos/2AMLogic/loom/tarball/$RS_COMMIT" | tar -xz -C "$RS_TMP" ) || { rm -rf "$RS_TMP"; echo "Aborting: could not read release $RS_COMMIT from 2AMLogic/loom. Do not push." >&2; exit 1; }
  RS_REL=$(printf '%s\n' "$RS_TMP"/*/); [ -d "$RS_REL/defaults" ] || { rm -rf "$RS_TMP"; echo "Aborting: release $RS_COMMIT has no defaults/ tree. Do not push." >&2; exit 1; }
  RS_RC=0; RS_OUT=$(./.loom/scripts/resync-installed.sh --dry-run --output "$RS_TMP/staging" --source "$RS_REL") || RS_RC=$?
  rm -rf "$RS_TMP"
  printf '%s\n' "$RS_OUT"
  RS_STALE=$(printf '%s\n' "$RS_OUT" | sed -n 's/^[[:space:]]*would prune manifest entry \([^[:space:]]*\).*/\1/p' | tr '\n' ' ')
  if [ -n "$RS_STALE" ]; then echo "Aborting: resync drift gate rc=$RS_RC — .loom/install-metadata.json lists installed_files entries with no file in the tree, so it is not the manifest a resync of this tree produces (#16188: a merge of the base into this branch keeps the branch's manifest under merge=ours, undoing the base's #14012 prune): ${RS_STALE% } — this gate removed its scratch before this line, so the --source the dry-run command above names is a deleted directory and that command is not runnable as written: re-extract release $RS_COMMIT first (gh api repos/2AMLogic/loom/tarball/$RS_COMMIT | tar -xz -C a fresh directory; its one child directory is the release root), then re-run the dry-run command above without --dry-run, into a fresh --output directory, with --source set to that root, apply what it stages as its summary instructs (that prune drops them), amend, and run this block again from its top. A 'would update' / 'would create' line above also names an installed file that is not release $RS_COMMIT's (a hand-resolved union): restore it from 2AMLogic/loom@$RS_COMMIT. Do not push and do not claim the conflict resolved." >&2; exit 1
  fi
  # Every difference the dry-run counted, as the path it names: its would-update/create/remove/move and blocked lines (the prune lines are read above). One sed expression per kind of line, never `\|` alternation: that is a GNU extension, which BSD sed (the macOS userland) matches literally, so one alternation read no line at all (#17800) and GNU sed shows that only under --posix. The dry-run reports .loom/ and .claude/ surfaces relative to their directory, so each label is put back into the tree's spelling before it is looked up.
  RS_DRIFT=$(printf '%s\n' "$RS_OUT" | sed -n -e 's/^[[:space:]]*would update[[:space:]]\{1,\}\([^[:space:]]*\).*/\1/p' -e 's/^[[:space:]]*would create[[:space:]]\{1,\}\([^[:space:]]*\).*/\1/p' -e 's/^[[:space:]]*would remove[[:space:]]\{1,\}\([^[:space:]]*\).*/\1/p' -e 's/^[[:space:]]*would move[[:space:]]\{1,\}\([^[:space:]]*\).*/\1/p' -e 's/^[[:space:]]*blocked[[:space:]]\{1,\}\([^[:space:]]*\).*/\1/p' | sort -u)
  RS_BAD=; RS_OTHER=
  while IFS= read -r RS_LBL; do
    [ -n "$RS_LBL" ] || continue
    case "$RS_LBL" in hooks/*|scripts/*|roles/*|docs/*|runtimes/*|bin/*) RS_P=".loom/$RS_LBL" ;; commands/loom/*|agents/*) RS_P=".claude/$RS_LBL" ;; agents-skills/*) RS_P=".agents/skills/${RS_LBL#agents-skills/}" ;; *) RS_P="$RS_LBL" ;; esac
    if printf '%s\n' "$RS_PATHS" | grep -qxF -- "$RS_P"; then RS_BAD="$RS_BAD $RS_P"; else RS_OTHER="$RS_OTHER $RS_P"; fi
  done <<<"$RS_DRIFT"
  if [ "$RS_RC" = 0 ] || [ "$RS_RC" = 2 ]; then
    if [ -n "$RS_BAD" ]; then echo "Aborting: resync drift gate rc=$RS_RC — the installed file(s) this PR changes are not release $RS_COMMIT's:${RS_BAD} — the dry-run names each above (a hand-resolved union; a would-remove line, a file the release retired). Restore each from 2AMLogic/loom@$RS_COMMIT (delete what it retired) and run this block again from its top. Do not push and do not claim the conflict resolved." >&2; exit 1
    elif [ "$RS_RC" = 2 ] && [ -z "$RS_DRIFT" ]; then echo "Aborting: resync drift gate rc=2 — the dry-run exited 2 but named no file, so the gate cannot tell whether the difference is on a path this PR changes. Do not push and do not claim the conflict resolved." >&2; exit 1
    elif [ -n "$RS_OTHER" ]; then echo "resync drift gate: passed — every installed path this PR changes is release $RS_COMMIT's. The dry-run's differences above are on installed paths this PR does not change (an output the repo excludes, or staleness the base already carries), so they are reported and not blocked:${RS_OTHER}"
    fi
  else echo "Aborting: resync drift gate rc=$RS_RC — any rc other than 0 or 2: the check could not run. Do not push and do not claim the conflict resolved." >&2; exit 1
  fi
;; esac
# End resync drift gate (#16126)
```
