<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/resync-pr-upstream-defects.md for skill loom-doctor.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 2 of 2** of [`resync-pr-upstream-defects.md`](./resync-pr-upstream-defects.md).


The `pr-<N>` worktree requires `--output` (#4563). For exit `2` use the
summary `DRY RUN: U file(s) would be updated, R would be removed, …, B blocked`.
`would create` counts in `U`. Housekeeping previews such as Loom-managed label
updates and canonical Repo Skills guard removals leave the counters alone.
Use the table to distinguish a bookkeeping prune from a difference in files.

Print the dry-run status before removing `$SCRATCH`. If you stop before the
last line, run `rm -rf "$SCRATCH"` to remove the release and staging directory
yourself (#16243).

**The scope verdict covers the PR's whole changed-file list** (#17987). The
block is pasted step by step and cannot lean on an earlier `pipefail`, so step
1 reads the listing into `PR_FILES` and `resync_pr_listing` checks `gh`'s own
status, every row, and the count before any classifier runs. A failure prints
`RESYNC_PR_SCOPE=dirty` alone: nothing was classified.

| Result | Meaning | Verdict |
|---|---|---|
| `RESYNC_PR_TITLE=no` | the title is neither resync PR form | this file does not apply: review the PR as any other, whatever the diff looks like |
| `RESYNC_PR_TITLE=yes`, `compare` `behind`/`identical`, scope `clean`, dry-run `0` | every copied file in the diff is upstream-identical | a defect in a `PAYLOAD` file is **not blocking**: file it upstream (below), link it, approve |
| `RESYNC_PR_TITLE=yes`, `compare` `behind`/`identical`, scope `clean`, dry-run `2` with `U=0`, `B=0` and `R` = the number of `would prune manifest entry` lines | every copied file in the diff is upstream-identical; `.loom/install-metadata.json` names a file already gone on disk and retired upstream, and that bookkeeping prune counts toward exit `2` (#14012, #16286) | as the `0` row — a defect in a `PAYLOAD` file is **not blocking**: file it upstream (below), link it, approve — and cite the pruned entries in the verdict |
| dry-run `2` with `U>0`, `B>0`, or `R` above the prune lines (any other `2`) | a copied file differs from or is missing against the release (`would update` / `would create`), a retired file is still present (`would remove`), or a local fix was withheld (`blocked`) | blocking, as today — name the files those lines list |
| scope `dirty` with neither such line | unread input, or the head, base branch or base tip moved | not proven: blocking — rerun from the top |
| a `REPO_OWNED` or `OFF_SURFACE` line | the PR changes a repo-owned file, or something the resync never writes | blocking, as today (`.loom/docs/repo-owned-files.md`) |
| a `compare` status other than `behind`/`identical`, any other exit, or the release or file list could not be read — `gh` exited non-zero, `changed_files` is empty or not a number, a row is unreadable, or the rows number other than `changed_files` | not proven | blocking, as today — say what could not be read |

`MANAGED` files have no single upstream file. Read their diffs by hand unless
one of the replays below proves the change. Check that every hunk matches
installer output — the metadata re-stamp,
the `.gitignore`/`.gitattributes`/`.github/labels.yml` Loom-managed blocks, the
`package.json` stub's `version` removal, and `.loom/CLAUDE.md` /
`.loom/AGENTS.md`, which the release's `defaults/.loom/` template is installed
as byte for byte (#16398: no install date, no link rewrite). Any other
hunk is a repo-owned change and blocks.

**A modified `.claude/settings.json` qualifies as `MANAGED`** when the
release's `ensure_project_hook_wiring` reproduces it from `DIFF_BASE`
(#16491). The replay compares JSON with object keys sorted and array order
preserved. A hook that differs from the release needs a regular file and
an exact `.loom/resync-ignore` pin in both commits (#17157). The pin proof
trims ASCII whitespace only. If present, `hook-wiring.sh` must match the release.
A failed replay reads `OFF_SURFACE`. A pin on the settings file itself
keeps it `REPO_OWNED`. An added, removed or renamed settings file never qualifies.

**`.agents/hooks.json` is proven the same way when the PR *adds* or *modifies*
it** (#17377). The Antigravity hook registration is a rendered JSON merge rather
than a byte-copy of any `defaults/` file: the release's
`ensure_agents_hooks_json` creates it on first run (absent and unignored at
`DIFF_BASE`, head object containing only `loom-guards`) or merges only the
top-level `loom-guards` bundle into an existing JSON object at `DIFF_BASE` while
preserving every sibling key and value. `_resync_agents_hooks_wiring` replays
the release's own `ensure_agents_hooks_json` in a scratch repository. It
requires the head's `.loom/hooks/guard-agy-bridge.sh` to be a regular,
non-symlink file matching the release bridge byte for byte, rejects symlinked
registration paths, and requires each registration to be a single JSON object.
The proof needs Perl's core `JSON::PP`; without it the file reads `OFF_SURFACE`.
The replay must match the head's JSON (key order ignored, array order kept)
and committed Git mode. The installer creates a non-executable registration
and preserves the existing mode on update. An addition that the `.gitignore`
files at `DIFF_BASE` ignore reads `OFF_SURFACE`. A match reads `MANAGED`, no
hand-read. Anything else, a removed registration
included, reads `OFF_SURFACE` and blocks. A pin on the file in any spelling
`is_ignored()` honours (including `./.loom/.agents/hooks.json`) keeps it
`REPO_OWNED` and blocks. Release provenance and the installer dry-run still apply.

**A removed generated skill is a removal the retired list does not name**
(#17282). The release's `retire_agent_skills()` deletes an installed
`.agents/skills/loom-<name>/SKILL.md` once the release stops shipping the
skill, and since #17871 any page beside a `SKILL.md` that it no longer
generates. The `<!-- loom-managed-skill -->` line proves ownership only where
the generator writes it (#17962); a file that quotes it is the repo's.
`_resync_retired_skill` mirrors both and reads `PAYLOAD` when the
release ships nothing at the path, the copy at `TARGET` is a regular generated
file, and no pin at the head or `TARGET` holds it. For a page, the
release's installer must also define `retire_agent_skill_file()`, and the
skill's `SKILL.md` at `TARGET` must be a regular file or absent. A path below
a release symlink or file is kept. Anything unproven reads `OFF_SURFACE`, and
a pin reads `REPO_OWNED` in any spelling `is_ignored()` honours, including
`agents-skills/<name>/SKILL.md`, as `resync_agent_skills` reports it (#17293,
#17295). Either blocks: the bytes
proof cannot tell that removal from a deletion of the repo's own.

**Known limit (#18024).** The generated-file check reads the committed blob, not
the producing checkout's bytes, which are what the installer reads. A
`working-tree-encoding` or `filter` rule present only in the producing clone
(`.git/info/attributes`, or a global or system attributes file) is not visible
here. So a separately made deletion (by hand, or by another tool) of a file the
installer would have kept is still accepted as `PAYLOAD`.

### File it upstream (Judge and Doctor)

**Search first.** A match gets a comment with your evidence and this PR's
link; reopen a closed one only when the defect is still on that repo's `main`. Otherwise file one issue per defect, naming the installed path, its
`defaults/` counterpart, the release (`loom_commit` above), this PR, and —
kept apart — what you observed and what you only suspect ("Observed vs.
inferred", above). Pinning the file in `.loom/resync-ignore` is not a
response here; the ruling excluded it.

```bash
gh issue list -R 2AMLogic/loom --state all --search "<installed path> <symptom>"
./.loom/scripts/create-issue.sh --repo 2AMLogic/loom --label loom:triage --title "<defect>" --body-file <path>
```

## Judge: approve

**Then approve**, citing the upstream issue(s), and record
`no linked issue: intentional` — the PR is generated output with no issue of
its own. Never insert a closing keyword for the upstream issue into the PR
body: that issue must outlive this merge.

**Re-review after a `changes-requested` verdict** — a Doctor that filed upstream
and handed the PR back without a push ("Doctor: hand back with no push" below). Run the block again on this pass; if
all three still hold, this file is the disposition both gates ask for, and the
approval needs both flags: `--reviews-reconciled` citing every review and
thread id, one entry per finding — `filed upstream as 2AMLogic/loom#N:
<path> is byte-identical to <release>` — and `--overrules-prior` carrying the
same list, because the head did not move. A finding outside this section is
`still open` there, and the verdict stays `changes-requested`.

CI, the rebase check, the review-reconciliation gate and Champion's merge-risk
hold still apply.

## Doctor: hand back with no push

Run the proof at the checked-out PR head. This handback requires passing
proofs, green CI, and every finding in a `PAYLOAD` file. File the defects
upstream. Do not route it to the operator. Leave the installed copy intact
and never pin the file.

Skip the push and run step 11 with the original head.
`loom-daemon forge doctor-handback $N --expected-head-sha "$CLAIM_HEAD_SHA"`
For each finding record **disputed — filed upstream as `<url>`** and cite
the installed file's byte match to `2AMLogic/loom@<loom_commit>` (#16050).
