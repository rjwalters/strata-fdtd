<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/resync-pr-upstream-defects.md for skill loom-doctor.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 2 of 2** of [`resync-pr-upstream-defects.md`](./resync-pr-upstream-defects.md).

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
The proof needs Perl's core `JSON::PP` module to validate the base, head, and
replay before jq normalizes them. If validation cannot run, the file reads
`OFF_SURFACE`.
The replay must match the head's JSON (key order ignored, array order kept)
and committed Git mode. The installer creates a non-executable registration
and preserves the existing mode on update. For first-time additions, Git
evaluates the committed `.gitignore` files from `DIFF_BASE` in the scratch
repository. An ignored addition reads `OFF_SURFACE`. A match reads `MANAGED`, no
hand-read. Anything else, a removed registration
included, reads `OFF_SURFACE` and blocks. A pin on the file in any spelling
`is_ignored()` honours (including `./.loom/.agents/hooks.json`) keeps it
`REPO_OWNED` and blocks. Release provenance and the installer dry-run still apply.

**A removed generated skill is a removal the retired list does not name**
(#17282). The release's `retire_agent_skills()` deletes an installed
`.agents/skills/loom-<name>/SKILL.md` once the release stops shipping the
skill, and since #17871 any page beside a `SKILL.md` that it no longer
generates. The `<!-- loom-managed-skill -->` marker in the file proves
ownership. `_resync_retired_skill` mirrors both and reads `PAYLOAD` when the
release ships nothing at the path, the copy at `TARGET` is a regular file with
the marker, and no pin at the head or `TARGET` holds it. For a page, the
release's installer must also define `retire_agent_skill_file()`, and the
skill's `SKILL.md` at `TARGET` must be a regular file or absent. A path below
a release symlink or file is kept. Anything unproven reads `OFF_SURFACE`, and
a pin reads `REPO_OWNED` in any spelling `is_ignored()` honours, including
`agents-skills/<name>/SKILL.md`, as `resync_agent_skills` reports it (#17293,
#17295). Either blocks: the bytes
proof cannot tell that removal from a deletion of the repo's own.

### File it upstream (Judge and Doctor)

**Search first.** An open match gets a
comment with your evidence and this PR's link. A closed one gets a comment,
and a reopen only when you confirmed the defect is still on that repo's
`main`. Otherwise file one issue per defect, naming the installed path, its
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
