#!/usr/bin/env bash
# resync-installed.sh - Refresh installed Loom surfaces from the recorded source (#3777, #4239).
#
# The installed Loom surfaces the harness actually executes/reads are copied from
# the Loom source repo's defaults/ tree at install time. After a `git pull` that
# merges a fix to those files, the INSTALLED copies are NOT automatically updated
# — so a repo can run stale hooks/scripts/roles/docs/commands indefinitely (see
# #3777: the guard-precision trio #3755/#3756/#3757 merged to main, but the
# installed guard-destructive.sh kept its pre-fix behavior until hand-copied).
#
# This is the REMEDIATION half of the drift problem. #3770
# (check-main-freshness.sh) DETECTS the drift with a warning; this script FIXES
# it. The intended flow is: "freshness warning says you're stale -> run resync."
#
# SOURCE (#6202, #8961): the files come from a defaults/ SOURCE tree (see
# resolve_defaults() below) — this checkout IS the Loom source repo, OR the
# gitignored `.loom/loom-source-path` sidecar points at a local clone of it.
# Neither holds on a checkout that never ran the Loom installer locally (a
# fresh developer clone, a CI checkout, a re-clone): the sidecar is host-local
# and does not come with the repo. There this script hands off to `loom-daemon
# resync-payload`, which resyncs from the payload embedded in the installed
# daemon: same pins and symlink rules, never a downgrade, official release
# builds only, and without this script's own extra steps (it names them).
# Only with no source tree AND no daemon able to do that does it fail with
# "Could not locate a defaults/ source tree to sync from": install or update
# loom-daemon, or point .loom/loom-source-path at a local Loom source clone.
#
# An explicit `--source <dir>` (#14677) overrides that whole resolution order:
# the defaults/ tree is read from <dir>, checked FIRST and EXCLUSIVELY — an
# unusable <dir> is a hard error naming the path, never a fallthrough to the
# automatic rungs or the daemon payload. That is the sanctioned form for an
# agent working from a managed worktree in a CONSUMER repo, where the sidecar
# lives only in the primary checkout and is gitignored besides, so it cannot
# be written from the worktree (#4178); combined with --output it stages a
# complete resync without reading or writing .loom/loom-source-path at all.
#
# It is idempotent (a no-op when already in sync), reports per-file
# updated/created/removed/unchanged/skipped, only ever touches files that
# either exist in the source tree or are explicitly declared retired (see
# "RETIRED PAYLOAD FILES" below) — a repo-specific file with no source
# counterpart is never clobbered: under .loom/hooks/ or .loom/roles/ it is
# moved, intact, to the consumer-owned .loom-project/ (#16396), and anywhere
# else it is left alone — never clobbers a
# symlinked install target, never writes through a symlinked managed DIRECTORY
# either (linked install mode, #16390: it is reported as linked and skipped),
# and supports --dry-run.
#
# Surfaces resynced (#4239 widened this from hooks+scripts to the full pure-copy
# surface map — note the asymmetric source->target mapping):
#   .loom/hooks/            <- defaults/hooks/            (top-level *.sh)
#   .loom/scripts/          <- defaults/scripts/          (recursive)
#   .loom/roles/            <- defaults/roles/            (recursive; SOURCE-side
#                                                          symlinks resolved to
#                                                          content, #5222 — all 17
#                                                          defaults/roles/*.md are
#                                                          symlinks to
#                                                          .claude/commands/loom/*.md)
#   .loom/docs/             <- defaults/docs/             (recursive; DESTINATION-side
#                                                          symlinks skipped, e.g. this
#                                                          dogfood repo's own
#                                                          .loom/docs/*.md)
#   .loom/runtimes/         <- defaults/runtimes/         (recursive; BACKFILLED if absent, #4688)
#   .loom/bin/              <- defaults/.loom/bin/        (recursive; live consumer CLI)
#   .claude/commands/loom/  <- defaults/.claude/commands/loom/ (recursive)
#   .claude/agents/         <- defaults/.claude/agents/        (recursive; only when the
#                                                              repo has a real directory
#                                                              there -- a symlinked one,
#                                                              this repo's dogfood link,
#                                                              is left alone, #11033)
#   .loom/hooks/tests/      <- defaults/hooks/tests/           (recursive; only when the
#                                                              repo already carries the
#                                                              directory, otherwise an
#                                                              un-synced-drift line names
#                                                              the files, #11033)
#   .agents/skills/         <- defaults/.agents/skills/       (recursive; BACKFILLED if
#                                                              absent like .loom/runtimes/
#                                                              above, #8673 — MARKER-GATED,
#                                                              not a plain resync_tree(): a
#                                                              destination SKILL.md missing
#                                                              the `<!-- loom-managed-skill -->`
#                                                              marker is left alone and
#                                                              logged, see resync_agent_skills();
#                                                              from a Git-backed source only
#                                                              the files Git TRACKS there are
#                                                              walked, #17583)
#   .claude/README.md       <- defaults/.claude/README.md      (single file, #5264)
#   .github/CONFIGURATION.md <- defaults/.github/CONFIGURATION.md (single file, #5264)
#   .loom/README.md         <- defaults/.loom-README.md        (single file, only when
#                                                              present; source NAME
#                                                              differs, #15718)
#   .loom/biome.jsonc       <- defaults/.loom/biome.jsonc      (single file, BACKFILLED
#                                                              if absent, #6031)
#   .claude/biome.jsonc     <- defaults/.claude/biome.jsonc    (single file, BACKFILLED
#                                                              if absent, #6031)
#   .loom/pricing.json      <- defaults/pricing.json           (single file, BACKFILLED
#                                                              if absent, #8177 — the
#                                                              model rate card
#                                                              loom-daemon prices token
#                                                              usage from)
#
# It also applies one targeted field edit outside the pure-copy model (#4285):
# a root package.json whose "name" is exactly "loom-workspace" (the Loom
# installer's workspace-scaffolding stub, `defaults/package.json`) has its
# decoy "version" field deleted in place if present — this is a `jq
# 'del(.version)'` field edit, NOT a whole-file resync, so a consumer's
# customized "scripts" block in the stub is preserved. A consumer's OWN
# package.json (any other "name") is never touched.
#
# On a successful non-dry-run that changed a surface or the version it also
# re-stamps loom_version, loom_commit, and a last_resync date into
# .loom/install-metadata.json (requires jq or python3; skipped with a warning
# if neither is present — the file sync still succeeds). A run that changed
# nothing leaves the file byte-identical (#11680).
# It also ensures a `merge=ours` driver is wired up for that same file (#4528)
# — a machine-local stamp hosts re-write, guaranteeing merge conflicts
# between hosts otherwise — via a Loom-managed .gitattributes block plus local
# git config (never committed; runs every time so a pre-#4528 install
# self-heals on its next resync).
#
# It also refreshes the marker-delimited Loom-managed `.gitignore` block via the
# daemon's `update-gitignore` subcommand (#4280) — the ephemeral-pattern list is
# single-sourced in loom-daemon, so existing installs converge on newly-ignored
# runtime paths (e.g. .loom/sweep-checkpoint/, .loom/worktrees-local/) at resync
# time. A missing daemon binary is a loud warning, not a silent skip. Any path
# still untracked-and-unignored under .loom/ afterward is reported as an audit
# warning so the pattern list can be extended.
#
# In the loom source repo itself (tracked installed surfaces + a local
# defaults/ tree), a non-dry-run that updates a file leaves the tree dirty
# until that resync output is committed. If the only remaining dirt is resync
# output, the summary block prints the exact `git add … && git commit`
# command to run (#4332) — worth doing, since `main_health_gate.rs`'s
# dirty-tree check treats byte-identical installed-surface dirt as ignorable
# (never a reason to skip the gate) but does not commit on the operator's
# behalf. Running this script here — including at a clean checkout pinned to
# origin/main — is supported and expected, not a bug: `.loom/` in this repo is
# a periodically-resynced snapshot of `defaults/`, not a live mirror, so any
# `defaults/`-only merge that lands after the last "chore: resync installed
# Loom surfaces" commit reintroduces drift that is real, deterministic, and
# bounded only by how long it has been since that last resync commit (#5510).
#
# ATOMIC WRITES + DEFERRED SELF-UPDATE (#4669): every file is installed by
# staging a copy NEXT TO its destination and rename(2)-ing it into place, never
# by truncating and rewriting the destination in place. This matters most for
# THIS script: resync-installed.sh is itself a file under defaults/scripts/, so
# a resync copies it over the very path the running bash process is still
# reading from. The old in-place `cp` let bash resume reading a half-rewritten
# file at a now-meaningless byte offset — the reported `syntax error near
# unexpected token` mid-run, which aborted the run and left dozens of surfaces
# partially refreshed. A rename swaps the directory entry and leaves the
# already-open inode intact, so the running process keeps reading the exact
# bytes it started with. Belt-and-suspenders, the self-copy is also DEFERRED:
# it is applied only after every other surface has settled.
#
# A file that cannot be staged or renamed is counted as a FAILURE: the run
# still finishes the remaining files, then prints an explicit PARTIAL summary
# naming every failed path and exits 1. No file is ever left half-written
# (staging happens off to the side), so re-running after fixing the cause
# completes the refresh — a partial refresh is never silent.
#
# CRASH-DETECTION MARKER (#5980): #4669 above protects individual files from
# being torn mid-write, but it does not protect the RUN as a whole from dying
# outright — e.g. hitting a bug in the OLD installed copy of this script
# (before the fixed copy has been synced in) aborts bash entirely, with an
# arbitrary number of surfaces already refreshed and the rest still stale.
# Before #5980, nothing recorded that a run was ever in progress, so a
# crashed run left the working tree silently half-updated while
# .loom/install-metadata.json kept reporting the OLD loom_version — the
# install looked simply "never updated" rather than "partially updated".
#
# `.loom/.resync-in-progress` (gitignored) closes that gap: it is written with
# the target version BEFORE any surface is touched (non-dry-run only) and
# removed only once the run reaches a full, non-partial success. On EVERY
# invocation (including --dry-run, so it doubles as a zero-side-effect
# detector) a leftover marker from a prior run is reported as a loud WARN
# naming the target version and start time it never finished. No separate
# "resume from where it left off" bookkeeping is needed: the whole script is
# already idempotent (see above), so a fresh restart after a crash converges
# on exactly the state a completed run would have reached — files the crashed
# run already finished are simply re-verified as unchanged, not re-copied.
#
# Not done here (left as a follow-up, #5980): inverting the self-update order
# so the script resyncs ITSELF and re-execs into the fixed copy before
# touching any other surface, which would keep a buggy OLD script off the
# critical path entirely instead of only detecting after the fact that it ran
# into one. The marker is the tractable, low-risk half of the fix; the
# reordering is a larger, riskier restructuring of the self-update deferral
# #4669 established.
#
# DAEMON RESYNC (#10895): `loom-daemon`'s workspace resync (#10718) refreshes
# the same installed files from the release the daemon is running, with no
# checkout of the Loom source. Its surfaces are one table,
# loom-daemon/src/init/payload/surfaces.rs, and a parity test
# (init/resync_surface_parity_tests.rs) fails when a surface this script
# writes is in neither that table nor its install-time-only list. It covers:
# every pure-copy surface above, `.agents/skills/` (same marker gate),
# `.claude/README.md` and `.github/CONFIGURATION.md` (when present),
# `.loom/README.md` (through its installer step, which writes the file
# present or not — this script's gate above is the stricter one),
# `.claude/biome.jsonc`, the managed `.gitignore` block, the Loom-managed
# block of `.github/labels.yml` (#11033), the retired-payload
# sweep, and `.loom/CLAUDE.md` / `.loom/AGENTS.md` (written as the template
# renders, which this script does not do). It honors `.loom/resync-ignore` in
# the forms this script reports.
#
# Still done ONLY here or by the installer, never by the daemon resync: the
# package.json stub `version` removal (#4285), the root CLAUDE.md version
# header removal (#6612), the `merge=ours` driver (#4528), the forge label
# drift check, and anything in .loom/config.json (out of scope below too).
# Adding a surface here means deciding it there in the same change.
#
# EXPLICITLY OUT OF SCOPE (never touched by resync — updated by other mechanisms):
#   .loom/config.json       - operator-owned; needs merge-semantics design.
#                             LOAD-BEARING for session mode (#8884): the
#                             install-time `"mode": "session"` marker (and the
#                             `terminals: []` / `autonomous.*.enabled: false`
#                             key set it implies) persists precisely BECAUSE
#                             this file is never touched here -- there is no
#                             "restore the default terminals array" step to
#                             suppress. A reinstall goes through
#                             loom-daemon init's merge_config_file() instead,
#                             which re-asserts the key set whenever it sees the
#                             marker. Locked in by
#                             defaults/scripts/tests/test-session-mode.sh, so a
#                             future change that DOES start resyncing this file
#                             fails there rather than silently re-arming the
#                             tmux pool in a session-mode repo. See
#                             defaults/docs/session-mode.md.
#   CLAUDE.md               - repo-customized at install; needs managed-section markers,
#                             WITH ONE NARROW EXCEPTION (#6612, narrowed further by
#                             #8147), mirroring .loom/CLAUDE.md's #5559 exception
#                             below: resync DOES delete a leftover
#                             "**Loom Version**" header line — a targeted,
#                             one-time field REMOVAL (see
#                             strip_claude_md_version_header() below), NOT a
#                             whole-file resync/regenerate, and no longer a
#                             restamp: the stamp is gone from the template
#                             entirely because this file is injected into every
#                             agent session's prompt prefix. That still needs the
#                             managed-section-markers design this comment
#                             references; the rest of the file's body content is
#                             left untouched.
#   AGENTS.md               - repo-customized at install; needs managed-section markers
#                             (same as CLAUDE.md; #4479). Its full-guide sibling
#                             .loom/AGENTS.md is regenerated by install scaffolding
#                             from defaults/.loom/AGENTS.md; resync only CREATES it when absent
#                             (#13576, create_loom_agents_md_if_missing()) and never
#                             re-renders a present copy — same posture as
#                             .loom/CLAUDE.md, WITH ONE NARROW EXCEPTION
#                             (#5559, narrowed by #8147): resync DOES delete a
#                             leftover "**Loom Version**" header line from
#                             .loom/CLAUDE.md — a targeted field removal (see
#                             strip_claude_md_version_header() below), NOT a
#                             whole-file resync/regenerate. That still needs the
#                             managed-section-markers design this comment
#                             references; the rest of the file's body content is
#                             left untouched.
#   .github/labels.yml (outside its managed block), .github/workflows/*
#                            - the FILE content is repo-customized (a consumer
#                              may add their own labels above/below the
#                              LOOM-MANAGED block, #4187) and is not resynced
#                              here. Only the block between the BEGIN/END LOOM
#                              LABELS markers is (#11033, see
#                              refresh_labels_block() below; it never deletes a
#                              live label). Its role as the source of truth for the
#                              LIVE FORGE label set is a different story,
#                              though (#6716): resync DOES now re-check the
#                              target repo's live labels against this file
#                              and safely creates/refreshes what's missing or
#                              stale (never deletes/renames) -- see the
#                              "forge label drift check" step near the end of
#                              this script. `.github/workflows/*` remains
#                              fully out of scope either way.
#   loom-daemon binary      - owned by the #4055 self-update mechanism
#   .mcp.json               - vestigial post-#4230 (loom is user-scoped); setup-mcp.sh
#     is demoted to a bundle-rebuild/legacy-migration tool with a safehouse-only
#     residual emission role
#   install-metadata.json's install_date + installed_files - owned by the installer
#
# WORKTREE RESTRICTION (#4563): the installed .loom/ is ALWAYS resolved against
# the PRIMARY worktree (via `git rev-parse --git-common-dir`), so running this
# from a linked worktree — an issue/PR worktree under .loom/worktrees/ — writes
# to the MAIN checkout, not to the worktree you are standing in. A Builder that
# does so contaminates main mid-sweep (the 2026-07-30 incident: four installed
# paths written into main from a wave-2 builder's worktree and quarantined by
# check-main-clean.sh). The script therefore REFUSES to run when its own
# `--show-toplevel` differs from the resolved main-checkout root, and exits 1.
# Installed-copy propagation is the periodic resync commit's job: land the
# defaults/ change, then resync from the main checkout. An operator who really
# does mean "write the main checkout's installed copies from here" can pass
# --allow-worktree (or export LOOM_RESYNC_ALLOW_WORKTREE=1). Running from the
# main checkout itself — including any subdirectory of it — is unaffected.
#
# STAGING MODE (#6106): --allow-worktree (or a bare re-run from the main
# checkout) is unsafe while the fleet is live — the daemon may be dispatching
# sweeps in that same checkout, so writing dozens of installed files there
# mid-sweep risks exactly the contamination this whole restriction exists to
# prevent. --output <dir> is the safe alternative: it creates a disposable,
# DETACHED `git worktree` under <dir> (never inside .loom/worktrees/, and never
# touching the primary checkout's own files) and resyncs INTO that staging
# worktree instead of REPO_ROOT — so it can be run from anywhere (primary
# checkout or any linked worktree) at any time, including mid-sweep, with zero
# risk to the live checkout. #9550: the staging worktree is based on the
# INVOKING checkout's HEAD (the worktree you are standing in), not the primary
# checkout's, so a commit made there fast-forwards onto the branch you ran it
# from; `--base <ref>` overrides that explicitly. The staging worktree is a
# real, independent git checkout: once the sync is complete you `cd` into it,
# `git --literal-pathspecs add -- <the paths this run wrote>` + `git commit` (and `git push` / open
# a PR) from there, then `git worktree remove` it. See "OUTPUT-DIR STAGING
# MODE" further below for the full mechanics. --dry-run + --output still
# creates (and then auto-removes) the staging worktree, so a preview never
# leaves any residue.
#
# Staging mode skips Loom's user-scope (host) provisioning steps too (#15518):
# the two steps a real run ends with -- the #10238 dispatcher + skill/agent
# link (re)provisioning (from whatever checkout the run synced from) and the
# #12121 retired presence-wiring strip, which write ~/.local/bin,
# ~/.local/share and ~/.claude -- are skipped under --output. Neither would
# land in the staging worktree: both write the HOST, and --dry-run never
# previewed them. This covers only those Loom steps, not every byte under
# $HOME (tools the run invokes may create their own state). A non-staging
# real run still does both.
#
# Local-override convention: list a relative path (e.g. `hooks/guard-destructive.sh`,
# `scripts/foo.sh`, `roles/custom-role.md`, `docs/notes.md`, `bin/loom`,
# `commands/loom/mine.md`, `package.json` to pin the #4285 stub version edit,
# `.loom/CLAUDE.md` to pin the #5559 version-header restamp, or `CLAUDE.md` to
# pin the #6612 root version-header restamp) — one per line — in
# `.loom/resync-ignore` to pin an intentional per-repo customization. Matching
# files are reported as `skipped` and never overwritten. Blank lines and `#`
# comments are ignored.
#
# Path form (#6515): entries may be written either ".loom/"-relative (the form
# above, e.g. `scripts/foo.sh`) OR the more natural repo-relative spelling
# (e.g. `.loom/scripts/foo.sh`, optionally with a leading `./`) — is_ignored()
# tries the exact string first, then retries with a leading `./` and `.loom/`
# stripped, so both spellings pin the same file. An entry that still matches
# NEITHER form (a typo, or a pin for a file upstream has since retired) is a
# silent no-op no longer: every run ends with a `pin had no effect: '<entry>'`
# warning for each dead entry, naming the closest walked path when one shares
# its basename. An entry naming a file that is present in the repo and that
# the Loom source does not ship is NOT dead (#17777): the walk only visits
# shipped files, so that pin is never matched by design. It is the documented
# way to declare a repo-owned file (defaults/docs/repo-owned-files.md) and is
# reported as such instead.
#
# RETIRED PAYLOAD FILES (#5981): the walk above only ever visits files that
# CURRENTLY exist under defaults/, so a file retired upstream (deleted from
# defaults/ entirely, e.g. defaults/scripts/status.sh in #5710) has no
# source to walk from and is therefore never noticed, let alone removed —
# it survives indefinitely in every already-installed repo. `defaults/.loom-retired.list`
# is the declarative fix: one target-relative path per line (same
# report-relative form as the per-file report and `.loom/resync-ignore`,
# e.g. `scripts/status.sh`), naming a file that WAS Loom payload and has
# since been deleted from defaults/. Every run, `remove_retired_files()`
# removes each listed path that is still present in the installed tree,
# reporting it with the `removed` verb — honoring the same `.loom/resync-ignore`
# pin and destination-symlink guard the update path uses, so a consumer who
# deliberately kept a fork of a retired file is never touched. A file with
# no retirement entry and no source counterpart is untouched, exactly as
# before — this is additive, not a general directory diff, so it can never
# guess-delete an unrelated repo-specific file.
#
# OUTPUT-DIR STAGING MODE (#6106): --output <dir> resyncs into an isolated
# location instead of the primary checkout, so a COMPLETE resync can be
# generated on demand — including while the fleet is live and mid-sweep —
# without the "run it from the main checkout" remedy the #4563 refusal above
# normally prescribes (which is unsafe precisely when the daemon is actively
# dispatching sweeps there). Mechanics:
#   1. <dir> must not already exist. It is created via
#      `git worktree add --detach <dir> <base>` against the PRIMARY checkout's
#      repository — a real, independent git checkout, registered as a linked
#      worktree but living wherever the caller pointed <dir> (never inside
#      .loom/worktrees/, so it can never collide with worktree.sh's
#      bookkeeping). Creating it only touches git's worktree-registry metadata
#      (.git/worktrees/) — it does not read, write, or lock any file in the
#      primary checkout's own working tree.
#      WHICH HEAD <base> IS (#9550): the INVOKING checkout's HEAD — i.e.
#      `git rev-parse HEAD` in the worktree you ran this from — not the
#      primary checkout's. The documented use case is running --output from a
#      linked feature worktree (the #4563 restriction forbids writing to the
#      primary from there); basing the staging worktree on the primary's HEAD
#      meant the staged commit's parent was not on the feature branch, so it
#      could not be fast-forwarded in and had to be cherry-picked, and
#      removing the staging worktree first left it dangling. `--base <ref>`
#      (or LOOM_RESYNC_BASE) overrides the default explicitly; the completion
#      message then points at `git cherry-pick <sha>` because the invoking
#      branch may be ahead of the base that was chosen.
#   2. Every destination this script would otherwise resolve under the
#      primary checkout (.loom/hooks, .loom/scripts, .loom/roles, .loom/docs,
#      .loom/runtimes, .loom/bin, .claude/commands/loom, the single-file docs,
#      install-metadata.json, .loom/CLAUDE.md, package.json, .gitattributes,
#      .gitignore) is instead resolved under <dir>. defaults/ itself (the
#      SOURCE of the sync) is still read from the primary checkout — that is
#      a read, never a write, so it carries none of the #4563 hazard — unless
#      an explicit `--source <dir>` (#14677) points it somewhere else, which
#      is likewise read-only.
#   3. On success the run prints the exact `cd <dir> && git --literal-pathspecs add -- <paths>
#      && git commit ... && git push` sequence to turn the staged tree into a
#      resync commit (and PR) from a location that was never live-mid-sweep,
#      plus the `git worktree remove` to clean up afterward. #9141: that
#      `git add` is an ALLOWLIST of the exact paths this run's managed
#      surfaces cover — never `git add -A` with a credential exclusion list.
#      An exclusion list stages every path nobody thought to list, which is
#      how commit a9da48c2 swept an entire token-pool copy
#      (`.loom/tokens.shadow-disabled-<ts>/`, 21 live `.token` files) into a
#      resync commit; an allowlist cannot leak a path that is not on it, so no
#      future credential location has to be predicted for it to stay safe.
# Because step 1 creates a real worktree, the #4563 linked-worktree refusal
# itself never applies when --output is given — there is nothing left for it
# to protect, since nothing is written to the primary checkout either way.
# --dry-run + --output still creates the staging worktree (needed as the
# preview's target) but auto-removes it before exiting, since a preview must
# leave no residue.
#
# The SAME `.loom/resync-ignore` list is read by the installer (issue #5971) as
# a declaration that a path inside `.loom/` is repo-owned: the reinstall clean
# sweep in `loom-daemon init` and `uninstall-loom.sh --clean` will not delete
# it. One list, one meaning — "this path is the repo's, not Loom's". Full
# ownership rule: `.loom/docs/repo-owned-files.md`.
#
# LOCAL-DIVERGENCE PROTECTION (#7864): sync_one() no longer overwrites an
# installed file unconditionally. When an update would REMOVE at least one
# non-blank line that exists in the installed copy but not in the new
# defaults/ source, AND the installed file's most recent commit was NOT
# routine install/resync tooling output (`chore: install Loom vX.Y.Z` or
# `chore: resync installed Loom surfaces`, i.e. someone patched the INSTALLED
# copy directly since the last install/resync), the file is left untouched
# and reported as "blocked" instead of silently reverting the local fix. A
# run with any blocked file exits 1 (real apply) or 2 (--dry-run, alongside
# ordinary drift). Re-run with --force once you've reviewed the diff and
# confirmed the removal is intentional (e.g. the fix landed upstream too) to
# apply it anyway. A file with no git history has nothing to protect and is
# never blocked; a pure-addition update (nothing removed) is never blocked
# either — this only gates the specific shape of the incident that motivated
# it (a resync silently reverting a merged, tested hook fix with no diff
# review — first hit and fixed downstream at `2AMLogic/sky130-modexp`#117,
# ported here per `2AMLogic/2am`#869).
#
# Usage:
#   ./.loom/scripts/resync-installed.sh            # sync; report what changed
#   ./.loom/scripts/resync-installed.sh --dry-run  # preview only; make no changes
#   ./.loom/scripts/resync-installed.sh --quiet    # only report updated/skipped
#   ./.loom/scripts/resync-installed.sh --sync-labels
#                                                  # ALSO apply the additive forge label
#                                                  # create/refresh (a REMOTE write, #10770).
#                                                  # Without it a real run only reports label
#                                                  # drift and prints this command; --dry-run
#                                                  # lists the set it would create/refresh
#   ./.loom/scripts/resync-installed.sh --allow-worktree
#                                                  # permit running from a linked
#                                                  # worktree (still writes the MAIN
#                                                  # checkout's installed copies —
#                                                  # unsafe while the fleet is live;
#                                                  # prefer --output below)
#   ./.loom/scripts/resync-installed.sh --output <dir>
#                                                  # generate a COMPLETE resync in an
#                                                  # isolated staging worktree at <dir>
#                                                  # instead — safe from anywhere, any
#                                                  # time, including mid-sweep (#6106).
#                                                  # Based on the INVOKING checkout's
#                                                  # HEAD (#9550)
#   ./.loom/scripts/resync-installed.sh --output <dir> --base <ref>
#                                                  # ... based on <ref> instead of the
#                                                  # invoking checkout's HEAD (#9550)
#   ./.loom/scripts/resync-installed.sh --output <dir> --source <loom-checkout>
#                                                  # ... taking the defaults/ SOURCE
#                                                  # tree from <loom-checkout>
#                                                  # explicitly (#14677) — the
#                                                  # sanctioned form from a linked
#                                                  # worktree in a CONSUMER repo,
#                                                  # where the sidecar lives only
#                                                  # in the (gitignored, guard-
#                                                  # protected) primary checkout.
#                                                  # Usable with or without --output;
#                                                  # an unusable <loom-checkout> is
#                                                  # a hard error naming the path
#   ./.loom/scripts/resync-installed.sh --force    # also apply an update that would remove
#                                                  # a locally-diverged installed file's own
#                                                  # line(s) (see LOCAL-DIVERGENCE PROTECTION, #7864)
#   ./.loom/scripts/resync-installed.sh --help     # show usage
#
# Environment:
#   LOOM_RESYNC_ALLOW_WORKTREE=1  - same as --allow-worktree (for non-interactive
#                                   callers), matching the LOOM_ALLOW_* override
#                                   convention used elsewhere in .loom/scripts.
#   LOOM_RESYNC_OUTPUT=<dir>      - same as --output <dir> (for non-interactive
#                                   callers). An explicit --output flag wins if
#                                   both are given.
#   LOOM_RESYNC_BASE=<ref>        - same as --base <ref> (#9550). Only consulted
#                                   in --output mode; an explicit --base wins.
#   LOOM_RESYNC_FORCE=1           - same as --force (for non-interactive callers).
#   LOOM_RESYNC_SYNC_LABELS=1     - same as --sync-labels (for non-interactive
#                                   callers; the daemon's post-roll resync passes
#                                   the flag so fleet label auto-heal, #6716, stays).
#   LOOM_RESYNC_SKIP_USER_SCOPE=1 - skip the #10238 user-scope step of a real
#                                   run: the (re)provisioning of ~/.local/bin/loom
#                                   and of the ~/.claude/commands/loom +
#                                   ~/.claude/agents/loom-*.md links from the
#                                   source checkout (host-level paths every
#                                   session on the machine shares). Already
#                                   implied by --dry-run and by --output (#15518).
#
# Exit codes:
#   0 - Success. Sync applied (or already in sync); or --dry-run found no drift.
#   1 - Error (not in a git repo, the source tree could not be located,
#       invoked from a linked worktree without --allow-worktree or --output, the
#       --output directory already exists or its staging worktree could not be
#       created, one or more files could not be synced — see the PARTIAL
#       summary block, #4669; or the marker may be linked and the metadata
#       reader lib/install-metadata-json.sh is missing beside this script,
#       #17125).
#   2 - --dry-run only: drift detected (one or more files WOULD be updated,
#       created, or removed as a retired payload file, see RETIRED PAYLOAD
#       FILES above; or one or more files WOULD be blocked by the
#       local-divergence protection, #7864).
#       Lets callers (e.g. the #3770 warning) use --dry-run as a cheap check.
#       Also, in a linked consumer (#16399; dry run or not): the host channel's
#       layout_version differs from the consumer's, a recorded link is not a
#       symlink into that channel or does not point at its recorded target
#       (#17126), or the channel is not on this host. Nothing was written;
#       re-link the consumer. When the layouts agree the run prints
#       `linked: nothing to refresh` and exits 0.
#   3 - Applied, but one or more files were HELD BACK by the local-divergence
#       protection (#7864) and --force was not given (#14434). Everything else
#       synced; install-metadata.json records the held paths under
#       `held_back` (cleared by the next run that holds nothing back). Distinct
#       from 1 so a caller can tell "review these files" from a real error.
#       Exit 1 still wins when a file also FAILED to sync.
#
# See also: check-main-freshness.sh (#3770) — the advisory that suggests this.

set -uo pipefail

# ---------- output helpers ----------

if [[ -t 1 ]]; then
    RED='\033[0;31m'
    GREEN='\033[0;32m'
    YELLOW='\033[1;33m'
    BLUE='\033[0;34m'
    BOLD='\033[1m'
    NC='\033[0m'
else
    RED=''
    GREEN=''
    YELLOW=''
    BLUE=''
    BOLD=''
    NC=''
fi

DRY_RUN=0
QUIET=0
# #4563: refuse to run from a linked worktree unless explicitly overridden.
ALLOW_WORKTREE=0
[[ "${LOOM_RESYNC_ALLOW_WORKTREE:-}" == "1" ]] && ALLOW_WORKTREE=1
# #7864: apply an update even when it would remove line(s) unique to a
# locally-diverged installed file (see "LOCAL-DIVERGENCE PROTECTION" above).
FORCE=0
[[ "${LOOM_RESYNC_FORCE:-}" == "1" ]] && FORCE=1
# #10770: the forge label create/refresh is a remote write, so it is opt-in.
SYNC_LABELS=0
[[ "${LOOM_RESYNC_SYNC_LABELS:-}" == "1" ]] && SYNC_LABELS=1
# #6106: generate a complete resync in an isolated staging worktree instead of
# writing to the primary checkout. Empty means "not requested".
OUTPUT_DIR="${LOOM_RESYNC_OUTPUT:-}"
# #9550: the commit the --output staging worktree is based on. Empty means the
# default: the INVOKING checkout's HEAD (see OUTPUT-DIR STAGING MODE above).
BASE_REF="${LOOM_RESYNC_BASE:-}"
# #14677: explicit defaults/ SOURCE checkout, checked first and exclusively in
# resolve_defaults() below. Empty means "resolve automatically". Deliberately
# NOT mirrored by a LOOM_RESYNC_SOURCE env var — a silent environment override
# of which tree thousands of files are copied FROM is exactly the kind of
# ambient state this script refuses (contrast --output/--base, which only
# steer where the output lands and what it is based on).
SOURCE_OVERRIDE=""

err()  { printf '%b\n' "${RED}ERROR: $*${NC}" >&2; }
warn() { printf '%b\n' "${YELLOW}WARN: $*${NC}" >&2; }
info() { printf '%b\n' "${BLUE}$*${NC}"; }
note() { [[ "$QUIET" -eq 1 ]] || printf '%b\n' "$*"; }

# ---------- args ----------
#
# A while/shift loop (rather than `for arg in "$@"`) because --output takes a
# following positional value.

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)     DRY_RUN=1; shift ;;
        --quiet|-q)       QUIET=1; shift ;;
        --allow-worktree) ALLOW_WORKTREE=1; shift ;;
        --force)          FORCE=1; shift ;;
        --sync-labels)    SYNC_LABELS=1; shift ;;
        --output)
            if [[ $# -lt 2 || -z "$2" ]]; then
                err "--output requires a directory argument (try --help)"
                exit 1
            fi
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --output=*)
            OUTPUT_DIR="${1#--output=}"
            if [[ -z "$OUTPUT_DIR" ]]; then
                err "--output requires a directory argument (try --help)"
                exit 1
            fi
            shift
            ;;
        --base)
            if [[ $# -lt 2 || -z "$2" ]]; then
                err "--base requires a commit-ish argument (try --help)"
                exit 1
            fi
            BASE_REF="$2"
            shift 2
            ;;
        --base=*)
            BASE_REF="${1#--base=}"
            if [[ -z "$BASE_REF" ]]; then
                err "--base requires a commit-ish argument (try --help)"
                exit 1
            fi
            shift
            ;;
        --source)
            if [[ $# -lt 2 || -z "$2" ]]; then
                err "--source requires a directory argument (try --help)"
                exit 1
            fi
            SOURCE_OVERRIDE="$2"
            shift 2
            ;;
        --source=*)
            SOURCE_OVERRIDE="${1#--source=}"
            if [[ -z "$SOURCE_OVERRIDE" ]]; then
                err "--source requires a directory argument (try --help)"
                exit 1
            fi
            shift
            ;;
        --help|-h)
            # Print the whole leading comment block (line 2 through the last
            # consecutive `#` line). Derived, not a hard-coded line range — the
            # previous `sed -n '2,69p'` silently truncated the Usage/Exit-codes
            # sections as the header grew past it.
            awk 'NR==1 { next }
                 /^#/  { sub(/^# ?/, ""); print; next }
                 { exit }' "$0"
            exit 0
            ;;
        *)
            err "Unknown argument: $1 (try --help)"
            exit 1
            ;;
    esac
done

# --output is resolved to an absolute path up front (before any `cd`-adjacent
# resolution below) so a relative value like `--output ../staging` is anchored
# to the caller's actual invocation directory.
if [[ -n "$OUTPUT_DIR" ]]; then
    case "$OUTPUT_DIR" in
        /*) ;;
        *)  OUTPUT_DIR="$PWD/$OUTPUT_DIR" ;;
    esac
fi

# #14677: --source likewise, so a relative `--source ../loom-clone` keeps
# pointing at the same tree after the script moves on to other directories.
if [[ -n "$SOURCE_OVERRIDE" ]]; then
    case "$SOURCE_OVERRIDE" in
        /*) ;;
        *)  SOURCE_OVERRIDE="$PWD/$SOURCE_OVERRIDE" ;;
    esac
fi

# #9550: --base only means anything to the --output staging worktree. Say so
# rather than silently ignoring it, so a mistyped invocation is visible.
if [[ -n "$BASE_REF" && -z "$OUTPUT_DIR" ]]; then
    warn "--base is only used by --output staging mode; ignoring it for this run."
    BASE_REF=""
fi

# requires-daemon: host optional   #10179 opted-out host refuses re-provisioning; absent/older binary (no `host` verb, exit 1/2) proceeds unguarded.
command -v loom-daemon >/dev/null 2>&1 && { _hc="$(loom-daemon host check --entry-point resync-installed.sh 2>&1)"; [ $? -ne 10 ] || { printf '%s\n' "$_hc" >&2; exit 1; }; } || true  # only exit 10 = disabled; an older binary (1/2 for unknown `host`) proceeds

# ---------- resolve the installed repo root (worktree-safe) ----------

if ! git rev-parse --git-dir >/dev/null 2>&1; then
    err "Not inside a git repository."
    exit 1
fi

# Git's -C changes the working directory but still honors inherited Git
# repository and index overrides. A spawned Loom agent pins GIT_DIR and
# GIT_WORK_TREE to its own worktree. Clear Git's repository-local variables
# in a subshell when addressing another checkout, so source reads see the
# named checkout's own metadata and index. Keep the invoking environment
# available to the consumer's own Git operations. Git supplies the list of
# overrides once; it is independent of which checkout a command is reading.
CHECKOUT_GIT_ENV_VARS="$(git rev-parse --local-env-vars)" || { err "Could not identify Git's repository-local environment variables."; exit 1; }
checkout_git() (
    # Git emits one environment variable name per line; split into names.
    # shellcheck disable=SC2086
    unset $CHECKOUT_GIT_ENV_VARS || return 1
    git -C "$@"
)

# git-common-dir points at the MAIN checkout's .git even from a linked worktree,
# so installed .loom/ is always resolved against the primary worktree — never a
# transient issue worktree.
REPO_ROOT=""
COMMON_DIR="$(git rev-parse --git-common-dir 2>/dev/null || true)"
if [[ -n "$COMMON_DIR" ]]; then
    case "$COMMON_DIR" in
        */.git) REPO_ROOT="${COMMON_DIR%/.git}" ;;
    esac
fi
if [[ -z "$REPO_ROOT" ]]; then
    REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || true)"
fi
if [[ -z "$REPO_ROOT" || ! -d "$REPO_ROOT/.loom" ]]; then
    err "Could not resolve the installed repo root (no .loom/ found)."
    exit 1
fi

# ---------- linked install mode (L7, #16399) ----------
#
# A linked consumer holds no payload of its own: every managed directory is a
# symlink into the host install's channel, and its .loom/install-metadata.json
# says so with "mode": "linked" (docs/design/linked-install-mode.md). Nothing
# here could refresh it: the #16390 guards below would only skip the linked
# directories, and the single-file surfaces would come back as copies beside
# the links. So the run ends here, before anything is written:
#   * the consumer's layout_version equals the host channel's, and every link
#     is a symlink into that channel, pointing where the marker recorded it
#     -> `linked: nothing to refresh`, exit 0;
#   * otherwise -> what differs, exit 2, and the operator re-links.
# The marker is read by the shared structural reader (lib/install-metadata-
# json.sh: jq, python3, or its awk fallback), never line by line (#17125): read
# line by line, a marker written on one line passed for a copy-mode consumer's,
# and a link root holding a double quote, which JSON escapes, lost its fields.
# A missing reader refuses a run only on a marker that may be linked (below).
LINKED_METADATA="$REPO_ROOT/.loom/install-metadata.json"
# shellcheck source=lib/install-metadata-json.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/install-metadata-json.sh" 2>/dev/null || :
# Without the reader a marker that may be linked cannot be checked, and a
# linked consumer is never resynced unchecked (#16399): a refusal. A marker
# with no `"linked"` string in it is not a linked one, whatever its shape, so
# a copy-mode consumer whose reader has gone missing (a partial install, the
# state a resync exists to repair, #4669) is resynced as usual and gets the
# reader back.
if [[ -f "$LINKED_METADATA" ]] && ! declare -F _parse_metadata_json >/dev/null 2>&1 \
    && grep -qF '"linked"' "$LINKED_METADATA"; then
    err "Cannot check $LINKED_METADATA for linked mode: it may describe a linked consumer, and the metadata reader"
    err "lib/install-metadata-json.sh is missing beside this script. Nothing was written."
    err "Run resync-installed.sh from a Loom source checkout, or reinstall Loom, so the script and its reader come from the same release."
    exit 1
fi
if declare -F _parse_metadata_json >/dev/null 2>&1 && [[ -f "$LINKED_METADATA" ]] \
    && [[ "$(_parse_metadata_json field "$LINKED_METADATA" mode)" == "linked" ]]; then
    _lk_root="$(_parse_metadata_json field "$LINKED_METADATA" link_root)"
    _lk_channel="$(_parse_metadata_json field "$LINKED_METADATA" channel)"
    # A number, as written: the host channel's layout_version file is digits
    # only, and the two are compared as strings below.
    _lk_layout="$(_parse_metadata_json number "$LINKED_METADATA" layout_version)"
    _lk_host_dir="${_lk_root%/}/loom/$_lk_channel"
    _lk_host_layout=""
    [[ -r "$_lk_host_dir/layout_version" ]] && _lk_host_layout="$(tr -dc '0-9' < "$_lk_host_dir/layout_version")"
    _lk_problems=()
    if [[ -z "$_lk_root" || -z "$_lk_channel" || -z "$_lk_layout" ]]; then
        _lk_problems+=("the marker does not record link_root, channel and layout_version")
    elif [[ -z "$_lk_host_layout" ]]; then
        _lk_problems+=("host channel $_lk_host_dir is not on this host (its layout_version cannot be read)")
    elif [[ "$_lk_host_layout" != "$_lk_layout" ]]; then
        _lk_problems+=("this consumer is layout_version $_lk_layout; host channel $_lk_channel serves layout_version $_lk_host_layout")
    fi
    # The recorded path/target pairs (#17126), read once from the shared
    # structural reader. Indexed arrays, not an associative one: this runs on
    # bash 3.2 too. A healthy verdict needs a read AND a comparison for every
    # path in "links": an unavailable reader or a path with no recorded target
    # is a refusal, never a pass.
    _lk_rpaths=()
    _lk_rtargets=()
    _lk_reader_ok=1
    if ! declare -F _parse_metadata_json >/dev/null 2>&1; then
        _lk_reader_ok=0
        _lk_problems+=("the shared metadata reader lib/install-metadata-json.sh is not available, so the links' recorded targets cannot be checked")
    else
        while IFS= read -r -d '' _lk_path && IFS= read -r -d '' _lk_recorded; do
            _lk_rpaths+=("$_lk_path")
            _lk_rtargets+=("$_lk_recorded")
        done < <(_parse_metadata_json links "$LINKED_METADATA")
    fi
    _lk_nlinks=0
    while IFS= read -r -d '' _lk_link; do
        [[ -n "$_lk_link" ]] || continue
        _lk_nlinks=$((_lk_nlinks + 1))
        if [[ ! -L "$REPO_ROOT/$_lk_link" ]]; then
            _lk_problems+=("$_lk_link is not a symlink")
            continue
        elif [[ "$(readlink "$REPO_ROOT/$_lk_link")" != "$_lk_host_dir/"* ]]; then
            _lk_problems+=("$_lk_link points at $(readlink "$REPO_ROOT/$_lk_link"), outside $_lk_host_dir")
        elif [[ ! -d "$REPO_ROOT/$_lk_link" ]]; then
            _lk_problems+=("$_lk_link is a dangling link: its target is not a directory under $_lk_host_dir")
        fi
        # Being a symlink into the channel is not enough (#17126): a link to
        # another directory of the same channel passes the check above, and
        # that directory exists, so the dangling-link check cannot see it
        # either. Each link must point where the marker recorded it, compared
        # as the literal readlink string, as verify-install.sh compares it.
        [[ "$_lk_reader_ok" = 1 ]] || continue
        _lk_recorded="" _lk_found=0
        for _lk_i in "${!_lk_rpaths[@]}"; do
            if [[ "${_lk_rpaths[$_lk_i]}" == "$_lk_link" ]]; then
                _lk_recorded="${_lk_rtargets[$_lk_i]}"
                _lk_found=1
                break
            fi
        done
        if [[ "$_lk_found" = 0 || -z "$_lk_recorded" ]]; then
            _lk_problems+=("$_lk_link has no recorded target the marker's reader could supply, so it cannot be compared")
            continue
        fi
        _lk_actual="$(readlink "$REPO_ROOT/$_lk_link"; printf .)"
        _lk_actual="${_lk_actual%.}"
        _lk_actual="${_lk_actual%$'\n'}"
        if [[ "$_lk_actual" != "$_lk_recorded" ]]; then
            _lk_problems+=("$_lk_link points at $_lk_actual, not its recorded target $_lk_recorded")
        fi
    done < <(_parse_metadata_json strings "$LINKED_METADATA" links)
    if (( _lk_nlinks == 0 )); then
        _lk_problems+=("the marker records no links, so nothing proves this consumer is linked to the host")
    fi
    if (( ${#_lk_problems[@]} > 0 )); then
        err "This is a linked consumer and its layout no longer matches this host's install. Nothing was written."
        for _lk_problem in "${_lk_problems[@]}"; do
            err "  - $_lk_problem"
        done
        err "Re-link it with: install.sh --link (or loom-daemon init --link)"
        exit 2
    fi
    note "linked: nothing to refresh (layout $_lk_layout via $_lk_host_dir)"
    exit 0
fi

# ---------- loom-tools / loom-daemon payload identity (#12939) ----------
#
# With both binaries present they must agree on the payload; two that disagree
# are a refusal, never a pick by PATH order or mtime. Older tools than the
# payload being installed refuse the same way. Fails open when an identity
# cannot be read (a binary with no `capabilities` verb).
if [[ -f "$(dirname "${BASH_SOURCE[0]}")/lib/locate-daemon-bin.sh" ]]; then
    # shellcheck source=/dev/null
    source "$(dirname "${BASH_SOURCE[0]}")/lib/locate-daemon-bin.sh"
    _pi_src=""
    [[ -f "$REPO_ROOT/loom-daemon/src/install_compat.rs" ]] && _pi_src="$REPO_ROOT"
    if loom_payload_identity_conflict "$REPO_ROOT" "$_pi_src"; then
        exit 1
    fi
fi

# ---------- refuse to run from a linked worktree (#4563) ----------
#
# The resolution above is the whole point of the refusal: from an issue/PR
# worktree it hands back the MAIN checkout, so every write below lands in main
# rather than in the worktree the caller is standing in. That is a
# worktree-isolation escape a Builder cannot see (nothing in its own `git
# status` changes) — it surfaces only as contamination of main.
#
# Detection is generic: compare this invocation's own worktree top against the
# resolved main-checkout root. No path pattern is hard-coded, so a repo that
# relocates its worktree root (worktree.root / lib/worktree-root.sh) is covered
# too. Both sides are normalized to physical absolute paths first, because
# `git rev-parse --git-common-dir` returns a RELATIVE path (e.g. "../../.git")
# from a subdirectory of the main checkout — a raw string compare there would
# refuse a perfectly legitimate run.
#
# #6106: entirely skipped when --output is given. Nothing below writes to
# REPO_ROOT in that mode (every destination resolves under the disposable
# staging worktree created below instead), so there is nothing left to
# refuse — the whole point of --output is to make the refusal unnecessary.

abs_path() {
    local p="$1"
    [[ -d "$p" ]] || { printf '%s' "$p"; return 0; }
    (cd "$p" 2>/dev/null && pwd -P) || printf '%s' "$p"
}

WORKTREE_TOP="$(git rev-parse --show-toplevel 2>/dev/null || true)"
# Use the invoking Git context when checking that consumer checkout. Other
# consumer worktrees, especially the independent --output staging checkout,
# must use their own index for history, status and the staging recipe.
consumer_checkout_git() {
    if [[ "$1" -ef "$WORKTREE_TOP" ]]; then
        git -C "$@"
    else
        checkout_git "$@"
    fi
}

if [[ -z "$OUTPUT_DIR" && -n "$WORKTREE_TOP" && "$(abs_path "$WORKTREE_TOP")" != "$(abs_path "$REPO_ROOT")" ]]; then
    if [[ "$ALLOW_WORKTREE" -eq 1 ]]; then
        warn "Running from a linked worktree ($WORKTREE_TOP) — writes target the MAIN checkout at $REPO_ROOT (--allow-worktree)."
    else
        err "Refusing to run: invoked from a linked git worktree."
        err "  this worktree : $WORKTREE_TOP"
        err "  would write to: $REPO_ROOT  (the MAIN checkout — NOT this worktree)"
        printf '\n' >&2
        err "The installed .loom/ surfaces are always resolved against the primary"
        err "worktree, so a resync from here silently modifies the main checkout and"
        err "contaminates it mid-sweep (#4563)."
        printf '\n' >&2
        err "That is unsafe to do 'the obvious way' whenever the fleet may be live (the"
        err "daemon dispatching sweeps in the main checkout) — which on a fleet host is"
        err "most of the time. The SAFE way to generate a complete resync on demand,"
        err "from here, right now, is --output (#6106):"
        err "  ./.loom/scripts/resync-installed.sh --output /tmp/loom-resync-staging"
        err "This stages the full resync in a disposable git worktree and never touches"
        err "the main checkout — see the OUTPUT-DIR STAGING MODE header comment in this"
        err "script for the mechanics, then commit/push from the staging directory."
        printf '\n' >&2
        err "Installed-copy propagation is otherwise the periodic resync commit's job:"
        err "commit your defaults/ change, get it merged, then run this from the main"
        err "checkout during a quiet window:"
        err "  cd $REPO_ROOT && ./.loom/scripts/resync-installed.sh"
        printf '\n' >&2
        err "If you genuinely intend to rewrite the MAIN checkout's installed copies from"
        err "here (a quiet window, no sweep in flight), re-run with --allow-worktree (or"
        err "LOOM_RESYNC_ALLOW_WORKTREE=1)."
        exit 1
    fi
fi

# ---------- output-dir staging worktree (#6106) ----------
#
# WRITE_ROOT is the root every destination path below resolves against — the
# PRIMARY checkout by default, or a disposable staging worktree when --output
# was given. REPO_ROOT itself is left untouched either way: it is still used
# to locate defaults/ (read-only) and to create the staging worktree.
#
# The staging worktree is a REAL, independent git checkout (`git worktree add
# --detach <dir> HEAD`), not a bare file copy — so once the sync below
# completes, <dir> is immediately a normal place to `git add`, `commit`, and
# `push` from. Creating it only registers a new entry under the PRIMARY
# checkout's `.git/worktrees/`; nothing in the primary checkout's own working
# tree is read, locked, or written by this step.
WRITE_ROOT="$REPO_ROOT"
STAGING_WORKTREE_CREATED=0
# #6138: set to 1 only at the two points that intentionally keep a completed
# staging worktree around for the operator (the N_FAILED partial-refresh exit
# and the final success exit). Everywhere else — including every early-exit
# failure path between worktree creation and those two points, plus any
# signal — the EXIT trap below removes it so a failed run never leaks a
# `.git/worktrees/` registration.
KEEP_STAGING_WORKTREE=0

remove_staging_worktree() {
    [[ "$STAGING_WORKTREE_CREATED" -eq 1 && -n "$OUTPUT_DIR" && "$KEEP_STAGING_WORKTREE" -eq 0 ]] || return 0
    checkout_git "$REPO_ROOT" worktree remove --force "$OUTPUT_DIR" >/dev/null 2>&1 \
        || rm -rf "$OUTPUT_DIR" 2>/dev/null
    STAGING_WORKTREE_CREATED=0
}

# #9550: which commit the staging worktree is based on.
#
# INVOKING_HEAD_SHA is HEAD in the checkout the OPERATOR is standing in, which
# is the documented place to run --output from (the #4563 restriction forbids
# writing to the primary checkout from a linked worktree, so --output is the
# sanctioned escape). It used to be based on the PRIMARY checkout's HEAD --
# so when the invoking feature branch already carried commits, the staged
# commit's parent was not on that branch: it could not be fast-forwarded in,
# had to be cherry-picked, and went dangling if the staging worktree was
# removed first. Defaulting to the invoking HEAD makes the common case
# fast-forwardable; --base <ref> stays available for "stage against something
# else on purpose", and then the cherry-pick hint is printed instead.
#
# Both sides resolve through the invoking worktree (a linked worktree shares
# one object database with the primary, so any ref resolvable there resolves
# here too). An unresolvable HEAD -- an unborn branch in a freshly `git init`ed
# checkout -- falls back to the primary's HEAD with a warning, which is exactly
# the pre-#9550 behaviour.
INVOKING_HEAD_SHA=""
STAGING_BASE_SHA=""
STAGING_BASE_DESC=""
if [[ -n "$OUTPUT_DIR" ]]; then
    INVOKING_HEAD_SHA="$(git -C "${WORKTREE_TOP:-$PWD}" rev-parse --verify --quiet HEAD 2>/dev/null || true)"
    if [[ -n "$BASE_REF" ]]; then
        STAGING_BASE_SHA="$(git -C "${WORKTREE_TOP:-$PWD}" rev-parse --verify --quiet "${BASE_REF}^{commit}" 2>/dev/null || true)"
        if [[ -z "$STAGING_BASE_SHA" ]]; then
            err "--base: not a commit in this repository: $BASE_REF"
            exit 1
        fi
        STAGING_BASE_DESC="--base $BASE_REF"
    elif [[ -n "$INVOKING_HEAD_SHA" ]]; then
        STAGING_BASE_SHA="$INVOKING_HEAD_SHA"
        STAGING_BASE_DESC="HEAD of the invoking checkout ${WORKTREE_TOP:-$PWD}"
    else
        STAGING_BASE_SHA="$(checkout_git "$REPO_ROOT" rev-parse --verify --quiet HEAD 2>/dev/null || true)"
        if [[ -z "$STAGING_BASE_SHA" ]]; then
            err "Could not resolve a commit to base the --output staging worktree on (no HEAD in ${WORKTREE_TOP:-$PWD} or $REPO_ROOT)."
            err "Pass one explicitly with --base <ref>."
            exit 1
        fi
        STAGING_BASE_DESC="HEAD of the primary checkout $REPO_ROOT (the invoking checkout has no resolvable HEAD)"
        warn "The invoking checkout has no resolvable HEAD — basing the staging worktree on the primary checkout's HEAD instead."
    fi
fi

if [[ -n "$OUTPUT_DIR" ]]; then
    if [[ -e "$OUTPUT_DIR" ]]; then
        err "--output directory already exists: $OUTPUT_DIR"
        err "Point --output at a path that does not yet exist (it becomes a fresh git worktree)."
        exit 1
    fi
    mkdir -p "$(dirname "$OUTPUT_DIR")" 2>/dev/null || true
    # The new checkout needs its own index even if the invoking consumer
    # uses GIT_INDEX_FILE. worktree add otherwise passes it to the checkout.
    if ! checkout_git "$REPO_ROOT" worktree add --detach -q "$OUTPUT_DIR" "$STAGING_BASE_SHA" >/dev/null 2>&1; then
        err "Failed to create the staging worktree at $OUTPUT_DIR"
        err "  (git -C $REPO_ROOT worktree add --detach $OUTPUT_DIR $STAGING_BASE_SHA)"
        exit 1
    fi
    STAGING_WORKTREE_CREATED=1
    WRITE_ROOT="$OUTPUT_DIR"
    info "Staging a complete resync in a disposable worktree — the primary checkout is untouched:"
    info "  $OUTPUT_DIR"
    info "  based on $STAGING_BASE_SHA ($STAGING_BASE_DESC)"
    # #6138: cover every exit path from this point forward (resolve_defaults
    # failure below, any later early exit, or a signal) until either the
    # dedicated cleanup_staged_tmp+remove_staging_worktree trap is installed
    # further down (which supersedes this one and keeps calling
    # remove_staging_worktree — it is a no-op once KEEP_STAGING_WORKTREE is
    # set or the worktree is already gone) or KEEP_STAGING_WORKTREE is set at
    # one of the two intentional-keep points.
    trap remove_staging_worktree EXIT
fi

# A fresh staging worktree can already contain files from a checkout hook.
# They belong to that checkout. In particular, expanding untracked directories
# must not turn those files into resync output just because their names match.
RESYNC_FOREIGN_INPUT_PATHS=()
if [[ -n "$OUTPUT_DIR" && "$DRY_RUN" -eq 0 ]]; then
    while IFS= read -r -d '' entry; do
        # Git never emits an empty status record. The producer sends one
        # on error because process substitution does not propagate its status.
        [[ -n "$entry" ]] || { err "Could not inventory the new staging worktree."; exit 1; }
        RESYNC_FOREIGN_INPUT_PATHS+=("${entry:3}")
    done < <(consumer_checkout_git "$WRITE_ROOT" status --porcelain=v1 --no-renames -z -uall || printf '\0')
fi

# ---------- resolve the defaults/ source tree ----------
#
# Mirrors the resolution order lib/repo-root.sh's find_loom_tools() used before
# epic #4081 Phase 4 (#4557) retired it with the Python package:
#   0. Explicit --source <dir> (#14677): the caller-named checkout — checked
#      FIRST and EXCLUSIVELY; an unusable one is a hard error naming the path,
#      never a fallthrough to the rungs below
#   1. Loom source repo (dogfood): $REPO_ROOT/defaults/
#   2. Recorded loom-source-path (target repo install)
#   3. install-metadata.json "loom_source"
#
# SOURCE_ROOT is the parent of DEFAULTS_DIR (always <root>/defaults) and is used
# to read the current loom_version (package.json) + loom_commit (git HEAD) for
# the metadata re-stamp.
#
# #5624: none of the current writers (install.sh, scripts/install-loom.sh,
# loom-daemon's write_install_metadata) put "loom_source" into
# install-metadata.json anymore — that field leaked the installing machine's
# absolute path (including username) into a committed file. Priority 3 below
# is therefore now a read-only compatibility path: it only helps a repo that
# already committed the field before this fix AND whose gitignored
# `.loom/loom-source-path` sidecar (priority 2) has since gone missing on the
# same machine. It cannot fire at all for a post-fix install. This is an
# accepted, intentional narrowing of the recovery path (Acceptance Criteria,
# #5624) — no replacement fallback is added.

# A candidate source root is only usable if it actually has SOMETHING to sync
# from — `-d "$root/defaults"` alone is not sufficient (#6780): a sidecar or
# metadata path can point at a directory that still exists (unlike the
# "vanished clone" case, which already fails loud below) but is stale, empty,
# or was never a real Loom checkout — e.g. a scratch clone whose contents were
# emptied without removing the directory itself, or an unrelated directory
# that merely happens to contain an empty `defaults/`. Requiring a populated
# `defaults/hooks` or `defaults/scripts` mirrors the dogfood rung's own check
# immediately below and closes the gap that let resolve_defaults() "succeed"
# against a source tree with nothing under it — which then made the sync walk
# below iterate zero files and report "already in sync", a false "current"
# verdict rather than the loud, honest failure an unresolvable source should
# produce.
is_usable_defaults_root() {
    local root="$1"
    [[ -n "$root" && ( -d "$root/defaults/hooks" || -d "$root/defaults/scripts" ) ]]
}

SOURCE_ROOT=""
resolve_defaults() {
    # #14677: an explicit --source is the FIRST rung and, when given, the ONLY
    # one: the caller named exactly where the defaults/ tree lives, so an
    # unusable value is a loud refusal (rc 2, turned into the named-path error
    # at the call site) — never a fallthrough to the dogfood/sidecar/metadata
    # rungs or the daemon-payload fallback, which would silently sync the
    # consumer from somewhere the caller did not point at.
    if [[ -n "$SOURCE_OVERRIDE" ]]; then
        if is_usable_defaults_root "$SOURCE_OVERRIDE"; then
            SOURCE_ROOT="$SOURCE_OVERRIDE"
            return 0
        fi
        return 2
    fi
    if is_usable_defaults_root "$REPO_ROOT"; then
        SOURCE_ROOT="$REPO_ROOT"
        return 0
    fi
    if [[ -f "$REPO_ROOT/.loom/loom-source-path" ]]; then
        local src
        src="$(cat "$REPO_ROOT/.loom/loom-source-path" 2>/dev/null || true)"
        if is_usable_defaults_root "$src"; then
            SOURCE_ROOT="$src"
            return 0
        fi
    fi
    if [[ -f "$REPO_ROOT/.loom/install-metadata.json" ]]; then
        local src
        src="$(sed -n 's/.*"loom_source" *: *"\(.*\)".*/\1/p' "$REPO_ROOT/.loom/install-metadata.json" 2>/dev/null | head -1)"
        if is_usable_defaults_root "$src"; then
            SOURCE_ROOT="$src"
            return 0
        fi
    fi
    return 1
}

# requires-daemon: resync-payload optional   #8961 no source tree: resync from the daemon's embedded payload; an absent/older binary (no such verb) or a refusal (exit 1) keeps the failure below.
resolve_defaults
_RD_RC=$?
if [[ "$_RD_RC" -eq 2 ]]; then
    err "--source is not a usable Loom source checkout: $SOURCE_OVERRIDE"
    err "A usable source root carries a populated defaults/hooks or defaults/scripts directory (#6780)."
    err "Point --source at a clone of the Loom source repo, or drop --source to use the automatic resolution order."
    exit 1
fi
if [[ "$_RD_RC" -ne 0 ]]; then
    _rp="${LOOM_DAEMON_BIN:-$(command -v loom-daemon || echo "${LOOM_DAEMON_BIN_DIR:-$HOME/.local/bin}/loom-daemon")}"; _rpa=(--workspace "$REPO_ROOT"); [[ "$DRY_RUN" -eq 1 ]] && _rpa+=(--dry-run); _rpw="found no loom-daemon that has it (looked at $_rp: missing or too old)"; _rpfix=" Install or update loom-daemon, or set .loom/loom-source-path to a local clone of the Loom source repo."
    if [[ -z "$OUTPUT_DIR" ]] && "$_rp" resync-payload --help >/dev/null 2>&1; then "$_rp" resync-payload "${_rpa[@]}"; _rprc=$?; [[ "$_rprc" -eq 1 ]] || exit "$_rprc"; _rpw="$_rp refused or failed (see above; it also exits 1 when it applied everything but could not refresh a labels block with malformed markers)"; _rpfix=" Its own output above names the cause and the fix."; fi
    err "Could not locate a defaults/ source tree to sync from: no \$REPO_ROOT/defaults, no usable path in the gitignored .loom/loom-source-path sidecar (missing on a fresh clone), no loom_source in .loom/install-metadata.json."
    err "From a linked worktree in a consumer repo, name the source explicitly instead: --source <loom-checkout> (#14677)."
    err "Fallback \`loom-daemon resync-payload\` (the daemon's embedded payload, #8961): $_rpw.$_rpfix"; exit 1
fi
# Use one spelling for both roots, including when a caller supplies <dir>/.
# Git returns paths relative to SOURCE_ROOT and the skill walk re-roots them here.
SOURCE_ROOT="$(CDPATH='' cd -P -- "$SOURCE_ROOT" && pwd -P)" || exit 1
DEFAULTS_DIR="$SOURCE_ROOT/defaults"

# ---------- dogfood-repo detection (#8841) ----------
#
# DOGFOOD_WRITE_ROOT=1 means we are syncing the Loom SOURCE repo onto itself:
# the repo we were invoked in owns the defaults/ tree (rung 1 above — the only
# rung that resolves DEFAULTS_DIR inside REPO_ROOT), AND the tree we are writing
# to carries a defaults/ tree of its own. That covers both shapes:
#   - the plain self-resync, where WRITE_ROOT *is* REPO_ROOT;
#   - a #6106 --output staging worktree, which is a full `git worktree add`
#     checkout of this same repo and therefore has its own defaults/ copy.
# This is what scripts/install-loom.sh's dogfood branch (`TARGET_PATH ==
# LOOM_ROOT`, ~line 776) detects at initial-install time — the step that creates
# the `.loom/docs/*.md -> ../../defaults/docs/*.md` symlinks in the first place.
#
# In every CONSUMER repo defaults/ is resolved through the sidecar/metadata
# rungs above (or an explicit foreign --source, #14677 — same story: SOURCE_ROOT
# is then some other directory entirely), this stays 0,
# and the install stays what it has always been: real file copies, never
# symlinks. Nothing below may make a consumer's install depend on a path
# outside its own repository.
#
# The second condition is load-bearing, not belt-and-braces: --output mode
# resolves DEFAULTS_DIR against the PRIMARY checkout while writing into the
# staging worktree, so a link computed naively from SOURCE_ROOT would escape the
# staged tree entirely (`../../../../elsewhere/loom/defaults/...`) and get
# committed — exactly what check-docs-defaults-parity.sh's escaping-link check
# rejects. sync_one() therefore links to the WRITE_ROOT-local counterpart of the
# source file, and only after proving it exists and is byte-identical.
DOGFOOD_WRITE_ROOT=0
if [[ "$(abs_path "$SOURCE_ROOT")" == "$(abs_path "$REPO_ROOT")" ]] \
   && is_usable_defaults_root "$WRITE_ROOT"; then
    DOGFOOD_WRITE_ROOT=1
fi

# write_root_counterpart <src>
#   $src re-rooted from the source checkout onto WRITE_ROOT — e.g.
#   <primary>/defaults/docs/x.md -> <write-root>/defaults/docs/x.md. Prints
#   nothing unless the result is an existing file whose bytes match $src, so a
#   caller can treat an empty result as "no local counterpart to link to".
#   Identity (same path in, same path out) in the plain self-resync case, where
#   WRITE_ROOT and SOURCE_ROOT are the same directory.
write_root_counterpart() {
    local src="$1" src_abs source_abs write_abs rel candidate
    src_abs="$(abs_file_path "$src")"
    source_abs="$(abs_path "$SOURCE_ROOT")"
    write_abs="$(abs_path "$WRITE_ROOT")"
    [[ "$src_abs" == "$source_abs/"* ]] || return 0
    rel="${src_abs#"$source_abs/"}"
    [[ -n "$rel" ]] || return 0
    candidate="${write_abs%/}/$rel"
    [[ -f "$candidate" ]] || return 0
    cmp -s "$src" "$candidate" 2>/dev/null || return 0
    printf '%s' "$candidate"
}

# physical_dir_path <dir>
#   $dir as a physical (symlink-resolved, `..`-free) absolute path, EVEN WHEN
#   $dir does not exist yet: walk up to the deepest existing ancestor, resolve
#   that with `pwd -P`, then re-append the not-yet-created tail. Prints nothing
#   if not even `/` is reachable.
#
#   Plain abs_path() cannot do this — it `cd`s into its argument and falls back
#   to the raw string when that fails, so a destination whose parent directory
#   is itself brand new (a new `defaults/docs/<sub>/` subtree) would come back
#   un-normalised, with any `..` left in place. The `../`-counting in
#   relative_link_target() below needs a genuinely `..`-free physical path to be
#   exact, because the kernel resolves `..` against REAL directories.
physical_dir_path() {
    local dir="$1" tail="" resolved
    while [[ "$dir" != "/" && "$dir" != "." && ! -d "$dir" ]]; do
        tail="$(basename "$dir")${tail:+/$tail}"
        dir="$(dirname "$dir")"
    done
    [[ -d "$dir" ]] || return 0
    resolved="$(cd "$dir" 2>/dev/null && pwd -P)" || return 0
    [[ -n "$resolved" ]] || return 0
    printf '%s%s' "${resolved%/}" "${tail:+/$tail}"
}

# relative_link_target <src> <dst>
#   The shortest `../`-prefixed path that, resolved from $dst's own directory,
#   names $src — e.g. src=<root>/defaults/docs/x.md, dst=<root>/.loom/docs/x.md
#   yields "../../defaults/docs/x.md", exactly the spelling every existing
#   .loom/docs/ symlink (and scripts/check-docs-defaults-parity.sh's own fix
#   hint, #7752) uses. Prints nothing when $src is not a readable file, when
#   either path cannot be made physical+absolute, or when the two share no
#   common ancestor — so a caller can treat an empty result as "not safely
#   linkable" and fall through to a plain copy.
#
#   The caller must still verify the link it creates actually resolves to $src
#   (sync_one does, and unlinks + copies if it does not) — nothing here touches
#   the filesystem, which is what keeps --dry-run a true no-op.
relative_link_target() {
    local src="$1" dst="$2" src_abs dst_dir_abs up rest target
    src_abs="$(abs_file_path "$src")"
    dst_dir_abs="$(physical_dir_path "$(dirname "$dst")")"
    [[ "$src_abs" == /* && "$dst_dir_abs" == /* ]] || return 0
    # A `..` surviving in either path would make the `../` count below wrong.
    [[ "$src_abs" != */../* && "$src_abs" != */.. ]] || return 0
    [[ "$dst_dir_abs" != */../* && "$dst_dir_abs" != */.. ]] || return 0

    # Walk up from $dst's directory until it is a prefix of $src, counting the
    # levels climbed. String-prefix comparison on "$dir/" is exact here: both
    # sides are physical, `..`-free absolute paths.
    local dir="$dst_dir_abs"
    up=""
    while [[ "$dir" != "/" && "$src_abs" != "$dir/"* ]]; do
        dir="$(dirname "$dir")"
        up="../$up"
    done
    [[ "$src_abs" == "$dir/"* ]] || return 0
    rest="${src_abs#"$dir/"}"
    target="$up$rest"
    [[ -n "$target" && "$target" != /* ]] || return 0
    printf '%s' "$target"
}

# ---------- pre-resync shell-syntax gate (#6162 AC2) ----------------------
#
# #6162: an abandoned `git stash pop` conflict left live conflict markers in
# defaults/scripts/spawn-claude.sh in the primary checkout. Nothing validated
# that a source file about to be copied actually PARSES, so a resync would
# have shipped that non-parsing script into every consumer repo's installed
# .loom/scripts/. This runs check-shell-syntax.sh (#6162 AC1) against the
# SOURCE tree (defaults/hooks, defaults/scripts) — the exact files the two
# walks below are about to read — BEFORE any sync_one call and before the
# crash-detection marker is written, so a syntax failure aborts with nothing
# touched, not even a partial write. Scope is intentionally the whole
# defaults/hooks and defaults/scripts trees (recursive), a superset of what
# the hooks walk actually copies (top-level *.sh only) — catching a broken
# script anywhere under either tree is strictly safer than matching the copy
# walk's scope exactly, and matches the issue's "bash -n every installed
# shell surface" framing. A missing check-shell-syntax.sh (e.g. an
# unusually old defaults/ tree) degrades to a warning, never a silent skip,
# and never blocks the sync — the gate can only get MORE strict over time.
SYNTAX_CHECK_SCRIPT="$DEFAULTS_DIR/scripts/check-shell-syntax.sh"
if [[ -x "$SYNTAX_CHECK_SCRIPT" ]]; then
    syntax_check_dirs=()
    [[ -d "$DEFAULTS_DIR/hooks" ]] && syntax_check_dirs+=(--dir "$DEFAULTS_DIR/hooks")
    [[ -d "$DEFAULTS_DIR/scripts" ]] && syntax_check_dirs+=(--dir "$DEFAULTS_DIR/scripts")
    if [[ "${#syntax_check_dirs[@]}" -gt 0 ]]; then
        if ! syntax_check_out="$("$SYNTAX_CHECK_SCRIPT" --quiet "${syntax_check_dirs[@]}" 2>&1)"; then
            err "Refusing to resync: one or more source shell scripts do not parse (bash -n)."
            printf '%s\n' "$syntax_check_out" >&2
            err "Fix the offending file(s) under $DEFAULTS_DIR before re-running this script — nothing was copied."
            exit 1
        fi
    fi
else
    warn "check-shell-syntax.sh not found at $SYNTAX_CHECK_SCRIPT — skipping the pre-resync shell-syntax gate (#6162)."
fi

# ---------- pre-resync conflict-marker gate (#6499) -----------------------
#
# The gate above proves shell sources PARSE, but it can only speak for `*.sh`
# — `bash -n` has nothing to say about a doc, a role prompt, or a runtime
# `*.json`. #6499 is the same corruption shape (an abandoned `git stash pop`
# leaving live `<<<<<<<` / `=======` / `>>>>>>>` markers) landing in a
# non-shell file, where it stayed invisible until a daemon boot failed to
# parse it and silently fell back to built-in defaults. Every root this
# script copies is in scope: a marker-corrupted role prompt or runtime
# descriptor would be replicated into every consumer's `.loom/` exactly as
# #6162's non-parsing spawn script would have been. Same failure posture as
# the gate above: refuse before any write, and degrade to a warning (never a
# silent skip) if the checker is missing from an older defaults/ tree.
MARKER_CHECK_SCRIPT="$DEFAULTS_DIR/scripts/check-conflict-markers.sh"
if [[ -x "$MARKER_CHECK_SCRIPT" ]]; then
    marker_check_dirs=()
    for _marker_root in hooks scripts docs roles runtimes bin .claude; do
        [[ -d "$DEFAULTS_DIR/$_marker_root" ]] && marker_check_dirs+=(--dir "$DEFAULTS_DIR/$_marker_root")
    done
    if [[ "${#marker_check_dirs[@]}" -gt 0 ]]; then
        if ! marker_check_out="$("$MARKER_CHECK_SCRIPT" --quiet "${marker_check_dirs[@]}" 2>&1)"; then
            err "Refusing to resync: one or more source files carry live git conflict markers."
            printf '%s\n' "$marker_check_out" >&2
            err "Resolve the conflict(s) under $DEFAULTS_DIR before re-running this script — nothing was copied."
            exit 1
        fi
    fi
else
    warn "check-conflict-markers.sh not found at $MARKER_CHECK_SCRIPT — skipping the pre-resync conflict-marker gate (#6499)."
fi

# Current source version (from the resolved SOURCE_ROOT's package.json). Used
# by restamp_metadata() and resync_workspace_stub_version() below AND by the
# #5980 crash-detection marker, so it is defined here — as soon as
# SOURCE_ROOT is known — rather than down by its other callers.
read_source_version() {
    local pj="$SOURCE_ROOT/package.json" v
    [[ -f "$pj" ]] || { echo "unknown"; return 0; }
    v="$(sed -n 's/.*"version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$pj" | head -1)"
    [[ -n "$v" ]] && echo "$v" || echo "unknown"
}

INSTALLED_HOOKS="$WRITE_ROOT/.loom/hooks"
INSTALLED_SCRIPTS="$WRITE_ROOT/.loom/scripts"

# ---------- local-override ignore list ----------

# Set when the forge label-drift check did not actually run (#7745).
# _SKIPPED is benign (forge unreachable); _BROKEN means the checker itself
# failed and is carried into the exit status so a caller can tell.
LABEL_CHECK_SKIPPED=0
LABEL_CHECK_BROKEN=0

# Set when a hook wired in .claude/settings.json is missing or not executable
# (#7761). Carried into the summary line and the exit status for the same
# reason LABEL_CHECK_BROKEN is: a surface sync that leaves the guard hooks
# unrunnable is not a clean bill of health, even though the sync itself worked.
GUARD_CHECK_BROKEN=0

# The ownership marker every `loom-daemon generate-agent-skills`-produced
# SKILL.md carries (issue #8673) — see resync_agent_skills() below. Kept as a
# literal here rather than sourced from the Rust `agent_skills::MARKER`
# constant: this script must run on a bare checkout with no built binary.
AGENT_SKILL_MARKER="<!-- loom-managed-skill -->"

IGNORE_FILE="$WRITE_ROOT/.loom/resync-ignore"

# #6515: every distinct "$rel" ever checked against is_ignored (the "did you
# mean" candidate pool for report_dead_pins below), and every pin LINE that
# matched at least one of them this run (keyed by the trimmed, comment-
# stripped line — same string report_dead_pins re-derives when it walks
# IGNORE_FILE a second time at the end).
# Indexed arrays, NOT `declare -A` (#7749). Bash 3.2 -- the stock macOS
# /bin/bash that `#!/usr/bin/env bash` resolves to -- has no associative
# arrays, and this script is `set -uo pipefail` with no `-e`, so the two
# `declare -A` calls this replaces failed with "invalid option", execution
# continued, and every string-subscripted write below silently degraded.
# Result: dead-pin reporting was wrong on every macOS resync while the run
# still exited 0.
#
# Both of these are pure SETS -- keys only, value always 1 -- so an indexed
# array plus a linear membership test is exactly equivalent. Appends are
# unconditional (O(1)); the only scans are in report_dead_pins, which runs
# once at the end over the handful of lines in .loom/resync-ignore.
SEEN_RELS=()
PIN_HIT=()

# `${arr[@]+"${arr[@]}"}` rather than a bare `"${arr[@]}"`: under `set -u`,
# bash 3.2 treats an EMPTY indexed array's "${arr[@]}" as an unbound variable
# and aborts. Fixed upstream in bash 4.4, so the bare form works everywhere
# except the interpreter this fix exists for.
_pin_was_hit() {
    local needle="$1" e
    for e in ${PIN_HIT[@]+"${PIN_HIT[@]}"}; do
        [[ "$e" == "$needle" ]] && return 0
    done
    return 1
}

is_ignored() {
    # $1 = relative path like "hooks/foo.sh", "roles/bar.md", "bin/loom", etc.
    [[ -f "$IGNORE_FILE" ]] || return 1
    # A tree walk may use a report label such as agents-skills/foo instead
    # of its installed path. Keep the latter for the staging decision.
    local rel="$1" installed="${2:-$1}" line normalized
    SEEN_RELS+=("$rel")
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%%#*}"                       # strip trailing comment
        line="${line#"${line%%[![:space:]]*}"}"  # ltrim
        line="${line%"${line##*[![:space:]]}"}"   # rtrim
        [[ -z "$line" ]] && continue
        # #6515: also accept the natural repo-relative spelling. This
        # function's "$rel" arguments are already ".loom/"-relative (e.g.
        # "scripts/foo.sh"), but a pin written the way a human would
        # naturally type it — repo-relative, e.g. ".loom/scripts/foo.sh" or
        # "./.loom/scripts/foo.sh" — never matched that exact-equality check
        # and was therefore a silent, permanent no-op. Strip one leading
        # "./" and then one leading ".loom/" from the pin and retry; this is
        # purely additive (the exact match still applies) so it
        # cannot change the outcome for any pin that already worked, e.g. the
        # ".loom/CLAUDE.md" and ".loom/biome.jsonc" pins whose "$rel" values
        # already carry that same ".loom/" prefix verbatim.
        #
        # The retry requires the normalized form to still contain a "/".
        # Every surface this normalization is meant for is nested
        # (hooks/scripts/roles/docs/bin/commands), but a few call sites
        # compare against a bare top-level rel with no directory component
        # at all, e.g. "package.json" (the root workspace stub, #4285).
        # Without this guard, a pin of ".loom/package.json" would strip down
        # to "package.json" and silently start matching that unrelated root
        # file — the same class of silent misfire this PR exists to
        # eliminate, just reintroduced by the normalization itself (caught
        # in review: a sibling PR adds an analogous bare "CLAUDE.md" rel for
        # the root guide, which would collide with a ".loom/CLAUDE.md" pin
        # the same way). Requiring a "/" in the normalized form keeps every
        # real nested-path case working (e.g. "hooks/foo.sh") while
        # refusing to collapse onto a bare top-level identifier.
        normalized="${line#./}"
        normalized="${normalized#.loom/}"
        if [[ "$line" == "$rel" || ( -n "${2:-}" && "${line#./}" == "$installed" ) \
            || ( "$normalized" != "$line" && "$normalized" == */* && "$normalized" == "$rel" ) ]]; then
            PIN_HIT+=("$line")
            RESYNC_FOREIGN_INPUT_PATHS+=("$installed")
            return 0
        fi
    done < "$IGNORE_FILE"
    return 1
}

# ---------- repo-owned pins (#17777) ----------
#
# The walk only visits files the Loom source ships, so a pin on a repo-owned
# file upstream never ships can never be hit: "not hit" alone does not make a
# pin dead. Such a pin is the documented way to declare a file the repo's
# (defaults/docs/repo-owned-files.md), so report_dead_pins() below tells it
# apart from a typo by asking whether the path it names is present in the
# repo AND absent from the source.

# pin_installed_path <pin line>
#   The repo-relative path a `.loom/resync-ignore` entry names on disk: the
#   inverse of the two spellings is_ignored() accepts (#6515). A repo-relative
#   entry names its path as written; a report label resolves through its
#   surface's install location, the same map resync_pin.rs keeps. Prints
#   nothing for an entry no call site compares against (a bare top-level name
#   such as package.json is checked whenever its file exists, so an unmatched
#   pin there means the file is absent).
pin_installed_path() {
    local line="${1#./}"
    case "$line" in
        hooks/*|scripts/*|roles/*|docs/*|runtimes/*|bin/*) printf '.loom/%s' "$line" ;;
        commands/loom/*|agents/*)                          printf '.claude/%s' "$line" ;;
        agents-skills/*)                                   printf '.agents/skills/%s' "${line#agents-skills/}" ;;
        .loom/*|.claude/*|.github/*|.agents/*)             printf '%s' "$line" ;;
    esac
    return 0
}

# installed_path_is_shipped <repo-relative installed path>
#   True when the Loom source ships a file at that installed path: the copy
#   walk's own inventory for a walked surface (#17592), the shipped skill set
#   for .agents/skills/, and the defaults/ counterpart for a single-file
#   surface (two install under a different name than they ship under). An
#   unloaded skill inventory (no source skills/, or a linked destination)
#   counts as shipped, so an unchecked pin keeps its warning.
installed_path_is_shipped() {
    local p="$1"
    if loom_source_installed_origin "$p"; then
        loom_source_ships "$p"
        return
    fi
    case "$p" in
        .agents/skills/?*)  [[ -z "$AGENT_SKILL_SOURCE_MODE" ]] || agent_skill_is_shipped "${p#.agents/skills/}" ;;
        .loom/README.md)    [[ -e "$DEFAULTS_DIR/.loom-README.md" ]] ;;
        .loom/pricing.json) [[ -e "$DEFAULTS_DIR/pricing.json" ]] ;;
        *)                  [[ -e "$DEFAULTS_DIR/$p" ]] ;;
    esac
}

# pin_file_present <repo-relative installed path>
#   True when the path exists in the destination tree. Under --output the
#   destination is a staging worktree checked out from a commit, so an
#   untracked repo-owned file is only in the invoking or primary checkout
#   (the same reference roots migrate_repo_owned_to_project() consults).
pin_file_present() {
    local p="$1"
    [[ -e "$WRITE_ROOT/$p" || -L "$WRITE_ROOT/$p" ]] && return 0
    [[ "$WRITE_ROOT" != "$REPO_ROOT" ]] || return 1
    [[ -e "$REPO_ROOT/$p" || -L "$REPO_ROOT/$p" ]] && return 0
    [[ -n "$WORKTREE_TOP" && "$WORKTREE_TOP" != "$REPO_ROOT" && "$WORKTREE_TOP" != "$WRITE_ROOT" ]] || return 1
    [[ -e "$WORKTREE_TOP/$p" || -L "$WORKTREE_TOP/$p" ]]
}

# #6515: warn loudly, once per run, for every `.loom/resync-ignore` entry
# that matched nothing this run — either a typo or a pin for a file upstream
# has since retired. Either way the pin is doing nothing, and previously that
# was silent forever: the pin *looks* installed and does nothing. Must run
# AFTER the full walk (every is_ignored call site has already populated
# SEEN_RELS/PIN_HIT by then).
#
# #17777: a pin naming a present file the source does not ship is skipped
# first, with a note in its own terms — it was never walked, so it cannot
# have been matched, and warning would invite deleting a pin that is doing
# its documented job.
report_dead_pins() {
    [[ -f "$IGNORE_FILE" ]] || return 0
    local line base rel closest="" installed
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%%#*}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" ]] && continue
        _pin_was_hit "$line" && continue

        installed="$(pin_installed_path "$line")"
        if [[ -n "$installed" ]] && ! installed_path_is_shipped "$installed" && pin_file_present "$installed"; then
            note "${BLUE}[resync] pin protects a repo-owned file: '${line}' (present here, not shipped by the Loom source, so never walked)${NC}"
            continue
        fi

        # "did you mean" hint: the walked "$rel" (if any) sharing this pin's
        # basename — cheap and good enough to catch the common cases (a
        # path-form mismatch fix 1 above didn't cover, or a one-directory
        # typo) without pulling in a real fuzzy-match dependency.
        base="${line##*/}"
        closest=""
        for rel in ${SEEN_RELS[@]+"${SEEN_RELS[@]}"}; do
            if [[ "${rel##*/}" == "$base" ]]; then
                closest="$rel"
                break
            fi
        done

        if [[ -n "$closest" ]]; then
            printf '%b\n' "${YELLOW}${BOLD}[resync] pin had no effect: '${line}' (did you mean '${closest}'?)${NC}"
        else
            printf '%b\n' "${YELLOW}${BOLD}[resync] pin had no effect: '${line}' (no file matched this run — typo, or retired upstream?)${NC}"
        fi
    done < "$IGNORE_FILE"
}

# ---------- Loom-internal ownership boundary (#3464) ----------
#
# defaults/.loom-internal.list names defaults-relative paths the installer MUST
# NOT copy into a consumer repo (e.g. Loom-internal /loom:* skills). Resync must
# honor the same boundary or it would resurrect an internal file into a consumer
# on the next run. Same declarative list + exact-match semantics manifest.sh and
# the Rust installer consume.
INTERNAL_LIST="$DEFAULTS_DIR/.loom-internal.list"
is_loom_internal() {
    # $1 = defaults-relative path like ".claude/commands/loom/imagine.md"
    [[ -f "$INTERNAL_LIST" ]] || return 1
    local rel="$1" line
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%%#*}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" ]] && continue
        [[ "$line" == "$rel" ]] && return 0
    done < "$INTERNAL_LIST"
    return 1
}

# ---------- counters ----------

N_UPDATED=0
N_UNCHANGED=0
N_SKIPPED=0
# #5981: retired payload files removed this run (see remove_retired_files()),
# plus stale install-metadata.json manifest entries pruned this run
# (#14012, prune_stale_manifest_entries()) -- both count as changes for
# restamp_metadata()'s #11680 no-op logic.
N_REMOVED=0
# #15478: destinations a retirement pass reported `would remove` in this run,
# in install-metadata.json's spelling (relative to $WRITE_ROOT). Written only
# under --dry-run; read by _removal_planned_this_run().
PLANNED_REMOVAL_PATHS=()
# #15519: the repo-relative paths remove_retired_files() actually deleted
# this run. A tracked file the run retires has no defaults/ counterpart, so
# collect_resync_dirt() cannot tell its deletion from a stray it must never
# commit (#6613) by looking at defaults/ alone -- it asks this list instead.
RESYNC_REMOVED_PATHS=()
# #16396: the repo-relative paths migrate_repo_owned_to_project() wrote this
# run -- both halves of each move, the `.loom-project/<dir>/<file>` it created
# and the `.loom/<dir>/<file>` it emptied. `.loom-project/` is NOT a resync
# surface (the repo owns it), so collect_resync_dirt() would class the new
# file as foreign dirt and print the do-not-widen warning instead of a recipe
# that stages the move; and the emptied legacy path, having no defaults/
# counterpart, would be taken for a retirement and left out. It asks this list
# for both, so exactly this run's moves are staged and nothing else under
# `.loom-project/` ever is.
RESYNC_MIGRATED_PATHS=()
# #4669: files that could not be staged/renamed into place. A non-empty list
# means the refresh is PARTIAL and must be reported as such (exit 1), never
# swallowed into a "success" summary.
N_FAILED=0
FAILED_RELS=()

record_failure() {
    N_FAILED=$((N_FAILED + 1))
    FAILED_RELS+=("$1")
}

# #7864: files whose update was withheld by the local-divergence protection
# below (never overwritten, not a copy/rename error like N_FAILED). A
# non-empty list also makes the refresh PARTIAL and exits non-zero, exactly
# like N_FAILED, but is reported separately so the remedy ("review the diff,
# then --force") is not confused with a filesystem-level failure.
N_BLOCKED=0
BLOCKED_RELS=()

record_blocked() {
    N_BLOCKED=$((N_BLOCKED + 1))
    BLOCKED_RELS+=("$1")
}

# ---------- local-divergence protection (#7864) ----------
#
# sync_one() used to overwrite an installed file unconditionally whenever it
# differed from defaults/, with no diff review and no way to tell "upstream
# moved forward" from "upstream's defaults/ has not caught up with a fix that
# landed directly on the INSTALLED copy". A resync in that second state
# silently reverted two merged, tested guard-hook fixes this way at
# `2AMLogic/sky130-modexp` (its #98, #100) — see that repo's PR #117 for the
# incident this protects against.
#
# The gate only fires when BOTH are true:
#   1. the update would REMOVE at least one non-blank line that exists in the
#      installed copy but not in the new source — a pure-addition update
#      (nothing removed) is the overwhelmingly common shape of a routine
#      upstream improvement and is never gated; and
#   2. the installed file's own git history shows its most recent change was
#      NOT a routine install/resync commit. Recognize the current installer
#      subject (with optional "[skip ci]"), legacy install and resync subjects.
#      Any other last touch means the installed content has diverged
#      since the last time Loom's own tooling touched it, exactly the
#      #98/#100 shape. A file whose last touch WAS one of those (or that has
#      no git history at all — nothing to protect) is never gated, regardless
#      of how much content changes: that is ordinary upstream evolution, and
#      gating it would defeat the automation this script exists for.
#
# This intentionally does not require a diff-free match to some remembered
# "last synced" state (no such provenance is tracked anywhere today) — it
# only asks "would this specific write destroy content that was NOT put there
# by Loom's own install/resync tooling", which is exactly the condition the
# incident hinged on.
#
# #8098: the legacy `chore: install Loom v[0-9]` alternative below is anchored
# with the same "optional squash suffix, then end of subject" ending
# (`[^[:space:]]*( \(#[0-9]+\))?$`) as its two siblings. It used to be a bare,
# unanchored prefix match, so a commit subject that merely STARTED with
# "chore: install Loom v" but then said something else entirely — e.g.
# "chore: install Loom v1 and also revert the guard fix" — was misclassified
# as routine install/resync lineage (ROUTINE, silently overwritten) instead of
# a diverged local commit (DIVERGED, protected). Low practical risk (the
# legacy subject is not produced by any current installer path — see
# `chore(loom): Install Loom ... orchestration framework` below for that), but
# a real anchoring bug: an installed file's genuinely-last commit is normally
# provided verbatim by `git log`, not hand-typed, but nothing prevented a
# hand-amended or hand-rebased subject from taking this exact shape.
RESYNC_COMMIT_SUBJECT_RE='^(chore: install Loom v[0-9][^[:space:]]*( \(#[0-9]+\))?$|chore: resync installed Loom surfaces( \(#[0-9]+\))?$|(\[skip ci\] )?chore\(loom\): Install Loom [^[:space:]]+ orchestration framework( \(#[0-9]+\))?$|chore\(loom\): resync installed Loom to v[0-9]+\.[0-9]+\.[0-9]+( \(#[0-9]+\))?$)'

# removed_line_count <src> <dst>
#   Count of non-blank lines present in dst but ABSENT from src (a line-SET
#   difference, not a positional diff — a merely reordered or re-indented
#   line is not "removed"). Deliberately coarse: this is a cheap tripwire for
#   "content unique to the installed copy would vanish", not a full diff.
#
#   LC_ALL=C on the `comm` itself is load-bearing, not decoration (#8165):
#   GNU comm validates that its inputs are sorted *in the current locale's
#   collation*, and both inputs here are sorted under LC_ALL=C. Left in the
#   ambient locale, comm re-reads a C-sorted stream under (say) en_US.UTF-8
#   collation, declares it "not in sorted order", and then emits a garbage
#   line set -- over-counting (a spurious BLOCK on a pure-addition update,
#   recoverable only with --force) or under-counting (a silent fail-open
#   back to the pre-#7864 revert-the-local-fix behaviour), depending on the
#   content. Pinning the comparison to the same collation its inputs were
#   sorted in makes the count locale-invariant.
removed_line_count() {
    local src="$1" dst="$2"
    LC_ALL=C comm -23 \
        <(grep -v '^[[:space:]]*$' "$dst" 2>/dev/null | LC_ALL=C sort -u) \
        <(grep -v '^[[:space:]]*$' "$src" 2>/dev/null | LC_ALL=C sort -u) \
        2>/dev/null | wc -l | tr -d '[:space:]'
}

# ---------- content-based lineage proof (#8676) ----------
#
# The subject heuristic above answers "who last TOUCHED this file", which is
# only a proxy for the question that actually matters: "is this installed
# content something Loom's own tooling put here, or a local fix?". The proxy
# is wrong for every file that has not been touched since the repo's ORIGINAL
# install, because that install's commit subject is whatever the installing
# human typed. Real fleet examples, none of which match any alternative above:
#
#     tooling: install Repo Skills and Loom into the map repo
#     Upgrade Loom to 0.18.0 (resync installed surfaces + role prompts)
#     Install Loom orchestration (quick install from 2AMLogic/loom@cd4ab46e)
#
# So the first time upstream EDITED such a file, the old upstream text being
# replaced was read as "lines unique to the installed copy" and the update was
# blocked as a phantom local fix. #8676's incident: commit 25fbc1bb3 renamed
# the jq variable `end` to `range_end` in scripts/archive-transcripts.sh for jq
# 1.6 compatibility, and every repo on an older install reported that legitimate
# fix blocked, each needing a hand-run --force. (Named without the `--arg` flag
# prefix on purpose: test-jq-reserved-word-args.sh is a repo-wide `git grep` for
# that literal shape in `*.sh` and cannot tell a comment from a live binding.)
#
# Decide by CONTENT first. If the installed file is byte-identical to its
# source counterpart as that stood at the version this repo currently has
# installed, then every byte of it came from a known upstream release and
# there is no local fix to protect — whatever the last commit's subject says.
# The installed version comes from .loom/install-metadata.json (loom_commit,
# re-stamped by restamp_metadata() on every resync that changed something, else a
# v<loom_version> tag) resolved in SOURCE_ROOT, the source checkout
# resolve_defaults() already located.
#
# That exact-version comparison alone is not enough, because the RECORDED
# version drifts ahead of the installed bytes: restamp_metadata() rewrites
# loom_commit to the source HEAD on every non-dry run that updated any other
# surface (#11680 skips only the runs that changed nothing) and runs BEFORE the
# blocked-file exit, so the very run that blocks a file also records a version
# whose content that file no longer matches. So the content proof accepts any
# revision of that path reachable from the recorded version, not just the
# recorded one — see dst_matches_any_ancestor_of_lineage_ref() below.
#
# This is strictly a NARROWING of the gate: it can only ever turn a BLOCK into
# an update, never the reverse, and only on positive proof of pure upstream
# lineage. Anything that makes the proof unobtainable — SOURCE_ROOT is not a
# git checkout (tarball / vendored source), the recorded commit is absent from
# it (never fetched, GC'd, shallow clone), no matching tag, missing or
# "unknown" metadata, an unresolvable source path — falls straight through to
# the subject heuristic and behaves exactly as it did before #8676. None of
# Loom's installers clone shallowly today (`scripts/install-loom.sh` and
# `install.sh` both do a full clone), so on a normal fleet host the recorded
# short sha resolves and this fallback is the exception rather than the rule.
#
# The one local edit this cannot tell from upstream content is a deliberate
# REVERT of an installed file to an older upstream revision of itself. That is
# accepted: #7864 protects hand-written fixes that upstream does not have, and
# resync's whole contract is to carry an installed surface forward to the
# current release, so pinning an older upstream revision through this guard was
# never the supported mechanism (.loom/resync-ignore is, and still
# short-circuits ahead of this gate entirely).
#
# Deliberately NOT paired with a widened RESYNC_COMMIT_SUBJECT_RE. Teaching the
# regex the hand-typed subjects above would mean matching free-form prose,
# which is the misclassification #8098 removed; worse, it points the wrong way
# — a subject like "Upgrade Loom to 0.18.0 (...)" that ALSO carried a hand fix
# would become "routine" and be silently overwritten, the exact #7864 failure.
# The one forward-looking half of that idea is already true: the only installer
# path that commits installed surfaces (scripts/install/create-pr.sh) emits
# `chore(loom): Install Loom <v> orchestration framework`, which the regex
# already matches. Historical hand-typed subjects are what this content check
# is for, and it handles them without weakening anything.

# Resolved at most once per run (the answer cannot change mid-run) — "" until
# INSTALLED_LINEAGE_RESOLVED flips to 1, and "" afterwards means unresolvable.
INSTALLED_LINEAGE_REF=""
INSTALLED_LINEAGE_RESOLVED=0

# read_install_metadata_field <field>
#   First non-empty string value of "<field>" in the installed metadata,
#   preferring the tree the destination files themselves live in (WRITE_ROOT,
#   i.e. the #6106 staging worktree when --output is in play) and falling back
#   to the primary checkout. Deliberately sed-based, like resolve_defaults()
#   above: this must work before/without jq or python3.
read_install_metadata_field() {
    local field="$1" meta value
    for meta in "$WRITE_ROOT/.loom/install-metadata.json" "$REPO_ROOT/.loom/install-metadata.json"; do
        [[ -f "$meta" ]] || continue
        value="$(sed -n "s/.*\"$field\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p" "$meta" 2>/dev/null | head -1)"
        if [[ -n "$value" ]]; then
            printf '%s' "$value"
            return 0
        fi
    done
    return 1
}

# resolve_installed_lineage_ref
#   0 when INSTALLED_LINEAGE_REF names a commit in SOURCE_ROOT that the
#   installed surfaces were synced from; 1 when no such commit can be resolved.
resolve_installed_lineage_ref() {
    if [[ "$INSTALLED_LINEAGE_RESOLVED" -eq 1 ]]; then
        [[ -n "$INSTALLED_LINEAGE_REF" ]]
        return
    fi
    INSTALLED_LINEAGE_RESOLVED=1
    INSTALLED_LINEAGE_REF=""

    checkout_git "$SOURCE_ROOT" rev-parse --git-dir >/dev/null 2>&1 || return 1

    local commit version candidate
    commit="$(read_install_metadata_field loom_commit || true)"
    version="$(read_install_metadata_field loom_version || true)"

    local candidates=()
    [[ -n "$commit" ]] && candidates+=("$commit")
    # Both spellings: Loom tags releases `vX.Y.Z`, but a source checkout of a
    # fork/mirror may carry the bare version instead.
    [[ -n "$version" ]] && candidates+=("v$version" "$version")

    for candidate in ${candidates[@]+"${candidates[@]}"}; do
        # restamp_metadata() writes the literal string "unknown" when it cannot
        # read the source HEAD; never treat that as a ref.
        [[ "$candidate" == "unknown" || "$candidate" == "vunknown" ]] && continue
        if checkout_git "$SOURCE_ROOT" rev-parse --verify --quiet "${candidate}^{commit}" >/dev/null 2>&1; then
            INSTALLED_LINEAGE_REF="$candidate"
            return 0
        fi
    done
    return 1
}

# The installed file's path relative to SOURCE_ROOT, resolving one link hop
# (#5222): loom_source_rel_path in lib/install-metadata-json.sh.
source_rel_path() {
    loom_source_rel_path "$@"
}

# dst_matches_lineage_ref_exactly <rel> <dst>
#   True (0) when $dst is byte-identical to <rel>'s content at exactly
#   INSTALLED_LINEAGE_REF. The common case, and a single object lookup.
dst_matches_lineage_ref_exactly() {
    local rel="$1" dst="$2"
    # `<rev>:./<path>` is resolved relative to the -C directory, so this stays
    # correct even when SOURCE_ROOT is a subdirectory of its git repo.
    # cat-file -e first so a missing path is distinguished from empty content
    # (a failed `git show` prints nothing, which `cmp` would call equal to an
    # empty destination file).
    checkout_git "$SOURCE_ROOT" cat-file -e "${INSTALLED_LINEAGE_REF}:./${rel}" 2>/dev/null || return 1
    checkout_git "$SOURCE_ROOT" show "${INSTALLED_LINEAGE_REF}:./${rel}" 2>/dev/null \
        | cmp -s - "$dst" 2>/dev/null
}

# dst_matches_any_ancestor_of_lineage_ref <rel> <dst>
#   True (0) when $dst is byte-identical to <rel>'s content at ANY commit
#   reachable from INSTALLED_LINEAGE_REF — i.e. the installed bytes are some
#   upstream revision of this very path, not necessarily the recorded one.
#
#   Needed because the recorded version DRIFTS AHEAD of the installed bytes.
#   restamp_metadata() rewrites loom_commit to the source HEAD on every non-dry
#   run that updated any other surface (#11680), and it runs BEFORE the
#   blocked-file exit — so the very run that blocks
#   a file also records a version whose content that file no longer matches.
#   One blocked run is therefore enough to make the exact-ref rung above fail
#   forever after, which is precisely the state #8676's 23 fleet repos are
#   already in: they observed the block, and any `loom update` since stamped
#   their metadata past the upstream commit that caused it. Without this rung
#   the fix would only help repos that had not yet run a non-dry resync.
#
#   Reachability is anchored at INSTALLED_LINEAGE_REF rather than the source
#   HEAD so "upstream content this repo could actually have received" stays the
#   claim being proved; a revision that exists only on some unrelated branch, or
#   only after the recorded version, proves nothing about how these bytes got
#   here. Comparison is by blob id via one batched cat-file, so the cost is two
#   processes and a path-filtered walk (~45ms on a 5k-commit history) on the
#   rare file that is about to be blocked.
dst_matches_any_ancestor_of_lineage_ref() {
    local rel="$1" dst="$2" dst_blob commits hits
    # --no-filters keeps this consistent with the exact rung, which compares
    # against `git show` output (canonical, unfiltered repo content). A repo
    # with a content filter on this path simply fails to match and falls
    # through to the subject heuristic, which is the conservative direction.
    dst_blob="$(checkout_git "$SOURCE_ROOT" hash-object --no-filters -- "$dst" 2>/dev/null)" || return 1
    [[ -n "$dst_blob" ]] || return 1
    commits="$(checkout_git "$SOURCE_ROOT" rev-list "$INSTALLED_LINEAGE_REF" -- "$rel" 2>/dev/null)" || return 1
    [[ -n "$commits" ]] || return 1
    # `grep -c`, NOT `grep -q`: this script runs under `set -o pipefail` (line
    # 368), and `grep -q` exits the instant it matches, which SIGPIPEs the
    # upstream `git cat-file` into status 141 and makes pipefail report the
    # whole pipeline as failed — turning a SUCCESSFUL lineage proof into a
    # phantom block, the very bug class #8676 is about. It only bites once the
    # id list outgrows the pipe buffer, so it would have passed every small
    # fixture here and surfaced only on a long-lived path. `-c` reads to EOF,
    # so no early exit and no SIGPIPE; it exits 1 on zero matches, hence the
    # `|| true` and the explicit count test.
    #
    # `missing`/`dangling` lines from cat-file cannot collide with an object id
    # under -x (whole-line) matching, so an absent path is simply not a match.
    hits="$(
        while IFS= read -r commit; do
            [[ -n "$commit" ]] && printf '%s:./%s\n' "$commit" "$rel"
        done <<< "$commits" \
            | checkout_git "$SOURCE_ROOT" cat-file --batch-check='%(objectname)' 2>/dev/null \
            | grep -cxF "$dst_blob"
    )" || true
    [[ "$hits" =~ ^[0-9]+$ ]] && [[ "$hits" -gt 0 ]]
}

# dst_matches_installed_version <src> <dst>
#   True (0) when $dst's bytes are provably an upstream revision of $src at or
#   before the installed version — positive proof of pure upstream lineage.
#   False (1) whenever no such revision matches OR the comparison cannot be
#   made at all.
dst_matches_installed_version() {
    local src="$1" dst="$2" rel
    [[ -n "$src" && -f "$dst" ]] || return 1
    resolve_installed_lineage_ref || return 1
    rel="$(source_rel_path "$src")" || return 1
    [[ -n "$rel" ]] || return 1
    dst_matches_lineage_ref_exactly "$rel" "$dst" && return 0
    dst_matches_any_ancestor_of_lineage_ref "$rel" "$dst"
}

# ---------- install-baseline rung (#9178) ----------
#
# The content proof above needs SOURCE_ROOT to be a git checkout AND the
# recorded loom_commit/loom_version to resolve inside it. When it cannot —
# a vendored/tarball source, a GC'd or never-fetched commit, an
# install-metadata.json with no loom_version at all — everything falls through
# to the subject heuristic, and there the ORIGINAL install commit is the
# permanent false positive:
#
#   "the copy's last change was not a routine resync" is ALSO true for every
#   file nothing has touched since the repo's `Install Loom …` commit, because
#   an install commit is not a resync commit. Condition 1 (the update removes
#   a line unique to the installed copy) then becomes true on its own as
#   upstream drifts. Neither condition required a human to touch anything, and
#   the state is self-perpetuating: the block prevents the write, so the file's
#   last-touching commit stays the install commit, so the next pass blocks
#   again. Measured on `2AMLogic/fasterhenry`: ~50 files flagged, three sampled
#   and all three byte-identical to the install commit; fleet-wide, ~63 of 75
#   flagged files were this shape, and two repos could never resync at all.
#
# So answer the question STRUCTURALLY rather than from the commit's prose: a
# file whose last-touching commit IS the commit that installed Loom into this
# repo has, by construction, not been edited since the installer wrote it.
# There is no local fix to protect.
#
# The install commit is identified by what it DID, not by what it was called:
# it is the first commit to add `.loom/install-metadata.json`, the installer's
# own stamp file. That deliberately avoids widening RESYNC_COMMIT_SUBJECT_RE,
# which #8098 narrowed on purpose and #8676 explicitly declined to re-widen —
# matching free-form install prose would also mark a commit that installed Loom
# AND carried a hand fix as "routine" and silently overwrite it, the exact
# #7864 failure. This rung cannot do that: a hand fix applied after the install
# is a LATER commit, so the file's last-touching commit is no longer the
# install commit and the file is still protected.
#
# Unresolvable (no install-metadata.json in history, a shallow clone, a source
# tree that was never committed) simply answers "no" and falls through to the
# subject heuristic, exactly as before.
#
# ONE deference, to #8098. The install commit and a commit that installed Loom
# AND carried a hand fix are structurally identical — one commit, it added the
# file, nothing has touched the file since — so no structural test can separate
# them. #8098 already settled how to read that case: a subject that STARTS like
# routine install/resync tooling output and then says something else
# ("chore: install Loom v1 and also revert the guard fix") is a human extending
# a routine subject, and means the commit carried more than routine output. So
# when the baseline commit's subject has that shape, this rung stands down and
# the file stays protected. That is prose matching, but only in the
# CONSERVATIVE direction — it can only ever withhold this rung's amnesty, never
# grant one — which is the opposite of the widened-regex idea #8676 rejected
# (that one would have marked such a commit routine and silently overwritten
# it). Every real #9178 subject is untouched by it: "Install Loom v0.19.174 and
# Repo Skills v0.11.17 (#7)", "tooling: install Repo Skills and Loom into the
# map repo" and "Upgrade Loom to 0.18.0 (...)" carry none of these prefixes.
ROUTINE_SUBJECT_PREFIX_RE='^(\[skip ci\] )?(chore: install Loom v|chore: resync installed Loom surfaces|chore\(loom\): Install Loom |chore\(loom\): resync installed Loom to v)'

INSTALL_BASELINE_COMMIT=""
INSTALL_BASELINE_RESOLVED=0

resolve_install_baseline_commit() {
    if [[ "$INSTALL_BASELINE_RESOLVED" -eq 1 ]]; then
        [[ -n "$INSTALL_BASELINE_COMMIT" ]]
        return
    fi
    INSTALL_BASELINE_RESOLVED=1
    INSTALL_BASELINE_COMMIT=""

    local meta="$WRITE_ROOT/.loom/install-metadata.json"
    # `tail -1` = the EARLIEST adding commit, so a repo that deleted and
    # re-added the stamp keeps its original install as the baseline. `tail`
    # reads to EOF, so no SIGPIPE under `set -o pipefail` (the trap #8676
    # documents on dst_matches_any_ancestor_of_lineage_ref()).
    INSTALL_BASELINE_COMMIT="$(
        consumer_checkout_git "$WRITE_ROOT" log --diff-filter=A --format='%H' -- "$meta" 2>/dev/null | tail -1
    )"
    [[ -n "$INSTALL_BASELINE_COMMIT" ]]
}

# dst_last_touch_is_install_baseline <dst>
#   True (0) when $dst has not been touched by any commit since the one that
#   installed Loom into this repo — and that commit does not carry the #8098
#   "routine subject a human extended" shape (see above).
dst_last_touch_is_install_baseline() {
    local dst="$1" last subject
    resolve_install_baseline_commit || return 1
    last="$(consumer_checkout_git "$WRITE_ROOT" log -1 --format='%H' -- "$dst" 2>/dev/null)"
    [[ -n "$last" && "$last" == "$INSTALL_BASELINE_COMMIT" ]] || return 1

    subject="$(consumer_checkout_git "$WRITE_ROOT" log -1 --format='%s' "$INSTALL_BASELINE_COMMIT" 2>/dev/null)"
    if [[ "$subject" =~ $ROUTINE_SUBJECT_PREFIX_RE ]] && ! [[ "$subject" =~ $RESYNC_COMMIT_SUBJECT_RE ]]; then
        return 1
    fi
    return 0
}

# vendored_guard_has_uncommitted_edit <dst> <src>
#   True (0) when $dst is the vendored generic guard, tracked, with a staged or
#   unstaged edit. The local-divergence check in sync_one reads commits and
#   counts added lines, so it cannot see such an edit, or one that only deletes.
#   A linked Repo Skills guard used to keep resync away from this file, so
#   refreshing it there (#17668) must not cost the edit. An empty file is damage
#   to repair, and bytes Loom shipped are an uncommitted resync: neither counts.
vendored_guard_has_uncommitted_edit() {
    local dst="$1" src="$2"
    [[ "${dst##*/}" == guard-destructive-generic.sh && -s "$dst" ]] || return 1
    [[ -n "$(consumer_checkout_git "$WRITE_ROOT" diff --name-only HEAD -- "$dst" 2>/dev/null)" ]] || return 1
    ! dst_matches_installed_version "$src" "$dst"
}

# dst_diverged_from_resync_lineage <dst> [src]
#   True (0 / success) when this installed copy has diverged from pure upstream
#   lineage and needs protecting. False (1) when it has not.
#
#   Three independent ways to be "not diverged", checked in this order:
#     1. #8676: $dst is byte-identical to some revision of $src at or before the
#        installed version — proof by content that upstream put every byte there.
#     2. #9178: $dst's last-touching commit IS the commit that installed Loom
#        into this repo — so nothing has edited it since the installer wrote it.
#     3. $dst's most recent commit (in the checkout it physically lives in —
#        WRITE_ROOT, which is either the primary checkout or a #6106 staging
#        worktree; either way a linked worktree of the SAME repo, so both share
#        one object database and history) IS a routine install/resync commit,
#        or $dst has no git history at all (nothing to protect, so never gates).
#
#   $src is optional so the function still answers usefully for a caller that
#   only holds the destination path; omitting it just skips check 1.
dst_diverged_from_resync_lineage() {
    local dst="$1" src="${2:-}" subject
    dst_matches_installed_version "$src" "$dst" && return 1
    dst_last_touch_is_install_baseline "$dst" && return 1
    subject="$(consumer_checkout_git "$WRITE_ROOT" log -1 --format='%s' -- "$dst" 2>/dev/null)"
    [[ -n "$subject" ]] || return 1
    [[ "$subject" =~ $RESYNC_COMMIT_SUBJECT_RE ]] && return 1
    return 0
}

# ---------- atomic staging + self-update deferral (#4669) ----------

# Physical absolute path of a FILE (abs_path above only resolves directories).
abs_file_path() {
    local p="$1" d b dir_abs
    d="$(dirname "$p")"
    b="$(basename "$p")"
    dir_abs="$(abs_path "$d")"
    [[ "$dir_abs" == "/" ]] && dir_abs=""
    printf '%s/%s' "$dir_abs" "$b"
}

# Octal permission bits of a path, or "" when unavailable (GNU stat, then BSD).
# -L (dereference) so a symlinked source (e.g. defaults/roles/*.md -> the
# .claude/commands/loom/*.md skillification target, #5222) reports the
# REFERENT's mode rather than the symlink's own (typically 755/lrwxrwxrwx)
# mode -- both GNU and BSD `stat` report the link's own bits without -L.
file_mode() {
    local p="$1" m
    m="$(stat -L -c '%a' "$p" 2>/dev/null)" || m=""
    if [[ -z "$m" ]]; then
        m="$(stat -L -f '%OLp' "$p" 2>/dev/null)" || m=""
    fi
    printf '%s' "$m"
}

# The file this bash process is executing. Its installed counterpart is synced
# LAST (apply_deferred_self_sync), so nothing rewrites it mid-run.
SELF_PATH=""
SELF_BASE=""
if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
    SELF_PATH="$(abs_file_path "${BASH_SOURCE[0]}")"
    SELF_BASE="${SELF_PATH##*/}"
fi
DEFER_SELF=1
SELF_SRC=""
SELF_DST=""
SELF_REL=""

# The staging file currently in flight, removed on any exit so a killed run
# never leaves `.resync-stage.*` dirt behind in an installed surface directory.
STAGED_TMP=""
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup_staged_tmp() {
    [[ -n "$STAGED_TMP" && -e "$STAGED_TMP" ]] && rm -f "$STAGED_TMP" 2>/dev/null
    STAGED_TMP=""
    return 0
}
# #6138: a plain `trap ... EXIT` REPLACES any prior EXIT trap rather than
# stacking with it, so this combined handler folds in remove_staging_worktree
# (installed further up, right after the staging worktree is created) instead
# of clobbering it — both cleanups always run on any exit from here on,
# whether normal, an early `exit`, or a signal.
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup_on_exit() {
    cleanup_staged_tmp
    remove_staging_worktree
}
trap cleanup_on_exit EXIT
trap 'cleanup_on_exit; exit 130' INT
trap 'cleanup_on_exit; exit 143' TERM
trap 'cleanup_on_exit; exit 129' HUP

# ---------- linked managed directories (#16390) ----------
#
# Linked install mode (#16387): a consumer commits a managed directory as a
# symlink into a shared, immutable host install tree. Every writer below must
# treat such a directory as read-only — no clean, copy, mkdir, mktemp, rename
# or rm may go through it, or one consumer's resync would mutate the host
# install for every consumer sharing it. `-L` is lstat, so it catches a
# DANGLING link as well as a live one; `-d` alone would silently skip the
# dangling case instead of reporting it.
#
# Every linked directory already reported this run, space-delimited, so a
# link that sits above several surfaces (`.loom/hooks` over `hooks/` and
# `hooks/tests/`) is reported once rather than once per surface.
LINKED_REPORTED=" "

# symlink_resolves_in_repo <link>
#   Returns 0 when the symlink <link> is a live directory link whose physical
#   target lies inside $WRITE_ROOT (and not inside .git). That is the in-repo
#   layout #11426 supports (`.claude/commands -> ../.agents/commands`): a write
#   through it lands in the consumer's own tree, so it is NOT a linked install.
#   Dangling links, loops, file links and links leaving the repo return 1.
symlink_resolves_in_repo() {
    local real root
    [[ -d "$1" ]] || return 1
    real="$(abs_path "$1")" || return 1
    root="$(abs_path "$WRITE_ROOT")" || return 1
    [[ -n "$real" && -n "$root" ]] || return 1
    case "$real" in
        "$root"/.git|"$root"/.git/*) return 1 ;;
        "$root"/*) return 0 ;;
    esac
    return 1
}

# symlink_ancestor_under_write_root <path>
#   Prints the first path component of <path>, walking up from <path> to
#   $WRITE_ROOT (exclusive — the write root itself and everything above it are
#   never consulted), that is a symlink. Returns 0 and prints it when found;
#   returns 1 and prints nothing otherwise (including when <path> does not
#   exist yet, or lies outside $WRITE_ROOT).
symlink_ancestor_under_write_root() {
    local cur="$1"
    while [[ -n "$cur" && "$cur" != "$WRITE_ROOT" && "$cur" == "$WRITE_ROOT"/* ]]; do
        if [[ -L "$cur" ]] && ! symlink_resolves_in_repo "$cur"; then
            printf '%s\n' "$cur"
            return 0
        fi
        # One component up, no fork: the shortest `/*` suffix. An empty result
        # (a path with no separator left) ends the loop through `-n` above.
        cur="${cur%/*}"
    done
    return 1
}

# skip_linked_dir <dst_dir>
#   Returns 0 when <dst_dir>, or any directory between $WRITE_ROOT and it, is
#   a symlink — reporting the link once as `skipped ... (linked -> target)` and
#   counting it in N_SKIPPED — so the caller must not walk into it. Returns 1
#   when the path is safe to write. Reads only: --dry-run reports the same.
skip_linked_dir() {
    local link
    link="$(symlink_ancestor_under_write_root "$1")" || return 1
    if [[ "$LINKED_REPORTED" != *" $link "* ]]; then
        LINKED_REPORTED+="$link "
        note "  ${YELLOW}skipped${NC}   ${link#"$WRITE_ROOT/"} ${YELLOW}(linked -> $(readlink "$link" 2>/dev/null))${NC}"
        N_SKIPPED=$((N_SKIPPED + 1))
    fi
    return 0
}

# ---------- per-file sync ----------
#
# sync_one <src_file> <dst_file> <rel_label> [link_in_dogfood]
#   Copies src -> dst when they differ (unless --dry-run), preserving the
#   installed file's executable bit expectation. Only files that exist in the
#   source tree ever reach this function, so repo-specific installed files with
#   no source counterpart are never touched.
#
#   The copy is ALWAYS staged beside the destination and renamed into place
#   (#4669) — never written in place — so no reader can observe a partial file.
#
#   link_in_dogfood (optional, default 0): when 1 AND this is the dogfood repo
#   resyncing itself (DOGFOOD_WRITE_ROOT=1) AND the destination does not exist
#   yet, install a relative symlink back into defaults/ instead of a real copy
#   (#8841). Only the docs surface opts in — see the call site.
sync_one() {
    local src="$1" dst="$2" rel="$3" link_in_dogfood="${4:-0}"

    # #4669: never rewrite the script this process is executing while the rest
    # of the run is still in flight. Record it and apply it once every other
    # surface has settled (apply_deferred_self_sync). The basename test is a
    # cheap pre-filter so the path resolution (two subshells) runs at most once
    # per surface walk instead of once per file.
    if [[ "$DEFER_SELF" -eq 1 && -n "$SELF_PATH" && "${dst##*/}" == "$SELF_BASE" && \
          "$(abs_file_path "$dst")" == "$SELF_PATH" ]]; then
        SELF_SRC="$src"
        SELF_DST="$dst"
        SELF_REL="$rel"
        return 0
    fi

    if is_ignored "$rel" "${dst#"$WRITE_ROOT/"}"; then
        note "  ${YELLOW}skipped${NC}   $rel ${YELLOW}(pinned in .loom/resync-ignore)${NC}"
        N_SKIPPED=$((N_SKIPPED + 1))
        return 0
    fi

    # #16390: defense in depth behind the per-walk skip_linked_dir() guards —
    # a directory above this file is a symlink, so the staged copy would be
    # renamed into the linked host install. Never reached for a surface whose
    # own directory is linked (the walk stopped before it); catches a linked
    # SUBDIRECTORY inside a real one, e.g. `.loom/scripts/lib -> ...`.
    if skip_linked_dir "$(dirname "$dst")"; then
        return 0
    fi

    # Never clobber a symlinked install target. In THIS dogfood repo the
    # .loom/docs/*.md entries are symlinks pointing back into defaults/;
    # overwriting them would corrupt the source of truth. Consumers get real
    # file copies, so this only ever short-circuits the dogfood case.
    if [[ -L "$dst" ]]; then
        note "  ${YELLOW}skipped${NC}   $rel ${YELLOW}(symlink -> $(readlink "$dst" 2>/dev/null))${NC}"
        N_SKIPPED=$((N_SKIPPED + 1))
        return 0
    fi

    # #8841: create the dogfood symlink for a BRAND-NEW file. The guard just
    # above only ever PRESERVED an existing symlink — it never created one — so
    # a `defaults/docs/*.md` added in the same wave as a resync run had no
    # `.loom/docs/` counterpart for it to protect and fell through to the
    # plain-copy "create" branch below, materializing a second real copy of a
    # file the rest of `.loom/docs/` reaches by symlink. That is exactly the
    # drift check-docs-defaults-parity.sh's check 1b rejects (#7752), and it
    # turned `main` red when `private-session-dispatch.md` landed that way.
    #
    # Scoped three ways, all of which must hold:
    #   - the caller opted in (docs only — `.loom/hooks`, `.loom/runtimes` and
    #     `.loom/bin` are deliberately real copies even here, and `.loom/roles`,
    #     `.loom/scripts` and `.claude/commands/loom` are whole-DIRECTORY
    #     symlinks whose members never reach this create branch at all);
    #   - DOGFOOD_WRITE_ROOT=1, so a consumer repo keeps getting real copies;
    #   - the source file has a byte-identical counterpart INSIDE WRITE_ROOT to
    #     aim at, so the link never leaves the tree being written (the --output
    #     staging case; identity in a plain self-resync);
    #   - relative_link_target() produced a relative target at all, AND the link
    #     it created verifiably resolves to $src's bytes (checked below, after
    #     the fact — a link that resolves anywhere else, or nowhere, is unlinked
    #     and replaced by an ordinary copy).
    if [[ "$link_in_dogfood" -eq 1 && "$DOGFOOD_WRITE_ROOT" -eq 1 && ! -e "$dst" && ! -L "$dst" ]]; then
        local link_src link_target
        link_src="$(write_root_counterpart "$src")"
        link_target=""
        [[ -n "$link_src" ]] && link_target="$(relative_link_target "$link_src" "$dst")"
        if [[ -n "$link_target" ]]; then
            if [[ "$DRY_RUN" -eq 1 ]]; then
                N_UPDATED=$((N_UPDATED + 1))
                printf '%b\n' "  ${BOLD}would create${NC} $rel ${YELLOW}(symlink -> $link_target)${NC}"
                return 0
            fi
            mkdir -p "$(dirname "$dst")" 2>/dev/null
            if ln -s "$link_target" "$dst" 2>/dev/null; then
                # Verify through the link: `-f` follows it, so this fails for a
                # dangling link, and `cmp` proves it landed on THIS source file
                # rather than some other same-named file up the tree.
                if [[ -f "$dst" ]] && cmp -s "$src" "$dst" 2>/dev/null; then
                    N_UPDATED=$((N_UPDATED + 1))
                    printf '%b\n' "  ${GREEN}created${NC}   $rel ${YELLOW}(symlink -> $link_target)${NC}"
                    return 0
                fi
                rm -f "$dst" 2>/dev/null
                warn "$rel: dogfood symlink -> $link_target did not resolve to the source file; installing a real copy instead."
            else
                # Fall through to a real copy rather than fail the run: a plain
                # file is still correct content, just drift the parity check
                # will flag on the next CI run.
                warn "$rel: could not create the dogfood symlink -> $link_target; installing a real copy instead."
            fi
        fi
    fi

    if [[ -f "$dst" ]] && cmp -s "$src" "$dst" 2>/dev/null; then
        note "  ${GREEN}unchanged${NC} $rel"
        N_UNCHANGED=$((N_UNCHANGED + 1))
        return 0
    fi

    # src and dst differ (or dst is missing) — this is an update.
    local verb_past="updated" verb_pres="update"
    if [[ ! -f "$dst" ]]; then
        verb_past="created"
        verb_pres="create"
    fi

    # #7864: local-divergence protection. Only applies to an UPDATE of an
    # existing installed file — a brand-new create has nothing installed yet
    # to lose.
    if [[ "$verb_past" == "updated" ]]; then
        local removed=0
        removed="$(removed_line_count "$src" "$dst")"
        if vendored_guard_has_uncommitted_edit "$dst" "$src"; then
            if [[ "$FORCE" -eq 1 ]]; then
                warn "$rel: overwriting an uncommitted edit (--force)."
            else
                warn "$rel: the installed copy has an uncommitted edit, which this sync would overwrite."
                warn "  Review it: git diff HEAD -- '$dst'. Commit or discard it, or re-run with --force to overwrite it."
                record_blocked "$rel"
                printf '%b\n' "  ${RED}${BOLD}blocked${NC}   $rel ${RED}(uncommitted edit would be lost — rerun with --force to override)${NC}"
                return 0
            fi
        elif [[ "${removed:-0}" -gt 0 ]] && dst_diverged_from_resync_lineage "$dst" "$src"; then
            if [[ "$FORCE" -eq 1 ]]; then
                warn "$rel: forcing past local-divergence protection — this overwrite removes $removed line(s) present only in the installed copy (--force)."
            else
                warn "$rel: the installed copy has $removed line(s) not present in the new source, and its last change was NOT a routine resync — this looks like a local fix that this sync would silently revert."
                # #9178: name the commit the decision was made from. Every
                # reported false positive so far was "this is the INSTALL
                # commit, not an edit" — visible at a glance here, and no
                # longer reachable (that case now clears at rung 2 of
                # dst_diverged_from_resync_lineage), but a future
                # misclassification is diagnosable without re-deriving it.
                local last_touch
                last_touch="$(consumer_checkout_git "$WRITE_ROOT" log -1 --format='%h %ad %s' --date=short -- "$dst" 2>/dev/null || true)"
                [[ -n "$last_touch" ]] && warn "  Decided from its last-touching commit: $last_touch"
                warn "  Review before proceeding: diff -u '$dst' '$src'"
                warn "  Re-run with --force once you've confirmed the removal is intentional (e.g. the fix landed upstream too)."
                record_blocked "$rel"
                if [[ "$DRY_RUN" -eq 1 ]]; then
                    printf '%b\n' "  ${RED}${BOLD}blocked${NC}   $rel ${RED}(would remove $removed line(s) unique to the installed copy — needs --force)${NC}"
                else
                    printf '%b\n' "  ${RED}${BOLD}blocked${NC}   $rel ${RED}(local fix would be lost — rerun with --force to override)${NC}"
                fi
                return 0
            fi
        fi
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        N_UPDATED=$((N_UPDATED + 1))
        printf '%b\n' "  ${BOLD}would ${verb_pres}${NC} $rel"
        return 0
    fi

    local dst_dir mode
    dst_dir="$(dirname "$dst")"
    mkdir -p "$dst_dir" 2>/dev/null

    # #4669: stage beside the destination, then rename. rename(2) is atomic
    # within a filesystem and replaces the DIRECTORY ENTRY rather than
    # truncating the destination's inode, so a process that already has the
    # destination open (most importantly: this script syncing itself) keeps
    # reading intact bytes, and an interrupted run can never leave a truncated
    # installed file behind.
    STAGED_TMP="$(mktemp "$dst_dir/.resync-stage.XXXXXX" 2>/dev/null)" || STAGED_TMP=""
    if [[ -z "$STAGED_TMP" ]]; then
        err "failed to stage $rel (cannot create a temp file in $dst_dir)"
        record_failure "$rel"
        return 1
    fi

    if ! cp "$src" "$STAGED_TMP" 2>/dev/null; then
        err "failed to copy $rel"
        cleanup_staged_tmp
        record_failure "$rel"
        return 1
    fi

    # mktemp creates the staging file 0600, so the rename would otherwise change
    # the installed file's permissions: restore the destination's current mode
    # (or the source's, when creating a new file) before swapping it in...
    mode="$(file_mode "$dst")"
    [[ -n "$mode" ]] || mode="$(file_mode "$src")"
    if [[ -n "$mode" ]]; then
        chmod "$mode" "$STAGED_TMP" 2>/dev/null || true
    fi
    # ...then match the executable bit of the source (defaults/ scripts/hooks are +x).
    if [[ -x "$src" ]]; then
        chmod +x "$STAGED_TMP" 2>/dev/null || true
    fi

    if mv -f "$STAGED_TMP" "$dst" 2>/dev/null; then
        STAGED_TMP=""
        N_UPDATED=$((N_UPDATED + 1))
        printf '%b\n' "  ${GREEN}${verb_past}${NC}   $rel"
        return 0
    fi

    err "failed to install $rel (could not rename the staged copy into place)"
    cleanup_staged_tmp
    record_failure "$rel"
    return 1
}

# ---------- deferred self-update (#4669) ----------
#
# Applied after every other surface has settled: at this point nothing else in
# the run needs the old copy, and the atomic rename in sync_one leaves this
# process's already-open inode untouched, so the remaining steps below
# (metadata re-stamp, .gitignore refresh, audit, summary) still execute the
# exact bytes this run started with.
apply_deferred_self_sync() {
    [[ -n "$SELF_DST" ]] || return 0
    local src="$SELF_SRC" dst="$SELF_DST" rel="$SELF_REL" rc=0
    SELF_SRC=""
    SELF_DST=""
    SELF_REL=""
    DEFER_SELF=0

    if ! is_ignored "$rel" && ! cmp -s "$src" "$dst" 2>/dev/null; then
        note "  ${BLUE}(deferred to last: $rel is the script running this resync)${NC}"
    fi

    sync_one "$src" "$dst" "$rel" || rc=$?
    DEFER_SELF=1

    if [[ $rc -ne 0 ]]; then
        err "The running resync script could NOT update itself: $rel"
        err "  Other installed surfaces were refreshed, so this install is now MIXED."
        err "  Recover with: cp '$src' '$dst'"
    fi
    return 0
}

# What the source ships is decided once, in lib/install-metadata-json.sh
# (loom_source_mode, loom_source_index_load, loom_source_surface_files and
# loom_source_ships, #17592). The copy walks below enumerate through it, and
# the audit, the staging recipe and the hook-registration preview further down
# ask the same question, so no later stage can recommend or commit a file the
# walk did not ship (a consumer's own file at an installed path).
surface_files() {
    loom_source_surface_files "$@"
}

# ---------- generic recursive surface resync (#4239) ----------
#
# resync_tree <src_dir> <dst_dir> <report_prefix> <defaults_prefix>
#   Recursively resyncs the shipped files under src_dir into dst_dir.
#   - report_prefix   : prepended to the relative path for per-file reporting AND
#                       for .loom/resync-ignore matching (e.g. "roles", "docs",
#                       "bin", "commands/loom").
#   - defaults_prefix : defaults-relative prefix for the .loom-internal.list
#                       ownership-boundary check (e.g. "roles", "docs",
#                       ".claude/commands/loom", ".loom/bin").
#   link_in_dogfood (optional 5th arg, default 0): forwarded verbatim to
#   sync_one — 1 opts this surface into installing a brand-new file as a
#   relative symlink back into defaults/ when (and only when) this is the
#   dogfood repo resyncing itself (#8841). Only the docs surface passes 1.
#
#   A missing src_dir is a silent no-op. Existing sync_one semantics (ignore
#   list, symlink skip, idempotent copy, --dry-run) apply per file.
#
#   Shipped source links (notably roles pointing to commands, #5222) are
#   copied as resolved working-tree content. sync_one protects linked destinations.
resync_tree() {
    local src_dir="$1" dst_dir="$2" report_prefix="$3" defaults_prefix="$4"
    local link_in_dogfood="${5:-0}"
    [[ -d "$src_dir" ]] || return 0
    # #16390: a linked destination directory (or a linked directory above it)
    # is never walked into — reported once, and nothing below it is synced.
    skip_linked_dir "$dst_dir" && return 0
    info "Resyncing ${dst_dir#"$WRITE_ROOT/"}/ from ${src_dir#"$REPO_ROOT/"}/ ..."
    local src rel
    while IFS= read -r -d '' src; do
        rel="${src#"$src_dir/"}"
        # Honor the installer's Loom-internal skip boundary (#3464) so resync
        # never resurrects an internal file into a consumer repo.
        if is_loom_internal "$defaults_prefix/$rel"; then
            continue
        fi
        sync_one "$src" "$dst_dir/$rel" "$report_prefix/$rel" "$link_in_dogfood"
    done < <(surface_files "$src_dir" tree)
}

# ---------- .agents/skills/ marker-gated resync (#8673) ----------
#
# Every `defaults/.agents/skills/loom-<name>/SKILL.md` is generated by
# `loom-daemon generate-agent-skills` and carries $AGENT_SKILL_MARKER
# immediately after its YAML frontmatter — the cross-vendor skill-discovery
# surface Codex, Kimi Code, Mistral Vibe, and Grok read natively
# (`runtime-adapters.md` §5). resync_tree()'s ordinary rule ("Loom owns a path
# iff defaults/ ships it") is not precise enough here: a consumer could
# author their OWN `.agents/skills/loom-custom/SKILL.md`, or hand-edit a
# generated one and strip the marker to deliberately detach it from
# generation — either way that destination file must never be silently
# overwritten. resync_agent_skills() pre-filters on the marker before
# deferring to sync_one() for everything else (the ignore-list, symlink
# guard, staged atomic write, and #7864 local-divergence protection for files
# that DO carry the marker and have diverged some other way).
#
# WHAT IS SHIPPED (#17583): for a Git-backed source checkout, exactly what
# Git tracks under defaults/.agents/skills/ -- never "everything on disk".
# `find -L` also walked the checkout's own files (a contributor's ignored
# repo/references/, a generated skill not yet committed); with no destination
# each one reached sync_one() and, its bytes equal to the source's, was
# accepted by the staging classifier and printed in the `git add` recipe. A
# directory-name filter cannot draw that line: an untracked file sits inside
# a shipped `loom-*/` just as easily.
#
# Snapshot the source once, before any installed surface changes. Both
# inventories hold paths relative to defaults/.agents/skills/. For Git the
# tracked set preserves skills missing from disk (e.g. sparse checkout); the
# shipped set contains only regular working-tree files with no symlink
# component. Only shipped files qualify for copying, retirement validation
# and staging. Release trees retain their find -L behavior.
AGENT_SKILL_SOURCE_MODE=""
TRACKED_AGENT_SKILL_PATHS=()
SHIPPED_AGENT_SKILL_PATHS=()

load_agent_skill_inventory() {
    local src_dir="$1" dst_dir="$2" mode="$SOURCE_MODE"
    [[ -d "$src_dir" ]] || return 0
    # #16390: a linked destination root stops both copying and retirement.
    skip_linked_dir "$dst_dir" && return 0

    # Git's index can still name files below a directory replaced by a link
    # in the working tree. Skip the whole surface, including retirement.
    local dir="$src_dir"
    while [[ "$mode" == git && "$dir" != "$SOURCE_ROOT" ]]; do
        if [[ -L "$dir" ]]; then
            warn "Not shipping ${src_dir#"$SOURCE_ROOT/"} from the Loom source: ${dir#"$SOURCE_ROOT/"} is a symlink (#17583)."
            return 0
        fi
        dir="${dir%/*}"
    done
    local src_rel="${src_dir#"$SOURCE_ROOT/"}" path rel p linked
    # An empty record signals an enumeration failure from the substitution.
    # Finish reading the inventory before any copy or removal can use it.
    while IFS= read -r -d '' path; do
        [[ "$path" == "$src_rel"/* ]] || { err "Could not enumerate the shipped skill files under $src_dir."; return 1; }
        rel="${path#"$src_rel/"}"
        if [[ "$mode" == git ]]; then
            TRACKED_AGENT_SKILL_PATHS+=("$rel")
            linked=""
            p="$path"
            while [[ -z "$linked" && "$p" == "$src_rel"/* ]]; do
                [[ -L "$SOURCE_ROOT/$p" ]] && linked="$p"
                p="${p%/*}"
            done
            if [[ -n "$linked" ]]; then
                warn "Not shipping $path from the Loom source: $linked is a symlink, and a link's target may be untracked or outside $src_rel (#17583)."
                continue
            fi
        fi
        [[ -f "$SOURCE_ROOT/$path" ]] && SHIPPED_AGENT_SKILL_PATHS+=("$rel")
    done < <(
        if [[ "$mode" == git ]]; then
            loom_source_tracked_under "$src_rel"
        else
            cd "$SOURCE_ROOT" && find -L "$src_rel" -type f -print0
        fi | sort -z || printf '\0'
    )
    AGENT_SKILL_SOURCE_MODE="$mode"
    if [[ "$mode" == git && -z "${SHIPPED_AGENT_SKILL_PATHS[0]+x}" ]]; then
        warn "No eligible tracked skill file is present under $src_dir in the Loom source (#17583)."
    fi
    return 0
}

# Bash 3.2-compatible literal membership checks, including whitespace and
# glob characters in paths.
agent_skill_is_shipped() {
    local needle="$1" path
    for path in ${SHIPPED_AGENT_SKILL_PATHS[@]+"${SHIPPED_AGENT_SKILL_PATHS[@]}"}; do
        [[ "$path" == "$needle" ]] && return 0
    done
    return 1
}

# Does the Git index still name this path? Its own entry, or one for an ancestor
# (a tracked symlink where a directory of pages was). Empty for release trees.
agent_skill_is_tracked() {
    local needle="$1" path
    for path in ${TRACKED_AGENT_SKILL_PATHS[@]+"${TRACKED_AGENT_SKILL_PATHS[@]}"}; do
        [[ "$needle" == "$path" || "$needle" == "$path"/* ]] && return 0
    done
    return 1
}

agent_skill_source_contains() {
    local src_dir="$1" name="$2" path
    if [[ "$AGENT_SKILL_SOURCE_MODE" == find ]]; then
        [[ -e "$src_dir/$name" || -L "$src_dir/$name" ]]
        return
    fi
    for path in ${TRACKED_AGENT_SKILL_PATHS[@]+"${TRACKED_AGENT_SKILL_PATHS[@]}"}; do
        [[ "${path%%/*}" == "$name" ]] && return 0
    done
    return 1
}

resync_agent_skills() {
    local src_dir="$1" dst_dir="$2"
    [[ -n "$AGENT_SKILL_SOURCE_MODE" && -d "$src_dir" ]] || return 0
    skip_linked_dir "$dst_dir" && return 0
    info "Resyncing ${dst_dir#"$WRITE_ROOT/"}/ from ${src_dir#"$REPO_ROOT/"}/ (marker-gated, #8673) ..."
    local src rel dst first_line
    for rel in ${SHIPPED_AGENT_SKILL_PATHS[@]+"${SHIPPED_AGENT_SKILL_PATHS[@]}"}; do
        src="$src_dir/$rel"
        dst="$dst_dir/$rel"
        if [[ -f "$dst" && ! -L "$dst" ]]; then
            first_line=""
            IFS= read -r first_line < "$dst" 2>/dev/null || true
            if [[ "$first_line" != "$AGENT_SKILL_MARKER" ]] && ! grep -qF "$AGENT_SKILL_MARKER" "$dst" 2>/dev/null; then
                note "  ${YELLOW}skipped${NC}   agents-skills/$rel ${YELLOW}(no $AGENT_SKILL_MARKER marker — consumer-authored or detached from generation)${NC}"
                N_SKIPPED=$((N_SKIPPED + 1))
                continue
            fi
        fi
        sync_one "$src" "$dst" "agents-skills/$rel"
    done
    retire_agent_skills "$src_dir" "$dst_dir"
}

# #15475: repo-relative paths of the generated skills retire_agent_skills()
# (just below) removed this run. prune_stale_manifest_entries() reconciles
# their manifest entries against THIS list and nothing wider: the marker that
# proves a skill is Loom's lived in the file, so once it is unlinked a retired
# generated skill cannot be told apart from a consumer-authored one whose entry
# must stay.
RETIRED_AGENT_SKILL_PATHS=()

# retire_agent_skill_file <installed file> <path relative to the skills dir>
#                          <reason>
#   The one removal retire_agent_skills() makes, shared by a retired SKILL.md
#   and a retired file beside it: the caller has already proven the three
#   ownership facts (under `loom-*/`, no shipped counterpart, and the marker
#   as a whole line where the generator writes it in the installed file).
#   Here the .loom/resync-ignore pin is honored, then the file
#   is removed -- or, under --dry-run, only reported. Either way its path is
#   recorded for the manifest prune (#15475, #15478) and, on a real removal, for
#   the dirt classifier (#15519). Returns 0 when the file is gone or its removal
#   is planned, 1 when it was pinned or could not be removed.
retire_agent_skill_file() {
    local dst="$1" rel="$2" why="$3"
    local report="agents-skills/$rel" gone=".agents/skills/$rel"
    if is_ignored "$report" "${dst#"$WRITE_ROOT/"}"; then
        note "  ${YELLOW}skipped${NC}   $report ${YELLOW}(pinned in .loom/resync-ignore)${NC}"
        N_SKIPPED=$((N_SKIPPED + 1))
        return 1
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '%b\n' "  ${BOLD}would remove${NC} $report ${YELLOW}($why)${NC}"
        # #15478: record the planned removal so the manifest prune preview
        # names this entry exactly as the apply does. Both arrays are
        # needed: the first passes the .agents/skills/* ownership gate,
        # the second relaxes the on-disk check.
        RETIRED_AGENT_SKILL_PATHS+=("$gone")
        PLANNED_REMOVAL_PATHS+=("$gone")
        N_REMOVED=$((N_REMOVED + 1))
        return 0
    fi
    if rm -f "$dst" 2>/dev/null; then
        # #15475: the manifest prune drops this entry on the strength of THIS
        # removal alone -- the marker that proved ownership went with the file.
        RETIRED_AGENT_SKILL_PATHS+=("$gone")
        RESYNC_REMOVED_PATHS+=("$gone")
        printf '%b\n' "  ${GREEN}removed${NC}   $report ${YELLOW}($why)${NC}"
        N_REMOVED=$((N_REMOVED + 1))
        return 0
    fi
    err "failed to remove retired skill $report"
    record_failure "$report"
    return 1
}

# agent_skill_is_generated <path within its skill dir>  (stdin: a file's bytes)
#   Succeed only when the bytes have the shape the generator writes, which is
#   what proves an installed file Loom's before it is removed (#17962): the
#   marker is a WHOLE LINE where the generator puts it -- line 1 of a page
#   (any file under a skill dir that is not the dir's own SKILL.md), and the first line
#   after the closed frontmatter of a SKILL.md (`---` on line 1, closing on
#   the next `---` line). A file that only quotes the marker, in a fence or
#   mid-line, is the consumer's. One trailing CR ends a line, so a CRLF
#   checkout of a generated file still qualifies; nothing else is trimmed,
#   and a SKILL.md with a bare marker on line 1 or an unclosed `---` is not
#   generated: the generator writes neither. A final line needs no LF. NUL,
#   which awk may treat as the end of a line (turning UTF-16 text into the
#   marker), is mapped to a byte that matches nothing. awk, not `read`, so a
#   very long line costs linear time; it consumes all of stdin, so a
#   `git cat-file` producer never dies of SIGPIPE, and its comparisons ignore
#   the caller's `nocasematch`. Read from stdin, so a Git blob can be judged
#   without a checkout; a caller redirects the file in with stderr silenced
#   first, which makes an unreadable file a quiet failure.
#   land-resync-commit.sh and the Doctor/Judge resync classifier carry this
#   rule too: none of them may retire on less.
agent_skill_is_generated() {
    local page=1
    [ "$1" = SKILL.md ] && page=0
    LC_ALL=C tr '\000' '\001' | LC_ALL=C awk -v page="$page" -v marker="$AGENT_SKILL_MARKER" '
        done { next }
        { sub(/\r$/, "") }
        page { found = ($0 == marker); done = 1; next }
        NR == 1 { done = ($0 != "---"); next }
        closed { found = ($0 == marker); done = 1; next }
        $0 == "---" { closed = 1 }
        END { exit !found }
    '
}

# retire_agent_skills: delete-side counterpart of resync_agent_skills() (#12507),
# matching native stage_skills() (loom-daemon/src/init/payload/surfaces.rs).
# The walk above only visits skills defaults/ ships today, so an installed
# `loom-<name>/SKILL.md` whose source was removed would stay discoverable
# forever. The retired set is derived (installed minus shipped), not listed in
# .loom-retired.list, because ownership has to be proven: by the marker as a
# whole line where the generator writes it (agent_skill_is_generated, #17962),
# never by its mere presence.
#
# Two removals, one rule -- a generated file Loom no longer ships:
#
#   * a regular-file (non-symlink) SKILL.md proven generated,
#     in a `loom-*` dir with no source counterpart (#12507); the dir is then
#     `rmdir`ed if now empty (never rm -r);
#   * any OTHER regular file under a `loom-*` dir that is proven generated and
#     has no shipped or tracked counterpart at the same relative path (#17871)
#     -- a `references/` page whose source sub-document left the command tree while
#     the skill itself still ships. A skill dir that still ships is not skipped
#     here: only its shipped files are. Emptied directories below the skill dir
#     go with the file.
#
# Either way a .loom/resync-ignore pin keeps the file. Nothing happens unless
# the shipped set includes at least one generated `loom-*/SKILL.md`. For
# Git sources only the tracked set establishes absence, including when a
# current skill or page is missing from a sparse working tree. Every path removed is
# recorded in RETIRED_AGENT_SKILL_PATHS (#15475) so the manifest prune can drop
# its entry in the same run.
retire_agent_skills() {
    local src_dir="$1" dst_dir="$2"
    [[ -d "$src_dir" && -d "$dst_dir" ]] || return 0
    # #16390: never `rm` a "retired" skill out of a linked host install. The
    # per-skill `! -L` test on each `loom-*/` entry below already steps over a
    # linked skill directory; this covers a linked root or ancestor.
    skip_linked_dir "$dst_dir" && return 0

    local s rel valid=0
    for rel in ${SHIPPED_AGENT_SKILL_PATHS[@]+"${SHIPPED_AGENT_SKILL_PATHS[@]}"}; do
        [ "${rel#loom-}" != "$rel" ] && [ "${rel#*/}" = SKILL.md ] || continue
        s="$src_dir/$rel"
        if [[ -f "$s" && -r "$s" ]] && agent_skill_is_generated SKILL.md < "$s"; then
            valid=1
            break
        fi
    done
    [[ "$valid" -eq 1 ]] || return 0

    local d name dst f p
    for d in "$dst_dir"/loom-*/; do
        d="${d%/}"
        [[ -d "$d" && ! -L "$d" ]] || continue
        name="${d##*/}"
        # A skill whose SKILL.md path holds something other than a regular
        # file (a directory sits there) is the workspace's, as sync_one treats
        # it: nothing under it is retired.
        [[ -e "$d/SKILL.md" && ! -f "$d/SKILL.md" ]] && continue

        # #17871: a file beside the SKILL.md. `find` does not follow symlinks,
        # so neither a linked file nor a file under a linked directory is ever
        # a candidate. Before the SKILL.md pass, so a retired skill's last
        # reference goes before the `rmdir` of its dir.
        dst=
        while IFS= read -r -d '' f; do
            rel="${f#"$dst_dir/"}"
            # Use the name from the directory walk. A lookup of "$d/SKILL.md"
            # can also resolve "skill.md" on a case-insensitive filesystem.
            if [ "$rel" = "$name/SKILL.md" ]; then
                dst="$f"
                continue
            fi
            # A nested file of that name is kept: land-resync-commit.sh and
            # the resync waiver and classifier vouch for no such removal.
            [ "${f##*/}" = SKILL.md ] && continue
            agent_skill_is_shipped "$rel" && continue
            # Tracked but not on disk (sparse checkout) is not absent.
            agent_skill_is_tracked "$rel" && continue
            agent_skill_is_generated "${rel#*/}" 2>/dev/null < "$f" || continue
            retire_agent_skill_file "$f" "$rel" "retired generated skill file, #17871" || continue
            # Up to, never including, the skill dir: a skill that still ships
            # keeps its directory.
            [[ "$DRY_RUN" -eq 1 ]] && continue
            p="$(dirname "$f")"
            while [[ "$p" != "$d" ]]; do
                rmdir "$p" 2>/dev/null || break
                p="$(dirname "$p")"
            done
        done < <(find "$d" -type f -print0 2>/dev/null | sort -z)

        agent_skill_source_contains "$src_dir" "$name" && continue
        [[ -n "$dst" && -f "$dst" && ! -L "$dst" ]] || continue
        agent_skill_is_generated SKILL.md 2>/dev/null < "$dst" || continue
        if retire_agent_skill_file "$dst" "$name/SKILL.md" "retired generated skill, #12507"; then
            [[ "$DRY_RUN" -eq 1 ]] || rmdir "$d" 2>/dev/null || true
        fi
    done
}

# ---------- retired payload files (#5981) ----------
#
# The walks above (sync_one/resync_tree) only ever visit files that exist
# under defaults/ TODAY — a file retired upstream (deleted from defaults/
# entirely) has no source counterpart to walk from, so it is silently never
# noticed and survives forever in every already-installed repo. This is the
# delete-side counterpart: defaults/.loom-retired.list declaratively names
# every target-relative path (report-relative form, e.g. "scripts/status.sh")
# that WAS Loom payload and has since been removed from defaults/.
#
# retired_target_path() maps a retired-list entry back to its destination
# path using EXACTLY the same report_prefix -> destination directory mapping
# the walks above use (hooks -> .loom/hooks, scripts -> .loom/scripts,
# roles -> .loom/roles, docs -> .loom/docs, runtimes -> .loom/runtimes,
# bin -> .loom/bin, commands/loom -> .claude/commands/loom, plus the
# single-file consumer-install docs: the #5264 pair and .loom/README.md,
# #15718). An entry that matches none of these prefixes maps to "" and is
# skipped rather than guessed at.
retired_target_path() {
    local rel="$1"
    case "$rel" in
        hooks/*)                  printf '%s/%s' "$INSTALLED_HOOKS" "${rel#hooks/}" ;;
        scripts/*)                printf '%s/%s' "$INSTALLED_SCRIPTS" "${rel#scripts/}" ;;
        roles/*)                  printf '%s/.loom/roles/%s' "$WRITE_ROOT" "${rel#roles/}" ;;
        docs/*)                   printf '%s/.loom/docs/%s' "$WRITE_ROOT" "${rel#docs/}" ;;
        runtimes/*)                printf '%s/.loom/runtimes/%s' "$WRITE_ROOT" "${rel#runtimes/}" ;;
        bin/*)                    printf '%s/.loom/bin/%s' "$WRITE_ROOT" "${rel#bin/}" ;;
        commands/loom/*)          printf '%s/.claude/commands/loom/%s' "$WRITE_ROOT" "${rel#commands/loom/}" ;;
        .claude/README.md)        printf '%s/.claude/README.md' "$WRITE_ROOT" ;;
        .github/CONFIGURATION.md) printf '%s/.github/CONFIGURATION.md' "$WRITE_ROOT" ;;
        .loom/README.md)          printf '%s/.loom/README.md' "$WRITE_ROOT" ;;
        *)                        printf '' ;;
    esac
}

# remove_retired_files: reads defaults/.loom-retired.list (if present) and
# removes each listed path that is still present in the installed tree,
# reporting it with the `removed` verb. A missing/absent-here destination is
# a silent no-op (nothing to remove — the common steady state once a repo
# has caught up). Honors the SAME `.loom/resync-ignore` pin and
# destination-symlink guard sync_one applies, so a consumer that
# deliberately kept a fork of a retired file is never touched, and a
# dogfood-style symlinked install target is never unlinked out from under
# its source of truth.
#
# Under --dry-run each approved destination is also recorded in
# PLANNED_REMOVAL_PATHS (#15478): the removal pass only reports, so this is
# the only way prune_stale_manifest_entries() can preview the entry the
# removal will leave stale. A pinned or symlinked destination is not
# recorded, because it is not removed.
remove_retired_files() {
    local list="$DEFAULTS_DIR/.loom-retired.list"
    [[ -f "$list" ]] || return 0
    local line rel dst
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%%#*}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" ]] && continue
        rel="$line"
        dst="$(retired_target_path "$rel")"
        [[ -n "$dst" ]] || continue
        [[ -e "$dst" || -L "$dst" ]] || continue

        if is_ignored "$rel" "${dst#"$WRITE_ROOT/"}"; then
            note "  ${YELLOW}skipped${NC}   $rel ${YELLOW}(pinned in .loom/resync-ignore)${NC}"
            N_SKIPPED=$((N_SKIPPED + 1))
            continue
        fi

        # #16390: a directory above the retired file is a symlink — the `rm -f`
        # below would unlink inside the linked host install.
        if skip_linked_dir "$(dirname "$dst")"; then
            continue
        fi

        if [[ -L "$dst" ]]; then
            note "  ${YELLOW}skipped${NC}   $rel ${YELLOW}(symlink -> $(readlink "$dst" 2>/dev/null), not removed)${NC}"
            N_SKIPPED=$((N_SKIPPED + 1))
            continue
        fi

        if [[ "$DRY_RUN" -eq 1 ]]; then
            printf '%b\n' "  ${BOLD}would remove${NC} $rel ${YELLOW}(retired from defaults/, #5981)${NC}"
            PLANNED_REMOVAL_PATHS+=("${dst#"$WRITE_ROOT/"}")
            N_REMOVED=$((N_REMOVED + 1))
            continue
        fi

        if rm -f "$dst" 2>/dev/null; then
            printf '%b\n' "  ${GREEN}removed${NC}   $rel ${YELLOW}(retired from defaults/, #5981)${NC}"
            N_REMOVED=$((N_REMOVED + 1))
            # #15519: remember the deletion in the form `git status` reports
            # it, so collect_resync_dirt() can stage it. A pinned or
            # symlink-skipped entry never gets here, so it has nothing to stage.
            RESYNC_REMOVED_PATHS+=("${dst#"$WRITE_ROOT"/}")
        else
            err "failed to remove retired file $rel"
            record_failure "$rel"
        fi
    done < "$list"
}

# ---------- canonical Repo Skills guard detection (#17473) ----------
#
# Either dispatcher can be active during the sync. Keep the vendored engine
# across dispatcher changes, then check compatibility once the release settles.

# Guard against #4403: the canonical Repo Skills guard is a LOCAL, typically
# gitignored, per-host install (`.claude/skills/repo/`), but the vendored guard
# it defers to (`.loom/hooks/guard-destructive-generic.sh`) can be git-tracked in
# a repo that commits `.loom/` (this repo dogfoods that layout). Removing a
# tracked file based purely on one contributor's local skill install deletes a
# repo-shared file for everyone else. So below, before removing the vendored
# guard, we check whether the target is git-tracked and skip the removal if so —
# only untracked (the normal consumer-repo) targets are removed.
#
# #4566: that skip is reported as an informational `note`, NOT a `warn`. The
# condition is a *steady state*, not an anomaly: it can only arise where a
# maintainer deliberately committed the vendored fallback (posture (a) — keep the
# tracked copy so contributors/CI without Repo Skills still get full generic-guard
# coverage; see defaults/docs/guard-hooks.md). Resync already takes the only
# correct action automatically, every run, forever — so an alarm-level line that
# reprints on every resync with no way to acknowledge it is pure noise. A repo
# that genuinely wants posture (b) drops the vendored copy deliberately with
# `git rm .loom/hooks/guard-destructive-generic.sh`, after which this branch stops
# firing entirely.

# #17668: only a COPIED canonical guard counts. Behind a linked
# `.claude/skills/repo` the guard is whatever this machine's channel holds, so the
# vendored one is synced like any other hook: installed, refreshed, never removed.
# With --output the staged commit can add that link while the primary checkout
# still holds a copy, so a link in either tree counts.

# Read the two hooks as data, including during --dry-run. Only load code
# shipped alongside the running resync, just like its other script libraries.
_incoming_dispatcher="$DEFAULTS_DIR/hooks/guard-destructive.sh"
_canonical_guard="$REPO_ROOT/.claude/skills/repo/hooks/guard-destructive.sh"
CANONICAL_GUARD_PRESENT=0
if [[ -f "$_canonical_guard" && -r "$_canonical_guard" ]] \
    && [[ -f "$INSTALLED_HOOKS/guard-destructive.sh" && -f "$_incoming_dispatcher" ]] \
    && cmp -s "$INSTALLED_HOOKS/guard-destructive.sh" "$_incoming_dispatcher" \
    && (
        # shellcheck source=lib/guard-probes.sh
        source "$(dirname "${BASH_SOURCE[0]}")/lib/guard-probes.sh" &&
            _guard_dispatcher_matches_probes "$_incoming_dispatcher" &&
            _canonical_guard_replaces_vendored "$REPO_ROOT" &&
            ! _canonical_guard_linked "$WRITE_ROOT"
    ); then
    CANONICAL_GUARD_PRESENT=1
fi

# Finish source discovery and checked Git reads before the first surface write.
# The shared inventory is required: without it nothing can say which files
# a Git source ships, and walking everything on disk is the #17583 defect.
# An install that lost its copy (or kept an older one) can still be repaired
# from the source it syncs, which defines what that source ships.
if ! declare -F loom_source_ships >/dev/null 2>&1 && [[ -f "$DEFAULTS_DIR/scripts/lib/install-metadata-json.sh" ]]; then
    # shellcheck source=lib/install-metadata-json.sh
    source "$DEFAULTS_DIR/scripts/lib/install-metadata-json.sh" 2>/dev/null || :
fi
if ! declare -F loom_source_ships >/dev/null 2>&1; then
    err "lib/install-metadata-json.sh, next to resync-installed.sh and in the source's defaults/scripts/lib/, is missing or predates the shared source inventory (#17592)."
    err "Refusing to sync without it. Restore .loom/scripts/lib/ from the Loom source, or run defaults/scripts/resync-installed.sh from a Loom checkout."
    exit 1
fi
# Both are read by the loom_source_* functions in the sourced lib.
# shellcheck disable=SC2034
LOOM_SOURCE_ROOT="$SOURCE_ROOT"
SOURCE_MODE="$(loom_source_mode)" || exit 1
# shellcheck disable=SC2034
LOOM_SOURCE_MODE="$SOURCE_MODE"
if [[ "$SOURCE_MODE" == git ]]; then
    loom_source_index_load || exit 1
fi
load_agent_skill_inventory "$DEFAULTS_DIR/.agents/skills" "$WRITE_ROOT/.agents/skills" || exit 1

# ---------- crash-detection marker (#5980) ----------
#
# See the "CRASH-DETECTION MARKER" header comment above for the full
# rationale. Everything above this point only ever READS (git/file-system
# probes, arg parsing) — this is the first point in the script where a write
# is about to happen, so it is where the in-progress marker is written, and
# where a leftover marker from a run that never got this far is reported.

RESYNC_MARKER="$WRITE_ROOT/.loom/.resync-in-progress"

# Detects (and reports) a marker left behind by a run that crashed before
# reaching clear_resync_marker(). Runs on EVERY invocation, including
# --dry-run, so `resync-installed.sh --dry-run` doubles as a side-effect-free
# way to check "did the last resync actually finish?" per #5980's suggested
# acceptance criteria.
check_resync_marker() {
    [[ -f "$RESYNC_MARKER" ]] || return 0
    local prior_version prior_started
    prior_version="$(sed -n 's/^target_version=//p' "$RESYNC_MARKER" 2>/dev/null | head -1)"
    prior_started="$(sed -n 's/^started_at=//p' "$RESYNC_MARKER" 2>/dev/null | head -1)"
    warn "A previous resync did not complete (targeting v${prior_version:-unknown}, started ${prior_started:-an unknown time}) — .loom/ may be left half-updated while install-metadata.json still reports the OLD version (#5980)."
    warn "  This run will restart from scratch; resync-installed.sh is idempotent, so already-current files are simply reported unchanged, not redone."
}
check_resync_marker

# Writes the marker with the version this run is targeting, before the first
# sync_one call below. --dry-run never writes it (a preview makes no claim to
# be "in progress"). A write failure degrades crash detection for this run
# only — it must never block the sync itself.
write_resync_marker() {
    [[ "$DRY_RUN" -eq 1 ]] && return 0
    local version
    version="$(read_source_version)"
    if ! {
        printf 'target_version=%s\n' "$version"
        printf 'started_at=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        printf 'pid=%s\n' "$$"
    } > "$RESYNC_MARKER" 2>/dev/null; then
        warn "Could not write the resync-in-progress marker at $RESYNC_MARKER (crash detection for this run is degraded; the sync itself still proceeds)."
    fi
}
write_resync_marker

# Cleared as soon as a full, non-partial success is known (right after
# N_FAILED is finalized, before the .gitignore refresh / untracked-path audit
# run — see the call site below) — never on a PARTIAL refresh or a crash.
clear_resync_marker() {
    [[ "$DRY_RUN" -eq 1 ]] && return 0
    rm -f "$RESYNC_MARKER" 2>/dev/null || true
}

# ---------- walk hooks (top-level *.sh, matching the installer) ----------

# #16390: skip_linked_dir runs BEFORE the `-d` test on each destination so a
# DANGLING link (which `-d` rejects) is still reported as linked rather than
# silently skipped; the same shape guards every `-d`-gated surface below.
if [[ -d "$DEFAULTS_DIR/hooks" ]] && ! skip_linked_dir "$INSTALLED_HOOKS" && [[ -d "$INSTALLED_HOOKS" ]]; then
    info "Resyncing .loom/hooks/ from ${DEFAULTS_DIR#"$REPO_ROOT/"}/hooks/ ..."
    while IFS= read -r -d '' src; do
        name="${src##*/}"
        # The vendored generic guard is conditional on the canonical guard (#4041).
        if [[ "$name" == "guard-destructive-generic.sh" && "$CANONICAL_GUARD_PRESENT" -eq 1 ]]; then
            # #13680: this branch skips sync_one (the only other is_ignored caller),
            # so a valid pin on this hook would be reported dead. Record the hit
            # and seen path; output is unchanged.
            is_ignored "hooks/$name" >/dev/null || true
            if [[ -f "$INSTALLED_HOOKS/$name" ]]; then
                if consumer_checkout_git "$WRITE_ROOT" ls-files --error-unmatch -- ".loom/hooks/$name" >/dev/null 2>&1; then
                    # #4403: this target is git-tracked in the consuming repo, so it's
                    # repo-shared state, not this host's local install. Removing it
                    # would delete a committed file for every other contributor based
                    # solely on this host's local, typically-gitignored Repo Skills
                    # install. Leave it alone.
                    #
                    # #4566: report this as a `note`, not a `warn` — a committed
                    # vendored fallback is a deliberate, documented posture, so this
                    # is the expected steady state on every run, not an anomaly.
                    note "  ${GREEN}unchanged${NC} hooks/$name ${YELLOW}(git-tracked vendored fallback kept — canonical Repo Skills guard present; see defaults/docs/guard-hooks.md)${NC}"
                elif [[ "$DRY_RUN" -eq 1 ]]; then
                    printf '%b\n' "  ${BOLD}would remove${NC} hooks/$name ${YELLOW}(canonical Repo Skills guard present)${NC}"
                else
                    rm -f "$INSTALLED_HOOKS/$name" 2>/dev/null || true
                    printf '%b\n' "  ${GREEN}removed${NC}   hooks/$name ${YELLOW}(canonical Repo Skills guard present)${NC}"
                fi
            else
                note "  ${GREEN}unchanged${NC} hooks/$name ${YELLOW}(canonical Repo Skills guard present — not installed)${NC}"
            fi
            continue
        fi
        sync_one "$src" "$INSTALLED_HOOKS/$name" "hooks/$name"
    done < <(surface_files "$DEFAULTS_DIR/hooks" hooks)
fi

# ---------- walk hooks/tests (#11033) ----------
#
# The top-level walk above never reached defaults/hooks/tests/. Synced when the
# repo already has the directory (not force-populated); otherwise, and for any
# file a pin or a symlink kept back, the drift is named instead of silent.
# #16390: a linked `.loom/hooks` or `.loom/hooks/tests` is reported as linked,
# not as un-synced drift, and nothing is written into it.
if [[ -d "$DEFAULTS_DIR/hooks/tests" && -d "$INSTALLED_HOOKS" ]] && ! skip_linked_dir "$INSTALLED_HOOKS/tests"; then
    if [[ -d "$INSTALLED_HOOKS/tests" && ! -L "$INSTALLED_HOOKS/tests" ]]; then
        resync_tree "$DEFAULTS_DIR/hooks/tests" "$INSTALLED_HOOKS/tests" "hooks/tests" "hooks/tests"
    else
        _unsynced_tests=""
        while IFS= read -r -d '' _t; do
            _unsynced_tests+="${_t##*/} "
        done < <(surface_files "$DEFAULTS_DIR/hooks/tests" hooks)
        if [[ -n "$_unsynced_tests" ]]; then
            note "  ${YELLOW}un-synced drift${NC} .loom/hooks/tests/ is not installed here; upstream ships: ${_unsynced_tests% } (create the directory and resync to install them)"
        fi
    fi
fi

# ---------- walk scripts (recursive, matching the installer's verify walk) ----------

if [[ -d "$DEFAULTS_DIR/scripts" ]] && ! skip_linked_dir "$INSTALLED_SCRIPTS" && [[ -d "$INSTALLED_SCRIPTS" ]]; then
    info "Resyncing .loom/scripts/ from ${DEFAULTS_DIR#"$REPO_ROOT/"}/scripts/ ..."
    while IFS= read -r -d '' src; do
        rel="${src#"$DEFAULTS_DIR/scripts/"}"
        sync_one "$src" "$INSTALLED_SCRIPTS/$rel" "scripts/$rel"
    done < <(surface_files "$DEFAULTS_DIR/scripts" scripts)
fi

# ---------- walk the widened pure-copy surfaces (#4239) ----------
#
# Each only runs when both its source and its installed destination exist, so a
# consumer that never received a surface is not force-populated. Local-only files
# (custom roles, repo-specific skills) have no source counterpart and are left
# untouched — the same rule that protects repo-specific hooks/scripts.

if ! skip_linked_dir "$WRITE_ROOT/.loom/roles" && [[ -d "$WRITE_ROOT/.loom/roles" ]]; then
    resync_tree "$DEFAULTS_DIR/roles" "$WRITE_ROOT/.loom/roles" "roles" "roles"
fi
if ! skip_linked_dir "$WRITE_ROOT/.loom/docs" && [[ -d "$WRITE_ROOT/.loom/docs" ]]; then
    # `1` = opt this surface into the #8841 dogfood NEW-FILE symlink path: in
    # THIS source repo every `.loom/docs/*.md` is a symlink to its
    # `defaults/docs/` counterpart (#7752, enforced by
    # scripts/check-docs-defaults-parity.sh check 1b), so a newly-added doc has
    # to be created as one too rather than as a second real copy. No other
    # surface passes 1, and a consumer repo (DOGFOOD_WRITE_ROOT=0) ignores it.
    resync_tree "$DEFAULTS_DIR/docs" "$WRITE_ROOT/.loom/docs" "docs" "docs" 1
fi
# `.loom/runtimes/` is deliberately UNCONDITIONAL, unlike the surfaces above
# (#4688): every one of the gated blocks only backfills a surface the
# consumer already opted into (destination pre-exists). `runtimes/` is not
# an opt-in surface — it is a provisioning gap that both the Rust-native
# `loom-daemon init` path and this script itself failed to populate before
# this fix, so a host resynced any number of times has NO other path to ever
# obtain the directory. `resync_tree`'s per-file `sync_one` already creates
# `$dst_dir` via `mkdir -p` as it copies (skipped harmlessly under
# `--dry-run`, which only reports "would create"), so this call alone is
# sufficient to both create `.loom/runtimes/` on hosts that never had it and
# keep it fresh on hosts that already do.
resync_tree "$DEFAULTS_DIR/runtimes" "$WRITE_ROOT/.loom/runtimes" "runtimes" "runtimes"
if ! skip_linked_dir "$WRITE_ROOT/.loom/bin" && [[ -d "$WRITE_ROOT/.loom/bin" ]]; then
    resync_tree "$DEFAULTS_DIR/.loom/bin" "$WRITE_ROOT/.loom/bin" "bin" ".loom/bin"
fi
if ! skip_linked_dir "$WRITE_ROOT/.claude/commands/loom" && [[ -d "$WRITE_ROOT/.claude/commands/loom" ]]; then
    resync_tree "$DEFAULTS_DIR/.claude/commands/loom" "$WRITE_ROOT/.claude/commands/loom" "commands/loom" ".claude/commands/loom"
fi
# `.claude/agents/` (#11033): the subagent definitions. A symlinked directory is
# the dogfood link (loom-daemon/src/init/git.rs) and its target is the source.
# #16390: any symlink here or above it is reported as linked and never walked.
if ! skip_linked_dir "$WRITE_ROOT/.claude/agents" && [[ -d "$WRITE_ROOT/.claude/agents" ]]; then
    resync_tree "$DEFAULTS_DIR/.claude/agents" "$WRITE_ROOT/.claude/agents" "agents" ".claude/agents"
fi
# `.agents/skills/` (#8673): deliberately UNCONDITIONAL, like `.loom/runtimes/`
# above (#4688) — it is a provisioning gap for any repo installed before this
# surface existed, not an opt-in the consumer must already have. Marker-gated
# (see resync_agent_skills() above), never a plain resync_tree() call.
resync_agent_skills "$DEFAULTS_DIR/.agents/skills" "$WRITE_ROOT/.agents/skills"

# ---------- single-file consumer-install docs (#5264, #15718) ----------
#
# .claude/README.md and .github/CONFIGURATION.md are copied verbatim into
# every consumer repo at install time (scripts/install/manifest.sh) but, prior
# to #5264, were never covered by this script's surface map — a fix to either
# file landed on main but never reached an already-installed repo. Both are
# single files (not directories), so resync_tree doesn't apply; sync_one
# handles them directly, each gated on BOTH the source and the destination
# existing. The destination half keeps a consumer that never received the
# file (or deliberately removed it) from being force-populated. The source
# half (#15765) is the same gate the Biome-config and rate-card blocks below
# use: once the file is retired from defaults/, the copy would fail and the
# run would be reported PARTIAL (exit 1) with a "failed to copy" for a file
# that remove_retired_files() then deletes anyway. Source gone is a clean
# no-op here — a listed file is removed by the retirement pass below, and an
# unlisted one is simply left alone.
if [[ -f "$DEFAULTS_DIR/.claude/README.md" && -f "$WRITE_ROOT/.claude/README.md" ]]; then
    sync_one "$DEFAULTS_DIR/.claude/README.md" "$WRITE_ROOT/.claude/README.md" ".claude/README.md"
fi
if [[ -f "$DEFAULTS_DIR/.github/CONFIGURATION.md" && -f "$WRITE_ROOT/.github/CONFIGURATION.md" ]]; then
    sync_one "$DEFAULTS_DIR/.github/CONFIGURATION.md" "$WRITE_ROOT/.github/CONFIGURATION.md" ".github/CONFIGURATION.md"
fi
# .loom/README.md is the third of the same kind (#15718): installed verbatim
# from defaults/.loom-README.md — note the source NAME differs from the
# destination's — and already refreshed by the daemon resync, but it had no
# entry here, so a fix to the template never reached a repo the fleet resync
# driver refreshes with this script. Same two-part gate as the two above: the
# source half (#16001) keeps a retired template from failing the copy and
# reporting PARTIAL for a file the retirement pass removes anyway.
if [[ -f "$DEFAULTS_DIR/.loom-README.md" && -f "$WRITE_ROOT/.loom/README.md" ]]; then
    sync_one "$DEFAULTS_DIR/.loom-README.md" "$WRITE_ROOT/.loom/README.md" ".loom/README.md"
fi

# ---------- single-file nested Biome configs (#6031) ----------
#
# `.loom/biome.jsonc` and `.claude/biome.jsonc` take the Loom-managed paths out
# of a consumer's repo-wide `biome check .` — without them the shipped
# Workflow-tool experiment script is a hard PARSE error and the installer's JSON
# stamps are perpetual format diffs, in files the consumer never wrote.
#
# Deliberately UNCONDITIONAL (like `.loom/runtimes/` above, #4688) rather than
# gated on the destination already existing: these are NEW payload files, so
# every repo installed before #6031 has no copy and would never obtain one from
# a destination-gated sync. `sync_one` still honors `.loom/resync-ignore` and
# still refuses to clobber a symlinked target, so a consumer who deliberately
# forked or pinned either file is untouched.
#
# Each call is gated on the SOURCE existing (not the destination) so a resync
# run against an older `defaults/` checkout is a clean no-op rather than a
# `cp`-failure.
if [[ -f "$DEFAULTS_DIR/.loom/biome.jsonc" ]]; then
    sync_one "$DEFAULTS_DIR/.loom/biome.jsonc" "$WRITE_ROOT/.loom/biome.jsonc" ".loom/biome.jsonc"
fi
if [[ -f "$DEFAULTS_DIR/.claude/biome.jsonc" ]]; then
    sync_one "$DEFAULTS_DIR/.claude/biome.jsonc" "$WRITE_ROOT/.claude/biome.jsonc" ".claude/biome.jsonc"
fi

# ---------- single-file model rate card (#8177) ----------
#
# `.loom/pricing.json` is the whole point of the asset: it lets a vendor price
# change reach the fleet on a RESYNC instead of on a Loom release. Without this
# call the asset would only ever arrive with a fresh install, which is exactly
# the release-coupling #8177 set out to remove.
#
# Same shape as the Biome configs above and for the same reasons: UNCONDITIONAL
# (a new payload file no already-installed repo has, so a destination-gated
# sync would never deliver it) but gated on the SOURCE existing (a resync run
# against an older `defaults/` checkout is a clean no-op). `sync_one` still
# honors `.loom/resync-ignore` and still refuses to clobber a symlinked target,
# so a consumer who deliberately pins a fork of the rate card is untouched.
#
# loom-daemon treats a missing or malformed copy as "use the rate card compiled
# into this build" and says so at warn level, so a partial or skipped sync
# degrades loudly to correct-as-of-build rates rather than to zero.
if [[ -f "$DEFAULTS_DIR/pricing.json" ]]; then
    sync_one "$DEFAULTS_DIR/pricing.json" "$WRITE_ROOT/.loom/pricing.json" ".loom/pricing.json"
fi

# ---------- the Loom-managed block of .github/labels.yml (#11033) ----------
#
# The file is co-owned (#4187): Loom's labels sit between `# BEGIN LOOM LABELS`
# and `# END LOOM LABELS`, and a consumer may keep its own labels above or below.
# The installer splices the block, but no resync ever refreshed it, so a label
# upstream added (#10753's revise label) never arrived and a label upstream retired
# (loom:urgent) stayed declared, and the forge drift check below re-created it
# minutes after `labels migrate --apply` deleted it.
#
# The rule, shared with the daemon resync (labels_block.rs; keep the two equal):
#   * one BEGIN and one END marker, BEGIN first: the bytes from the start of the
#     BEGIN line to the end of the END line are replaced by the same range of
#     defaults/.github/labels.yml. Every byte outside that range is kept as is.
#   * no marker at all: the block is appended after a blank line.
#   * no file: the shipped file is written.
#   * anything else (a second BEGIN or END, END before BEGIN, a lone marker, or a
#     line that looks like a marker but is not exactly one): nothing is written,
#     a warning names the problem and the run counts it as a failure (exit 1).
# A marker is a line that is exactly `# BEGIN LOOM LABELS` / `# END LOOM LABELS`
# (trailing whitespace or CR allowed). A pin of `.github/labels.yml` in
# .loom/resync-ignore skips the step. Only the FILE changes here: no live forge
# label is ever deleted (that is `loom-daemon labels migrate --apply`).

LABELS_BEGIN_MARKER='# BEGIN LOOM LABELS'
LABELS_END_MARKER='# END LOOM LABELS'

# Classify a labels file's markers. Prints `none`, `ok <begin> <end>` (1-based
# line numbers) or `malformed <reason>`.
_labels_block_lines() {
    awk -v B="$LABELS_BEGIN_MARKER" -v E="$LABELS_END_MARKER" '
        function exact(line, m,   rest) {
            if (substr(line, 1, length(m)) != m) return 0
            rest = substr(line, length(m) + 1)
            return rest ~ /^[ \t\r]*$/
        }
        {
            if (exact($0, B)) { nb++; if (!b) b = NR; next }
            if (exact($0, E)) { ne++; if (!e) e = NR; next }
            if ($0 ~ /^[ \t]*#[ \t]*(BEGIN|END)[ \t]+LOOM[ \t]+LABELS/) bad = NR
        }
        END {
            if (bad)              { print "malformed line " bad " looks like a marker but is not exactly one"; exit }
            if (nb == 0 && ne == 0) { print "none"; exit }
            if (nb != 1 || ne != 1) { print "malformed " nb " BEGIN and " ne " END marker(s), expected one of each"; exit }
            if (e < b)            { print "malformed END marker (line " e ") comes before BEGIN (line " b ")"; exit }
            print "ok " b " " e
        }' "$1"
}

# Print the file's lines <from>..<to> with no newline after the last one.
_labels_line_range() {
    local text
    text="$(sed -n "${2},${3}p" "$1"; printf x)"
    text="${text%x}"
    printf '%s' "${text%$'\n'}"
}

refresh_labels_block() {
    local rel=".github/labels.yml"
    local src="$DEFAULTS_DIR/.github/labels.yml" dst="$WRITE_ROOT/.github/labels.yml"
    [[ -f "$src" ]] || return 0

    if is_ignored "$rel"; then
        note "  ${YELLOW}skipped${NC}   $rel ${YELLOW}(pinned in .loom/resync-ignore)${NC}"
        N_SKIPPED=$((N_SKIPPED + 1))
        return 0
    fi
    if [[ -L "$dst" || -L "$WRITE_ROOT/.github" ]]; then
        note "  ${YELLOW}skipped${NC}   $rel ${YELLOW}(symlink)${NC}"
        N_SKIPPED=$((N_SKIPPED + 1))
        return 0
    fi
    if [[ -e "$dst" && ! -f "$dst" ]]; then
        warn "$rel is not a regular file; its Loom-managed label block was NOT refreshed"
        record_failure "$rel"
        return 1
    fi

    local src_shape
    src_shape="$(_labels_block_lines "$src")"
    if [[ "$src_shape" != ok\ * ]]; then
        warn "the source $rel has no usable Loom-managed block ($src_shape); $rel was NOT refreshed"
        record_failure "$rel"
        return 1
    fi
    local sb se block
    read -r _ sb se <<< "$src_shape"
    block="$(_labels_line_range "$src" "$sb" "$se"; printf x)"
    block="${block%x}"

    local verb_pres="create" verb_past="created" new shape="" before after
    if [[ ! -e "$dst" ]]; then
        new="$(cat "$src"; printf x)"
        new="${new%x}"
    else
        shape="$(_labels_block_lines "$dst")"
        case "$shape" in
            ok\ *)
                local db de
                read -r _ db de <<< "$shape"
                before="$( ((db > 1)) && head -n "$((db - 1))" "$dst"; printf x)"
                before="${before%x}"
                # Everything after the END line's own text, starting with its
                # newline (empty when END is the last line with none).
                after="$(tail -n +"$de" "$dst"; printf x)"
                after="${after%x}"
                if [[ "$after" == *$'\n'* ]]; then
                    after=$'\n'"${after#*$'\n'}"
                else
                    after=""
                fi
                new="$before$block$after"
                ;;
            none)
                new="$(cat "$dst"; printf x)"
                new="${new%x}"
                if [[ -n "$new" ]]; then
                    [[ "$new" == *$'\n' ]] || new+=$'\n'
                    new+=$'\n'
                fi
                new+="$block"$'\n'
                ;;
            *)
                warn "$rel: ${shape#malformed }. Its Loom-managed label block was NOT refreshed; fix the BEGIN/END LOOM LABELS markers by hand, then resync again"
                record_failure "$rel"
                return 1
                ;;
        esac
        verb_pres="update"
        verb_past="updated"
        local cur
        cur="$(cat "$dst"; printf x)"
        cur="${cur%x}"
        if [[ "$cur" == "$new" ]]; then
            N_UNCHANGED=$((N_UNCHANGED + 1))
            return 0
        fi
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '%b\n' "  ${BOLD}would ${verb_pres}${NC} $rel (Loom-managed label block)"
        return 0
    fi
    mkdir -p "$(dirname "$dst")" 2>/dev/null
    STAGED_TMP="$(mktemp "$(dirname "$dst")/.resync-stage.XXXXXX" 2>/dev/null)" || STAGED_TMP=""
    if [[ -z "$STAGED_TMP" ]] || ! printf '%s' "$new" > "$STAGED_TMP"; then
        err "failed to stage $rel"
        cleanup_staged_tmp
        record_failure "$rel"
        return 1
    fi
    local mode
    mode="$(file_mode "$dst")"
    [[ -n "$mode" ]] || mode="$(file_mode "$src")"
    [[ -z "$mode" ]] || chmod "$mode" "$STAGED_TMP" 2>/dev/null || true
    if ! mv -f "$STAGED_TMP" "$dst" 2>/dev/null; then
        err "failed to install $rel (could not rename the staged copy into place)"
        cleanup_staged_tmp
        record_failure "$rel"
        return 1
    fi
    STAGED_TMP=""
    N_UPDATED=$((N_UPDATED + 1))
    printf '%b\n' "  ${GREEN}${verb_past}${NC}   $rel (Loom-managed label block)"
    return 0
}

refresh_labels_block

# ---------- remove retired payload files (#5981) ----------
#
# Every surface above has now been walked, so it's safe to prune files that
# no longer have ANY source counterpart because they were deliberately
# retired (see "RETIRED PAYLOAD FILES" in the header and remove_retired_files()
# above) — as opposed to a repo-specific file with no source counterpart,
# which the walks above already leave untouched by construction.
remove_retired_files

read_installed_files() {
    local meta="$1"
    if command -v jq >/dev/null 2>&1; then
        jq -r '.installed_files // [] | if type == "array" then .[] | strings else error("invalid installed_files") end' "$meta"
    else
        python3 -c 'import json, sys
with open(sys.argv[1]) as f:
    entries = json.load(f).get("installed_files", [])
if not isinstance(entries, list):
    sys.exit(1)
for entry in entries:
    if isinstance(entry, str):
        print(entry)' "$meta"
    fi
}

# A partial source can omit shipped files. Only a directory with all the
# top-level files named by this release can identify a consumer-owned file.
migration_source_complete() {
    local dir="$1" inventory="$2" entry found=0
    while IFS= read -r entry; do
        [[ "$entry" == "$dir/"* ]] || continue
        [[ -f "$DEFAULTS_DIR/$entry" && -r "$DEFAULTS_DIR/$entry" ]] || return 1
        found=1
    done <<<"$inventory"
    [[ "$found" == 1 ]]
}

# Print every absolute directory Git may run hooks from for a checkout: the
# one its commands resolve from the checkout root, plus, for a relative
# core.hooksPath, the same value resolved from the Git directories that
# receive hooks (pre-receive and friends) run in.
migration_hooks_paths() {
    local root="$1" configured gitdir commondir
    consumer_checkout_git "$root" rev-parse --path-format=absolute --git-path hooks || return 1
    configured="$(consumer_checkout_git "$root" config --get core.hooksPath 2>/dev/null)" || return 0
    [[ -n "$configured" && "$configured" != /* && "$configured" != "~"* ]] || return 0
    gitdir="$(consumer_checkout_git "$root" rev-parse --absolute-git-dir)" || return 1
    commondir="$(consumer_checkout_git "$root" rev-parse --path-format=absolute --git-common-dir)" || return 1
    printf '%s\n' "$gitdir/$configured"
    [[ "$commondir" == "$gitdir" ]] || printf '%s\n' "$commondir/$configured"
}

# Find repo-owned layout that won't be moved with the regular files. A staged
# resync must also preserve helpers present only in a checkout receiving it.
migration_layout_hold() {
    local dir="$1" inventory="$2" root other path name reason hooks_path hooks_paths legacy="$WRITE_ROOT/.loom/$1"
    shift 2
    if [[ "$dir" == hooks ]]; then
        # Every effective hooks directory of every checkout is compared with the
        # legacy directory of every checkout: a worktree-specific setting can
        # name another checkout's .loom/hooks, and Git runs receive hooks from
        # the Git directory, so a relative core.hooksPath resolves there too.
        for root in "$@"; do
            if ! hooks_paths="$(migration_hooks_paths "$root")"; then
                printf 'could not resolve the Git hooks directory in %s' "$root"
                return
            fi
            while IFS= read -r hooks_path; do
                [[ -n "$hooks_path" ]] || continue
                for other in "$@"; do
                    if [[ "$hooks_path" -ef "$other/.loom/hooks" ]]; then
                        printf 'Git uses .loom/hooks as its hooks directory in %s' "$other"
                        return
                    fi
                done
            done <<<"$hooks_paths"
        done
    fi
    for root in "$@"; do
        while IFS= read -r -d '' path; do
            name="${path##*/}"
            if [[ -L "$path" ]]; then
                if [[ "$dir" == hooks && ! -e "$DEFAULTS_DIR/$dir/$name" ]]; then
                    printf 'symlink .loom/%s/%s may be a relative hook helper' "$dir" "$name"
                    return
                fi
            elif [[ -d "$path" && ! -d "$DEFAULTS_DIR/$dir/$name" ]]; then
                printf 'repo-owned subdirectory .loom/%s/%s may hold relative helpers' "$dir" "$name"
                return
            elif [[ "$dir" == hooks && "$name" != .gitignore && -f "$path" && ! -e "$DEFAULTS_DIR/$dir/$name" ]]; then
                if [[ ! -e "$legacy/$name" ]]; then
                    printf 'local hook helper .loom/%s/%s is absent from staging' "$dir" "$name"
                    return
                fi
                # Read the release inventory first, then look for references to
                # its hooks. Template comments often mention shipped filenames.
                reason="$(LC_ALL=C awk '
                    NR == FNR { if (sub(/^hooks\//, "")) shipped[$0] = 1; next }
                    index($0, "../") || index($0, "scripts/lib/") { print "parent-relative path"; exit }
                    /^[[:space:]]*#/ { next }
                    { for (hook in shipped) if (index($0, hook)) { print "reference to shipped " hook; exit } }
                ' - "$path" <<<"$inventory")" || reason="unreadable hook"
                if [[ -n "$reason" ]]; then
                    printf '%s in .loom/%s/%s' "$reason" "$dir" "$name"
                    return
                fi
            fi
        done < <(find "$root/.loom/$dir" -mindepth 1 -maxdepth 1 \
                    ! -name '.DS_Store' ! -name '*.log' ! -name '*.sock' -print0 2>/dev/null)
    done
}

# Report repository Markdown links whose source or target depends on this role
# file's legacy path. Git enumerates working files, including untracked docs,
# while excluding ignored build trees. NULs delimit filenames and line numbers.
migration_role_links() {
    local root="$1" rel="$2" doc line match target parent resolved
    local -a docs=(':(icase)*.md' ':(icase)*.markdown')
    local link_re='(\]\(|^[[:space:]]*\[[^]]+\]:)[[:space:]]*(<[^>]+>|([^()[:space:]]|\([^()[:space:]]*\))+)'
    consumer_checkout_git "$root" grep --untracked --no-color --no-column --no-heading --no-break --full-name \
        -z -InoE -e "$link_re" -- "${docs[@]}" |
        while IFS= read -r -d '' doc && IFS= read -r -d '' line && IFS= read -r match; do
            if [[ "$match" == ']('* ]]; then
                target="${match:2}"
            else
                target="${match#*\]:}"
            fi
            target="${target#"${target%%[![:space:]]*}"}"
            target="${target#<}"
            target="${target%>}"
            target="${target%%[#?]*}"
            case "$target" in ''|//*|*://*|mailto:*) continue ;; esac
            # Markdown destinations may spell a filename space as %20.
            target="${target//%20/ }"
            parent="${doc%/*}"
            [[ "$parent" != "$doc" ]] || parent=.
            if [[ "$target" == /* ]]; then
                resolved="$root$target"
            else
                resolved="$root/$parent/$target"
            fi
            if [[ "$resolved" -ef "$root/$rel" ||
                  ( "$doc" == "$rel" && "$target" != /* && -e "$resolved" && ! "$resolved" -ef "$root/.loom-project/roles/$target" ) ]]; then
                printf '%s:%s -> %s\n' "$doc" "$line" "$target"
            fi
        done
    local -a status=("${PIPESTATUS[@]}")
    [[ "${status[0]}" -le 1 && "${status[1]}" == 0 ]]
}

migration_duplicate() {
    local from="$1" to="$2" mode
    [[ ! -L "$to" && -f "$to" ]] &&
        mode="$(file_mode "$from")" && [[ -n "$mode" && "$mode" == "$(file_mode "$to")" ]] &&
        cmp -s "$from" "$to"
}

# ---------- migrate repo-owned hooks and roles to .loom-project/ (#16396) ----------
#
# `.loom/hooks/` and `.loom/roles/` are Loom-managed, but a repo may keep its
# own files there: `post-worktree.sh` (which worktree.sh runs), a customized
# copy of guard-readonly-dirs.sh.template, a custom role. A linked install
# (epic #16387) replaces both directories with read-only symlinks, so those
# files get a consumer-owned home instead: `.loom-project/hooks/` and
# `.loom-project/roles/`, which every resolver reads FIRST. This step moves a
# repo-owned file there, so the layout is right whether or not the repo is
# ever linked. It runs after remove_retired_files, so a file Loom retired
# upstream is already gone and cannot be mistaken for the repo's.
#
# Repo-owned means what the walks above already treat it as: a top-level
# regular file with no source counterpart under $DEFAULTS_DIR. A shipped name
# is Loom's and stays; a symlinked directory is skipped whole, because a link
# is read-only and holds none. Registered repo-owned files are left in place,
# and named, because something is wired to that exact path: a PINNED file (a
# pin is a per-path contract, and whatever names the file would break if it
# moved), a slash command symlink target, or a file named in Claude settings (the
# readonly-dirs template wires its copy that way; move it and a guard silently
# stops firing — #5971 in a new costume).
# Idempotent, and never overwrites: no copy at the new location -> move; the
# regular copy with the same bytes and mode -> drop the legacy copy; otherwise keep
# both and say so. Best-effort by design: a file that cannot move stays where
# it is and still resolves (the legacy path is the second lookup), so this
# step never records a failure and never changes the run's exit status.
migrate_repo_owned_to_project() {
    local dir legacy name target rel settings root registration inventory tracked ignore_path ignore_reason ignore_rc installed="" split_reason link
    local count index action dest parent links pair_status
    local -a names actions tracked_sources
    local -a reference_roots=("$WRITE_ROOT")
    if [[ "$WRITE_ROOT" != "$REPO_ROOT" ]]; then
        reference_roots+=("$REPO_ROOT")
        if [[ -n "$WORKTREE_TOP" && "$WORKTREE_TOP" != "$REPO_ROOT" && "$WORKTREE_TOP" != "$WRITE_ROOT" ]]; then
            reference_roots+=("$WORKTREE_TOP")
        fi
    fi
    local meta="$WRITE_ROOT/.loom/install-metadata.json"
    if ! inventory="$(cat "$DEFAULTS_DIR/.loom-hook-role-files" 2>/dev/null)"; then
        note "  skipped   hook and role migration (source has no readable .loom-hook-role-files inventory)"
        return 0
    fi
    if [[ -e "$meta" || -L "$meta" ]] && ! installed="$(read_installed_files "$meta" 2>/dev/null)"; then
        warn "Skipping hook and role migration: could not read installed_files from $meta."
        return 0
    fi
    for dir in hooks roles; do
        legacy="$WRITE_ROOT/.loom/$dir"
        [[ -d "$legacy" && ! -L "$legacy" ]] || continue
        if [[ -L "$WRITE_ROOT/.loom-project" || -L "$WRITE_ROOT/.loom-project/$dir" ]]; then
            note "  skipped   .loom/$dir migration (project destination is a symlink)"
            continue
        fi
        if ! migration_source_complete "$dir" "$inventory"; then
            note "  skipped   .loom/$dir migration (source inventory for defaults/$dir is incomplete)"
            continue
        fi
        split_reason="$(migration_layout_hold "$dir" "$inventory" "${reference_roots[@]}")"
        names=() actions=() tracked_sources=() count=0
        while IFS= read -r -d '' name; do
            name="${name##*/}"
            [[ -f "$DEFAULTS_DIR/$dir/$name" ]] && continue
            rel=".loom/$dir/$name"
            target="$WRITE_ROOT/.loom-project/$dir/$name"
            count=$((count + 1))
            if is_ignored "$dir/$name" "$rel"; then
                note "  ${YELLOW}skipped${NC}   $rel ${YELLOW}(pinned in .loom/resync-ignore — left in place; its home is .loom-project/$dir/$name, move it by hand and drop the pin)${NC}"
                continue
            fi
            if grep -Fxq -- "$rel" <<<"$installed"; then
                continue
            fi
            # Neither endpoint is a shipped file. In a disposable checkout,
            # inspect just this pair before moving either half. A checkout
            # hook can supply an untracked duplicate of the tracked source.
            if [[ -n "$OUTPUT_DIR" ]]; then
                if ! pair_status="$(consumer_checkout_git "$WRITE_ROOT" --literal-pathspecs status --porcelain=v1 --no-renames -uall \
                    -- "$rel" ".loom-project/$dir/$name")"; then
                    warn "Could not check dirty migration paths for $rel; left in place."
                    continue
                fi
                if [[ -n "$pair_status" ]]; then
                    note "  skipped   $rel (migration path already dirty before resync; left in place)"
                    continue
                fi
            fi
            # A tracked source needs a stageable replacement. An ignored
            # local source must never become a candidate for staging.
            tracked=0
            if consumer_checkout_git "$WRITE_ROOT" --literal-pathspecs ls-files --error-unmatch -- "$rel" >/dev/null 2>&1; then
                tracked=1
                ignore_path=".loom-project/$dir/$name"
                ignore_reason="Git ignored destination $ignore_path; kept tracked source"
            elif [[ $? == 1 ]]; then
                ignore_path="$rel"
                ignore_reason="Git ignores the source; kept local file"
            else
                warn "Could not read the Git index for $rel; left it in place."
                continue
            fi
            # The staged commit can replace an ignored file when fast-forwarded.
            # Check what Git and the filesystem see in each receiving checkout.
            for root in "${reference_roots[@]}"; do
                ignore_rc=0
                consumer_checkout_git "$root" check-ignore -q -- "$ignore_path" || ignore_rc=$?
                case "$ignore_rc" in
                    0) note "  skipped   $rel ($ignore_reason in $root)"; continue 2 ;;
                    1) ;;
                    *) warn "Could not check Git ignore rules for $ignore_path in $root; kept $rel."; continue 2 ;;
                esac
                if [[ "$root" != "$WRITE_ROOT" ]]; then
                    dest="$root/.loom-project/$dir/$name"
                    for parent in "$root/.loom-project" "$root/.loom-project/$dir"; do
                        if [[ -L "$parent" || ( -e "$parent" && ! -d "$parent" ) ]]; then
                            note "  skipped   $rel (cannot migrate through $parent)"
                            continue 3
                        fi
                    done
                    if [[ -e "$dest" || -L "$dest" ]] && ! migration_duplicate "$legacy/$name" "$dest"; then
                        warn "$rel: a different entry exists at $dest; kept the legacy file."
                        continue 2
                    fi
                fi
                if [[ "$root" != "$WRITE_ROOT" ]] && (IGNORE_FILE="$root/.loom/resync-ignore"; is_ignored "$dir/$name"); then
                    note "  skipped   $rel (pinned in $root/.loom/resync-ignore — left in place)"
                    continue 2
                fi
                for settings in .claude/settings.json .claude/settings.local.json; do
                    if [[ -f "$root/$settings" ]] && grep -qF -- "$rel" "$root/$settings"; then
                        note "  skipped   $rel (named by a command in $settings — left in place)"
                        continue 3
                    fi
                done
                while IFS= read -r -d '' link; do
                    if [[ "$link" -ef "$root/$rel" ]]; then
                        note "  skipped   $rel (symlink .loom/$dir/${link##*/} points at it — left in place)"
                        continue 3
                    fi
                done < <(find "$root/.loom/$dir" -maxdepth 1 -type l -print0 2>/dev/null)
                if [[ "$dir" == roles && "$name" == *.md ]]; then
                    while IFS= read -r -d '' registration; do
                        if [[ "$registration" -ef "$root/$rel" ]]; then
                            note "  skipped   $rel (registered by ${registration#"$root/"} — left in place)"
                            continue 3
                        fi
                    done < <(find -L "$root/.claude/commands" -type f -name '*.md' -print0 2>/dev/null)
                fi
                # A tracked or untracked symlink anywhere (a skill entry, a
                # hooks path) that resolves to this file would dangle.
                while IFS= read -r -d '' link; do
                    [[ -L "$root/$link" && "$root/$link" -ef "$root/$rel" ]] || continue
                    note "  skipped   $rel (symlink $link points at it — left in place)"
                    continue 3
                done < <(consumer_checkout_git "$root" ls-files -z --cached --others --exclude-standard 2>/dev/null)
                if ! links="$(migration_role_links "$root" "$rel")"; then
                    warn "Could not check Markdown links in $root; kept $rel."
                    continue 2
                elif [[ -n "$links" ]]; then
                    note "  skipped   $rel (update Markdown links before moving: $links)"
                    continue 2
                fi
            done
            if [[ ! -e "$target" && ! -L "$target" ]]; then
                action=move
            elif migration_duplicate "$legacy/$name" "$target"; then
                action=deduplicate
            else
                warn "$rel: a DIFFERENT file is already at .loom-project/$dir/$name. Both were kept; delete the other once you have confirmed which is right."
                continue
            fi
            names+=("$name") actions+=("$action") tracked_sources+=("$tracked")
        done < <(find "$legacy" -maxdepth 1 -type f \
                    ! -name '.gitignore' ! -name '.DS_Store' ! -name '*.log' ! -name '*.sock' \
                    -print0 2>/dev/null | sort -z)

        # A hook's relative includes can be computed at runtime. Keep the
        # consumer hook files together if one of them must stay behind.
        [[ -n "${names[0]+x}" ]] || continue
        if [[ -z "$split_reason" && "$dir" == hooks && "$count" -gt "${#names[@]}" ]]; then
            split_reason="another hook file must stay in .loom/hooks"
        fi
        for index in "${!names[@]}"; do
            name="${names[index]}"
            rel=".loom/$dir/$name"
            target="$WRITE_ROOT/.loom-project/$dir/$name"
            if [[ -n "$split_reason" ]]; then
                note "  skipped   $rel ($split_reason — left in place)"
                continue
            fi
            if [[ "${actions[index]}" == move ]]; then
                if [[ "$DRY_RUN" -eq 1 ]]; then
                    printf '%b\n' "  ${BOLD}would move${NC}    $rel ${YELLOW}-> .loom-project/$dir/$name${NC}"
                else
                    mkdir -p "${target%/*}" 2>/dev/null
                    if ! mv -n "$legacy/$name" "$target" 2>/dev/null || [[ -e "$legacy/$name" ]]; then
                        warn "$rel: could not move it to .loom-project/$dir/$name; left in place, where it still resolves."
                        continue
                    fi
                    printf '%b\n' "  ${GREEN}moved${NC}     $rel ${YELLOW}-> .loom-project/$dir/$name${NC}"
                    RESYNC_MIGRATED_PATHS+=("$rel" ".loom-project/$dir/$name")
                fi
            elif migration_duplicate "$legacy/$name" "$target"; then
                if [[ "$DRY_RUN" -eq 1 ]]; then
                    printf '%b\n' "  ${BOLD}would remove${NC} $rel ${YELLOW}(identical copy already at .loom-project/$dir/$name)${NC}"
                elif rm -f "$legacy/$name" 2>/dev/null; then
                    printf '%b\n' "  ${GREEN}removed${NC}   $rel ${YELLOW}(identical copy already at .loom-project/$dir/$name)${NC}"
                    RESYNC_MIGRATED_PATHS+=("$rel")
                    # A tracked deletion also needs its identical replacement in Git.
                    if [[ "${tracked_sources[index]}" == 1 ]]; then RESYNC_MIGRATED_PATHS+=(".loom-project/$dir/$name"); fi
                else
                    warn "$rel: identical to .loom-project/$dir/$name but could not be removed."
                    continue
                fi
            else
                warn "Destination changed during migration; kept $rel."
                continue
            fi
            N_UPDATED=$((N_UPDATED + 1))
        done
    done
}
migrate_repo_owned_to_project
# ---------- install the deferred self-copy, now that every surface settled ----
#
# The scripts walk above records (rather than applies) a sync of the script this
# process is executing; apply it here, last, via the same atomic staging path.
apply_deferred_self_sync

# ---------- targeted field edit: loom-workspace package.json version (#4285) ----------
#
# defaults/package.json ships without a "version" field — the field was a decoy
# for version-detection tooling (npm-shape probes, /loom:bump) that mistook the
# installer's workspace stub for a real project version source. Consumers who
# installed the OLD stub (with "version": "1.0.0") still carry it on disk. A
# whole-file resync (like the surfaces above) would clobber the consumer's
# customized "scripts" block (check:ci, test, lint, ...), so this does a
# targeted field deletion instead: strip ".version" from the root package.json
# ONLY when ".name" is exactly "loom-workspace" and a "version" field is
# present. A consumer's own package.json (any other name) is left untouched.
resync_workspace_stub_version() {
    local pj="$WRITE_ROOT/package.json"
    [[ -f "$pj" ]] || return 0

    if is_ignored "package.json"; then
        note "  ${YELLOW}skipped${NC}   package.json ${YELLOW}(pinned in .loom/resync-ignore)${NC}"
        N_SKIPPED=$((N_SKIPPED + 1))
        return 0
    fi

    if ! command -v jq >/dev/null 2>&1; then
        warn "Skipped package.json version-stub check (need jq). Surface sync still applied."
        return 0
    fi

    local name
    name="$(jq -r '.name // empty' "$pj" 2>/dev/null)"
    [[ "$name" == "loom-workspace" ]] || return 0

    local has_version
    has_version="$(jq -r 'has("version")' "$pj" 2>/dev/null)"
    if [[ "$has_version" != "true" ]]; then
        note "  ${GREEN}unchanged${NC} package.json (no decoy version field)"
        N_UNCHANGED=$((N_UNCHANGED + 1))
        return 0
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '%b\n' "  ${BOLD}would update${NC} package.json (remove decoy \"version\" field, #4285)"
        N_UPDATED=$((N_UPDATED + 1))
        return 0
    fi

    local tmp="${pj}.tmp.$$"
    if jq 'del(.version)' "$pj" > "$tmp" 2>/dev/null && [[ -s "$tmp" ]]; then
        mv "$tmp" "$pj"
        printf '%b\n' "  ${GREEN}updated${NC}   package.json (removed decoy \"version\" field, #4285)"
        N_UPDATED=$((N_UPDATED + 1))
    else
        rm -f "$tmp"
        err "failed to update package.json (jq del(.version))"
    fi
}

resync_workspace_stub_version

# ---------- shared: pure-copy-surface path classifier (#5983, #6173, #14012) ----------
#
# audit_untracked_loom_paths() and suggest_commit_if_resync_only_dirt()
# (both further down) and prune_stale_manifest_entries() (just below) need to
# tell shipped-payload paths -- pure copies of
# defaults/{hooks,scripts,roles,docs,runtimes,bin}/, plus the individual
# single-file payloads synced verbatim by the "single-file nested Biome
# configs (#6031)" step above -- apart from genuine runtime state living
# elsewhere under .loom/. Single-source the list here so the call sites
# can never drift out of sync with each other.
#
# `.loom/biome.jsonc` is shipped payload (a verbatim copy of
# defaults/.loom/biome.jsonc, applied by sync_one above), not Loom runtime
# state -- on a consumer's first resync to a version that ships it, the file
# lands on disk untracked-and-unignored and would otherwise trip
# audit_untracked_loom_paths()'s "add this to EPHEMERAL_PATTERNS" warning
# even though it is a tracked-payload file the consumer should simply commit
# (#6173). `.claude/biome.jsonc` is the same kind of payload but lives
# outside `.loom/`, so it never reaches audit_untracked_loom_paths() (which
# only scans paths under `.loom/`) -- it is classified here anyway so
# suggest_commit_if_resync_only_dirt() (which scans the whole tree) also
# recognizes it as resync-only dirt safe to suggest committing.
#
# Deliberately narrower than the set of surfaces resync copies: the command,
# agent and generated-skill surfaces outside .loom/ are reconciled by the
# manifest prune alone, through _manifest_prune_source_path() below. Adding
# them here would route their tracked deletions out of the commit advice
# (#15475).
#
# (This section lives before restamp_metadata() rather than with its other
# consumers further down because prune_stale_manifest_entries() runs earlier
# in the script's straight-line flow and needs these helpers defined first,
# #14012.)
_is_loom_pure_copy_surface_path() {
    case "$1" in
        .loom/hooks/*|.loom/scripts/*|.loom/roles/*|.loom/docs/*|.loom/runtimes/*|.loom/bin/*|.loom/biome.jsonc|.claude/biome.jsonc)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

# Maps a target-relative path that has already matched
# _is_loom_pure_copy_surface_path() to the defaults/ source path resync would
# have copied it from, and echoes it. Callers only invoke this after that
# match, so the default case below is defensive, not a normal return path
# (#6613 -- audit_untracked_loom_paths() needs this to tell "still-shipped
# payload" apart from "matches the pure-copy-surface path pattern but was
# removed from defaults/ without ever being added to defaults/.loom-retired.list").
_loom_pure_copy_surface_source_path() {
    case "$1" in
        .loom/hooks/*)
            printf '%s\n' "$DEFAULTS_DIR/hooks/${1#.loom/hooks/}"
            ;;
        .loom/scripts/*)
            printf '%s\n' "$DEFAULTS_DIR/scripts/${1#.loom/scripts/}"
            ;;
        .loom/roles/*)
            printf '%s\n' "$DEFAULTS_DIR/roles/${1#.loom/roles/}"
            ;;
        .loom/docs/*)
            printf '%s\n' "$DEFAULTS_DIR/docs/${1#.loom/docs/}"
            ;;
        .loom/runtimes/*)
            printf '%s\n' "$DEFAULTS_DIR/runtimes/${1#.loom/runtimes/}"
            ;;
        .loom/bin/*)
            printf '%s\n' "$DEFAULTS_DIR/.loom/bin/${1#.loom/bin/}"
            ;;
        .loom/biome.jsonc)
            printf '%s\n' "$DEFAULTS_DIR/.loom/biome.jsonc"
            ;;
        .claude/biome.jsonc)
            printf '%s\n' "$DEFAULTS_DIR/.claude/biome.jsonc"
            ;;
        *)
            return 1
            ;;
    esac
}

# _pure_copy_path_is_shipped <target-relative path>
#   Whether the source ships the counterpart of a path that matched
#   _is_loom_pure_copy_surface_path(). A walked surface asks the copy walk's
#   own inventory (loom_source_ships, #17592): an untracked or ignored file in
#   a Git source is not shipped, whatever sits on disk. The single-file Biome
#   payloads are copied whenever their source exists, so existence decides.
_pure_copy_path_is_shipped() {
    local src
    if loom_source_installed_origin "$1"; then
        loom_source_ships "$1"
        return
    fi
    src="$(_loom_pure_copy_surface_source_path "$1" 2>/dev/null)"
    [[ -n "$src" && -e "$src" ]]
}

# _removal_planned_this_run <repo-relative path>
#   Returns 0 only under --dry-run, and only for a path a retirement pass
#   reported `would remove` in the current run. This is criterion 2's
#   --dry-run relaxation in prune_stale_manifest_entries() below: the preview
#   removes nothing, so the file is still on disk at classify time, while the
#   apply for the same retirement does remove it and prune the entry. An
#   apply never passes this test -- it keeps strictly to the filesystem, so a
#   removal that failed keeps its entry.
_removal_planned_this_run() {
    [[ "$DRY_RUN" -eq 1 ]] || return 1
    local planned
    for planned in ${PLANNED_REMOVAL_PATHS[@]+"${PLANNED_REMOVAL_PATHS[@]}"}; do
        [[ "$planned" == "$1" ]] && return 0
    done
    return 1
}

# ---------- prune-only eligibility: surfaces the shared classifier omits (#15475, #15719) ----------
#
# The walk also copies surfaces the shared classifier above deliberately does
# not list, so a retirement there removed the installed file and kept its
# manifest entry: the #14012 over-claim, on surfaces that classifier never
# reached. Two kinds:
#
#   - three surfaces outside .loom/ (#15475) -- .claude/commands/loom/ and
#     .claude/agents/ (resync_tree) and the marker-gated .agents/skills/
#     (resync_agent_skills);
#   - four SINGLE-FILE payloads (#15719) -- the #5264 pair .claude/README.md
#     and .github/CONFIGURATION.md, the .loom/README.md template (#15718) and
#     the .loom/pricing.json rate card (#8177). Two of these live under .loom/
#     but sit in none of the classifier's .loom/ trees, and each maps to its
#     own source file -- the template's and the rate card's not even under the
#     same directory as their destinations. Three of the four retire through
#     defaults/.loom-retired.list (retired_target_path), so the stale-entry
#     state is reached exactly as it was for the commands.
#
# prune_stale_manifest_entries() is this wider eligibility's ONLY consumer,
# and that is the point. collect_resync_dirt() uses the shared classifier to
# send a path whose defaults/ counterpart is gone to RESYNC_RETIRED_PATHS
# (never committed, #6613) -- right for an unlisted orphan under .loom/, and
# wrong for a retired command, whose tracked deletion is exactly the resync
# output a consumer's commit has to stage.
#
# _manifest_prune_source_path <repo-relative manifest entry>
#   Echoes the defaults/ source whose absence upstream makes a stale entry
#   prunable: the shared mapping for a pure-copy path, the same relative path
#   under $DEFAULTS_DIR for a command or an agent, the per-file source for a
#   single-file payload. Returns 1 when the entry is not the prune's to touch
#   -- an install-once file, or a generated skill retire_agent_skills() did
#   not remove this run. A skill entry that was already absent before the run
#   therefore stays: its marker went with the file, so nothing proves the
#   entry was ever Loom's.
_manifest_prune_source_path() {
    local approved
    if _is_loom_pure_copy_surface_path "$1"; then
        _loom_pure_copy_surface_source_path "$1"
        return
    fi
    case "$1" in
        .claude/commands/loom/*)
            printf '%s\n' "$DEFAULTS_DIR/.claude/commands/loom/${1#.claude/commands/loom/}"
            ;;
        .claude/agents/*)
            printf '%s\n' "$DEFAULTS_DIR/.claude/agents/${1#.claude/agents/}"
            ;;
        .agents/skills/*)
            for approved in ${RETIRED_AGENT_SKILL_PATHS[@]+"${RETIRED_AGENT_SKILL_PATHS[@]}"}; do
                if [[ "$approved" == "$1" ]]; then
                    printf '%s\n' "$DEFAULTS_DIR/.agents/skills/${1#.agents/skills/}"
                    return 0
                fi
            done
            return 1
            ;;
        # Single-file payloads, each named exactly (no globs): a look-alike
        # path such as .claude/README.local.md is the consumer's, not Loom's.
        .claude/README.md)
            printf '%s\n' "$DEFAULTS_DIR/.claude/README.md"
            ;;
        .github/CONFIGURATION.md)
            printf '%s\n' "$DEFAULTS_DIR/.github/CONFIGURATION.md"
            ;;
        .loom/README.md)
            printf '%s\n' "$DEFAULTS_DIR/.loom-README.md"
            ;;
        .loom/pricing.json)
            printf '%s\n' "$DEFAULTS_DIR/pricing.json"
            ;;
        *)
            return 1
            ;;
    esac
}

# ---------- prune stale install-metadata.json manifest entries (#14012) ----------
#
# install-metadata.json's installed_files array over-claims after an upstream
# retirement: remove_retired_files() (or a manual deletion) removes the
# installed copy, but the manifest entry the installer wrote stays behind, so
# anything that iterates installed_files to verify an install either silently
# skips the gap or errors on a file it was told to expect (16 stale entries
# observed in one consumer repo, stable across two commits). This is the
# missing reconcile: for every entry that satisfies ALL of
#   1. it is on a surface resync copies -- _is_loom_pure_copy_surface_path(),
#      or one that only this prune reconciles (_manifest_prune_source_path()
#      above: the command, agent and generated-skill surfaces outside .loom/,
#      and the four single-file payloads). Install-once files such as
#      .github/workflows/*, .codex/config.toml and .claude/settings.json are
#      never touched here;
#   2. it is absent on disk under $WRITE_ROOT -- a pinned fork, or a locally
#      deleted file this same run just restored from defaults/, still exists
#      and is never pruned. Under --dry-run a destination a retirement pass
#      reported `would remove` this run counts as absent (#15478): the
#      preview removes nothing, yet has to name the prune the apply performs
#      for that same retirement. An apply keeps strictly to the filesystem,
#      so a removal that failed keeps its entry; and
#   3. its _manifest_prune_source_path() counterpart is also absent
#      under $DEFAULTS_DIR -- i.e. genuinely retired upstream. For generated
#      skills the retirement pass already established absence using the
#      source inventory. A locally deleted file that is STILL shipped is a
#      copy gap, not a retirement, and its entry stays so a later run can
#      restore the file.
# the entry is dropped from the manifest and logged.
#
# Reconciling against the live source tree rather than
# defaults/.loom-retired.list is deliberate: the list already trails reality
# (#6613), and the consumer evidence included retirements that were never
# listed on it. This is a prune of entries Loom itself wrote -- it never adds
# or re-verifies entries; that remains the installer's job.
#
# Each prune increments N_REMOVED, so restamp_metadata()'s #11680 no-op logic
# treats a pruned manifest as a changed install and re-stamps it; a run with
# nothing to prune leaves the file byte-identical. --dry-run only previews
# ("would prune"), never writes.
prune_stale_manifest_entries() {
    local meta="$WRITE_ROOT/.loom/install-metadata.json"
    [[ -f "$meta" ]] || return 0
    if ! command -v jq >/dev/null 2>&1 && ! command -v python3 >/dev/null 2>&1; then
        warn "Skipped the install-metadata.json manifest prune (need jq or python3)."
        return 0
    fi

    # Classify every entry first, edit second -- one write, only when needed.
    local p src entries
    local -a prunable=()
    entries="$(read_installed_files "$meta" 2>/dev/null)" || entries=""
    while IFS= read -r p; do
        [[ -z "$p" ]] && continue
        src="$(_manifest_prune_source_path "$p" 2>/dev/null)" || continue
        if [[ -e "$WRITE_ROOT/$p" || -L "$WRITE_ROOT/$p" ]]; then
            _removal_planned_this_run "$p" || continue
        fi
        # The skill branch of _manifest_prune_source_path only succeeds for
        # this run's retirements. The tracked inventory already proved
        # absence there, even if the checkout retains an untracked old copy.
        [[ "$p" == .agents/skills/* || ( -n "$src" && ! -e "$src" && ! -L "$src" ) ]] || continue
        prunable+=("$p")
    done <<<"$entries"
    [[ "${#prunable[@]}" -gt 0 ]] || return 0

    if [[ "$DRY_RUN" -eq 1 ]]; then
        for p in ${prunable[@]+"${prunable[@]}"}; do
            printf '%b\n' "  ${BOLD}would prune${NC} manifest entry $p ${YELLOW}(retired upstream, #14012)${NC}"
            N_REMOVED=$((N_REMOVED + 1))
        done
        return 0
    fi

    local tmp="${meta}.tmp.$$"
    if command -v jq >/dev/null 2>&1; then
        local pruned_json
        pruned_json="$(printf '%s\n' ${prunable[@]+"${prunable[@]}"} | jq -R . | jq -s .)" || pruned_json='[]'
        if jq --argjson rm "$pruned_json" \
              '.installed_files |= (if type == "array" then map(select(. as $e | ($rm | index($e)) | not)) else . end)' \
              "$meta" > "$tmp" 2>/dev/null && [[ -s "$tmp" ]]; then
            mv "$tmp" "$meta"
        else
            rm -f "$tmp"
            err "failed to prune install-metadata.json manifest entries (jq edit failed)"
            record_failure ".loom/install-metadata.json"
            return 0
        fi
    else
        local py_rc=0
        META="$meta" PRUNE_LIST="$(printf '%s\n' ${prunable[@]+"${prunable[@]}"})" \
            python3 - "$tmp" <<'PY' 2>/dev/null || py_rc=$?
import json, os, sys
with open(os.environ["META"]) as f:
    data = json.load(f)
removed = set(os.environ["PRUNE_LIST"].splitlines())
arr = data.get("installed_files")
if isinstance(arr, list):
    data["installed_files"] = [e for e in arr if e not in removed]
with open(sys.argv[1], "w") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
PY
        if [[ "$py_rc" -eq 0 && -s "$tmp" ]]; then
            mv "$tmp" "$meta"
        else
            rm -f "$tmp"
            err "failed to prune install-metadata.json manifest entries (python3 edit failed)"
            record_failure ".loom/install-metadata.json"
            return 0
        fi
    fi

    for p in ${prunable[@]+"${prunable[@]}"}; do
        printf '%b\n' "  ${GREEN}pruned${NC}    manifest entry $p ${YELLOW}(retired upstream, #14012)${NC}"
        N_REMOVED=$((N_REMOVED + 1))
    done
}

# ---------- re-stamp install-metadata.json (#4239, non-dry-run only) ----------
#
# Refresh loom_version + loom_commit (from the resolved source tree) and record a
# last_resync date. install_date is left to the installer; installed_files is
# too, with one #14012 exception: prune_stale_manifest_entries() above first
# drops pure-copy-surface entries whose file is gone on disk AND retired
# upstream, so the manifest stops over-claiming removed payload.
# jq or python3 is required for a safe in-place JSON edit; if neither is present
# we warn and skip — the surface sync above still succeeded.
#
# (read_source_version() moved up to right after SOURCE_ROOT is resolved,
# #5980 — the crash-detection marker needs it before this section runs.)

# ---------- targeted field removal: CLAUDE.md version header (#5559/#6612, now #8147) ----------
#
# Both `.loom/CLAUDE.md` (the full vendored guide, generated ONCE at install
# time by `loom-daemon init`) and root `CLAUDE.md` (the repo-customized
# operating core) used to carry a `**Loom Version**: X.Y.Z` header that this
# script re-stamped to the source version on every run — #5559 and #6612
# respectively, because nothing else kept them from drifting away from
# .loom/install-metadata.json's loom_version.
#
# #8147 removed the stamp itself instead: both files are injected into every
# agent session's prompt prefix, prompt-cache lookups match the whole prefix up
# to a content-block boundary, and so a single changed byte in either file
# invalidates every cached byte downstream of it — the full role prompt
# included — for every account, on every pulled bump. A header this script
# re-stamped per resync is exactly that kind of per-release mutable token.
#
# What is left is the one-time migration for repos installed BEFORE #8147:
# delete the leftover header line. After that the file no longer matches and
# this becomes a no-op forever, so an already-migrated (or freshly installed)
# guide is left byte-identical — which is the whole point. `.loom/install-
# metadata.json`'s loom_version (restamp_metadata() below) remains the single
# authoritative, non-prefix-injected record of the installed version.
#
# Only the version line is removed. The "**Installation Date**" header and any
# "Last updated:" footer an install made before #16398 still carries are
# deliberately left alone — the former records the ORIGINAL install date, and
# re-stamping the latter would reintroduce a per-resync mutable token in a
# prefix-injected file, which is the very thing this change exists to
# eliminate. (Since #16398 the template has neither line; the daemon resync,
# which writes the guide as the template renders, is what retires them.)
strip_claude_md_version_header() {
    local rel="$1" issue_ref="$2"
    local target="$WRITE_ROOT/$rel"
    [[ -f "$target" ]] || return 0  # not installed (pre-#4239 layout, or no root guide)

    # No legacy header: nothing to migrate. Return BEFORE anything else so an
    # already-migrated file is neither rewritten nor reported (the #6621
    # "headerless CLAUDE.md is left byte-unchanged" contract, now the normal
    # steady state rather than the exception).
    grep -q '^\*\*Loom Version\*\*:' "$target" || return 0

    if is_ignored "$rel"; then
        note "  ${YELLOW}skipped${NC}   $rel ${YELLOW}(pinned in .loom/resync-ignore)${NC}"
        N_SKIPPED=$((N_SKIPPED + 1))
        return 0
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '%b\n' "  ${BOLD}would update${NC} $rel (remove stale version header, ${issue_ref})"
        N_UPDATED=$((N_UPDATED + 1))
        return 0
    fi

    local tmp="${target}.tmp.$$"
    if sed '/^\*\*Loom Version\*\*:/d' "$target" > "$tmp" 2>/dev/null && [[ -s "$tmp" ]]; then
        mv "$tmp" "$target"
        printf '%b\n' "  ${GREEN}updated${NC}   $rel (removed stale version header, ${issue_ref})"
        N_UPDATED=$((N_UPDATED + 1))
    else
        rm -f "$tmp"
        err "failed to remove the stale version header from $rel"
    fi
}

strip_claude_md_version_header ".loom/CLAUDE.md" "#5559 -> #8147"

# Root CLAUDE.md gets the same one-time migration as .loom/CLAUDE.md above
# (#6612's restamp, superseded by #8147's removal): it is the repo-customized
# operating-core guide, so resync still touches ONLY this one line and never
# regenerates the file.
strip_claude_md_version_header "CLAUDE.md" "#6612 -> #8147"

# create_loom_agents_md_if_missing (#13576)
#   The root AGENTS.md managed block points at `.loom/AGENTS.md`, but an install
#   that predates that file and was only ever resynced never got it, leaving a
#   dangling pointer for Codex and other AGENTS.md-aware runtimes. Create it,
#   copied from the template exactly as a fresh install writes it, ONLY when it
#   is absent AND the repo has a root AGENTS.md (so a non-Codex install does not
#   gain a file it never had). A present copy is never touched. Honors
#   `.loom/resync-ignore`.
#
#   The template is installed byte for byte (#16398): it carries no
#   placeholder and its link targets are already relative to `.loom/`, so
#   there is nothing to substitute here and the created file does not depend
#   on the install date, the repo or this host.
RESYNC_GUIDE_CREATED=0
create_loom_agents_md_if_missing() {
    local rel=".loom/AGENTS.md"
    local target="$WRITE_ROOT/$rel"
    local tmpl="$DEFAULTS_DIR/.loom/AGENTS.md"
    [[ -e "$target" || -L "$target" ]] && return 0
    [[ -f "$WRITE_ROOT/AGENTS.md" ]] || return 0
    [[ -f "$tmpl" ]] || return 0

    if is_ignored "$rel"; then
        note "  ${YELLOW}skipped${NC}   $rel ${YELLOW}(pinned in .loom/resync-ignore)${NC}"
        N_SKIPPED=$((N_SKIPPED + 1))
        return 0
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '%b\n' "  ${BOLD}would create${NC} $rel (absent; copied from defaults/.loom/AGENTS.md, #13576)"
        N_UPDATED=$((N_UPDATED + 1))
        return 0
    fi

    mkdir -p "$(dirname "$target")"
    local tmp="${target}.tmp.$$"
    if cat "$tmpl" > "$tmp" 2>/dev/null && [[ -s "$tmp" ]] && mv "$tmp" "$target"; then
        RESYNC_GUIDE_CREATED=1
        printf '%b\n' "  ${GREEN}created${NC}   $rel (was absent; copied from defaults/.loom/AGENTS.md, #13576)"
        N_UPDATED=$((N_UPDATED + 1))
    else
        rm -f "$tmp"
        err "failed to create $rel"
    fi
}

create_loom_agents_md_if_missing

RESYNC_AGENTS_HOOKS_BLOB=""
ensure_agents_hooks_json() {
    # The release-replay proof also extracts and runs this function on its
    # own in an isolated Git checkout. It uses the default command; the full
    # resync passes the command for its selected consumer/staging checkout.
    local -a git_cmd=(git -C "$WRITE_ROOT")
    if [[ "$#" -gt 0 ]]; then
        git_cmd=("$@")
    fi
    local bridge="$WRITE_ROOT/.loom/hooks/guard-agy-bridge.sh"
    local bridge_rel="hooks/guard-agy-bridge.sh"
    local hooks_dir="$WRITE_ROOT/.agents"
    local hooks_json="$hooks_dir/hooks.json"
    if [[ ! -f "$bridge" ]]; then
        # Preview only what the hooks walk will really install: it needs the
        # shipped source, an installed hooks dir the walk can reach (an
        # in-repo directory link is fine; one it skips is not), and an
        # unpinned bridge. Without the directory the walk installs nothing.
        # "Shipped" is the walk's own decision (#17592): an untracked bridge
        # in a Git source is never installed, so it is never previewed.
        if [[ "$DRY_RUN" -eq 1 && -d "$WRITE_ROOT/.loom/hooks" && ! -L "$bridge" ]] \
            && loom_source_ships ".loom/$bridge_rel" \
            && ! symlink_ancestor_under_write_root "$WRITE_ROOT/.loom/hooks" >/dev/null 2>&1 \
            && ! is_ignored "$bridge_rel"; then
            :
        else
            return 0
        fi
    fi
    command -v jq >/dev/null 2>&1 || return 0
    is_ignored ".agents/hooks.json" && return 0
    if [[ -L "$hooks_dir" || -L "$hooks_json" ]]; then
        return 0
    fi
    if "${git_cmd[@]}" check-ignore -q -- ".agents/hooks.json" 2>/dev/null; then
        return 0
    fi
    if [[ -e "$hooks_dir" && ! -d "$hooks_dir" ]]; then
        warn ".agents is not a directory — leaving .agents/hooks.json untouched."
        return 0
    fi

    local bundle
    bundle="$(jq -nc '{
        PreToolUse: [
            {
                matcher: "*",
                hooks: [
                    {
                        type: "command",
                        command: "../.loom/hooks/guard-agy-bridge.sh"
                    }
                ]
            }
        ],
        Stop: [
            {
                type: "command",
                command: "../.loom/hooks/guard-agy-bridge.sh"
            }
        ]
    }' 2>/dev/null)" || {
        err "failed to generate the .agents/hooks.json bundle"
        record_failure ".agents/hooks.json"
        return 1
    }

    local action=create install_cmd="mv"
    local jq_input=(-n)
    if [[ -e "$hooks_json" ]]; then
        if ! jq -e 'type == "object"' "$hooks_json" >/dev/null 2>&1; then
            warn ".agents/hooks.json is not a valid JSON object — leaving untouched."
            return 0
        fi
        if jq -e --argjson bundle "$bundle" '.["loom-guards"] == $bundle' "$hooks_json" >/dev/null 2>&1; then
            N_UNCHANGED=$((N_UNCHANGED + 1))
            return 0
        fi
        action=update
        install_cmd="cp"
        jq_input=("$hooks_json")
    fi

    local detail='"loom-guards" -> ../.loom/hooks/guard-agy-bridge.sh'
    if [[ "$DRY_RUN" -eq 1 ]]; then
        note "  would $action .agents/hooks.json ($detail)"
        N_UPDATED=$((N_UPDATED + 1))
        return 0
    fi

    # The recipe stages the whole file. A dirty input may contain the repo's
    # own pending hook edits, even when the writer only changes loom-guards.
    local prior_status
    prior_status="$("${git_cmd[@]}" status --porcelain=v1 --untracked-files=all -- .agents/hooks.json 2>/dev/null)" || prior_status=unknown

    # A new file is published by rename. Copying into an existing co-owned
    # file preserves its permissions, including a read-only owner's choice.
    if mkdir -p "$hooks_dir" && STAGED_TMP="$(mktemp "$hooks_dir/.hooks.json.XXXXXX")" \
        && jq --indent 2 --argjson bundle "$bundle" '. + {"loom-guards": $bundle}' "${jq_input[@]}" > "$STAGED_TMP" \
        && { [[ "$action" == update ]] || chmod 0644 "$STAGED_TMP"; } \
        && "$install_cmd" "$STAGED_TMP" "$hooks_json"; then
        if [[ -z "$prior_status" ]]; then
            RESYNC_AGENTS_HOOKS_BLOB="$("${git_cmd[@]}" hash-object --no-filters -- "$hooks_json" 2>/dev/null)" || RESYNC_AGENTS_HOOKS_BLOB=""
        fi
        note "  ${GREEN}${action}d${NC}   .agents/hooks.json ($detail)"
        N_UPDATED=$((N_UPDATED + 1))
    else
        err "failed to $action .agents/hooks.json"
        record_failure ".agents/hooks.json"
    fi
    cleanup_staged_tmp
}
ensure_agents_hooks_json consumer_checkout_git "$WRITE_ROOT"

# ---------- clear the #5980 crash-detection marker (as soon as it is safe) ----
#
# N_FAILED is now fully determined — every copy, removal and hook registration
# that can record a failure has run. Clear the marker HERE, before
# refresh_gitignore_block()/audit_untracked_loom_paths() run, rather than
# waiting for the very end of the script: those two read the CURRENT
# untracked-and-unignored state of .loom/, and the marker itself is
# untracked-and-unignored by construction until a consumer's installed
# .gitignore has caught up to this fix — leaving it in place through the
# audit would make a routine, fully successful run spuriously warn about its
# own transient control file. A PARTIAL refresh (N_FAILED > 0, or #7864:
# N_BLOCKED > 0 — a file withheld by local-divergence protection is just as
# incomplete a refresh as a copy failure) intentionally skips this — the
# marker must survive so the crash/partial state stays detectable, exactly as
# the final summary block does at the bottom of the script.
[[ "$DRY_RUN" -eq 1 || "$N_FAILED" -gt 0 || "$N_BLOCKED" -gt 0 ]] || clear_resync_marker

# normalize_source_remote (#11680) and canonicalize_source_remote (#14222) live
# in lib/source-remote.sh, shared with the install-time stamp in
# scripts/install/loom-source-path.sh (#16118): the two writers of the tracked
# loom_source_remote field go through one implementation, so a form one of them
# corrects can no longer be stamped raw by the other and flip back here.
# shellcheck source=lib/source-remote.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/source-remote.sh"

# remote_same_host_and_repo <normalized-a> <normalized-b>
#   Returns 0 when both URLs are `https://<host>/<owner>/<repo>.git` with the
#   same host and repo name (compared case-insensitively), differing at most in
#   owner/casing. Used when canonicalize_source_remote() gets no clean forge
#   answer (#16127) so a stale clone origin does not overwrite a tracked
#   canonical owner while a real repoint to another host or repo still stamps.
remote_same_host_and_repo() {
    local a="$1" b="$2"
    local a_rest b_rest a_host b_host a_slug b_slug a_repo b_repo a_key b_key
    [[ "$a" == https://*/*/*.git && "$b" == https://*/*/*.git ]] || return 1
    a_rest="${a#https://}"
    b_rest="${b#https://}"
    a_host="${a_rest%%/*}"
    b_host="${b_rest%%/*}"
    [[ -n "$a_host" && -n "$b_host" ]] || return 1
    a_slug="${a_rest#*/}"
    a_slug="${a_slug%.git}"
    b_slug="${b_rest#*/}"
    b_slug="${b_slug%.git}"
    [[ "$a_slug" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]] || return 1
    [[ "$b_slug" =~ ^[^/[:space:]]+/[^/[:space:]]+$ ]] || return 1
    a_repo="${a_slug#*/}"
    b_repo="${b_slug#*/}"
    # Lower-case via tr for stock macOS /bin/bash 3.2 compatibility (#7749).
    a_key="$(printf '%s/%s' "$a_host" "$a_repo" | tr '[:upper:]' '[:lower:]')"
    b_key="$(printf '%s/%s' "$b_host" "$b_repo" | tr '[:upper:]' '[:lower:]')"
    [[ "$a_key" == "$b_key" ]]
}

restamp_metadata() {
    local meta="$WRITE_ROOT/.loom/install-metadata.json"
    [[ -f "$meta" ]] || return 0

    local version commit today tmp remote
    version="$(read_source_version)"
    # #9174: the FULL 40-hex SHA, never `--short`. Git auto-sizes an
    # abbreviation per repository and per git version when `core.abbrev` is
    # unset, so two hosts resyncing from the SAME source commit wrote
    # different strings (measured: `64a325804` on git 2.43 vs `64a32580` on
    # git 2.54) into a TRACKED file — every scheduled pass on one host then
    # saw a dirty tree, committed it, and the other host reversed it, forever.
    # A full SHA is host-independent, unambiguous by construction, and is what
    # the provenance contract (`marker.rs::prompts_field`, which reports a
    # non-40-hex value as `unknown`) already requires. Readers that want a
    # short form abbreviate at display time.
    commit="$(checkout_git "$SOURCE_ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")"
    [[ -n "$commit" ]] || commit="unknown"

    # #9613: NEVER write the literal "unknown" into this tracked file. A
    # source resolved from `.loom/loom-source-path` that holds a copied
    # `defaults/` tree but no package.json and no `.git` produced
    # loom_version=unknown, loom_commit=unknown and an empty source remote —
    # and that unparseable stamp got committed to a consumer's main, after
    # which downstream version checks could not compare anything and the
    # local-fix guard's content-lineage rung had no commit to resolve
    # against. The surface sync itself is still valid (defaults/ was there and
    # was copied), so this warns loudly and skips only the re-stamp, leaving
    # the previous — parseable — stamp in place.
    if [[ "$version" == "unknown" || "$commit" == "unknown" ]]; then
        warn "Skipped the install-metadata.json re-stamp: the resolved source has no usable version/commit metadata, and writing \"unknown\" into a tracked file is worse than leaving the previous stamp (#9613)."
        warn "  source          : $SOURCE_ROOT"
        warn "  package.json    : $([[ -f "$SOURCE_ROOT/package.json" ]] && echo present || echo MISSING) (loom_version would be: $version)"
        warn "  git metadata    : $(checkout_git "$SOURCE_ROOT" rev-parse --git-dir >/dev/null 2>&1 && echo present || echo MISSING) (loom_commit would be: $commit)"
        warn "  install-metadata.json was left unchanged. Point .loom/loom-source-path at a real Loom checkout (a full clone, not a copied defaults/ tree) and re-run to refresh the stamp."
        return 0
    fi

    # Issue #8504: -u — `last_resync` is a machine-readable metadata field,
    # so it is the UTC calendar day, not the host-local one.
    today="$(date -u +%Y-%m-%d)"
    # Refresh loom_source_remote (#6780 AC3) from the SOURCE_ROOT this resync
    # actually resolved to, so it tracks a repointed sidecar rather than
    # freezing whatever was recorded at install time. Best-effort: empty when
    # SOURCE_ROOT isn't a git checkout or has no `origin` configured.
    # #16118: the normalizers are shared with the installer through
    # lib/source-remote.sh. A tree that lost it keeps the recorded remote
    # rather than stamping an empty one into this tracked file.
    local keep_remote=0
    if declare -F normalize_source_remote >/dev/null 2>&1; then
        remote="$(normalize_source_remote "$(checkout_git "$SOURCE_ROOT" remote get-url origin 2>/dev/null || true)")"
    else
        # Leave the parsed JSON field untouched in both writers below; a
        # line-oriented sed cannot read a value on the line after its key.
        keep_remote=1
        remote=""
        warn "loom_source_remote left as recorded: lib/source-remote.sh is missing next to resync-installed.sh (#16118)."
    fi
    # #10717: requires_daemon (the compatibility contract, #10716) travels with
    # the files, so it is read from the tree they came from, the same way
    # scripts/install/loom-source-path.sh reads it at install time. A source
    # that predates the contract makes no claim: the field is dropped rather
    # than left describing files this run just replaced.
    local req
    req="$(sed -n 's/^pub const REQUIRES_DAEMON: &str = "\([0-9][0-9.]*\)";$/\1/p' \
        "$SOURCE_ROOT/loom-daemon/src/install_compat.rs" 2>/dev/null || true)"
    # #11680: a run that changed nothing must not touch the stamp. loom_commit
    # is the source HEAD, and on the dogfood repo (source == destination)
    # committing the restamp moves HEAD one past the value just stamped -- so
    # every later run on every host saw a "changed" loom_commit, restamped and
    # committed again, and every consumer inherited a metadata-only commit per
    # host per fleet-resync tick. When no surface was written or removed this
    # run, loom_version is unchanged, and the recorded loom_commit is already a
    # valid full SHA (a missing/short/"unknown" one is still repaired), the
    # volatile fields -- loom_commit, last_resync, loom_source_remote -- are
    # left exactly as they are. loom_commit then names the source commit of
    # the last sync that actually changed something, which is still an
    # ancestor of the source HEAD and still matches every installed byte, so
    # INSTALLED_LINEAGE_REF keeps resolving. This is the shell twin of the
    # Rust payload path (init/payload.rs apply()), which already writes no
    # metadata at all when the diff is empty.
    #
    # The non-volatile contract edits (legacy loom_source removal,
    # requires_daemon) still apply; and in every case a result that is
    # semantically identical to the current file is not written, so a no-op
    # run leaves the file byte-identical and git sees no diff.
    # #14434: record the paths the local-divergence protection held back (and
    # clear the key when there are none) so the stamp no longer claims a version
    # whose bytes a held-back file does not match. The stamp still advances --
    # the local-fix guard's lineage rung relies on that -- so this is an
    # annotation, not a replacement for the restamp. It is written even on a
    # "noop" run: a clean rerun must be able to clear it.
    local held_json="[]" held_nl
    if [[ "${#BLOCKED_RELS[@]}" -gt 0 ]]; then
        held_nl="$(printf '%s\n' "${BLOCKED_RELS[@]}")"
        if command -v jq >/dev/null 2>&1; then
            held_json="$(printf '%s' "$held_nl" | jq -R . | jq -s -c . 2>/dev/null || echo '[]')"
        fi
    fi
    local held_lines="${held_nl:-}"
    local prev_version prev_commit prev_remote remote_rc=0 noop=0
    prev_version="$(sed -n 's/.*"loom_version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$meta" 2>/dev/null | head -1)"
    prev_commit="$(sed -n 's/.*"loom_commit"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$meta" 2>/dev/null | head -1)"
    if [[ "$N_UPDATED" -eq 0 && "$N_REMOVED" -eq 0 \
          && "$prev_version" == "$version" \
          && "$prev_commit" =~ ^[0-9a-f]{40}$ ]]; then
        noop=1
    else
        # #14222: resolve a transferred origin only when refreshing the stamp.
        # The no-op path preserves loom_source_remote and needs no forge lookup.
        # Guarded like the lookup above: a missing lib keeps the recorded remote.
        if declare -F canonicalize_source_remote >/dev/null 2>&1; then
            remote="$(canonicalize_source_remote "$remote")" || remote_rc=$?
            # #16127: when the forge lookup produced no clean answer (rc 3),
            # prefer the already-tracked loom_source_remote if it differs only
            # in owner (same host and repo name) so a host with a stale
            # pre-transfer origin does not revert a canonical value across
            # hosts. Normalize the tracked value first so embedded userinfo is
            # never re-stamped.
            if [[ "$remote_rc" -eq 3 ]]; then
                prev_remote="$(sed -n 's/.*"loom_source_remote"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$meta" 2>/dev/null | head -1)"
                prev_remote="$(normalize_source_remote "$prev_remote")"
                if remote_same_host_and_repo "$prev_remote" "$remote"; then
                    remote="$prev_remote"
                fi
            fi
        fi
    fi

    local stamped_note="${GREEN}re-stamped${NC} install-metadata.json (loom_version=$version, loom_commit=$commit, last_resync=$today)"
    local unchanged_note="${GREEN}unchanged${NC} install-metadata.json: nothing to re-stamp (#11680)"
    if [[ "$noop" -eq 1 ]]; then
        stamped_note="${GREEN}updated${NC}   install-metadata.json contract fields only (no surface changed, loom_commit kept at $prev_commit, #11680)"
    fi

    tmp="${meta}.tmp.$$"

    if command -v jq >/dev/null 2>&1; then
        if jq --arg v "$version" --arg c "$commit" --arg r "$today" --arg src "$remote" --arg q "$req" --arg n "$noop" --arg k "$keep_remote" --argjson h "$held_json" \
              '(if $n == "1" then . else .loom_version=$v | .loom_commit=$c | .last_resync=$r | (if $k == "1" then . else .loom_source_remote=$src end) end) | del(.loom_source) | if $q == "" then del(.requires_daemon) else .requires_daemon=$q end | if ($h | length) == 0 then del(.held_back) else .held_back=$h end' \
              "$meta" > "$tmp" 2>/dev/null && [[ -s "$tmp" ]]; then
            if jq -n -e --slurpfile a "$meta" --slurpfile b "$tmp" '$a == $b' >/dev/null 2>&1; then
                rm -f "$tmp"
                note "  $unchanged_note"
                return 0
            fi
            mv "$tmp" "$meta"
            note "  $stamped_note"
            return 0
        fi
        rm -f "$tmp"
    fi

    if command -v python3 >/dev/null 2>&1; then
        local py_rc=0
        META="$meta" VERSION="$version" COMMIT="$commit" TODAY="$today" REMOTE="$remote" REQ="$req" NOOP="$noop" KEEP_REMOTE="$keep_remote" HELD="$held_lines" \
           python3 - "$tmp" <<'PY' 2>/dev/null || py_rc=$?
import json, os, sys
with open(os.environ["META"]) as f:
    data = json.load(f)
orig = json.loads(json.dumps(data))
if os.environ["NOOP"] != "1":
    data["loom_version"] = os.environ["VERSION"]
    data["loom_commit"] = os.environ["COMMIT"]
    data["last_resync"] = os.environ["TODAY"]
    if os.environ["KEEP_REMOTE"] != "1":
        data["loom_source_remote"] = os.environ["REMOTE"]
data.pop("loom_source", None)
data.pop("requires_daemon", None)
if os.environ["REQ"]:
    data["requires_daemon"] = os.environ["REQ"]
held = [l for l in os.environ.get("HELD", "").split("\n") if l]
data.pop("held_back", None)
if held:
    data["held_back"] = held
if data == orig:
    sys.exit(10)
with open(sys.argv[1], "w") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
PY
        if [[ "$py_rc" -eq 10 ]]; then
            rm -f "$tmp"
            note "  $unchanged_note"
            return 0
        fi
        if [[ "$py_rc" -eq 0 && -s "$tmp" ]]; then
            mv "$tmp" "$meta"
            note "  $stamped_note"
            return 0
        fi
        rm -f "$tmp"
    fi

    warn "Skipped install-metadata.json re-stamp (need jq or python3). Surface sync still applied."
    return 0
}

prune_stale_manifest_entries
if [[ "$DRY_RUN" -ne 1 ]]; then
    restamp_metadata
fi

# ---------- refresh the Loom-managed .gitignore block (#4280) ----------
#
# The marker-delimited managed block in the consumer's .gitignore is written by
# `loom-daemon init` at install time and was NEVER refreshed by resync — so a
# repo installed by a stale binary (or before a pattern was added) keeps ignoring
# the old set forever, leaving newer runtime dirs (e.g. .loom/sweep-checkpoint/,
# .loom/worktrees-local/) untracked-and-unignored. The ephemeral-pattern list is
# single-sourced in the daemon (EPHEMERAL_PATTERNS), so we invoke the daemon's
# `update-gitignore` subcommand rather than duplicating the list in shell. A
# missing/too-old binary is a LOUD stderr warning, never a silent skip.

# ---------- ensure the install-metadata.json merge=ours driver (#4528) ----------
#
# .loom/install-metadata.json is a machine-local install stamp: every host's
# resync (the restamp_metadata step above) re-writes loom_version,
# loom_commit, and last_resync (plus loom_source, an absolute host-specific
# path) whenever its surfaces or version change (#11680: a run that changed
# nothing leaves it byte-identical). Because the file must stay tracked (it is the
# authoritative ownership manifest consumed by verify-install.sh and
# uninstall-loom.sh — see is_untracked_runtime_file() in verify-install.sh,
# which already treats its exact byte content as non-checksum-tracked
# runtime state), any two hosts that each commit a resync and then
# `git merge`/`git pull` the other's commit collide on this file, every
# time, on the exact same lines.
#
# The fix: a `merge=ours` attribute for the path in a Loom-managed marker
# block in .gitattributes (committed, shared) plus the `ours` driver enabled
# in LOCAL (never committed) git config -- `git config merge.ours.driver
# true` -- which git-attributes(5) requires a `merge=ours` attribute to be
# paired with. This is safe because the file is fully re-derived by the
# next resync regardless of which side "wins" a given merge conflict.
#
# Runs on every resync (including a fresh, non-dry-run first run on an
# existing install predating this fix) so existing hosts self-heal the
# first time they resync after upgrading past #4528, with no separate
# migration step required.

ensure_install_metadata_merge_driver() {
    local ga="$WRITE_ROOT/.gitattributes"
    local begin="# BEGIN LOOM-MANAGED (merge drivers, #4528)"
    local end="# END LOOM-MANAGED (merge drivers, #4528)"
    local rule=".loom/install-metadata.json merge=ours"
    local changed=0

    if [[ ! -f "$ga" ]] || ! grep -qF "$rule" "$ga" 2>/dev/null; then
        if [[ "$DRY_RUN" -eq 1 ]]; then
            note "  ${BOLD}would add${NC} .loom/install-metadata.json merge=ours rule to .gitattributes"
        else
            {
                [[ -s "$ga" ]] && printf '\n'
                printf '%s\n' "$begin"
                printf '%s\n' "# install-metadata.json is a machine-local install stamp (loom_version,"
                printf '%s\n' "# loom_commit, last_resync, loom_source) that every host's resync"
                printf '%s\n' "# re-writes -- always keep our side on a merge conflict; the file is"
                printf '%s\n' "# fully re-derived by the next resync regardless of which side \"wins\"."
                printf '%s\n' "$rule"
                printf '%s\n' "$end"
            } >> "$ga"
            changed=1
        fi
    fi

    local current
    current="$(consumer_checkout_git "$WRITE_ROOT" config --get merge.ours.driver 2>/dev/null || true)"
    if [[ "$current" != "true" ]]; then
        if [[ "$DRY_RUN" -eq 1 ]]; then
            note "  ${BOLD}would set${NC} local git config merge.ours.driver=true"
        else
            consumer_checkout_git "$WRITE_ROOT" config merge.ours.driver true 2>/dev/null || true
            changed=1
        fi
    fi

    if [[ "$changed" -eq 1 ]]; then
        note "  ${GREEN}configured${NC} install-metadata.json merge=ours driver (.gitattributes + local git config)"
    fi
}
ensure_install_metadata_merge_driver

# #5294: EPHEMERAL_PATTERNS is single-sourced in
# loom-daemon/src/init/post_init.rs. Extract the pattern list directly from
# that source file (not from a compiled binary) so refresh_gitignore_block can
# verify the freshly-regenerated .gitignore against ground truth, independent
# of which loom-daemon binary happened to write it. Best-effort: echoes
# nothing (not a failure) if $SOURCE_ROOT isn't a full checkout with the daemon
# crate present (e.g. a stripped-down install source).
_gitignore_source_ephemeral_patterns() {
    local post_init="$SOURCE_ROOT/loom-daemon/src/init/post_init.rs"
    [[ -f "$post_init" ]] || return 0
    awk '/pub const EPHEMERAL_PATTERNS/ { flag=1; next } flag && /^\];/ { exit } flag' "$post_init" \
        | sed -n -E 's/^[[:space:]]*"([^"]*)",?[[:space:]]*(\/\/.*)?$/\1/p'
}

# #13898: the stub-conditional companion list (STUB_WORKSPACE_PATTERNS in the
# same post_init.rs) — pnpm-artifact entries the managed block carries ONLY in
# a workspace whose root package.json is the loom-workspace stub. Parsed from
# source for the same ground-truth reason as _gitignore_source_ephemeral_patterns;
# same best-effort contract (echoes nothing without a full checkout).
_gitignore_source_stub_patterns() {
    local post_init="$SOURCE_ROOT/loom-daemon/src/init/post_init.rs"
    [[ -f "$post_init" ]] || return 0
    awk '/pub const STUB_WORKSPACE_PATTERNS/ { flag=1; next } flag && /^\];/ { exit } flag' "$post_init" \
        | sed -n -E 's/^[[:space:]]*"([^"]*)",?[[:space:]]*(\/\/.*)?$/\1/p'
}

# #13898: is $WRITE_ROOT's root package.json the loom-workspace stub? Uses the
# same "name" marker as resync_workspace_stub_version. Echoes "yes"/"no"; echoes
# "unknown" (which callers must treat as stand-down, never as "no") only when
# jq is absent from PATH -- the one case where the answer cannot be determined
# at all. Every shape the tool can reach is answered determinatively, matching
# the binary's workspace_uses_package_stub() (unwrap_or(false), post_init.rs):
# a missing package.json, one with no "name", and one jq fails to parse are
# all "no" (#14586: the unparseable case used to stand down as "unknown",
# disabling the whole #5294/#5991/#11323 stale-binary guard on a case the
# binary itself answers definitively as "not a stub"). Standing down on a
# genuine "unknown" remains right: stripping the stub entries without knowing
# would undo what a correct binary just wrote, while tolerating them costs at
# most one stale-extra pattern surviving until jq is available.
#
# #14586: the stub marker this reads must be TRACKED (committed) in
# $WRITE_ROOT for the other stub-detection sites to agree: the fleet export
# (workspace_resync.rs) and this script's --output detached-worktree checkout
# both see only tracked paths, so a stub repo whose package.json was never
# committed reads "no" there and regenerates the block without the stub
# entries on every cycle. The install writes and commits both files, so an
# untracked stub is not a state Loom produces -- and if you are ever tempted
# to read the marker from a tree other than the one that owns the .gitignore
# being written, that divergence is the failure mode you are reintroducing.
_gitignore_workspace_is_stub() {
    local pj="$WRITE_ROOT/package.json"
    [[ -f "$pj" ]] || { echo "no"; return 0; }
    if ! command -v jq >/dev/null 2>&1; then
        echo "unknown"
        return 0
    fi
    local name
    name="$(jq -r '.name // empty' "$pj" 2>/dev/null)" || { echo "no"; return 0; }
    [[ -z "$name" ]] && { echo "no"; return 0; }
    [[ "$name" == "loom-workspace" ]] && echo "yes" || echo "no"
}

# #5991: rewrite the Loom-managed `.gitignore` block in place from the given
# SOURCE pattern list (ground truth, independent of whichever loom-daemon
# binary wrote the block), preserving everything outside the block untouched.
# $1 is the block as previously extracted by the caller (used only to locate
# the exact begin/end marker lines and the header comment already present in
# the file -- NOT its pattern lines, which are fully replaced); the remaining
# args are the correct pattern list, in source declaration order. Returns 1
# (no write performed) if the markers can't be located in $1 or no patterns
# were given, so the caller can fall back to a coarser recovery.
_gitignore_restore_managed_block() {
    local block="$1"; shift
    local gitignore="$WRITE_ROOT/.gitignore"
    local begin_marker end_marker header
    begin_marker="$(head -n1 <<<"$block")"
    end_marker="$(tail -n1 <<<"$block")"
    header="$(sed -n '2p' <<<"$block")"
    [[ -n "$begin_marker" && -n "$end_marker" && -n "$header" ]] || return 1
    [[ "$#" -gt 0 ]] || return 1
    [[ -f "$gitignore" ]] || return 1

    local tmp
    tmp="$(mktemp "${gitignore}.XXXXXX")" || return 1
    local in_block=0 replaced=0 line pattern
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$in_block" -eq 0 && "$line" == "$begin_marker" ]]; then
            in_block=1
            replaced=1
            printf '%s\n' "$begin_marker" >>"$tmp"
            printf '%s\n' "$header" >>"$tmp"
            for pattern in "$@"; do
                printf '%s\n' "$pattern" >>"$tmp"
            done
            continue
        fi
        if [[ "$in_block" -eq 1 ]]; then
            if [[ "$line" == "$end_marker" ]]; then
                in_block=0
                printf '%s\n' "$end_marker" >>"$tmp"
            fi
            continue
        fi
        printf '%s\n' "$line" >>"$tmp"
    done <"$gitignore"

    if [[ "$replaced" -eq 1 ]]; then
        mv "$tmp" "$gitignore"
        return 0
    fi
    rm -f "$tmp"
    return 1
}

# #5294 / #5991 / #11323: verify the managed block `$bin update-gitignore` just
# wrote is EXACTLY the pattern list the CURRENT source declares, in order (git
# is last-match-wins, so the `!` negation's position matters). A `loom-daemon`
# binary older than the just-pulled source has EPHEMERAL_PATTERNS compiled in
# from whenever it was built, and `update-gitignore` exits 0 either way: it
# silently DROPS a pattern added since (05cf67e8 / 94fa30f2 reintroduced #5267's
# gitlink hazard that way, #5985) or re-ADDS one removed since (febfc4335
# re-added `.loom/concierge/`, #11323). Restore the block from source (else
# revert the file) so neither lands; no source list = cannot verify, no-op.
#
# #13898: the expected list is the source base list PLUS the stub-conditional
# patterns when $WRITE_ROOT is a loom-workspace stub repo -- without that, this
# check would classify the stub entries a correct binary just wrote as "extra"
# and strip them out of every stub repo on every resync. When stub detection is
# "unknown" (no jq) the whole check stands down instead of guessing: a wrong
# guess in either direction either strips correct entries or force-adds
# `/pnpm-lock.yaml` to a real Node repo's block (hiding its committed lockfile).
_gitignore_warn_if_stale() {
    local bin="$1" post_init="$SOURCE_ROOT/loom-daemon/src/init/post_init.rs" pattern block current wanted
    local -a missing=() extra=() source_patterns=() stub_patterns=()

    while IFS= read -r pattern; do [[ -n "$pattern" ]] && source_patterns+=("$pattern"); done < <(_gitignore_source_ephemeral_patterns)
    [[ "${#source_patterns[@]}" -gt 0 && -f "$WRITE_ROOT/.gitignore" ]] || return 0
    while IFS= read -r pattern; do [[ -n "$pattern" ]] && stub_patterns+=("$pattern"); done < <(_gitignore_source_stub_patterns)
    local stub_state
    stub_state="$(_gitignore_workspace_is_stub)"
    [[ "$stub_state" != "unknown" ]] || { note "  .gitignore stale-check skipped: jq not on PATH to read the workspace stub marker (#13898)"; return 0; }
    local -a expected=("${source_patterns[@]}")
    if [[ "$stub_state" == "yes" ]]; then
        expected+=("${stub_patterns[@]+"${stub_patterns[@]}"}")
    fi
    block="$(sed -n '/# >>> loom-managed/,/# <<< loom-managed/p' "$WRITE_ROOT/.gitignore")"
    [[ -n "$block" ]] || return 0
    current="$(sed '1,2d;$d' <<<"$block")"
    wanted="$(printf '%s\n' "${expected[@]}")"
    [[ "$current" != "$wanted" ]] || return 0
    for pattern in "${expected[@]}"; do grep -qxF -- "$pattern" <<<"$current" || missing+=("$pattern"); done
    while IFS= read -r pattern; do [[ -z "$pattern" ]] || grep -qxF -- "$pattern" <<<"$wanted" || extra+=("$pattern"); done <<<"$current"
    [[ "${#missing[@]}" -eq 0 ]] || warn "The resolved loom-daemon binary ($bin) regenerated .gitignore WITHOUT ${#missing[@]} pattern(s) that $post_init currently declares:"
    for pattern in ${missing[@]+"${missing[@]}"}; do warn "    $pattern"; done
    [[ "${#extra[@]}" -eq 0 ]] || warn "The resolved loom-daemon binary ($bin) regenerated .gitignore WITH ${#extra[@]} extra pattern(s) that $post_init no longer declares:"
    for pattern in ${extra[@]+"${extra[@]}"}; do warn "    $pattern"; done
    [[ "${#missing[@]}${#extra[@]}" != "00" ]] || warn "The resolved loom-daemon binary ($bin) regenerated .gitignore's managed block out of $post_init's order."
    warn "  '$bin' is likely older than the source just synced (#5294) — rebuild loom-daemon"
    warn "  (cargo build --release -p loom-daemon under $SOURCE_ROOT) and re-run resync-installed.sh."

    if _gitignore_restore_managed_block "$block" "${expected[@]}"; then
        warn "  ${GREEN}restored${NC} the missing pattern(s) and dropped the extra ones directly from $post_init so the regression cannot land (#5991, #11323)."
    elif consumer_checkout_git "$WRITE_ROOT" checkout -- .gitignore 2>/dev/null; then
        warn "  Could not rewrite the block in place — ${GREEN}reverted${NC} .gitignore to its last-committed state instead (#5991)."
    else
        warn "  ${RED}Could not restore or revert .gitignore${NC} — the regressed rewrite is still in place; fix manually before committing (#5991)."
    fi
}

EGRESS_BIN=""
refresh_gitignore_block() {
    local locate_lib bin
    locate_lib="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/locate-daemon-bin.sh"
    if [[ ! -f "$locate_lib" ]]; then
        warn ".gitignore refresh skipped: locate-daemon-bin.sh not found next to resync-installed.sh."
        warn "  Newer runtime paths may stay untracked-and-unignored until the next full install."
        return 0
    fi
    # shellcheck source=lib/locate-daemon-bin.sh
    # shellcheck disable=SC1091
    source "$locate_lib"
    # #5294: this resync runs specifically because source just changed, so for
    # THIS call only, hoist the resolver's normally-opt-in $LOOM_PREFER_REPO_BUILD=1
    # precedence (repo build ahead of PATH / the machine-level install) -- a
    # stale PATH/machine-level binary can predate a just-merged
    # EPHEMERAL_PATTERNS entry and silently drop it from the regenerated block
    # (exactly what happened in 05cf67e8, 34 minutes after #5280 added
    # `.claude/worktrees/`). An explicit $LOOM_DAEMON_BIN still wins regardless
    # -- loom_locate_daemon_bin checks it before this precedence tier. Scoped to
    # this one call via a subshell env override; the library's own default
    # (off) is unchanged for loom-daemon-start.sh and other production callers.
    bin="$(LOOM_PREFER_REPO_BUILD=1 loom_locate_daemon_bin "$SOURCE_ROOT")"
    if [[ -z "$bin" ]]; then
        warn "Could not refresh the Loom-managed .gitignore block: no loom-daemon binary resolved"
        warn "  (\$LOOM_DAEMON_BIN -> repo build under $SOURCE_ROOT -> 'loom-daemon' on PATH -> machine-level install)."
        warn "  Newer runtime paths (e.g. .loom/sweep-checkpoint/, .loom/worktrees-local/) may stay untracked-and-unignored."
        return 0
    fi
    EGRESS_BIN="$bin"   # reused by the labels migrate step below
    # `update-gitignore` has no dedicated --dry-run; on a dry run we only probe
    # that the subcommand exists (never writing), so the preview neither mutates
    # nor claims a refresh a pre-#4280 binary cannot perform.
    if [[ "$DRY_RUN" -eq 1 ]]; then
        if "$bin" update-gitignore --help >/dev/null 2>&1; then
            note "  ${BOLD}would refresh${NC} .gitignore (loom-managed block, via $bin)"
        else
            warn ".gitignore refresh unavailable: '$bin' has no 'update-gitignore' subcommand (rebuild the daemon)."
        fi
        return 0
    fi
    if "$bin" update-gitignore "$WRITE_ROOT" >/dev/null 2>&1; then
        note "  ${GREEN}refreshed${NC} .gitignore (loom-managed block, via $bin)"
    else
        warn ".gitignore refresh failed: '$bin update-gitignore' errored"
        warn "  (a pre-#4280 daemon lacks this subcommand — rebuild loom-daemon)."
        return 0
    fi
    # #5294: defense in depth -- verify the write actually landed every pattern
    # the source declares, even after preferring a repo build above (that repo
    # build itself might be stale, or absent so resolution fell through to
    # PATH/machine-level anyway).
    _gitignore_warn_if_stale "$bin"
}
refresh_gitignore_block

# ---------- audit: untracked-and-unignored paths under .loom/ (#4280, #5983) ----------
#
# After the block refresh, anything STILL surfacing as untracked-and-unignored
# under .loom/ needs a remedy -- but which remedy depends on what the path IS.
# A path under a pure-copy surface (.loom/hooks|scripts|roles|docs|runtimes|bin/)
# that still exists under the corresponding defaults/ subdirectory today is
# shipped payload: it arrived via resync from defaults/, so the fix is simply
# to commit it. A path matching that same pure-copy-surface *pattern* but with
# no defaults/ counterpart today is presumed retired -- removed from defaults/
# without ever being added to defaults/.loom-retired.list (#5981), so
# remove_retired_files() never got a chance to clean it up before this audit
# ran -- and committing it would permanently ship dead code into the consumer's
# tree (#6613). Anything outside the pure-copy-surface pattern entirely is
# presumed genuine Loom runtime state the EPHEMERAL_PATTERNS list does not yet
# cover (an enumerated list always trails reality) -- surface it as a warning
# so it can be added there, instead of silently dirtying the consumer's `git
# status` (or being swept into a commit by `git add -A`). `git status
# --porcelain` already excludes ignored files, so every `??` entry here is by
# definition untracked-and-unignored; tracked install-owned files never
# appear, and a path already shadowed by an overbroad gitignore pattern (the
# installer's separate OVERBROAD_LOOM_PATTERNS hard-fail,
# loom-daemon/src/init/post_init.rs) is ignored rather than untracked, so
# `git status` excludes it here too -- it is never double-reported.

audit_untracked_loom_paths() {
    [[ -d "$WRITE_ROOT/.loom" ]] || return 0
    local out
    # -uall (#17592): classify each file, as the staging recipe does
    # (#17432). A collapsed `?? <dir>/` entry names no file the source ships.
    out="$(consumer_checkout_git "$WRITE_ROOT" status --porcelain -uall -- .loom/ 2>/dev/null | sed -n 's/^?? //p')"
    [[ -z "$out" ]] && return 0

    # Classify every path up front -- each one lands in exactly one bucket --
    # before printing anything, so the remedy sections below never overlap.
    local p
    local -a payload_paths=()
    local -a retired_paths=()
    local -a runtime_paths=()
    while IFS= read -r p; do
        [[ -z "$p" ]] && continue
        if _is_loom_pure_copy_surface_path "$p"; then
            if _pure_copy_path_is_shipped "$p"; then
                payload_paths+=("$p")
            else
                retired_paths+=("$p")
            fi
        else
            runtime_paths+=("$p")
        fi
    done <<< "$out"

    if [[ "${#payload_paths[@]}" -gt 0 ]]; then
        warn "Untracked-and-unignored shipped Loom file(s) under .loom/ (these are payload, not runtime state -- commit them):"
        for p in "${payload_paths[@]}"; do
            printf '%b\n' "${YELLOW}    $p${NC}" >&2
        done
    fi

    if [[ "${#retired_paths[@]}" -gt 0 ]]; then
        warn "Untracked-and-unignored Loom file(s) under .loom/ matching a pure-copy surface, but with no defaults/ counterpart today (likely retired, not committed payload):"
        for p in "${retired_paths[@]}"; do
            printf '%b\n' "${YELLOW}    $p${NC}" >&2
        done
        warn "These look retired from defaults/ without a defaults/.loom-retired.list entry -- add one there (or delete the file directly if you are working from the source repo). Do NOT commit them."
    fi

    if [[ "${#runtime_paths[@]}" -gt 0 ]]; then
        warn "Untracked-and-unignored path(s) under .loom/ (not covered by the managed .gitignore block):"
        for p in "${runtime_paths[@]}"; do
            printf '%b\n' "${YELLOW}    $p${NC}" >&2
        done
        warn "If these are Loom runtime state, add them to EPHEMERAL_PATTERNS (loom-daemon/src/init/post_init.rs)."
    fi
}
audit_untracked_loom_paths

# ---------- guard-hook install check (#7761) ----------
#
# The per-file sync above already `chmod +x`es every hook it writes, so a lost
# executable bit self-heals HERE -- but only for hooks this run actually
# touched, and only reactively. Nothing verified the end state: that every hook
# the repo's .claude/settings.json WIRES is present and runnable. That gap is
# what made a missing/non-executable guard invisible until the moment a guard
# was needed and silently absent (#7761; the installed-guard surface drifting
# from defaults/hooks/ is a demonstrated failure mode -- #7416, #7423).
#
# Read-only by default, and best-effort like every other post-sync check: a
# broken guard install is reported (and carried into the exit code via
# GUARD_CHECK_BROKEN below), never a reason to abort a resync that has already
# fully applied. On a real (non---dry-run) resync it first tries --fix, which
# only ever restores an executable bit on a file that is already present.
#
# Dispatches onto whichever copy ended up installed at
# .loom/scripts/check-guards-installed.sh, falling back to the defaults/ source
# for the first run after upgrading past #7761 (when the installed copy is only
# being previewed, not yet on disk) -- the same resolution the label-drift check
# below uses.
GUARD_CHECK_SCRIPT="$WRITE_ROOT/.loom/scripts/check-guards-installed.sh"
if [[ ! -x "$GUARD_CHECK_SCRIPT" && -x "$DEFAULTS_DIR/scripts/check-guards-installed.sh" ]]; then
    GUARD_CHECK_SCRIPT="$DEFAULTS_DIR/scripts/check-guards-installed.sh"
fi
if [[ -x "$GUARD_CHECK_SCRIPT" ]]; then
    guard_output=""
    guard_rc=0
    guard_output="$("$GUARD_CHECK_SCRIPT" --root "$WRITE_ROOT" --quiet 2>&1)" || guard_rc=$?

    if [[ "$guard_rc" -ne 0 && "$DRY_RUN" -eq 0 ]]; then
        # Retry once with --fix: a present-but-not-executable hook is
        # repairable in place, and repairing it is strictly what this resync
        # was for. guard_rc is RESET first -- `|| guard_rc=$?` only assigns on
        # failure, so a successful retry would otherwise inherit the first
        # run's non-zero status and report a repair as a failure.
        guard_rc=0
        guard_output="$("$GUARD_CHECK_SCRIPT" --root "$WRITE_ROOT" --quiet --fix 2>&1)" || guard_rc=$?
    fi

    case "$guard_rc" in
        0)
            note "  ${GREEN}unchanged${NC} guard-hook install (every hook wired in .claude/settings.json is runnable)"
            # Runnable, but the checker still had a problem to report (#17668).
            [[ -z "$guard_output" ]] || printf '%b\n' "$guard_output" >&2
            ;;
        *)
            warn "BROKEN GUARD INSTALL: a hook wired in .claude/settings.json is missing or not executable. PreToolUse tool calls are DENIED in this workspace until it is repaired (#7761)."
            printf '%b\n' "$guard_output" | sed 's/^/    /' >&2
            GUARD_CHECK_BROKEN=1
            ;;
    esac
fi

# ---------- settings.json hook-wiring drift (#11033, #13787) ----------
#
# .claude/settings.json is repo-owned, but a Loom hook whose script is installed
# under .loom/hooks/ and is not wired is a silent hole (frenkel/2am ran only the
# Repo Skills guard, #13787). The upstream wiring is the (event, matcher, script)
# table in scripts/install/provision-hooks.sh, read from the source checkout next
# to DEFAULTS_DIR, else the machine checkout. A hook counts as wired only when
# some command under that event names the LOOM path ".loom/hooks/<script>": a
# bare script-name match let Repo Skills' .claude/skills/repo/hooks/
# guard-destructive.sh satisfy the check. A missing entry is added ADDITIVELY via
# the installer's own ensure_project_hook_wiring (other entries are never removed
# or reordered; idempotent). --dry-run, an ignored settings.json, or a failed
# write (e.g. a non-JSON file, left untouched) only warn.
_unwired_loom_hooks() {
    local settings="$1" lib="$2" i event matcher name
    # The table is read in a subshell: the library only defines functions and arrays.
    while IFS=$'\037' read -r event matcher name; do
        # Only hooks whose script is installed can be asserted as wired.
        [[ -f "$WRITE_ROOT/.loom/hooks/$name" ]] || continue
        jq -e --arg e "$event" --arg n ".loom/hooks/$name" \
            '[.hooks[$e][]?.hooks[]?.command | strings | select(contains($n))] | length > 0' \
            "$settings" >/dev/null 2>&1 || printf '    %s [%s] %s\n' "$event" "$matcher" "$name"
    done < <( ( source "$lib" 2>/dev/null || exit 0
                for i in "${!_PHOOK_NAMES[@]}"; do
                    printf '%s\037%s\037%s\n' "${_PHOOK_TYPES[i]}" "${_PHOOK_MATCHERS[i]}" "${_PHOOK_NAMES[i]}"
                done ) )
}
report_unwired_hooks() {
    local settings="$WRITE_ROOT/.claude/settings.json" lib unwired
    [[ -f "$settings" ]] && command -v jq >/dev/null 2>&1 || return 0
    is_ignored ".claude/settings.json" && return 0
    for lib in "$(dirname "$DEFAULTS_DIR")/scripts/install/provision-hooks.sh" \
               "${LOOM_HOME:-$HOME/.local/share/loom}/scripts/install/provision-hooks.sh"; do
        [[ -r "$lib" ]] && break
        lib=""
    done
    [[ -n "$lib" ]] || return 0
    unwired="$(_unwired_loom_hooks "$settings" "$lib")"
    [[ -n "$unwired" ]] || return 0
    if [[ "$DRY_RUN" -eq 0 ]]; then
        ( source "$lib" >/dev/null 2>&1 && ensure_project_hook_wiring "$WRITE_ROOT" >/dev/null 2>&1 ) || true
        local still
        still="$(_unwired_loom_hooks "$settings" "$lib")"
        if [[ -z "$still" ]]; then
            note "  ${GREEN}wired${NC} Loom hook(s) missing from .claude/settings.json (additive, #13787):"
            printf '%s\n' "$unwired" >&2
            return 0
        fi
        unwired="$still"
    fi
    warn "Loom hook(s) installed under .loom/hooks/ but not wired in .claude/settings.json (installed but not wired; file NOT modified):"
    printf '%s\n' "$unwired" >&2
}
report_unwired_hooks

# ---------- forge merge-configuration check (#9287) ----------
#
# merge-pr.sh can only merge when the repository's allow_* merge flags and
# every active branch ruleset's allowed_merge_methods / required_linear_history
# leave it a usable method. That configuration lives on the forge, outside
# anything this resync syncs, and when it is wrong every merge 405s several
# phases downstream (#9287: this repo's own ruleset allowed only squash while
# the repo allowed only merge commits). check-merge-config.sh reports it here.
#
# Advisory and READ-ONLY: it never writes a ruleset or a repo setting, always
# exits 0, and prints nothing when there is nothing to report (a repo with no
# ruleset sees no new output). Only its stdout -- findings and "could not
# determine" notes -- is shown; its skip notes (no loom-daemon, an older one)
# go to stderr and are dropped. It never affects this resync's exit code.
#
# Same resolution as the guard-hook check above: the installed copy first,
# the defaults/ source on the first run after upgrading past #9287. Runs from
# REPO_ROOT (not WRITE_ROOT, which --output may point at a preview directory)
# so the forge repository is resolved from the real checkout.
MERGE_CHECK_SCRIPT="$WRITE_ROOT/.loom/scripts/check-merge-config.sh"
if [[ ! -x "$MERGE_CHECK_SCRIPT" && -x "$DEFAULTS_DIR/scripts/check-merge-config.sh" ]]; then
    MERGE_CHECK_SCRIPT="$DEFAULTS_DIR/scripts/check-merge-config.sh"
fi
if [[ -x "$MERGE_CHECK_SCRIPT" ]]; then
    merge_output="$(cd "$REPO_ROOT" && "$MERGE_CHECK_SCRIPT" 2>/dev/null)" || true
    if [[ -n "$merge_output" ]]; then
        printf '%b\n' "${YELLOW}[resync] Forge merge configuration (advisory, read-only -- nothing was changed):${NC}"
        printf '%s\n' "$merge_output" | sed 's/^/    /'
    fi
fi

# ---------- forge label drift check + safe auto-create (#6716) ----------
#
# .github/labels.yml is kept current by the scripts resync above, but nothing
# previously re-checked whether the TARGET FORGE REPO's LIVE label set still
# matched it after install -- a repo can drift silently forever (kicad-tools
# was missing 3 loom:operator* labels, corrupting a downstream operator
# census tool's bucketing, #6716). sync-labels.sh's --check mode (added
# alongside this) is read-only: it reports every declared label that is
# MISSING or STALE (present, wrong color/description), plus any UNKNOWN
# EXTRA -- a live loom:-prefixed label absent from labels.yml, reported but
# NEVER deleted. The fix is a FORGE (remote) write, so it is opt-in (#10770):
# drift is always reported, but the mutating run happens only with
# --sync-labels / LOOM_RESYNC_SYNC_LABELS=1; otherwise the exact command is
# printed. When opted in on a real (non---dry-run) resync, this
# invokes the ALREADY-EXISTING mutating sync-labels.sh run to fix it --
# additive-only (no --prune-defaults passed), so nothing is ever deleted or
# renamed; it only creates what's missing and refreshes what's stale.
#
# Dispatches onto whichever sync-labels.sh ended up installed at
# .loom/scripts/sync-labels.sh by the "walk scripts" resync earlier in this
# run (not a hard-coded defaults/ path), so a repo that pins a customized
# copy via .loom/resync-ignore is checked against ITS OWN sync-labels.sh, not
# a bypassed one.
#
# Best-effort, like the .gitignore refresh above: any forge/lookup failure
# (no git remote, gh missing/unauthenticated, misconfigured Gitea) is a loud
# warning, never a script-aborting failure -- every other surface has already
# fully synced by the time this runs. A repo with no .github/labels.yml (or
# no sync-labels.sh to check with, even after the fallback below) is
# silently skipped -- nothing to check.
#
# Falls back to the SOURCE copy ($DEFAULTS_DIR/scripts/sync-labels.sh) when
# no installed copy exists yet (or it isn't executable) -- e.g. the very
# first --dry-run preview after upgrading past #6716 only PREVIEWS installing
# .loom/scripts/sync-labels.sh (see the "walk scripts" resync above), so it
# is not actually present on disk to invoke yet. WORKTREE_PATH is still
# pinned to $WRITE_ROOT either way (sync-labels.sh cd's into it before doing
# anything), so this fallback never points the check at the wrong repo's
# labels.yml -- only at a different (but functionally current) copy of the
# checking script itself.
LABELS_SYNC_SCRIPT="$WRITE_ROOT/.loom/scripts/sync-labels.sh"
if [[ ! -x "$LABELS_SYNC_SCRIPT" && -x "$DEFAULTS_DIR/scripts/sync-labels.sh" ]]; then
    LABELS_SYNC_SCRIPT="$DEFAULTS_DIR/scripts/sync-labels.sh"
fi
if [[ -f "$WRITE_ROOT/.github/labels.yml" && -x "$LABELS_SYNC_SCRIPT" ]]; then
    check_output=""
    check_rc=0
    check_output="$("$LABELS_SYNC_SCRIPT" --check -- "$WRITE_ROOT" 2>&1)" || check_rc=$?

    case "$check_rc" in
        0)
            note "  ${GREEN}unchanged${NC} forge labels (live label set matches .github/labels.yml)"
            ;;
        3)
            printf '%b\n' "${YELLOW}[resync] Forge label drift detected (.github/labels.yml vs live):${NC}"
            printf '%b\n' "$check_output" | sed 's/^/    /'
            if [[ "$DRY_RUN" -eq 1 && "$SYNC_LABELS" -eq 1 ]]; then
                printf '%b\n' "  ${BOLD}would run${NC} sync-labels.sh (FORGE/remote write) to create the missing/refresh the stale labels listed above (additive only, never deletes)"
                N_UPDATED=$((N_UPDATED + 1))
            elif [[ "$DRY_RUN" -eq 1 ]]; then
                printf '%b\n' "  ${BOLD}not applied${NC} -- a real run would NOT write to the forge without ${BOLD}--sync-labels${NC} (it would create/refresh the labels listed above, additive only)"
            elif [[ "$SYNC_LABELS" -ne 1 ]]; then
                printf '%b\n' "  ${BOLD}not applied${NC} -- forge label writes are opt-in; nothing was changed on the forge. apply with: ${BOLD}./.loom/scripts/sync-labels.sh${NC}  (or re-run resync with ${BOLD}--sync-labels${NC})"
            else
                sync_output=""
                sync_rc=0
                sync_output="$("$LABELS_SYNC_SCRIPT" -- "$WRITE_ROOT" 2>&1)" || sync_rc=$?
                if [[ "$sync_rc" -eq 0 ]]; then
                    printf '%b\n' "  ${GREEN}updated${NC}   forge labels (created missing / refreshed stale labels via sync-labels.sh)"
                    N_UPDATED=$((N_UPDATED + 1))
                else
                    warn "sync-labels.sh could not fully apply the label fix (exit $sync_rc) -- live labels may still be missing/stale"
                    printf '%b\n' "$sync_output" | sed 's/^/    /' >&2
                fi
            fi
            ;;
        4)
            # Benign: the forge was unreachable (no gh auth, no remote, a
            # misconfigured Gitea). The check did not run, but nothing is
            # wrong with the check itself, so this stays a soft skip.
            warn "Could not reach the forge to check label drift. Surface sync still applied."
            printf '%b\n' "$check_output" | sed 's/^/    /' >&2
            LABEL_CHECK_SKIPPED=1
            ;;
        *)
            # Anything else means sync-labels.sh itself failed -- a crash, a
            # bash incompatibility, a typo. Previously indistinguishable from
            # the case above, and absorbed into a clean exit 0 (#7745), which
            # is how a broken check went unnoticed on every macOS resync for
            # weeks. Surface it as a defect and carry it into the exit code.
            warn "Forge label drift check FAILED to run (sync-labels.sh --check exited $check_rc). This is a defect in the check, not an unreachable forge. Surface sync still applied, but labels were NOT verified."
            printf '%b\n' "$check_output" | sed 's/^/    /' >&2
            LABEL_CHECK_BROKEN=1
            ;;
    esac
fi

# ---------- retired forge label migration: PREVIEW ONLY (#11511) ----------
#
# Labels Loom retires (defaults/labels.json `retired`, #11513) stay on every
# other repo's forge, on open items too, because the additive step above never
# deletes or relabels. `loom-daemon labels migrate` is what moves open items
# onto the replacements and deletes the retired labels -- an irreversible
# forge write (a deleted label vanishes from closed items too), so resync only
# ever runs its read-only dry run, never --apply (#10770: resync's forge
# writes stay opt-in). When anything is pending it prints the report and the
# exact command the operator runs to apply it. Reuses the daemon resolved for
# the .gitignore refresh; an older daemon without the verb is skipped quietly.
if [[ -n "$EGRESS_BIN" && -f "$WRITE_ROOT/.github/labels.yml" ]] && "$EGRESS_BIN" labels migrate --help >/dev/null 2>&1; then
    migrate_rc=0; migrate_output="$(cd "$REPO_ROOT" && "$EGRESS_BIN" labels migrate 2>&1)" || migrate_rc=$?
    if [[ "$migrate_rc" -ne 0 ]]; then
        printf '%b\n' "${YELLOW}[resync] Retired forge labels pending migration (dry run, read-only -- nothing was changed):${NC}"
        printf '%s\n' "$migrate_output" | sed 's/^/    /'
        [[ "$migrate_rc" -ne 3 ]] || printf '%b\n' "  apply with: ${BOLD}(cd $REPO_ROOT && loom-daemon labels migrate --apply)${NC}  (or: .loom/scripts/sync-labels.sh --migrate-retired)"
    fi
fi

# ---------- shared: classify this run's working-tree dirt (#9141) ----------
#
# ONE `git status --porcelain` walk of WRITE_ROOT, classified into three
# buckets that every staging recipe printed below is built from:
#
#   RESYNC_DIRT_PATHS    the ALLOWLIST — paths this run's managed surfaces
#                        cover (plus the re-stamped install-metadata.json).
#                        The ONLY thing any printed `git add` may name.
#   RESYNC_RETIRED_PATHS pure-copy-surface-shaped paths with no defaults/
#                        counterpart today (#6613) that this run did not
#                        delete itself: never committed. A tracked file the
#                        retirement pass removed this run has no counterpart
#                        either, but its deletion IS this run's output, so it
#                        goes to RESYNC_DIRT_PATHS instead (#15519).
#   RESYNC_FOREIGN_DIRT  1 when anything else is dirty — a genuine operator
#                        edit, or (the case this exists for) a credential
#                        path such as a token-pool copy at
#                        `.loom/tokens.shadow-disabled-<ts>/`.
#
# #9141: the printed --output recipe used to be `git add -A -- . ':!<each
# credential path>'` — an EXCLUSION list, which stages every path nobody
# thought to list. That is the shape of command behind commit a9da48c2, which
# swept an entire token-pool sibling directory (21 live `.token` files, a
# `.ranking`, a `.rotation_cursor`) into a resync commit because the exclusion
# named `.loom/tokens` and the copy lived at `.loom/tokens.shadow-disabled-
# <ts>/`. The classification here is an allowlist in the other direction: a
# path only reaches RESYNC_DIRT_PATHS by MATCHING a managed surface, so a
# credential path at any name — listed or not, predicted or not — lands in
# RESYNC_FOREIGN_DIRT and can never be staged. That is a structural guarantee
# rather than a list to keep current, which is what both #7818 and #9046
# showed a list cannot be.
#
# Resolved at most once per run: nothing between the two call sites below
# mutates the tree.
RESYNC_DIRT_PATHS=()
RESYNC_RETIRED_PATHS=()
RESYNC_FOREIGN_DIRT=0
RESYNC_DIRT_COLLECTED=0

# _resync_removed_this_run <repo-relative-path> -> succeeds when the
# retirement pass deleted that path in THIS run (#15519). Indexed array +
# linear membership test rather than `declare -A`, for bash 3.2 (#7749), and
# the empty array is expanded the `set -u`-safe way (see _pin_was_hit()).
_resync_removed_this_run() {
    local needle="$1" e
    for e in ${RESYNC_REMOVED_PATHS[@]+"${RESYNC_REMOVED_PATHS[@]}"}; do
        [[ "$e" == "$needle" ]] && return 0
    done
    return 1
}

# #16396: whether `path` (repo-relative) is one of this run's migration
# outputs -- see RESYNC_MIGRATED_PATHS.
_resync_migrated_this_run() {
    local needle="$1" e
    for e in ${RESYNC_MIGRATED_PATHS[@]+"${RESYNC_MIGRATED_PATHS[@]}"}; do
        [[ "$e" == "$needle" ]] && return 0
    done
    return 1
}

collect_resync_dirt() {
    [[ "$RESYNC_DIRT_COLLECTED" -eq 1 ]] && return 0
    RESYNC_DIRT_COLLECTED=1
    RESYNC_DIRT_PATHS=()
    RESYNC_RETIRED_PATHS=()
    RESYNC_FOREIGN_DIRT=0

    # NUL-delimited status (#15519 review): the default porcelain form
    # C-quotes a path with a non-ASCII byte
    # (`".loom/docs/caf\303\251.md"`), which no longer equals the literal
    # path `remove_retired_files()` recorded. `-z` emits every path verbatim.
    #
    # `-uall` (#17432): every untracked file is listed itself. The default
    # `-unormal` collapses a directory no file of which is tracked into one
    # `?? <dir>/` entry, hiding individual paths such as the first
    # `.agents/hooks.json`. Classify each file using the ownership rules for
    # its surface so a consumer file beside that output still stays unstaged.
    local line path src excluded i
    local -a status_records=()
    while IFS= read -r -d '' line; do
        [[ -n "$line" ]] || { err "Could not inventory the resync worktree."; exit 1; }
        status_records+=("$line")
    done < <(consumer_checkout_git "$WRITE_ROOT" status --porcelain=v1 --no-renames -z -uall || printf '\0')
    [[ "${#status_records[@]}" -gt 0 ]] || return 0

    # Classify checkout-hook dirt and pinned files in one pass. Bash 3.2 has
    # no associative arrays. %q makes each pathname one unambiguous awk key,
    # even for embedded newlines. Only numeric record indices come back.
    if [[ "${#RESYNC_FOREIGN_INPUT_PATHS[@]}" -gt 0 ]]; then
        excluded="$(
            {
                printf 'F%q\n' "${RESYNC_FOREIGN_INPUT_PATHS[@]}"
                printf 'S%q\n' "${status_records[@]#???}"
            } | awk '/^F/ { seen[substr($0, 2)] = 1; next }
                     { if (substr($0, 2) in seen) print i + 0; i++ }'
        )" || { err "Could not classify the resync worktree."; exit 1; }
        for i in $excluded; do
            unset 'status_records[i]'
            RESYNC_FOREIGN_DIRT=1
        done
    fi

    for line in ${status_records[@]+"${status_records[@]}"}; do
        path="${line:3}"
        # #16396: a path this run's migration wrote (either half of a move)
        # is its own output, whatever directory it sits in -- checked before
        # the pure-copy-surface branch, which would read the emptied legacy
        # path as a retirement and leave the move half-committed.
        if [[ -n "${RESYNC_MIGRATED_PATHS[0]+x}" ]] && _resync_migrated_this_run "$path"; then
            RESYNC_DIRT_PATHS+=("$path")
            continue
        fi
        if _is_loom_pure_copy_surface_path "$path"; then
            # #6613 (mirrored from audit_untracked_loom_paths() above): a path
            # matching the pure-copy-surface *pattern* with no defaults/
            # counterpart today is presumed retired-but-unlisted, not shipped
            # payload -- committing it would permanently ship dead code, so it
            # is excluded from the commit suggestion below instead.
            # #17592: "counterpart" means a file the copy walk ships, so a
            # consumer's own file beside an untracked or ignored source is
            # never recommended for staging.
            if _pure_copy_path_is_shipped "$path"; then
                RESYNC_DIRT_PATHS+=("$path")
            elif _resync_removed_this_run "$path"; then
                # #15519: no counterpart because THIS run just retired it.
                # The line is the deletion of a tracked file the run itself
                # deleted, i.e. this run's output: a recipe that leaves it out
                # commits the resync with the retired file still in it. A
                # stray, or a deletion older than this run, is not in the
                # list and stays excluded exactly as before.
                RESYNC_DIRT_PATHS+=("$path")
            else
                RESYNC_RETIRED_PATHS+=("$path")
            fi
            continue
        fi
        case "$path" in
            .agents/hooks.json)
                if [[ -n "$RESYNC_AGENTS_HOOKS_BLOB" && -f "$WRITE_ROOT/$path" \
                    && ! -L "$WRITE_ROOT/.agents" && ! -L "$WRITE_ROOT/$path" \
                    && "$(consumer_checkout_git "$WRITE_ROOT" hash-object --no-filters -- "$path" 2>/dev/null)" == "$RESYNC_AGENTS_HOOKS_BLOB" ]]; then
                    RESYNC_DIRT_PATHS+=("$path")
                else
                    RESYNC_FOREIGN_DIRT=1
                fi
                ;;
            .agents/skills/*)
                # A skill tree can hold consumer-authored or detached files.
                # A surviving file must belong to the shipped inventory and
                # match its contents; a deletion must come from this run's
                # retirement pass.
                src="$DEFAULTS_DIR/$path"
                if { agent_skill_is_shipped "${path#.agents/skills/}" \
                    && [[ -f "$src" && -f "$WRITE_ROOT/$path" && ! -L "$WRITE_ROOT/$path" ]] \
                    && cmp -s "$src" "$WRITE_ROOT/$path"; } \
                    || { [[ "${line:0:2}" == *D* && ! -e "$WRITE_ROOT/$path" && ! -L "$WRITE_ROOT/$path" ]] \
                    && _resync_removed_this_run "$path"; }; then
                    RESYNC_DIRT_PATHS+=("$path")
                else
                    RESYNC_FOREIGN_DIRT=1
                fi
                ;;
            .claude/commands/loom/*|.claude/agents/*)
                # #17592: an untracked file here is resync output only when
                # the copy walk ships its source.
                if [[ "${line:0:2}" != "??" ]] || loom_source_ships "$path"; then
                    RESYNC_DIRT_PATHS+=("$path")
                else
                    RESYNC_FOREIGN_DIRT=1
                fi
                ;;
            .loom/AGENTS.md)
                if [[ "$RESYNC_GUIDE_CREATED" -eq 1 && "${line:0:2}" == '??' \
                    && -f "$WRITE_ROOT/$path" && ! -L "$WRITE_ROOT/$path" && ! -x "$WRITE_ROOT/$path" ]] \
                    && cmp -s "$DEFAULTS_DIR/$path" "$WRITE_ROOT/$path"; then
                    RESYNC_DIRT_PATHS+=("$path")
                else
                    RESYNC_FOREIGN_DIRT=1
                fi
                ;;
            .claude/README.md|.github/CONFIGURATION.md|.loom/README.md|.github/labels.yml|.loom/install-metadata.json|.loom/CLAUDE.md|.gitattributes|.gitignore|.loom/pricing.json)
                RESYNC_DIRT_PATHS+=("$path")
                ;;
            *)
                RESYNC_FOREIGN_DIRT=1
                ;;
        esac
    done
    return 0
}

# Bash quoting preserves argument boundaries. Git must also treat every
# argument as a literal filename (a shipped name can contain brackets).
_resync_stage_command() {
    printf 'git --literal-pathspecs add --'
    printf ' %q' "$@"
}

# ---------- hint: stage + commit resync-only dirt (#4332) ----------
#
# In the loom source repo itself (DEFAULTS_DIR resolved locally, i.e. this
# repo tracks its own installed surfaces under git), a resync that changed
# tracked files leaves the tree dirty until that dirt is committed — and
# `main_health_gate.rs`'s dirty-tree check (#4332) only recognizes it as safe
# *resync* dirt (ignorable, not an operator edit worth halting the gate for),
# it never commits on the operator's behalf. Print the exact command so this
# doesn't linger as a standing "not evaluated (dirty-tree)" skip. Cheap and
# best-effort: only fires when every dirty/untracked path is one this run's
# surfaces cover (or the re-stamped install-metadata.json); any other dirt
# (a genuine operator edit) suppresses the hint entirely.
suggest_commit_if_resync_only_dirt() {
    [[ "$REPO_ROOT/defaults" == "$DEFAULTS_DIR" ]] || return 0
    collect_resync_dirt

    # Non-resync dirt present — do not suggest a commit that would also stage
    # an unrelated (possibly operator, possibly credential-bearing) change.
    [[ "$RESYNC_FOREIGN_DIRT" -eq 1 ]] && return 0

    local path
    if [[ "${#RESYNC_RETIRED_PATHS[@]}" -gt 0 ]]; then
        warn "Untracked-and-unignored file(s) matching a pure-copy surface, but with no defaults/ counterpart today (likely retired, not committed payload) -- excluded from the commit suggestion below:"
        for path in "${RESYNC_RETIRED_PATHS[@]}"; do
            printf '%b\n' "${YELLOW}    $path${NC}" >&2
        done
        warn "These look retired from defaults/ without a defaults/.loom-retired.list entry -- add one there (or delete the file directly if you are working from the source repo). Do NOT commit them."
    fi

    # Output worktrees have their own index check and commit recipe below.
    [[ -z "$OUTPUT_DIR" && "${#RESYNC_DIRT_PATHS[@]}" -gt 0 ]] || return 0

    echo ""
    local stage_command
    stage_command="$(_resync_stage_command "${RESYNC_DIRT_PATHS[@]}")"
    if [[ -n "${RESYNC_MIGRATED_PATHS[0]+x}" ]]; then
        note "${BLUE}[resync] Review the migrated consumer files and stage these paths on your PR branch:${NC}"
        printf '    %s\n' "$stage_command"
    else
        if [[ "$QUIET" -eq 0 ]]; then
            printf "%b[resync] The tree is dirty with only resync output above (would be: %s) — land it so the main-health gate doesn't skip on it. This commits AND pushes (never rebasing or bypass-pushing — see .loom/docs/troubleshooting.md \"Landing a resync commit on the primary clone (#6646)\"):%b\n" "$BLUE" "$stage_command" "$NC"
        fi
        local land_cmd="./.loom/scripts/land-resync-commit.sh"
        # An unstamped install cannot recover the release, so name the source.
        if [[ "$RESYNC_GUIDE_CREATED" -eq 1 && ! -e "$REPO_ROOT/.loom/install-metadata.json" ]]; then
            land_cmd+=" --source $(printf '%q' "$(dirname "$DEFAULTS_DIR")")"
        fi
        printf '%b\n' "    ${BOLD}${land_cmd}${NC}"
    fi
}
[[ "$DRY_RUN" -eq 1 || "$N_FAILED" -gt 0 || "$N_BLOCKED" -gt 0 ]] || suggest_commit_if_resync_only_dirt

# ---------- next steps for output-dir staging mode (#6106) ----------
#
# Always fires (independent of the loom-source-repo-only dirty-tree hint
# above, which suggest_commit_if_resync_only_dirt gates on DEFAULTS_DIR ==
# $REPO_ROOT/defaults — a condition a general consumer repo's --output run
# would never satisfy) whenever --output produced a real, successful,
# non-dry-run staging worktree, so the operator always gets a concrete "what
# do I do with this now" regardless of repo layout.
print_output_mode_next_steps() {
    [[ -n "$OUTPUT_DIR" && "$STAGING_WORKTREE_CREATED" -eq 1 ]] || return 0
    [[ "$DRY_RUN" -eq 1 ]] && return 0
    [[ "$N_FAILED" -gt 0 ]] && return 0
    [[ "$N_BLOCKED" -gt 0 ]] && return 0

    # #9141: the staging recipe is an ALLOWLIST of what this run actually
    # wrote, never `git add -A` with a credential exclusion list. The old
    # recipe excluded the six then-known credential paths and staged
    # everything else -- which is precisely how commit a9da48c2 shipped a
    # whole `.loom/tokens.shadow-disabled-<ts>/` copy (21 live `.token`
    # files): the exclusion named `.loom/tokens`, and nobody had thought to
    # list its sibling. An allowlist has no "everything else" to leak, so it
    # needs no list of credential paths to stay current -- which is the one
    # property both the #7818 and #9046 incidents proved a list cannot have.
    collect_resync_dirt

    echo ""
    note "${GREEN}${BOLD}[resync] Complete resync staged — the primary checkout at $REPO_ROOT was never touched.${NC}"
    note "  staging base: $STAGING_BASE_SHA ($STAGING_BASE_DESC)"
    # An ordinary git commit includes everything already in the index. A
    # checkout hook may have staged consumer files, even an earlier version
    # of a file resync subsequently updated. Leave the index for inspection.
    if ! consumer_checkout_git "$OUTPUT_DIR" diff --cached --quiet --no-ext-diff --ignore-submodules=none HEAD --; then
        warn "Commit recipe withheld. Review the staging worktree's existing index and working tree:"
        printf '    git -C %q diff --cached\n    git -C %q diff\n' "$OUTPUT_DIR" "$OUTPUT_DIR"
        return 0
    fi
    note "Review the changes in the staging worktree:"
    printf '    %bcd %q%b\n' "$BOLD" "$OUTPUT_DIR" "$NC"
    printf '%b\n' "    ${BOLD}git status${NC}   # confirm only expected resync output is dirty"
    if [[ "${#RESYNC_DIRT_PATHS[@]}" -eq 0 ]]; then
        note "    (no resync output to commit)"
    else
        printf '    %b%s%b\n' "$BOLD" "$(_resync_stage_command "${RESYNC_DIRT_PATHS[@]}")" "$NC"
        printf '%b\n' "    ${BOLD}git commit -m 'chore: resync installed Loom surfaces'${NC}"
        # Creating the branch runs post-checkout again. Do that after the
        # commit so a hook cannot insert new staged content into the recipe.
        printf '%b\n' "    ${BOLD}git checkout -b chore/resync-installed-$(date +%Y%m%d)${NC}"
        printf '%b\n' "    ${BOLD}git push -u origin HEAD${NC}   # then open a PR"
    fi
    if [[ "$RESYNC_FOREIGN_DIRT" -eq 1 ]]; then
        warn "The staging worktree also holds path(s) OUTSIDE the resync-managed surfaces (see its \`git status\`)."
        warn "  They are deliberately absent from the \`git add\` above. Do NOT widen it to \`git add -A\` or \`git add .\`:"
        warn "  an untracked credential copy (e.g. .loom/tokens.<something>/) is exactly what that sweeps in (#9141)."
    fi
    if [[ "${#RESYNC_DIRT_PATHS[@]}" -gt 0 && "$STAGING_BASE_SHA" != "$INVOKING_HEAD_SHA" && -n "$INVOKING_HEAD_SHA" ]]; then
        note "The staging base is NOT the HEAD you invoked this from ($INVOKING_HEAD_SHA), so the commit you make above will not fast-forward onto it. Bring it over with:"
        printf '%b\n' "    ${BOLD}git -C $WORKTREE_TOP cherry-pick <the sha you just committed>${NC}   # BEFORE removing the staging worktree"
    fi
    note "When finished, remove the disposable staging worktree (from the primary checkout, not from inside it):"
    printf '%b\n' "    ${BOLD}git -C $REPO_ROOT worktree remove $OUTPUT_DIR${NC}"
}
print_output_mode_next_steps

# #6515: report dead resync-ignore pins before the summary, in both --dry-run
# and a real apply — every is_ignored() call site above has already run by
# this point, so SEEN_RELS/PIN_HIT are complete for this walk.
report_dead_pins

# ---------- summary ----------

echo ""
if [[ "$DRY_RUN" -eq 1 ]]; then
    # #6106: a preview must leave no residue — remove the staging worktree
    # (created only as this preview's target) before either exit path below.
    remove_staging_worktree
    if [[ "$N_UPDATED" -gt 0 || "$N_REMOVED" -gt 0 || "$N_BLOCKED" -gt 0 ]]; then
        printf '%b\n' "${YELLOW}${BOLD}[resync] DRY RUN: ${N_UPDATED} file(s) would be updated, ${N_REMOVED} would be removed, ${N_UNCHANGED} unchanged, ${N_SKIPPED} skipped, ${N_BLOCKED} blocked (needs --force, see above).${NC}"
        printf '%b\n' "${YELLOW}Run without --dry-run to apply.${NC}"
        exit 2
    fi
    printf '%b\n' "${GREEN}[resync] DRY RUN: already in sync (${N_UNCHANGED} unchanged, ${N_SKIPPED} skipped).${NC}"
    exit 0
fi

# #6138: past this point both remaining outcomes (a partial refresh below, or
# a clean success at the bottom of the script) intentionally leave a
# completed staging worktree in place for the operator to inspect/commit
# from — so the EXIT-trap cleanup installed above must stand down here rather
# than remove it out from under them.
[[ -n "$OUTPUT_DIR" ]] && KEEP_STAGING_WORKTREE=1

# #7864: a blocked file ALSO makes the refresh PARTIAL — the local-divergence
# protection deliberately withheld an update rather than silently reverting
# what looks like a local fix. Report it distinctly from N_FAILED (this is
# not a copy/rename error; it's a review gate) but exit non-zero either way,
# same as N_FAILED, so nothing is silently swallowed into a success summary.
if [[ "$N_BLOCKED" -gt 0 ]]; then
    printf '%b\n' "${RED}${BOLD}[resync] BLOCKED: ${N_BLOCKED} file(s) look like a local fix and were NOT overwritten (see WARN above for each).${NC}"
    printf '%b\n' "${RED}Needs your review before proceeding:${NC}"
    for blocked_rel in "${BLOCKED_RELS[@]}"; do
        printf '%b\n' "${RED}    $blocked_rel${NC}"
    done
    printf '%b\n' "${YELLOW}Review the diff for each, then re-run with --force once you've confirmed the removal is intentional (e.g. the fix landed upstream too).${NC}"
fi

# A failed file makes the refresh PARTIAL — say so explicitly and exit non-zero
# rather than folding it into a success summary (#4669). Nothing is ever left
# half-written (every copy is staged off to the side and renamed), so the
# recovery is simply "fix the cause, re-run".
if [[ "$N_FAILED" -gt 0 ]]; then
    printf '%b\n' "${RED}${BOLD}[resync] PARTIAL REFRESH: ${N_FAILED} file(s) could NOT be synced (${N_UPDATED} updated, ${N_REMOVED} removed, ${N_UNCHANGED} unchanged, ${N_SKIPPED} skipped).${NC}"
    printf '%b\n' "${RED}Failed to sync:${NC}"
    for failed_rel in "${FAILED_RELS[@]}"; do
        printf '%b\n' "${RED}    $failed_rel${NC}"
    done
    printf '%b\n' "${YELLOW}This install is now MIXED: the ${N_UPDATED} file(s) reported above are current, the failed ones are still stale.${NC}"
    printf '%b\n' "${YELLOW}No file was left half-written (each copy is staged beside its destination and renamed atomically),${NC}"
    printf '%b\n' "${YELLOW}so fixing the cause (permissions, disk space, read-only mount) and re-running completes the refresh.${NC}"
    if [[ -n "$OUTPUT_DIR" && "$STAGING_WORKTREE_CREATED" -eq 1 ]]; then
        printf '%b\n' "${YELLOW}The staging worktree at $OUTPUT_DIR was left in place (not removed) so you can inspect it.${NC}"
    fi
    exit 1
fi

# #7864: a blocked file must never fall through into the success summary below.
# #14434: it exits 3, not 1 -- the run applied everything else (and stamped
# install-metadata.json with `held_back`), so a caller must be able to tell
# "review these files" from a real error (1, the N_FAILED path above).
if [[ "$N_BLOCKED" -gt 0 ]]; then
    if [[ -n "$OUTPUT_DIR" && "$STAGING_WORKTREE_CREATED" -eq 1 ]]; then
        printf '%b\n' "${YELLOW}The staging worktree at $OUTPUT_DIR was left in place (not removed) so you can inspect it.${NC}"
    fi
    exit 3
fi

# (the #5980 crash-detection marker was already cleared, right after N_FAILED
# was finalized, above — this is just a defensive no-op re-assertion in case a
# future refactor adds another early-return path between the two)
clear_resync_marker

# #10238: (re)provision the USER-SCOPE skill/agent links + dispatcher from the
# source checkout this run synced from. Best-effort and NEVER fatal -- it must
# not change this script's exit status. Skipped under --dry-run, when the
# source is not a plain git checkout (e.g. a staging worktree), or with
# LOOM_RESYNC_SKIP_USER_SCOPE=1.
# #15518: also skipped in --output staging mode. Everything this step writes
# is user-scope (~/.local/bin/loom, ~/.local/share/loom, the
# ~/.claude/commands/loom and ~/.claude/agents/loom-* links) -- the staging
# worktree has no surface for it, so a real staging run used to write the HOST
# instead, from whatever checkout --source named, and --dry-run (which skips
# the step) never previewed it. A staging run makes no Loom user-scope write
# at all: the #12121 strip below is skipped there for the same reason.
if [[ "$DRY_RUN" -eq 0 && -z "$OUTPUT_DIR" && "${LOOM_RESYNC_SKIP_USER_SCOPE:-0}" != "1" \
      && -d "$SOURCE_ROOT/.git" && -r "$SOURCE_ROOT/scripts/install/provision-skills.sh" \
      && -r "$SOURCE_ROOT/scripts/install/provision-dispatcher.sh" ]]; then
    (
        # shellcheck source=/dev/null
        source "$SOURCE_ROOT/scripts/install/provision-dispatcher.sh"
        # shellcheck source=/dev/null
        source "$SOURCE_ROOT/scripts/install/provision-skills.sh"
        provision_loom_dispatcher "$SOURCE_ROOT" >&2 || true
        # SOURCE_ROOT is the reference: a machine checkout older than the
        # tree this run synced from must not supply the user-scope /loom:*
        # commands, which shadow every repo's own fresher copy.
        provision_loom_skills "${LOOM_HOME:-$HOME/.local/share/loom}" "" "$SOURCE_ROOT" >&2 || true
    ) || printf '%b\n' "${YELLOW}[resync] user-scope skill provisioning failed (non-fatal).${NC}" >&2
fi

# A check that did not run is stated in the summary line, not only in a
# warning that scrolled past 400 lines ago (#7745).
CHECK_NOTE=""
if [[ "$LABEL_CHECK_BROKEN" -eq 1 ]]; then
    CHECK_NOTE=" ${RED}[label check FAILED TO RUN -- labels unverified]${NC}"
elif [[ "$LABEL_CHECK_SKIPPED" -eq 1 ]]; then
    CHECK_NOTE=" ${YELLOW}[label check skipped -- forge unreachable]${NC}"
fi
if [[ "$GUARD_CHECK_BROKEN" -eq 1 ]]; then
    CHECK_NOTE="${CHECK_NOTE} ${RED}[BROKEN GUARD INSTALL -- a wired hook cannot run]${NC}"
fi

if [[ "$N_UPDATED" -gt 0 || "$N_REMOVED" -gt 0 ]]; then
    printf '%b\n' "${GREEN}${BOLD}[resync] ${N_UPDATED} file(s) updated, ${N_REMOVED} removed, ${N_UNCHANGED} unchanged, ${N_SKIPPED} skipped.${NC}${CHECK_NOTE}"
else
    printf '%b\n' "${GREEN}[resync] Already in sync (${N_UNCHANGED} unchanged, ${N_SKIPPED} skipped).${NC}${CHECK_NOTE}"
fi

# #12121: operator presence is derived by the daemon, so resync only STRIPS the
# retired user-scope presence-beat.sh hook entries and LOOM_OPERATOR_PRESENCE=1
# env entry from ~/.claude/settings.json. A no-op when the machine checkout
# lacks provision-hooks.sh and in --dry-run. Skipped in --output staging mode
# too (#15518): a staged resync never writes user-scope paths; the next
# non-staging run strips the wiring. Best-effort: resync never fails on it.
_PRESENCE_LIB="${LOOM_HOME:-$HOME/.local/share/loom}/scripts/install/provision-hooks.sh"
if [[ "${DRY_RUN:-0}" != "1" && -z "$OUTPUT_DIR" && -r "$_PRESENCE_LIB" ]]; then
    # shellcheck source=/dev/null
    ( source "$_PRESENCE_LIB" && provision_operator_presence ) \
        || warn "stripping the retired operator presence wiring was not fully applied (see messages above); resync itself completed."
fi

# 75 (EX_TEMPFAIL), matching create-issue.sh's DEFERRED convention: the
# surface sync itself SUCCEEDED and must not be re-run blindly, but one
# check did not execute, so this run is not a clean bill of health. A
# benign unreachable forge still exits 0 -- resync must keep working
# offline, which is the whole reason that case is soft.
if [[ "$LABEL_CHECK_BROKEN" -eq 1 || "$GUARD_CHECK_BROKEN" -eq 1 ]]; then
    exit 75
fi
exit 0
