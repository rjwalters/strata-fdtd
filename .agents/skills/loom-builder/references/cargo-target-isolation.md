<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/cargo-target-isolation.md for skill loom-builder.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Shared Cargo Target Dir: Isolation Recipe (#8457)

**Load when**: you are about to run (or just ran) a local `cargo build`/`cargo
test`/`cargo run` whose result will inform a verdict — a Judge approval or
rejection, a Doctor "the fix works", or a Builder "tests pass" before opening
a PR.

## Why this exists

A fleet host with one shared cargo target directory uplifts every workspace
binary to a single un-hashed path (e.g. `target/debug/loom-daemon`). Cargo
overwrites that path whenever another worktree builds concurrently. An
integration test that executes it can therefore observe **a different
worktree's binary**, silently. On 2026-09-20 this produced three real
false-verdict incidents in one day: a Judge saw 12 false failures from a
mid-run overwrite (an isolated re-run passed 194/194), a Doctor's
`cargo test --bin loom-daemon` reported results for a binary that, per
`strings`, contained none of that PR's code, and a deliberately
behavior-flipped local canary build landed at the shared path while Judges
concurrently tested the real PR.

**A shared-target-dir integration-test result is not verdict-bearing
evidence.** Treat a pass or a fail observed there as uninformative — not as
grounds to approve, reject, or declare a fix confirmed — until you have
reproduced it from an isolated build.

## The recipe: the `CARGO_TARGET_DIR` Loom gave you

Decide once, before your first verdict-bearing build:

1. **`$CARGO_TARGET_DIR` is set to a Loom-owned per-run dir**: a path under
   `<repo>/.loom/targets/`, `/workspace/cache/` (a private seat's per-step
   target), or the per-worktree dir named in your worktree's
   `.loom-cargo-target-dir`. **Use `$CARGO_TARGET_DIR` as given** — do **not**
   override it to `$PWD/target`, export another, or delete it. Loom isolated it
   for this run and reclaims it automatically (see Cleanup).
2. **Otherwise** (`$CARGO_TARGET_DIR` is unset, points to a host-wide shared
   cache outside those Loom-owned per-run roots, or multiple agents share one
   attended session and inherit the same dir): build into `$WORKTREE_ABS/target`.

   ```bash
   CARGO_TARGET_DIR="$WORKTREE_ABS/target" cargo test -p loom-daemon --test the_test_you_need
   ```

   Nobody else builds there, and Loom strips or removes it when the step or worktree ends.
3. **Only if the build must live outside the repo** — the operator's build
   policy puts it on another volume (which is also where `guards.scratchRoot` /
   `LOOM_GUARD_SCRATCH_ROOT` then point the scratch root), or a multi-GB tree
   must not ride on worktree removal — create one the guard can prove you own,
   and never name a path of your own choosing:

   ```bash
   loom-daemon scratch dir cargo-target     # prints <scratch-root>/<session-id>/cargo-target
   CARGO_TARGET_DIR='<printed path>' cargo test -p loom-daemon --test the_test_you_need
   rm -rf '<printed path>'                 # once the build has exited
   ```

   Shell-quote the **printed** path in both commands so a path containing
   spaces stays one argument. The rm-scope check requires a literal path
   and fails closed on an unexpanded variable from the path root down. The
   helper is idempotent, so agents sharing one session (a Judge and a Doctor
   in the same sweep) each take their own name
   (`cargo-target-judge`, `cargo-target-doctor`) and never share a dir. It
   exits 1 and creates nothing without a `CLAUDE_CODE_SESSION_ID` (then fall
   back to case 2), for a name that is not one path segment, or for an
   unusable root — `loom-daemon guards status` shows the root and why.
4. **Never create one anywhere else.** No `mktemp -d`, nothing under `/tmp`,
   `$TMPDIR`, `~`, `~/.cache`, or `<repo>/.loom/target-*`, and no path of your
   own on another volume (`/Volumes/…/agent-targets/<name>`): nothing owns
   those paths, so a failed or interrupted run leaks the whole build — 85 GB of
   `.loom/target-*` on one fleet host, 45 GB of `/tmp/cargo-target-*` on
   another (#8370), and about 8 GB of hand-named dirs three agents could not
   delete on 2026-12-03 (#16718). **Enforced** (#11582): the
   `loom:cargo-target-dir` guard (`guard-hooks.md`) denies a build into the
   unowned locations and names the dir to use instead — a case-3 dir is the
   one thing under `~/.cache` it admits; a hand-named path on another volume
   builds, and then the rm-scope guard refuses to delete it.

A private dir means a full rebuild (3.5-11 GB, several minutes; sccache
softens it). That is worth it, because a wrong verdict costs more than a
rebuild. Only a result from one of the dirs above is verdict-bearing.

## Cleanup

Loom removes a case-1 dir automatically when the step or sweep exits once its
process group drains (both host-native `.loom/targets/` runs and private-seat
`/workspace/cache/` step targets; the orphan/seat reapers collect anything left
by an abrupt kill). A case-2 dir has its generated Cargo profile folders
stripped at step exit and is removed whole with the worktree. **A case-3 dir is
yours to remove**: `rm -rf` its literal printed path once your build has exited
and before you finish. Removal is proved per session by the session id that
session's hooks carry, so each agent removes what **it** created — do not assume
a subagent or orchestrator can remove it for you.
Do not background a build and end your run: it holds the dir open. If you find
an older leftover dir under `/tmp`, remove it by its literal path
(`rm -rf /tmp/cargo-target-123`); `rmScope` (`defaults/docs/guard-hooks.md`)
allows `/tmp` literals and denies unresolvable `rm -rf "$VAR"`. Do not work
around it.

## Not the same fix as `require-daemon-bin.sh` or a per-worktree target dir

Two adjacent, narrower mechanisms already exist and this recipe does not
replace either:

- `.loom/docs/verification-recipes.md` → "One shared build directory makes
  'the binary under test' ambiguous" and `tests/lib/require-daemon-bin.sh`
  protect **stub-driven shell suites** that reference a pinned binary by path
  — they pin a private copy of this checkout's own build (that recipe has the
  rule). That covers suites built on that harness; it does
  not cover a Judge/Doctor/Builder's own direct `cargo test`/`cargo build`
  invocation of `loom-daemon/tests/*.rs`, which is what this recipe is for.
- The structural fixes are the per-worktree dir a claim-owning sweep gets
  when the repo opts in (#8458) and the Loom-owned per-run dir every other
  role run gets (#8370). This recipe tells you which one you have and what
  to do when you have neither.
