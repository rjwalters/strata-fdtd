#!/usr/bin/env bash
# test-ci-suite-manifest-installed-layout.sh - the ci-wired/ci-excluded
# partition must classify correctly in an INSTALLED copy, not just in the
# Loom source tree.
#
# Both manifests, check-ci-suite-manifest.sh and every suite ship into an
# installing repo as .loom/scripts/tests/. Two things used to break there,
# which pushed installing repos into pinning both manifests locally (and so
# losing every later upstream reclassification):
#
#   1. check-ci-suite-manifest.sh failed on every `/`-qualified entry
#      (tests/hooks/..., scripts/test-*.sh, ...) -- source-tree-only suites
#      that are never installed -- so the shipped checker could not confirm
#      the partition at all.
#   2. test-create-pr-version-check.sh hard-aborted ("scripts/version.sh not
#      found") because its T5-T7 copy Loom's own root scripts/version.sh,
#      which is not shipped. Wired in ci-wired.txt, it therefore failed in
#      every installing repo that runs the wired suites.
#   3. test-targeted-role-invocation.sh exited 1 on its first missing
#      defaults/ fixture (#17425) for the same reason: its subjects are not
#      shipped. It must SKIP when none of them is present, and still fail
#      on a partially present defaults/ tree.
#   4. test-strict-mode-entry-points.sh aborted ("FATAL: .../scripts/
#      dev-daemon.sh not readable") because four of its nine entry points are
#      Loom's repo-root launchers, which are not shipped (#17775). It must
#      check the installed entry points and SKIP the launcher checks, without
#      touching a consumer's own scripts/ files of those names, while a
#      missing launcher in the source-tree shape stays fatal.
#   5. test-champion-epic-escalation-respects-human-hold.sh read its Test 8
#      maintainer notes beside the prompt. #17871 moved them under docs/ in
#      the Loom source tree, which does not ship: from an installed copy it
#      must SKIP the notes checks and still check the installed prompt, while
#      a missing notes page in the source-tree shape stays fatal.
#   6. Its own T14-T16 blocks (#17871) copied the role prompts from
#      $DEFAULTS_SRC/.claude/commands/loom and read docs/design/ beside that
#      tree -- paths that resolve only in the Loom source tree -- and, unlike
#      the suites it exercises, had no layout guard: every installing repo
#      shipped a suite that aborted at T14 (#17961). The suite's own inputs
#      are now resolved per layout (see Layout, below), a check the installed
#      files cannot support SKIPs, and T17 runs this suite itself from a
#      scratch install, since CI only ever runs it from the source tree.
#
# Strategy: copy the shipped scripts tree into a scratch `.loom/scripts/` of
# a fresh git repo (the installed layout) and run the subjects from there.
#
# Usage:
#   ./.loom/scripts/tests/test-ci-suite-manifest-installed-layout.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_SRC="$(cd -P "$SCRIPT_DIR/.." && pwd -P)"

# Layout of this copy (#17961). CI runs it from the Loom source tree only, but
# it ships into every installing repo as .loom/scripts/tests/, and its own
# inputs differ per layout: the payload beside scripts/ is defaults/ there
# and .loom/ installed; the role prompts sit under that payload there and at
# the repo root (.claude/commands/loom) installed; docs/ does not ship. The
# layout is read from where this suite itself lives -- the identity of its
# scripts directory, and the repo root by the path it was invoked through, so
# a linked consumer's committed symlinks (#16389) resolve the way the
# installed suites resolve them -- never from a file or directory merely
# being present. A consumer's own defaults/ or docs/ therefore changes
# nothing, and a missing input in the Loom source tree stays fatal rather
# than folding into a skip.
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SOURCE_TREE=0
if [[ "$SCRIPTS_SRC" -ef "$REPO_ROOT/defaults/scripts" ]]; then
  SOURCE_TREE=1
elif [[ ! "$SCRIPTS_SRC" -ef "$REPO_ROOT/.loom/scripts" ]]; then
  echo "FATAL: this suite runs from defaults/scripts/tests/ (the Loom source tree) or .loom/scripts/tests/ (an installed repo), not $SCRIPT_DIR" >&2
  exit 1
fi
PAYLOAD_SRC="$(cd -P "$SCRIPTS_SRC/.." && pwd -P)"
NOTES_SRC="$REPO_ROOT/docs/design/champion-epic-guard-invariants.md"
if [[ "$SOURCE_TREE" -eq 1 ]]; then
  PROMPTS_SRC="$REPO_ROOT/defaults/.claude/commands/loom"
  # Part of the checkout: either missing is a broken source tree, not a skip.
  [[ -d "$PROMPTS_SRC" ]] || { echo "FATAL: the role prompt sources are missing: $PROMPTS_SRC not found" >&2; exit 1; }
  [[ -f "$NOTES_SRC" ]] || { echo "FATAL: the champion epic-guard maintainer notes are missing: $NOTES_SRC not found" >&2; exit 1; }
else
  PROMPTS_SRC="$REPO_ROOT/.claude/commands/loom"
fi

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

check() { # <expected-rc> <actual-rc> <msg>
  TESTS_RUN=$((TESTS_RUN + 1))
  if [[ "$1" == "$2" ]]; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo "  PASS: $3"
  else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo "  FAIL: $3 (expected rc=$1, got rc=$2)"
  fi
}

contains() { # <haystack> <needle> <msg>
  TESTS_RUN=$((TESTS_RUN + 1))
  if [[ "$1" == *"$2"* ]]; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo "  PASS: $3"
  else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo "  FAIL: $3 (missing '$2')"
    echo "    output: $1"
  fi
}

lacks() { # <haystack> <needle> <msg>
  TESTS_RUN=$((TESTS_RUN + 1))
  if [[ "$1" != *"$2"* ]]; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo "  PASS: $3"
  else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo "  FAIL: $3 (found '$2')"
  fi
}

# Strip the PASS/FAIL colour codes that lib/assert.sh emits, so a FAIL line
# can be matched as plain text.
plain() { printf '%s' "$1" | sed $'s/\x1b\\[[0-9;]*m//g'; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
INSTALL="$WORK/consumer"
mkdir -p "$INSTALL/.loom"
cp -R "$SCRIPTS_SRC" "$INSTALL/.loom/scripts"
(cd "$INSTALL" && git init -q)
CHECK="$INSTALL/.loom/scripts/tests/check-ci-suite-manifest.sh"

echo "check-ci-suite-manifest.sh in the installed layout"

# T1: verbatim shipped tree -> partition holds, qualified entries skipped.
rc=0; out="$(bash "$CHECK" 2>&1)" || rc=$?
check 0 "$rc" "verbatim installed copy passes the partition check"
contains "$out" "installed layout" "reports that path-qualified entries were skipped"

# T2: the installing repo's OWN suites beside the install (top-level
# scripts/test-*.sh, tests/hooks/) are not Loom's to classify.
mkdir -p "$INSTALL/scripts" "$INSTALL/tests/hooks"
printf '#!/bin/sh\n' > "$INSTALL/scripts/test-consumer-owned.sh"
printf '#!/bin/sh\n' > "$INSTALL/tests/hooks/test-consumer-hook.sh"
rc=0; out="$(bash "$CHECK" 2>&1)" || rc=$?
check 0 "$rc" "installing repo's own external-dir suites are not flagged"

# T3: the forcing function still works for this directory: an unlisted suite
# dropped into .loom/scripts/tests/ fails.
printf '#!/bin/sh\n' > "$INSTALL/.loom/scripts/tests/test-unlisted-local.sh"
rc=0; out="$(bash "$CHECK" 2>&1)" || rc=$?
check 1 "$rc" "an unlisted suite in .loom/scripts/tests/ still fails"
contains "$out" "test-unlisted-local.sh" "names the unlisted suite"
rm -f "$INSTALL/.loom/scripts/tests/test-unlisted-local.sh"

# T4: a bare (unqualified) entry that is missing is still an error -- only
# path-qualified entries are exempted in the installed layout.
victim="$INSTALL/.loom/scripts/tests/test-create-pr-version-check.sh"
mv "$victim" "$victim.bak"
rc=0; out="$(bash "$CHECK" 2>&1)" || rc=$?
check 1 "$rc" "a missing bare-named entry is still reported"
contains "$out" "nonexistent suite: test-create-pr-version-check.sh" "names the missing bare entry"
mv "$victim.bak" "$victim"

echo "test-spawn-freehand.sh in the installed layout"

# Wired upstream (#17428) and shipped with two fixtures it reads from the
# payload beside its scripts/ tree: runtimes/freehand.json and
# roles/minimal/doctor.md. Both were looked up under defaults/ only, so the
# installed suite recorded two false capability failures and then aborted on
# the missing Doctor contract. From the shipped payload it must run to a
# zero-failure summary, and a missing shipped fixture must still fail closed.
PAYLOAD="$(cd "$WORK" && pwd -P)/consumer-spawn"
mkdir -p "$PAYLOAD/.loom/hooks"
cp -RL "$SCRIPTS_SRC" "$PAYLOAD/.loom/scripts"
cp "$PAYLOAD_SRC"/hooks/*.sh "$PAYLOAD/.loom/hooks/"
cp -RL "$PAYLOAD_SRC/roles" "$PAYLOAD/.loom/roles"
cp -R "$PAYLOAD_SRC/runtimes" "$PAYLOAD/.loom/runtimes"
(cd "$PAYLOAD" && git init -q)
spawn_suite="$PAYLOAD/.loom/scripts/tests/test-spawn-freehand.sh"
rc=0; out="$(bash "$spawn_suite" 2>&1)" || rc=$?
check 0 "$rc" "runs green from the shipped payload, with no defaults/"
contains "$out" " passed, 0 failed ===" "ends with a zero-failure summary"
dirty=0
if [[ "$out" == *"FAIL:"* || "$out" == *"No such file or directory"* ]]; then dirty=1; fi
check 0 "$dirty" "reports no failure and no missing-fixture diagnostic"

# A consumer can have its own defaults/ tree, including names Loom also uses.
# Empty consumer fixtures make an accidental read of either copy observable.
mkdir -p "$PAYLOAD/defaults/scripts/tests" "$PAYLOAD/defaults/runtimes" "$PAYLOAD/defaults/roles/minimal"
touch "$PAYLOAD/defaults/runtimes/freehand.json" "$PAYLOAD/defaults/roles/minimal/doctor.md"
rc=0; out="$(bash "$spawn_suite" 2>&1)" || rc=$?
check 0 "$rc" "reads the shipped fixtures alongside a consumer-owned defaults/scripts/tests/"
for fixture in runtimes/freehand.json roles/minimal/doctor.md; do
  mv "$PAYLOAD/.loom/$fixture" "$PAYLOAD/.loom/$fixture.bak"
  rc=0; out="$(bash "$spawn_suite" 2>&1)" || rc=$?
  check 1 "$rc" "a missing shipped $fixture fails closed"
  contains "$out" "FAIL: missing fixture $PAYLOAD/.loom/$fixture" "names the missing shipped $fixture"
  mv "$PAYLOAD/.loom/$fixture.bak" "$PAYLOAD/.loom/$fixture"
done

echo "test-create-pr-version-check.sh in the installed layout"

# T5: wired upstream, so it must pass (not abort) where Loom's root
# scripts/version.sh is absent...
rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
check 0 "$rc" "runs green with no scripts/version.sh at the repo root"
contains "$out" "SKIP: T5-T7" "skips only the source-tree-only cases"

# T6: ...and must not pick up an installing repo's unrelated
# scripts/version.sh as if it were Loom's.
printf '#!/bin/sh\necho unrelated; exit 1\n' > "$INSTALL/scripts/version.sh"
chmod +x "$INSTALL/scripts/version.sh"
rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
check 0 "$rc" "ignores an installing repo's own scripts/version.sh"
contains "$out" "SKIP: T5-T7" "still skips T5-T7 beside a foreign version.sh"

echo "test-targeted-role-invocation.sh in the installed layout"

# T7: wired upstream (#17425), but its subjects are the defaults/ prompt
# sources, which are not shipped. It used to exit 1 on the first missing
# fixture in every installing repo; with no fixture present it must SKIP.
victim="$INSTALL/.loom/scripts/tests/test-targeted-role-invocation.sh"
rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
check 0 "$rc" "skips with none of its defaults/ fixtures present"
contains "$out" "SKIP: source-tree-only test" "prints a SKIP line"
lacks "$(plain "$out")" "FAIL: missing" "does not report a missing fixture"

# T8: the skip keys on the fixtures, not on the defaults/ directory alone. A
# partially present tree is a broken source checkout and must still fail.
mkdir -p "$INSTALL/defaults/.claude/commands/loom"
printf '# prompt\n' > "$INSTALL/defaults/.claude/commands/loom/judge.md"
rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
check 1 "$rc" "a partially present defaults/ tree still fails"
contains "$(plain "$out")" "FAIL: missing $INSTALL/defaults/.claude/commands/loom/curator.md" "names the first missing fixture"
rm -rf "$INSTALL/defaults"

# T9: ...and an installing repo's own, unrelated defaults/ directory must not
# turn the skip back into a failure.
mkdir -p "$INSTALL/defaults"
printf '# corner\n' > "$INSTALL/defaults/corners.typ"
rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
check 0 "$rc" "ignores an installing repo's own defaults/ directory"
contains "$out" "SKIP: source-tree-only test" "still skips beside a foreign defaults/"
rm -rf "$INSTALL/defaults"

# T10: each of these sources can be the only evidence of a partial checkout.
for fixture in agents/loom-judge.md agents/loom-doctor.md \
    commands/loom/sweep-wave-lifecycle.md commands/loom/judge-reference.md; do
  path="$INSTALL/defaults/.claude/$fixture"
  mkdir -p "$(dirname "$path")"
  touch "$path"
  rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
  check 1 "$rc" "$fixture alone triggers the missing-fixture check"
  contains "$(plain "$out")" "FAIL: missing $INSTALL/defaults/.claude/commands/loom/judge.md" "$fixture alone reports the missing Judge prompt"
  rm -f "$path"
done

echo "test-strict-mode-entry-points.sh in the installed layout"

# T11: wired upstream, but four of its nine entry points are Loom's repo-root
# launchers (scripts/dev-daemon.sh, daemon-headless.sh, start-daemon.sh,
# stop-daemon.sh), which are not shipped. It used to abort on the first of
# them (rc=2) in every installing repo, before the checks on the installed
# scripts had run past the tenth. With no repo-root launchers the installed
# checks must all run to a zero-failure summary and exit 0 with a SKIP notice.
victim="$INSTALL/.loom/scripts/tests/test-strict-mode-entry-points.sh"
rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
check 0 "$rc" "runs green with no repo-root launchers"
contains "$out" "SKIP: the repo-root launcher checks are source-tree-only" "prints a SKIP line for the launcher checks"
contains "$(plain "$out")" "PASS: worktree.sh --check, HOME unset: the missing implementation is named" "the checks on the installed scripts still run to the last one"
contains "$out" " 0 failed" "ends with a zero-failure summary"
lacks "$(plain "$out")" "FATAL:" "no longer aborts on scripts/dev-daemon.sh"
lacks "$(plain "$out")" "FAIL:" "reports no failure"

# T12: the skip keys on the layout, not on the launchers being absent. An
# installing repo's own scripts/ files of those names are not Loom's: with
# none of the strict-mode settings they would fail every check, and they must
# be neither checked nor executed.
launchers="dev-daemon.sh daemon-headless.sh start-daemon.sh stop-daemon.sh"
for name in $launchers; do
  printf '#!/bin/sh\necho ran > "%s/%s.ran"\nexit 3\n' "$INSTALL" "$name" > "$INSTALL/scripts/$name"
  chmod +x "$INSTALL/scripts/$name"
done
rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
check 0 "$rc" "ignores an installing repo's own repo-root launchers"
contains "$out" "SKIP: the repo-root launcher checks are source-tree-only" "still skips beside foreign launchers"
lacks "$(plain "$out")" "FAIL:" "does not check a foreign launcher"
ran=0
for name in $launchers; do
  if [[ -e "$INSTALL/$name.ran" ]]; then ran=1; fi
  rm -f "$INSTALL/scripts/$name"
done
check 0 "$ran" "executes none of the foreign launchers"

# T13: the other way round. In the source-tree shape (the suite under
# defaults/scripts/tests/, beside the repo's own scripts/) the layout test
# says nothing is missing, so each of the four is still required: one absent
# is a broken checkout and must stay fatal rather than fold into the skip.
# Stubs satisfy the suite's static checks; the launcher behaviour sections
# need the real scripts and run in the suite's own wired invocation.
SRC="$WORK/source"
mkdir -p "$SRC/scripts" "$SRC/defaults"
cp -R "$SCRIPTS_SRC" "$SRC/defaults/scripts"
strict="$SRC/defaults/scripts/tests/test-strict-mode-entry-points.sh"
for name in $launchers; do
  printf '#!/usr/bin/env bash\nset -euo pipefail\n' > "$SRC/scripts/$name"
done
rc=0; out="$(bash "$strict" 2>&1)" || rc=$?
lacks "$out" "SKIP:" "does not skip in the source-tree shape"
contains "$(plain "$out")" "PASS: stop-daemon.sh enables errexit, nounset and pipefail" "checks the repo-root launchers in the source-tree shape"
for name in $launchers; do
  mv "$SRC/scripts/$name" "$SRC/scripts/$name.bak"
  rc=0; out="$(bash "$strict" 2>&1)" || rc=$?
  check 2 "$rc" "a missing scripts/$name is still fatal in the source-tree shape"
  contains "$out" "FATAL: $SRC/scripts/$name not readable" "names the missing scripts/$name"
  mv "$SRC/scripts/$name.bak" "$SRC/scripts/$name"
done

echo "test-champion-epic-escalation-respects-human-hold.sh in the installed layout"

# T14-T16 install the role prompts into their fixtures from this copy's own
# layout (see Layout, above). An installed repo without the prompts has
# nothing to run them against, so there -- and only there; the Loom source
# tree requires them -- all three skip.
NOTES_SKIP="SKIP: the maintainer-notes checks are source-tree-only"
NOTES_PAGE_SKIP="SKIP: the notes-page checks are source-tree-only (docs/design/ is not shipped into an installed repo); the missing-notes-page check above ran"
if [[ ! -d "$PROMPTS_SRC" ]]; then
  echo "  SKIP: T14-T16 need the role prompts, and $PROMPTS_SRC is not installed in this repo"
else

# T14: wired upstream, and since #17871 its Test 8 reads the maintainer notes
# under docs/ in the Loom source tree. docs/ does not ship, so from an
# installed copy the notes checks must SKIP and the suite must still run to a
# zero-failure summary, with the checks on the installed prompt still made.
  CHAMP="$WORK/consumer-champion"
  mkdir -p "$CHAMP/.loom" "$CHAMP/.claude/commands"
  cp -R "$SCRIPTS_SRC" "$CHAMP/.loom/scripts"
  cp -RL "$PROMPTS_SRC" "$CHAMP/.claude/commands/loom"
  (cd "$CHAMP" && git init -q)
  victim="$CHAMP/.loom/scripts/tests/test-champion-epic-escalation-respects-human-hold.sh"
  rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
  check 0 "$rc" "runs green with the installed prompts and no docs/"
  contains "$out" "$NOTES_SKIP" "prints a SKIP line for the notes checks"
  contains "$(plain "$out")" "PASS: the guard section names the maintainer notes at their repository path" "the check on the installed prompt still runs"
  contains "$out" "All tests passed" "ends with a zero-failure summary"
  lacks "$(plain "$out")" "FAIL:" "reports no failure"

# T15: the skip keys on the layout, not on docs/ or defaults/ being absent. An
# installing repo's own, unrelated directories of either name change nothing.
  mkdir -p "$CHAMP/docs/design" "$CHAMP/defaults"
  printf '# mine\n' > "$CHAMP/docs/design/mine.md"
  printf '# corner\n' > "$CHAMP/defaults/corners.typ"
  rc=0; out="$(bash "$victim" 2>&1)" || rc=$?
  check 0 "$rc" "ignores an installing repo's own docs/ and defaults/ directories"
  contains "$out" "$NOTES_SKIP" "still skips beside foreign docs/ and defaults/"
  rm -rf "$CHAMP/docs" "$CHAMP/defaults"

# T16: the other way round. In the source-tree shape (the suite under
# defaults/scripts/tests/, beside the prompt's own defaults/ source) the notes
# are required: one absent is a broken checkout and must fail rather than fold
# into the skip. The prompts at hand lay that shape out from either layout,
# so the missing-notes half runs everywhere; the restored-notes half needs
# the notes page itself, which only the Loom source tree has.
  SRC2="$WORK/source-champion"
  mkdir -p "$SRC2/defaults/.claude/commands" "$SRC2/docs/design"
  cp -R "$SCRIPTS_SRC" "$SRC2/defaults/scripts"
  cp -RL "$PROMPTS_SRC" "$SRC2/defaults/.claude/commands/loom"
  suite="$SRC2/defaults/scripts/tests/test-champion-epic-escalation-respects-human-hold.sh"
  rc=0; out="$(bash "$suite" 2>&1)" || rc=$?
  check 1 "$rc" "a missing notes page in the source-tree shape still fails"
  lacks "$out" "SKIP:" "does not skip in the source-tree shape"
  contains "$(plain "$out")" "FAIL: maintainer notes not found at $SRC2/docs/design/champion-epic-guard-invariants.md" "names the missing notes page"
  if [[ "$SOURCE_TREE" -eq 0 ]]; then
    echo "  $NOTES_PAGE_SKIP"
  else
    # Restored, the suite checks them and no longer skips.
    cp "$NOTES_SRC" "$SRC2/docs/design/"
    rc=0; out="$(bash "$suite" 2>&1)" || rc=$?
    check 0 "$rc" "the source-tree shape passes once the notes page is present"
    lacks "$out" "SKIP:" "still does not skip with the notes page in place"
    contains "$(plain "$out")" "PASS: notes record the human-hold invariant (#7734) with all three labels" "checks the notes page in the source-tree shape"
  fi
fi

echo "this suite from an installed copy"

# T17: everything above exercises OTHER suites from installed copies; this
# suite's own inputs are only ever exercised from the Loom source tree, CI
# being the only caller there -- which is how T14-T16 could read
# source-tree-only paths and still ship (#17961). Run this very suite from a
# scratch install laid out as loom-daemon init writes one: the payload under .loom/, the prompts at the repo root, and no defaults/ or
# docs/. There it must run green, still make every check the installed files
# allow (T14), SKIP only what they cannot (T16's notes half), and recognise
# itself as installed rather than recursing into this block. Source-tree
# only: an installed copy has no defaults/ payload to install from.
SELF="$WORK/installed-self"
SELF_RUN_SKIP="SKIP: the installed-copy self-run is source-tree-only (it installs from the defaults/ payload)"
if [[ "$SOURCE_TREE" -eq 0 ]]; then
  echo "  $SELF_RUN_SKIP"
else
  mkdir -p "$SELF/.loom/hooks" "$SELF/.claude/commands"
  cp -R "$SCRIPTS_SRC" "$SELF/.loom/scripts"
  cp "$PAYLOAD_SRC"/hooks/*.sh "$SELF/.loom/hooks/"
  cp -RL "$PAYLOAD_SRC/roles" "$SELF/.loom/roles"
  cp -R "$PAYLOAD_SRC/runtimes" "$SELF/.loom/runtimes"
  cp -RL "$PROMPTS_SRC" "$SELF/.claude/commands/loom"
  (cd "$SELF" && git init -q)
  self="$SELF/.loom/scripts/tests/test-ci-suite-manifest-installed-layout.sh"
  rc=0; out="$(bash "$self" 2>&1)" || rc=$?
  RESULTS_RE='Results: [0-9]+/[0-9]+ passed, 0 failed'
  check 0 "$rc" "runs green from an installed copy, with no defaults/ and no docs/"
  rc=0; [[ "$out" =~ $RESULTS_RE ]] || rc=1
  check 0 "$rc" "ends with a zero-failure Results line"
  contains "$out" "PASS: runs green with the installed prompts and no docs/" "still checks the installed prompt there (T14)"
  contains "$out" "$NOTES_PAGE_SKIP" "skips only the notes-page checks there (T16)"
  contains "$out" "$SELF_RUN_SKIP" "recognises itself as installed and does not recurse (T17)"
  lacks "$out" "cannot stat" "aborts on no source-tree-only path"
  lacks "$out" "No such file or directory" "aborts on no missing input"
  lacks "$out" "FATAL: this suite runs from" "does not refuse the installed layout"
fi

echo ""
echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]]
