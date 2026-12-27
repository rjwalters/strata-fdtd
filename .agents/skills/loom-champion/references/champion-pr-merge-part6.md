<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 6 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

### `critical-files`: Critical File Exclusion Check
- [ ] No changes to critical configuration or infrastructure files, **except** a version-only diff hunk in one of the 5 version-bearing files (see "Version-only diff carve-out" below), a `Cargo.toml` / `package.json` edit with no suspect line (see "Suspect-line carve-out" below), or a workflow change with `WF_BLAST=green`

**Critical file patterns** (do NOT auto-merge if PR modifies any of these):
- `Cargo.toml` - root dependency changes
- `loom-daemon/Cargo.toml` - daemon dependency changes
- `package.json` - npm dependency changes
- `.github/workflows/*` - CI/CD pipeline changes
- `*migrations/*` - database migration directories (Django/Alembic/Rails-style `migrations/` folders; the pattern has no leading `/`, so root-level layouts like Alembic/Flask-Migrate's `migrations/versions/*.py` match too) — **not** a bare `migration` substring, which false-positived on the intentional `docs/migration/` documentation directory (#5723)
- `*_migration.py` - single-file suffix-style migration scripts
- **Not** a bare `.sql` extension (#9357) — see the `CRITICAL_PATTERNS` comment below

**Verification command**:
```bash
# Get ALL changed files via the paginated REST endpoint, NOT `gh pr view
# --json files` — the latter silently truncates at 100 files with no error,
# which is the confirmed false-negative mechanism on PR #4611 (see the #4613
# regression note below for the full incident). `--paginate` walks every page
# of the REST response regardless of file count.
#
# Plain `gh` — NOT "$GH_READ". #4613's lesson is that this criterion must be
# asserted from a list fetched in THIS pass; a cached answer is the same class
# of failure as restating the result from a prior pass (see "Cached forge
# reads").
FILES=$(gh api "repos/{owner}/{repo}/pulls/<number>/files" --paginate --jq '.[].filename')

# Define critical patterns (extend as needed)
CRITICAL_PATTERNS=(
  "Cargo.toml"
  "loom-daemon/Cargo.toml"
  "package.json"
  ".github/workflows/"
  # Deliberately NO bare ".sql" (#9357) — "why doesn't my .sql file hold?":
  # schema-bearing SQL already matches "migrations/" below, while reference
  # query SQL nothing executes (defaults/observability/**/*.sql, test
  # fixtures) matched the bare extension and re-armed this hold on every head
  # for nothing. Scope future SQL patterns to a schema path, never bare.
  "migrations/"
  "_migration.py"
)

# Version-only diff carve-out (#6147): a version bump rewrites exactly these 5
# files with nothing but a version-string change. Since #7743 it comes from a
# post-merge workflow, not the PR (CI now forbids a hand-edit) — the carve-out
# still applies: that commit lands with exactly this shape. Without this carve-out, every one of them trips a CRITICAL_PATTERNS
# entry above on every single defaults/-touching, Judge-approved PR — a
# 100%-reproducing false positive confirmed on 7 separate PRs (#6018, #6092,
# #6114, #6118, #6137, #6142, #6146) that permanently blocked auto-merge with
# no override (`loom:auto-merge-ok` overrides only the merge-risk criterion, not critical-files).
# The decision is `loom-daemon forge version-only-diff` (#9611): exit 0 ONLY
# when $file is exactly one of the 5 version-bearing files (never a substring
# match), the paginated file-list read succeeded, the file has a non-empty
# patch, and every changed (+/-) line is that format's version line. ANY
# non-zero exit — not eligible, a forge error, 2 (a daemon predating the
# verb), 126/127 (no binary) — means the file FAILS the critical-files criterion. Never
# re-derive this inline: the old `gh api` pipeline handed jq's `--arg` to
# `--jq`, errored on every call and read its empty output as PASS (#9611).
version_only_diff() {
  local file="$1" number="$2"
  loom-daemon forge version-only-diff "$number" "$file" >/dev/null || return 1
}

# Suspect-line carve-out (#12999): a Cargo.toml / package.json hit passes when no
# changed line touches a suspect surface (dependency/patch/replace/features
# tables, build/links/git/registry/path source keys, package.json dependency
# keys and install lifecycle scripts) -- e.g. new [[bin]] entries (#12976). The
# decision is `loom-daemon forge suspect-critical-diff`: exit 0 AND a literal
# `SUSPECT=0` line is the ONLY pass. A suspect line exits 1 and prints
# SUSPECT_LINE= / SUSPECT_SECTION= (kept for the FAIL line and the hold
# comment); anything else -- patch missing/empty, unparseable hunk, forge error,
# 2 (a daemon predating the verb), 126/127 (no binary) -- is a hold with no line.
# The verb addresses `repos/<owner>/<repo>/…` explicitly (#13296): `--repo` from
# $LOOM_REPO when set, else resolved from the cwd; never `gh`'s placeholder. Its
# stderr (the held reason, with the forge's HTTP status on a read failure) is kept
# in $CRITERION3_SUSPECT_ERROR for the hold comment.
CRITERION3_SUSPECT_LINE=""; CRITERION3_SUSPECT_SECTION=""; CRITERION3_SUSPECT_ERROR=""
suspect_critical_diff() {
  local file="$1" number="$2" out rc errf
  case "${file##*/}" in Cargo.toml|package.json) ;; *) return 1 ;; esac
  errf=$(mktemp); CRITERION3_SUSPECT_ERROR=""
  out=$(loom-daemon forge suspect-critical-diff "$number" "$file" ${LOOM_REPO:+--repo "$LOOM_REPO"} 2>"$errf"); rc=$?
  if [ "$rc" -eq 0 ] && printf '%s\n' "$out" | grep -qx 'SUSPECT=0'; then rm -f "$errf"; return 0; fi
  CRITERION3_SUSPECT_ERROR=$(head -c 600 "$errf" | tr '\n' ' '); rm -f "$errf"
  CRITERION3_SUSPECT_LINE=$(printf '%s\n' "$out" | sed -n 's/^SUSPECT_LINE=//p' | head -1)
  CRITERION3_SUSPECT_SECTION=$(printf '%s\n' "$out" | sed -n 's/^SUSPECT_SECTION=//p' | head -1)
  return 1
}

# A .github/workflows/* hit passes only when the merge-risk criterion's ci_workflow_blast_eval
# returned WF_BLAST=green (#12677). Not defined, red, or none-with-a-hit: hold.
wf_blast_green() {
  type ci_workflow_blast_eval >/dev/null 2>&1 || return 1
  [ -n "${WF_BLAST:-}" ] || ci_workflow_blast_eval
  [ "${WF_BLAST:-}" = green ]
}

# Standing-authorization class check (#12528), BEFORE any FAIL is emitted: a
# class with "coversCriticalFiles": true that matches the whole PR (exact
# subset, no excludeFilePatterns / forbiddenDiffPatterns / kept-set hit,
# every condition holding now) waives this criterion. Reuses the
# standing_auth_eval defined under the merge-risk criterion, with its own slurped files read
# checked against $FILES above. No such class -> the loop below runs as before.
# Self-contained inputs (never a literal placeholder left to a prior block). The
# function itself and LABELS / read_ci_checks come from the judge-approval, merge-risk and ci-green criteria and
# must be in this shell; if not, the reset below and a missing function both
# fall through to today's FAIL path.
PR_NUMBER=<number>
standing_auth_load_config             # resolved effective config (#12591)
STANDING_AUTH_RESULT="NOT ELIGIBLE"   # never inherit the merge-risk criterion's ELIGIBLE
STANDING_AUTH_ID=""
STANDING_AUTH_ADDITIVE=0
STANDING_AUTH_LOCKED=0
# Waiver record (#13031): set only when a class waives this criterion; the
# pre-merge comment renders its critical-file bullet from these, so a waiver is
# never reported as "No critical files modified".
CRITERION3_WAIVER_ID=""; CRITERION3_WAIVER_SCOPE=""; CRITERION3_WAIVED_FILES=""
CRITERION3_PROTECTED_FILES=""   # #16712: hits the protected-merge safeguards admitted

# Repo-declared extra critical paths (#13542): `champion.extraCriticalPaths`, an
# array of bash globs matched against the FULL repo path (`*` crosses `/`, so
# `infra/bot/**` and `policy/*-policy.json` work as written), for `filename` and
# `previous_filename`. Additive only: never appended to CRITICAL_PATTERNS (a
# criticalFilesOnly class reads that array) and never to KEPT_SET_PATTERNS. It runs
# BEFORE standing_auth_eval and exits 1 on a hit, so no class, the version-only /
# suspect-line / WF_BLAST carve-outs or the merge-risk self-release can clear it:
# only the human release of the sticky hold (#9944) does. A non-array value, or a
# non-string / empty entry, is skipped with a WARN line and adds nothing. No key:
# no output and no extra read, byte-for-byte as before.
EXTRA_CRITICAL_PATHS=()
CRITERION3_DECLARED_PATH=""; CRITERION3_DECLARED_FILE=""
extra_critical_paths_load() {
  local out raw="" ok=0 entry
  if command -v loom-daemon >/dev/null 2>&1 && out=$(loom-daemon config get champion.extraCriticalPaths --json 2>/dev/null) \
     && printf '%s' "$out" | jq -e . >/dev/null 2>&1; then
    ok=1; raw=$(printf '%s' "$out" | jq -c 'select(.found == true) | .value' 2>/dev/null)
  fi
  [ "$ok" -eq 1 ] || raw=$(jq -c '.champion.extraCriticalPaths // empty' .loom/config.json 2>/dev/null)
  [ -n "$raw" ] && [ "$raw" != null ] || return 0
  if [ "$(printf '%s' "$raw" | jq -r type 2>/dev/null)" != array ]; then
    echo "WARN: champion.extraCriticalPaths is not an array; ignored"; return 0
  fi
  while IFS= read -r entry; do
    if [ "$(printf '%s' "$entry" | jq -r 'if type == "string" and length > 0 then "ok" else "bad" end')" = ok ]; then
      EXTRA_CRITICAL_PATHS+=("$(printf '%s' "$entry" | jq -r .)")
    else
      echo "WARN: champion.extraCriticalPaths entry $entry is not a non-empty string; skipped"
    fi
  done < <(printf '%s' "$raw" | jq -c '.[]')
}

# stdin: filename and previous_filename lines. Sets CRITERION3_DECLARED_{PATH,FILE}.
extra_critical_hit() {
  local name p
  while IFS= read -r name; do
    [ -z "$name" ] && continue
    for p in ${EXTRA_CRITICAL_PATHS[@]+"${EXTRA_CRITICAL_PATHS[@]}"}; do
      # shellcheck disable=SC2053 # unquoted on purpose: $p is a glob
      if [[ "$name" == $p ]]; then CRITERION3_DECLARED_PATH="$p"; CRITERION3_DECLARED_FILE="$name"; return 0; fi
    done
  done
  return 1
}

CRITERION3_PROTECTED_RESULT=""
extra_critical_paths_load
if [ "${#EXTRA_CRITICAL_PATHS[@]}" -gt 0 ]; then
  # Fresh paginated read, names only (filename + previous_filename). A failed or empty read fails closed.
  if ! DECLARED_NAMES=$(gh api "repos/{owner}/{repo}/pulls/<number>/files" --paginate --jq '.[] | .filename, (.previous_filename // empty)') || [ -z "$DECLARED_NAMES" ]; then
    echo "FAIL: Could not read the changed-file list to check champion.extraCriticalPaths"
    exit 1
  fi
  if extra_critical_hit <<<"$DECLARED_NAMES"; then
    echo "FAIL: Declared critical path modified: $CRITERION3_DECLARED_FILE (champion.extraCriticalPaths '$CRITERION3_DECLARED_PATH')"
    exit 1
  fi
fi

standing_auth_eval critical "$FILES"
if [ "$STANDING_AUTH_RESULT" = "ELIGIBLE" ] && [ "$STANDING_AUTH_SCOPE" = "critical" ]; then
  CRITERION3_WAIVER_ID="$STANDING_AUTH_ID"; CRITERION3_WAIVER_SCOPE="critical"; CRITERION3_WAIVED_FILES="$STANDING_AUTH_COVERED"
  # criticalFilesOnly class (#12648): only this criterion is waived, for the
  # critical files named. The merge-risk criterion judged the whole PR on the four axes.
  if [ "$STANDING_AUTH_ADDITIVE" -eq 1 ]; then
    # additiveMigrations class (#13102): migrations kept-set entry lifted by the verb.
    CRITERION3_WAIVER_SCOPE="critical, additive-migrations waiver"
    echo "PASS (standing authorization '$STANDING_AUTH_ID', #13102): additive-migrations waiver — migration files verified additive by loom-daemon forge additive-migrations; critical files: $STANDING_AUTH_COVERED"
    exit 0
  fi
  if [ "$STANDING_AUTH_LOCKED" -eq 1 ]; then
    # lockedDepsOnly class (2am#6942): Cargo.toml hit covered because the verb proved no third-party package is added.
    CRITERION3_WAIVER_SCOPE="critical, locked-deps-only waiver"
    echo "PASS (standing authorization '$STANDING_AUTH_ID', 2am#6942): locked-deps-only waiver — no new third-party package, verified by loom-daemon forge locked-deps-only; critical files: $STANDING_AUTH_COVERED"
    exit 0
  fi
  # #13042: STANDING_AUTH_ID names every class used (comma-joined); each hit
  # was covered by at least one of them.
  echo "PASS (standing authorization '$STANDING_AUTH_ID', #12648): critical files covered by a criticalFilesOnly class — critical files: $STANDING_AUTH_COVERED"
  exit 0
elif [ "$STANDING_AUTH_RESULT" = "ELIGIBLE" ]; then
  CRITERION3_WAIVER_ID="$STANDING_AUTH_ID"; CRITERION3_WAIVER_SCOPE="all"; CRITERION3_WAIVED_FILES="$AUTH_FILES"
  echo "PASS (standing authorization '$STANDING_AUTH_ID', #12528): critical files covered by a coversCriticalFiles class — changed files: $AUTH_FILES"
  # Name STANDING_AUTH_ID in the rationale. $CRITICAL_FILES_RESULT is "PASS".
  exit 0
fi

# Not waived (#13042): print what the evaluator actually found, per class and
# hit, so the hold comment quotes it. Never claim "no class covers" without it.
[ -z "$STANDING_AUTH_WHY" ] || printf 'Standing authorization not applied:\n%s' "$STANDING_AUTH_WHY"

# Check each file against patterns. This loop MUST actually run over the full
# $FILES list above — do not skip straight to "PASS" or "no critical-file
# changes" in any comment/summary without having executed it. A rejection or
# pass comment that states a criterion's result without the corresponding
# variable/command backing it is exactly the boilerplate-text failure mode
# that produced the PR #4611 false negative (#4613): reuse the FAIL/PASS
# lines emitted here verbatim in any later comment, never restate them from
# memory.
while IFS= read -r file; do
  [ -z "$file" ] && continue
  for pattern in "${CRITICAL_PATTERNS[@]}"; do
    if [[ "$file" == *"$pattern"* ]]; then
      if version_only_diff "$file" <number>; then
        echo "PASS (version-only carve-out): $file"
      elif suspect_critical_diff "$file" <number>; then
        echo "PASS (no suspect line, #12999): $file"
      elif [[ "$file" == *".github/workflows/"* ]] && wf_blast_green; then
        echo "PASS (WF_BLAST=green, #12677): $file"
      elif protected_merge_admits_critical "$file" <number> 2>/dev/null; then
        # #16712: champion-protected-merge.md; undefined (an older prompt) = not admitted.
        CRITERION3_PROTECTED_FILES="${CRITERION3_PROTECTED_FILES:+$CRITERION3_PROTECTED_FILES, }$file"
        echo "PASS (protected-merge safeguards, #16712): $file -- $PROTECTED_MERGE_RECORD"
      else
        CRITERION3_PROTECTED_RESULT="${PROTECTED_MERGE_RESULT:-WAIT}"
        echo "FAIL: Critical file modified: $file${CRITERION3_SUSPECT_LINE:+ -- suspect line [$CRITERION3_SUSPECT_SECTION]: $CRITERION3_SUSPECT_LINE}"
        exit 1
      fi
      continue 2
    fi
  done
done <<<"$FILES"

echo "PASS: No critical files modified (or only version-only carve-out files)"
```

**Version-only diff carve-out (#6147)**: the carve-out is a deterministic,
textual check — it never becomes a judgment call, and it fails closed: when
`loom-daemon forge version-only-diff` cannot prove a version-only diff, for any
reason, the file fails the `critical-files` criterion (#9611). It applies file-by-file:
a PR that touches `loom-daemon/Cargo.toml` with only the version bump AND
`package.json` with a real new dependency still fails the `critical-files` criterion overall
(on `package.json`), even though `loom-daemon/Cargo.toml` alone would have
passed. The carve-out is independent of the `merge-risk` criterion — it only ever removes
this one criterion's veto on the mechanical version-sync files; the PR's
actual substantive changes (in whichever other files it touches) still go
through the `merge-risk` criterion's normal merge-risk judgment as usual. Do **not**
generalize this pattern to any other critical file or any other kind of
"trivial-looking" diff — it is scoped to exactly these 5 filenames and
exactly a version-string line change.

**Suspect-line carve-out (#12999, operator ruling 2026-10-21)**: a critical-file hit is not a blanket veto on every edit to it. For a `Cargo.toml`-family or `package.json`-family hit that `version_only_diff` did not clear, the check-loop calls `suspect_critical_diff`, which wraps `loom-daemon forge suspect-critical-diff <pr> <file>`. Only a clean exit 0 with `SUSPECT=0` passes. It holds when a changed line is in a dependency, dev/build/target dependency, `[patch.*]`, `[replace]` or `[features]` table, is a `build =` / `links =` / `git =` / `registry =` / `path =` source key (a target table's own `path =` under `[[bin]]`, `[[bench]]`, `[[test]]`, `[[example]]` or `[lib]` is not one), or, in `package.json`, sits under `dependencies` / `devDependencies` / `optionalDependencies` / `peerDependencies` / `overrides` / `resolutions` or is a `preinstall` / `install` / `postinstall` / `prepare` script. A suspect hit emits the FAIL line with the matched line and its section, and passes that line on to the hold comment as `$CRITERION3_SUSPECT_LINE` / `$CRITERION3_SUSPECT_SECTION`. The verb takes an explicit `OWNER/REPO` (`--repo`, else resolved from the cwd; it never sends a `{owner}/{repo}` placeholder), and a forge read failure keeps its HTTP status and message in the verb's stderr, which the hold comment shows as `$CRITERION3_SUSPECT_ERROR`. Every other outcome is a hold: no patch, an unparseable hunk, an unreadable head file for a hunk whose section the patch does not show, a forge error, exit 2 from an older daemon, 126/127 for no binary. A `.github/workflows/*` hit passes only on `WF_BLAST=green` (the `merge-risk` criterion's `ci_workflow_blast_eval`); red, none, or an unreadable read holds. `migrations/` and `_migration.py` hits still hold on any change, unless an `additiveMigrations` class (#13102) applies. The carve-out never widens `CRITICAL_PATTERNS` and never judges anything but these two manifest families; `Cargo.lock` and `package-lock.json` keep today's version-only treatment.

**Standing-authorization class (#12528)**: the check-loop runs `standing_auth_eval critical` (defined under the `merge-risk` criterion) before it can emit FAIL. A `champion.standingAuthorizations` class with `"coversCriticalFiles": true` whose `filePatterns` cover **every** changed file, with no changed file in `excludeFilePatterns`, no added/removed line matching `forbiddenDiffPatterns`, no kept-set path, and every `conditions` entry (`judgeApproval`, `greenCi`) holding now, passes this criterion and names the class id. Any one file outside the class, an excluded file, a forbidden diff line, an unreadable diff or a kept-set path restores today's FAIL and the durable hold below. A class without the flag, or no class at all, changes nothing. The check is mechanical, never a judgment call.

**Critical-files-only class (#12648)**: a class with `"criticalFilesOnly": true` is matched against the **critical-file hits** only: the changed files this criterion's `CRITICAL_PATTERNS` flag, and the `previous_filename` of each on a rename. If every hit matches the class's `filePatterns`, no hit matches `excludeFilePatterns`, no added/removed line of a hit's patch matches `forbiddenDiffPatterns` (a hit with no patch fails closed), no changed file at all is a kept-set path, and every condition holds now, this criterion passes and the PASS line names the class (`#12648`) and the critical files. The other changed files are not matched against the class; the `merge-risk` criterion judged them, and the whole PR, on the four axes, because such a class is never eligible there. A rename into a covered path from outside the class or from a kept-set path, a forbidden line in the workflow patch, or an excluded workflow restores the FAIL and the durable hold. An open hold episode closes through the ordinary PASS row.

**Per-hit composition (#13042)**: each `criticalFilesOnly` class is checked over **its own** hits only (a hit whose name and `previous_filename` match its `filePatterns` and no `excludeFilePatterns`), with its own forbidden-line, privileged-content and condition checks. The `critical-files` criterion passes when every critical-file hit is covered by at least one passing class, so a workflow + `package.json` PR passes under `workflow-critical-only` plus `package-scripts` and the PASS line names both ids (comma-joined). A class that fails on a hit leaves only that hit uncovered; a hit no class covers, a kept-set path anywhere, or an unreadable read still fails. The hold-state `auth=` digest is the existing `config get champion.standingAuthorizations --digest` of the whole class list, which changes whenever any class used changes. On a FAIL the block prints `STANDING_AUTH_WHY`, one line per class and hit with the failed check (pattern, exclude, forbidden or privileged line, condition, kept set) or "no criticalFilesOnly or coversCriticalFiles class is configured"; the hold comment quotes it, and Champion must never write "no class covers" without that output.

**Declared critical paths (#13542)**: `champion.extraCriticalPaths` in `.loom/config.json` (read via `loom-daemon config get champion.extraCriticalPaths --json`, committed file as the fallback) lets a repo add its own critical paths without editing Loom-managed files. Entries are bash globs matched against the full repo path (`*` crosses `/`; anchored, not substring), for both `filename` and `previous_filename`, so a rename out of a declared path holds. The check runs before `standing_auth_eval critical` and holds on **any** edit: no `standingAuthorizations` class, carve-out (version-only, suspect-line, `WF_BLAST`) or `merge-risk` self-release clears it, and declared paths are never added to `CRITICAL_PATTERNS` or the kept set. It can only add: a built-in pattern still holds with the key set. A non-array value, or an empty or non-string entry, is skipped with a `WARN` line and adds nothing. The FAIL line and the hold comment name the matched glob (`$CRITERION3_DECLARED_PATH`).

**Protected-merge safeguards (#16712)**: a critical-file hit that the version-only, suspect-line and `WF_BLAST` carve-outs and every standing class left uncleared is asked of `protected_merge_admits_critical` ([`champion-protected-merge.md`](./champion-protected-merge.md)) before it can FAIL. It passes (`PASS (protected-merge safeguards, #16712)`) only when the whole PR widens no grant (`forge grant-widening`), every changed file is additive or cleanly revertible (`forge revert-safety`: additive SQL migrations only, no label-schema removal, and the executable workflow definition preserved), all required CI is green on the pinned head, two Judges on different runtimes approved that head (#16709) and the post-merge revert watch is registered for it (#16710). Anything else FAILs into the durable hold below, whose notice says whether the PR waits for the operator (`state=operator`, a grant widening) or for evidence (`state=waiting`). A repo-declared path (`champion.extraCriticalPaths`) exits before the loop and never reaches this check.

**Rationale**: Changes to these files have high impact; since #16712 the review that impact needs is two Judges on different runtimes plus a post-merge revert watch, and a human only for a grant widening.

This criterion is deliberately kept **in addition to** the merge-risk judgment in the `merge-risk` criterion, not folded into it: it is a deterministic, wording-independent floor that hard-fails on a known list of filenames no matter how the judgment call goes. The `merge-risk` criterion is the open-ended complement — it covers the high-blast-radius surfaces this list does not enumerate (see Edge Case 10 in `champion-reference.md`: the pattern list is known to miss new critical files). Neither replaces the other, and `loom:auto-merge-ok` overrides only `merge-risk`.

**Regression note (#4613, PR #4611 incident, 2026-07-30)**: a concurrent Champion evaluation of a 117-changed-file PR posted a comment claiming "no critical-file changes" while the PR actually removed a `.github/workflows/*.yml` file matching this criterion's own pattern list. The evaluation used `gh pr view --json files`, which truncates at 100 files with no error, and/or asserted the pass without re-running the loop above. Always fetch files via the paginated `gh api .../pulls/<number>/files --paginate` command shown above, and never assert this criterion's result in prose without having just executed that loop against the full file list.

**Verified against PR #6118 (#6147)**: PR #6118's `scripts/version.sh bump` commit touched `Cargo.lock`, `loom-api/Cargo.toml`, `loom-daemon/Cargo.toml`, `mcp-loom/package.json`, `mcp-loom/package-lock.json`, and `package.json` — every changed line in each of those 6 files' diffs matches the version-line patterns (pinned as unit-test fixtures of `forge version-only-diff`), so `version_only_diff` returns success for all 6 and the carve-out applies. The same PR's substantive change (a fix to `defaults/scripts/merge-pr.sh` and its tests) touches no critical-file pattern at all, so it was never subject to this criterion in the first place — it went through the `merge-risk` criterion's judgment as normal, unaffected by this carve-out.

**Durable hold on FAIL, not a transient retry (#6879, #9016)**: a critical-file FAIL is a **one-way terminal state** — nothing about a diff's critical-file-ness changes without a human decision or a later push that narrows the diff — so it gets its own durable hold, never the shared "Transient failures" template in "PR Rejection Workflow" (`critical-file` is not one of that section's `CRITERION_KEY` values).

Run [`champion-critical-file-hold.md`](./champion-critical-file-hold.md)'s tick immediately after the check-loop above, passing its verdict as `$CRITICAL_FILES_RESULT` (`"FAIL"` if it printed `FAIL: Critical file modified: ...` and would have exited 1; `"PASS"` otherwise), plus `$CRITERION3_SUSPECT_LINE` / `$CRITERION3_SUSPECT_SECTION` when the FAIL named a suspect line, and `$CRITERION3_PROTECTED_RESULT` / `$PROTECTED_MERGE_WHY` when the check-loop asked the protected-merge safeguards (#16712). That file owns the whole state machine: the `loom:blocked` label and its reason-only park record (#11861, was `loom:operator`), the hold / release-respected / cleared markers, the head-scoped operator release (#9016 — a hand-removed `loom:blocked` at the held head is a durable release Champion does not override on the next tick, which is what makes the documented `./.loom/scripts/merge-pr.sh <N>` human-merge path actually work against the #8112 contradiction guard), and the automatic clear when a later push narrows the diff.

A FAIL skips Steps 2-3 for this PR this pass in **every** one of those states, including a released one — releasing the hold hands the merge to the operator, never back to Champion — and `loom:auto-merge-ok` does not release it (that override is scoped to the `merge-risk` criterion). **One exception (#13321)**: when the tick prints `CF-RELEASED-HANDOFF pr=N head=<sha>` (`CF_HANDOFF=1`: a trusted release record at the current head, `loom:blocked` absent, merge-queue mode proven), the PR continues to the remaining criteria and, if they all pass, to Step 3 with `CF_HANDOFF_SHA` as its `EXPECTED_HEAD`. Step 3 is a separate shell, so prefix its block with `CF_HANDOFF=1 CF_HANDOFF_SHA=<sha>` (the tick's variables do not carry over; without them the queue-only guards below are inert); Step 3 then only ever hands it to the merge queue and never merges it directly. Every other state (`held`, `defer`, `stands`, `rearm`, an untrusted marker, direct mode) skips Steps 2-3 exactly as before.

### `ratification`: Ratification Hold (#12992)
- [ ] No spec/decision file in the PR declares that merging it ratifies it

Run [`champion-ratification-hold.md`](./champion-ratification-hold.md)'s tick on every PR that reaches this point, whatever `merge-risk` and `critical-files` returned. It asks `loom-daemon champion-hold ratification --pr <N>` (a mechanical detector over the PR's head contents, never merge-risk judgment) and owns a **hard hold**: `loom:blocked` + a reason-only park record + its own markers, with an “Awaiting ratification” notice. It is **never waived**: `standing_auth_eval` is not consulted for it, no `champion.standingAuthorizations` class clears it, `loom:auto-merge-ok` and `merge-risk`'s release phrases do not release it, and a hand-removed `loom:blocked` is put back. Only both trusted reviewer keys approving the current head (`action=keys`, #16711; no operator sign-off, 24 h post-merge veto) or a trusted non-bot comment opening `clear the hold —` releases it. When the tick sets `SKIP_REMAINING=true` (`hold`, `stands`, `defer`, `doctor`, `capped`, `routed`, `stale`) skip Steps 2-3 for this PR this pass.

### `mergeable`: Merge Conflict Check
- [ ] PR is mergeable (no conflicts with base branch)

**Verification command**:
```bash
# Check merge status, from "0. PR facts" (live this pass, NOT "$GH_READ":
# merge-gating, see "Cached forge reads").
CHAMPION_KEY=$(git rev-parse --path-format=absolute --git-common-dir | sha256sum | cut -c1-12)
MERGEABLE=$(jq -r '.mergeable' "/tmp/loom-champion/$CHAMPION_KEY/facts-pr-<number>.json")

# Verify mergeable state
if [ "$MERGEABLE" != "MERGEABLE" ]; then
  echo "FAIL: Not mergeable (state: $MERGEABLE)"
  exit 1
fi

echo "PASS: No merge conflicts"
```

**Expected states**:
- `MERGEABLE` - Safe to merge (PASS)
- `CONFLICTING` - Has merge conflicts (FAIL)
- `UNKNOWN` - GitHub still calculating, try again later (FAIL)

**Rationale**: Conflicting PRs require human resolution before merging

**This criterion runs even when the merge is blocked by a hold (#6720).** A held
PR that drifts into `CONFLICTING` is a *mechanical* state, not a hold condition
— see "Held-PR Health Pass" below for the idempotent conflict notice it must
produce. Never let a hold be the reason a conflict goes unreported.

### `recency`: Recency Check
- [ ] PR updated within last 24 hours

**Verification command**:
```bash
# Get PR activity data from "0. PR facts" (live, NOT "$GH_READ": merge-gating).
#
# #6843: do NOT use `updatedAt` here. GitHub bumps it on ANY write, and the
# Held-PR Health Pass below comments on a held PR every tick, so Champion's
# own writes would keep resetting it and this criterion — the *only*
# automated route from `loom:pr` to Doctor — would never fire.
#
# "Real activity" instead means either of two things actually changing the
# PR: a new commit, or a TRUSTED comment (#9548) other than Champion's own.
# Commits are always real (a bot cannot push code on your behalf).
# Comments are filtered with the sticky-hold precheck's exclusion test
# (`champion:|Automated by Champion role|loom:pr-lease`): Champion's markers
# and footer, plus Loom's own PR-lease bookkeeping (`loom:pr-lease`,
# `-yield`, `-renewed`, `-released` — machine-written for every `role=`,
# including judge, #13921). A human/Judge comment counts as activity but
# Champion's own notices and lease records never do: a Champion step posts
# (or renews) its lease record BEFORE the criteria run, so without the lease
# exclusion the recency clock would reset on every tick and this criterion —
# the only automated route from `loom:pr` to Doctor — could never fire.
# `createdAt` is the floor, so a PR with no commits and no non-Champion
# comments still ages from when it was opened rather than reading as
# eternally fresh. The facts' comments are already the trusted set.
CHAMPION_KEY=$(git rev-parse --path-format=absolute --git-common-dir | sha256sum | cut -c1-12)
PR_DATA=$(cat "/tmp/loom-champion/$CHAMPION_KEY/facts-pr-<number>.json")

LAST_ACTIVITY=$(jq -r '
  [
    (.commits[]?.committedDate // empty),
    (.comments[]? | select((.body | test("champion:|Automated by Champion role|loom:pr-lease")) | not) | .createdAt),
    .createdAt
  ] | max' <<<"$PR_DATA")

# Convert to Unix timestamp
LAST_ACTIVITY_TS=$(date -u -j -f "%Y-%m-%dT%H:%M:%SZ" "$LAST_ACTIVITY" +%s 2>/dev/null || \
                   date -d "$LAST_ACTIVITY" +%s 2>/dev/null)

NOW_TS=$(date +%s)

# Calculate hours since last real activity
HOURS_AGO=$(( (NOW_TS - LAST_ACTIVITY_TS) / 3600 ))

RECENCY_LIMIT=24

# Check if within recency limit
if [ "$HOURS_AGO" -gt "$RECENCY_LIMIT" ]; then
  echo "FAIL: Stale PR (last real activity $HOURS_AGO hours ago, limit is ${RECENCY_LIMIT}h)"
  exit 1
fi

echo "PASS: Recently active ($HOURS_AGO hours ago)"
```

**Rationale**: Ensures PR reflects recent state of main branch and hasn't gone stale from genuine inactivity — not merely from the absence of Champion's own bot commentary, which is not evidence anyone is still working the PR.

**On failure**: a stale PR is handled by the dedicated stale-PR policy (see "PR Rejection Workflow → Stale PR"), not the transient-failure path — it is commented once (idempotently) and routed out of the queue via `loom:pr` → `loom:changes-requested` so it reaches Doctor rather than being re-commented every cron tick.

**This criterion runs even when the merge is blocked by a hold (#6720)**, and the
stale route fires from a held state too — it is the *only* automated path from
`loom:pr` to Doctor, so gating it behind the hold is what let held PRs rot for
days (20 of 21 held PRs `CONFLICTING`, Doctor's queue empty). The stale-PR block
below is hold-aware: it preserves the hold marker, the park record and
`loom:blocked` (#11861); Doctor works a held PR by its trusted marker.

### `ci-green`: CI Status Check
- [ ] If CI checks exist, all **required** checks must be passing — "required" means the ruleset's required status contexts (the same set `merge-pr.sh` classifies against)
- [ ] A failing or cancelled **non-required** check does not block, but name it (check + run URL) in the pre-merge comment, so a merge over a red non-required check is visible. This holds for a check that goes pending → failed during `merge-pr.sh --auto`'s wait: `merge-pr.sh` logs the same names and the same rule
- [ ] If no CI checks exist, this criterion passes automatically — "no checks" still passes `ci-green` by design: the Judge verdict on a no-checks PR must now record a local test result or an explicit "unverified by any test" statement, and Champion's existing `judge-approval` read is where that is weighed

**Verification command**:
```bash
# Get all CI checks. `gh pr checks --json` exposes `bucket` (the rolled-up
# pass/fail/pending/skipping/cancel state) and `name` — there is NO `conclusion`
# or `status` field (those were invalid and made this gate silently vacuous).
# Plain `gh` — NOT "$GH_READ": CI status is the read the merge is gated on,
# and a cached green can predate the push that broke the build. (`gh pr checks`
# is passthrough inside the wrapper anyway; this is belt-and-suspenders.)
#
# #6211: empty stdout from `gh pr checks --json` is NOT, by itself, proof "no
# CI checks are configured". `gh pr checks` can ALSO return empty stdout
# during a transient forge failure (e.g. an intermittent TLS handshake error,
# the same failure mode #6169 hit — observed ~1 call in 3 on one host), and
# with stderr discarded and the exit code unchecked, the two cases were
# indistinguishable. This is Champion's auto-merge gate, so trusting the
# wrong one is a real false-positive path: a PR with genuinely pending/unrun
# CI could get merged. The genuine no-checks case has a documented, stable
# signature — EMPTY stdout, NONZERO exit, and stderr containing "no checks
# reported" — only THAT combination is trusted as "no checks exist". Any
# other empty read (including a swallowed/blank stderr) is ambiguous and
# retried once before failing closed. Note the genuine no-checks case never
# waits: its signature matches on the very first read, so the common
# checkless-repo case (e.g. quickstart repos) is not artificially delayed —
# only an ambiguous read pays the one retry.
read_ci_checks() {
  local number="$1" attempt out err_file err rc
  for attempt in 1 2; do
    err_file=$(mktemp)
    out=$(gh pr checks "$number" --json bucket,name 2>"$err_file")
    rc=$?
    err=$(cat "$err_file"); rm -f "$err_file"

    # Non-empty stdout with real content: checks exist, use them. NOTE: pipe
    # raw `gh --json` output to jq via `printf '%s\n' "$VAR" | jq`, never
    # `echo "$VAR" | jq` — zsh's `echo` builtin reinterprets `\n`/`\t` escape
    # sequences by default, turning a literal two-char `\n` inside a JSON
    # string value into a raw newline and corrupting the JSON before jq ever
    # parses it (#5094).
    if [ -n "$out" ] && [ "$(printf '%s\n' "$out" | jq 'length')" != "0" ]; then
      CHECKS="$out"; NO_CHECKS="false"
      return 0
    fi

    # Confirmed genuine "no checks" signature — trust it immediately.
    if [ "$rc" -ne 0 ] && printf '%s' "$err" | grep -qi "no checks reported"; then
      CHECKS=""; NO_CHECKS="true"
      return 0
    fi

    # Ambiguous empty read (unrecognized or empty stderr) — retry once
    # before giving up; a real forge blip almost always clears on retry.
    [ "$attempt" -eq 1 ] && sleep 3
  done

  # Still ambiguous after a retry: do NOT default to "no checks". Fail
  # closed — the caller treats this exactly like "pending" (skip this pass,
  # re-evaluate next tick) rather than risk an auto-merge on a false
  # no-checks read.
  CHECKS=""; NO_CHECKS="unknown"
  return 1
}

read_ci_checks <number>

if [ "$NO_CHECKS" = "true" ]; then
  echo "PASS: No CI checks required"
  exit 0
fi

if [ "$NO_CHECKS" = "unknown" ]; then
  echo "SKIP: gh pr checks returned an ambiguous empty read twice in a row (not the confirmed no-checks signature) — treating as unresolved, not merge-safe"
  exit 1
fi

# Parse checks by bucket. Buckets: pass, fail, pending, skipping, cancel.
# `fail`/`cancel` block the merge; `pending` defers; `pass`/`skipping` are OK.
FAILING_CHECKS=$(printf '%s\n' "$CHECKS" | jq -r '.[] | select(.bucket == "fail" or .bucket == "cancel") | .name')
PENDING_CHECKS=$(printf '%s\n' "$CHECKS" | jq -r '.[] | select(.bucket == "pending") | .name')

# Check for failing checks
if [ -n "$FAILING_CHECKS" ]; then
  echo "FAIL: CI checks failing:"
  echo "$FAILING_CHECKS"
  exit 1
fi

# Check for pending checks
if [ -n "$PENDING_CHECKS" ]; then
  echo "SKIP: CI checks still running:"
  echo "$PENDING_CHECKS"
  exit 1
fi

echo "PASS: All CI checks passing"
```

**Edge cases handled**:
- **No CI checks**: Passes (allows merge) — detected via the confirmed `rc!=0` + "no checks reported" stderr signature, not bare empty stdout (#6211)
- **Ambiguous empty read** (ordinary empty stdout without the no-checks stderr signature — e.g. a transient forge failure): retried once, then fails closed as SKIP rather than being trusted as "no checks" (#6211)
- **Pending checks**: Skips (waits for completion) — `bucket == "pending"`
- **Failed checks**: Fails (blocks merge) — `bucket == "fail"` or `"cancel"`
- **Skipped checks**: Passes — `bucket == "skipping"` is not a failure

**Rationale**: Only merge when all automated checks pass or no checks are configured. A read that cannot confirm either state must not be treated as safe to merge.

---
