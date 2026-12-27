<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 2 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

- `id` — a short slug. Name it in the rationale when a class is used
  (`STANDING_AUTH_ID` below) — never invoke a standing authorization
  silently.
- `filePatterns` — shell glob patterns matched with bash's `[[ "$file" ==
  $pattern ]]`. A PR qualifies for a class **only if every file in its full
  changed-file list matches at least one pattern in that class** — the same
  exact-subset discipline as the docs-only fast path above, generalized from
  exact filenames to globs. One file outside every pattern in a class
  disqualifies the whole PR from that class (it may still qualify for a
  different class, or fall through to the four axes).
- `conditions` — a **closed vocabulary** of mechanically-checkable gates,
  ALL of which must hold for this PR, right now, in this pass. Today's two:
  `judgeApproval` (re-verifies the `judge-approval` criterion's `loom:pr` check) and `greenCi`
  (re-verifies the `ci-green` criterion's all-green CI check). An unrecognized condition
  string, an empty/missing `conditions` array, or a class entry missing
  `id`/`filePatterns` **invalidates that class entry only** — fail safe,
  fall through to the four axes for this PR; never treat an unrecognized
  condition as satisfied, and never let one malformed entry disable the
  other, still-valid entries in the array. This is the mechanism's fail-safe
  floor: a config error costs one PR falling through to the (always safe)
  four-axis judgment, never a silent widening of what auto-merges.

- `coversCriticalFiles` (#12528, optional, default `false`) — only a literal
  boolean `true` opts the class in to **the `critical-files` criterion** (Critical File
  Exclusion, below) as well as `merge-risk`. A PR whose every changed file matches the
  class (the same exact-subset rule) and whose `conditions` all hold then
  passes `critical-files` too, and the rationale names the class id. A non-boolean value
  (`"true"`, `1`) is not `true`. Without the flag, behavior is byte-for-byte
  unchanged: the class never touches `critical-files`.
- `criticalFilesOnly` (#12648, optional, default `false`) — a literal `true`
  makes the class waive **the `critical-files` criterion only, for the critical files it
  names**, and nothing else. Its `filePatterns` and `excludeFilePatterns` are
  matched against the PR's **critical-file hits** alone (the changed files
  the `critical-files` criterion flags, via its `CRITICAL_PATTERNS`, plus each one's
  `previous_filename` on a rename), and its `forbiddenDiffPatterns` against
  those files' added/removed lines; the other changed files are not matched.
  Every critical-file hit must match, and the PR needs at least one. The kept
  set still applies to **every** changed file, and conditions and fail-closed
  reads are unchanged. Such a class is **never eligible for the `merge-risk` criterion**:
  the PR still goes through the four-axis judgment, which can hold it, so the
  non-critical files are judged as before. It implies `coversCriticalFiles`
  (that key is not needed). `false` or absent is today's class; any other
  value (`"true"`, `1`) is malformed and the entry is skipped in both
  criteria. A version-bearing file that is a critical-file hit (see the
  version-only carve-out) counts as a hit here too, so it must match as well.
  Use it for the common mixed PR: one workflow file plus docs or scripts, held
  only by the workflow file.
- `additiveMigrations` (#13102, optional, default `false`) — a literal `true`
  makes the class a `criticalFilesOnly` class (same matching, same
  `merge-risk` ineligibility) that also lifts the `*migrations/*` kept-set
  entry, **for additive SQL migrations only**. The entry is lifted for a PR
  only when `loom-daemon forge additive-migrations <pr>` exits 0: every
  migration-path file of the PR is a newly added `.sql` file whose statements
  are all `CREATE TABLE IF NOT EXISTS`, `CREATE [UNIQUE] INDEX IF NOT EXISTS`,
  `ALTER TABLE … ADD COLUMN` or `INSERT OR IGNORE INTO … SELECT …` (comments
  ignored). An edited, removed or renamed migration, any other statement, a
  non-`.sql` migration path (`*_migration.py`), unparsable SQL, a forge error
  or an older daemon without the verb (non-zero exit) leaves the kept-set hold
  as today. Every other kept-set pattern still applies to every changed file,
  and the migration files must also satisfy the class's `filePatterns`,
  `excludeFilePatterns` and `forbiddenDiffPatterns`. Not a boolean `true`/`false`:
  malformed, the entry is skipped in both criteria. Opt-in only; no class
  enables it by default. The waiver is recorded in the pre-merge comment's
  critical-file bullet (scope `critical, additive-migrations waiver`).
- `lockedDepsOnly` (2am#6942 ruling 2026-11-07, optional, default `false`) — a
  literal `true` makes the class a `criticalFilesOnly` class (same matching, same
  `merge-risk` ineligibility) that covers a `Cargo.toml` critical-file hit **only
  when** `loom-daemon forge locked-deps-only <pr>` exits 0: no `Cargo.lock` in the
  PR adds a `source =`/`checksum =` line or changes or drops an existing package
  (a new registry or git package, a version bump), no changed `Cargo.toml` line
  names `git =`, `registry =`, `build =`, `links =`, `[patch.*]`, `[replace]` or a
  `path =` outside the repo, and a manifest change comes with a `Cargo.lock`
  change. This is the new-workspace-crate-with-already-locked-deps shape; the
  class exists because a `criticalFilesOnly` class never sees `Cargo.lock`. Every
  critical-file hit the class covers must be a `Cargo.toml`, since the verb proves
  nothing about other files. A non-zero exit, a forge error or an older daemon
  without the verb leaves the hold as today. The kept set is untouched. Not a
  boolean `true`/`false`: malformed, the entry is skipped in both criteria. Opt-in
  only; no class enables it by default. The waiver is recorded in the pre-merge
  comment's critical-file bullet (scope `critical, locked-deps-only waiver`).
- `excludeFilePatterns` (#12528, optional) — globs, matched like
  `filePatterns`. A PR with **any** changed file matching one is disqualified
  from the class (e.g. `.github/workflows/*publish*`, `*release*`,
  `*deploy*`). A class with no `excludeFilePatterns` is unchanged.
- `forbiddenDiffPatterns` (#12528, optional) — regexes (jq `test()`, i.e.
  Oniguruma: one engine on every host, so macOS and Linux decide alike)
  matched against every **added or removed line** (leading `+`/`-` stripped)
  of every changed file, read fresh from the paginated files API (e.g.
  `^\s*permissions:`, `id-token`, `secrets\.`, `pull_request_target`). One
  matching line disqualifies the PR from the class. Whole-line `#` comments are
  ignored and the literal `secrets.GITHUB_TOKEN` is stripped before matching
  (#12995); any other `secrets.*` still matches. **Fail closed**: an
  unreadable diff, a changed file the API returns no patch for (binary, or
  too large to inline), or an invalid regex also disqualifies it.
- `privilegedContentPatterns` (#12954, optional) — regexes (jq `test()`, the
  same engine and fail-closed rules as `forbiddenDiffPatterns`) matched, one
  line at a time, against the **full contents at the PR head SHA** of every
  file the class covers (every changed file, or the critical-file hits of a
  `criticalFilesOnly` class), not against the changed lines. One matching line
  means the file holds a privilege (a secret, a deploy or publish step, a
  write permission, a privileged trigger), whatever its name, and
  disqualifies the PR from the class; a file that matches none is covered
  whatever its name. This classifies by capability, so a class can drop the
  `*deploy*` / `*release*` / `*publish*` name excludes. It does not replace
  `forbiddenDiffPatterns`, which still catches a PR that *adds* a privilege.
- `checkWorkflowWriteAll` (#14648, optional boolean) — for a class covering
  only GitHub workflow YAML, `true` checks the workflow and its jobs for an
  actual `permissions: write-all` setting. Keep exactly one literal
  `write-all` entry in `privilegedContentPatterns` as a fallback for older
  Champions. An upgraded Champion substitutes the YAML check for that entry
  only after explicit opt-in. Other patterns retain their regex semantics.
  An unsupported checker, unreadable workflow or missing fallback entry
  disqualifies the class.
- `checkWorkflowSecrets` (#14915, optional boolean) — same shape, for secret
  use: `true` classifies the workflow structurally at the PR head instead of
  matching the legacy secrets regexes line by line. A `secrets` context inside
  an evaluated `${{ … }}` expression (embedded in longer scalar text included)
  other than the built-in `secrets.GITHUB_TOKEN`, or a `secrets: inherit` key,
  holds; literal text — an existing `deploy_secrets.py` path filter, a
  `secrets.sh tests` step name, a YAML comment naming either — clears. Keep
  the legacy `secrets\.(?!GITHUB_TOKEN\b)` and/or `secrets:\s*inherit` entries
  in `privilegedContentPatterns` as the fallback for older Champions; an
  upgraded Champion substitutes the structural check for exactly those two
  entries (exact-string match, so a repository-supplied regex that merely
  resembles them keeps its meaning). An unsupported checker, unreadable or
  indeterminate workflow, or a missing fallback entry disqualifies the class.
  The vetted CI-workflow check (`ci_workflow_blast_eval`) always uses the
  structural classifier for its own list.
  **Fail closed**: unreadable or empty content, a file the contents API cannot
  serve (too large), a `removed` file, an invalid regex, a head SHA that moved
  while the files were read, or a value that is not an array of non-empty
  strings also disqualifies it. Absent or `[]` is today's class, unchanged. No
  default list is built in; the class owns it (example in
  `champion-reference.md`). Whole-line YAML comments (`^\s*#`) are not
  scanned — a comment grants nothing, and the 2026-10-20 fixtures carry
  comments such as "no id-token: write" — while trailing comments and every
  other line are.
- **Kept set — never satisfiable by a class (#12528), except additive migrations (#13102).** In the `critical-files` criterion mode
  the matcher also disqualifies any PR touching a path of the kept set,
  whatever the class says and with or without `coversCriticalFiles`: kept-set
  entries of the `merge-risk` criterion (irreversible migrations; the merge gate
  itself — every Champion and Judge prompt copy and workflow (`*champion*`,
  `*judge*`), including the sticky-hold logic and its janitor
  (`champion_hold*`), `merge-pr.sh` and its daemon port (`merge_pr*`), every
  verdict writer/invalidator (`*verdict*`, `claim_reconciliation`), comment
  trust (`comment_trust*`, `trusted_comments`), and `.loom/config.json` /
  `defaults/config.json`, which declare the classes) and the remaining red
  entries (credential/token selection: `*forge_identity*`, `*credential*`,
  `*tokens*`; guard hooks and their wiring: `*guard*`, `.githooks/*`;
  installers/updaters that rewrite installed files on roll: `*install.sh`,
  `*install-loom.sh`, `*resync-installed.sh`,
  `*auto_update*`, `*daemon_update*`, `*install_binary*`, `*land-resync*`;
  worktree/branch deletion: `*worktree*`, `*cleanup-branches*`; the label
  schema and its migrations: `.github/labels.yml`, `defaults/labels.json` (anchored paths, #12995),
  `*labels_migrate*`). The floor is a **denylist and errs broad**: the
  patterns are substrings rather than exact paths, so a new file in one of
  these areas is kept without a list edit, and a path matched by accident only
  keeps today's hold, which is the safe outcome. The list is
  `KEPT_SET_PATTERNS` in the block below; it is hardcoded, so an operator
  config cannot narrow it. It is matched against both the `filename` and the
  `previous_filename` of every changed file, so a rename out of a kept-set
  path is caught too. The `merge-risk` criterion's standing-authorization behavior for
  existing classes (including the `guard-hooks` example above) is unchanged.
  The kept set is no longer an operator-only hold (#16712, ruling of 2026-12-03
  in #16708): it is satisfied by the **protected-merge safeguards**
  ([`champion-protected-merge.md`](./champion-protected-merge.md)) — two Judge
  approvals from different runtimes, all required CI green on the head, an
  established reversal and a post-merge revert watch — which are mechanical
  evidence, not a class, so no config can grant them. Only a change that
  widens a credential, App or token grant (`loom-daemon forge grant-widening`)
  still needs the operator.
- **The `critical-files` criterion reads its own file list (#12528).** `standing_auth_eval
  critical "$FILES"` re-reads the PR's files once (slurped, so every page is
  one array) and requires: the count equals the PR's `changed_files`, and the
  set of `filename`s equals the `critical-files` criterion's own `$FILES`. Any mismatch (a
  partial read, a head that moved between reads) disqualifies the PR. The
  critical-file hits of a `criticalFilesOnly` class come from this same read.

**Why this criterion re-checks conditions that are also the `judge-approval` and `ci-green` criteria**:
those criteria still run independently later in this same pass and still
gate the merge regardless — a standing authorization that waived the axis
judgment but shipped on a stale Judge approval or red CI would be caught
there anyway. This section re-checks them regardless, because "matches an
authorized class AND every stated condition holds" is this section's own
gate (per the issue's acceptance criteria): it must never read as "matches
an authorized class -> assume the rest of the PR is fine". A standing
authorization only ever waives *this criterion's* four-axis judgment —
nothing else, and never the `judge-approval`, `critical-files`, `mergeable`, `recency` and `ci-green` criteria (except `critical-files` for a class that
opts in, below). A `criticalFilesOnly` class (#12648) never waives this
criterion: `standing_auth_eval any` skips it.
