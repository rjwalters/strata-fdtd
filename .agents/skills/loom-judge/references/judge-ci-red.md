<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/judge-ci-red.md for skill loom-judge.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Judge: CI Is Red — Readable Job Log, Named Test, Recorded Flake Rerun (#12011)

**Load when**: `loom-daemon forge wait-checks` printed `LOOM-CHECKS-RED`, or
`post-verdict.sh … approved` exited 6, and a CI-failing verdict is next.
For pending CI with no check-runs, follow [Zero check-runs at the reviewed head](./judge-ci-pending.md#zero-check-runs-at-the-reviewed-head).

## Why this exists

On PR #11974 (YAML and docs only) a Judge posted `changes-requested` +
`loom:ci-failure` because one leg, `Rust Unit Tests (2/3)`, was red while other
jobs still ran, and the verdict named no test: `gh run view --log-failed`
cannot read a log until the whole run completes. The test was a tracked flake
(#11073); attempt 2 was green minutes later. This file prevents two things: a
CI verdict that names no test, and a changes-requested for a known flake.

A run still in progress **does** carry a verdict once one of its jobs has
completed `failure` (operator ruling 2026-11-30, #15946): that job's log is
readable through the API while `gh run view` still refuses, so `wait-checks
--settle-red` reports `RED` on it at once instead of one empty Judge step per
re-dispatch until an hour-long sibling job ends. The verdict names the failing
test or step from that log, exactly as for a finished run. A run where
nothing has failed yet is still pending ("When CI is Pending" in judge.md).

## 1. Take the settled snapshot

Reuse a settled snapshot and its stderr from the same head when available.
If you came here from a raw RED or an approval refusal without that evidence,
take one bounded snapshot:

```bash
loom-daemon forge wait-checks <number> --timeout 20 --settle-red
```

Read the first stdout line and any stderr directly from the tool result, including after an `agy` wakeup. Treat a snapshot stamped for a different head as `LOOM-CHECKS-HEAD-MOVED`.

| First line | Action |
|---|---|
| `LOOM-CHECKS-HEAD-MOVED*` | Hand back per judge.md "When CI is Pending" so a later Judge reviews the new head. |
| `LOOM-CHECKS-TIMEOUT*` | CI is pending: nothing has failed yet, or the only failure is a check no Actions read can address (the stderr `--settle-red: already failing` note names it; such a check waits for every check to settle, #12011). A CI-failing verdict requires a failing job whose log is readable. Hand back per judge.md "When CI is Pending" in a daemon Judge step (`step-judge-*` sweep id) or a batch. Only an attended/manual single-PR invocation without a `step-judge-*` sweep id may instead wait in the foreground with `--timeout 1800 --settle-red`. |
| `LOOM-CHECKS-NO-RUN*` | Follow judge.md "When CI is Pending", including the zero-check-runs exception. |
| `LOOM-CHECKS-GREEN*` / `-NONE*` | The red was superseded. Continue the review. |
| `LOOM-CHECKS-RED*` | Red: every failing job has completed, whether or not its run has. Stderr prints `<name>\t<url>\t<run_id>` per failing check. Go to step 2. |
| `-ERROR*` or empty (older binary without `--settle-red`, or Gitea) | Run `gh pr checks <number>` once. If any check is still pending, treat it as TIMEOUT. |

## 2. Name the failing test or step

For each `run_id`, read its failed jobs' logs. Ask first whether the run has
finished — `gh run view` refuses mid-run, the REST API does not (measured
2026-11-30):

```bash
gh api repos/{owner}/{repo}/actions/runs/<run_id> --jq '{status, attempt: .run_attempt}'
gh api repos/{owner}/{repo}/actions/runs/<run_id>/jobs --jq '.jobs[] | select(.conclusion=="failure") | {id, name, url: .html_url, steps: [.steps[] | select(.conclusion=="failure") | .name]}'
```

- **Run `completed`**:
  ```bash
  gh run view <run_id> --json attempt,jobs -q '{attempt, failed: [.jobs[] | select(.conclusion=="failure") | {name, url, steps: [.steps[] | select(.conclusion=="failure") | .name]}]}'
  gh run view <run_id> --log-failed | grep -E 'FAILED|FAIL |panicked|^failures:|error(\[|:)' | head -40
  ```
- **Run `in_progress`** (operator ruling 2026-11-30, #15946): `attempt` is the
  first command's; for each failed job `id` the second lists,
  ```bash
  gh api --allow-escape-sequences repos/{owner}/{repo}/actions/jobs/<id>/logs | grep -E 'FAILED|FAIL |panicked|^failures:|error(\[|:)' | head -40
  ```
  `--allow-escape-sequences` is required: a runner log carries ANSI color
  codes, and without it `gh api` exits 1 printing nothing (measured). A `gh`
  too old for the flag rejects it (`unknown flag`): run the same command
  without it.

Write down the failing **test** (full path, e.g.
`observability::sender::tests::a_batch_is_cut_at_the_byte_budget_and_never_below_one_envelope`).
If the failure is not a test (clippy, fmt, a `check-*.sh` gate, a build), name
the **step** — the failed step's `name` is in the jobs listing above. "A job
failed" is not a name. A check with `run_id` `-` (not an Actions run) has no
log here: name the check and its URL, then go to step 5.

**Fail closed on an in-progress run (#12011 still holds):** there, a
non-zero exit, an empty log, or a jobs listing that cannot be read means
**no verdict**: hand back per judge.md "When CI is Pending", never a verdict
that names no test. So does a log that names neither a test nor a step — the
verdict names one of the two, never "a job failed". A daemon step is drawn
again after its cooldown, and once the run completes the `completed` recipe
applies, so the hand-back is bounded by the run's duration.

## 3. Flake or regression?

Route to step 4 only when **all** of these hold. Otherwise go to step 5.

- **Attempt 1.** Each failing run's `attempt` is `1`. A head that goes red again on
  attempt 2 or later gets the normal verdict. Never rerun the same head twice.
- **Every failing test qualifies**, by one of:
  - **Tracked flake**: an issue, open or closed, whose title calls a test
    flaky or intermittent and whose title or body names that exact test
    (`gh issue list --state all --search '"<test name>" in:title,body'`).
    Merely naming it (the issue that added it, this PR's own) does not count.
    A closed tracker still counts: its fix did not hold (#11073). The diff
    must not touch that test or the code it exercises: there a red is the
    PR's until proven otherwise.
  - **Untouched**: the diff touches neither the test, the code it exercises,
    nor its fixtures, **and** the diff touches no CI or test-harness config
    (`.github/workflows/*`, `.config/nextest.toml`, `Cargo.toml`/`Cargo.lock`,
    build scripts, test fixtures). A CI-config diff can make an untouched test
    fail for real, so it never qualifies as untouched (it can still be tracked).
- **No failing step is a deterministic gate** (lint, fmt, build, `check-*.sh`)
  unless an open issue tracks that exact gate as flaky.

A PR-caused red misread as a flake costs one rerun: a red on attempt 2 gets
the normal verdict, and the tracker comment keeps attempt 1 on record.

## 4. Flake route: record, then rerun once

1. **Record it** (#7789: a retry records, it does not hide) — once per head.
   If an open tracker exists, comment on it: the test, the PR, the head SHA,
   the run and job URLs, and "attempt 1, rerun requested by Judge". Otherwise
   (none, or only closed ones, which you link) file one:
   `./.loom/scripts/create-issue.sh --title "test flake: <test> fails on <job>" --label loom:triage --body-file <scratch file>`
   with the same facts plus why the diff cannot reach it. A comment on that
   tracker already naming this head (an earlier pass left it while the run
   was in progress) is the record: add nothing.
2. **Rerun — only once the failing run is `completed`.** While it is still
   `in_progress`, do not rerun: both `forge rerun <run_id> --failed` and
   `forge rerun --job <job_id>` are refused (`HTTP 403 … This workflow … is
   already running`, measured 2026-11-30). The flake is recorded above, so
   hand back per judge.md "When CI is Pending" with no verdict, exactly as
   after a successful rerun below. The spawn gate admits a mid-run red, so a
   daemon Judge step is drawn again after its cooldown: while the run is
   still going, each such pass ends here the same way, with nothing new
   recorded; once the run has completed, that pass goes straight to the
   rerun. On a `completed` run:
   `loom-daemon forge rerun <run_id> --failed`, and branch on its sentinel as
   `ci-refusals-reference.md` shows. On `LOOM-RERUN-DENIED …` or `ERROR`, go
   to step 5 and quote the refusal in the verdict — unless the refusal says
   the run is still running: that is the hand-back above, never a
   `changes-requested` for a tracked flake.
3. **On `LOOM-RERUN-OK`**: post a PR comment naming the test, the tracker and
   the rerun, with this body (the last line is required: `post-verdict.sh`'s
   stale-read gate counts a marker-less same-user comment as a human comment
   newer than the review start and refuses your own verdict):

   ```
   CI flake rerun: `<test>` failed on `<job>` (attempt 1, head `<sha>`).
   Tracker: #<tracker>. Rerun requested via `loom-daemon forge rerun <run_id> --failed`.
   <!-- loom:ci-flake-note -->
   ```

   Add no end-state label and no `loom:ci-failure`. In a daemon Judge step
   (`step-judge-*` sweep id) or a batch, hand back per judge.md "When CI is
   Pending", leaving `loom:review-requested` in place and releasing the claim.
   Only an attended/manual single-PR invocation without a `step-judge-*`
   sweep id may instead wait for the rerun with
   `wait-checks --settle-red --timeout 1800` and continue from step 1.

## 5. The CI-failing verdict

Run the Verdict-Time CAS Recheck immediately before this. **Do NOT approve.**
For an external approval-required workflow, say so and point at the operator,
not the Doctor.

```bash
./.loom/scripts/post-verdict.sh <number> changes-requested "$VERDICT_SHA" --body "$(cat <<'EOF'
❌ **Changes Requested - CI Failing**

Run <run_id> (attempt <N>) is red — <the run finished | the job completed while the run was still in progress>:

- `<check name>`: test `<test path>` (or step `<step name>`) — <one-line error from the log> — <job url>

Not routed as a flake because: <the test is in code this PR changes / attempt <N> of this head is red again / rerun refused: LOOM-RERUN-DENIED …>.

Please fix these issues before the PR can be approved. I'll evaluate again once CI passes.

<!-- loom:ci-gate-only -->
EOF
)" && \
  gh pr edit <number> --add-label "loom:ci-failure"
```

`post-verdict.sh` applies and verifies the workflow transition itself
(`loom:changes-requested` on; `loom:pr`, `loom:reviewing` and
`loom:review-requested` off), so never repeat it. The only label you add is the
companion `loom:ci-failure`, and only after the script exits 0. On exit 8 run
the repair command it prints, then add the companion label.

Every failing check gets a line, and every line names a test or a step.

**Do not add `loom:blocked` for a CI-only gate** (#10178). The verdict label and
`loom:ci-failure` are the whole gate; the daemon returns the PR to review when the exact head goes
green, but only for a verdict carrying `<!-- loom:ci-gate-only -->` (put it in
the body only when CI is the **sole** finding) and no `loom:blocked` other than
a park record with no blocker and `reason="ci-gate"`. If you must park it:
`loom-daemon park-record apply --issue <number> --reason ci-gate --by judge`.
