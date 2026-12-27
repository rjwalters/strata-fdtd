<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/sweep-wave-lifecycle.md for skill loom-sweep.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 2 of 5** of [`sweep-wave-lifecycle.md`](./sweep-wave-lifecycle.md).

### 1. Per-issue pre-flight (still per-issue, before the wave dispatch)

> **Aggressive-mode override (`all` sentinel).** When `SWEEP_ALL_AGGRESSIVE=true` (set **only** by the build-everything `all` sentinel — see "Build-everything sentinel (`all`)" under Validation rules), the hard-skip rules below are replaced by the recovery routing in the "Aggressive candidate taxonomy" table: stale `loom:building` is reclaimed (after the one-time `recover-orphaned-shepherds.sh --recover` pass), `loom:blocked` is probed and cleared where the blocker has resolved, `loom:epic` containers fan out to their `loom:epic-phase` children, and uncurated / `loom:triage` / `loom:curating` issues are curated inline before promotion. The existing-PR probe still runs first and still wins (an issue with an open PR is driven to Judge/Merge, never rebuilt). Only `loom:operator`, `loom:frozen` and a `loom:blocked` item waiting on a capability marker remain a hard skip — with the single narrow exception of a capability-matched `loom:blocked` item, which routes to the propose-only lane (#6893, #11861, see "Capability-aware lane"). Mode A/B explicit-list and NL sweeps leave the flag unset and use the conservative skips exactly as written below.

For each issue `N` in the wave, before any role skill is invoked:

0. **Read the resume checkpoint (if any).** Before any other pre-flight work for this issue:
   ```bash
   CHECKPOINT_PHASE=$(./.loom/scripts/sweep-checkpoint.sh phase N)
   ```
   `CHECKPOINT_PHASE` is one of: empty string (no checkpoint), `curator-done`, `builder-done`, `judge-rejected`, `judge-done`, `doctor-done`, `merge-done`. Carry this value through the rest of the lifecycle and use it at each phase to decide whether to skip.

   **Stale-checkpoint cleanup.** If a checkpoint exists for `N` *and* the issue's `state` (from step 1's `gh issue view`) is `CLOSED`, the checkpoint is stale (the issue was closed out-of-band — most commonly because a different sweep invocation already merged it, or a human closed it manually). Remove it with a warning and skip the issue entirely:
   ```bash
   if [[ -n "$CHECKPOINT_PHASE" && "$ISSUE_STATE" == "CLOSED" ]]; then
     echo "WARNING: stale sweep checkpoint for closed issue #N (phase=$CHECKPOINT_PHASE) — removing"
     ./.loom/scripts/sweep-checkpoint.sh delete N
     # Skip issue — does NOT contribute to this wave.
   fi
   ```

   **`merge-done` short-circuit.** If `CHECKPOINT_PHASE == "merge-done"`, the issue was already merged in a previous sweep run but the checkpoint was not deleted (rare — e.g., sweep was killed between the merge call and the delete call). Delete the checkpoint and log `already complete; skipping`. The issue does NOT contribute to this wave.

1. **Verify the issue is open and not already in flight.**
   ```bash
   # Plain `gh` — NOT "$GH_READ". This is claim arbitration: a 30s-stale label
   # set is exactly the window in which a competing Builder's `loom:building`
   # claim (or another sweep's freshly opened PR) lands, and answering from
   # cache would dispatch a duplicate builder onto claimed work. Uncached by
   # design — see "Cached forge reads (`gh-cached`)".
   gh issue view N --json state,labels,closedByPullRequestsReferences \
     --jq '{state, labels: [.labels[].name], linked_prs: [.closedByPullRequestsReferences[].url]}'
   ```
   - If the issue is closed, skip it (log a warning). It does NOT contribute to this wave.
   - **Split-parent skip (#13635).** Run `loom-daemon forge parent split-state --parent N` before claiming. Exit `0` (`SPLIT_ALL_CLOSED #a #b`: children exist and every one is closed) means the children carry the code: skip it, log "split parent, all children closed", and release any `loom:building` claim WITHOUT adding `loom:issue` (it re-enters intake/curation, where Curator closes it as already covered). Exit `1` (no children, or one is open) proceeds. Any other exit is unanswered, not an all-clear: treat it like exit `0` for the label rules above (never add `loom:issue` on its account). Does NOT contribute to this wave.
   - **`loom:epic` skip (#8881).** If the issue carries the label `loom:epic` — exact match; `loom:epic-phase` is a normal buildable unit and is NOT skipped — skip it: a tracking container has no buildable work. Log a warning with reason "needs decomposition (run Champion/Architect)". Does NOT contribute to this wave. (Conservative skip: under the `all` override above the taxonomy's fan-out row applies instead.) **This overrides Step 1a below**: an epic is skipped even when `--claim-owned` / `LOOM_SWEEP_CLAIM_OWNED` names `N`, and even when the operator listed `N` explicitly. It does not dispute that the claim is this session's own — it releases it. **NEVER add `loom:issue` to a skipped epic**: that re-arms the work finder, which re-claims it — a claim/release loop.
     ```bash
     # CLAIM_OWNED = the N of `--claim-owned N`, when passed.
     # No claim held by this session => change NO label at all.
     if [ "${CLAIM_OWNED:-${LOOM_SWEEP_CLAIM_OWNED:-}}" = "$N" ]; then
       gh issue edit "$N" --remove-label "loom:building"
       ./.loom/scripts/sweep-lease-renew.sh release "$N"
     fi
     ```
   - **Step 1a — daemon self-claim check (#3823, flag added #4111). MANDATORY: evaluate this FIRST, for every issue in the wave, before the claim-CAS probe immediately below — not only when a `loom:building` label happens to be noticed on `N`.** Two equivalent signals, either sufficient on its own:
     - `--claim-owned N` was present in this invocation's arguments (stripped during argument classification — see "Optional flags"), where `N` is the issue currently being pre-flighted; OR
     - the env var `LOOM_SWEEP_CLAIM_OWNED` is set and equals `N`.

     If either is true for `N`: `SweepRegistry::dispatch` flipped `loom:issue → loom:building` on the forge *immediately before spawning THIS session* (for immediate external visibility of the claim), and told this session so directly through two independent channels — the flag is literally part of the prompt this session is reading, the env var is in this session's own process environment. The `loom:building` label on `N` is therefore **this session's OWN daemon claim**, full stop. **Do NOT skip (sole exception: the `loom:epic` skip above). Do NOT run the claim-CAS probe below for this issue.** Proceed straight to step 2 as if you had just claimed `N` yourself, and do **not** reason further about `loom:building` label timing, `loom-daemon status` output, PID tables, or worktree presence to "double-check" whether another worker owns it — issue #4111 is precisely a daemon-dispatched child that built a plausible, evidence-citing case that it was racing a competing worker using those exact signals, while the conclusive `--claim-owned`/`LOOM_SWEEP_CLAIM_OWNED` marker for its own issue sat unread the entire time. Once either signal names `N`, no other signal can override that ownership.

     **The lease renewal loop for `N` is normally already running before this prompt begins — the daemon started it (Issue #7672). Run exactly one check, then act on it; do not reason further:**
     ```bash
     # Set by the dispatch that spawned this session iff its daemon starts the
     # renewal loop itself. If it names N, the loop is already running: do nothing.
     # If it is unset/empty (a pre-#7672 daemon), start it yourself — the #6180 fallback.
     if [ "${LOOM_SWEEP_LEASE_RENEW_DISPATCHED:-}" != "$N" ]; then
       ./.loom/scripts/sweep-lease-renew.sh start "$N" > /dev/null 2>&1 || true
     fi
     ```
     A daemon-dispatched claim on `N` also gets a lease record written by the dispatch itself (Issue #6179 — a `<!-- loom:lease host=... sweep=... -->` marker comment, its liveness signal being the comment's own forge-assigned `updated_at`, never a value in the marker text), and that record must be kept fresh for as long as this sweep is actively working `N`. `SweepRegistry::finish_issue_dispatch` issues the one-shot `start` itself (#7672) — `sweep-lease-renew.sh start <N> --watch-pid <this session's own pid> --host <the host it published> --sweep-id <this sweep's id>` — in the dispatch that spawned you, and sets `LOOM_SWEEP_LEASE_RENEW_DISPATCHED=<N>` to say so. When that marker names `N`, running `start` again would just fork a second loop PATCHing the same comment.

     **Why a check rather than an unconditional "don't":** the installed prompt and the daemon binary roll separately (`git pull` / `resync-installed.sh` refresh this file; only `loom update` rebuilds `loom-daemon`). During that skew a prompt that had simply *stopped* starting the loop would leave the sweep with no renewal from either side — the stale-lease reclamation #7672 fixed. All three combinations are safe: marker present ⇒ skip (the daemon did it); marker absent ⇒ start it (pre-#7672 behavior, unchanged); old prompt + new daemon ⇒ one harmless duplicate loop.

     **This did not make the daemon the renewer** — the #6129 hazard (role agents outlive the daemon that spawned them, so daemon-owned renewal would expire a live sweep's lease across an ordinary daemon restart) is still avoided, because only the *invocation* moved. `start` forks one loop, `disown`s it, and returns; the loop is fully detached, watches **this session's own pid** via `--watch-pid`, and therefore stops when this sweep stops — never when the daemon stops or restarts. Everything else about that loop is unchanged: default cadence 5 minutes (`--interval SECS` / `SWEEP_LEASE_RENEW_INTERVAL_SECS`), exact-match targeting of this sweep's own `loom:lease` comment via the `--host`/`--sweep-id` pair the dispatch published (#6485), self-terminating both when the watched pid dies and when this sweep's own lease yields (`<!-- loom:lease-yield ... -->`), and nothing to stop or clean up. Renewal failures are logged into this sweep's own log file (#6541). The lease IS read: the daemon's reclamation gate (#6286), its dispatch-time ordering check (#6287), and this sweep's own pre-push fence (#6309) all consume it.

     If the marker names `N` but the loop is nevertheless absent (a workspace with no `.loom/scripts/sweep-lease-renew.sh`, a helper that failed to start), the daemon logged it and dispatch proceeded anyway — the lease ages out exactly as it did before any of this existed, and `loom:building` remains the authoritative claim. The marker is a capability signal, not a success receipt; do not try to detect or compensate for that case here, and do not run `start` "just in case" when the marker names `N`.

     If neither signal is present, or both name a *different* issue than `N`, this step does not apply to `N` — fall through to the claim-CAS probe below. This is the normal case for an operator-run `/loom-sweep`, a GH Actions cron invocation, and every *other* issue in a daemon-dispatched wave (the flag/env var name only the ONE issue the daemon dispatched THIS session for).
   - If the issue has `loom:blocked`, skip it. Log a warning. Does NOT contribute to this wave.
   - If the issue has `loom:operator` or `loom:frozen`, skip it — a human must act or decide (credentials, infra rotations, manual deploys, hardware access, a ruling), or it is frozen. Log a warning with reason "operator" / "frozen". Does NOT contribute to this wave. **Checked before the existing-PR probe** so held issues aren't probed at all.
   - **Claim-CAS probe (#9453)** — `loom-daemon forge check-claim "$N"` (uncached) replaces the `loom:building` and open-PR skips and front-runs Step 1b's race window. Run only when Step 1a did **not** fire (`--claim-owned` claims carry their own label/lease):
     - **Exit 0 — skip `N`** (except `TRIAGE`, below), log the token: `BUILDING`, `LEASE_ALREADY_HELD <host> <sweep-id>`, `BRANCH_EXISTS feature/issue-N` (never a suffix branch — #9447), or `OPEN_PR #X` — which routes instead (Existing-PR probe below, never a Builder).
     - **Exit 0 with `TRIAGE` — continue pre-flight.** Curator has not decided `N` yet, so step 2 gives it a Curator pass, and step 2's route keeps a still-triaged issue away from the Builder. The token stops the probe before its lease and branch legs: Step 1b's exit `4` still skips a peer's fresh lease, and `worktree.sh` handles an existing branch when a Builder later runs (it resumes an orphan branch and refuses one that heads a PR closed unmerged). No Builder can hold an issue while `loom:triage` is on.
     - **Exit 1 — verified safe** (no open PR — the probe below is moot — no label, lease, or branch): go to step 2.
     - **Any other exit — skip `N`** (unanswered/Gitea, never an all-clear).
     - `--force-claim` (operator only) overrides label/lease/branch legs, never `OPEN_PR`.
   - **Existing-PR probe (#3359, #3677).** The set of open PRs for issue `N` is the **union of two GitHub-computed sources** — no body-grep. Both are additive and deduped by PR number before routing:

     1. **Closing-keyword PRs (`closedByPullRequestsReferences`, unchanged since #3359).** The `linked_prs` from the `gh issue view` above. GitHub's native `Closes/Fixes/Resolves #N` parser — populated only by closing keywords.
     2. **Non-closing cross-reference PRs (timeline, #3677), phrase-confirmed (#6216).** PRs that reference `N` with a **non-closing** phrase (`Part of #N` / `Contributes to #N`, the #3599 partial-increment convention — see `defaults/roles/builder-pr.md`) never appear in `closedByPullRequestsReferences` by design, so probe the issue's timeline for `cross-referenced` events whose source is a PR:
        ```bash
        # Plain `gh` — NOT "$GH_READ": same claim-arbitration carve-out as the
        # `gh issue view` read above (this probe decides whether to dispatch a
        # Builder at all).
        gh api "repos/OWNER/REPO/issues/N/timeline" --paginate \
          --jq '[.[] | select(.event == "cross-referenced"
                              and .source.issue.pull_request != null
                              and (.source.issue.repository.full_name | ascii_downcase) == ("OWNER/REPO" | ascii_downcase))
                 | {number: .source.issue.number, state: .source.issue.state}]
                | unique_by(.number)'
        ```
        This is GitHub's own reference parser surfacing **every** `#N` mention as a `cross-referenced` event, with `source.issue.pull_request` non-null when the referrer is a PR and `source.issue.state` giving its live state. Keep only entries whose `state == "open"` (lowercase — the timeline API returns lowercase states, unlike `closedByPullRequestsReferences`). **Same-repo guard (required):** `cross-referenced` events include references from *other* repositories (e.g. a sibling repo's PR mentioning `OWNER/REPO#N`); the `full_name` filter scopes the result to this repo so a foreign PR number is never misrouted to `gh pr view` below. It is case-insensitive because a local remote's owner/repo casing may differ from GitHub's canonical `full_name` (`2amlogic/x` vs `2AMLogic/x`); a case-sensitive compare silently drops every PR. This mirrors `closedByPullRequestsReferences`, which is inherently same-repo. GitHub does the text parsing, not a local regex (the #3267 lesson: don't hand-roll what GitHub already parses).

        **Phrase filter (required, #6216).** A `cross-referenced` event fires for **any** mention of `#N` — not only a partial-increment phrase — so a same-repo, open timeline hit from source 2 is only a candidate. For each candidate, fetch its body once and keep it only if it contains a `Part of #N` / `Contributes to #N` reference to **this** issue, tolerant of markdown emphasis/colon between phrase and `#N` (the convention `parse_dependencies` uses in `../../loom-guide/SKILL.md`, #4508):
        ```bash
        # One extra call per surviving candidate (bounded, not N×M — see the
        # cost note below).
        gh pr view <pr_number> --json body --jq '.body // ""' \
          | grep -iqE "(Part of|Contributes to)[*_:[:space:]]*#N([^0-9]|$)" \
          && echo confirmed || echo bare-mention
        ```
        `([^0-9]|$)` stops `Part of #1234` matching `#123`. `loom-daemon forge check-open-pr N` filters identically (#8940); its timeline leg also takes closing keywords — redundant with source 1, but it keeps the #4123 guard closed when the closes-graph leg cannot answer.

        Discard any candidate whose body does not match — a bare mention is not a partial-increment linkage and **must not** count as an open linked PR (it never feeds the union below or produces the `skip (existing PR #X in flight)` line). A discarded candidate may optionally get an advisory line visibly distinct from that skip line — e.g. `note: #N mentioned by open PR #Y, linkage not confirmed` — visibility only; it never changes routing.

     **Union, then filter at the per-PR read (#6217).** Merge the two source lists and dedupe by PR number, passing **every** source-1 PR through unfiltered at this step — `gh issue view --json closedByPullRequestsReferences` exposes only `id, number, repository, url` per entry, **not `state`**, so a `select(.state == "OPEN")` applied here matches nothing and silently drops every row (the #6217 bug: the union step has no `state` field to filter on). Source 2 needs no further filtering here — its timeline read already filtered to `state == "open"` **and** the phrase filter above discarded every bare mention (#6216), so only phrase-confirmed open PRs reach the union. For **every** candidate PR from the union (both sources), fetch its live state, labels, and draft flag — this per-PR read is the first and only point in the pipeline where `state` is available for a source-1 PR (`isDraft` rides along in the **same** read, so the draft/no-actionable-label row below costs no extra call, #8160):
     ```bash
     # Plain `gh` — NOT "$GH_READ" (routing read; must be live).
     gh pr view <pr_number_or_url> --json state,labels,isDraft --jq '{state, labels: [.labels[].name], isDraft}'
     ```
     **Apply the MERGED/CLOSED exclusion here, not at the union step**: drop any candidate whose returned `state != "OPEN"` (uppercase — `gh pr view --json state` returns uppercase; a source-1 PR can be MERGED or CLOSED, which is not the duplicate-builder hazard this probe exists to catch). Apply the routing rules below based on the count of distinct **open** linked PRs remaining (from either source):

     | Open linked PRs | Action |
     |-----------------|--------|
     | 0 | Continue with pre-flight (no behavior change). This includes the case where source 2's only hit(s) were bare mentions discarded by the phrase filter — the issue proceeds to Builder normally. |
     | 1, and it **is a draft** and/or carries **none** of `{loom:review-requested, loom:changes-requested, loom:pr}` (#8160) | **Skip the issue — dispatch neither Judge nor Builder.** Log `skip (existing PR #X is a draft / has no actionable label — not sweep-actionable)` with the PR URL; record it `skipped` in the summary. The issue-side twin of Mode C's C0 `no actionable label` skip (#6218): a PR that never entered the Loom pipeline (a human's draft, a `gh api`-opened PR, a bot bump) is not a freshly-built PR standing in for this wave's Builder, so Judge would post a verdict and flip labels on work nobody submitted for review, and a Builder would duplicate it. **Evaluated before every row below.** If the PR also carries `loom:operator` or `loom:blocked`, log the hold row's reason instead — both are skips, that one is more useful. |
     | 1, no `loom:pr` label, not caught above (not a draft; has `loom:review-requested` and/or `loom:changes-requested`) | **Skip Builder phase.** Log `skip (existing PR #X in flight)` with the PR URL. The existing PR is routed into the Judge phase (step 5) **for this wave** in place of a freshly-built PR; the Builder is not dispatched. Wave size shrinks by one per the pre-flight skip rule. |
     | 1, has `loom:pr` label, no `loom:operator` / `loom:blocked` | **Skip Curator + Builder + Judge.** Route the PR directly to Merge (step 7). The PR has already been judged. |
     | 1, has `loom:pr` label **and** `loom:operator` or `loom:blocked` | **Do NOT route to Merge.** The `labels` array from the same `gh pr view` read above already carries this — no extra call. A human hold, or Champion's merge-risk / critical-file hold (`loom:blocked` beside `loom:pr`, #11861), is in force; **skip the issue** rather than mutating anything — log `skip (PR #X held — <label>)` with the PR URL. Do not remove either label, and do not call `merge-pr.sh`. |
     | 2 or more | Log all PR URLs and skip the issue. This is a human-attention case (which PR is canonical?) — sweep does not pick one. |

     **The draft / no-actionable-label row is not "skip every unlabeled PR forever" (#8160).** Two shapes land in it. A PR that never entered the pipeline (human draft, bot bump) is correctly terminal — skip and move on. A **Loom-produced PR that merely lost its label** is recoverable: most often a Judge that removed `loom:review-requested` on claim and then died, leaving a stale `loom:reviewing` (or Doctor's `loom:treating`) overlay and no state label. Still skip — sweep does not relabel a PR to manufacture work for itself — but not silently: emit one advisory line beside it, e.g. `note: PR #X has a stale loom:reviewing overlay and no state label (branch feature/issue-N) — looks Loom-produced; re-adding loom:review-requested routes it to Judge next pass`. Tells: a `feature/issue-<N>` head branch, a claim overlay with no state label, a Loom bot author. **Advisory only** (the `all --prs` advisory's contract, #6218) — never a label write, never a routing change — and **fail closed**: ambiguous tells ⇒ skip without the advisory, since a missing note costs a line of output while a wrong Judge dispatch costs a verdict on a human's unfinished work.

     The closing-keyword path (`closedByPullRequestsReferences`, verified working in `gh` 2.93.0; matches the convention used in `champion-reference.md` and `champion-pr-merge.md`) is **untouched** — this is purely additive. It uses GitHub's native parser for `Closes/Fixes/Resolves #N` (and correctly excludes `Updates #N` / `Related to #N`); the timeline source covers exactly the non-closing references that field deliberately omits, narrowed to confirmed partial-increment references by the phrase filter above. Do **not** body-grep PRs for closing keywords (re-introduces the #3267 bug) — the phrase filter is a narrower, additive check layered on top of GitHub's own `cross-referenced` event, not a replacement for it. Per-issue the open-PR count is 0 or 1 in practice, so the timeline call + a body fetch per surviving source-2 candidate + a secondary `gh pr view` for routing is two or three extra calls per surviving candidate, not N×M.

2. **Read the issue body before briefing any builder.** This is a non-negotiable rule from prior sweep sessions (a misleading title hid the real requirement in the body). Skipped only if pre-flight already routed the issue to Judge/Merge via the existing-PR rules above — those branches use the PR as the source of truth, not the issue body.
   ```bash
   gh issue view N --json title,body
   ```
   This same `body` also feeds the file-surface estimate ("Overlap-aware wave partitioning" step 1): parse its `## Affected Files` section for the candidate's estimated surface. A missing / "To be determined" section leaves the surface *unknown* (excluded from overlap analysis, never blocked). The estimate is used only to schedule waves and to warn — **never** to create a stacking edge (#3729, scheduling signal only).

3. **Step 1b — publish this sweep's OWN lease record (in-session paths only; #6320, Epic #6165).** Run this for every issue `N` that survived step 1's skip rules **and** for which Step 1a did **not** fire — i.e. an operator-run `/loom-sweep`, a `--no-daemon` run, or a GH Actions cron invocation. (When Step 1a *did* fire the daemon already wrote the record at dispatch — do not publish a second one; that path only starts the renewal loop.)

   Every **daemon-dispatched** sweep publishes a `<!-- loom:lease host=... sweep=... -->` record naming its host and sweep id (#6179). Without one, an **in-session** claim is indistinguishable from an abandoned one: a daemon consulting lease records sees a bare `loom:building` label and reclaims it. In #6320 a bot re-claimed a **9-minute-old** in-session claim and its Builder `git reset --hard`ed away the first Builder's uncommitted edits in the shared worktree.

   ```bash
   # Publishes the lease, then keeps it fresh for this session's lifetime.
   # `$RUN_ID` is Step 0a's stable run id — reuse that literal, never a fresh one.
   set +e
   LEASE_IDENT="$(./.loom/scripts/sweep-lease-publish.sh publish "$N" --sweep-id "$RUN_ID" --require-ownership)"
   LEASE_RC=$?
   set -e
   if [ "$LEASE_RC" -ne 0 ] || [ -z "$LEASE_IDENT" ]; then
     echo "WARNING: skipping #$N — lease ownership was refused or could not be verified"
   else
     # Split with `read` (bash AND zsh); `set -- $LEASE_IDENT` never splits under zsh (#7876).
     read -r LEASE_HOST LEASE_SWEEP <<<"$LEASE_IDENT"
     ./.loom/scripts/sweep-lease-renew.sh start "$N" --watch-pid "$PPID" \
       --host "$LEASE_HOST" --sweep-id "$LEASE_SWEEP" > /dev/null 2>&1 || true
   fi
   ```

   - **Exit `4` means another sweep (any host) holds a fresh lease** — a live peer owns this claim. **Skip `N`** exactly like the claim-CAS probe's blockers above (log a warning; it does NOT contribute to this wave). Do not publish over it or contest the label.
   - **Only exit `0` with the published host/sweep pair proceeds.** Every other exit or missing pair skips `N` before Builder dispatch. Strict publication refuses an unreadable or unauthenticated prestate and a failed write; never retry without `--require-ownership`.
   - **End renewal when `N` completes or aborts** (#10229): `./.loom/scripts/sweep-lease-renew.sh release "$N" --host "$LEASE_HOST" --sweep-id "$LEASE_SWEEP"`, so a long-lived session does not leave `N`'s loop spending the REST pool (it also stops itself once `N` closes).
   - **Run the `start` line verbatim** (#7876): `--host`/`--sweep-id` (the two fields `publish` prints) pin renewal to *this* sweep's lease — without them it is "newest lease wins", so a peer's later comment stays fresh while this sweep's own expires; `--watch-pid "$PPID"` is explicit because the tool-call shell is reaped instantly (as in Step 0a, #4691); and `> /dev/null 2>&1` must stay — the disowned loop inherits any pipe (e.g. `| tail`) and blocks the calling tool call indefinitely.
   - **Publishing happens at pre-flight, before the Builder claims `loom:building`** — deliberately: the record's forge comment `id` then sorts **earlier** than a racing daemon dispatch's — exactly what the daemon's dispatch-time claim-then-verify-order check (#6287) reads to yield instead of co-occupying the worktree.

   The record is byte-compatible with the daemon's (`defaults/docs/lease-record.md`), so every reader consumes it: the reclamation gate (#6286) refuses to reclaim while it is fresh, dispatch-time ordering (#6287) yields to it, and this sweep's pre-push fence (`sweep-lease-fence.sh`, #6309) has a lease to fence against in-session too.

> **Pre-flight skip rule.** If `K` of the wave's `N` candidates are skipped at pre-flight (closed, claim-CAS `0` other than `TRIAGE` (#9453), `loom:blocked`, `loom:operator`, `loom:frozen`, `loom:epic`, any refused or unverified Step 1b publication (including a fresh peer lease, #6320), or multi-PR ambiguity), dispatch only `N - K` builders for this wave. Issues routed to Judge or Merge via the existing-PR rules consume a wave slot but skip the Builder dispatch. **Do not pull a candidate forward** from the next wave to backfill. Wave boundaries stay clean, and the next wave runs at its originally planned size.

> **This per-issue check is not the only re-verification point.** When a daemon/champion is active in the repo (roleRunner/champion-on-idle, or the legacy daemon), the wave *plan* itself can go stale between waves — see "8a. Wave-boundary candidate re-verification" below, which re-runs this same existing-PR probe and these same skip rules across the **whole remaining candidate list** once per wave boundary, complementing (not replacing) this per-issue check (#4884).

### 2. Curator phase (still per-issue, before the wave dispatch)

For each surviving issue `N` in the wave:

- **Premise gate, BEFORE any Curator dispatch (#8396).** `./.loom/scripts/premise-check.sh --issue N` — `0` proceeds; anything else means **do not dispatch a Curator for this issue**. On `11`, file the ruling with `loom-daemon operator-decision apply N --input d.json` (ranked options whose whys name the disagreement axis; adds `loom:operator`); on `10`/`12`/`13`/`1`, drop it from the wave, with the reason. After enrichment a reversal is already scoped and Champion is the next place it can be caught (#7855). Contract: `.loom/docs/premise-gate.md`.
- Decide the Curator invocation from the live issue with the block below, passing step 1a's `CLAIM_OWNED` when `--claim-owned` was passed; it prints `curate` or `skip`. A triaged issue gets a pass even when it already carries approval or a `curator-done` checkpoint: a Curator deferral keeps both labels, and only a new pass reads the filer's reply. An issue past the build, or held by another Builder (`loom:building`), never gets one. Step 1a's own claim is not another Builder's: the daemon dispatch swaps `loom:issue` for `loom:building` even while `loom:triage` is on, so an owned claim that still carries `loom:triage` gets its pass. On `curate`, load `../../loom-curator/SKILL.md` for `N`. Await each Curator sequentially with bounded, non-blocking `TaskOutput` polls (#6168, #3822).

```bash
curator_needed() {
  local issue owned=false
  if [[ "${CLAIM_OWNED:-}" = "$N" || "${LOOM_SWEEP_CLAIM_OWNED:-}" = "$N" ]]; then owned=true; fi
  issue=$(gh issue view "$N" --json state,labels) || { echo skip; return; }
  jq -er --arg phase "${CHECKPOINT_PHASE:-}" --argjson owned "$owned" '
    [.labels[].name] as $labels |
    (($labels | index("loom:triage")) != null) as $triage |
    if .state != "OPEN"
       or (["builder-done","judge-rejected","judge-done","doctor-done","merge-done"] | index($phase)) != null then "skip"
    elif ($labels | index("loom:building")) != null and (($owned and $triage) | not) then "skip"
    elif $triage then "curate"
    elif $phase == "curator-done" or any($labels[]; . == "loom:curated" or . == "loom:issue") then "skip"
    else "curate" end' <<< "$issue" || echo skip
}
curator_needed
```

- Set `CURATOR_OUTCOME` to the final outcome line returned by this invocation, or empty when skipped or unavailable. In one shell call for this issue, pass its checkpoint phase, run ID and optional `CURATOR_MODEL`, plus step 1a's `CLAIM_OWNED` when `--claim-owned` was passed. Re-read the live issue even on resume and use the printed route (#16379). Step 1a's ownership decides `loom:building`: the daemon's claim for this session routes `owned` (or `release` while `loom:triage` is still on), any other claim routes `building`.

```bash
curator_route() {
  local issue route owned=false
  if [[ "${CLAIM_OWNED:-}" = "$N" || "${LOOM_SWEEP_CLAIM_OWNED:-}" = "$N" ]]; then owned=true; fi
  issue=$(gh issue view "$N" --json state,labels) || { echo unreadable; return; }
  route=$(jq -er --arg phase "${CHECKPOINT_PHASE:-}" --argjson owned "$owned" '
    [.labels[].name] as $labels |
    (["builder-done","judge-rejected","judge-done","doctor-done"] | index($phase)) as $later |
    (($labels | index("loom:building")) != null) as $building |
    if .state == "CLOSED" then "closed"
    elif .state != "OPEN" then "unreadable"
    elif any($labels[]; . == "loom:blocked" or . == "loom:frozen" or startswith("loom:operator")) then "blocked"
    elif $building and $later == null and ($owned | not) then "building"
    elif ($labels | index("loom:triage")) != null then (if $building and $owned then "release" else "deferred" end)
    elif $later != null then "resume"
    elif $building then "owned"
    elif any($labels[]; . == "loom:curated" or . == "loom:issue") then "ready"
    else "deferred" end' <<< "$issue") || { echo unreadable; return; }
  if [[ ( "$route" = ready || "$route" = owned || "$route" = resume ) && "${CURATOR_OUTCOME:-}" = "LOOM_STEP_OUTCOME role=curator target=$N class=noop reason=needs_reproduction" ]]; then
    if [[ "$route" = owned ]]; then route=release; else route=deferred; fi
  fi
  echo "$route"
}
CURATOR_ROUTE=$(curator_route)
if [[ ( "$CURATOR_ROUTE" = ready || "$CURATOR_ROUTE" = owned ) && -z "${CHECKPOINT_PHASE:-}" ]]; then
  checkpoint_args=(write "$N" curator-done --task-id "$RUN_ID")
  if [[ -n "${CURATOR_MODEL:-}" ]]; then checkpoint_args+=(--model "$CURATOR_MODEL"); fi
  ./.loom/scripts/sweep-checkpoint.sh "${checkpoint_args[@]}" >&2 || CURATOR_ROUTE=unreadable
elif [[ ( "$CURATOR_ROUTE" = deferred || "$CURATOR_ROUTE" = release ) && "${CHECKPOINT_PHASE:-}" = curator-done ]]; then
  ./.loom/scripts/sweep-checkpoint.sh delete "$N" >&2 || CURATOR_ROUTE=unreadable
fi
if [[ "$CURATOR_ROUTE" = release ]]; then
  # Hand the owned claim back. Restore loom:issue only if the dispatch flip removed it:
  # that flip writes `unlabeled loom:issue` beside `labeled loom:building` in one call.
  flip=$(gh api "repos/{owner}/{repo}/issues/$N/events" --paginate --jq '.[]
    | select((.event == "labeled" or .event == "unlabeled") and (.label.name == "loom:issue" or .label.name == "loom:building"))
    | [.event, .label.name, .created_at] | @tsv') || {
    flip=
    echo "#$N label history unreadable, skipped restoring loom:issue" >&2
  }
  restore=$(printf '%s\n' "$flip" | jq -Rrs '
    [split("\n")[] | select(length > 0) | split("\t") | {event: .[0], label: .[1], at: (.[2] | fromdateiso8601)}] as $e |
    ([$e[] | select(.label == "loom:issue")] | last) as $approval |
    ([$e[] | select(.label == "loom:building" and .event == "labeled")] | last) as $claim |
    if $approval == null or $claim == null or $approval.event != "unlabeled" then "no"
    elif ($approval.at - $claim.at) <= 60 and ($claim.at - $approval.at) <= 60 then "yes"
    else "no" end') || restore=no
  if [[ "$restore" = yes ]]; then
    gh issue edit "$N" --remove-label "loom:building" --add-label "loom:issue" || CURATOR_ROUTE=unreadable
  else
    gh issue edit "$N" --remove-label "loom:building" || CURATOR_ROUTE=unreadable
  fi
  if [[ "$CURATOR_ROUTE" = release ]]; then loom-daemon lease release "$N" >&2 || CURATOR_ROUTE=unreadable; fi
fi
printf '%s\n' "$CURATOR_ROUTE"
```

If the block reports unreadable label history on stderr, include that issue’s diagnostic in the run summary alongside its final route.

- **closed** — delete the live checkpoint and end lease renewal. A Curator that just closed the issue contributes `closed (curator: <reason>)`; a closure discovered on resume is external. Skip steps 3–7.
- **blocked** — record `blocked (curator parked: <reason>)` for a hold applied by this pass, end renewal and skip steps 3–7.
- **building** — another Builder already holds the issue and has no completed build checkpoint yet. Leave its claim and checkpoint in place and skip promotion and dispatch for this candidate.
- **owned** — step 1a's daemon claim for this session replaced `loom:issue` with `loom:building`. The dispatch already approved it, so skip step 3 and dispatch its Builder in step 4.
- **deferred** or **unreadable** — end renewal and skip steps 3–7. Deferral clears a stale `curator-done`. Report a failed operation and any preceding changes: on hand-back, a successful checkpoint deletion still stands if the label edit or lease release fails.
- **release** — the Curator deferred an issue step 1a's claim holds. The block cleared any stale `curator-done` before removing `loom:building`, restored `loom:issue` only when history confirmed the dispatch had removed it, then ran `loom-daemon lease release N` (#12103), which also ends renewal. The issue is back in Curator's queue (`loom:triage`; the Builder's `check-claim` refuses it). Record `deferred (curator: <reason>)` and skip steps 3–7.
- **resume** — skip approval and use step 4’s checkpoint to locate the existing PR. The Builder may already have replaced `loom:issue` with `loom:building`.
- **ready** — continue to step 3.

Decomposition children a Curator files for an oversized candidate are **not** swept by this run: they were created during the run, and the candidate set is frozen ("Frozen candidate set" in [`sweep-arguments.md`](./sweep-arguments.md)). Append each child it filed to `FILED_THIS_RUN` as `curator=#M`; a candidate it closed or parked files nothing.

> **The `check-main-clean.sh` backstop (Builder phase, below) does NOT cover the Curator phase.** It runs after each Builder's `TaskOutput`, so a Curator working in the main checkout (e.g. reproducing a measurement while re-baselining an issue) gets no equivalent check — and a cron Curator outside `/loom-sweep` gets none at all. Curators self-enforce the worktree-or-restore rule in [Running Measurement / Board-Pipeline Reproductions](../../loom-curator/references/curator-activities.md#running-measurement--board-pipeline-reproductions-worktree-or-restore-4991) (#4991).
