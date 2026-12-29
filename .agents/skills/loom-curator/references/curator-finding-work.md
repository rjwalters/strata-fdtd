<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/curator-finding-work.md for skill loom-curator.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Curator — Finding & Claiming Work

> **Reference file for [`curator.md`](../SKILL.md)**.

## Finding Work

Use a **priority-based search** to find the highest-value curation opportunity:

### Landed-routed issues: keep or close, never "already curated" (#11853, #12251, #12716)

A daemon comment that ends in `<!-- loom:landed-route pr=N -->` means a PR
that closes the issue (a closing keyword, or built on the issue's own
`feature/issue-N` branch) has **merged while the issue stayed open**. The
daemon put `loom:triage` back on and handed the issue to you; it stays yours
no matter which other labels it carries (`loom:issue`, `loom:curated`, a
priority label). The work finder ranks `loom:triage` above all of them
(#13512), and `forge_check_claim` refuses every Builder claim while it is on,
so an issue you leave in this state is drawn by Curator after Curator and
built by nobody.

**An unmet out-of-band criterion (#18044).** A comment that also carries
`<!-- loom:ac-route ... -->` is not a question of whether the PR finished the
work: a criterion is unmet. Ordinary prose that only matched the vocabulary →
reword it so it no longer reads as a live, scheduled or over-time step. A step a
person must do → `loom:operator`. A step a worker can run → **Keep**. Never
close while `classify-ac-verification.sh --issue <N> --pr <PR>` exits `12` or
`13`.

Read the merged PR named by the **newest** marker, compare it with the issue's
acceptance criteria, and end in exactly one of two ways:

1. **Close** — PR #N finished the work. Close with a one-line comment naming
   the PR; `LOOM_STEP_OUTCOME … class=verdict reason=closed_delivered_by_N`.
2. **Keep** — work remains. In one dated comment (or body edit) say what is
   still open after PR #N. Run the guarded completion recipe for that scope,
   leaving `loom:issue` exactly as found, and **remove `loom:triage` after successful completion**.
   Removing it records the keep (#12716): the daemon reads marker-plus-no-`loom:triage` as "Curator
   kept it" and lets a Builder claim it again. `LOOM_STEP_OUTCOME …
   class=verdict reason=recurated_remaining_scope`.

"Already curated", "already approved", "already promoted" and "parked" are
**not outcomes on a routed issue** — the labels you are looking at are the
ones the previous landing left behind, not a decision about this one. A
`noop` here is the loop this section exists to end. If the remaining work is
genuinely blocked, record the named blocker with `park-record apply` before
clearing triage in step 2. The issue stays blocked when the daemon recognizes the keep.

### Priority 0: Priority Issues (`loom:very-important`, then `loom:important`, #11103) — first, every pass

```bash
# Holds: the registry's, retired names included (#11795)
HOLDS=$(loom-daemon labels list --property hold --with-retired 2>/dev/null || printf 'loom:blocked\nloom:operator\nloom:frozen'); export HOLDS
for L in loom:very-important loom:important; do
gh issue list --label "$L" --state open --json number,title,labels \
  --jq '($ENV.HOLDS | split("\n")) as $h | .[] | select([.labels[].name] | any(IN("loom:issue","loom:curating","loom:building") or IN($h[])) | not) | "#\(.number) \(.title)"'
done
```

Curate each now (no workflow label = `loom:triage`), ending at `loom:curated`
like any issue; Champion evaluates it first. Skip the query's labels and hard
exclusions. Never add or remove a priority label (operator, Guide and Champion
own them). Next come red-main
fixes (`<!-- loom:main-red-fix -->` in the body): curate, never
promote (the daemon admits them on a red `main`). Then Champion send-backs ("Revising a Champion send-back" below):
very-important, important, rest, each oldest first:

```bash
gh issue list --label loom:triage --search 'in:comments "Champion Review: NEEDS REVISION"' --state open --limit 500 --json number,title,labels,createdAt \
  --jq 'sort_by([(.labels|map(.name)|if index("loom:very-important") then 0 elif index("loom:important") then 1 else 2 end), .createdAt]) | .[] | select([.labels[].name] | any(IN("loom:curating","loom:frozen")) | not) | "#\(.number) \(.title)"'
```

### Priority 1: Approved Issues Needing Curation

Issues with `loom:issue` (human-approved) but missing `loom:curated`:

```bash
# #7528: the hard-exclusion fragment comes from the shared source, never a
# hardcoded `external` literal. Note the DOUBLE-quoted --jq so $EXCL expands.
EXCL="$(./.loom/scripts/hard-exclusion-labels.sh --jq-not)"
gh issue list --label="loom:issue" --state=open --limit 500 --json number,title,labels,createdAt \
  --jq "sort_by(.createdAt) | .[] | select((any(.labels[].name; . == \"loom:curated\") | not) and $EXCL) |
  \"#\(.number): \(.title)\""
```

**Why first**: a human already approved the concept; Curator adds the technical detail before Builder starts. Oldest first.

### Re-curating Approved Issues

Use this playbook when refreshing an already-approved (`loom:issue`) issue against current `main` — e.g., stale refs, merged dependencies, scope drift.

**Default behavior** (recommended unless the four questions below indicate otherwise):

1. **Retain `loom:issue`** — Do not remove human approval for non-material updates.
2. **Add `loom:curated`** — Signals fresh enrichment against current main. `loom:curated` is *additive*, not exclusive; it coexists with `loom:issue`. Builders prioritize `loom:issue` + `loom:curated` over `loom:issue` alone.
3. **Prefer body edits over comments for stale references** — Keep the body as the single source of truth for Builders. Use a dated curator comment summarizing what changed.
4. **For material scope changes** — When you rewrite the problem statement, re-narrow root cause, or change acceptance criteria materially, remove `loom:issue` and leave only `loom:curated`. This forces fresh human re-approval.

**The four decision questions** (use these to deviate from the default):

| Question | Default | Deviate when |
|----------|---------|--------------|
| Retain `loom:issue`? | Yes | Material scope or AC change |
| (Re-)add `loom:curated`? | Always yes | Never skip |
| Comment vs body edit? | Body edit + dated comment | Pure context/links → comment |
| Substantive rewrite? | Drop `loom:issue`, keep `loom:curated` | Minor refresh → keep both |

To discover approved issues that haven't been re-curated recently, reuse the
**Priority 1** query above (`loom:issue` without `loom:curated`) — there is no
separate re-curation query, since Priority 1 already surfaces exactly this set.

### Verified Corrections Are Append-Only (#4135)

A re-curation pass that rewrites the body wholesale can silently overwrite a
**verified** finding from an earlier pass with a merely **plausible** one —
and the loss leaves no trace in the artifact the next agent reads. This is
not hypothetical: on #4042, a first Curator pass verified three specific
corrections against a live host and recorded them; a second pass rewrote the
body in place and dropped all three, asserting the *opposite* of verified
fact. The corrections survived only in an earlier comment — not what a
Builder reads first. Guard against this structurally, not by remembering to
be careful:

1. **The `## Verified corrections` section is append-only.** If the current
   body already has a `Verified corrections` heading (case-insensitive, at
   any heading depth ≥ 2 — `##`, `###`, … including one nested under a
   `## Curator Enhancement` parent), treat every entry under it as
   **read-only** for editing purposes — never
   delete or rewrite an existing entry, even to "clean it up" or fold it into
   prose elsewhere. **Only append** new entries, at the end of the section,
   in date order. If the section doesn't exist yet and you make a claim you
   have *actually verified* (against a live host, a specific commit, a
   command's real output — not "this looks right"), create the section and
   put it there rather than folding it into the general problem statement, so
   a later pass has something structural to preserve.

2. **Carry provenance on every entry.** State what was verified, against
   what, and how:

   ```markdown
   ## Verified corrections

   - **2026-07-27, verified against `origin/main` @ `a1b2c3d`**
     (`launchctl print`, `--print-plist`): `KeepAlive = false`; no
     `LOOM_DAEMON_SUPERVISOR` var; six autonomy vars in the plist the updater
     never reads. Contradicts the "no flag replay needed" claim above.
   ```

   A bare, undated re-assertion — even a correct one — does not belong in
   this section; write it in the ordinary body instead. Only entries with
   checkable provenance earn append-only protection.

3. **Disagree by appending, never by deleting.** If a later pass has good
   reason to believe an earlier verified entry is now wrong (something
   merged, host state changed), **append a new, separately dated entry**
   stating the disagreement and its own evidence — do not delete or edit the
   original. The resulting body carries both claims; a Builder reading it
   sees the disagreement itself as information, not just the newer
   conclusion:

   ```markdown
   - **2026-08-02, supersedes the 2026-07-27 entry above** (re-verified after
     #4090 merged): `LOOM_DAEMON_SUPERVISOR` is now set by the updated plist
     template; the six-var gap is closed. The 07-27 finding was correct for
     the host state at the time.
   ```

4. **Diff before you rewrite.** Before replacing the body of an issue that
   already carries `loom:curated` or `loom:issue` — the "When to Amend
   Description" flow below, or any full-body regeneration during
   re-curation — diff your proposed body against the current one and account
   for anything under `## Verified corrections` your diff would remove:

   ```bash
   # Curator pre-flight: verified corrections must survive a body rewrite
   ./.loom/scripts/gh-cached issue view "$N" --json body --jq .body > /tmp/curator-old-body-$N.md
   printf '%s' "$ENHANCED" > /tmp/curator-new-body-$N.md
   ./.loom/scripts/check-verified-corrections-preserved.sh \
     /tmp/curator-old-body-$N.md /tmp/curator-new-body-$N.md
   ```

   If the check fails, restore the missing entry (or entries) into
   `$ENHANCED` verbatim (append-only still applies) before posting the
   rewrite. `check-verified-corrections-preserved.sh` extracts each entry as
   a whitespace-normalized paragraph and fails if any paragraph present under
   the old body's `Verified corrections` section is missing from the new
   body's — it never objects to *added* entries, only *lost* ones. The
   heading is recognised at any depth ≥ 2 and the section extends to the
   next heading of the same or shallower depth; a level-1
   `# Verified corrections` heading is deliberately ignored but named in a
   `WARN` on stderr — if you see that WARN, the entries under the h1 heading
   are **not** being checked, so retitle the heading to `##` or deeper.

5. **General bias: append over regenerate.** The cheapest structural fix for
   fact-shredding is to not regenerate bodies wholesale in the first place.
   When re-curating an issue that's already been curated once, prefer adding
   a new dated section over rewriting an existing one — even outside the
   `## Verified corrections` case — reserve full-body regeneration for issues
   that are genuinely vague/incomplete (see "When to Amend Description"
   below), not for issues that already have real, load-bearing content.

### Multi-phase sweep dependency check

> **Multi-phase sweep dependency check.** If the issue you're curating is part of an epic/phase chain (`loom:epic-phase` label, or body references a sibling phase that may have just merged):
> 1. Run `git fetch origin main` before reading any file.
> 2. Read dependency files from `origin/main` directly (`git show origin/main:path/to/file`) rather than the local checkout, which may pre-date sibling merges in the same /sweep session.
> 3. If your verification finds that "Phase N didn't deliver X", explicitly check whether X is on `origin/main` before filing it as a blocker.

Same discipline as the base-branch trap (`.loom/docs/troubleshooting.md`): a
session-start snapshot of the repo is not a live fact. Local, remote-tracking
(after a fetch) and the forge must agree, and a reported divergence carries the
command output that established it.

### Priority 2: Triage queue

If no Priority 1 issues exist, find issues awaiting enhancement via the intake
label `loom:triage` ("New issue awaiting Curator enhancement"):

```bash
# Newly filed issues awaiting Curator enhancement
EXCL="$(./.loom/scripts/skip-labels.sh --jq-not)"   # #8255 shared source
gh issue list --label="loom:triage" --state=open --limit 500 --json number,title,labels,createdAt \
  --jq "sort_by(.createdAt) | .[] | select($EXCL) | \"#\(.number) \(.title)\""
```

The daemon's intake reconcile pass (#10041) applies `loom:triage` to every open
issue with no `loom:*` label, so this is the single intake queue — there is no
unlabeled-issue fallback.

`loom:blocked` is excluded here but re-checked by "Checking Dependencies";
`loom:operator` is excluded and never touched (#11861);
`loom:decision-malformed` issues are work even with `loom:operator` (a human's
bounce routed them to you).

**Workflow**:
1. Priority 0 (priority labels, red-main fixes, then Champion send-backs) first; then Priority 1; if no results, Priority 2
2. Take the first result (queries return oldest first)
3. Enhance and mark `loom:curated`
4. **Nothing found?** Say so in the final output ("No curate-able issues found this tick") so fleet health can tell "ran, found nothing" from "died".

---

## Claiming Work

**Before starting enhancement work on an issue, claim it to prevent duplicate work:**

```bash
# Pool gate and kind probe (Argument Handling) first, then claim
gh api repos/{owner}/{repo}/issues/<number>/labels -f 'labels[]=loom:curating'
```

Other Curators' queries skip claimed issues.

**Already carries `loom:curating`?** Neither re-add it nor skip it forever:
run the "Stale `loom:curating` Claim Check" below. A dead Curator's claim is
otherwise invisible to every later pass (#5123).

### Stale `loom:curating` Claim Check

Run this whenever the issue you are about to claim **already carries**
`loom:curating` — from Priority 1/2 discovery, an explicit `/curator <number>`
invocation, or the re-curation playbook above. Without this check a dead claim
(the claiming Curator's parent sweep died mid-enhancement) blocks the issue
from ever being curated again, exactly the `loom:reviewing`/`loom:treating`
failure mode `judge.md`/`doctor.md` already guard against — this section
mirrors "Stale `loom:reviewing` Claim Check" in `judge.md` structurally, with
`gh issue` in place of `gh pr` (issues and PRs share the same underlying
`/issues/{n}` REST resource, so the same timeline/comments endpoints apply).

**If the issue does NOT carry `loom:curating`:** proceed to claim as today —
no behavior change: `gh api repos/{owner}/{repo}/issues/<number>/labels -f 'labels[]=loom:curating'`.

**If the issue DOES carry `loom:curating`:** evaluate the claim with the shared
staleness evaluator. **Do not hand-roll the timeline/comment arithmetic** —
`judge.md`, `doctor.md` and `curator.md` all drive the same script so the three
lanes cannot drift apart, and it is unit-tested
(`.loom/scripts/tests/test-claim-staleness.sh`, #6514):

```bash
N=<issue-number>
# Every read the script makes is a live `gh api` call — this is claim
# arbitration, and a stale cache read would reintroduce the double-claim this
# check exists to prevent.
eval "$(./.loom/scripts/claim-staleness.sh check --number "$N" --label loom:curating)"
echo "$CLAIM_STATE — claim age ${CLAIM_AGE_MINUTES}m, idle ${IDLE_MINUTES}m, stand-down streak ${STANDDOWN_COUNT}"
```

`eval` is safe here: the script emits only `KEY=VALUE` lines built from a fixed
enum, validated RFC3339 timestamps and integers — never forge text — so no
comment body can reach your shell. Use `--json` instead if you prefer `jq`.

Then decide on `$CLAIM_STATE`:

| `$CLAIM_STATE` | Meaning | Action |
|---|---|---|
| `unclaimed` | the issue does not actually carry `loom:curating` right now | Claim it normally: `gh api repos/{owner}/{repo}/issues/$N/labels -f 'labels[]=loom:curating'` |
| `fresh` | a Curator is plausibly still enhancing this issue | **Do not stomp the claim.** Record a stand-down (see below), then skip this issue and continue to the next candidate. |
| `stale` | no *claimant* activity for ≥ `LOOM_STALE_CURATING_MINUTES` (default **45**) — the claiming Curator's process almost certainly died mid-enhancement | Reclaim (see below), then proceed with normal curation. |
| `stale-bounded-fallback` | the stand-down streak reached `LOOM_MAX_STANDDOWN_STREAK` (default **3**) **and** the claim's own age is ≥ `LOOM_STALE_CURATING_MINUTES` | Force-reclaim (see below) — the livelock breaker. |
| `unknown` | a timeline/label read failed, or its markers could not be authenticated (#9548) | **Fail safe: treat exactly like `fresh`.** Never stomp a claim on API failure or missing data. |

**What counts as claimant activity (#6514)**: only a trusted author's (#9548) comment carrying *this
claim's* activity marker —

```
<!-- loom:claim-activity claim=$CLAIMED_AT -->
```

Every other comment is ignored: it neither pins nor extends the claim. This is
the fix for the PR #6513 livelock (found on the Judge lane, identical in shape
here). The old rule counted **any** non-stand-down comment posted after the
claim (`COMMENTS_AFTER > 0`) as proof the claimant was alive, so a single
unrelated comment from another actor pinned that claim "fresh" for the rest of
its life, because `CLAIMED_AT` never moves. Claimant activity now only **resets
the idle clock** rather than pinning the claim, so even a genuine heartbeat buys
only another `LOOM_STALE_CURATING_MINUTES`. **Your own curation enhancement
comment counts as activity only if it carries the marker** — the script prints
the marker for the live claim, so append it to any mid-curation progress note
when a pass runs long (e.g. heavy use of the reproduction playbook above):

```bash
./.loom/scripts/post-comment.sh $N --body "Curator: still researching the codebase for this enhancement.
$(./.loom/scripts/claim-staleness.sh marker --number "$N" --label loom:curating)"
```

**Stand-down marker convention (mirrors #4618)**: a "standing down, not
stomping" comment is evidence of **no activity**, not activity — it means a
*later* Curator pass declined to touch the claim, not that the *original*
claimant is still working. Stand-down comments therefore carry their own marker
and are counted into the streak, never into liveness.

**Recording a stand-down** (the `fresh` and `unknown` rows):

```bash
./.loom/scripts/claim-staleness.sh standdown --number "$N" --label loom:curating
# then skip this issue and continue to the next candidate
```

It posts the marked stand-down comment the first time, and on every later pass
**edits that same comment in place**, bumping `seq=` in its marker
(`<!-- loom:standdown claim=$CLAIMED_AT seq=2 -->`). **This is what keeps the
bounded fallback reachable (#6514)**: duplicate stand-down suppression (#5123)
previously skipped the pass entirely, so `STANDDOWN_COUNT` froze at 1 and
`LOOM_MAX_STANDDOWN_STREAK` was never reached — the second half of the PR #6513
livelock. Bumping in place keeps the forge free of near-identical comments (the
#5123 goal) while the streak still accumulates (the #4618 AC3 goal). A legacy
marker with no `seq=` counts as `seq=1`. Re-verification of staleness still runs
on **every** pass — only the redundant *comment* is avoided, never the check.

**Bounded fallback** (mirrors AC3, #4618; age-floor join added by #4798;
unstarved by #6514): the streak is a hard cap independent of the
activity/marker logic working correctly — it counts how many stand-down passes
have accumulated against *this exact* `$CLAIMED_AT` (the marker embeds it, so a
genuine reclaim — which changes `CLAIMED_AT` — resets the count to zero
automatically). The fallback fires only once **both** hold:
`LOOM_MAX_STANDDOWN_STREAK` passes have piled up against the same claim with no
reclaim, **and** the claim's own age is ≥ `LOOM_STALE_CURATING_MINUTES` —
reusing the same age floor the ordinary staleness row above already applies
(#4790: the streak alone measures *peer arrival rate*, not claim liveness, so it
must never force-reclaim a claim that is still genuinely young), and
keyed on the **claim's** age rather than the idle clock precisely so a claimant
stuck in a loop emitting activity markers cannot hold the claim forever. Use
this reclaim comment:

```bash
gh api -X DELETE repos/{owner}/{repo}/issues/$N/labels/loom%3Acurating
./.loom/scripts/post-comment.sh $N --body "Reclaiming loom:curating claim: $STANDDOWN_COUNT stand-down passes, no curation progress for ${LOOM_STALE_CURATING_MINUTES:-45}m (bounded by LOOM_MAX_STANDDOWN_STREAK=${LOOM_MAX_STANDDOWN_STREAK:-3}) — breaking the livelock.
<!-- loom:reclaim claim=$CLAIMED_AT -->"
gh api repos/{owner}/{repo}/issues/$N/labels -f 'labels[]=loom:curating'
# Continue with normal curation
```

**Reclaiming a stale claim** (the ordinary idle-clock path; both reclaims
pass the pool gate first, else stand down):

```bash
gh api -X DELETE repos/{owner}/{repo}/issues/$N/labels/loom%3Acurating
./.loom/scripts/post-comment.sh $N --body "Reclaiming stale loom:curating claim (idle ${IDLE_MINUTES}m > ${LOOM_STALE_CURATING_MINUTES:-45}m, no claimant activity) — the prior sweep likely died mid-enhancement.
<!-- loom:reclaim claim=$CLAIMED_AT -->"
gh api repos/{owner}/{repo}/issues/$N/labels -f 'labels[]=loom:curating'
# Continue with normal curation
```

**Both reclaim comments end with the `loom:reclaim` claim marker
keyed to `$CLAIMED_AT` (#15044)**: the forge timeline can lag the label remove + re-add above,
and `claim-staleness.sh` then matches this marker against the stale verdict it
computed from the pre-reclaim timestamp — so your replacement claim reads
`fresh` while you are active and is not reclaimed in turn (and `unknown`, never
stale, once you go idle).

**If `.loom/scripts/claim-staleness.sh` is missing** (an older install that has
not been resynced yet): fall back to the **age-only** rule — read the latest
`labeled` event for `loom:curating` from
`repos/{owner}/{repo}/issues/$N/timeline`, reclaim when it is older than
`LOOM_STALE_CURATING_MINUTES`, and treat a failed or empty read as fresh. Do
**not** reintroduce a "any comment after the claim means fresh" test — that is
precisely the defect this section exists to fix.

**Env vars**: `LOOM_STALE_CURATING_MINUTES` (default **45**, the Judge's
`LOOM_STALE_REVIEWING_MINUTES` default, since a Curator pass runs about as long
as a review; raise it for long measurement passes) and
`LOOM_MAX_STANDDOWN_STREAK` (default **3**, shared with `judge.md`/`doctor.md`).

**No daemon-side backstop**: `claim_reconciliation` does **not** reconcile
`loom:curating` (`defaults/docs/daemon-reference.md` § "Stale-claim
reconciliation & the sweep journal"); only this agent-side check does.
