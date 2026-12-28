<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/guide-documents.md for skill loom-guide.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 5 of 6** of [`guide-documents.md`](./guide-documents.md).

```bash
# #13909: the first line of a candidate region uses this fixed stamp shape.
plan_stamp_line() {
  printf '_Generated: %s (snapshot; compare against live labels)_' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

# #14259 FILE-BACKED RECEIPT: the two WORK_PLAN_* globals below are process-local
# shell state, so a tick that runs Step 3 and Step 5 as two separate shell
# invocations would lose them and render `NOT RUN` on a tick that DID run the
# check. Mirror them into `$DOCS_WT/.loom-work-plan-receipt` (`key=value`, one
# per line) so Step 5's verb can read it. The file is never staged:
# Step 5 stages by EXACT path, and
# docs-worktree.sh's `clean -fd` removes it on the next reset.
#
# #15219: every write to and read of that file goes through
# `loom-daemon guide work-plan-receipt` — never an inline `rm` or `>`
# redirect. This block is pasted into a Bash tool call verbatim, and a write
# whose target is built from `$DOCS_WT` (a command-substitution value the
# guard cannot resolve) is denied before anything executes. The verb owns the
# file; do not inline the writes back.

# Record outcome $1 (the classification) in the global AND, through the verb,
# the receipt file. The render hash is read from the global update_work_plan()
# set earlier in the same call. Never called with `written`: the splice verb
# records that outcome itself, and `record` refuses it (#17358).
record_work_plan_receipt() {
  WORK_PLAN_RECEIPT="$1"
  loom-daemon guide work-plan-receipt record --docs-worktree "$DOCS_WT" \
    --outcome "$WORK_PLAN_RECEIPT" --render-hash "${WORK_PLAN_RENDER_HASH:-}" 2>/dev/null || true
}

# Read one key from the receipt file; prints nothing when the file or key is
# absent. Never `source`d: the file is data, not code.
read_work_plan_receipt_field() {
  loom-daemon guide work-plan-receipt read --docs-worktree "$DOCS_WT" --field "$1" 2>/dev/null
}

update_work_plan() {
  # #14116: a repo that opted out of WORK_PLAN.md via
  # `guide.docsMaintenance.skipDocs` gets no create and no update (first
  # creation included), so return before rendering anything.
  if docs_maintenance_skipped WORK_PLAN.md; then
    # #14259: even this early return must not leave a previous tick's receipt
    # file behind to be read as this tick's outcome.
    loom-daemon guide work-plan-receipt reset --docs-worktree "$DOCS_WT" 2>/dev/null || true
    echo "WORK_PLAN.md is listed in guide.docsMaintenance.skipDocs — skipping (no create, no update)."
    return 1
  fi

  # #14259: drop any receipt left by a previous tick before this tick's gates
  # run, so every path below either records a fresh receipt or leaves none.
  # (#15219: the reset lives in the verb — an inline `rm` on the
  # variable-built `$DOCS_WT` path is denied by the default guard.)
  loom-daemon guide work-plan-receipt reset --docs-worktree "$DOCS_WT" 2>/dev/null || true

  local new_body stamp spliced_region splice_result
  new_body="$(render_plan_body)"
  # #14204 RECEIPT: fingerprint the rendered body once, up front, so every
  # outcome below that does NOT write — current, debounced,
  # provenance-refused, inventory-unreadable, write-failed — carries the same
  # content hash into Step 5's `WORK_PLAN check:` PR-body line. Same
  # portability fallback the park-record hash uses (sha256sum on Linux,
  # shasum on macOS). Deliberately NOT local: it must survive into Step 5.
  # #17358: this is NOT the hash of a written plan. That one belongs to the
  # splice verb, which derives it from the body it wrote; on a successful
  # write the verb's value replaces this one below.
  WORK_PLAN_RENDER_HASH="$(printf '%s\n' "$new_body" | { sha256sum 2>/dev/null || shasum -a 256; } 2>/dev/null | cut -c1-12)"
  # #14785: an unreadable open-PR inventory means the Ready filter above is
  # unsubstantiated — refuse to rewrite the plan over it. The last good plan
  # is preserved, and the failure stays visible in this tick's output and
  # its receipt classification instead of silently over-stating Ready.
  # In-band check: render_plan_body() ran in a subshell, so its unreadable
  # note (the only channel that crosses that boundary) is the signal.
  if [[ "$new_body" == *"<!-- loom:inventory-unreadable -->"* ]]; then
    record_work_plan_receipt "inventory-unreadable"
    echo "WORK_PLAN.md NOT written: open-PR inventory unreadable — preserving the last good plan (#14785)." >&2
    return 1
  fi
  # Compare the candidate after Git conversion with the committed region
  # before debounce. The preview stages it privately and leaves the live
  # plan in place. A current result restores the committed region if a
  # previous attempt left a superseded render in this worktree.
  stamp="$(plan_stamp_line)"
  spliced_region="$(printf '%s\n%s\n' "$stamp" "$new_body")"
  if ! splice_result="$(splice_plan_body "$spliced_region" --check)"; then
    record_work_plan_receipt "write-failed"
    return 1
  fi
  if [ "$splice_result" = current ]; then
    record_work_plan_receipt "current"
    echo "WORK_PLAN.md is current after Git conversion."
    return 1
  fi

  # #5890 HYSTERESIS, DO NOT REMOVE: a rendered diff alone used to be
  # sufficient to justify a rewrite — see "WORK_PLAN debounce" above this
  # function for the incident this reproduced (9 docs PRs merged in ~8h,
  # driven by #5607/#5629 label bounces, with no substantive work in
  # between). Require the debounce window to have elapsed since WORK_PLAN.md
  # was last actually WRITTEN by a merged docs-maintenance PR (#5929 — NOT
  # since any docs-maintenance PR merged regardless of content; see
  # `last_work_plan_write_epoch()`'s #5929 note above for why that distinction
  # matters) before treating this tick's diff as write-worthy.
  # `LOOM_WORK_PLAN_DEBOUNCE_NOW` is a test seam only (mirrors
  # the other `*_NOW` clock seams) — never set it in
  # normal operation.
  #
  # #6327: the debounce window is also overridable via
  # `guide.docsMaintenance.workPlanDebounceSecs` in `.loom/config.json` —
  # same config-read pattern and env > config > default precedence as
  # `update_work_log()`'s `workLogDebounceSecs` above (see its #6327 note).
  local debounce_secs last_merged_epoch now_epoch elapsed
  debounce_secs="${LOOM_WORK_PLAN_DEBOUNCE_SECS:-$(jq -r '.guide.docsMaintenance.workPlanDebounceSecs // 86400' .loom/config.json 2>/dev/null)}"
  [ -n "$debounce_secs" ] || debounce_secs=86400
  last_merged_epoch="$(last_work_plan_write_epoch)"
  now_epoch="${LOOM_WORK_PLAN_DEBOUNCE_NOW:-$(date -u +%s)}"
  elapsed=$(( now_epoch - last_merged_epoch ))

  # A tick that already wrote WORK_LOG.md (Step 2) files a docs PR regardless,
  # so the plan rides along instead of needing its own PR later. Read from the
  # worktree, not a shell variable: Steps 2 and 3 may be separate shells.
  # Exit 1 means "differs"; any other failure is a git error, not a pending write.
  local work_log_pending=0
  git -C "$DOCS_WT" diff --quiet HEAD -- WORK_LOG.md 2>/dev/null
  [ "$?" -eq 1 ] && work_log_pending=1

  if [ "$work_log_pending" -eq 0 ] && [ "$last_merged_epoch" -gt 0 ] && [ "$elapsed" -lt "$debounce_secs" ]; then
    record_work_plan_receipt "debounced (elapsed ${elapsed}s < window ${debounce_secs}s)"
    echo "WORK_PLAN.md differs, but only ${elapsed}s since WORK_PLAN.md was last written by a merged docs-maintenance PR (< ${debounce_secs}s debounce) — suppressing this tick's rewrite."
    return 1
  fi

  # #13923 PROVENANCE GATE, DO NOT REMOVE: the header claims this file is
  # "generated from the repository's current GitHub label state"; discharge it.
  # Refuse (non-zero, NO file change) unless every rendered `#N` carries the
  # title the pinned repo gives it. Checks the OUTPUT, so it bites whatever the
  # cause (guard denial, wrong cwd, stale scratch, unfaithful execution).
  if ! verify_plan_provenance "$new_body"; then
    record_work_plan_receipt "provenance-refused"
    echo "WORK_PLAN.md NOT written: provenance check failed (fail closed)." >&2
    return 1
  fi

  # Publish the stamped region only after both gates pass. The native
  # splice stages through a private index and records its own `written`
  # receipt from the staged blob's stamp-free hash (#17358).
  if ! splice_result="$(splice_plan_body "$spliced_region")"; then
    record_work_plan_receipt "write-failed"
    return 1
  fi
  if [ "$splice_result" = current ]; then
    record_work_plan_receipt "current"
    echo "WORK_PLAN.md is current after Git conversion."
    return 1
  fi
  WORK_PLAN_RENDER_HASH="$splice_result"
  WORK_PLAN_RECEIPT="written"

  return 0
}

# #13923: every `- **#N**: title` bullet in $1 must match the title the pinned
# repo reports for #N (issues and PRs share the `issues/N` endpoint). Existence
# is NOT enough — a foreign render's numbers can all exist, closed, under
# unrelated titles. Zero bullets passes; a failed lookup fails closed.
#
# SUFFIX LOCKSTEP: Approved rows append ` — closes #A, #B` for the PR's
# sorted closing refs, then the approved_hold_suffix() hold marker (#15325),
# then the approved_draft_suffix() draft marker (#17930). Operator Attention
# rows are title + those two markers alone, and only for a genuinely held
# PR — a draft marker on its own never earns a row there. "Issues with Open PRs (Not Dispatchable)" rows
# (#14785) append the open_pr_annotation() suffix, verified against a fresh
# inventory read through the SAME helper the render used. Other sections may
# append one section tag (` *(curated)*` / ` *(architect)*` / ` *(hermit)*`)
# then ` *(held)*`. Compare the complete title and suffix literally: either
# can be title text.
# Keep these rules paired with the render in test-guide-work-plan-provenance.sh.
verify_plan_provenance() {
  local body="$1" line num rest got tag ok bad=0 approved=0 openpr=0 opatt=0 approved_json="" openpr_inv="" ann refs hsfx dsfx
  while IFS= read -r line; do
    case "$line" in
      '## Approved (Awaiting Merge)') approved=1; openpr=0; opatt=0; continue ;;
      '## Issues with Open PRs (Not Dispatchable)') openpr=1; approved=0; opatt=0; continue ;;
      '## Operator Attention: Merge-Risk-Hold Pileup') opatt=1; approved=0; openpr=0; continue ;;
      '## '*) approved=0; openpr=0; opatt=0; continue ;;
    esac
    num="${line#- **#}"; num="${num%%\**}"
    rest="${line#*\*\*: }"
    got="$("$GH_READ" api "repos/$GUIDE_REPO/issues/$num" --jq '.title' 2>/dev/null)" || got=""
    if [ -z "$got" ]; then
      echo "provenance: cannot fetch title of #$num from $GUIDE_REPO" >&2; bad=1
      continue
    fi
    if [ "$openpr" -eq 1 ]; then
      # #14785: the annotation must be exactly what open_pr_annotation()
      # derives for #num from a fresh open-PR inventory — the same helper,
      # the same linkage — so a drifted (or stale) listing fails here just
      # like a wrong title would.
      if [ -z "$openpr_inv" ]; then
        openpr_inv=$("$GH_READ" pr list --state open --limit 200 \
          --json number,title,labels,isDraft,headRefName,isCrossRepository,body,closingIssuesReferences \
          --jq 'sort_by(.number)') || return 1
        [[ "$openpr_inv" =~ [^[:space:]] ]] || {
          echo "provenance: cannot verify open-PR linkage of #$num in $GUIDE_REPO" >&2; return 1; }
      fi
      ann="$(printf '%s' "$openpr_inv" | open_pr_linkage_rows | open_pr_annotation "$num")"
      if [ "$rest" != "$got$ann" ]; then
        echo "provenance: #$num open-PR annotation differs from $GUIDE_REPO" >&2; bad=1
      fi
      continue
    fi
    if [ "$approved" -eq 1 ] || [ "$opatt" -eq 1 ]; then
      # Fetch once on the first Approved / Operator Attention row, even a
      # plain one: omitting every ref must fail just as changing a single
      # number does. `body` rides along for approved_hold_suffix() (#15325)
      # and `isDraft` for approved_draft_suffix() (#17930) — the inventory
      # fetch already carries it; this is the same flag from the same forge.
      if [ -z "$approved_json" ]; then
        approved_json=$("$GH_READ" pr list --label "loom:pr" --state open --limit 200 --json number,labels,body,isDraft,closingIssuesReferences \
          --jq '[.[] | select(any(.labels[]?.name; . == "loom:frozen") | not)]') || return 1
      fi
      # jq 1.6 exits 0 on zero-byte or whitespace-only input without consuming
      # a JSON value, which would leave refs empty and accept a bare title:
      # require an actual JSON value for the matching PR first (#14575).
      [[ "$approved_json" =~ [^[:space:]] ]] || {
        echo "provenance: cannot verify closing refs of #$num in $GUIDE_REPO" >&2; return 1
      }
      refs=$(jq -er --argjson n "$num" '.[] | select(.number == $n) | .closingIssuesReferences
        | arrays | select(all(.[]; .number | type == "number")) | map(.number) | sort | map("#" + tostring) | join(", ")' <<<"$approved_json") || {
        echo "provenance: cannot verify closing refs of #$num in $GUIDE_REPO" >&2; return 1
      }
      # #15325: the hold suffix is re-derived through the SAME helper the
      # render used, from the fresh PR object (labels + body), so a tampered
      # or dropped ` *(held…)*` fails like a wrong closes list does. The
      # Operator Attention section carries the suffix but never the closes
      # list (held rows stay `title` + suffix).
      hsfx="$(jq -c --argjson n "$num" '.[] | select(.number == $n)' <<<"$approved_json" | approved_hold_suffix)" || return 1
      # #17930: likewise the draft marker, from the same object's `isDraft`.
      # The emptiness test below stays the HOLD's alone: a draft marker
      # without a hold is not an Operator Attention row.
      dsfx="$(jq -c --argjson n "$num" '.[] | select(.number == $n)' <<<"$approved_json" | approved_draft_suffix)" || return 1
      if [ "$opatt" -eq 1 ]; then
        if [ -z "$hsfx" ] || [ "$rest" != "$got$hsfx$dsfx" ]; then
          echo "provenance: #$num Operator Attention row does not match a held approval in $GUIDE_REPO" >&2; bad=1
        fi
      elif [ "$rest" != "$got${refs:+ — closes $refs}$hsfx$dsfx" ]; then
        echo "provenance: #$num Approved title, closing refs, hold suffix or draft marker differ from $GUIDE_REPO" >&2; bad=1
      fi
      continue
    fi
    # Plain string equality only: a `${var% \*(x)\*}` strip is a no-op under
    # zsh (the shell an interactive Guide may run this in), so never strip.
    ok=0
    for tag in '' ' *(curated)*' ' *(architect)*' ' *(hermit)*'; do
      if [ "$rest" = "$got$tag" ] || [ "$rest" = "$got$tag *(held)*" ]; then ok=1; fi
    done
    if [ "$ok" -ne 1 ]; then
      echo "provenance: #$num title mismatch in $GUIDE_REPO (rendered '$rest', forge '$got')" >&2; bad=1
    fi
  done < <(printf '%s\n' "$body" | grep -E '^(## |- \*\*#[0-9]+\*\*: )')
  return "$bad"
}

# #13923: write $1 between the plan-body markers of "$DOCS_WT/WORK_PLAN.md"
# through `loom-daemon guide work-plan-splice` (body on stdin). The verb owns
# the scratch file and the atomic replace, refuses with the file untouched
# when either marker is missing, and leaves nothing behind on success or
# failure. A thin wrapper so the call site in update_work_plan() is unchanged;
# the awk splice semantics it replaces live in the verb
# (loom-daemon/src/cli/guide_work_plan.rs) — #15219 moved it out of the pasted
# block because its inline mktemp/rm/redirect shapes were denied by the
# default guard before execution. #17358: the verb also records the `written`
# receipt, with a render hash it derives from the body it wrote, and prints
# that hash on stdout. With --if-changed it prints `current` for a
# stamp-free match with HEAD. Pass --check to preview a prospective change.
splice_plan_body() {
  local region="$1"
  shift
  printf '%s\n' "$region" | loom-daemon guide work-plan-splice --docs-worktree "$DOCS_WT" --if-changed "$@"
}
```

The section set rendered above must stay in lockstep with the committed
`WORK_PLAN.md`: if the file carries a section `render_plan_body` does not emit,
that section is silently deleted on the next tick (and vice versa, the
comparison mismatches until the file catches up). Adding a section means editing
`render_plan_body` **and** the committed file in the same change.

**Receipt (#14204, file-backed by #14259).** `update_work_plan()` records its
outcome and render hash in `$DOCS_WT/.loom-work-plan-receipt`. Step 5 reads
the file’s `receipt=` and `render_hash=` lines, including when both steps run
in the same shell.
The file itself is owned by `loom-daemon guide work-plan-receipt` (#15219): the wrapper functions call
the verb's `record` (every outcome but `written`) / `read` / `reset`
subcommands with the literal
`--docs-worktree` path, because the inline `rm` and `>` shapes on the
variable-built `$DOCS_WT` path are denied by the default guard before they
execute. `WORK_PLAN_RECEIPT` is the
outcome classification: `written`, `current`, `debounced (elapsed <X>s <
window <Y>s)`, `provenance-refused`, `inventory-unreadable` (#14785: the
open-PR inventory read failed, so the render's Ready filter is
unsubstantiated and the last good plan is preserved), or `write-failed` (the
plan region could not be read for comparison or the splice failed —
leaving a stale value there would read as a write that never happened).
`WORK_PLAN_RENDER_HASH` is the first 12 hex of the rendered body's sha256, so
the PR body can identify *which* render an outcome refers to. For every
outcome but `written` the prompt computes it, in `update_work_plan()`. The
function resets the file on entry, before any early return (the `skipDocs` one
included), so a previous tick's file can never be read as this tick's outcome;
the file is never staged (staging is by exact path, and the docs worktree reset
removes it). Initialize `WORK_PLAN_RECEIPT="NOT RUN"` before calling the
function. If Step 5 cannot read an outcome from the file, it renders
`NOT RUN` with render hash `none`. A recorded outcome with a missing hash
also uses `none`. The PR body reports WORK_PLAN’s status only on its
`WORK_PLAN check:` line (see Step 5).

**The `written` receipt comes from the write, never from the prompt
(#17358).** `update_work_plan()` used to hash the rendered body in inline
shell and hand the result to `work-plan-receipt record`, which persisted
whatever it was given. A tick that hashed the text between the markers
instead — its `_Generated:` stamp included — still published a syntactically
valid receipt, and Judge's #15220 gate, which strips the stamp, did not
reproduce the hash: a correct docs PR paid a full review. So the write is now
the only producer of that outcome. `loom-daemon guide work-plan-splice`
derives the hash from the plan body it wrote — the leading stamp removed if
line 1 carries one, interior blank lines kept, trailing newlines normalized
to one, first 12 lowercase hex of the sha256 — records `receipt=written`
itself and prints the hash, which `update_work_plan()` captures into
`WORK_PLAN_RENDER_HASH`. Two renders of one body with different stamps
therefore hash alike, exactly as the gate computes it.
`work-plan-receipt record` refuses `written`, so a caller-supplied hash of
the stamped region can no longer be published as the hash of a successful
write. The verb clears any earlier receipt before it writes, writes the
plan, derives the hash from the staged result and records the receipt only
if that succeeds. With `--if-changed` it compares the staged region with HEAD
using Step 5's stamp-free comparison. A match keeps the committed generated
region and its stamp, restoring that region when an earlier render is still
in the worktree. The caller records `current` with its original render hash.
The `--check` pass also reports prospective changes before the caller runs
debounce and provenance. A failure restores the previous plan. A refused
splice, a region whose hash cannot be derived (markers missing, duplicated,
unordered or not alone on their lines) or a failed write leaves no `written`
receipt — fresh or stale — and is classified `write-failed`. Every other
outcome is still classified and hashed by `update_work_plan()` as before.

### Step 4: Check README.md Staleness

Update README.md when merged PRs touch architectural files, **or when this
pass first created `WORK_LOG.md` / `WORK_PLAN.md`** (#14009): a README layout
listing that enumerates top-level files must not be left stale by two new
top-level documents (pdks #93 left it stale; a downstream follow-up fixed
it). Refresh conservatively — add or adjust only the file/layout listing
lines that mention top-level files.

```bash
check_readme_staleness() {
  # #14009 FIRST-CREATION TRIGGER, checked before the arch-pattern gate: the
  # pass that first creates WORK_LOG.md / WORK_PLAN.md also refreshes a README
  # layout listing that enumerates top-level files. $1 = 1 when this pass
  # performed a first creation (Steps 2/3 pass it); 0 or empty otherwise.
  if [ "${1:-0}" -eq 1 ]; then
    echo "First creation of WORK_LOG.md/WORK_PLAN.md this tick."
    echo "Review README.md's top-level file/layout listing for staleness."
    return 0
  fi

  # Check recently merged PRs for architectural file changes
  local arch_patterns="Cargo.toml|package.json|loom-daemon/|install.sh|scripts/install"

  # Get last 10 merged PRs and check their changed files
  local recent_prs=$("$GH_READ" pr list --state merged --limit 10 --json number,files \
    --jq "[.[] | select(.files != null) | select([.files[].path] | any(test(\"$arch_patterns\")))] | .[].number")

  if [ -z "$recent_prs" ]; then
    echo "No recent architectural changes. README.md is current."
    return 1
  fi

  echo "Architectural changes detected in PRs: $recent_prs"
  echo "Review README.md for staleness."
  # The Guide should read the affected sections of "$DOCS_WT/README.md" and
  # update them there if needed — never the main checkout's copy.
  return 0
}
```

README updates should be **conservative**: only update sections that are clearly stale. Do not rewrite the entire README.

### Step 4b: Check Token-Pool Pressure (#6135)

**Problem this guards against:** the sweep queue tends to run dry at exactly
the moments the fleet's Claude account pool is most exhausted — other roles
are retrying against a shrinking set of available accounts, and Guide keeps
ticking every 15-30 minutes regardless, finding a WORK_LOG/WORK_PLAN delta and
filing its own PR into the same scarce pool (observed: 12 of 17 pool accounts
quota-exhausted while Guide kept filing doc-maintenance PRs). Every
Guide-filed PR still has to clear Judge (and possibly Doctor), so filing one
at exactly the worst time competes with substantive work for the resource
under the most pressure.

**Cheap by construction (AC4):** the pool-pressure read parses the
**already-written** ranking file — the running daemon self-refreshes it on
its own ~10-minute loop (`autonomous.tokenRankingRefresh`, see
`.loom/docs/token-pool.md`) — rather than
invoking `loom-daemon tokens check --ranking`, which would trigger a fresh
per-account probe (a real, if minimal, request against the very pool this
check exists to protect) on every dry-queue tick. The read is filesystem-only
and costs nothing. Two different answers must not be confused (#14162): when
the ranking data is absent or unparseable the fraction is `0`
— a valid no-pressure reading, and starving doc maintenance over a missing
telemetry file would be worse than occasionally filing without one. But a
read that never produces a number at all — empty output, or non-numeric
output — is not a reading: `loom-daemon guide create-docs-pr` classifies it
as pressure-UNKNOWN and fail-**closes**, treating
pressure-unknown like pressure (defer, bounded by the max-defer ceiling
below), so a broken read can never silently become "proceed".

**Where the check lives.** `loom-daemon guide create-docs-pr` (Step 5) runs
it in-process, through the same code as `loom-daemon tokens pressure` — the
same pool resolution, the same fraction — so the role reads no pool file
itself and needs no `credential-store` capability. `guide.json` stays
unchanged (#13839).

**The knobs** (environment > `guide.docsMaintenance` in `.loom/config.json` >
default):

- `LOOM_GUIDE_POOL_PRESSURE_THRESHOLD` /
  `guide.docsMaintenance.poolPressureThreshold` (default `0.7`): the fraction
  of pool accounts NOT `available` at/above which a pending doc-maintenance
  PR is deferred instead of filed this tick (AC2).
- `LOOM_GUIDE_POOL_PRESSURE_MAX_DEFER_SECS` /
  `guide.docsMaintenance.poolPressureMaxDeferSecs` (default `14400` = 4h):
  an ABSOLUTE ceiling on how long doc maintenance can be deferred for
  pressure alone — once this much time has elapsed since the last
  docs-maintenance PR merged, it files anyway regardless of pressure (AC3,
  the "never starves permanently" guarantee).

`LOOM_GUIDE_POOL_PRESSURE_NOW` is a test seam only (mirrors
`LOOM_WORK_LOG_DEBOUNCE_NOW`) — never set it in normal operation.

The check runs inside the verb immediately after it confirms there is a real
delta to file — "before opening a WORK_LOG/WORK_PLAN PR" (AC1) — so the
pressure check never runs, and never influences behavior, on a tick that
would not have filed a PR anyway. A deferred tick has its docs diff
discarded and the docs-guide lock released, and the verb's output names the
pressure reading, the elapsed time and the ceiling.

### Step 5: Create Bundled Docs PR

If any documents were updated, bundle all changes into a single PR.

**Step 5 is one command. Run it exactly as written.**

```bash
# Stage, commit, recheck, push and open the docs PR; releases the docs-guide
# lock on every exit. Never hand-write the commit or the `gh pr create` call.
loom-daemon guide create-docs-pr --docs-worktree "$DOCS_WT"
```

**Never-list (#16436)**

Only `loom-daemon guide create-docs-pr` composes
the docs-PR body. Never stage or push the documents by hand or open the PR
with a hand-run `gh pr create`. The `WORK_PLAN check:` line is never
hand-typed. When Step 3 has left no machine receipt, the only permitted
text is the verb's own `NOT RUN` fallback. A hand-written body can lose
the receipt or footer and send a docs-only change to full review (#15851).

The verb exits `0` when the tick is over — the PR is open, there was nothing
to commit, the tick deferred for pool pressure (Step 4b), or another host's
docs PR appeared first — and prints which. It exits non-zero when a step
failed. Either way it has already released the docs-guide lock: after this
command there is nothing left for the tick to do.

**What the verb does, in order** (each step is what this section used to
spell out inline; none was dropped):

1. Checks that `--docs-worktree` resolves to this workspace’s registered
   `<worktree-root>/docs-guide` slot and carries the `.loom-managed` sentinel.
2. Stages `WORK_LOG.md`, `WORK_PLAN.md` and `README.md`, minus the paths the
   repo declared evidence-pinned (#13897:
   `guide.docsMaintenance.pinnedPaths` in `.loom/config.json`, a JSON array;
   `LOOM_GUIDE_DOCS_PINNED_PATHS` is a test seam only) — a pinned path with
   edits is named in a WARNING and never staged — then the
   `work_log/WORK_LOG_YYYY-MM.md` archives by exact pattern (#12634), pinned
   ones skipped. Never `git add -A`, never the `work_log/` directory.
3. Runs the repo's `.loom/docs-post-stage.sh` hook (#13892) and stages the
   worktree-relative paths it prints; any failure is fail-closed (diff
   discarded, lock released, no PR).
4. Nothing staged: prints `No document changes to commit.` and stops.
5. Step 3 bypass check (#16079): if the staged diff changes `WORK_PLAN.md`'s
   `guide:plan-body` region without a matching `written` receipt, or makes a
   stamp-only edit to the region (#15220), the verb discards the staged diff,
   releases the lock, and exits before opening a PR. Regenerate the region
   through Step 3's `update_work_plan()`.
6. Pool pressure (#6135, Step 4b): at or above the threshold inside the
   max-defer ceiling, discards the diff, releases the lock and defers.
7. Verifies write access to the docs worktree's repository, commits
   `docs: update WORK_LOG, WORK_PLAN, and README`, re-runs Step 1's
   exact open-docs-PR check (#5615, #7354) — paged through the whole open
   listing and fail-closed, as Step 1's `find_open_docs_pr()` is (#15841,
   #15863) — and pushes the branch. A docs PR that appeared meanwhile
   (another fleet host's tick) ends the tick without pushing, and so does a
   listing page that could not be read: an unread page is "unknown", never
   "absent".
8. Opens the PR titled `docs: Guide document maintenance update` with the
   `loom:review-requested` label, the template body, the `WORK_PLAN check`
   receipt line and the footer.
9. Records the doc-maintenance telemetry (#6136), runs the closing-keyword
   backstop (#14176), and releases the docs-guide lock.

Every git operation runs against `$DOCS_WT`, inside the verb. The branch
already exists — `docs-worktree.sh` created it — so **never** `git checkout
-b` in the main checkout: that mutates the shared primary clone that
concurrent sweeps, `check-main-clean.sh`, and the operator all assume is
sitting on the default branch.

**The `WORK_PLAN check:` line (#14204) is the PR body's only plan-status
claim.** `update_work_plan()` (Step 3) machine-records its outcome into
`WORK_PLAN_RECEIPT` and its render hash into `WORK_PLAN_RENDER_HASH` — for a
written plan both come from the splice verb, which derives the hash from the
body it wrote (#17358) — mirrored into `$DOCS_WT/.loom-work-plan-receipt`,
#14259, which is where the verb reads it; the verb renders them verbatim as
`- **WORK_PLAN check**: <receipt> (render-hash <hash>, <UTC time>)`. A tick
that never ran Step 3's check renders `NOT RUN` — visible, not silent — and
a debounced or provenance-refused tick says so by classification, with the
elapsed/window figures and the refused render's hash, instead of a confident
sentence an LLM wrote. Never assert WORK_PLAN is "regenerated", "current",
"unchanged" (or any other status) anywhere else in the body, and never add a
plan-status claim of your own to the PR: that free text is exactly the
unverifiable claim this line exists to replace, and it replaced a fixed
bullet that claimed "Regenerated backlog snapshot from current GitHub label
state" on every PR regardless of what actually happened.

#### Post-stage hook (optional, repo-provided) — #13892

`loom-daemon guide create-docs-pr` supports one arbitration surface for a
conflict the tick cannot resolve on its own: a repo that places a tick-staged
file (`WORK_LOG.md`, `WORK_PLAN.md`, `README.md`, a `work_log/` archive)
under a CI integrity check that is only satisfiable by staging an additional,
tool-produced file in the same PR — for example a freshness envelope pinning
content hashes. The tick's staging set is fixed and cannot be widened or
narrowed by the tick, so without this hook such a PR could never be made
green by the tick that opened it. The repo that installs the integrity check
**owns the recovery**; this hook is how it expresses it.

- **Path**: `.loom/docs-post-stage.sh`, relative to the repo root (committed,
  so it is present in the docs worktree). Deliberately NOT under
  `.loom/scripts/` or `.loom/hooks/` — both are resync-refreshed Loom-shipped
  surfaces; a repo-provided hook there could be overwritten or orphaned by a
  resync.
- **When it runs**: whenever Step 5 stages, after the fixed staging set and the
  `work_log/` archive loop and BEFORE the nothing-to-commit check — so
  anything it adds is included in the telemetry's file list and counted by
  that check.
- **Contract**: run with cwd = the docs worktree and `$DOCS_WT` exported
  (absolute worktree path). Exit `0` = success. On stdout it prints the paths
  to stage, one per line, worktree-relative (blank lines ignored). Each
  printed path is staged by exact path — never `git add -A`, and nothing the
  hook modified without printing is staged, so the hook cannot silently widen
  the PR's file set. (A hook that stages with `git add` itself also works —
  the nothing-to-commit check sees it — but the printed-path contract above is
  the supported interface.)
- **Fail-closed**: any failure aborts the tick before commit/push — no PR is
  opened, the staged diff is discarded, the docs-guide lock is released, and
  the verb's output says so. Failure means: the file exists but is not an
  executable regular file; a non-zero exit; a printed path that is absolute
  or contains `..` (paths must resolve inside the worktree); or a printed
  path that cannot be staged. Aborting beats shipping, because the PR would
  fail the repo's integrity check anyway; the next tick retries.
- **No script** ⇒ behaviour byte-identical to a repo without the hook.
- **Review impact**: a PR carrying hook-produced files falls off the docs-only
  fast path (2AMLogic/loom#6134) to a full review — by design; Judge and
  Champion re-derive eligibility from the PR's own file list.
