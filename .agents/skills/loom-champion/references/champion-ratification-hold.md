<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-ratification-hold.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Champion: Ratification Hold (#12992)

<!-- loom:capability ratification-doctor-handoff -->

A sub-step of [`champion-pr-merge.md`](./champion-pr-merge.md) → "Safety Criteria"
→ "`ratification`: Ratification Hold". Read it on **every** PR that reaches the criteria,
whatever `merge-risk` and `critical-files` said. It owns `loom:blocked` + a reason-only park
record and three markers on one PR; it never merges and removes `loom:pr` in
exactly one case: the ee key's `request-changes` handoff to Doctor (#16715,
`doctor` below).

Rationale: `.loom/docs/ratification-hold.md`.

## The rules

- In a chip repo, merging a spec or decision record can **be** the act that
  ratifies it ("ratified on merge", "merging this PR ratifies"). Such a PR
  merges only once it is ratified, so it gets a **hard hold** until then.
- **The two reviewer keys ratify it (#16711, operator ruling 2026-12-03,
  #16708).** When both the EE and the market key have a trusted, approving
  marker at the PR's **current head** (`keys=pass` on the verb's line), the
  verb answers `keys` — for a new PR and an already-held one alike. No operator
  sign-off and no pre-merge delay: the tick records the release and continues
  to the other criteria. A missing, negative, untrusted or stale key (one that
  names an older head) is `keys=hold` and the hold behaves as below. The
  operator's control is a **post-merge veto**, 24 hours from the forge's merge
  timestamp (`.loom/docs/ratification-lane.md` § "The post-merge veto").
- **The EE key's `request-changes` goes to Doctor (#16715).** A review can
  land after the hold notice. When the ee key's effective trusted marker at the
  **current head** says `verdict=request-changes`, the PR is not one the
  operator can release (the keys do not approve) and not one Doctor's queue
  lists while it is held: the tick answers `doctor` — from a never-held PR and
  from one already held at that head alike — moving the verdict labels
  (`loom:changes-requested` on, `loom:pr` off) and posting one comment that
  links the ee review, idempotent per head. The tick applies the same reviewer
  eligibility rules as `scripts/ratify-key.sh release`. If a key's reviewer is
  an author of the PR or both keys come from one session, the verb answers
  `hold`/`stands` and names the gate in `gate=`. The operator decides.
  On the recorded handback head of a one-cycle Doctor grant, an eligible EE
  rejection answers `capped`. Champion retains the ratification park while it
  changes the verdict labels. The next Doctor pass requires a fresh grant.
  A market `escalate` or `uncompetitive` under an approving ee key stays with
  the operator too. `loom:operator` is never removed.
- **A daemon older than the handoff cannot apply it (#17032).** The verb
  answers `doctor` and prints the `ee=` / `market=` / `gate=` columns from
  loom-daemon 0.20.93 on (#16715). An older daemon answers `hold` or `stands`
  for a head the ee key rejected: it cannot see the rejection. The
  compatibility contract keeps such a host out (an installed tree carrying
  this tick declares `requires_daemon` 0.20.93 or later, and the host holds
  dispatch). Where one still reaches the tick, the missing `ee=` column is
  the tell: the tick writes nothing and the step ends `skipped`, never
  `held`, so no rung of the re-evaluation ladder is climbed for a PR no
  capable host has read. The other way round, a tick older than the handoff
  has no branch for `doctor` and would run on toward the merge: the verb
  answers `doctor` only to a tick carrying the capability line under the
  title, and answers such an older tick as a daemon without the handoff did,
  until the workspace is resynced.
- The detector is mechanical and a pure function of the PR's head contents:
  `loom-daemon champion-hold ratification --pr N`. Never re-derive it, and never
  replace it with merge-risk judgment (that is the observed miss: it would have
  merged a private design repo's spec PR). It holds when a file the PR adds, modifies
  or renames under `spec/**`, `ratification/**`, `decisions/**`, `docs/decisions/**`,
  `*decision*.md` (or a `champion.ratificationPaths` glob) carries a
  ratification phrase at the head. A repo extends the phrases with
  `champion.ratificationPhrases`; it can never remove a built-in. A PR that only
  cites a spec touches no such file and is not held.
- **Never waived by anything else.** `standing_auth_eval` is not consulted: no
  `champion.standingAuthorizations` class, with or without `coversCriticalFiles`
  or `criticalFilesOnly`, passes this step. The #12950 self-release path skips
  it, `loom:auto-merge-ok` does not release it, and `merge-risk`'s
  "Sticky holds" release phrases (`merge anyway`, `ok to merge`) do not.
- **Otherwise the release is a person's comment, never the label's absence.** A trusted,
  non-`[bot]`, non-Champion comment opening with `clear the hold —` releases it
  (the trusted-person rule of #12599). A hand-removed `loom:blocked` is **not** a
  release: the next tick puts it back. This is the opposite of the critical-file
  hold's #9016 rule, on purpose: the operator must *act*.
- The release is scoped to a **head**: a later push that still declares
  ratification re-arms the hold, because the text the keys or the operator
  released may not be the text now on the PR (and the keys name the old head). The re-arm posts a fresh hold notice recording the
  new head (#14833) — `stands` (no comment) is the answer only at the head the
  standing notice records — so the `champion:hold-state` marker
  `merge-pr.sh --release-hold` reads never names a head the hold has moved off.
- **Another standing hold is not waived.** The keys release only this hold.
  A merge-risk or critical-file hold on the same PR (a permission increase,
  a kept-set change) still stands on its own: `loom:blocked` stays while
  `other_holds_standing` says one does, and that hold's own rules govern it.
  The Doctor handoff obeys the same rule: it links the ee review and moves the
  verdict labels, but takes `loom:blocked` off only on a read that said none
  stands.
- Fail closed: a candidate file whose head content cannot be read is never
  `clear`. The tick defers (no merge, no marker, no writes) whether or not a
  hold is standing — the verb exits 3 before `decide` runs.

A held PR that goes CONFLICTING is served by Doctor, hold intact (#13505): Doctor resolves and pushes, leaves `loom:blocked` and `loom:pr` on, and Judge re-reviews the new head; the keys (or the operator) then ratify the clean head.

## The state machine

The state is whichever of these markers is the **latest** trusted comment
(`startswith`, never `contains`, #5371):

| Latest marker | State |
|---|---|
| `<!-- champion:ratification-hold -->` | `held` |
| `<!-- champion:ratification-release-respected -->` | `released`, at the head it records (by a person, or by the keys when its body carries `<!-- champion:ratification-keys-pass head=… -->`) — or `routed`, when its body carries `<!-- champion:ratification-doctor head=… -->` on a line of its own: the ee key requested changes at that head and Doctor owns the next step (#16715). Every reader of the released state already ends the episode on that first line, so nothing else had to learn a marker |
| `<!-- champion:ratification-hold-cleared -->`, or none | `none` |

The verb folds the state, the detector and the release comment into one
`action=`:

| `action` | Tick |
|---|---|
| `none` | nothing; continue to the other criteria |
| `hold` | post the notice (it shows what each key said at this head, #16715), add `loom:blocked`, write the park record; **stop** |
| `stands` | the standing notice records this head and the current effective reviews: re-assert the park, then **stop**. Changed reviews cause one fresh `hold` notice or the applicable release or handoff. At any other head the verb answers `hold` (a fresh notice re-records it, #14833) |
| `release` | post the released marker, remove `loom:blocked` only if the other-holds read succeeded and said none stands; continue (a later tick sees `none` at this head) |
| `keys` | Both trusted keys approve this head (#16711). Record the release with the `ratification-keys-pass` line and apply the same label rule as `release`. Later ticks stay quiet while the effective keys approve. An eligible EE rejection routes to Doctor. A revised market `escalate` or `uncompetitive` restores the hold. |
| `doctor` | the ee key's effective trusted marker says `request-changes` at THIS head and no gate withholds it (#16715): one `gh pr edit` adds `loom:changes-requested` and removes `loom:pr`, removing `loom:blocked` too only when the other-holds read said none stands; then one comment linking the ee review; **stop**. A failed handoff reapplies the park once Champion has a hold or retry notice. If the first notice fails, the PR stays in the ordinary Champion queue. Champion retries at the same head |
| `routed` | this head is already in Doctor's queue: nothing to write; **stop** (never `none` — nothing may merge a head the ee key rejected). A moved head answers `hold` again |
| `clear` | the head no longer declares it: post the cleared marker, remove `loom:blocked` unless the other-holds read says another Champion hold stands (an unreadable read keeps the label, #14307); continue |
| `defer` | unreadable candidate or key status: do not merge this tick, write nothing (a read-failure tick does not re-assert `loom:blocked` or the park record); **stop** |
| `stale` | the verb's line carries no key status, so this host's daemon predates the handoff (#17032): write nothing, print `CHAMPION-RATIFICATION-UNREAD`, and end the step `skipped` with `reason=facts_unread` (`champion-targeted.md`) — never `held`, which would climb the ladder; **stop** |

Exit 3 or no stdout (a failed read) is `defer`; exit 2 (a `loom-daemon` older
than the verb) is `none`, since `merge-pr.sh` still refuses a held PR. A line
at exit 0 with no `ee=` column comes from a daemon older than the handoff
(#16715, loom-daemon 0.20.93): `hold` and `stands` from it are `stale`, while
`none`, `clear` and `release` read no key column and stand as answered.

## The tick

```bash
PR_NUMBER=<number>
RT_LINE=$(loom-daemon champion-hold ratification --pr "$PR_NUMBER" 2>/dev/null); RT_RC=$?
RT_ACTION=$(sed -n 's/^LOOM-CHAMPION-RATIFICATION .*action=\([a-z]*\).*/\1/p' <<<"$RT_LINE")
RT_HEAD=$(sed -n 's/.* head=\([0-9a-f]*\).*/\1/p' <<<"$RT_LINE")
RT_FILES=$(sed -n 's/.* files=\([^ ]*\).*/\1/p' <<<"$RT_LINE")
RT_KEYS=$(sed -n 's/.* keys=\([a-z]*\).*/\1/p' <<<"$RT_LINE")
# #16715: what each key said at this head, as the verb read it off the trusted
# markers (ee=/market= are each key's effective verdict, `-` not posted,
# `legacy` a marker without one; the url columns link the reviews; gate= is
# why an ee request-changes is not routed to Doctor). A daemon older than the
# fields prints none: that is `unreadable`, never "not posted", and its
# `hold` / `stands` is `stale` (#17032).
rt_field() { sed -n "s/.* $1=\([^ ]*\).*/\1/p" <<<"$RT_LINE"; }
RT_EE=$(rt_field ee); RT_MARKET=$(rt_field market)
# #17032: whether the line carries the key columns at all, read before the
# display defaults fill an empty slot.
RT_KEYED=${RT_EE:+yes}
RT_EE_URL=$(rt_field ee_url); RT_MARKET_URL=$(rt_field market_url)
RT_GATE=$(rt_field gate)
RT_RETRY=$(rt_field retry_pending)
RT_HELD=$(rt_field held)
RT_REVIEWS=$(rt_field reviews)
[ -n "$RT_EE" ] || RT_EE=unreadable
[ -n "$RT_MARKET" ] || RT_MARKET=unreadable
[ -n "$RT_GATE" ] || RT_GATE=-
case "$RT_RC" in 0) ;; 2) RT_ACTION=none ;; *) RT_ACTION=defer ;; esac
[ -n "$RT_ACTION" ] || RT_ACTION=defer
# A daemon older than the handoff (before loom-daemon 0.20.93) prints no key
# columns and answers `hold` or `stands` for a head the ee key rejected: it
# cannot see the rejection. That is no verdict on the keys, so a held PR it
# re-parks would wait for a capable host that the ladder then keeps away.
case "$RT_ACTION" in
  hold|stands) [ -n "$RT_KEYED" ] || RT_ACTION=stale ;;
esac

rt_park() {
  loom-daemon park-record apply --pr "$PR_NUMBER" --reason "champion ratification hold" --by champion >/dev/null || {
    echo "#$PR_NUMBER: could not apply the ratification park" >&2
    return 1
  }
}

# One row of the notice's key table (#16715): <label> <verdict|-> <url|->
rt_key_row() {
  case "$2" in
    -) printf '| %s | not posted | - |\n' "$1" ;;
    legacy) printf '| %s | posted, but its marker is legacy and carries no verdict | %s |\n' "$1" "$3" ;;
    unreadable) printf '| %s | unreadable | - |\n' "$1" ;;
    *) printf '| %s | `%s` | %s |\n' "$1" "$2" "$3" ;;
  esac
}

# The same verdict inline, for prose: <verdict|-> <url|->
rt_key_text() {
  case "$1" in
    -) printf 'not posted' ;;
    legacy) printf 'posted, but its marker is legacy and carries no verdict (%s)' "$2" ;;
    unreadable) printf 'unreadable' ;;
    *) [ "$2" = - ] && printf '`%s`' "$1" || printf '`%s` — %s' "$1" "$2" ;;
  esac
}

# The release decision for a PR that stays held (#16715): when the ee key
# asked for changes but a gate withholds the handoff, the operator decides;
# otherwise it is the keys still to come.
rt_decision() {
  if [ "$RT_EE" = request-changes ] && [ "$RT_GATE" != - ]; then
    case "$RT_GATE" in
      self-author) printf 'the EE key requested changes and a reviewer is an author of this PR (2am#388)' ;;
      same-session) printf 'the EE key requested changes, but both keys name one session (2am#378), so Champion does not route it to Doctor' ;;
      *) printf 'the EE key requested changes, but a release gate (`%s`) withholds the handoff' "$RT_GATE" ;;
    esac
  elif [ "$RT_EE" = request-changes ]; then printf 'routed to Doctor — the EE key requested changes'
  elif [ "$RT_EE" = unreadable ] || [ "$RT_MARKET" = unreadable ]; then printf 'the key status at this head is unreadable, so nothing is routed and the keys are re-read next tick'
  elif [ "$RT_EE" = - ]; then printf 'waiting on the EE key'
  elif [ "$RT_MARKET" = - ]; then printf 'the EE key said `%s`; waiting on the market key' "$RT_EE"
  else printf 'the EE key said `%s` and the market key said `%s`' "$RT_EE" "$RT_MARKET"
  fi
}

# The label is shared with the other holds: keep it while one still STANDS —
# per kind, the latest hold marker outdates the latest cleared notice (#14185).
# Mere presence of a marker is not standing: a `-cleared` notice never un-matches it.
# Fail closed (#14307): prints `true`, `false`, or `unknown` — a failed or empty
# comments read is `unknown`, never `false`, so an unreadable read cannot strip a
# standing hold's only label. Callers remove the shared label on `false` only.
other_holds_standing() {
  local comments out
  if ! comments=$(loom-daemon forge trusted-comments --fetch "$PR_NUMBER") ||
     ! out=$(jq -r 'select(type == "array") | map(.body) as $b
    | def stands(h; c): ($b | map(h) | rindex(true)) as $h | ($b | map(c) | rindex(true)) as $c | $h != null and ($c == null or $h > $c);
    stands(startswith("<!-- champion:merge-risk-hold -->"); contains("<!-- champion:merge-risk-hold-cleared -->"))
    or stands(startswith("<!-- champion:critical-file-hold -->"); startswith("<!-- champion:critical-file-hold-cleared -->") or startswith("<!-- champion:critical-file-release-respected -->"))' <<<"$comments") || [[ "$out" != true && "$out" != false ]]; then
    echo unknown
  else
    printf '%s\n' "$out"
  fi
}

# The hold notice (also the retry notice of a handoff that could not finish,
# #16715): $1 is an optional extra paragraph shown under the decision line.
rt_post_hold() {
  if [ "$RT_ACTION" = capped ]; then
    ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "<!-- champion:ratification-hold -->
<!-- champion:hold-state head=$RT_HEAD -->
<!-- champion:ratification-reviews ${RT_REVIEWS:-unknown} -->
$1
**Champion: EE rejected the head from the granted Doctor pass**

EE review at \`$RT_HEAD\`: $(rt_key_text "$RT_EE" "$RT_EE_URL"). The PR returns to its rework cap. A further Doctor pass requires a fresh operator grant.

---
*Automated by Champion role*"
    return
  fi
  local decision
  if [ -n "$1" ]; then
    decision="**Decision at this head: handoff to Doctor pending**"
  else
    decision="**Decision at this head: held for the operator** — $(rt_decision)"
  fi
  ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "<!-- champion:ratification-hold -->
<!-- champion:hold-state head=$RT_HEAD -->
<!-- champion:ratification-reviews ${RT_REVIEWS:-unknown} -->
**Champion: Awaiting ratification**

This PR adds or changes a spec or decision record that declares it is ratified by merging:

- **Ratification by merge**: declared in \`${RT_FILES//,/\`, \`}\`; keys at this head: ${RT_KEYS:-hold}

What the reviewer keys said at this head — each key's effective trusted \`RATIFY-KEY\` marker, as \`loom-daemon ratification-lane status $PR_NUMBER\` reports it:

| Key | Verdict | Review |
|---|---|---|
$(rt_key_row EE "$RT_EE" "$RT_EE_URL")
$(rt_key_row Market "$RT_MARKET" "$RT_MARKET_URL")

$decision.
$1

Champion will not merge it until both the EE and the market key approve this head (a trusted \`RATIFY-KEY\` marker each); then it merges with no operator sign-off, and the operator may veto within 24 hours of the merge. No standing authorization covers this hold, and removing \`loom:blocked\` by hand does not release it (Champion puts it back). An EE \`request-changes\` on this head goes to Doctor instead (\`loom:changes-requested\`, no operator needed); a market \`escalate\` or \`uncompetitive\` under an approving EE key stays with you.

**To release it yourself instead**, reply with a comment that opens with:

\`\`\`
clear the hold — <why you approve ratifying this>
\`\`\`

then merge with \`./.loom/scripts/merge-pr.sh $PR_NUMBER\`. A push that still declares ratification re-arms the hold. \`loom:pr\` stays: Judge's approval stands.

---
*Automated by Champion role*"
}

# The PR's live head, read immediately before the handoff moves any label.
rt_live_head() { gh pr view "$PR_NUMBER" --json headRefOid --jq '.headRefOid' 2>/dev/null; }

# A handoff that could not finish stays reachable AND visible (#16715): the
# hold notice at this head is what classifies `loom:pr` + `loom:blocked` as
# Champion's hold rather than another actor's park (which Champion skips, so
# nothing would retry), and it tells the operator the retry is pending. The
# next tick re-reads the keys and, at this head, answers `doctor` again.
rt_retry_hold() { # <why>
  local handoff='routing it to Doctor'
  if [ "$RT_ACTION" = capped ]; then handoff='returning it to the rework cap'; fi
  if [ "$RT_RETRY" != true ]; then
    rt_post_hold "<!-- champion:ratification-doctor-pending -->
**Handoff pending:** the EE key requested changes at this head, but Champion could not finish $handoff ($1). Nothing was routed; Champion retries on the next tick at this head." \
      || {
        echo "#$PR_NUMBER: could not post the retry notice"
        return
      }
  fi
  rt_park
}

# Put an existing park back before restoring the approval. On a first handoff
# Champion can only park after it successfully posts the retry notice.
rt_restore_verdict() {
  if [ "$RT_HELD" = true ] && [ "$RT_OTHER" = false ]; then rt_park || return 1; fi
  gh pr edit "$PR_NUMBER" --add-label "loom:pr" --remove-label "loom:changes-requested" >/dev/null 2>&1
}

# The routing notice: the released marker (every reader ends the episode on
# it), the doctor line keying it per head, the verdict marker, the review link.
rt_post_routing() { # <blocked-sentence>
  ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "<!-- champion:ratification-release-respected -->
<!-- champion:hold-state head=$RT_HEAD -->
<!-- champion:ratification-doctor head=$RT_HEAD -->
<!-- loom:verdict-sha sha=$RT_HEAD verdict=changes-requested -->
**Champion: EE Key Requested Changes — Routed to Doctor**

The EE reviewer key's trusted marker at \`$RT_HEAD\` says \`verdict=request-changes\`. Doctor owns the next step: this routing added \`loom:changes-requested\`, removed \`loom:pr\`, and $1.

- **EE key review** (the findings to address): $(rt_key_text "$RT_EE" "$RT_EE_URL")
- **Market key** at this head: $(rt_key_text "$RT_MARKET" "$RT_MARKET_URL")

Once the findings are addressed and pushed, the ee key reviews the new head: a fresh \`request-changes\` there routes here again, and an \`approve\` returns the PR to the release decision. Other labels (\`loom:operator\`, for one) are untouched.

---
*Automated by Champion role*"
}

case "$RT_ACTION" in
  none) echo "#$PR_NUMBER: no ratification hold" ;;
  defer) echo "#$PR_NUMBER: ratification check or key status unreadable — not merging this tick, nothing written" ;;
  stands)
    echo "Ratification hold already posted for #$PR_NUMBER — hold stands, no comment"
    rt_park
    ;;
  hold)
    # The notice records the review snapshot used for this decision. A review
    # arriving before the post completes will wake Champion at the same SHA.
    if rt_post_hold "" || [ "$RT_HELD" = true ]; then rt_park; fi
    ;;
  keys)
    ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "<!-- champion:ratification-release-respected -->
<!-- champion:hold-state head=$RT_HEAD -->
<!-- champion:ratification-keys-pass head=$RT_HEAD -->
**Champion: Ratified by the EE and Market Keys**

Both reviewer keys approve \`$RT_HEAD\`, so this ratification needs no operator sign-off (#16708). Champion continues to its other criteria. Any other standing hold still applies. Until merge, Champion rechecks revised reviews on this head. A push that still declares ratification re-arms the hold.

**Operator veto:** within 24 hours of the merge, revert it or reopen the decision (\`.loom/docs/ratification-lane.md\`, \"The post-merge veto\").

---
*Automated by Champion role*"
    [ "$(other_holds_standing)" = false ] && gh pr edit "$PR_NUMBER" --remove-label "loom:blocked" >/dev/null 2>&1 || true
    ;;
  capped)
    # The rejection closes the authorized cycle. Establish the hold before
    # changing the verdict, including when the key arrived before a notice.
    if [ "$(rt_live_head)" != "$RT_HEAD" ]; then
      echo "#$PR_NUMBER: the EE review head changed or could not be verified; retrying next tick"
    elif { [ "$RT_HELD" = true ] || rt_post_hold ""; } && rt_park; then
      if [ "$(rt_live_head)" = "$RT_HEAD" ]; then
        gh pr edit "$PR_NUMBER" --add-label "loom:changes-requested" --remove-label "loom:pr" >/dev/null 2>&1 ||
          rt_retry_hold "the capped verdict label edit failed"
      fi
    fi
    ;;
  doctor)
    # #16715: the EE key rejected this head; Doctor owns the next step. One
    # edit moves the verdict labels together, and only after the live head is
    # re-read: a push since the keys were read writes nothing (the next tick
    # reads the keys at the new head). The shared `loom:blocked` goes off only
    # when the other-holds read succeeded and said none stands: `true` keeps
    # it (that hold still blocks merge on its own terms, and Doctor's held-PR
    # rule, #11861, takes the PR). Every partial failure leaves the PR held,
    # reachable and visible (`rt_retry_hold`) — never a bare park record, which
    # Champion would read as another actor's park and never retry — and a
    # routing comment that cannot be posted undoes the label edit.
    RT_OTHER=$(other_holds_standing)
    RT_LIVE=$(rt_live_head)
    if [ -z "$RT_LIVE" ] || [ "$RT_LIVE" != "$RT_HEAD" ]; then
      echo "#$PR_NUMBER: the live head (${RT_LIVE:-unreadable}) is not the head the keys were read at ($RT_HEAD) — nothing written, re-evaluated next tick"
    elif [ "$RT_OTHER" = unknown ]; then
      echo "#$PR_NUMBER: EE key requested changes — the other-holds check is unreadable; kept held, handoff retried next tick"
      rt_retry_hold "the other-holds check was unreadable"
    else
      RT_EDIT=(--add-label "loom:changes-requested" --remove-label "loom:pr")
      RT_BLOCKED='left `loom:blocked` on: another Champion hold (merge-risk or critical-file) still stands and blocks merge, so the findings are fixed under that hold'
      if [ "$RT_OTHER" = false ]; then
        RT_EDIT+=(--remove-label "loom:blocked")
        RT_BLOCKED='removed `loom:blocked`'
      fi
      if ! gh pr edit "$PR_NUMBER" "${RT_EDIT[@]}" >/dev/null 2>&1; then
        echo "#$PR_NUMBER: EE key requested changes — the label edit failed; kept held, handoff retried next tick"
        rt_retry_hold "the label edit failed"
      elif rt_post_routing "$RT_BLOCKED" || rt_post_routing "$RT_BLOCKED"; then
        :
      elif rt_restore_verdict; then
        echo "#$PR_NUMBER: EE key requested changes — the routing comment failed; verdict labels restored, handoff retried next tick"
        rt_retry_hold "the routing comment could not be posted"
      else
        echo "#$PR_NUMBER: EE key requested changes — the routing comment failed AND the labels could not be restored: the PR carries loom:changes-requested with no routing record; Doctor still owns it, and the EE review is $RT_EE_URL"
      fi
    fi
    ;;
  routed)
    echo "#$PR_NUMBER: the EE key already routed this head to Doctor — nothing to write"
    ;;
  stale)
    # #17032: no notice and no park. A comment here would say the keys are
    # unreadable, and they are not; `held` here climbed the ladder at a head
    # no capable host had read (#17032: four ticks in six hours).
    RT_DAEMON=$(loom-daemon --version 2>/dev/null | head -1)
    echo "#$PR_NUMBER: ${RT_DAEMON:-the loom-daemon on this host} predates the ee request-changes handoff (#16715, loom-daemon 0.20.93): the ratification verb carries no key status, so an ee rejection at this head can be neither read nor routed here. Nothing written, nothing merged; end the step skipped."
    echo "CHAMPION-RATIFICATION-UNREAD pr=$PR_NUMBER"
    ;;
  release)
    ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "<!-- champion:ratification-release-respected -->
<!-- champion:hold-state head=$RT_HEAD -->
**Champion: Ratification Hold Released by the Operator**

A trusted \`clear the hold —\` comment released this hold at \`$RT_HEAD\`. Merge with \`./.loom/scripts/merge-pr.sh $PR_NUMBER\`; a push that still declares ratification re-arms it.

---
*Automated by Champion role*"
    # #14249: the label is shared with the other holds — move it only when none still stands.
    # #14307: `unknown` (unreadable read) keeps the label, exactly like `true`.
    [ "$(other_holds_standing)" = false ] && gh pr edit "$PR_NUMBER" --remove-label "loom:blocked" >/dev/null 2>&1 || true
    ;;
  clear)
    ./.loom/scripts/post-comment.sh "$PR_NUMBER" --pr --body "<!-- champion:ratification-hold-cleared -->
**Champion: Ratification Hold Cleared**

A later push removed every ratification-by-merge declaration from this PR. Re-evaluating normally going forward.

---
*Automated by Champion role*"
    [ "$(other_holds_standing)" = false ] && gh pr edit "$PR_NUMBER" --remove-label "loom:blocked" >/dev/null 2>&1 || true
    ;;
  *)
    # An action this tick does not know came from a newer verb. The v0.20.92
    # tick met `doctor` that way, matched no branch and ran on toward the
    # merge (#17032): a tick must fail closed on what it cannot read.
    echo "#$PR_NUMBER: the ratification verb answered action=$RT_ACTION, which this tick does not know — not merging this PR this pass; resync the installed Loom"
    ;;
esac
case "$RT_ACTION" in
  none|release|keys|clear) SKIP_REMAINING=false ;;
  *) SKIP_REMAINING=true ;; # hold, stands, defer, doctor, routed, stale, and any action a newer verb adds
esac
```

`SKIP_REMAINING=true` ends this PR's pass: no Step 2 pre-merge comment, no
Step 3 merge. A cleared notice ends an episode; a later hit is a **fresh**
episode, never a permanent exemption. No marker comment is ever rewritten or
deleted. Only `none`, `release`, `keys` and `clear` continue; an action this
tick does not know ends the pass too, so a newer verb's answer never runs on
toward the merge (the v0.20.92 tick met `doctor` that way). On `stale` the
step's outcome is `skipped` with
`reason=facts_unread` (`champion-targeted.md` → "`--pr N`"): the PR is
written to by nobody, so the forge ladder is not advanced and the next
capable host draws it on its own cadence.

Regression: `defaults/scripts/tests/test-champion-ratification-hold.sh` runs this
tick; `loom-daemon/src/champion_hold/ratification/tests.rs` pins the detector,
the 2026-10-20 fixtures and the release rules.
