<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/champion-pr-merge.md for skill loom-champion.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

> **Part 3 of 13** of [`champion-pr-merge.md`](./champion-pr-merge.md).

```bash
PR_NUMBER=<number>
CONFIG_FILE=".loom/config.json"

# Resolved effective config (#12591): classes may be declared in the fleet /
# repo-class tier, which never reaches the committed file. Materialize the
# daemon's effective `champion.standingAuthorizations` into a scratch file of
# the same shape and point CONFIG_FILE at it, so every read below is
# unchanged. Verb missing, exit != 0/1, or unparseable output -> keep the
# committed file (today's behavior). Verb succeeds but the value is not an
# array -> an empty class list (fail closed: nothing is authorized).
# Private-clone seat (#17695): the committed file may name classes the fleet
# replaced, so any answer but the dispatching host's is unresolved and
# CONFIG_FILE names no file, which standing_auth_eval reads as not eligible.
standing_auth_load_config() {
  local out="" rc=127 tier
  CONFIG_FILE=".loom/config.json"; STANDING_AUTH_UNRESOLVED=""
  if command -v loom-daemon >/dev/null 2>&1; then
    out=$(loom-daemon config get champion.standingAuthorizations --json 2>/dev/null); rc=$?
  fi
  tier=$(printf '%s' "$out" | jq -r '.tier // ""' 2>/dev/null)
  if [ "$tier" = unresolved ] || { [ "${LOOM_PRIVATE_WORKSPACE:-}" = 1 ] && [ "$tier" != dispatcher ]; }; then
    STANDING_AUTH_UNRESOLVED=$(printf '%s' "$out" | jq -r '.reason // empty' 2>/dev/null)
    STANDING_AUTH_UNRESOLVED="${STANDING_AUTH_UNRESOLVED:-the loom-daemon in this seat did not report the set its dispatching host resolved}"
    CONFIG_FILE=/dev/null
    echo "Standing authorizations UNRESOLVED (#17695): $STANDING_AUTH_UNRESOLVED. No class waives a criterion in this run."
    return 0
  fi
  [ "$rc" -eq 0 ] || return 0
  printf '%s' "$out" | jq -e '.found == true' >/dev/null 2>&1 || return 0
  CONFIG_FILE=$(mktemp) || { CONFIG_FILE=".loom/config.json"; return 0; }
  printf '%s' "$out" | jq '{champion: {standingAuthorizations: (if (.value | type) == "array" then .value else [] end)}}' >"$CONFIG_FILE" 2>/dev/null \
    || echo '{}' >"$CONFIG_FILE"
}

standing_auth_load_config

# Kept set (#12528): paths no standing authorization may ever waive CRITERION
# critical-files for, with or without `coversCriticalFiles` -- the merge gate itself,
# guard hooks, credential/token selection, installers/updaters, worktree and
# branch deletion, label-schema migrations. Hardcoded on purpose: an operator
# config cannot narrow it. It is a denylist, so it errs broad: an
# over-matched path only keeps today's hold. Applied in "critical" mode only, so the merge-risk criterion's
# behavior for existing classes is unchanged.
KEPT_SET_PATTERNS=(
  # The merge gate itself (kept-set entry: the merge gate): every Champion and Judge prompt
  # copy (commands, roles, agents, skills, workflows), the sticky hold and its
  # janitor (champion_hold*), the Judge backstop and fallback guard,
  # merge-pr.sh and its daemon port, every verdict writer/invalidator, comment
  # trust.
  "*champion*" "*judge*"
  "*merge-pr.sh" "*merge_pr*" "*verdict*" "*check-review-feedback.sh"
  "*comment_trust*" "*trusted_comments*" "*claim_reconciliation*"
  "*version_only_diff*" "*version-only-diff*"
  # The deterministic protected-merge decision code (grant widening, revert
  # safety): a later change confined to these files must still hit the kept set.
  "*forge_grant_widening*" "*forge_revert_safety*"
  # The config that declares the classes: a PR must not widen its own class.
  "*.loom/config.json" "*defaults/config.json"
  # Credential and token selection.
  "*forge_identity*" "*credential*" "*tokens*" "*github-app-token*"
  "*token-precedence*" "*spawn-claude.sh" "*spawn-worker.sh"
  # Guard hooks and their wiring (hook scripts, daemon wiring checks, git hooks).
  "*guard*" "*hook-wiring*" ".githooks/*" "*.claude/settings.json"
  # Installers and updaters that rewrite installed files on roll.
  "*install-loom.sh" "*install.sh" "*resync-installed.sh" "*auto_update*"
  "*daemon_update*" "*daemon-update*" "*install_binary*" "*land-resync*"
  # Worktree and branch deletion, label schema and its migrations, migrations.
  "*worktree*" "*loom-clean*" "*cleanup-branches*"
  # Anchored to the label-sync paths (#12995): a `labels.json` data file
  # elsewhere (e.g. a Worker fixture) is not the label schema.
  ".github/labels.yml" "*/.github/labels.yml" "defaults/labels.json"
  "*/defaults/labels.json" "*labels_migrate*"
  "*migrations/*" "*_migration.py"
  # Destructive cleanup of open work, quarantine, and account binding (#12950):
  # the floor under the `merge-risk` criterion's self-release as well as under `critical-files`.
  "*deep_clean*" "*reaper*" "*quarantine*" "*account*"
)

# standing_auth_fetch_diff: read the PR's files ONCE, every page slurped into a
# single JSON array (DIFF_JSON) -- never one document per page, whose `jq -e`
# status would reflect only the last page. Nonzero = unreadable (fail closed).
standing_auth_fetch_diff() {
  local raw
  raw=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER/files" --paginate 2>/dev/null) || return 1
  DIFF_JSON=$(printf '%s' "$raw" | jq -s -c 'add // []' 2>/dev/null) || return 1
}

# standing_auth_content_clear <files-json> <regexes> [<check-write-all>] [<check-secrets>]  (#12954, #14648, #14915)
# 0 = every file in <files-json> was read at the PR head SHA and no line of it
# matches any privilegedContentPatterns regex. Anything else (a removed or
# unreadable or empty file, an invalid regex, a head SHA that moved) = 1.
# check-secrets substitutes the structural secrets classifier (#14915) for
# the two legacy secrets regexes, so literal text (a deploy_secrets.py path
# filter, a secrets.sh tests step name, a YAML comment naming either) clears
# while an evaluated ${{ secrets.NAME }} reference or `secrets: inherit`
# still holds. Repository-supplied regexes keep their meaning otherwise.
standing_auth_content_clear() {
  local files_json="$1" regexes="$2" check_write_all="${3:-false}" check_secrets="${4:-false}" sha1 sha2 path enc body rx rc
  if [ "$check_secrets" = true ]; then
    # Exact-string (grep -F) so the substitution never touches a
    # repository-supplied regex that merely resembles the legacy entries.
    regexes=$(printf '%s\n' "$regexes" | grep -Fvx -e 'secrets\.(?!GITHUB_TOKEN\b)' -e 'secrets:\s*inherit' || true)
  fi
  [ -n "$regexes" ] || [ "$check_write_all" = true ] || [ "$check_secrets" = true ] || return 0
  printf '%s' "$files_json" | jq -e 'length > 0 and all(.[]; (.status // "") != "removed")' >/dev/null 2>&1 || return 1
  while IFS= read -r rx; do
    [ -z "$rx" ] && continue
    jq -n -e --arg rx "$rx" '"" | test($rx)' >/dev/null 2>&1
    rc=$?
    [ "$rc" -le 1 ] || return 1
  done <<<"$regexes"
  sha1=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER" --jq '.head.sha' 2>/dev/null) || return 1
  [ -n "$sha1" ] || return 1
  while IFS= read -r path; do
    [ -z "$path" ] && continue
    enc=$(jq -rn --arg p "$path" '$p | split("/") | map(@uri) | join("/")') || return 1
    body=$(gh api -H "Accept: application/vnd.github.raw" "repos/{owner}/{repo}/contents/${enc}?ref=$sha1" 2>/dev/null) || return 1
    [ -n "$body" ] || return 1
    if [ "$check_write_all" = true ]; then
      case "$path" in .github/workflows/*.yml|.github/workflows/*.yaml) ;; *) return 1 ;; esac
      printf '%s' "$body" | "${LOOM_DAEMON_BIN:-loom-daemon}" forge workflow-write-all-check >/dev/null 2>&1 || return 1
    fi
    # Structural secret classification (#14915): an unsupported checker or
    # an unreadable workflow fails closed with the same return 1.
    if [ "$check_secrets" = true ]; then
      case "$path" in .github/workflows/*.yml|.github/workflows/*.yaml) ;; *) return 1 ;; esac
      printf '%s' "$body" | "${LOOM_DAEMON_BIN:-loom-daemon}" forge workflow-secrets-check >/dev/null 2>&1 || return 1
    fi
    while IFS= read -r rx; do
      [ -z "$rx" ] && continue
      # A whole-line YAML comment grants nothing, so it is not scanned: the
      # 2026-10-20 fixtures hold comments such as "no id-token: write" that
      # would otherwise read as the privilege they deny. Trailing comments
      # and every other line stay scanned. The one shape this misses is a
      # whole-line `#` inside a `run: |` block (Actions interpolates it); a
      # PR that adds one is caught by forbiddenDiffPatterns, which scan the
      # changed lines unstripped.
      printf '%s' "$body" | jq -R -s -e --arg rx "$rx" 'split("\n") | map(select(test("^\\s*#") | not)) | any(.[]; test($rx))' >/dev/null 2>&1
      rc=$?
      # rc 1 = no privileged line; 0 = a privileged line; else error.
      [ "$rc" -eq 1 ] || return 1
    done <<<"$regexes"
  done < <(printf '%s' "$files_json" | jq -r '.[].filename')
  sha2=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER" --jq '.head.sha' 2>/dev/null) || return 1
  [ "$sha1" = "$sha2" ]
}

# standing_auth_class_hits <patterns> <excludes> <class-id> (#13042)
#   Sets CLASS_HITS (JSON array): the critical-file hits in CRIT_DIFF this
#   criticalFilesOnly class covers. A hit is covered only when its filename AND
#   previous_filename each match a filePatterns glob and none matches an
#   excludeFilePatterns glob; any other hit is left uncovered for another class
#   (fail closed) and the reason is appended to STANDING_AUTH_WHY.
standing_auth_class_hits() {
  local patterns="$1" excludes="$2" cid="$3" hit name pattern ok why
  CLASS_HITS="[]"
  while IFS= read -r hit; do
    [ -z "$hit" ] && continue
    ok=1; why=""
    while IFS= read -r name; do
      [ -z "$name" ] && continue
      local m=0
      while IFS= read -r pattern; do
        [ -z "$pattern" ] && continue
        # shellcheck disable=SC2053
        if [[ "$name" == $pattern ]]; then m=1; break; fi
      done <<<"$patterns"
      if [ "$m" -eq 0 ]; then ok=0; why="$name is outside filePatterns"; break; fi
      while IFS= read -r pattern; do
        [ -z "$pattern" ] && continue
        # shellcheck disable=SC2053
        if [[ "$name" == $pattern ]]; then ok=0; why="$name matches excludeFilePatterns '$pattern'"; break 2; fi
      done <<<"$excludes"
    done < <(printf '%s' "$hit" | jq -r '.filename, (.previous_filename // empty)')
    if [ "$ok" -eq 1 ]; then
      CLASS_HITS=$(printf '%s\n%s' "$CLASS_HITS" "$hit" | jq -s -c '.[0] + [.[1]]') || { CLASS_HITS="[]"; return 0; }
    else
      STANDING_AUTH_WHY+="class '$cid' does not cover $(printf '%s' "$hit" | jq -r '.filename'): $why"$'\n'
    fi
  done < <(printf '%s' "$CRIT_DIFF" | jq -c '.[]')
}

# standing_auth_eval <any|critical>
#   any      the merge-risk criterion: a class satisfies the four-axis judgment. A class
#            with "criticalFilesOnly" set (#12648) is never eligible here.
#   critical the critical-files criterion: only a class with "coversCriticalFiles": true or
#            "criticalFilesOnly": true, and no kept-set path, may waive the
#            critical-file FAIL. A criticalFilesOnly class matches only the
#            critical-file hits (CRITICAL_PATTERNS, from the critical-files criterion), and
#            (#13042) each class is checked over ITS OWN hits: the criterion
#            passes when every hit is covered by at least one such class.
# Sets STANDING_AUTH_RESULT / STANDING_AUTH_ID (comma-joined when several
# classes compose), and STANDING_AUTH_SCOPE ("all" or "critical") /
# STANDING_AUTH_COVERED (the files the classes matched), and STANDING_AUTH_WHY
# (one line per class/hit that failed a check, for the hold comment), and
# STANDING_AUTH_ADDITIVE=1 when a passing additiveMigrations class (#13102)
# lifted the migrations kept-set entry for this PR, and STANDING_AUTH_LOCKED=1
# when a passing lockedDepsOnly class covered a Cargo.toml hit. Every
# check fails closed. Reads PR_NUMBER, CONFIG_FILE, LABELS (judgeApproval),
# read_ci_checks (greenCi) and, in "any" mode, FAST_PATH_FILES. In critical
# mode $2 is the critical-files criterion's own $FILES and CRITICAL_PATTERNS its pattern list.
standing_auth_eval() {
  local mode="$1" crit_files="${2:-}" i NUM_CLASSES CLASS_ID PATTERNS CONDITIONS EXCLUDES FORBIDDEN PRIVILEGED CHECK_WORKFLOW_WRITE_ALL CHECK_WORKFLOW_SECRETS
  local MATCH_FILES CHANGED_COUNT CRIT_DIFF="" CRIT_PATS_JSON CRIT_MATCH_FILES="" CFO ONLY_CRIT CLASS_FILES CLASS_DIFF
  local CLASS_HITS UNION_HITS="[]" USED_IDS="" CRIT_NAMES UNCOVERED
  local ADD_MIG ADD_MIG_STATE="" ADD_MIG_LIFTED=0 LOCKED_DEPS LOCKED_STATE="" LOCKED_USED=0
  STANDING_AUTH_ADDITIVE=0
  STANDING_AUTH_LOCKED=0
  STANDING_AUTH_RESULT="NOT ELIGIBLE"
  STANDING_AUTH_ID=""
  STANDING_AUTH_WHY=""
  [ -z "${STANDING_AUTH_UNRESOLVED:-}" ] || STANDING_AUTH_WHY="the effective set is unresolved (#17695): $STANDING_AUTH_UNRESOLVED"$'\n'
  STANDING_AUTH_SCOPE=""
  STANDING_AUTH_COVERED=""
  DIFF_JSON=""
  [ -f "$CONFIG_FILE" ] || return 0
  jq -e '(.champion.standingAuthorizations // []) | length > 0' "$CONFIG_FILE" >/dev/null 2>&1 || return 0

  if [ "$mode" = "critical" ]; then
    # One slurped read of the files API drives the whole decision (#12528).
    # It must be complete (count == the PR's changed_files) and name exactly
    # the files the critical-files criterion itself just listed; otherwise fail closed. Class
    # and kept-set matching run over filename AND previous_filename, so a
    # rename out of a kept-set path (or out of the class) cannot slip through.
    standing_auth_fetch_diff || return 0
    CHANGED_COUNT=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER" --jq '.changed_files' 2>/dev/null) || return 0
    printf '%s' "$DIFF_JSON" | jq -e --argjson n "${CHANGED_COUNT:-null}" 'length == $n and length > 0' >/dev/null 2>&1 || return 0
    AUTH_FILES=$(printf '%s' "$DIFF_JSON" | jq -r '.[].filename') || return 0
    [ "$(printf '%s\n' "$AUTH_FILES" | LC_ALL=C sort -u)" = "$(printf '%s\n' "$crit_files" | LC_ALL=C sort -u)" ] || return 0
    MATCH_FILES=$(printf '%s' "$DIFF_JSON" | jq -r '.[] | .filename, (.previous_filename // empty)') || return 0
    # Critical-file hits (#12648), for criticalFilesOnly classes: the entries
    # whose filename (or previous_filename) contains a CRITICAL_PATTERNS entry,
    # the same substring test the critical-files criterion's loop applies. No patterns in
    # scope, or a failed read, leaves CRIT_DIFF empty and every
    # criticalFilesOnly class ineligible (fail closed).
    # Diff on stdin, patterns as the (small) argument: --argjson of a >128 KiB diff hits MAX_ARG_STRLEN on Linux.
    CRIT_PATS_JSON=$(printf '%s\n' ${CRITICAL_PATTERNS[@]+"${CRITICAL_PATTERNS[@]}"} | jq -R 'select(length > 0)' | jq -s -c .) || CRIT_PATS_JSON='[]'
    CRIT_DIFF=$(printf '%s' "$DIFF_JSON" | jq -c --argjson p "$CRIT_PATS_JSON" \
      '[.[] | . as $f | select(any($p[]; . as $q | (($f.filename | contains($q)) or (($f.previous_filename // "") | contains($q)))))]' 2>/dev/null) || CRIT_DIFF=""
    printf '%s' "$CRIT_DIFF" | jq -e 'length > 0' >/dev/null 2>&1 || CRIT_DIFF=""
    [ -z "$CRIT_DIFF" ] || CRIT_MATCH_FILES=$(printf '%s' "$CRIT_DIFF" | jq -r '.[] | .filename, (.previous_filename // empty)') || CRIT_DIFF=""
  else
    # Reuse the SAME freshly-fetched file list the docs-only fast path above
    # just read (FAST_PATH_FILES) -- no second network call, and the same
    # #4613/#5371 "never trust a marker, always re-derive" discipline.
    AUTH_FILES="$FAST_PATH_FILES"
    MATCH_FILES="$FAST_PATH_FILES"
  fi
  NUM_CLASSES=$(jq '(.champion.standingAuthorizations // []) | length' "$CONFIG_FILE")

  for ((i = 0; i < NUM_CLASSES; i++)); do
    CLASS_ID=$(jq -r ".champion.standingAuthorizations[$i].id // \"\"" "$CONFIG_FILE")
    PATTERNS=$(jq -r ".champion.standingAuthorizations[$i].filePatterns // [] | .[]" "$CONFIG_FILE")
    CONDITIONS=$(jq -r ".champion.standingAuthorizations[$i].conditions // [] | .[]" "$CONFIG_FILE")
    EXCLUDES=$(jq -r ".champion.standingAuthorizations[$i].excludeFilePatterns // [] | .[]" "$CONFIG_FILE")
    FORBIDDEN=$(jq -r ".champion.standingAuthorizations[$i].forbiddenDiffPatterns // [] | .[]" "$CONFIG_FILE")
    # privilegedContentPatterns (#12954): absent/null/[] is today's class; anything
    # but an array of non-empty strings is malformed and skips the entry (a
    # silently ignored key would read as "no privilege found").
    jq -e ".champion.standingAuthorizations[$i].privilegedContentPatterns // [] | type == \"array\" and all(.[]; type == \"string\" and length > 0)" "$CONFIG_FILE" >/dev/null 2>&1 || continue
    CHECK_WORKFLOW_WRITE_ALL=$(jq -r --argjson i "$i" '
      .champion.standingAuthorizations[$i]
      | if has("checkWorkflowWriteAll") then
          .checkWorkflowWriteAll | if type == "boolean" then . else error("invalid workflow check") end
        else false end' "$CONFIG_FILE" 2>/dev/null) || continue
    CHECK_WORKFLOW_SECRETS=$(jq -r --argjson i "$i" '
      .champion.standingAuthorizations[$i]
      | if has("checkWorkflowSecrets") then
          .checkWorkflowSecrets | if type == "boolean" then . else error("invalid workflow check") end
        else false end' "$CONFIG_FILE" 2>/dev/null) || continue
    PRIVILEGED=$(jq -r --argjson i "$i" --arg typed "$CHECK_WORKFLOW_WRITE_ALL" '
      .champion.standingAuthorizations[$i].privilegedContentPatterns // []
      | if $typed != "true" then .[]
        elif ([.[] | select(. == "write-all")] | length) == 1 then .[] | select(. != "write-all")
        else error("workflow check needs one legacy write-all guard") end' "$CONFIG_FILE" 2>/dev/null) || continue
    if [ "$CHECK_WORKFLOW_SECRETS" = true ]; then
      # #14915: the structural secrets classifier substitutes the two legacy
      # secrets regexes (exact-string, like the write-all guard above); the
      # opting-in class keeps them as the fallback for older Champions.
      printf '%s' "$PRIVILEGED" | grep -Fxq -e 'secrets\.(?!GITHUB_TOKEN\b)' -e 'secrets:\s*inherit' \
        || { STANDING_AUTH_WHY+="class '$CLASS_ID': checkWorkflowSecrets needs a legacy secrets guard"$'\n'; continue; }
      PRIVILEGED=$(printf '%s' "$PRIVILEGED" | grep -Fvx -e 'secrets\.(?!GITHUB_TOKEN\b)' -e 'secrets:\s*inherit' || true)
    fi

    # criticalFilesOnly (#12648): `null` (absent) or `false` is today's class.
    # `true` makes a class that waives the critical-files criterion for the critical-file hits
    # only and is NEVER eligible for the merge-risk criterion, so the PR still gets the
    # four-axis judgment. Any other value is malformed: skipped in both modes.
    CFO=$(jq -c ".champion.standingAuthorizations[$i].criticalFilesOnly" "$CONFIG_FILE")
    ONLY_CRIT=0
    case "$CFO" in
      null | false) ;;
      true) [ "$mode" = "critical" ] || continue; ONLY_CRIT=1 ;;
      *) continue ;;
    esac

    # additiveMigrations (#13102): `null`/`false` is today's class. `true` makes
    # the class criticalFilesOnly-shaped (critical mode only) and lets it lift
    # the migrations kept-set entry when the additive-migrations verb clears the
    # PR. Any other value is malformed: skipped in both modes.
    ADD_MIG=0
    case "$(jq -c ".champion.standingAuthorizations[$i].additiveMigrations" "$CONFIG_FILE")" in
      null | false) ;;
      true) [ "$mode" = "critical" ] || continue; ADD_MIG=1; ONLY_CRIT=1 ;;
      *) continue ;;
    esac

    # lockedDepsOnly (2am#6942): same shape as additiveMigrations. `true` makes the
    # class criticalFilesOnly-shaped (critical mode only) and gates its Cargo.toml
    # coverage on the locked-deps-only verb. Any other value is malformed.
    LOCKED_DEPS=0
    case "$(jq -c ".champion.standingAuthorizations[$i].lockedDepsOnly" "$CONFIG_FILE")" in
      null | false) ;;
      true) [ "$mode" = "critical" ] || continue; LOCKED_DEPS=1; ONLY_CRIT=1 ;;
      *) continue ;;
    esac

    # Critical mode: only an explicit boolean true opts the class in.
    if [ "$mode" = "critical" ] && [ "$ONLY_CRIT" -eq 0 ]; then
      [ "$(jq -r ".champion.standingAuthorizations[$i].coversCriticalFiles == true" "$CONFIG_FILE")" = "true" ] || continue
    fi

    # The files the class's patterns must cover: every changed file, or for a
    # criticalFilesOnly class the critical-file hits alone (none -> skip).
    CLASS_FILES="$MATCH_FILES"
    CLASS_DIFF="$DIFF_JSON"
    if [ "$ONLY_CRIT" -eq 1 ]; then
      [ -n "$CRIT_DIFF" ] || continue
      # #13042: this class answers only for the hits it covers; the rest are
      # left to the other criticalFilesOnly classes.
      standing_auth_class_hits "$PATTERNS" "$EXCLUDES" "$CLASS_ID"
      printf '%s' "$CLASS_HITS" | jq -e 'length > 0' >/dev/null 2>&1 || continue
      CLASS_DIFF="$CLASS_HITS"
      CLASS_FILES=$(printf '%s' "$CLASS_HITS" | jq -r '.[] | .filename, (.previous_filename // empty)') || continue
      # lockedDepsOnly: the verb proves nothing about a non-Cargo.toml hit.
      if [ "$LOCKED_DEPS" -eq 1 ]; then
        printf '%s' "$CLASS_HITS" | jq -e 'all(.[]; (.filename | split("/") | last) == "Cargo.toml")' >/dev/null 2>&1 || { STANDING_AUTH_WHY+="class '$CLASS_ID': lockedDepsOnly covers only Cargo.toml hits"$'\n'; continue; }
      fi
    fi

    # Fail safe: a malformed entry (no id, no patterns, or no conditions)
    # never authorizes anything -- skip just this entry, keep evaluating
    # the rest of the array.
    if [ -z "$CLASS_ID" ] || [ -z "$PATTERNS" ] || [ -z "$CONDITIONS" ]; then
      continue
    fi

    # Closed vocabulary -- an unrecognized condition invalidates this whole
    # entry rather than being silently ignored (silently ignoring it would
    # let an operator's typo/aspirational condition ["reviewedByTwoHumans"]
    # be treated as satisfied-by-default).
    local UNKNOWN_CONDITION=0 cond
    while IFS= read -r cond; do
      case "$cond" in
        judgeApproval | greenCi | authorIsDependabot | noMajorBump) ;;
        *) UNKNOWN_CONDITION=1 ;;
      esac
    done <<<"$CONDITIONS"
    [ "$UNKNOWN_CONDITION" -eq 1 ] && continue

    # Exact-subset match: every file in scope (every changed file, or the
    # critical-file hits of a criticalFilesOnly class) must match at least
    # one pattern in THIS class and (#12528) none may match an
    # excludeFilePatterns glob. In critical mode no CHANGED file at all may
    # be a kept-set path, whichever scope the class uses.
    local ALL_MATCH=1 file pattern FILE_MATCHED
    while IFS= read -r file; do
      [ -z "$file" ] && continue
      FILE_MATCHED=0
      while IFS= read -r pattern; do
        [ -z "$pattern" ] && continue
        # shellcheck disable=SC2053
        if [[ "$file" == $pattern ]]; then
          FILE_MATCHED=1
          break
        fi
      done <<<"$PATTERNS"
      if [ "$FILE_MATCHED" -eq 0 ]; then
        ALL_MATCH=0
        break
      fi
      while IFS= read -r pattern; do
        [ -z "$pattern" ] && continue
        # shellcheck disable=SC2053
        if [[ "$file" == $pattern ]]; then
          ALL_MATCH=0
          break 2
        fi
      done <<<"$EXCLUDES"
    done <<<"$CLASS_FILES"
    [ "$ALL_MATCH" -eq 0 ] && continue
    # lockedDepsOnly (2am#6942): the class covers its Cargo.toml hits only when the
    # verb clears the PR. Run once; any non-zero exit (new registry/git package,
    # version bump, source key, no lock change, forge error, older daemon) skips it.
    LOCKED_USED=0
    if [ "$LOCKED_DEPS" -eq 1 ]; then
      if [ -z "$LOCKED_STATE" ]; then
        if loom-daemon forge locked-deps-only "$PR_NUMBER" >/dev/null 2>&1; then LOCKED_STATE=ok; else LOCKED_STATE=held; fi
      fi
      [ "$LOCKED_STATE" = ok ] || { STANDING_AUTH_WHY+="class '$CLASS_ID': locked-deps-only verb did not clear the PR"$'\n'; continue; }
      LOCKED_USED=1
    fi
    if [ "$mode" = "critical" ]; then
      ADD_MIG_LIFTED=0
      while IFS= read -r file; do
        [ -z "$file" ] && continue
        for pattern in "${KEPT_SET_PATTERNS[@]}"; do
          # shellcheck disable=SC2053
          if [[ "$file" == $pattern ]]; then
            # additiveMigrations (#13102): the two migrations entries, and only
            # those, are lifted when the verb clears every migration file of the
            # PR. Run once; any non-zero exit (forbidden statement, edited file,
            # forge error, older daemon) keeps the hold.
            if [ "$ADD_MIG" -eq 1 ] && { [ "$pattern" = "*migrations/*" ] || [ "$pattern" = "*_migration.py" ]; }; then
              if [ -z "$ADD_MIG_STATE" ]; then
                if loom-daemon forge additive-migrations "$PR_NUMBER" >/dev/null 2>&1; then ADD_MIG_STATE=ok; else ADD_MIG_STATE=held; fi
              fi
              if [ "$ADD_MIG_STATE" = ok ]; then ADD_MIG_LIFTED=1; continue; fi
            fi
            ALL_MATCH=0
            break 2
          fi
        done
      done <<<"$MATCH_FILES"
      [ "$ALL_MATCH" -eq 0 ] && { STANDING_AUTH_WHY+="class '$CLASS_ID': a changed file is in the kept set (no class can waive it)"$'\n'; continue; }
    fi

    # forbiddenDiffPatterns (#12528): a regex (jq test(), one engine on every
    # host) matched against every added/removed line of every changed file
    # (of every critical-file hit, for a criticalFilesOnly class: #12648),
    # from the files API read in THIS pass. A file in scope with no patch
    # (binary, too large for the API to inline, a pure rename), an unreadable
    # diff, or an invalid regex all disqualify.
    if [ -n "$FORBIDDEN" ]; then
      local LINES_JSON DIFF_HIT=0 rx rc
      [ -n "$DIFF_JSON" ] || standing_auth_fetch_diff || continue
      [ "$ONLY_CRIT" -eq 1 ] || CLASS_DIFF="$DIFF_JSON"
      printf '%s' "$CLASS_DIFF" | jq -e 'all(.[]; (.patch // null) != null)' >/dev/null 2>&1 || { STANDING_AUTH_WHY+="class '$CLASS_ID': a covered file has no patch (fails closed)"$'\n'; continue; }
      # Whole-line comments are dropped and the literal secrets.GITHUB_TOKEN is
      # stripped (#12995), so any other secrets.* still matches.
      LINES_JSON=$(printf '%s' "$CLASS_DIFF" | jq -c '[.[].patch | split("\n")[] | select(test("^[+-]")) | .[1:]
        | select(test("^\\s*#") | not) | gsub("secrets\\.GITHUB_TOKEN\\b"; "")]') || continue
      while IFS= read -r rx; do
        [ -z "$rx" ] && continue
        # Validate the regex on its own: `any` over zero lines never compiles it.
        jq -n -e --arg rx "$rx" '"" | test($rx)' >/dev/null 2>&1
        rc=$?
        [ "$rc" -le 1 ] || { DIFF_HIT=1; continue; }
        printf '%s' "$LINES_JSON" | jq -e --arg rx "$rx" 'any(.[]; test($rx))' >/dev/null 2>&1
        rc=$?
        # rc 0 = a forbidden line; rc 1 = none; anything else = error. Only
        # "none" passes.
        [ "$rc" -eq 1 ] || DIFF_HIT=1
      done <<<"$FORBIDDEN"
      [ "$DIFF_HIT" -eq 1 ] && { STANDING_AUTH_WHY+="class '$CLASS_ID': forbiddenDiffPatterns hit (or invalid regex) in a covered file"$'\n'; continue; }
    fi

    # privilegedContentPatterns (#12954): capability, read from each covered
    # file's full contents at the PR head SHA rather than from its name or its
    # changed lines. Any privileged line, or any unreadable file, disqualifies.
    if [ -n "$PRIVILEGED" ] || [ "$CHECK_WORKFLOW_WRITE_ALL" = true ] || [ "$CHECK_WORKFLOW_SECRETS" = true ]; then
      [ -n "$DIFF_JSON" ] || standing_auth_fetch_diff || continue
      [ "$ONLY_CRIT" -eq 1 ] || CLASS_DIFF="$DIFF_JSON"
      standing_auth_content_clear "$CLASS_DIFF" "$PRIVILEGED" "$CHECK_WORKFLOW_WRITE_ALL" "$CHECK_WORKFLOW_SECRETS" || { STANDING_AUTH_WHY+="class '$CLASS_ID': privilegedContentPatterns hit or unreadable content in a covered file"$'\n'; continue; }
    fi

    # File list matches this class and every condition is recognized --
    # now actually VERIFY each condition mechanically, in THIS pass. Never
    # assume; a standing authorization shortcuts the axis judgment only,
    # never the underlying facts it depends on.
    local CONDITIONS_HOLD=1
    while IFS= read -r cond; do
      case "$cond" in
        judgeApproval)
          # Mirrors the judge-approval criterion's own check -- $LABELS was already
          # fetched there in this same pass.
          echo "$LABELS" | grep -q "loom:pr" || CONDITIONS_HOLD=0
          ;;
        greenCi)
          # Reuses the ci-green criterion's OWN read (`read_ci_checks`, see "Safety
          # Criteria -> ci-green: CI Status Check" below) rather than a second,
          # divergent implementation -- `gh pr checks --json` has no
          # `conclusion`/`status` field (only `bucket`), so a bespoke read
          # here would silently be wrong in the same way #6211 already
          # fixed once. A class can only rely on green CI if it is green
          # RIGHT NOW (fail/cancel/pending/ambiguous all disqualify it —
          # never treat "no checks configured" as "green" for this
          # condition, even though the ci-green criterion itself treats it as PASS).
          read_ci_checks "$PR_NUMBER"
          if [ "$NO_CHECKS" = "true" ] || [ "$NO_CHECKS" = "unknown" ]; then
            CONDITIONS_HOLD=0
          else
            FAILING=$(printf '%s\n' "$CHECKS" | jq -r '.[] | select(.bucket == "fail" or .bucket == "cancel") | .name')
            PENDING=$(printf '%s\n' "$CHECKS" | jq -r '.[] | select(.bucket == "pending") | .name')
            { [ -n "$FAILING" ] || [ -n "$PENDING" ]; } && CONDITIONS_HOLD=0
          fi
          ;;
        authorIsDependabot)
          # (#12948) The PR author's forge login, read live from the PR
          # object -- never a comment, title or label claim. A failed or
          # empty read fails closed. Only the exact bot login qualifies;
          # `user.type` must also be Bot, so a human account cannot match by
          # name alone.
          PR_AUTHOR=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER" --jq '[.user.login, .user.type] | join(" ")' 2>/dev/null) || PR_AUTHOR=""
          [ "$PR_AUTHOR" = "dependabot[bot] Bot" ] || CONDITIONS_HOLD=0
          ;;
        noMajorBump)
          # (#12948) Opt-out of semver majors. Reads the version move from
          # the PR title Dependabot writes ("Bump X from A to B"); a major
          # is a change of the first component (of the second, for 0.x). A
          # title that does not parse (group bump, hand-edited title) fails
          # closed: it is held, not assumed minor.
          PR_TITLE=$(gh api "repos/{owner}/{repo}/pulls/$PR_NUMBER" --jq '.title' 2>/dev/null) || PR_TITLE=""
          if [[ "$PR_TITLE" =~ [Bb]ump\ .*\ from\ v?([0-9]+)\.?([0-9]*)[^\ ]*\ to\ v?([0-9]+)\.?([0-9]*) ]]; then
            if [ "${BASH_REMATCH[1]}" != "${BASH_REMATCH[3]}" ]; then
              CONDITIONS_HOLD=0
            elif [ "${BASH_REMATCH[1]}" = "0" ] && [ "${BASH_REMATCH[2]}" != "${BASH_REMATCH[4]}" ]; then
              CONDITIONS_HOLD=0
            fi
          else
            CONDITIONS_HOLD=0
          fi
          ;;
      esac
    done <<<"$CONDITIONS"

    if [ "$CONDITIONS_HOLD" -eq 1 ]; then
      if [ "$ONLY_CRIT" -eq 1 ]; then
        # #13042: record what this class covered and keep going; the criterion
        # passes once the classes together cover every hit.
        UNION_HITS=$(printf '%s\n%s' "$UNION_HITS" "$CLASS_HITS" | jq -s -c '.[0] + .[1] | unique_by(.filename)') || continue
        [ "$ADD_MIG_LIFTED" -eq 1 ] && STANDING_AUTH_ADDITIVE=1
        [ "$LOCKED_USED" -eq 1 ] && STANDING_AUTH_LOCKED=1
        USED_IDS="${USED_IDS:+$USED_IDS,}$CLASS_ID"
        continue
      fi
      STANDING_AUTH_RESULT="ELIGIBLE"
      STANDING_AUTH_ID="$CLASS_ID"
      STANDING_AUTH_SCOPE="all"
      STANDING_AUTH_COVERED="$AUTH_FILES"
      return 0
    fi
    STANDING_AUTH_WHY+="class '$CLASS_ID': a condition does not hold now"$'\n'
  done

  # criticalFilesOnly composition (#13042): every critical-file hit must be in
  # the union of the hits the passing classes covered; one uncovered hit fails.
  if [ -n "$USED_IDS" ]; then
    CRIT_NAMES=$(printf '%s' "$CRIT_DIFF" | jq -r '.[].filename')
    UNCOVERED=$(jq -n -r --argjson u "$UNION_HITS" --argjson c "$CRIT_DIFF" '($u | map(.filename)) as $got | [$c[].filename | select(. as $f | $got | index($f) | not)] | join(", ")') || UNCOVERED="unknown"
    if [ -z "$UNCOVERED" ]; then
      STANDING_AUTH_RESULT="ELIGIBLE"
      STANDING_AUTH_ID="$USED_IDS"
      STANDING_AUTH_SCOPE="critical"
      STANDING_AUTH_COVERED="$CRIT_NAMES"
    else
      STANDING_AUTH_WHY+="critical-file hits not covered by any class: $UNCOVERED"$'\n'
    fi
  elif [ "$mode" = "critical" ] && [ -n "$CRIT_DIFF" ] && [ -z "$STANDING_AUTH_WHY" ]; then
    STANDING_AUTH_WHY="no criticalFilesOnly or coversCriticalFiles class is configured for these critical-file hits"$'\n'
  fi
  return 0
}

standing_auth_eval any

if [ "$STANDING_AUTH_RESULT" = "ELIGIBLE" ]; then
  echo "PASS (standing authorization '$STANDING_AUTH_ID', #6850): merge risk covered without axis judgment — changed files: $AUTH_FILES"
  # Use this as the ONE_LINE_RATIONALE in Step 2's pre-merge comment, e.g.
  # "standing authorization 'guard-hooks' (#6850): diff confined to
  # .loom/hooks/guard-*.sh / defaults/hooks/guard-*.sh, Judge-approved, CI
  # green". Continue to the critical-files criterion -- do NOT evaluate the four-axis table
  # below for this PR.
fi
```

If `$STANDING_AUTH_RESULT` is anything other than `ELIGIBLE` (including "no
`champion.standingAuthorizations` configured"), fall through to the normal
four-axis judgment below.

### Resync waiver for the kept-set hold (#13096)

A `chore(loom): resync installed Loom to vX` PR copies files Loom already reviewed and merged, so
its kept-set files (`merge-pr.sh`, `verdict-staleness-guard.sh`, ...) carry no new gate logic.
`resync_waiver_eval` lifts **only the kept-set hold** of the `merge-risk` criterion for such a PR
when every changed kept-set file is byte-identical to the upstream tag. It is mechanical and fails
closed. Everything else is unchanged: the other `merge-risk` axes, `critical-files`,
`judge-approval`, `ci-green` and the ratification hold still run, a standing-authorization class
still cannot waive the kept set, and `KEPT_SET_PATTERNS` stays hardcoded (no config key).

It is eligible only when **all** hold, each read live in this pass:

- the PR title is `chore(loom): resync installed Loom to v<X.Y.Z>`, or, for the Repo Skills
  variant (#13435, operator ruling 2026-11-01), `Bump Repo Skills <from> -> <X.Y.Z>` /
  `chore(repo-skills): ... v<X.Y.Z>`. The Repo Skills variant runs the same rule against the
  canonical Repo Skills release source `2AMLogic/repo` (#17470). The proof source is fixed by
  the PR's kind: nothing the PR itself carries — its title, its files, its install metadata —
  can name another, and a rollout whose base still links the previous owner's name is read
  from `2AMLogic/repo` alone, its tag and its file evidence alike. Its install set is
  `.claude/skills/repo/`, `.claude/commands/repo/`, `.agents/skills/repo*`,
  `.claude/settings.json`, `.gitignore`, `CLAUDE.md`; metadata
  `.claude/skills/repo/install-metadata.json` `version`; tag `refs/tags/v<X.Y.Z>` in
  `2AMLogic/repo`; kept-set files map through `install.sh`'s copy lines
  (`.claude/skills/repo/hooks/X` <- `hooks/repo/X`, `.claude/skills/repo/scripts/X` <-
  `scripts/repo/X`, `.claude/commands/repo/X` <- `commands/repo/X`) and, for the reference
  guides, the fenced lines after this list (#17467). A file the installer
  renders (a `{{PLACEHOLDER}}` substituted on copy) never byte-matches and holds.
  `.claude/settings.json` has no upstream counterpart, so a bump that changes it holds, which
  keeps the Repo Skills guard-wiring PRs held;
- every changed file is under `.loom/`, `.claude/` or `.agents/skills/`, or is one of the two
  co-owned files a resync rewrites through a managed block, `.github/labels.yml` and `.gitignore`,
  which the next bullet proves on their diff instead (#16325). A merge-gate path (the
  daemon's `GATE` list: `champion*`, `judge*`, `merge-pr.sh`, `merge_pr*`, `verdict*`,
  comment-trust files, `config.json`) is no longer refused outright: it is byte-checked like any
  kept-set file, and when any gate path is among the changed files the tag must additionally be a
  published, non-draft release upstream — fail closed if the release cannot be read (operator
  ruling 2026-11-17, #13982). The gate never waives a change to itself (#12945): a gate file that
  differs from the tag by even one byte, has no upstream counterpart, or is renamed or removed,
  holds. A file under `.loom/scripts/tests/` (name and previous name both) is not a gate path,
  since no merge path sources it: it is compared byte-for-byte like any kept-set file (#13486).
  The Repo Skills variant keeps refusing gate paths outright (the ruling concerns Loom's own
  gate). Both proofs — the daemon's strict landing and Champion's non-strict waiver — apply this
  same gate rule; they differ only in scope (strict byte-checks every changed file, not just the
  kept set);
- `.github/labels.yml` and `.gitignore` (#16325) have no `defaults/` counterpart to byte-compare — a
  consumer keeps its own labels and ignore rules in both — so each is proved instead to be exactly
  the resync's own rewrite of the base, in both proofs: **`.github/labels.yml`** must carry one
  well-formed `# BEGIN LOOM LABELS` / `# END LOOM LABELS` pair at the base, every byte outside it
  unchanged at the head, and the head's block byte-identical to the block of
  `defaults/.github/labels.yml` at the tag (`refresh_labels_block()`'s rule); **`.gitignore`** at the
  head must be the base plus added lines only, each one a pattern of the running daemon's
  `EPHEMERAL_PATTERNS` (`update-gitignore`'s rule), so a daemon older than the tag holds, unable to
  vouch for a pattern it does not know. A change outside the labels block, a malformed or absent
  marker pair at the base, a block that differs from the tag's, a dropped, moved or changed
  `.gitignore` line, an added line that is not a Loom runtime pattern, a removal or rename of either
  file, or an unreadable base, head or tag file holds, and the reason names the file. A first-time
  block — the file added, or the block appended because the base had no markers — is not waived. The
  Repo Skills variant is unchanged;
- `.loom/install-metadata.json` at the PR head has `loom_version` equal to `<X.Y.Z>`, and
  `refs/tags/v<X.Y.Z>` exists in `2AMLogic/loom`;
- the files read is complete (count equals `changed_files`) and at least one changed file is a
  kept-set path;
- **every** kept-set file is `added` or `modified` (a removal, rename or copy holds), maps to a
  `defaults/` counterpart — through the surface map in `resync-installed.sh` (`.loom/hooks`,
  `.loom/scripts`, `.loom/docs`, `.loom/runtimes`, `.loom/bin`, `.claude/commands/loom`,
  `.claude/agents`) plus the proof's own mappings for `.loom/roles` (→ `defaults/roles`) and
  `.agents/skills` (→ `defaults/.agents/skills`, #13665); any other kept-set path, such as
  `.claude/settings.json`, `.githooks/*` or `.loom/config.json`, has none and holds — and its
  head blob SHA equals that counterpart's blob SHA at the tag;
- the PR head did not move while it was read.
