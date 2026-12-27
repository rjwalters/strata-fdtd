#!/usr/bin/env bash
# test-resync-installed-agents-hooks.sh - resync-installed.sh covers
# .claude/agents/, reports hooks/tests drift and warns about unwired hooks
# (#11033), hermetic with a fake LOOM_DAEMON_BIN.
#
# This pins:
#   1. A stale .claude/agents/loom-champion.md is updated; a second run is a no-op.
#   2. A symlinked .claude/agents (the dogfood link) is left alone.
#   3. An existing .loom/hooks/tests/ is synced; without one, a run prints an
#      "un-synced drift" line naming the upstream test files and writes nothing.
#   4. (#13787) A Loom hook installed in .loom/hooks/ but not wired (the repo
#      only has the Repo Skills guard) is wired additively by resync: the
#      existing entry stays first, a second run is a no-op. --dry-run only
#      reports; non-JSON and pinned settings.json are left untouched.
#
# Usage: ./.loom/scripts/tests/test-resync-installed-agents-hooks.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESYNC="$(cd "$SCRIPT_DIR/.." && pwd)/resync-installed.sh"
PROVISION_LIB="$(cd "$SCRIPT_DIR/../../.." && pwd)/scripts/install/provision-hooks.sh"
[[ -r "$PROVISION_LIB" ]] || { echo "SKIP: $PROVISION_LIB not found (not a Loom source checkout)"; exit 0; }

TESTS_RUN=0; TESTS_FAILED=0
pass() { TESTS_RUN=$((TESTS_RUN + 1)); echo "  PASS: $1"; }
fail() { TESTS_RUN=$((TESTS_RUN + 1)); TESTS_FAILED=$((TESTS_FAILED + 1)); echo "  FAIL: $1"; }

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resync-agents.XXXXXX")"
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT

export GIT_AUTHOR_NAME="test" GIT_AUTHOR_EMAIL="test@example.com"
export GIT_COMMITTER_NAME="test" GIT_COMMITTER_EMAIL="test@example.com"

FAKE="$WORKDIR/fake-loom-daemon"
printf '#!/usr/bin/env bash\nexit 0\n' > "$FAKE"
chmod +x "$FAKE"

REPO="$WORKDIR/repo"

# make_fixture: a consumer-shaped repo whose defaults/ sits beside it.
make_fixture() {
    rm -rf "$REPO"
    mkdir -p "$REPO/defaults/scripts" "$REPO/defaults/hooks/tests" "$REPO/defaults/.claude/agents" \
        "$REPO/.loom/scripts" "$REPO/.loom/hooks" "$REPO/.claude/agents" "$REPO/scripts/install"
    git -C "$REPO" init -q
    printf 'S\n' > "$REPO/defaults/scripts/foo.sh"; chmod +x "$REPO/defaults/scripts/foo.sh"
    printf 'S\n' > "$REPO/.loom/scripts/foo.sh"
    printf 'new champion\n' > "$REPO/defaults/.claude/agents/loom-champion.md"
    printf 'old champion\n' > "$REPO/.claude/agents/loom-champion.md"
    printf '#!/usr/bin/env bash\necho v2\n' > "$REPO/defaults/hooks/tests/test-hook-wiring.sh"
    printf '#!/usr/bin/env bash\necho t\n' > "$REPO/defaults/hooks/tests/test-roll-pause.sh"
    chmod +x "$REPO"/defaults/hooks/tests/*.sh
    # The real upstream wiring table + ensure_project_hook_wiring (#13787).
    cp "$PROVISION_LIB" "$REPO/scripts/install/provision-hooks.sh"
    # Two installed hook scripts; settings.json starts with only the Repo Skills guard.
    printf '#!/usr/bin/env bash\n' > "$REPO/.loom/hooks/guard-destructive.sh"
    printf '#!/usr/bin/env bash\n' > "$REPO/.loom/hooks/roll-pause.sh"
    chmod +x "$REPO"/.loom/hooks/*.sh
    cat > "$REPO/.claude/settings.json" <<'JSON'
{"hooks":{"PreToolUse":[{"matcher":"Bash","hooks":[{"type":"command","command":"\"${CLAUDE_PROJECT_DIR}/.claude/skills/repo/hooks/guard-destructive.sh\""}]}]}}
JSON
    printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "loom_source": "%s",\n  "installed_files": []\n}\n' \
        "$REPO" > "$REPO/.loom/install-metadata.json"
    git -C "$REPO" add -A >/dev/null 2>&1
    git -C "$REPO" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
}

run() { # run resync with no args; sets OUT, RC
    OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" 2>&1)"; RC=$?
}

echo "Case 1: a stale .claude/agents file is updated, then stable"
make_fixture
run
if [[ $RC -eq 0 && "$(cat "$REPO/.claude/agents/loom-champion.md")" == "new champion" ]]; then
    pass "loom-champion.md refreshed from defaults"
else fail "rc=$RC out=$OUT"; fi
if [[ "$OUT" == *"updated"*"agents/loom-champion.md"* ]]; then pass "the update is reported"
else fail "out=$OUT"; fi
git -C "$REPO" add -A >/dev/null 2>&1; git -C "$REPO" commit -qm "chore: resync" >/dev/null 2>&1
run
if [[ $RC -eq 0 && "$OUT" != *"agents/loom-champion.md"*updated* && "$(cat "$REPO/.claude/agents/loom-champion.md")" == "new champion" ]]; then
    pass "second run changes nothing"
else fail "rc=$RC out=$OUT"; fi

echo "Case 2: a symlinked .claude/agents is left alone"
make_fixture
rm -rf "$REPO/.claude/agents"
mkdir -p "$WORKDIR/elsewhere"; printf 'mine\n' > "$WORKDIR/elsewhere/loom-champion.md"
ln -s "$WORKDIR/elsewhere" "$REPO/.claude/agents"
run
if [[ "$(cat "$WORKDIR/elsewhere/loom-champion.md")" == "mine" && -L "$REPO/.claude/agents" && "$OUT" == *"skipped"*"agents"* ]]; then
    pass "symlink target untouched and the skip reported"
else fail "rc=$RC out=$OUT"; fi

echo "Case 3: hooks/tests is synced when present, reported when absent"
make_fixture
run
if [[ "$OUT" == *"un-synced drift"*"test-hook-wiring.sh"*"test-roll-pause.sh"* && ! -e "$REPO/.loom/hooks/tests" ]]; then
    pass "absent directory: files named, nothing written"
else fail "rc=$RC out=$OUT"; fi
make_fixture
mkdir -p "$REPO/.loom/hooks/tests"; printf 'stale\n' > "$REPO/.loom/hooks/tests/test-hook-wiring.sh"
run
if [[ "$(sed -n 2p "$REPO/.loom/hooks/tests/test-hook-wiring.sh")" == "echo v2" \
      && -x "$REPO/.loom/hooks/tests/test-roll-pause.sh" && "$OUT" != *"un-synced drift"* ]]; then
    pass "present directory: stale test updated, missing one created executable"
else fail "rc=$RC out=$OUT"; fi

echo "Case 4: resync wires missing Loom hooks additively (#13787)"
make_fixture
run
cmds() { jq -r '.hooks.PreToolUse[] | select(.matcher=="Bash") | .hooks[].command' "$REPO/.claude/settings.json"; }
if [[ "$(cmds | sed -n 1p)" == *".claude/skills/repo/hooks/guard-destructive.sh"* \
      && "$(cmds | sed -n 2p)" == *".loom/hooks/guard-destructive.sh"* && "$(cmds | wc -l)" -eq 2 ]]; then
    pass "Repo Skills guard kept first, Loom guard appended under Bash"
else fail "rc=$RC cmds=$(cmds) out=$OUT"; fi
if jq -e '.hooks.PreToolUse[] | select(.matcher=="*") | .hooks[].command | contains(".loom/hooks/roll-pause.sh")' \
      "$REPO/.claude/settings.json" >/dev/null; then pass "roll-pause.sh wired too"
else fail "roll-pause.sh not wired"; fi
if [[ $RC -eq 0 ]]; then pass "exit status 0"; else fail "rc=$RC"; fi
after="$(cat "$REPO/.claude/settings.json")"
run
if [[ "$(cat "$REPO/.claude/settings.json")" == "$after" && "$OUT" != *"not wired"* ]]; then
    pass "second resync is a no-op"
else fail "out=$OUT"; fi

echo "Case 5: --dry-run reports the Repo-Skills-only repo and writes nothing"
make_fixture
before="$(cat "$REPO/.claude/settings.json")"
OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" --dry-run 2>&1)"; RC=$?
if [[ "$OUT" == *"not wired"*"PreToolUse [Bash] guard-destructive.sh"* && "$(cat "$REPO/.claude/settings.json")" == "$before" ]]; then
    pass "guard named as installed-but-not-wired; file untouched"
else fail "out=$OUT"; fi

echo "Case 6: invalid-JSON and pinned settings.json are left untouched"
make_fixture
printf 'not json\n' > "$REPO/.claude/settings.json"
run
if [[ "$(cat "$REPO/.claude/settings.json")" == "not json" ]]; then pass "non-JSON file untouched"
else fail "out=$OUT"; fi
make_fixture
before="$(cat "$REPO/.claude/settings.json")"
printf '.claude/settings.json\n' > "$REPO/.loom/resync-ignore"
run
if [[ "$(cat "$REPO/.claude/settings.json")" == "$before" && "$OUT" != *"not wired"* ]]; then
    pass "a pinned settings.json is neither wired nor reported on"
else fail "out=$OUT"; fi

echo "Case 7: resync creates and idempotently merges .agents/hooks.json (#17277)"
make_fixture
printf '#!/usr/bin/env bash\n' > "$REPO/defaults/hooks/guard-agy-bridge.sh"
printf '#!/usr/bin/env bash\n' > "$REPO/.loom/hooks/guard-agy-bridge.sh"
chmod +x "$REPO/defaults/hooks/guard-agy-bridge.sh" "$REPO/.loom/hooks/guard-agy-bridge.sh"
run
if [[ -f "$REPO/.agents/hooks.json" ]] \
      && jq -e '.["loom-guards"].PreToolUse[0].matcher == "*" and .["loom-guards"].PreToolUse[0].hooks[0].command == "../.loom/hooks/guard-agy-bridge.sh" and .["loom-guards"].Stop[0].command == "../.loom/hooks/guard-agy-bridge.sh"' \
         "$REPO/.agents/hooks.json" >/dev/null 2>&1; then
    pass "fresh .agents/hooks.json created with loom-guards"
else fail "rc=$RC out=$OUT hooks=$(cat "$REPO/.agents/hooks.json" 2>/dev/null || true)"; fi
snap="$(cat "$REPO/.agents/hooks.json")"
run
if [[ "$(cat "$REPO/.agents/hooks.json")" == "$snap" && "$OUT" != *".agents/hooks.json"* ]]; then
    pass "repeat resync leaves .agents/hooks.json untouched"
else fail "out=$OUT"; fi

echo "Case 8: resync merges loom-guards into existing .agents/hooks.json preserving sibling keys"
make_fixture
printf '#!/usr/bin/env bash\n' > "$REPO/defaults/hooks/guard-agy-bridge.sh"
printf '#!/usr/bin/env bash\n' > "$REPO/.loom/hooks/guard-agy-bridge.sh"
chmod +x "$REPO/defaults/hooks/guard-agy-bridge.sh" "$REPO/.loom/hooks/guard-agy-bridge.sh"
mkdir -p "$REPO/.agents"
cat > "$REPO/.agents/hooks.json" <<'JSON'
{
  "repo-skills-handoff": {
    "Stop": [{"type": "command", "command": "./handoff.sh"}]
  }
}
JSON
run
if jq -e '.["repo-skills-handoff"].Stop[0].command == "./handoff.sh" and .["loom-guards"].PreToolUse[0].hooks[0].command == "../.loom/hooks/guard-agy-bridge.sh"' \
      "$REPO/.agents/hooks.json" >/dev/null 2>&1; then
    pass "sibling key repo-skills-handoff preserved alongside loom-guards"
else fail "hooks=$(cat "$REPO/.agents/hooks.json") out=$OUT"; fi

echo "Case 9: --dry-run previews .agents/hooks.json without writing and reports drift; invalid JSON, pinned, symlinked, and gitignored left untouched"
make_fixture
printf '#!/usr/bin/env bash\n' > "$REPO/defaults/hooks/guard-agy-bridge.sh"
printf '#!/usr/bin/env bash\n' > "$REPO/.loom/hooks/guard-agy-bridge.sh"
chmod +x "$REPO/defaults/hooks/guard-agy-bridge.sh" "$REPO/.loom/hooks/guard-agy-bridge.sh"
run
rm -f "$REPO/.agents/hooks.json"
git -C "$REPO" add -A >/dev/null 2>&1
git -C "$REPO" commit -qm "chore: sync everything except .agents/hooks.json" >/dev/null 2>&1
OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 2 && "$OUT" == *"would create .agents/hooks.json"* && "$OUT" != *"already in sync"* && ! -e "$REPO/.agents/hooks.json" ]]; then
    pass "--dry-run reports pending .agents/hooks.json creation as drift (exit 2) without writing"
else fail "rc=$RC out=$OUT"; fi

mkdir -p "$REPO/.agents"
cat > "$REPO/.agents/hooks.json" <<'JSON'
{
  "repo-skills-handoff": {
    "Stop": [{"type": "command", "command": "./handoff.sh"}]
  }
}
JSON
snap="$(cat "$REPO/.agents/hooks.json")"
OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 2 && "$OUT" == *"would update .agents/hooks.json"* && "$OUT" != *"already in sync"* && "$(cat "$REPO/.agents/hooks.json")" == "$snap" ]]; then
    pass "--dry-run reports pending sibling merge as drift (exit 2) without writing"
else fail "rc=$RC out=$OUT"; fi

rm -f "$REPO/.agents/hooks.json" "$REPO/.loom/hooks/guard-agy-bridge.sh"
OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 2 && "$OUT" == *"would create .agents/hooks.json"* && ! -e "$REPO/.agents/hooks.json" ]]; then
    pass "--dry-run previews .agents/hooks.json even when guard-agy-bridge.sh is not yet installed"
else fail "rc=$RC out=$OUT"; fi

# (#17592) The same tree with the source bridge UNTRACKED: the hooks walk
# never installs it, so the preview must not promise a registration that
# apply cannot make.
git -C "$REPO" rm -q --cached -- defaults/hooks/guard-agy-bridge.sh
git -C "$REPO" commit -qm "chore: stop tracking the bridge source" >/dev/null 2>&1
OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$OUT" != *".agents/hooks.json"* && "$OUT" != *"guard-agy-bridge.sh"* ]]; then
    pass "--dry-run with an untracked bridge source previews no .agents/hooks.json (exit 0)"
else fail "untracked bridge previewed: rc=$RC out=$OUT"; fi
run
if [[ ! -e "$REPO/.agents/hooks.json" && ! -e "$REPO/.loom/hooks/guard-agy-bridge.sh" ]]; then
    pass "apply agrees with the dry run: an untracked bridge installs neither file"
else fail "apply installed an untracked bridge: out=$OUT"; fi
git -C "$REPO" add -- defaults/hooks/guard-agy-bridge.sh
git -C "$REPO" commit -qm "chore: track the bridge source again" >/dev/null 2>&1

# No installed .loom/hooks/: the hooks walk installs nothing, so the preview
# must not claim drift that no apply can clear.
mv "$REPO/.loom/hooks" "$WORKDIR/hooks-stash"
OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$OUT" != *".agents/hooks.json"* ]]; then
    pass "--dry-run without .loom/hooks/ reports no .agents/hooks.json drift (exit 0)"
else fail "rc=$RC out=$OUT"; fi
run
OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" --dry-run 2>&1)"; RC=$?
if [[ ! -e "$REPO/.agents/hooks.json" && $RC -eq 0 ]]; then
    pass "apply agrees with the dry run: no .agents/hooks.json, still exit 0"
else fail "rc=$RC out=$OUT"; fi
mv "$WORKDIR/hooks-stash" "$REPO/.loom/hooks"

printf '#!/usr/bin/env bash\n' > "$REPO/.loom/hooks/guard-agy-bridge.sh"
chmod +x "$REPO/.loom/hooks/guard-agy-bridge.sh"
mkdir -p "$REPO/.agents"
printf '{broken\n' > "$REPO/.agents/hooks.json"
run
if [[ "$(cat "$REPO/.agents/hooks.json")" == "{broken" ]]; then
    pass "invalid JSON .agents/hooks.json untouched"
else fail "out=$OUT"; fi

rm -f "$REPO/.agents/hooks.json"
printf '.agents/hooks.json\n' > "$REPO/.loom/resync-ignore"
run
if [[ ! -e "$REPO/.agents/hooks.json" ]]; then
    pass "pinned .agents/hooks.json not created"
else fail "out=$OUT"; fi

rm -rf "$REPO/.agents" "$REPO/.loom/resync-ignore"
mkdir -p "$WORKDIR/linked-agents"
ln -s "$WORKDIR/linked-agents" "$REPO/.agents"
run
if [[ ! -e "$WORKDIR/linked-agents/hooks.json" ]]; then
    pass "symlinked .agents not written through"
else fail "out=$OUT"; fi

rm -rf "$REPO/.agents"
printf '.agents/hooks.json\n' > "$REPO/.gitignore"
OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" --dry-run 2>&1)"; RC=$?
if [[ $RC -eq 0 && "$OUT" == *"already in sync"* && "$OUT" != *".agents/hooks.json"* ]]; then
    pass "--dry-run leaves gitignored .agents/hooks.json untouched and reports already in sync"
else fail "rc=$RC out=$OUT"; fi
run
if [[ ! -e "$REPO/.agents/hooks.json" ]]; then
    pass "gitignored .agents/hooks.json not created"
else fail "out=$OUT"; fi

# In-repo directory link for .loom/hooks: the walk installs through it, so the
# dry run must preview the same registration apply makes.
rm -rf "$REPO/.agents" "$REPO/.gitignore" "$REPO/.loom/resync-ignore"
mkdir -p "$REPO/vendor"
mv "$REPO/.loom/hooks" "$REPO/vendor/hooks"
ln -s ../vendor/hooks "$REPO/.loom/hooks"
rm -f "$REPO/vendor/hooks/guard-agy-bridge.sh"
OUT="$(cd "$REPO" && LOOM_DAEMON_BIN="$FAKE" bash "$RESYNC" --dry-run 2>&1)"; RC=$?
if [[ "$OUT" == *"would create .agents/hooks.json"* ]]; then
    pass "--dry-run previews registration through an in-repo .loom/hooks link"
else fail "rc=$RC out=$OUT"; fi
rm -f "$REPO/.loom/hooks"
mv "$REPO/vendor/hooks" "$REPO/.loom/hooks"

# A failed write must not be counted as a successful registration.
if [[ $(id -u) -ne 0 ]]; then
    printf '#!/usr/bin/env bash\n' > "$REPO/.loom/hooks/guard-agy-bridge.sh"
    mkdir -p "$REPO/.agents"
    printf '{"sibling": {}}\n' > "$REPO/.agents/hooks.json"
    chmod 0444 "$REPO/.agents/hooks.json"
    run
    if [[ $RC -ne 0 && "$OUT" != *"updated .agents/hooks.json"* ]] \
        && ! ls "$REPO/.agents"/.hooks.json.* >/dev/null 2>&1; then
        pass "failed hooks.json write is reported as a failure, not an update"
    else fail "rc=$RC out=$OUT"; fi
    chmod 0644 "$REPO/.agents/hooks.json"

    rm -f "$REPO/.agents/hooks.json"
    chmod 0555 "$REPO/.agents"
    run
    chmod 0755 "$REPO/.agents"
    if [[ $RC -eq 1 && "$OUT" == *"PARTIAL REFRESH: 1 file(s)"* && ! -e "$REPO/.agents/hooks.json" ]]; then
        pass "an unwritable hooks directory reports a partial refresh"
    else fail "rc=$RC out=$OUT"; fi
fi

# Fail only the final hook-file rename, after the new JSON was generated.
mkdir -p "$WORKDIR/bin"
cat > "$WORKDIR/bin/mv" <<'SH'
#!/usr/bin/env bash
if [[ "${!#}" == */.agents/hooks.json ]]; then exit 1; fi
exec "$REAL_MV" "$@"
SH
chmod +x "$WORKDIR/bin/mv"
rm -f "$REPO/.agents/hooks.json"
printf '#!/usr/bin/env bash\n' > "$REPO/.loom/hooks/guard-agy-bridge.sh"
REAL_MV="$(command -v mv)" PATH="$WORKDIR/bin:$PATH" run
if [[ $RC -eq 1 && "$OUT" == *"PARTIAL REFRESH: 1 file(s)"* && "$OUT" != *"created   .agents/hooks.json"* \
      && ! -e "$REPO/.agents/hooks.json" && -f "$REPO/.loom/.resync-in-progress" ]] \
      && ! compgen -G "$REPO/.agents/.hooks.json.*" >/dev/null; then
    pass "failed hook-file rename keeps the partial-refresh marker and cleans up its temp file"
else fail "rc=$RC out=$OUT"; fi

run
if [[ $RC -eq 0 && ! -e "$REPO/.loom/.resync-in-progress" ]] \
      && jq -e 'has("loom-guards")' "$REPO/.agents/hooks.json" >/dev/null; then
    pass "retry installs the hook bundle and clears the partial-refresh marker"
else fail "rc=$RC out=$OUT"; fi

echo
echo "Ran $TESTS_RUN checks, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]]
