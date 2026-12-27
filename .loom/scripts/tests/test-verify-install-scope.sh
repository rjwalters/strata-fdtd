#!/usr/bin/env bash
# test-verify-install-scope.sh - Regression tests for verify-install.sh manifest
# scoping (issue #3600, Part B of #3597).
#
# verify-install.sh previously built its checksum manifest from a hard-coded
# directory walk and hashed CLAUDE.md whole-file. In a multi-tool consumer repo
# (Loom + a sibling installer such as Anvil + Repo Skills) that produced false
# DRIFT:
#
#   1. `find .claude/agents -name '*.md'` captured sibling agent shims Loom
#      never shipped (e.g. anvil-*.md).
#   2. A whole-file CLAUDE.md hash flagged drift whenever a sibling installer
#      edited CLAUDE.md *outside* Loom's <!-- BEGIN/END LOOM ORCHESTRATION -->
#      marker block.
#
# The fix derives the tracked-file set from .loom/install-metadata.json
# "installed_files" (Loom's ownership boundary) and hashes CLAUDE.md over its
# Loom marker region only. It also bumps the manifest schema to v2, so a stale
# v1 manifest reports "schema outdated" instead of false drift.
#
# Test strategy: seed a temp git repo with a hand-written install-metadata.json,
# a CLAUDE.md with a Loom block plus sibling sections, a Loom agent, and a
# sibling agent shim, then invoke the real script from the source checkout and
# assert on the generated manifest and verify exit codes.
#
# Unlike most install-tree tests (test-install-lock.sh, test-install-*-safety
# etc.), verify-install.sh is a *shipped* script (scripts/* -> .loom/scripts/*
# per scripts/install/manifest.sh) — the property this suite asserts matters
# most in a consumer repo, where verify-install.sh actually runs. This test
# therefore resolves its subject the way each layout actually lays it out:
# `.loom/scripts/verify-install.sh` first (installed consumer repos, and
# Loom's own dogfooded checkout), falling back to
# `defaults/scripts/verify-install.sh` (a bare source checkout with no
# .loom/scripts/ symlink/copy yet). See issue #6194.
#
# Usage:
#   bash .loom/scripts/tests/test-verify-install-scope.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [[ -f "$REPO_ROOT/.loom/scripts/verify-install.sh" ]]; then
    VERIFY_SCRIPT="$REPO_ROOT/.loom/scripts/verify-install.sh"
else
    VERIFY_SCRIPT="$REPO_ROOT/defaults/scripts/verify-install.sh"
fi

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

assert_eq() {
    local expected="$1" actual="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$expected" == "$actual" ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (expected '$expected', got '$actual')"
    fi
}

assert_not_contains() {
    local haystack="$1" needle="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" != *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (found unexpected '$needle')"
    fi
}

assert_contains() {
    local haystack="$1" needle="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" == *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg (missing '$needle')"
        echo "$haystack" | sed 's/^/      /'
    fi
}

if [[ ! -f "$VERIFY_SCRIPT" ]]; then
    echo "ERROR: $VERIFY_SCRIPT not found" >&2
    exit 1
fi
if ! command -v jq &>/dev/null; then
    echo "SKIP: jq not available (required by verify-install.sh verify mode)" >&2
    exit 0
fi

allocate_fixture() {
    local template="${TMPDIR:-/tmp}/$1.XXXXXX" dir
    if ! dir=$(mktemp -d "$template") || [[ ! -d "$dir" || ! -w "$dir" || ! -x "$dir" ]]; then
        printf 'ERROR: could not allocate fixture directory (%s)\n' "$template" >&2
        return 1
    fi
    printf '%s\n' "$dir"
}

# Seed a temp git repo with a Loom install. Args set which optional bits exist.
# Writes CLAUDE.md with a Loom marker block flanked by sibling sections, one
# Loom agent, one sibling agent shim, settings.json, a user-edited config.json,
# and an install-metadata.json listing only Loom-owned paths.
seed_repo() {
    local tmp
    tmp=$(allocate_fixture loom-vscope) || return 1
    (
        cd "$tmp" || exit 1
        git init -q .
        git config user.email "test@example.com"
        git config user.name "Test"
        mkdir -p .loom .claude/agents

        cat > CLAUDE.md <<'EOF'
# Consumer Project

Sibling intro section owned by another tool.

<!-- BEGIN LOOM ORCHESTRATION -->
## Loom
Loom-managed content lives here.
<!-- END LOOM ORCHESTRATION -->

## Sibling Tail Section
More sibling-owned content.
EOF

        echo "loom builder agent" > .claude/agents/loom-builder.md
        echo "anvil sibling shim" > .claude/agents/anvil-foo.md
        printf '{"schema":"loom"}\n' > .claude/settings.json
        printf '{"nextAgentNumber":9,"user":"edited"}\n' > .loom/config.json

        # install-metadata.json lists only Loom-owned paths; anvil-foo.md is
        # deliberately absent (a sibling installer, not Loom, shipped it).
        cat > .loom/install-metadata.json <<'EOF'
{
  "loom_version": "0.10.9",
  "loom_commit": "deadbee",
  "installed_files": [".claude/agents/loom-builder.md",".claude/settings.json","CLAUDE.md",".loom/config.json"]
}
EOF
    ) || return 1
    echo "$tmp"
}

# ---------------------------------------------------------------------------
# Case 1: sibling agent shim never enters the manifest.
# ---------------------------------------------------------------------------
echo "Case 1: sibling agent shim excluded from manifest"
REPO=$(seed_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
MANIFEST=$(cat "$REPO/.loom/manifest.json")
assert_not_contains "$MANIFEST" "anvil-foo.md" "Case 1: anvil-foo.md absent from .loom/manifest.json"
assert_contains "$MANIFEST" "loom-builder.md" "Case 1: Loom agent present in manifest"
assert_contains "$MANIFEST" '"version": 2' "Case 1: manifest schema is v2"
# User-mutable config.json must not be tracked (false-drift guard).
assert_not_contains "$MANIFEST" '".loom/config.json"' "Case 1: user config.json not tracked"
rm -rf "$REPO"
echo ""

# ---------------------------------------------------------------------------
# Case 2: sibling CLAUDE.md edit outside markers is clean; inside is drift.
# ---------------------------------------------------------------------------
echo "Case 2: CLAUDE.md region-scoped hashing"
REPO=$(seed_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )

# Edit OUTSIDE the Loom markers (both the intro and the tail sibling sections).
cat > "$REPO/CLAUDE.md" <<'EOF'
# Consumer Project

Sibling intro section HEAVILY rewritten by another tool.

<!-- BEGIN LOOM ORCHESTRATION -->
## Loom
Loom-managed content lives here.
<!-- END LOOM ORCHESTRATION -->

## Sibling Tail Section
Even more sibling-owned content appended later, plus a new paragraph.
EOF
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "0" "$?" "Case 2a: edit outside Loom markers -> verify exit 0"

# Edit INSIDE the Loom markers -> real drift.
cat > "$REPO/CLAUDE.md" <<'EOF'
# Consumer Project

Sibling intro.

<!-- BEGIN LOOM ORCHESTRATION -->
## Loom
Loom-managed content lives here — but TAMPERED inside the block.
<!-- END LOOM ORCHESTRATION -->

## Sibling Tail Section
tail.
EOF
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 2b: edit inside Loom markers -> verify exit 1 (drift)"

# Remove the Loom block entirely -> missing-markers drift.
printf '# Consumer Project\n\nNo Loom block remains.\n' > "$REPO/CLAUDE.md"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 2c: removed Loom markers -> verify exit 1 (drift)"
rm -rf "$REPO"
echo ""

# ---------------------------------------------------------------------------
# Case 3: a v1-schema manifest reports "schema outdated", not false drift.
# ---------------------------------------------------------------------------
echo "Case 3: outdated v1 manifest schema"
REPO=$(seed_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
# Downgrade the recorded schema version to 1 in place.
sed 's/"version": 2/"version": 1/' "$REPO/.loom/manifest.json" > "$REPO/.loom/manifest.json.tmp"
mv "$REPO/.loom/manifest.json.tmp" "$REPO/.loom/manifest.json"

HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
HUMAN_EXIT=$?
assert_eq "5" "$HUMAN_EXIT" "Case 3a: v1 manifest -> verify exit 5 (schema outdated, not 1)"
assert_contains "$HUMAN_OUT" "schema outdated" "Case 3b: human message says schema outdated"
assert_not_contains "$HUMAN_OUT" "DRIFT DETECTED" "Case 3c: no per-file drift reported for v1"

JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" "manifest_schema_outdated" "Case 3d: json error is manifest_schema_outdated"

# Auto (no-arg) mode self-heals a v1 manifest by regenerating it.
( cd "$REPO" && bash "$VERIFY_SCRIPT" >/dev/null 2>&1 )
assert_eq "0" "$?" "Case 3e: auto mode regenerates v1 manifest (exit 0)"
REGEN=$(cat "$REPO/.loom/manifest.json")
assert_contains "$REGEN" '"version": 2' "Case 3f: auto mode rewrote manifest to v2"
rm -rf "$REPO"
echo ""

# ---------------------------------------------------------------------------
# Case 4: no install-metadata.json -> warned legacy directory-walk fallback.
# ---------------------------------------------------------------------------
echo "Case 4: legacy fallback when metadata absent"
FBTMP=$(allocate_fixture loom-vscope-fb) || exit 1
(
    cd "$FBTMP" || exit 1
    git init -q .
    git config user.email "test@example.com"
    git config user.name "Test"
    mkdir -p .loom/roles .loom/scripts
    echo "builder role" > .loom/roles/builder.md
    echo "helper script" > .loom/scripts/helper.sh
    printf '# top\n\n<!-- BEGIN LOOM ORCHESTRATION -->\nloom\n<!-- END LOOM ORCHESTRATION -->\n' > CLAUDE.md
) || exit 1
FB_OUT=$( cd "$FBTMP" && bash "$VERIFY_SCRIPT" generate 2>&1 )
assert_contains "$FB_OUT" "falling back to legacy directory walk" "Case 4a: warns about fallback"
FB_COUNT=$(jq '.file_count' "$FBTMP/.loom/manifest.json" 2>/dev/null || echo 0)
TESTS_RUN=$((TESTS_RUN + 1))
if [[ "$FB_COUNT" -ge 2 ]]; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: Case 4b: fallback produced a non-empty manifest ($FB_COUNT files)"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: Case 4b: fallback manifest too small ($FB_COUNT files)"
fi
( cd "$FBTMP" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "0" "$?" "Case 4c: fallback verify is clean (exit 0)"
rm -rf "$FBTMP"
echo ""

# ---------------------------------------------------------------------------
# Case 5: marker-integrity check catches malformed marker structure that a
# hash-only comparison cannot -- specifically the "baked-in corruption" case,
# where `generate` runs against an ALREADY malformed CLAUDE.md, so the broken
# extraction is exactly what the manifest's hash records, and every later
# `verify` against the same still-malformed file would otherwise report a
# clean match (issue #6195).
# ---------------------------------------------------------------------------
echo "Case 5: marker-integrity check (issue #6195)"

# 5a: duplicated BEGIN/END pair, baked in at generate time.
REPO=$(seed_repo) || exit 1
cat > "$REPO/CLAUDE.md" <<'EOF'
# Consumer Project

Sibling intro section.

<!-- BEGIN LOOM ORCHESTRATION -->
## Loom
First (stray) copy of the block.
<!-- END LOOM ORCHESTRATION -->

Some content between the two copies.

<!-- BEGIN LOOM ORCHESTRATION -->
## Loom
Second, canonical copy of the block.
<!-- END LOOM ORCHESTRATION -->

## Sibling Tail Section
tail.
EOF
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 5a: duplicated marker pair baked in at generate -> verify exit 1 (was silently clean pre-#6195)"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" "duplicated marker" "Case 5a: human output names duplicated marker(s)"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"marker_integrity"' "Case 5a: json output carries a marker_integrity array"
assert_contains "$JSON_OUT" "duplicated marker" "Case 5a: json marker_integrity entry names the problem"
TESTS_RUN=$((TESTS_RUN + 1))
if echo "$JSON_OUT" | jq -e . >/dev/null 2>&1; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: Case 5a: json output is well-formed"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: Case 5a: json output is not valid JSON"
fi
rm -rf "$REPO"
echo ""

# 5b: BEGIN present with no matching END, baked in at generate time.
REPO=$(seed_repo) || exit 1
cat > "$REPO/CLAUDE.md" <<'EOF'
# Consumer Project

Sibling intro.

<!-- BEGIN LOOM ORCHESTRATION -->
## Loom
Block content with no closing marker -- a bad merge ate the END line.

## Sibling Tail Section
tail.
EOF
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 5b: missing END marker baked in at generate -> verify exit 1"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" "missing END marker" "Case 5b: human output names missing END marker"
rm -rf "$REPO"
echo ""

# 5c: well-formed markers still verify clean -- no false positive from the new check.
REPO=$(seed_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "0" "$?" "Case 5c: well-formed marker pair -> verify exit 0 (no false positive)"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"marker_integrity": []' "Case 5c: json marker_integrity array is empty when well-formed"
rm -rf "$REPO"
echo ""

# 5d: content edited OUTSIDE the markers is not reported as a marker-integrity
# problem -- the check must not police repo-authored content (AC #2).
REPO=$(seed_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
cat > "$REPO/CLAUDE.md" <<'EOF'
# Consumer Project

Sibling intro section HEAVILY rewritten by another tool.

<!-- BEGIN LOOM ORCHESTRATION -->
## Loom
Loom-managed content lives here.
<!-- END LOOM ORCHESTRATION -->

## Sibling Tail Section
Even more sibling-owned content, unrelated to marker structure.
EOF
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "0" "$?" "Case 5d: sibling edit outside markers -> verify exit 0 (markers untouched)"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"marker_integrity": []' "Case 5d: json marker_integrity array empty for sibling-only edit"
rm -rf "$REPO"
echo ""

# ---------------------------------------------------------------------------
# Case 6: an install-metadata entry for a Loom-shipped path with no file on
# disk fails `verify` (issue #15714).
#
# verify-install.sh derives its checksum file set from installed_files
# intersected with the files present, so an entry whose file is gone was
# skipped in silence: neither tracked nor reported. A consumer that resynced
# past a retirement (commands/loom/loom-iteration.md and loom-parent.md)
# kept both in installed_files and `verify` still said ALL FILES MATCH.
#
# Only Loom-shipped paths count (what resync re-copies): an install-once file
# the consumer deleted on purpose, and the runtime denylist, stay unflagged.
# ---------------------------------------------------------------------------
echo "Case 6: an installed_files entry with no file fails verify (#15714)"

seed_repo_shipped() {
    local tmp
    tmp=$(seed_repo) || return 1
    (
        cd "$tmp" || exit 1
        mkdir -p .loom/docs .loom/scripts .claude/commands/loom
        echo "shipped doc" > .loom/docs/kept.md
        echo "#!/usr/bin/env bash" > .loom/scripts/kept.sh
        echo "shipped command" > .claude/commands/loom/kept.md
    ) || return 1
    echo "$tmp"
}

# 6a: two Loom-shipped entries with no file -> exit 1, each path named.
REPO=$(seed_repo_shipped) || exit 1
cat > "$REPO/.loom/install-metadata.json" <<'EOF'
{
  "loom_version": "0.10.9",
  "loom_commit": "deadbee",
  "installed_files": [".claude/agents/loom-builder.md",".claude/settings.json","CLAUDE.md",".loom/config.json",".loom/docs/kept.md",".loom/scripts/kept.sh",".claude/commands/loom/kept.md",".claude/commands/loom/loom-iteration.md",".claude/commands/loom/loom-parent.md",".loom/docs/gone.md"]
}
EOF
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 6a: Loom-shipped entries with no file -> verify exit 1"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" ".claude/commands/loom/loom-iteration.md" "Case 6a: human output names the retired command entry"
assert_contains "$HUMAN_OUT" ".claude/commands/loom/loom-parent.md" "Case 6a: human output names the second retired command entry"
assert_contains "$HUMAN_OUT" ".loom/docs/gone.md" "Case 6a: human output names every such entry"
assert_contains "$HUMAN_OUT" "DRIFT DETECTED" "Case 6a: reported as drift"
assert_contains "$HUMAN_OUT" "resync-installed.sh" "Case 6a: names the remedy"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"status": "drift"' "Case 6a: json status is drift"
assert_contains "$JSON_OUT" '"uninstalled": [' "Case 6a: json output carries an uninstalled array"
TESTS_RUN=$((TESTS_RUN + 1))
UNINSTALLED_COUNT=$(echo "$JSON_OUT" | jq '(.uninstalled // []) | length' 2>/dev/null || echo "?")
if [[ "$UNINSTALLED_COUNT" == "3" ]]; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: Case 6a: json uninstalled lists exactly the three absent shipped entries"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: Case 6a: json uninstalled has $UNINSTALLED_COUNT entries, expected 3"
fi
TESTS_RUN=$((TESTS_RUN + 1))
if echo "$JSON_OUT" | jq -e . >/dev/null 2>&1; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: Case 6a: json output stays well-formed"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: Case 6a: json output is not valid JSON"
fi
rm -rf "$REPO"
echo ""

# 6b: install-once and runtime-denylist entries with no file are never flagged.
REPO=$(seed_repo_shipped) || exit 1
cat > "$REPO/.loom/install-metadata.json" <<'EOF'
{
  "loom_version": "0.10.9",
  "loom_commit": "deadbee",
  "installed_files": [".claude/agents/loom-builder.md",".claude/settings.json","CLAUDE.md",".loom/config.json",".loom/docs/kept.md",".loom/scripts/kept.sh",".claude/commands/loom/kept.md",".github/workflows/ci.yml",".codex/config.toml",".claude/README.md",".loom/daemon-state.json",".loom/worktrees/issue-1/.loom-managed"]
}
EOF
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "0" "$?" "Case 6b: absent install-once (.github/workflows, .codex, .claude/README.md) and runtime-denylist entries -> verify exit 0"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"uninstalled": []' "Case 6b: json uninstalled array is empty"
assert_not_contains "$JSON_OUT" "ci.yml" "Case 6b: an absent install-once workflow is not named"
rm -rf "$REPO"
echo ""

# 6c: verify-install.sh's Loom-shipped classifier covers every surface
# resync-installed.sh's prune classifies today (its pure-copy surfaces) plus
# .claude/commands/loom/ (#15714), and nothing else: resync restores a
# still-shipped file or drops an entry retired upstream for exactly these
# paths, which is what makes "entry, no file" a defect worth failing on.
RESYNC_SCRIPT="$REPO_ROOT/.loom/scripts/resync-installed.sh"
[[ -f "$RESYNC_SCRIPT" ]] || RESYNC_SCRIPT="$REPO_ROOT/defaults/scripts/resync-installed.sh"
if [[ -f "$RESYNC_SCRIPT" ]]; then
    eval "$(awk '/^is_loom_shipped_path\(\) \{/ { grab=1 } grab { print } grab && /^}/ { exit }' "$VERIFY_SCRIPT")"
    # The arm line of resync's classifier: one `|`-separated pattern per copy
    # surface, each turned into a sample path by replacing its `*` with `x`
    # (noglob: the arms are patterns, not filenames to expand against the cwd).
    SURFACE_ARMS="$(awk '/^_is_loom_pure_copy_surface_path\(\) \{/ { on=1; next } on && /case/ { getline; print; exit }' "$RESYNC_SCRIPT" | tr -d ' \t')"
    SURFACE_ARMS="${SURFACE_ARMS%)}"
    set -f
    for arm in ${SURFACE_ARMS//|/ }; do
        sample="${arm//\*/x}"
        assert_eq "0" "$(is_loom_shipped_path "$sample" && echo 0 || echo 1)" \
            "Case 6c: '$sample' (a resync copy surface) is Loom-shipped for verify"
    done
    set +f
    assert_eq "0" "$(is_loom_shipped_path .claude/commands/loom/x.md && echo 0 || echo 1)" \
        "Case 6c: .claude/commands/loom/* is Loom-shipped (the #15714 surface)"
    assert_eq "1" "$(is_loom_shipped_path .github/workflows/ci.yml && echo 0 || echo 1)" \
        "Case 6c: an install-once workflow is not Loom-shipped"
    assert_eq "1" "$(is_loom_shipped_path CLAUDE.md && echo 0 || echo 1)" \
        "Case 6c: the merge-target CLAUDE.md is not Loom-shipped"
    assert_eq "1" "$(is_loom_shipped_path .claude/settings.json && echo 0 || echo 1)" \
        "Case 6c: .claude/settings.json is not Loom-shipped"
else
    echo "  SKIP: Case 6c: resync-installed.sh not found beside verify-install.sh"
fi

# ---------------------------------------------------------------------------
# Case 7: linked installs (issue #16391). A managed directory delivered as a
# symlink is recorded in install-metadata.json "installed_links" rather than
# as files. generate must succeed on an EMPTY installed_files and write an
# optional "links" map; verify must require each link to be a symlink, point
# where it was recorded to point, and not dangle -- and copy-mode manifests
# must not gain a "links" key at all.
# ---------------------------------------------------------------------------
echo "Case 7: linked installs -- installed_links generate/verify (#16391)"

# seed_linked_repo — a linked consumer: .loom/docs and .loom/scripts are live
# symlinks into a host tree holding files Loom ships; installed_files is
# EMPTY; both links are recorded with their literal readlink targets. CLAUDE.md
# links to the symlinked DIRECTORY .loom/docs -- the shape resolve_link_target
# needs `find -L` for (find reports a symlink starting point as type l and
# descends into nothing without it). Prints the repo path.
seed_linked_repo() {
    local tmp host
    tmp=$(allocate_fixture loom-vlinked) || return 1
    host=$(allocate_fixture loom-vlinked-host) || { rmdir "$tmp"; return 1; }
    (
        cd "$tmp" || exit 1
        git init -q .
        git config user.email "test@example.com"
        git config user.name "Test"
        mkdir -p .loom "$host/docs" "$host/scripts"
        echo "shipped doc, delivered through the link" > "$host/docs/build-gate.md"
        echo "#!/usr/bin/env bash" > "$host/scripts/kept.sh"
        ln -s "$host/docs" .loom/docs
        ln -s "$host/scripts" .loom/scripts
        printf '# top\n\n<!-- BEGIN LOOM ORCHESTRATION -->\nsee [docs](.loom/docs)\n<!-- END LOOM ORCHESTRATION -->\n' > CLAUDE.md
        cat > .loom/install-metadata.json <<EOF
{
  "loom_version": "0.10.9",
  "loom_commit": "deadbee",
  "installed_files": [],
  "installed_links": [
    {"path": ".loom/docs", "target": "$host/docs"},
    {"path": ".loom/scripts", "target": "$host/scripts"}
  ]
}
EOF
    ) || return 1
    echo "$tmp"
}

# 7a: intact linked fixture. generate succeeds with zero files and records
# both links with their literal readlink targets; verify is clean in both
# modes; check-links resolves the symlinked directory target.
echo "Case 7a: intact linked fixture"
REPO=$(seed_linked_repo) || exit 1
HOST_DOCS=$(readlink "$REPO/.loom/docs")
GEN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" generate 2>&1 )
assert_eq "0" "$?" "Case 7a: generate succeeds on an EMPTY installed_files when links are recorded"
assert_not_contains "$GEN_OUT" "falling back to legacy directory walk" "Case 7a: no legacy-walk warning for a linked consumer"
MANIFEST=$(cat "$REPO/.loom/manifest.json")
assert_contains "$MANIFEST" '"file_count": 0' "Case 7a: manifest records zero files"
assert_contains "$MANIFEST" '"links": {' "Case 7a: manifest carries a links map"
assert_contains "$MANIFEST" '".loom/docs": {' "Case 7a: links map names the managed directory"
assert_contains "$MANIFEST" "\"target\": \"$HOST_DOCS\"" "Case 7a: links map records the literal readlink target"
TESTS_RUN=$((TESTS_RUN + 1))
if echo "$MANIFEST" | jq -e '.links | length == 2' >/dev/null 2>&1; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: Case 7a: manifest is well-formed JSON with exactly two links"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: Case 7a: manifest links map malformed (expected 2 entries)"
fi
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "0" "$?" "Case 7a: verify exit 0 on an intact linked fixture"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" "ALL FILES MATCH" "Case 7a: human output reports a clean linked install"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"status": "ok"' "Case 7a: json status ok"
assert_contains "$JSON_OUT" '"links": []' "Case 7a: json links array empty when every link is intact"
rm -rf "$REPO"

# 7b: a dangling link (the host version was retired) is drift.
echo "Case 7b: dangling managed link"
REPO=$(seed_linked_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
HOST_SCRIPTS=$(readlink "$REPO/.loom/scripts")
rm -rf "$HOST_SCRIPTS"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 7b: dangling link -> verify exit 1 (EXIT_DRIFT)"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" ".loom/scripts: dangling (target does not exist)" "Case 7b: human output names the dangling link"
assert_contains "$HUMAN_OUT" "DRIFT DETECTED" "Case 7b: reported as drift"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"status": "drift"' "Case 7b: json status is drift"
assert_eq "1" "$(echo "$JSON_OUT" | jq '(.links // []) | length' 2>/dev/null || echo '?')" "Case 7b: json links array lists exactly the broken link"
assert_eq ".loom/scripts" "$(echo "$JSON_OUT" | jq -r '.links[0].path' 2>/dev/null || echo '?')" "Case 7b: json links entry names the path"
assert_contains "$JSON_OUT" "dangling" "Case 7b: json links entry names the problem"
rm -rf "$REPO"

# 7c: a repointed link (now points somewhere else than recorded) is drift.
echo "Case 7c: repointed managed link"
REPO=$(seed_linked_repo) || exit 1
OTHER=$(allocate_fixture loom-vlinked-other) || exit 1
mkdir -p "$OTHER/docs"; echo "other" > "$OTHER/docs/x.md"
rm "$REPO/.loom/docs"; ln -s "$OTHER/docs" "$REPO/.loom/docs"
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 7c: repointed link -> verify exit 1 (EXIT_DRIFT)"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" ".loom/docs: repointed (readlink target differs)" "Case 7c: human output names the repointed link"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_eq "$OTHER/docs" "$(echo "$JSON_OUT" | jq -r '.links[] | select(.path == ".loom/docs") | .actual_target' 2>/dev/null || echo '?')" "Case 7c: json reports where it actually points now"
rm -rf "$REPO" "$OTHER"

# 7d: a deleted link is drift -- and still drift when only install-metadata.json
# remembers it (manifest not yet regenerated).
echo "Case 7d: missing managed link"
REPO=$(seed_linked_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
rm "$REPO/.loom/docs"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 7d: deleted link -> verify exit 1 (EXIT_DRIFT)"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" ".loom/docs: missing (no symlink on disk)" "Case 7d: human output names the missing link"
rm -rf "$REPO"

# 7e: a link replaced by a REAL directory is drift (the consumer silently fell
# back to copy mode under a linked manifest).
echo "Case 7e: managed link replaced by a real directory"
REPO=$(seed_linked_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
rm "$REPO/.loom/docs"; mkdir -p "$REPO/.loom/docs"; echo "local" > "$REPO/.loom/docs/x.md"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 7e: real directory where a link was recorded -> verify exit 1"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" ".loom/docs: replaced by a real path (no longer a symlink)" "Case 7e: human output says it is no longer a symlink"
rm -rf "$REPO"

# 7f: transition manifest -- an installed_files entry that sits beneath a
# now-symlinked directory is never hashed into this repo's manifest (that
# would read the host install's copy), and verify does not flag it.
echo "Case 7f: installed_files entry behind a managed link"
REPO=$(seed_linked_repo) || exit 1
HOST_DOCS=$(readlink "$REPO/.loom/docs")
cat > "$REPO/.loom/install-metadata.json" <<EOF
{
  "loom_version": "0.10.9",
  "loom_commit": "deadbee",
  "installed_files": [".loom/docs/build-gate.md","CLAUDE.md"],
  "installed_links": [{"path": ".loom/docs", "target": "$HOST_DOCS"}]
}
EOF
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
assert_eq "0" "$?" "Case 7f: generate succeeds on a transition manifest"
MANIFEST=$(cat "$REPO/.loom/manifest.json")
assert_not_contains "$MANIFEST" '".loom/docs/build-gate.md"' "Case 7f: a file behind the link is not hashed into the manifest"
assert_contains "$MANIFEST" '"CLAUDE.md"' "Case 7f: regular files beside the link are still tracked"
assert_contains "$MANIFEST" '"links": {' "Case 7f: the link is recorded"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "0" "$?" "Case 7f: verify exit 0 (entry behind the link is neither hashed nor reported uninstalled)"
rm -rf "$REPO"

# 7g: copy mode is unchanged -- no "links" key appears in a copy-mode manifest,
# and verify --json reports an empty links array.
echo "Case 7g: copy-mode manifest has no links key"
REPO=$(seed_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
assert_not_contains "$(cat "$REPO/.loom/manifest.json")" '"links"' "Case 7g: copy-mode .loom/manifest.json carries no links key"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"links": []' "Case 7g: verify --json reports an empty links array in copy mode"
rm -rf "$REPO"

# 7h: check-links -- with an installed .md file tracked beside the links. A
# directory target that is itself a live managed symlink resolves (the -L fix:
# without it `find` reports the symlink starting point and descends into
# nothing, so the link read as dangling), while a DANGLING symlinked
# directory target is still reported. The "1 file(s) checked" count guards
# against the check passing vacuously on an empty tracked set.
echo "Case 7h: check-links through a managed symlink"
REPO=$(seed_linked_repo) || exit 1
HOST_DOCS=$(readlink "$REPO/.loom/docs")
HOST_SCRIPTS=$(readlink "$REPO/.loom/scripts")
cat > "$REPO/.loom/install-metadata.json" <<EOF
{
  "loom_version": "0.10.9",
  "loom_commit": "deadbee",
  "installed_files": ["CLAUDE.md"],
  "installed_links": [
    {"path": ".loom/docs", "target": "$HOST_DOCS"},
    {"path": ".loom/scripts", "target": "$HOST_SCRIPTS"}
  ]
}
EOF
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
LINK_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" check-links 2>&1 )
assert_eq "0" "$?" "Case 7h: a live symlinked directory target resolves (needs find -L)"
assert_contains "$LINK_OUT" "1 file(s) checked" "Case 7h: the installed CLAUDE.md was actually checked (not a vacuous pass)"
HOST_SCRIPTS=$(readlink "$REPO/.loom/scripts")
rm -rf "$HOST_SCRIPTS"
printf '# top\n\n<!-- BEGIN LOOM ORCHESTRATION -->\nsee [docs](.loom/docs) and [gone](.loom/scripts)\n<!-- END LOOM ORCHESTRATION -->\n' > "$REPO/CLAUDE.md"
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
( cd "$REPO" && bash "$VERIFY_SCRIPT" check-links 2>&1 )
assert_eq "6" "$?" "Case 7h: a dangling symlinked directory target is still a dangling link (exit 6)"
LINK_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" check-links 2>&1 )
assert_contains "$LINK_OUT" "CLAUDE.md -> .loom/scripts" "Case 7h: names the dangling directory target"
assert_not_contains "$LINK_OUT" "CLAUDE.md -> .loom/docs" "Case 7h: the live symlinked directory target is not reported"
rm -rf "$REPO"

# 7i (#16677): replacing a managed directory link's target directory with a
# regular file at the same path passes `-e` (exists) but fails `-d` (not a
# directory); verify must report drift with exit 1.
echo "Case 7i: managed directory link target replaced by a regular file (#16677)"
REPO=$(seed_linked_repo) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
HOST_DOCS=$(readlink "$REPO/.loom/docs")
rm -rf "$HOST_DOCS"
printf 'regular file masquerading as docs dir\n' > "$HOST_DOCS"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 7i: regular file at managed dir link target -> verify exit 1 (EXIT_DRIFT)"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_eq "1" "$?" "Case 7i: verify --json exits 1 on regular-file target"
assert_eq "drift" "$(printf '%s' "$JSON_OUT" | jq -r '.status' 2>/dev/null || echo '?')" "Case 7i: verify --json status is drift"
assert_eq "1" "$(printf '%s' "$JSON_OUT" | jq '(.links // []) | length' 2>/dev/null || echo '?')" "Case 7i: json links lists exactly the drifted link"
assert_eq ".loom/docs" "$(printf '%s' "$JSON_OUT" | jq -r '.links[0].path' 2>/dev/null || echo '?')" "Case 7i: json links entry names .loom/docs"
assert_contains "$(printf '%s' "$JSON_OUT" | jq -r '.links[0].problem' 2>/dev/null || echo '')" "not a directory" "Case 7i: json links problem names non-directory target"
assert_eq "$HOST_DOCS" "$(printf '%s' "$JSON_OUT" | jq -r '.links[0].actual_target' 2>/dev/null || echo '?')" "Case 7i: json links records actual_target"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" ".loom/docs: not a directory" "Case 7i: human output reports non-directory target"
assert_contains "$HUMAN_OUT" "DRIFT DETECTED" "Case 7i: human output reports drift"
rm -rf "$REPO" "$HOST_DOCS" "$(dirname "$HOST_DOCS")"

# 7j (#16677): two valid links under a host path containing brackets (`Loom [stable]`).
# Structural metadata parsing must record both targets verbatim (never truncating
# on `]` inside the path) and verify clean — both with jq present and with the
# pure-awk structural fallback (no jq / no python3 on PATH).
echo "Case 7j: two valid links under Loom [stable] (#16677)"
REPO=$(allocate_fixture loom-vlinked-brackets) || exit 1
HOST_BASE=$(allocate_fixture loom-vlinked-brackets-host) || exit 1
HOST_STABLE="$HOST_BASE/Loom [stable]"
mkdir -p "$REPO/.loom" "$HOST_STABLE/docs" "$HOST_STABLE/roles"
( cd "$REPO" && git init -q . )
echo "doc" > "$HOST_STABLE/docs/guide.md"
echo "role" > "$HOST_STABLE/roles/builder.md"
ln -s "$HOST_STABLE/docs" "$REPO/.loom/docs"
ln -s "$HOST_STABLE/roles" "$REPO/.loom/roles"
jq -n --arg d "$HOST_STABLE/docs" --arg r "$HOST_STABLE/roles" '{
  loom_version: "0.20.78",
  loom_commit: "c3a2e87",
  installed_files: [],
  installed_links: [
    {path: ".loom/docs", target: $d},
    {path: ".loom/roles", target: $r}
  ]
}' > "$REPO/.loom/install-metadata.json"
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
assert_eq "0" "$?" "Case 7j: generate --quiet exits 0 under Loom [stable]"
assert_eq "2" "$(jq '.links | length' "$REPO/.loom/manifest.json" 2>/dev/null || echo '?')" "Case 7j: manifest records both links"
assert_eq "$HOST_STABLE/docs" "$(jq -r '.links[".loom/docs"].target' "$REPO/.loom/manifest.json" 2>/dev/null || echo '?')" "Case 7j: manifest records full docs target under Loom [stable]"
assert_eq "$HOST_STABLE/roles" "$(jq -r '.links[".loom/roles"].target' "$REPO/.loom/manifest.json" 2>/dev/null || echo '?')" "Case 7j: manifest records full roles target under Loom [stable]"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_eq "0" "$?" "Case 7j: verify --json exits 0 on intact Loom [stable] links"
assert_eq "ok" "$(printf '%s' "$JSON_OUT" | jq -r '.status' 2>/dev/null || echo '?')" "Case 7j: verify --json status is ok"
# Also exercise the pure-awk structural parser fallback (neither jq nor python3 on PATH).
# git stays on it: the root is resolved through lib/repo-root.sh, which asks git.
NOJQ_BIN=$(allocate_fixture loom-vlinked-nojq) || exit 1
for tool in bash sh awk cat date dirname git grep head mv printf rm sed sha256sum shasum sort tr wc mkdir find; do
    p=$(command -v "$tool" 2>/dev/null || true)
    [[ -n "$p" ]] && ln -s "$p" "$NOJQ_BIN/$tool"
done
rm -f "$REPO/.loom/manifest.json"
( cd "$REPO" && env PATH="$NOJQ_BIN" bash "$VERIFY_SCRIPT" generate --quiet )
assert_eq "0" "$?" "Case 7j (awk fallback): generate --quiet exits 0 without jq/python3"
assert_eq "2" "$(jq '.links | length' "$REPO/.loom/manifest.json" 2>/dev/null || echo '?')" "Case 7j (awk fallback): manifest records both links"
assert_eq "$HOST_STABLE/docs" "$(jq -r '.links[".loom/docs"].target' "$REPO/.loom/manifest.json" 2>/dev/null || echo '?')" "Case 7j (awk fallback): docs target preserved verbatim"
assert_eq "$HOST_STABLE/roles" "$(jq -r '.links[".loom/roles"].target' "$REPO/.loom/manifest.json" 2>/dev/null || echo '?')" "Case 7j (awk fallback): roles target preserved verbatim"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "0" "$?" "Case 7j (awk fallback): verify exits 0 against awk-generated manifest"
rm -rf "$REPO" "$HOST_BASE" "$NOJQ_BIN"

# 7k (#16677): quotes and pipes in link target paths must keep fields distinct
# and serialize valid JSON in verify --json (and preserve paths in human output).
echo "Case 7k: quotes and pipes in link target paths (#16677)"
REPO=$(allocate_fixture loom-vlinked-special) || exit 1
HOST_BASE=$(allocate_fixture loom-vlinked-special-host) || exit 1
ORIG_DIR="$HOST_BASE/orig|pipe \"quoted\"/docs"
ALT_DIR="$HOST_BASE/alt \"quoted\"|pipe/docs"
mkdir -p "$REPO/.loom" "$ORIG_DIR" "$ALT_DIR"
( cd "$REPO" && git init -q . )
echo "orig" > "$ORIG_DIR/a.md"
echo "alt" > "$ALT_DIR/a.md"
ln -s "$ORIG_DIR" "$REPO/.loom/docs"
jq -n --arg d "$ORIG_DIR" '{
  loom_version: "0.20.78",
  loom_commit: "c3a2e87",
  installed_files: [],
  installed_links: [
    {path: ".loom/docs", target: $d}
  ]
}' > "$REPO/.loom/install-metadata.json"
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
assert_eq "0" "$?" "Case 7k: generate --quiet exits 0 with quotes and pipes in recorded target"
assert_eq "$ORIG_DIR" "$(jq -r '.links[".loom/docs"].target' "$REPO/.loom/manifest.json" 2>/dev/null || echo '?')" "Case 7k: manifest preserves quotes and pipes in recorded target"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "0" "$?" "Case 7k: intact link with quotes and pipes verifies clean (exit 0)"
# Now repoint to another directory containing both a double quote and a pipe.
rm "$REPO/.loom/docs"
ln -s "$ALT_DIR" "$REPO/.loom/docs"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_eq "1" "$?" "Case 7k: repointed link with quotes and pipes -> verify --json exit 1"
TESTS_RUN=$((TESTS_RUN + 1))
if printf '%s' "$JSON_OUT" | jq -e . >/dev/null 2>&1; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: Case 7k: verify --json output is valid JSON"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: Case 7k: verify --json output is not valid JSON ($JSON_OUT)"
fi
assert_eq "drift" "$(printf '%s' "$JSON_OUT" | jq -r '.status' 2>/dev/null || echo '?')" "Case 7k: json status is drift"
assert_eq ".loom/docs" "$(printf '%s' "$JSON_OUT" | jq -r '.links[0].path' 2>/dev/null || echo '?')" "Case 7k: json links path is .loom/docs"
assert_eq "$ORIG_DIR" "$(printf '%s' "$JSON_OUT" | jq -r '.links[0].expected_target' 2>/dev/null || echo '?')" "Case 7k: json expected_target preserves quotes and pipes"
assert_eq "$ALT_DIR" "$(printf '%s' "$JSON_OUT" | jq -r '.links[0].actual_target' 2>/dev/null || echo '?')" "Case 7k: json actual_target preserves quotes and pipes"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" "$ORIG_DIR" "Case 7k: human output preserves recorded target with quotes and pipes"
assert_contains "$HUMAN_OUT" "$ALT_DIR" "Case 7k: human output preserves actual target with quotes and pipes"
rm -rf "$REPO" "$HOST_BASE"
echo ""

# ---------------------------------------------------------------------------
# Case 8: a repository-owned directory link is not a managed link (issue
# #16726). A copy-mode consumer may keep its commands under .agents/commands
# and point .claude/commands there with a relative symlink. Loom linked
# nothing in that install -- install-metadata.json lists the files and
# records no installed_links -- so those files must stay checksum- and
# presence-checked like any other. Both checks instead asked the filesystem
# whether SOME ancestor was a symlink, which exempted them: generate wrote a
# manifest without the command, and verify said ok after it was edited or
# deleted.
#
# 8d removes the command BEFORE generate: with no stored checksum only the
# installed-but-absent check (#15714) can report it, so that check is
# exercised on its own instead of being masked by the manifest's file list.
# ---------------------------------------------------------------------------
echo "Case 8: repository-owned directory link keeps checksum and missing-file detection (#16726)"

# seed_repo_owned_link -- a copy-mode consumer whose .claude/commands is a
# relative symlink to its own .agents/commands. installed_files lists a
# command beneath it; no installed_links is recorded. Prints the repo path.
seed_repo_owned_link() {
    local tmp
    tmp=$(seed_repo) || return 1
    (
        cd "$tmp" || exit 1
        mkdir -p .agents/commands/loom
        echo "shipped command" > .agents/commands/loom/example.md
        ln -s ../.agents/commands .claude/commands
        cat > .loom/install-metadata.json <<'EOF'
{
  "loom_version": "0.10.9",
  "loom_commit": "deadbee",
  "installed_files": [".claude/commands/loom/example.md",".claude/settings.json","CLAUDE.md"]
}
EOF
    ) || return 1
    echo "$tmp"
}

# 8a: a fresh manifest includes the command, and the untampered install
# verifies clean -- hashing through the repository-owned link is stable, not
# a false positive.
echo "Case 8a: fresh manifest tracks the command under the repository-owned link"
REPO=$(seed_repo_owned_link) || exit 1
assert_eq "../.agents/commands" "$(readlink "$REPO/.claude/commands" 2>/dev/null || echo '?')" "Case 8a: fixture premise -- .claude/commands is the relative symlink ../.agents/commands"
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
assert_eq "0" "$?" "Case 8a: generate succeeds"
MANIFEST=$(cat "$REPO/.loom/manifest.json")
assert_contains "$MANIFEST" '".claude/commands/loom/example.md"' "Case 8a: the command under the repository-owned link is in the manifest"
TESTS_RUN=$((TESTS_RUN + 1))
if echo "$MANIFEST" | jq -e '.file_count == 3 and (.files | has(".claude/commands/loom/example.md")) and (has("links") | not)' >/dev/null 2>&1; then
    TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: Case 8a: manifest tracks exactly the three listed files and no links"
else
    TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: Case 8a: manifest must track exactly the three listed files and no links"
fi
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"status": "ok"' "Case 8a: untampered install verifies clean (no false positive)"
rm -rf "$REPO"
echo ""

# 8b: an edited command is drift, reported as modified.
echo "Case 8b: edited command under the repository-owned link"
REPO=$(seed_repo_owned_link) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
echo "shipped command, EDITED after install" > "$REPO/.claude/commands/loom/example.md"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 8b: edited command -> verify exit 1 (was silently ok pre-#16726)"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" "DRIFT DETECTED" "Case 8b: reported as drift"
assert_contains "$HUMAN_OUT" ".claude/commands/loom/example.md" "Case 8b: human output names the command"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"status": "drift"' "Case 8b: json status is drift"
assert_eq ".claude/commands/loom/example.md" "$(echo "$JSON_OUT" | jq -r '.modified[0].path' 2>/dev/null || echo '?')" "Case 8b: json modified entry names the command"
assert_eq "[[],[],[]]" "$(echo "$JSON_OUT" | jq -c '[.missing, .uninstalled, .links]' 2>/dev/null || echo '?')" "Case 8b: no other category reports drift"
rm -rf "$REPO"
echo ""

# 8c: a deleted command is drift, reported as missing.
echo "Case 8c: deleted command under the repository-owned link"
REPO=$(seed_repo_owned_link) || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
rm "$REPO/.claude/commands/loom/example.md"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 8c: deleted command -> verify exit 1 (was silently ok pre-#16726)"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" "DRIFT DETECTED" "Case 8c: reported as drift"
assert_contains "$HUMAN_OUT" ".claude/commands/loom/example.md" "Case 8c: human output names the command"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"status": "drift"' "Case 8c: json status is drift"
assert_eq ".claude/commands/loom/example.md" "$(echo "$JSON_OUT" | jq -r '.missing[0].path' 2>/dev/null || echo '?')" "Case 8c: json missing entry names the command"
# The manifest-independent #15714 check names an absent shipped path too.
assert_eq '[".claude/commands/loom/example.md"]' "$(echo "$JSON_OUT" | jq -c '[.uninstalled[].path]' 2>/dev/null || echo '?')" "Case 8c: the installed-but-absent check names the same command"
assert_eq "[[],[]]" "$(echo "$JSON_OUT" | jq -c '[.modified, .links]' 2>/dev/null || echo '?')" "Case 8c: nothing is modified and no managed link is reported"
rm -rf "$REPO"
echo ""

# 8d: the command is already gone when the manifest is generated, so no
# checksum exists to catch it -- only the installed-but-absent check can.
echo "Case 8d: command absent at generate time"
REPO=$(seed_repo_owned_link) || exit 1
rm "$REPO/.claude/commands/loom/example.md"
( cd "$REPO" && bash "$VERIFY_SCRIPT" generate --quiet )
assert_eq "0" "$?" "Case 8d: generate succeeds with the command already absent"
assert_not_contains "$(cat "$REPO/.loom/manifest.json")" '".claude/commands/loom/example.md"' "Case 8d: no checksum is stored for the absent command (nothing masks the ownership check)"
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --quiet )
assert_eq "1" "$?" "Case 8d: absent Loom-shipped command -> verify exit 1 (was silently ok pre-#16726)"
HUMAN_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify 2>&1 )
assert_contains "$HUMAN_OUT" "DRIFT DETECTED" "Case 8d: reported as drift"
assert_contains "$HUMAN_OUT" ".claude/commands/loom/example.md" "Case 8d: human output names the command"
assert_contains "$HUMAN_OUT" "resync-installed.sh" "Case 8d: names the remedy"
JSON_OUT=$( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json 2>&1 )
assert_contains "$JSON_OUT" '"status": "drift"' "Case 8d: json status is drift"
assert_eq ".claude/commands/loom/example.md" "$(echo "$JSON_OUT" | jq -r '.uninstalled[0].path' 2>/dev/null || echo '?')" "Case 8d: json uninstalled entry names the command"
assert_eq "[[],[],[]]" "$(echo "$JSON_OUT" | jq -c '[.modified, .missing, .links]' 2>/dev/null || echo '?')" "Case 8d: no other category reports drift"
rm -rf "$REPO"
echo ""

# 8e: the exemption predicate itself, judged on the metadata alone. The first
# assertion is the positive control, so a missing predicate cannot pass.
eval "$(awk '/^has_managed_link_ancestor\(\) \{/ { grab=1 } grab { print } grab && /^}/ { exit }' "$VERIFY_SCRIPT")"
# The recorded link paths live in the MANAGED_LINK_PATHS array (loaded NUL-safely
# by load_managed_links, #16677).
MANAGED_LINK_PATHS=(.loom/docs)
assert_eq "0" "$(has_managed_link_ancestor .loom/docs/build-gate.md && echo 0 || echo 1)" "Case 8e: a file beneath a recorded link is exempt"
assert_eq "1" "$(has_managed_link_ancestor .loom/docs && echo 0 || echo 1)" "Case 8e: the recorded link path itself is not a descendant"
assert_eq "1" "$(has_managed_link_ancestor .loom/docs-extra/x.md && echo 0 || echo 1)" "Case 8e: a sibling sharing the prefix (.loom/docs-extra) is not exempt"
MANAGED_LINK_PATHS=()
assert_eq "1" "$(has_managed_link_ancestor .claude/commands/loom/example.md && echo 0 || echo 1)" "Case 8e: no recorded links (copy mode) exempts nothing"
# shellcheck disable=SC2034  # read by has_managed_link_ancestor (eval'd above)
MANAGED_LINK_PATHS=(./.loom/docs/)
assert_eq "0" "$(has_managed_link_ancestor ./.loom/docs/build-gate.md && echo 0 || echo 1)" "Case 8e: ./ and trailing / are normalised on both sides"
echo ""

# ---------------------------------------------------------------------------
# Case 9: a findings array too large for one execve argument still reaches
# the JSON report (issue #16903). Linux caps a single argv string at 128 KiB
# (MAX_ARG_STRLEN, 32 x 4 KiB pages), and `verify --json` handed each array to
# jq as `--argjson`: a report past that cap died with "Argument list too
# long", exit 126 and nothing on stdout, so a caller lost the paths it needed.
# 192 missing paths of about 719 characters put the missing array past the cap.
# ---------------------------------------------------------------------------
echo "Case 9: large JSON drift report retains every missing path"
REPO=$(allocate_fixture loom-vlarge-report) || exit 1
mkdir -p "$REPO/.loom" || exit 1
( cd "$REPO" && git init -q . ) || exit 1
jq -n '{
    version: 2, file_count: 192,
    files: (reduce range(192) as $i ({};
        .[".loom/docs/" + ("directory/" * 78) + ($i | tostring) + ".md"] =
            {sha256: ("a" * 64), size: 3}))
}' >"$REPO/.loom/manifest.json" || exit 1
( cd "$REPO" && bash "$VERIFY_SCRIPT" verify --json ) >"$REPO/report.json" 2>"$REPO/stderr.txt"
assert_eq "1" "$?" "Case 9: large JSON report exits with drift (was 126)"
assert_not_contains "$(cat "$REPO/stderr.txt")" "Argument list too long" "Case 9: no argument-limit diagnostic on stderr"
MISSING_BYTES=$(jq '.missing' "$REPO/report.json" 2>/dev/null | wc -c | tr -d '[:space:]') || MISSING_BYTES=0
[[ "${MISSING_BYTES:-0}" -gt 131072 ]] && MISSING_SIZE="oversize" || MISSING_SIZE="undersize"
assert_eq "oversize" "$MISSING_SIZE" "Case 9: fixture premise -- the missing array alone exceeds the 128 KiB per-argument cap (${MISSING_BYTES:-0} bytes)"
jq -se --slurpfile manifest "$REPO/.loom/manifest.json" '
    length == 1 and (.[0] | .status == "drift" and .total_tracked == 192 and
    ([.missing[].path] | sort) == ($manifest[0].files | keys))
' "$REPO/report.json" >/dev/null
assert_eq "0" "$?" "Case 9: JSON report lists every missing manifest path"
rm -rf "$REPO"
echo ""

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo "==============================="
echo "Tests run:    $TESTS_RUN"
echo -e "Tests passed: ${GREEN}$TESTS_PASSED${NC}"
if [[ $TESTS_FAILED -gt 0 ]]; then
    echo -e "Tests failed: ${RED}$TESTS_FAILED${NC}"
    exit 1
fi
echo "All tests passed."
exit 0
