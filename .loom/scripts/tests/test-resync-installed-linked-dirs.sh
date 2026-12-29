#!/usr/bin/env bash
# test-resync-installed-linked-dirs.sh - resync-installed.sh never writes
# through a symlinked managed directory (linked install mode, #16390)
#
# Split out as its own file rather than grown into test-resync-installed.sh —
# same pattern as test-resync-installed-dogfood-symlink.sh (whose subject is
# the per-FILE dogfood links inside a real `.loom/docs/`, untouched here).
#
# What regressed (#16390): a linked consumer commits a managed directory
# (`.loom/{hooks,scripts,roles,docs,runtimes,bin}`, `.claude/commands/loom`,
# `.claude/agents`, `.agents/skills`) as a symlink into a shared, immutable
# host install tree. Every writer in resync-installed.sh followed it:
# sync_one() checked `-L` on the leaf FILE only and then ran mktemp + mv
# straight into the link target, the hooks walk `rm -f`'d through it, and
# remove_retired_files() / retire_agent_skills() unlinked inside it — so one
# consumer's resync mutated the host install for every consumer sharing it.
#
# The fix is one guard, skip_linked_dir(), on every walk, plus a per-file
# ancestor check in sync_one() and remove_retired_files(). `[[ -L ]]` is
# lstat, so a dangling link is caught as well as a live one. What these cases
# pin:
#   (1) every managed dir linked to a READ-ONLY host tree: apply exits 0, each
#       dir is reported `skipped ... (linked -> ...)`, the tree is
#       byte-identical afterwards (no temp file, no overwrite, no deletion —
#       not even of a file the retired list names), and the links survive
#   (2) dangling links, both the `-d`-gated kind (`.loom/roles`,
#       `.claude/commands/loom`) and the unconditional kind (`.loom/runtimes`,
#       `.agents/skills`): reported as linked, still dangling, exit 0
#   (3) --dry-run reports the same skips and writes nothing
#   (4) a symlinked ANCESTOR (`.claude/commands`) and a linked `hooks/tests`
#   (5) a single skill directory linked under a real `.agents/skills` is left
#       alone — neither rewritten nor retired
#   (7) an IN-REPO symlinked ancestor (`.claude/commands -> ../.agents/commands`,
#       #11426) is resynced at its real path, not skipped
#   (6) copy mode is unchanged: a real directory holding a stale file is
#       still updated, and nothing is reported as linked
#
# Usage:
#   ./.loom/scripts/tests/test-resync-installed-linked-dirs.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPERS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPT="$HELPERS_DIR/resync-installed.sh"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/assert.sh"

# NOTE: the template deliberately avoids the substrings "linked" and "symlink".
# Every fixture path is echoed back in the script's own progress output, so a
# WORKDIR named after this test would make the "nothing is reported as linked"
# assertion below match its own temp directory and fail for no reason.
WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resync-lnkdir.XXXXXX")"
HOST="$WORKDIR/host"
# The host tree is made read-only by link_all(); put it back before rm -rf.
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { chmod -R u+w "$HOST" 2>/dev/null || true; rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT

export GIT_AUTHOR_NAME="test" GIT_AUTHOR_EMAIL="test@example.com"
export GIT_COMMITTER_NAME="test" GIT_COMMITTER_EMAIL="test@example.com"

# Hermetic: no real daemon on this host may be consulted.
FAKE="$WORKDIR/fake-loom-daemon"
printf '#!/usr/bin/env bash\nexit 0\n' > "$FAKE"
chmod +x "$FAKE"

# Every managed directory a linked consumer commits as a symlink, as
# `<installed path>:<path under defaults/>` — the two differ for the five
# top-level `.loom/` directories, which ship at `defaults/<name>/`.
MANAGED_DIRS=(
    ".loom/hooks:hooks" ".loom/scripts:scripts" ".loom/roles:roles" ".loom/docs:docs"
    ".loom/runtimes:runtimes" ".loom/bin:.loom/bin" ".claude/commands/loom:.claude/commands/loom"
    ".claude/agents:.claude/agents" ".agents/skills:.agents/skills"
)
installed_dirs() { local pair; for pair in "${MANAGED_DIRS[@]}"; do printf '%s\n' "${pair%%:*}"; done; }
SOURCE="$WORKDIR/loom-source"

# --- fixture builders --------------------------------------------------------

# populate_defaults <dir>: one file in every managed directory, the minimum
# resolve_defaults() accepts, and a retired list naming one file that lives on
# under `.loom/scripts/` so the retirement pass has something to refuse.
populate_defaults() {
    local d="$1"
    mkdir -p "$d/hooks/tests" "$d/scripts/lib" "$d/docs" "$d/runtimes" "$d/roles" \
             "$d/.loom/bin" "$d/.claude/commands/loom" "$d/.claude/agents" "$d/.agents/skills/loom-foo"
    printf '#!/usr/bin/env bash\necho guard\n' > "$d/hooks/guard.sh"
    printf '#!/usr/bin/env bash\necho t\n' > "$d/hooks/tests/t.sh"
    printf '#!/usr/bin/env bash\necho foo\n' > "$d/scripts/foo.sh"
    printf '#!/usr/bin/env bash\necho bar\n' > "$d/scripts/lib/bar.sh"
    printf '#!/usr/bin/env bash\necho loom\n' > "$d/.loom/bin/loom"
    chmod +x "$d/hooks/guard.sh" "$d/hooks/tests/t.sh" "$d/scripts/foo.sh" "$d/scripts/lib/bar.sh" "$d/.loom/bin/loom"
    printf 'DOC\n' > "$d/docs/troubleshooting.md"
    printf '{}\n' > "$d/runtimes/claude.json"
    printf 'role\n' > "$d/roles/builder.md"
    printf 'cmd\n' > "$d/.claude/commands/loom/x.md"
    printf 'agent\n' > "$d/.claude/agents/loom-champion.md"
    # The generator's shape: a closed frontmatter, then the marker line (#17962).
    printf -- '---\nname: loom-foo\n---\n<!-- loom-managed-skill -->\nskill\n' > "$d/.agents/skills/loom-foo/SKILL.md"
    printf 'scripts/retired-tool.sh   # #16390 fixture\n' > "$d/.loom-retired.list"
    printf '{\n  "version": "9.9.9"\n}\n' > "$(dirname "$d")/package.json"
}

# make_consumer_fixture [name]: a repo with NO defaults/ of its own, resolving
# the source tree through the `.loom/loom-source-path` sidecar — the shape of
# every downstream install, and the only shape linked install mode has.
make_consumer_fixture() {
    local repo="$WORKDIR/${1:-consumer}"
    rm -rf "$repo"
    mkdir -p "$repo/.loom"
    git -C "$repo" init -q
    if [[ ! -d "$SOURCE/defaults" ]]; then
        populate_defaults "$SOURCE/defaults"
    fi
    printf '%s\n' "$SOURCE" > "$repo/.loom/loom-source-path"
    printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
        > "$repo/.loom/install-metadata.json"
    echo "$repo"
}

# link_dir <repo> <rel> <target>: replace `<repo>/<rel>` with a symlink to
# `<target>`, creating the parent directories as needed.
link_dir() {
    local repo="$1" rel="$2" target="$3"
    rm -rf "${repo:?}/${rel:?}"
    mkdir -p "$(dirname "$repo/$rel")"
    ln -s "$target" "$repo/$rel"
}

# link_all <repo>: point every MANAGED_DIRS member at a READ-ONLY host tree
# holding a STALE counterpart of every defaults file (so any overwrite,
# temp-file stage or deletion would show in the fingerprint) plus a
# `retired-tool.sh` the retired list names. Prints nothing.
link_all() {
    local repo="$1" pair rel src_dir f
    chmod -R u+w "$HOST" 2>/dev/null || true
    rm -rf "$HOST"
    for pair in "${MANAGED_DIRS[@]}"; do
        rel="${pair%%:*}"
        src_dir="$SOURCE/defaults/${pair#*:}"
        mkdir -p "$HOST/$rel"
        while IFS= read -r -d '' f; do
            mkdir -p "$HOST/$rel/$(dirname "${f#"$src_dir/"}")"
            printf 'STALE %s\n' "$(basename "$f")" > "$HOST/$rel/${f#"$src_dir/"}"
        done < <(find "$src_dir" -type f -print0)
        link_dir "$repo" "$rel" "$HOST/$rel"
    done
    printf 'STALE retired-tool\n' > "$HOST/.loom/scripts/retired-tool.sh"
    chmod -R a-w "$HOST"
}

# commit_fixture <repo> [subject]: a routine install/resync subject, which the
# local-fix guard (#7864) requires.
commit_fixture() {
    git -C "$1" add -A >/dev/null 2>&1
    git -C "$1" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
}

# mode_of <path>: permission bits as an octet — GNU `stat -c` first (an illegal
# option on BSD/macOS, so it fails cleanly there), then BSD `stat -f '%Lp'`. The
# reverse order MISFIRES on GNU, where `stat -f` means --file-system.
mode_of() {
    stat -c '%a' "$1" 2>/dev/null || stat -f '%Lp' "$1" 2>/dev/null
}

# digest_of <path>: sha256 of the file's bytes through whichever tool is
# installed — `sha256sum` (GNU coreutils) or `shasum` (stock macOS). Fails
# when neither is on PATH, so a missing tool can never read as a digest.
digest_of() {
    local h
    if command -v sha256sum >/dev/null 2>&1; then
        h="$(sha256sum "$1" 2>/dev/null)" || return 1
    elif command -v shasum >/dev/null 2>&1; then
        h="$(shasum -a 256 "$1" 2>/dev/null)" || return 1
    else
        return 127
    fi
    printf '%s\n' "${h%% *}"
}

# snapshot <dir>: mode, path and digest of every file under <dir>, symlinks
# never followed — two equal snapshots prove the tree is byte-identical.
# POSIX tools only (#16664): `find -printf` is GNU-only — BSD find rejects it,
# which emptied this on macOS and left the byte-identical checks comparing two
# empty strings — and `sort -z` / `sha256sum` are not guaranteed there either.
# Prints nothing unless EVERY file yielded all three fields, so a broken
# helper fails the non-empty guard instead of passing vacuously.
snapshot() {
    local f m d out=""
    (
        cd "$1" || exit 1
        while IFS= read -r f; do
            m="$(mode_of "$f")" || exit 1
            d="$(digest_of "$f")" || exit 1
            out+="$m $f $d"$'\n'
        done < <(find . -type f | sort)
        printf '%s' "$out"
    )
}

# run <repo> [resync args...]: sets OUT and RC.
run() {
    local repo="$1"; shift
    OUT="$(cd "$repo" && LOOM_DAEMON_BIN="$FAKE" bash "$SCRIPT" "$@" 2>&1)"; RC=$?
}

# assert_linked <rel>: OUT reports <rel> as skipped because it is linked.
assert_linked() {
    local rel="$1"
    if grep -qE "^ +skipped +$rel \(linked -> " <<<"$OUT"; then
        pass "$rel is reported as skipped (linked)"
    else
        fail "$rel is not reported as skipped (linked); out=$OUT"
    fi
}

# --- (1) every managed dir linked to a read-only host tree ------------------
echo "Test group 1: apply over linked managed dirs leaves a read-only host tree byte-identical (#16390)"
REPO="$(make_consumer_fixture)"
link_all "$REPO"
commit_fixture "$REPO"
BEFORE="$(snapshot "$HOST")"
if [[ -n "$BEFORE" ]]; then pass "the host tree holds files to protect"; else fail "host tree is empty"; fi

run "$REPO"
if [[ $RC -eq 0 ]]; then
    pass "(1) apply exits 0"
else
    fail "(1) apply exits 0 (got $RC); out=$OUT"
fi
while IFS= read -r rel; do assert_linked "$rel"; done < <(installed_dirs)
if [[ "$(snapshot "$HOST")" == "$BEFORE" ]]; then
    pass "(1) the read-only host tree is byte-identical after apply"
else
    fail "(1) the host tree changed: $(diff <(printf '%s\n' "$BEFORE") <(snapshot "$HOST") | head -20)"
fi
if [[ -f "$HOST/.loom/scripts/retired-tool.sh" ]] && ! grep -q "removed.*retired-tool" <<<"$OUT"; then
    pass "(1) a retired-listed file behind a linked dir is neither removed nor reported as such"
else
    fail "(1) the retired pass touched a file behind a linked dir; out=$OUT"
fi
if [[ -z "$(find "$HOST" -name '.resync-stage.*' 2>/dev/null)" ]]; then
    pass "(1) no staging temp file was created inside the host tree"
else
    fail "(1) a staging temp file was created inside the host tree"
fi
STILL_LINKED=1
while IFS= read -r rel; do [[ -L "$REPO/$rel" ]] || STILL_LINKED=0; done < <(installed_dirs)
if [[ $STILL_LINKED -eq 1 ]]; then
    pass "(1) every managed directory is still a symlink"
else
    fail "(1) a managed directory stopped being a symlink"
fi
if grep -qE "\[resync\] Already in sync \([0-9]+ unchanged, [0-9]+ skipped\)" <<<"$OUT"; then
    pass "(1) the summary reports already in sync with the linked dirs counted as skipped"
else
    fail "(1) the summary did not report a clean no-op; out=$OUT"
fi

# --- (2) dangling links, gated and unconditional ----------------------------
echo ""
echo "Test group 2: dangling managed symlinks are reported as linked and left dangling"
REPO2="$(make_consumer_fixture dangling)"
link_dir "$REPO2" .loom/roles "$WORKDIR/missing-host"
link_dir "$REPO2" .claude/commands/loom "$WORKDIR/missing-host"
link_dir "$REPO2" .loom/runtimes "$WORKDIR/missing-host"
link_dir "$REPO2" .agents/skills "$WORKDIR/missing-host"
commit_fixture "$REPO2"
run "$REPO2"
if [[ $RC -eq 0 ]]; then
    pass "(2) apply over dangling links exits 0"
else
    fail "(2) apply over dangling links exits 0 (got $RC); out=$OUT"
fi
for rel in .loom/roles .claude/commands/loom .loom/runtimes .agents/skills; do assert_linked "$rel"; done
DANGLING=1
for rel in .loom/roles .claude/commands/loom .loom/runtimes .agents/skills; do
    [[ -L "$REPO2/$rel" && ! -e "$REPO2/$rel" ]] || DANGLING=0
done
if [[ $DANGLING -eq 1 && ! -e "$WORKDIR/missing-host" ]]; then
    pass "(2) every link still dangles and nothing was created through it"
else
    fail "(2) a dangling link was replaced or its target created"
fi

# --- (3) --dry-run reports the same skips and writes nothing ----------------
echo ""
echo "Test group 3: --dry-run reports the linked skips and writes nothing"
REPO3="$(make_consumer_fixture dry)"
link_all "$REPO3"
commit_fixture "$REPO3"
BEFORE="$(snapshot "$HOST")"
run "$REPO3" --dry-run
if [[ $RC -eq 0 ]]; then
    pass "(3) --dry-run over linked dirs exits 0 (nothing to do)"
else
    fail "(3) --dry-run over linked dirs exits 0 (got $RC); out=$OUT"
fi
while IFS= read -r rel; do assert_linked "$rel"; done < <(installed_dirs)
if [[ "$(snapshot "$HOST")" == "$BEFORE" ]]; then
    pass "(3) --dry-run left the host tree byte-identical"
else
    fail "(3) --dry-run changed the host tree"
fi
if ! grep -qE '^ +(updated|created|removed) ' <<<"$OUT"; then
    pass "(3) --dry-run planned no update, create or removal"
else
    fail "(3) --dry-run planned a write; out=$OUT"
fi

# --- (4) a symlinked ancestor, and a linked hooks/tests ---------------------
echo ""
echo "Test group 4: a symlinked ancestor directory and a linked hooks/tests are skipped"
REPO4="$(make_consumer_fixture ancestor)"
HOST4="$WORKDIR/host4"
mkdir -p "$REPO4/.loom/hooks" "$HOST4/.claude/commands/loom" "$HOST4/.loom/hooks/tests"
printf 'STALE x\n' > "$HOST4/.claude/commands/loom/x.md"
printf 'STALE t\n' > "$HOST4/.loom/hooks/tests/t.sh"
link_dir "$REPO4" .claude/commands "$HOST4/.claude/commands"
link_dir "$REPO4" .loom/hooks/tests "$HOST4/.loom/hooks/tests"
commit_fixture "$REPO4"
BEFORE4="$(snapshot "$HOST4")"
run "$REPO4"
if [[ $RC -eq 0 ]]; then
    pass "(4) apply exits 0"
else
    fail "(4) apply exits 0 (got $RC); out=$OUT"
fi
assert_linked ".claude/commands"
assert_linked ".loom/hooks/tests"
if [[ "$(snapshot "$HOST4")" == "$BEFORE4" ]]; then
    pass "(4) both host trees are byte-identical"
else
    fail "(4) a host tree changed: $(diff <(printf '%s\n' "$BEFORE4") <(snapshot "$HOST4") | head -20)"
fi
if [[ "$OUT" != *"un-synced drift"* ]]; then
    pass "(4) a linked hooks/tests is not reported as un-synced drift"
else
    fail "(4) a linked hooks/tests was reported as un-synced drift; out=$OUT"
fi
if grep -qE "^ +(created|updated|unchanged) +hooks/guard\.sh" <<<"$OUT"; then
    pass "(4) the real .loom/hooks beside the linked tests dir is still walked"
else
    fail "(4) the real .loom/hooks was not walked; out=$OUT"
fi

# --- (5) one skill directory linked under a real .agents/skills -------------
echo ""
echo "Test group 5: a single linked skill directory is neither rewritten nor retired"
REPO5="$(make_consumer_fixture skill)"
mkdir -p "$REPO5/.agents/skills"
link_dir "$REPO5" .agents/skills/loom-foo "$WORKDIR/host5/loom-foo"
mkdir -p "$WORKDIR/host5/loom-foo" "$WORKDIR/host5/loom-gone"
printf -- '---\nname: loom-foo\n---\n<!-- loom-managed-skill -->\nSTALE skill\n' > "$WORKDIR/host5/loom-foo/SKILL.md"
printf -- '---\nname: loom-gone\n---\n<!-- loom-managed-skill -->\nSTALE gone\n' > "$WORKDIR/host5/loom-gone/SKILL.md"
link_dir "$REPO5" .agents/skills/loom-gone "$WORKDIR/host5/loom-gone"
commit_fixture "$REPO5"
# Precondition (#17962): retirement is armed for this run. retire_agent_skills()
# stands down unless the release ships a SKILL.md proven generated -- the
# marker as a whole line after a closed frontmatter -- so the linked skills
# below must be kept by the link guard alone, never by that gate. The
# installer's own predicate, extracted verbatim, decides.
AGENT_SKILL_IS_GENERATED="$(sed -n '/^agent_skill_is_generated() {$/,/^}$/p' "$SCRIPT")"
[[ -n "$AGENT_SKILL_IS_GENERATED" ]] || { echo "FATAL: could not read agent_skill_is_generated() from $SCRIPT" >&2; exit 1; }
AGENT_SKILL_MARKER_LINE="$(sed -n '/^AGENT_SKILL_MARKER=/p' "$SCRIPT")"
[[ -n "$AGENT_SKILL_MARKER_LINE" ]] || { echo "FATAL: could not read AGENT_SKILL_MARKER from $SCRIPT" >&2; exit 1; }
if (eval "$AGENT_SKILL_MARKER_LINE"; eval "$AGENT_SKILL_IS_GENERATED"
    agent_skill_is_generated SKILL.md < "$SOURCE/defaults/.agents/skills/loom-foo/SKILL.md" \
        && agent_skill_is_generated SKILL.md < "$WORKDIR/host5/loom-gone/SKILL.md"); then
    pass "(5) fixture precondition: the release and the retired skill are proven generated, so only the link keeps it"
else
    fail "(5) fixture precondition unmet: a fixture skill is not in the generator's shape"
fi
BEFORE5="$(snapshot "$WORKDIR/host5")"
run "$REPO5"
if [[ $RC -eq 0 ]]; then
    pass "(5) apply exits 0"
else
    fail "(5) apply exits 0 (got $RC); out=$OUT"
fi
if grep -qE "^ +skipped +\.agents/skills/loom-(foo|gone) \(linked -> " <<<"$OUT"; then
    pass "(5) the linked skill directories are reported as linked"
else
    fail "(5) the linked skill directories are not reported as linked; out=$OUT"
fi
if [[ "$(snapshot "$WORKDIR/host5")" == "$BEFORE5" ]]; then
    pass "(5) the host skill trees are byte-identical (nothing rewritten, nothing retired)"
else
    fail "(5) a host skill tree changed: $(diff <(printf '%s\n' "$BEFORE5") <(snapshot "$WORKDIR/host5") | head -20)"
fi
if [[ -L "$REPO5/.agents/skills/loom-foo" && -L "$REPO5/.agents/skills/loom-gone" ]]; then
    pass "(5) both skill directories are still symlinks"
else
    fail "(5) a linked skill directory was replaced"
fi

# --- (6) copy mode is unchanged ----------------------------------------------
echo ""
echo "Test group 6: real directories with stale files are still updated (copy mode unchanged)"
REPO6="$(make_consumer_fixture copy)"
mkdir -p "$REPO6/.loom/scripts"
printf 'STALE\n' > "$REPO6/.loom/scripts/foo.sh"
commit_fixture "$REPO6"
run "$REPO6"
if [[ $RC -eq 0 && "$(cat "$REPO6/.loom/scripts/foo.sh")" == *'echo foo' ]]; then
    pass "(6) the stale file in a real directory was updated"
else
    fail "(6) the real directory was not updated (rc=$RC); out=$OUT"
fi
if [[ "$OUT" == *"updated"*"scripts/foo.sh"* && "$OUT" != *"(linked -> "* ]]; then
    pass "(6) the update is reported and nothing is reported as linked"
else
    fail "(6) unexpected report; out=$OUT"
fi

# --- (7) an IN-REPO symlinked ancestor is still resynced (#11426) ------------
echo ""
echo "Test group 7: an in-repo symlinked ancestor is written through, not skipped"
REPO7="$(make_consumer_fixture inrepo)"
mkdir -p "$REPO7/.agents/commands/loom"
printf 'STALE x\n' > "$REPO7/.agents/commands/loom/x.md"
mkdir -p "$REPO7/.claude"
ln -s ../.agents/commands "$REPO7/.claude/commands"
commit_fixture "$REPO7"
run "$REPO7"
if [[ $RC -eq 0 && "$(cat "$REPO7/.agents/commands/loom/x.md")" == "cmd" ]]; then
    pass "(7) the real in-repo path behind the link was updated"
else
    fail "(7) the in-repo linked payload stayed stale (rc=$RC); out=$OUT"
fi
if [[ "$OUT" != *"skipped   .claude/commands"* ]]; then
    pass "(7) the in-repo link is not reported as skipped"
else
    fail "(7) the in-repo link was reported as skipped; out=$OUT"
fi
if [[ -L "$REPO7/.claude/commands" ]]; then
    pass "(7) the link itself is left alone"
else
    fail "(7) the link was replaced"
fi

echo ""
echo "Ran $TESTS_RUN checks, $TESTS_FAILED failed"
[[ $TESTS_FAILED -eq 0 ]]
