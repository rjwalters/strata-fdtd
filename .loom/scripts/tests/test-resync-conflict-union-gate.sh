#!/usr/bin/env bash
# test-resync-conflict-union-gate.sh - Behavioral coverage for issue #16126.
#
# THE FAILURE MODE THIS GUARDS AGAINST
#
# On a consumer repo's `chore(loom): resync installed Loom to v0.20.59` PR the
# conflict-resolution commit kept BOTH sides of one installed doc: a paragraph
# and its fenced block appeared twice (+795 bytes). The resolver's handoff said
# it had "kept the PR's v0.20.59 side" in every conflicted file -- true for 23
# of 24 -- and every CI check was green, because nothing compared the installed
# tree against the release the PR pins. For a resync PR the correct content of
# every installed file is DEFINED by that release, so a union is always wrong
# and a byte comparison against the release tree decides it.
#
# WHAT THIS SUITE DOES
#
# doctor.md carries a resync drift gate in each of its two push paths (the
# step-9 "Pin the lease" block and the "PR Has Merge Conflicts" recipe), beside
# the workflow-lint gate (#13896). judge-merge-conflicts.md deliberately carries no such gate:
# its "For Simple Conflicts (Judge Resolves)" recipe instead stops, first step,
# on a resync title and routes the PR to Doctor (#16170). Deliberately not a
# prose-existence assertion: this suite
#   1. extracts the shipped gate from both paths, asserts the two copies are
#      identical, that each sits after the workflow-lint gate and before the
#      push of its own fence, that it parses as bash, and that the generated
#      skill twin carries the same block twice;
#   2. RUNS the shipped gate -- the extracted text, never a retyped copy --
#      with gh stubbed, in a hermetic consumer repo's linked pr worktree:
#        a faithful resync tree            -> exit 0
#        the union (duplicated paragraph)  -> non-zero, naming the file
#        a .loom/resync-ignore pin         -> exit 0 (the pin is the repo's)
#        a non-resync title                -> skipped: no release is fetched
#        every "cannot run" shape          -> non-zero (fail closed)
#        the #16188 race                   -> non-zero, naming the entries
#   2b. the same gate on what blocked example-org/tool-repo#202 (#17732): a consumer
#       that keeps no tracked manifest, and a PR that carries only some of the
#       release's outputs:
#        no manifest, title names a release -> exit 0 (that tag's commit is
#                                               the pin, fetched by sha)
#        a manifest and a title that differ  -> non-zero, picks neither
#        differences only OFF the PR's paths -> exit 0, reported not blocked
#        a PR path put back to the base's    -> non-zero, naming the file the
#                                               diff no longer shows
#        no manifest, no usable version      -> non-zero (fail closed)
#        a base that cannot be resolved      -> non-zero (fail closed)
#   3. extracts judge-merge-conflicts.md's resync-title guard the same way (the first step of
#      the simple-conflict recipe, mirrored in its skill twin) and RUNS it:
#        either resync title               -> non-zero, routed to Doctor
#        a non-resync title                -> exit 0 (the Simple path goes on)
#        an unreadable title               -> non-zero (fail closed)
#   4. extracts the DIRTY block's guard the same way (first step of the block
#      that recipe sits under, mirrored in its skill twin) and RUNS the WHOLE
#      block in a hermetic repo with a local origin (#16226):
#        either resync title, or an unreadable one
#                                          -> no merge, no push; the block's
#                                             own changes-requested +
#                                             loom:merge-conflict fallback
#        a non-resync title                -> merged and pushed, as before
#   5. gives every run its own empty $TMPDIR and reads it back afterwards
#      (#16171: a run extracts a ~92 MB release tree and hands the dry-run a
#      staging parent, and a shared worker's /tmp is never swept):
#        every run, passed or aborted      -> that $TMPDIR is empty again
#   6. runs every gate under a strict POSIX sed (#17800): GNU sed accepts BRE
#      alternation (`\|`) that BSD sed -- the macOS userland -- matches
#      literally, so the gate's `would \(update\|create\|...\)` expression
#      passed every Linux PR CI run while the macOS daily leg read no file
#      from it. Where the host sed is GNU's, a `sed --posix` wrapper goes
#      first on PATH for each gate run; BSD sed has no `--posix` and needs
#      none (it is the dialect that failed), so on macOS the gate runs under
#      the host's sed as is. A GNU-only construct put back into the gate
#      fails here on Linux too. With a stub dry-run printing each kind of
#      difference line the real one never produced:
#        update, create, remove, move, blocked, none on a PR path
#                                          -> exit 0, each path reported
#        would remove / would move / blocked on a PR path
#                                          -> non-zero, naming each file
#
# THE SECOND FAILURE MODE (#16188), AND WHY THE GATE READS THE DRY-RUN BACK
#
# Consumers carry `.loom/install-metadata.json merge=ours` (#4528). A W2
# resync branch built from a main that still over-claimed retired files keeps
# those installed_files entries; a shell resync then lands on main and prunes
# them (#14012); the base is merged into the branch and merge=ours keeps the
# branch's manifest verbatim -- the entries are back with no file behind them
# (11 on each of two consumers, measured in #16188). Every installed file is
# still the release's, so the drift is in the manifest alone. The dry-run
# already previews exactly that prune ("would prune manifest entry <p>") and
# exits 2 for it, so the gate needs no second, looser detector -- one that
# flagged ANY entry with no file would also flag what the prune keeps on
# purpose (install-once files, an already-absent generated skill: 2 such
# entries on sg13g2-ldo main @ ab897b72, 2026-12-01). It reads the prune's own
# lines back to name the entries and say the remedy. An explicit "any entry
# absent" check is therefore NOT what this suite pins; what it pins is that
# the abort names the entries the dry-run's prune preview named, and that
# applying that prune satisfies the gate.
#
# THE THIRD FAILURE MODE (#17800), AND WHY EVERY GATE RUNS UNDER A STRICT SED
#
# The gate read the dry-run's lines back with one sed expression,
# `would \(update\|create\|remove\|move\)`. `\|` alternation inside a BRE is
# a GNU extension: BSD sed takes it for a literal `|`, so on macOS that
# expression matched no line and RS_DRIFT was always empty. It failed closed
# -- a dry-run that exited 2 aborted as "named no file" -- so nothing
# wrongly passed, but differences OFF the PR's paths blocked (#17732's exact
# case) and real drift aborted without naming the file. Linux PR CI was
# green throughout, because GNU sed accepts `\|`; only the macOS daily leg
# saw it. The gate now carries one POSIX expression per kind of line, and
# this suite runs every gate under a strict sed, so a GNU-only construct
# fails the Linux leg as well: where the host sed is GNU's, a `sed --posix`
# wrapper goes first on PATH for each gate run (--posix turns GNU sed's
# extensions off); BSD sed has no `--posix` and needs none -- it IS the
# dialect that failed -- so on macOS the gate runs under the host's sed as
# is. The wrapper proves it is strict before any gate uses it: a `\|` it
# still accepted would make this suite vouch for a dialect it is not
# running.
#
# Usage: ./.loom/scripts/tests/test-resync-conflict-union-gate.sh

set -uo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(cd "$TEST_DIR/.." && pwd)"

# Installed layout (.loom/scripts/tests -> two `..` to repo root) vs. this
# source repo (defaults/scripts/tests -> one `..`). Probe both (#6725).
if [[ -d "$SCRIPTS_DIR/../../.claude/commands/loom" ]]; then
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../../.claude/commands/loom" && pwd)"
    SKILLS_DIR="$(cd "$SCRIPTS_DIR/../../.agents/skills" && pwd)"
else
    PROMPT_DIR="$(cd "$SCRIPTS_DIR/../.claude/commands/loom" && pwd)"
    SKILLS_DIR="$(cd "$SCRIPTS_DIR/../.agents/skills" && pwd)"
fi
DOCTOR_MD="$PROMPT_DIR/doctor.md"
DOCTOR_GATE_MD="$PROMPT_DIR/doctor-resync-gate.md"
DOCTOR_SKILL="$SKILLS_DIR/loom-doctor/SKILL.md"
DOCTOR_GATE_SKILL="$SKILLS_DIR/loom-doctor/references/doctor-resync-gate.md"
JUDGE_MD="$PROMPT_DIR/judge-merge-conflicts.md"
JUDGE_SKILL="$SKILLS_DIR/loom-judge/references/judge-merge-conflicts.md"
RESYNC="$SCRIPTS_DIR/resync-installed.sh"

source "$TEST_DIR/lib/assert.sh"

for f in "$DOCTOR_MD" "$DOCTOR_GATE_MD" "$DOCTOR_SKILL" "$DOCTOR_GATE_SKILL" "$JUDGE_MD" "$JUDGE_SKILL" "$RESYNC"; do
    [[ -f "$f" ]] || { echo "FATAL: subject not found: $f" >&2; exit 1; }
done
command -v jq >/dev/null 2>&1 || { echo "SKIP: jq not available"; exit 0; }

GATE_MARK='# Resync drift gate (#16126)'
GATE_END='# End resync drift gate (#16126)'

# nth_gate <file> <n> [mark] [end] -- the <n>th gate block (1-based, in file
# order): its marker line through its end marker, inclusive. Empty when there
# is none. Defaults to the resync drift gate's markers; section 3 passes the
# judge guard's.
nth_gate() {
    awk -v n="$2" -v m="${3:-# Resync drift gate (#16126)}" -v e="${4:-# End resync drift gate (#16126)}" '
        index($0, m) == 1 { ing = 1; k++ }
        ing && k == n { print }
        ing && index($0, e) == 1 { ing = 0 }
    ' "$1"
}

# nth_fence_with <file> <marker> <n> -- the <n>th ```bash fence (1-based, in
# file order) that contains <marker>. Empty when there is none.
nth_fence_with() {
    awk -v m="$2" -v n="$3" '
        /^```bash$/ { infence = 1; hit = 0; buf = ""; next }
        /^```$/ && infence { if (hit) k++; if (hit && k == n) { printf "%s", buf; exit }; infence = 0; next }
        infence { if (index($0, m)) hit = 1; buf = buf $0 "\n" }
    ' "$1"
}

# line_of <text> <literal> -- the 1-based number of the first line of <text>
# holding <literal>; empty when none.
line_of() { grep -nF -- "$2" <<<"$1" | head -n1 | cut -d: -f1; }

# =====================================================================
# 1. The shipped gate: twice, identical, placed, parseable, mirrored
# =====================================================================
echo "the shipped gate"
assert_eq 2 "$(grep -cF -- "$GATE_MARK" "$DOCTOR_MD")" "doctor.md references the gate in both push paths"
assert_eq 1 "$(grep -cF -- "$GATE_MARK" "$DOCTOR_GATE_MD")" "doctor-resync-gate.md carries the gate block once"
assert_eq 1 "$(grep -cF -- "$GATE_END" "$DOCTOR_GATE_MD")" "and closes it with its end marker"
GATE="$(nth_gate "$DOCTOR_GATE_MD" 1)"
[[ -n "$GATE" ]] || { echo "FATAL: could not extract the resync drift gate from doctor-resync-gate.md" >&2; exit 1; }
pass "extracted gate block from doctor-resync-gate.md"
assert_contains "$GATE" "$GATE_END" "the block runs marker to end marker"
if ! bash -n <(printf '%s\n' "$GATE"); then
    echo "FATAL: the shipped gate is not valid bash" >&2
    exit 1
fi
pass "the shipped gate parses as bash"

for i in 1 2; do
    F="$(nth_fence_with "$DOCTOR_MD" "$GATE_MARK" "$i")"
    [[ -n "$F" ]] || { echo "FATAL: gate $i is not inside a bash fence" >&2; exit 1; }
    WL="$(line_of "$F" 'WL_FILES=')"
    GL="$(line_of "$F" "$GATE_MARK")"
    PUSH="$(line_of "$F" 'git push')"
    assert_eq yes "$( [[ -n "$WL" && -n "$PUSH" && "$WL" -lt "$GL" && "$GL" -lt "$PUSH" ]] && echo yes || echo no )" \
        "push path $i: the gate sits after the workflow-lint gate and before the push"
done
assert_eq "" "$(nth_fence_with "$DOCTOR_MD" "$GATE_MARK" 3)" "and no third fence carries it"

# The invariants the gate must keep, pinned so a later edit cannot weaken one
# silently (each is also exercised behaviourally below).
# shellcheck disable=SC2016  # the needles are the gate's literal text, not expansions
for needle in 'gh pr view "$N" --json title --jq .title' \
              '"chore(loom): resync installed Loom to v"*' '"chore: resync installed Loom surfaces"*' \
              'jq -r .loom_commit .loom/install-metadata.json' \
              'if [ -e .loom/install-metadata.json ]; then' \
              'set -o pipefail' 'repos/2AMLogic/loom/tarball/$RS_COMMIT' \
              'RS_TMP=$(mktemp -d)' \
              'resync-installed.sh --dry-run --output "$RS_TMP/staging" --source "$RS_REL"' \
              'rm -rf "$RS_TMP"' \
              'RS_OUT=$(./.loom/scripts/resync-installed.sh --dry-run --output' \
              'RS_STALE=$(printf' \
              'would prune manifest entry \([^[:space:]]*\)' \
              'without --dry-run, into a fresh --output directory' \
              'this gate removed its scratch before this line' \
              're-extract release $RS_COMMIT first' \
              'gh api repos/2AMLogic/loom/tarball/$RS_COMMIT | tar -xz -C a fresh directory' \
              '[ "$RS_RC" = 0 ] || [ "$RS_RC" = 2 ]'; do
    assert_contains "$GATE" "$needle" "the gate pins: $needle"
done
# #17732: the version a title names is untrusted text until it is a tag's
# commit; a manifest and a title that differ pick neither; and the paths judged
# are the PR's own, read from history so a revert cannot shrink them.
# shellcheck disable=SC2016  # the needles are the gate's literal text, not expansions
for needle in 'to\ v([0-9]+\.[0-9]+\.[0-9]+)$' 'surfaces\ to\ v([0-9]+\.[0-9]+\.[0-9]+)$' \
              'RS_REF="git/ref/tags/$RS_VER"' 'repos/2AMLogic/loom/$RS_REF' \
              'RS_REF="git/tags/$RS_SHA"' '[[ "$RS_SHA" =~ ^[0-9a-f]{40}$ ]]' \
              'this gate picks neither' \
              'RS_BASE="${BASE_TIP:-}"' '--json baseRefName --jq .baseRefName' \
              'git merge-base "$RS_BASE" HEAD' \
              'git diff --name-only --no-renames "$RS_MB" HEAD' \
              'git log --first-parent --no-merges --no-renames --format= --name-only "$RS_MB"..HEAD' \
              'grep -qxF -- "$RS_P"' \
              'are not release $RS_COMMIT'"'"'s' \
              '[ "$RS_RC" = 2 ] && [ -z "$RS_DRIFT" ]' \
              'reported and not blocked'; do
    assert_contains "$GATE" "$needle" "the gate pins: $needle"
done
# Whichever of the manifest or the title supplied the release, the tarball is
# read at a commit, never at a tag or a literal version.
assert_not_contains "$GATE" 'tarball/$RS_VER' "the gate pins: the tarball is never fetched at a tag"
assert_not_contains "$GATE" 'tarball/v' "the gate pins: nor at a literal version"
assert_contains "$GATE" "printf '%s\\n' \"\$RS_OUT\"" "the gate prints the dry-run's lines back: its stdout is captured, so that is the operator's only copy"
assert_not_contains "$GATE" ' --force' "the gate never applies a resync (--force would write)"
assert_not_contains "$GATE" '"$(mktemp -d)' "every scratch directory the gate creates is named (RS_TMP), so each can be removed"
# #17800: no BRE alternation in anything the gate runs. `\|` is a GNU
# extension that BSD sed matches literally, so on macOS the one expression
# that used it read no dry-run line at all; the strict-sed runs in section 2
# are this pin's behavioural half.
assert_not_contains "$(grep -v '^[[:space:]]*#' <<<"$GATE")" '\|' "the gate pins: no GNU-only BRE alternation, which BSD sed matches literally"

echo "the generated skill twin"
assert_eq "$GATE" "$(nth_gate "$DOCTOR_GATE_SKILL" 1)" "loom-doctor/references/doctor-resync-gate.md carries the same gate"
assert_eq 1 "$(grep -cF -- "$GATE_MARK" "$DOCTOR_GATE_SKILL")" "exactly once in the reference skill"
assert_eq 2 "$(grep -cF -- "$GATE_MARK" "$DOCTOR_SKILL")" "and loom-doctor/SKILL.md calls out both push paths"

# =====================================================================
# 2. The REAL gate, run with gh stubbed under a strict sed, on a hermetic
#    consumer repo
# =====================================================================
echo "the gate, run"
WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/test-resync-union.XXXXXX")"
# shellcheck disable=SC2329  # invoked indirectly via the EXIT trap below
cleanup() { rm -rf "$WORKDIR" 2>/dev/null || true; }
trap cleanup EXIT
export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.com
export GIT_COMMITTER_NAME=test GIT_COMMITTER_EMAIL=test@example.com

# The release the PR pins -- the issue's own.
SHA=5ac7fd58d7cb4a88f0f072fbf730f9153c293310
# The release tree: what `tar -xz` of the GitHub tarball gives you, top-level
# directory and all. Deliberately minimal: only the surfaces the consumer
# carries, so an exit code is about those files and nothing else.
RELNAME="2AMLogic-loom-$SHA"
REL="$WORKDIR/$RELNAME"
mkdir -p "$REL/defaults/hooks" "$REL/defaults/scripts" "$REL/defaults/docs"
printf 'guard\n' > "$REL/defaults/hooks/guard.sh"
printf 'tool\n' > "$REL/defaults/scripts/tool.sh"
cat > "$REL/defaults/docs/d.md" <<'MD'
# Work docs

## Archive

Older work docs are archived on merge.

```bash
./.loom/scripts/work-doc.sh archive
```

## Current

Current work docs live in `.loom/work-docs/`.
MD
printf '0.20.59\n' > "$REL/VERSION"

# The union: the "Archive" paragraph and its fenced block kept from both sides
# of the conflict, exactly the shape the issue measured.
UNION="$WORKDIR/d-union.md"
cat > "$UNION" <<'MD'
# Work docs

## Archive

Older work docs are archived on merge.

```bash
./.loom/scripts/work-doc.sh archive
```

```bash
./.loom/scripts/work-doc.sh archive
```

## Archive

Older work docs are archived on merge.

## Current

Current work docs live in `.loom/work-docs/`.
MD

STUB_TARBALL="$WORKDIR/release.tgz"
tar -czf "$STUB_TARBALL" -C "$WORKDIR" "$RELNAME"

# A consumer repo one release behind, and a linked worktree at the PR head
# (what pr-worktree.sh gives a Doctor). The installed resync-installed.sh is
# the real script: the gate runs the consumer's installed copy, as written.
CONS="$WORKDIR/consumer"
mkdir -p "$CONS/.loom/hooks" "$CONS/.loom/scripts"
git -C "$CONS" init -q -b main
printf 'old\n' > "$CONS/.loom/hooks/guard.sh"
cp "$RESYNC" "$CONS/.loom/scripts/resync-installed.sh"
chmod +x "$CONS/.loom/scripts/resync-installed.sh"
# An install carries the script's lib/ beside it (the shared source
# inventory resync needs lives there, #17592).
cp -R "$(dirname "$RESYNC")/lib" "$CONS/.loom/scripts/lib"
printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": []\n}\n' \
    > "$CONS/.loom/install-metadata.json"
git -C "$CONS" add -A >/dev/null 2>&1
git -C "$CONS" commit -qm "chore: install Loom v0.0.0" >/dev/null 2>&1
PR="$WORKDIR/pr-9"
git -C "$CONS" worktree add -q --detach "$PR" main
mkdir -p "$PR/.loom/docs"
cp "$REL/defaults/hooks/guard.sh" "$PR/.loom/hooks/guard.sh"
cp "$REL/defaults/scripts/tool.sh" "$PR/.loom/scripts/tool.sh"
cp "$REL/defaults/docs/d.md" "$PR/.loom/docs/d.md"
# Installer-rendered files: they differ from the release's templates by
# documented substitution and must never read as drift.
printf -- '---\nname: loom\n---\nLoom was installed here on 2026-11-30.\n' > "$PR/.loom/CLAUDE.md"
printf '{"loom_version": "0.20.59", "loom_commit": "%s", "install_date": "2026-11-30", "installed_files": []}\n' "$SHA" \
    > "$PR/.loom/install-metadata.json"
git -C "$PR" add -A >/dev/null 2>&1
git -C "$PR" commit -qm "chore(loom): resync installed Loom to v0.20.59" >/dev/null 2>&1

# Hermetic stand-ins, first on PATH. gh answers the calls the gate makes and
# logs every call: the PR's title, its base branch, the tag ref a title names
# (#17732: $STUB_TAGDIR/<tag> holds the ref's object, $STUB_TAGDIR/@<sha> a tag
# object's), and the tarball; loom-daemon is "an older binary" for
# resync-installed.sh's probes (each falls back to a warning), so a host's
# opt-out never reaches it.
STUB_BIN="$WORKDIR/bin"
mkdir -p "$STUB_BIN"
STUB_GH_LOG="$WORKDIR/gh.log"
: > "$STUB_GH_LOG"
STUB_TAGDIR="$WORKDIR/tags"
mkdir -p "$STUB_TAGDIR"
# v0.20.59 is the release the fixtures pin: a lightweight tag on its commit.
# v0.20.60 is another release, and v0.20.61 an annotated tag on v0.20.59's.
OTHER_SHA=1111111111111111111111111111111111111111
TAG_OBJ=2222222222222222222222222222222222222222
printf '{"sha":"%s","type":"commit"}' "$SHA" > "$STUB_TAGDIR/v0.20.59"
printf '{"sha":"%s","type":"commit"}' "$OTHER_SHA" > "$STUB_TAGDIR/v0.20.60"
printf '{"sha":"%s","type":"tag"}' "$TAG_OBJ" > "$STUB_TAGDIR/v0.20.61"
printf '{"sha":"%s","type":"commit"}' "$SHA" > "$STUB_TAGDIR/@$TAG_OBJ"
cat > "$STUB_BIN/gh" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$STUB_GH_LOG"
case "$1 $2" in
    "pr view")
        case "$*" in
            *"--json title --jq .title")
                [[ -z "${STUB_PR_RC:-}" ]] || exit "$STUB_PR_RC"
                printf '%s\n' "$STUB_TITLE"; exit 0 ;;
            *"--json baseRefName --jq .baseRefName")
                [[ -z "${STUB_PR_RC:-}" ]] || exit "$STUB_PR_RC"
                printf '%s\n' "$STUB_BASE_NAME"; exit 0 ;;
        esac
        echo "stub gh: unexpected: $*" >&2; exit 99 ;;
    "api repos/2AMLogic/loom/tarball/"*)
        [[ -z "${STUB_API_RC:-}" ]] || exit "$STUB_API_RC"
        cat "$STUB_TARBALL"; exit $? ;;
    "api repos/2AMLogic/loom/git/ref/tags/"*)
        t="${2#repos/2AMLogic/loom/git/ref/tags/}"
        [[ -f "$STUB_TAGDIR/$t" ]] || { echo "stub gh: no such tag: $t (HTTP 404)" >&2; exit 1; }
        printf '{"ref":"refs/tags/%s","object":%s}\n' "$t" "$(cat "$STUB_TAGDIR/$t")"; exit 0 ;;
    "api repos/2AMLogic/loom/git/tags/"*)
        s="${2#repos/2AMLogic/loom/git/tags/}"
        [[ -f "$STUB_TAGDIR/@$s" ]] || { echo "stub gh: no such tag object: $s (HTTP 404)" >&2; exit 1; }
        printf '{"sha":"%s","object":%s}\n' "$s" "$(cat "$STUB_TAGDIR/@$s")"; exit 0 ;;
    "pr comment"|"pr edit") exit 0 ;;  # section 4: the DIRTY block's own writes (logged above)
esac
echo "stub gh: unexpected invocation: $*" >&2; exit 99
STUB
cat > "$STUB_BIN/loom-daemon" <<'STUB'
#!/usr/bin/env bash
echo "stub loom-daemon: $*" >&2
exit 1
STUB
chmod +x "$STUB_BIN/gh" "$STUB_BIN/loom-daemon"
export STUB_GH_LOG STUB_TARBALL STUB_TAGDIR STUB_BASE_NAME=main

# The strict sed every gate run sees first on PATH (#17800, the header's third
# failure mode). Where the host sed takes `--posix` (GNU's does), a wrapper
# turns its extensions off for the gate and for everything the gate calls;
# BSD sed has no such flag and needs none, being the strict dialect itself,
# so there the host's sed runs as is. The wrapper proves it is strict before
# any gate uses it. STRICT_SED names which is in force.
STRICT_BIN="$WORKDIR/bin-strict"
mkdir -p "$STRICT_BIN"
STRICT_SED=host
if "$(command -v sed)" --posix -e '' </dev/null >/dev/null 2>&1; then
    printf '#!/usr/bin/env bash\nexec %q --posix "$@"\n' "$(command -v sed)" > "$STRICT_BIN/sed"
    chmod +x "$STRICT_BIN/sed"
    # GNU sed matches `a` with /x\|a/; strict, it takes \| for a literal |, so
    # only the line `x|a` matches.
    if [ "$(printf 'a\nx|a\n' | "$STRICT_BIN/sed" -n '/x\|a/p')" != 'x|a' ]; then
        echo "FATAL: sed --posix here still accepts BRE alternation, so this suite cannot hold the gate to a strict sed" >&2; exit 1
    fi
    STRICT_SED=gnu-posix
fi
pass "every gate run sees a strict POSIX sed first on PATH ($STRICT_SED)"

# gate <label> -- run the SHIPPED gate in the PR head with gh stubbed and the
# strict sed (#17800) first on PATH. Prints its exit code; the gate's
# stdout/stderr land in gate-<label>.out/.err. The run gets its own empty
# TMPDIR (tmp-<label>) for the gate's scratch, so what it left behind there
# can be read afterwards with scratch_left (#16171).
# BASE_TIP is what doctor.md's push paths hand the gate (branch-update apply's
# tip); the default is the consumer's main, and STUB_BASE_TIP overrides it --
# empty leaves the gate to ask gh for the PR's base branch (#17732).
gate() {
    : > "$STUB_GH_LOG"
    RUN_TMP="$WORKDIR/tmp-$1"; rm -rf "$RUN_TMP"; mkdir -p "$RUN_TMP"
    ( cd "$PR" && export PATH="$STUB_BIN:$STRICT_BIN:$PATH" TMPDIR="$RUN_TMP" BASE_TIP="${STUB_BASE_TIP-main}" && N=9 && eval "$GATE" ) >"$WORKDIR/gate-$1.out" 2>"$WORKDIR/gate-$1.err"
    echo $?
}
out() { cat "$WORKDIR/gate-$1.out"; }
err() { cat "$WORKDIR/gate-$1.err"; }
scratch_left() { ls -A "$WORKDIR/tmp-$1" 2>/dev/null; }

echo "a faithful resync PR head passes, under either resync title"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
assert_eq 0 "$(gate clean-daemon)" "daemon-form title: a tree byte-identical to the release -> exit 0"
assert_not_contains "$(err clean-daemon)" "Aborting" "and nothing aborted"
assert_contains "$(out clean-daemon)" "already in sync" "the dry-run says so"
assert_eq "" "$(scratch_left clean-daemon)" "and its \$TMPDIR is empty again: the extracted release tree and the staging parent both went"
assert_eq "api repos/2AMLogic/loom/tarball/$SHA" "$(grep -F 'tarball/' "$STUB_GH_LOG")" \
    "the release is the PR's recorded loom_commit, never a tag"
export STUB_TITLE='chore: resync installed Loom surfaces'
assert_eq 0 "$(gate clean-versionless)" "versionless title: the same tree -> exit 0"
assert_eq "api repos/2AMLogic/loom/tarball/$SHA" "$(grep -F 'tarball/' "$STUB_GH_LOG")" \
    "and it ran: the release was fetched, not skipped"
pass "installer-rendered .loom/CLAUDE.md and install-metadata.json did not read as drift"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'

echo "the union is caught"
cp "$UNION" "$PR/.loom/docs/d.md"
git -C "$PR" commit -qam "Merge origin/main into chore/loom-resync-v0.20.59 (Doctor: resolve conflicts)" >/dev/null 2>&1
assert_eq 1 "$(gate union)" "a paragraph kept from both sides of a conflict in an installed doc -> the gate aborts"
assert_contains "$(out union)" "would update docs/d.md" "the dry-run names the file"
assert_contains "$(err union)" "resync drift gate rc=2" "the abort says rc=2: drift"
assert_contains "$(err union)" "not release $SHA" "and names the release it compared against"
assert_contains "$(err union)" "do not claim the conflict resolved" "and forbids the resolved claim"
assert_eq "" "$(scratch_left union)" "and the drift abort left nothing in its \$TMPDIR either"
export STUB_TITLE='chore: resync installed Loom surfaces'
assert_eq 1 "$(gate union-versionless)" "the same union under the versionless title -> aborts too"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'

echo "a .loom/resync-ignore pin is the repo's own declaration"
printf '# pinned locally\ndocs/d.md\n' > "$PR/.loom/resync-ignore"
git -C "$PR" add -A >/dev/null 2>&1
git -C "$PR" commit -qm "pin docs/d.md" >/dev/null 2>&1
assert_eq 0 "$(gate pinned)" "the same diverged file, pinned -> exit 0"
assert_contains "$(out pinned)" "pinned in .loom/resync-ignore" "the dry-run skips it as pinned, not as matching"
git -C "$PR" rm -q --cached .loom/resync-ignore >/dev/null 2>&1
rm -f "$PR/.loom/resync-ignore"
git -C "$PR" commit -qm "unpin" >/dev/null 2>&1

echo "a non-resync PR is unaffected"
export STUB_TITLE='feat: add a widget'
assert_eq 0 "$(gate nonresync)" "the same union under a non-resync title -> exit 0"
assert_eq "" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "no release was fetched: the gate was skipped, not passed"
assert_eq 1 "$(grep -cF 'pr view' "$STUB_GH_LOG")" "only the title was read"
N=0
for t in 'chore(loom): Install Loom v0.20.59 orchestration framework' 'Bump Repo Skills 1.0.0 -> 2.0.0' \
         'feat: resync installed Loom to v9.9.9'; do
    N=$((N + 1)); export STUB_TITLE="$t"
    assert_eq 0 "$(gate "title-$N")" "not a Loom resync title: $t"
    assert_eq "" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "  and no release was fetched"
done

echo "the #16188 race: the base's prune undone by a merge under merge=ours"
# The shape the issue measured on two consumers, built as real commits in the
# consumer repo: main (the base) over-claims a doc an older resync deleted; the
# W2 resync branch is cut from that main and -- building its manifest itself,
# never pruning -- carries the entry on; a shell resync then lands on main and
# prunes it (#14012); the base is merged into the branch, and
# `.loom/install-metadata.json merge=ours` (#4528) keeps the branch's manifest
# verbatim. The entry is back with no file behind it, while every installed
# file is still the release's.
git -C "$CONS" checkout -q main
mkdir -p "$CONS/.loom/docs"
git -C "$CONS" config merge.ours.driver true
printf '.loom/install-metadata.json merge=ours\n' > "$CONS/.gitattributes"
printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": [".loom/hooks/guard.sh", ".loom/scripts/resync-installed.sh", ".loom/docs/retired.md"]\n}\n' \
    > "$CONS/.loom/install-metadata.json"
git -C "$CONS" add -A >/dev/null 2>&1
git -C "$CONS" commit -qm "chore: install Loom v0.0.0 (manifest over-claims a doc an older resync deleted)" >/dev/null 2>&1
git -C "$CONS" checkout -q -b chore/loom-resync-v0.20.59
cp "$REL/defaults/hooks/guard.sh" "$CONS/.loom/hooks/guard.sh"
cp "$REL/defaults/scripts/tool.sh" "$CONS/.loom/scripts/tool.sh"
cp "$REL/defaults/docs/d.md" "$CONS/.loom/docs/d.md"
printf -- '---\nname: loom\n---\nLoom was installed here on 2026-11-30.\n' > "$CONS/.loom/CLAUDE.md"
printf '{"loom_version": "0.20.59", "loom_commit": "%s", "install_date": "2026-11-30", "installed_files": [".loom/hooks/guard.sh", ".loom/scripts/resync-installed.sh", ".loom/scripts/tool.sh", ".loom/docs/d.md", ".loom/docs/retired.md"]}\n' "$SHA" \
    > "$CONS/.loom/install-metadata.json"
git -C "$CONS" add -A >/dev/null 2>&1
git -C "$CONS" commit -qm "chore(loom): resync installed Loom to v0.20.59" >/dev/null 2>&1
RS_BRANCH_MANIFEST="$(git -C "$CONS" show HEAD:.loom/install-metadata.json)"
git -C "$CONS" checkout -q main
printf '{\n  "loom_version": "0.0.0",\n  "loom_commit": "old",\n  "install_date": "2020-01-01",\n  "installed_files": [".loom/hooks/guard.sh", ".loom/scripts/resync-installed.sh"]\n}\n' \
    > "$CONS/.loom/install-metadata.json"
git -C "$CONS" commit -qam "chore: resync installed Loom surfaces (the base's #14012 prune)" >/dev/null 2>&1
RS_MAIN_MANIFEST="$(git -C "$CONS" show HEAD:.loom/install-metadata.json)"
git -C "$CONS" checkout -q chore/loom-resync-v0.20.59
git -C "$CONS" merge -q --no-edit -m "Merge origin/main into chore/loom-resync-v0.20.59" main >/dev/null 2>&1
RS_MERGED_MANIFEST="$(git -C "$CONS" show HEAD:.loom/install-metadata.json)"
assert_eq 2 "$(git -C "$CONS" show -s --format=%P HEAD | awk '{print NF}')" "the base merged into the resync branch: merge=ours resolved the manifest, no conflict"
assert_eq "$RS_BRANCH_MANIFEST" "$RS_MERGED_MANIFEST" "and the merged manifest is the resync branch's, byte for byte"
assert_contains "$RS_MERGED_MANIFEST" ".loom/docs/retired.md" "so the entry the base pruned is back"
assert_not_contains "$RS_MAIN_MANIFEST" ".loom/docs/retired.md" "while the base's own manifest dropped it"
assert_eq no "$( [[ -e "$CONS/.loom/docs/retired.md" ]] && echo yes || echo no )" "with no file behind it"
git -C "$PR" checkout -q --detach "$(git -C "$CONS" rev-parse chore/loom-resync-v0.20.59)"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
assert_eq 1 "$(gate race)" "a resync PR head whose manifest lists an entry with no file in the tree -> the gate aborts"
assert_contains "$(out race)" "would prune manifest entry .loom/docs/retired.md" "the dry-run's own prune preview names the entry"
assert_contains "$(err race)" "resync drift gate rc=2" "the abort says rc=2"
assert_contains "$(err race)" ".loom/install-metadata.json lists installed_files entries with no file in the tree" "and says what drifted: the manifest, not an installed file"
assert_contains "$(err race)" ".loom/docs/retired.md" "and names the entry itself"
assert_contains "$(err race)" "without --dry-run, into a fresh --output directory" "and the remedy: the resync's own prune, applied to the merged tree"
# #16291: the gate removed its scratch before that abort (section 5 below
# proves it), so the dry-run command's --source names a deleted directory and
# a literal re-run fails (#16171). The remedy must say so and name the
# re-extraction of the pinned release, with the sha expanded -- a re-run of
# this block is NOT that re-extraction: it removes the scratch again before
# aborting the same way.
assert_contains "$(err race)" "this gate removed its scratch before this line" "and says why the dry-run command above is not runnable as written"
assert_contains "$(err race)" "re-extract release $SHA first" "and the remedy re-extracts the pinned release first: the sha, expanded, not a --source the gate deleted"
assert_contains "$(err race)" "gh api repos/2AMLogic/loom/tarball/$SHA | tar -xz -C a fresh directory" "with the same extraction the gate itself used, so it is copy-pasteable"
assert_not_contains "$(err race)" "restore each from" "not the union's remedy: the doc is retired, there is nothing to restore"
# Both at once -- a conflict resolved as a union AND the merge that brought the
# entry back: the abort names the entry and still carries the union remedy.
cp "$UNION" "$PR/.loom/docs/d.md"
git -C "$PR" commit -qa -m "Merge origin/main into chore/loom-resync-v0.20.59 (Doctor: resolve conflicts)" >/dev/null 2>&1
assert_eq 1 "$(gate race-and-union)" "a union on top of the race -> the gate aborts"
assert_contains "$(out race-and-union)" "would update docs/d.md" "the dry-run names the union"
assert_contains "$(err race-and-union)" ".loom/docs/retired.md" "and the abort still names the entry"
assert_contains "$(err race-and-union)" "not release $SHA" "alongside the union remedy"
cp "$REL/defaults/docs/d.md" "$PR/.loom/docs/d.md"
git -C "$PR" commit -qa -m "docs faithful to the release again" >/dev/null 2>&1
export STUB_TITLE='feat: add a widget'
assert_eq 0 "$(gate race-nonresync)" "the same head under a non-resync title -> exit 0"
assert_eq "" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "no release was fetched: the gate was skipped, not passed"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
# The remedy, done as prescribed: the resync without --dry-run into a fresh
# --output directory (the only form legal from a linked worktree, #4563)
# stages the merged tree's resync, and its prune drops the entry. Applied to
# the PR head and amended, the gate reads the manifest as faithful.
RS_STAGE="$WORKDIR/race-staging"
( cd "$PR" && export PATH="$STUB_BIN:$PATH" && ./.loom/scripts/resync-installed.sh --output "$RS_STAGE" --source "$REL" ) >"$WORKDIR/race-apply.out" 2>&1
[[ -f "$RS_STAGE/.loom/install-metadata.json" ]] || { echo "FATAL: the prescribed remedy staged no manifest:"; cat "$WORKDIR/race-apply.out"; exit 1; }
assert_not_contains "$(cat "$RS_STAGE/.loom/install-metadata.json")" ".loom/docs/retired.md" "the staged resync's manifest pruned the entry"
cp "$RS_STAGE/.loom/install-metadata.json" "$PR/.loom/install-metadata.json"
git -C "$PR" worktree remove --force "$RS_STAGE" >/dev/null 2>&1
git -C "$PR" commit -qa --amend --no-edit >/dev/null 2>&1
assert_eq 0 "$(gate race-pruned)" "the entry dropped -> exit 0"
assert_contains "$(out race-pruned)" "already in sync" "the dry-run agrees: the manifest is what a resync of this tree produces"

# =====================================================================
# 2b. No manifest in the tree, and only the PR's own paths judged (#17732)
# =====================================================================
# What blocked example-org/tool-repo#202, as a fixture. That consumer gitignores
# .loom/install-metadata.json, so a PR worktree has none and the gate had no
# release; and the PR's title carried the version as a suffix of the
# versionless form. Its resync PR deliberately left alone the outputs the repo
# excludes (.claude/* but commands/loom/, so .claude/biome.jsonc is in no
# tree), paths the PR never carried (.loom/AGENTS.md, absent) and a
# CONFIGURATION.md stale at the base already -- and the gate's "rc must be 0"
# over the whole tree blocked on each. Here: a second base, base2, carries
# that state one release behind; the PR branch is one resync commit on it.
echo "#17732: a consumer that keeps no tracked manifest, and a PR that carries only some of the release's outputs"
git -C "$CONS" checkout -q -b base2 main
mkdir -p "$CONS/.github"
printf 'config v1\n' > "$CONS/.github/CONFIGURATION.md"
printf -- '---\nname: repo\n---\nRepo guide.\n' > "$CONS/AGENTS.md"
printf '/.claude/*\n!/.claude/commands/\n.loom/install-metadata.json\n' > "$CONS/.gitignore"
git -C "$CONS" add -A >/dev/null 2>&1
git -C "$CONS" commit -qm "chore: resync installed Loom surfaces" >/dev/null 2>&1
# What pr-worktree.sh leaves for a Doctor: the base as a remote-tracking ref.
git -C "$CONS" update-ref refs/remotes/origin/base2 base2
git -C "$PR" checkout -q --detach base2
cp "$REL/defaults/hooks/guard.sh" "$PR/.loom/hooks/guard.sh"
cp "$REL/defaults/scripts/tool.sh" "$PR/.loom/scripts/tool.sh"
mkdir -p "$PR/.loom/docs"
cp "$REL/defaults/docs/d.md" "$PR/.loom/docs/d.md"
printf -- '---\nname: loom\n---\nLoom was installed here on 2026-11-30.\n' > "$PR/.loom/CLAUDE.md"
printf '{"loom_version": "0.20.59", "loom_commit": "%s", "install_date": "2026-11-30", "installed_files": [".loom/hooks/guard.sh", ".loom/scripts/resync-installed.sh", ".loom/scripts/tool.sh", ".loom/docs/d.md"]}\n' "$SHA" \
    > "$PR/.loom/install-metadata.json"
git -C "$PR" add -A >/dev/null 2>&1
git -C "$PR" commit -qm "chore(loom): resync installed Loom to v0.20.59" >/dev/null 2>&1
export STUB_BASE_TIP=base2 STUB_BASE_NAME=base2 STUB_TARBALL="$WORKDIR/release.tgz"

echo "a manifest and a title: agreed, or two different releases"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
assert_eq 0 "$(gate agree)" "title v0.20.59, the manifest at that tag's commit -> exit 0"
assert_eq "api repos/2AMLogic/loom/git/ref/tags/v0.20.59" "$(grep -F 'git/ref/tags/' "$STUB_GH_LOG")" "the title's version is resolved through its tag ref"
assert_eq "api repos/2AMLogic/loom/tarball/$SHA" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "and the release is fetched at the commit"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.60'
assert_eq 1 "$(gate disagree)" "title v0.20.60, the manifest at v0.20.59's commit -> abort"
assert_contains "$(err disagree)" "two different releases, and this gate picks neither" "and it picks neither"
assert_contains "$(err disagree)" "$OTHER_SHA" "naming the title's commit"
assert_contains "$(err disagree)" "$SHA" "and the manifest's"
assert_eq "" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "and fetches no release: nothing was picked"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.62'
assert_eq 1 "$(gate no-such-tag)" "a title naming a version that is no tag -> abort, manifest or no manifest"
assert_contains "$(err no-such-tag)" "v0.20.62, which is not a tag of 2AMLogic/loom" "and says which version, and why"
assert_eq "" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "and fetches no release"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.61'
assert_eq 0 "$(gate annotated)" "an annotated tag is followed to its commit -> exit 0"
assert_eq "api repos/2AMLogic/loom/git/tags/$TAG_OBJ" "$(grep -F 'git/tags/' "$STUB_GH_LOG")" "through the tag object"
assert_eq "api repos/2AMLogic/loom/tarball/$SHA" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "and the tarball is read at the commit it names"
assert_eq "" "$(scratch_left agree)$(scratch_left disagree)$(scratch_left no-such-tag)$(scratch_left annotated)" "and none of them left scratch behind"
export STUB_TITLE='chore: resync installed Loom surfaces'
assert_eq 0 "$(gate versionless)" "the versionless title, no version in it: the manifest alone still pins -> exit 0"
assert_eq "" "$(grep -F 'git/ref/tags/' "$STUB_GH_LOG")" "no tag was asked for: the title names none"

echo "only the PR's own paths are judged: the base's staleness and excluded outputs pass, reported"
# The release now ships the three outputs the fixture leaves alone: the
# gitignored .claude/biome.jsonc (synced unconditionally, #6031), .loom/AGENTS.md
# (created when absent, #13576) and a CONFIGURATION.md one revision on.
mkdir -p "$REL/defaults/.claude" "$REL/defaults/.loom" "$REL/defaults/.github"
printf '{}\n' > "$REL/defaults/.claude/biome.jsonc"
printf -- '---\nname: loom\n---\n# Loom guide\n' > "$REL/defaults/.loom/AGENTS.md"
printf 'config v2\n' > "$REL/defaults/.github/CONFIGURATION.md"
tar -czf "$WORKDIR/release2.tgz" -C "$WORKDIR" "$RELNAME"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59' STUB_TARBALL="$WORKDIR/release2.tgz"
assert_eq "" "$(git -C "$PR" diff --name-only base2...HEAD -- .claude/biome.jsonc .loom/AGENTS.md .github/CONFIGURATION.md)" "none of the three is among the PR's changed paths"
assert_eq "config v1" "$(cat "$PR/.github/CONFIGURATION.md")" "and the stale one is exactly the base's copy"
assert_eq 0 "$(gate excluded)" "the only differences are off the PR's paths -> exit 0"
assert_contains "$(out excluded)" "would create .claude/biome.jsonc" "the dry-run still reports the gitignored output"
assert_contains "$(out excluded)" "would create .loom/AGENTS.md" "and the path the PR never carried"
assert_contains "$(out excluded)" "would update .github/CONFIGURATION.md" "and the one stale at the base"
assert_contains "$(out excluded)" "every installed path this PR changes is release $SHA's" "and the gate says what it passed on"
RS_NOTICE="$(printf '%s\n' "$(out excluded)" | sed -n 's/^resync drift gate: passed.*reported and not blocked://p')"
for p in .claude/biome.jsonc .loom/AGENTS.md .github/CONFIGURATION.md; do
    assert_contains "$RS_NOTICE" "$p" "  and reports $p as passed over, not blocked"
done
assert_not_contains "$(err excluded)" "Aborting" "nothing aborted"
assert_eq "" "$(scratch_left excluded)" "and its \$TMPDIR is empty again"

echo "a repair that puts a PR path back to the base's copy does not shrink the set"
# The PR had guard.sh at the release's; the repair takes the base's older copy
# back. The PR's file list no longer names it -- the gate's set still does.
git -C "$PR" checkout -q base2 -- .loom/hooks/guard.sh
git -C "$PR" commit -qam "Merge origin/base2 into chore/loom-resync-v0.20.59 (Doctor: resolve conflicts)" >/dev/null 2>&1
assert_eq "" "$(git -C "$PR" diff --name-only base2...HEAD -- .loom/hooks/guard.sh)" "the repaired head carries guard.sh exactly as the base does: the PR's file list no longer names it"
assert_eq 1 "$(gate reverted)" "but the PR had put it at the release's: the gate aborts"
assert_contains "$(err reverted)" "resync drift gate rc=2" "the abort says rc=2: drift"
assert_contains "$(err reverted)" "not release $SHA" "on a path this PR changes"
assert_contains "$(err reverted)" ".loom/hooks/guard.sh" "and names the file the diff no longer shows"
assert_contains "$(err reverted)" "do not claim the conflict resolved" "and forbids the resolved claim"
git -C "$PR" checkout -q HEAD~1 -- .loom/hooks/guard.sh
git -C "$PR" commit -qam "guard.sh faithful to the release again" >/dev/null 2>&1

echo "the base is the tip the block holds, or the PR's base branch"
export STUB_TARBALL="$WORKDIR/release.tgz"
export STUB_BASE_TIP=
assert_eq 0 "$(gate base-branch)" "no BASE_TIP: the gate asks for the PR's base branch -> exit 0"
assert_eq "pr view 9 --json baseRefName --jq .baseRefName" "$(grep -F 'baseRefName' "$STUB_GH_LOG")" "having read it from gh"
export STUB_BASE_TIP=no-such-ref
assert_eq 1 "$(gate base-missing)" "a base that resolves to nothing -> abort"
assert_contains "$(err base-missing)" "cannot tell which paths are this PR's own" "and says so"
assert_eq "" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "before any release was fetched"
export STUB_BASE_TIP=base2

echo "no manifest in the tree: the release the title names is the pin"
cp "$PR/.loom/install-metadata.json" "$WORKDIR/keep-manifest.json"
git -C "$PR" rm -q --cached .loom/install-metadata.json
rm -f "$PR/.loom/install-metadata.json"
git -C "$PR" commit -qm "chore: stop tracking .loom/install-metadata.json" >/dev/null 2>&1
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
assert_eq 0 "$(gate no-manifest)" "no manifest, title v0.20.59, installed paths identical to it -> exit 0"
assert_eq "api repos/2AMLogic/loom/git/ref/tags/v0.20.59" "$(grep -F 'git/ref/tags/' "$STUB_GH_LOG")" "the version comes from the title, through its tag"
assert_eq "api repos/2AMLogic/loom/tarball/$SHA" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "and the release is the tag's commit, never the tag"
assert_contains "$(out no-manifest)" "already in sync" "the dry-run agrees"
assert_not_contains "$(err no-manifest)" "Aborting" "and nothing aborted"
export STUB_TITLE='chore: resync installed Loom surfaces to v0.20.59'
assert_eq 0 "$(gate no-manifest-suffix)" "the versionless form carrying the version as a suffix -> exit 0 too"
assert_eq "api repos/2AMLogic/loom/tarball/$SHA" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "same release"
echo "  and the union on that setup is still caught"
cp "$UNION" "$PR/.loom/docs/d.md"
git -C "$PR" commit -qam "Merge origin/base2 into chore/loom-resync-v0.20.59 (Doctor: resolve conflicts)" >/dev/null 2>&1
assert_eq 1 "$(gate no-manifest-union)" "no manifest, title v0.20.59, one union-resolved installed file -> abort"
assert_contains "$(out no-manifest-union)" "would update docs/d.md" "the dry-run names the file"
assert_contains "$(err no-manifest-union)" "not release $SHA" "and the abort names the release it is not"
assert_contains "$(err no-manifest-union)" ".loom/docs/d.md" "and the file itself"
cp "$REL/defaults/docs/d.md" "$PR/.loom/docs/d.md"
git -C "$PR" commit -qam "docs faithful to the release again" >/dev/null 2>&1

echo "fail closed: no manifest and no version the title can be trusted for"
N=0
for t in 'chore: resync installed Loom surfaces' 'chore: resync installed Loom surfaces to v0.20' \
         'chore: resync installed Loom surfaces to v0.20.59.1' 'chore: resync installed Loom surfaces to latest' \
         'chore(loom): resync installed Loom to v0.20' 'chore(loom): resync installed Loom to v0.20.59.1' \
         'chore(loom): resync installed Loom to v0.20.59-rc1' 'chore(loom): resync installed Loom to v9.9.9'; do
    N=$((N + 1)); export STUB_TITLE="$t"
    assert_eq 1 "$(gate "nomanifest-$N")" "no manifest, no usable version: $t"
    assert_contains "$(err "nomanifest-$N")" "no .loom/install-metadata.json in the tree" "  and says what is missing"
    assert_eq "" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "  and no release was fetched"
done
export STUB_TITLE='chore(loom): resync installed Loom to v9.9.9'
assert_contains "$(err nomanifest-8)" "v9.9.9 is not a tag of 2AMLogic/loom" "a version that names no tag is named in the abort"

# Back to the tree the fail-closed section below expects: the manifest
# tracked again (it is gitignored here, so added by force), the original
# release tarball, the base the consumer's main.
cp "$WORKDIR/keep-manifest.json" "$PR/.loom/install-metadata.json"
git -C "$PR" add -f .loom/install-metadata.json >/dev/null 2>&1
git -C "$PR" commit -qm "chore: track .loom/install-metadata.json again" >/dev/null 2>&1
export STUB_TARBALL="$WORKDIR/release.tgz" STUB_BASE_TIP=main STUB_BASE_NAME=main STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
echo "fail closed: the check cannot run"
# A faithful tree again, so every abort below is about the injected fault.
cp "$REL/defaults/docs/d.md" "$PR/.loom/docs/d.md"
git -C "$PR" commit -qam "faithful" >/dev/null 2>&1
HEAD_BEFORE="$(git -C "$PR" rev-parse HEAD)"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
assert_eq 0 "$(gate clean-again)" "the restored tree passes again"

export STUB_API_RC=1
assert_eq 1 "$(gate api-down)" "the release cannot be fetched -> abort"
assert_contains "$(err api-down)" "could not read release $SHA" "and says so"
unset STUB_API_RC

cp "$STUB_TARBALL" "$WORKDIR/keep.tgz"
printf 'not a tarball\n' > "$STUB_TARBALL"
assert_eq 1 "$(gate bad-tarball)" "the fetched release is not a tarball -> abort"
mkdir -p "$WORKDIR/emptyrel/2AMLogic-loom-empty"
printf 'readme\n' > "$WORKDIR/emptyrel/2AMLogic-loom-empty/README"
tar -czf "$WORKDIR/empty.tgz" -C "$WORKDIR/emptyrel" 2AMLogic-loom-empty
tar -czf "$WORKDIR/flat.tgz" -C "$REL" defaults
export STUB_TARBALL="$WORKDIR/empty.tgz"
assert_eq 1 "$(gate no-defaults)" "a release with no defaults/ tree -> abort"
assert_contains "$(err no-defaults)" "has no defaults/ tree" "and says so"
export STUB_TARBALL="$WORKDIR/flat.tgz"
assert_eq 1 "$(gate flat-tarball)" "a tarball with no top-level directory -> abort (no wrapping dir, no pin)"
export STUB_TARBALL="$WORKDIR/keep.tgz"

cp "$PR/.loom/install-metadata.json" "$WORKDIR/keep-metadata.json"
printf '{\n  "loom_version": "0.20.59",\n  "install_date": "2026-11-30",\n  "installed_files": []\n}\n' > "$PR/.loom/install-metadata.json"
assert_eq 1 "$(gate no-commit)" "no loom_commit recorded -> abort"
assert_contains "$(err no-commit)" "records no loom_commit" "and says so"
printf '{\n  "loom_commit": null\n}\n' > "$PR/.loom/install-metadata.json"
assert_eq 1 "$(gate null-commit)" "loom_commit null -> abort"
printf '{ not json\n' > "$PR/.loom/install-metadata.json"
assert_eq 1 "$(gate bad-json)" "unparseable install-metadata.json -> abort"
cp "$WORKDIR/keep-metadata.json" "$PR/.loom/install-metadata.json"

export STUB_PR_RC=1
assert_eq 1 "$(gate no-title)" "the PR title cannot be read -> abort (a resync PR cannot be ruled out)"
assert_contains "$(err no-title)" "cannot read the PR title" "and says so"
assert_eq "" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "and fetches nothing"
unset STUB_PR_RC

mv "$PR/.loom/scripts/resync-installed.sh" "$WORKDIR/keep-resync.sh"
assert_eq 1 "$(gate no-script)" "the installed resync-installed.sh is missing -> abort"
assert_contains "$(err no-script)" "resync drift gate rc=127" "and reports the dry-run could not run"
mv "$WORKDIR/keep-resync.sh" "$PR/.loom/scripts/resync-installed.sh"
chmod +x "$PR/.loom/scripts/resync-installed.sh"
# #17732: the gate judges the paths the dry-run names. A dry-run that exits 2
# and names none leaves it nothing to judge on, and that is not a pass.
cp "$PR/.loom/scripts/resync-installed.sh" "$WORKDIR/keep-resync2.sh"
printf '#!/usr/bin/env bash\necho "[resync] DRY RUN: 1 file(s) would be updated."\nexit 2\n' > "$PR/.loom/scripts/resync-installed.sh"
assert_eq 1 "$(gate silent-drift)" "a dry-run that exits 2 but names no file -> abort"
assert_contains "$(err silent-drift)" "named no file" "and says so"
assert_contains "$(err silent-drift)" "do not claim the conflict resolved" "and forbids the resolved claim"
mv "$WORKDIR/keep-resync2.sh" "$PR/.loom/scripts/resync-installed.sh"
chmod +x "$PR/.loom/scripts/resync-installed.sh"

echo "every kind of difference line is read for its path (#17800)"
# The gate's one sed reads five kinds of dry-run line, and the real dry-run
# above produced would-update and would-create lines only. A stub dry-run
# stands in and prints one of each kind, spelled as the dry-run spells them
# -- two leading spaces, `blocked` padded to the same column, the path then a
# parenthesised reason or an arrow (ASCII here: the gate never reads past the
# path) -- beside its summary line, which names no file. First on paths this
# PR does not change: each is reported, none blocks, and what comes back is
# exactly one path per difference line. Under the strict sed (#17800) a GNU
# alternation put back into the gate reads no `would` line, so the paths come
# back short.
cp "$PR/.loom/scripts/resync-installed.sh" "$WORKDIR/keep-resync3.sh"
cat > "$PR/.loom/scripts/resync-installed.sh" <<'STUB'
#!/usr/bin/env bash
cat <<'LINES'
  would update docs/report-only.md (differs from the release)
  would create scripts/report-only.sh (absent)
  would remove hooks/report-only.sh (retired from defaults/, #5981)
  would move    roles/report-only.md -> .loom-project/roles/report-only.md
  blocked   bin/report-only.sh (local fix would be lost, rerun with --force to override)
  [resync] DRY RUN: 3 file(s) would be updated, 1 would be removed, 0 unchanged, 0 skipped, 1 blocked (needs --force, see above).
LINES
exit 2
STUB
chmod +x "$PR/.loom/scripts/resync-installed.sh"
assert_eq 0 "$(gate kinds)" "would update, create, remove, move and blocked lines, none on a path this PR changes -> exit 0"
RS_NOTICE="$(printf '%s\n' "$(out kinds)" | sed -n 's/^resync drift gate: passed.*reported and not blocked://p')"
for p in .loom/docs/report-only.md .loom/scripts/report-only.sh .loom/hooks/report-only.sh .loom/roles/report-only.md .loom/bin/report-only.sh; do
    assert_contains "$RS_NOTICE" "$p" "  and reports $p: the path its line named, in the tree's spelling"
done
assert_eq 5 "$(printf '%s\n' "$RS_NOTICE" | awk '{print NF}')" "  and nothing else: five difference lines, five paths (the summary line named none)"
assert_not_contains "$(err kinds)" "Aborting" "  with nothing aborted"
# The three kinds the real dry-run never produced, each on a path this PR
# does change: each blocks, and the abort names every file.
cat > "$PR/.loom/scripts/resync-installed.sh" <<'STUB'
#!/usr/bin/env bash
cat <<'LINES'
  would remove docs/d.md (retired from defaults/, #5981)
  would move    hooks/guard.sh -> .loom-project/hooks/guard.sh
  blocked   scripts/tool.sh (local fix would be lost, rerun with --force to override)
  [resync] DRY RUN: 0 file(s) would be updated, 1 would be removed, 0 unchanged, 0 skipped, 2 blocked (needs --force, see above).
LINES
exit 2
STUB
chmod +x "$PR/.loom/scripts/resync-installed.sh"
assert_eq 1 "$(gate kinds-own)" "would remove, would move and blocked lines on paths this PR changes -> the gate aborts"
assert_contains "$(err kinds-own)" "not release $SHA's: .loom/docs/d.md .loom/hooks/guard.sh .loom/scripts/tool.sh — the dry-run" "  and names each file, once: one per difference line"
assert_contains "$(err kinds-own)" "do not claim the conflict resolved" "  and forbids the resolved claim"
mv "$WORKDIR/keep-resync3.sh" "$PR/.loom/scripts/resync-installed.sh"
chmod +x "$PR/.loom/scripts/resync-installed.sh"

# =====================================================================
# 3. Judge's simple-conflict recipe: the resync-title guard, run
# =====================================================================
# judge-merge-conflicts.md has no drift gate and must not grow one: Doctor owns it. Its
# "For Simple Conflicts (Judge Resolves)" recipe instead stops, first step, on
# a resync title and routes the PR to Doctor (#16170). Same discipline as
# above: the shipped guard is extracted and RUN, never retyped.
echo "judge's simple-conflict recipe"
JUDGE_MARK='# Resync PR guard (#16170)'
JUDGE_END='# End resync PR guard (#16170)'
assert_eq 0 "$(grep -cF -- "$GATE_MARK" "$JUDGE_MD")" "judge-merge-conflicts.md carries no resync drift gate of its own: Doctor owns the gate"
assert_eq 1 "$(grep -cF -- "$JUDGE_MARK" "$JUDGE_MD")" "judge-merge-conflicts.md carries the resync-title guard exactly once"
assert_eq 1 "$(grep -cF -- "$JUDGE_END" "$JUDGE_MD")" "and closes it with its end marker"
JGATE="$(nth_gate "$JUDGE_MD" 1 "$JUDGE_MARK" "$JUDGE_END")"
[[ -n "$JGATE" ]] || { echo "FATAL: could not extract the resync PR guard from judge-merge-conflicts.md" >&2; exit 1; }
assert_contains "$JGATE" "$JUDGE_END" "the block runs marker to end marker"
if ! bash -n <(printf '%s\n' "$JGATE"); then
    echo "FATAL: the shipped guard is not valid bash" >&2
    exit 1
fi
pass "the shipped guard parses as bash"
case_line() { grep -F -- 'case "$RS_TITLE" in' <<<"$1"; }
assert_eq "$(case_line "$GATE")" "$(case_line "$JGATE")" "the guard keys on exactly the two title patterns Doctor's gate does"

# Placement: the one bash fence holding the guard is the simple-conflict
# recipe (hand-resolve, commit, push), and the guard is its first line.
JF="$(nth_fence_with "$JUDGE_MD" "$JUDGE_MARK" 1)"
[[ -n "$JF" ]] || { echo "FATAL: the guard is not inside a bash fence" >&2; exit 1; }
assert_eq "" "$(nth_fence_with "$JUDGE_MD" "$JUDGE_MARK" 2)" "and no second fence carries it"
COMMIT="$(line_of "$JF" 'git commit --no-edit')"
PUSH="$(line_of "$JF" 'git push')"
assert_eq yes "$( [[ -n "$COMMIT" && -n "$PUSH" && "$COMMIT" -lt "$PUSH" ]] && echo yes || echo no )" \
    "that fence is the simple-conflict recipe: hand-resolve, commit, push"
assert_eq 1 "$(line_of "$JF" "$JUDGE_MARK")" "and the guard is its first step, before any hand-resolution"
# shellcheck disable=SC2016  # the needle is the guard's literal text
assert_contains "$JGATE" 'gh pr view "$PR_NUMBER" --json title --jq .title' "the guard reads the title (PR_NUMBER, set in the DIRTY block)"

# The prose rule as well, in the conflict-types list: on the Complex side.
RULES="$(awk '/^### Simple vs Complex Conflicts$/ { on = 1 } /^### For Simple Conflicts/ { exit } on' "$JUDGE_MD")"
[[ -n "$RULES" ]] || { echo "FATAL: could not find the Simple vs Complex Conflicts rules in judge-merge-conflicts.md" >&2; exit 1; }
SIMPLE="$(awk '/^\*\*Simple conflicts/ { on = 1 } on && /^$/ { exit } on' <<<"$RULES")"
COMPLEX="$(awk '/^\*\*Complex conflicts/ { on = 1 } on && /^$/ { exit } on' <<<"$RULES")"
[[ -n "$SIMPLE" && -n "$COMPLEX" ]] || { echo "FATAL: could not find the simple and complex lists" >&2; exit 1; }
for needle in 'chore(loom): resync installed Loom to v' 'chore: resync installed Loom surfaces'; do
    assert_contains "$COMPLEX" "$needle" "the complex list names the resync title pattern: $needle"
    assert_not_contains "$SIMPLE" 'resync installed Loom' "and the simple list does not"
done

echo "the generated skill twin"
assert_eq "$JGATE" "$(nth_gate "$JUDGE_SKILL" 1 "$JUDGE_MARK" "$JUDGE_END")" "loom-judge/references/judge-merge-conflicts.md carries the same guard"
assert_eq 1 "$(grep -cF -- "$JUDGE_MARK" "$JUDGE_SKILL")" "exactly once"

# jguard <label> -- run the SHIPPED judge guard with gh stubbed, as the recipe
# does once the DIRTY block has set PR_NUMBER. Prints its exit code; output
# lands in jguard-<label>.out/.err.
jguard() {
    : > "$STUB_GH_LOG"
    # shellcheck disable=SC2034  # PR_NUMBER is read inside the eval'd guard
    ( cd "$PR" && export PATH="$STUB_BIN:$PATH" && PR_NUMBER=9 && eval "$JGATE" ) >"$WORKDIR/jguard-$1.out" 2>"$WORKDIR/jguard-$1.err"
    echo $?
}
jerr() { cat "$WORKDIR/jguard-$1.err"; }

echo "a resync PR is never hand-resolved, under either resync title"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
assert_eq 1 "$(jguard resync-daemon)" "daemon-form title: the guard stops the recipe"
assert_contains "$(jerr resync-daemon)" "COMPLEX conflict" "and calls it what it is"
assert_contains "$(jerr resync-daemon)" "Not hand-resolving" "and forbids the hand-resolution"
assert_contains "$(jerr resync-daemon)" "loom:merge-conflict" "and names the DIRTY fallback that routes to Doctor"
assert_eq "pr view 9 --json title --jq .title" "$(cat "$STUB_GH_LOG")" "having read only the title"
export STUB_TITLE='chore: resync installed Loom surfaces'
assert_eq 1 "$(jguard resync-versionless)" "versionless title: stopped too"
assert_contains "$(jerr resync-versionless)" "loom:merge-conflict" "and routed to Doctor the same way"

echo "a non-resync PR still takes the Simple path"
export STUB_TITLE='feat: add a widget'
assert_eq 0 "$(jguard nonresync)" "a non-resync title -> exit 0: the recipe carries on"
assert_eq "" "$(jerr nonresync)" "and says nothing"
N=0
for t in 'chore(loom): Install Loom v0.20.59 orchestration framework' 'Bump Repo Skills 1.0.0 -> 2.0.0' \
         'feat: resync installed Loom to v9.9.9'; do
    N=$((N + 1)); export STUB_TITLE="$t"
    assert_eq 0 "$(jguard "title-$N")" "not a Loom resync title: $t"
done

echo "fail closed: the title cannot be read"
export STUB_PR_RC=1
assert_eq 1 "$(jguard no-title)" "an unreadable title -> the guard stops (a resync PR cannot be ruled out)"
assert_contains "$(jerr no-title)" "cannot rule out a resync PR" "and says so"
unset STUB_PR_RC
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
assert_eq "" "$(grep -F 'tarball/' "$STUB_GH_LOG")" "no run fetched a release: Judge has no drift gate to run"

echo "#16136's claim that no role but Doctor handles resync-PR conflict repair is not repeated as written"
# shellcheck disable=SC2016  # the needle is the claim's literal text
for f in "$JUDGE_MD" "$JUDGE_SKILL" "$DOCTOR_MD" "$DOCTOR_SKILL"; do
    assert_not_contains "$(cat "$f")" 'neither role handles resync-PR conflict repair' \
        "$f does not carry it"
done

# =====================================================================
# 4. Judge's DIRTY block: the resync-title guard, the whole block run
# =====================================================================
# Section 3's guard stops the hand-resolution recipe. The DIRTY block around
# it still updated and pushed whenever `git merge origin/main` succeeded, and
# nothing in it compares the installed tree against the release a resync PR
# pins (#16226). So a resync PR now gets no update there either: the guard is
# the block's first step and sets GATE_OK=false -- the lever its merge and
# its push are both conditioned on -- which drops the block into its own
# fallback (changes-requested + loom:merge-conflict) for Doctor. Same
# discipline, the shipped text extracted and RUN, never retyped; and the run
# is the WHOLE block, in a hermetic repo of its own so the never-writes
# invariants at the end stay about Doctor's dry-run: a local bare origin a
# commit ahead of the PR branch (so the merge does succeed whenever the guard
# lets it run), a stub loom-daemon answering the three calls the block makes,
# and a stub post-verdict.sh logging the fallback's verdict write.
echo "judge's DIRTY block"
DIRTY_MARK='# Resync PR guard (#16226)'
DIRTY_END='# End resync PR guard (#16226)'
assert_eq 1 "$(grep -cF -- "$DIRTY_MARK" "$JUDGE_MD")" "judge-merge-conflicts.md carries the DIRTY-block guard exactly once"
assert_eq 1 "$(grep -cF -- "$DIRTY_END" "$JUDGE_MD")" "and closes it with its end marker"

# indented_block <file> <mark> <end> -- the one block from the line whose
# first non-blank text is <mark> through the line whose first non-blank text
# is <end>, inclusive, verbatim. The DIRTY block's guard sits inside an
# indented fence, so its marker is not at column 0 the way nth_gate requires.
indented_block() {
    awk -v m="$2" -v e="$3" '
        { t = $0; sub(/^[[:space:]]+/, "", t) }
        !ing && index(t, m) == 1 { ing = 1 }
        ing { print }
        ing && index(t, e) == 1 { exit }
    ' "$1"
}
DGUARD="$(indented_block "$JUDGE_MD" "$DIRTY_MARK" "$DIRTY_END")"
[[ -n "$DGUARD" ]] || { echo "FATAL: could not extract the DIRTY-block guard from judge-merge-conflicts.md" >&2; exit 1; }
assert_contains "$DGUARD" "$DIRTY_END" "the block runs marker to end marker"
if ! bash -n <(printf '%s\n' "$DGUARD"); then
    echo "FATAL: the shipped guard is not valid bash" >&2
    exit 1
fi
pass "the shipped guard parses as bash"
# trim <text> -- <text> without its leading whitespace
trim() { local s="$1"; printf '%s\n' "${s#"${s%%[![:space:]]*}"}"; }
assert_eq "$(trim "$(case_line "$GATE")")" "$(trim "$(case_line "$DGUARD")")" \
    "the guard keys on exactly the two title patterns Doctor's gate does"

# Placement: the one bash fence holding the guard is the DIRTY block; the
# guard is its first step after GATE_OK=true; the merge/rebase, the push and
# the fallback all follow it, and the first two stay conditioned on GATE_OK --
# the lever the guard pulls. (The needles below are the block's literal text.)
DF="$(nth_fence_with "$JUDGE_MD" "$DIRTY_MARK" 1)"
[[ -n "$DF" ]] || { echo "FATAL: the guard is not inside a bash fence" >&2; exit 1; }
assert_eq "" "$(nth_fence_with "$JUDGE_MD" "$DIRTY_MARK" 2)" "and no second fence carries it"
# shellcheck disable=SC2016
assert_contains "$DF" 'if [ "$MERGE_STATE" = "DIRTY" ]; then' "that fence is the DIRTY block"
GOK="$(line_of "$DF" 'GATE_OK=true')"
DGL="$(line_of "$DF" "$DIRTY_MARK")"
DGLE="$(line_of "$DF" "$DIRTY_END")"
MERGE="$(line_of "$DF" 'git merge --no-ff')"
PUSH="$(line_of "$DF" 'git push')"
assert_eq yes "$( [[ -n "$GOK" && -n "$DGL" && -n "$DGLE" && -n "$MERGE" && -n "$PUSH" \
                    && "$GOK" -lt "$DGL" && "$DGL" -lt "$DGLE" && "$DGLE" -lt "$MERGE" && "$MERGE" -lt "$PUSH" ]] && echo yes || echo no )" \
    "GATE_OK=true, the guard, the merge/rebase, the push: in that order"
# nth_line <text> <n> -- line <n> of <text>; empty when out of range.
nth_line() { [[ "$2" -ge 1 ]] && sed -n "${2}p" <<<"$1"; }
MERGE_OPEN="$(trim "$(nth_line "$DF" $((MERGE - 1)))")"
MERGE_CLOSE="$(trim "$(nth_line "$DF" $((MERGE + 1)))")"
# shellcheck disable=SC2016
assert_eq yes "$( [[ "$MERGE_OPEN" == 'if [ "$GATE_OK" = true ]; then' && "$MERGE_CLOSE" == 'fi' ]] && echo yes || echo no )" \
    "the merge/rebase sits inside its own if-GATE_OK-true: it runs only while GATE_OK is true"
# shellcheck disable=SC2016
assert_eq yes "$( [[ "$(trim "$(grep -F -- 'git push origin "HEAD:$BRANCH"' <<<"$DF")")" == 'if [ "$GATE_OK" = true ] && '* ]] && echo yes || echo no )" \
    "and so does the push"
# shellcheck disable=SC2016
FALLBACK="$(line_of "$DF" 'post-verdict.sh $PR_NUMBER changes-requested')"
assert_eq yes "$( [[ -n "$FALLBACK" && "$PUSH" -lt "$FALLBACK" ]] && echo yes || echo no )" \
    "the block keeps its fallback (changes-requested via post-verdict.sh) after the push"
assert_contains "$DF" 'gh pr edit $PR_NUMBER --add-label "loom:merge-conflict"' \
    "which routes the PR to Doctor with loom:merge-conflict"

echo "the generated skill twin"
assert_eq "$DGUARD" "$(indented_block "$JUDGE_SKILL" "$DIRTY_MARK" "$DIRTY_END")" "loom-judge/references/judge-merge-conflicts.md carries the same guard"
assert_eq 1 "$(grep -cF -- "$DIRTY_MARK" "$JUDGE_SKILL")" "exactly once"

# The hermetic repo: the PR branch one commit past base, origin/main one
# commit past that, so the block's `git merge origin/main` succeeds whenever
# the guard lets it run.
DWORK="$WORKDIR/dirty"
DORIGIN="$DWORK/origin.git"
git init -q --bare "$DORIGIN"
DCONS="$DWORK/pr-9"
git init -q -b main "$DCONS"
DCONS="$(cd "$DCONS" && pwd -P)"  # the block compares `pwd -P` with WORKTREE_ABS
mkdir -p "$DCONS/.loom/scripts"
printf 'base\n' > "$DCONS/README"
# post-verdict.sh is the repo's own script: a stub stands in for it and logs
# the fallback's verdict write.
STUB_PV_LOG="$WORKDIR/post-verdict.log"
cat > "$DCONS/.loom/scripts/post-verdict.sh" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$STUB_PV_LOG"
STUB
chmod +x "$DCONS/.loom/scripts/post-verdict.sh"
git -C "$DCONS" add -A >/dev/null 2>&1
git -C "$DCONS" commit -qm "base" >/dev/null 2>&1
git -C "$DCONS" remote add origin "$DORIGIN"
git -C "$DCONS" push -q origin main 2>/dev/null
git -C "$DCONS" checkout -q -b pr-branch
git -C "$DCONS" commit -q --allow-empty -m "pr work" >/dev/null 2>&1
PR_HEAD="$(git -C "$DCONS" rev-parse HEAD)"
git -C "$DCONS" push -q origin pr-branch 2>/dev/null
git -C "$DCONS" checkout -q main
git -C "$DCONS" commit -q --allow-empty -m "main advances" >/dev/null 2>&1
MAIN_HEAD="$(git -C "$DCONS" rev-parse HEAD)"
git -C "$DCONS" push -q origin main 2>/dev/null
git -C "$DCONS" checkout -q pr-branch

# The block's three loom-daemon calls, answered: merge mode, rebase-guard
# silent, lease held. First on PATH, ahead of section 2's "older binary" stub.
STUB_LD_LOG="$WORKDIR/loom-daemon.log"
STUB_BIN2="$WORKDIR/bin2"
mkdir -p "$STUB_BIN2"
cat > "$STUB_BIN2/loom-daemon" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$STUB_LD_LOG"
case "$1 $2" in
    "branch-update strategy") exit 1 ;;  # unknown = merge, the block's default
    "forge rebase-guard") exit 1 ;;      # no answer: the block lets rc 1 through
    "lease pr") exit 0 ;;                # `lease pr fence`: lease held
esac
echo "stub loom-daemon: unexpected invocation: $*" >&2; exit 99
STUB
chmod +x "$STUB_BIN2/loom-daemon"
export STUB_PV_LOG STUB_LD_LOG

# dguard <label> -- run the SHIPPED guard alone with gh stubbed, GATE_OK=true
# as the block has just set it; prints the GATE_OK it leaves behind (its
# stderr lands in dguard-<label>.err).
dguard() {
    : > "$STUB_GH_LOG"
    ( cd "$DCONS" && export PATH="$STUB_BIN:$PATH" && PR_NUMBER=9 GATE_OK=true && eval "$DGUARD" && printf '%s' "$GATE_OK" ) 2>"$WORKDIR/dguard-$1.err"
}
dgerr() { cat "$WORKDIR/dguard-$1.err"; }

# dblock <label> -- run the SHIPPED block, the whole fence, with gh and
# loom-daemon stubbed, as Judge runs it once the setup fence above it has set
# PR_NUMBER and MERGE_STATE. Prints its exit code; output lands in
# dblock-<label>.out/.err.
dblock() {
    : > "$STUB_GH_LOG"; : > "$STUB_PV_LOG"; : > "$STUB_LD_LOG"
    # shellcheck disable=SC2034  # read inside the eval'd block
    ( cd "$DCONS" && export PATH="$STUB_BIN2:$STUB_BIN:$PATH" && PR_NUMBER=9 MERGE_STATE=DIRTY WORKTREE_PR=9 WORKTREE_ABS="$DCONS" VERDICT_SHA="$PR_HEAD" && eval "$DF" ) >"$WORKDIR/dblock-$1.out" 2>"$WORKDIR/dblock-$1.err"
    echo $?
}
derr() { cat "$WORKDIR/dblock-$1.err"; }

echo "the guard's lever: GATE_OK"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
assert_eq false "$(dguard resync-daemon)" "daemon-form title: the guard lowers GATE_OK"
assert_contains "$(dgerr resync-daemon)" "Not updating" "and says so"
assert_contains "$(dgerr resync-daemon)" "loom:merge-conflict" "and names the fallback that routes to Doctor"
assert_eq "pr view 9 --json title --jq .title" "$(cat "$STUB_GH_LOG")" "having read only the title"
export STUB_TITLE='chore: resync installed Loom surfaces'
assert_eq false "$(dguard resync-versionless)" "versionless title: lowered too"
export STUB_PR_RC=1
assert_eq false "$(dguard no-title)" "an unreadable title: lowered too (a resync PR cannot be ruled out)"
assert_contains "$(dgerr no-title)" "cannot rule out a resync PR" "and says so"
unset STUB_PR_RC
export STUB_TITLE='feat: add a widget'
assert_eq true "$(dguard nonresync)" "a non-resync title -> GATE_OK untouched"
assert_eq "" "$(dgerr nonresync)" "and says nothing"
N=0
for t in 'chore(loom): Install Loom v0.20.59 orchestration framework' 'Bump Repo Skills 1.0.0 -> 2.0.0' \
         'feat: resync installed Loom to v9.9.9'; do
    N=$((N + 1)); export STUB_TITLE="$t"
    assert_eq true "$(dguard "title-$N")" "not a Loom resync title: $t"
done

# assert_not_updated <label> <title> -- the block ran on <title> and changed
# nothing: no merge, no push, the fallback's verdict and labels instead.
assert_not_updated() {
    assert_eq 0 "$(dblock "$1")" "$2: the block completes through its fallback"
    assert_eq "$PR_HEAD" "$(git -C "$DCONS" rev-parse HEAD)" "  the branch was not merged"
    assert_eq "$PR_HEAD" "$(git -C "$DORIGIN" rev-parse refs/heads/pr-branch)" "  nothing was pushed"
    assert_contains "$(cat "$STUB_PV_LOG")" "9 changes-requested $PR_HEAD" "  the fallback posted changes-requested through post-verdict.sh"
    assert_contains "$(cat "$STUB_GH_LOG")" 'pr edit 9 --add-label loom:merge-conflict' \
        "  with only the conflict companion label applied by the caller"
    assert_not_contains "$(cat "$STUB_GH_LOG")" 'pr comment' "  and no 'automatically updated' comment"
}

echo "the block, run: a resync PR is not updated and goes to Doctor"
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'
assert_not_updated resync-daemon "daemon-form title"
export STUB_TITLE='chore: resync installed Loom surfaces'
assert_not_updated resync-versionless "versionless title"
export STUB_PR_RC=1
assert_not_updated no-title "unreadable title"
assert_contains "$(derr no-title)" "cannot rule out a resync PR" "  and says so"
unset STUB_PR_RC
export STUB_TITLE='chore(loom): resync installed Loom to v0.20.59'

echo "the block, run: any other PR still gets the automated update"
export STUB_TITLE='feat: add a widget'
assert_eq 0 "$(dblock nonresync)" "a non-resync title: the block runs to completion"
assert_eq "$PR_HEAD" "$(git -C "$DCONS" rev-parse HEAD^1)" "the branch got the merge: its first parent is the PR head"
assert_eq "$MAIN_HEAD" "$(git -C "$DCONS" rev-parse HEAD^2)" "its second parent is origin/main"
assert_eq "$(git -C "$DCONS" rev-parse HEAD)" "$(git -C "$DORIGIN" rev-parse refs/heads/pr-branch)" "and the push landed it on the remote branch"
assert_contains "$(cat "$STUB_GH_LOG")" 'pr comment 9 --body' "with the automated-update comment"
assert_eq "" "$(cat "$STUB_PV_LOG")" "and no verdict was posted"
assert_eq "" "$(grep -F 'pr edit' "$STUB_GH_LOG")" "and no verdict labels were written"

# The dry-run never writes: across every run above, no commit was made, the
# working trees stayed clean (a written .resync-in-progress marker or a synced
# file would show), no staging worktree was left registered, and -- #16171 --
# every run's own $TMPDIR is empty again: on pass, on drift and on every
# "cannot run" abort after the scratch directory exists, and nothing at all
# created on the paths that stop before it.
assert_eq "$HEAD_BEFORE" "$(git -C "$PR" rev-parse HEAD)" "no gate run committed anything"
assert_eq "" "$(git -C "$CONS" status --short)" "the primary checkout is untouched"
assert_eq "" "$(git -C "$PR" status --short)" "and so is the PR head's working tree"
assert_eq 2 "$(git -C "$CONS" worktree list | awk 'END {print NR}')" "no staging worktree was left behind"
for run_tmp in "$WORKDIR"/tmp-*; do
    assert_eq "" "$(ls -A "$run_tmp")" "${run_tmp##*/}: no scratch directory left in \$TMPDIR"
done

echo
echo "Ran $TESTS_RUN, failed $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]]
