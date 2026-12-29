#!/usr/bin/env bash
# land-resync-commit.sh - Conservatively land a "chore: resync installed Loom
# surfaces" change onto the PRIMARY clone's default branch (#6646).
#
# Background: `resync-installed.sh` never commits or pushes anything itself
# (see its own header) -- it only refreshes the installed `.loom/` /
# `.claude/commands/loom/` copies and, when the tree ends up dirty with only
# that output, PRINTS a suggested `git add && git commit` command. Before this
# script existed, actually LANDING that commit onto the primary clone's
# default branch was ad hoc agent behavior with no documented, safe recipe --
# and the natural-seeming approach (commit, then `git pull --rebase` /
# `git rebase origin/<default>` to reconcile with a moved origin, then push)
# is exactly what went wrong on 2026-09-15: an operator had just
# fast-forward-landed a not-yet-pushed local commit in the primary clone when
# a sweep committed its own resync change on top, rebased local `main` onto
# `origin/main` (which had gained several merged PRs), silently re-creating
# the operator's commit under a new SHA, and bypass-pushed the result past
# branch-protection required-checks. Nothing was lost (the recreated commit
# has identical content), but the operator's recorded SHA vanished from `git
# log`, a bypass push happened from automation, and establishing this was
# benign took a reflog read.
#
# That bypass push was NOT a `--force` push. It was a plain post-rebase
# `git push` that GitHub ACCEPTED -- because the pushing identity (the
# operator's own account / the fleet App, admin on the repo) is on the
# ruleset's bypass list -- and merely reported on stderr as
# `remote: Bypassed rule violations for refs/heads/main:`. A plain push is
# therefore only "rejected outright by branch protection" for an identity
# WITHOUT bypass rights; for one with them it goes straight through, and a
# script that discards push stderr on success never notices.
#
# This script replaces the ad hoc recipe with a deterministic, conservative
# one: it NEVER rebases, NEVER force/bypass-pushes over a commit it did not
# author, and treats a bypass push as a failure rather than a success.
#
#   1. If the working tree in the primary checkout has no resync-managed dirt
#      AND the default branch has nothing ahead of origin, it is a no-op
#      (exit 0).
#   2. If the dirty set includes anything OUTSIDE the known resync-managed
#      surfaces (`.loom/hooks|scripts|roles|docs|bin|runtimes/`,
#      `.claude/commands/loom/`, and the handful of single-file targets
#      resync-installed.sh itself resyncs), it refuses to commit ANYTHING --
#      an unrelated (possibly operator) change must never be swept into a
#      "chore: resync" commit. One exception: the credential-bearing class
#      (`.loom/tokens/`, `.loom/accounts.env`, `.loom/api-keys/`,
#      `.loom/claude-config/`, `.loom/gh-config/`, `.loom/gh-config-by-owner/`
#      -- #7818/#8005) is never staged, and while UNTRACKED it never blocks the
#      commit either -- it is silently excluded, unconditionally, even if a
#      host's `.gitignore` is missing the corresponding entries. A credential
#      path that is already git-TRACKED is the opposite case and STOPS the run
#      (#8004): no ignore rule can apply to a tracked path, so excluding it
#      here would leave a live credential committed with nothing but a log
#      line to say so.
#   3. Otherwise it commits the resync-managed dirt (if any), fetches origin,
#      and inspects every commit the primary checkout's default branch now
#      has that origin does not:
#        - If ANY of those commits was NOT authored by this checkout's own
#          configured git identity (`git config user.email` -- the Loom
#          automation identity; see check-git-identity.sh) -- i.e. an
#          operator's own unpushed work -- it STOPS: the resync commit stays
#          local, nothing is pushed, nothing is rebased, nothing is forced.
#          This is the fix for the incident above: an operator's in-flight
#          commit is never silently rewritten to reconcile with origin.
#        - Otherwise every commit ahead is this checkout's own automation.
#          A re-run is idempotent here: if an EARLIER run committed the
#          resync but then failed before landing it (fetch failure, side
#          branch push failure), the next run finds a clean tree with that
#          Loom-authored commit still ahead of origin and lands it instead
#          of reporting "nothing to land" and stranding it.
#   4. Before attempting a direct push it asks the forge (GitHub only)
#      whether the default branch has an active `pull_request` /
#      `required_status_checks` rule or legacy branch protection. If it does,
#      the direct push is SKIPPED regardless of whether this identity could
#      bypass it -- a plain push from a bypass-capable identity is exactly the
#      incident shape above. The rules lookup FAILS CLOSED: a non-zero exit
#      (rate limit, 5xx, DNS, a token without rulesets read) or an
#      unparseable answer is treated as "protected", because a transient
#      REST failure must not turn into a bypass push. It fails OPEN only when
#      there is no `gh` on PATH or the forge is Gitea (LOOM_FORGE_TYPE=gitea)
#      -- and on a definitive "no rules" answer. Otherwise a plain `git push`
#      is attempted;
#      ordinary git push semantics make this fast-forward-only by
#      construction (rejected if origin has advanced), and its stderr is
#      inspected even on success: a `Bypassed rule violations` warning is
#      treated as a failure (exit 4, loudly) so a bypass push can never
#      happen silently again.
#   5. If the direct push was skipped or rejected, it does NOT retry with a
#      rebase or a forced push. It lands the commit via a short-lived branch
#      + PR instead: the STABLE side branch `chore/resync-installed` (so a
#      repeated fallback updates the one open PR through create-pr.sh's
#      adopt-existing check rather than opening a duplicate per run), pushed
#      with `--force-with-lease` (forcing a throwaway side branch is fine;
#      only the default branch is sacred), labeled `loom:review-requested`
#      so it enters the normal Judge queue. It then resets the primary
#      checkout's default branch back to origin's current tip so it never
#      sits diverged waiting on that PR. No local side branch is created or
#      left behind.
#
# See `.loom/docs/troubleshooting.md` -> "Landing a resync commit on the
# primary clone (#6646)" for the full policy, the conditions under which this
# script's caller (a sweep, a human operator) may run it, and the reflog
# recipe for telling "this script did its documented job" apart from
# "something unexpectedly rewrote my branch".
#
# Usage:
#   ./.loom/scripts/land-resync-commit.sh              # commit + land
#   ./.loom/scripts/land-resync-commit.sh --source <loom-checkout>  # same release as resync-installed.sh
#   ./.loom/scripts/land-resync-commit.sh --dry-run     # preview only
#   ./.loom/scripts/land-resync-commit.sh --allow-worktree  # see below
#
# Like resync-installed.sh (#4563), this ALWAYS resolves and operates on the
# PRIMARY checkout (via `git rev-parse --git-common-dir`), never a linked
# issue/PR worktree, and refuses to run from one unless --allow-worktree (or
# LOOM_RESYNC_ALLOW_WORKTREE=1) is given -- committing/pushing the default
# branch from a Builder's worktree is never the right call.
#
# Exit codes:
#   0 - Nothing to land, OR landed successfully (direct push, or via a
#       branch + PR when a direct push was skipped or rejected).
#   1 - Error: not a git repo, no resolvable default branch, wrong branch
#       checked out, non-resync dirt present, fetch failed, or the branch+PR
#       fallback itself failed (a PR-less pushed branch is reported so it can
#       be finished by hand). A commit made by this run stays local and is
#       picked up by the next run (see 3.).
#   2 - Usage error (bad argument).
#   3 - STOPPED on purpose: the resync was committed locally but NOT pushed,
#       because the primary checkout's default branch is ahead of origin by
#       one or more commits not authored by this checkout's own git identity
#       (presumed operator work). Nothing was rebased or force-pushed. A
#       human must reconcile (push, or rebase by hand) before the next
#       resync commit can land.
#   4 - BYPASS PUSH DETECTED: the direct push was accepted by the forge only
#       because this identity bypassed the default branch's protection rules
#       (the forge said so on stderr). The commit IS on origin -- this script
#       never force-pushes, so it does not undo it -- but the run is reported
#       as a failure so the bypass is never silent. Fix the identity/ruleset
#       (or whatever made the pre-check fail open: no `gh`, a Gitea forge).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
# shellcheck source=./lib/default-branch.sh
source "$SCRIPT_DIR/lib/default-branch.sh"

# ---------- output helpers (mirrors resync-installed.sh) ----------

if [[ -t 1 ]]; then
    RED='\033[0;31m'
    YELLOW='\033[1;33m'
    BLUE='\033[0;34m'
    NC='\033[0m'
else
    RED=''
    YELLOW=''
    BLUE=''
    NC=''
fi

err()  { printf '%bERROR: %s%b\n' "$RED" "$*" "$NC" >&2; }
warn() { printf '%bWARN: %s%b\n' "$YELLOW" "$*" "$NC" >&2; }
note() { printf '%b%s%b\n' "$BLUE" "$*" "$NC"; }

EXIT_OK=0
EXIT_ERROR=1
EXIT_USAGE=2
EXIT_STOPPED_FOREIGN_AHEAD=3
EXIT_BYPASS_PUSHED=4

RESYNC_COMMIT_SUBJECT="chore: resync installed Loom surfaces"
FALLBACK_BRANCH="chore/resync-installed"

usage() {
    # The header comment block above runs from line 2 to the first blank line;
    # keying on that blank line (rather than a hard-coded line range) means a
    # header edit can neither truncate nor overflow the help text.
    sed -n '2,/^$/p' "${BASH_SOURCE[0]:-$0}" | sed '$d' | sed 's/^# \{0,1\}//'
}

DRY_RUN=0
SOURCE_OVERRIDE=""
ALLOW_WORKTREE=0
[[ "${LOOM_RESYNC_ALLOW_WORKTREE:-}" == "1" ]] && ALLOW_WORKTREE=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --source)
            [[ -n "${2:-}" && -d "$2/defaults" ]] || { err "--source needs a Loom source checkout"; exit "$EXIT_USAGE"; }
            SOURCE_OVERRIDE="$(cd "$2" && pwd -P)" || exit "$EXIT_ERROR"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --allow-worktree)
            ALLOW_WORKTREE=1
            shift
            ;;
        -h | --help)
            usage
            exit "$EXIT_OK"
            ;;
        *)
            err "unknown argument: $1"
            err "Run with --help for usage."
            exit "$EXIT_USAGE"
            ;;
    esac
done

if ! git rev-parse --git-dir >/dev/null 2>&1; then
    err "Not inside a git repository."
    exit "$EXIT_ERROR"
fi

# ---------- resolve the PRIMARY checkout, refuse a linked worktree (#4563) ----------

REPO_ROOT=""
COMMON_DIR="$(git rev-parse --git-common-dir 2>/dev/null || true)"
if [[ -n "$COMMON_DIR" ]]; then
    case "$COMMON_DIR" in
        */.git) REPO_ROOT="${COMMON_DIR%/.git}" ;;
    esac
fi
if [[ -z "$REPO_ROOT" ]]; then
    REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || true)"
fi
if [[ -z "$REPO_ROOT" || ! -d "$REPO_ROOT/.git" ]]; then
    err "Could not resolve the repository root."
    exit "$EXIT_ERROR"
fi

abs_path() {
    local p="$1"
    [[ -d "$p" ]] || { printf '%s' "$p"; return 0; }
    (cd "$p" 2>/dev/null && pwd -P) || printf '%s' "$p"
}

WORKTREE_TOP="$(git rev-parse --show-toplevel 2>/dev/null || true)"
if [[ -n "$WORKTREE_TOP" && "$(abs_path "$WORKTREE_TOP")" != "$(abs_path "$REPO_ROOT")" ]]; then
    if [[ "$ALLOW_WORKTREE" -eq 1 ]]; then
        warn "Running from a linked worktree ($WORKTREE_TOP) — operating on the MAIN checkout at $REPO_ROOT (--allow-worktree)."
    else
        err "Refusing to run: invoked from a linked git worktree ($WORKTREE_TOP)."
        err "  This script commits and pushes the PRIMARY clone's default branch —"
        err "  never a Builder/issue worktree. Re-run from $REPO_ROOT, or pass"
        err "  --allow-worktree (or LOOM_RESYNC_ALLOW_WORKTREE=1) if you deliberately"
        err "  mean to operate on the main checkout from here."
        exit "$EXIT_ERROR"
    fi
fi

# ---------- resolve + verify the default branch ----------

DEFAULT_BRANCH_ERR_FILE="$(mktemp)"
DEFAULT_BRANCH="$(cd "$REPO_ROOT" && loom_default_branch 2>"$DEFAULT_BRANCH_ERR_FILE")"
_DB_RC=$?
if [[ $_DB_RC -ne 0 ]]; then
    err "Could not resolve the default branch: $(cat "$DEFAULT_BRANCH_ERR_FILE")"
    rm -f "$DEFAULT_BRANCH_ERR_FILE"
    exit "$EXIT_ERROR"
fi
rm -f "$DEFAULT_BRANCH_ERR_FILE"

# (#9106: loom_default_branch refuses an unsafe name at the source, and its
# failure is already handled above, so the `git fetch origin --
# "$DEFAULT_BRANCH"` below can never receive one.)

CURRENT_BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
if [[ "$CURRENT_BRANCH" != "$DEFAULT_BRANCH" ]]; then
    err "The primary checkout ($REPO_ROOT) is on '$CURRENT_BRANCH', not '$DEFAULT_BRANCH'."
    err "  land-resync-commit.sh only ever lands changes onto the default branch —"
    err "  check out '$DEFAULT_BRANCH' there first."
    exit "$EXIT_ERROR"
fi

# ---------- identify resync-managed dirt; refuse anything else ----------
#
# Mirrors the path-prefix allowlist resync-installed.sh's own
# collect_resync_dirt() uses for its printed suggestion (its
# _is_loom_pure_copy_surface_path() plus the single-file cases), so this
# script never stages (and commits) an unrelated -- possibly operator --
# change under the "chore: resync" message.
#
# #9345: `.agents/skills/*` and `.gitignore` were MISSING here while
# resync-installed.sh wrote both on every run -- `.agents/skills/*` via
# resync_agent_skills() (#8673) and `.gitignore` via the loom-daemon-managed
# block refresh (#4280). The result was that this script refused its own
# sibling's ordinary output as "non-resync dirt" on every repo those surfaces
# existed in, which is exactly the ad hoc hand-committing it was written
# (#6646) to eliminate. `.loom/biome.jsonc` / `.claude/biome.jsonc` (#6031)
# had drifted out the same way.
#
# The two lists cannot silently re-diverge: init/resync_surface_parity_tests.rs
# fails CI when a surface appears in one script's allowlist and not the other's.
#
# `.gitignore` is the one entry that is not purely Loom-owned (a consumer's own
# rules live in it alongside the managed block), so landing it can carry an
# unrelated .gitignore edit into the resync commit. That is accepted
# deliberately: the alternative -- refusing every resync that refreshed the
# managed block, i.e. all of them -- strands the block, and the block is where
# the credential ignore rules live, so stranding it is itself a security
# regression (#9046). The credential-class check below runs BEFORE this
# allowlist and is unaffected either way. `.github/labels.yml` (#11033) is
# co-owned the same way and accepted for the same reason: resync refreshes its
# Loom-managed label block, and a stranded block keeps declaring retired labels.
#
# #15519: `.loom/pricing.json` (the single-file rate card, #8177) was missing
# from BOTH lists at once, so the parity test had nothing to disagree about,
# while every resync that changed the rate card was refused here as
# "non-resync dirt".
#
# #15718: `.loom/README.md` (the destination-gated copy of
# `defaults/.loom-README.md`) joins the list with its sibling's own
# `collect_resync_dirt()` arm, so the parity test keeps the two equal.
#
# The .agents entries and the .loom/AGENTS.md backfill require additional
# evidence from their writers before staging.
is_resync_surface_path() {
    case "$1" in
        .loom/hooks/* | .loom/scripts/* | .loom/roles/* | .loom/docs/* | \
            .loom/bin/* | .loom/runtimes/* | .agents/skills/* | \
            .claude/commands/loom/* | .claude/agents/* | .claude/README.md | .claude/biome.jsonc | \
            .github/CONFIGURATION.md | .loom/README.md | .github/labels.yml | .loom/biome.jsonc | .loom/CLAUDE.md | \
            .loom/AGENTS.md | .loom/install-metadata.json | .gitattributes | .gitignore | .loom/pricing.json | .agents/hooks.json)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

# Git status reports installed paths. A pin can also use the report label.
loom_resync_path_pinned() {
    local root="$1" path="$2" rel
    [[ -f "$root/.loom/resync-ignore" ]] || return 1
    case "$path" in
        .agents/skills/*) rel="agents-skills/${path#.agents/skills/}" ;;
        .claude/agents/*|.claude/commands/loom/*) rel="${path#.claude/}" ;;
        .loom/*/*) rel="${path#.loom/}" ;;
        *) rel="$path" ;;
    esac
    loom_installed_path_pinned "$root" "$rel" "$path"
}

# Compare writer output (a release file or stdin) with the entry Git would
# commit. Both inputs pass through the installed path's clean filters. For
# staged changes also verify the index. Status alone cannot distinguish a
# distinct staged edit from a checkout with equivalent, filtered bytes.
matches_resync_file() {
    local path="$1" code="$2" source="${3:-}"
    local entry expected_mode disk_mode=100644 executable expected_oid worktree_oid
    entry="$(git --literal-pathspecs -C "$REPO_ROOT" ls-tree HEAD -- "$path")" || return 1
    case "$code" in
        '??'|'A '|'AM')
            [[ -z "$entry" ]] || return 1
            expected_mode=100644
            ;;
        ' M'|'M '|'MM')
            expected_mode="${entry%% *}"
            [[ "$expected_mode" == 100644 || "$expected_mode" == 100755 ]] || return 1
            ;;
        *) return 1 ;;
    esac

    # With core.fileMode=false Git preserves the tracked mode, and adds new
    # files as 100644. Otherwise sync_one may also set +x from its source.
    if [[ "$TRUST_FILEMODE" == true ]]; then
        if [[ -n "$source" && -x "$source" ]]; then
            expected_mode=100755
        fi
        executable="$(find "$REPO_ROOT/$path" -prune -perm -0100 -print)" || return 1
        if [[ -n "$executable" ]]; then
            disk_mode=100755
        fi
        [[ "$disk_mode" == "$expected_mode" ]] || return 1
    fi
    local input=(--stdin)
    if [[ -n "$source" ]]; then
        input=(-- "$source")
    fi
    expected_oid="$(git -C "$REPO_ROOT" hash-object --path="$path" "${input[@]}")" || return 1
    worktree_oid="$(git -C "$REPO_ROOT" hash-object --path="$path" -- "$path")" || return 1
    [[ "$worktree_oid" == "$expected_oid" ]] || return 1
    if [[ "$code" == [AM]* ]]; then
        entry="$(git --literal-pathspecs -C "$REPO_ROOT" ls-files --stage -- "$path")" || return 1
        [[ "${entry%%$'\t'*}" == "$expected_mode $expected_oid 0" ]] || return 1
    fi
}

# Recreate the writer's canonical merge from HEAD in working-tree form.
# The landing commit includes the whole file, including any repo-owned keys.
is_agents_hooks_resync() {
    local code="$1" path=.agents/hooks.json file="$REPO_ROOT/.agents/hooks.json"
    [[ -f "$file" && ! -L "$file" && ! -L "$REPO_ROOT/.agents" ]] || return 1
    [[ -f "$REPO_ROOT/.loom/hooks/guard-agy-bridge.sh" ]] || return 1
    case "$code" in
        '??'|'A '|'AM') printf '{}\n' ;;
        ' M'|'M '|'MM') git -C "$REPO_ROOT" cat-file --filters "HEAD:$path" ;;
        *) return 1 ;;
    esac | jq -es --indent 2 '
        select(length == 1) | .[0] | objects
        | {type: "command", command: "../.loom/hooks/guard-agy-bridge.sh"} as $hook
        | {PreToolUse: [{matcher: "*", hooks: [$hook]}], Stop: [$hook]} as $bundle
        | select(.["loom-guards"] != $bundle)
        | . + {"loom-guards": $bundle}
    ' | matches_resync_file "$path" "$code"
}

# Locate a candidate checkout. Its current files may belong to a different
# release than the one selected by the last resync's --source.
release_source_dir() {
    local source_root
    if [[ -n "$SOURCE_OVERRIDE" ]]; then
        printf '%s\n' "$SOURCE_OVERRIDE"
    elif [[ -d "$REPO_ROOT/defaults/hooks" || -d "$REPO_ROOT/defaults/scripts" ]]; then
        printf '%s\n' "$REPO_ROOT"
    elif [[ -f "$REPO_ROOT/.loom/loom-source-path" ]] \
        && source_root="$(cat "$REPO_ROOT/.loom/loom-source-path")" \
        && [[ -n "$source_root" && ( -d "$source_root/defaults/hooks" || -d "$source_root/defaults/scripts" ) ]]; then
        printf '%s\n' "$source_root"
    elif [[ -f "$REPO_ROOT/.loom/install-metadata.json" ]] \
        && source_root="$(jq -er '.loom_source | strings | select(length > 0)' "$REPO_ROOT/.loom/install-metadata.json" 2>/dev/null)" \
        && [[ -d "$source_root/defaults/hooks" || -d "$source_root/defaults/scripts" ]]; then
        printf '%s\n' "$source_root"
    fi
}

# Reuse the source-free writer in a disposable workspace. It verifies the
# release before applying. Match its resulting stamp to the installation so
# a different installed binary cannot supply evidence for this resync.
# requires-daemon: resync-payload optional
materialize_embedded_defaults() {
    local dest="$1" installed_stamp
    local metadata=.loom/install-metadata.json
    local daemon="${LOOM_DAEMON_BIN:-$(command -v loom-daemon || echo "${LOOM_DAEMON_BIN_DIR:-$HOME/.local/bin}/loom-daemon")}"
    installed_stamp="$(jq -ce '[.loom_version, .loom_commit] | select(all(.[]; type == "string" and length > 0))' \
        "$REPO_ROOT/$metadata" 2>/dev/null)" || return 1
    mkdir -p "$dest/.loom" && printf '{}\n' > "$dest/$metadata" || return 1
    # The daemon refreshes a present guide. An empty seed supplies no proof
    # if this release lacks the template or leaves the guide untouched.
    : > "$dest/.loom/AGENTS.md" || return 1
    "$daemon" resync-payload --workspace "$dest" >/dev/null 2>&1 || return 1
    [[ "$(jq -ce '[.loom_version, .loom_commit]' "$dest/$metadata" 2>/dev/null)" == "$installed_stamp" ]]
}

# Check out the recorded commit's skills and guide into the scratch directory.
# A private index also works for a sparse or locally edited source checkout,
# without changing its index, branch or working files.
materialize_checkout_defaults() (
    local source_root="$1" dest="$2" recorded object git_dir
    recorded="$(jq -er '.loom_commit | strings' "$REPO_ROOT/.loom/install-metadata.json" 2>/dev/null)" || return 1
    [[ "$recorded" =~ ^[0-9a-f]{4,64}$ ]] || return 1
    object="$(git -C "$source_root" rev-parse --quiet --verify "$recorded^{commit}")" || return 1
    [[ "$object" == "$recorded"* ]] || return 1

    git_dir="$(git -C "$source_root" rev-parse --absolute-git-dir)" || return 1
    cd "$dest" || return 1
    # Use the recorded tree's attributes as well. checkout-index otherwise
    # falls back to .gitattributes in the source's current working tree.
    export GIT_DIR="$git_dir" GIT_INDEX_FILE="$PWD/release-index" GIT_WORK_TREE="$PWD"
    git read-tree "$object" || return 1
    git ls-files -z -- defaults/.agents/skills/ defaults/.loom/AGENTS.md \
        defaults/scripts/resync-installed.sh |
        git checkout-index --ignore-skip-worktree-bits -z --stdin || return 1
    [[ -d defaults/.agents/skills || -f defaults/.loom/AGENTS.md ]]
)

release_defaults() {
    local dest="$1" source_root
    source_root="$(release_source_dir)" || return 1
    if [[ -n "$source_root" ]]; then
        if [[ -n "$SOURCE_OVERRIDE" && ! -e "$REPO_ROOT/.loom/install-metadata.json" ]]; then
            # An unstamped install can explicitly identify the source it used.
            printf '%s\n' "$source_root/defaults"
            return 0
        fi
        if materialize_checkout_defaults "$source_root" "$dest"; then
            printf '%s\n' "$dest/defaults"
            return 0
        fi
    fi
    # Discovery may have found an old clone that lacks the recorded object.
    # The installed daemon can still prove its own release from its stamp.
    [[ -z "$SOURCE_OVERRIDE" ]] && materialize_embedded_defaults "$dest/payload" || return 1
    printf '%s\n' "$dest/payload"
}

is_guide_backfill() {
    local code="$1" path=.loom/AGENTS.md
    local template="$RELEASE_DEFAULTS/$path" file="$REPO_ROOT/$path"
    # The shell writer creates only a missing guide in an AGENTS.md install.
    # matches_resync_file also requires an addition to be absent from HEAD.
    [[ "$code" == '??' || "$code" == 'A ' || "$code" == 'AM' ]] || return 1
    [[ -f "$REPO_ROOT/AGENTS.md" && -f "$file" && ! -L "$file" && ! -L "$REPO_ROOT/.loom" ]] || return 1
    if [[ -z "$RELEASE_DEFAULTS" || ! -f "$template" || ! -s "$template" || -L "$template" ]]; then
        err "Cannot verify $path against the release. Use the daemon release or --source checkout that performed the resync."
        return 1
    fi
    # The writer copies the contents into a new regular, non-executable file.
    matches_resync_file "$path" "$code" < "$template" || return 1
    # Bind the staged blob to the verified bytes: re-reading the working file
    # at `git add` time would let a concurrent save slip in unverified content.
    GUIDE_VERIFIED_OID="$(git -C "$REPO_ROOT" hash-object -w --path="$path" -- "$template")" || return 1
}

# The ownership marker of a generated skill file, the line
# resync-installed.sh names as AGENT_SKILL_MARKER.
AGENT_SKILL_MARKER='<!-- loom-managed-skill -->'

# generated_skill_md [1]  (stdin: a file's bytes) -- succeed only when the
# bytes have the shape the generator writes. For a SKILL.md: `---` on line 1,
# the frontmatter closed by the next `---` line, and the marker as the WHOLE
# line right after it. With argument 1, for a page beside a SKILL.md: the
# marker as the whole line 1. This is resync-installed.sh's
# agent_skill_is_generated and no looser (#17962): a file that merely quotes
# the marker, in a fence or mid-line, is the consumer's. One trailing CR ends
# a line, so a CRLF copy still qualifies. As there, a final line needs no LF,
# NUL is mapped to a byte that matches nothing, a long line costs linear time,
# and all of stdin is read, so the producer of a large blob is not killed by
# SIGPIPE under pipefail. Read from stdin, so the HEAD blob needs no checkout.
generated_skill_md() {
    LC_ALL=C tr '\000' '\001' | LC_ALL=C awk -v page="${1:-0}" -v marker="$AGENT_SKILL_MARKER" '
        done { next }
        { sub(/\r$/, "") }
        page { found = ($0 == marker); done = 1; next }
        NR == 1 { done = ($0 != "---"); next }
        closed { found = ($0 == marker); done = 1; next }
        $0 == "---" { closed = 1 }
        END { exit !found }
    '
}

# The installer reads the checkout, the proof reads HEAD. Check the attributes
# alongside the blob and in the current checkout, where local rules can also
# apply. Line endings need no rule: a CR is tolerated.
checkout_keeps_bytes() {
    local root="$1" commit="$2" attrs scratch
    local -a query=(working-tree-encoding filter -- "$3")
    attrs="$(
        git -C "$root" check-attr "${query[@]}" || exit 1
        git -C "$root" check-attr --source="$commit" "${query[@]}" 2>/dev/null && exit 0
        [[ $? -eq 129 ]] || exit 1
        # Git before 2.40 lacks --source. Read the commit's attributes from
        # a private index, without running hooks or sharing index state.
        scratch="$(mktemp -d)" || exit 1
        [[ "$scratch" == /* ]] || scratch="$PWD/$scratch"
        trap 'rm -rf -- "$scratch"' EXIT
        export GIT_INDEX_FILE="$scratch/index"
        git -C "$root" -c core.hooksPath=/dev/null -c core.splitIndex=false -c core.fsmonitor=false \
            read-tree "$commit" || exit 1
        git -C "$root" check-attr --cached "${query[@]}"
    )" || return 1
    # Each lookup must report both attributes as unset or unspecified.
    LC_ALL=C awk '/: (unspecified|unset)$/ { ok++ } END { exit !(NR == 4 && ok == 4) }' <<<"$attrs"
}

# An unstamped --source is read from its working tree, which can lack files
# the release tracks (sparse checkout, skip-worktree). As in the installer, a
# Git source's index decides absence: succeed when it names <path below
# defaults/> (itself or, for a directory, anything under it) or an ancestor of
# it below .agents/skills, or cannot be read. A materialized release is
# complete on disk, so this never matches one.
source_index_names() {
    local path="defaults/$1" entries
    [[ -n "$SOURCE_OVERRIDE" && "$RELEASE_DEFAULTS" == "$SOURCE_OVERRIDE/defaults" ]] || return 1
    git -C "$SOURCE_OVERRIDE" rev-parse --git-dir >/dev/null 2>&1 || return 1
    entries="$(git -C "$SOURCE_OVERRIDE" --literal-pathspecs ls-files -- "$path")" || return 0
    [[ -z "$entries" ]] || return 0
    while path="${path%/*}" && [[ "$path" == defaults/.agents/skills/* ]]; do
        entries="$(git -C "$SOURCE_OVERRIDE" --literal-pathspecs ls-files -- "$path")" || return 0
        # Only an entry for the ancestor itself (a file or link), not the
        # files tracked under it.
        ! grep -qxF -- "$path" <<<"$entries" || return 0
    done
    return 1
}

is_agent_skill_resync() {
    local path="$1" code="$2"
    local file="$REPO_ROOT/$path" skill name dir parent page entry
    if [[ -z "$RELEASE_DEFAULTS" || ! -d "$RELEASE_DEFAULTS/.agents/skills" ]]; then
        err "Cannot verify $(printf '%q' "$path") against the release. Use the daemon release or --source checkout that performed the resync."
        return 1
    fi
    case "$code" in
        '??'|'A '|'AM'|' M'|'M '|'MM')
            [[ -f "$file" && ! -L "$file" && -f "$RELEASE_DEFAULTS/$path" ]] || return 1
            if [[ "$code" == ' M' || "$code" == M* ]]; then
                # An installed skill without the marker was detached by its owner.
                git --literal-pathspecs -C "$REPO_ROOT" grep -Fq "$AGENT_SKILL_MARKER" HEAD -- "$path" || return 1
            fi
            matches_resync_file "$path" "$code" "$RELEASE_DEFAULTS/$path"
            ;;
        ' D'|'D ')
            # retire_agent_skills removes two kinds of file under loom-*/, each
            # with a HEAD copy proven generated, in a skill release that itself
            # ships a generated skill: the skill's SKILL.md once the release has
            # no directory for it, and a page the release has no file for,
            # whether or not the skill still ships (#17871, #18031). It keeps a
            # nested SKILL.md. A page needs a release whose writer retires
            # pages: an older one kept them.
            name="${path#.agents/skills/}"
            name="${name%%/*}"
            dir=".agents/skills/$name"
            # `[`, not `[[`: exact comparisons even under Bash's nocasematch.
            [ "${name#loom-}" != "$name" ] || return 1
            if [ "$path" = "$dir/SKILL.md" ]; then
                page=0
                [[ ! -e "$RELEASE_DEFAULTS/$dir" && ! -L "$RELEASE_DEFAULTS/$dir" ]] || return 1
                ! source_index_names "$dir" || return 1
            else
                page=1
                # The installer walks only skill directories: a file sitting
                # directly in .agents/skills is not a page.
                [ "${path#"$dir/"}" != "$path" ] || return 1
                [ "${path##*/}" != SKILL.md ] || return 1
                [[ ! -e "$RELEASE_DEFAULTS/$path" && ! -L "$RELEASE_DEFAULTS/$path" ]] || return 1
                ! source_index_names "$path" || return 1
                # A checkout keeps the writer under scripts/, the embedded
                # payload under .loom/scripts/.
                grep -qsx 'retire_agent_skill_file() {' \
                    "$RELEASE_DEFAULTS/scripts/resync-installed.sh" \
                    "$RELEASE_DEFAULTS/.loom/scripts/resync-installed.sh" || return 1
                # The installer leaves alone a skill whose SKILL.md path holds
                # something other than a file.
                [[ ! -e "$REPO_ROOT/$dir/SKILL.md" || -f "$REPO_ROOT/$dir/SKILL.md" ]] || return 1
                # HEAD too: removing such a directory's last tracked file
                # removes the directory, and with it the sign of the skip.
                entry="$(git -C "$REPO_ROOT" --literal-pathspecs ls-tree HEAD -- "$dir/SKILL.md")" || return 1
                case "$entry" in '' | '100644 blob '* | '100755 blob '*) ;; *) return 1 ;; esac
                # It walks no linked directory, and keeps a page whose
                # directory the release replaced with a file or a link.
                parent="${path%/*}"
                while [[ "$parent" == */*/* ]]; do
                    [[ ! -L "$REPO_ROOT/$parent" && ! -L "$RELEASE_DEFAULTS/$parent" && ! -f "$RELEASE_DEFAULTS/$parent" ]] || return 1
                    parent="${parent%/*}"
                done
            fi
            [[ ! -e "$file" && ! -L "$file" ]] || return 1
            checkout_keeps_bytes "$REPO_ROOT" HEAD "$path" || return 1
            # A regular file only: the installer walks no symlink, and a
            # link's blob is its target text, which could pass the proof.
            case "$(git -C "$REPO_ROOT" --literal-pathspecs ls-tree HEAD -- "$path" 2>/dev/null)" in
                '100644 blob '* | '100755 blob '*) ;;
                *) return 1 ;;
            esac
            git -C "$REPO_ROOT" cat-file blob "HEAD:$path" 2>/dev/null | generated_skill_md "$page" || return 1
            for skill in "$RELEASE_DEFAULTS"/.agents/skills/loom-*/SKILL.md; do
                [[ -f "$skill" ]] && generated_skill_md < "$skill" && return 0
            done
            return 1
            ;;
        *) return 1 ;;
    esac
}

# #7818 / #8005: the credential-bearing path class -- the Claude OAuth token
# pool, the repo-local account source, the per-host API-key pool, the harness
# auth store, and the daemon-owned GH_CONFIG_DIR trees holding live GitHub App
# installation tokens. These must NEVER be staged by this script,
# belt-and-braces alongside the loom-daemon-managed .gitignore entries:
# checked UNCONDITIONALLY, before is_resync_surface_path(), so a host whose
# .gitignore is missing or stale still cannot have this script sweep a live
# credential into a commit. This is what let a resync commit on
# rjwalters/anvil (2026-08-23) carry a live installation token into a public
# repo -- is_resync_surface_path() alone was already allowlist-based (so this
# script itself never staged the leak), but a matching path here is silently
# EXCLUDED (like a retired pure-copy path) rather than treated as blocking
# FOREIGN dirt, so an untracked credential file never stops an otherwise-clean
# resync from landing.
#
# The list is declared ONCE, as CREDENTIAL_PATTERNS in
# loom-daemon/src/init/post_init.rs; this array is a machine-checked copy
# (init/credential_class_tests.rs fails CI if the two disagree). It cannot be
# read from the daemon at runtime: a consumer repo has no post_init.rs, and the
# installed binary is exactly what is stale on the hosts this guards (#7818).
# Contract (#9134): each entry, with any trailing `/` stripped, is a PREFIX of
# the path it protects -- covering the entry itself, everything under it (for
# a directory), and any sibling path that extends its final path component
# (e.g. a rename/backup like `tokens.bak-<ts>/` or `accounts.env.bak`, #9046).
# Deliberately over-inclusive rather than under-inclusive: a false positive
# here costs one extra untracked path, a false negative is a credential leak.
LOOM_CREDENTIAL_PATTERNS=(.loom/claude-config/ .loom/tokens/ .loom/accounts.env
    .loom/api-keys/ .loom/gh-config/ .loom/gh-config-by-owner/)
is_credential_leak_path() {
    local p
    for p in "${LOOM_CREDENTIAL_PATTERNS[@]}"; do
        [[ "$1" == "${p%/}"* ]] && return 0
    done
    return 1
}

# #8004: the state the #7818 incident actually left behind -- a credential path
# that is ALREADY TRACKED. Silently excluding that one would be strictly worse
# than the pre-#7818 behaviour: git applies no ignore rule to a tracked path
# (by design), so the credential stays committed and every `git add -A` /
# `git add .loom` elsewhere in this checkout keeps staging each freshly-minted
# token -- while the only loud signal (the old FOREIGN-dirt refusal) has been
# downgraded to a log line. So the two cases are split at classification time:
# untracked -> excluded, non-blocking (#7818); tracked -> hard stop with
# remediation (below). Mirrors sweep_experiment.rs's sentinel_is_tracked()
# probe, which refuses a git-tracked canary sentinel the same way.
# Best-effort by construction: any git failure answers "not tracked", which is
# exactly the pre-#8004 (untracked) handling.
is_tracked_path() {
    git -C "$REPO_ROOT" ls-files --error-unmatch -- "$1" >/dev/null 2>&1
}

# Narrower than is_resync_surface_path(): the subset resync-installed.sh calls
# a "pure-copy surface" -- a directory whose every file is copied verbatim
# from a same-shaped defaults/ subdirectory (mirrors
# _is_loom_pure_copy_surface_path()). Only this subset can be "retired but
# unlisted" (#6613/#7336): a path matching the PATTERN with no defaults/
# counterpart today, because it was removed from defaults/ without ever being
# added to defaults/.loom-retired.list. Committing such a file would
# permanently ship dead code -- so it is excluded from the commit (left dirty,
# with a warning), the same as resync-installed.sh's own suggestion already
# does, rather than treated as blocking foreign dirt.
is_pure_copy_surface_path() {
    case "$1" in
        .loom/hooks/* | .loom/scripts/* | .loom/roles/* | .loom/docs/* | \
            .loom/runtimes/* | .loom/bin/*)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

# In the Loom source repo an untracked installed path is resync output only
# when the copy walk ships its source (#17592). The answer comes from the
# same inventory resync-installed.sh walks with (loom_source_ships in
# lib/install-metadata-json.sh), so a consumer's own file beside an untracked
# or ignored defaults/ copy is never committed. Loaded once, on first need;
# without the shared inventory nothing here is committed on a guess.
SOURCE_INVENTORY_READY=0
load_source_inventory() {
    [[ "$SOURCE_INVENTORY_READY" -eq 0 ]] || return 0
    # shellcheck source=./lib/install-metadata-json.sh
    if ! source "$SCRIPT_DIR/lib/install-metadata-json.sh" 2>/dev/null \
        || ! declare -F loom_source_ships >/dev/null 2>&1; then
        err "Cannot tell which files this Loom source ships: $SCRIPT_DIR/lib/install-metadata-json.sh is missing or predates the shared source inventory (#17592)."
        return 1
    fi
    # Read by the loom_source_* functions in the sourced lib.
    # shellcheck disable=SC2034
    LOOM_SOURCE_ROOT="$(CDPATH='' cd -P -- "$REPO_ROOT" && pwd -P)" || return 1
    LOOM_SOURCE_MODE="$(loom_source_mode)" || return 1
    if [[ "$LOOM_SOURCE_MODE" == git ]]; then
        loom_source_index_load || return 1
    fi
    SOURCE_INVENTORY_READY=1
}

# Preserve literal pathnames. Classify both ends of a rename independently
# so moving a pinned file cannot hide its deletion behind a managed destination.
STATUS_DIR="$(mktemp -d)" || exit "$EXIT_ERROR"
trap 'rm -rf -- "$STATUS_DIR"' EXIT
STATUS_FILE="$STATUS_DIR/status"
if ! git -C "$REPO_ROOT" status --porcelain=v1 --no-renames -z -uall > "$STATUS_FILE"; then
    err "Could not read the primary checkout's status."
    exit "$EXIT_ERROR"
fi

IS_LOOM_SOURCE_REPO=0
[[ -d "$REPO_ROOT/defaults/hooks" || -d "$REPO_ROOT/defaults/scripts" ]] && IS_LOOM_SOURCE_REPO=1

if [[ -f "$REPO_ROOT/.loom/resync-ignore" ]]; then
    # shellcheck source=./lib/installed-file-guard.sh
    source "$SCRIPT_DIR/lib/installed-file-guard.sh" || exit "$EXIT_ERROR"
fi
RELEASE_DEFAULTS=""
TRUST_FILEMODE="$(git -C "$REPO_ROOT" config --bool --default true --get core.fileMode)" || exit "$EXIT_ERROR"
RELEASE_PAYLOAD_CHECKED=0
RESYNC_PATHS=()
UNSTAGED_RESYNC_PATHS=()
GUIDE_VERIFIED_OID=""
FOREIGN_PATHS=()
RETIRED_PATHS=()
CREDENTIAL_PATHS=()
TRACKED_CREDENTIAL_PATHS=()
while IFS= read -r -d '' line; do
    code="${line:0:2}"
    # Intent-to-add has no staged blob. Validate and add its working copy
    # exactly as for an untracked file; AM still verifies the staged version.
    [[ "$code" != ' A' ]] || code='??'
    path="${line:3}"
    if is_credential_leak_path "$path"; then
        if is_tracked_path "$path"; then
            TRACKED_CREDENTIAL_PATHS+=("$path")
        else
            CREDENTIAL_PATHS+=("$path")
        fi
        continue
    fi
    if ! is_resync_surface_path "$path" || loom_resync_path_pinned "$REPO_ROOT" "$path"; then
        FOREIGN_PATHS+=("$path")
        continue
    fi
    if [[ "$RELEASE_PAYLOAD_CHECKED" -eq 0 && ( "$path" == .agents/skills/* || "$path" == .loom/AGENTS.md ) ]]; then
        RELEASE_PAYLOAD_CHECKED=1
        RELEASE_DEFAULTS="$(release_defaults "$STATUS_DIR")" || RELEASE_DEFAULTS=""
    fi
    case "$path" in
        .agents/hooks.json) is_agents_hooks_resync "$code" ;;
        .agents/skills/*)   is_agent_skill_resync "$path" "$code" ;;
        .loom/AGENTS.md)    is_guide_backfill "$code" ;;
    esac || {
        FOREIGN_PATHS+=("$path")
        continue
    }
    if [[ "$IS_LOOM_SOURCE_REPO" -eq 1 && "$code" == "??" ]] \
        && { is_pure_copy_surface_path "$path" || [[ "$path" == .claude/commands/loom/* || "$path" == .claude/agents/* ]]; }; then
        load_source_inventory || exit "$EXIT_ERROR"
        if ! loom_source_ships "$path"; then
            # Mirrors resync-installed.sh's staging recipe: an unshipped
            # pure-copy path is left out (retired, or the consumer's own
            # file); one among commands or agents is unrelated dirt.
            if is_pure_copy_surface_path "$path"; then
                RETIRED_PATHS+=("$path")
            else
                FOREIGN_PATHS+=("$path")
            fi
            continue
        fi
    fi
    RESYNC_PATHS+=("$path")
    # A staged deletion no longer has a path to add. Other index-only
    # changes are likewise ready to commit.
    [[ "${code:1:1}" == ' ' || "$path" == .loom/AGENTS.md ]] || UNSTAGED_RESYNC_PATHS+=("$path")
done < "$STATUS_FILE"
rm -rf -- "$STATUS_DIR"
trap - EXIT

if [[ "${#CREDENTIAL_PATHS[@]}" -gt 0 ]]; then
    warn "Excluded from the commit — never staged, even if .gitignore is missing/stale (#7818):"
    for p in "${CREDENTIAL_PATHS[@]}"; do
        printf -v p '%q' "$p"
        warn "    $p"
    done
    warn "  These are credential-bearing paths (token pool, account keys, harness auth,"
    warn "  GH_CONFIG_DIR trees — #8005) — host-local, never committed. If they show up"
    warn "  here your .gitignore is missing the entries loom-daemon's managed block"
    warn "  writes (loom-daemon update-gitignore repairs it)."
fi

if [[ "${#TRACKED_CREDENTIAL_PATHS[@]}" -gt 0 ]]; then
    err "Refusing to land: a credential-bearing path is already TRACKED by git (#8004/#8005):"
    for p in "${TRACKED_CREDENTIAL_PATHS[@]}"; do
        printf -v p '%q' "$p"
        err "    $p"
    done
    err "  This is NOT the untracked case above, and excluding it from this commit"
    err "  would fix nothing: git applies no .gitignore rule to a path that is"
    err "  already in the index, so the credential stays committed and every other"
    err "  'git add -A' / 'git add .loom' in this checkout keeps staging each"
    err "  freshly-minted token. Treat the credential as COMPROMISED — it is in"
    err "  the repository's history, which may be public."
    err "  Remediate, then re-run:"
    err "    1. git -C \"$REPO_ROOT\" rm --cached -r -- <path>   (untrack it; the file stays on disk)"
    err "    2. loom-daemon update-gitignore                  (restore the managed ignore entries)"
    err "    3. commit that removal, then ROTATE the credential (revoke/regenerate the"
    err "       GitHub App installation token, OAuth token or API key it holds)."
    exit "$EXIT_ERROR"
fi

if [[ "${#FOREIGN_PATHS[@]}" -gt 0 ]]; then
    err "Refusing to land: the working tree has non-resync dirt alongside resync output:"
    for p in "${FOREIGN_PATHS[@]}"; do
        printf -v p '%q' "$p"
        err "    $p"
    done
    err "  This script only ever commits the known resync-managed surfaces."
    err "  Resolve (or commit) the unrelated change yourself, then re-run."
    exit "$EXIT_ERROR"
fi

if [[ "${#RETIRED_PATHS[@]}" -gt 0 ]]; then
    warn "Excluded from the commit (matches a pure-copy-surface path but has no defaults/ counterpart today that the source ships -- presumed retired-but-unlisted, #6613/#7336, or the checkout's own file beside an untracked source copy, #17592):"
    for p in "${RETIRED_PATHS[@]}"; do
        printf -v p '%q' "$p"
        warn "    $p"
    done
    warn "  Add it to defaults/.loom-retired.list (or delete it) if it is genuinely retired."
fi

# ---------- git identity (needed to tell Loom's commits from an operator's) ----------

LOOM_IDENTITY_EMAIL=""
require_identity() {
    [[ -n "$LOOM_IDENTITY_EMAIL" ]] && return 0
    LOOM_IDENTITY_EMAIL="$(git -C "$REPO_ROOT" config user.email 2>/dev/null || true)"
    if [[ -z "$LOOM_IDENTITY_EMAIL" ]]; then
        err "git config user.email is not set in $REPO_ROOT — cannot tell a"
        err "  Loom-authored commit apart from an operator's without a configured"
        err "  identity. Configure one (see check-git-identity.sh) and re-run."
        exit "$EXIT_ERROR"
    fi
}

# ---------- commit (only when there is resync-managed dirt) ----------

RESYNC_SHA=""
if [[ "${#RESYNC_PATHS[@]}" -gt 0 ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
        # Each path is listed (#17432) so a preview shows exactly what would
        # be staged, as resync-installed.sh's --output recipe does.
        note "[dry-run] Would commit ${#RESYNC_PATHS[@]} resync-managed path(s) as '$RESYNC_COMMIT_SUBJECT':"
        for p in "${RESYNC_PATHS[@]}"; do
            printf '%b[dry-run]     %q%b\n' "$BLUE" "$p" "$NC"
        done
        note "[dry-run] then attempt to land it onto '$DEFAULT_BRANCH' (never rebasing, never force/bypass-pushing)."
        exit "$EXIT_OK"
    fi
    require_identity
    if [[ -n "$GUIDE_VERIFIED_OID" ]] \
        && ! git --literal-pathspecs -C "$REPO_ROOT" update-index --add --cacheinfo "100644,$GUIDE_VERIFIED_OID,.loom/AGENTS.md"; then
        err "Could not stage the verified .loom/AGENTS.md."
        exit "$EXIT_ERROR"
    fi
    if [[ "${#UNSTAGED_RESYNC_PATHS[@]}" -gt 0 ]] \
        && ! git --literal-pathspecs -C "$REPO_ROOT" add -- "${UNSTAGED_RESYNC_PATHS[@]}"; then
        err "Could not stage the resync paths."
        exit "$EXIT_ERROR"
    fi
    # GIT_REFLOG_ACTION is inline (not exported, so it never reaches
    # create-pr.sh): git writes `loom:resync: ...`, which the daemon's
    # out-of-band checkout detector (#11566) recognises as Loom's own.
    if ! GIT_REFLOG_ACTION="loom:resync" git -C "$REPO_ROOT" commit --quiet -m "$RESYNC_COMMIT_SUBJECT"; then
        err "git commit failed."
        exit "$EXIT_ERROR"
    fi
    RESYNC_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD)"
    note "land-resync-commit.sh: committed $RESYNC_SHA (${#RESYNC_PATHS[@]} path(s))."
else
    # No resync-managed dirt. That is NOT necessarily "nothing to land": an
    # earlier run may have committed the resync and then failed before landing
    # it (fetch failure, side branch push failure) -- the commit is still on
    # local <default>, ahead of origin. Fall through to the landing phase,
    # which decides from origin/<default>..HEAD (re-run idempotency).
    note "land-resync-commit.sh: no resync-managed surface is dirty — checking $DEFAULT_BRANCH for an already-committed resync ahead of origin."
fi

# ---------- fetch origin, then evaluate what's ahead (never rebase) ----------

FETCH_ERR_FILE="$(mktemp)"
PUSH_ERR_FILE="$(mktemp)"
trap 'rm -f "$FETCH_ERR_FILE" "$PUSH_ERR_FILE"' EXIT
if ! git -C "$REPO_ROOT" fetch --quiet origin -- "$DEFAULT_BRANCH" 2>"$FETCH_ERR_FILE"; then
    warn "Could not fetch origin/$DEFAULT_BRANCH: $(cat "$FETCH_ERR_FILE")"
    if [[ -n "$RESYNC_SHA" ]]; then
        warn "  The resync commit ($RESYNC_SHA) stays LOCAL, uncommitted-to-origin."
    fi
    warn "  Retry once network/forge access is restored — nothing was pushed or rebased;"
    warn "  the next run lands any Loom-authored commit still ahead of origin."
    exit "$EXIT_ERROR"
fi

AHEAD_SHAS="$(git -C "$REPO_ROOT" rev-list "origin/$DEFAULT_BRANCH..HEAD" 2>/dev/null || true)"
if [[ -z "$AHEAD_SHAS" ]]; then
    # Only reachable on the clean-tree path (after a commit there is always at
    # least one commit ahead).
    note "land-resync-commit.sh: nothing to land — origin/$DEFAULT_BRANCH already has everything on $DEFAULT_BRANCH."
    exit "$EXIT_OK"
fi

require_identity
FOREIGN_COMMITS=()
LOOM_COMMITS=()
while IFS= read -r sha; do
    [[ -z "$sha" ]] && continue
    author_email="$(git -C "$REPO_ROOT" log -1 --format='%ae' "$sha")"
    if [[ "$author_email" != "$LOOM_IDENTITY_EMAIL" ]]; then
        FOREIGN_COMMITS+=("$sha")
    else
        LOOM_COMMITS+=("$sha")
    fi
done <<< "$AHEAD_SHAS"

if [[ "${#FOREIGN_COMMITS[@]}" -gt 0 ]]; then
    if [[ "${#LOOM_COMMITS[@]}" -eq 0 ]]; then
        # Clean tree, and everything ahead is someone else's (an operator's
        # unpushed work). Nothing of Loom's to land; leave it exactly as is.
        note "land-resync-commit.sh: nothing to land — the ${#FOREIGN_COMMITS[@]} commit(s) ahead of origin/$DEFAULT_BRANCH are not Loom-authored (operator work); leaving them untouched."
        exit "$EXIT_OK"
    fi
    note ""
    if [[ -n "$RESYNC_SHA" ]]; then
        note "land-resync-commit.sh: resync committed, NOT pushed: ${#FOREIGN_COMMITS[@]} operator commit(s) ahead of origin/$DEFAULT_BRANCH:"
    else
        note "land-resync-commit.sh: a previously committed resync is still NOT pushed: ${#FOREIGN_COMMITS[@]} operator commit(s) ahead of origin/$DEFAULT_BRANCH:"
    fi
    for sha in "${FOREIGN_COMMITS[@]}"; do
        note "    $(git -C "$REPO_ROOT" log -1 --format='%h %an <%ae> %s' "$sha")"
    done
    note "  This script never rebases or force/bypass-pushes over commits it did not"
    note "  author. Push, reconcile, or rebase these by hand — see"
    note "  .loom/docs/troubleshooting.md \"Landing a resync commit on the primary"
    note "  clone (#6646)\"."
    exit "$EXIT_STOPPED_FOREIGN_AHEAD"
fi

LAND_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD)"
if [[ -z "$RESYNC_SHA" ]]; then
    note "land-resync-commit.sh: found ${#LOOM_COMMITS[@]} Loom-authored commit(s) ahead of origin/$DEFAULT_BRANCH from an earlier run — landing them:"
    for sha in "${LOOM_COMMITS[@]}"; do
        note "    $(git -C "$REPO_ROOT" log -1 --format='%h %s' "$sha")"
    done
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
    note "[dry-run] Would land $LAND_SHA onto '$DEFAULT_BRANCH' (direct push if the branch is unprotected, else a '$FALLBACK_BRANCH' branch + PR; never rebasing, never force/bypass-pushing)."
    exit "$EXIT_OK"
fi

# ---------- branch-protection pre-check (GitHub only; fails CLOSED on error) ----------
#
# Returns 0 ("protected: do NOT direct-push") when the forge reports an active
# pull_request / required_status_checks rule (rulesets API) or legacy branch
# protection with PR reviews / status checks on the default branch -- AND
# whenever the rulesets call itself fails (non-zero exit: rate limit, 5xx,
# DNS, a token without rulesets read) or answers something unparseable. A
# failed lookup is deliberately NOT the same as "no rules": on a repo whose
# pushing identity is on the bypass list, treating an API hiccup as
# "unprotected" would reproduce the exact incident this script exists to
# prevent (the post-push bypass check below only makes it loud, not
# prevented). Returns 1 (fail-open, a plain push is attempted) ONLY when
# there is no `gh` on PATH, the forge is Gitea, or the forge definitively
# answers "no rules" and the legacy /protection lookup is negative (its 404
# means "not protected"). The point of asking at all: for an identity on the
# ruleset's bypass list, GitHub ACCEPTS a plain push to a protected branch
# and only warns on stderr -- so "the push was rejected" is not a signal we
# can rely on to route protected branches to the PR path (#6646).
PROTECTION_SOURCE=""
default_branch_requires_pr() {
    case "$(printf '%s' "${LOOM_FORGE_TYPE:-}" | tr '[:upper:]' '[:lower:]')" in
        gitea) return 1 ;;
    esac
    command -v gh >/dev/null 2>&1 || return 1
    local rule_types
    if ! rule_types="$(cd "$REPO_ROOT" && gh api "repos/{owner}/{repo}/rules/branches/$DEFAULT_BRANCH" --jq '.[].type' 2>/dev/null)"; then
        PROTECTION_SOURCE="rules API call failed — assumed protected, refusing to direct-push on GitHub (fail closed; #6646)"
        return 0
    fi
    if grep -qvE '^[A-Za-z0-9_]*$' <<< "$rule_types"; then
        PROTECTION_SOURCE="rules API answer unparseable — assumed protected, refusing to direct-push on GitHub (fail closed; #6646)"
        return 0
    fi
    if grep -qxE 'pull_request|required_status_checks' <<< "$rule_types"; then
        PROTECTION_SOURCE="ruleset rule(s): $(grep -xE 'pull_request|required_status_checks' <<< "$rule_types" | tr '\n' ' ' | sed 's/ $//')"
        return 0
    fi
    local legacy
    legacy="$(cd "$REPO_ROOT" && gh api "repos/{owner}/{repo}/branches/$DEFAULT_BRANCH/protection" \
        --jq '[.required_pull_request_reviews, .required_status_checks] | map(select(. != null)) | length' 2>/dev/null || true)"
    if [[ "$legacy" =~ ^[0-9]+$ && "$legacy" -gt 0 ]]; then
        PROTECTION_SOURCE="legacy branch protection (PR reviews / status checks required)"
        return 0
    fi
    return 1
}

# ---------- plain push (fast-forward-only by construction; never forced) ----------

if default_branch_requires_pr; then
    note "land-resync-commit.sh: origin/$DEFAULT_BRANCH is protected ($PROTECTION_SOURCE) — skipping the direct push:"
    note "  a bypass-capable identity would be let straight through with only a stderr warning (#6646)."
    note "  Landing via a short-lived branch + PR instead."
else
    if git -C "$REPO_ROOT" push origin "HEAD:$DEFAULT_BRANCH" 2>"$PUSH_ERR_FILE"; then
        if grep -qi 'bypass' "$PUSH_ERR_FILE"; then
            err "BYPASS PUSH DETECTED: the plain push of $LAND_SHA to origin/$DEFAULT_BRANCH was accepted only because"
            err "  this identity bypassed the branch's protection rules. The forge said:"
            while IFS= read -r l; do err "    $l"; done < "$PUSH_ERR_FILE"
            err "  The commit IS on origin/$DEFAULT_BRANCH — this script never force-pushes, so it is not undone here —"
            err "  but this run is a FAILURE: automation must never bypass-push (#6646). Fix the pushing identity /"
            err "  ruleset bypass list, or whatever made the branch-protection pre-check fail open (gh missing,"
            err "  a Gitea forge), before the next resync lands. See .loom/docs/troubleshooting.md"
            err "  \"Landing a resync commit on the primary clone (#6646)\"."
            exit "$EXIT_BYPASS_PUSHED"
        fi
        note "land-resync-commit.sh: pushed $LAND_SHA to origin/$DEFAULT_BRANCH."
        exit "$EXIT_OK"
    fi
    warn "Direct push to origin/$DEFAULT_BRANCH was rejected:"
    warn "$(cat "$PUSH_ERR_FILE")"
    warn "Never rebasing or force/bypass-pushing to reconcile — landing via a short-lived branch + PR instead."
fi

# ---------- branch + PR fallback (never a bypass push) ----------
#
# The side branch name is STABLE on purpose: after the reset below the next
# resync-installed.sh re-dirties the tree identically, so a host whose plain
# push is always refused (a non-bypass identity on a protected branch -- the
# very population this fallback exists for) would otherwise open a fresh PR
# per sweep. With one name, create-pr.sh's adopt-existing check converges every
# re-run on the single open PR, and --force-with-lease just moves that PR's
# head to the fresh commit. Forcing a throwaway side branch is fine; only the
# default branch is sacred.

BRANCH="$FALLBACK_BRANCH"
# Refresh the remote-tracking ref so the lease below compares against origin's
# CURRENT tip of the side branch (not a stale local notion of it). If origin
# has no such branch the lease must expect "absent", so drop any stale
# tracking ref too.
if ! git -C "$REPO_ROOT" fetch --quiet origin -- "+refs/heads/$BRANCH:refs/remotes/origin/$BRANCH" 2>/dev/null; then
    git -C "$REPO_ROOT" update-ref -d "refs/remotes/origin/$BRANCH" 2>/dev/null || true
fi
LEASE_SHA="$(git -C "$REPO_ROOT" rev-parse --verify --quiet "refs/remotes/origin/$BRANCH" 2>/dev/null || true)"
if ! git -C "$REPO_ROOT" push --quiet "--force-with-lease=refs/heads/$BRANCH:$LEASE_SHA" origin "HEAD:refs/heads/$BRANCH" 2>"$PUSH_ERR_FILE"; then
    err "Could not push fallback branch '$BRANCH': $(cat "$PUSH_ERR_FILE")"
    err "  The resync commit ($LAND_SHA) stays local on '$DEFAULT_BRANCH'; re-running this script retries the landing."
    exit "$EXIT_ERROR"
fi

# The commit is now safely on the pushed side branch — reset the primary
# checkout's default branch back to origin's tip so it never sits diverged,
# waiting on a PR that may take a while to merge. This is the ONE place this
# script writes a reset entry on the default branch (`loom:resync: updating
# HEAD` -- git drops the `moving to <rev>` text when GIT_REFLOG_ACTION is set;
# documented in troubleshooting.md's forensic recipe): it always directly
# follows the `loom:resync: chore: resync installed Loom surfaces` commit
# entry, and the commit it moves away from is on origin/<side branch>. The
# inline GIT_REFLOG_ACTION tags both, so #11566's classifier skips them.
GIT_REFLOG_ACTION="loom:resync" git -C "$REPO_ROOT" reset --hard "origin/$DEFAULT_BRANCH"

PR_BODY="Automated resync of installed Loom surfaces from \`defaults/\`.

Opened via a PR instead of a direct push because \`origin/$DEFAULT_BRANCH\` is
protected (or had already advanced) — land-resync-commit.sh never rebases or
force/bypass-pushes to reconcile. See \`.loom/docs/troubleshooting.md\` ->
\"Landing a resync commit on the primary clone (#6646)\"."

if PR_URL="$("$SCRIPT_DIR/create-pr.sh" \
    --title "$RESYNC_COMMIT_SUBJECT" \
    --body "$PR_BODY" \
    --label "loom:review-requested" \
    --base "$DEFAULT_BRANCH" --head "$BRANCH")"; then
    note "land-resync-commit.sh: opened $PR_URL (branch $BRANCH, loom:review-requested) — it lands through the normal review path."
    exit "$EXIT_OK"
fi

err "Pushed '$BRANCH' but could not open a PR for it. Open one by hand:"
err "  gh pr create --base $DEFAULT_BRANCH --head $BRANCH --label loom:review-requested --title '$RESYNC_COMMIT_SUBJECT'"
exit "$EXIT_ERROR"
