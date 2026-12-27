#!/usr/bin/env bash
# Test suite for defaults/hooks/hook-wiring.sh and the settings.json hook
# wirings that route through it (issue #7761).
#
# Usage: ./defaults/hooks/tests/test-hook-wiring.sh
#
# #7761: every PreToolUse hook entry used to end in `|| exit 0` — ALLOW — so a
# missing guard, a guard that had lost its executable bit, and a failed
# `git rev-parse --git-common-dir` all silently allowed the tool call with no
# stderr, no log line, and nothing to distinguish them from a guard that ran and
# decided to allow. This suite pins the replacement ladder:
#
#   rung 1  executable hook                 -> runs it (unchanged fast path)
#   rung 2  not a Loom workspace            -> silent allow (unchanged)
#   rung 3  present but not executable      -> runs it via `bash`, reports
#   rung 4  machine-level copy available    -> runs that (or stands down for an
#                                              already-wired user-scope entry)
#   rung 5  nothing anywhere                -> PreToolUse DENIES; other events
#                                              report loudly and allow
#
# plus the two properties the whole design rests on: the launcher NEVER exits
# non-zero, and no reachable path is silent inside a Loom workspace.
#
# Both subjects are resolved from the INSTALLED copy first (a Loom-installed
# consumer repo has no defaults/ tree at all), falling back to defaults/ for
# Loom's own source tree — the #6496 convention.
#
# Exit 0 = all pass, 1 = one or more failures.

set -uo pipefail

# Clear any inherited LOOM_PROJECT_ROOT so every fixture controls its own root
# instead of letting hook-wiring.sh resolve the caller's workspace (#16681).
unset LOOM_PROJECT_ROOT

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd)"

SRC_LAUNCHER="$REPO_ROOT/.loom/hooks/hook-wiring.sh"
[[ -r "$SRC_LAUNCHER" ]] || SRC_LAUNCHER="$REPO_ROOT/defaults/hooks/hook-wiring.sh"
SETTINGS="$REPO_ROOT/.claude/settings.json"

PASS=0
FAIL=0

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

ok()   { PASS=$((PASS + 1)); printf "  ${GREEN}✓${NC} %s\n" "$1"; }
bad()  { FAIL=$((FAIL + 1)); printf "  ${RED}✗${NC} %s\n" "$1"; [[ -n "${2:-}" ]] && printf "      %s\n" "$2"; }

assert_eq() { # <label> <expected> <actual>
    if [[ "$2" == "$3" ]]; then ok "$1"; else bad "$1" "expected [$2], got [$3]"; fi
}
assert_contains() { # <label> <needle> <haystack>
    if [[ "$3" == *"$2"* ]]; then ok "$1"; else bad "$1" "expected to contain [$2], got [$3]"; fi
}
assert_not_contains() { # <label> <needle> <haystack>
    if [[ "$3" != *"$2"* ]]; then ok "$1"; else bad "$1" "expected NOT to contain [$2], got [$3]"; fi
}

TMPROOT="$(mktemp -d)"
trap 'rm -rf "$TMPROOT"' EXIT

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

# new_workspace <name> [--plain]
#
# A git repo with .loom/hooks/hook-wiring.sh installed. `--plain` omits the
# whole .loom/ tree, i.e. a repo that does NOT use Loom.
new_workspace() {
    local ws="$TMPROOT/$1"; shift
    local plain=0
    [[ "${1:-}" == "--plain" ]] && plain=1
    mkdir -p "$ws"
    git init -q "$ws"
    if [[ "$plain" -eq 0 ]]; then
        mkdir -p "$ws/.loom/hooks" "$ws/.loom/logs"
        cp "$SRC_LAUNCHER" "$ws/.loom/hooks/hook-wiring.sh"
        chmod +x "$ws/.loom/hooks/hook-wiring.sh"
    fi
    printf '%s' "$ws"
}

# install_hook <dir> <name> [--noexec]
#
# A stand-in "guard" that proves it ran by echoing a sentinel plus whatever it
# received on stdin (so stdin passthrough is verifiable).
install_hook() {
    local dir="$1" name="$2" mode="${3:-}"
    mkdir -p "$dir"
    cat > "$dir/$name" <<'HOOK'
#!/usr/bin/env bash
printf 'RAN:%s STDIN:%s\n' "$(basename "$0")" "$(cat)"
exit 0
HOOK
    if [[ "$mode" == "--noexec" ]]; then chmod -x "$dir/$name"; else chmod +x "$dir/$name"; fi
}

# An empty machine checkout, so a fixture never accidentally resolves the real
# operator's ~/.local/share/loom copy of a hook.
EMPTY_HOME="$TMPROOT/empty-home"
EMPTY_LOOM_HOME="$TMPROOT/empty-loom-home"
mkdir -p "$EMPTY_HOME" "$EMPTY_LOOM_HOME"

# run_launcher <workspace> <event> <name> [env assignments...]
#
# Runs the launcher the way a settings.json entry does, from inside the
# workspace. Prints "<exit>|<stdout>|<stderr>".
run_launcher_at() { # <launcher> <workspace> <event> <name> [env assignments...]
    local launcher="$1" ws="$2" event="$3" name="$4"; shift 4
    local out err rc=0
    out="$TMPROOT/out.$$"; err="$TMPROOT/err.$$"
    ( cd "$ws" && env -u LOOM_PROJECT_ROOT HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" "$@" \
        bash "$launcher" "$event" "$name" ) \
        </dev/null >"$out" 2>"$err" || rc=$?
    printf '%s|%s|%s' "$rc" "$(cat "$out")" "$(cat "$err")"
}
run_launcher() { run_launcher_at "$1/.loom/hooks/hook-wiring.sh" "$@"; }

field() { printf '%s' "$1" | cut -d'|' -f"$2"; }

# macOS readlink(1) on any runner (#16817): macOS ships `stat` under the
# name, and it appends the tool's newline only to a target that does not
# already end in one. Every launcher below that reads a dangling link's target
# is therefore run twice — with the host's readlink(1) and with this one.
# shellcheck source=defaults/scripts/tests/lib/macos-readlink.sh
source "$SCRIPT_DIR/../../scripts/tests/lib/macos-readlink.sh" || exit 1
MACOS_READLINK="$TMPROOT/macos-readlink.bash"
macos_readlink_env "$MACOS_READLINK"

# BSD sed(1) takes `-i` with a MANDATORY suffix argument, so `sed -i "s/a/b/" f`
# reads the script as the suffix and f's NAME as the script: it edits stdin
# instead and, on an empty stdin, exits 0 having touched nothing. On the macOS
# runner that silently undid the hook edits below. Defined for the whole suite
# so a GNU-only in-place edit fails on every runner, with the reason on stderr.
sed() {
    if [[ "${1:-}" == -i ]]; then
        printf 'sed: -i needs its suffix attached (`sed -i.bak`): %s\n' "$*" >&2
        return 1
    fi
    command sed "$@"
}

# rewrite_hook <file> <ERE> <replacement>
#
# In-place substitution through a copy, poured back over <file> so the file
# keeps its mode: these are executable hooks.
rewrite_hook() {
    local file="$1" from="$2" to="$3" copy rc=0
    copy="$(mktemp)" || return 1
    sed "s/$from/$to/" "$file" >"$copy" && cat "$copy" >"$file" || rc=$?
    rm -f "$copy"
    return "$rc"
}

# run_launcher_files <workspace> <event> <name> [env assignments...]
#
# Runs the launcher FILE inside <workspace> the way run_launcher_at does, but
# prints "<exit>|<stdout file>|<stderr file>" (both files under $TMPROOT) for
# read -r / field: a symlink target with embedded newlines cannot ride inside
# a "|"-joined value.
run_launcher_files() {
    local ws="$1" event="$2" name="$3" out err rc=0; shift 3
    out="$TMPROOT/out.$$"; err="$TMPROOT/err.$$"
    ( cd "$ws" && env -u LOOM_PROJECT_ROOT -u LOOM_GUARD_WIRING_FAILOPEN HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" "$@" \
        bash "$ws/bin/hook-wiring.sh" "$event" "$name" ) </dev/null >"$out" 2>"$err" || rc=$?
    printf '%s|%s|%s' "$rc" "$out" "$err"
}

echo "=== hook-wiring.sh ladder (#7761) ==="

# --- rung 1: executable hook runs, stdin passes through --------------------
WS="$(new_workspace ws-ok)"
install_hook "$WS/.loom/hooks" guard-destructive.sh
OUT="$( ( cd "$WS" && echo '{"payload":1}' | env HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
    bash "$WS/.loom/hooks/hook-wiring.sh" PreToolUse guard-destructive.sh 2>/dev/null ) )"
assert_contains "rung 1: an executable hook is exec'd" "RAN:guard-destructive.sh" "$OUT"
assert_contains "rung 1: stdin is passed through untouched" 'STDIN:{"payload":1}' "$OUT"

# --- rung 2: not a Loom workspace -> silent allow ---------------------------
# The launcher is copied in explicitly (a non-Loom repo would never have one);
# what makes this "not a Loom workspace" is the absent .loom/ directory, which
# is what the gate actually tests.
PLAIN="$TMPROOT/ws-plain"
mkdir -p "$PLAIN/bin"
git init -q "$PLAIN"
cp "$SRC_LAUNCHER" "$PLAIN/bin/hook-wiring.sh"
RC=0
OUT="$( ( cd "$PLAIN" && env HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
    bash "$PLAIN/bin/hook-wiring.sh" PreToolUse guard-destructive.sh ) </dev/null 2>"$TMPROOT/plain.err" )" || RC=$?
assert_eq "rung 2: non-Loom workspace exits 0" "0" "$RC"
assert_eq "rung 2: non-Loom workspace emits no decision" "" "$OUT"
assert_eq "rung 2: non-Loom workspace is SILENT (no stderr)" "" "$(cat "$TMPROOT/plain.err")"

# --- rung 3: present but not executable -> still runs, loudly ---------------
WS="$(new_workspace ws-noexec)"
install_hook "$WS/.loom/hooks" guard-destructive.sh --noexec
R="$(run_launcher "$WS" PreToolUse guard-destructive.sh)"
assert_eq "rung 3: exits 0" "0" "$(field "$R" 1)"
assert_contains "rung 3: the hook STILL RUNS (zero lost coverage)" "RAN:guard-destructive.sh" "$(field "$R" 2)"
assert_contains "rung 3: warns on stderr" "BROKEN GUARD INSTALL" "$(field "$R" 3)"
assert_contains "rung 3: names the repair" "chmod +x" "$(field "$R" 3)"
assert_contains "rung 3: writes a hook-errors.log line" "not executable" "$(cat "$WS/.loom/logs/hook-errors.log" 2>/dev/null)"

# --- #16394: every rung that runs the hook passes LOOM_PROJECT_ROOT -----------
# The hooks log to the CONSUMER's .loom/logs through it; under a linked install
# the hook's own directory is a read-only host tree.
cat > "$WS/.loom/hooks/probe.sh" <<'HOOK'
#!/usr/bin/env bash
printf 'ROOT=%s\n' "${LOOM_PROJECT_ROOT:-<unset>}"
HOOK
chmod +x "$WS/.loom/hooks/probe.sh"
R="$(run_launcher "$WS" PreToolUse probe.sh)"
assert_eq "rung 1: exports LOOM_PROJECT_ROOT=<consumer root> to the hook" "ROOT=$WS" "$(field "$R" 2)"
chmod -x "$WS/.loom/hooks/probe.sh"
R="$(run_launcher "$WS" PreToolUse probe.sh)"
assert_eq "rung 3: exports LOOM_PROJECT_ROOT=<consumer root> to the hook" "ROOT=$WS" "$(field "$R" 2)"

mkdir -p "$WS/.loom-project/hooks"
mv "$WS/.loom/hooks/probe.sh" "$WS/.loom-project/hooks/probe.sh"
R="$(run_launcher "$WS" PreToolUse probe.sh)"
assert_eq "project hook run through bash receives the consumer root" "ROOT=$WS" "$(field "$R" 2)"
chmod +x "$WS/.loom-project/hooks/probe.sh"
R="$(run_launcher "$WS" PreToolUse probe.sh)"
assert_eq "executable project hook receives the consumer root" "ROOT=$WS" "$(field "$R" 2)"

# --- rung 4a: machine-level fallback runs when no user-scope entry wires it --
WS="$(new_workspace ws-machine)"
MACHINE="$TMPROOT/machine-checkout"
install_hook "$MACHINE/defaults/hooks" guard-destructive.sh
RC=0
OUT="$( ( cd "$WS" && env HOME="$EMPTY_HOME" LOOM_HOME="$MACHINE" \
    bash "$WS/.loom/hooks/hook-wiring.sh" PreToolUse guard-destructive.sh ) </dev/null 2>"$TMPROOT/m.err" )" || RC=0
assert_eq "rung 4a: exits 0" "0" "$RC"
assert_contains "rung 4a: the machine-level copy runs" "RAN:guard-destructive.sh" "$OUT"
assert_contains "rung 4a: reports the incomplete per-repo install" "BROKEN GUARD INSTALL" "$(cat "$TMPROOT/m.err")"

# --- rung 4b: stands down for an already-wired user-scope entry -------------
# A repo migrated to machine-level hooks carries no .loom/hooks/ copies BY
# DESIGN. Denying there would brick a workspace whose guards are in fact
# running fine — and firing here too would double-report every decision.
WIRED_HOME="$TMPROOT/wired-home"
mkdir -p "$WIRED_HOME/.claude"
cat > "$WIRED_HOME/.claude/settings.json" <<'JSON'
{"hooks":{"PreToolUse":[{"matcher":"Bash","hooks":[{"type":"command","command":"bash -c 'exec \"$H/defaults/hooks/guard-destructive.sh\"'"}]}]}}
JSON
RC=0
OUT="$( ( cd "$WS" && env HOME="$WIRED_HOME" LOOM_HOME="$MACHINE" \
    bash "$WS/.loom/hooks/hook-wiring.sh" PreToolUse guard-destructive.sh ) </dev/null 2>"$TMPROOT/m2.err" )" || RC=$?
assert_eq "rung 4b: exits 0" "0" "$RC"
assert_not_contains "rung 4b: does NOT double-fire the hook" "RAN:" "$OUT"
assert_eq "rung 4b: stands down quietly" "" "$(cat "$TMPROOT/m2.err")"

# --- rung 5b: a consumer-owned hook under .loom-project/hooks/ (#16396) ------
# `.loom/hooks/` is Loom-managed and becomes a read-only symlink in a linked
# install, so a repo's OWN hook (a customized guard-readonly-dirs.sh) lives in
# `.loom-project/hooks/`. With no `.loom/hooks/` copy and nothing at machine
# level (EMPTY_LOOM_HOME), the launcher must run it from there.
WS="$(new_workspace ws-project)"
install_hook "$WS/.loom-project/hooks" guard-readonly-dirs.sh
R="$(run_launcher "$WS" PreToolUse guard-readonly-dirs.sh)"
assert_eq "rung 5b (project tier): exits 0" "0" "$(field "$R" 1)"
assert_contains "rung 5b (project tier): the consumer-owned hook runs" "RAN:guard-readonly-dirs.sh" "$(field "$R" 2)"
assert_eq "rung 5b (project tier): nothing to report" "" "$(field "$R" 3)"

# … also without its +x bit: it still runs, with the chmod notice rather than
# the BROKEN GUARD INSTALL report a Loom-owned copy would get.
install_hook "$WS/.loom-project/hooks" guard-readonly-dirs.sh --noexec
R="$(run_launcher "$WS" PreToolUse guard-readonly-dirs.sh)"
assert_contains "rung 5b (project tier): a non-executable consumer hook still runs" "RAN:guard-readonly-dirs.sh" "$(field "$R" 2)"
assert_contains "rung 5b (project tier): names the chmod repair" "chmod +x" "$(field "$R" 3)"
assert_not_contains "rung 5b (project tier): the repo's own hook is not a broken LOOM install" "BROKEN GUARD INSTALL" "$(field "$R" 3)"

# … and never in place of a hook Loom ships: with the per-repo copy present, a
# `.loom-project/hooks/` file of the same name is not consulted at all.
WS="$(new_workspace ws-project-shadow)"
install_hook "$WS/.loom/hooks" guard-destructive.sh
install_hook "$WS/.loom-project/hooks" guard-destructive.sh
rewrite_hook "$WS/.loom-project/hooks/guard-destructive.sh" 'RAN:' 'SHADOW:'
R="$(run_launcher "$WS" PreToolUse guard-destructive.sh)"
assert_contains "rung 5b (project tier): a shipped guard still runs from .loom/hooks/" "RAN:guard-destructive.sh" "$(field "$R" 2)"
assert_not_contains "rung 5b (project tier): a same-named consumer file never shadows a shipped guard" "SHADOW:" "$(field "$R" 2)"

# … nor over the machine-level copy when the per-repo one is missing.
WS="$(new_workspace ws-project-shadow-machine)"
MACHINE="$TMPROOT/machine-checkout-shadow"
install_hook "$MACHINE/defaults/hooks" guard-destructive.sh
install_hook "$WS/.loom-project/hooks" guard-destructive.sh
rewrite_hook "$WS/.loom-project/hooks/guard-destructive.sh" 'RAN:' 'SHADOW:'
RC=0
OUT="$( ( cd "$WS" && env HOME="$EMPTY_HOME" LOOM_HOME="$MACHINE" \
    bash "$WS/.loom/hooks/hook-wiring.sh" PreToolUse guard-destructive.sh ) </dev/null 2>/dev/null )" || RC=$?
assert_contains "rung 5b (project tier): the machine-level copy outranks a consumer file" "RAN:guard-destructive.sh" "$OUT"
assert_not_contains "rung 5b (project tier): the consumer file did not run" "SHADOW:" "$OUT"

# The project tier wins for a consumer name even if the legacy copy still runs.
WS="$(new_workspace ws-project-legacy)"
install_hook "$WS/.loom/hooks" team-greeting.sh
install_hook "$WS/.loom-project/hooks" team-greeting.sh
rewrite_hook "$WS/.loom-project/hooks/team-greeting.sh" 'RAN:' 'PROJECT:'
R="$(run_launcher "$WS" SessionStart team-greeting.sh)"
assert_contains "project hook wins over legacy" "PROJECT:team-greeting.sh" "$(field "$R" 2)"
assert_contains "diagnostic names the shadowed legacy hook" "$WS/.loom/hooks/team-greeting.sh" "$(field "$R" 3)"

# Check every executable script shipped beside the launcher. No shipped name
# can become a consumer hook merely because the installed copy is missing.
reserved=(guard-destructive.sh)
if [[ -f "$REPO_ROOT/defaults/.loom-hook-role-files" ]]; then
    reserved=()
    while IFS= read -r shipped; do
        [[ "$shipped" == hooks/*.sh ]] && reserved+=("${shipped#hooks/}")
    done < "$REPO_ROOT/defaults/.loom-hook-role-files"
fi
for name in "${reserved[@]}"; do
    WS="$(new_workspace "ws-reserved-$name")"
    install_hook "$WS/.loom-project/hooks" "$name"
    # Invoke the launcher from outside the managed directory, including when
    # the missing shipped name is the launcher itself.
    mv "$WS/.loom/hooks/hook-wiring.sh" "$WS/launcher"
    OUT="$(cd "$WS" && env HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" bash ./launcher PreToolUse "$name" </dev/null 2>/dev/null)"
    assert_contains "missing shipped $name retains its deny" '"permissionDecision":"deny"' "$OUT"
done

# --- rung 5: nothing anywhere -> PreToolUse DENIES --------------------------
WS="$(new_workspace ws-missing)"
R="$(run_launcher "$WS" PreToolUse guard-destructive.sh)"
assert_eq "rung 5: exits 0 (a deny is a decision, never a non-zero exit)" "0" "$(field "$R" 1)"
DENY="$(field "$R" 2)"
assert_contains "rung 5: emits a deny decision" '"permissionDecision":"deny"' "$DENY"
assert_contains "rung 5: deny is tagged PreToolUse" '"hookEventName":"PreToolUse"' "$DENY"
if printf '%s' "$DENY" | jq empty 2>/dev/null; then
    ok "rung 5: the deny document is valid JSON"
else
    bad "rung 5: the deny document is valid JSON" "$DENY"
fi
assert_contains "rung 5: the deny names the repair" "install-loom.sh" "$DENY"
assert_contains "rung 5: warns on stderr too" "BROKEN GUARD INSTALL" "$(field "$R" 3)"
assert_contains "rung 5: writes a hook-errors.log line" "is not installed" "$(cat "$WS/.loom/logs/hook-errors.log" 2>/dev/null)"

# --- rung 5: the operator escape hatch downgrades the deny -----------------
R="$(run_launcher "$WS" PreToolUse guard-destructive.sh LOOM_GUARD_WIRING_FAILOPEN=1)"
assert_eq "escape hatch: exits 0" "0" "$(field "$R" 1)"
assert_eq "escape hatch: no deny is emitted" "" "$(field "$R" 2)"
assert_contains "escape hatch: STILL reports (never silent)" "BROKEN GUARD INSTALL" "$(field "$R" 3)"

# --- rung 5: a non-PreToolUse event has no deny channel --------------------
R="$(run_launcher "$WS" Stop guard-background-subagents.sh)"
assert_eq "Stop event: exits 0" "0" "$(field "$R" 1)"
assert_eq "Stop event: emits no deny (no such channel)" "" "$(field "$R" 2)"
assert_contains "Stop event: still reports the broken install" "BROKEN GUARD INSTALL" "$(field "$R" 3)"

# --- the empty-ROOT degenerate path (#7761 AC4) ----------------------------
# `git rev-parse --git-common-dir` failing used to leave ROOT empty, so the
# `-x` test ran against the absolute path `/.loom/hooks/<name>` — which can
# never succeed — and fell through to a silent allow. It must now land on the
# SAME ladder as every other failure, not a third silent path.
WS="$(new_workspace ws-nogit)"
FAKE_BIN="$TMPROOT/nogit-bin"
mkdir -p "$FAKE_BIN"
cat > "$FAKE_BIN/git" <<'SH'
#!/usr/bin/env bash
exit 127
SH
chmod +x "$FAKE_BIN/git"
RC=0
OUT="$( ( cd "$WS" && env PATH="$FAKE_BIN:$PATH" HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
    CLAUDE_PROJECT_DIR="$WS" bash "$WS/.loom/hooks/hook-wiring.sh" PreToolUse guard-destructive.sh ) \
    </dev/null 2>"$TMPROOT/nogit.err" )" || RC=$?
assert_eq "empty ROOT: exits 0" "0" "$RC"
assert_contains "empty ROOT: denies instead of silently allowing" '"permissionDecision":"deny"' "$OUT"
assert_contains "empty ROOT: reports on stderr" "BROKEN GUARD INSTALL" "$(cat "$TMPROOT/nogit.err")"

# ...and the same degenerate path in a NON-Loom repo still allows silently.
RC=0
OUT="$( ( cd "$PLAIN" && env PATH="$FAKE_BIN:$PATH" HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
    CLAUDE_PROJECT_DIR="$PLAIN" bash "$PLAIN/bin/hook-wiring.sh" PreToolUse guard-destructive.sh ) \
    </dev/null 2>"$TMPROOT/nogit2.err" )" || RC=$?
assert_eq "empty ROOT + non-Loom repo: exits 0" "0" "$RC"
assert_eq "empty ROOT + non-Loom repo: still a silent allow" "" "$OUT$(cat "$TMPROOT/nogit2.err")"

# --- a garbled invocation must not deny every tool call --------------------
WS="$(new_workspace ws-args)"
RC=0
OUT="$( ( cd "$WS" && env HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
    bash "$WS/.loom/hooks/hook-wiring.sh" ) </dev/null 2>"$TMPROOT/args.err" )" || RC=$?
assert_eq "no arguments: exits 0" "0" "$RC"
assert_eq "no arguments: emits no deny" "" "$OUT"
assert_contains "no arguments: says so on stderr" "hook-wiring.sh" "$(cat "$TMPROOT/args.err")"

# --- rung 4 (#16394): a dangling .loom/hooks symlink is a broken install -----
# A linked install points `.loom/hooks` at a host-level install. When that
# target is gone the entry still exists, so the workspace opted into per-repo
# hooks — but `-d` fails, which used to read as "not a Loom workspace" further
# up the inline wiring and as "no copy here" in this launcher's machine-level
# fallback: a silent allow, for every guard. It must instead deny (PreToolUse)
# naming the missing target, and write nothing under it.
LINK_ROOT="$TMPROOT/missing-link-root"
DANGLE_TARGET="$LINK_ROOT/loom/versions/0.20.68/hooks"
WS="$TMPROOT/ws-dangling"
mkdir -p "$WS/.loom" "$WS/bin"
git init -q "$WS"
cp "$SRC_LAUNCHER" "$WS/bin/hook-wiring.sh"
ln -s "$DANGLE_TARGET" "$WS/.loom/hooks"
R="$(run_launcher_at "$WS/bin/hook-wiring.sh" "$WS" PreToolUse guard-destructive.sh)"
assert_eq "dangling link, PreToolUse: exits 0 (a deny is a decision)" "0" "$(field "$R" 1)"
DENY="$(field "$R" 2)"
assert_contains "dangling link, PreToolUse: denies" '"permissionDecision":"deny"' "$DENY"
if printf '%s' "$DENY" | jq empty 2>/dev/null; then
    ok "dangling link, PreToolUse: the deny document is valid JSON"
else
    bad "dangling link, PreToolUse: the deny document is valid JSON" "$DENY"
fi
assert_contains "dangling link, PreToolUse: the deny names the dangling link" "dangling symlink" "$DENY"
assert_contains "dangling link, PreToolUse: the deny names the missing target" "$DANGLE_TARGET" "$DENY"
assert_contains "dangling link, PreToolUse: the deny names the repair" "install-loom.sh" "$DENY"
assert_contains "dangling link, PreToolUse: warns on stderr too" "BROKEN GUARD INSTALL" "$(field "$R" 3)"
assert_contains "dangling link, PreToolUse: stderr names the missing target" "$DANGLE_TARGET" "$(field "$R" 3)"
assert_contains "dangling link: logs to the CONSUMER's .loom/logs" "dangling symlink" "$(cat "$WS/.loom/logs/hook-errors.log" 2>/dev/null)"
assert_contains "dangling link: the log line names the missing target" "$DANGLE_TARGET" "$(cat "$WS/.loom/logs/hook-errors.log" 2>/dev/null)"
if [[ -e "$DANGLE_TARGET" || -e "$LINK_ROOT" ]]; then
    bad "dangling link: nothing is written under the link root" "$LINK_ROOT exists"
else
    ok "dangling link: nothing is written under the link root"
fi

R="$(run_launcher_at "$WS/bin/hook-wiring.sh" "$WS" PreToolUse guard-destructive.sh LOOM_GUARD_WIRING_FAILOPEN=1)"
assert_eq "dangling link, escape hatch: no deny is emitted" "" "$(field "$R" 2)"
assert_contains "dangling link, escape hatch: STILL reports (never silent)" "dangling symlink" "$(field "$R" 3)"

R="$(run_launcher_at "$WS/bin/hook-wiring.sh" "$WS" Stop guard-background-subagents.sh)"
assert_eq "dangling link, Stop event: no deny (no such channel)" "" "$(field "$R" 2)"
assert_contains "dangling link, Stop event: reports the broken install" "dangling symlink" "$(field "$R" 3)"

# ...and a non-Loom repo stays silent: it has no .loom/ directory, so a
# dangling link is never mistaken for one, and vice versa.
R="$(run_launcher_at "$PLAIN/bin/hook-wiring.sh" "$PLAIN" PreToolUse guard-destructive.sh)"
assert_eq "dangling link section: a non-Loom repo still exits 0 silently" "0||" "$R"

# ...the same through the launcher with a target holding a space, a quote and
# a backslash: the decision stays valid JSON and names the target verbatim.
SPECIAL_TARGET="$TMPROOT/missing link root/loom/versions/0.20.68 \"canary\"\\hooks"
WS="$TMPROOT/ws-dangling-special"
mkdir -p "$WS/.loom" "$WS/bin"
git init -q "$WS"
cp "$SRC_LAUNCHER" "$WS/bin/hook-wiring.sh"
ln -s "$SPECIAL_TARGET" "$WS/.loom/hooks"
R="$(run_launcher_at "$WS/bin/hook-wiring.sh" "$WS" PreToolUse guard-destructive.sh)"
if REASON="$(printf '%s' "$(field "$R" 2)" | jq -r '.hookSpecificOutput.permissionDecisionReason' 2>/dev/null)" \
    && [[ "$REASON" == *"is a dangling symlink whose target is missing: $SPECIAL_TARGET"* ]]; then
    ok "dangling link with special characters: the deny is valid JSON naming the target verbatim"
else
    bad "dangling link with special characters: the deny is valid JSON naming the target verbatim" "$(field "$R" 2)"
fi
assert_contains "dangling link with special characters: stderr names the target verbatim" "$SPECIAL_TARGET" "$(field "$R" 3)"

# ...and control characters (newline, tab, CR, backspace, formfeed, SOH, ESC,
# US, trailing newline) in a dangling symlink target or workspace path (#16677):
# json_escape must encode all U+0001..U+001F so the deny decision is valid JSON.
# The trailing newline is what sets the host's readlink(1) apart from macOS's
# (#16817); the target must come out byte for byte under both.
CTRL_TARGET=$'/nonexistent/loom/dir\nwith\ttab\rcr\x08bs\x0cff\x01soh\x1besc\x1fus"q\\s\n'
WS="$TMPROOT/ws-dangling-ctrl"
mkdir -p "$WS/.loom" "$WS/bin"
git init -q "$WS"
cp "$SRC_LAUNCHER" "$WS/bin/hook-wiring.sh"
ln -s "$CTRL_TARGET" "$WS/.loom/hooks"
# The shim is live and carries the real rule, not a no-op: under it the
# launcher's pre-#16817 read of the target (plain `readlink`, then strip one
# newline) loses a trailing newline.
pre_16817_readlink() {
    local target
    target="$(readlink "$1" 2>/dev/null; printf .)"
    target="${target%.}"
    printf '%s' "${target%$'\n'}"
}
assert_eq "macOS readlink shim, control: every non-interactive bash sources it" "readlink" \
    "$(env BASH_ENV="$MACOS_READLINK" bash -c 'declare -F readlink')"
GOT="$(env BASH_ENV="$MACOS_READLINK" bash -c "$(declare -f pre_16817_readlink)"'; pre_16817_readlink "$1"; printf .' _ "$WS/.loom/hooks")"
assert_eq "macOS readlink shim, control: the pre-#16817 read drops the trailing newline under it" "${CTRL_TARGET%$'\n'}." "$GOT"
for readlink_mode in host macOS; do
    shim=()
    [[ "$readlink_mode" == macOS ]] && shim=(BASH_ENV="$MACOS_READLINK")
    R="$(run_launcher_files "$WS" PreToolUse guard-destructive.sh ${shim[@]+"${shim[@]}"})"
    OUT_CTRL="$(cat "$(field "$R" 2)")"
    tag="dangling link with control characters ($readlink_mode readlink)"
    assert_eq "$tag: exits 0" "0" "$(field "$R" 1)"
    if printf '%s' "$OUT_CTRL" | jq -e '.hookSpecificOutput.permissionDecision == "deny"' >/dev/null 2>&1; then
        ok "$tag: launcher deny is valid JSON"
    else
        bad "$tag: launcher deny is valid JSON" "$OUT_CTRL"
    fi
    REASON_CTRL="$(printf '%s' "$OUT_CTRL" | jq -j '.hookSpecificOutput.permissionDecisionReason' 2>/dev/null; printf .)"
    REASON_CTRL="${REASON_CTRL%.}"
    if [[ "$REASON_CTRL" == *"is a dangling symlink whose target is missing: $CTRL_TARGET"* ]]; then
        ok "$tag: launcher preserves target verbatim in JSON"
    else
        bad "$tag: launcher preserves target verbatim in JSON" "$REASON_CTRL"
    fi
    assert_contains "$tag: stderr names the target verbatim" "$CTRL_TARGET" "$(cat "$(field "$R" 3)")"
done

# Rung 6 (missing hook, not dangling) with control characters in LOOM_HOME:
WS_R6="$TMPROOT/ws-r6-ctrl"
mkdir -p "$WS_R6/.loom/hooks"
git init -q "$WS_R6"
cp "$SRC_LAUNCHER" "$WS_R6/.loom/hooks/hook-wiring.sh"
CTRL_LOOM_HOME=$'/nonexistent/home\nwith\ttab\x07bel'
OUT_R6="$( cd "$WS_R6" && env -u LOOM_PROJECT_ROOT -u LOOM_GUARD_WIRING_FAILOPEN \
    HOME="$EMPTY_HOME" LOOM_HOME="$CTRL_LOOM_HOME" \
    bash "$WS_R6/.loom/hooks/hook-wiring.sh" PreToolUse guard-destructive.sh </dev/null 2>/dev/null )"
if printf '%s' "$OUT_R6" | jq -e '.hookSpecificOutput.permissionDecision == "deny"' >/dev/null 2>&1 \
    && [[ "$(printf '%s' "$OUT_R6" | jq -r '.hookSpecificOutput.permissionDecisionReason')" == *"$CTRL_LOOM_HOME"* ]]; then
    ok "missing hook with control characters in LOOM_HOME: launcher deny is valid JSON"
else
    bad "missing hook with control characters in LOOM_HOME: launcher deny is valid JSON" "$OUT_R6"
fi

# A symlink whose target IS there is a healthy linked install: the hook runs
# from it, and LOOM_PROJECT_ROOT is still the consumer, not the host tree.
HOST="$TMPROOT/host-install/hooks"
install_hook "$HOST" guard-destructive.sh
cp "$SRC_LAUNCHER" "$HOST/hook-wiring.sh"
chmod +x "$HOST/hook-wiring.sh"
WS="$TMPROOT/ws-linked"
mkdir -p "$WS/.loom"
git init -q "$WS"
ln -s "$HOST" "$WS/.loom/hooks"
R="$(run_launcher "$WS" PreToolUse guard-destructive.sh)"
assert_eq "linked install: exits 0" "0" "$(field "$R" 1)"
assert_contains "linked install: the hook runs through the link" "RAN:guard-destructive.sh" "$(field "$R" 2)"
assert_eq "linked install: silent on stderr" "" "$(field "$R" 3)"

# ---------------------------------------------------------------------------
# The real .claude/settings.json wirings
# ---------------------------------------------------------------------------
echo ""
echo "=== .claude/settings.json wirings ==="

if [[ ! -f "$SETTINGS" ]] || ! command -v jq >/dev/null 2>&1; then
    echo "  (skipped: $SETTINGS or jq unavailable)"
else
    # Every wired command, with the event it is wired under.
    COMMANDS="$(jq -r '
        .hooks | to_entries[] | .key as $event
        | .value[]? | .hooks[]? | select((.command // "") | contains(".loom/hooks/"))
        | "\($event)\t\(.command)"' "$SETTINGS")"

    if [[ -z "$COMMANDS" ]]; then
        bad "settings.json wires at least one .loom/hooks/ entry" "found none"
    fi

    # AC1/AC2 as a structural regression assertion: no PreToolUse wiring may
    # end its broken-install path in a bare `exit 0`. This is the shape the
    # issue is about, so it is pinned directly rather than only behaviourally.
    while IFS=$'\t' read -r event command; do
        [[ -n "$event" ]] || continue
        name="$(printf '%s' "$command" | grep -o '\.loom/hooks/[A-Za-z0-9._-]*\.sh' | grep -v hook-wiring | head -1 | sed 's|.*/||')"
        [[ -n "$name" ]] || continue
        assert_contains "$name ($event): routes through hook-wiring.sh" "hook-wiring.sh" "$command"
        assert_contains "$name ($event): signals a broken install on stderr" "BROKEN GUARD INSTALL" "$command"
        # roll-pause.sh is the one fail-open PreToolUse entry; see (g) below.
        if [[ "$event" == "PreToolUse" && "$name" != "roll-pause.sh" ]]; then
            assert_contains "$name: inline fallback denies rather than allowing" '\"permissionDecision\":\"deny\"' "$command"
        fi
    done <<< "$COMMANDS"

    # Behavioural checks, driving ONE real wired command (guard-destructive.sh,
    # the Bash-matcher guard) through each install state.
    CMD="$(printf '%s\n' "$COMMANDS" | grep -m1 'guard-destructive\.sh' | cut -f2-)"
    CMD="${CMD#bash -c }"

    run_wired() { # <workspace> -> "<exit>|<stdout>|<stderr>"
        local ws="$1" rc=0
        ( cd "$ws" && env -u LOOM_PROJECT_ROOT -u CLAUDE_PROJECT_DIR HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
            bash -c "${CMD:1:${#CMD}-2}" ) </dev/null >"$TMPROOT/w.out" 2>"$TMPROOT/w.err" || rc=$?
        printf '%s|%s|%s' "$rc" "$(cat "$TMPROOT/w.out")" "$(cat "$TMPROOT/w.err")"
    }

    # (a) fully installed -> the guard runs
    WS="$(new_workspace ws-wired-ok)"
    install_hook "$WS/.loom/hooks" guard-destructive.sh
    R="$(run_wired "$WS")"
    assert_eq "wiring: exits 0 when installed" "0" "$(field "$R" 1)"
    assert_contains "wiring: runs the guard when installed" "RAN:guard-destructive.sh" "$(field "$R" 2)"

    # (b) launcher NOT yet resynced, guard present -> guard still runs.
    # This is the rollout-safety property: a host whose .loom/hooks/ lags this
    # change keeps working exactly as before instead of bricking.
    WS="$(new_workspace ws-wired-nolauncher)"
    rm -f "$WS/.loom/hooks/hook-wiring.sh"
    install_hook "$WS/.loom/hooks" guard-destructive.sh
    R="$(run_wired "$WS")"
    assert_eq "wiring: exits 0 with no launcher installed" "0" "$(field "$R" 1)"
    assert_contains "wiring: falls back to exec'ing the guard directly" "RAN:guard-destructive.sh" "$(field "$R" 2)"

    # (c) launcher AND guard both absent, Loom workspace -> deny
    WS="$(new_workspace ws-wired-broken)"
    rm -f "$WS/.loom/hooks/hook-wiring.sh"
    R="$(run_wired "$WS")"
    assert_eq "wiring: exits 0 when nothing is installed" "0" "$(field "$R" 1)"
    assert_contains "wiring: inline fallback denies" '"permissionDecision":"deny"' "$(field "$R" 2)"
    assert_contains "wiring: inline fallback warns on stderr" "BROKEN GUARD INSTALL" "$(field "$R" 3)"

    # (d) same, but NOT a Loom workspace -> silent allow (unchanged)
    R="$(run_wired "$PLAIN")"
    assert_eq "wiring: exits 0 in a non-Loom repo" "0" "$(field "$R" 1)"
    assert_eq "wiring: stays silent in a non-Loom repo" "" "$(field "$R" 2)$(field "$R" 3)"

    # (e) guard present but not executable, launcher absent -> still runs.
    # The inline fallback carries its own copy of rung 3 for exactly this
    # window (settings updated, .loom/hooks/ not yet resynced).
    WS="$(new_workspace ws-wired-noexec)"
    rm -f "$WS/.loom/hooks/hook-wiring.sh"
    install_hook "$WS/.loom/hooks" guard-destructive.sh --noexec
    R="$(run_wired "$WS")"
    assert_eq "wiring: exits 0 for a non-executable guard" "0" "$(field "$R" 1)"
    assert_contains "wiring: runs a non-executable guard via bash" "RAN:guard-destructive.sh" "$(field "$R" 2)"

    # (f) the empty-ROOT degenerate path through the REAL wiring (#7761 AC4).
    # `cd "$(git rev-parse …)/.."` with an empty substitution is `cd /..`, which
    # succeeds and yields `/` — so the pre-#7761 wiring silently allowed here.
    run_wired_nogit() { # <workspace> -> "<exit>|<stdout>|<stderr>"
        local ws="$1" rc=0
        ( cd "$ws" && env PATH="$FAKE_BIN:$PATH" HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
            CLAUDE_PROJECT_DIR="$ws" bash -c "${CMD:1:${#CMD}-2}" ) \
            </dev/null >"$TMPROOT/n.out" 2>"$TMPROOT/n.err" || rc=$?
        printf '%s|%s|%s' "$rc" "$(cat "$TMPROOT/n.out")" "$(cat "$TMPROOT/n.err")"
    }
    WS="$(new_workspace ws-wired-nogit)"
    rm -f "$WS/.loom/hooks/hook-wiring.sh"
    R="$(run_wired_nogit "$WS")"
    assert_eq "wiring + no git: exits 0" "0" "$(field "$R" 1)"
    assert_contains "wiring + no git: denies instead of silently allowing" '"permissionDecision":"deny"' "$(field "$R" 2)"
    R="$(run_wired_nogit "$PLAIN")"
    assert_eq "wiring + no git + non-Loom repo: still a silent allow" "0||" "$R"

    # (g) roll-pause.sh is not a guard (#10830): it parks a daemon-dispatched
    # agent's tool calls for a roll and is a no-op otherwise, so a missing or
    # stale installed copy must ALLOW. This repo's PreToolUse entry for it is
    # match-all; failing closed there would block every tool call in the
    # checkout. Driven with the launcher present (rung 5) and absent (the
    # inline fallback).
    CMD="$(printf '%s\n' "$COMMANDS" | grep -m1 '^PreToolUse.*roll-pause\.sh' | cut -f2-)"
    CMD="${CMD#bash -c }"
    if [[ -z "$CMD" ]]; then
        bad "settings.json wires roll-pause.sh under PreToolUse" "found none"
    else
        WS="$(new_workspace ws-pause-nohook)"
        R="$(run_wired "$WS")"
        assert_eq "roll-pause, hook missing: exits 0 and emits no deny" "0|" "$(field "$R" 1)|$(field "$R" 2)"
        assert_contains "roll-pause, hook missing: still warns on stderr" "roll-pause.sh" "$(field "$R" 3)"
        rm -f "$WS/.loom/hooks/hook-wiring.sh"
        R="$(run_wired "$WS")"
        assert_eq "roll-pause, hook and launcher missing: exits 0 and emits no deny" "0|" "$(field "$R" 1)|$(field "$R" 2)"
        install_hook "$WS/.loom/hooks" roll-pause.sh
        R="$(run_wired "$WS")"
        assert_contains "roll-pause, hook installed: the hook runs" "RAN:roll-pause.sh" "$(field "$R" 2)"
    fi

    # (h) #16394: the real guard entry hands the hook LOOM_PROJECT_ROOT on the
    # inline rung too (launcher not yet resynced), so its logs land in the
    # consumer whatever directory the hook itself was loaded from.
    CMD="$(printf '%s\n' "$COMMANDS" | grep -m1 'guard-destructive\.sh' | cut -f2-)"
    CMD="${CMD#bash -c }"
    WS="$(new_workspace ws-wired-root)"
    rm -f "$WS/.loom/hooks/hook-wiring.sh"
    cat > "$WS/.loom/hooks/guard-destructive.sh" <<'HOOK'
#!/usr/bin/env bash
printf 'ROOT=%s\n' "${LOOM_PROJECT_ROOT:-<unset>}"
HOOK
    chmod +x "$WS/.loom/hooks/guard-destructive.sh"
    R="$(run_wired "$WS")"
    assert_eq "wiring, inline rung: exports LOOM_PROJECT_ROOT=<consumer root> to the guard" "ROOT=$WS" "$(field "$R" 2)"

    # (i) #16394: a dangling `.loom/hooks` symlink — a linked install whose
    # target is gone — denies through the real entry's inline fallback, naming
    # the missing target; the escape hatch and a non-Loom repo behave as above.
    WS="$TMPROOT/ws-wired-dangling"
    LINK_ROOT="$TMPROOT/wired-missing-link-root"
    DANGLE_TARGET="$LINK_ROOT/loom/versions/0.20.68/hooks"
    mkdir -p "$WS/.loom"
    git init -q "$WS"
    ln -s "$DANGLE_TARGET" "$WS/.loom/hooks"
    R="$(run_wired "$WS")"
    assert_eq "wiring, dangling link: exits 0" "0" "$(field "$R" 1)"
    assert_contains "wiring, dangling link: the inline fallback DENIES" '"permissionDecision":"deny"' "$(field "$R" 2)"
    if printf '%s' "$(field "$R" 2)" | jq -e '.hookSpecificOutput.permissionDecisionReason' >/dev/null 2>&1; then
        ok "wiring, dangling link: the deny document is valid JSON"
    else
        bad "wiring, dangling link: the deny document is valid JSON" "$(field "$R" 2)"
    fi
    assert_contains "wiring, dangling link: the deny names the missing target" "$DANGLE_TARGET" "$(field "$R" 2)"
    assert_contains "wiring, dangling link: stderr names the missing target" "$DANGLE_TARGET" "$(field "$R" 3)"
    assert_contains "wiring, dangling link: reports the broken install" "BROKEN GUARD INSTALL" "$(field "$R" 3)"
    if [[ -e "$LINK_ROOT" ]]; then
        bad "wiring, dangling link: nothing is written under the link root" "$LINK_ROOT exists"
    else
        ok "wiring, dangling link: nothing is written under the link root"
    fi
    R="$( cd "$WS" && env -u LOOM_PROJECT_ROOT -u CLAUDE_PROJECT_DIR HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
        LOOM_GUARD_WIRING_FAILOPEN=1 bash -c "${CMD:1:${#CMD}-2}" </dev/null 2>&1 )"
    if [[ "$R" == *"BROKEN GUARD INSTALL"*"$DANGLE_TARGET"* && "$R" != *'"permissionDecision"'* ]]; then
        ok "wiring, dangling link: LOOM_GUARD_WIRING_FAILOPEN=1 downgrades the deny, still reported"
    else
        bad "wiring, dangling link: LOOM_GUARD_WIRING_FAILOPEN=1 downgrades the deny, still reported" "$R"
    fi
    # Every PreToolUse guard entry, not just the Bash one: each denies and
    # names the target. roll-pause.sh is the one fail-open entry.
    while IFS=$'\t' read -r event command; do
        [[ "$event" == "PreToolUse" ]] || continue
        name="$(printf '%s' "$command" | grep -o '\.loom/hooks/[A-Za-z0-9._-]*\.sh' | grep -v hook-wiring | head -1 | sed 's|.*/||')"
        [[ -n "$name" && "$name" != "roll-pause.sh" ]] || continue
        body="${command#bash -c }"
        OUT="$( cd "$WS" && env -u LOOM_PROJECT_ROOT -u CLAUDE_PROJECT_DIR -u LOOM_GUARD_WIRING_FAILOPEN HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
            bash -c "${body:1:${#body}-2}" </dev/null 2>/dev/null )"
        if [[ "$OUT" == *'"permissionDecision":"deny"'* && "$OUT" == *"$DANGLE_TARGET"* ]] \
            && printf '%s' "$OUT" | jq -e '.hookSpecificOutput.hookEventName == "PreToolUse"' >/dev/null 2>&1; then
            ok "$name: a dangling link denies, naming the missing target"
        else
            bad "$name: a dangling link denies, naming the missing target" "$OUT"
        fi
    done <<< "$COMMANDS"

    # (j) #16677: control characters in a dangling `.loom/hooks` symlink target
    # must produce valid JSON through every PreToolUse guard entry in settings.json.
    # Twice (#16817): under the host's readlink(1), and under macOS's, which
    # appends its newline only to a target that does not already end in one.
    WS_WCTRL="$TMPROOT/ws-wired-dangling-ctrl"
    WCTRL_TARGET=$'/nonexistent/wired\nwith\ttab\rcr\x01soh\x1fus"q\\s\n'
    mkdir -p "$WS_WCTRL/.loom"
    git init -q "$WS_WCTRL"
    ln -s "$WCTRL_TARGET" "$WS_WCTRL/.loom/hooks"
    for readlink_mode in host macOS; do
        shim=()
        [[ "$readlink_mode" == macOS ]] && shim=(BASH_ENV="$MACOS_READLINK")
        while IFS=$'\t' read -r event command; do
            [[ "$event" == "PreToolUse" ]] || continue
            name="$(printf '%s' "$command" | grep -o '\.loom/hooks/[A-Za-z0-9._-]*\.sh' | grep -v hook-wiring | head -1 | sed 's|.*/||')"
            [[ -n "$name" && "$name" != "roll-pause.sh" ]] || continue
            body="${command#bash -c }"
            OUT="$( cd "$WS_WCTRL" && env -u LOOM_PROJECT_ROOT -u LOOM_GUARD_WIRING_FAILOPEN HOME="$EMPTY_HOME" LOOM_HOME="$EMPTY_LOOM_HOME" \
                ${shim[@]+"${shim[@]}"} bash -c "${body:1:${#body}-2}" </dev/null 2>/dev/null )"
            REASON_WCTRL="$(printf '%s' "$OUT" | jq -j '.hookSpecificOutput.permissionDecisionReason' 2>/dev/null; printf .)"
            REASON_WCTRL="${REASON_WCTRL%.}"
            label="$name: dangling link with control chars emits valid JSON preserving target"
            [[ "$readlink_mode" == macOS ]] && label="$label (macOS readlink)"
            if printf '%s' "$OUT" | jq -e '.hookSpecificOutput.permissionDecision == "deny"' >/dev/null 2>&1 \
                && [[ "$REASON_WCTRL" == *"DANGLING SYMLINK whose target is missing: $WCTRL_TARGET"* ]]; then
                ok "$label"
            else
                bad "$label" "$OUT"
            fi
        done <<< "$COMMANDS"
    done
fi

# ---------------------------------------------------------------------------
# defaults/ vs .loom/ parity for the launcher itself (#7416/#7423 class)
# ---------------------------------------------------------------------------
echo ""
echo "=== installed-copy parity ==="
if [[ -f "$REPO_ROOT/defaults/hooks/hook-wiring.sh" && -f "$REPO_ROOT/.loom/hooks/hook-wiring.sh" ]]; then
    if cmp -s "$REPO_ROOT/defaults/hooks/hook-wiring.sh" "$REPO_ROOT/.loom/hooks/hook-wiring.sh"; then
        ok "defaults/hooks/hook-wiring.sh == .loom/hooks/hook-wiring.sh"
    else
        bad "defaults/hooks/hook-wiring.sh == .loom/hooks/hook-wiring.sh" "the installed copy has drifted"
    fi
    if [[ -x "$REPO_ROOT/.loom/hooks/hook-wiring.sh" ]]; then
        ok ".loom/hooks/hook-wiring.sh is executable"
    else
        bad ".loom/hooks/hook-wiring.sh is executable" "lost its +x bit"
    fi
else
    echo "  (skipped: not the Loom source tree)"
fi

echo ""
printf 'test-hook-wiring: %d passed, %d failed\n' "$PASS" "$FAIL"
[[ "$FAIL" -eq 0 ]]
