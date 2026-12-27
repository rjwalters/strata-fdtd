#!/usr/bin/env bash
# Exercise the pool selector and supervised session-exec transport using synthetic
# accounts. Only Docker and the provider CLI are stand-ins.
set -euo pipefail
scripts="$(cd "$(dirname "$0")/.." && pwd)"
source "$scripts/tests/lib/require-daemon-bin.sh"
loom_test_require_daemon_bin --self-only --path "$scripts" "session-exec protocol"
daemon="$LOOM_DAEMON_SELF_BIN"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
export LOOM_WORKSPACE="$PWD/repo" LOOM_SHARED_TOKENS_DIR="$PWD/tokens" LOOM_CLAUDE_SEAT_ROOT="$PWD/seats"
export HOME="$PWD/operator" LOOM_SWEEP_NICE=0 LOOM_SWEEP_CPU_QUOTA=0 LOOM_SWEEP_CONTAINERIZED=0
export LOOM_DAEMON_BIN="$daemon" LOOM_TOKEN_SPREAD_TOP_N=1
unset CLAUDE_CODE_OAUTH_TOKEN LOOM_TOKEN_NAME LOOM_SPAWN_NO_EXPORT LOOM_SPAWN_CONTAINERIZED LOOM_ROLE LOOM_SESSION_STDERR_FILE
mkdir -p "$LOOM_WORKSPACE/.loom" "$HOME" bin
mkdir -m 700 "$LOOM_SHARED_TOKENS_DIR"
ln -s "$scripts" "$LOOM_WORKSPACE/.loom/scripts"
for seat in alpha beta; do
    mkdir -p "seats/$seat/home"
    touch "seats/$seat/.session-managed.json"
    (umask 077; printf 'fixture-oauth-%s' "$seat" > "tokens/$seat.token")
done

cat > bin/docker <<'PY'
#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
root = Path(os.environ['LOOM_CLAUDE_SEAT_ROOT'])
seats = {'alpha': 'a'*64, 'beta': 'b'*64}
if any('fixture-oauth-' in arg for arg in args):
    sys.exit('OAuth credential appeared in Docker argv')
if args[0] == 'run':
    with open(root / 'run-args', 'w') as log:
        log.write('\n'.join(args) + '\n')
    sys.exit(0)
if args[0] == 'inspect':
    name = args[-1].removeprefix('loom-claude-session-')
    seat = next(k for k, v in seats.items() if name in (k, v))
    home = str(root / ('alpha' if (root / seat / 'wrong-home').exists() else seat) / 'home')
    identity = 'd'*64 if (root / seat / 'replaced').exists() else seats[seat]
    state = {'Id': identity, 'Image': 'sha256:'+'c'*64,
             'State': {'Running': not (root / seat / 'stopped').exists()},
             'Config': {'Image': 'operator/session:test', 'Labels': {
                 'loom.session-runtime': 'claude', 'loom.containment': 'claude-session',
                 'loom.session-posture': 'container-boundary-v1'}},
             'HostConfig': {'Privileged': False, 'CapDrop': ['ALL'], 'SecurityOpt': ['no-new-privileges']},
             'Mounts': [{'Type':'bind','Source': home,'Destination':'/home/loom/.claude','RW':True},
                        {'Type':'bind','Source':os.getcwd(),'Destination':os.getcwd(),'RW':True}]}
    if (root / seat / 'pool-mounted').exists():
        state['Mounts'].append({'Type': 'bind', 'Source': os.environ['LOOM_SHARED_TOKENS_DIR'],
                                'Destination': '/extra', 'RW': False})
    print(json.dumps([state]))
    sys.exit(0)
assert args.pop(0) == 'exec'
env = {'PATH': os.environ['PATH']}
while args[0].startswith('-'):
    opt = args.pop(0)
    if opt == '--workdir':
        os.chdir(args.pop(0))
    elif opt in ('--env', '-e'):
        key, sep, val = args.pop(0).partition('=')
        env[key] = val if sep else os.environ[key]
    else:
        assert opt == '-i', opt
target = args.pop(0)
with open(root / 'execs', 'a') as log:
    log.write(target + '\n')
seat = next(k for k, v in seats.items() if target == v or
            (target == 'd'*64 and (root / k / 'replaced').exists()))
home = str(root / seat / 'home')
# Like the real image: HOME is the user's home, the mounted seat home is only
# the Claude config dir (/home/loom/.claude), never HOME itself.
env.update(HOME=str(root.parent / 'image-home' / seat), CLAUDE_CONFIG_DIR=home)
os.makedirs(env['HOME'], exist_ok=True)
os.execve(os.environ['LOOM_DAEMON_SELF_BIN'], args, env)
PY
cat > bin/claude <<'CLI'
#!/usr/bin/env bash
set -eu
if [[ "$1" = auth && "$2" = status ]]; then echo '{"loggedIn":true}'; exit 0; fi
[[ "$1" = -p && "$2" = "/loom:builder 42" ]]
[[ "$CLAUDE_CODE_PROMPT_CACHE_TTL" = 1h && "$CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL" = 1h ]]
[[ "$LOOM_CLAUDE_EXCLUDE_DYNAMIC_SYSTEM_PROMPT" = 0 ]]
[[ "$CLAUDE_CODE_OAUTH_TOKEN" = "fixture-oauth-$LOOM_TOKEN_NAME" ]]
[[ -f source.txt && "$(cat source.txt)" = before ]]
printf 'after\n' > result.txt
if [[ -n "${CLAUDE_CONFIG_DIR:-}" ]]; then
    [[ -z "${LOOM_SHARED_TOKENS_DIR:-}" ]]
    printf '%s\n' "$2" >> "$CLAUDE_CONFIG_DIR/transcript"
fi
if [[ -f fail ]]; then
    echo '401 Invalid bearer token' >&2
    exit 42
fi
echo 'LOOM_STEP_OUTCOME role=builder target=42 class=verdict reason=pr_opened'
CLI
# The wrapper probes API reachability and caches auth status. Keep both local.
printf '#!/bin/sh\nexit 0\n' > bin/curl
# A daemon below the marker's floor (#15879): every verb answers except the one
# the seat path hard-requires, so only that refusal is under test.
cat > bin/old-daemon <<SH
#!/usr/bin/env bash
[[ "\${1:-}" != session-exec || "\${2:-}" != claude-seat ]] || exit 1
exec "$daemon" "\$@"
SH
chmod +x bin/*
export PATH="$scratch/bin:$PATH"
cd "$LOOM_WORKSPACE"
echo before > source.txt
run() {
    local status=0
    local expected=$1
    shift
    rm -f result.txt
    # SELF_BIN swaps only the binary the seat path resolves (the real daemon
    # still selects the token); SUBJECT runs a variant copy of the scripts dir.
    env -i PATH="$PATH" HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" LOOM_WORKSPACE="$LOOM_WORKSPACE" \
        CLAUDE_CODE_PROMPT_CACHE_TTL=1h CLAUDE_CODE_SUBAGENT_PROMPT_CACHE_TTL=1h \
        LOOM_CLAUDE_EXCLUDE_DYNAMIC_SYSTEM_PROMPT=0 \
        LOOM_DAEMON_SELF_BIN="${SELF_BIN:-$daemon}" LOOM_DAEMON_BIN="$daemon" LOOM_TOKEN_SPREAD_TOP_N=1 \
        LOOM_SWEEP_CPU_QUOTA=0 LOOM_SWEEP_NICE=0 LOOM_SWEEP_CONTAINERIZED="$LOOM_SWEEP_CONTAINERIZED" \
        LOOM_SWEEP_CREDENTIAL_PROXY="${LOOM_SWEEP_CREDENTIAL_PROXY:-0}" \
        LOOM_SHARED_TOKENS_DIR="$LOOM_SHARED_TOKENS_DIR" LOOM_CLAUDE_SEAT_ROOT="$LOOM_CLAUDE_SEAT_ROOT" \
        LOOM_CLAUDE_EXPECTED_CONTAINER_ID="${LOOM_CLAUDE_EXPECTED_CONTAINER_ID:-}" \
        CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-}" CLAUDE_CONFIG_DIR="${CLAUDE_CONFIG_DIR:-}" \
        LOOM_TOKEN_NAME="${LOOM_TOKEN_NAME:-}" CLAUDE_CODE_OAUTH_TOKEN="${CLAUDE_CODE_OAUTH_TOKEN:-}" \
        "${SUBJECT:-$scripts}/spawn-claude.sh" "$@" -p "/loom:builder 42" >out 2>log || status=$?
    [[ "$status" = "$expected" ]] || { cat log >&2; echo "expected exit $expected, got $status" >&2; exit 1; }
}
# variant_scripts <name> <sed-script> -- a sibling of the scripts dir whose
# spawn-claude.sh is a copy with its marker rewritten; everything else is
# symlinked, so the copy resolves the same libs as the original.
variant_scripts() {
    local dir="$scratch/$1" f
    mkdir -p "$dir"
    for f in "$scripts"/*; do
        [[ "${f##*/}" != spawn-claude.sh ]] || continue
        ln -s "$f" "$dir/${f##*/}"
    done
    sed "$2" "$scripts/spawn-claude.sh" > "$dir/spawn-claude.sh"
    chmod +x "$dir/spawn-claude.sh"
}
# Capture the same representative command through the host adapter.
LOOM_CLAUDE_SEAT_ROOT='' run 0
cp out expected
check_seat() {
    run 0
    cmp out expected
    grep -qx after result.txt
    grep -q "containment=claude-session.*container_id=$2.*image_digest=sha256:" log
    # Explicit scheduling opt-outs hold inside the seat too.
    ! grep -q 're-exec at nice' log
    grep -qx '/loom:builder 42' "$LOOM_CLAUDE_SEAT_ROOT/$1/home/transcript"
}
printf 'beta|available\nalpha|available\n' > "$LOOM_SHARED_TOKENS_DIR/.ranking"
printf -v admitted_id '%064d' 0
admitted_id="${admitted_id//0/b}"
LOOM_CLAUDE_EXPECTED_CONTAINER_ID="$admitted_id" check_seat beta bbbbbbbb
: > "$LOOM_CLAUDE_SEAT_ROOT/execs"
touch "$LOOM_CLAUDE_SEAT_ROOT/beta/replaced"
LOOM_CLAUDE_EXPECTED_CONTAINER_ID="$admitted_id" run 78
grep -q 'changed after command admission' log
[[ ! -s "$LOOM_CLAUDE_SEAT_ROOT/execs" && ! -e result.txt ]]
rm "$LOOM_CLAUDE_SEAT_ROOT/beta/replaced"
check_seat beta bbbbbbbb
rm "$LOOM_SHARED_TOKENS_DIR/.ranking"
echo alpha > "$LOOM_SHARED_TOKENS_DIR/.allowlist"
LOOM_SWEEP_CONTAINERIZED=1 check_seat alpha aaaaaaaa
rm "$LOOM_SHARED_TOKENS_DIR/.allowlist"
printf 'alpha|exhausted\nbeta|available\n' > "$LOOM_SHARED_TOKENS_DIR/.ranking"
check_seat beta bbbbbbbb
touch fail
run 42
source "$scripts/lib/classify-error.sh"
[[ "$(classify_error "$(cat log)" 42 claude)" = TOKEN_EXPIRED ]]
run 42 --use-wrapper
grep -q '401 Invalid bearer token' out
# The host, not the seat, records the dead login: the seat's pool is unreachable.
grep -q '^[^ ]* beta auth-dead' "$LOOM_SHARED_TOKENS_DIR/.bad_tokens"
[[ ! -e "$LOOM_CLAUDE_SEAT_ROOT/beta/home/.loom-account-failure" ]]
rm fail
# Both accounts rank available; the next dispatch skips the marked account.
printf 'beta|available\nalpha|available\n' > "$LOOM_SHARED_TOKENS_DIR/.ranking"
run 0
grep -q 'name=alpha' log
# Pin selection to beta: every case below puts its fixture marker on beta, so
# an unranked (random) draw of alpha would skip the violation under test.
rm "$LOOM_SHARED_TOKENS_DIR/.bad_tokens"
printf 'beta|available\nalpha|available\n' > "$LOOM_SHARED_TOKENS_DIR/.ranking"
# #15879: a daemon below the floor refuses the step (exit 78) and names the
# floor it reads back from this file's own marker, so the gate's version and
# the message's version are the same string. The expected value is pulled from
# the marker independently (awk, not the script's sed); a bumped marker moves
# both together.
SELF_BIN="$scratch/bin/old-daemon" run 78
grep -q "requires an updated loom-daemon >= $(awk '/^[[:space:]]*#[[:space:]]*requires-daemon: session-exec >= /{print $5; exit}' "$scripts/spawn-claude.sh") with session-exec claude-seat" log
# The message tracks the marker with no other edit...
variant_scripts bumped 's/^\([[:space:]]*#[[:space:]]*requires-daemon: session-exec >= \)[0-9][0-9.]*/\19.9.9/'
SUBJECT="$scratch/bumped" SELF_BIN="$scratch/bin/old-daemon" run 78
grep -q 'requires an updated loom-daemon >= 9.9.9 with session-exec claude-seat' log
# ...and so does a marker reformatted with the whitespace the gate's grammar
# accepts between its tokens — any run of spaces or tabs, not only single
# spaces (#15995). The read is lib/locate-daemon-bin.sh's one marker parser,
# so it cannot drift narrower than check-daemon-subcommand-versions.sh and
# drop a marker the gate holds well-formed to the version-less wording.
variant_scripts spaced $'s/^[[:space:]]*#[[:space:]]*requires-daemon: session-exec >= [0-9][0-9.]*/\t#\t requires-daemon:\t session-exec\t>=\t9.9.9/'
SUBJECT="$scratch/spaced" SELF_BIN="$scratch/bin/old-daemon" run 78
grep -q 'requires an updated loom-daemon >= 9.9.9 with session-exec claude-seat' log
# ...and an unreadable marker falls back to the version-less wording rather
# than turning the exit-78 refusal into a `set -e` abort.
variant_scripts unmarked '/^[[:space:]]*#[[:space:]]*requires-daemon: session-exec >= /d'
SUBJECT="$scratch/unmarked" SELF_BIN="$scratch/bin/old-daemon" run 78
grep -q 'requires an updated loom-daemon with session-exec claude-seat' log
grep -q 'ERROR.*selected Claude seat.*>=' log && { cat log >&2; echo "an unreadable marker still named a floor" >&2; exit 1; }
touch "$LOOM_CLAUDE_SEAT_ROOT/beta/wrong-home"
run 78
grep -q 'registered home' log
rm "$LOOM_CLAUDE_SEAT_ROOT/beta/wrong-home"
touch "$LOOM_CLAUDE_SEAT_ROOT/beta/pool-mounted"
run 78
grep -q 'overlapping seat state or the token pool' log
rm "$LOOM_CLAUDE_SEAT_ROOT/beta/pool-mounted"
CLAUDE_CODE_OAUTH_TOKEN=fixture-oauth-alpha LOOM_TOKEN_NAME=beta run 78
grep -q 'does not match' log
LOOM_SWEEP_CONTAINERIZED=1 LOOM_SWEEP_CREDENTIAL_PROXY=1 run 78
grep -q 'credential-proxied dispatch' log
touch "$LOOM_CLAUDE_SEAT_ROOT/beta/stopped"
run 78
grep -q 'category=SESSION_DOWN' log
# A mixed pool keeps an unadopted account on its configured transport.
rm "$LOOM_CLAUDE_SEAT_ROOT/beta/.session-managed.json"
LOOM_CLAUDE_EXPECTED_CONTAINER_ID="$admitted_id" run 78
grep -q 'no longer registered for this account' log
[[ ! -e result.txt ]]
run 0
grep -q 'mode=bare-metal' log
# Unadopted account on a seat-bearing host: the wrapper marks it bad directly
# (host branch of record_host_account_failure, no seat record involved).
rm -f "$LOOM_SHARED_TOKENS_DIR/.bad_tokens"
touch fail
run 42 --use-wrapper
grep -q '^[^ ]* [a-z]* auth-dead' "$LOOM_SHARED_TOKENS_DIR/.bad_tokens"
rm fail "$LOOM_SHARED_TOKENS_DIR/.bad_tokens" "$LOOM_SHARED_TOKENS_DIR/.ranking"
rm "$LOOM_SHARED_TOKENS_DIR/"*.token
run 78
grep -q 'Token selection failed' log

# The real adapter uses the daemon's mount plan for ephemeral steps. An
# external Cargo bind can carry their user command store at its original path.
printf '[workspace]\n' > Cargo.toml
target="$scratch/external-target"
config="$target/claude-config"
mkdir -p "$config/commands/loom"
printf 'User Builder role\n' > "$config/commands/loom/builder.md"
cat > "$scratch/bin/mount-daemon" <<SH
#!/usr/bin/env bash
if [[ "\${1:-}" == worker && "\${2:-}" == claude-ephemeral-mounts ]]; then
    touch "$scratch/mount-plan-used"
fi
exec "$daemon" "\$@"
SH
chmod +x "$scratch/bin/mount-daemon"
LOOM_SWEEP_CONTAINERIZED=1 CARGO_TARGET_DIR="$target" CLAUDE_CONFIG_DIR="$config" \
    CLAUDE_CODE_OAUTH_TOKEN=fixture-ephemeral LOOM_TOKEN_NAME=host-account \
    SELF_BIN="$scratch/bin/mount-daemon" run 0
[[ -e "$scratch/mount-plan-used" ]]
grep -Fxq "$target:$target" "$LOOM_CLAUDE_SEAT_ROOT/run-args"
grep -Fxq "CARGO_TARGET_DIR=$target" "$LOOM_CLAUDE_SEAT_ROOT/run-args"
grep -Fxq 'CLAUDE_CONFIG_DIR' "$LOOM_CLAUDE_SEAT_ROOT/run-args"

if grep -r -F 'fixture-oauth-' "$LOOM_CLAUDE_SEAT_ROOT" out log; then exit 1; fi
echo 'PASS Claude seat dispatch, selection, transcript isolation, classifier and exit status'
