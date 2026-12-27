#!/usr/bin/env bash
# Exercise the OpenCode seat route and the supervised session-exec transport using
# a fake Docker and a fake OpenCode CLI. Only Docker and the provider CLI are
# stand-ins: the routing, the transport, the in-container re-run of the native
# dispatcher and the launch records are the real code (issue #14370).
set -euo pipefail
scripts="$(cd "$(dirname "$0")/.." && pwd)"
source "$scripts/tests/lib/require-daemon-bin.sh"
loom_test_require_daemon_bin --self-only --path "$scripts" "session-exec protocol" "spawn-worker"
daemon="$LOOM_DAEMON_SELF_BIN"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
export LOOM_WORKSPACE="$PWD/repo" LOOM_OPENCODE_SEAT_ROOT="$PWD/seats"
export HOME="$PWD/operator" LOOM_SWEEP_NICE=0 LOOM_SWEEP_CPU_QUOTA=0
export LOOM_DAEMON_BIN="$daemon"
unset LOOM_SPAWN_CONTAINERIZED LOOM_ROLE LOOM_ACCOUNT_NAME LOOM_ACCOUNT_PROVIDER \
    LOOM_NATIVE_AUTH_FILE LOOM_OPENCODE_SEAT_ACTIVE ZAI_API_KEY
mkdir -p "$LOOM_WORKSPACE/.loom" "$HOME" bin
# An existing shared pool directory is shielded even while empty; the
# `pool-mounted` case below mounts the home directory over it.
mkdir -p "$HOME/.loom/tokens"
git -C "$LOOM_WORKSPACE" init -q
ln -s "$scripts" "$LOOM_WORKSPACE/.loom/scripts"
mkdir -p seats/alpha/data seats/alpha/config
chmod 700 seats/alpha seats/alpha/data seats/alpha/config
touch "$LOOM_OPENCODE_SEAT_ROOT/alpha/.session-managed.json"

cat > bin/docker <<'PY'
#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
root = Path(os.environ['LOOM_OPENCODE_SEAT_ROOT'])
cid = 'a' * 64
if any('fixture-zai-key' in arg for arg in args):
    sys.exit('credential value appeared in Docker argv')
if args[0] == 'inspect':
    seat = root / args[-1].removeprefix('loom-opencode-session-')
    data, config = seat / 'data', seat / 'config'
    if (seat / 'wrong-data').exists():
        data = root / 'other' / 'data'
    labels = {'loom.session-runtime': 'opencode', 'loom.containment': 'opencode-session',
              'loom.session-posture': 'container-boundary-v1'}
    if (seat / 'claude-labels').exists():
        labels['loom.session-runtime'], labels['loom.containment'] = 'claude', 'claude-session'
    state = {'Id': cid, 'Image': 'sha256:' + 'c' * 64,
             'State': {'Running': not (seat / 'stopped').exists()},
             'Config': {'Image': 'operator/session-opencode:test', 'Labels': labels},
             'HostConfig': {'Privileged': False, 'CapDrop': ['ALL'],
                            'SecurityOpt': ['no-new-privileges']},
             'Mounts': [{'Type': 'bind', 'Source': str(data), 'RW': True,
                         'Destination': '/home/loom/.loom-opencode-seat/data'},
                        {'Type': 'bind', 'Source': str(config), 'RW': True,
                         'Destination': '/home/loom/.loom-opencode-seat/config'},
                        {'Type': 'bind', 'Source': os.getcwd(), 'Destination': os.getcwd(), 'RW': True}]}
    if (seat / 'pool-mounted').exists():
        state['Mounts'].append({'Type': 'bind', 'Source': os.environ['HOME'],
                                'Destination': '/extra', 'RW': False})
    print(json.dumps([state]))
    sys.exit(0)
assert args.pop(0) == 'exec'
# Like the real image plus the seat's `docker run`: the container's own env, never
# the host's. Only what the exec passes by `--env` reaches the worker.
env = {'PATH': os.environ['PATH'], 'HOME': str(root.parent / 'image-home'),
       'XDG_DATA_HOME': '/home/loom/.loom-opencode-seat/data',
       'XDG_CONFIG_HOME': '/home/loom/.loom-opencode-seat/config',
       'OPENCODE_DISABLE_AUTOUPDATE': '1'}
Path(env['HOME']).mkdir(parents=True, exist_ok=True)
while args[0].startswith('-'):
    opt = args.pop(0)
    if opt == '--workdir':
        os.chdir(args.pop(0))
    elif opt in ('--env', '-e'):
        key, sep, val = args.pop(0).partition('=')
        env[key] = val if sep else os.environ[key]
    else:
        assert opt == '-i', opt
assert args.pop(0) in (cid, 'loom-opencode-session-alpha')
assert args[:2] == ['loom-daemon', 'session-exec'], args
if args[2] == 'protocol':
    print('loom-session-exec-v1')
    sys.exit(0)
assert args[2] == 'worker', args
os.execve(os.environ['LOOM_DAEMON_SELF_BIN'], args, env)
PY
cat > bin/opencode <<'CLI'
#!/usr/bin/env bash
set -eu
if [[ "$1" = --version ]]; then echo "1.19.6"; exit 0; fi
[[ "$1" = run && "$2" = --format && "$3" = json ]]
[[ "$(cat source.txt)" = before ]]
printf 'after\n' > result.txt
printf 'seat=%s xdg=%s key=%s auth=%s root=%s\n' \
    "${LOOM_OPENCODE_SEAT_ACTIVE:-}" "${XDG_DATA_HOME:-}" "${ZAI_API_KEY:-}" \
    "${LOOM_NATIVE_AUTH_FILE:-}" "${LOOM_OPENCODE_SEAT_ROOT:-}" > seat-env.txt
CLI
chmod +x bin/*
export PATH="$scratch/bin:$PATH"
cd "$LOOM_WORKSPACE"
echo before > source.txt
seat_marker='containment=opencode-session container_id=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa image_digest=sha256:'
run() {
    local expected="${1:-0}"
    shift || true
    local status=0
    rm -f result.txt seat-env.txt
    env -i PATH="$PATH" HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" LOOM_WORKSPACE="$LOOM_WORKSPACE" \
        LOOM_DAEMON_BIN="$daemon" LOOM_DAEMON_SELF_BIN="$daemon" LOOM_RUNTIME=opencode \
        LOOM_SWEEP_CPU_QUOTA=0 LOOM_SWEEP_NICE=0 LOOM_OPENCODE_SEAT_ROOT="$LOOM_OPENCODE_SEAT_ROOT" \
        ZAI_API_KEY="fixture-zai-key" \
        LOOM_ACCOUNT_PROVIDER="${LOOM_ACCOUNT_PROVIDER:-}" LOOM_ACCOUNT_NAME="${LOOM_ACCOUNT_NAME:-}" \
        LOOM_NATIVE_AUTH_FILE="${LOOM_NATIVE_AUTH_FILE:-}" \
        LOOM_NATIVE_CREDENTIAL_PROXY="${LOOM_NATIVE_CREDENTIAL_PROXY:-}" \
        "$scripts/spawn-worker.sh" --profile zai-flash -p "hello" "$@" >out 2>log || status=$?
    [[ "$status" = "$expected" ]] || { cat log >&2; echo "expected exit $expected, got $status" >&2; exit 1; }
}
refuses() {
    run 78
    grep -q -- "$1" log || { cat log >&2; echo "missing refusal: $1" >&2; exit 1; }
}

# Without the identity pair the launch is the host path, byte for byte (the
# host's own environment reaches the CLI, seat root included).
run
grep -q '^seat= xdg= key=fixture-zai-key auth=' seat-env.txt
grep -qx after result.txt
! grep -q 'opencode-session' log

# A named, registered seat: the real transport runs the real dispatcher inside.
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha run
grep -qx 'seat=1 xdg=/home/loom/.loom-opencode-seat/data key=fixture-zai-key auth= root=' seat-env.txt
grep -qx after result.txt
grep -q "# LOOM_SEAT seat=alpha container=loom-opencode-session-alpha containment=opencode-session" log
grep -q "# LOOM_SEAT_DISPATCH dispatched_at=" log
grep -q "# LOOM_SEAT_FIRST_ACTIVITY dispatched_at=.* first_activity_at=.* elapsed_ms=" log
grep -q "$seat_marker" log
# The credential travelled by name: never a value on any Docker argv, and the
# host's seat root, auth-file and pool variables never reached the worker.
! grep -q 'fixture-zai-key' log
LOOM_ACCOUNT_PROVIDER=OpenCode LOOM_ACCOUNT_NAME=alpha run
grep -qx 'seat=1 xdg=/home/loom/.loom-opencode-seat/data key=fixture-zai-key auth= root=' seat-env.txt

# A named seat never falls back to the host.
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=mallory refuses 'OpenCode seat "mallory" is not registered'
LOOM_ACCOUNT_PROVIDER=opencode refuses 'LOOM_ACCOUNT_NAME is unset'
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=../x refuses 'invalid OpenCode seat name'
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha LOOM_NATIVE_AUTH_FILE="$scratch/auth.json" \
    refuses 'LOOM_NATIVE_AUTH_FILE is set'
# The bundled profile declares credentialProxy; that alone is not an armed
# proxy (the seat launched above). With the toggle on it is, and is refused.
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha LOOM_NATIVE_CREDENTIAL_PROXY=1 \
    refuses 'credential substitution (credentialProxy)'
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha run
touch "$LOOM_OPENCODE_SEAT_ROOT/alpha/stopped"
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha refuses 'category=SESSION_DOWN'
rm "$LOOM_OPENCODE_SEAT_ROOT/alpha/stopped"
touch "$LOOM_OPENCODE_SEAT_ROOT/alpha/claude-labels"
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha refuses 'is not a managed OpenCode seat'
rm "$LOOM_OPENCODE_SEAT_ROOT/alpha/claude-labels"
touch "$LOOM_OPENCODE_SEAT_ROOT/alpha/wrong-data"
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha refuses 'does not mount its registered data directory'
rm "$LOOM_OPENCODE_SEAT_ROOT/alpha/wrong-data"
touch "$LOOM_OPENCODE_SEAT_ROOT/alpha/pool-mounted"
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha refuses 'overlapping seat state or a credential pool'
rm "$LOOM_OPENCODE_SEAT_ROOT/alpha/pool-mounted"
LOOM_OPENCODE_SEAT_ROOT='' LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha \
    refuses 'seats are disabled'
LOOM_ACCOUNT_PROVIDER=opencode LOOM_ACCOUNT_NAME=alpha run
grep -qx 'seat=1 xdg=/home/loom/.loom-opencode-seat/data key=fixture-zai-key auth= root=' seat-env.txt
echo "ok: OpenCode seat route and supervised dispatch"
