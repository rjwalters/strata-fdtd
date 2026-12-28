#!/usr/bin/env bash
# test-spawn-codex-session-exec.sh — the session-exec invocation's shape
# (issue #8518), split out of test-spawn-codex.sh.
#
# What #8518 fixed: `docker exec` inherits neither the caller's cwd nor its
# environment, so the released invocation started Codex in the image's WORKDIR
# (/home/loom) — never a repository, never a trusted project — and every
# headless dispatch into a session container died with "Not inside a trusted
# directory". The invocation must now carry `--workdir "$PWD"` and
# `--env LOOM_WORKSPACE=…`, forward only Loom's own context variables, and
# never leak the host's HOME/PATH/CODEX_HOME or ambient credentials into the
# account's container (the container owns its CODEX_HOME, ADR-0017 Decision 1).
#
# Hermetic: LOOM_CODEX_NO_EXEC=1 argv-preview mode — never touches docker or
# codex.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPAWN_CODEX="$(cd "$SCRIPT_DIR/.." && pwd)/spawn-codex.sh"

# The suite's result must not depend on the caller's session (#15140, #15188).
# A daemon-dispatched Builder exports LOOM_ROLE, LOOM_MODEL,
# LOOM_CODEX_AUTH_MODE_CHECK and LOOM_RUNTIME (model-pin, auth-mode and
# forwarded-variable cases read them); CI's runner has none of them. Scrub them
# once here. Every case that needs one sets it on its own run_* / env line, and
# the per-case `env -u` lists below stay as belt and braces. LOOM_DAEMON_BIN is
# the caller's managed/probed daemon, never this suite's subject.
# LOOM_PICK_JOURNAL is a dispatched caller's own step journal: the relay cases
# below would drain — and remove — that real file, so each names its own
# (#17083).
unset LOOM_ROLE LOOM_MODEL LOOM_CODEX_AUTH_MODE_CHECK LOOM_RUNTIME LOOM_DAEMON_BIN LOOM_PICK_JOURNAL

# THIS checkout's build, up front, or nothing (#10662): the boundary below is
# the real `loom-daemon session-exec posture`, and spawn-codex.sh execs it.
# shellcheck source=lib/require-daemon-bin.sh
source "$SCRIPT_DIR/lib/require-daemon-bin.sh"
loom_test_require_daemon_bin --self-only --path "$(cd "$SCRIPT_DIR/.." && pwd)" session-exec

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'
TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

assert_contains() {
    local needle="$1" haystack="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" == *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg"
        echo "    Expected to contain: '$needle'"
        echo "    Actual: '$haystack'"
    fi
}

assert_not_contains() {
    local needle="$1" haystack="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$haystack" != *"$needle"* ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg"
        echo "    Expected NOT to contain: '$needle'"
        echo "    Actual: '$haystack'"
    fi
}

assert_eq() {
    local want="$1" got="$2" msg="$3"
    TESTS_RUN=$((TESTS_RUN + 1))
    if [[ "$got" == "$want" ]]; then
        TESTS_PASSED=$((TESTS_PASSED + 1))
        echo -e "  ${GREEN}PASS${NC}: $msg"
    else
        TESTS_FAILED=$((TESTS_FAILED + 1))
        echo -e "  ${RED}FAIL${NC}: $msg"
        echo "    Expected: '$want'"
        echo "    Actual:   '$got'"
    fi
}

TMPROOT="$(mktemp -d)"
source "$SCRIPT_DIR/lib/session-lock-sandbox.sh" "$TMPROOT"

# A profile adopted by a prior `loom-daemon accounts session start` — marked
# with the exact sentinel session_lifecycle::mark_session_managed writes.
PROFILE="$TMPROOT/profiles/acct"
mkdir -p "$PROFILE"
printf '{"token":"stub"}\n' > "$PROFILE/auth.json"
printf '{"hooks":{}}\n' > "$PROFILE/hooks.json"
printf '' > "$PROFILE/config.toml"
printf '{}\n' > "$PROFILE/loom-codex-hooks.json"
printf '{"schema_version":1,"container_name":"loom-codex-session-acct","adopted_at_unix":0}\n' \
    > "$PROFILE/.session-managed.json"

# The workspace spawn-codex.sh resolves; pinned so the expected string is exact.
WS="$TMPROOT/ws"
mkdir -p "$WS/.loom"

echo "Testing spawn-codex.sh session-exec invocation shape (#8518)..."

out="$(cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE \
    LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS" \
    LOOM_CODEX_HOME="$PROFILE" \
    HOME="$TMPROOT/fake-home" \
    bash "$SPAWN_CODEX" -p "hi" 2>&1 || true)"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"

assert_contains "session-exec host --container loom-codex-session-acct --workdir $WS --env LOOM_WORKSPACE=$WS --env CARGO_INCREMENTAL=0" "$line" \
    "the exec carries the caller's cwd as --workdir and LOOM_WORKSPACE, before the container name"
assert_contains " -- codex exec " "$line" \
    "…then the container name, then the codex argv"
assert_contains " hi" "$line" "…and the prompt survives at the end of the argv"
assert_not_contains "HOME=" "$line" \
    "host HOME / CODEX_HOME are never forwarded (the container owns its CODEX_HOME)"
assert_not_contains "PATH=" "$line" \
    "host PATH is never forwarded"

# Loom context variables ride across explicitly; unrelated host env does not.
out="$(cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE \
    LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS" \
    LOOM_CODEX_HOME="$PROFILE" \
    LOOM_ROLE=curator LOOM_SWEEP_ID=sweep-1 ANTHROPIC_API_KEY=never-forward-me \
    CARGO_PROFILE_DEV_DEBUG=line-tables-only \
    bash "$SPAWN_CODEX" -p "hi" 2>&1 || true)"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"
assert_contains "--env LOOM_ROLE=curator" "$line" "LOOM_ROLE is forwarded into the container"
assert_contains "--env LOOM_SWEEP_ID=sweep-1" "$line" "LOOM_SWEEP_ID is forwarded into the container"
assert_contains "--env CARGO_PROFILE_DEV_DEBUG=line-tables-only" "$line" "the #11190 debuginfo cap is forwarded into the container"
assert_not_contains "never-forward-me" "$line" \
    "an ambient provider credential in the host env is never forwarded"

# The dispatcher's lease context crosses with its claim marker, so the session
# reads the lease its dispatcher published as its own; and the commit identity
# git resolves on the host crosses as GIT_AUTHOR_*/GIT_COMMITTER_* (the session
# image has no global git config).
IDENT_HOME="$TMPROOT/ident-home"
mkdir -p "$IDENT_HOME"
printf '[user]\n\tname = fleet-bot[bot]\n\temail = 1+fleet-bot[bot]@users.noreply.example.invalid\n' > "$IDENT_HOME/.gitconfig"
out="$(cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE \
    -u GIT_AUTHOR_NAME -u GIT_AUTHOR_EMAIL -u GIT_COMMITTER_NAME -u GIT_COMMITTER_EMAIL \
    LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS" \
    LOOM_CODEX_HOME="$PROFILE" HOME="$IDENT_HOME" GIT_CONFIG_NOSYSTEM=1 \
    LOOM_SWEEP_CLAIM_OWNED=20 LOOM_SWEEP_LEASE_RENEW_DISPATCHED=20 LOOM_LEASE_HOST_ID=fleet-host-7 \
    LOOM_LEASE_PUBLISH_HOSTNAME=1 \
    bash "$SPAWN_CODEX" -p "hi" 2>&1 || true)"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"
assert_contains "--env LOOM_SWEEP_CLAIM_OWNED=20" "$line" "the claim marker is forwarded into the container"
assert_contains "--env LOOM_SWEEP_LEASE_RENEW_DISPATCHED=20" "$line" "the dispatch's lease-renewal marker is forwarded with it"
assert_contains "--env LOOM_LEASE_HOST_ID=fleet-host-7" "$line" "the dispatcher's lease host id is forwarded with it"
assert_contains "--env LOOM_LEASE_PUBLISH_HOSTNAME=1" "$line" "the raw-publish opt-in travels with the lease host id (#13998): publish and compare must agree on the same form"
assert_contains "--env GIT_AUTHOR_NAME=fleet-bot[bot]" "$line" "the host's git user.name is forwarded as the author name"
assert_contains "--env GIT_COMMITTER_NAME=fleet-bot[bot]" "$line" "…and as the committer name"
assert_contains "--env GIT_AUTHOR_EMAIL=1+fleet-bot[bot]@users.noreply.example.invalid" "$line" "the host's git user.email is forwarded as the author email"
assert_contains "--env GIT_COMMITTER_EMAIL=1+fleet-bot[bot]@users.noreply.example.invalid" "$line" "…and as the committer email"

# An identity already exported wins over the host config; with neither, none is invented.
out="$(cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE \
    -u GIT_AUTHOR_EMAIL -u GIT_COMMITTER_NAME -u GIT_COMMITTER_EMAIL \
    LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS" \
    LOOM_CODEX_HOME="$PROFILE" HOME="$IDENT_HOME" GIT_CONFIG_NOSYSTEM=1 \
    GIT_AUTHOR_NAME=explicit-author \
    bash "$SPAWN_CODEX" -p "hi" 2>&1 || true)"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"
assert_contains "--env GIT_AUTHOR_NAME=explicit-author" "$line" "an exported GIT_AUTHOR_NAME wins over the host config"
assert_contains "--env GIT_COMMITTER_NAME=fleet-bot[bot]" "$line" "…while the unset committer name still comes from it"
out="$(cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE \
    -u GIT_AUTHOR_NAME -u GIT_AUTHOR_EMAIL -u GIT_COMMITTER_NAME -u GIT_COMMITTER_EMAIL \
    LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS" \
    LOOM_CODEX_HOME="$PROFILE" HOME="$TMPROOT/no-ident-home" GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null \
    bash "$SPAWN_CODEX" -p "hi" 2>&1 || true)"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"
assert_contains " -- codex exec " "$line" "a host with no git identity still dispatches"
assert_not_contains "GIT_AUTHOR" "$line" "…and no identity is invented for the container"
assert_not_contains "GIT_COMMITTER" "$line" "…for author or committer"

# A non-adopted profile is untouched: bare-metal, no docker, no --workdir.
GOOD="$TMPROOT/profiles/bare"
mkdir -p "$GOOD"
printf '{"token":"stub"}\n' > "$GOOD/auth.json"
out="$(cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE \
    LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS" \
    LOOM_CODEX_HOME="$GOOD" \
    bash "$SPAWN_CODEX" -p "hi" 2>&1 || true)"
assert_contains "would-exec: codex exec" "$out" "a non-session-managed profile still dispatches bare-metal"
assert_not_contains "--workdir" "$out" "bare-metal dispatch has no docker --workdir"

# --- Issue #9979: the container is the boundary -------------------------------
# Codex's bubblewrap sandbox cannot start inside a session container, so a
# session dispatch runs `-s danger-full-access` — but ONLY into a container the
# REAL `loom-daemon session-exec posture` (built from this tree) has checked:
# posture label AND actual HostConfig. A fake docker answers `docker inspect`
# with JSON; the full property matrix is pinned in session_exec/posture_tests.rs.
echo ""
echo "Testing the session container boundary (#9979)..."
FAKE_DOCKER="$TMPROOT/fake-docker"
cat > "$FAKE_DOCKER" <<'FAKE'
#!/usr/bin/env bash
# Answers `docker inspect ... <container>` with $FAKE_INSPECT (JSON), and the
# posture gate's `docker exec <c> sha256sum -- <profile controls>` from
# $CODEX_HOME: the container sees the host's copy, except a control named in
# $FAKE_CONTROLS_STALE (a host-side replace the file bind did not follow).
if [[ "$1" == "exec" && "$3" == "sha256sum" ]]; then
    command -v sha256sum >/dev/null && sum=(sha256sum) || sum=(shasum -a 256)
    for p in "${@:5}"; do
        [[ -f "$CODEX_HOME/${p##*/}" && "${p##*/}" != "${FAKE_CONTROLS_STALE:-}" ]] || continue
        printf '%s  %s\n' "$("${sum[@]}" < "$CODEX_HOME/${p##*/}" | cut -d' ' -f1)" "$p"
    done
    exit 0
fi
[[ "$1" == "inspect" ]] || exit 1
[[ -n "${FAKE_INSPECT+x}" ]] || { echo "[]"; echo "Error: No such object" >&2; exit 1; }
printf '%s\n' "$FAKE_INSPECT"
FAKE
chmod +x "$FAKE_DOCKER"

# state <running> <labels-json> [<hostconfig-json>] [<mounts-json>]
HC_OK='{"Privileged":false,"NetworkMode":"bridge","CapDrop":["ALL"],"SecurityOpt":["no-new-privileges"]}'
# control_mount <file> [<RW>]: the read-only bind of one profile control.
control_mount() {
    printf '{"Type":"bind","Source":"%s/%s","Destination":"/home/loom/.codex-profile/%s","RW":%s}' \
        "$PROFILE" "$1" "$1" "${2:-false}"
}
CONTROLS="$(control_mount hooks.json),$(control_mount config.toml),$(control_mount loom-codex-hooks.json)"
state() {
    printf '[{"State":{"Running":%s},"Config":{"Labels":%s},"HostConfig":%s,"Mounts":%s}]' \
        "$1" "$2" "${3:-$HC_OK}" "${4:-[$CONTROLS]}"
}
HOST_LABEL='{"loom.session-posture":"container-boundary-v1"}'
CLONE_LABEL='{"loom.workspace-mode":"private-clone"}'

session_run() {
    # $1 = FAKE_INSPECT value ("__unset__" for a missing container); rest = env/args
    local inspect="$1"; shift
    local -a envs=(LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS"
        LOOM_CODEX_HOME="$PROFILE" LOOM_CODEX_SESSION_DOCKER="$FAKE_DOCKER")
    [[ "$inspect" != "__unset__" ]] && envs+=(FAKE_INSPECT="$inspect")
    (cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE -u FAKE_INSPECT -u GH_CONFIG_DIR \
        -u LOOM_CODEX_CONTAINER_SANDBOX -u LOOM_PRIVATE_LEASE_FD "${envs[@]}" "$@" 2>&1; echo "rc=$?")
}

# Hardened host-mode container: the requested workspace-write becomes
# danger-full-access, and the requested mode is still named in the log.
out="$(session_run "$(state true "$HOST_LABEL")" bash "$SPAWN_CODEX" -p "hi" --dangerously-skip-permissions)"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"
assert_contains "-s danger-full-access" "$line" "a hardened container runs Codex with its own sandbox off"
assert_not_contains "-s workspace-write" "$line" "the bwrap-dependent mode is never forwarded into the container"
assert_contains "sandbox=danger-full-access source=session-container-boundary requested=workspace-write" "$out" \
    "the audit line keeps the requested mode and names the container boundary"
assert_contains "posture=host" "$out" "the container posture is logged"

# An explicit `-s read-only` is replaced too (not forwarded alongside).
out="$(session_run "$(state true "$HOST_LABEL")" bash "$SPAWN_CODEX" -p "hi" -s read-only)"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"
assert_contains "-s danger-full-access" "$line" "an explicit -s is replaced inside the container"
assert_not_contains "read-only" "$line" "…and the explicit mode is not forwarded as well"

# Private-clone containers were created hardened (#8787) and qualify.
out="$(session_run "$(state true "$CLONE_LABEL")" bash "$SPAWN_CODEX" -p "hi")"
assert_contains "posture=private-clone" "$out" "a private-clone container qualifies"
assert_contains "-s danger-full-access" "$out" "…and runs Codex with its sandbox off"

# A container created before the hardening (no posture label) is refused: it
# mounted the whole checkout parent and the Claude token pool.
out="$(session_run "$(state true '{}')" bash "$SPAWN_CODEX" -p "hi")"
assert_contains "rc=78" "$out" "an unhardened container exits 78 (EX_CONFIG)"
assert_contains "created before the container-boundary hardening" "$out" "…naming why"
assert_contains "loom-daemon accounts session stop acct" "$out" "…and the recreate step"
assert_not_contains "would-exec:" "$out" "…before anything is dispatched"

# The label is not the posture: a labelled container whose ACTUAL settings
# are not hardened is refused with exit 78 before anything is dispatched.
for bad in \
    '{"Privileged":true,"NetworkMode":"bridge","CapDrop":["ALL"],"SecurityOpt":["no-new-privileges"]}|privileged=true' \
    '{"Privileged":false,"NetworkMode":"host","CapDrop":["ALL"],"SecurityOpt":["no-new-privileges"]}|host-namespace(network)' \
    '{"Privileged":false,"NetworkMode":"bridge","SecurityOpt":["no-new-privileges"]}|cap-drop-ALL-missing' \
    '{"Privileged":false,"NetworkMode":"bridge","CapDrop":["ALL"],"SecurityOpt":["no-new-privileges","seccomp=unconfined"]}|security-opt=seccomp=unconfined'; do
    for label in "$HOST_LABEL" "$CLONE_LABEL"; do
        out="$(session_run "$(state true "$label" "${bad%|*}")" bash "$SPAWN_CODEX" -p "hi" --dangerously-skip-permissions)"
        assert_contains "rc=78" "$out" "labelled $label but ${bad##*|}: exit 78"
        assert_contains "${bad##*|}" "$out" "…naming the violation (${bad##*|})"
        assert_not_contains "would-exec:" "$out" "…before anything is dispatched (${bad##*|})"
    done
done
out="$(session_run "$(state true "$HOST_LABEL" "$HC_OK" '[{"Source":"/var/run/docker.sock","Destination":"/var/run/docker.sock"}]')" bash "$SPAWN_CODEX" -p "hi")"
assert_contains "docker-socket-mounted" "$out" "a docker.sock mount is refused"

# The profile's hook-control files are part of the posture: with the sandbox
# off, a session that could rewrite hooks.json / config.toml /
# loom-codex-hooks.json could leave the NEXT session reading guard-ready while
# Codex skips Loom's hook. Each must be a read-only bind, under both labels.
for name in hooks.json config.toml loom-codex-hooks.json; do
    others="$(for o in hooks.json config.toml loom-codex-hooks.json; do [[ "$o" == "$name" ]] || printf '%s,' "$(control_mount "$o")"; done)"
    for label in "$HOST_LABEL" "$CLONE_LABEL"; do
        for mounts in "[${others}$(control_mount "$name" true)]" "[${others%,}]"; do
            out="$(session_run "$(state true "$label" "$HC_OK" "$mounts")" bash "$SPAWN_CODEX" -p "hi")"
            assert_contains "rc=78" "$out" "$name writable or unbound ($label): exit 78"
            assert_contains "profile-control-writable($name)" "$out" "…naming the control ($name)"
            assert_not_contains "would-exec:" "$out" "…before anything is dispatched ($name)"
        done
    done
done
# In host mode the container's copy must be the host's: a file bind does not
# follow a host-side replace (provisioning, accepting hook trust), so Codex
# would read a stale or missing registration while the host verifies ready.
for name in hooks.json config.toml loom-codex-hooks.json; do
    out="$(session_run "$(state true "$HOST_LABEL")" env FAKE_CONTROLS_STALE="$name" bash "$SPAWN_CODEX" -p "hi")"
    assert_contains "rc=78" "$out" "a host-mode container with a stale $name exits 78"
    assert_contains "does not see the host's copy of its profile control files: $name" "$out" "…naming it"
    assert_contains "loom-daemon accounts session stop acct" "$out" "…and the restart step"
    assert_not_contains "would-exec:" "$out" "…before anything is dispatched (stale $name)"
done

# A missing or stopped container never gets the sandbox dropped: the posture
# is unverifiable, the requested mode stands, and dispatch is refused
# downstream by `session-exec host` (asserted in test-spawn-codex.sh).
out="$(session_run "__unset__" bash "$SPAWN_CODEX" -p "hi" --dangerously-skip-permissions)"
assert_contains "posture not verified (not-running)" "$out" "a missing container is not treated as hardened"
assert_not_contains "danger-full-access" "$out" "…and the sandbox is not dropped for it"
out="$(session_run "$(state false "$HOST_LABEL")" bash "$SPAWN_CODEX" -p "hi" --dangerously-skip-permissions)"
assert_not_contains "danger-full-access" "$out" "a stopped container is not treated as hardened either"

# #10455: the REAL `session-exec host` names why it refuses. It announces
# SESSION_DOWN when docker answered that the container cannot take a dispatch
# (not running, restarting, or no such container), and only then: a probe it
# had to abandon says nothing about the container, so that refusal stays
# generic. Exit 78 in every case. `host` runs the `docker` on PATH.
REFUSAL='# LOOM_SESSION_REFUSAL v=1 category=SESSION_DOWN'
HOST_DOCKER_DIR="$TMPROOT/host-docker"
mkdir -p "$HOST_DOCKER_DIR"
host_refusal() {
    # $1 = body of the fake docker; prints host's stderr then "rc=<code>"
    printf '#!/usr/bin/env bash\n%s\n' "$1" > "$HOST_DOCKER_DIR/docker"
    chmod +x "$HOST_DOCKER_DIR/docker"
    ( { PATH="$HOST_DOCKER_DIR:$PATH" "$LOOM_DAEMON_SELF_BIN" session-exec host \
          --container loom-codex-session-acct --workdir "$WS" -- true >/dev/null; } 2>&1; echo "rc=$?")
}
out="$(host_refusal 'echo false')"
assert_contains "$REFUSAL" "$out" "session-exec host announces SESSION_DOWN for a container that is not running"
# It took the dispatch lock before its inspect, in the sandbox, not under the
# real ~/.loom (lib/session-lock-sandbox.sh, #10661).
lss_expect_lock loom-codex-session-acct
assert_contains "rc=78" "$out" "…and still refuses with 78"
out="$(host_refusal 'echo "Error: No such object" >&2; exit 1')"
assert_contains "$REFUSAL" "$out" "…and for a container docker does not have"
out="$(host_refusal 'exec sleep 30')"
assert_contains "probe abandoned (trigger=probe-deadline" "$out" "a wedged docker makes host abandon the probe"
assert_not_contains "LOOM_SESSION_REFUSAL" "$out" "…which is NOT announced as SESSION_DOWN: the container may be running"
assert_contains "rc=78" "$out" "…and refuses with 78 as it always did"

# --- #17083: the pick journal crosses the container boundary ------------------
# A session container cannot reach the host's LOOM_PICK_JOURNAL file (no
# session image mounts the host's temp directory; a private-clone seat holds
# no host path at all), so every journal write made inside one — a Judge's
# `forge verdict-labels --sha` — was lost and the step ended as the line-only
# `judge_step_v1 / reviewed`: 0 of 4,014 Codex Judge verdicts reached
# judge_v1 in the week to 2026-12-06. The transport gives the container its
# own copy of the file and appends the copy to the host's once the run has
# exited. The REAL `session-exec host` runs below against a `docker` that IS
# the container.
JOURNAL_DOCKER_DIR="$TMPROOT/journal-docker"
JOURNAL_LOG="$TMPROOT/journal-docker.log"
JOURNAL_ROOT="$TMPROOT/journal-container-root"
JOURNAL_HOST_DIR="$TMPROOT/journal-host"
mkdir -p "$JOURNAL_DOCKER_DIR" "$JOURNAL_ROOT" "$JOURNAL_HOST_DIR"
cat > "$JOURNAL_DOCKER_DIR/docker" <<'JOURNALDOCKER'
#!/usr/bin/env bash
# A session container's double for the pick-journal relay (#17083). It answers
# the inspect ($JOURNAL_MOUNTS_JSON), records every `--env` the execs carry
# and every exec itself in $JOURNAL_LOG, and answers the worker with its own
# acknowledgement — after journaling $JOURNAL_LINES into the copy it was
# given, as an in-container `forge verdict-labels` would. The transport's two
# relay execs run against the container's own root, $JOURNAL_ROOT, so its
# /tmp is never the host's. With JOURNAL_FAIL=1 they fail like a wedged
# engine's.
[[ "${1:-}" == inspect ]] && { printf '[{"State":{"Running":true},"Mounts":%s}]\n' "$JOURNAL_MOUNTS_JSON"; exit 0; }
[[ "${1:-}" == exec ]] || exit 125
shift
journal=""
while [[ "${1:-}" == -* ]]; do
    case "$1" in
        -i) shift;;
        --workdir) shift 2;;
        --env)
            if [[ "$2" == *=* ]]; then value="${2#*=}"; else value="${!2:-<unset>}"; fi
            printf 'env %s=%s\n' "${2%%=*}" "$value" >> "$JOURNAL_LOG"
            [[ "${2%%=*}" == LOOM_PICK_JOURNAL ]] && journal="$value"
            shift 2;;
        *) shift 2;;
    esac
done
shift   # the container
printf 'exec %s\n' "$*" >> "$JOURNAL_LOG"
case "$*" in
    "loom-daemon session-exec protocol") echo loom-session-exec-v1; exit 0;;
    "/bin/mkdir -p /tmp/loom-pick-journal")
        [[ "${JOURNAL_FAIL:-}" != 1 ]] || { echo "simulated engine failure" >&2; exit 125; }
        mkdir -p "$JOURNAL_ROOT/tmp/loom-pick-journal"; exit $?;;
    "/bin/sh -c "*" loom-pick-journal /tmp/loom-pick-journal/"*)
        [[ "${JOURNAL_FAIL:-}" != 1 ]] || { echo "simulated engine failure" >&2; exit 125; }
        exec /bin/sh -c "$3" "$4" "$JOURNAL_ROOT$5";;
    "loom-daemon session-exec worker --id "*" -- true")
        [[ "$journal" == /tmp/loom-pick-journal/* && -n "${JOURNAL_LINES:-}" ]] && printf '%s\n' "$JOURNAL_LINES" >> "$JOURNAL_ROOT$journal"
        printf '\036loom-session-clean:%s\037' "$5" >&2
        exit 0;;
esac
echo "unsupported exec: $*" >&2
exit 125
JOURNALDOCKER
chmod +x "$JOURNAL_DOCKER_DIR/docker"

# journal_host <mounts json> [session-exec host args...]: the real
# `session-exec host` for a `true` run, against the container double; its
# stderr, then "rc=".
journal_host() {
    local mounts="$1" err rc
    shift
    rc=0
    err="$(PATH="$JOURNAL_DOCKER_DIR:$PATH" JOURNAL_LOG="$JOURNAL_LOG" JOURNAL_ROOT="$JOURNAL_ROOT" \
        JOURNAL_LINES="${JOURNAL_LINES:-}" JOURNAL_MOUNTS_JSON="$mounts" \
        "$LOOM_DAEMON_SELF_BIN" session-exec host --container loom-codex-session-acct \
        --workdir "$WS" "$@" -- true 2>&1 >/dev/null)" || rc=$?
    printf 'rc=%s\n%s\n' "$rc" "$err"
}

JOURNAL_LINE1='{"kind":"reviewed","at":"2026-12-06T21:00:00Z","number":17083,"head_sha":"aaa111"}'
JOURNAL_LINE2='{"kind":"applied","at":"2026-12-06T21:00:01Z","number":17083,"is_pr":true,"action":"approved","by":"verdict-labels","head_sha":"aaa111"}'
JOURNAL_HOST="$JOURNAL_HOST_DIR/step-judge-17083-1.jsonl"
JOURNAL_COPY="/tmp/loom-pick-journal/step-judge-17083-1.jsonl"
# The container binds the workspace at path parity (as `session start` does)
# and nothing else; with JOURNAL_PARITY=1 it also binds the host's journal
# directory at its own path.
JOURNAL_MOUNTS_WS="[{\"Type\":\"bind\",\"Source\":\"$WS\",\"Destination\":\"$WS\",\"RW\":true}"
journal_mounts() {
    if [[ "${1:-}" == parity ]]; then
        printf '%s,{"Type":"bind","Source":"%s","Destination":"%s","RW":true}]' \
            "$JOURNAL_MOUNTS_WS" "$JOURNAL_HOST_DIR" "$JOURNAL_HOST_DIR"
    else
        printf '%s]' "$JOURNAL_MOUNTS_WS"
    fi
}
journal_at() { awk '/^exec \/bin\/mkdir/{print "mkdir"} /^exec loom-daemon session-exec worker/{print "worker"} /^exec \/bin\/sh -c/{print "read-back"}' "$JOURNAL_LOG" | tr '\n' ' '; }

# The Codex adapter's launch names the host's file explicitly.
: > "$JOURNAL_LOG"
JOURNAL_LINES="$JOURNAL_LINE1"$'\n'"$JOURNAL_LINE2"
out="$(journal_host "$(journal_mounts)" --env "LOOM_PICK_JOURNAL=$JOURNAL_HOST")"
assert_contains "rc=0" "$out" "a dispatch carrying a pick journal exits as the run did (#17083)"
assert_eq "$JOURNAL_LINE1"$'\n'"$JOURNAL_LINE2" "$(cat "$JOURNAL_HOST" 2>/dev/null)" \
    "the writes the session journaled inside the container are in the host's file, in order, once the dispatch returns (#17083)"
assert_contains "env LOOM_PICK_JOURNAL=$JOURNAL_COPY" "$(cat "$JOURNAL_LOG")" \
    "the session is pointed at the container's own copy of the journal, by the host file's name (#17083)"
assert_not_contains "$JOURNAL_HOST" "$(cat "$JOURNAL_LOG")" \
    "…and the host's path never reaches the container (#17083)"
assert_eq "mkdir worker read-back " "$(journal_at)" \
    "the copy's directory is created before the run, and the copy is read back after it (#17083)"
assert_eq "" "$(ls "$JOURNAL_ROOT/tmp/loom-pick-journal" 2>/dev/null)" \
    "the container's copy is dropped once read (#17083)"
assert_not_contains "pick journal" "$out" "…with nothing to report on stderr (#17083)"

# A launch that names no journal — no exporter, a run-job exec — is untouched.
: > "$JOURNAL_LOG"
JOURNAL_LINES=""
out="$(journal_host "$(journal_mounts)")"
assert_contains "rc=0" "$out" "a dispatch naming no pick journal dispatches as before (#17083)"
assert_not_contains "mkdir" "$(cat "$JOURNAL_LOG")" "…with no relay exec before the run (#17083)"
assert_not_contains "/bin/sh" "$(cat "$JOURNAL_LOG")" "…and no read-back after it (#17083)"
assert_not_contains "LOOM_PICK_JOURNAL" "$(cat "$JOURNAL_LOG")" "…and no journal invented for the session (#17083)"

# Only what the container cannot reach is relayed: bound at its own path
# inside, the host's file is written directly, as before.
: > "$JOURNAL_LOG"
out="$(journal_host "$(journal_mounts parity)" --env "LOOM_PICK_JOURNAL=$JOURNAL_HOST")"
assert_contains "rc=0" "$out" "a container that binds the host's journal directory dispatches as before (#17083)"
assert_contains "env LOOM_PICK_JOURNAL=$JOURNAL_HOST" "$(cat "$JOURNAL_LOG")" \
    "…and is left the host's path, which it can write itself (#17083)"
assert_not_contains "mkdir" "$(cat "$JOURNAL_LOG")" "…with no relay exec (#17083)"

# A seat forwards the journal by name: docker copies it from the `docker`
# child's environment, where the transport sets the copy's path.
rm -f "$JOURNAL_HOST"
: > "$JOURNAL_LOG"
JOURNAL_LINES="$JOURNAL_LINE2"
out="$(LOOM_PICK_JOURNAL="$JOURNAL_HOST" journal_host "$(journal_mounts)" --env LOOM_PICK_JOURNAL)"
assert_contains "rc=0" "$out" "a seat's by-name journal dispatches as the run did (#17083)"
assert_contains "env LOOM_PICK_JOURNAL=$JOURNAL_COPY" "$(cat "$JOURNAL_LOG")" \
    "a bare name resolves, inside the container, to the copy (#17083)"
assert_eq "$JOURNAL_LINE2" "$(cat "$JOURNAL_HOST" 2>/dev/null)" \
    "…and the seat's writes land in the host's file (#17083)"

# A journal failure never changes what the caller prints or runs: a wedged
# engine on both relay execs is named on stderr, and the run's exit stands.
rm -f "$JOURNAL_HOST"
: > "$JOURNAL_LOG"
JOURNAL_LINES="$JOURNAL_LINE2"
out="$(JOURNAL_FAIL=1 journal_host "$(journal_mounts)" --env "LOOM_PICK_JOURNAL=$JOURNAL_HOST")"
assert_contains "rc=0" "$out" "a failed relay never changes the run's exit (#17083)"
assert_contains "pick journal directory not created in loom-codex-session-acct (docker exec exited 125: simulated engine failure)" "$out" \
    "…and a directory that could not be created is named, with docker's own line (#17083)"
assert_contains "pick journal not relayed from loom-codex-session-acct (docker exec exited 125: simulated engine failure)" "$out" \
    "…as is a copy that could not be read back (#17083)"
assert_eq "" "$(cat "$JOURNAL_HOST" 2>/dev/null)" "…and nothing is invented for the host's file (#17083)"

# Escape hatch: keep the requested Codex sandbox (needs a userns-capable profile).
out="$(session_run "$(state true "$HOST_LABEL")" env LOOM_CODEX_CONTAINER_SANDBOX=codex bash "$SPAWN_CODEX" -p "hi" --dangerously-skip-permissions)"
assert_contains "-s workspace-write" "$out" "LOOM_CODEX_CONTAINER_SANDBOX=codex keeps the requested sandbox"
assert_contains "LOOM_CODEX_CONTAINER_SANDBOX=codex keeps sandbox=workspace-write" "$out" "…with a warning"
out="$(session_run "$(state true "$HOST_LABEL")" env LOOM_CODEX_CONTAINER_SANDBOX=bogus bash "$SPAWN_CODEX" -p "hi")"
assert_contains "rc=78" "$out" "an invalid LOOM_CODEX_CONTAINER_SANDBOX exits 78"

# gh inside a host-mode container authenticates through the daemon's App token
# dir: the PATH is passed through by name, never a token value.
GH_MOUNTS="[{\"Source\":\"$WS/.loom/gh-config\",\"Destination\":\"$WS/.loom/gh-config\"},$CONTROLS]"
out="$(session_run "$(state true "$HOST_LABEL" "$HC_OK" "$GH_MOUNTS")" env GH_CONFIG_DIR="$WS/.loom/gh-config" GH_TOKEN=never-forward-token bash "$SPAWN_CODEX" -p "hi")"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"
assert_contains "--env GH_CONFIG_DIR --" "$line" "GH_CONFIG_DIR is passed through (by name) into a host-mode container that mounts it"
assert_not_contains "GH_CONFIG_DIR=" "$line" "…by name only: the inherited value, never a new one"
assert_not_contains "never-forward-token" "$line" "a GH_TOKEN value is never forwarded"
out="$(session_run "$(state true "$HOST_LABEL")" env GH_CONFIG_DIR="$WS/.loom/gh-config" bash "$SPAWN_CODEX" -p "hi")"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"
assert_not_contains "GH_CONFIG_DIR" "$line" "an unmounted GH_CONFIG_DIR is not forwarded"
assert_contains "gh inside the session will be unauthenticated" "$out" "…and the gap is named"
out="$(session_run "$(state true "$CLONE_LABEL" "$HC_OK" "$GH_MOUNTS")" env GH_CONFIG_DIR="$WS/.loom/gh-config" bash "$SPAWN_CODEX" -p "hi")"
line="$(printf '%s\n' "$out" | grep '^spawn-codex would-exec:' || true)"
assert_not_contains "GH_CONFIG_DIR" "$line" "a private-clone container keeps its own GH_CONFIG_DIR"

# A daemon without `session-exec posture` (predating #9979) fails closed.
OLD_DAEMON="$TMPROOT/old-daemon"
printf '#!/usr/bin/env bash\necho "error: unrecognized subcommand '"'"'posture'"'"'" >&2; exit 2\n' > "$OLD_DAEMON"
chmod +x "$OLD_DAEMON"

# #15986: both session-exec hard-floor refusals name the floor, read back from
# spawn-codex.sh's own `requires-daemon: session-exec >=` marker rather than a
# second copy of the version, so the gate's version and the message's version
# are the same string. The expected value is pulled independently of the
# script's own sed (awk over the marker), so a bumped marker moves both. One
# read serves both refusals and takes the FIRST marker, so both markers must
# keep naming the same floor.
SESSION_EXEC_FLOOR="$(awk '/^[[:space:]]*#[[:space:]]*requires-daemon: session-exec >= /{print $5; exit}' "$SPAWN_CODEX")"
assert_contains "floor-count=1" "floor-count=$(grep -E '^[[:space:]]*#[[:space:]]*requires-daemon: session-exec >= ' "$SPAWN_CODEX" | awk '{print $5}' | sort -u | wc -l | tr -d ' ')" \
    "both session-exec markers name one floor, so the one read serves both refusals"

# posture_refusal / protocol_refusal <spawn-codex.sh> -- run one hard-floor
# refusal against a (variant) copy of spawn-codex.sh with the old daemon; each
# prints the run's stderr then "rc=<code>".
posture_refusal() { session_run "$(state true "$HOST_LABEL")" env LOOM_DAEMON_SELF_BIN="$OLD_DAEMON" bash "$1" -p "hi"; }
# The protocol probe sits past the LOOM_CODEX_NO_EXEC preview exit, so this one
# runs for real; with no docker to verify posture against (`docker-unavailable`)
# the protocol probe is the first daemon call on the session path.
protocol_refusal() {
    session_run "$(state true "$HOST_LABEL")" env -u LOOM_CODEX_NO_EXEC \
        LOOM_CODEX_SESSION_DOCKER="$TMPROOT/no-such-docker" LOOM_DAEMON_SELF_BIN="$OLD_DAEMON" \
        bash "$1" -p "hi"
}

out="$(posture_refusal "$SPAWN_CODEX")"
assert_contains "rc=78" "$out" "a daemon predating session-exec posture exits 78"
assert_not_contains "would-exec:" "$out" "…and never dispatches with the sandbox off"
assert_contains "has no 'session-exec posture'; session-exec requires loom-daemon >= $SESSION_EXEC_FLOOR — update Loom" "$out" \
    "…and the refusal names the floor from this file's own marker, inside the existing wording (#15986)"

out="$(protocol_refusal "$SPAWN_CODEX")"
assert_contains "rc=78" "$out" "a daemon predating session-exec protocol exits 78"
assert_not_contains "would-exec:" "$out" "…and nothing is dispatched"
assert_contains "requires an updated loom-daemon (>= $SESSION_EXEC_FLOOR) with session-exec supervision; update Loom before retrying" "$out" \
    "…and the refusal names the floor from the same marker, inside the existing wording (#15986)"

# variant_scripts <name> <sed-script> [nolib] -- a sibling of the scripts dir
# whose spawn-codex.sh is a copy with its markers rewritten; everything else is
# symlinked, so the copy resolves the same libs as the original. `nolib` leaves
# out the lib/ link, for a run without lib/locate-daemon-bin.sh.
variant_scripts() {
    local dir="$TMPROOT/$1" f
    mkdir -p "$dir"
    for f in "$SCRIPT_DIR"/../*; do
        [[ "${f##*/}" != spawn-codex.sh ]] || continue
        [[ "${3:-}" != nolib || "${f##*/}" != lib ]] || continue
        ln -s "$f" "$dir/${f##*/}"
    done
    sed "$2" "$SPAWN_CODEX" > "$dir/spawn-codex.sh"
}

# The message tracks the marker with no other edit: a bumped marker moves it.
variant_scripts bumped 's/^\([[:space:]]*#[[:space:]]*requires-daemon: session-exec >= \)[0-9][0-9.]*/\19.9.9/'
out="$(posture_refusal "$TMPROOT/bumped/spawn-codex.sh")"
assert_contains "rc=78" "$out" "posture: a bumped marker still exits 78"
assert_contains "session-exec requires loom-daemon >= 9.9.9 — update Loom" "$out" "posture: …and the refusal moves with the marker"
out="$(protocol_refusal "$TMPROOT/bumped/spawn-codex.sh")"
assert_contains "rc=78" "$out" "protocol: a bumped marker still exits 78"
assert_contains "requires an updated loom-daemon (>= 9.9.9) with session-exec supervision" "$out" "protocol: …and the refusal moves with the marker"

# ...and so does a marker reformatted with the whitespace the gate's grammar
# accepts between its tokens — any run of spaces or tabs, not only single
# spaces (#15995): the floor read is lib/locate-daemon-bin.sh's one marker
# parser, so it cannot drift narrower than check-daemon-subcommand-versions.sh.
variant_scripts spaced $'s/^[[:space:]]*#[[:space:]]*requires-daemon: session-exec >= [0-9][0-9.]*/\t#\t requires-daemon:\t session-exec\t>=\t9.9.9/'
out="$(posture_refusal "$TMPROOT/spaced/spawn-codex.sh")"
assert_contains "rc=78" "$out" "posture: a tab/space-run marker still exits 78"
assert_contains "session-exec requires loom-daemon >= 9.9.9 — update Loom" "$out" "posture: …and a marker the gate accepts still names its floor (#15995)"
out="$(protocol_refusal "$TMPROOT/spaced/spawn-codex.sh")"
assert_contains "rc=78" "$out" "protocol: a tab/space-run marker still exits 78"
assert_contains "requires an updated loom-daemon (>= 9.9.9) with session-exec supervision" "$out" "protocol: …and a marker the gate accepts still names its floor (#15995)"

# An unreadable marker keeps the version-less wording and still refuses (78):
# the read must never turn a refusal into a `set -e` abort.
variant_scripts unmarked '/^[[:space:]]*#[[:space:]]*requires-daemon: session-exec >= /d'
out="$(posture_refusal "$TMPROOT/unmarked/spawn-codex.sh")"
assert_contains "rc=78" "$out" "posture: an unreadable marker still exits 78"
assert_contains "has no 'session-exec posture' — update Loom" "$out" "posture: …with the version-less wording"
assert_not_contains "session-exec requires loom-daemon" "$out" "posture: …and names no floor"
out="$(protocol_refusal "$TMPROOT/unmarked/spawn-codex.sh")"
assert_contains "rc=78" "$out" "protocol: an unreadable marker still exits 78"
assert_contains "requires an updated loom-daemon with session-exec supervision; update Loom before retrying" "$out" "protocol: …with the version-less wording"
assert_not_contains "loom-daemon (" "$out" "protocol: …and names no floor"

# Without lib/locate-daemon-bin.sh — sourced only when it is present — there
# is no marker parser to ask (#15995): both refusals keep the version-less
# wording and still exit 78, rather than a `set -e` abort on the missing helper.
variant_scripts nolib '' nolib
out="$(posture_refusal "$TMPROOT/nolib/spawn-codex.sh")"
assert_contains "rc=78" "$out" "posture: no lib/locate-daemon-bin.sh still exits 78"
assert_contains "has no 'session-exec posture' — update Loom" "$out" "posture: …with the version-less wording when the lib is absent"
assert_not_contains "command not found" "$out" "posture: …and never aborts on the missing helper"
out="$(protocol_refusal "$TMPROOT/nolib/spawn-codex.sh")"
assert_contains "rc=78" "$out" "protocol: no lib/locate-daemon-bin.sh still exits 78"
assert_contains "requires an updated loom-daemon with session-exec supervision; update Loom before retrying" "$out" "protocol: …with the version-less wording when the lib is absent"
assert_not_contains "command not found" "$out" "protocol: …and never aborts on the missing helper"

# Bare-metal dispatch is unchanged: the requested sandbox is forwarded as before.
out="$(cd "$WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE \
    LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$WS" \
    LOOM_CODEX_HOME="$GOOD" \
    bash "$SPAWN_CODEX" -p "hi" --dangerously-skip-permissions 2>&1 || true)"
assert_contains "-s workspace-write" "$out" "bare-metal dispatch keeps Codex's own sandbox"
assert_not_contains "danger-full-access" "$out" "bare-metal dispatch never drops the sandbox"

# Hook trust is keyed by the CODEX_HOME Codex runs with, so the readiness
# check must be told where THIS launch runs (container mount vs bare metal),
# never left to re-derive it from the adoption marker (#9390): with
# LOOM_CODEX_SESSION_EXEC=0/1 overriding the marker, the derivation is wrong.
assert_contains '--runtime-codex-home "$_hook_runtime_home"' "$(cat "$SPAWN_CODEX")" \
    "spawn-codex names the runtime CODEX_HOME to the hook readiness check"

# --- Role skills follow the prompt profile (#17934) --------------------------
SKILLS_WS="$TMPROOT/skills-ws"
mkdir -p "$SKILLS_WS/.loom/roles/minimal"
for name in loom-judge loom-builder repo; do
    mkdir -p "$SKILLS_WS/.agents/skills/$name"
    printf 'name: %s\n' "$name" > "$SKILLS_WS/.agents/skills/$name/SKILL.md"
done
printf 'short judge contract\n' > "$SKILLS_WS/.loom/roles/minimal/judge.md"
printf 'short curator contract\n' > "$SKILLS_WS/.loom/roles/minimal/curator.md"
printf 'full judge manual\n' > "$SKILLS_WS/.loom/roles/judge.md"
printf 'full driver manual\n' > "$SKILLS_WS/.loom/roles/driver.md"
SKILLS_OFF='-c skills.config=[{name="loom-builder",enabled=false},{name="loom-judge",enabled=false}]'

skills_line() {
    # usage: skills_line [VAR=val ...] -- <args...>
    local -a envs=()
    while [[ "$1" != "--" ]]; do envs+=("$1"); shift; done
    shift
    (cd "$SKILLS_WS" && env -u CODEX_HOME -u LOOM_CODEX_PROFILE -u LOOM_ROLE \
        -u LOOM_PROMPT_PROFILE -u LOOM_PRIVATE_LEASE_FD -u LOOM_RESUME_SESSION_ID \
        LOOM_SWEEP_NICE=0 LOOM_CODEX_NO_EXEC=1 LOOM_WORKSPACE="$SKILLS_WS" \
        LOOM_CONFIG_DEFAULTS_FILE="" LOOM_CODEX_HOME="$PROFILE" \
        ${envs[@]+"${envs[@]}"} bash "$SPAWN_CODEX" "$@" 2>/dev/null || true)
}

line="$(skills_line -- -p "/loom:judge 5")"
assert_contains "$SKILLS_OFF" "$line" "a short-contract role is not offered the loom-* skills (and only those)"
assert_contains "short judge contract" "$line" "…and runs the short contract"
line="$(skills_line LOOM_CODEX_SESSION_EXEC=0 -- -p "/loom:judge 5")"
assert_contains "$SKILLS_OFF" "$line" "a bare-metal short-contract role gets the same option"
line="$(skills_line LOOM_PROMPT_PROFILE=stock -- -p "/loom:judge 5")"
assert_contains " -- codex exec " "$line" "a stock role launches"
assert_not_contains "skills.config" "$line" "…and keeps the skills"
for profile in auto minimal; do
    line="$(skills_line LOOM_PROMPT_PROFILE="$profile" -- -p "/loom:driver")"
    assert_contains " -- codex exec " "$line" "a role with no short contract launches ($profile)"
    assert_not_contains "skills.config" "$line" "…and keeps the skills ($profile)"
done
line="$(skills_line LOOM_CODEX_SESSION_EXEC=0 --)"
assert_contains "would-exec: codex" "$line" "an attended session launches"
assert_not_contains "skills.config" "$line" "…and keeps the skills"
line="$(skills_line -- -p "look at the last failure")"
assert_not_contains "skills.config" "$line" "a free-form prompt keeps the skills"

# Codex keeps the last `skills.config`, so the adapter's one array carries the
# caller's rules after the loom-* exclusions, however they were spelled.
ACME='skills.config=[{name="acme-lint",enabled=false}]'
for form in "-c $ACME" "--config $ACME" "-c$ACME" "-c=$ACME" "--config=$ACME" \
    '-c skills={config=[{name="acme-lint",enabled=false}]}'; do
    case "$form" in
        "-c "* | "--config "*) line="$(skills_line -- "${form%% *}" "${form#* }" -p "/loom:judge 5")" ;;
        *) line="$(skills_line -- "$form" -p "/loom:judge 5")" ;;
    esac
    merged="${line##*-c skills.config=\[}"
    assert_contains '{name="loom-builder",enabled=false},{name="loom-judge",enabled=false},{' "$merged" \
        "a caller's skills override keeps the exclusions ($form)"
    assert_contains 'acme-lint' "$merged" "…and the caller's rule ($form)"
done
# A filename that says `skills`, beside an unrelated `key=value`, is no override.
line="$(skills_line LOOM_EFFORT=high -- -o skills-report.md -p "/loom:judge 5")"
assert_contains "$SKILLS_OFF" "$line" "an argument that only mentions skills changes nothing"

# A linked install has one `.agents/skills/loom` symlink over the skills.
LINKED_WS="$TMPROOT/skills-linked-ws"
mkdir -p "$TMPROOT/skills-tree" "$LINKED_WS/.agents/skills"
cp -R "$SKILLS_WS/.loom" "$LINKED_WS/.loom"
cp -R "$SKILLS_WS/.agents/skills/repo" "$LINKED_WS/.agents/skills/repo"
cp -R "$SKILLS_WS/.agents/skills/"loom-* "$TMPROOT/skills-tree/"
ln -s "$TMPROOT/skills-tree" "$LINKED_WS/.agents/skills/loom"
line="$(SKILLS_WS="$LINKED_WS"; skills_line -- -p "/loom:judge 5")"
assert_contains "$SKILLS_OFF" "$line" "a linked install's skills are left out too, and its other skills stay"

RESUME=(LOOM_RESUME_SESSION_ID=4910f978-64b9-4654-942a-dae6514e859c LOOM_RESUME_PROMPT=carry-on LOOM_ROLE=curator)
line="$(skills_line "${RESUME[@]}" -- )"
assert_contains "$SKILLS_OFF 4910f978-64b9-4654-942a-dae6514e859c carry-on" "$line" \
    "a resumed short-contract role stays without the skills, and keeps its resume prompt"
line="$(skills_line "${RESUME[@]}" LOOM_PROMPT_PROFILE=stock -- )"
assert_contains "carry-on" "$line" "a resumed stock role launches"
assert_not_contains "skills.config" "$line" "…and keeps the skills"

# A private clone's worker adds the option itself: an older image's argument
# audit would refuse the launch if it were in the argv.
line="$(skills_line LOOM_PRIVATE_LEASE_FD=9 -- -p "/loom:judge 5")"
assert_contains "--env LOOM_CODEX_ROLE_SKILLS=off" "$line" "a private-clone launch names the choice to its worker"
assert_not_contains "skills.config" "$line" "…and adds nothing the worker's argument audit refuses"
line="$(skills_line LOOM_PRIVATE_LEASE_FD=9 LOOM_PROMPT_PROFILE=stock -- -p "/loom:judge 5")"
assert_not_contains "LOOM_CODEX_ROLE_SKILLS" "$line" "a stock private-clone launch does not"

echo ""
echo "Tests run: $TESTS_RUN, passed: $TESTS_PASSED, failed: $TESTS_FAILED"
[[ "$TESTS_FAILED" -eq 0 ]]
