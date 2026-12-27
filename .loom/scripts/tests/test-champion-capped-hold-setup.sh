#!/usr/bin/env bash
# Setup failures in the capped-hold harness must stop before either shipped block runs.
set -euo pipefail

subject="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/test-champion-capped-hold-routing.sh"
work=$(mktemp -d)
[[ -n "$work" && -d "$work" ]]
work=$(cd -- "$work" && pwd -P)
trap 'rm -rf "$work"' EXIT
cd "$work"
mkdir -p bin home scratch rejected .loom/scripts

# Limit the child to test utilities and local recorders, even on a host with gh installed.
for tool in awk bash cat dirname env grep head mkdir rm; do
    ln -s "$(type -P "$tool")" "bin/$tool"
done
for recorder in bin/gh bin/loom-daemon .loom/scripts/post-comment.sh; do
    cat >"$recorder" <<'STUB'
#!/bin/sh
echo called >> "$0.called"
exit 1
STUB
    chmod +x "$recorder"
done

# Give a broken harness a harmless path if it consumes output from a failed allocation.
cat >bin/mktemp <<'STUB'
#!/bin/sh
if [ "$FAULT" = probe ]; then exit 0; fi
if [ "$FAULT" = allocation ]; then
    echo "$PWD/rejected"
    exit 1
fi
exec "$REAL_MKTEMP" "$@"
STUB
cat >bin/chmod <<'STUB'
#!/bin/sh
"$REAL_CHMOD" "$@" || exit 1
[ "$FAULT" = unusable-mock ] || exit 0
for path do
    case "$path" in
        */loom-daemon) printf '#!/missing-test-interpreter\n' > "$path" ;;
    esac
done
STUB
chmod +x bin/mktemp bin/chmod
FAULT=probe bin/mktemp || { echo "Test setup requires an executable TMPDIR" >&2; exit 1; }

run_harness() {
    env -i PATH="$work/bin" HOME="$work/home" GH_CONFIG_DIR="$work/home" TMPDIR="$work/scratch" \
        REAL_MKTEMP="$(type -P mktemp)" REAL_CHMOD="$(type -P chmod)" FAULT="$1" \
        "$BASH" "$subject" >output 2>&1
}

# Check that the restricted PATH can run the whole suite before injecting faults.
run_harness none || { cat output >&2; exit 1; }
for fault in allocation unusable-mock; do
    if run_harness "$fault"; then
        echo "FAIL: harness accepted $fault" >&2
        exit 1
    fi
    if ! grep -Fq 'fixture setup failed' output || grep -q '^Test [24]:' output; then
        cat output >&2
        echo "FAIL: expected $fault to stop the harness during setup" >&2
        exit 1
    fi
    if [[ ! -d rejected || -n "$(ls -A rejected)" || -n "$(find . -name '*.called' -print)" ]]; then
        echo "FAIL: $fault touched the rejected directory or invoked a fallback" >&2
        exit 1
    fi
    echo "PASS: $fault stopped during setup with zero fallback calls"
done
