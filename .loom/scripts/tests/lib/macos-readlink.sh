#!/usr/bin/env bash
# macos-readlink.sh - macOS readlink(1) semantics for a Linux test run (#16817)
#
# macOS ships `stat` under the name `readlink` (file_cmds, stat.c: readlink is
# `stat -f %Y`). `stat` notes whether the last character it printed was a
# newline and appends one only when it was not, so macOS readlink(1) prints a
# target that already ends in a newline exactly as stored, where GNU readlink(1)
# appends one more. Code that strips "the newline the tool appends" therefore
# deletes the target's last byte on macOS and nowhere else, and no ubuntu gate
# can see it.
#
# macos_readlink_env <file>
#   Writes <file> as a BASH_ENV script: every NON-INTERACTIVE bash started with
#   BASH_ENV=<file> (a `bash -c` hook command, a `bash script`, and the
#   subshells and children they spawn) gets a `readlink` function carrying that
#   one rule. `-n` prints the target bare, as on every other host.
#
# Usage:
#   source "$REPO_ROOT/defaults/scripts/tests/lib/macos-readlink.sh"
#   macos_readlink_env "$TMPROOT/macos-readlink.bash"
#   env BASH_ENV="$TMPROOT/macos-readlink.bash" bash -c "$hook_command"
#
# Pair the run with a control: under the shim the idiom the launcher used
# before #16817 (plain `readlink`, then strip one newline) must LOSE a target's
# trailing newline, and keep it without the shim. Without that control a shim
# that silently stops applying passes vacuously.

macos_readlink_env() {
    local file="$1"
    cat >"$file" <<'EOF'
readlink() {
    local nonl=0 out mark
    [[ "${1:-}" == -n ]] && nonl=1
    # The mark keeps command substitution from eating the target's own
    # trailing newline, and tells a failed lookup from an empty one.
    out="$(command readlink "$@" 2>/dev/null && printf '\001' || printf '\002')"
    mark="${out: -1}"
    out="${out%?}"
    if [[ "$mark" == $'\002' ]]; then return 1; fi
    if [[ "$nonl" -eq 0 ]]; then
        out="${out%$'\n'}"
        printf '%s' "$out"
        [[ "$out" == *$'\n' ]] || printf '\n'
    else
        printf '%s' "$out"
    fi
    return 0
}
EOF
}
