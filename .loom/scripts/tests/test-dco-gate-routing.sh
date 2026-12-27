#!/usr/bin/env bash
# Resolve the sign-off guide exactly as Builder and Doctor instruct a consumer.
# Backticks and $PR_NUMBER below are literal text in the installed guides.
# shellcheck disable=SC2016
# The daemon's forge fixtures live in loom-daemon/tests/dco_gate.rs.
set -eu

scripts_dir="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$scripts_dir/../../.." && pwd)"
roles="$root/.claude/commands/loom"
[[ -d "$roles" ]] || roles="$root/defaults/.claude/commands/loom"

skills="$root/.agents/skills"
[[ -d "$skills" ]] || skills="$root/defaults/.agents/skills"
tmp_bundle="$(mktemp -d)"
trap 'rm -rf "$tmp_bundle"' EXIT
cat "$roles/builder-pr.md" "$roles/builder-pr-checks.md" > "$tmp_bundle/cmd-builder-pr.md"
cat "$skills/loom-builder/references/builder-pr.md" "$skills/loom-builder/references/builder-pr-checks.md" > "$tmp_bundle/skill-builder-pr.md"

for spec in \
    "doctor:$roles/doctor.md:$skills/loom-doctor/SKILL.md" \
    "builder-pr:$tmp_bundle/cmd-builder-pr.md:$tmp_bundle/skill-builder-pr.md"; do
    IFS=: read -r role cmd_prompt skill_prompt <<< "$spec"
    for prompt in "$cmd_prompt" "$skill_prompt"; do
        guide="$(sed -n 's/.*`\([^`]*commit-signoff\.md\)`.*/\1/p' "$prompt" | head -n1)"
        if [[ "$guide" != .loom/docs/commit-signoff.md || ! -r "$root/$guide" ]]; then
            echo "$prompt refers to an unavailable installed guide: $guide" >&2
            exit 1
        fi
        grep -Fx 'loom-daemon forge dco-gate "$PR_NUMBER"' "$root/$guide" >/dev/null
        grep -F 'DCO_GATE=operator' "$prompt" >/dev/null
        grep -F 'DCO_GATE=proceed' "$prompt" | grep -F 'Gitea' >/dev/null
        grep -F 'retry or report the error' "$prompt" >/dev/null
        if [[ "$role" == builder-pr ]]; then
            # Both handoff checklists must defer to the same three outcomes.
            [[ $(grep -Ec '^(- \[ \]|[0-9]+\.).*"DCO sign-off".*command error' "$prompt") == 2 ]]
        fi
        echo "Verified $role handoff in ${prompt#"$root"/}"
    done
done
