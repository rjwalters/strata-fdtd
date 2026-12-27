#!/usr/bin/env bash
# test-guide-work-plan-never-list.sh - Regression test for issue #16436
#
# Guide's docs-maintenance phase has exactly one writer for WORK_PLAN.md's
# plan-body region (`update_work_plan()` -> `render_plan_body()` ->
# `guide work-plan-splice`) and exactly one composer for the docs-PR body
# (`loom-daemon guide create-docs-pr`, which renders the machine-recorded
# `WORK_PLAN check:` receipt line). Before #16436 the prompt described that path but never said
# its pieces were off-limits to hand use, and two ticks took the shortcut: on
# 2026-11-28 a tick hand-wrote the region and piped it into
# `loom-daemon guide work-plan-splice` itself, then opened the docs PR with a
# bare `gh pr create` whose body carried a hand-typed "written" receipt with no
# render-hash; on 2026-11-30 another opened its PR the same way with a
# free-text `NOT RUN (not part of this tick; ...)` line. The #15220 reviewer
# gate refused the fast path, so the cost was a full review of a two-file docs
# diff and a region nobody could verify mechanically.
#
# This suite pins the never-list (grep-level, mirroring
# test-guide-work-plan-roadmap-convention.sh) on every shipped copy of the
# Guide role prompt, so the source, the role copy and the generated skill copy
# cannot drop it independently:
#   1. Step 3 states that `guide work-plan-splice` is internal to
#      `update_work_plan()` and fed only by `render_plan_body()` output, never
#      a hand-written region;
#   2. Step 5 states that only `loom-daemon guide create-docs-pr` composes
#      the docs-PR body, that the `WORK_PLAN check:` line is never hand-typed, and that
#      with no machine receipt the only permitted text is the verb's own
#      `NOT RUN` fallback;
#   3. the "Important constraints" list carries ONE never-list bullet that
#      names both;
#   4. every one of those statements is prose OUTSIDE a code fence, inside its
#      own step's region — a never-list pasted into the bash block, or filed
#      under the wrong step, is not a rule the tick reads.
#
# Hermetic: greps only. No forge, network, `gh` or daemon calls.

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TESTS_RUN=0; TESTS_FAILED=0
pass() { TESTS_RUN=$((TESTS_RUN + 1)); echo "  PASS: $1"; }
fail() { TESTS_RUN=$((TESTS_RUN + 1)); TESTS_FAILED=$((TESTS_FAILED + 1)); echo "  FAIL: $1"; }

# The Guide prompt is shipped (installed at .claude/commands/loom/guide-documents.md,
# with the role copy at .loom/roles/guide-documents.md and the generated skill mirror at
# .agents/skills/loom-guide-documents/SKILL.md), so each surface is resolved the way each
# layout lays it out: the installed path first (consumer repos, and Loom's own
# dogfooded checkout), then the defaults/ source-tree path (#6194 / #6241).
if [[ -f "$REPO_ROOT/.claude/commands/loom/guide-documents.md" ]]; then
    CMD_MD="$REPO_ROOT/.claude/commands/loom/guide-documents.md"
else
    CMD_MD="$REPO_ROOT/defaults/.claude/commands/loom/guide-documents.md"
fi
if [[ -f "$REPO_ROOT/.loom/roles/guide-documents.md" ]]; then
    ROLE_MD="$REPO_ROOT/.loom/roles/guide-documents.md"
else
    ROLE_MD="$REPO_ROOT/defaults/roles/guide-documents.md"
fi
if [[ -f "$REPO_ROOT/.agents/skills/loom-guide/references/guide-documents.md" ]]; then
    SKILL_MD="$(mktemp)"; trap 'rm -f "$SKILL_MD"' EXIT
    cat "$REPO_ROOT/.agents/skills/loom-guide/references"/guide-documents*.md > "$SKILL_MD"
elif [[ -f "$REPO_ROOT/defaults/.agents/skills/loom-guide/references/guide-documents.md" ]]; then
    SKILL_MD="$(mktemp)"; trap 'rm -f "$SKILL_MD"' EXIT
    cat "$REPO_ROOT/defaults/.agents/skills/loom-guide/references"/guide-documents*.md > "$SKILL_MD"
else
    echo "SKIP: no loom-guide SKILL.md mirror in this layout" >&2
    SKILL_MD=""
fi
if [[ ! -f "$CMD_MD" || ! -f "$ROLE_MD" ]]; then
    echo "FATAL: Guide prompt not found (command: $CMD_MD, role: $ROLE_MD)" >&2
    exit 1
fi

# Prose lines of a named region of the prompt: fenced code blocks are dropped
# (so a statement pasted into the bash block does not count as a rule), output
# starts at the start regex and stops before the end regex — or at EOF when the
# end regex is empty. Patterns use bracket classes rather than backslash
# escapes because `awk -v` processes escape sequences in its values.
region_prose() { # start-regex end-regex file
    awk -v s="$1" -v e="$2" '
        /^ *```/ { fenced = !fenced; next }
        fenced { next }
        $0 ~ s { on = 1 }
        on && e != "" && $0 ~ e { exit }
        on { print }
    ' "$3"
}

# One line, single-spaced: the prompt wraps at ~76 columns, so every phrase
# below is matched after whitespace is collapsed, never against the wrap.
oneline() { tr '\n' ' ' | sed -E 's/[[:space:]]+/ /g'; }

has() { # haystack needle description
    if grep -qF -- "$2" <<<"$1"; then pass "$3"; else fail "$3 (phrase not found: $2)"; fi
}
count_of() { # needle file
    grep -oF -- "$1" "$2" | wc -l | tr -d '[:space:]'
}

check_surface() { # label path
    local label="$1" path="$2" step3 step5 cons bullet full prose
    echo "Copy: $label ($path)"
    [[ -f "$path" ]] || { fail "$label exists"; return; }

    step3="$(region_prose '^### Step 3:' '^### Step 4:' "$path" | oneline)"
    step5="$(region_prose '^### Step 5:' '^## Document maintenance constraints$' "$path" | oneline)"
    cons="$(region_prose '^## Document maintenance constraints$' '' "$path")"
    bullet="$(awk '/^- [*][*]Never-list [(]#16436[)]/ { f=1; print; next } f && /^- / { exit } f { print }' <<<"$cons" | oneline)"

    # 1. Step 3: the splice verb is internal to update_work_plan().
    has "$step3" 'Never-list (#16436)' \
        "$label: Step 3 carries the never-list"
    has "$step3" '`loom-daemon guide work-plan-splice` is internal to `update_work_plan()`' \
        "$label: Step 3 names guide work-plan-splice as internal to update_work_plan()"
    has "$step3" 'never the verb by hand' \
        "$label: Step 3 forbids calling the verb by hand"
    has "$step3" "only permitted input is \`render_plan_body()\`'s output" \
        "$label: Step 3 names render_plan_body() output as the verb's only input"
    has "$step3" 'never a hand-written region' \
        "$label: Step 3 forbids a hand-written region as the verb's input"

    # 2. Step 5: the body is the verb's, and the check line is never typed.
    has "$step5" 'Never-list (#16436)' \
        "$label: Step 5 carries the never-list"
    has "$step5" 'Only `loom-daemon guide create-docs-pr` composes the docs-PR body' \
        "$label: Step 5 names the verb as the only composer of the docs-PR body"
    has "$step5" 'hand-run `gh pr create`' \
        "$label: Step 5 forbids a hand-run gh pr create"
    has "$step5" 'The `WORK_PLAN check:` line is never hand-typed' \
        "$label: Step 5 forbids hand-typing the WORK_PLAN check line"
    has "$step5" "the only permitted text is the verb's own \`NOT RUN\` fallback" \
        "$label: Step 5 names the verb's own NOT RUN fallback as the only no-receipt text"

    # 3. Important constraints: one never-list bullet naming both.
    [[ -n "$bullet" ]] && pass "$label: Important constraints carries a never-list bullet" \
        || fail "$label: Important constraints carries a never-list bullet (no bullet found)"
    has "$bullet" '`guide work-plan-splice` is internal to `update_work_plan()`' \
        "$label: constraints bullet names the splice verb as internal to update_work_plan()"
    has "$bullet" 'hand-run `gh pr create`' \
        "$label: constraints bullet forbids a hand-run gh pr create"
    has "$bullet" 'never hand-typed' \
        "$label: constraints bullet forbids hand-typing the WORK_PLAN check line"
    has "$bullet" '`NOT RUN` fallback' \
        "$label: constraints bullet names the NOT RUN fallback as the only no-receipt text"
    has "$bullet" 'see Step 3 and Step 5' \
        "$label: constraints bullet points at Step 3 and Step 5"

    # 4. Every statement is prose: no occurrence may sit inside a code fence.
    full="$(count_of 'Never-list (#16436)' "$path")"
    prose="$(awk '/^ *```/ { f = !f; next } !f { print }' "$path" | count_of 'Never-list (#16436)' -)"
    [[ "$full" -eq "$prose" ]] && pass "$label: every never-list statement is outside code fences ($prose)" \
        || fail "$label: every never-list statement is outside code fences (file has $full, prose has $prose)"
}

check_surface "defaults/.claude/commands/loom/guide-documents.md" "$CMD_MD"
check_surface "defaults/roles/guide-documents.md" "$ROLE_MD"
if [[ -n "$SKILL_MD" ]]; then
    check_surface "defaults/.agents/skills/loom-guide-documents/SKILL.md" "$SKILL_MD"
fi

echo "Tests run: $TESTS_RUN"
[[ $TESTS_FAILED -eq 0 ]] && echo "All tests passed" || { echo "Tests failed: $TESTS_FAILED"; exit 1; }
