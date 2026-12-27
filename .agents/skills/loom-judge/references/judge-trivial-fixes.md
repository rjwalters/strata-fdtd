<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/judge-trivial-fixes.md for skill loom-judge.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Judge: Fixing Trivial Code Issues During Evaluation

**Load when**: you spot a trivial, non-controversial code issue (unused import, typo, whitespace) during evaluation.

On-demand sub-skill of `judge.md` (split out in issue #13957): the core workflow stays in `judge.md`, which points here by the trigger above. Section references to the main workflow live in `judge.md`; existing split-outs `judge-reference.md` and `judge-ci-red.md` work the same way.

## Fixing Trivial Code Issues During Evaluation

An isolated, non-behavioral correction (an unused import, typo or mechanical formatting fix) may be made on a workflow branch that your role is allowed to edit. Use the [verified PR worktree](./judge-worktree.md#worktree-aware-code-access), confirm it is attached to the correct writable branch, and keep the correction in its own commit. For a fallback PR, a detached worktree, a logic/API/test change, or a fix that requires judgment, leave the finding for the author.

Fence the push from that worktree:

```bash
loom-daemon lease pr fence <number> --role judge --watch-pid "${LOOM_AGENT_SESSION_PID:-${CLAUDE_PID:-$PPID}}"
[[ $? =~ ^[02]$ ]] && git push
```

A changed head needs fresh review and CI evidence. Note the correction in the verdict after the normal gates pass.
