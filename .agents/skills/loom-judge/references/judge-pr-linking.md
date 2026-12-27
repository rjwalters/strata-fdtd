<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/judge-pr-linking.md for skill loom-judge.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Judge: Minor PR Description Fixes

**Load when**: an unambiguous PR description error qualifies for a direct correction under `judge.md`’s issue-linking rules.

On-demand sub-skill of `judge.md` (split out in issue #13957): the core workflow stays in `judge.md`, which points here by the trigger above. Section references to the main workflow live in `judge.md`; existing split-outs `judge-reference.md` and `judge-ci-red.md` work the same way.

## Minor PR Description Fixes

For a workflow PR with unambiguous intent, you may correct a typo, a closing reference, or a test-plan description supported by tests you verified. Preserve the author’s other text and any deliberate partial reference. Use the current PR body and a scratch file unique to this PR with `gh pr edit <number> --body-file <file>`. If a stray closing phrase would close an ongoing issue, break the keyword’s adjacency to the reference. Disclose your edit in the review. A change to behavior, tests, scope, or an ambiguous link belongs with the author.
