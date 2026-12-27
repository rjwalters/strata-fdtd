<!-- loom-managed-skill -->
<!-- GENERATED FILE — DO NOT EDIT DIRECTLY.
     Produced by `loom-daemon generate-agent-skills` from
     defaults/.claude/commands/loom/judge-rebase.md for skill loom-judge.
     See runtime-adapters.md §5. To change this file, edit the source above
     and re-run the generator; CI (`loom-daemon generate-agent-skills
     --check`) fails if this file is stale. -->

# Judge — Fast-Track Evaluation (Conflict-Only Resolution)

> **Reference file for [`judge.md`](../SKILL.md)**.

## Fast-Track Evaluation (Conflict-Only Resolution)

Use [conflict-only re-evaluation](./judge-reference.md#conflict-only-re-evaluation) when Doctor posts the trusted `<!-- loom:conflict-only -->` marker. Verify the actual diff is confined to conflict resolution, confirm green CI at the evaluated head, and run the normal verdict gates. Any substantive change requires full evaluation.
