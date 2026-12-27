---
disable-model-invocation: true
---
# Judge — Fast-Track Evaluation (Conflict-Only Resolution)

> **Reference file for [`judge.md`](judge.md)**.

## Fast-Track Evaluation (Conflict-Only Resolution)

Use [conflict-only re-evaluation](judge-reference.md#conflict-only-re-evaluation) when Doctor posts the trusted `<!-- loom:conflict-only -->` marker. Verify the actual diff is confined to conflict resolution, confirm green CI at the evaluated head, and run the normal verdict gates. Any substantive change requires full evaluation.
