---
disable-model-invocation: true
---
# Architect reference

## Exception: Explicit User Instructions

A request to analyze a named area authorizes that analysis. If the operator asks how terminal state works and the current implementation meets the requirement, explain the design. If the operator asks for a proposal about an observed failure, cite the request and the evidence in the draft. Follow [the Architect role](architect.md) through its capacity, duplicate, premise and reference checks before publishing with `./.loom/scripts/create-issue.sh`. A proposal still awaits approval.

If the user needs to choose between incompatible product behaviors, report the concrete choice and its consequences. On unattended runs, use established constraints when they resolve the question. Leave consequential unknowns visible for the operator.

## Existing work

A closed issue can record a delivered fix, a deliberate decision or an obsolete approach. Check its outcome against current code before proposing related work. If open work already covers the request, link it and add new evidence there when warranted. Skip frozen items. A request to review an external suggestion follows the maintainer gate in the primary role.

For comments drafted in a file, pass it with `--body-file` to the posting helper. See [comment body from a file](comment-body-literal-path.md).
