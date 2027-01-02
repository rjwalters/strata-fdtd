# OTLP transport and artifact verification

Every `loom-daemon` build includes the OTLP exporter (#10700): a plain
`cargo build -p loom-daemon --release` exports, as do the published artifacts.
Export remains **disabled by default** in configuration. The `otlp` Cargo
feature survives only as a no-op alias, so existing `--features otlp`
invocations keep working. `scripts/daemon-build.sh` and the self-update source
path (`loom-daemon-update.sh`) run `loom-daemon telemetry-capabilities
--require-otlp` on the fresh binary and refuse to install one that fails it;
run it yourself after any other install.

The daemon sends OTLP/HTTP JSON to the configured base URL's `/v1/logs` and
`/v1/metrics` paths. Lifecycle and role-tick records become logs; host health and
token-pool observations become gauge data points. Unknown observations remain
absent. The existing key-file credential is sent as a Bearer header. Configure
backend-specific authentication on the neutral Collector's outgoing exporters;
provider keys such as `ZAI_API_KEY` are unrelated to telemetry ingestion.

## Delivery and counters

OTLP responses follow the [OTLP specification](https://opentelemetry.io/docs/specs/otlp/).
Loom requires HTTP 200 and a valid JSON response, bounded to 4096 bytes. Receiver
error text is never retained because it can echo secrets or private payloads.

- Complete success acknowledges the request. A warning with zero rejected items
  increments `warnings`, without inventing rejected records.
- Partial success acknowledges the whole request and records accepted/rejected
  item counts. Rejected items are **never retried**.
- HTTP 401/403 are credential refusals: the batch is **held** — left queued for
  the jittered retry loop until the credential is fixed, with a diagnostic that
  says so — never dropped (Issue #11527).
- HTTP 429/502/503/504 and transport/timeouts leave items queued for the existing
  jittered retry loop. Other HTTP statuses permanently drop that request.
- Malformed/oversized HTTP 200 responses are permanent drops with acceptance
  explicitly unknown. This prevents one bad response from starving later data.
  No quarantine payload is retained, so quarantine storage is bounded at zero.

**Every permanent loss is counted, by reason, durably** (Issue #11527). Each
exporter's queue keeps a loss ledger (`observability-queue[.<name>].loss.json`
next to its queue file) mapping a reason to a cumulative count:
`status_<code>` (any other non-200 status), `non_json_response`,
`response_too_large`, `invalid_response`, `receiver_rejected` (partial
rejection, in **signal units** — items, not envelopes), `trace_unmappable`
(trace envelopes the mapping never sends — unsampled or invalid spans;
counted when the batch's fate is decided — acknowledged or permanently
dropped — never per retry), `queue_overflow` (capacity eviction) and
`capacity_shrink` (front-trim on reopen). Each lost envelope is counted under
exactly one reason. The queue journal checkpoints the cumulative
`queue_overflow` count on each offer or acknowledgement (#16738). It takes
its initial count from the legacy ledger. If the ledger is unreadable, new
evictions accumulate separately until the historical count can be recovered.
A capacity reduction writes its cumulative `capacity_shrink` count in the
same journal replacement as the surviving records. Until the first committed
trim, the ledger supplies any historical shrink count. When that ledger is
unreadable, the journal commits new shrink losses with their surviving
records and folds in the historical count once the ledger is readable. The
ledger also supplies exporter-reported losses. Their sum is `host.export`'s
`dropped_total` and their joined map is `dropped_by_reason` (see
[telemetry-schema.md](telemetry-schema.md) § `host.export`). Each flush with
losses logs one WARNING naming the reasons and counts. A held batch (401/403,
transient statuses) is never a loss; a kind OTLP deliberately does not send is
routing, not loss.

Writers sharing a journal serialize updates through its sibling `.lock`
file. On Unix a handle reads only the appended bytes when a peer extends the
same journal. Writers with different capacities can append to the same
journal while the surviving FIFO fits its header and the local line budget.
A writer that must trim the FIFO or grow it beyond the header capacity
writes a new snapshot.
Replacement or damage triggers full replay. Compaction also
prunes acknowledged history from sparse journals so short-lived processes
can reopen them without reading a large backlog of already-sent records.
A failed compaction can fall back to appending when the journal is intact.
Before appending an offer, the writer reserves one acknowledgement per
surviving offer. The offer lines, acknowledgement lines and reservation must
fit within four times the configured capacity, excluding the header.
If the offer would exceed this budget and compaction fails, an ordinary
offer stays buffered and a durable offer reports an error. If another failed
offer evicts a buffered entry, a writable sibling loss ledger preserves the
eviction count across restart, even before the first acknowledgement.
Acknowledging a buffered offer alone consumes no journal space once the
committed backlog has drained.
Senders can drain offers held only in memory after a failed first write.
An unreadable disk backlog stays queued for recovery. A durable offer syncs
the journal file and any pending rename before it reports success. If the
configured journal is a file symlink, its loss ledger stays beside the
configured name. Use that name for migration and rollback.

A sender writes receiver-reported signal rejections to individual receipts in
`.loss.json.pending/`. Once the receipt is durable, the sender can acknowledge
the batch even if the aggregate ledger is busy or unreadable. A later flush
or reopen retries the fold. The aggregate ledger records which receipts it
has counted, so recovery can retry a failed unlink.
For permanent envelope losses such as HTTP 400, the journal acknowledgement
commits the reason counts with the removal of the corresponding occurrences.
If the ledger is busy, a later open or flush copies the outstanding counts
once the lock is free. When an acknowledgement
removes only buffered offers, the ledger takes any outstanding private
evictions directly. Its optional `_loom` object holds recovery metadata.
`host.export.dropped_by_reason` combines the ledger and journal counts.

**Upgrading to journal acknowledgements.** Stop the daemon and all standalone
writers that use its queues, including active workers and scheduled one-shot
commands. Let in-flight writers exit and replace their binaries before
resuming them. The new reader can replay bare legacy offers after a checkpoint.
An older writer can still replace the journal from its own stale view during
compaction or acknowledgement.

**Rolling back a daemon that writes ack records.** An older reader ignores
acks and can evict a still-pending bulk record behind an already-sent role
span. Stop the daemon and any standalone writers, and back up each exporter's
journal, its sibling `.loss.json` file and the entire `.loss.json.pending/`
directory when present. Include queue-path overrides and queues where only
the loss files exist. With the newer binary, run the following command for
each queue, using its configured journal path.

```sh
loom-daemon telemetry-queue-rollback /path/to/observability-queue.jsonl
```

The command folds pending receipts, restores the journal’s overflow, shrink
and permanent envelope loss counts, and writes the surviving FIFO and legacy
reason-to-count ledger. If a receipt is unreadable or a write fails, correct
the storage error and retry the conversion.
Start the older daemon only after every journal converts successfully.

`observability_export.signal_counts` in daemon JSON status is keyed by
`log_records`, `metric_data_points`, and, when emitted, `spans`. Each entry has
`accepted`, `rejected`, `dropped`, `retry_scheduled`, and `warnings` counters.
Counters are process-lifetime totals. `retry_scheduled` counts attempted items
left queued after a transient failure — including a held credential refusal —
not unique records. Queue-capacity drops and transport-level permanent losses
are counted by the queue journal and the loss ledger, reported through
`host.export`. The older
`records_exported` field counts **fully accepted envelopes**; a partially rejected
group contributes zero because the receiver does not identify the rejected
individual envelopes. Use signal counters for actual accepted item counts.

Contiguous same-signal groups are sent in queue order. A later signal failure
preserves the acknowledged prefix when the sender updates the durable queue;
retries only send the remaining suffix. A crash before that durable update or a
lost response can still replay data: delivery remains at least once. For dedupe,
use the exact stored envelope identity `(host_id, emitted_at, record)` (the replay
does not regenerate timestamps); metrics retain resource, name, attributes and
nanosecond timestamp. HTTP acknowledgment establishes receiver acceptance, not
backend query visibility. Verify the latter separately.

## Explicit artifact canary

The Rust one-shot driver sends only the supplied JSONL fixture and never reads a
provider credential or silently enables daemon export:

```console
loom-daemon telemetry-export --input envelopes.jsonl --endpoint http://127.0.0.1:4318 --key-file /private/path/collector-ingress.key
```

It bounds input to 1 MiB/1000 envelopes, rejects placeholder endpoints before
reading the key, prints acknowledgment/counter JSON, and exits unsuccessfully
for partial rejection, drops or retries. It performs no automatic retries.
For a `host.health` fixture with a measured agent-scope census, replay adds
the same [`scope.orphans` log](telemetry-schema.md#scopeorphans) as the live
collector unless the fixture already contains it. The acknowledgement counts
include that companion envelope.
Use synthetic fixtures; it assumes its input is already privacy-filtered, just
like the normal daemon collector's output. It is not a redaction tool.

The pinned Collector fixture lives under
`loom-daemon/tests/fixtures/otlp_transport/`. The Rust integration test starts only
its named container on a random loopback port, invokes the built daemon, and
inspects the Collector's independently decoded file output for lifecycle and
role-tick logs, host/token metrics, timestamps, values and absent measurements.

```console
cargo test -p loom-daemon --test otlp_collector -- --ignored --nocapture
```

Docker is required and absence is a failure when explicitly invoked. The regular
suite marks this test ignored; the OTLP CI job explicitly runs it. To validate a
release or installed artifact instead of Cargo's debug binary, set
`LOOM_OTLP_TEST_BINARY` to its absolute path when invoking the same test. The
release workflow runs this Collector canary against the Linux x64 release binary
and the capability command on each native target (the Linux arm64 cross-build
cannot execute on its x86 runner).

For a contended development host, the same release workflow has a hosted-only
full gate mode. Supply `gate_sha` (the complete immutable candidate commit) and
`gate_issue` through `gh workflow run release.yml --ref <workflow-ref> -f
gate_sha=<40-character-sha> -f gate_issue=<issue>`. This mode skips release and
image jobs and runs the configured `bash .loom/scripts/build-gate.sh` in an
exact-candidate managed worktree with a fresh target directory and nextest.
It retains the actual command output plus candidate/base/path evidence as an
Actions artifact. No cached or equivalent-suite verdict is substituted.
The orchestrator still evaluates the separate real-change predicate; any
explicitly authorized scope exception must be documented independently.
