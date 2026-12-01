# Distributed owned graphs

The prepared distributed selector now qualifies the executable shard backend
for owned CUDA graphs. The original C entry points and public structure sizes
are unchanged. Graph handles and eager handles remain distinct, including when
their operation, size and layout match. An eager win cannot qualify a graph.

Preparation records graph-only paired evidence on private guarded buffers.
Three ABBA rounds use two warmups and three timed launches per block; the
measurement is maximum-rank host launch through backend completion. Graph
construction and release are outside the timed interval. The existing >3%
median and nonoverlapping-range gate and full-buffer oracle are unchanged.
Graph support is checked collectively. The native baseline has no retained
candidate executors or application graphs during isolated baseline blocks.

Each application binding retains its input/output addresses and selected plan.
When prepare changes the resource pool, existing executable graphs are suspended
and rebuilt. During graph pool qualification, the private probe graph replaces
one application graph of that plan, preserving the actual graph count. Earlier
handles retain their identity after reconstruction or demotion to the caller.
Released bindings are never rebuilt. Both graph and eager launches chain caller
streams through completion events. Prepare and release are collective idle
operations; replay performs no host rendezvous. External stream capture is not
an owned-graph admission path.

## Validation

Hardware is two hosts with four L4 GPUs each, CUDA 12.9.86, native NCCL 2.28.7
and the MSCCL++ build identified in [the distributed report](distributed-shard-runtime.md).
Logs are under `build/planned-peer-validation/`.

The initial 1+1 run passes AR/AG/RS, 257-element tails, legal in-place aliases,
full inputs/outputs/guards, two graph bindings, graph/eager/caller stream chains,
additional eager plans followed by old graph reuse, collective mode/binding/
release mismatch rejection and two runtime lifetimes. The fixture adds 3 ms
to native eager and graph calls solely to force shard dispatch. This is a
correctness result, not a speedup (`fabric-graph-forced-1plus1.log`).

`shard-runtime-bench` accepts an optional final `eager|graph` argument after
the report path and complete tensor extent. The default remains eager. Graph
mode records the same qualification evidence against unmodified native graphs,
with separately allocated application bindings that are released after each
report. Each JSON record identifies its execution mode. It does not choose a
best-per-size curve or add a new timing loop.

The cross-NUMA 2+2 run on physical GPU subset 0/2, full 4+4 and uneven 3+1
runs pass the same suite with host bridges required. Separate 1+1 runs prove
independent admission: with a
3-ms eager delay only, eager selects shards and graph selects native; with a
3-ms graph delay only, graph selects shards and eager selects native. Both
runtime lifetimes pass in each mode. The unified wrapper also passes cross-NUMA
2+2: 36 requests, mixed per-rank aliases, old-plan reuse, independently qualified
graph bindings, stream chains, rejection recovery and two lifetimes. CPU checks
pass all 7,944 executable graph fixtures, the 32 old-header ABI checks and 35
router-policy checks. No shard shared-memory names remain on either host after
teardown. This change did not alter device kernels; a new high-level graph
sanitizer run has not been performed.

## Native graph comparison, 2026-12-01

On physical devices 2/0 on both hosts (2+2), FP32 reassociation allowed,
65,536 complete bytes, out-of-place and 256-byte alignment, all 72 measured
shard variants pass correctness. AR, AG and RS all retain native NCCL. The
lowest-median observed variant for each operation is shown below; these are
explicitly selected diagnostic rows from 24 trials per operation, not promoted
plans or a best-per-size curve. Each side has 18 samples under the protocol
above.

| Operation | Candidate median / range, us | Paired native median / range, us |
| --- | ---: | ---: |
| AR | 128.11 / 113.68–197.59 | 141.21 / 124.41–187.88 |
| AG | 74.83 / 65.09–157.17 | 110.23 / 89.26–184.15 |
| RS | 76.19 / 59.67–143.78 | 110.47 / 86.63–144.61 |

Sample ranges overlap, so the existing gate rejects every variant despite the
displayed median differences. Raw evidence is in `fabric-graph-native-2plus2.jsonl`;
`summary-distributed-graphs.json` records commands, identities and validation
results. These samples precede the GPU abort-polling and quota update.

The subsequent revision passes prepared 2+2 and 4+4 again. Its same-shape native
comparison now admits graph AG: a network-first hierarchy with 16-KiB chunks,
four channels, 256 threads and two rails. The selected candidate's median/range
is 77.07 / 62.86–103.53 us versus its paired native 121.44 / 106.59–188.71 us,
36.5% lower median with nonoverlapping ranges. AR/RS still retain native.
`current-native-graph-2plus2.jsonl` and `summary-current-fabric.json` retain the
complete evidence, including faster-looking variants that did not qualify.
Single-host 8xL4 and 8xRTX PRO 6000 remain inaccessible and unverified.
