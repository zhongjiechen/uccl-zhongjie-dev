# Distributed fabric performance investigation

These are current experiments, separate from the retained eight-GPU results and
the [owned-graph validation](shard-distributed-graphs.md). The full performance
objective remains incomplete.

`make shard-fabric-bench` builds one explicit fabric variant. It reuses the
prepared runtime's complete-buffer/guard oracle and three ABBA rounds, with two
warmups and three timed calls per block. Timing covers maximum-rank host enqueue
through backend completion. MPI carries the untimed rendezvous and reductions
in this harness; automatic runtime qualification uses its own control channel.
Candidate resources are destroyed during native blocks. A diagnostic result
does not bypass runtime qualification against native and retained alternatives.

On 2026-12-01, two four-L4 hosts, reversed device order, CUDA 12.9.86 and native
NCCL 2.28.7, the following FP32 Ring AR measurements use 16 MiB complete extent,
reassociation allowed, out-of-place 256-byte alignment, 256 threads/CTA, 256-KiB
chunks and one RDMA rail. Each side has 18 samples. Every fixed variant is shown;
this is not a best-per-size curve.

| Channels | Fabric median / range, us | Paired native median, us |
| ---: | ---: | ---: |
| 4 | 12465.79 / 12192.40–12609.56 | 1890.41 |
| 8 | 8027.81 / 7738.62–8777.26 | 1910.55 |
| 16 | 8075.03 / 7772.88–8175.45 | 1897.60 |
| 32 | 9260.07 / 8904.45–9584.36 | 1923.42 |

All full-buffer checks pass. Increasing channels helps initially, plateaus, then
regresses. None beats native. The raw `fabric-quota-ring-ar-16m-c*.json` records
and `summary-fabric-quotas.json` are under `build/planned-peer-validation/`.
The first run also exposed an output-escaping bug for multiline hardware
identities; its original raw samples are preserved separately. The harness now
escapes JSON control characters.

Nsight Systems captures all eight rank processes. The four ranks handling RDMA
make about 209,000–266,000 completion-event queries across 30 candidate calls,
spending 99–136 ms in those APIs. The two receiving endpoints each spend only
about 3 ms in GDR visibility flushes. Local profiling uses Nsight Systems
2025.1.3 and remote profiling 2025.3.2; each report is exported on its originating
host. These instrumented timings are diagnostic evidence only.

A trial deferred completion-event queries until the plan's messages retired,
retaining periodic error checks. It passed 1+1 FP32 strict ring and mixed 4+4
BF16 hierarchy, including guards, aliases, tails, graphs and two lifetimes.
Its unprofiled 8-channel AR median was 7897.41 us versus the recorded 8027.81 us
control: less than 3%, with overlapping ranges. **The trial was reverted.**
`event-poll-negative-result.json`, the patch, source snapshot and experiment
binaries preserve that negative result. API activity alone did not establish
the critical-path bottleneck.

`make shard-fabric-trace-bench` enables the existing FlashInfer phase probes for
the distributed interpreter. It separates peer and network waits/copies and
dumps the third launch of each candidate lifetime, after the two warmups.
Records explicitly mark instrumented execution; file I/O and instrumentation
make their host timings unsuitable for admission. Production builds compile
these probes out. The timeline analyzer retains GPU-local origins and does not
assume clocks are synchronized across GPUs.

## GPU abort polling and launch quotas

The initial 8-channel per-CTA traces put 78%–88% of each rank's critical CTA
time in receive-ready waits. The wait loop also read the host-mapped abort word
on every unsuccessful readiness poll, including waits for local GPU neighbors.
It now checks that error word immediately, then once per 100 us of continued
polling. Readiness/credit polling remains continuous, the 30-second watchdog
remains, and callers still check abort after each wait. This changes neither
payload publication nor reduction order.

With the same fixed FP32 16-MiB Ring AR protocol and 256-KiB chunks/one rail:

| Channels / threads | New fabric median, us | Paired native median, us |
| --- | ---: | ---: |
| 4 / 256 | 11043.89 | 1889.46 |
| 8 / 256 | 4551.64 | 1892.00 |
| 16 / 256 | 3282.36 | 1900.31 |
| 32 / 256 | 2878.50 | 1918.59 |
| 32 / 512 | 2826.46 | 1909.16 |

These are explicit fixed configurations, not an automatic promotion or a
best-per-size curve. The thread-count difference is within observed noise;
512 threads is not declared a winner. At 32 channels/256 threads, tree and the
two hierarchy orders regress to 21.6–34.1 ms. Ring at 64-KiB and 1-MiB chunks
also trails its 256-KiB configuration. All observations, including these
negative variants, are retained in `abort-poll-*.json`.

Prepare now reserves Ring channel/thread alternatives, bounded by the actual
number of shards, alongside the original low-channel tree/hierarchy candidates.
It considers peer, mixed and mapped-host routes and rail alternatives under the
existing candidate budget. The immutable compiled plan and measured admission
gate still decide the outcome; no GPU model or rank count enables a backend.

Current validation passes local four-GPU strict Ring; 1+1 strict Ring; mixed
4+4 BF16 hierarchy; and 32-channel/512-thread cases on cross-NUMA 2+2, uneven
3+1 and mixed 4+4. These include guards, aliases, tails, graphs, stream chains
and two lifetimes. `shard-wait-check` adds device/mapped readiness and immediate/
delayed abort scenarios. Compute Sanitizer passes all 32 cases on four GPUs
with zero errors and no suppressions. Prepared-graph suites on 2+2 and 4+4 also
pass after the polling and quota changes.

## Automatic comparisons after the change

All 360 measured shard trials pass correctness across the following 15 exact
requests. The selector preserves the full nonoverlapping-range gate. Large
16-MiB FP32 requests, with reassociation permitted, compare both native NCCL and
the retained implementations. The table shows the lowest-median observed shard
variant per request as a diagnostic; these rows are not promoted plans or a
best-per-size curve. Each variant retains its own 18 paired native samples.

| Topology | AR shard / paired native, us | AG shard / paired native, us | RS shard / paired native, us | Selected AR / AG / RS |
| --- | ---: | ---: | ---: | --- |
| 4+4 | 2636.26 / 1970.61 | 1410.65 / 1005.69 | 1363.38 / 1067.50 | retained / retained / native |
| 3+1 | 2240.63 / 1797.70 | 1105.19 / 953.77 | 1150.11 / 990.96 | native / native / native |
| cross-NUMA 2+2 | 1987.86 / 1551.58 | 1112.69 / 808.45 | 1099.84 / 880.02 | native / native / native |

The selected retained 4+4 AR records 1541.86 us versus its own paired native
1938.81 us; retained AG records 751.00 versus 1006.75 us. These are current
measurements, separate from the historical figures. The general executor is
substantially faster than its original four-channel version but still trails
the available alternatives at these large sizes.

The other six requests are the three-GPU 1,048,572-byte local rerun and the
65,536-byte 2+2 owned-graph comparison. Local AG has a lower median but overlapping
ranges, so no local request is promoted in this run. Distributed graph AG does
qualify: the selected network-first hierarchy records 77.07 us versus paired
native 121.44 us, 36.5% lower, with ranges 62.86–103.53 and 106.59–188.71 us.
It uses 16-KiB chunks, four channels, 256 threads and two rails. Graph AR/RS retain
native. Full evidence is in `current-native-*.jsonl` and
`summary-current-fabric.json`.

A rebuilt diagnostic run after the change also passes the full oracle and
produces all 24 expected per-rank traces. At the same eight-channel configuration,
the median instrumented per-rank wall span changes from 7.55 to 4.61 ms. These
traces corroborate the direction of the unprofiled result but are not admission
samples. JSON and GPU-local timeline plots are `fabric-timeline-8ch.*` and
`fabric-current-timeline-8ch.*` under the validation directory.
