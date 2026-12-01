# Distributed executable shard plans

This implementation extends the [shard runtime](shard-runtime-progress.md)
to actual multi-host CUDA/RDMA execution. The [current summary](shard-runtime-report.md)
records the latest available-hardware validation and performance selections.
Network LL16/CE lowering and further calibrated service-rate coverage remain
unsupported; the bulk/RDMA path described here is implemented and measured.

[Mixed routes](shard-mixed-routing.md) now add same-host mapped-memory bridges
to this interpreter and merge physical resource names across local and RDMA
traffic. The original bulk/RDMA path remains available as a regression case.

## Execution and discovery

`PlannedDistributedCollectives` discovers boot/GPU identities, logical placement,
reciprocal local CUDA access, NUMA membership and active GPU/NIC paths. Ranks do
not supply a host population pattern. GPU product names do not select an
algorithm. Non-RDMA GPUs can participate through a connected local peer path to
a network-capable participant; an unconnected fabric is rejected before transport
resources are created. `inspect(control)` performs collective discovery and plan
compilation without allocating transport buffers or starting workers.

`compileShardPlan` uses the same ring/partial-tree compiler as local execution.
A network send has a GPU staging task followed by a `NetworkWrite` task executed
by the CPU worker. The receiver depends on that transfer; later independent GPU
work can proceed after staging. The network task declares its local send-buffer
lifetime, endpoint GPU-memory demand, chosen source/destination rails, operational
path and physical shared cuts. No performance rate is invented for an unknown
operational path. Original `ExecutionPlan`/`PlanTask` layouts remain unchanged.

The GPU interpreter is shared in `collectives/shard_device.cuh`. A directed
network flow has a GPU outbox, GPU inbox and four separately aligned GPU/CPU
mailbox words. The sender publishes a staged packet and holds it until credit
returns. A bounded worker posts MSCCL++ registered-memory `Connection::write`
operations and a small registered-host notification, batches completion by
connection, and services all of its channels. The receiver observes that host
notification, explicitly flushes GPUDirect RDMA writes to the consuming GPU's
scope when required, then publishes GPU readiness. The GPU retires its reader;
the worker returns an ordinary RDMA-written credit. No remote GPU atomic or
NCCL/application hook is required. No rank-global barrier occurs per chunk.

The L4s report GPUDirect RDMA support, host flush support, and writes-ordering
scope 0. The explicit flush is required for this implementation. Control
notifications are distinct from GPU-visible readiness. Readiness snapshots are
taken before a batch flush; later arrivals wait for a later flush. CPU/GPU
control words are not payload buffers and use unique writer roles.

All buffers, registrations, worker arrays and worker initialization complete in
prepare. Enqueue launches the cached program and wakes its retained worker. The
worker sleeps once GPU completion and freshly sampled final retirement are both
observed, so retaining an idle plan does not retain a spinning CPU worker.
The common kernel carries a bounded abort flag for transport failure/timeouts.
Preparation restores the caller's CPU affinity and memory policy. Owned graphs
reuse the same plan and monotonic counters; their bound allocations must outlive
the graph. Construction alone and caller-only selection initialize no workers.

## Multilevel and NIC choices

A hierarchy consists of successive complete rank partitions. At each level the
compiler connects distinct existing components within each group, then completes
a global spanning tree. Singleton/already-connected groups introduce no transfer.
The executor reduces actual FP32 partial sums along that tree and disseminates
results on its reversed edges. Numeric source order remains explicit: strict
plans retain their ascending-source chain; partial trees require reassociation.

The default local-first composition uses NUMA, host, then global grouping.
The network-first alternative first groups corresponding logical positions from
participating hosts, including uneven groups, then adds NUMA and host levels.
CPU fixtures show different network traffic for these orders while preserving
full contribution coverage. These are actual executable dependency graphs.

Multiple admitted rail pairs are striped by channel. Their GPU/NIC physical
resource bounds are shared in the plan rather than treated as independent full
bandwidth. The current registry probes eligibility and compares algorithm,
level order, rail count and chunk alternatives during prepare. Network path
service data is currently unmeasured unless supplied by resource evidence;
paired exact-workload timing, not these bounds, decides admission.

## Runtime integration

`PreparedNetworkRuntime` now considers the fabric executor in addition to the
retained hierarchy and direct exchange. It preserves the existing oracle and
three ABBA rounds (two warmups, three timed calls/block), using maximum-rank host
enqueue-to-backend completion. The >3% median improvement and nonoverlapping
sample-range gate are unchanged. The winner must also beat the already qualified
retained candidate. Native blocks contain no retained UCCL alternatives.

Plans are cached by exact request. If the retained resource pool grows, all
selected plans are revalidated with that pool. Failed pool qualification demotes
them to the caller. New network metadata uses additive accessors, keeping old
public structure sizes; network backend 3 / unified backend 8 identify shards.
The NCCL adapter retains the selected options and plan when reconstructing an
executor. Generic shard records currently use the live cache, not the old
hierarchy/direct on-disk cache format.

Distributed owned graphs now pass through both `PreparedNetworkRuntime` and
the unified runtime. Graph and eager requests have independent cache entries
and qualification: graph trials compare owned graph launches against native
owned graph launches using the same oracle, repetitions and timing scope.
The legacy hierarchy/direct eager cache cannot admit a graph. External stream
capture remains unsupported by this runtime entry point.

Bound application buffers are never used as qualification scratch. They must
remain valid until collective graph release or runtime destruction. Later idle
preparations suspend and reconstruct existing graph executables around isolated
baseline measurements. Resource-pool validation retains the number of active
graphs, including multiple bindings of one plan, and refreshes earlier unified
selection reports after any demotion. Graph/eager launches share stream-order
events; enqueue and replay do not compile plans, map memory or create workers.
See [graph validation and measurements](shard-distributed-graphs.md).

## Verified configurations and limitations

Hardware is `mibura-sky-test-02` plus `l40` (`mibura-sky-test-01`), four L4s each,
CUDA 12.9.86, matching MSCCL++ library SHA256
`596d650299d33b86fb18f68d9394ce01996ee45e0181f68c6e5e9069189bfe70`, and native
NCCL 2.28.7 library SHA256
`ad951367f06580b8b4597ef97772a1eda6bf7c0162967bcfefdc127ac5449`.
The new binaries are staged only under `build/shard-distributed/` on each host;
the remote deployed directory is not a git checkout.

Artifacts under `build/planned-peer-validation/` establish:

- CPU graph interpretation and mutation rejection, plus fabric fixtures for
  1+1, interleaved 2+2, 3+1 and 4+4 and the local-first/network-first contrast.
- Actual 1+1 FP32 strict ring; 2+2 BF16 local-first hierarchy with physical GPU
  subset 0/2 on each node (cross-NUMA); 3+1 FP32 network-first hierarchy; 4+4
  BF16 hierarchy. Two-rail cases report both rail indices on nontrivial sizes.
- The final packet-enabled shared source was rebuilt and rechecked on 4+4 with
  BF16 hierarchy and two rails (`ll16-final-fabric-4plus4.log`); the distributed
  path itself remains bulk.
- Full input/output/guard checks, legal aliases, scalar/tail counts, repeated
  eager/owned-graph calls, cross-stream chaining and two lifetimes. These are
  correctness tests, not performance wins.
- The prepared 1+1 selector chooses and caches shards and revalidates old handles
  and simultaneous pools. Its explicit 3-ms native delay is a branch/lifecycle
  fixture, not a speedup claim.
- Standard MPI nccl-tests AR/AG/RS on 4+4, FP32, one GPU/process,
  `-b 64 -e 1048576 -f 4 -w 2 -n 5 -c 1`, pass. Their GPU timing is not mixed
  with the runtime's host-completion qualification metric.

The first prepared-selector test timed out after adding idle sleeping. A worker
sampled retirement before querying GPU completion and could miss the last ack.
It now queries completion first and then resamples retirement. The original
`prepared-fabric-forced.log` and successful
`prepared-fabric-forced-credit-fixed.log` preserve the failure and fix.

Remaining limitations include one CPU transport worker per active plan/rank,
whole-chunk readiness, no packed BF16 AG wire format, reciprocal local peer paths,
no mixed CUDA CE/LL/host-packet lowering in this distributed interpreter, and no current
validation on single-host 8×L4 or 8×RTX PRO 6000. The network resource model remains
advisory and cannot predict CPU issue/GPU per-CTA limits by aggregate bandwidth.
The unsuppressed 1+1 memcheck captured only three handled CUDA API probe
classes in MSCCL++ registration (108 reports across both processes), while the
full numerical oracle passed. `mscclpp_registration_suppressions.xml` retains
four exact captured call chains: DMA-BUF PCIe-map fallback, host-address probing
from memory registration and QP setup, and legacy-versus-cuMem allocation
probing. It suppresses neither device accesses nor unrelated API callers. With
those records, both ranks report zero errors and the full checker passes;
original text/XML and intermediate unmatched suppression runs are retained.

The first unmodified-NCCL 1+1 comparison completed all 12 requests. No shard
candidate was promoted. For 16-MiB AR, the fastest recorded fabric candidate was
2.73 ms against its paired 1.18-ms NCCL median. These measurements used the
initial completion poll, which included a fixed sleep; the current implementation
uses CUDA event completion directly. New timings must be recorded separately.

The current 4+4 unmodified-native comparison completes twelve requests with
all eligible candidates correct. Eight retain NCCL and four choose the retained
hierarchy; none chooses the new fabric executor. Selected observations below
are individual recorded variants (microseconds), not a best-per-size curve:

| Complete extent / operation | Retained hierarchy | Direct exchange | Fabric | Paired NCCL for fabric |
| --- | ---: | ---: | ---: | ---: |
| 16 MiB AR | 1616 | 44486 | 12211 | 1952 |
| 16 MiB AG | 739 | 5772 | 5035 | 1002 |
| 16 MiB RS | 967 | 6276 | 4855 | 1047 |

The displayed fabric rows are the lowest-median recorded fabric variants for
those requests; their full identities and all alternatives remain in
`fabric-qualified-4plus4.jsonl`. The fabric improves the general direct baseline
but still trails the retained specialization and NCCL here. Native 1-MiB AR is
an outlier (roughly 8–14 ms across paired samples); standard nccl-tests also shows
a large slowdown at that size. It is retained as a scoped negative observation,
not extrapolated into a general acceleration claim.

The measurements above predate high-level owned-graph admission and do not
establish its performance. The latest matched results and remaining large-request
gaps are recorded in the [current summary](shard-runtime-report.md).
