# Topology-driven shard runtime: implementation and evidence

This work is on `uccl-lite`. The executable runtime, integration and available
hardware validation are implemented. One cross-NUMA 2+2 owned-graph AllGather
request now admits the general distributed executor at 36.5% lower median
latency than native NCCL. Large requests still favor native or retained paths.
Single-host 8xL4 and 8xRTX PRO 6000 hardware are unavailable and unverified.

## Design

- An additive `ShardExecutionPlan` carries per-rank/channel instructions,
  element ranges, owners, contributor masks, routes, buffers, lifetimes and
  dependencies. The executor and resource model consume the same plan. Original
  public structure layouts and existing entry points are preserved.
- Ring RS/AG/AR, partial-sum trees and explicit multilevel composition operate
  over discovered groups and paths. Local-first/network-first orders, uneven
  host populations, multiple rails, sparse peer forwarding and singleton-domain
  elimination are supported without choosing an algorithm by GPU product name.
- Local SM bulk, LL16 and CE lowering support peer/mapped-host paths. The
  distributed bulk interpreter combines peer, host and RDMA routes. Neighbor
  credits protect reuse; persistent CTAs execute prepared instructions. A CPU
  worker services each active distributed plan/rank and sleeps when idle.
- Prepare discovers capabilities, compiles candidates, allocates resources and
  qualifies exact dtype/size/layout/placement/software combinations. Three ABBA
  rounds retain the original full-buffer oracle and timing scope. A >3% median
  gain with nonoverlapping ranges is required. Native blocks contain no retained
  candidate executors. Growing resource pools trigger revalidation.
- Enqueue uses cached plans. Owned graphs have independent graph-based admission
  and preserve bindings through idle preparation and pool reconstruction.
  Cross-stream graph/eager calls chain completion events. External stream
  capture remains a native handoff at the NCCL adapter.
- Source-order reductions use +0, ascending logical sources and one final BF16
  rounding; reassociation requires an explicit policy. Gather copies bits.
  Native and retained implementations preserve their original contracts.
- CPU-router core and independent linking are unchanged. Fresh fallback-only
  preparation creates no shard/router workers or buffers.

Shared PCIe/NUMA/NIC and endpoint-memory demands are represented in the model.
Unknown service rates remain unknown. Measured admission, rather than a bandwidth
estimate, decides whether any candidate is usable. Channel/thread search retains
both throughput Ring configurations and low-channel tree/hierarchy alternatives;
more concurrency is not assumed to be faster.

## Validation

Available hardware is two four-L4 hosts, CUDA 12.9.86, driver 595.58.03, native
NCCL 2.28.7 and the MSCCL++ build recorded in the detailed distributed report.

| Scope | Evidence |
| --- | --- |
| CPU plans | 7,944 graph interpretation/validation cases; tails, permutations, sparse paths, unequal groups, order and lifetime rejection |
| Compatibility | Old-header planner client: 32 checks; legacy local client and NCCL ABI fixtures recorded separately |
| Local execution | 1–4 GPUs; FP32/BF16; bulk/LL16/CE; peer/host/mixed; aliases, guards, tails, graphs and two lifetimes |
| Distributed execution | 1+1, cross-NUMA 2+2, uneven 3+1 and 4+4; strict/partial modes, mixed routes, multiple rails and graph/eager replay |
| Latest quotas | 32 channels/512 threads pass 2+2, 3+1 and mixed 4+4 full-oracle suites |
| Owned graph admission | Separate eager-only/graph-only delay fixtures prove independent choices; 1+1, 2+2, 3+1 and 4+4 lifetimes pass; latest polling/quota revision also passes prepared 2+2 and 4+4 |
| Unified wrapper | 36 requests on cross-NUMA 2+2, old-plan reuse, graph/eager chains, rejection recovery and two lifetimes pass before the final quota expansion |
| Error polling | 32 immediate/delayed abort/readiness cases across four GPUs pass memcheck with zero errors and no suppressions |
| Standard NCCL tests | Native AR/AG/RS pass on four GPUs and 4+4; these are the separately recorded smoke runs, not new shard timings |

Forced-dispatch fixtures add an explicit native delay and are correctness
evidence only. Numerical checkers and historical measurements are unchanged.
Detailed source/binary digests, commands and raw samples are under
`build/planned-peer-validation/`.

## Performance and limits

The current 65,536-byte FP32 graph AllGather on physical GPU subset 2/0 on both
hosts selects a network-first hierarchy, 16-KiB chunks, four channels, 256
threads and two rails. Its 18 samples have median/range 77.07 / 62.86–103.53 us,
versus paired native 121.44 / 106.59–188.71 us, under the unchanged three-ABBA,
two-warmup/three-timed maximum-rank host-completion protocol. This is one exact
request, out-of-place and 256-byte aligned, not a best-per-size curve.

The three-GPU FP32 Ring AllGather rerun records 118.68 us versus native
152.58 us, but their ranges overlap (107.59–146.27 versus 135.68–158.45 us).
The current selector therefore retains NCCL. The earlier admitted
116.71/151.61-us result remains historical evidence and is not reused as
current admission.

On 4+4, fixed FP32 16-MiB Ring AR improved from 12.47 ms at 4 channels to 2.88 ms
at 32 channels after reducing redundant host-abort reads. Paired native remains
about 1.9 ms, so this is not a claim of beating NCCL. High-channel trees and
hierarchies regressed markedly; a CPU event-poll experiment was also rejected
and reverted. The full protocols, every tested variant and negative results
are in [the fabric performance report](shard-fabric-performance.md).

Remaining limits include unavailable single-host eight-GPU validation; no
network LL16/CE lowering or packed BF16 AG wire format; reciprocal local peer
paths; whole-chunk distributed readiness; one transport worker per active
plan/rank; and incomplete calibrated service-rate coverage. These microbenchmarks
do not establish serving/co-running-workload performance.

Further details: [plan and ABI](shard-runtime-progress.md),
[local transports](shard-local-transports.md),
[distributed execution](distributed-shard-runtime.md),
[mixed routes](shard-mixed-routing.md), and
[owned graphs](shard-distributed-graphs.md).
