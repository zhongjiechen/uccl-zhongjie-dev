# Local transports for executable shard plans

This extends the [shard runtime](shard-runtime-progress.md). It is ongoing work,
not completion of the full optimization request.

| Protocol | Storage | Execution |
| --- | --- | --- |
| LoadStore | GPU | Persistent per-channel bulk interpreter |
| Packet | GPU or mapped host | LL16 register forwarding with per-warp credits |
| BulkCopy | GPU or mapped host | Cached CUDA graph: copy nodes and small compute/control kernels |

All three execute the same ring, partial-tree and hierarchy instructions. The
compiler declares each payload, accumulator, temporary receive buffer, ready
word and credit buffer, including owner and lifetime. Copy nodes are generated
from those instructions and their local dependencies. Neighbor flags enforce
the dependencies crossing processes. No Direct Exchange schedule is substituted.

The numerical contract remains explicit: source order starts at +0, adds
ascending logical sources in FP32, then rounds BF16 once at the final store.
Reassociation permits the actual tree's partial-sum order. Gather copies bits;
its current BF16 wire representation still uses 32-bit lanes.

## Mapped host storage

`MappedHostRegion` reuses the retained host-packet allocation mechanism without
its fixed group layout: a rank owns a POSIX shared region on its GPU's discovered
NUMA node. Only the buffers used by the plan occupy that region; GPU accumulators
and receive temporaries remain on the device. Processes map and register the
regions they actually access. Actual page placement is checked before and after
pinning. Names are unlinked after every required mapping is registered, and the
caller’s affinity and memory policy are restored before preparation returns.

This path requires mapped-host support and a known NUMA home, and needs no CUDA
peer mapping. Construction allocates no transport resources. Prepare creates and
registers buffers, compiles the plan and performs exact-workload qualification.
Enqueue uses cached GPU instructions, buffer addresses and counters. No CPU
router worker or application callback is involved.

A collective allocation failure during qualification rejects that candidate and
retains the working caller. The test fixture limits shared-file growth after
warming native NCCL, observes real allocation failures, then verifies caller
execution and absence of retained accelerated resources. The filesystem limit
and signal handler are restored. This is a failure/lifetime test, not a timing
comparison.

## Copy-engine lowering

`BulkCopy` lowers each instruction to CUDA graph nodes. Send waits for credit,
claims the buffer, copies the FP32 partial (or gather bits), then publishes ready.
Receive waits for ready, copies into its GPU accumulator or temporary, performs
any required addition, clears ready and returns credit. Final drains wait for
all outgoing readers. The two-state handshake returns to ready=0/credit=1 and
can replay without changing graph nodes or host-side sequence parameters.

Small wait kernels leave copy queues available to the producers they await.
Each channel has at most one active task; channel limits come from live GPU
capacity. A tiny binding kernel supplies the caller's input/output addresses,
then launches the cached graph. Owned graphs use an explicit binding node and
child graph; attempting to launch the graph inside stream capture was rejected
by CUDA and that failed experiment is retained.

```mermaid
flowchart LR
    A[Wait for credit = 1] --> B[Claim credit = 0]
    B --> C[CE copies GPU partial to packet]
    C --> D[Publish ready = 1]
    D --> E[Receiver waits and copies packet to GPU]
    E --> F[Optional FP32 addition]
    F --> G[Clear ready = 0, return credit = 1]
    G --> A
```

The resource model uses the same task and buffer graph, including PCIe/NUMA cuts,
GPU memory and CPU memory traffic. Mapped-SM and host-copy operational rates are
currently marked unknown, rather than borrowing unrelated memcpy rates. Graph
dispatch and repeated polling are not predicted. Actual paired qualification,
not a bandwidth lower bound, admits a candidate.

The local catalogue includes storage, protocol, push/pull, chunk, channel and
thread choices. The default budget is now 24 candidates, configurable up to 32.
`ShardPreparationOptions.localProtocols` can restrict local protocols without
bypassing capability, numerical or timing checks. The measured portfolio reserves bulk throughput configurations in both directions
before spending remaining slots on experimental alternatives. A first expanded
three-GPU run had omitted the previous bulk winner and retained NCCL; that
regression is preserved in `local-transports-native-3gpu.jsonl`.
The repaired portfolio restores the same three-GPU AllGather winner at
103.78 us versus 137.97 us paired NCCL (24.8% lower median latency),
with the unchanged admission gate. AR/RS still select NCCL.
`local-transports-restored-3gpu.jsonl` contains the repaired run.
Existing public structures and
backend sample indices remain intact; a mapped-host winner uses the legacy Host
slot and keeps the original host trial in separate evidence.

## Evidence and remaining work

Artifacts are under `build/planned-peer-validation/`. On the local four L4s:

- 5616 CPU graphs cover GPU/host, bulk/packet/copy protocols and malformed plans.
- Host packet passes two-, three- and four-GPU tests with an empty declared P2P
  graph, including cross-NUMA permutations, FP32/BF16, aliases, tails, eager and
  owned-graph replay, and two lifetimes. One-rank plans eliminate host transport.
- Copy-engine execution passes two/four-GPU peer tests, four-GPU host BF16
  hierarchy, and three-GPU host pull, with the same oracle and lifetime checks.
- Four-worker host packet and host CE memcheck runs report zero errors without
  suppressions; logs identify every CUDA worker.
- The host-only selector/cache and allocation-failure fixture passes on two and
  four GPUs. A four-GPU CE-only host run also passes, asserting the selected
  protocol and covering graph/eager chains, old handles and two lifetimes.
  Its explicit 3-ms caller delay only forces dispatch branches.

The empty P2P graph tests prove the chosen path requires no peer mapping on
peer-capable hardware; they do not simulate a physically broken GPU.

The first matched host-packet-only observations at 1 MiB, four L4s, FP32 source
order remain negative: lowest recorded host medians were AR 3841 us versus paired
NCCL 150 us, AG 799 versus 99 us, RS 2133 versus 95 us. These are selected variants
from a single exact request per operation, not a best-per-size curve. Raw samples
are in `host-shard-native-1m.jsonl`; hardware and the unchanged ABBA timing scope
are documented in the main report. The first CE run also completes all three requests: at 1 MiB, individual
lowest-median CE variants measure GPU-storage AR/AG/RS at 478/228/328 us, versus
paired NCCL 149/98/91 us; mapped-host CE measures 581/275/407 us versus
149/98/93 us. These variants improve the initial packet measurements but fail
admission. `shard-ce-native-1m.jsonl` preserves every identity and paired sample.
The initial scalar CE version’s 16-MiB FP32 reassociation run also fails admission: GPU-storage CE
AR/AG/RS medians are 4168/1433/1742 us versus paired NCCL 1550/830/883 us;
mapped-host CE is 4351/1460/1871 us versus 1561/837/882 us. All three requests
choose the retained peer-packet implementation. These are separately selected
variants and a different numerical policy from the 1-MiB rows.
`shard-ce-native-16m-partial.jsonl` retains the full alternatives.

The CE vector-step follow-up uses the existing four-element load/add/store
primitives, with scalar handling for unaligned addresses and tails. Its aligned
FP32 and BF16 checks and unaligned three-GPU check pass without changing the
oracle. In the 1-MiB FP32 strict run, the same ring/push/256-KiB/4x512 AG and RS
variants improve from 228/328 us to 178/272 us, but still fail NCCL admission.
`shard-ce-vector-native-1m.jsonl` records every variant.

Nsight Systems tracing is available despite the hardware-counter restriction.
The diagnostic used four GPUs, ring/source order, 256-KiB chunks, 4x512, scalar
user-pointer alignment and no injected GPU delay. Its 256-KiB peer copies take
about 11 us; local data kernels take about 22 us. Some large wait spans are host
start skew in the checker, so aggregate waiting is not treated as a measured
network bottleneck. `shard-ce-nsys.nsys-rep`, its SQLite export and CSV summaries
preserve the trace. Instrumented times never grant admission.

The final source passes all fourteen CPU checker programs, the original-header
planner ABI client, renewed 4+4 BF16/two-rail distributed tests, aligned four-worker
CE memcheck, and NCCL ABI portfolio/capture handoff tests. The ABI tests use the
explicit 20-ms shim and establish correctness, not a speedup.
`summary-local-transports.json` indexes the evidence and artifacts.

[Mixed host/peer/RDMA routes](shard-mixed-routing.md) now execute in one bulk
plan; packet and CE can also mix local peer and host buffers. Calibrated
host/CE service rates,
large-reduction performance and the two unavailable single-host eight-GPU
platforms remain acceptance work. Existing distributed execution still uses the
shared bulk/RDMA interpreter.
