# Executable shard runtime — development record

This records work on `uccl-lite`, based on
`430dcfe8188c50f19415eb8199df2ab21893a2ee`. The [current delivery summary](shard-runtime-report.md)
contains the latest implementation, validation, measured selections and limits.
The stage-specific results below retain their original configurations and must
not be treated as validation of later source changes. An early three-GPU
AllGather request qualified the general ring at 25.0% lower latency than native
NCCL; the latest rerun and its admission outcome are recorded separately.
A [distributed extension](distributed-shard-runtime.md)
now executes the same plans over CUDA IPC and RDMA with explicit hierarchy
levels and multi-NIC choices. [Mapped-host and copy-engine lowering](shard-local-transports.md) now consume
the same local plans. [Mixed peer/host/RDMA routes](shard-mixed-routing.md) now
execute together. Large reductions and further transport combinations retain
the limitations listed in the current summary.

[Distributed owned graphs](shard-distributed-graphs.md) now have separate
graph/eager admission, preserve old bindings during resource-pool reconstruction
and pass the prepared selector on 1+1, cross-NUMA 2+2 and full 4+4. These dispatch
fixtures use explicitly delayed native calls and establish correctness. The
separate unmodified-native graph comparison now admits one 2+2 AllGather
request; see the current summary for its exact scope and paired samples.

## Plan, execution and compatibility

`ShardExecutionPlan` is an additive extension of `ExecutionPlan`. The original
`ExecutionPlan`, `PlanTask`, option/selection structures and runtime class layouts
are unchanged. `instructions[i]` supplies the executable payload of `tasks[i]`;
the dependency/resource graph is the same graph consumed by the executor and
cost model. Instructions name rank, channel, element range, output owner,
contributor set and buffer. Buffers name their owner, inbox/outbox role and
inclusive lifetime; directed credits protect reuse. `chooseShardPlan` validates
semantics before using the original resource estimator. A historical client
compiled against the base revision's headers links to the new planner library
and passes its original 32 checks (`make planner-abi-check`).

The compiler supplies parameterized ring RS/AG, AR as partitioned reduction and
dissemination, actual FP32 partial-sum trees, and trees preferring edges within
arbitrary groups. Connected reciprocal CUDA peer graphs can forward along
several hops; GPU product names do not determine algorithms. It handles unequal
logical partitions, rank/device permutations, scalar tails, empty AR owners
and one-rank domains. The distributed extension adds explicit multilevel spanning-forest composition;
route choice still starts from supported shortest paths.

`PlannedPeerCollectives` uploads an exact immutable plan during prepare. One
persistent CTA executes each channel. Push uses a receiver-owned inbox; pull
uses a sender-owned outbox. Both retain directed ready/consumed counters and
system-scope publication without PCIe remote atomic requirements. Final drains
precede completion events. Eager and owned-graph calls retain counters and chain
caller streams. Enqueue neither allocates nor compiles nor performs a host
rendezvous. The reusable device primitives now include 16-byte peer loads/stores,
four-lane FP32 additions and separate BF16 numerical/bit-copy conversions.
The current v3 compiler also fuses receive with the next original-input add,
with matching resource demands and contributor validation.

The local LL16 alternative executes each independent pair through the same
shard instructions in registers. Packet readiness replaces whole-chunk joins;
partial sums and forwarding do not spill to the accumulator arena. Credits are
separate sender-owned plan buffers. Each warp returns one system-release credit
after its participating lanes have read up to 32 packets into registers. Tail
masks exclude inactive lanes. The sender's warp leader acquires that credit
before reuse; final drains precede completion. This coarsens retirement without
adding a whole-chunk forwarding join. Pull remains a separate
candidate with remote payload polling. Immutable per-flow message counts and
64-bit per-group last-sent values distinguish unused slots from 32-bit wire-tag wrap;
short tails cannot retire untouched slots. Enqueue and graph replay reuse all
of this storage.

For packet plans the reported model is explicitly a payload-service **lower
bound**, computed from the same instructions, including payload/ack traffic
and endpoint memory. Packet dependency delays, warp issue and repeated polling
are not predicted. A bound never grants admission. The bounded catalogue
reserves each algorithm/protocol and both transfer directions. Packet directions
start at the same quota, sized to available shard work; a tiny change in the
service bound cannot swap push/pull between one and many CTAs. Only measured
qualification admits a candidate. Further neighborhood search remains limited
by the caller's preparation budget.

For **new shard plans**, `SourceOrder` means +0 followed by ascending logical
source FP32 additions and one final BF16 rounding. `Reassociate` permits the
deterministic partial-sum order in the plan. Gather always copies bits. New
constructor overloads take `ShardPreparationOptions`; the C interfaces add
`UCCL_LITE_ALLOW_REASSOCIATE` in the existing flags word.
`UCCL_LITE_PEER_SHARDS_ONLY` restricts peer-family diagnostics without bypassing
correctness or timing qualification. Existing native fallback
and retained algorithms keep their original numerical contracts; the shard
policy does not make a new bitwise-order promise for native NCCL.

## Prepare, qualify and cache

The unified/local runtime now considers executable shards automatically when
local candidates are allowed. It probes resources only in prepare and constructs
a catalogue over algorithm, GPU/mapped-host storage, bulk/LL16/copy-engine
protocol, push/pull, chunk, channel and thread quota. The current default budget
is 24 representatives (configurable up to 32); earlier measurements retain their
recorded 12- or 16-candidate budgets.
The fluid resource model does not model per-warp latency or issue throughput;
the catalogue deliberately keeps measured alternatives to its predictions.
Models account for endpoint memory and shared physical PCIe cuts, and retain
unknown resource rates rather than inventing bandwidth.

Qualification preserves the existing full-buffer/guard oracle and three ABBA
rounds, two warmups and three timed calls per block. Timings cover maximum-rank
host enqueue through stream completion. A candidate must improve median by
more than 3% and have a nonoverlapping faster sample range. It must also beat
the already qualified retained candidate to become the selected backend.
Baseline blocks contain no retained UCCL candidate executor. Exact plans and
owned graphs are reconstructed afterward, including older handles. Shard
executors borrow the existing local control session for preparation and graph
lifetimes instead of creating a new TCP bootstrap for every trial/retained
handle. The control channel carries no enqueue data, and its participants are
validated before any collective exchange.

The legacy local API reports a selected shard executor through its existing
Peer slot, preserving backend-to-samples indexing; its original direct-peer
trial is retained in additive evidence. Unified backend value 7 identifies
shards precisely. Public C/C++ option and report struct sizes are preserved;
detailed evidence and the immutable selected plan use additive accessors. A client compiled against the historical `PreparedLocalRuntime` header passes
new-peer execution, fixed-array indexing, cache and teardown on four GPUs
(`legacy-prepared-client-run.log`). The NCCL ABI adapter retains that exact plan
and keys reconstructed executors by operation/count/plan ID.
CPU-router sources and independent linking are unchanged. Fresh fallback-only
preparation bypasses the shard catalogue and initializes no shard/router state.

## Validation and measurements so far

Hardware: `mibura-sky-test-02`, four NVIDIA L4 GPUs, dual Xeon Silver 4410Y,
physical NUMA pairs 0/1 and 2/3, CUDA 12.9.86, driver 595.58.03. Native NCCL is
2.28.7. MSCCL++ uses the installed checkout's `build-ib-pcieccl` library and
matching headers. Artifacts are in `build/planned-peer-validation/`.

- 3024 local CPU graphs (bulk and LL16), plus 72 fabric graphs, cover 1/2/3/4/8/9/32 ranks, complete/path/star peer graphs,
  push/pull, strict/partial sums, natural/permuted rank order, scalar/tail extents,
  unequal groups and malformed dependency/source/lifetime rejection. The
  receive-add fusion passes this suite.
- The initial executor passed seven 1–4-GPU suites, full input/output/guards,
  legal aliases, tails, eager/graph replay, stream chaining and two lifetimes.
  Cross-NUMA devices 0/2 and interleaved devices 0/2/1/3 also pass.
  A hand-derived cancellation fixture distinguishes strict 3/5 from partial-tree
  4/6 in BF16, checking both eager and graph execution without a tolerance
  relaxation. Subsequent vector checks pass four-rank FP32 (32 CTAs ×512 threads, up to
  16-MiB extent) and BF16 pull tree (8 CTAs ×256, up to 4 MiB). The fused receive
  path passes the four-rank FP32 path/rank-permutation suite. Restricted paths
  validate selected-edge execution on peer-capable GPUs, not physical sparsity.
- Integrated strict and partial FP32 runs each pass 36 requests over two
  lifetimes, old-handle reuse, rejection recovery and graph/eager chains. Their
  explicitly labeled 3-ms native delay forces the new family; these are
  correctness fixtures, not speedup measurements. The current shared-library
  partial-shards run also passes after control reuse and legacy-index fixes
  (`final-partial-runtime.log`), including explicit shard graph selection.
- Current NCCL ABI portfolio, external-capture and group-handoff fixtures
  pass with the shard family selected, including four distinct operation/count
  keys and two lifetimes. These fixtures use the existing **20-ms** delayed
  native shim; they prove reconstruction/lifetime/dispatch, not performance.
  The first launch was correctly rejected because the declared and forwarded
  native libraries differed; the configured rerun preserves that identity gate.
- The unmodified-native C API run passes 36 requests and 108 initial shard
  trials. None of those small-request shard trials was promoted: 29 decisions
  retain NCCL, 7 select retained peer packet. Raw paired samples are preserved.
- Native nccl-tests AR/AG/RS pass FP32/BF16 on four GPUs, one process,
  `-b 64 -e 1048576 -f 4 -w 2 -n 5 -c 1`, both in/out-of-place. These are native
  smoke/regression runs, not matched timings against the multiprocess executor.
- Exec-based memcheck runs pass initial BF16 partial tree and FP32 strict ring.
  The FP32 log lists all four CUDA workers. The current fused BF16 check is
  recorded separately; do not reuse earlier sanitizer results for a later kernel.

`shard-runtime-bench` records the runtime's unchanged qualification protocol on
1 KiB, 64 KiB, 1 MiB and 16 MiB complete extents, AR/AG/RS, one process per GPU,
reversed CUDA device order, out-of-place and 256-byte alignment. Every trial uses
the complete-buffer oracle. This measures isolated qualification, not a serving
workload or resident-portfolio speedup. No delayed baseline is used. JSONL output
avoids MPI stdout/stderr interleaving:

```
make -j2 shard-runtime-bench planned-peer-check planner-abi-check \
  MSCCLPP_IB_BUILD=/home/zhongjie/third_party/mscclpp/build-ib-pcieccl \
  MPICXX=/usr/mpi/gcc/openmpi-4.1.7rc1/bin/mpicxx
MSCCLPP_SOCKET_IFNAME=lo mpirun --bind-to none -np 4 \
  build/uccl_lite_shard_runtime_bench "$NATIVE_NCCL" fp32 strict \
  build/shard-qualification.jsonl
```

Selected diagnostic observations (microseconds; individual variants, not a
best-per-size curve):

| Revision / complete extent / operation | Candidate | Paired NCCL median |
| --- | ---: | ---: |
| scalar v1, 16 MiB AR, grouped push, 4×128 | 26,074 | 1,543 |
| scalar v1, 16 MiB AR, ring pull, 4×128 | 86,130 | 1,549 |
| scalar v1, 16 MiB AR, ring push, 4×128 | 30,819 | 1,550 |
| vector v2, 16 MiB AR, ring push, 4×128 | 11,294 | 1,554 |
| scalar v1, 16 MiB AR, ring push, 32×512 | 10,278 | 1,543 |
| vector v2, 16 MiB AR, ring push, 32×512 | 10,653 | 1,558 |
| vector v2, 16 MiB AG, ring push, 32×512 | 934 | 832 |
| vector v2, 16 MiB RS, ring push, 32×512 | 5,286 | 876 |

These candidates failed admission. Vectorization improves the low-quota AR
configuration, but the matched wide AR configuration regresses slightly; it
does not establish efficient AR/RS. The v3 receive-add fusion passes correctness and memcheck but remains slower
than NCCL in the strict 16-MiB sweep (AR about 10.15 ms; RS about 5.02 ms).
The current BF16 reassociation run completes 12 requests and 144 shard trials
with full-buffer correctness, selecting native NCCL for all requests. At
16 MiB, the ring/push 32×512 AR variant measures 3.64 ms against 1.49 ms
NCCL; its AG variant measures 1.85 ms against 0.83 ms. These are a different
dtype/policy from the FP32 rows, not a matched estimate of reassociation gains. The early push/pull run overlapped a CPU
build during initial requests; the later vector run had no concurrent build.
Raw files distinguish each run; no old timing or criterion was changed.

## Measured three-GPU result

The current runtime also ran on three L4s, physical devices **2, 1, 0**:
one GPU in NUMA 1 and two in NUMA 0. Complete extent was **1,048,572 bytes**
(1 MiB minus four bytes), FP32, out-of-place, 256-byte user-buffer alignment,
and explicit reassociation permission. AR/AG/RS used the unchanged qualification
oracle and timing protocol described above; no delayed native library was used.

AllGather selected the general executable **ring/bulk/push, 64-KiB chunk,
32 CTAs ×512 threads**, logical ring order `1,2,0`. Its 18 measured calls had
median **102.97 µs**, range 97.04–126.29 µs; paired native NCCL had median
**137.35 µs**, range 134.46–143.64 µs. That is **25.0% lower median latency**,
with the original >3% and nonoverlapping-range gate satisfied. This is one exact
request and variant, not a best-per-size curve or a serving-throughput claim.
AR and RS retain NCCL; LL16 was not selected for any of the three requests.
`runtime-packet-final-3gpu-1m.jsonl` contains all candidates and raw samples.

The final source also passes all fourteen CPU checker programs (including the
3096 shard graphs), the historical-header planner ABI client, a three-GPU BF16
path with devices `2,0,3`, four-worker BF16 memcheck with explicit worker details,
and renewed **4+4**, BF16, two-NIC distributed correctness/graph/lifetime checks.
NCCL ABI portfolio and external capture pass on four GPUs with the shard family
selected; their **20-ms native-delay shim** is only a dispatch/lifetime fixture.
The final logs and artifact hashes are indexed in `summary-packet-final.json`.

## LL16 packet experiments

The current packet kernel passes 3096 CPU plan cases, four-GPU FP32 strict
path/permutation, BF16 partial star/hierarchy, push/pull, one-GPU elimination,
full-buffer guards, aliases, eager/owned-graph replay and two lifetimes.
The current BF16 four-worker memcheck reports zero errors without suppressions
(`ll16-warp-memcheck-detailed.log`). These are current packet checks, not recycled bulk
validation. The packed wire payload still uses FP32-width lanes for BF16 gather.

The first catalogue exhausted its budget on directions before trying packet
concurrency: its 16-MiB FP32 strict AR LL16/pull/1×128 median was 461.8 ms versus
1.55 ms native NCCL. The completed twelve-request run is preserved in
`runtime-ll16-fp32-strict.jsonl`. Wider pull increased contention; the 1-MiB
ring/pull/32×512 AR was 74.8 ms. Both are rejected experiments.

Successive **same ring/push, 4-KiB chunk, 32×512** measurements below use the
existing three ABBA rounds, two warmups and three timed calls/block, maximum-rank
host enqueue-to-completion, four L4s, FP32 source order and a 1-MiB complete
extent. They are individual variants, not a best-per-size curve. All use the
unmodified native baseline and the full-buffer oracle:

| Credit protocol | AR median µs | Paired NCCL µs | AG median µs | Paired NCCL µs |
| --- | ---: | ---: | ---: | ---: |
| Per-packet sender-local release | 2761 | 152 | 556 | 98 |
| Per-packet LL8 acknowledgement | 4109 | 152 | 1529 | 98 |
| Per-warp sender-local release | 1275 | 148 | 264 | 107 |

The **per-packet** LL8 acknowledgement experiment passed correctness and retained the intended
load-to-store dependency in SASS, but regressed performance; it is not the
current implementation. A warp-level LL8 acknowledgement also passed correctness but regressed: after
matching its quota, ring/push AR was 1783 µs and AG 685 µs. That experiment was
withdrawn too; the current implementation uses per-warp system-release credits.
Its first strict run had different push/pull quotas and is not used for this
matched comparison (`runtime-ll16-warp-ack8-quota-1m.jsonl` supplies the row).
The warp credit variant improves the initial packet results
but still fails admission. The current one-size run selects retained peer packet
for AR/AG and native NCCL for RS. Raw paired samples, earlier source snapshots,
and failed build logs are retained under `build/planned-peer-validation/`.
A separate 64-ns receive-poll backoff experiment (`runtime-ll16-sleep64-1m.jsonl`)
passed correctness but showed no stable gain (ring AR 1373 µs, AG 264 µs); it was
withdrawn. The optional final `BYTES` benchmark argument chooses a complete extent for
focused diagnostics; it changes no timing loop, oracle or admission threshold.

## Diagnostics and preserved failures

The packet NCU attempt (`ll16-warp-ncu.log`) was refused with
`ERR_NVGPUCTRPERM`; no hardware-counter conclusion is claimed. The packet
FlashInfer trace at 1 MiB (FP32 source-order ring, 4-KiB chunk, 32×512, reversed
physical device order, no injected start skew) attributes 78–86% of the observed
critical-CTA span to receive readiness. Credit/warp retirement is the next large
component; unattributed time is only 16–29 µs. These are instrumented thread-zero
observations with independent GPU clocks, not a promotion measurement or a
proof about every warp. `ll16-warp-timeline-ar.json` and `.png` retain the evidence.
Packet diagnostics
therefore use the same optional FlashInfer instrumentation as the bulk kernel.

`make planned-peer-trace-check` builds optional FlashInfer profiler probes,
pinned to [FlashInfer c15d50b](https://github.com/flashinfer-ai/flashinfer/blob/c15d50bcb39317db9d71ad658131693b67b24183/include/flashinfer/profiler.cuh). The downloaded header and
instrumented objects stay in `build/`; normal kernels have no profiler probes.
`analyze_shard_timeline.py` reads per-CTA events and produces JSON and PNG.
GPU-local timer origins are not assumed synchronized. The initial scalar trace
shows substantial receive waiting and slow per-CTA data stages. Its correctness
fixture includes host-start skew and scalar-aligned user buffers; it is diagnostic
only and is not substituted for the uninstrumented matched benchmark.

One interleaved-device test failed with a 61-second MSCCL++ bind retry. Its
checker pre-generated future bootstrap IDs while calibration repeatedly created
communicators. The shared-control implementation removes those per-trial
bootstrap reservations; the original `physical-mapping-1.log` is preserved.

The original AG guard mismatch came from the new checker's pageable H2D upload
racing a nonblocking stream. Adding an initialization completion wait fixes it,
without changing the oracle or numerical rules. CUDA documents this staging
behavior in its [synchronization semantics](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html).
A separate scalar-AR rejection came from drain tasks retaining an empty owner's
out-of-range offset; the compiler clears the drain range, and the rejecting
validator remains. Original logs are preserved. A fork-only sanitizer summary
was not accepted as GPU instrumentation proof; the checker now execs each rank.
An attempted vector check launched an old binary after a failed build; its
`vector-fp32-wide-check.log` is excluded from validation. The successful rebuilt
check is `vector-fp32-wide-validated.log`.

## Current limits and further optimization

1. Local mapped-host, packet and copy-engine lowering work; distributed lowering
   remains bulk/RDMA. Network LL16/CE composition and packed BF16 gather traffic
   are not implemented.
2. Exact-request path/launch choices are measured, but calibrated individual
   service rates and CPU issue/queueing models have incomplete coverage. Unknown
   rates remain explicit rather than becoming fabricated model predictions.
3. General large reductions still trail the retained/native alternatives on the
   available hosts. The current selector preserves those faster alternatives;
   further streaming/fusion work is needed to close that gap.
4. Single-host 8×L4 and 8×RTX PRO 6000 remain inaccessible and unverified. Actual
   two-host 4+4 validation is not evidence for either single-host testbed.

The previously pending high-level distributed graph admission, available-host
regression matrix and matched native/retained comparisons are now implemented
and recorded in the [current summary](shard-runtime-report.md). The new graph
AllGather admission is one exact measured request, not a general speedup claim.
