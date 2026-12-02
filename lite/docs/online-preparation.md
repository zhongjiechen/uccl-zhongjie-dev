# Online preparation and explicit calibration

Current startup timings, validation scope and the remaining distributed gap
are recorded in [the measurement report](online-preparation-measurements.md).

The public `ucclLitePrepare` API and unified `PreparedRuntime` default to
online preparation: discover the communicator, load an exact matching offline
decision, and initialize only its selected executor. Missing, stale, malformed
or policy-incompatible evidence retains the caller's NCCL backend. Online
prepare runs no candidate catalogue, resource benchmark, ABBA trial or
full-buffer numerical qualification.

Calibration remains explicit and potentially expensive. It keeps the original
complete-input/output/guard oracle and timing gate: three ABBA rounds, two
warmups and three timed calls per block, 18 timed samples per side. Admission
requires correctness, a 3% median gain and nonoverlapping sample ranges.
Historical charts and modeled bandwidth alone cannot authorize a route.

## Use

Set `UCCL_LITE_PLAN_CACHE` to the same directory string on all ranks. Rank zero
reads and atomically writes records; the directory need not be shared across
hosts. Keep the calibration reports alongside the records: reports retain
all trials and negative results; records store the chosen decision and the
winning candidate's admission evidence.

For a calibration session, initialize the normal public options and add
`options.flags |= UCCL_LITE_CALIBRATE`. Prepare the exact production operation,
count and layouts, save `ucclLitePlanReport`, and detach. Online sessions omit
that flag. Native library/configuration identity, dtype, capacity, placement
and execution mode must match. A record does not qualify another size, layout,
dtype or binary revision.

`UCCL_LITE_PEER_PACKET_ONLY` optionally restricts calibration/admission to that
family, retaining its normal topology, dtype, correctness and timing checks.
It conflicts with `UCCL_LITE_PEER_SHARDS_ONLY`. The default online policy can
reuse a winner from a smaller calibration portfolio if that winner satisfies
its current policy.

C++ callers can use the additive policy constructor:

```cpp
PreparedRuntime online(context, options, shardOptions,
                       {PreparationMode::Online, evidenceDirectory});
PreparedRuntime calibration(context, options, shardOptions,
                            {PreparationMode::Calibrate, evidenceDirectory});
```

Existing option layouts and C API version/struct sizes remain unchanged.
The older `PreparedLocalRuntime` and `PreparedNetworkRuntime` constructors
remain calibration interfaces for compatibility; their new four-argument
constructors also accept an explicit policy.

## Matching and bounded work

Records bind hardware/topology, rank order, software build identities, native
baseline/configuration, dtype, exact operation/count/layout, capacity,
eager/graph mode, reduction order and retained resource context. Filenames use
a hash only as an index; record identities must agree. Decoded evidence must
satisfy the original timing gate. An executable shard is reconstructed and
validated once, rather than compiling the catalogue, and its identity must
match the calibrated plan.

GPU topology and ordinal/UUID visibility are immutable during a communicator
lifetime. Online prepare keeps that discovery snapshot and rechecks current
device, idle state, CPU affinity, NUMA memory policy and relevant environment
settings. A changed process configuration rejects reuse. Hardware/driver or
placement changes require a new communicator/session. Persistent evidence
matches UCCL, NCCL, CUDA and MSCCL++ implementation identities.

Local records support eager and independently calibrated owned graphs.
Distributed online records currently cover standalone eager decisions.
Additional distributed accelerated pools and distributed owned graphs retain
the caller without hidden pool qualification. Explicit calibration keeps the
existing distributed pool and graph qualification behavior.

`ucclLiteGetUniqueId` uses a versioned UCCL control ID and the existing framed
host-control protocol when `MSCCLPP_SOCKET_IFNAME` names an IPv4 interface.
Complex interface selectors, IPv6 and legacy IDs retain the MSCCL++ bootstrap
path. C++ callers can use `createControlId`; `createUniqueId` retains its
transport-compatible format. Control IDs are opaque and are not NCCL or
data-executor IDs.

Peer-packet initialization allocates only addressable IPC events. Ordinary
ring stages handle at most capacity/4 bytes in chunks of at least 8 MiB:
at most `ceil(capacity / 32 MiB)` events per stage, capped at 32. The stage/index
layout, synchronization order and numerical kernels are unchanged.
Experimental alternate-stride variants retain the full event allocation.
The adapter also reuses the selector's validated topology snapshot.

Single-host peer-packet initialization reuses the adapter's framed control
channel, with explicit logical/execution-rank permutation, instead of creating
another MSCCL++ bootstrap and communicator. The shared-host storage constructor
still accepts the original MSCCL++ communicator for distributed users.

The selector passes the admitted operation set into peer-packet preparation.
AR-only plans do not allocate AG/RS permutation buffers or the AG host payload;
RS-only plans keep only the IPC-event range needed below the GPU-readiness
threshold. Adding an operation at a later prepare boundary recreates the
executor with the union of retained operations. Unprepared operations reject.
Legacy callers without a request set still prepare all operations.

The device arena allocation is rounded up to a 2-MiB extent. Payload, flag and
packet offsets are unchanged, and kernels do not access the padding. A local
four-rank diagnostic with a 1-GiB request found about 125 ms of legacy IPC import
for the original arena size versus about 12 ms after rounding; this motivated
the change without introducing a VMM/FD transport. Those diagnostic numbers
are not collective throughput measurements.

Discovery queries only UUID, name, mapped-host capability and required launch
attributes, using CUDA's driver-entry lookup and individual runtime attributes.
The device-info check compares every returned field against full
`cudaDeviceProp` and verifies that the current device is unchanged. CPU model
discovery stops at the first model line rather than reading all CPU records.

Offline catalogue generation reports progress between bounded batches,
without increasing the 120-second deadline of a control operation.

Distributed online preparation keeps the transport identity for the immutable
communicator lifetime and checks mutable process settings before reuse. It
loads a direct-exchange CUDA image only when that candidate's record is chosen.
The hierarchy adapter borrows the selector's initialized logical bootstrap and
keeps it alive while establishing execution-rank control; replacing a local
bootstrap reference must not stop MSCCL++'s shared IPC service mid-prepare.
An online hierarchy restores the recorded NIC choices and checks the actual
execution order/NIC identity after initialization, without rerunning the rail
performance model. A transport configured for direct local kernels does not
construct the unused local DMA proxy, its FIFO or its port-channel semaphores;
the direct memory channels and required network proxy remain initialized.

## Preparation benchmark

`make runtime-prepare-bench` builds `build/uccl_lite_runtime_prepare_bench`:

```text
NATIVE_LIBRARY default|fallback|calibrate|calibrate-packet BYTES REPETITIONS OUTPUT_JSONL [ar|ag|rs]
```

Each arm gets a fresh native communicator. The runtime arm measures native
initialization, attach, prepare and its first public enqueue-through-completion;
the native arm measures initialization and its first collective. Arm lifetimes
do not overlap. The benchmark alternates AB/BA ordering and records maximum-rank
host wall time for each phase and the complete total. It separately measures
repeated prepare and a new half-sized request in the same session; the latter
is a different exact request and may retain NCCL.

Online runs retain one priming pair at `repeat=-1, warmup=true`, then measure
the requested communicator lifetimes. Exclude priming from headline statistics.
Context/oracle setup, input generation, full correctness checking and teardown
are outside the timer. Every first collective passes the unchanged full-buffer
oracle. Measurements are FP32, eager, out-of-place and 256-byte aligned; the
record fixes the backend, without a best-per-size envelope.

These measurements cover the explicit public API. The interposing NCCL ABI
has additional dispatcher/pool qualification and is outside this preparation
parity claim. Offline evidence is configuration-specific historical evidence,
not a fresh performance measurement under the application's current load.
