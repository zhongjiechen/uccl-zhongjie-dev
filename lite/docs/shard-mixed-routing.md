# Mixed local and distributed shard routes

This extends the [local transports](shard-local-transports.md) and
[distributed executor](distributed-shard-runtime.md). These are stage-specific
implementation and correctness results; see the [current summary](shard-runtime-report.md)
for the latest measured selections and remaining limits.

A plan now assigns GPU or mapped-host storage to each buffer and a transport to
each directed route. Hybrid policy intersects the optional rank-ordered peer
constraint with discovered access. It can bridge unavailable local edges with
mapped host memory, or qualify host crossings between NUMA domains. A constraint
never enables an unavailable peer edge. GPU count and product names do not choose
a transport. Exact-workload timing still decides whether the compiled candidate
may replace the caller or a retained implementation.

Local bulk, LL16 and CE programs can contain both peer and mapped-host edges.
The distributed bulk interpreter can contain peer, mapped-host and RDMA edges in
the same ring/tree/hierarchy. Host endpoints must belong to the same physical
host. Packet and CE lowering across RDMA remain unsupported; they are rejected
rather than silently translated into a different schedule.

`ShardHostBuffers` lays out only actual host buffers, imports only same-host
regions required by the local instructions, and retains the NUMA and lifecycle
checks of `MappedHostRegion`. Bulk host slots use the existing 64-bit
ready/consumed protocol; packet and CE controls retain their own protocols. GPU
accumulators and CE receive temporaries remain in device memory. Enqueue uses
prepared address tables and flow descriptors, with no new mappings or workers.

Distributed discovery now merges the physical PCIe/NUMA hardware fragments from
all ranks, scoped by host identity. A known PCIe resource used by RDMA and a local
host path has one common resource name, not two independent capacities. Unknown
operational rates remain unknown. The selector discovers one passive fabric,
compiles candidates against it, removes identical executable candidates and
reconstructs the selected plan with identity checking. Allocation failure during
qualification rejects that candidate and retains the caller.

The local shortlist reserves the previously measured bulk throughput choices
before experimental route alternatives consume its budget. Storage and peer
constraints are included in collective policy agreement. Existing public
structures, sample-array indices and CPU-router source/linking remain unchanged.

## Validation

Logs are under `build/planned-peer-validation/`; CUDA targets are built with the
Makefile, CUDA 12.9.86, on L4 hardware. CPU validation now passes **7944** executable
graph cases, including mixed-buffer ownership mutations and both hierarchy
orders over uneven host partitions.

Actual checks include:

- Four-GPU mixed LL16 and bulk, plus three-GPU mixed CE, with cross-NUMA peer
  edges removed from the declared graph. Logs assert the executed plan uses both
  peer and host routes. Full-buffer/guard checks, aliases, tails, stream chaining,
  graph/eager replay and two lifetimes pass.
- Two hosts with 4+4 L4s: BF16 local-first hierarchy, two NIC rails, with all three
  transports required and observed. AR records 32 peer, 16 host and 8 network
  directed channel routes; AG/RS also contain all three.
- 1+1 FP32 strict ring eliminates the local stage and uses RDMA only.
- Cross-NUMA 2+2 on physical GPU subset 0/2 uses host plus RDMA.
- 3+1 FP32 network-first hierarchy uses peer, host and RDMA.
- Prepared mixed fabric on 2+2 passes selection, old-handle caching, pool
  revalidation, guards and two lifetimes. Four-GPU mixed CE passes the unified
  runtime's graph/eager and reconstruction tests.

The prepared-selector fixtures explicitly delay native NCCL by 3 ms to force
new dispatch paths. They are correctness tests, not performance gains. The
route restrictions are applied to the new shard planner; the caller/native and
retained implementations keep their existing contracts. Restricted-P2P tests
prove path independence on peer-capable hardware, not a physical GPU failure.

Four-worker mixed CE memcheck also passes without suppressions, including aligned
BF16 input, both transport types and the full oracle. No shared-memory names
remain after teardown. The same three-GPU FP32 partial-mode request of 1,048,572
complete bytes still selects the general bulk ring for AllGather: 116.71 us median
versus 151.61 us paired native NCCL, 23.0% lower latency. These are eighteen
samples per side in the unchanged three-ABBA, two-warmup/three-timed,
maximum-rank host-completion protocol on physical L4 devices 2,1,0. AR and RS
retain NCCL. This is one exact request and variant, not a best-per-size curve.
`mixed-native-3gpu.jsonl` retains every candidate and paired sample.

Single-host 8xL4 and 8xRTX PRO 6000 remain inaccessible and unverified. Mixed-route
performance, calibrated host/CE/network service rates and large-reduction
performance remain acceptance work. High-level distributed owned-graph admission
is now implemented; its separate validation is recorded in
[distributed graphs](shard-distributed-graphs.md).
