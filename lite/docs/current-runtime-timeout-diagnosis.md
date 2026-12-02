# Local 512 MiB prepare timeout diagnosis

On 2026-12-01, the 4-L4 FP32 all-reduce timeout was reproduced with the
unchanged runtime at `ef487fd2c7c9ced5af7075bdf50537463cec16dd`.
Rank 0 spends longer than the control channel's 120-second deadline compiling
and estimating the shard catalogue. Ranks 1–3 wait for its first catalogue
broadcast and time out, before runtime holdout samples are collected.

This is separate from the earlier distributed metadata allGather deadlock,
which that revision fixed. No runtime source, timeout, numerical oracle,
candidate policy or benchmark timing was changed for this investigation.
The full measurement sweep remains stopped.

## Reproduction and stacks

- Host: `mibura-sky-test-02`, 4 NVIDIA L4 GPUs, two NUMA nodes,
  Intel Xeon Silver 4410Y. Rank-to-device order: `3,2,1,0`.
- CUDA 12.9.86; native baseline NCCL 2.28.7.
- Workload: 536870912 bytes, FP32 SUM all-reduce, reassociation permitted,
  eager public API, out-of-place, 256-byte alignment, exact-size capacity.
- One targeted four-rank reproduction. Each process ran under parent GDB;
  stacks were sampled 90 and 110 seconds after entering `qualifyShards`.
  The debugger stopped at `HostControl::fail` to record the original error,
  then terminated the diagnostic processes. Subsequent MPI teardown errors
  are consequences of this diagnostic termination.
- Native-before completed 9 timed samples with the existing full oracle.
  Runtime holdout samples: 0; selected backend: unset. These diagnostic
  timings are not performance-curve inputs or a best-per-size envelope.

| Observation | Evidence |
| --- | --- |
| Rank 0 at phase +90.009 s | `qualifyShards -> chooseShardPlan -> choosePlan -> estimateTaskGraph`, allocating task-ID set entries |
| Rank 0 at phase +110.004 s | `qualifyShards -> compilePeerShardPlan -> Compiler::compile -> validateShardPlan` |
| Ranks 1–3 at +90 and +110 s | `qualifyShards -> HostControl::broadcast -> transfer -> poll` |
| Rank 1 failure | `timed out` at phase +120.013874 s |
| Rank 2 failure | `timed out` at phase +120.013360 s |
| Rank 3 failure | `timed out` at phase +120.013538 s |

The non-root return address is runtime offset `0x1d7947`, immediately after
the broadcast of `valid`, before broadcasting the configuration count.
The relevant source is
[`PreparedLocalRuntime::Impl::qualifyShards`](../src/runtime/prepared_local.cu).
Its rank-zero-only loop compiles the entire catalogue, deduplicates completed
plans, estimates the remaining plans and ranks them before broadcasting.
`maxCandidates=24` applies to the later trial selection, not this loop.
`consensus` constructs the control object with `timeoutMs=120000`.

## Independent catalogue profile

A separate diagnostic executable linked the same unchanged runtime library
and called its exported catalogue, compiler and selection functions without
GDB. It discovered the same device order and freshly calibrated resources
with the same `probeGpuResources` defaults. After that calibration, it ran the
rank-zero compilation/deduplication/estimation loop once for 512 MiB.
It did not run candidate collectives or change runtime policy.

Timing uses host `steady_clock` wall time. Compilation includes the compiler's
internal validation. Selection includes the exact `{plan}` argument copy,
`chooseShardPlan` validation, model construction and estimation. The loop
also incurs destruction, identity insertion and diagnostic CSV overhead.
These are one-run diagnostic measurements, not collective latency results.

| Protocol | Configurations compiled | Compile/validate (s) | Selection/model (s) | Duplicates found after compilation |
| --- | ---: | ---: | ---: | ---: |
| LoadStore | 288 | 4.903 | 8.147 | 72 |
| Packet | 288 | 5.583 | 9.319 | 72 |
| BulkCopy / copy engine | 432 | 59.682 | 110.892 | 108 |
| Total | 1008 | 70.168 | 128.357 | 252 |

The complete loop took **216.488 seconds**, excluding resource calibration.
It produced 756 unique eligible plans; none failed compilation. The first
completed configuration beyond 120 seconds was index 602, out of 1008.
Both 256 MiB and 512 MiB enumerate 1008 configurations; only 512 MiB received
this independent full-loop profile.

The copy-engine catalogue retains fixed 64 KiB and 256 KiB chunk options as
the tensor grows. At 512 MiB, the 144 configurations using 64 KiB chunks each
expand to 139268–164032 tasks. Those configurations alone consumed 45.569 s
in compilation and 84.179 s in selection/model processing. The task estimator
has a 65536-task limit, but full compilation, validation and model copies
occur before that limit is checked. An unavailable estimate also does not
make an otherwise executable candidate ineligible.

The large CPU workload and late candidate budget explain the timeout.
The sampled stacks do not indicate a stuck GPU collective, and the failure
is not a reported numerical mismatch. Slow LL16 qualification can increase
total prepare duration separately; the reproduced failure precedes those
shard trials.

## Repair direction

Reduce the work before the first broadcast: avoid compiling semantically
duplicate variants, reuse validated structure where equivalence is proven,
and avoid materializing/copying oversized graphs merely to obtain an
unavailable estimate. The prepare protocol also needs bounded progress
coordination across ranks so valid CPU planning cannot silently exhaust a
control-operation deadline. Preserve final executable-plan validation and
the existing numerical and timing admission gates.

Increasing the timeout alone would leave the 216-second planning cost and
larger-size scaling unresolved. No repair is included in this diagnosis;
512 MiB and 1 GiB prepare should be checked after a repair before resuming
the full measurement sweep.

## Local artifacts

All raw artifacts are under `build/timeout512-diagnosis/`:

- `rank0.log` through `rank3.log`: sampled stacks and exact failure times.
- `repro.gdb`, `run-rank.sh`, `launcher.log`, `repro.json`: reproduction.
- `catalogue_probe.cc`, `Makefile`: standalone profile source and build rule.
- `catalogue.csv`, `catalogue.log`, `catalogue-summary.json`: all 1008 rows
  and aggregate measurements; `probe-hardware.profile`: fresh calibration.
- `provenance.json`: workload, revision and binary hashes.

Build the diagnostic with
`make -f build/timeout512-diagnosis/Makefile timeout-catalogue-probe`.
It links the existing runtime binary without rebuilding it.

Runtime SHA-256:
`8c76bb136664d1e3ee4ef0b87872b189c7c610f7398cd085ed816ce3ec27d98d`.
Benchmark SHA-256:
`31fb1747d9a75492b21f6aaeeea28827df345d4301fc1293b9964b1518ae1bcc`.
