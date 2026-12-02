# Current runtime: fresh public-API measurements

The subsequent [online preparation change](online-preparation.md) separates
explicit calibration from default prepare. Its startup measurements belong to
`build/prepare-latency-20261202/` and are not merged into the campaigns below.

The first campaign measures runtime commit
`a6c5c5d0d2cf3589dd924c6a40795d8aeaedb173`. It does not use archived figure
inputs or substitute prepare-time candidate samples for application-call timing.
Its 93 completed points are preserved under `build/current-runtime-20261201/fresh/`.
The 2x4-L4 32-MiB AR request stalled during prepare and supplied no runtime
holdout samples. It is not a completed result.

An isolated diagnostic found every rank in the bootstrap ring's blocking send
inside `PlannedDistributedCollectives::strings`. Large serialized plans exceeded
socket buffering: the underlying allGather sends before receiving. The fix
gathers only the lengths, then broadcasts each exact string through the
receive-before-forward path. It preserves byte-for-byte plan agreement, does
not replace it with a hash, and changes no kernel, numerical oracle or timing
gate. An eight-rank test passes unequal/empty strings, embedded NULs, 32-MiB
payloads, invalid-extent rejection and recovery. The 4+4 BF16 hierarchy full
oracle/alias/tail/graph/eager/two-lifetime suite also passes.

Measurements after that fix use a separate run directory and new source/binary
identity. The original 93 points and the diagnostic are not merged into the
fixed-version curve. The runtime's default LL16 pull trials also incur large
prepare costs; those costs are reported rather than silently pruning candidates.

The follow-up campaign stopped with 114 complete points through 256 MiB.
Its local 512-MiB AR prepare timeout was independently reproduced: rank zero's
shard catalogue compilation and estimation exceeds the 120-second control
broadcast deadline. See the [diagnosis](current-runtime-timeout-diagnosis.md)
for stacks and a separate 216.5-second catalogue profile. That profile is
diagnostic evidence, not a collective performance result. No repair or resumed
sweep is included in that investigation.

The two available configurations are one host with four L4s and two hosts with
four L4s each (`mibura-sky-test-02` and `mibura-sky-test-01`, SSH alias `l40`).
One MPI process owns one GPU; local device order is reversed. GPU identities,
driver versions and local/remote library hashes are recorded alongside the
campaign. CUDA is 12.9.86 and native NCCL is 2.28.7. Single-host 8xL4 and 8xRTX
PRO 6000 hardware are unavailable; no historical numbers fill those platforms.

## Protocol

- FP32, SUM reductions, reassociation explicitly permitted; eager public API,
  out-of-place, 256-byte alignment. No artificial native delay or profiler.
- All 21 powers of two from 1 KiB to 1 GiB, for AR/AG/RS on both configurations:
  126 workload points. Size means the complete AR tensor, complete AG output or
  complete RS input per rank. Each point has a fresh MPI job, communicator and
  runtime session; runtime capacity equals that point's complete size.
- Allocate identical guarded application buffers and first measure native NCCL
  without any runtime resources. Call the runtime's default prepare once, which
  performs its existing candidate qualification. Freeze that choice for the
  holdout measurements of `ucclLiteEnqueue` plus `ucclLiteSynchronize`. Detach
  and free all runtime resources before measuring native NCCL again.
- Timing is maximum-rank `steady_clock` enqueue-through-completion. Native
  control calls NCCL directly, followed by stream completion. Input generation,
  MPI rendezvous, checking, prepare and teardown are outside the timer.
- The block order is **A³ B⁶ A³**: native-before, runtime, native-after. Each
  block has two warmups and three timed calls; each backend therefore has 18
  holdout samples. This is one bracketed campaign, not three ABBA prepare cycles.
  Every warmup and timed call uses the unchanged complete-input/output/guard
  oracle from `src/runtime/qualification.cuh`.
- A runtime decision to use native NCCL is labeled **NCCL fallback**. Its API
  and dispatch overhead is measured independently; the runtime curve is never
  forced equal to the control curve. No minimum over holdout candidates is
  selected. All raw samples, including spikes and slower results, are retained.
- Cooperative evaluation locks are held on both participating hosts. GPU
  processes are checked before each job. Jobs and all GPU measurements run
  sequentially; no compilation overlaps the campaign.

Latency panels cover 1 KiB–1 MiB. Bus-throughput panels cover 1 MiB–1 GiB and
use decimal GB/s: `bytes / microseconds / 1000`, multiplied by
`2*(ranks-1)/ranks` for AR or `(ranks-1)/ranks` for AG/RS. Each size's actual
selected backend is retained in the tables and CSV.

## Reproduce

Build using the repository Makefile and the matching CUDA/NCCL/MSCCL++/MPI
toolchain:

```sh
make -j2 current-runtime-bench \
  MSCCLPP_IB_BUILD=/home/zhongjie/third_party/mscclpp/build-ib-pcieccl \
  MPICXX=/usr/mpi/gcc/openmpi-4.1.7rc1/bin/mpicxx
```

The second host must have the same executable and prepared runtime libraries
at the same absolute paths. The current runner records the benchmark, runtime,
native library and unchanged oracle hashes, refuses incompatible resume, and
preserves failed/incomplete jobs for investigation.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 scripts/run_current_runtime_sweep.py \
  --output build/current-runtime-new
PYTHONDONTWRITEBYTECODE=1 python3 scripts/plot_current_runtime.py \
  --input build/current-runtime-new
```

The plotting command requires the complete grid by default. It verifies plotted
medians and bandwidth against the raw holdout samples. `--allow-partial` labels
an incomplete report and leaves missing cells empty; it never extrapolates or
imports archived data. Generated tables, CSV, PNG/SVG/PDF and provenance remain
under `build/`.
