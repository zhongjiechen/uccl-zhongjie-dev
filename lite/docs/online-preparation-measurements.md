# Online preparation measurements

The current explicit public API removes live autotuning from default prepare. Local startup is comparable to native NCCL for the measured requests; the distributed hierarchy still has a material first-use gap. This is not a claim that every topology has reached NCCL startup parity.

## Measurement scope

- Hardware: NVIDIA L4, four GPUs per host, two NUMA nodes; Xeon Silver 4410Y. Local host is `mibura-sky-test-02`; the distributed run adds `mibura-sky-test-01`. Per-host device order is reversed.
- CUDA 12.9.86, driver 595.58.03, native NCCL 2.28.7. FP32 SUM AllReduce, eager, out-of-place, 256-byte alignment; size is the complete tensor per rank.
- Each arm receives a fresh native communicator. Reported startup is the maximum-rank host interval from native communicator initialization through the first completed collective. Runtime startup includes native initialization, attach, prepare and public enqueue/synchronize. ID generation/distribution and CUDA context/oracle setup are outside the timer.
- One priming pair is retained as `warmup=true` and excluded. Then AB/BA ordering alternates for seven local or five distributed lifetimes per arm. Full input/output/guard checking follows every first collective, outside its timer. Values below are medians, not best samples.
- Offline calibration is separate and its full raw reports are retained. The 1-KiB/1-MiB local and 32-MiB distributed records use the full default portfolio. The larger local records use the explicitly restricted peer-packet family. No startup or holdout winner envelope is selected; each point reuses one fixed decision.
- The original numerical oracle and timing admission rule are unchanged. A calibration outlier can retain NCCL even when a candidate median is lower; the fallback points below are not counted as accelerated wins.

## Results

| Topology | Size | Online backend | NCCL startup (ms) | UCCL startup (ms) | First prepare (ms) | Repeated prepare (ms) | New-size prepare (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 L4 | 1 KiB | NCCL fallback | 54.452 | 62.041 | 7.935 | 0.351 | 0.358 |
| 4 L4 | 1 MiB | peer-packet | 61.561 | 54.742 | 27.311 | 0.409 | 0.453 |
| 4 L4 | 32 MiB | NCCL fallback | 54.996 | 61.392 | 7.348 | 0.305 | 0.331 |
| 4 L4 | 512 MiB | peer-packet | 96.752 | 86.832 | 25.501 | 0.291 | 0.318 |
| 4 L4 | 1 GiB | peer-packet | 145.299 | 130.020 | 26.838 | 0.265 | 0.315 |
| 2 x 4 L4 | 32 MiB | network-hierarchy | 89.448 | 127.232 | 85.600 | 1.540 | 1.798 |

The measured distributed startup remains 42.2% slower than NCCL. Its repeated prepare is 1.540 ms, but transport/resource initialization still dominates first use. Strict end-to-end startup parity is therefore unfinished for this case.

New-size prepare uses a half-sized request in the same session; it is a separate exact key and may fall back. The initial operation has already completed and passed its oracle before these prepare-only timings. Phase medians do not necessarily sum to the total median.

Before the change, the four-L4 1-MiB native-only path measured 47.423 ms for first prepare and 41.579 ms for repeated prepare. That earlier five-lifetime diagnostic did not use the final priming protocol; it documents the repeated discovery overhead, not a fully paired startup speedup.

## Validation and limitations

- Four-GPU public API checks cover AR/AG/RS, mixed aliases, guards, graph/eager ordering, rejection recovery, FP16 native fallback and two lifetimes.
- Actual offline-evidence restoration is checked for FP32/BF16, 257-element tails, mixed aliases, owned local graphs, new sessions, stale baseline/size misses and peer-packet operation-set growth. Artificial baseline delay in this fixture is for branch coverage only and supplies no performance claim.
- Scoped peer-packet checks cover AR/AG/RS through 1 GiB and both sides of the 32-MiB event and 128-MiB readiness boundaries. Mapping checks include cross-stream chains and repeated lifetimes.
- Two four-GPU hosts pass public API correctness, FP32/BF16 accelerated evidence restoration, and AR/AG/RS transport checks at 512/768 KiB, the hybrid threshold/tail, and 8/32/64 MiB with mixed aliases.
- CPU record checks, router policy (35 checks), dispatcher (74 checks), CUDA dispatcher checks, device-property equivalence and the historical C++ client pass. The interposing ABI passes both native fallback and forced-admission eager checks with the new control ID; the latter uses the existing 20-ms test-only native shim and supplies no performance claim.
- Distributed online records currently cover standalone eager decisions; unqualified graph/pool combinations retain NCCL. The interposing ABI has additional qualification and is not included in the startup comparison.
- Offline calibration can still be expensive. In this campaign, full distributed calibration took roughly 110 seconds. A missing matching record does not trigger it automatically.

## Retained negative/diagnostic evidence

- The earlier 512-MiB CPU-planning timeout and its stacks remain in the [timeout report](current-runtime-timeout-diagnosis.md). Offline planning now reports progress without extending the control-operation timeout.
- An intermediate repeated-session run failed with an MSCCL++ bootstrap length error (64 bytes received, 28 expected). The single-host packet executor now reuses framed control instead of creating that extra bootstrap/communicator. The failed run remains under `final-local/`.
- IPC event creation/import was not the main large-arena bottleneck. A standalone 1-GiB diagnostic found the original allocation extent required about 125 ms of IPC imports; rounding its length to 2 MiB reduced that to about 12 ms. A VMM alternative was slower than the rounded legacy allocation and was not integrated.
- Reducing the hierarchy generic scratch passed correctness but did not show a reliable startup gain. That layout experiment was reverted; its measurements remain in `release-network-v4/`.

## Artifacts

All local artifacts are under `build/prepare-latency-20261202/`. Headline rows come from `validated-local/` and `release-network-v6/`; intermediate cohorts are separate and are not merged. `summary.csv`, `summary.json` and `final-provenance.json` retain the table, exact binary hashes and source-file hashes. Calibration JSONL files retain all candidate samples, including failures to qualify. See [online preparation](online-preparation.md) for reproduction and API policy.
