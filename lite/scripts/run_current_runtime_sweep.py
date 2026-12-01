#!/usr/bin/env python3
"""Fresh 4-L4 / 2x4-L4 public-runtime measurements; never read historical data."""

import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
MPI = "/usr/mpi/gcc/openmpi-4.1.7rc1/bin/mpirun"
NCCL = "/home/zhongjie/third_party/nccl/build/lib/libnccl.so.2"
BINARY = ROOT / "build/uccl_lite_current_runtime_bench"
BACKENDS = {0: "NCCL fallback", 1: "Peer", 2: "Host", 3: "PeerPacket",
            4: "NetworkHierarchy", 5: "PeerTree", 6: "DirectExchange",
            7: "PlannedPeer", 8: "PlannedDistributed"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def processes(remote=False):
    command = ["nvidia-smi", "--query-compute-apps=pid,process_name",
               "--format=csv,noheader,nounits"]
    if remote:
        command = ["ssh", "l40"] + command
    result = subprocess.run(command, capture_output=True, text=True, timeout=15,
                            check=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def save_summary(output):
    rows = []
    for path in sorted(output.glob("*-*.json")):
        try:
            x = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        if not isinstance(x, dict) or x.get("status") != "complete":
            continue
        a = [v["us"] for v in x["native_samples"]]
        b = [v["us"] for v in x["runtime_samples"]]
        if len(a) != 18 or len(b) != 18:
            raise RuntimeError(f"Incomplete measured samples: {path}")
        factor = (2 if x["operation"] == "ar" else 1) * (x["ranks"] - 1) / x["ranks"]
        am, bm = statistics.median(a), statistics.median(b)
        backend = x["selection"]["backend"]
        rows.append(dict(topology=path.name.split("-")[0], operation=x["operation"],
                         bytes=x["bytes"], dtype=x["dtype"], mode=x["mode"],
                         backend=BACKENDS[backend], runtime_us=bm, nccl_us=am,
                         runtime_min_us=min(b), runtime_max_us=max(b),
                         nccl_min_us=min(a), nccl_max_us=max(a),
                         runtime_bus_GBps=factor*x["bytes"]/(bm*1000),
                         nccl_bus_GBps=factor*x["bytes"]/(am*1000),
                         speedup=am/bm, prepare_seconds=x["prepare_seconds"],
                         samples_per_side=18, source=path.name))
    rows.sort(key=lambda r: (r["topology"], r["bytes"], r["operation"]))
    if rows:
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-power", type=int, default=10)
    parser.add_argument("--maximum-power", type=int, default=30)
    parser.add_argument("--topology", choices=["both", "4l4", "2x4l4"], default="both")
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if not 10 <= args.minimum_power <= args.maximum_power <= 30:
        parser.error("Expected powers within 10..30")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = [BINARY, ROOT / "build/runtime/libuccl_lite_prepared.so",
             ROOT / "build/integration/libuccl_lite_nccl_prepared.so", Path(NCCL),
             ROOT / "benchmarks/collectives/current_runtime_bench.cu",
             ROOT / "src/runtime/qualification.cuh"]
    hashes = {str(p): sha(p) for p in paths}
    metadata = dict(runtime_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                      cwd=ROOT, text=True).strip(), started_utc=datetime.datetime.now(
                          datetime.timezone.utc).isoformat(), artifacts=hashes,
                    protocol="FP32, reassociation allowed, eager, out-of-place, 256-byte alignment; exact-size capacity; fresh MPI job/session per point; public enqueue+completion holdout; isolated native brackets",
                    pattern="A^3 B^6 A^3 blocks; 2 warmups + 3 timed calls/block; 18 timed samples/backend; one default runtime prepare outside holdout",
                    no_historical_samples=True, no_per_size_holdout_minimum=True,
                    topology="4 L4 local; 2 hosts x 4 L4; reverse local device order",
                    environment={k: v for k, v in os.environ.items()
                                 if k.startswith(("NCCL_", "MSCCLPP_", "UCCL_LITE_"))
                                 or k in ("CUDA_VISIBLE_DEVICES", "LD_PRELOAD")})
    manifest = output / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["artifacts"] != hashes:
            raise RuntimeError("Cannot resume with different runtime/benchmark artifacts")
    else:
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    if os.environ.get("LD_PRELOAD"):
        raise RuntimeError("Remove LD_PRELOAD before measuring the native control")
    common = ["--bind-to", "none", "--mca", "pml", "ob1", "--mca", "btl",
              "self,vader,tcp", "--mca", "btl_tcp_if_include", "10.10.55.0/24",
              "-x", "MSCCLPP_SOCKET_IFNAME=ibp55s0f0", "-x",
              "MSCCLPP_HCA_DEVICES=mlx5_0,mlx5_1", "-x", "MSCCLPP_IBV_MODE=host-no-atomic"]
    topologies = ["4l4", "2x4l4"] if args.topology == "both" else [args.topology]
    for power in range(args.minimum_power, args.maximum_power + 1):
        for topology in topologies:
            for operation in ("ar", "ag", "rs"):
                name = f"{topology}-{operation}-{1 << power}"
                result = output / (name + ".json")
                if result.exists():
                    try:
                        if json.loads(result.read_text()).get("status") == "complete":
                            continue
                    except ValueError:
                        pass
                    raise RuntimeError(f"Preserved incomplete run needs investigation: {result}")
                for remote in (False, True):
                    if processes(remote):
                        raise RuntimeError("GPU host is busy; no benchmark was started")
                for p in paths:
                    if sha(p) != hashes[str(p)]:
                        raise RuntimeError("Measured artifact changed during sweep")
                command = [MPI, "--host", "localhost:4,l40:4" if topology == "2x4l4"
                           else "localhost:4", "-np", "8" if topology == "2x4l4" else "4",
                           "--map-by", "ppr:4:node"] + common + [str(BINARY), NCCL, "fp32",
                            "partial", str(1 << power), operation, str(result)]
                print("START " + name, flush=True)
                started = time.monotonic()
                with (output / (name + ".log")).open("w") as log:
                    log.write("COMMAND " + json.dumps(command) + "\n")
                    log.flush()
                    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                             cwd=ROOT, start_new_session=True)
                    try:
                        status = child.wait(timeout=args.timeout)
                    except BaseException:
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
                        raise
                if status:
                    raise RuntimeError(f"Benchmark failed ({status}): {name}; logs preserved")
                current = next(r for r in save_summary(output) if r["source"] == result.name)
                print("END " + name + " " + json.dumps(current) +
                      f" elapsed_seconds={time.monotonic()-started:.1f}", flush=True)
    print("COMPLETE " + str(output), flush=True)


if __name__ == "__main__":
    main()
