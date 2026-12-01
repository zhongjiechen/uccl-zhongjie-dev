#!/usr/bin/env python3
"""Tables and figures from complete current-runtime public-API measurements."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import ScalarFormatter

from figure_style import configure, clean_axis

OPS = {"ar": "AllReduce", "ag": "AllGather", "rs": "ReduceScatter"}
TOPOLOGIES = {"4l4": "4 × L4", "2x4l4": "2 nodes × 4 L4"}
CODES = {"NCCL fallback": "N", "Peer": "P", "Host": "H", "PeerPacket": "PP",
         "NetworkHierarchy": "NH", "PeerTree": "PT", "DirectExchange": "DE",
         "PlannedPeer": "SP", "PlannedDistributed": "SD"}


def size(n):
    return f"{n // (1 << 30)} GiB" if n >= 1 << 30 else \
        f"{n // (1 << 20)} MiB" if n >= 1 << 20 else f"{n // 1024} KiB"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args()
    root = args.input.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if not manifest.get("no_historical_samples"):
        raise ValueError("Requires a fresh measurement manifest")
    rows = list(csv.DictReader((root / "summary.csv").open()))
    data = {}
    for r in rows:
        key = r["topology"], r["operation"], int(r["bytes"])
        if key in data:
            raise ValueError("Duplicate workload")
        raw = json.loads((root / r["source"]).read_text())
        if raw.get("status") != "complete" or raw.get("measurement") != "current-runtime-public-enqueue":
            raise ValueError("Not a complete public-runtime measurement")
        for field in ["native_samples", "runtime_samples"]:
            if len(raw[field]) != 18:
                raise ValueError("Missing holdout samples")
        if raw["dtype"] != "fp32" or raw["mode"] != "eager":
            raise ValueError("Unexpected measurement protocol")
        factor = (2 if raw["operation"] == "ar" else 1) * (raw["ranks"] - 1) / raw["ranks"]
        for prefix, samples in [("runtime", "runtime_samples"), ("nccl", "native_samples")]:
            median = statistics.median(v["us"] for v in raw[samples])
            if not math.isclose(float(r[prefix + "_us"]), median, rel_tol=1e-12):
                raise ValueError("Summary latency differs from raw holdout samples")
            if not math.isclose(float(r[prefix + "_bus_GBps"]),
                                factor * raw["bytes"] / (median * 1000), rel_tol=1e-12):
                raise ValueError("Incorrect bus-throughput conversion")
        data[key] = r
    expected = {(t, op, 1 << power) for t in TOPOLOGIES for op in OPS for power in range(10, 31)}
    missing = expected - data.keys()
    if missing and not args.allow_partial:
        raise ValueError(f"Incomplete campaign: {len(missing)} points missing")
    out = root / "figures"
    out.mkdir(exist_ok=True)
    configure(black_axes=True)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10})
    with PdfPages(out / "current-runtime-comparison.pdf") as pdf:
        for topology, title in TOPOLOGIES.items():
            fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.0))
            fig.subplots_adjust(left=.075, right=.985, bottom=.15, top=.80,
                                hspace=.65, wspace=.28)
            fig.text(.075, .955, f"Current UCCL Lite runtime vs. NCCL | {title}",
                     fontsize=19, fontweight="bold")
            fig.text(.075, .915, f"FP32 · eager · out-of-place · revision {manifest['runtime_commit'][:12]}"
                     + (" · PARTIAL" if missing else ""), color="#607486", fontsize=12)
            for i, powers in enumerate([range(10, 21), range(20, 31)]):
                for j, op in enumerate(OPS):
                    ax = axes[i, j]
                    clean_axis(ax)
                    ax.set_xscale("log", base=2)
                    if not i:
                        ax.set_yscale("log")
                        ax.yaxis.set_major_formatter(ScalarFormatter())
                    selected = [data[topology, op, 1 << q] for q in powers
                                if (topology, op, 1 << q) in data]
                    xs = [int(r["bytes"]) for r in selected]
                    for backend, label, color, marker in [
                        ("runtime", "UCCL Lite runtime", "#0068B5", "o"),
                        ("nccl", "Native NCCL", "#D65A00", "s")]:
                        suffix = "us" if not i else "bus_GBps"
                        ys = [float(r[backend + "_" + suffix]) for r in selected]
                        ax.plot(xs, ys, color=color, marker=marker, markersize=4.5,
                                linewidth=2.3, linestyle="-" if backend == "runtime" else "--",
                                label=label)
                    fallback = [r for r in selected if r["backend"] == "NCCL fallback"]
                    ax.scatter([int(r["bytes"]) for r in fallback],
                               [float(r["runtime_us" if not i else "runtime_bus_GBps"]) for r in fallback],
                               s=58, marker="o", facecolors="none", edgecolors="#B84545",
                               linewidths=1.3, zorder=5, label="Runtime selected NCCL fallback")
                    ticks = list(powers)[::2]
                    ax.set_xticks([1 << q for q in ticks], [size(1 << q) for q in ticks])
                    ax.set_xlim((1 << powers.start) / 1.2, (1 << (powers.stop-1)) * 1.2)
                    ax.set_title(OPS[op], loc="left")
                    ax.set_xlabel("Complete tensor bytes per rank")
                    ax.set_ylabel("Latency (µs, log scale)" if not i else "Bus throughput (GB/s)")
                    if i:
                        ax.set_ylim(bottom=0)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.07,.885),
                       ncol=3, frameon=False, fontsize=11)
            fig.text(.075, .075,
                     "Max-rank host enqueue → completion; 18 holdout samples per side, 2 warmups + 3 timed calls/block.\n"
                     "Native brackets are measured before runtime attach and after detach; prepare/selection is excluded from holdout.\n"
                     "Runtime uses its default prepare decision for each exact request. NCCL fallback overhead is measured, not inferred.",
                     fontsize=9, color="#607486", va="top")
            for ext in ["png", "svg", "pdf"]:
                fig.savefig(out / f"{topology}.{ext}", dpi=180, facecolor="white")
            pdf.savefig(fig)
            plt.close(fig)
    lines = ["# 当前 runtime：新测量结果", "",
             f"Runtime commit: `{manifest['runtime_commit']}`。全部来自本次运行，无历史样本。", "",
             "FP32，允许重结合，eager，out-of-place，256-byte 对齐；每个请求独立进程/session，容量等于该完整张量大小。", "",
             "每格为 **UCCL Lite runtime / 原生 NCCL [所选后端]**。两个值均为实际公开 API 调用的独立计时结果；回退到 NCCL 也包含 runtime 开销。", "",
             "计时为最慢 rank 的主机 enqueue 到完成，prepare 不计时。顺序 A³B⁶A³：A 为无候选资源的 NCCL，B 为 prepare 后冻结选择的 runtime。每块 2 次 warmup、3 次计时，每侧共 18 个样本。每次调用检查完整输入、输出与 guard。", "",
             "大小为 AR 完整张量、AG 完整输出、RS 完整输入；bus GB/s = bytes / us / 1000 × (2×(ranks−1)/ranks 对 AR，(ranks−1)/ranks 对 AG/RS)。", "",
             "后端代码：" + "; ".join(code + "=" + name for name, code in CODES.items()), "",
             f"完成测点：{len(data)}/126。" + (" **部分结果，缺失点未推测。**" if missing else ""), ""]
    for topology, title in TOPOLOGIES.items():
        lines += ["## " + title, "", f"![{title}](figures/{topology}.png)", ""]
        for label, powers, suffix in [("延迟（µs）", range(10,21), "us"),
                                       ("总线吞吐量（GB/s）", range(20,31), "bus_GBps")]:
            lines += ["### " + label, "", "| 大小 | AllReduce | AllGather | ReduceScatter |",
                      "|---|---:|---:|---:|"]
            for q in powers:
                cells = []
                for op in OPS:
                    r = data.get((topology, op, 1 << q))
                    cells.append("—" if r is None else
                                 f"{float(r['runtime_'+suffix]):.2f} / {float(r['nccl_'+suffix]):.2f} [{CODES[r['backend']]}]")
                lines.append("| " + size(1 << q) + " | " + " | ".join(cells) + " |")
            lines += [""]
        lines += ["### Prepare 耗时（秒，不计入上面的调用延迟）", "",
                  "| 大小 | AllReduce | AllGather | ReduceScatter |",
                  "|---|---:|---:|---:|"]
        for q in range(10, 31):
            cells = []
            for op in OPS:
                r = data.get((topology, op, 1 << q))
                cells.append("—" if r is None else f"{float(r['prepare_seconds']):.2f}")
            lines.append("| " + size(1 << q) + " | " + " | ".join(cells) + " |")
        lines += [""]
    lines += ["## 原始记录", "", "[完整 CSV](summary.csv) · [环境与二进制散列](manifest.json)。每个测点的 JSON 保存 36 个原始 holdout 样本和 prepare 的所有候选证据。", "",
              "单机 8×L4 与 8×RTX PRO 6000 不可访问，本次没有用历史值填充这些平台。", ""]
    (root / "tables.md").write_text("\n".join(lines))
    sources = {r["source"]: hashlib.sha256((root/r["source"]).read_bytes()).hexdigest()
               for r in rows}
    (root / "figure-provenance.json").write_text(json.dumps(dict(
        raw_sources=sources, points=len(data), missing=[list(x) for x in sorted(missing)],
        renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        no_historical_samples=True, no_best_of_holdout=True), indent=2) + "\n")
    print(root / "tables.md")


if __name__ == "__main__":
    main()
