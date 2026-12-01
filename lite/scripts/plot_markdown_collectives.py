#!/usr/bin/env python3
"""Redraw the documented collective comparisons from pinned, archived inputs.

No benchmark is run. Current-runtime samples are never combined with history.
All extracted inputs and generated artifacts stay in the output directory.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import subprocess
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

from figure_style import configure, clean_axis


ROOT = Path(__file__).resolve().parents[1]
REVISION = "e9d6f81314e844ec8d102b58795a3ab06b9d4ee9"
OPS = {"ar": "AllReduce", "ag": "AllGather", "rs": "ReduceScatter"}
FULL_NAMES = {"allreduce": "ar", "allgather": "ag", "reducescatter": "rs"}
POWERS = {"latency": range(10, 21), "throughput": range(20, 31)}
COLORS = {"uccl": "#0068B5", "nccl": "#D65A00"}
TESTBEDS = [
    dict(id="8l4", title="8 × L4 · default peer policy", dtype="BF16", ranks=8,
         layout="AR in-place; AG/RS out-of-place", baseline="NCCL (default)",
         scope="Max-rank per-call CUDA events, including host submission and ABI staging.",
         repeats="Two jobs; three repetitions of five warmups and ten timed calls. Median of repetition medians, then job medians.",
         selection="Fixed UCCL library/schedule; no best-of-validation envelope.",
         caveat="Historical controls from separate windows: UCCL uses 8 processes × 1 GPU; NCCL uses 1 process × 8 GPUs."),
    dict(id="8l4-shm", title="8 × L4 · P2P disabled", dtype="BF16", ranks=8,
         layout="AR in-place; AG/RS out-of-place", baseline="NCCL (P2P disabled)",
         scope="Max-rank per-call CUDA events, including host submission and ABI staging.",
         repeats="Two jobs; three repetitions of five warmups and ten timed calls. Median of repetition medians, then job medians.",
         selection="Fixed UCCL library/schedule; no best-of-validation envelope.",
         caveat="UCCL reuses the 8-L4 default-policy measurements: its host-packet transport uses no P2P. NCCL SHM controls are separate; this is not an independent UCCL sweep."),
    dict(id="4l4", title="4 × L4", dtype="FP32", ranks=4,
         layout="UCCL out-of-place; historical NCCL AR in-place, AG/RS out-of-place",
         baseline="NCCL (recorded control)",
         scope="AR: max-rank host enqueue/completion. AG/RS: max-GPU per-call CUDA events, including submission.",
         repeats="Three repetitions × ten calls; AR five warmups, AG/RS twenty warmups.",
         selection="Fixed qualified UCCL library; no best-of-validation envelope.",
         caveat="Preserves the Markdown's historical controls, with separate windows, placement and AR-layout differences; not a new matched experiment."),
    dict(id="pro6000x2", title="2 × RTX PRO 6000", dtype="BF16", ranks=2,
         layout="All operations out-of-place", baseline="NCCL (default P2P)",
         scope="Slowest-rank per-call CUDA events, including host submission gaps.",
         repeats="Forward/reverse sweeps; 100 warmups and five repeats × twenty calls per case. Median of the two run medians.",
         selection="Independent calibration chooses joint routes; every plotted route is peer. No validation-time best-of selection.",
         caveat="Recorded two-GPU PIX configuration; distinct from the eight-GPU PRO 6000 experiment."),
    dict(id="pro6000x8", title="8 × RTX PRO 6000", dtype="FP32", ranks=8,
         layout="AR in-place; AG/RS out-of-place", baseline="NCCL (default)",
         scope="Slowest-rank steady_clock enqueue-through-final-stream-completion batch mean.",
         repeats="Five independent rounds; ten warmups and twenty continuously queued operations per size/job. Median across rounds.",
         selection="UCCL per-size policies frozen before independent validation; not a best-of-validation envelope.",
         caveat="Matched historical C++ harnesses; the optional tuned NCCL series is omitted from this two-series redraw."),
    dict(id="2x4l4", title="2 nodes × 4 L4", dtype="FP32", ranks=8,
         layout="UCCL out-of-place; NCCL layouts follow their recorded controls",
         baseline="NCCL (recorded control)",
         scope="UCCL aligned max-rank per-call mean, including full send retirement. NCCL retains the original panel-specific protocol.",
         repeats="Three repetitions. UCCL warmups/timed calls: AR 20/10, AG 20/30, RS 10/10.",
         selection="Fixed qualified UCCL library; no best-of-validation envelope.",
         caveat="Separate historical windows; UCCL uses 8 processes × 1 GPU. NCCL AG uses 4 × 2 GPUs, AR/RS 8 × 1; the recorded control is not uniformly default NCCL."),
]


class Archive:
    def __init__(self, revision, output):
        self.revision = subprocess.check_output(
            ["git", "rev-parse", "--verify", revision + "^{commit}"],
            cwd=ROOT, text=True).strip()
        self.output = output
        self.sources = {}
        self.checked = []

    def read(self, name):
        if name not in self.sources:
            raw = subprocess.check_output(
                ["git", "show", f"{self.revision}:lite/{name}"], cwd=ROOT)
            target = self.output / "inputs" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            self.sources[name] = hashlib.sha256(raw).hexdigest()
        return (self.output / "inputs" / name).read_text()

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.read(name))))

    def json(self, name):
        return json.loads(self.read(name))

    def verify(self, name, expected):
        self.read(name)
        match = "exact bytes"
        if self.sources[name] != expected:
            raw = (self.output / "inputs" / name).read_bytes()
            lf = raw.replace(b"\r\n", b"\n")
            equivalents = (lf, lf.replace(b"\n", b"\r\n"))
            if not name.endswith(".csv") or not any(
                    hashlib.sha256(data).hexdigest() == expected for data in equivalents):
                raise ValueError(f"Archived provenance checksum mismatch: {name}")
            match = "CSV LF/CRLF line endings only; pinned input bytes preserved"
        self.checked.append(dict(source=name, expected_sha256=expected,
                                 pinned_sha256=self.sources[name], match=match))


def load_points(archive):
    points = []

    def add(testbed, op, panel, series, size, value, source):
        size, value = int(size), float(value)
        if size not in [1 << p for p in POWERS[panel]]:
            return
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid measured point: {source}")
        points.append(dict(testbed=testbed, operation=op, panel=panel,
                           series=series, bytes=size, value=value, source=source))

    def add_us(testbed, op, series, size, us, ranks, source):
        size, us = int(size), float(us)
        if not math.isfinite(us) or us <= 0:
            raise ValueError(f"Invalid measured latency: {source}")
        factor = (2 if op == "ar" else 1) * (ranks - 1) / ranks
        add(testbed, op, "latency", series, size, us, source)
        add(testbed, op, "throughput", series, size, factor * size / (us * 1000), source)

    base = "benchmarks/data/"
    name = base + "nccl_local8_strict_20261119/readme_figure_inputs.csv"
    meta = archive.json(base + "nccl_local8_strict_20261119/readme_figure_provenance.json")
    archive.verify(name, meta["figure_inputs_sha256"])
    for row in archive.csv(name):
        if row["series"] in ("uccl", "prior"):
            add("8l4" if row["testbed"] == "gpu" else "8l4-shm",
                row["operation"], row["panel"],
                "uccl" if row["series"] == "uccl" else "nccl",
                row["bytes"], row["plotted_value"], name)
    archive.read(base + "nccl_local8_strict_20261119/README.md")

    meta = archive.json(base + "nccl_local_strict_4l4_20261119/dropin_readme_provenance.json")
    name = base + "nccl_local_strict_4l4_20261119/comparison.csv"
    archive.verify(name, meta["source_sha256"][name])
    for row in archive.csv(name):
        if row["layout"] == "out":
            add_us("4l4", row["operation"], "uccl", row["bytes"], row["candidate_us"], 4, name)
    for op in OPS:
        name = base + f"small_medium_4l4_20261113/{op}_selected.csv"
        archive.verify(name, meta["source_sha256"][name])
        for row in archive.csv(name):
            add_us("4l4", op, "nccl", row["bytes"], row["nccl_median_us"], 4, name)
    archive.read(base + "small_medium_4l4_20261113/README.md")

    name = base + "pro6000_b0ac7b4a_validation/cases.csv"
    checksums = archive.json(base + "pro6000_b0ac7b4a_validation/checksums.json")
    archive.verify(name, checksums["cases.csv"])
    for row in archive.csv(name):
        if row["backend"] != "joint":
            continue
        if row["forward_route"] != "peer" or row["reverse_route"] != "peer":
            raise ValueError("Unexpected PRO 6000 joint route")
        for series, prefix in (("uccl", ""), ("nccl", "nccl_")):
            us = statistics.median(float(row[prefix + order + "_us"])
                                   for order in ("forward", "reverse"))
            add_us("pro6000x2", FULL_NAMES[row["operation"]], series, row["bytes"], us, 2, name)
    archive.read(base + "pro6000_b0ac7b4a_validation/README.md")

    for full, op in FULL_NAMES.items():
        name = base + f"pro6000_nccl_baselines_cpp_20261116/{full}.csv"
        for row in archive.csv(name):
            for series, prefix in (("uccl", "ours"), ("nccl", "default")):
                measured = [float(row[f"{prefix}_r{i}_us"]) for i in range(5)]
                if not math.isclose(statistics.median(measured),
                                    float(row[prefix + "_median_us"]), rel_tol=1e-10):
                    raise ValueError("PRO 6000 median does not match the five source samples")
                add_us("pro6000x8", op, series, row["bytes"],
                       row[prefix + "_median_us"], 8, name)
    for name in ("README.md", "summary.json", "provenance.json", "platform.json"):
        archive.read(base + "pro6000_nccl_baselines_cpp_20261116/" + name)

    directory = base + "uccl_reference_gap_20261118/reference_protocol/qualified_release/"
    meta = archive.json(directory + "readme_figure_provenance.json")
    for name, digest in meta["sources"].items():
        archive.verify(name, digest)
    name = directory + "paired_comparison.csv"
    for row in archive.csv(name):
        if row["layout"] == "out":
            add_us("2x4l4", row["operation"], "uccl", row["bytes"], row["candidate_us"], 8, name)
    name = base + "nccl_tuned_2x4l4_20261116/figure_inputs.csv"
    for row in archive.csv(name):
        if row["series"] == "prior" and row["operation"] != "allgather":
            op = FULL_NAMES[row["operation"]]
            add("2x4l4", op, "latency", "nccl", row["bytes"], row["median_us"], name)
            add("2x4l4", op, "throughput", "nccl", row["bytes"], row["bus_GBps"], name)
    name = base + "ag_combined_latest_2x4l4_20261117/readme_figure_inputs.csv"
    for row in archive.csv(name):
        if row["series"] == "prior":
            add("2x4l4", "ag", row["panel"], "nccl", row["bytes"], row["value"], name)
    archive.read(directory + "README.md")

    keys = [(p["testbed"], p["operation"], p["panel"], p["series"], p["bytes"])
            for p in points]
    expected = {(t["id"], op, panel, series, 1 << power)
                for t in TESTBEDS for op in OPS for panel, powers in POWERS.items()
                for series in ("uccl", "nccl") for power in powers}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError(f"Duplicate or missing plotted points: {expected - set(keys)}")
    return points


def draw_panel(ax, points, testbed, op, panel):
    clean_axis(ax)
    ax.set_xscale("log", base=2)
    powers = list(POWERS[panel])
    sizes = [1 << p for p in powers]
    ax.set_xlim(sizes[0] / 1.12, sizes[-1] * 1.12)
    ticks = powers[::2]
    ax.set_xticks([1 << p for p in ticks],
                  [f"{1 << (p - 10)}K" if p < 20 else
                   f"{1 << (p - 20)}M" if p < 30 else "1G" for p in ticks])
    values = []
    for series, label, marker, style in (
        ("uccl", "UCCL Lite", "o", "-"),
        ("nccl", testbed["baseline"], "s", (0, (5, 2.5))),
    ):
        data = {p["bytes"]: p["value"] for p in points
                if (p["testbed"], p["operation"], p["panel"], p["series"]) ==
                (testbed["id"], op, panel, series)}
        ys = [data[n] for n in sizes]
        values.extend(ys)
        ax.plot(sizes, ys, color=COLORS[series], label=label, marker=marker,
                linestyle=style, linewidth=2.5, markersize=4.8,
                markeredgecolor="white", markeredgewidth=.55)
    if panel == "latency":
        ax.set_yscale("log")
        low, high = min(values) / 1.3, max(values) * 1.3
        ax.set_ylim(low, high)
        ticks = [m * 10 ** e for e in range(math.floor(math.log10(low)),
                                          math.ceil(math.log10(high)) + 1)
                 for m in (1, 2, 5) if low <= m * 10 ** e <= high]
        if len(ticks) < 2:
            ticks = [min(values), max(values)]
        ax.set_yticks(ticks[::max(1, math.ceil(len(ticks) / 7))])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel("Latency (µs, log scale)")
    else:
        ax.set_ylim(0, max(values) * 1.15)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_ylabel("Bus throughput (GB/s)")
    ax.set_xlabel("Complete tensor bytes per rank (binary units)")


def save(fig, output, stem):
    fig.savefig(output / (stem + ".png"), dpi=180, facecolor="white")
    fig.savefig(output / (stem + ".svg"), metadata={"Date": None}, facecolor="white")
    fig.savefig(output / (stem + ".pdf"),
                metadata={"CreationDate": None, "ModDate": None}, facecolor="white")


def render(points, archive):
    output = archive.output
    configure(black_axes=True)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10,
                         "axes.titlesize": 12, "legend.fontsize": 11})
    with PdfPages(output / "collectives-comparison.pdf",
                  metadata={"Title": "Archived UCCL Lite versus NCCL collectives",
                            "CreationDate": None, "ModDate": None}) as pdf:
        for t in TESTBEDS:
            fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.5))
            fig.subplots_adjust(left=.065, right=.985, bottom=.205, top=.79,
                                hspace=.65, wspace=.25)
            fig.text(.065, .955, f"{t['title']}  |  {t['dtype']}", fontsize=20,
                     fontweight="bold")
            fig.text(.065, .915, "ARCHIVED MEASUREMENTS · UCCL Lite vs. NCCL", color="#607486", fontsize=12)
            for i, panel in enumerate(POWERS):
                for j, op in enumerate(OPS):
                    draw_panel(axes[i, j], points, t, op, panel)
                    axes[i, j].set_title(OPS[op] + (" · 1 KiB–1 MiB · lower is better" if i == 0
                                                   else " · 1 MiB–1 GiB · higher is better"), loc="left", fontsize=10.7)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.06, .89),
                       ncol=2, frameon=False, handlelength=3)
            notes = [t["scope"], t["repeats"],
                     t["layout"] + ". " + t["selection"], t["caveat"]]
            fig.text(.065, .145, "\n".join(textwrap.fill(note, 190) for note in notes),
                     color="#607486", fontsize=8.5, va="top")
            fig.text(.065, .016, "Source: benchmarks/results.md, pinned revision " + archive.revision[:12] +
                     ". Historical results do not validate current source.", fontsize=8.5, color="#607486")
            save(fig, output, t["id"])
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)

    for panel in POWERS:
        fig, axes = plt.subplots(len(TESTBEDS), 3, figsize=(15.4, 21.5))
        fig.subplots_adjust(left=.065, right=.985, bottom=.06, top=.91,
                            hspace=.64, wspace=.25)
        title = "Latency · 1 KiB–1 MiB" if panel == "latency" else "Bus throughput · 1 MiB–1 GiB"
        fig.text(.065, .978, "UCCL Lite vs. NCCL  |  " + title, fontsize=22, fontweight="bold")
        fig.text(.065, .958, "ARCHIVED MEASUREMENTS · log₂ message sizes · " +
                 ("log latency axis, lower is better" if panel == "latency" else "linear throughput axis, higher is better"),
                 fontsize=12, color="#607486")
        for i, t in enumerate(TESTBEDS):
            for j, op in enumerate(OPS):
                draw_panel(axes[i, j], points, t, op, panel)
                axes[i, j].set_title(f"{t['title']} · {t['dtype']}\n{OPS[op]}", loc="left", fontsize=11)
        handles, _ = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, ["UCCL Lite", "NCCL (documented control)"],
                   loc="upper right", bbox_to_anchor=(.99, .955), ncol=2, frameon=False)
        fig.text(.065, .014, "Each row preserves its own protocol and layout; see index.md for repetitions, source hashes and comparison caveats.\n"
                 "8-L4 P2P-disabled UCCL reuses the default-policy UCCL sweep. Historical results do not validate current runtime performance.",
                 fontsize=9, color="#607486")
        save(fig, output, "latency-1KiB-1MiB" if panel == "latency" else "throughput-1MiB-1GiB")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--output", type=Path, default=ROOT / "build/collective-comparison-figures")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = Archive(args.revision, output)
    archive.read("benchmarks/results.md")
    points = load_points(archive)
    render(points, archive)
    with (output / "plotted-values.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    manifest = dict(source_revision=archive.revision, new_gpu_measurements=False,
                    source_report="benchmarks/results.md", sources=archive.sources,
                    checked_against_archived_provenance=archive.checked,
                    plotted_points=len(points), testbeds=TESTBEDS,
                    throughput="Decimal GB/s: N/us/1000 times 2*(ranks-1)/ranks for AR, (ranks-1)/ranks for AG/RS. N=full AR tensor, full AG output, full RS input per rank.",
                    panels="1 KiB–1 MiB latency; 1 MiB–1 GiB bus throughput. 1 MiB appears in both; original panel-specific controls are preserved.",
                    selection="No new point selection, trimming, smoothing or extrapolation. Tuned NCCL curves are omitted; default or explicitly labeled recorded controls are used.",
                    renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    matplotlib_version=matplotlib.__version__)
    manifest["figures"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(output.iterdir()) if p.suffix in (".png", ".svg", ".pdf")}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    lines = ["# UCCL Lite versus NCCL: archived collective figures", "",
             "Redrawn from the existing Markdown's pinned inputs. **No new GPU measurements; these do not validate current source.**", "",
             "[Latency overview](latency-1KiB-1MiB.png) · [Throughput overview](throughput-1MiB-1GiB.png) · [Six-page PDF](collectives-comparison.pdf)", "",
             "All figures are also available as SVG and individual PDFs. Units are KiB/MiB/GiB; throughput is bus-normalized decimal GB/s. Latency uses a log y-axis to retain every measured spike without clipping.", "",
             manifest["throughput"], "", manifest["selection"], "",
             f"Source revision: `{archive.revision}`. [Plotted values](plotted-values.csv) · [Source hashes and metadata](manifest.json).", ""]
    for t in TESTBEDS:
        lines += [f"## {t['title']} — {t['dtype']}", "", f"![{t['title']}]({t['id']}.png)", "",
                  f"[SVG]({t['id']}.svg) · [PDF]({t['id']}.pdf)", "", t["layout"] + ".", "",
                  t["scope"] + " " + t["repeats"], "", t["selection"], "", t["caveat"], ""]
    (output / "index.md").write_text("\n".join(lines))
    print(f"Validated {len(points)} plotted points across {len(TESTBEDS)} testbeds; figures: {output}")


if __name__ == "__main__":
    main()
