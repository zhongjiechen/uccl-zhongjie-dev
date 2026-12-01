#!/usr/bin/env python3
"""Read FlashInfer's group-1 traces from local/distributed diagnostic builds.

Durations are per-GPU globaltimer nanoseconds. Different GPUs' origins are
not assumed synchronized. Instrumented timings cannot qualify a candidate.
"""
import argparse
import collections
import json
import pathlib
import struct

NAMES = ["load", "add_input", "store", "send_credit", "send_copy", "send_fence",
         "receive_ready", "receive_copy_reduce", "receive_ack",
         "network_send_credit", "network_receive_ready", "network_send_copy",
         "network_receive_copy_reduce", "network_send_fence", "network_receive_ack"]


def read(path):
    raw = path.read_bytes()
    if len(raw) % 8 or len(raw) < 8:
        raise ValueError(f"invalid trace extent: {path}")
    entries = struct.unpack(f"<{len(raw) // 8}Q", raw)
    blocks, groups = entries[0] & 0xFFFFFFFF, entries[0] >> 32
    if not 0 < blocks <= 4096 or groups != 1:
        raise ValueError(f"unsupported trace header: {path}")
    pending = {}
    spans = collections.defaultdict(list)
    origin = None
    for slot, item in enumerate(entries[1:]):
        if not item:
            continue
        tag, timestamp = item & 0xFFFFFFFF, item >> 32
        block, event, kind = (tag >> 12) & 0xFFF, (tag >> 2) & 0x3FF, tag & 3
        if block != slot % blocks or event >= len(NAMES):
            raise ValueError(f"unexpected event/slot: {path}")
        if origin is None:
            origin = timestamp
        # Signed difference retains CTA start skew across a low-32-bit wrap.
        time = ((timestamp - origin + (1 << 31)) % (1 << 32)) - (1 << 31)
        key = block, event
        if kind == 0:
            if key in pending:
                raise ValueError(f"unclosed event: {path}")
            pending[key] = time
        elif kind == 1:
            begin = pending.pop(key)
            if time < begin:
                raise ValueError(f"trace spans more than the supported timer range: {path}")
            spans[block].append((event, begin / 1000, time / 1000))
        else:
            raise ValueError(f"unsupported event type: {path}")
    if pending or not spans:
        raise ValueError(f"incomplete trace: {path}")
    first = min(x[1] for events in spans.values() for x in events)
    critical = max(spans, key=lambda block: max(x[2] for x in spans[block]))
    finish = max(x[2] for x in spans[critical])
    phases = {}
    for event, name in enumerate(NAMES):
        durations = [end - begin for events in spans.values() for e, begin, end in events if e == event]
        phases[name] = {
            "critical_block_us": sum(end - begin for e, begin, end in spans[critical] if e == event),
            "all_blocks_us": sum(durations),
            "max_event_us": max(durations, default=0),
            "events": len(durations),
        }
    return {"source": str(path), "blocks": blocks, "critical_block": critical,
            "wall_us": finish - first,
            "critical_unattributed_us": finish - first - sum(p["critical_block_us"] for p in phases.values()),
            "phases": phases}, spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=pathlib.Path, nargs="+")
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--plot", type=pathlib.Path)
    args = parser.parse_args()
    records = [read(path) for path in sorted(args.traces)]
    args.output.write_text(json.dumps([r for r, _ in records], indent=2) + "\n")
    for report, _ in records:
        phases = sorted(report["phases"].items(), key=lambda p: p[1]["critical_block_us"], reverse=True)
        print(pathlib.Path(report["source"]).name, f'wall={report["wall_us"]:.1f} us',
              ", ".join(f'{name}={p["critical_block_us"]:.1f}' for name, p in phases[:3]))
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        selected = {}
        for report, spans in records:
            rank = pathlib.Path(report["source"]).stem.split("-")[5]
            selected.setdefault(rank, (report, spans))
        fig, axes = plt.subplots(len(selected), 1, figsize=(12, 2.4 * len(selected)), squeeze=False)
        colors = plt.get_cmap("tab20").colors
        for ax, (rank, (report, spans)) in zip(axes.flat, selected.items()):
            first = min(start for events in spans.values() for _, start, _ in events)
            for block, events in spans.items():
                for phase, name in enumerate(NAMES):
                    ranges = [((start - first) / 1000, (end - start) / 1000)
                              for event, start, end in events if event == phase]
                    ax.broken_barh(ranges, (block - .35, .7), color=colors[phase], label=name if block == 0 else None)
            ax.set(title=f"Rank {rank}: instrumented phases, GPU-local origin", ylabel="CTA", xlabel="milliseconds")
            ax.set_yticks(sorted(spans))
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(args.plot, dpi=160)


if __name__ == "__main__":
    main()
