"""Summarize matched replay JSONL and optionally generate an A100 timing figure."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median


def reduce(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    groups = defaultdict(list)
    metrics = ("elapsed_ms","setup_ms","forward_ms","forward_cuda_event_ms")
    for r in rows:
        if r["type"] == "timing" and not r["warm"]:
            groups[r["context"],r["batch"],r["style"],r["kind"]].append(r)
    cells = []
    for (context,batch,style,kind), samples in sorted(groups.items()):
        samples_by_metric = {}
        for metric in metrics:
            measured = [r[metric] for r in samples if r[metric] is not None]
            samples_by_metric[metric] = (
                {"min": min(measured), "median": median(measured), "max": max(measured)}
                if measured else None
            )
        cells.append(dict(context=context,batch=batch,style=style,kind=kind,n=len(samples),
                          group_queries=samples[0]["group_query_counts"],**samples_by_metric))
    return {"raw_sha256": hashlib.sha256(raw).hexdigest(), "meta": rows[0], "cells": cells,
            "gates": [r for r in rows if r["type"] == "gate"],
            "end": next((r for r in rows if r["type"] == "end"),None)}


def plot(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained", sharey=True)
    methods = {"singleton": ("Serial", "#a56b60"), "padded": ("Padded batch", "#237778"),
               "bucketed": ("Width buckets", "#6878ad")}
    for ax, length in zip(axes, sorted({r["context"] for r in data["cells"]})):
        cases = [(2,"equal"),(4,"equal"),(4,"ragged")]
        for offset, (kind,(label,color)) in zip((-.23,0,.23), methods.items()):
            indexed = {(r["batch"],r["style"]): r for r in data["cells"]
                       if r["context"] == length and r["kind"] == kind}
            legend = label
            for i, case in enumerate(cases):
                if case not in indexed:
                    continue
                stats = indexed[case]["elapsed_ms"]
                center = stats["median"]
                ax.bar(i+offset, center, width=.21, color=color, label=legend,
                       yerr=[[center-stats["min"]],[stats["max"]-center]], capsize=3)
                legend = None
        ax.set_title(f"{length//1024}K context")
        ax.set_xticks(range(3), ["2 equal", "4 equal", "4 ragged"])
        ax.grid(axis="y", alpha=.24)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Recovery wall time (ms)")
    axes[1].legend(frameon=False)
    fig.suptitle("Matched sparse replay on A100 · Qwen3-1.7B BF16")
    fig.savefig(path,dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    data = reduce(args.source)
    with args.output.open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")
    if args.figure:
        plot(data,args.figure)


if __name__ == "__main__":
    main()
