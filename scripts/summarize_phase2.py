"""Produce tabular results from measured request records and simulator output."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

from scripts.run_simulator import q


def grouped(rows, keys):
    bins = defaultdict(list)
    for row in rows:
        bins[tuple(row[key] for key in keys)].append(row)
    for key, group in sorted(bins.items()):
        yield dict(zip(keys, key)), group


def distribution(values, name):
    if not values:
        return {}
    return {f"{name}_mean": statistics.mean(values),
            f"{name}_stdev": statistics.stdev(values) if len(values) > 1 else None,
            f"{name}_p50": q(values, .5),
            f"{name}_p95": q(values, .95) if len(values) >= 20 else None,
            f"{name}_p99": q(values, .99) if len(values) >= 300 else None}


def save(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def jsonrows(path):
    with path.open() as file:
        return list(map(json.loads, file))


def gpu_summary(raw, output):
    request_rows, gates, resources = [], [], []
    for path in sorted(raw.glob("smoke-qwen*.jsonl")):
        rows = jsonrows(path)
        if not rows:
            continue
        meta = rows[0]
        provenance = dict(run=path.stem, model=meta["model"], code_commit=meta["code_commit"])
        for row in rows:
            if row["type"] in ("quality", "identity_test"):
                gates.append({**provenance, **row})
            elif row["type"] == "request" and not row["warmup"]:
                request_rows.append({**provenance, **row})
        successful = rows[-1]["type"] == "end" and rows[-1]["pass"]
        requests = [row for row in rows if row["type"] == "request"]
        loads = [row for row in rows if row["type"] == "load"]
        if loads:
            resources.append(dict(**provenance, completed=successful,
                                  manifest=loads[0]["manifest_sha256"],
                                  model_load_ms=loads[0]["model_and_tokenizer_load_ms"],
                                  wall_ms=rows[-1].get("wall_ms"),
                                  peak_gpu_allocated=max((row["gpu_peak_allocated_bytes"]
                                                          for row in requests), default=None),
                                  peak_gpu_reserved=max((row["gpu_peak_reserved_bytes"]
                                                         for row in requests), default=None),
                                  peak_cpu_rss_kib=rows[-1].get("process_peak_rss_kib"),
                                  profiling_activity_ms=next((row["cuda_activity_sum_ms"] for row in rows
                                                              if row["type"] == "profile"), None)))
    save(output / "gpu-gates.csv", gates)
    save(output / "gpu-resources.csv", resources)
    summary = []
    for group, rows in grouped(request_rows, ("run", "model", "context", "case", "method")):
        metrics = {}
        for field in ("ttft_ms", "tpot_ms", "end_to_end_ms", "recovery_ms", "cuda_stream_elapsed_ms"):
            metrics.update(distribution([row[field] for row in rows], field))
        summary.append(dict(**group, samples=len(rows), kv_bytes=rows[0]["kv_bytes"],
                            replayed_tokens=rows[0]["replayed_tokens"], bytes_read=rows[0]["bytes_read"],
                            **metrics))
    save(output / "gpu-requests.csv", summary)
    return summary


def storage_summary(raw, output):
    path = raw / "smoke-storage-r2.jsonl"
    if not path.exists():
        path = raw / "smoke-storage.jsonl"
    if not path.exists():
        return []
    data = jsonrows(path)
    summary = []
    requests = [row for row in data if row["type"] == "request" and not row["warmup"]]
    for key, rows in grouped(requests, ("case", "method")):
        good = [row for row in rows if row["status"] == "ok"]
        subset = [row for row in good if row["affected"]]
        summary.append(dict(**key, offered=len(rows), success=len(good), failed=len(rows) - len(good),
                            affected_offered=sum(row["affected"] for row in rows),
                            affected_success=len(subset),
                            avg_payload_bytes=statistics.mean(row["payload_bytes"] for row in rows),
                            avg_issued=statistics.mean(row["issued"] for row in rows),
                            post_response_drain_p50_ms=q([row["post_response_drain_ms"] for row in rows], .5),
                            **distribution([row["read_ms"] + row["event_loop_jitter_ms"] for row in good],
                                           "read_ms"),
                            **distribution([row["read_ms"] + row["event_loop_jitter_ms"] for row in subset],
                                           "affected_read_ms")))
    save(output / "storage-requests.csv", summary)
    save(output / "storage-layout.csv", [row for row in data if row["type"] == "layout"])
    return summary


def other_summaries(raw, output):
    coding = raw / "smoke-coding.csv"
    if coding.exists():
        with coding.open() as f:
            rows = list(csv.DictReader(f))
        save(output / "coding.csv",
             [dict(**key, repetitions=len(group), p50_us=q([float(r["mean_us"]) for r in group], .5),
                   p50_input_gbps=q([float(r["input_gbps"]) for r in group], .5),
                   extra_buffer_bytes=group[0]["extra_buffer_bytes"], peak_rss_kib=max(
                       int(r["peak_rss_kib"]) for r in group))
              for key, group in grouped(rows, ("n", "k", "mode", "shard_bytes", "method"))])
    quality_records = []
    for quality in sorted(raw.glob("smoke-longbench*.jsonl")):
        quality_records.extend(dict(run=quality.stem, **row) for row in jsonrows(quality)
                               if row["type"] == "task")
    if quality_records:
        rows = quality_records
        save(output / "longbench.csv",
             [dict(**key, samples=len(group), average_score=statistics.mean(r["score"] for r in group),
                   matches=sum(r["generation_exact"] for r in group))
              for key, group in grouped(rows, ("run", "task", "method"))])
    local = raw / "smoke-local-io.jsonl"
    if local.exists():
        save(output / "local-io.csv",
             [dict(**key, samples=len(values), **distribution(values, "read_us"))
              for key, rows in grouped(jsonrows(local), ("tier", "mode", "bytes"))
              for values in [[t for row in rows for t in row["samples_us"]]]])
    moon = raw / "smoke-mooncake.jsonl"
    if moon.exists():
        gets = [row for row in jsonrows(moon) if row["type"] == "get" and not row["warmup"]]
        save(output / "mooncake.csv",
             [dict(**key, samples=len(rows), all_byte_exact=all(r["byte_exact"] for r in rows),
                   **distribution([r["latency_us"] for r in rows], "read_us"))
              for key, rows in grouped(gets, ("bytes",))])
    sim = raw / "phase2-simulator-r4.jsonl"
    if not sim.exists():
        sim = raw / "phase2-simulator-r3.jsonl"
    if not sim.exists():
        sim = raw / "phase2-simulator-r2.jsonl"
    if not sim.exists():
        sim = raw / "phase2-simulator.jsonl"
    if sim.exists():
        data = jsonrows(sim)
        calibration = [row for row in data if row["type"] == "paired_validation"]
        storage = []
        for key, rows in grouped(calibration, ("partition", "case", "method")):
            both = [r for r in rows if r["measured_status"] == r["simulated_status"] == "ok"]
            observed = [r["measured_read_ms"] for r in rows if r["measured_status"] == "ok"]
            predicted = [r["simulated_read_ms"] for r in rows if r["simulated_status"] == "ok"]
            storage.append(dict(**key, offered=len(rows), measured_success=len(observed),
                                simulated_success=len(predicted), both_success=len(both),
                                measured_p95_ms=q(observed, .95), simulated_p95_ms=q(predicted, .95),
                                median_abs_error_ms=q([abs(r["measured_read_ms"]-r["simulated_read_ms"])
                                                       for r in both], .5)))
        save(output / "sim-calibration.csv", storage)
        trace = [row for row in data if row["type"] == "trace_sim"]
        save(output / "sim-traces.csv",
             [dict(**key, offered=len(group), success=len(ok), hit=sum(r["cache_hit"] for r in group),
                   affected=sum(r["affected"] for r in group),
                   local_replay=sum(r.get("path") == "local_replay" for r in group),
                   prefill_fallback=sum(r.get("path") == "prefill_fallback" for r in group),
                   actual_threshold_ms=group[0]["threshold_ms"],
                   avg_bytes=statistics.mean(r["bytes"] for r in group),
                   **distribution([r["ttft_ms"] for r in ok], "sim_ttft_ms"))
              for key, group in grouped(trace, ("workload", "case", "method"))
              for ok in [[r for r in group if r["status"] == "ok"]]])
        save(output / "sim-thresholds.csv", [row for row in data if row["type"] == "threshold_calibration"])


def plot(path, gpu, storage):
    if not gpu and not storage:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7))
    names = {
        "no_cache": "No Cache", "full_hit": "Full Cache Hit", "prefix_only": "Prefix-Only",
        "direct_read_h2d": "Direct H2D", "query_hole": "Query-Hole", "cake_like": "Cake proxy",
        "direct": "Direct", "selective_replication": "Hot replication",
        "uniform_ec": "Uniform EC", "ec_cache_any_k": "Any-k proxy",
    }
    model = [r for r in gpu if r["run"] == "smoke-qwen17-validated" and r["case"] == "middle"]
    methods = list(dict.fromkeys(r["method"] for r in model))
    for index, length in enumerate(sorted({r["context"] for r in model})):
        rows = {r["method"]: r for r in model if r["context"] == length}
        axes[0].barh([j + index * .37 for j in range(len(methods))],
                     [rows[method]["ttft_ms_p50"] for method in methods],
                     height=.34, label=f"{length // 1024}K")
    axes[0].set_yticks([i + .185 for i in range(len(methods))], [names[m] for m in methods])
    axes[0].set(title="A100 · Qwen3-1.7B · batch 1", xlabel="Median TTFT (ms)")
    if model:
        axes[0].legend()
    storage_methods = ("direct", "selective_replication", "uniform_ec", "ec_cache_any_k")
    for index, case in enumerate(("normal", "single_slow")):
        rows = {r["method"]: r for r in storage if r["case"] == case}
        for j, method in enumerate(storage_methods):
            if method not in rows:
                continue
            row = rows[method]
            bar = axes[1].bar(j + index * .36, row["read_ms_p95"], width=.33,
                              color=f"C{index}", label=case.replace("_", " ") if j == 0 else None)
            axes[1].bar_label(bar, labels=[f'{row["success"]}/{row["offered"]}'],
                              fontsize=8, padding=3)
    axes[1].set_xticks([i + .18 for i in range(len(storage_methods))],
                       [names[m] for m in storage_methods], rotation=20)
    axes[1].set(title="Single-host loopback · successful / offered", ylabel="Read latency P95 (ms)")
    axes[1].margins(y=.16)
    if storage:
        axes[1].legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("results/raw"))
    parser.add_argument("--out", type=Path, default=Path("results/processed"))
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gpu = gpu_summary(args.raw, args.out)
    storage = storage_summary(args.raw, args.out)
    other_summaries(args.raw, args.out)
    if args.figure:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        plot(args.figure, gpu, storage)
