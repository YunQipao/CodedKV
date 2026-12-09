"""Summarize progressive H2D, numerical shape, and development quality runs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def progressive(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["type"] == "timing" and not row["warm"]:
            groups[row["group_layers"], row["mode"]].append(row)
    return {
        "meta": rows[0], "gates": [r for r in rows if r["type"] == "gate"],
        "setup": [{k:v for k,v in row.items() if k != "hole_positions"}
                  for row in rows if row["type"] == "setup"],
        "groups": [
            {"layers": layers, "mode": mode, "n": len(samples),
             "h2d_bytes": samples[0]["h2d_bytes"],
             "wall_ms_median": median(r["total_wall_ms"] for r in samples),
             "wait_event_ms_median": median(sum(r["wait_event_ms"]) for r in samples),
             "h2d_event_ms_median": median(sum(g["copy_event_ms"] for g in r["groups"]) for r in samples)}
            for (layers,mode),samples in sorted(groups.items())
        ],
    }


def numerical(rows):
    return {
        "meta": rows[0],
        "cells": [{k: r[k] for k in ("context", "pad", "maximum_layer_relative_l2",
                                     "first_free_fork", "forced_agreement", "kl", "delta_nll")}
                  | {"recovery_ms_median": median(r["recovery_ms"]),
                     "repetitions": len(r["recovery_ms"]),
                     "whole_match": r["free_tokens"] == r["reference_free_tokens"]}
                  for r in rows if r["type"] == "numerical"],
    }


def quality(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["type"] == "sample" and row["status"] == "ok":
            groups[row["dataset"],row["method"]].append(row)
    runtimes = [{k: v for k,v in row.items() if k not in ("pid", "model_files")}
                for row in rows if row["type"] == "runtime"]
    return {
        "split": "development", "runtime": runtimes,
        "cells": [{"task": task, "method": method, "n": len(samples),
                   "mean_task_score": mean(row["score"] for row in samples),
                   "whole_match_full": sum(row["vs_full"]["whole_match"] for row in samples),
                   "whole_match_full_hit": sum(row["vs_matched"]["whole_match"] for row in samples),
                   "mean_kl_full": mean(row["vs_full"]["kl"] for row in samples),
                   "mean_kl_full_hit": mean(row["vs_matched"]["kl"] for row in samples),
                   "mean_delta_nll_full_hit": mean(row["vs_matched"]["delta_nll"] for row in samples),
                   "median_free_generation_wall_ms": median(row["free_generation_wall_ms"] for row in samples),
                   "max_replay_kv_l2": max((max(r["kv_key_value_l2"]) for r in samples
                                              if r.get("kv_key_value_l2")), default=None),
                   "first_forks_vs_full_hit": [r["vs_matched"]["first_fork_zero_based"] for r in samples]}
                  for (task,method),samples in sorted(groups.items())],
    }


def shape(rows):
    groups = defaultdict(list)
    controls = []
    for row in rows:
        if row["type"] == "trial":
            groups[row["backend"],row["pad"],row["dummy"]].append(row)
        if row["type"] == "singleton":
            controls.append({"backend": row["backend"],
                             "worst_full": row["versus_full"]["largest_relative_l2"],
                             "untargeted_exact": row["untargeted_exact"]})
    return {
        "meta": rows[0], "singleton_controls": controls,
        "cells": [
            {"backend": backend, "pad": pad, "dummy": dummy, "n": len(samples),
             "wall_ms_median": median(r["recovery_ms"] for r in samples),
             "untargeted_exact": all(r["untargeted_exact"] for r in samples),
             "worst_full": max((r["versus_full"]["largest_relative_l2"] for r in samples),
                               key=lambda x: x["relative_l2"]),
             "worst_singleton": max((r["versus_singleton"]["largest_relative_l2"] for r in samples),
                                    key=lambda x: x["relative_l2"]),
             "worst_absolute_full": max((r["versus_full"]["largest_absolute_error"] for r in samples),
                                        key=lambda x: x["abs_max"]),
             "first_kv_error_over_005": [r["versus_full"]["first_layer_kv_over_0_05"] for r in samples],
             "greedy_matches_full": sum(r["logits_versus_full"]["reference_free_tokens"] ==
                                        r["logits_versus_full"]["free_tokens"] for r in samples)}
            for (backend,pad,dummy),samples in sorted(groups.items())
        ],
    }


def summarize(path, reducer):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    return {"raw_sha256": hashlib.sha256(raw).hexdigest(), **reducer(rows),
            "end": next((r for r in rows if r["type"]=="end"),None),
            "failures": [r.get("error_type",r.get("exception","unknown"))
                         for r in rows if r["type"]=="failure"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progressive", type=Path)
    parser.add_argument("--numeric", type=Path)
    parser.add_argument("--quality", type=Path, action="append", default=[])
    parser.add_argument("--shape", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    if args.progressive:
        result["progressive"] = summarize(args.progressive,progressive)
    if args.numeric:
        result["numerical"] = summarize(args.numeric,numerical)
    if args.quality:
        result["quality"] = [summarize(path,quality) for path in args.quality]
    if args.shape:
        result["shape"] = [summarize(path,shape) for path in args.shape]
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
