"""Build layout-paired physical-pilot aggregates from non-warm GPU test records."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean

from scripts.phase3a_live_summary import (
    compare_pairs, meets_slo, offered_key, quantile, summarize_requests, terminal_offset,
)


def aggregate(rows, config):
    result = summarize_requests(rows, config)
    duration = 0.
    for seed in sorted({row["seed"] for row in rows}):
        group = [row for row in rows if row["seed"] == seed]
        ends = [terminal_offset(row) for row in group]
        if len(group) != config["requests"] or any(end is None for end in ends):
            duration = 0.
            break
        duration += max(ends) - min(row["offered_ms"] for row in group)
    result["goodput_rps"] = 1000 * result["joint_slo_passing"] / duration if duration > 0 else None
    result["context_counts"] = {size: sum(row["context"] == size for row in rows)
                                for size in config["contexts"]}
    return result


def paired(rows, old, new, config):
    fixed = {(r["seed"], offered_key(r)): r for r in rows if r["strategy"] == old}
    late = {(r["seed"], offered_key(r)): r for r in rows if r["strategy"] == new}
    pairs = [(fixed[key], late[key]) for key in sorted(fixed.keys() & late.keys())]
    if not pairs:
        return None
    by_seed = {}
    for seed in sorted({a["seed"] for a, _ in pairs}):
        part = [(a,b) for a,b in pairs if a["seed"] == seed]
        deltas = [b["ttft_ms"] - a["ttft_ms"] for a,b in part
                  if b["ttft_ms"] is not None and a["ttft_ms"] is not None]
        by_seed[seed] = {"ttft_mean_delta_ms": mean(deltas) if deltas else None,
                         "slo_delta_count": sum(meets_slo(b,config) - meets_slo(a,config) for a,b in part)}
    seed_means = [d["ttft_mean_delta_ms"] for d in by_seed.values() if d["ttft_mean_delta_ms"] is not None]
    interval = None
    if 3 <= len(seed_means) <= 5:
        means = sorted(mean(sample) for sample in product(seed_means, repeat=len(seed_means)))
        interval = [quantile(means,.025), quantile(means,.975)]
    return {**compare_pairs(pairs, config), "by_seed": by_seed,
            "ttft_mean_delta_seed_bootstrap_95_exploratory_ms": interval}


def summarize(path):
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    meta = next(row for row in rows if row["type"] == "meta")
    config = meta["config"]
    tests = [r for r in rows if r.get("split") == "test" and not r["warm"]]
    case_metrics = {}
    comparisons = (("query_fixed","query_late"),("hybrid_fixed","hybrid_late"),("query_late","hybrid_late"))
    for case in config["cases"]:
        group = [row for row in tests if row["case"] == case["name"]]
        case_metrics[case["name"]] = {
            "load": case,
            "methods": {m: aggregate([r for r in group if r["strategy"] == m],config)
                        for m in sorted({row["strategy"] for row in group})},
            "paired": {f"{b}_minus_{a}": paired(group,a,b,config) for a,b in comparisons},
        }
    return {"raw_sha256": hashlib.sha256(data).hexdigest(), "meta": meta,
            "end": next((r for r in rows if r["type"] == "end"), None),
            "deadline": next(r["deadlines_ms"] for r in rows if r["type"] == "locked_deadline"),
            "goodput_window": "First offer to last terminal per seed and scenario; pooled by observed duration.",
            "cases": case_metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.source)
    with args.output.open("x") as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
