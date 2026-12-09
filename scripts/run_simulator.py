"""Calibrate against measured local reads and run independent synthetic/trace cases."""
import argparse
from collections import Counter, OrderedDict
import json
import hashlib
from pathlib import Path
from statistics import median

from src.simulator.engine import Costs, ReadSimulator, Request
from src.workloads.mooncake import common_prefixes, load

READ_METHODS = ("direct", "selective_replication", "uniform_ec", "ec_cache_any_k")


def records(path):
    with path.open() as file:
        return [json.loads(line) for line in file]


def q(values, quantile):
    values = sorted(values)
    if not values:
        return None
    point = (len(values) - 1) * quantile
    index = int(point)
    return values[index] + (values[min(index + 1, len(values) - 1)] - values[index]) * (point - index)


def calibrate(raw):
    modes = sorted({row["bytes"] for row in raw if row["type"] == "calibration"})
    small, large = modes
    low, high = (median(row["read_ms"] for row in raw if row["type"] == "calibration"
                        and row["bytes"] == size) for size in modes)
    slope = max(0, (high - low) / (large - small))
    fixed = max(0, low - slope * small)
    calibration = [row for row in raw if row["type"] == "request"
                   and row["repeat"] == 0 and row["status"] == "ok"]
    checked = median(row["decode_ms"] for row in calibration if row["data_shards_recovered"])
    assembly = median(row["decode_ms"] for row in calibration if row["method"] == "uniform_ec"
                      and not row["data_shards_recovered"])
    return Costs(fixed, slope, checked, assembly)


def model_costs(costs, model):
    raw = [row for row in records(model) if row["type"] == "request" and not row["warmup"]]
    small = min(row["context"] for row in raw)
    raw = [row for row in raw if row["context"] == small]
    def med(method, field):
        return median(row[field] for row in raw if row["method"] == method)
    return Costs(costs.node_fixed_ms, costs.node_ms_per_byte, costs.checked_decode_ms,
                 costs.cpu_assemble_ms, med("full_hit", "ttft_ms"), med("no_cache", "ttft_ms"),
                 med("query_hole", "recovery_ms"), med("full_hit", "tpot_ms"))


def validate(raw, cfg, costs, emit):
    cases = {case["name"]: case for case in cfg["cases"]}
    bytes_per_object = cfg["data_shards"] * cfg["shard_bytes"]
    for name, case in cases.items():
        for method in READ_METHODS:
            for repeat in range(1, cfg["repeat"]):
                subset = [row for row in raw if row["type"] == "request" and row["case"] == name
                          and row["method"] == method and row["repeat"] == repeat]
                if not subset:
                    continue
                sim = ReadSimulator(cfg, costs, method, case)
                for row in subset:
                    sim.submit(Request(row["index"], row["key"], row["offered_ms"], True,
                                       bytes_per_object), row["index"] + repeat)
                sim.events.run()
                measured = [row for row in subset if not row["warmup"]]
                for row in measured:
                    simulated = sim.rows[row["index"]]
                    emit(dict(type="paired_validation", case=name, method=method, repeat=repeat,
                              partition="validation" if repeat == 1 else "test", index=row["index"],
                              measured_status=row["status"], simulated_status=simulated["status"],
                              measured_read_ms=row["read_ms"] + row["event_loop_jitter_ms"],
                              simulated_read_ms=simulated["read_ms"]))
                

def bucket(group, cfg):
    value = int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "big")
    return value % cfg["objects"]


def trace_requests(path, cfg, costs, split, common):
    raw = [row for row in load(path, cfg["seed"], common) if row["partition"] == split
           and 1024 <= row["input_tokens"] <= 4096]
    raw.sort(key=lambda row: (row["arrival_ms"], row["index"]))
    if not raw:
        return []
    counts = Counter(bucket(row["group"], cfg) for row in load(path, cfg["seed"], common)
                     if row["partition"] == "calibration")
    ordered = sorted(range(cfg["objects"]), key=lambda key: (-counts[key], key))
    hot_rank = {key: rank for rank, key in enumerate(ordered)}
    lru = OrderedDict()
    depart_pending = {}
    requests = []
    first = raw[0]["arrival_ms"]
    for index, row in enumerate(raw[:1000]):
        now = row["arrival_ms"] - first
        hashes = row["block_hashes"]
        for key, ready in list(depart_pending.items()):
            if ready <= now:
                lru[key] = None
                del depart_pending[key]
        while len(lru) > 2048:
            lru.popitem(last=False)
        reused = 0
        for i in range(len(hashes)):
            key = tuple(hashes[:i+1])
            if key not in lru:
                break
            lru.move_to_end(key)
            reused += 1
        for i in range(reused, len(hashes)):
            key = tuple(hashes[:i+1])
            depart_pending.setdefault(key, now + costs.gpu_prefill_ms)
        # Only one 64-token stripe is remote. Other reusable KV is resident.
        requests.append(Request(index, hot_rank[bucket(row["group"], cfg)], now, bool(reused),
                                cfg["data_shards"] * 16 * 114688, 8, row["input_tokens"]))
    return requests


def run_requests(cfg, costs, method, case, requests, bandwidth, threshold):
    sim = ReadSimulator(cfg, costs, method, case, bandwidth_gbps=bandwidth, rtt_ms=.15,
                        replay_timeout_ms=threshold)
    for request in requests:
        sim.submit(request, request.index)
    sim.events.run()
    return sim.rows.values()


def replay_trace(path, cfg, costs, emit, bandwidth, common):
    calibration = trace_requests(path, cfg, costs, "calibration", common)
    test = trace_requests(path, cfg, costs, "test", common)
    if not calibration or not test:
        return
    cases = cfg["cases"][:4]
    thresholds = (4., 8., 16., 24., 45.)
    chosen = {}
    for method in ("fixed_timeout_ec_replay", "query_hole_only"):
        scores = []
        for candidate in thresholds:
            rows = [row for case in cases for row in run_requests(
                cfg, costs, method, case, calibration, bandwidth, candidate)
                    if row["cache_hit"] and row["affected"]]
            if not rows:
                raise ValueError("calibration has no affected warm requests")
            tail = q([row["ttft_ms"] for row in rows], .95)
            scores.append((tail, candidate))
            emit(dict(type="threshold_calibration", workload=path.stem, method=method,
                      threshold_ms=candidate, p95_ttft_ms=tail, samples=len(rows)))
        chosen[method] = min(scores)[1]
    for case in cases:
        for method in (*READ_METHODS, "fixed_timeout_ec_replay", "query_hole_only", "no_cache"):
            deadline = chosen.get(method)
            for row in run_requests(cfg, costs, method, case, test, bandwidth, deadline):
                emit(dict(type="trace_sim", workload=path.stem, case=case["name"],
                          bandwidth_gbps=bandwidth, phase="held_out", threshold_ms=deadline, **row))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--trace", type=Path, action="append", default=[])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default="unknown")
    p.add_argument("--bandwidth", type=float, default=100.)
    args = p.parse_args()
    raw = records(args.storage)
    cfg = raw[0]["config"]
    costs = calibrate(raw)
    with args.output.open("w") as f:
        def emit(row):
            f.write(json.dumps(row, allow_nan=False) + "\n")
        common = common_prefixes(args.trace)
        emit(dict(type="metadata", config=cfg, code_commit=args.commit, measured_storage_costs=vars(costs),
                  bandwidth_gbps=args.bandwidth,
                  model_caveat="one remote 64-token stripe; GPU timings use measured 1K bucket"))
        validate(raw, cfg, costs, emit)
        for trace in args.trace:
            replay_trace(trace, cfg, model_costs(costs, args.model), emit, args.bandwidth, common)
