"""Replay historical receipt timestamps. Candidate bytes are not validated late inputs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def opportunity(row, width, k):
    if row.get("path") != "replay" or row["read_ready_ms"] is None:
        return None
    origin_ms = row["first_ns"]/1e6 - row["ttft_ms"] - row["offered_ms"]
    gpu_ms = row["gpu_started_ns"]/1e6 - origin_ms
    read_started_ms = row["read_ready_ms"] - row["read_ms"]
    received = [t for t in row["transfers"] if t["bytes"] and t["disposition"] == "received"]
    late = [t for t in received if t["late"]]
    candidates = [t for t in late if read_started_ms + t["ready_off_ms"] <= gpu_ms]
    originals = {t["shard"] for t in received if t["chosen"] and t["shard"] < k}
    initial = {t["shard"] for t in received if t["chosen"]}
    seen = initial | {t["shard"] for t in candidates}
    feasible_source = originals | {i for i in seen if i < k}
    exact_raw = len(feasible_source) == k
    exact_mds = len(seen) >= k and row["method"] == "hybrid_any"
    sizes = {t["shard"]:t["bytes"] for t in candidates}
    parity_needed = max(0,k-len(feasible_source)-sum(i >= k for i in initial))
    needed_candidate_parity = sorted(i for i in sizes.keys()-initial if i >= k)[:parity_needed]
    return dict(kind="request", phase=row["partition"], case=row["case"], method=row["method"],
                seed=row["seed"], index=row["index"], context=row["context"],
                late_bytes=sum(t["bytes"] for t in late),
                candidate_bytes=sum(t["bytes"] for t in candidates),
                candidate_parity_bytes=sum(t["bytes"] for t in candidates if t["shard"] >= k),
                candidate_distinct_original_bytes=sum(sizes[i] for i in feasible_source-originals),
                candidate_minimum_additional_parity_bytes=(sum(sizes[i] for i in needed_candidate_parity)
                                                           if exact_mds and not exact_raw else 0),
                assumed_rank=len(seen), original_fragments_before=len(originals),
                original_fragments_at_admission=len(feasible_source),
                exact_from_originals=exact_raw, exact_with_parity=exact_mds,
                removable_tokens_by_originals=width*(len(feasible_source)-len(originals)),
                removable_tokens_with_parity=width*(k-len(originals)) if exact_mds
                                             else width*(len(feasible_source)-len(originals)),
                historical_replay_ms=row["replay_ms"],
                queue_window_ms=max(0., gpu_ms-row["read_ready_ms"]))


def analyze(source, output, commit):
    with source.open() as inputs, output.open("x") as out:
        data = map(json.loads, inputs)
        header = next(data)
        def emit(value):
            out.write(json.dumps(value,allow_nan=False)+"\n")
        emit(dict(kind="metadata", commit=commit, source_commit=header["commit"],
                  scope="historical candidates require SHA validation; no revised scheduling"))
        groups = defaultdict(list)
        for row in data:
            if row["type"] != "request" or row["warmup"] or not row["success"]:
                continue
            answer = opportunity(row, header["config"]["stripe_width"], 4)
            if answer is not None:
                emit(answer)
                groups[answer["phase"],answer["case"],answer["method"]].append(answer)
        for (phase,case,method), rows in groups.items():
            emit(dict(kind="summary",phase=phase,case=case,method=method,n=len(rows),
                late_bytes=sum(r["late_bytes"] for r in rows),
                candidate_bytes=sum(r["candidate_bytes"] for r in rows),
                parity_candidate_bytes=sum(r["candidate_parity_bytes"] for r in rows),
                candidate_distinct_original_bytes=sum(r["candidate_distinct_original_bytes"] for r in rows),
                candidate_minimum_additional_parity_bytes=sum(
                    r["candidate_minimum_additional_parity_bytes"] for r in rows),
                removable_raw=sum(r["exact_from_originals"] for r in rows),
                parity_increment=sum(r["exact_with_parity"] and not r["exact_from_originals"] for r in rows),
                tokens_originals=sum(r["removable_tokens_by_originals"] for r in rows),
                tokens_coded=sum(r["removable_tokens_with_parity"] for r in rows),
                historical_ms_on_potentially_avoidable_replay=sum(r["historical_replay_ms"] for r in rows
                                      if r["exact_from_originals"] or r["exact_with_parity"]),
                median_queue_window_ms=median(r["queue_window_ms"] for r in rows)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True)
    a=p.parse_args()
    analyze(a.source,a.output,a.commit)
