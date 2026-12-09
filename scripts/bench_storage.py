"""Paired single-host direct, replicated, uniform EC and late-binding reads."""
import argparse
import asyncio
import json
from pathlib import Path
import random
import resource

from src.coding.isal import Codec, Shard, digest
from src.storage.loopback import nodes, read

METHODS = ("direct", "selective_replication", "uniform_ec", "ec_cache_any_k")


def layout(codec, data, method):
    storage = [dict() for _ in range(codec.n)]
    manifests, hashes, placements = {}, {}, {}
    encode_ms = 0.
    loop = asyncio.get_running_loop()
    for key, flat in enumerate(data):
        hashes[key] = digest(flat)
        if method in ("direct", "selective_replication"):
            entries = [(key % codec.n, flat)]
            if method == "selective_replication" and key < len(data) // 2:
                entries.append(((key + 3) % codec.n, flat))
        else:
            size = len(flat) // codec.k
            start = loop.time()
            manifest, shards = codec.encode(str(key), [flat[i:i+size] for i in range(0, len(flat), size)])
            encode_ms += (loop.time() - start) * 1000
            manifests[key] = manifest
            entries = [((key + shard.index) % codec.n, shard.payload) for shard in shards]
        placements[key] = [index for index, _ in entries]
        for index, payload in entries:
            storage[index][key] = payload
    payload = sum(len(block) for node in storage for block in node.values())
    for node in storage:
        node[-1] = data[0]  # Separate transport calibration object.
        node[-2] = data[0][:len(data[0]) // codec.k]
    return storage, placements, manifests, hashes, payload, encode_ms


async def one_request(ports, placement, key, available, method, codec, manifest, expected, cfg, prefer):
    loop = asyncio.get_running_loop()
    start = loop.time()
    deadline = start + cfg["timeout_ms"] / 1000
    if method in ("direct", "selective_replication"):
        need, initial = 1, 1
        placement = placement[prefer % len(placement):] + placement[:prefer % len(placement)]
    else:
        need = codec.k
        initial = codec.n if method == "ec_cache_any_k" else codec.k
    pending, tasks, selected = set(), [], []

    async def attempt(index, port):
        data = await asyncio.wait_for(read(port, key), timeout=cfg["timeout_ms"] / 1000 * 3)
        return loop.time(), index, data

    def issue(begin, end):
        for index in range(begin, end):
            task = asyncio.create_task(attempt(index, ports[placement[index]]))
            tasks.append(task)
            pending.add(task)

    issue(0, initial)
    fallback = loop.time() + cfg["hedge_ms"] / 1000
    while pending and len(selected) < need:
        more = initial < len(placement)
        wake = min(deadline, fallback) if more else deadline
        done, pending = await asyncio.wait(pending, timeout=max(0, wake - loop.time()),
                                           return_when=asyncio.FIRST_COMPLETED)
        finished = []
        for task in done:
            try:
                received_at, index, payload = task.result()
            except (OSError, TimeoutError, asyncio.IncompleteReadError):
                continue
            if received_at <= deadline and payload is not None:
                finished.append((received_at, index, payload))
        for _, index, payload in sorted(finished):
            checksum = manifest.digests[index] if manifest else expected
            if digest(payload) == checksum:
                selected.append((index, payload))
                if len(selected) == need:
                    break
        if more and len(selected) < need and (not pending or loop.time() >= fallback):
            issue(initial, len(placement))
            initial = len(placement)
        if loop.time() >= deadline:
            break
    decode_start = loop.time()
    decode_ms, recovered = 0., 0
    status = "ok" if len(selected) >= need else "unavailable_or_timeout"
    if status == "ok" and manifest:
        report = {}
        selected = selected[:need]
        codec.recover(manifest, [Shard(i, str(key), data) for i, data in selected],
                               str(key), report)
        recovered = report["recovered_shards"]
        decode_ms = (loop.time() - decode_start) * 1000
    response_ms = ((decode_start - start) * 1000 + decode_ms)
    n_issued = len(tasks)
    outstanding_ms = loop.time()
    final = await asyncio.gather(*tasks, return_exceptions=True)
    received = sum(len(item[2]) for item in final if isinstance(item, tuple) and item[2])
    return {"status": status, "read_ms": response_ms, "decode_ms": decode_ms,
            "data_shards_recovered": recovered, "issued": n_issued, "payload_bytes": received,
            "post_response_drain_ms": (loop.time() - outstanding_ms) * 1000,
            "timer": "service_response_before_late_drain", "affected": available}


async def main(args):
    cfg = json.loads(args.config.read_text())
    codec = Codec(args.library.resolve(), cfg["nodes"], cfg["data_shards"])
    rng = random.Random(cfg["seed"])
    object_bytes = codec.k * cfg["shard_bytes"]
    data = [rng.randbytes(object_bytes) for _ in range(cfg["objects"])]
    loop = asyncio.get_running_loop()
    with args.output.open("w", encoding="utf8") as f:
        def record(row):
            f.write(json.dumps(row, allow_nan=False) + "\n")
        record(dict(type="metadata", config=cfg, commit=args.commit,
                    environment="separate_processes_over_single_host_loopback"))
        for case in cfg["cases"]:
            for method in METHODS:
                storage, placement, manifests, hashes, budget, encode_ms = layout(codec, data, method)
                delays = {i: cfg["slow_ms"] / 1000 for i in case["slow"]}
                async with nodes(storage, delays, set(case["missing"])) as ports:
                    if case["name"] == "normal":
                        for key in (-1, -2):
                            for i in range(24):
                                start = loop.time()
                                item = await read(ports[i % len(ports)], key)
                                record(dict(type="calibration", method=method, bytes=len(item),
                                            read_ms=(loop.time() - start) * 1000))
                    record(dict(type="layout", method=method, case=case["name"], stored_bytes=budget,
                                original_bytes=object_bytes * cfg["objects"], encode_checked_ms=encode_ms))
                    for repeat in range(cfg["repeat"]):
                        sampler = random.Random(cfg["seed"] + repeat)
                        keys = list(range(cfg["objects"]))
                        weights = [(key + 1) ** -cfg["zipf_exponent"] for key in keys]
                        if case["pattern"] != "zipf":
                            weights = None
                        offered = sampler.choices(keys, weights=weights, k=cfg["requests"] + cfg["warmup"])
                        start = loop.time()
                        burst = cfg["burst_size"] if case["pattern"] == "zipf" else 1

                        async def scheduled(index, key):
                            target_ms = index // burst * cfg["arrival_interval_ms"] * burst
                            await asyncio.sleep(max(0, start + target_ms / 1000 - loop.time()))
                            jitter = max(0, (loop.time() - start) * 1000 - target_ms)
                            result = await one_request(ports, placement[key], key,
                                                       any(node in case["slow"] + case["missing"]
                                                           for node in placement[key]), method, codec,
                                                       manifests.get(key), hashes[key], cfg, index + repeat)
                            return dict(type="request", method=method, case=case["name"], repeat=repeat,
                                        index=index, key=key, warmup=index < cfg["warmup"],
                                        offered_ms=target_ms, event_loop_jitter_ms=jitter, **result)

                        results = await asyncio.gather(*(scheduled(i, key) for i, key in enumerate(offered)))
                        for row in results:
                            record(row)
                        f.flush()
        record(dict(type="end", peak_driver_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase2-storage.json"))
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    asyncio.run(main(parser.parse_args()))
