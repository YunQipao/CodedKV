"""Paired read policies, timing anatomy, connections and byte-exact ISA-L profiling."""
import argparse
import asyncio
import json
from pathlib import Path
import random
import resource
import time

from src.coding.isal import Codec, Manifest, Shard, VerifiedStripe, digest
from src.storage.persistent import persistent_nodes
from src.storage.read_policy import layout, retrieve


def profile_codec(library, emit):
    rng = random.Random(4096)
    for mode, n, k in (("xor",4,3), ("rs",6,4), ("rs",10,8)):
        codec = Codec(library, n, k, mode)
        for size in (65536, 262144, 1048576, 2097152):
            originals = [rng.randbytes(size) for _ in range(k)]
            manifest, shards = codec.encode("profile", originals)
            packets = [(s.index, bytes(s.payload)) for s in shards[1:k+1]]
            scratch = [bytearray(size)]
            for repeat in range(7):
                time_ns = {}
                started = time.perf_counter_ns()
                parity = [bytearray(size) for _ in range(n-k)]
                time_ns["allocate"] = time.perf_counter_ns()-started
                started = time.perf_counter_ns()
                codec.apply(originals, parity, codec.encode_tables)
                time_ns["kernel"] = time.perf_counter_ns()-started
                started = time.perf_counter_ns()
                fingerprints = tuple(digest(x) for x in (*originals, *parity))
                time_ns["sha"] = time.perf_counter_ns()-started
                started = time.perf_counter_ns()
                meta = Manifest("profile", n, k, mode, size, fingerprints)
                time_ns["manifest"] = time.perf_counter_ns()-started
                started = time.perf_counter_ns()
                payload = b"".join(parity)
                time_ns["contiguous_serialization"] = time.perf_counter_ns()-started
                assert meta == manifest and len(payload) == size*(n-k)
                emit(type="codec", mode=mode, n=n, k=k, size=size, repeat=repeat,
                     method="encode_readonly", phase_ns=time_ns)
                for optim in ("legacy", "once", "once_reuse"):
                    started = time.perf_counter_ns()
                    if optim == "legacy":
                        raw = [Shard(i, "profile", bytearray(p)) for i,p in packets]
                        stage = time.perf_counter_ns()
                        assert all(digest(s.payload) == manifest.digests[s.index] for s in raw)
                        dup = time.perf_counter_ns()-stage
                        recovered = codec.recover(manifest, raw, "profile")
                        phases = {"duplicate_sha": dup}
                        recovered = dict(enumerate(recovered))
                    else:
                        receiver = VerifiedStripe(codec, manifest, "profile")
                        for i, packet in packets:
                            assert receiver.accept(i, packet)
                        recovered = receiver.recover(scratch if optim=="once_reuse" else None)
                        phases = receiver.time_ns
                    wall = time.perf_counter_ns()-started
                    assert recovered[0] == originals[0]
                    emit(type="codec", mode=mode, n=n, k=k, size=size, repeat=repeat,
                         method=optim, phase_ns=phases, wall_ns=wall)


async def probe_connections(storage, emit):
    common = [(key, 0, False) for key in sorted(storage[0])[:4]]
    for reuse in (False, True):
        async with persistent_nodes(storage[:1], reuse=reuse) as lanes:
            for count in (1,4):
                for repeat in range(32):
                    lane = lanes[0][0]
                    started = time.monotonic_ns()
                    if count == 4:
                        receipts = await lane.batch(common, asyncio.Event())
                    else:
                        receipts = []
                        for entry in common:
                            receipts.extend(await lane.batch([entry], asyncio.Event()))
                    assert all(r.payload == storage[0][key] for (key,_,_),r in zip(common,receipts))
                    emit(type="transport", reuse=reuse, batch=count, repeat=repeat,
                         latency_ms=(time.monotonic_ns()-started)/1e6,
                         total_bytes=sum(len(x.payload) for x in receipts))


async def main(args):
    cfg = json.loads(args.config.read_text())
    rng = random.Random(cfg["data_seed"])
    codec = Codec(args.library, cfg["nodes"], cfg["k"])
    data = [[rng.randbytes(cfg["shard_bytes"]) for _ in range(codec.k)] for _ in range(cfg["objects"])]
    loop = asyncio.get_running_loop()
    started = time.perf_counter()
    with args.output.open("x") as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")

        emit(type="metadata", config=cfg, commit=args.commit, sha="SHA-256",
             store="single-host loopback TCP, per-node asynchronous server lock")
        profile_codec(args.library, emit)
        storage, _, _ = layout(codec, data, "any_k", 101)
        await probe_connections(storage, emit)
        for seed, split in zip(cfg["seeds"], cfg["partitions"]):
            for method in cfg["methods"]:
                storage, objects, stored = layout(codec, data, method, seed)
                emit(type="layout", method=method, seed=seed, partition=split, stored_bytes=stored,
                     original_bytes=cfg["objects"]*cfg["shard_bytes"]*codec.k,
                     placements=[obj.placements for obj in objects])
                async with persistent_nodes(storage) as lanes:
                    for case in cfg["scenarios"]:
                        sampler = random.Random(seed)
                        hosts = sampler.sample(range(codec.n), codec.n)
                        slow = {host:8 for host in hosts[:case["slow_count"]]}
                        absent = set(hosts[:case["missing_count"]])
                        choices = sampler.choices(range(len(data)),
                            weights=[(i+1)**(-case["zipf"]) for i in range(len(data))], k=cfg["requests"]+8)
                        origin = loop.time()
                        burst = case["burst"]

                        async def offered(index, key):
                            target = index//burst * burst * case["interval_ms"]
                            await asyncio.sleep(max(0., origin+target/1000-loop.time()))
                            jitter = max(0., (loop.time()-origin)*1000-target)
                            result = await retrieve(lanes,codec,objects[key],method,slow,absent,
                                                    timeout_ms=cfg["timeout_ms"],hedge_ms=cfg["hedge_ms"])
                            physical = await result.drain()
                            ok = len(result.originals)==codec.k
                            if ok and index % 13 == 0:
                                assert all(result.originals[i]==data[key][i] for i in range(codec.k))
                            return dict(type="request", seed=seed, partition=split, method=method,
                                case=case["name"], index=index, warmup=index<8, key=key,
                                offered_ms=target, jitter_ms=jitter, initial=result.initial,
                                slow=slow, absent=sorted(absent), success=ok, decoded=result.decoded,
                                latency_ms=(result.ready_ns-result.begun_ns)/1e6+jitter,
                                decision_ms=(result.decided_ns-result.begun_ns)/1e6,
                                recovery_ns=result.sha_timing_ns, transfers=physical)

                        current = await asyncio.gather(*(offered(i,k) for i,k in enumerate(choices)))
                        for row in current:
                            emit(**row)
                        out.flush()
        emit(type="end", wall_s=time.perf_counter()-started,
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/phase25_storage.json"))
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", required=True)
    asyncio.run(main(p.parse_args()))
