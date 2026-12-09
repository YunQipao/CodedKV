"""Validate the official Mooncake TCP Store data path on one host."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time

from mooncake.store import MooncakeDistributedStore


def main(args):
    version = importlib.metadata.version("mooncake-transfer-engine")
    options = ("127.0.0.1", "P2PHANDSHAKE")
    buffers = 32 * 1024 * 1024
    writer, reader = MooncakeDistributedStore(), MooncakeDistributedStore()
    rng = random.Random(4096)
    with args.output.open("w") as stream:
        def record(row):
            stream.write(json.dumps(row) + "\n")
            stream.flush()
        record(dict(type="metadata", version=version, seed=4096, transport="TCP",
                    writer_and_reader="distinct store clients, same host process", commit=args.commit))
        try:
            for store, global_bytes in ((writer, buffers), (reader, 0)):
                result = store.setup(*options, global_bytes, buffers, "tcp", "", args.address)
                if result:
                    raise RuntimeError(f"setup returned {result}")
            for length in (65536, 262144, 1048576):
                data = rng.randbytes(length)
                expected = hashlib.sha256(data).digest()
                start = time.perf_counter_ns()
                code = writer.put(f"phase2-{length}", data)
                if code:
                    raise RuntimeError(f"put returned {code}")
                record(dict(type="put", bytes=length, latency_us=(time.perf_counter_ns()-start)/1000))
                for i in range(55):
                    start = time.perf_counter_ns()
                    recovered = reader.get(f"phase2-{length}")
                    latency = (time.perf_counter_ns() - start) / 1000
                    good = hashlib.sha256(recovered).digest() == expected
                    record(dict(type="get", bytes=length, warmup=i<5, repeat=i,
                                latency_us=latency, byte_exact=good))
                    if not good:
                        raise RuntimeError("Mooncake returned differing original bytes")
                missing = reader.get("phase2-missing")
                if missing:
                    raise RuntimeError("unexpected hit for absent key")
            record(dict(type="end", pass_=True))
        finally:
            reader.close()
            writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--address", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", required=True)
    main(p.parse_args())
