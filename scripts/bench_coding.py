"""ISA-L CPU kernels and checked whole-stripe operations."""
import argparse
import csv
from pathlib import Path
import random
import resource
import time

from src.coding.isal import Codec


def run(library, output, commit):
    seed = 4096
    rng = random.Random(seed)
    with output.open("w", newline="") as target:
        fields = ["commit", "seed", "mode", "n", "k", "shard_bytes", "method", "repeat",
                  "iterations", "mean_us", "input_gbps", "extra_buffer_bytes", "peak_rss_kib"]
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for n, k, mode in ((4, 3, "xor"), (4, 3, "rs"), (6, 4, "rs"), (10, 8, "rs")):
            codec = Codec(library, n, k, mode)
            for size in (65536, 262144, 1048576):
                originals = [rng.randbytes(size) for _ in range(k)]
                manifest, shards = codec.encode("microbenchmark", originals)
                inputs = [s.payload for s in shards[:k]]
                outputs = [bytearray(size) for _ in range(n - k)]
                decode_shards = shards[1:k + 1]
                decode_inputs = [s.payload for s in decode_shards]
                decode_outputs = [bytearray(size)]
                decode_tables = codec.recovery_tables([s.index for s in decode_shards], [0])
                operations = [
                    ("encode_kernel", lambda: codec.apply(inputs, outputs, codec.encode_tables),
                     (n - k) * size + 32 * k * (n - k)),
                    ("decode_kernel", lambda: codec.apply(decode_inputs, decode_outputs, decode_tables),
                     size + 32 * k),
                    ("encode_checked", lambda: codec.encode(manifest.identity, originals), n * size),
                    ("decode_checked", lambda: codec.recover(manifest, decode_shards, manifest.identity),
                     size + 32 * k),
                ]
                for method, operation, extra in operations:
                    operation()
                    for repeat in range(5):
                        iterations = 24 if method.endswith("_kernel") else 6
                        start = time.perf_counter_ns()
                        for _ in range(iterations):
                            operation()
                        elapsed = (time.perf_counter_ns() - start) / iterations
                        writer.writerow(dict(commit=commit, seed=seed, mode=mode, n=n, k=k,
                                             shard_bytes=size, method=method, repeat=repeat,
                                             iterations=iterations, mean_us=elapsed / 1000,
                                             input_gbps=k * size * 8 / elapsed,
                                             extra_buffer_bytes=extra,
                                             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    run(args.library.resolve(), args.output, args.commit)
