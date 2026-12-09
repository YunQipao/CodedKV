"""Measure warm DRAM copies and warm filesystem reads on the experiment host."""
import argparse
import json
import os
from pathlib import Path
import random
import resource
import tempfile
import time


def run(directory, output, commit):
    seed = 4096
    rng = random.Random(seed)
    with tempfile.TemporaryFile(dir=directory) as source, output.open("w") as target:
        data = rng.randbytes(16 * 1024 * 1024)
        source.write(data)
        source.flush()
        os.fsync(source.fileno())
        view = memoryview(data)
        for size in (16384, 65536, 262144, 1048576):
            result = memoryview(bytearray(size))
            blocks = len(data) // size
            for mode in ("sequential", "random"):
                for repetition in range(5):
                    positions = [(i % blocks if mode == "sequential" else rng.randrange(blocks))
                                 * size for i in range(128)]
                    for tier in ("dram_copy", "warm_file_pread"):
                        values = []
                        for position in positions:
                            start = time.perf_counter_ns()
                            if tier == "dram_copy":
                                result[:] = view[position:position+size]
                            else:
                                result[:] = os.pread(source.fileno(), size, position)
                            values.append((time.perf_counter_ns() - start) / 1000)
                        if result != view[position:position+size]:
                            raise RuntimeError("read verification failed")
                        target.write(json.dumps(dict(commit=commit, seed=seed, bytes=size, mode=mode,
                            repetition=repetition, tier=tier, samples_us=values,
                            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    run(args.directory, args.output, args.commit)
