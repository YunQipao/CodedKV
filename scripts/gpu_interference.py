"""Bounded BF16 matrix workload for a controlled single-GPU contention diagnostic."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

import torch


def run(seconds, output, ready, commit):
    stop = False

    def stop_requested(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, stop_requested)
    torch.manual_seed(4096)
    torch.set_num_threads(1)
    matrices = [torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    result = torch.empty_like(matrices[0])
    torch.mm(*matrices, out=result)
    torch.cuda.synchronize()
    started = time.monotonic()
    iterations = 0
    ready.write_text(str(os.getpid()) + "\n")
    while not stop and time.monotonic() < started + seconds:
        step = time.monotonic()
        for _ in range(12):
            torch.mm(*matrices, out=result)
        torch.cuda.synchronize()
        iterations += 12
        time.sleep(min(.02, time.monotonic() - step))
    output.write_text(json.dumps(dict(code_commit=commit, seed=4096, device=torch.cuda.get_device_name(),
                                      matrix=4096, dtype="bfloat16", process=os.getpid(),
                                      iterations=iterations, elapsed_seconds=time.monotonic() - started,
                                      peak_allocated_bytes=torch.cuda.max_memory_allocated())) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=float, default=130.)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ready", type=Path, required=True)
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    run(args.seconds, args.output, args.ready, args.commit)
