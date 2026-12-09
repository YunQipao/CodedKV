"""Estimate temporal prefix-sharing opportunities from published Mooncake IDs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def analyze(path):
    data = path.read_bytes()
    rows = sorted((json.loads(line) for line in data.splitlines()), key=lambda row: row["timestamp"])
    windows = (25,100,500)
    counters = {window:Counter() for window in windows}
    latest = {}
    for row in rows:
        stamp = row["timestamp"]
        # A partial last block could end before the missing Query.
        # Keep at least one input token beyond the shared full blocks.
        max_blocks = (row["input_length"]-1)//512
        prefixes = [tuple(row["hash_ids"][:i]) for i in range(1,min(len(row["hash_ids"]),max_blocks)+1)]
        for window in windows:
            shared = next((len(prefix) for prefix in reversed(prefixes)
                           if prefix in latest and stamp-latest[prefix] <= window), 0)
            counters[window]["any"] += shared > 0
            counters[window]["ge_4k"] += shared >= 8
            if row["input_length"] >= 8192:
                counters[window]["input_ge_8k"] += 1
                counters[window]["ge_4k_with_input_ge_8k"] += shared >= 8
        latest.update(dict.fromkeys(prefixes,stamp))
    return dict(trace=path.name,sha256=hashlib.sha256(data).hexdigest(),requests=len(rows),
                previous_request_with_prefix={window:dict(counts) for window,counts in counters.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces",type=Path,nargs="+")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--commit",required=True)
    args=parser.parse_args()
    with args.output.open("x") as out:
        json.dump(dict(commit=args.commit,mode="trace opportunity; no model or cache feedback",
                       traces=[analyze(path) for path in args.traces]),out,indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
