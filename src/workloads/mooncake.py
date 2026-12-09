"""Normalize FAST'25 public hash traces and split by shared first prefix block."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

BLOCK = 512


def prefix_group(row, source, index):
    ids = row["hash_ids"]
    return f"root:{ids[0]}" if ids else f"uncached:{source}:{index}"


def partition(group, seed):
    value = int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8], "big") % 100
    return "calibration" if value < 60 else "validation" if value < 80 else "test"


def load(source, seed):
    with source.open() as rows:
        for index, line in enumerate(rows):
            item = json.loads(line)
            group = prefix_group(item, source.stem, index)
            yield {
                "index": index, "source": source.stem, "group": group,
                "partition": partition(group, seed), "arrival_ms": int(item["timestamp"]),
                "input_tokens": int(item["input_length"]), "output_tokens": int(item["output_length"]),
                "block_hashes": item["hash_ids"][:item["input_length"] // BLOCK],
            }


def audit(sources, output, seed):
    assignments = {}
    summaries = {}
    for source in sources:
        count, in_scope = collections.Counter(), collections.Counter()
        for row in load(source, seed):
            group, split = row["group"], row["partition"]
            if group in assignments and assignments[group] != split:
                raise ValueError("prefix group assigned to multiple splits")
            assignments[group] = split
            count[split] += 1
            if 1024 <= row["input_tokens"] <= 4096:
                in_scope[split] += 1
        summary = {"rows": dict(count), "eligible_1k_to_4k": dict(in_scope)}
        with source.open("rb") as f:
            summary["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        summaries[source.name] = summary
    output.write_text(json.dumps({"seed": seed, "split_group": "first prefix block across sources",
                                  "groups": len(assignments), "files": summaries}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=4096)
    args = parser.parse_args()
    audit(args.traces, args.output, args.seed)
