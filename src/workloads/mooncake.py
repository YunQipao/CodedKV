"""Group FAST'25 public hash traces without splitting non-ubiquitous prefixes."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

BLOCK = 512
COMMON_FRACTION = .05


def source_rows(source):
    with source.open() as lines:
        for item in map(json.loads, lines):
            hashes = tuple(item["hash_ids"][:item["input_length"] // BLOCK])
            yield item, hashes


def prefixes(hashes):
    return (hashes[:length] for length in range(1, len(hashes) + 1))


def common_prefixes(sources):
    counts = collections.Counter()
    count = 0
    for source in sources:
        for _, hashes in source_rows(source):
            counts.update(prefixes(hashes))
            count += 1
    return {prefix for prefix, frequency in counts.items() if frequency >= count * COMMON_FRACTION}


def partition(group, seed):
    value = int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8], "big") % 100
    return "calibration" if value < 60 else "validation" if value < 80 else "test"


def load(source, seed, common):
    for index, (item, hashes) in enumerate(source_rows(source)):
        first_distinct = next((prefix for prefix in prefixes(hashes) if prefix not in common), None)
        group = f"root:{first_distinct}" if first_distinct else "common_only"
        yield {
            "index": index, "source": source.stem, "group": group,
            "partition": partition(group, seed) if first_distinct else "excluded_common_only",
            "arrival_ms": int(item["timestamp"]), "input_tokens": int(item["input_length"]),
            "output_tokens": int(item["output_length"]), "block_hashes": hashes,
        }


def audit(sources, output, seed):
    common = common_prefixes(sources)
    assignments = {}
    summaries = {}
    for source in sources:
        count, in_scope = collections.Counter(), collections.Counter()
        for row in load(source, seed, common):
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
    output.write_text(json.dumps({"seed": seed, "split_group": "first non-ubiquitous prefix across sources",
                                  "common_fraction": COMMON_FRACTION, "common_prefixes": len(common),
                                  "groups": len(assignments), "files": summaries}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=4096)
    args = parser.parse_args()
    audit(args.traces, args.output, args.seed)
