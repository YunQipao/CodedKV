"""Summarize Phase 3A live JSONL without merging configurations or quality gates."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean


METRICS = (
    "ttft_ms", "tpot_ms", "e2e_ms", "gpu_queue_ms", "replay_ms", "read_ms",
    "h2d_ms", "admission_cpu_ms", "received_bytes", "after_provisional_bytes",
    "excess_completed_bytes", "selected_late_bytes", "transferred_h2d_bytes",
    "added_originals", "late_validated", "cancelled_before_send", "replay_tokens",
    "first_logit_inf",
)
PAIRED_METRICS = (
    "ttft_ms", "tpot_ms", "gpu_queue_ms", "replay_ms", "admission_cpu_ms",
    "received_bytes", "after_provisional_bytes", "excess_completed_bytes",
    "selected_late_bytes", "final_missing", "replay_tokens",
)
FAMILIES = (("query_fixed", "query_late"), ("hybrid_fixed", "hybrid_late"))


def quantile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    index = int(position)
    next_index = min(index + 1, len(sorted_values) - 1)
    return sorted_values[index] + (sorted_values[next_index] - sorted_values[index]) * (position - index)


def distribution(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95_exploratory": None}
    return {"n": len(values), "mean": mean(values), "p50": quantile(values, .50),
            "p95_exploratory": quantile(values, .95)}


def completed(row):
    return row.get("path") != "failed" and all(
        row.get(metric) is not None for metric in ("ttft_ms", "tpot_ms", "e2e_ms")
    )


def meets_slo(row, config):
    return (completed(row) and row["ttft_ms"] <= config["ttft_slo_ms"]
            and row["tpot_ms"] <= config["tpot_slo_ms"])


def first_top1(row):
    return row.get("first_top1_match", row.get("first_top1_matches"))


def terminal_offset(row):
    finished = row.get("finished_offset_ms")
    if finished is not None:
        return finished
    if completed(row):
        return row["offered_ms"] + row["e2e_ms"]
    return None


def scenario_window(rows, expected):
    ends = [terminal_offset(row) for row in rows]
    if len(rows) != expected or any(end is None for end in ends):
        return None
    elapsed = max(ends) - min(row["offered_ms"] for row in rows)
    return elapsed if elapsed > 0 else None


def summarize_requests(rows, config):
    successful = [row for row in rows if completed(row)]
    top1 = [value for row in successful if (value := first_top1(row)) is not None]
    greedy = [row["matched_greedy_sequence"] for row in successful if row.get("matched_greedy_sequence") is not None]
    n = len(rows)
    passing = sum(meets_slo(row, config) for row in rows)
    path_counts = Counter(row.get("path", "unknown") for row in rows)
    transfer_counts = Counter(receipt["disposition"] for row in rows for receipt in row.get("transfers", ()))
    data_shards = config.get("data_shards", 4)
    used_late_by_kind = Counter()
    for row in rows:
        for receipt in row.get("transfers", ()):
            if receipt.get("late") and receipt.get("chosen"):
                kind = "original" if receipt["shard"] < data_shards else "parity"
                used_late_by_kind[kind] += receipt["bytes"]
    metrics = {name: distribution(row.get(name) for row in rows) for name in METRICS
               if any(row.get(name) is not None for row in rows)}
    return {
        "offered": n, "completed": len(successful), "failed": n - len(successful),
        "completion_fraction_observed": len(successful) / n,
        "joint_slo_passing": passing, "joint_slo_fraction_observed": passing / n,
        "first_top1_matches": sum(top1), "first_top1_compared": len(top1),
        "greedy_sequence_matches": sum(greedy), "greedy_sequence_compared": len(greedy),
        "paths": dict(path_counts), "transfer_dispositions": dict(transfer_counts),
        "request_metrics": metrics,
        "initial_missing": dict(Counter(row["initial_missing"] for row in rows if "initial_missing" in row)),
        "final_missing": dict(Counter(row["final_missing"] for row in rows if "final_missing" in row)),
        "parity_recovery_requests": sum(row.get("parity_decoded", 0) > 0 for row in rows),
        "additional_originals": sum(row.get("added_originals", 0) for row in rows),
        "selected_late_bytes_by_kind": {kind: used_late_by_kind[kind] for kind in ("original", "parity")},
        "bytes": {name: sum(value for row in rows if (value := row.get(name)) is not None)
                  for name in METRICS if name.endswith("_bytes") and name in metrics},
    }


def offered_key(row):
    return row["index"], row["key"], row["context"], row["offered_ms"]


def replay_changes(pairs):
    changed = [(old, new) for old, new in pairs if old.get("path") == "replay" and completed(new)]
    exact = [new for _, new in changed if new.get("path") == "exact"]
    return {
        "replay_to_exact_from_originals": sum(row.get("parity_decoded", 0) == 0 for row in exact),
        "replay_to_exact_using_parity": sum(row.get("parity_decoded", 0) > 0 for row in exact),
        "replay_retained_with_fewer_missing_shards": sum(
            new.get("path") == "replay" and new["final_missing"] < old["final_missing"]
            for old, new in changed
        ),
        "late_increases_missing_shards": sum(new["final_missing"] > old["final_missing"] for old, new in pairs),
        "late_original_shards_added": sum(new.get("added_originals", 0) for _, new in pairs),
    }


def compare_pairs(pairs, config):
    both_done = [(old, new) for old, new in pairs if completed(old) and completed(new)]
    deltas = {}
    for metric in PAIRED_METRICS:
        comparable = both_done if metric in {"ttft_ms", "tpot_ms"} else pairs
        values = [new[metric] - old[metric] for old, new in comparable
                  if old.get(metric) is not None and new.get(metric) is not None]
        if values:
            deltas[metric] = distribution(values)
    return {
        "paired_offered": len(pairs), "both_completed": len(both_done),
        "completion_gains": sum(not completed(old) and completed(new) for old, new in pairs),
        "completion_losses": sum(completed(old) and not completed(new) for old, new in pairs),
        "joint_slo_gains": sum(not meets_slo(old, config) and meets_slo(new, config) for old, new in pairs),
        "joint_slo_losses": sum(meets_slo(old, config) and not meets_slo(new, config) for old, new in pairs),
        "replay_changes": replay_changes(pairs), "paired_late_minus_fixed": deltas,
    }


def paired_scenarios(groups, config):
    paired = []
    for split, seed, case, strategy, deadline in groups:
        if split == "calibration":
            continue
        for fixed, late in FAMILIES:
            if strategy != fixed or (split, seed, case, late, deadline) not in groups:
                continue
            old = groups[split, seed, case, fixed, deadline]
            new = groups[split, seed, case, late, deadline]
            fixed_rows = {offered_key(row): row for row in old}
            late_rows = {offered_key(row): row for row in new}
            pairs = [(fixed_rows[key], late_rows[key]) for key in fixed_rows.keys() & late_rows.keys()]
            expected = config["requests"]
            old_elapsed, new_elapsed = scenario_window(old, expected), scenario_window(new, expected)
            rate_delta = None
            if len(pairs) == expected and old_elapsed is not None and new_elapsed is not None:
                rate_delta = 1_000 * (sum(meets_slo(row, config) for row in new) / new_elapsed
                                      - sum(meets_slo(row, config) for row in old) / old_elapsed)
            contexts = sorted({before["context"] for before, _ in pairs})
            paired.append({
                "split": split, "seed": seed, "case": case, "fixed": fixed, "late": late,
                "fixed_unmatched": len(old) - len(pairs), "late_unmatched": len(new) - len(pairs),
                "paired_deadlines_match": all(before.get("deadline_ms") == after.get("deadline_ms")
                                               for before, after in pairs) if pairs else None,
                "goodput_rps_late_minus_fixed": rate_delta, **compare_pairs(pairs, config),
                "by_context": {length: compare_pairs([p for p in pairs if p[0]["context"] == length], config)
                               for length in contexts},
            })
    return paired


def summarize_source(path):
    payload = path.read_bytes()
    raw_lines = payload.splitlines()
    rows = []
    truncated_tail = False
    for line_number, line in enumerate(raw_lines, 1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if line_number != len(raw_lines) or payload.endswith(b"\n"):
                raise
            truncated_tail = True
    meta = [row for row in rows if row["type"] == "meta"]
    if len(meta) != 1:
        raise ValueError(f"{path.name}: expected exactly one run metadata row")
    config = meta[0]["config"]
    case_config = {case["name"]: case for case in config["cases"]}
    groups = defaultdict(list)
    warm = 0
    for row in rows:
        if row["type"] != "request":
            continue
        if row["warm"]:
            warm += 1
            continue
        split = row["split"]
        deadline = row["deadline_ms"] if split == "calibration" else None
        groups[split, row["seed"], row["case"], row["strategy"], deadline].append(row)

    scenarios = []
    for (split, seed, case, strategy, calibration_deadline), requests in groups.items():
        if len({row["index"] for row in requests}) != len(requests):
            raise ValueError(f"{path.name}: duplicate request index for "
                             f"{split}/{seed}/{case}/{strategy}/{calibration_deadline}")
        summary = summarize_requests(requests, config)
        elapsed = scenario_window(requests, config["requests"])
        rate = 1_000 * summary["joint_slo_passing"] / elapsed if elapsed is not None else None
        contexts = sorted({row["context"] for row in requests})
        scenarios.append({
            "split": split, "seed": seed, "case": case, "strategy": strategy, "load": case_config[case],
            "expected_offered": config["requests"], "scenario_elapsed_ms": elapsed, "goodput_rps": rate,
            "stored_bytes": sorted({row["stored_bytes"] for row in requests if "stored_bytes" in row}),
            "deadline_ms": sorted({row["deadline_ms"] for row in requests if row.get("deadline_ms") is not None}),
            **summary,
            "by_context": {length: summarize_requests([row for row in requests if row["context"] == length], config)
                           for length in contexts},
        })
    end = [row for row in rows if row["type"] == "end"]
    return {
        "file": path.name, "sha256": hashlib.sha256(payload).hexdigest(), "meta": meta[0],
        "has_end_marker": bool(end), "truncated_tail": truncated_tail, "warm_requests": warm,
        "resources": end[-1] if end else None, "scenarios": scenarios,
        "calibration_selections": [row for row in rows if row["type"] in {"selection", "locked_deadline"}],
        "paired_scenarios": paired_scenarios(groups, config),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = {
        "definitions": {
            "offered": "All non-warm request records, including failures, in a trial scenario.",
            "completion": "Generation finished with TTFT, TPOT and end-to-end latency recorded.",
            "joint_slo": "Completed and within both latency SLOs. First-token agreement is separate.",
            "goodput": "Joint-SLO completions per elapsed second from first offer to last terminal event. "
                       "Omitted if the run window cannot be reconstructed or offer records are incomplete.",
            "percentiles": "Linearly interpolated observed samples. Pilot p95s are exploratory.",
            "pairing": "Fixed vs late within the same family, split, layout seed and scenario. "
                       "Pair index, object, context and planned arrival must agree.",
            "replay_attribution": "A replay-to-exact case used originals only or at least one parity recovery. "
                                  "This describes the executed path rather than a counterfactual.",
        },
        "sources": [summarize_source(path) for path in args.source],
    }
    with args.output.open("x") as output:
        json.dump(summary, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
