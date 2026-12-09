#!/usr/bin/env python3
"""Greedy b=1 correctness and latency smoke using one pinned HF executor."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.kv_cache.cake import bidirectional_cache
from src.kv_cache.replay import CacheIdentity, cache_pairs, dynamic_cache, replay


def sync():
    torch.cuda.synchronize()


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1e3


def metrics(reference, actual, positions, ref_logits, logits, ref_ids, ids):
    dot = square_ref = square_new = square_diff = 0.
    for ref_pair, pair in zip(reference, actual):
        for a, b in zip(ref_pair, pair):
            a = a[..., positions, :].float().flatten()
            b = b[..., positions, :].float().flatten()
            dot += torch.dot(a, b).item()
            square_ref += torch.dot(a, a).item()
            square_new += torch.dot(b, b).item()
            difference = a - b
            square_diff += torch.dot(difference, difference).item()
    log_p, log_q = (F.log_softmax(values, dim=-1) for values in (ref_logits, logits))
    targets = torch.tensor(ref_ids, device=log_q.device)
    rows = torch.arange(len(ref_ids), device=log_q.device)
    return {
        "kv_relative_l2": (square_diff / square_ref) ** .5,
        "kv_cosine": dot / (square_ref * square_new) ** .5,
        "logits_kl": (log_p.exp() * (log_p - log_q)).sum(-1).mean().item(),
        "delta_nll": (log_p[rows, targets] - log_q[rows, targets]).mean().item(),
        "greedy_agreement": sum(a == b for a, b in zip(ref_ids, ids)) / len(ref_ids),
    }


def passes(result, limits):
    return (
        result["kv_relative_l2"] <= limits["kv_relative_l2"]
        and result["kv_cosine"] >= limits["min_kv_cosine"]
        and result["logits_kl"] <= limits["max_kl"]
        and abs(result["delta_nll"]) <= limits["max_abs_delta_nll"]
        and result["greedy_agreement"] >= limits["min_greedy_agreement"]
    )


def model_request(model, ids, pairs, method, positions, identity, output_count,
                  forced_ids=None, fault=None, retain_cache=False, host_pairs=None):
    sync()
    start = time.perf_counter()
    start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start_event.record()
    sequence_start = ids.shape[1] - 1
    recovery_ms = 0.
    transferred_bytes = 0
    cake_tokens = None
    if method == "no_cache":
        cache = None
        sequence_start = 0
    else:
        if method == "prefix_only":
            sequence_start = positions[0]
            pairs = tuple((k[..., :sequence_start, :], v[..., :sequence_start, :])
                          for k, v in pairs)
        elif method == "direct_read_h2d":
            pairs = tuple((k.to(ids.device, non_blocking=True), v.to(ids.device, non_blocking=True))
                          for k, v in host_pairs)
            transferred_bytes = sum(t.nbytes for pair in host_pairs for t in pair)
            sync()
            recovery_ms = elapsed_ms(start)
        elif method == "cake_like":
            pairs, cake_tokens, transferred_bytes = bidirectional_cache(model, ids[:, :-1], host_pairs, 256)
            sync()
            recovery_ms = elapsed_ms(start)
        elif method == "query_hole":
            pairs = replay(model, ids[:, :-1], pairs, positions, identity, identity, fault)
            sync()
            recovery_ms = elapsed_ms(start)
        cache = dynamic_cache(pairs)
    initial = model(input_ids=ids[:, sequence_start:], past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
    cache = initial.past_key_values
    token_logits = initial.logits[:, -1, :].float()
    first = token_logits.argmax(-1).item()
    ttft_ms = elapsed_ms(start)
    output = [first]
    logit_rows = [token_logits]
    token_timings = []
    prompt_cache = cache_pairs(cache) if retain_cache else None
    for index in range(1, output_count):
        step_start = time.perf_counter()
        previous = forced_ids[index - 1] if forced_ids else output[-1]
        new_token = torch.tensor([[previous]], device=ids.device)
        step = model(input_ids=new_token, past_key_values=cache,
                     use_cache=True, logits_to_keep=1)
        token_logits = step.logits[:, -1, :].float()
        output.append(token_logits.argmax(-1).item())
        logit_rows.append(token_logits)
        token_timings.append(elapsed_ms(step_start))
    end_event.record()
    sync()
    end_to_end_ms = elapsed_ms(start)
    return output, torch.cat(logit_rows), prompt_cache, {
        "ttft_ms": ttft_ms, "tpot_ms": sum(token_timings) / len(token_timings),
        "token_step_ms": token_timings, "end_to_end_ms": end_to_end_ms,
        "recovery_ms": recovery_ms, "cuda_stream_elapsed_ms": start_event.elapsed_time(end_event),
        "bytes_read": transferred_bytes, "cake_computed_tokens": cake_tokens,
    }


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main(args):
    config = json.loads(args.config.read_text())
    if args.length:
        config["context_lengths"] = args.length
    torch.set_num_threads(2)
    torch.manual_seed(config["seed"])
    randomizer = random.Random(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    def record(row):
        with args.output.open("a", encoding="utf8") as output:
            output.write(json.dumps(row, allow_nan=False) + "\n")

    record({"type": "start", "code_commit": args.code_commit, "pid": os.getpid(),
            "model": args.model.name, "revision": args.revision, "config": config,
            "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name()})
    fingerprint_start = time.perf_counter()
    file_hashes = {path.name: file_sha(path) for path in sorted(args.model.iterdir())
                   if path.is_file() and path.suffix in (".json", ".txt", ".safetensors")}
    identity_digest = hashlib.sha256(json.dumps(file_hashes, sort_keys=True).encode()).hexdigest()
    fingerprint_ms = elapsed_ms(fingerprint_start)
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval().to("cuda")
    sync()
    record({"type": "load", "manifest_sha256": identity_digest, "files": file_hashes,
            "fingerprint_ms": fingerprint_ms, "model_and_tokenizer_load_ms": elapsed_ms(load_start),
            "model_gpu_allocated_bytes": torch.cuda.memory_allocated()})
    all_passed = True
    for length in config["context_lengths"]:
        generator = torch.Generator().manual_seed(config["seed"] + length)
        ids = torch.randint(100, min(32000, tokenizer.vocab_size), (1, length),
                            generator=generator).to("cuda")
        prefix = ids[:, :-1]
        identity = CacheIdentity.of(identity_digest, prefix, model.dtype)
        original = cache_pairs(model.model(input_ids=prefix, use_cache=True).past_key_values)
        h2d_setup = time.perf_counter()
        host_pairs = tuple((k.cpu().pin_memory(), v.cpu().pin_memory()) for k, v in original)
        common = {"context": length, "kv_bytes": sum(t.nbytes for p in original for t in p)}
        record({"type": "staging", **common, "d2h_pin_ms": elapsed_ms(h2d_setup)})
        count = config["generation_tokens"]
        ref_ids, ref_logits, ref_cache, _ = model_request(
            model, ids, original, "no_cache", [], identity, count, retain_cache=True)
        first_domain = torch.arange(length - 1, device=ids.device)
        full_hit_ids, full_hit_logits, full_hit_cache, _ = model_request(
            model, ids, original, "full_hit", [], identity, count, forced_ids=ref_ids,
            retain_cache=True)
        hit_quality = metrics(ref_cache, full_hit_cache, first_domain, ref_logits, full_hit_logits,
                              ref_ids, full_hit_ids)
        record({"type": "quality", "case": "full_hit", **common, **hit_quality,
                "pass": passes(hit_quality, config["gate"])})
        all_passed &= passes(hit_quality, config["gate"])
        if args.cake:
            cake_ids, cake_logits, cake_cache, _ = model_request(
                model, ids, original, "cake_like", [], identity, count, forced_ids=ref_ids,
                retain_cache=True, host_pairs=host_pairs)
            cake_quality = metrics(ref_cache, cake_cache, first_domain, ref_logits, cake_logits,
                                   ref_ids, cake_ids)
            record({"type": "quality", "case": "cake_like", **common, **cake_quality,
                    "pass": passes(cake_quality, config["gate"])})
            all_passed &= passes(cake_quality, config["gate"])
            del cake_cache
        del ref_cache, full_hit_cache
        for case in config["hole_cases"]:
            positions = [position for fraction, width in case["spans"]
                         for position in range(int(length * fraction), int(length * fraction) + width)]
            case_fields = {**common, "case": case["name"], "hole_tokens": len(positions),
                           "first_hole": positions[0]}
            for fault in (None, "position", "mask"):
                repaired = replay(model, prefix, original, positions, identity, identity, fault)
                forced, replay_logits, _, _ = model_request(
                    model, ids, repaired, "full_hit", positions, identity, count, forced_ids=ref_ids)
                native, _, _, _ = model_request(
                    model, ids, repaired, "full_hit", positions, identity, count)
                check = metrics(original, repaired, positions, ref_logits, replay_logits, ref_ids, native)
                check["teacher_forced_greedy_agreement"] = sum(
                    a == b for a, b in zip(ref_ids, forced)) / count
                good = passes(check, config["gate"])
                untouched = sorted(set(range(length - 1)).difference(positions))
                intact = all(torch.equal(a[..., untouched, :], b[..., untouched, :])
                             for ap, bp in zip(original, repaired) for a, b in zip(ap, bp))
                passed = intact and (not good if fault else good)
                record({"type": "quality", **case_fields, "fault": fault, **check,
                        "retained_equal": intact, "pass": passed})
                all_passed &= passed
                del repaired
            for fault, wrong in (
                ("context", CacheIdentity.of(identity_digest, prefix.roll(1, dims=1), model.dtype)),
                ("revision", CacheIdentity.of("different-model", prefix, model.dtype)),
            ):
                try:
                    replay(model, prefix, original, positions, identity, wrong)
                except ValueError as error:
                    rejected = str(error) == "cache identity mismatch"
                else:
                    rejected = False
                record({"type": "identity_test", **case_fields, "fault": fault, "pass": rejected})
                all_passed &= rejected
            try:
                replay(model, prefix.roll(1, dims=1), original, positions, identity, identity)
            except ValueError as error:
                rejected = str(error) == "cache identity mismatch"
            else:
                rejected = False
            record({"type": "identity_test", **case_fields, "fault": "mismatched_tokens", "pass": rejected})
            all_passed &= rejected
            if not all_passed:
                raise RuntimeError("model correctness gate failed before timing")
            methods = ["no_cache", "full_hit", "direct_read_h2d", "prefix_only", "query_hole"]
            if args.cake:
                methods.append("cake_like")
            for repetition in range(-config["warmups"], config["repeats"]):
                randomizer.shuffle(methods)
                for method in methods:
                    sync()
                    torch.cuda.reset_peak_memory_stats()
                    allocated = torch.cuda.memory_allocated()
                    _, _, _, perf = model_request(
                        model, ids, original, method, positions, identity, count, host_pairs=host_pairs)
                    record({"type": "request", **case_fields, "method": method,
                            "replayed_tokens": {"query_hole": len(positions),
                                                "no_cache": length - 1,
                                                "prefix_only": length - 1 - positions[0]}.get(method, 0),
                            "repeat": repetition, "warmup": repetition < 0, **perf,
                            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "gpu_peak_extra_bytes": torch.cuda.max_memory_allocated() - allocated,
                            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        if args.profile and length == config["context_lengths"][0]:
            positions = list(range(length // 2, length // 2 + 16))
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities) as profiler:
                replay(model, prefix, original, positions, identity, identity)
                sync()
            kernels = [event.device_time_total for event in profiler.events()
                       if event.device_type == torch.autograd.DeviceType.CUDA]
            record({"type": "profile", **common, "method": "query_hole",
                    "cuda_event_count": len(kernels), "cuda_activity_sum_ms": sum(kernels) / 1000})
        del original, host_pairs, ref_logits
        gc.collect()
    record({"type": "end", "wall_ms": elapsed_ms(started), "pass": all_passed,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/phase2-smoke.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--length", type=int, action="append")
    parser.add_argument("--cake", action="store_true")
    parser.add_argument("--profile", action="store_true")
    with torch.inference_mode():
        main(parser.parse_args())
