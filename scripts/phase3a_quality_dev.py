"""Run the nine preregistered Phase 3A development cases, with paired CUDA diagnostics."""

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import time


TASKS = ("qasper", "passage_retrieval_en", "qmsum")
SEED = 417
CONTEXT_LIMIT = 4096
MAX_GENERATED = 128
CHUNK = 256
HOLE_SIZE = 16
DEV_GROUPS = 20
SEALED_GROUPS = 40
PILOT_GROUPS = 3


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def history_sets(paths):
    groups = defaultdict(set)
    records = defaultdict(set)
    sources = []
    schemas = set()
    for path in paths:
        count = 0
        for row in read_rows(path):
            if row["type"] == "task":
                task, group = row["task"], row["context_digest"]
            elif row["type"] == "sample":
                task, group = row["dataset"], row["document"]
            else:
                continue
            if task in TASKS:
                schemas.add(row["type"])
                groups[task].add(group)
                records[task].add(row["record_id"])
                count += 1
        if count == 0:
            raise ValueError(f"no supported historical records in {path.name}")
        sources.append({"file": path.name, "sha256": sha256(path), "historical_rows": count})
    if schemas != {"task", "sample"} or any(not records[task] for task in TASKS):
        raise ValueError("supply both Phase 2 and Phase 2.5 history covering all pilot datasets")
    return groups, records, sources


def select_development_cases(paths, histories):
    by_task = {path.stem: path for path in paths}
    if len(paths) != len(TASKS) or set(by_task) != set(TASKS):
        raise ValueError("supply exactly qasper.jsonl, passage_retrieval_en.jsonl and qmsum.jsonl")
    excluded_groups, excluded_records, historical_sources = history_sets(histories)
    selected, plan = [], {}
    for task in TASKS:
        path = by_task[task]
        resolution = {}
        matched_historical_records = set()
        for row in read_rows(path):
            group = hashlib.sha256(row["context"].encode()).hexdigest()
            record = row["_id"]
            if record in excluded_records[task]:
                matched_historical_records.add(record)
                excluded_groups[task].add(group)
            if group not in resolution or record < resolution[group]["_id"]:
                resolution[group] = row
        if matched_historical_records != excluded_records[task]:
            raise ValueError(f"historical IDs are absent from pinned source {task}")
        eligible = set(resolution).difference(excluded_groups[task])
        order = sorted(eligible, key=lambda group: (
            hashlib.sha256(f"phase3a-quality-{SEED}:{task}:{group}".encode()).digest(), group))
        if len(order) < DEV_GROUPS:
            raise ValueError(f"insufficient document groups for the preregistered development pool in {task}")
        development = order[:DEV_GROUPS]
        selected.extend((task, group, resolution[group]) for group in development[:PILOT_GROUPS])
        plan[task] = {
            "sha256": sha256(path),
            "eligible_groups": len(eligible),
            "excluded_groups": len(set(resolution).intersection(excluded_groups[task])),
            "development_group_ids": development,
            "pilot_record_ids": [resolution[group]["_id"] for group in development[:PILOT_GROUPS]],
            "test_target_groups": SEALED_GROUPS,
            "reserved_test_groups_available": min(SEALED_GROUPS, len(order) - DEV_GROUPS),
            "test_split_feasible": len(order) >= DEV_GROUPS + SEALED_GROUPS,
        }
    return selected, plan, historical_sources


def timed(device, action):
    import torch

    torch.cuda.synchronize(device)
    started = time.perf_counter()
    value = action()
    torch.cuda.synchronize(device)
    return value, (time.perf_counter() - started) * 1000


def task_score(task, prediction, answers, rouge):
    from scripts.check_longbench import score

    if task != "qmsum":
        return max(score(task, prediction, answer) for answer in answers)
    values = []
    for answer in answers:
        try:
            values.append(rouge.get_scores([prediction], [answer], avg=True)["rouge-l"]["f"])
        except ValueError:
            values.append(0.0)  # Official scorer returns zero for empty or unusable text.
    return max(values)


def evaluate(model, tokenizer, templates, identity_digest, device, eos, rouge, cases, emit,
             *, split="development", scorer=task_score, recover=None):
    import torch

    from scripts.phase25_drift import comparison, prefill, rel_error
    from scripts.phase25_quality import generate
    from src.kv_cache.replay import CacheIdentity, replay

    repairer = recover or replay

    def compare(ref_free, ref_aligned, reference, forced, free):
        delta = comparison(reference, ref_aligned, ref_free, forced, free)
        return {
            "whole_match": ref_free == free,
            "first_fork_zero_based": delta["first_free_fork"],
            "teacher_agreement": delta["forced_agreement"],
            "kl": delta["kl"],
            "delta_nll": delta["delta_nll"],
        }

    def single(task, group, row):
        query = templates[task].format(**row)
        tokens = tokenizer.apply_chat_template([{"role": "user", "content": query}], tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False)
        raw_count = len(tokens)
        if raw_count > CONTEXT_LIMIT:
            half = CONTEXT_LIMIT // 2
            tokens = tokens[:half] + tokens[-(CONTEXT_LIMIT - half):]
        if len(tokens) <= HOLE_SIZE * 2:
            raise ValueError("prompt too short for the fixed middle hole")
        ids = torch.tensor([tokens], device=device)
        prefix, last = ids[:, :-1], ids[:, -1:]
        middle = len(tokens) // 2
        positions = list(range(middle, middle + HOLE_SIZE))
        ident = CacheIdentity.of(identity_digest, prefix, model.dtype)

        (reference, reference_logits), full_ms = timed(
            device, lambda: generate(model, ids, None, MAX_GENERATED, eos))
        original, source_ms = timed(device, lambda: prefill(model, prefix))

        def decode(pairs):
            (free, logits), free_ms = timed(
                device, lambda: generate(model, last, pairs, MAX_GENERATED, eos))
            if free == reference:
                return free, logits, free_ms, None
            (_, aligned), forced_ms = timed(
                device, lambda: generate(model, last, pairs, MAX_GENERATED, eos, forced=reference))
            return free, aligned, free_ms, forced_ms

        matched, matched_logits, matched_ms, matched_forced_ms = decode(original)

        def sample(method, free, aligned, free_ms, aligned_ms, ready_ms=None, replay_ms=None, kv_l2=None):
            prediction = tokenizer.decode(free, skip_special_tokens=True)
            emit(type="sample", status="ok", split=split, dataset=task, document=group,
                 record_id=row["_id"], method=method, prompt_tokens=len(tokens), original_prompt_tokens=raw_count,
                 generated_tokens=len(free), tokens=free, score=scorer(task, prediction, row["answers"], rouge),
                 vs_full=compare(reference, reference_logits, reference, aligned, free),
                 vs_matched=compare(matched, matched_logits, reference, aligned, free),
                 aligned_steps=len(reference), free_generation_wall_ms=free_ms,
                 teacher_forced_wall_ms=aligned_ms, cache_preparation_wall_ms=ready_ms,
                 replay_wall_ms=replay_ms, hole_positions=positions if replay_ms is not None else None,
                 kv_key_value_l2=kv_l2)

        sample("full_prefill", reference, reference_logits, full_ms, None)
        sample("matched_full_hit", matched, matched_logits, matched_ms, matched_forced_ms, source_ms)
        chunked, chunked_ms = timed(device, lambda: prefill(model, prefix, chunk=CHUNK))
        sample("chunked_prefill_256", *decode(chunked), ready_ms=chunked_ms)
        del chunked
        repaired, recovery_ms = timed(device, lambda: repairer(model, prefix, original, positions, ident, ident))
        kv_delta = [rel_error(old[..., positions, :], new[..., positions, :])
                    for a, b in zip(original, repaired) for old, new in zip(a, b)]
        sample("query_hole", *decode(repaired), ready_ms=source_ms, replay_ms=recovery_ms, kv_l2=kv_delta)

    failed = 0
    for task, group, row in cases:
        try:
            single(task, group, row)
        except Exception as error:
            failed += 1
            emit(type="failure", status="failed", split=split, dataset=task,
                 document=group, record_id=row["_id"], error_type=type(error).__name__, message=str(error))
    return failed


def run(args):
    cases, plan, sources = select_development_cases(args.dataset, args.history)
    with args.output.open("x", encoding="utf-8") as result:
        def emit(**row):
            result.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            result.flush()

        emit(type="selection", split="development", pilot_only=True, seed=SEED, commit=args.commit,
             datasets=plan, history_sources=sources, templates_sha256=sha256(args.templates),
             context_limit=CONTEXT_LIMIT, max_generated_tokens=MAX_GENERATED, chunk=CHUNK, hole_size=HOLE_SIZE,
             group_identity="sha256 of exact source context", representative="lexicographic minimum record ID")
        if args.plan_only:
            return 0
        started = time.perf_counter()
        try:
            import torch
            import transformers
            from rouge import Rouge
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from scripts.phase25_drift import tensor_snapshot

            torch.set_num_threads(2)
            torch.manual_seed(SEED)
            device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.reset_peak_memory_stats(device)
            startup = time.perf_counter()
            manifest, files = tensor_snapshot(args.model)
            model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                         dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(device)
            if model.config.model_type != "qwen3":
                raise ValueError("the development pilot is pinned to Qwen3")
            tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
            templates = json.loads(args.templates.read_text(encoding="utf-8"))
            eos = model.generation_config.eos_token_id
            eos = {eos} if isinstance(eos, int) else set(eos or [])
            emit(type="runtime", pid=os.getpid(), model=args.model.name, model_manifest=manifest,
                 model_files=files, dtype="bf16", attention="sdpa", torch=str(torch.__version__),
                 transformers=transformers.__version__, rouge=importlib.metadata.version("rouge"),
                 gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                 setup_wall_seconds=time.perf_counter() - startup,
                 timing="synchronized diagnostic wall time including CPU logit copies; no benchmark TTFT")
            with torch.inference_mode():
                failed = evaluate(model, tokenizer, templates, manifest, device, eos, Rouge(), cases, emit)
            emit(type="end", offered_cases=len(cases), failed_cases=failed,
                 wall_seconds=time.perf_counter() - started, peak_gpu_bytes=torch.cuda.max_memory_allocated(device),
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            return int(failed > 0)
        except Exception as error:
            emit(type="failure", status="failed", error_type=type(error).__name__, message=str(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--history", type=Path, action="append", required=True)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.model is None and not args.plan_only:
        parser.error("--model is required for a CUDA run")
    raise SystemExit(run(args))
