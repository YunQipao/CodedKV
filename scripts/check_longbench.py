"""Small paired LongBench quality check with pinned templates and deterministic groups."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import string
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.run_model import file_sha
from src.coding.isal import Codec
from src.kv_cache.replay import CacheIdentity, cache_pairs, dynamic_cache, replay
from src.workloads.mooncake import partition


def normalized(text):
    text = "".join(char for char in text.lower() if char not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score(task, prediction, answer):
    if task == "passage_retrieval_en":
        number = re.search(r"Paragraph (\d+)", answer).group(1)
        found = re.findall(r"\d+", prediction)
        return sum(value == number for value in found) / len(found) if found else 0.
    output, target = normalized(prediction), normalized(answer)
    overlaps = sum((Counter(output) & Counter(target)).values())
    return 2 * overlaps / (len(output) + len(target)) if overlaps else 0.


def cases(dataset, count, seed):
    values = []
    with dataset.open() as f:
        for row in map(json.loads, f):
            group = hashlib.sha256(row["context"].encode()).hexdigest()
            if partition(group, seed) == "test":
                order = hashlib.sha256(f"{seed}:{row['_id']}".encode()).digest()
                values.append((order, group, row))
    return sorted(values, key=lambda value: value[0])[:count]


def generate(model, ids, cache, max_tokens, eos):
    predicted = []
    for _ in range(max_tokens):
        result = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        ids = result.logits[:, -1, :].argmax(-1).reshape(1, 1)
        current = ids.item()
        if current in eos:
            break
        predicted.append(current)
    return predicted


def bit_exact_kv(pairs, library):
    blocks = [
        b"".join(tensor[..., i * 16:(i + 1) * 16, :].contiguous().view(torch.uint8).cpu().numpy().tobytes()
                 for pair in pairs for tensor in pair)
        for i in range(4)
    ]
    results = []
    for n, k, mode in ((4, 3, "xor"), (6, 4, "rs")):
        codec = Codec(library, n, k, mode)
        originals = blocks[:k]
        manifest, shards = codec.encode("longbench-original", originals)
        output = codec.recover(manifest, shards[1:k+1], manifest.identity)
        assert output == originals
        results.append(dict(mode=mode, n=n, k=k, shard_bytes=len(originals[0]), byte_exact=True))
    return results


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    templates = json.loads(args.templates.read_text())
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    results = []
    first = True
    for dataset in args.dataset:
        task = dataset.stem
        for _, group, row in cases(dataset, args.samples, args.seed):
            text = templates[task].format(**row)
            tokens = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False)
            original_len = len(tokens)
            if len(tokens) > args.context:
                half = args.context // 2
                tokens = tokens[:half] + tokens[-(args.context - half):]
            ids = torch.tensor([tokens], device="cuda")
            prefix = ids[:, :-1]
            position = len(tokens) // 2
            indices = list(range(position, min(position + 16, prefix.shape[1])))
            identity = CacheIdentity.of(args.revision, prefix, model.dtype)
            cached = cache_pairs(model.model(input_ids=prefix, use_cache=True).past_key_values)
            repaired = replay(model, prefix, cached, indices, identity, identity)
            variants = {
                "no_cache": (ids, None), "full_hit": (ids[:, -1:], dynamic_cache(cached)),
                "query_hole": (ids[:, -1:], dynamic_cache(repaired)),
            }
            answers = {}
            for method, (query, cache) in variants.items():
                predicted = generate(model, query, cache, args.tokens, eos)
                answer = tokenizer.decode(predicted, skip_special_tokens=True).splitlines()
                answers[method] = (predicted, max(score(task, answer[0] if answer else "", expected)
                                                 for expected in row["answers"]))
            reference = answers["no_cache"][0]
            for method, (actual, value) in answers.items():
                results.append(dict(type="task", task=task, split="test", record_id=row["_id"],
                                    context_digest=group, context=len(tokens), original_tokens=original_len,
                                    method=method, score=value, generated=len(actual),
                                    generation_exact=actual == reference))
            if first:
                results.extend(dict(type="real_kv_ec", **item)
                               for item in bit_exact_kv(cached, args.library.resolve()))
                first = False
    results.insert(0, dict(type="metadata", seed=args.seed, revision=args.revision,
                           code_commit=args.commit, pid=os.getpid(), context_limit=args.context,
                           max_generated_tokens=args.tokens, templates_sha256=file_sha(args.templates),
                           datasets={path.name: file_sha(path) for path in args.dataset}))
    results.append(dict(type="end", wall_seconds=time.perf_counter() - started,
                        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    with args.output.open("w") as target:
        for row in results:
            target.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=4096)
    run(parser.parse_args())
