"""Localize padded replay drift with fixed input and matched same-history references."""
import argparse
from contextlib import nullcontext
import itertools
import json
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM

from scripts.phase25_drift import comparison, tensor_snapshot
from scripts.phase3a_replay_bench import aligned_decode, sync
from src.kv_cache.batch_replay import prepare, run_prepared
from src.kv_cache.replay import CacheIdentity, cache_pairs, replay


def kv_errors(reference, result, selected, positions):
    rows = []
    for layer, (expected, actual) in enumerate(zip(reference, result, strict=True)):
        for kind, ref, got in zip(("K", "V"), expected, actual, strict=True):
            ref = ref.index_select(-2, positions).float()
            got = got.index_select(-2, positions).float()
            diff = (ref - got).abs()
            max_abs, index = diff.reshape(-1).max(0)
            head, tail = divmod(index.item(), ref.shape[-2] * ref.shape[-1])
            token_offset, channel = divmod(tail, ref.shape[-1])
            rows.append(dict(layer=layer, kv=kind, absolute_position=selected[token_offset],
                             head=head, channel=channel, abs_max=max_abs.item(),
                             reference_at_max=ref[0, head, token_offset, channel].item(),
                             candidate_at_max=got[0, head, token_offset, channel].item(),
                             reference_norm=ref.norm().item(),
                             relative_l2=(diff.norm() / ref.norm().clamp_min(1e-12)).item()))
    return dict(
        first_nonzero_layer_kv=next((r for r in rows if r["abs_max"] > 0.), None),
        first_layer_kv_over_0_05=next((r for r in rows if r["relative_l2"] > .05), None),
        largest_relative_l2=max(rows, key=lambda row: row["relative_l2"]),
        largest_absolute_error=max(rows, key=lambda row: row["abs_max"]),
        per_layer=rows,
    )


def logit_errors(reference_tokens, reference_logits, free, aligned):
    details = comparison(reference_tokens, reference_logits, reference_tokens, aligned, free)
    step = next((i for i, value in enumerate(details["eps_by_step"]) if value > 0.), None)
    first = None
    if step is not None:
        token = (reference_logits[step] - aligned[step]).abs().argmax().item()
        first = dict(step=step + 1, vocab_token=token, ref=reference_logits[step, token].item(),
                     candidate=aligned[step, token].item(), epsilon=details["eps_by_step"][step],
                     top1_margin=details["margin_by_step"][step])
    return dict(first_nonidentical_logits=first, **details)


def untouched(reference, result, kept):
    return all(torch.equal(a.index_select(-2, kept), b.index_select(-2, kept))
               for orig, new in zip(reference, result, strict=True)
               for a, b in zip(orig, new, strict=True))


@torch.inference_mode()
def run_backend(args, ids, manifest, backend, emit):
    device = ids.device
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    attention = "eager" if backend == "eager" else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=dtype, attn_implementation=attention,
    ).eval().to(device)
    tokens = ids[:, :-1]
    selected = list(range(args.context // 2, args.context // 2 + 16))
    positions = torch.tensor(selected, device=device)
    kept = torch.tensor(sorted(set(range(tokens.shape[-1])) - set(selected)), device=device)
    identity = CacheIdentity.of(manifest, tokens, dtype)
    routing = sdpa_kernel(SDPBackend.MATH) if backend == "sdpa_math" else nullcontext()
    with routing:
        source = cache_pairs(model.model(input_ids=tokens, use_cache=True).past_key_values)
        full_tokens, full_logits = aligned_decode(model, ids, source, args.decode)
        singleton = replay(model, tokens, source, selected, identity, identity)
        single_tokens, single_logits = aligned_decode(model, ids, singleton, args.decode)
        if single_tokens == full_tokens:
            single_aligned = single_logits
        else:
            _, single_aligned = aligned_decode(model, ids, singleton, args.decode, history=full_tokens)
        emit(type="singleton", backend=backend, untargeted_exact=untouched(source, singleton, kept),
             versus_full=kv_errors(source, singleton, selected, positions),
             logits_versus_full=logit_errors(full_tokens, full_logits, single_tokens, single_aligned))
        cases = [(width, dummy) for width, dummy in itertools.product(args.width, ("zero", "last"))
                 if width > 16 or dummy == "zero"]
        for repeat in range(args.repeats):
            for width, dummy in cases if repeat % 2 == 0 else reversed(cases):
                sync(device)
                start = time.perf_counter()
                cache, inputs = prepare(model, [(tokens, source, selected, identity)], width)
                if dummy == "last":
                    cache.positions[:, 16:] = selected[-1]
                    inputs[:, 16:] = tokens[:, selected[-1]:selected[-1] + 1]
                result = run_prepared(model, cache, inputs)
                sync(device)
                recovery_ms = (time.perf_counter() - start) * 1e3
                free, free_logits = aligned_decode(model, ids, result, args.decode)
                if free == full_tokens:
                    full_aligned = free_logits
                else:
                    _, full_aligned = aligned_decode(model, ids, result, args.decode, history=full_tokens)
                if single_tokens == full_tokens:
                    single_aligned = full_aligned
                elif free == single_tokens:
                    single_aligned = free_logits
                else:
                    _, single_aligned = aligned_decode(model, ids, result, args.decode, history=single_tokens)
                emit(type="trial", backend=backend, pad=width, dummy=dummy, repeat=repeat,
                     recovery_ms=recovery_ms, untargeted_exact=untouched(source, result, kept),
                     versus_full=kv_errors(source, result, selected, positions),
                     versus_singleton=kv_errors(singleton, result, selected, positions),
                     logits_versus_full=logit_errors(full_tokens, full_logits, free, full_aligned),
                     logits_versus_singleton=logit_errors(single_tokens, single_logits, free, single_aligned))
                del cache, result


def main(args, emit):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    started = time.perf_counter()
    seed = args.seed if args.seed is not None else 4096 + args.context
    manifest, _ = tensor_snapshot(args.model)
    ids = torch.randint(100, 32000, (1, args.context),
                        generator=torch.Generator().manual_seed(seed)).to(device)
    emit(type="meta", model=args.model.name, manifest=manifest, commit=args.commit,
         dtype=args.dtype, context=args.context, seed=seed, repetitions=args.repeats,
         widths=args.width, backends=args.backend, torch_version=torch.__version__,
         device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
         hole_positions=list(range(args.context // 2, args.context // 2 + 16)))
    for backend in args.backend:
        run_backend(args, ids, manifest, backend, emit)
    emit(type="end", wall_seconds=time.perf_counter() - started,
         max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--backend", choices=("sdpa", "eager", "sdpa_math"), action="append")
    p.add_argument("--width", type=int, action="append")
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--seed", type=int)
    p.add_argument("--decode", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    args.backend = args.backend or ["sdpa", "eager"]
    args.width = args.width or [16, 32, 64, 128]
    if args.context < 36 or min(args.width) < 16 or min(args.decode, args.repeats) < 1:
        p.error("context must be at least 36, widths at least 16, and repeats/decode positive")
    with args.output.open("x") as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()

        try:
            main(args, emit)
        except Exception as exc:
            emit(type="failure", exception=type(exc).__name__)
            raise
