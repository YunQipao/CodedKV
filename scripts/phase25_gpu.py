"""Paired replay workspace and packed-Cake benchmarks on a pinned Qwen executor."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import random
import resource
import time

import torch
from transformers import AutoModelForCausalLM

from scripts.phase25_drift import tensor_snapshot
from src.kv_cache.cake import bidirectional_cache, bidirectional_packed, pack_suffix_source
from src.kv_cache.replay import CacheIdentity, ReplayWorkspace, cache_pairs, dynamic_cache, replay


@contextmanager
def profile_modules(model):
    handles = []

    def register(module, label):
        active = []

        def before(*_):
            context = torch.profiler.record_function(label)
            context.__enter__()
            active.append(context)

        def after(*_):
            active.pop().__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after, always_call=True))

    register(model.model.embed_tokens, "replay.embedding")
    for layer in model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj"):
            register(getattr(layer.self_attn, name), "replay.qkv_projection")
        register(layer.mlp, "replay.ffn")
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def one_token(model, tokens, pairs=None):
    cache = dynamic_cache(pairs) if pairs is not None else None
    with torch.profiler.record_function("measure.model_and_head"):
        logits = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        token = logits.argmax(-1).item()
    return token, logits


def ms(start):
    return (time.perf_counter() - start)*1000


def bench_one(method, model, ids, positions, original, identity, workspace, host, packed, chunk):
    sync = torch.cuda.synchronize
    sync()
    started = time.perf_counter()
    prefix = ids[:, :-1]
    suffix = ids[:, -1:]
    computed, transferred = 0, 0
    if method == "prefill":
        prepared = nullcontext(None)
        suffix = ids
    elif method == "prefix_only":
        pos = positions[0]
        prepared = nullcontext(tuple(tuple(t[..., :pos, :] for t in p) for p in original))
        suffix = ids[:, pos:]
    elif method == "full_hit":
        prepared = nullcontext(original)
    elif method == "direct_h2d":
        pairs = tuple(tuple(t.to(ids.device, non_blocking=True) for t in p) for p in host)
        transferred = sum(t.nbytes for p in host for t in p)
        prepared = nullcontext(pairs)
    elif method == "v0":
        prepared = nullcontext(replay(model, prefix, original, positions, identity, identity))
    elif method == "v1":
        prepared = workspace.repaired(model, prefix, positions, identity)
    elif method == "cake_v0":
        pairs, computed, transferred = bidirectional_cache(model, prefix, host, chunk)
        prepared = nullcontext(pairs)
    elif method == "cake_v1":
        pairs, computed, transferred = bidirectional_packed(model, prefix, packed, chunk)
        prepared = nullcontext(pairs)
    else:
        raise ValueError(method)
    with prepared as pairs:
        start_model = time.perf_counter()
        with torch.profiler.record_function("measure.sync_recovered"):
            sync()
        recovery_ms = ms(started)
        result, logits = one_token(model, suffix, pairs)
        ttft = ms(started)
    with torch.profiler.record_function("measure.sync_cleanup"):
        sync()
    return dict(token=result, logits=logits, ttft_ms=ttft, recovery_ms=recovery_ms,
                model_after_recovery_ms=ttft-recovery_ms, cleanup_ms=ms(started)-ttft,
                compute_prefix_tokens=computed, transferred_bytes=transferred,
                sync_recovery_and_model_ms=ms(start_model))


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    cfg = json.loads(args.config.read_text())
    model_sig, _ = tensor_snapshot(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").eval().to("cuda")
    rng = random.Random(cfg["seed"])
    started = time.perf_counter()
    with args.output.open("x") as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()

        emit(type="metadata", model=args.model.name, manifest=model_sig, commit=args.commit,
             device=torch.cuda.get_device_name(), torch=torch.__version__, config=cfg)
        for length_key, cases in cfg["cases"].items():
            length = int(length_key)
            if args.length and length not in args.length:
                continue
            generator = torch.Generator().manual_seed(cfg["seed"]+length)
            ids = torch.randint(100, 32000, (1, length), generator=generator).cuda()
            prefix = ids[:, :-1]
            original = cache_pairs(model.model(input_ids=prefix, use_cache=True).past_key_values)
            host = tuple(tuple(t.cpu().pin_memory() for t in p) for p in original)
            identity = CacheIdentity.of(model_sig, prefix, model.dtype)
            torch.cuda.synchronize()
            start = time.perf_counter()
            workspace = ReplayWorkspace(original, identity)
            torch.cuda.synchronize()
            init = ms(start)
            cake = length <= 8192
            start = time.perf_counter()
            packed = pack_suffix_source(host, cfg["cake_chunk"]) if cake else None
            emit(type="init", context=length, workspace_init_ms=init, cake_pack_ms=ms(start) if cake else None,
                 workspace_bytes=sum(t.nbytes for p in workspace.buffers for t in p),
                 cake_pinned_bytes=sum(p[-1].nbytes for p in packed) if cake else 0)
            for ci, case in enumerate(cases):
                spans = [case] if isinstance(case[0], float) else case
                indices = sorted(i for fraction, width in spans
                                 for i in range(int(length*fraction), int(length*fraction)+width))
                if indices[-1] >= prefix.shape[1]:
                    continue
                core = dict(context=length, case=ci, spans=spans, hole_tokens=len(indices))
                methods = ["prefill", "prefix_only", "full_hit", "direct_h2d", "v0", "v1"] if ci == 0 else [
                    "prefix_only", "v0", "v1"]
                if ci == 0 and cake:
                    methods += ["cake_v0", "cake_v1"]
                base_args = (model, ids, indices, original, identity, workspace, host, packed, cfg["cake_chunk"])
                ref = bench_one("v0", *base_args)
                checked = bench_one("v1", *base_args)
                equal = torch.equal(ref["logits"], checked["logits"])
                emit(type="gate", **core, method="v1_vs_v0", bitwise_logits=equal)
                if not equal:
                    raise RuntimeError("workspace replay disagrees with V0")
                if "cake_v1" in methods:
                    full = bench_one("full_hit", *base_args)
                    for name in ("cake_v0", "cake_v1"):
                        actual = bench_one(name, *base_args)
                        eps = (actual["logits"].float() - full["logits"].float()).abs().amax().item()
                        emit(type="gate", **core, method=name, max_logit_error=eps,
                             matched_top1=actual["token"] == full["token"])
                for repetition in range(-cfg["warmup"], cfg["repeat"]):
                    rng.shuffle(methods)
                    for method in methods:
                        result = bench_one(method, *base_args)
                        result.pop("logits")
                        emit(type="timing", **core, method=method, repeat=repetition,
                             warmup=repetition<0, **result)
                if args.profile and ci == 0 and length in (1024, 4096):
                    for method in ("v0", "v1"):
                        with profile_modules(model), torch.profiler.profile(activities=[
                            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
                        ]) as prof:
                            bench_one(method, *base_args)
                        for event in prof.key_averages():
                            if event.key.startswith(("replay.", "measure.", "aten::scaled_dot_product",
                                                     "aten::_scaled_dot_product", "cudaDeviceSynchronize")):
                                emit(type="profile", **core, method=method, label=event.key, calls=event.count,
                                     cpu_total_ms=event.cpu_time_total/1000, cuda_total_ms=event.device_time_total/1000)
            del original, workspace, host, packed, base_args
        emit(type="end", wall_seconds=time.perf_counter()-started,
             gpu_allocated_peak=torch.cuda.max_memory_allocated(),
             cpu_rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/phase25_gpu.json"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--length", type=int, action="append")
    p.add_argument("--profile", action="store_true")
    main(p.parse_args())
