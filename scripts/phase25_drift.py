"""Paired full-prefill and cache-matched diagnostics, with aligned layer and logit evidence."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.run_model import file_sha, model_request, passes
from src.kv_cache.replay import CacheIdentity, cache_pairs, replay


@contextmanager
def tap_layers(model, indices):
    output, hooks = {}, []

    def save(name):
        def hook(_module, _args, value):
            tensor = value[0] if isinstance(value, tuple) else value
            output[name] = tensor.index_select(1, indices).float().cpu()
        return hook

    try:
        for index, layer in enumerate(model.model.layers):
            hooks.append(layer.register_forward_hook(save(f"{index}.hidden")))
            hooks.append(layer.self_attn.register_forward_hook(save(f"{index}.attention")))
        yield output
    finally:
        for hook in hooks:
            hook.remove()


def rel_error(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / a.norm().clamp_min(1e-12)).item()


def comparison(ref_history, ref_logits, ref_free, logits, free):
    ref_logits, logits = ref_logits.double().cpu(), logits.double().cpu()
    ref_log_p, log_q = F.log_softmax(ref_logits, -1), F.log_softmax(logits, -1)
    top_ref = ref_logits.topk(5)
    top_candidate = logits.topk(5)
    target = torch.tensor(ref_history).reshape(-1, 1)
    epsilon = (ref_logits - logits).abs().amax(-1)
    margin = top_ref.values[:, 0] - top_ref.values[:, 1]
    same_top1 = ref_logits.argmax(-1) == logits.argmax(-1)
    if (~same_top1 & (margin > 2 * epsilon)).any():
        raise AssertionError("Top-1 changed despite m > 2 epsilon on aligned history")
    return {
        "first_free_fork": next((i for i, pair in enumerate(zip(ref_free, free)) if pair[0] != pair[1]), None),
        "free_agreement": sum(a == b for a, b in zip(ref_free, free)) / len(ref_free),
        "free_tokens": free, "reference_free_tokens": ref_free,
        "forced_agreement": same_top1.float().mean().item(),
        "kl": (ref_log_p.exp() * (ref_log_p - log_q)).sum(-1).mean().item(),
        "delta_nll": (ref_log_p - log_q).gather(-1, target).mean().item(),
        "top5_ref": top_ref.indices.tolist(), "top5_candidate": top_candidate.indices.tolist(),
        "top5_ref_logits": top_ref.values.tolist(), "top5_candidate_logits": top_candidate.values.tolist(),
        "top1_same_by_step": same_top1.tolist(), "eps_by_step": epsilon.tolist(), "margin_by_step": margin.tolist(),
        "bitwise_logits": torch.equal(ref_logits, logits),
    }


def prefill(model, prefix, chunk=None):
    if chunk is None:
        return cache_pairs(model.model(input_ids=prefix, use_cache=True).past_key_values)
    cache = None
    for start in range(0, prefix.shape[1], chunk):
        cache = model.model(input_ids=prefix[:, start:start+chunk], use_cache=True,
                            past_key_values=cache).past_key_values
    return cache_pairs(cache)


def tensor_snapshot(model_path):
    files = {p.name: file_sha(p) for p in sorted(model_path.iterdir())
             if p.suffix in {".json", ".txt", ".safetensors"} and p.is_file()}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), files


@torch.inference_mode()
def main(args):
    begin = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    identity_digest, files = tensor_snapshot(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=dtype,
              attn_implementation=args.backend).eval().to("cuda")
    historical_gate = json.loads(Path("configs/phase2-smoke.json").read_text())["gate"]
    snapshots = {}
    with args.output.open("x") as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()

        emit(type="metadata", seed=args.seed, model=args.model.name, model_manifest=identity_digest,
             files=files, revision="local-sha256", backend=args.backend, dtype=args.dtype, commit=args.commit,
             context=args.context, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
             historical_gate=historical_gate, fp32_tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
        generator = torch.Generator().manual_seed(args.seed + args.context)
        ids = torch.randint(100, min(32000, tokenizer.vocab_size), (1, args.context),
                            generator=generator).to("cuda")
        prefix = ids[:, :-1]
        identity = CacheIdentity.of(identity_digest, prefix, model.dtype)
        cases = {
            "middle16": list(range(args.context//2, args.context//2+16)),
            "early16": list(range(args.context//8, args.context//8+16)),
            "late16": list(range(args.context*7//8, args.context*7//8+16)),
            "disjoint32": [i for start in (args.context//4, args.context*3//4)
                           for i in range(start, start+16)],
        }
        primary = torch.tensor(cases["middle16"], device="cuda")
        with tap_layers(model, primary) as original_layers:
            original = prefill(model, prefix)
        snapshots["input_ids"] = ids.cpu().numpy()
        refs = {}
        for label, method in (("full", "no_cache"), ("matched", "full_hit")):
            output, logits, _, _ = model_request(model, ids, original, method, [], identity, 8)
            refs[label] = (output, logits)
            snapshots[label + "_free"] = logits.cpu().numpy()
        history = refs["full"][0]
        for ref_name, method in (("full", "no_cache"), ("matched", "full_hit")):
            _, logits, _, _ = model_request(model, ids, original, method, [], identity, 8, forced_ids=history)
            refs[ref_name] = (*refs[ref_name], logits)
            snapshots[ref_name + "_aligned"] = logits.cpu().numpy()

        def run_variant(name, pairs, method="full_hit", positions=None, kv_error=None, kv_cosine=None):
            output, free_logits, _, _ = model_request(model, ids, pairs, method, positions or [], identity, 8)
            _, logits, _, _ = model_request(model, ids, pairs, method, positions or [], identity, 8,
                                            forced_ids=history)
            for ref_name, (ref_free, _, ref_logits) in refs.items():
                cmp = comparison(history, ref_logits, ref_free, logits, output)
                gate = None if kv_error is None else passes(
                    dict(kv_relative_l2=kv_error, kv_cosine=kv_cosine, logits_kl=cmp["kl"],
                         greedy_agreement=cmp["free_agreement"], delta_nll=cmp["delta_nll"]), historical_gate)
                emit(type="comparison", variant=name, reference=ref_name, history=history,
                     historical_thresholds_satisfied=gate, **cmp)
            if args.logits and name in {"v0_middle16", "full_repeat", "prefix_only", "chunked256"}:
                snapshots[name + "_free"] = free_logits.cpu().numpy()
                snapshots[name + "_aligned"] = logits.cpu().numpy()

        run_variant("full_repeat", original, method="no_cache")
        run_variant("matched_decode", original)
        run_variant("prefix_only", original, method="prefix_only", positions=cases["middle16"])
        chunked = prefill(model, prefix, chunk=256)
        run_variant("chunked256", chunked)
        del chunked
        for name, selected in cases.items():
            if name == "middle16":
                with tap_layers(model, torch.arange(len(selected), device="cuda")) as replay_layers:
                    repaired = replay(model, prefix, original, selected, identity, identity)
                for layer in range(model.config.num_hidden_layers):
                    for component in ("hidden", "attention"):
                        suffix = f"{layer}.{component}"
                        emit(type="layer", layer=layer, component=component, case=name,
                             relative_l2=rel_error(original_layers[suffix], replay_layers[suffix]))
            else:
                repaired = replay(model, prefix, original, selected, identity, identity)
            ref_parts, new_parts = [], []
            for layer, (before, after) in enumerate(zip(original, repaired)):
                for component, old, new in zip(("key", "value"), before, after):
                    a, b = old[..., selected, :].float(), new[..., selected, :].float()
                    ref_parts.append(a.flatten())
                    new_parts.append(b.flatten())
                    emit(type="layer", layer=layer, component=component, case=name, relative_l2=rel_error(a,b),
                         max_abs_error=(a-b).abs().max().item())
            source, recovered = torch.cat(ref_parts), torch.cat(new_parts)
            l2, cosine = rel_error(source, recovered), F.cosine_similarity(source, recovered, dim=0).item()
            emit(type="recovery", case=name, positions=selected, kv_relative_l2=l2, kv_cosine=cosine)
            run_variant("v0_" + name, repaired, kv_error=l2, kv_cosine=cosine)
            del repaired
        if args.logits:
            np.savez_compressed(args.logits, **snapshots)
            emit(type="archive", logits_archive=args.logits.name, sha256=file_sha(args.logits),
                 arrays={k: v.shape for k, v in snapshots.items()})
        emit(type="end", wall_seconds=time.perf_counter()-begin,
             gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=["eager", "sdpa"], default="sdpa")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=4096)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logits", type=Path)
    main(parser.parse_args())
