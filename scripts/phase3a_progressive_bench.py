"""Single-GPU pinned-host KV transfer with a matched causal replay forward."""
import argparse
import json
from pathlib import Path
import resource
import time

import torch
from transformers import AutoModelForCausalLM

from scripts.phase25_drift import rel_error, tensor_snapshot
from src.kv_cache.progressive import LayerReplayCache
from src.kv_cache.replay import (
    CacheIdentity,
    cache_pairs,
    dynamic_cache,
    replay,
    replay_forward,
    validate_replay,
)


class LayerCopies:
    """Schedule identical layer groups on a copy stream for both controls."""

    def __init__(self, host, dest, width, device):
        self.host = host
        self.dest = dest
        self.width = width
        self.compute = torch.cuda.current_stream(device)
        self.copy = torch.cuda.Stream(device=device)
        self.groups = tuple(range(i, min(i + width, len(host))) for i in range(0, len(host), width))
        self.copy_start = [self.event() for _ in self.groups]
        self.copy_ready = [self.event() for _ in self.groups]
        self.wait_start = [self.event() for _ in self.groups]
        self.wait_end = [self.event() for _ in self.groups]
        self.begin, self.forward_start, self.forward_end = (self.event() for _ in range(3))

    @staticmethod
    def event():
        return torch.cuda.Event(enable_timing=True)

    def enqueue(self, group):
        with torch.cuda.stream(self.copy):
            self.copy_start[group].record(self.copy)
            for layer in self.groups[group]:
                for host, dest in zip(self.host[layer], self.dest[layer]):
                    dest.copy_(host, non_blocking=True)
            self.copy_ready[group].record(self.copy)

    def wait(self, index, group):
        self.wait_start[index].record(self.compute)
        self.compute.wait_event(self.copy_ready[group])
        self.wait_end[index].record(self.compute)

    def run(self, model, tokens, positions, mode):
        prefetch = mode == "next_group"

        def loader(layer):
            if prefetch and layer % self.width == 0:
                group = layer // self.width
                self.wait(group, group)
                if group + 1 < len(self.groups):
                    self.enqueue(group + 1)
            return self.dest[layer]

        start = time.perf_counter()
        try:
            self.begin.record(self.compute)
            self.copy.wait_event(self.begin)
            if prefetch:
                self.enqueue(0)
            else:
                for group in range(len(self.groups)):
                    self.enqueue(group)
                self.wait(0, len(self.groups) - 1)
            self.forward_start.record(self.compute)
            result = replay_forward(model, tokens, positions, LayerReplayCache(loader, positions))
            self.forward_end.record(self.compute)
        finally:
            try:
                self.copy.synchronize()
            finally:
                self.compute.synchronize()
        wall_ms = (time.perf_counter() - start) * 1e3
        waits = range(len(self.groups) if prefetch else 1)
        return result, dict(
            total_wall_ms=wall_ms,
            total_cuda_event_ms=self.begin.elapsed_time(self.forward_end),
            forward_start_ms=self.begin.elapsed_time(self.forward_start),
            forward_cuda_event_ms=self.forward_start.elapsed_time(self.forward_end),
            groups=[dict(first_layer=g.start, layer_count=len(g),
                         copy_start_ms=self.begin.elapsed_time(start),
                         copy_ready_ms=self.begin.elapsed_time(ready),
                         copy_event_ms=start.elapsed_time(ready))
                    for g, start, ready in zip(self.groups, self.copy_start, self.copy_ready)],
            wait_event_ms=[self.wait_start[i].elapsed_time(self.wait_end[i]) for i in waits],
        )


def host_cache(pristine, positions):
    pairs = []
    for layer in pristine:
        pinned = []
        for tensor in layer:
            host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
            host.copy_(tensor)
            host.index_fill_(-2, positions, 0)
            pinned.append(host)
        pairs.append(tuple(pinned))
    return tuple(pairs)


def gate(model, result, reference, pristine, selected, kept, suffix, expected_logits):
    untouched = True
    selected_exact = True
    max_error = 0.
    for r_layer, ref_layer, source_layer in zip(result, reference, pristine):
        for actual, expected, original in zip(r_layer, ref_layer, source_layer):
            untouched &= torch.equal(actual.index_select(-2, kept), original.index_select(-2, kept))
            repaired = actual.index_select(-2, selected)
            control = expected.index_select(-2, selected)
            selected_exact &= torch.equal(repaired, control)
            max_error = max(max_error, rel_error(control, repaired))
    logits = logits_after(model, suffix, result)
    logits_exact = torch.equal(logits, expected_logits)
    return dict(untargeted_exact=untouched, selected_exact=selected_exact,
                max_layer_relative_l2=max_error, matched_logits_exact=logits_exact,
                matched_top1=torch.equal(logits.argmax(-1), expected_logits.argmax(-1)),
                logits_inf=float((logits - expected_logits).abs().amax()),
                pass_gate=untouched and selected_exact and logits_exact)


def logits_after(model, suffix, pairs):
    return model(input_ids=suffix, past_key_values=dynamic_cache(pairs),
                 use_cache=True, logits_to_keep=1).logits.float()


@torch.inference_mode()
def run(args, emit):
    started = time.perf_counter()
    torch.set_num_threads(2)
    device = torch.device("cuda")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one CUDA GPU to this benchmark")
    manifest, _ = tensor_snapshot(args.model)
    emit(type="meta", commit=args.commit, model=args.model.name, manifest=manifest, seed=args.seed,
         context=args.context, hole_tokens=args.hole, dtype="bf16", backend="sdpa",
         repetitions=args.repeats, group_widths=args.group, device=torch.cuda.get_device_name(device),
         torch_version=torch.__version__, torch_cuda_version=torch.version.cuda)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval().to(device)
    ids = torch.randint(100, 32000, (1, args.context + 1),
                        generator=torch.Generator().manual_seed(args.seed)).to(device)
    tokens, suffix = ids[:, :-1], ids[:, -1:]
    intermediate = args.hole // 2
    selected = [*range(args.context // 3, args.context // 3 + intermediate),
                *range(2 * args.context // 3, 2 * args.context // 3 + args.hole - intermediate)]
    pristine = tuple(tuple(t.contiguous() for t in pair) for pair in
                     cache_pairs(model.model(input_ids=tokens, use_cache=True).past_key_values))
    identity = CacheIdentity.of(manifest, tokens, model.dtype)
    positions = validate_replay(model, tokens, pristine, selected, identity, identity)
    kept = torch.tensor(sorted(set(range(args.context)) - set(selected)), device=device)
    torch.cuda.synchronize(device)
    setup = time.perf_counter()
    host = host_cache(pristine, positions.cpu())
    dest = tuple(tuple(torch.empty_like(t, device=device) for t in pair) for pair in host)
    torch.cuda.synchronize(device)
    pinned_bytes = sum(t.nbytes for pair in host for t in pair)
    emit(type="setup", h2d_bytes_per_trial=pinned_bytes, layers=len(pristine), hole_positions=selected,
         pinned_host_and_device_allocation_ms=(time.perf_counter() - setup) * 1e3)
    reference = replay(model, tokens, pristine, selected, identity, identity)
    expected_logits = logits_after(model, suffix, reference)
    methods = ("preload_all", "next_group")
    for width in args.group:
        trials = LayerCopies(host, dest, width, device)
        valid = True
        for mode in methods:
            result, _ = trials.run(model, tokens, positions, mode)
            checked = gate(model, result, reference, pristine, positions, kept, suffix, expected_logits)
            emit(type="gate", mode=mode, group_layers=width, **checked)
            valid &= checked["pass_gate"]
        if not valid:
            raise RuntimeError("matched replay gate failed; inspect raw gate records")
        for repeat in range(-2, args.repeats):
            for mode in methods if repeat % 2 == 0 else reversed(methods):
                _, stats = trials.run(model, tokens, positions, mode)
                emit(type="timing", mode=mode, group_layers=width, warm=repeat < 0, repeat=repeat,
                     h2d_bytes=pinned_bytes, **stats)
    emit(type="end", wall_seconds=time.perf_counter() - started,
         peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
         peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--context", default=8192, type=int)
    parser.add_argument("--hole", default=64, type=int)
    parser.add_argument("--group", action="append", type=int)
    parser.add_argument("--repeats", default=5, type=int)
    parser.add_argument("--seed", default=1703, type=int)
    args = parser.parse_args()
    args.group = args.group or [4]
    if not 2 <= args.hole <= args.context // 3 or args.repeats < 1 or min(args.group) < 1:
        parser.error("require 2 <= hole <= context/3, positive repeats and positive widths")
    with args.output.open("x") as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()

        try:
            run(args, emit)
        except Exception as exc:
            emit(type="failure", exception=type(exc).__name__)
            raise
