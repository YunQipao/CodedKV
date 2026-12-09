"""Bidirectional load/prefill proxy for Cake on the shared HF executor."""
import torch
from transformers.cache_utils import DynamicCache

from src.kv_cache.replay import cache_pairs


def bidirectional_cache(model, prefix, host_pairs, chunk_tokens):
    """Grow the computed prefix and the asynchronously loaded suffix until they meet."""
    start, stop = 0, prefix.shape[1]
    compute = torch.cuda.current_stream()
    transfer = torch.cuda.Stream()
    computed = DynamicCache()
    loaded = []
    inflight = None
    transferred = 0

    def load(left, right):
        with torch.cuda.stream(transfer):
            chunk = tuple(tuple(t[..., left:right, :].to(prefix.device, non_blocking=True)
                                for t in pair) for pair in host_pairs)
            ready = transfer.record_event()
        return ready, chunk

    while start < stop:
        if inflight is not None:
            ready, chunk = inflight
            if ready.query():
                loaded.append(chunk)
                inflight = None
        if inflight is None:
            left = max(start, stop - chunk_tokens)
            inflight = load(left, stop)
            transferred += sum(t.nbytes for pair in inflight[1] for t in pair)
            stop = left
        if start < stop:
            end = min(stop, start + chunk_tokens)
            model.model(input_ids=prefix[:, start:end], past_key_values=computed, use_cache=True)
            # CPU waits for this execution quantum before assigning another range.
            compute.synchronize()
            start = end
    if inflight is not None:
        ready, chunk = inflight
        compute.wait_event(ready)
        loaded.append(chunk)
    pieces = list(reversed(loaded))
    if start:
        pieces.insert(0, cache_pairs(computed))
    merged = tuple(tuple(torch.cat(items, dim=-2) if len(items) > 1 else items[0]
                         for items in zip(*layers)) for layers in zip(*pieces))
    return merged, start, transferred
