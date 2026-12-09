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


class DensePrefillCache(DynamicCache):
    """Request-owned dense destination with an independently reserved suffix."""

    def __init__(self, destination):
        super().__init__()
        self.destination = destination
        self.length = 0

    def get_seq_length(self, layer_idx=0):
        return self.length

    def get_mask_sizes(self, cache_position, layer_idx=0):
        return self.length + cache_position.shape[0], 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        end = self.length + key_states.shape[-2]
        key, value = self.destination[layer_idx]
        key[..., self.length:end, :].copy_(key_states)
        value[..., self.length:end, :].copy_(value_states)
        return key[..., :end, :], value[..., :end, :]


def pack_suffix_source(host_pairs, chunk_tokens):
    length = host_pairs[0][0].shape[-2]
    spans = []
    for end in range(length, 0, -chunk_tokens):
        start = max(0, end-chunk_tokens)
        block_shape = list(host_pairs[0][0].shape)
        block_shape[-2] = end - start
        packed = torch.empty((len(host_pairs), 2, *block_shape),
                             dtype=host_pairs[0][0].dtype, pin_memory=True)
        for layer, pair in enumerate(host_pairs):
            for component, tensor in enumerate(pair):
                packed[layer, component].copy_(tensor[..., start:end, :])
        spans.append((start, end, packed))
    return spans


def bidirectional_packed(model, prefix, packed, chunk_tokens):
    """Overlap reverse H2D and forward prefill into disjoint dense destinations."""
    import time

    shape = list(packed[0][2].shape)
    shape[-2] = prefix.shape[1]
    destination = torch.empty(shape, device=prefix.device, dtype=model.dtype)
    target = DensePrefillCache(destination)
    staging_shape = list(shape)
    staging_shape[-2] = min(chunk_tokens, prefix.shape[1])
    staging = torch.empty(staging_shape, device=prefix.device, dtype=model.dtype)
    compute, transfer = torch.cuda.current_stream(), torch.cuda.Stream()
    staging.record_stream(transfer)
    destination.record_stream(transfer)
    left, right = 0, prefix.shape[1]
    pending_copy = pending_compute = None
    transferred = 0
    cursor = 0
    while left < right:
        progress = False
        if pending_copy is None or pending_copy.query():
            begin, stop, host = packed[cursor]
            if stop != right:
                raise AssertionError("reverse source cursor mismatch")
            begin = max(left, begin)
            count = stop - begin
            with torch.cuda.stream(transfer):
                if count == host.shape[-2]:
                    staging[..., :count, :].copy_(host, non_blocking=True)
                    destination[..., begin:stop, :].copy_(staging[..., :count, :])
                else:
                    # Final partial quantum is one strided transfer.
                    destination[..., begin:stop, :].copy_(host[..., -count:, :], non_blocking=True)
                pending_copy = transfer.record_event()
            cursor += 1
            right = begin
            transferred += destination[..., begin:stop, :].nbytes
            progress = True
        if left < right and (pending_compute is None or pending_compute.query()):
            end = min(right, left + chunk_tokens)
            model.model(input_ids=prefix[:, left:end], past_key_values=target, use_cache=True)
            target.length = end
            left = end
            pending_compute = compute.record_event()
            progress = True
        if not progress:
            time.sleep(.00005)
    if pending_copy is not None:
        compute.wait_event(pending_copy)
    return tuple((layer[0], layer[1]) for layer in destination), left, transferred
