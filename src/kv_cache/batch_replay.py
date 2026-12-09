"""Dense multi-request replay with absolute row-specific positions and private writes."""
import torch
from transformers.cache_utils import DynamicCache

from src.kv_cache.replay import validate_replay


class BatchReplayCache(DynamicCache):
    def __init__(self, sources, positions, lengths):
        super().__init__()
        self.pairs = tuple(tuple(torch.cat(tensors, dim=0) for tensors in zip(*layer))
                           for layer in zip(*sources))
        self.positions = positions
        self.lengths = lengths

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        for target, values in zip(self.pairs[layer_idx], (key_states, value_states)):
            for row, width in enumerate(self.lengths):
                ids = self.positions[row, :width]
                target[row].index_copy_(-2, ids, values[row, :, :width, :])
        return self.pairs[layer_idx]


def prepare(model, requests, pad_to=None):
    lengths = tuple(len(positions) for _, _, positions, _ in requests)
    if len({tokens.shape for tokens, _, _, _ in requests}) != 1:
        raise ValueError("dense replay batches require equal context")
    width = pad_to or max(lengths)
    if width < max(lengths):
        raise ValueError("padding smaller than a request")
    device = requests[0][0].device
    ids = torch.zeros((len(requests), width), dtype=torch.long, device=device)
    positions = torch.zeros_like(ids)
    sources = []
    for row, (tokens, source, selected, identity) in enumerate(requests):
        indices = validate_replay(model,tokens,source,selected,identity,identity)
        positions[row, :len(selected)] = indices
        ids[row] = tokens[0].index_select(0, positions[row])
        sources.append(source)
    return BatchReplayCache(sources, positions, lengths), ids


def run_prepared(model, cache, ids):
    length = cache.pairs[0][0].shape[-2]
    keys = torch.arange(length, device=ids.device)
    allowed = keys[None,None,:] <= cache.positions[:,:,None]
    mask = torch.zeros(allowed.shape, device=ids.device, dtype=model.dtype)
    mask.masked_fill_(~allowed, torch.finfo(model.dtype).min)
    model.model(input_ids=ids, position_ids=cache.positions,
                cache_position=torch.arange(ids.shape[1],device=ids.device),
                attention_mask=mask[:,None,:,:], past_key_values=cache, use_cache=True)
    return cache.pairs
