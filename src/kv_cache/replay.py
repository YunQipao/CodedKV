"""Reference replay for batch-one, same-context Qwen causal full attention."""
import hashlib
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache


@dataclass(frozen=True)
class CacheIdentity:
    revision: str
    token_digest: str
    dtype: str

    @classmethod
    def of(cls, revision, tokens, dtype):
        digest = hashlib.sha256(tokens.detach().cpu().numpy().tobytes()).hexdigest()
        return cls(revision, digest, str(dtype))


def cache_pairs(cache):
    return tuple((layer.keys, layer.values) for layer in cache.layers)


def dynamic_cache(pairs):
    cache = DynamicCache()
    for layer, (key, value) in enumerate(pairs):
        cache.update(key, value, layer)
    return cache


class ReplayCache(DynamicCache):
    """Substitute new K,V at selected positions before the layer attends."""

    def __init__(self, pairs, positions):
        super().__init__()
        self.pairs = tuple((key.clone(), value.clone()) for key, value in pairs)
        self.positions = positions
        for key, value in self.pairs:
            # All missing destinations are initialized before the worker forward.
            key.index_fill_(-2, positions, 0)
            value.index_fill_(-2, positions, 0)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        key, value = self.pairs[layer_idx]
        key.index_copy_(-2, self.positions, key_states)
        value.index_copy_(-2, self.positions, value_states)
        return key, value


def replay(model, tokens, pairs, positions, expected, actual, fault=None):
    if expected != actual or CacheIdentity.of(expected.revision, tokens, model.dtype) != expected:
        raise ValueError("cache identity mismatch")
    if tokens.shape[0] != 1 or model.config.model_type not in {"qwen2", "qwen3"}:
        raise ValueError("reference supports batch-one Qwen full attention")
    if set(model.config.layer_types) != {"full_attention"}:
        raise ValueError("all layers must use full attention")
    length = tokens.shape[1]
    if not positions or list(positions) != sorted(set(positions)):
        raise ValueError("replay positions must be nonempty, ordered and unique")
    if positions[0] < 0 or positions[-1] >= length:
        raise ValueError("out-of-range replay positions")
    if len(pairs) != model.config.num_hidden_layers or any(
        key.shape[-2] != length or key.shape != value.shape
        or key.dtype != model.dtype or value.dtype != model.dtype
        for key, value in pairs
    ):
        raise ValueError("cache format or extent mismatch")
    indices = torch.tensor(positions, device=tokens.device, dtype=torch.long)
    cache = ReplayCache(pairs, indices)
    absolute_keys = torch.arange(length, device=tokens.device)
    allowed = absolute_keys[None, :] <= indices[:, None]
    if fault == "mask":
        allowed = absolute_keys[None, :] < indices[:, None]
        allowed[:, -1] = True
    mask = torch.zeros(allowed.shape, device=tokens.device, dtype=model.dtype)
    mask.masked_fill_(~allowed, torch.finfo(model.dtype).min)
    position_ids = indices + 1 if fault == "position" else indices
    model.model(
        input_ids=tokens.index_select(1, indices),
        position_ids=position_ids[None, :],
        cache_position=indices,
        past_key_values=cache,
        attention_mask=mask[None, None, :, :],
        use_cache=True,
    )
    return cache.pairs
