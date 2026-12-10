"""Reference replay for batch-one, same-context Qwen causal full attention."""
import hashlib
from contextlib import contextmanager
from threading import Lock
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

    def __init__(self, pairs, positions, *, private=False):
        super().__init__()
        with torch.profiler.record_function("replay.copy_backing"):
            self.pairs = pairs if private else tuple((key.clone(), value.clone()) for key, value in pairs)
        self.positions = positions
        with torch.profiler.record_function("replay.clear_destinations"):
            for key, value in self.pairs:
                key.index_fill_(-2, positions, 0)
                value.index_fill_(-2, positions, 0)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        key, value = self.pairs[layer_idx]
        with torch.profiler.record_function("replay.write_selected"):
            key.index_copy_(-2, self.positions, key_states)
            value.index_copy_(-2, self.positions, value_states)
        return key, value


def validate_replay(model, tokens, pairs, positions, expected, actual):
    if expected != actual or CacheIdentity.of(expected.revision, tokens, model.dtype) != expected:
        raise ValueError("cache identity mismatch")
    if tokens.shape[0] != 1 or model.config.model_type not in {"qwen2", "qwen3", "mistral"}:
        raise ValueError("reference supports batch-one Qwen/Mistral full attention")
    if model.config.model_type == "mistral":
        if getattr(model.config,"sliding_window",None) is not None:
            raise ValueError("Mistral sliding-window recovery is not validated")
    elif set(model.config.layer_types) != {"full_attention"}:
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
    return torch.tensor(positions, device=tokens.device, dtype=torch.long)


def replay_forward(model, tokens, indices, cache, fault=None):
    length = tokens.shape[1]
    with torch.profiler.record_function("replay.mask_and_query"):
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


def replay(model, tokens, pairs, positions, expected, actual, fault=None):
    with torch.profiler.record_function("replay.validate"):
        indices = validate_replay(model, tokens, pairs, positions, expected, actual)
    with torch.profiler.record_function("replay.clone_and_clear"):
        cache = ReplayCache(pairs, indices)
    with torch.profiler.record_function("replay.forward"):
        return replay_forward(model, tokens, indices, cache, fault)


class ReplayWorkspace:
    """One private, reusable replica borrowed exclusively by a single request.

    The immutable source is kept alive, and only dirty destinations are restored.
    An event fences both restoration and outstanding readers on the previous stream.
    Borrowed tensors must be consumed on the borrowing CUDA stream before exit.
    """

    def __init__(self, source, identity):
        self.source = source
        self.identity = identity
        self.buffers = tuple(tuple(tensor.clone() for tensor in pair) for pair in source)
        self.lock = Lock()
        self.ready = torch.cuda.current_stream().record_event() if source[0][0].is_cuda else None

    @contextmanager
    def borrow(self, dirty):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("replay workspace already borrowed")
        try:
            if self.ready is not None:
                torch.cuda.current_stream().wait_event(self.ready)
            yield self.buffers
        finally:
            try:
                with torch.profiler.record_function("replay.restore_dirty"):
                    for current_pair, source_pair in zip(self.buffers, self.source):
                        for current, source in zip(current_pair, source_pair):
                            current.index_copy_(-2, dirty, source.index_select(-2, dirty))
                    if self.ready is not None:
                        self.ready = torch.cuda.current_stream().record_event()
            finally:
                self.lock.release()

    @contextmanager
    def repaired(self, model, tokens, positions, expected):
        with torch.profiler.record_function("replay.validate"):
            indices = validate_replay(model, tokens, self.source, positions, expected, self.identity)
        with self.borrow(indices) as buffers:
            with torch.profiler.record_function("replay.clear_private"):
                cache = ReplayCache(buffers, indices, private=True)
            with torch.profiler.record_function("replay.forward"):
                pairs = replay_forward(model, tokens, indices, cache)
            yield pairs
