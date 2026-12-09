"""Layer-ordered replay that consumes independently prepared backing KV."""
from transformers.cache_utils import DynamicCache


class LayerReplayCache(DynamicCache):
    """Load private destination layers exactly when QKV for that layer is ready."""

    def __init__(self, loader, positions):
        super().__init__()
        self.loader = loader
        self.positions = positions
        self.pairs = []

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx != len(self.pairs):
            raise ValueError("unexpected layer consumption order")
        key, value = self.loader(layer_idx)
        key.index_copy_(-2, self.positions, key_states)
        value.index_copy_(-2, self.positions, value_states)
        self.pairs.append((key, value))
        return key, value
