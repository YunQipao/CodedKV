import unittest
from types import SimpleNamespace
import torch
from src.kv_cache.replay import CacheIdentity,validate_replay

class ArchitectureScopeTests(unittest.TestCase):
    def test_full_attention_mistral_and_sliding_rejection(self):
        config=SimpleNamespace(model_type="mistral",sliding_window=None,num_hidden_layers=2)
        model=SimpleNamespace(config=config,dtype=torch.float32)
        tokens=torch.arange(12).reshape(1,12)
        pairs=[(torch.zeros(1,2,12,4),torch.zeros(1,2,12,4)) for _ in range(2)]
        identity=CacheIdentity.of("diagnostic-revision",tokens,model.dtype)
        self.assertEqual(validate_replay(model,tokens,pairs,[3,7],identity,identity).tolist(),[3,7])
        config.sliding_window=4
        with self.assertRaisesRegex(ValueError,"sliding-window"):
            validate_replay(model,tokens,pairs,[3,7],identity,identity)
        config.model_type="phi3"
        with self.assertRaises(ValueError):
            validate_replay(model,tokens,pairs,[3,7],identity,identity)
