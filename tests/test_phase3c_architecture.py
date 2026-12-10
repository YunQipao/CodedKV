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

    def test_mistral_mathematical_replay_and_negative_controls(self):
        from transformers import MistralConfig,MistralForCausalLM
        from src.kv_cache.replay import replay,cache_pairs
        torch.manual_seed(714)
        config=MistralConfig(vocab_size=64,hidden_size=32,intermediate_size=64,
                             num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                             max_position_embeddings=128,sliding_window=None)
        config._attn_implementation="eager"
        model=MistralForCausalLM(config).eval().double()
        tokens=torch.randint(0,64,(1,32))
        with torch.inference_mode():
            source=cache_pairs(model.model(tokens,use_cache=True).past_key_values)
            originals=tuple(tuple(t.clone() for t in pair) for pair in source)
            identity=CacheIdentity.of("tiny-mistral-math-reference",tokens,model.dtype)
            recovered=replay(model,tokens,source,[7,19],identity,identity)
            for expected,observed in zip(source,recovered):
                for x,y in zip(expected,observed):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-6)
            for fault in ("mask","position"):
                broken=replay(model,tokens,source,[7,19],identity,identity,fault=fault)
                error=sum((x-y).abs().sum().item() for pair1,pair2 in zip(source,broken)
                          for x,y in zip(pair1,pair2))
                self.assertGreater(error,1e-6)
            for before,after in zip(originals,source):
                for x,y in zip(before,after):self.assertTrue(torch.equal(x,y))
