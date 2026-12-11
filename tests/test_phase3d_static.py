import unittest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from src.kv_cache.replay import CacheIdentity,cache_pairs
from src.kv_cache.phase3b_paged import PagePool
from src.kv_cache.static_replay import StaticReplay

class StaticScopeTests(unittest.TestCase):
    def test_private_workspace_rejects_other_versions_and_leaves_source_intact(self):
        cfg=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=16)
        cfg._attn_implementation='sdpa';torch.manual_seed(17);model=Qwen3ForCausalLM(cfg).eval()
        ids=torch.arange(80).remainder(32)[None];selected=[7,8,29,65]
        identity=CacheIdentity.of('static-test',ids,model.dtype)
        with torch.inference_mode():
            original=cache_pairs(model.model(ids,use_cache=True).past_key_values)
            pool=PagePool(model,[(ids,original,selected,identity)],spare_pages=4,page_size=8)
            work=[(0,selected,identity)];state=StaticReplay(model,pool,work,'torch')
            try:
                state.validate(work)
                with self.assertRaises(ValueError):state.validate([(0,[7],identity)])
                with self.assertRaises(RuntimeError):
                    with pool.borrow(work):pass
                expected=state.step().clone()
                for pair in pool.layers:
                    for t in pair:t.flatten(0,1).index_fill_(0,state.batch.slots,float('nan'))
                observed=state.forward()
                self.assertTrue(torch.equal(expected,observed))
                preserved=pool.materialize(0,pool.sources[0].pages)
                for a,b in zip(original,preserved):
                    for x,y in zip(a,b):self.assertTrue(torch.equal(x,y))
            finally:state.close()
            # Separate receive-write ownership from the subset of replay Queries.
            with self.assertRaises(ValueError):StaticReplay(model,pool,[(0,[7,8],identity)],'torch',write_updates=[(0,[7],identity)])
            subset=StaticReplay(model,pool,[(0,[7],identity)],'torch',write_updates=[(0,selected,identity)])
            try:
                self.assertEqual(subset.batch.ids.numel(),1)
                self.assertEqual(subset.cow_pages,4)
                subset.forward()
            finally:subset.close()
            with self.assertRaises(ValueError):state.validate(work)
            with self.assertRaises(RuntimeError):state.step()
            with pool.borrow(work):pass
