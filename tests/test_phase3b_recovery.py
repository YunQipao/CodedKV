import unittest

from src.kv_cache.recovery_queue import Recovery
from src.kv_cache.phase3b_paged import segments


class RecoveryTest(unittest.TestCase):
    def test_sparse_absolute_intervals(self):
        self.assertEqual(list(segments([0, 1, 3, 10, 11, 12])), [(0, 2), (3, 4), (10, 13)])
        for positions in ([], [-1], [2, 1], [2, 2]):
            with self.assertRaises(ValueError):
                list(segments(positions))

    def test_version_fence_and_sealed_snapshot(self):
        task = Recovery("correct digest", (1, 4, 5, 9), 80)
        with self.assertRaises(ValueError):
            task.receive("wrong digest", (4,), 10)
        with self.assertRaises(ValueError):
            task.receive("correct digest", (2,), 10)
        self.assertEqual(task.receive("correct digest", (4, 5), 70), 2)
        self.assertEqual(task.receive("correct digest", (4, 5), 71), 0)
        self.assertEqual(task.receive("correct digest", (9,), 81), 0)
        self.assertEqual(task.freeze(), [1, 9])
        self.assertEqual(task.receive("correct digest", (1,), 79), 0)
        with self.assertRaises(RuntimeError):
            task.freeze()

    def test_missing_page_values_are_not_read_and_source_is_immutable(self):
        import torch
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
        from src.kv_cache.phase3b_paged import PagePool, ReplayBatch, forward_packed
        from src.kv_cache.replay import CacheIdentity, cache_pairs

        cfg=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                        num_attention_heads=2,num_key_value_heads=1,head_dim=16)
        cfg._attn_implementation="sdpa"
        model=Qwen3ForCausalLM(cfg).eval()
        ids=torch.arange(80).remainder(32)[None]
        missing=[7,8,29,65]
        ident=CacheIdentity.of("test",ids,model.dtype)
        work=[(0,missing,ident)]
        with torch.inference_mode():
            original=cache_pairs(model.model(ids,use_cache=True).past_key_values)
            pool=PagePool(model,[(ids,original,missing,ident)],spare_pages=4,page_size=8)
            with pool.borrow(work) as (tables,_):
                with self.assertRaises(RuntimeError):
                    with pool.borrow(work):
                        pass
                batch=ReplayBatch(pool,work,tables)
                forward_packed(model,pool,batch,"torch")
                expected=pool.materialize(0,tables[0])
            with pool.borrow(work) as (tables,_):
                batch=ReplayBatch(pool,work,tables)
                for pair in pool.layers:
                    for tensor in pair:
                        tensor.flatten(0,1).index_fill_(0,batch.slots,float("nan"))
                forward_packed(model,pool,batch,"torch")
                observed=pool.materialize(0,tables[0])
            preserved=pool.materialize(0,pool.sources[0].pages)
        for reference,new,before,source in zip(expected,observed,original,preserved,strict=True):
            for a,b,c,d in zip(reference,new,before,source,strict=True):
                self.assertTrue(torch.equal(a,b))
                self.assertTrue(torch.equal(c,d))
