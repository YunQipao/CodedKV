import unittest
import torch

from src.kv_cache.replay import CacheIdentity, ReplayWorkspace


class Phase25WorkspaceTests(unittest.TestCase):
    def test_exclusive_borrow_and_exception_restore_only_dirty_slots(self):
        source=((torch.arange(12).reshape(1,1,6,2),torch.ones(1,1,6,2,dtype=torch.long)),)
        expected=tuple(tuple(t.clone() for t in pair) for pair in source)
        workspace=ReplayWorkspace(source,CacheIdentity("model","tokens","torch.int64"))
        dirty=torch.tensor([1,4])
        with self.assertRaisesRegex(RuntimeError,"intentional"):
            with workspace.borrow(dirty) as pairs:
                for tensor in pairs[0]:
                    tensor.index_fill_(-2,dirty,-2)
                with self.assertRaisesRegex(RuntimeError,"already borrowed"):
                    with workspace.borrow(dirty):
                        pass
                raise RuntimeError("intentional")
        for tensor,old,shared in zip(workspace.buffers[0],expected[0],source[0]):
            self.assertTrue(torch.equal(tensor,old))
            self.assertTrue(torch.equal(shared,old))
