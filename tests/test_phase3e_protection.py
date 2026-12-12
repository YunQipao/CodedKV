import collections
import unittest

from scripts.phase3e_protection import simulate


class ProtectionAccountingTest(unittest.TestCase):
    def setUp(self):
        self.key = bytes(range(16))
        self.rows = [(512, 32, i, [self.key]) for i in range(10)]
        self.heat = collections.Counter({self.key: 2})

    def run_policy(self, protection, budget, frequency=0):
        return simulate(self.rows, budget, 1, 'lru', protection, 417, frequency, self.heat)

    def test_real_storage_expansion_changes_admission(self):
        direct = self.run_policy('direct', 768)
        rs = self.run_policy('rs64', 768)
        replica = self.run_policy('replica3', 768)
        self.assertEqual(direct['resident_bytes'], 512)
        self.assertEqual(rs['resident_bytes'], 768)
        self.assertEqual(direct['missing_cacheable_tokens'], 0)
        self.assertEqual(rs['missing_cacheable_tokens'], 0)
        self.assertEqual(replica['missing_cacheable_tokens'], 8*512)

    def test_two_node_guarantee_requires_space(self):
        rs = self.run_policy('rs64', 1536, 1)
        replica = self.run_policy('replica3', 1536, 1)
        direct = self.run_policy('direct', 1536, 1)
        self.assertEqual(rs['missing_cacheable_tokens'], 0)
        self.assertEqual(replica['missing_cacheable_tokens'], 0)
        self.assertGreater(direct['missing_cacheable_tokens'], 0)

    def test_whole_hot_copy_is_not_half_piece_copy(self):
        half = self.run_policy('hot', 768)
        whole = self.run_policy('hot_full', 768)
        self.assertEqual(half['resident_bytes'], 768)
        self.assertEqual(whole['resident_bytes'], 0)

    def test_fills_cannot_hit_the_same_request(self):
        rows = [(512, 32, i, [bytes([i])*16]) for i in range(10)]
        result = simulate(rows, 100*512, 1, 'lru', 'direct', 417, 0, {})
        self.assertEqual(result['missing_cacheable_tokens'], 8*512)


if __name__ == '__main__':
    unittest.main()
