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
