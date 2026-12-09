import unittest

from src.storage.loopback import Slot


class SlotTests(unittest.TestCase):
    def test_cancel_waits_for_transport_and_late_completion_is_rejected(self):
        slot = Slot()
        old = slot.reserve("job")
        old_transfer = slot.begin(old)
        other_old_transfer = slot.begin(old)
        slot.cancel(old)
        with self.assertRaisesRegex(ValueError, "drain"):
            slot.release(old)
        with self.assertRaisesRegex(ValueError, "owned"):
            slot.reserve("another")
        self.assertFalse(slot.complete(old, old_transfer))
        self.assertFalse(slot.complete(old, old_transfer))
        with self.assertRaisesRegex(ValueError, "drain"):
            slot.release(old)
        self.assertFalse(slot.complete(old, other_old_transfer))
        slot.release(old)
        new = slot.reserve("job")
        self.assertNotEqual(old, new)
        new_transfer = slot.begin(new)
        self.assertFalse(slot.complete(old, old_transfer))
        self.assertTrue(slot.complete(new, new_transfer))
        slot.release(new)
