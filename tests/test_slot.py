import unittest

from src.storage.loopback import Slot


class SlotTests(unittest.TestCase):
    def test_cancel_waits_for_transport_and_late_completion_is_rejected(self):
        slot = Slot()
        old = slot.reserve("job")
        slot.begin(old)
        slot.cancel(old)
        with self.assertRaisesRegex(ValueError, "drain"):
            slot.release(old)
        with self.assertRaisesRegex(ValueError, "owned"):
            slot.reserve("another")
        self.assertFalse(slot.complete(old))
        slot.release(old)
        new = slot.reserve("job")
        self.assertNotEqual(old, new)
        slot.begin(new)
        self.assertFalse(slot.complete(old))
        self.assertTrue(slot.complete(new))
        slot.release(new)
