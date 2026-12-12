import hashlib,time,unittest
from src.storage.verified_loading import LoadFixture

class LoadingTest(unittest.TestCase):
    def test_real_tcp_bytes_and_verification(self):
        payload=bytes(range(256))*257
        with LoadFixture({0:('model:tokens:position:version',payload)},nodes=1) as fixture:
            receipt=fixture.submit(0).result(3)
            self.assertEqual(receipt.payload,payload)
            self.assertEqual(receipt.sha256,hashlib.sha256(payload).hexdigest())
            self.assertLessEqual(receipt.received_ns,receipt.verified_ns)
    def test_corrupt_and_wrong_identity_rejected(self):
        with LoadFixture({0:('v1',b'correct')},nodes=1) as fixture:
            with self.assertRaises(ValueError):fixture.submit(0,digest='0'*64).result(3)
            with self.assertRaises(ValueError):fixture.submit(0,identity='v2').result(3)
    def test_running_cancel_requires_drain(self):
        fixture=LoadFixture({0:('v1',b'correct')},nodes=1)
        future=fixture.submit(0,40)
        limit=time.monotonic()+2
        while not future.running() and time.monotonic()<limit:time.sleep(.001)
        self.assertFalse(future.cancel())
        fixture.close()
        self.assertTrue(future.done())
        self.assertEqual(future.result().payload,b'correct')

if __name__=='__main__':unittest.main()
