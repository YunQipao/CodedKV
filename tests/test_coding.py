import itertools
import os
from pathlib import Path
import random
import unittest

from src.coding.isal import Codec, Manifest, Shard


class CodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Path(os.environ["CODEDKV_ISAL"]).resolve()

    def test_all_erasures_and_sizes(self):
        rng = random.Random(4096)
        for n, k, mode in ((4, 3, "xor"), (4, 3, "rs"), (6, 4, "rs"), (10, 8, "rs")):
            codec = Codec(self.library, n, k, mode)
            for size in (1, 31, 64, 4097, 131072):
                originals = [bytes(size), bytes([255]) * size]
                originals.extend(rng.randbytes(size) for i in range(k - len(originals)))
                manifest, shards = codec.encode("original-generation", originals)
                self.assertEqual(sum(len(s.payload) for s in shards), n * size)
                for subset in itertools.combinations(shards, k):
                    self.assertEqual(codec.recover(manifest, subset, manifest.identity), originals)
                for _ in range(5):
                    subset = rng.sample(shards, k)
                    self.assertEqual(codec.recover(manifest, subset, manifest.identity), originals)

    def test_invalid_shards_cannot_replace_independent_originals(self):
        for n, k, mode in ((4, 3, "xor"), (6, 4, "rs")):
            codec = Codec(self.library, n, k, mode)
            data = [bytes([i + 1]) * 127 for i in range(k)]
            manifest, encoded = codec.encode("generation-a", data)
            original = encoded[0]
            modified = bytearray(original.payload)
            modified[13] ^= 1
            corrupt = Shard(0, manifest.identity, modified)
            replayed = Shard(0, "replay-generation-b", bytearray(original.payload))
            for invalid in (corrupt, replayed, encoded[1]):
                with self.assertRaisesRegex(ValueError, "independent"):
                    codec.recover(manifest, [invalid, *encoded[1:k]], manifest.identity)
                self.assertEqual(codec.recover(manifest, [invalid, *encoded[1:k+1]],
                                               manifest.identity), data)
            with self.assertRaisesRegex(ValueError, "identity"):
                codec.recover(manifest, encoded, "generation-b")
            # Tampering with the expected checksum is rejected at input or output validation.
            invalid_manifest = Manifest(manifest.identity, n, k, mode, manifest.shard_bytes,
                                        (manifest.digests[1], *manifest.digests[1:]))
            with self.assertRaisesRegex(ValueError, "decoded contents"):
                codec.recover(invalid_manifest, encoded[1:k+1], manifest.identity)


if __name__ == "__main__":
    unittest.main()
