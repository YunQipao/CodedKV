"""Systematic GF(2^8) coding using the pinned ISA-L shared library."""
import ctypes as c
from dataclasses import dataclass
import hashlib

Byte = c.c_uint8
Pointer = c.POINTER(Byte)


@dataclass(frozen=True)
class Manifest:
    identity: str
    n: int
    k: int
    mode: str
    shard_bytes: int
    digests: tuple[bytes, ...]


@dataclass
class Shard:
    index: int
    identity: str
    payload: bytearray


def digest(payload):
    return hashlib.sha256(payload).digest()


class Codec:
    def __init__(self, library, n, k, mode="rs"):
        if not 1 <= k < n <= 255 or mode not in {"xor", "rs"}:
            raise ValueError("invalid (n,k) or mode")
        if mode == "xor" and n != k + 1:
            raise ValueError("XOR requires exactly one parity shard")
        self.n, self.k, self.mode = n, k, mode
        lib = c.CDLL(str(library))
        lib.gf_gen_cauchy1_matrix.argtypes = [Pointer, c.c_int, c.c_int]
        lib.gf_gen_cauchy1_matrix.restype = None
        lib.gf_invert_matrix.argtypes = [Pointer, Pointer, c.c_int]
        lib.gf_invert_matrix.restype = c.c_int
        lib.ec_init_tables.argtypes = [c.c_int, c.c_int, Pointer, Pointer]
        lib.ec_init_tables.restype = None
        lib.ec_encode_data.argtypes = [c.c_int, c.c_int, c.c_int, Pointer,
                                       c.POINTER(Pointer), c.POINTER(Pointer)]
        lib.ec_encode_data.restype = None
        self.lib = lib
        self.matrix = (Byte * (n * k))()
        if mode == "xor":
            for row in range(k):
                self.matrix[row * k + row] = 1
            self.matrix[k * k:] = [1] * k
        else:
            lib.gf_gen_cauchy1_matrix(self.matrix, n, k)
        self.encode_tables = self.tables(self.matrix[k * k:], n - k)

    def tables(self, rows, count):
        tables = (Byte * (32 * self.k * count))()
        coefficients = (Byte * len(rows))(*rows)
        self.lib.ec_init_tables(self.k, count, coefficients, tables)
        return tables

    def apply(self, inputs, outputs, tables):
        count = len(outputs)
        length = len(inputs[0])
        if len(inputs) != self.k or length <= 0 or length > 2**31 - 1:
            raise ValueError("invalid ISA-L input length")
        if any(len(payload) != length for payload in (*inputs, *outputs)):
            raise ValueError("shards must have equal length")
        views = [(Byte * length).from_buffer(payload) for payload in (*inputs, *outputs)]
        left = (Pointer * self.k)(*(c.cast(view, Pointer) for view in views[:self.k]))
        right = (Pointer * count)(*(c.cast(view, Pointer) for view in views[self.k:]))
        self.lib.ec_encode_data(length, self.k, count, tables, left, right)

    def encode(self, identity, data):
        if len(data) != self.k:
            raise ValueError("invalid number of original shards")
        originals = [bytearray(payload) for payload in data]
        parity = [bytearray(len(originals[0])) for _ in range(self.n - self.k)]
        self.apply(originals, parity, self.encode_tables)
        payloads = originals + parity
        manifest = Manifest(identity, self.n, self.k, self.mode, len(originals[0]),
                            tuple(digest(payload) for payload in payloads))
        return manifest, [Shard(i, identity, payload) for i, payload in enumerate(payloads)]

    def recovery_tables(self, indices, missing):
        if len(indices) != self.k or len(set(indices)) != self.k:
            raise ValueError("need k independent shards")
        rows = (Byte * (self.k ** 2))(*(self.matrix[row * self.k + col]
                                       for row in indices for col in range(self.k)))
        inverse = (Byte * (self.k ** 2))()
        if self.lib.gf_invert_matrix(rows, inverse, self.k):
            raise ValueError("singular coefficient matrix")
        return self.tables([inverse[row * self.k + col]
                            for row in missing for col in range(self.k)], len(missing))

    def recover(self, manifest, shards, expected_identity, detail=None):
        if (manifest.identity, manifest.n, manifest.k, manifest.mode) != (
            expected_identity, self.n, self.k, self.mode
        ):
            raise ValueError("manifest layout or identity mismatch")
        good = {}
        for shard in shards:
            i = shard.index
            if (0 <= i < self.n and shard.identity == expected_identity and i not in good
                    and len(shard.payload) == manifest.shard_bytes
                    and digest(shard.payload) == manifest.digests[i]):
                good[i] = shard.payload
        if len(good) < self.k:
            raise ValueError("need k independent validated shards")
        missing = [i for i in range(self.k) if i not in good]
        if missing:
            indices = sorted(good)[:self.k]
            outputs = [bytearray(manifest.shard_bytes) for _ in missing]
            self.apply([good[i] for i in indices], outputs, self.recovery_tables(indices, missing))
            if any(digest(payload) != manifest.digests[i] for i, payload in zip(missing, outputs)):
                raise ValueError("decoded contents disagree with trusted manifest")
            good.update(zip(missing, outputs))
        if detail is not None:
            detail["recovered_shards"] = len(missing)
        return [good[i] for i in range(self.k)]
