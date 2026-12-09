"""Systematic GF(2^8) coding using the pinned ISA-L shared library."""
import ctypes as c
from dataclasses import dataclass
import hashlib
import time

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
        self.decode_tables = {}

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
        # ISA-L's input vectors are read-only; bytes remain alive for this synchronous call.
        sources = [c.c_char_p(payload) if isinstance(payload, bytes)
                   else (Byte * length).from_buffer(payload) for payload in inputs]
        targets = [(Byte * length).from_buffer(payload) for payload in outputs]
        left = (Pointer * self.k)(*(c.cast(view, Pointer) for view in sources))
        right = (Pointer * count)(*(c.cast(view, Pointer) for view in targets))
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


class VerifiedStripe:
    """Hold immutable, once-validated inputs for one pinned manifest and read."""

    def __init__(self, codec, manifest, expected_identity):
        if (manifest.identity, manifest.n, manifest.k, manifest.mode) != (
            expected_identity, codec.n, codec.k, codec.mode
        ):
            raise ValueError("manifest layout or identity mismatch")
        self.codec, self.manifest = codec, manifest
        self._good = {}
        self.time_ns = {}

    def __len__(self):
        return len(self._good)

    def _record(self, label, started):
        self.time_ns[label] = self.time_ns.get(label, 0) + time.perf_counter_ns() - started

    def accept(self, index, payload):
        if not isinstance(payload, bytes):
            raise TypeError("receipt must be immutable bytes")
        if not 0 <= index < self.manifest.n or len(payload) != self.manifest.shard_bytes:
            return False
        if index in self._good:
            return False
        start = time.perf_counter_ns()
        valid = digest(payload) == self.manifest.digests[index]
        self._record("input_sha", start)
        if valid:
            self._good[index] = payload
        return valid

    def originals(self):
        return {index: data for index, data in self._good.items() if index < self.codec.k}

    def recover(self, buffers=None):
        k = self.codec.k
        if len(self) < k:
            raise ValueError("need k independent validated shards")
        good = self.originals()
        missing = tuple(i for i in range(k) if i not in good)
        if missing:
            inputs = tuple(sorted(self._good)[:k])
            table_key = inputs, missing
            start = time.perf_counter_ns()
            tables = self.codec.decode_tables.get(table_key)
            if tables is None:
                tables = self.codec.recovery_tables(inputs, missing)
                if len(self.codec.decode_tables) >= 128:
                    self.codec.decode_tables.pop(next(iter(self.codec.decode_tables)), None)
                self.codec.decode_tables[table_key] = tables
            self._record("matrix_tables", start)
            start = time.perf_counter_ns()
            result = ([bytearray(self.manifest.shard_bytes) for _ in missing]
                      if buffers is None else list(buffers[:len(missing)]))
            if len(result) != len(missing):
                raise ValueError("not enough decode buffers")
            self._record("allocate", start)
            start = time.perf_counter_ns()
            self.codec.apply([self._good[i] for i in inputs], result, tables)
            self._record("kernel", start)
            start = time.perf_counter_ns()
            if any(digest(data) != self.manifest.digests[i] for i, data in zip(missing, result)):
                raise ValueError("decoded contents disagree with trusted manifest")
            self._record("output_sha", start)
            good.update(zip(missing, result))
        return good
