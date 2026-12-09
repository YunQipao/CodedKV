"""Common integrity, framing and read service for fixed strong policies."""
import asyncio
from dataclasses import dataclass
import random
import time

from src.coding.isal import VerifiedStripe, digest


@dataclass(frozen=True)
class Object:
    key: int
    placements: tuple[tuple[int, ...], ...]
    checksums: tuple[bytes, ...]
    manifest: object
    shard_bytes: int
    identity: str


def layout(codec, data, method, seed, namespace="micro"):
    """One systematic shard per node, with separately placed hot replicas."""
    nodes = [dict() for _ in range(codec.n)]
    objects, stored = [], 0
    coded = method not in {"direct", "replica", "replica_r3", "query_hole", "cake"}
    for key, data_parts in enumerate(data):
        rng = random.Random(seed + key * 65537)
        identity = f"{namespace}:{seed}:{key}"
        if coded:
            manifest, packets = codec.encode(identity, data_parts)
            payloads = [bytes(item.payload) for item in packets]
            checksums = manifest.digests
        else:
            manifest, payloads = None, data_parts
            checksums = tuple(digest(payload) for payload in payloads)
        permutation = rng.sample(range(codec.n), codec.n)
        placement = []
        for i, payload in enumerate(payloads):
            primary = permutation[i]
            alt = [node for node in permutation if node != primary]
            count = 3 if method == "replica_r3" else (2 if method == "replica" and key < len(data)//2 else 1)
            hosts = (primary, *rng.sample(alt, count-1))
            for host in hosts:
                nodes[host][key*codec.n+i] = payload
                stored += len(payload)
            placement.append(hosts)
        objects.append(Object(key, tuple(placement), checksums, manifest, len(data_parts[0]), identity))
    return nodes, objects, stored


@dataclass
class ReadResult:
    originals: dict
    decoded: int
    begun_ns: int
    decided_ns: int
    ready_ns: int
    sha_timing_ns: dict
    transfers: list
    initial: int
    chosen: set
    cancel: asyncio.Event
    verified: object
    accepted: dict
    object: Object
    data_shards: int
    admission_open: bool

    def bind_at_admission(self):
        """Take one immutable receipt snapshot before GPU work is admitted."""
        if not self.admission_open:
            raise RuntimeError("admission is closed for this request")
        self.admission_open = False
        obj, k = self.object, self.data_shards
        cutoff = time.monotonic_ns()
        self.cancel.set()
        if len(self.originals) == k:
            return {"bind_ns": cutoff, "used_late_bytes": 0, "new_originals": 0, "late_validated": 0}
        before = len(self.originals)
        first = set(self.accepted)
        completed = [(i,task,task.result()) for i,_,task in self.transfers
                     if task.done() and not task.cancelled()]
        checked = 0
        available = {i: task for i, _, task in self.transfers if task in self.chosen}
        for i, task, receipt in sorted(completed, key=lambda row: row[-1].received_ns):
            if receipt.received_ns > cutoff or receipt.payload is None or i in self.accepted:
                continue
            if len(receipt.payload) != obj.shard_bytes:
                continue
            valid = (self.verified.accept(i,receipt.payload) if self.verified is not None
                     else digest(receipt.payload) == obj.checksums[i])
            checked += 1
            if valid:
                self.accepted[i] = receipt.payload
                available[i] = task
        originals = {i: b for i,b in self.accepted.items() if i < k}
        if self.verified is not None and len(self.verified) >= k and len(originals) < k:
            self.decoded = k - len(originals)
            self.originals = self.verified.recover()
            used = set(sorted(self.accepted)[:k])
        else:
            self.originals = originals
            used = set(originals)
        chosen_now = used - first
        self.chosen = {available[i] for i in used}
        chosen_updates = {available[i] for i in chosen_now}
        late_bytes = sum(len(receipt.payload) for _, task, receipt in completed
                         if task in chosen_updates and receipt.received_ns > self.decided_ns)
        return dict(bind_ns=cutoff, used_late_bytes=late_bytes,
                    new_originals=max(0,len(originals)-before),late_validated=checked)

    async def drain(self):
        pending = asyncio.gather(*(t for _, _, t in self.transfers))
        try:
            receipts = await asyncio.shield(pending)
        except asyncio.CancelledError:
            self.cancel.set()
            await pending
            raise
        sequence = []
        for (i, node, task), receipt in zip(self.transfers, receipts):
            data = receipt.payload
            sequence.append({
                "shard": i, "node": node, "disposition": receipt.disposition,
                "bytes": len(data) if data else 0,
                "chosen": task in self.chosen,
                "queued_ms": ((receipt.wire_ns or receipt.received_ns) - receipt.requested_ns)/1e6,
                "wire_ms": (receipt.received_ns - receipt.wire_ns)/1e6 if receipt.wire_ns else None,
                "node_queue_ms": (receipt.node_started_ns-receipt.node_queued_ns)/1e6 if receipt.node_started_ns else None,
                "node_prepare_ms": (receipt.node_ready_ns-receipt.node_started_ns)/1e6 if receipt.node_started_ns else None,
                "ready_off_ms": (receipt.received_ns-self.begun_ns)/1e6,
                "late": receipt.received_ns > self.decided_ns,
            })
        return sequence


async def retrieve(lanes, codec, obj, method, slow, absent, *, timeout_ms, hedge_ms,
                   defer_recovery=False, retain_until_admission=False):
    """Start a fixed policy, snapshot accepted reads at the decision, drain separately."""
    start = time.monotonic_ns()
    deadline = start + int(timeout_ms * 1e6)
    hedge = start + int(hedge_ms * 1e6)
    cancel = asyncio.Event()
    validated = VerifiedStripe(codec, obj.manifest, obj.identity) if obj.manifest else None
    accepted = {}
    attempts = {}
    sent = []
    pending = set()
    used = set()
    checked_ns = 0

    def load(node):
        return sum(lane.inflight for lane in lanes[node])

    def issue(i, node):
        if (i, node) in used:
            return
        lane = min(lanes[node], key=lambda candidate: candidate.inflight)

        async def attempt():
            key = obj.key*codec.n+i
            return (await lane.batch([(key, slow.get(node, 0), node in absent)], cancel))[0]

        task = asyncio.create_task(attempt())
        pending.add(task)
        used.add((i, node))
        attempts[task] = (i, node)
        sent.append((i, node, task))

    indexes = list(range(len(obj.placements)))
    by_shard = {}
    for i, hosts in enumerate(obj.placements):
        by_shard[i] = sorted(hosts, key=load) if method.startswith("replica") else list(hosts)
    if method == "cake":
        indexes.reverse()
    if method == "load_aware":
        indexes.sort(key=lambda i: (load(by_shard[i][0]), i))
    first = (len(indexes) if method in {"any_k", "hybrid_any"}
             else min(len(indexes), codec.k+1 if method == "k_plus_one" else codec.k))
    for i in indexes[:first]:
        issue(i, by_shard[i][0])
    remaining = [(i, by_shard[i][0]) for i in indexes[first:]]
    remaining += [(i, node) for i in indexes[:first] for node in by_shard[i][1:]]
    if method in {"k_first", "k_plus_one"}:
        remaining = []

    chosen = set()
    try:
        while len(accepted) < codec.k:
            now = time.monotonic_ns()
            if now >= deadline:
                break
            if remaining and (now >= hedge or not pending):
                for i, node in remaining:
                    if i not in accepted:
                        issue(i, node)
                remaining.clear()
            if not pending:
                break
            wake = min(deadline, hedge) if remaining else deadline
            done, pending = await asyncio.wait(pending, timeout=max(0., (wake-now)/1e9),
                                               return_when=asyncio.FIRST_COMPLETED)
            for task in sorted(done, key=lambda t: t.result().received_ns):
                receipt = task.result()
                i, _ = attempts[task]
                payload = receipt.payload
                if payload is None or receipt.received_ns > deadline or i in accepted:
                    continue
                start_sha = time.perf_counter_ns()
                if validated is not None:
                    valid = validated.accept(i, payload)
                else:
                    valid = len(payload) == obj.shard_bytes and digest(payload) == obj.checksums[i]
                checked_ns += time.perf_counter_ns() - start_sha
                if valid:
                    accepted[i] = payload
                    chosen.add(task)
                    if len(accepted) == codec.k:
                        break
    except asyncio.CancelledError:
        cancel.set()
        await asyncio.gather(*(task for _, _, task in sent))
        raise
    decided = time.monotonic_ns()
    if not retain_until_admission:
        cancel.set()
    originals = {i: payload for i, payload in accepted.items() if i < codec.k}
    decoded = 0
    if validated is not None and len(validated) >= codec.k and not (defer_recovery or retain_until_admission):
        decoded = codec.k - len(originals)
        originals = validated.recover()
    timing = dict(validated.time_ns) if validated is not None else {"input_sha": checked_ns}
    return ReadResult(originals, decoded, start, decided, time.monotonic_ns(), timing,
                      sent, first, chosen, cancel, validated, accepted, obj, codec.k,
                      retain_until_admission)
