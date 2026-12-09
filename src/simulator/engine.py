"""Event-driven read, decode and GPU queues shared by experimental baselines."""
from dataclasses import dataclass
import heapq
import itertools


class EventQueue:
    def __init__(self):
        self.events = []
        self.sequence = itertools.count()

    def schedule(self, at, operation, *args):
        heapq.heappush(self.events, (at, next(self.sequence), operation, args))

    def run(self):
        while self.events:
            now, _, operation, args = heapq.heappop(self.events)
            operation(now, *args)


class Resource:
    def __init__(self):
        self.available = 0.

    def reserve(self, at, duration):
        start = max(self.available, at)
        self.available = start + duration
        return self.available


@dataclass
class Request:
    index: int
    key: int
    arrival: float
    cached: bool
    original_bytes: int
    generation_tokens: int = 8
    context: int = 1024


@dataclass
class Costs:
    node_fixed_ms: float
    node_ms_per_byte: float
    checked_decode_ms: float
    cpu_assemble_ms: float = 0.
    gpu_hit_ms: float = 0.
    gpu_prefill_ms: float = 0.
    gpu_replay_ms: float = 0.
    tpot_ms: float = 0.


class ReadSimulator:
    def __init__(self, config, costs, method, case, bandwidth_gbps=None, rtt_ms=0.,
                 replay_timeout_ms=None):
        self.config, self.costs = config, costs
        self.method, self.case = method, case
        self.n, self.k = config["nodes"], config["data_shards"]
        self.bandwidth, self.rtt = bandwidth_gbps, rtt_ms
        self.replay_timeout = replay_timeout_ms
        self.events = EventQueue()
        self.nodes = [Resource() for _ in range(self.n)]
        self.link, self.cpu, self.gpu = Resource(), Resource(), Resource()
        self.rows = {}

    def submit(self, request, prefer=0):
        self.events.schedule(request.arrival, self.start, request, prefer)

    def start(self, now, request, prefer):
        method, key = self.method, request.key
        coded = method in {"uniform_ec", "ec_cache_any_k", "fixed_timeout_ec_replay"}
        nodes = [(key + i) % self.n for i in range(self.n if coded else 1)]
        if method == "selective_replication" and key < self.config["objects"] // 2:
            nodes.append((key + 3) % self.n)
            if prefer % 2:
                nodes.reverse()
        if method == "query_hole_only":
            nodes = [(key + i) % self.n for i in range(self.k)]
        count = self.k if coded or method == "query_hole_only" else 1
        payload_size = request.original_bytes // count
        row = {"index": request.index, "arrival_ms": now, "key": key, "method": method,
               "status": "pending", "bytes": 0, "issued": 0, "cache_hit": request.cached,
               "affected": bool(set(nodes) & set(self.case["slow"] + self.case["missing"]))}
        self.rows[request.index] = row
        if not request.cached or method == "no_cache":
            self.finish(now, row, request, self.costs.gpu_prefill_ms, "prefill")
            return
        if method in {"full_hit", "ideal_read"}:
            self.finish(now, row, request, self.costs.gpu_hit_ms, "hit")
            return
        selected = []
        replay_only = method == "query_hole_only"
        hybrid = method == "fixed_timeout_ec_replay"
        initial = self.n if method in {"ec_cache_any_k", "fixed_timeout_ec_replay"} else count
        issued = set()

        def complete(at, i, served):
            if served:
                row["bytes"] += payload_size
            if row["status"] != "pending":
                return
            if served:
                selected.append(i)
            if len(selected) == count:
                reconstructed = coded and any(i >= self.k for i in selected)
                overhead = self.costs.checked_decode_ms if reconstructed else self.costs.cpu_assemble_ms
                self.finish(self.cpu.reserve(at, overhead), row, request, self.costs.gpu_hit_ms,
                            "exact_ec" if reconstructed else "direct")
            elif not served and len(issued) < len(nodes):
                hedge(at)

        def network_start(at, i, served):
            duration = payload_size * 8 / (self.bandwidth * 1e6) if self.bandwidth and served else 0.
            end = self.link.reserve(at, duration) if self.bandwidth and served else at
            self.events.schedule(end + self.rtt / 2, complete, i, served)

        def issue(at, i):
            if i in issued:
                return
            issued.add(i)
            row["issued"] += 1
            node = nodes[i]
            served = node not in self.case["missing"]
            local = self.costs.node_fixed_ms + payload_size * self.costs.node_ms_per_byte * served
            if node in self.case["slow"]:
                local += self.config["slow_ms"]
            end = self.nodes[node].reserve(at + self.rtt / 2, local)
            self.events.schedule(end, network_start, i, served)

        def hedge(at):
            if row["status"] == "pending":
                for i in range(initial, len(nodes)):
                    issue(at, i)

        def timeout(at):
            if row["status"] != "pending":
                return
            if hybrid or replay_only:
                missing = self.k - len([i for i in selected if i < self.k])
                # Benchmark uses replay only for one/two fixed repair units. Larger loss falls back.
                if missing in (1, 2):
                    self.finish(at, row, request, self.costs.gpu_hit_ms + self.costs.gpu_replay_ms,
                                "local_replay")
                else:
                    self.finish(at, row, request, self.costs.gpu_prefill_ms, "prefill_fallback")
            else:
                row.update(status="unavailable_or_timeout", read_ms=at - request.arrival)

        for i in range(initial):
            issue(now, i)
        self.events.schedule(now + self.config["hedge_ms"], hedge)
        limit = self.replay_timeout if hybrid or replay_only else self.config["timeout_ms"]
        self.events.schedule(now + limit, timeout)

    def finish(self, now, row, request, compute_ms, path):
        gpu_start = max(now, self.gpu.available)
        first = gpu_start + compute_ms
        end = self.gpu.reserve(now, compute_ms + self.costs.tpot_ms * (request.generation_tokens - 1))
        row.update(status="ok", path=path, read_ms=now - request.arrival,
                   gpu_queue_ms=gpu_start - now, ttft_ms=first - request.arrival,
                   tpot_ms=self.costs.tpot_ms, end_to_end_ms=end - request.arrival)
