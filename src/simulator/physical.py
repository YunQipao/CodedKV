"""Event model of framed persistent lane queues, server queues, and integrity work."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import random

from src.simulator.engine import EventQueue, Resource


@dataclass
class Observations:
    dispatch: dict
    wire: tuple
    sha: tuple
    repair: tuple


@dataclass
class Request:
    index: int
    at: float
    hosts: list
    method: str
    slow: dict
    absent: set
    timeout: float
    hedge: float
    wanted: int
    burst: int
    sampled_delay: float = 0.
    launch: float = 0.
    deadline: float = 0.
    result: dict | None = None
    remaining: deque = field(default_factory=deque)
    good: set = field(default_factory=set)
    in_flight: int = 0
    issued: int = 0
    bytes: int = 0


class Lane:
    def __init__(self):
        self.queue = deque()
        self.busy = False

    def load(self):
        return len(self.queue) + self.busy


class Simulator:
    def __init__(self, observed, seed, nodes=6, k=4, lanes=2, node_share=.45):
        self.e = EventQueue()
        self.nodes = [Resource() for _ in range(nodes)]
        self.lanes = [[Lane() for _ in range(lanes)] for _ in self.nodes]
        self.client = Resource()
        self.observed = observed
        self.rng = random.Random(seed)
        self.k = k
        self.node_share = node_share

    def sample(self, values):
        return self.rng.choice(values) if values else 0.

    def submit(self, req):
        req.sampled_delay = self.sample(self.observed.dispatch.get(req.burst, ()))
        self.e.schedule(req.at+req.sampled_delay, self.start, req)

    def start(self, now, req):
        req.launch, req.deadline = now, now+req.timeout
        by_id = [list(hosts) for hosts in req.hosts]
        node_load = lambda node: sum(lane.load() for lane in self.lanes[node])
        order = list(range(len(by_id)))
        if req.method.startswith("replica"):
            by_id = [sorted(hosts, key=node_load) for hosts in by_id]
        if req.method == "load_aware":
            order.sort(key=lambda i:(node_load(by_id[i][0]),i))
        limit = (len(order) if req.method in {"any_k","hybrid_any"}
                 else min(len(order),self.k + int(req.method=="k_plus_one")))
        for index in order[:limit]:
            self.enqueue(now, req,index,by_id[index][0])
        if req.method not in {"k_first","k_plus_one"}:
            req.remaining.extend((i,by_id[i][0]) for i in order[limit:])
            req.remaining.extend((i,node) for i in order[:limit] for node in by_id[i][1:])
        self.e.schedule(now+req.hedge,self.hedge,req)
        self.e.schedule(now+req.timeout,self.timeout,req)

    def enqueue(self, now, req, index, node):
        lane = min(self.lanes[node], key=lambda candidate:candidate.load())
        lane.queue.append((req,index,node))
        req.in_flight += 1
        req.issued += 1
        if not lane.busy:
            self.next(now,lane)

    def next(self, now, lane):
        while lane.queue:
            req,index,node = lane.queue.popleft()
            if req.result is not None or now >= req.deadline:
                req.in_flight -= 1
                continue
            lane.busy = True
            # Server holds its queue through reply preparation/drain. The residual wire
            # sample captures socket and client wake-up and is split across the two.
            wire=self.sample(self.observed.wire)
            present=node not in req.absent
            node_duration=(wire*self.node_share if present else wire*.12)+req.slow.get(node,0.)
            at=self.nodes[node].reserve(now,node_duration)+(wire*(1-self.node_share) if present else wire*.12)
            self.e.schedule(at,self.received,lane,req,index,present)
            return
        lane.busy=False

    def hedge(self, now, req):
        if req.result is None and now < req.deadline:
            while req.remaining:
                i,node=req.remaining.popleft()
                if i not in req.good:
                    self.enqueue(now,req,i,node)

    def received(self, now, lane, req, index, present):
        self.next(now,lane)
        if present:
            req.bytes+=req.wanted
        if req.result is None:
            at = self.client.reserve(now,self.sample(self.observed.sha)) if present else now
            self.e.schedule(at,self.verified,req,index,present)

    def verified(self, now, req, index, present):
        req.in_flight-=1
        if req.result is not None:
            return
        if present and now<=req.deadline:
            req.good.add(index)
        if len(req.good)>=self.k:
            reconstructed=sum(i>=self.k for i in req.good)
            ready=self.client.reserve(now,self.sample(self.observed.repair)) if reconstructed else now
            self.finish(ready,req,True,reconstructed)
        elif not req.in_flight:
            if req.remaining:
                self.hedge(now,req)
            elif not req.remaining:
                self.finish(now,req,False,0)

    def timeout(self, now, req):
        if req.result is None:
            self.finish(now,req,False,0)

    def finish(self,now,req,success,decoded):
        req.result = dict(pred_ms=now-req.at,pred_ok=success,decoded=decoded,
                          original_count=sum(i<self.k for i in req.good),ready_ms=now)
