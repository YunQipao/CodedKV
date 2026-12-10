"""Byte-budget LRU with real RS payloads and public prefix-reference order."""
import argparse
from collections import Counter, OrderedDict
import hashlib
import json
from pathlib import Path
import random
import time

from src.coding.isal import Codec, VerifiedStripe

POLICIES=("direct","selective_replica","rs64","replica3")


def construct(codec,key,method,seed,hot,shard_bytes):
    rng=random.Random(f"phase3b:{seed}:{key}")
    source=tuple(rng.randbytes(shard_bytes) for _ in range(4))
    nodes=rng.sample(range(6),6)
    if method=="rs64":
        identity=f"capacity:{seed}:{key}"
        manifest, packets=codec.encode(identity,source)
        chunks=tuple((frozenset([nodes[i]]),bytes(r.payload)) for i,r in enumerate(packets))
        return manifest,chunks
    copies=3 if method=="replica3" else 2 if method=="selective_replica" and key in hot else 1
    chunks=tuple((frozenset([nodes[i],*rng.sample([n for n in nodes if n!=nodes[i]],copies-1)]),data)
                 for i,data in enumerate(source))
    return None,chunks


def available(codec, object_, faults):
    manifest,chunks=object_
    surviving={i:blob for i,(places,blob) in enumerate(chunks) if places-faults}
    if manifest is not None and len(surviving)>=codec.k:
        verified=VerifiedStripe(codec,manifest,manifest.identity)
        for i in sorted(surviving)[:codec.k]:
            if not verified.accept(i,surviving[i]):
                raise ValueError("invalid resident shard")
        result=verified.recover()
        return len(result),sum(i not in surviving for i in result)
    return sum(i<codec.k for i in surviving),0


def charge(obj):
    return sum(len(hosts)*len(payload) for hosts,payload in obj[1])


def trial(codec, commands, faults, method, seed, hot, budget, shard_bytes):
    resident=OrderedDict()
    used=peak=hit=exact=partial=evictions=recovered=generated_bytes=0
    for key in commands:
        if key in resident:
            hit+=1
            resident.move_to_end(key)
            n,restore=available(codec,resident[key],faults)
            exact+=n==4
            partial+=n
            recovered+=restore
        else:
            obj=construct(codec,key,method,seed,hot,shard_bytes)
            cost=charge(obj)
            while resident and used+cost>budget:
                _,old=resident.popitem(last=False)
                used-=charge(old)
                evictions+=1
            if used+cost<=budget:
                resident[key]=obj
                used+=cost
                peak=max(peak,used)
                generated_bytes+=cost
    return dict(offered=len(commands),resident_hits=hit,exact_hits=exact,
                available_original_shards=partial,parity_recovered_shards=recovered,
                evictions=evictions,resident_objects=len(resident),resident_bytes=used,
                peak_budget_bytes=peak,materialized_bytes=generated_bytes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--requests",type=int,default=1200)
    p.add_argument("--shard-bytes",type=int,default=16384)
    p.add_argument("--budget-mib",type=int,default=4)
    args=p.parse_args()
    codec=Codec(args.library,6,4)
    raw=args.trace.read_bytes()
    sequence=[tuple(row["hash_ids"][:4]) for row in map(json.loads,raw.splitlines())
              if len(row["hash_ids"])>=4]
    development,offers=sequence[:args.requests],sequence[args.requests:args.requests*2]
    if len(offers)<args.requests:
        raise ValueError("insufficient trace")
    counts=Counter(development)
    # Hot replicas are picked using an earlier disjoint request window.
    hot=set(k for k,n in counts.items() if n>=2)
    begin=time.perf_counter()
    with args.output.open("x") as f:
        def emit(**row):
            f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
        emit(type="meta",commit=args.commit,trace_sha256=hashlib.sha256(raw).hexdigest(),
             trace_fields="first four prefix block hashes; request order",training=len(development),
             offered=len(offers),objects=len(set(offers)),payload="synthetic bytes",shard_bytes=args.shard_bytes,
             physical_cache=True,engine="single-process LRU; no network or GPU")
        for seed in (417,613,829):
            perm=random.Random(seed).sample(range(6),6)
            for loss in (0,1,2):
                for method in POLICIES:
                    # Equal bytes across all policies. RS and replica3 also share a two-node guarantee.
                    start=time.perf_counter()
                    output=trial(codec,offers,frozenset(perm[:loss]),method,seed,hot,args.budget_mib*2**20,
                                 args.shard_bytes)
                    emit(type="trial",seed=seed,loss=loss,method=method,budget_bytes=args.budget_mib*2**20,
                         wall_s=time.perf_counter()-start,**output)
        emit(type="end",wall_s=time.perf_counter()-begin)
