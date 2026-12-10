"""Physical TCP/ISA-L pilot for background verification and conditional parity."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time

from src.coding.isal import Codec, VerifiedStripe, digest
from src.storage.persistent import persistent_nodes
from src.storage.read_policy import layout, retrieve

NOW=time.monotonic_ns


def ingest(checker,pending,object_):
    start=time.thread_time_ns()
    verified={}
    for index,data in pending:
        ok=(checker.accept(index,data) if checker is not None
            else len(data)==object_.shard_bytes and digest(data)==object_.checksums[index])
        if ok:
            verified[index]=data
    recovered={}
    if checker is not None and len(checker)>=checker.codec.k and len(checker.originals())<checker.codec.k:
        recovered={i:bytes(b) for i,b in checker.recover().items()}
    return verified,recovered,time.thread_time_ns()-start


async def read_background(lanes, codec, obj, delays, absent, offer_ns, cutoff, method, pool,
                          *, admission=None, publish=None):
    stop=asyncio.Event()
    tasks={}
    verified={}
    decoded={}
    spent=0
    last_verify=0
    loop=asyncio.get_running_loop()
    checker=VerifiedStripe(codec,obj.manifest,obj.identity) if obj.manifest else None

    def issue(i):
        node=obj.placements[i][0]
        lane=min(lanes[node],key=lambda r:r.inflight)
        tasks[i]=asyncio.create_task(lane.batch([(obj.key*codec.n+i,delays.get(node,0),node in absent)],stop))

    for i in range(codec.k + (2 if method=="background_all" else 0)):
        issue(i)

    async def maintain():
        nonlocal spent,decoded,last_verify
        seen=set()
        requested_parity=method!="conditional"
        while not stop.is_set():
            if not requested_parity and NOW()>=offer_ns+3_000_000:
                requested_parity=True
                missing=codec.k-sum(index<codec.k for index in verified)
                for i in range(codec.k, codec.k+min(missing,2)):
                    issue(i)
            arrived=[(i,value.result()[0].payload) for i,value in tasks.items()
                     if value.done() and i not in seen]
            if arrived:
                seen.update(i for i,_ in arrived)
                payloads=[(i,val) for i,val in arrived if val is not None and i not in verified]
                if payloads:
                    accepted,recovered,cpu=await loop.run_in_executor(pool,ingest,checker,payloads,obj)
                    spent+=cpu
                    if stop.is_set():
                        break
                    verified.update(accepted)
                    if recovered:
                        decoded=recovered
                    last_verify=NOW()
            if sum(i < codec.k for i in verified) == codec.k:
                break
            await asyncio.sleep(.0003)

    coordinator=asyncio.create_task(maintain())
    try:
        if admission is None:
            await asyncio.sleep(max(0,(cutoff-NOW())/1e9))
        else:
            await admission.wait()
        start=NOW()
        originals={i:data for i,data in verified.items() if i<codec.k}
        result=originals if len(originals)==codec.k or not decoded else decoded
        stop.set()
        bind_ns=NOW()-start
        if publish is not None:
            publish.set_result((result,tuple(sorted(originals)),bind_ns))
    finally:
        stop.set()
        try:
            await asyncio.shield(coordinator)
        finally:
            io=await asyncio.gather(*tasks.values())
    return dict(originals=tuple(sorted(originals)), payloads=result,bind_ns=bind_ns,
                received_bytes=sum(len(r[0].payload or b"") for r in io),
                parity_requested=sum(i>=codec.k for i in tasks),
                parity_used=len(result)==codec.k and len(originals)<codec.k,
                worker_cpu_ns=spent,coordinator_last_verification_ns=last_verify)


async def run(args,emit):
    start=NOW()
    codec=Codec(args.library,6,4)
    rng=random.Random(3317)
    data=[[rng.randbytes(args.shard_bytes) for _ in range(codec.k)] for _ in range(args.objects)]
    emit(type="meta",commit=args.commit,objects=args.objects,shard_bytes=args.shard_bytes,
         admission_hold_ms=args.admission_ms,physical_loopback=True,synthetic_availability=True,
         payload="seed 3317 pseudorandom bytes",repeats=args.repeats)
    loop=asyncio.get_running_loop()
    before=time.process_time_ns()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for seed in range(args.repeats):
            workload=random.Random(9001+seed)
            keys=[workload.randrange(args.objects) for _ in range(args.offers)]
            methods=["originals","legacy_lock","background_all","conditional"]
            workload.shuffle(methods)
            for method in methods:
                storage,objects,stored=layout(codec,data,"direct" if method=="originals" else method,seed)
                async with persistent_nodes(storage) as lanes:
                    for scenario in ("normal","two_slow","one_absent","three_absent"):
                        base=NOW()
                        async def request(i,key):
                            scheduled=base + i*8_000_000
                            await asyncio.sleep(max(0,(scheduled-NOW())/1e9))
                            object_=objects[key]
                            absent_count={"normal":0,"two_slow":0,"one_absent":1,"three_absent":3}[scenario]
                            # Hold original placement and fault identities constant across methods.
                            faults={object_.placements[j][0] for j in range(absent_count)}
                            delays=({object_.placements[j][0]:22 for j in (0,1)} if scenario=="two_slow" else {})
                            begin=NOW()
                            cutoff=begin+int(args.admission_ms*1e6)
                            if method=="legacy_lock":
                                read=await retrieve(lanes,codec,object_,"any_k",delays,faults,
                                                    timeout_ms=4,hedge_ms=3,retain_until_admission=True)
                                await asyncio.sleep(max(0,(cutoff-NOW())/1e9))
                                binding=NOW()
                                originals=set(i for i in read.accepted if i<codec.k)
                                result=read.bind_at_admission()
                                bound=NOW()-binding
                                trace=await read.drain()
                                d=dict(originals=len(originals)+result["new_originals"],payloads=read.originals,
                                       bind_ns=bound,received_bytes=sum(t["bytes"] for t in trace),
                                       parity_requested=2,parity_used=bool(read.decoded),worker_cpu_ns=None)
                            else:
                                d=await read_background(lanes,codec,object_,delays,faults,begin,cutoff,method,pool)
                                d["originals"]=len(d["originals"])
                            returned=d.pop("payloads")
                            exact=all(payload==data[key][idx] for idx,payload in returned.items())
                            return dict(type="request",seed=seed,scenario=scenario,method=method,offer=i,key=key,
                                        stored_bytes=stored,exact=exact,available=len(returned),
                                        independent_recovered=len(returned)-d["originals"],**d)
                        for row in await asyncio.gather(*(request(i,key) for i,key in enumerate(keys))):
                            emit(**row)
                            if not row["exact"]:
                                raise RuntimeError("byte exactness gate failed")
    emit(type="end",wall_s=(NOW()-start)/1e9,client_cpu_s=(time.process_time_ns()-before)/1e9)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit",required=True)
    p.add_argument("--library",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--shard-bytes",type=int,default=262144)
    p.add_argument("--objects",type=int,default=24)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--offers",type=int,default=24)
    p.add_argument("--admission-ms",type=float,default=12)
    args=p.parse_args()
    with args.output.open("x") as f:
        def emit(**row):
            f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
        asyncio.run(run(args,emit))
