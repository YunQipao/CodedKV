"""A bounded physical BF16 TCP comparison at the actual GPU executor boundary."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time

from scripts.phase3b_parity import read_background
from src.coding.isal import Codec
from src.storage.persistent import persistent_nodes
from src.storage.read_policy import layout,retrieve

NOW=time.monotonic_ns
METHODS=("originals","legacy_lock","background_all","conditional")


async def run(args,emit):
    from scripts.phase25_e2e import gpu_request,make_items

    started=NOW()
    codec=Codec(args.library,6,4)
    settings=dict(stripe_width=16,contexts=[8192,8192],seed=7182,prefix_suffix=64)
    loop=asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as gpu, ThreadPoolExecutor(max_workers=1) as verify:
        model,revision,items=await loop.run_in_executor(gpu,make_items,args.model,settings)
        data=[item.bytes for item in items]
        lock=asyncio.Lock()
        emit(type="meta",commit=args.commit,manifest=revision,model=args.model.name,
             contexts=settings["contexts"],suffix_tokens=64,decode_tokens=8,offered_per_cell=args.offers,
             storage="persistent TCP loopback",gpu="one",scenarios=("normal","single_absent","single_slow"))
        for seed in (417,613):
            rng=random.Random(seed)
            work=[rng.randrange(len(items)) for _ in range(args.offers)]
            order=list(METHODS)
            rng.shuffle(order)
            for method in order:
                storage,objects,stored=layout(codec,data,"direct" if method=="originals" else method,seed,revision)
                async with persistent_nodes(storage) as lanes:
                    for scenario in ("normal","single_absent","single_slow"):
                        epoch=NOW()
                        async def one(index,key):
                            offered=epoch + 70_000_000 * index
                            await asyncio.sleep(max(0,(offered-NOW())/1e9))
                            obj=objects[key]
                            node=obj.placements[0][0]
                            delays={node:25} if scenario=="single_slow" else {}
                            absent={node} if scenario=="single_absent" else set()
                            begun=NOW()
                            read=transfer=None
                            bind=asyncio.Event()
                            snapshot=loop.create_future()
                            if method=="legacy_lock":
                                read=await retrieve(lanes,codec,obj,"any_k",delays,absent,
                                                    timeout_ms=4,hedge_ms=3,retain_until_admission=True)
                            else:
                                transfer=asyncio.create_task(read_background(lanes,codec,obj,delays,absent,
                                    begun,None,method,verify,admission=bind,publish=snapshot))
                            await asyncio.sleep(max(0,(begun+12_000_000-NOW())/1e9))
                            lock_queued=NOW()
                            try:
                                async with lock:
                                    admitted=NOW()
                                    if read:
                                        read.bind_at_admission()
                                        payloads=read.originals
                                        n_originals=len(payloads)-read.decoded
                                        bind_ns=NOW()-admitted
                                    else:
                                        bind.set()
                                        done,_=await asyncio.wait((snapshot,transfer),return_when=asyncio.FIRST_COMPLETED)
                                        if snapshot not in done:
                                            transfer.result()
                                            raise RuntimeError("background reader did not publish")
                                        payloads,orig,bind_ns=snapshot.result()
                                        n_originals=len(orig)
                                    lock_bind_ns=NOW()-admitted
                                    compute=loop.run_in_executor(gpu,gpu_request,model,items[key],payloads,
                                                                 "query_hole",16,8)
                                    try:
                                        outcome=await asyncio.shield(compute)
                                    except asyncio.CancelledError:
                                        await compute
                                        raise
                            finally:
                                bind.set()
                                if read is not None:
                                    read.cancel.set()
                                if read:
                                    trace=await read.drain()
                                    net=sum(r["bytes"] for r in trace)
                                    worker_cpu=None
                                else:
                                    metrics=await asyncio.shield(transfer)
                                    net=metrics["received_bytes"]
                                    worker_cpu=metrics["worker_cpu_ns"]
                            exact=all(contents==data[key][shard] for shard,contents in payloads.items())
                            if not exact:
                                raise RuntimeError("byte oracle rejected a receipt")
                            return dict(type="request",seed=seed,index=index,key=key,method=method,
                                        scenario=scenario,stored_bytes=stored,received_bytes=net,
                                        exact_bytes=exact,received_originals=n_originals,
                                        repaired_by_parity=len(payloads)-n_originals,replay_tokens=(4-len(payloads))*16,
                                        bind_us=lock_bind_ns/1000,snapshot_cpu_us=bind_ns/1000,queue_ms=(admitted-lock_queued)/1e6,
                                        ttft_ms=(outcome["first_ns"]-offered)/1e6,
                                        tpot_ms=outcome["tpot_ms"],top1=outcome["first_top1_matches"],
                                        finished_ms=(outcome["last_ns"]-epoch)/1e6,
                                        worker_cpu_ns=worker_cpu)
                        rows=await asyncio.gather(*(one(i,key) for i,key in enumerate(work)))
                        for row in rows:
                            emit(**row)
        import torch
        emit(type="end",wall_s=(NOW()-started)/1e9,peak_allocated=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--offers",type=int,default=8)
    args=parser.parse_args()
    with args.output.open("x") as stream:
        def emit(**row):
            stream.write(json.dumps(row,allow_nan=False)+"\n")
            stream.flush()
        asyncio.run(run(args,emit))
