"""Physical BF16 recovery admission benchmark with independent deadline selection."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import resource
from statistics import median
import time

import torch

from scripts.phase25_e2e import gpu_request, make_items
from src.coding.isal import Codec
from src.storage.persistent import persistent_nodes
from src.storage.read_policy import layout, retrieve


STRATEGIES = {
    "no_cache": (None, "no_cache", False),
    "direct": ("direct", "direct", False),
    "replica": ("replica", "replica", False),
    "any_k": ("any_k", "any_k", False),
    "delayed": ("delayed", "delayed", False),
    "query_fixed": ("query_hole", "query_hole", False),
    "query_late": ("query_hole", "query_hole", True),
    "hybrid_fixed": ("delayed", "hybrid_any", False),
    "hybrid_late": ("delayed", "hybrid_any", True),
}
NOW = time.monotonic_ns


def ms(a,b):
    return (b-a)/1e6


async def run(args):
    cfg=json.loads(args.config.read_text())
    codec=Codec(args.library,6,4)
    loop=asyncio.get_running_loop()
    launch=NOW()
    with args.output.open("x") as output, ThreadPoolExecutor(max_workers=1) as worker:
        def emit(**row):
            output.write(json.dumps(row,allow_nan=False)+"\n")
            output.flush()

        async def gpu(function,*params):
            execution = loop.run_in_executor(worker,function,*params)
            try:
                return await asyncio.shield(execution)
            except asyncio.CancelledError:
                # Preserve the admission lock until the worker releases private buffers.
                await execution
                raise

        model,fingerprint,items=await gpu(make_items,args.model,cfg)
        reference_outputs = [
            (await gpu(gpu_request, model, item, dict(enumerate(item.bytes)), "direct",
                       cfg["stripe_width"], 4))["output"]
            for item in items
        ]
        emit(type="meta", commit=args.commit, model=args.model.name, manifest=fingerprint,
             config=cfg, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
             peak_at_setup=torch.cuda.max_memory_allocated())
        lock=asyncio.Lock()
        data=[item.bytes for item in items]

        async def trial(seed, split, strategy, deadline, scenarios):
            reading, executing, late=STRATEGIES[strategy]
            storage, objects, stored=layout(codec,data,reading or "direct",seed,fingerprint)
            rows=[]
            async with persistent_nodes(storage) as lanes:
                for case in scenarios:
                    rng=random.Random(seed)
                    order=rng.sample(range(codec.n),codec.n)
                    slow={n:9 for n in order[:case["slow"]]}
                    absent=set(order[:case["absent"]])
                    keys=[(rng.choices(range(len(items)), weights=(4, 4, 1, 1))[0],rng.choice((2,3,4)))
                          for _ in range(cfg["requests"]+cfg["warm"])]
                    epoch=NOW()

                    async def request(index, key, count, warm, epoch):
                        planned=epoch+int(index//case["burst"]*case["burst"]*case["interval_ms"]*1e6)
                        await asyncio.sleep(max(0.,(planned-NOW())/1e9))
                        outcome={}
                        bound={}
                        item=items[key]
                        is_replay=executing in {"query_hole","hybrid_any"}
                        budget=deadline if is_replay else cfg["timeout_ms"]
                        read=(await retrieve(lanes,codec,objects[key],reading,slow,absent,
                                             timeout_ms=budget,hedge_ms=cfg["hedge_ms"],
                                             retain_until_admission=late)) if reading else None
                        initial = sorted(read.originals) if read is not None else []
                        ready=read.ready_ns if read is not None else NOW()
                        cpu_started=0
                        try:
                            async with lock:
                                admitted=NOW()
                                if late:
                                    bound=read.bind_at_admission()
                                    cpu_started=NOW()-admitted
                                outcome=await gpu(gpu_request,model,item,read.originals if read is not None else {},
                                                  executing,cfg["stripe_width"],count)
                        except (RuntimeError,ValueError) as error:
                            outcome={"path":"failed","strict_match":False,"error":str(error)}
                        finally:
                            if read is not None:
                                read.cancel.set()
                            io=await read.drain() if read is not None else []
                        terminal = outcome.get("last_ns", NOW())
                        gpu_start=outcome.get("gpu_started_ns")
                        ttf=ms(planned,outcome["first_ns"]) if "first_ns" in outcome else None
                        good=(ttf is not None and ttf<=cfg["ttft_slo_ms"]
                              and outcome["tpot_ms"]<=cfg["tpot_slo_ms"])
                        return dict(type="request",strategy=strategy,split=split,seed=seed,case=case["name"],
                              context=item.ids.shape[-1],key=key,index=index,offered_ms=ms(epoch,planned),
                              warm=warm,deadline_ms=budget if reading else None,stored_bytes=stored if reading else 0,
                              finished_offset_ms=ms(epoch,terminal),
                              physical_shard_bytes=objects[key].shard_bytes,initial_missing=4-len(initial),
                              initial_received_shards=initial,
                              final_shards=sorted(read.originals) if reading else [],
                              final_missing=4-len(read.originals) if reading else 4,
                              replay_tokens=(4-len(read.originals))*cfg["stripe_width"]
                              if outcome["path"]=="replay" else 0,
                              parity_decoded=read.decoded if reading else 0,
                              matched_greedy_sequence=(outcome["output"]==reference_outputs[key][:count]
                                                       if "output" in outcome else None),
                              selected_late_bytes=bound.get("used_late_bytes",0),
                              added_originals=bound.get("new_originals",0),
                              late_validated=bound.get("late_validated",0),admission_cpu_ms=cpu_started/1e6,
                              gpu_queue_ms=ms(ready,gpu_start) if gpu_start is not None else None,
                              read_ms=ms(read.begun_ns,ready) if reading else 0,
                              received_bytes=sum(x["bytes"] for x in io),
                              after_provisional_bytes=sum(x["bytes"] for x in io if x["late"]),
                              excess_completed_bytes=sum(x["bytes"] for x in io if not x["chosen"]),
                              cancelled_before_send=sum(x["disposition"]=="cancelled_before_send" for x in io),
                              ttft_ms=ttf, e2e_ms=ms(planned,outcome["last_ns"]) if ttf is not None else None,
                              good=bool(good), transfers=io,**outcome)
                    warm_rows = await asyncio.gather(*(request(i,*pair,True,epoch)
                                                       for i,pair in enumerate(keys[:cfg["warm"]])))
                    for row in warm_rows:
                        emit(**row)
                    epoch = NOW()
                    measured = await asyncio.gather(*(request(i,*pair,False,epoch)
                                                       for i,pair in enumerate(keys[cfg["warm"]:])))
                    for row in measured:
                        emit(**row)
                    rows.extend(measured)
            return rows

        locked={}
        for family in ("query", "hybrid"):
            candidates=[]
            for deadline in cfg["deadline_candidates_ms"]:
                raw=await trial(101,"calibration",family+"_fixed",deadline,cfg["cases"][:2])
                good=sum(r["good"] for r in raw)
                times=[r["ttft_ms"] for r in raw if r["ttft_ms"] is not None]
                p50=median(times) if times else None
                candidates.append((-good,p50 if p50 is not None else float("inf"),deadline))
                emit(type="selection",family=family,deadline_ms=deadline,good=good,n=len(raw),p50=p50)
            locked[family]=min(candidates)[-1]
        emit(type="locked_deadline",deadlines_ms=locked)
        splits = [("validation",211,("query_fixed","query_late","hybrid_fixed","hybrid_late"))]
        splits.extend(("test",seed,tuple(STRATEGIES)) for seed in cfg.get("test_seeds",(417,613)))
        for split,seed,methods in splits:
            order=list(methods)
            random.Random(seed).shuffle(order)
            for method in order:
                await trial(seed,split,method,locked.get(method.split("_")[0]),cfg["cases"])
        emit(type="end",wall_s=ms(launch,NOW())/1000,
             peak_gpu=torch.cuda.max_memory_allocated(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path("configs/phase3a_live.json"))
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--output",type=Path,required=True)
    asyncio.run(run(p.parse_args()))
