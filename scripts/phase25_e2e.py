"""Physical BF16 stripe reads, exact EC, replay and greedy decoding in one process path."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import random
import resource
import time

import torch
from transformers import AutoModelForCausalLM

from scripts.phase25_drift import tensor_snapshot
from src.coding.isal import Codec
from src.kv_cache.cake import DensePrefillCache
from src.kv_cache.replay import (CacheIdentity, ReplayCache, ReplayWorkspace, cache_pairs,
                                 dynamic_cache, replay_forward, validate_replay)
from src.storage.persistent import persistent_nodes
from src.storage.read_policy import layout, retrieve

NOW = time.monotonic_ns


def ms(a, b):
    return (b-a)/1e6


@dataclass
class Item:
    ids: object
    cut: int
    starts: list
    positions: object
    resident: tuple
    workspace: ReplayWorkspace
    reference: object
    bytes: list


def decode(model, query, pairs, generated):
    cache = dynamic_cache(pairs) if pairs is not None else None
    token_times = []
    tokens = []
    first_logits = None
    for step in range(generated):
        answer = model(input_ids=query, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = answer.past_key_values
        top = answer.logits.argmax(-1)
        tokens.append(top.item())
        token_times.append(NOW())
        if step == 0:
            first_logits = answer.logits.float()
        query = top
    return tokens, token_times, first_logits


@torch.inference_mode()
def make_items(model_path, cfg):
    torch.set_num_threads(2)
    fingerprint, _ = tensor_snapshot(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                                                dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    items = []
    width = cfg["stripe_width"]
    for key, length in enumerate(cfg["contexts"] * 2):
        rng = torch.Generator().manual_seed(cfg["seed"] + key*127 + length)
        ids = torch.randint(100,32000,(1,length),generator=rng).cuda()
        cut = length - cfg["prefix_suffix"]
        starts = [int(cut*fraction)//width*width for fraction in (.25,.5,.75,.875)]
        positions = torch.tensor([i for start in starts for i in range(start,start+width)], device="cuda")
        original = cache_pairs(model.model(input_ids=ids[:, :cut],use_cache=True).past_key_values)
        payloads = []
        for start in starts:
            block = torch.stack([torch.stack([t[..., start:start+width, :].contiguous()
                                              for t in layer]) for layer in original])
            payloads.append(block.view(torch.uint8).cpu().numpy().tobytes())
        _, _, reference = decode(model,ids[:,cut:],original,1)
        resident = tuple(tuple(t.clone().index_fill_(-2,positions,0) for t in layer) for layer in original)
        identity = CacheIdentity.of(fingerprint,ids[:, :cut],model.dtype)
        workspace = ReplayWorkspace(resident,identity)
        items.append(Item(ids,cut,starts,positions,resident,workspace,reference,payloads))
    return model, fingerprint, items


def install(buffers, item, payloads, width):
    b,h,_,d = buffers[0][0].shape
    transferred = 0
    for index, data in payloads.items():
        host = torch.frombuffer(bytearray(data),dtype=torch.bfloat16).reshape(len(buffers),2,b,h,width,d)
        block = host.pin_memory().to(item.ids.device,non_blocking=True)
        start = item.starts[index]
        for layer, pair in enumerate(buffers):
            for component, target in enumerate(pair):
                target[...,start:start+width,:].copy_(block[layer,component])
        transferred += len(data)
    return transferred


def quality(item, logits, mode):
    epsilon = (logits-item.reference).abs().amax().item()
    exact = torch.equal(logits,item.reference)
    top1 = logits.argmax(-1).item() == item.reference.argmax(-1).item()
    # The no-cache and ordinary partial-prefill routes use different valid execution shapes.
    acceptable = exact if mode=="exact" else top1
    return {"first_logit_inf":epsilon,"first_logits_exact":exact,
            "first_top1_matches":top1,"strict_match":acceptable}


@torch.inference_mode()
def gpu_request(model,item,payloads,method,width,generated):
    start=NOW()
    replay_time,h2d=0.,0.
    if method=="no_cache":
        mode="no_cache"
        tokens,times,logits=decode(model,item.ids,None,generated)
    else:
        missing=[i for i in range(len(item.starts)) if i not in payloads]
        with item.workspace.borrow(item.positions) as buffers:
            copy_start=NOW()
            transferred=install(buffers,item,payloads,width)
            torch.cuda.synchronize()
            h2d=ms(copy_start,NOW())
            split=item.cut
            if missing and method in {"query_hole","hybrid_any"}:
                mode="replay"
                positions=[i for j in missing for i in range(item.starts[j],item.starts[j]+width)]
                begin=NOW()
                indices=validate_replay(model,item.ids[:,:item.cut],item.resident,positions,
                                        item.workspace.identity,item.workspace.identity)
                replay_forward(model,item.ids[:,:item.cut],indices,ReplayCache(buffers,indices,private=True))
                torch.cuda.synchronize()
                replay_time=ms(begin,NOW())
            elif missing:
                mode="prefix_fallback"
                split=item.starts[missing[0]]
                buffers=tuple(tuple(t[...,:split,:] for t in pair) for pair in buffers)
            else:
                mode="exact"
            tokens,times,logits=decode(model,item.ids[:,split:],buffers,generated)
    return dict(path=mode, gpu_started_ns=start, first_ns=times[0], last_ns=times[-1],done_ns=NOW(),
                output=tokens,tpot_ms=ms(times[0],times[-1])/max(1,generated-1),
                h2d_ms=h2d,replay_ms=replay_time,transferred_h2d_bytes=transferred if method!="no_cache" else 0,
                **quality(item,logits,mode))


@torch.inference_mode()
def cavity_begin(item):
    size=(len(item.resident),2,*item.resident[0][0].shape)
    return DensePrefillCache(torch.empty(size,device="cuda",dtype=torch.bfloat16))


@torch.inference_mode()
def cavity_step(model,item,state,end):
    model.model(input_ids=item.ids[:,state.length:end],past_key_values=state,use_cache=True)
    state.length=end
    torch.cuda.synchronize()


@torch.inference_mode()
def cavity_complete(model,item,state,payloads,width,generated,start):
    prepare=NOW()
    pairs=tuple((layer[0],layer[1]) for layer in state.destination)
    for destination,source in zip(pairs,item.resident):
        for dst,src in zip(destination,source):
            dst[...,state.length:,:].copy_(src[...,state.length:,:])
    transferred=0
    for i,data in payloads.items():
        lo=item.starts[i]
        if lo+width <= state.length:
            continue
        # Copy the selected suffix, preserving the prefix computed by Cake.
        cpu=torch.frombuffer(bytearray(data),dtype=torch.bfloat16)
        b,h,_,d=pairs[0][0].shape
        block=cpu.reshape(len(pairs),2,b,h,width,d).pin_memory().to("cuda",non_blocking=True)
        dst_start=max(lo,state.length)
        for layer,pair in enumerate(pairs):
            for j,tensor in enumerate(pair):
                tensor[...,dst_start:lo+width,:].copy_(block[layer,j,...,dst_start-lo:,:])
        transferred+=len(data)
    torch.cuda.synchronize()
    h2d=ms(prepare,NOW())
    tokens,times,logits=decode(model,item.ids[:,item.cut:],pairs,generated)
    return dict(path="cake",gpu_started_ns=start,first_ns=times[0],last_ns=times[-1],done_ns=NOW(),
                output=tokens,tpot_ms=ms(times[0],times[-1])/max(1,generated-1),h2d_ms=h2d,replay_ms=0,
                transferred_h2d_bytes=transferred,cake_prefix_tokens=state.length,**quality(item,logits,"cake"))


async def execute(args):
    cfg=json.loads(args.config.read_text())
    codec=Codec(args.library,6,4)
    loop=asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as worker, args.output.open("x") as out:
        def emit(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
            out.flush()

        async def gpu(function,*params):
            return await loop.run_in_executor(worker,function,*params)

        launch=NOW()
        model,fingerprint,items=await gpu(make_items,args.model,cfg)
        emit(type="metadata",model=args.model.name,manifest=fingerprint,commit=args.commit,
             config=cfg,torch=torch.__version__,setup_ms=ms(launch,NOW()))
        width=cfg["stripe_width"]
        gpu_gate=asyncio.Lock()
        for seed,partition in zip(cfg["layout_seeds"],cfg["partitions"]):
            for method in cfg["methods"]:
                storage,objects,bytes_stored=layout(codec,[item.bytes for item in items],method,seed,fingerprint)
                emit(type="layout",seed=seed,phase=partition,method=method,bytes=bytes_stored,
                     placements=[o.placements for o in objects])
                async with persistent_nodes(storage) as lanes:
                    for case in cfg["cases"]:
                        rng=random.Random(seed)
                        nodes=rng.sample(range(6),6)
                        slow={host:8 for host in nodes[:case["slow"]]}
                        absent=set(nodes[:case["absent"]])
                        workload=[(rng.choices(range(len(items)),weights=[4,2,1,1])[0],rng.choice([2,4,6]))
                                  for _ in range(cfg["warm"]+cfg["requests"])]
                        start=NOW()

                        async def request(index,key,count):
                            planned=start+int((index//case["burst"])*case["burst"]*case["interval_ms"]*1e6)
                            await asyncio.sleep(max(0.,(planned-NOW())/1e9))
                            began=NOW()
                            item=items[key]
                            budget=(cfg["local_replay_deadline_ms"] if method in {"query_hole","hybrid_any"}
                                    else cfg["timeout_ms"])
                            read=None
                            outcome={}
                            try:
                                if method=="cake":
                                    task=asyncio.create_task(retrieve(lanes,codec,objects[key],method,slow,absent,
                                                         timeout_ms=budget,hedge_ms=cfg["hedge_ms"]))
                                    async with gpu_gate:
                                        gpu_started=NOW()
                                        state=await gpu(cavity_begin,item)
                                        if not task.done():
                                            await gpu(cavity_step,model,item,state,min(item.cut,256))
                                        while not task.done() and state.length<item.cut:
                                            await gpu(cavity_step,model,item,state,min(item.cut,state.length+256))
                                        read=await task
                                        required=max((i+width for j,i in enumerate(item.starts)
                                                      if j not in read.originals),default=0)
                                        while state.length<required:
                                            await gpu(cavity_step,model,item,state,
                                                      min(required,state.length+256))
                                        outcome=await gpu(cavity_complete,model,item,state,read.originals,
                                                          width,count,gpu_started)
                                else:
                                    if method!="no_cache":
                                        read=await retrieve(lanes,codec,objects[key],method,slow,absent,
                                                            timeout_ms=budget,hedge_ms=cfg["hedge_ms"])
                                    async with gpu_gate:
                                        outcome=await gpu(gpu_request,model,item,
                                            read.originals if read else {},method,width,count)
                            except (RuntimeError, ValueError) as error:
                                outcome=dict(path="failed",error=str(error),strict_match=False)
                            io=await read.drain() if read else []
                            ttft=ms(planned,outcome["first_ns"]) if "first_ns" in outcome else None
                            tpot=outcome.get("tpot_ms")
                            quality=outcome["strict_match"]
                            success=bool(quality and ttft is not None)
                            return dict(type="request", method=method, case=case["name"], seed=seed,
                              partition=partition,index=index,key=key,warmup=index<cfg["warm"],
                              context=item.ids.shape[1],cached_tokens=item.cut,generated=count,
                              offered_ms=ms(start,planned),event_loop_ms=ms(planned,began),ttft_ms=ttft,
                              end_to_end_ms=ms(planned,outcome["last_ns"]) if "last_ns" in outcome else None,
                              success=success,good=success and ttft<=cfg["ttft_slo_ms"] and tpot<=cfg["tpot_slo_ms"],
                              read_ms=ms(read.begun_ns,read.ready_ns) if read else 0.,
                              read_ready_ms=ms(start,read.ready_ns) if read else None,
                              decoded_shards=read.decoded if read else 0,
                              received_bytes=sum(transfer["bytes"] for transfer in io),transfers=io,**outcome)

                        for row in await asyncio.gather(*(request(i,*item) for i,item in enumerate(workload))):
                            emit(**row)
        emit(type="end",wall_ms=ms(launch,NOW()),gpu_peak_allocated=torch.cuda.max_memory_allocated(),
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--config",type=Path,default=Path("configs/phase25_e2e.json"))
    p.add_argument("--commit",required=True)
    p.add_argument("--output",type=Path,required=True)
    asyncio.run(execute(p.parse_args()))
