"""Open-loop, single-worker mixed replay with actual model execution."""
import argparse
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
import resource
import time

import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from scripts.phase25_drift import tensor_snapshot
from src.kv_cache.phase3b_paged import PagePool, ReplayBatch, forward_packed
from src.kv_cache.recovery_queue import Recovery
from src.kv_cache.replay import CacheIdentity, cache_pairs, dynamic_cache

NOW=time.monotonic_ns
POLICIES=("decode_first","recovery_first","fixed_batch","admission_batch","dynamic_budget")


@dataclass
class Request:
    index: int
    due: int
    key: int
    length: int
    plan: Recovery|None
    late_due: int
    late_positions: tuple
    submitted: int|None = None
    expected_q: int = 0
    cache: object = None
    query: object = None
    timestamps: list = field(default_factory=list)
    tokens: list = field(default_factory=list)
    received: bool = False


def workload(args, sources, epoch, seed, is_fixture):
    rng=random.Random(seed)
    repairing=[True]*round(args.offers*args.recovery_fraction)
    repairing += [False]*(args.offers-len(repairing))
    rng.shuffle(repairing)
    if is_fixture:
        widths=(4,8,12)
    else:
        widths=(16,32,64)
    for i,affected in enumerate(repairing):
        key=rng.randrange(len(sources))
        offered=epoch + i*int(args.interval_ms*1e6)
        late_due=offered+int(rng.choice((13,25,55))*1e6)
        positions=()
        plan=None
        if affected:
            start=sources[key].tokens.shape[1]//2
            middle=widths[i%len(widths)]//2
            start2=start+sources[key].tokens.shape[1]//6
            positions=tuple((*range(start,start+middle),*range(start2,start2+middle)))
            plan=Recovery(sources[key].identity,positions,2**63-1)
        yield Request(i,offered,key,args.output_tokens,plan,late_due,positions[len(positions)//2:])


def select_batch(queue, limit, budget):
    """Select mandatory head then fit younger candidates by present causal work."""
    chosen=[]
    used=set()
    pending=sorted(queue,key=lambda r:r.due)
    if budget is not None:
        pending[1:]=sorted(pending[1:],key=lambda r:sum(r.plan.remaining))
    cost=0
    for req in pending:
        work=len(req.plan.remaining)
        if req.key in used or (chosen and budget is not None and cost+work>budget):
            continue
        chosen.append(req)
        used.add(req.key)
        cost+=work
        if len(chosen)==limit:
            break
    return chosen


def token(model,request,query,cache,decoding):
    result=model(input_ids=query,past_key_values=cache,use_cache=True,logits_to_keep=1)
    request.cache=result.past_key_values
    top=result.logits[0,-1,:].argmax()
    request.tokens.append(int(top))
    request.query=top.view(1,1)
    request.timestamps.append(NOW())
    if len(request.tokens)<request.length:
        decoding.append(request)


def repair(model,pool,batch,backend,inputs,decode):
    for req in batch:
        req.submitted=NOW()
    positions=[(req.key,req.plan.freeze(),req.plan.identity) for req in batch]
    for req,(_,wanted,_) in zip(batch,positions,strict=True):
        req.expected_q=len(wanted)
    active=[r for r in positions if r[1]]
    caches={}
    if active:
        with pool.borrow(active) as (tables,_):
            forward_packed(model,pool,ReplayBatch(pool,active,tables),backend)
            for key,indexes,_ in active:
                caches[key]=dynamic_cache(pool.materialize(key,tables[key]))
    for req in batch:
        cache=caches.get(req.key)
        if cache is None:
            cache=dynamic_cache(pool.materialize(req.key,pool.sources[req.key].pages))
        token(model,req,inputs[req.key][:,-1:],cache,decode)


def trial(model,pool,inputs,backend,args,policy,seed,emit):
    epoch=NOW()
    all_requests=list(workload(args,pool.sources,epoch,seed,not args.model))
    start=deque(all_requests)
    decodes=deque()
    prefill=deque()
    repairing=[]
    steps=0
    while start or repairing or decodes or prefill:
        now=NOW()
        while start and start[0].due<=now:
            req=start.popleft()
            if req.plan:
                repairing.append(req)
            else:
                prefill.append(req)
        if policy in ("admission_batch","dynamic_budget"):
            for req in repairing:
                if not req.received and req.late_due<=now:
                    req.plan.receive(pool.sources[req.key].identity,req.late_positions,req.late_due)
                    req.received=True
        ready=[req for req in repairing if now>=req.due+12_000_000]
        allow_repair=ready and (not decodes or policy=="recovery_first" or
                                (policy!="decode_first" and steps%4==0))
        if allow_repair:
            batch=select_batch(ready,1 if policy in ("decode_first","recovery_first") else 4,
                               (16 if not args.model else 80) if policy=="dynamic_budget" else None)
            repair(model,pool,batch,backend,inputs,decodes)
            for req in batch:
                repairing.remove(req)
        elif decodes:
            req=decodes.popleft()
            token(model,req,req.query,req.cache,decodes)
        elif prefill:
            req=prefill.popleft()
            req.submitted=NOW()
            token(model,req,inputs[req.key],None,decodes)
        else:
            time.sleep(.0005)
        steps+=1
    for req in all_requests:
        times=req.timestamps
        emit(type="request",method=policy,seed=seed,index=req.index,key=req.key,affected=bool(req.plan),
             output_tokens=len(times),initial_q=len(req.plan.positions) if req.plan else 0,
             issued_q=req.expected_q,queue_ms=(req.submitted-req.due)/1e6,
             ttft_ms=(times[0]-req.due)/1e6,end_ms=(times[-1]-epoch)/1e6,
             tpot_ms=(times[-1]-times[0])/max(1,len(times)-1)/1e6,
             max_itl_ms=max((b-a)/1e6 for a,b in zip(times,times[1:])),
             output_sha=hashlib.sha256(repr(req.tokens).encode()).hexdigest())
    emit(type="trial_end",method=policy,seed=seed,offers=len(all_requests),
         elapsed_ms=(NOW()-epoch)/1e6)


@torch.inference_mode()
def run(args,emit):
    begin=NOW()
    torch.set_num_threads(2)
    torch.manual_seed(87001)
    dev=torch.device(args.device)
    dtype=torch.float32 if dev.type=="cpu" else torch.bfloat16
    if args.model:
        revision,_=tensor_snapshot(args.model)
        model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=dtype,
                                                  attn_implementation="sdpa").eval().to(dev)
    else:
        revision="qwen3-random-fixture"
        cfg=Qwen3Config(vocab_size=128,hidden_size=96,intermediate_size=160,num_hidden_layers=3,
                         num_attention_heads=4,num_key_value_heads=2,head_dim=24)
        cfg._attn_implementation="sdpa"
        model=Qwen3ForCausalLM(cfg).eval().to(dev)
    inputs, requests=[],[]
    for i in range(4):
        tokens=torch.randint(0,min(32000,model.config.vocab_size),(1,args.context),
                              generator=torch.Generator().manual_seed(7800+i)).to(dev)
        prefix=tokens[:,:-1]
        inputs.append(tokens)
        requests.append((prefix,cache_pairs(model.model(prefix,use_cache=True).past_key_values),
                         [16],CacheIdentity.of(revision,prefix,model.dtype)))
    pool=PagePool(model,requests,spare_pages=24,page_size=32 if dev.type=="cpu" else 256)
    backend="torch" if dev.type=="cpu" else "fa2_paged"
    emit(type="meta",commit=args.commit,revision=revision,model=args.model.name if args.model else revision,
         context=args.context,device=args.device,recovery_fraction=args.recovery_fraction,interval_ms=args.interval_ms,
         per_request_output=args.output_tokens,open_loop=True,injected_late_schedule=True,
         backend=backend,decode="serial per-token HF",ttft_slo_ms=args.ttft_slo_ms,tpot_slo_ms=args.tpot_slo_ms)
    warm=model(input_ids=inputs[0],use_cache=True,logits_to_keep=1)
    del warm
    for seed in (417,613)[:args.seeds]:
        order=list(args.policy or POLICIES)
        random.Random(seed).shuffle(order)
        for policy in order:
            trial(model,pool,inputs,backend,args,policy,seed,emit)
    emit(type="end",wall_s=(NOW()-begin)/1e9,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         peak_allocated=torch.cuda.max_memory_allocated(dev) if dev.type=="cuda" else None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--policy",choices=POLICIES,action="append")
    p.add_argument("--context",type=int,default=192)
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    p.add_argument("--offers",type=int,default=16)
    p.add_argument("--output-tokens",type=int,default=32)
    p.add_argument("--interval-ms",type=float,default=12)
    p.add_argument("--ttft-slo-ms",type=float,default=500)
    p.add_argument("--tpot-slo-ms",type=float,default=80)
    p.add_argument("--recovery-fraction",type=float,default=.25)
    p.add_argument("--seeds",type=int,default=2)
    args=p.parse_args()
    if args.context<144 or args.output_tokens<2 or args.seeds not in (1,2) or not 0<=args.recovery_fraction<=1:
        p.error("invalid context, output length, seed count, or recovery fraction")
    with args.output.open("x") as f:
        def emit(**row):
            f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
        run(args,emit)
