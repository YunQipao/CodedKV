"""Test a no-oracle early Query geometry control, without changing causal history."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
import time

import torch
from transformers import AutoModelForCausalLM

from scripts.phase25_drift import tensor_snapshot
from scripts.phase3a_replay_bench import aligned_decode, sync
from scripts.phase3b_mechanism import kv_delta
from src.kv_cache.batch_replay import prepare, run_prepared
from src.kv_cache.replay import CacheIdentity, cache_pairs


@contextmanager
def early_geometry(model, active, padded, through):
    """Run the leading layers at active width, then pad only inactive hidden rows."""
    if not through:
        yield
        return

    def narrow(_module,args,kw):
        restricted={**kw}
        for key in ("attention_mask","position_ids","cache_position","position_embeddings"):
            if key not in restricted or restricted[key] is None:
                continue
            x=restricted[key]
            if key=="attention_mask":
                restricted[key]=x[...,:active,:]
            elif key=="position_embeddings":
                restricted[key]=tuple(t[:,:active,:] for t in x)
            else:
                restricted[key]=x[...,:active]
        return (args[0][:,:active,:],*args[1:]),restricted

    def extend(_module,args,kw):
        hidden=args[0]
        # Padding rows can attend to original history but their projected KV are
        # ignored by BatchReplayCache, so valid Queries cannot see these states.
        extra=hidden[:,-1:,:].expand(-1,padded-active,-1)
        return (torch.cat((hidden,extra),dim=1),*args[1:]),kw

    handles=[l.register_forward_pre_hook(narrow,with_kwargs=True) for l in model.model.layers[:through]]
    if through<len(model.model.layers):
        handles.append(model.model.layers[through].register_forward_pre_hook(extend,with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def run(args,emit):
    started=time.perf_counter()
    dev=torch.device(args.device)
    torch.set_num_threads(2)
    revision,_=tensor_snapshot(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
        local_files_only=True,attn_implementation="sdpa").eval().to(dev)
    emit(type="meta",commit=args.commit,revision=revision,model=args.model.name,
         context=2048,device=args.device,seeds=args.seed,dtype="bf16")
    active=16
    selected=list(range(1024,1040))
    for seed in args.seed:
        ids=torch.randint(100,32000,(1,2048),generator=torch.Generator().manual_seed(seed)).to(dev)
        source=cache_pairs(model.model(ids[:,:-1],use_cache=True).past_key_values)
        request=(ids[:,:-1],source,selected,CacheIdentity.of(revision,ids[:,:-1],model.dtype))
        initial,x=prepare(model,[request],active)
        standard=run_prepared(model,initial,x)
        candidates=[(16,0),(32,0),(32,4),(32,8),(32,10),(128,0),(128,8),(128,10)]
        standard_tokens,_=aligned_decode(model,ids,standard,8)
        timings={k:[] for k in candidates}
        for rep in range(-1,args.repeats):
            for width,early in (candidates if rep%2==0 else list(reversed(candidates))):
                sync(dev)
                begin=time.perf_counter()
                with early_geometry(model,active,width,early):
                    cache,x=prepare(model,[request],width)
                    result=run_prepared(model,cache,x)
                    sync(dev)
                duration=(time.perf_counter()-begin)*1000
                if rep>=0:
                    timings[width,early].append(duration)
                if rep==-1:
                    delta=max(kv_delta(standard,result,selected),key=lambda d:d["relative_l2"])
                    full=max(kv_delta(source,result,selected),key=lambda d:d["relative_l2"])
                    output,_=aligned_decode(model,ids,result,8)
                    emit(type="gate",seed=seed,width=width,early_layers=early,
                         max_vs_active=delta,max_vs_full=full,matched_8step=output==standard_tokens)
                del result,cache
        for (width,early),sample in timings.items():
            emit(type="shape_timing",seed=seed,width=width,early_layers=early,
                 durations_ms=sample,median_ms=median(sample))
    emit(type="end",wall_s=time.perf_counter()-started,
         peak_allocated=torch.cuda.max_memory_allocated(dev) if dev.type=="cuda" else None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--seed",action="append",type=int)
    p.add_argument("--repeats",type=int,default=3)
    args=p.parse_args()
    args.seed=args.seed or [6144,6151]
    with args.output.open("x") as file:
        def emit(**row):
            file.write(json.dumps(row,allow_nan=False)+"\n")
            file.flush()
        run(args,emit)
