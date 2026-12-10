"""Matched geometry interventions and fixed-pool replay cost sweeps."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import time

import torch
from transformers import AutoModelForCausalLM

from scripts.phase25_drift import tensor_snapshot,prefill,rel_error
from scripts.phase3a_replay_bench import aligned_decode,sync
from scripts.phase3b_mechanism import kv_delta
from scripts.phase3b_shape_control import early_geometry
from scripts.phase3b_paged import packed_trial
from src.kv_cache.batch_replay import prepare,run_prepared
from src.kv_cache.replay import CacheIdentity,cache_pairs
from src.kv_cache.phase3b_paged import PagePool

@contextmanager
def geometry(model, active, width, layers):
    """Narrow chosen layers and restore padding before unselected layers."""
    def before(selected):
        def hook(_module,args,kw):
            hidden=args[0]
            if selected:
                kw=dict(kw)
                for name in ("attention_mask","position_ids","cache_position","position_embeddings"):
                    x=kw.get(name)
                    if x is None:
                        continue
                    if name=="attention_mask":
                        kw[name]=x[...,:active,:]
                    elif name=="position_embeddings":
                        kw[name]=tuple(t[:,:active] for t in x)
                    else:
                        kw[name]=x[...,:active]
                hidden=hidden[:,:active]
            elif hidden.shape[1]<width:
                hidden=torch.cat((hidden,hidden[:,-1:].expand(-1,width-active,-1)),1)
            return (hidden,*args[1:]),kw
        return hook
    handles=[l.register_forward_pre_hook(before(i in layers),with_kwargs=True)
             for i,l in enumerate(model.model.layers)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()

@torch.inference_mode()
def run(a,emit):
    start=time.perf_counter()
    torch.set_num_threads(2)
    rev,_=tensor_snapshot(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    emit(type="meta",mode=a.mode,revision=rev,model=a.model.name,commit=a.commit,
         torch=torch.__version__,device=torch.cuda.get_device_name(),
         timing_isolated=a.mode=="cost")
    if a.mode=="geometry":
        layers=len(model.model.layers)
        controls={"none":set(),"first2":set(range(2)),"first4":set(range(4)),
                  "first8":set(range(8)),"first10":set(range(10)),
                  "last8":set(range(layers-8,layers)),
                  "random8":set(random.Random(918).sample(range(layers),8))}
        for seed in (6144,6151,6160,6173):
            ids=torch.randint(100,32000,(1,2048),generator=torch.Generator().manual_seed(seed)).cuda()
            source=prefill(model,ids[:,:-1])
            selected=list(range(1024,1040))
            ident=CacheIdentity.of(rev,ids[:,:-1],model.dtype)
            req=(ids[:,:-1],source,selected,ident)
            c,x=prepare(model,[req],16)
            reference=run_prepared(model,c,x)
            expected,_=aligned_decode(model,ids,reference,8)
            chunk=prefill(model,ids[:,:-1],chunk=256)
            emit(type="ordinary_chunk",seed=seed,
                 worst=max(kv_delta(source,chunk,list(range(2047))),key=lambda d:d["relative_l2"]))
            del chunk
            for name,chosen in controls.items():
                times=[]
                for repeat in range(2):
                    sync(ids.device); t=time.perf_counter()
                    with geometry(model,16,32,chosen):
                        c,x=prepare(model,[req],32)
                        result=run_prepared(model,c,x)
                    sync(ids.device)
                    times.append((time.perf_counter()-t)*1000)
                output,_=aligned_decode(model,ids,result,8)
                emit(type="geometry",seed=seed,control=name,layers=sorted(chosen),wall_ms=times,
                     max_vs_single=max(kv_delta(reference,result,selected),key=lambda d:d["relative_l2"]),
                     max_vs_full=max(kv_delta(source,result,selected),key=lambda d:d["relative_l2"]),
                     greedy=output==expected)
            del source,reference,result,c
    else:
        for length in a.contexts:
            reqs=[]
            for i in range(4):
                ids=torch.randint(100,32000,(1,length),generator=torch.Generator().manual_seed(7300+i)).cuda()
                prefix=ids[:,:-1]
                reqs.append((prefix,prefill(model,prefix),[length//2],CacheIdentity.of(rev,prefix,model.dtype)))
            pool=PagePool(model,reqs,spare_pages=16)
            for batch in a.batches:
                for width in a.widths:
                    updates=[(i,list(range(length//2,length//2+width)),reqs[i][3]) for i in range(batch)]
                    measured=[]
                    for repeat in range(5):
                        if width:
                            value=packed_trial(model,pool,updates,"fa2_paged")
                        else:
                            sync(ids.device); t=time.perf_counter()
                            value={"elapsed_ms":(time.perf_counter()-t)*1000,
                                   "forward_ms":0,"forward_cuda_event_ms":0,"setup_ms":0}
                        if repeat:
                            measured.append(value)
                    emit(type="cost",context=length,batch=batch,queries_per_request=width,
                         measurements=measured,zero_means_cancelled_forward=width==0)
            del pool,reqs
    emit(type="end",wall_s=time.perf_counter()-start,
         allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--mode",choices=("geometry","cost"),required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--contexts",type=int,nargs="+",default=[4096,8192,16384])
    p.add_argument("--widths",type=int,nargs="+",default=[0,1,4,16,64,128])
    p.add_argument("--batches",type=int,nargs="+",default=[1,4])
    a=p.parse_args()
    with a.output.open("x") as f:
        def emit(**r):
            f.write(json.dumps(r,allow_nan=False)+"\n");f.flush()
        run(a,emit)
