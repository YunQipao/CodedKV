"""Per-request projection geometry on a genuine packed multi-request paged replay."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import time
import torch
from transformers import AutoModelForCausalLM
from scripts.phase25_drift import tensor_snapshot,rel_error
from scripts.phase3b_paged import packed_trial
from src.kv_cache.phase3b_paged import PagePool
from src.kv_cache.replay import CacheIdentity,cache_pairs

@contextmanager
def split_projections(model,widths,selected):
    saved=[]
    def partition(original):
        def call(x):
            return torch.cat([original(part) for part in x.split(widths,dim=1)],dim=1)
        return call
    for idx in selected:
        layer=model.model.layers[idx]
        for module in (layer.self_attn.q_proj,layer.self_attn.k_proj,layer.self_attn.v_proj,
                       layer.self_attn.o_proj,layer.mlp):
            saved.append((module,module.forward))
            module.forward=partition(module.forward)
    try:
        yield
    finally:
        for module,forward in saved:
            module.forward=forward

@torch.inference_mode()
def run(a,emit):
    started=time.perf_counter();torch.set_num_threads(2)
    rev,_=tensor_snapshot(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
                                             attn_implementation="sdpa").eval().cuda()
    emit(type="meta",commit=a.commit,revision=rev,model=a.model.name,context=2048,widths=[16,32],
         scope="projection/MLP shapes; packed FA2 attention retained")
    requests=[]
    for i,width in enumerate((16,32)):
        ids=torch.randint(100,32000,(1,2047),generator=torch.Generator().manual_seed(6144+i)).cuda()
        source=cache_pairs(model.model(ids,use_cache=True).past_key_values)
        requests.append((ids,source,list(range(1024,1024+width)),CacheIdentity.of(rev,ids,model.dtype)))
    pool=PagePool(model,requests,spare_pages=4)
    updates=[(i,r[2],r[3]) for i,r in enumerate(requests)]
    reference={}
    for update in updates:
        packed_trial(model,pool,[update],"fa2_paged",
                     lambda tables:(reference.update({update[0]:pool.materialize(update[0],tables[update[0]])}) or {}))
    n=len(model.model.layers)
    controls={"none":[],"first8":list(range(8)),"last8":list(range(n-8,n)),
              "random8":random.Random(918).sample(range(n),8)}
    for name,selected in controls.items():
        def compare(tables):
            worst=0.
            for i,r in enumerate(requests):
                result=pool.materialize(i,tables[i])
                for expected,observed in zip(reference[i],result):
                    for x,y in zip(expected,observed):
                        worst=max(worst,rel_error(x[...,r[2],:],y[...,r[2],:]))
            return {"max_vs_singleton":worst}
        with split_projections(model,[16,32],selected):
            gate=packed_trial(model,pool,updates,"fa2_paged",compare)
            measurements=[packed_trial(model,pool,updates,"fa2_paged") for _ in range(3)]
        emit(type="packed_geometry",control=name,layers=selected,gate=gate,measurements=measurements)
    emit(type="end",wall_s=time.perf_counter()-started,allocated=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True);a=p.parse_args()
    with a.output.open("x") as f:
        def emit(**r):f.write(json.dumps(r)+"\n");f.flush()
        run(a,emit)
