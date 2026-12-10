"""Bounded CUPTI profiler evidence; profiled timing is not a latency benchmark."""
import argparse,json,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from scripts.phase25_drift import prefill,tensor_snapshot
from scripts.phase3b_paged import packed_trial
from src.kv_cache.phase3b_paged import PagePool
from src.kv_cache.replay import CacheIdentity

@torch.inference_mode()
def run(a,emit):
    torch.set_num_threads(2);start=time.perf_counter();rev,_=tensor_snapshot(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
                                             attn_implementation='sdpa').eval().cuda()
    emit(type='meta',model=a.model.name,revision=rev,commit=a.commit,context=16384,batch=4,
         torch=torch.__version__,scope='single profiled forward; no hardware counters')
    req=[]
    for i in range(4):
        ids=torch.randint(100,32000,(1,16383),generator=torch.Generator().manual_seed(7300+i)).cuda()
        req.append((ids,prefill(model,ids),[8192],CacheIdentity.of(rev,ids,model.dtype)))
    pool=PagePool(model,req,spare_pages=16)
    for q in (1,128):
        updates=[(i,list(range(8192,8192+q)),r[3]) for i,r in enumerate(req)]
        for _ in range(2):packed_trial(model,pool,updates,'fa2_paged')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                              torch.profiler.ProfilerActivity.CUDA]) as prof:
            measurement=packed_trial(model,pool,updates,'fa2_paged')
            torch.cuda.synchronize()
        kernels=[e for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA
                 and not e.name.startswith('packed.')]
        groups={}
        for e in kernels:
            g=groups.setdefault(e.name,dict(count=0,cuda_us=0.))
            g['count']+=1;g['cuda_us']+=e.time_range.elapsed_us()
        operators=[dict(name=e.key,count=e.count,cpu_self_us=e.self_cpu_time_total,
                        cuda_self_us=e.self_device_time_total) for e in prof.key_averages()]
        emit(type='profile',queries_per_request=q,cuda_activity_count=len(kernels),annotation_ranges_excluded=True,
             cuda_activity_sum_ms=sum(e.time_range.elapsed_us() for e in kernels)/1000,
             kernels=groups,operators=operators,profiled_measurement=measurement)
    emit(type='end',wall_s=time.perf_counter()-start,allocated=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--commit',required=True);a=p.parse_args()
    with a.output.open('x') as f:
        def emit(**r):f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
        run(a,emit)
