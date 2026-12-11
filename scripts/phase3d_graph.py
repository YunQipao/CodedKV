"""Fixed-plan graph falsification: same buffers, source KV, causal reads and precision."""
import argparse,json,time,resource
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from scripts.phase25_drift import prefill,tensor_snapshot,rel_error
from scripts.phase3b_paged import packed_trial
from src.kv_cache.phase3b_paged import PagePool
from src.kv_cache.static_replay import StaticReplay
from src.kv_cache.replay import CacheIdentity

def timed(fn):
    torch.cuda.synchronize();start=time.perf_counter()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record();value=fn();b.record();b.synchronize()
    return dict(wall_ms=(time.perf_counter()-start)*1000,cuda_event_ms=a.elapsed_time(b))

def union(intervals):
    end=None;total=0.
    for start,stop in sorted(intervals):
        if end is None or start>end:total+=stop-start;end=stop
        elif stop>end:total+=stop-end;end=stop
    return total

@torch.inference_mode()
def run(a,emit):
    started=time.perf_counter();torch.set_num_threads(2)
    revision,_=tensor_snapshot(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
                                             attn_implementation='sdpa').eval().cuda()
    emit(type='meta',model=a.model.name,revision=revision,commit=a.commit,torch=torch.__version__,cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(),page_size=256,graph_scope='COW restore + whole model; fixed private ownership',
         seeds=a.seeds,tf32=torch.backends.cuda.matmul.allow_tf32)
    cases=[('contiguous16',list(range(a.context//2,a.context//2+16))),
           ('contiguous128',list(range(a.context//2,a.context//2+128)))]
    if not a.smoke:
        center=(a.context//2//256)*256
        cases += [('four_in_one_page',[p for lo in (center,center+64,center+128,center+192) for p in range(lo,lo+4)]),
                  ('four_pages',[p for lo in (center-768,center-256,center+448,center+960) for p in range(lo,lo+4)]),
                  ('early16',list(range(a.context//8,a.context//8+16))),
                  ('late16',list(range(a.context*7//8,a.context*7//8+16)))]
    if a.smoke:cases=cases[:1]
    for seed in a.seeds:
        req=[]
        for i in range(a.batch):
            ids=torch.randint(100,32000,(1,a.context-1),generator=torch.Generator().manual_seed(seed+i)).cuda()
            req.append((ids,prefill(model,ids),cases[0][1],CacheIdentity.of(revision,ids,model.dtype)))
        pool=PagePool(model,req,spare_pages=max(16,a.batch*4))
        for case,positions in cases:
            work=[(i,positions,r[3]) for i,r in enumerate(req)]
            init=time.perf_counter();static=StaticReplay(model,pool,work);torch.cuda.synchronize()
            setup=(time.perf_counter()-init)*1000
            try:
                static.step();torch.cuda.synchronize()
                expected=[pool.materialize(i,static.tables[i]) for i in range(a.batch)]
                hidden_ref=static.forward().clone()
                capture=static.capture()
                static.replay();torch.cuda.synchronize()
                worst=0.;exact=True;unchanged=True
                for i,r in enumerate(req):
                    result=pool.materialize(i,static.tables[i]);keep=sorted(set(range(a.context-1))-set(positions))
                    source=pool.materialize(i,pool.sources[i].pages)
                    for ref,new,original,source_layer in zip(expected[i],result,r[1],source,strict=True):
                        for x,y,z,s in zip(ref,new,original,source_layer,strict=True):
                            worst=max(worst,rel_error(x[...,positions,:],y[...,positions,:]))
                            exact &= torch.equal(x,y)
                            unchanged &= torch.equal(z,s) and torch.equal(z[...,keep,:],y[...,keep,:])
                emit(type='gate',seed=seed,case=case,kv_vs_static_eager_l2=worst,kv_vs_static_eager_exact=exact,
                     untouched_exact=unchanged,hidden_l2=rel_error(hidden_ref,static.output),setup_ms=setup,**capture)
                if not unchanged or not exact:raise RuntimeError('graph changed KV from the matched static eager path')
                # Deliberate poisoned holes: no old selected state may be consumed.
                for pair in pool.layers:
                    for t in pair:t.flatten(0,1).index_fill_(0,static.batch.slots,float('nan'))
                poisoned=static.forward();torch.cuda.synchronize()
                if not torch.isfinite(poisoned).all():raise RuntimeError('replay used missing old state')
                for _ in range(2):static.step();static.replay()
                for repeat in range(a.repeats):
                    methods=[('static_eager',static.step),('cuda_graph',static.replay),('forward_only',static.forward),('cow_only',static.restore)]
                    for method,fn in methods[repeat%4:]+methods[:repeat%4]:
                        emit(type='timing',seed=seed,case=case,method=method,repeat=repeat,context=a.context,batch=a.batch,
                             q=len(positions)*a.batch,cow_pages=static.cow_pages,segments=len(static.batch.rows),
                             causal_pairs=sum(q*k-q*(q-1)//2 for q,k in zip(static.batch.q_lengths,static.batch.k_lengths)),**timed(fn))
                if a.profile and seed==a.seeds[0] and case=='contiguous16':
                    a.trace_dir.mkdir(parents=True,exist_ok=True)
                    for method,fn in [('static_eager',static.step),('cuda_graph',static.replay)]:
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                            fn();torch.cuda.synchronize()
                        path=a.trace_dir/(method+'.json');prof.export_chrome_trace(str(path))
                        trace=json.loads(path.read_text())['traceEvents']
                        intervals=[(e['ts'],e['ts']+e['dur']) for e in trace if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and e.get('dur')]
                        emit(type='activity_union',method=method,activities=len(intervals),union_us=union(intervals),
                             sum_us=sum(y-x for x,y in intervals),instrumented=True)
            except Exception as error:
                emit(type='failure',seed=seed,case=case,error=repr(error));raise
            finally:static.close()
            # Dynamic metadata and borrow path measured after releasing the static owner.
            for repeat in range(a.repeats):
                row=packed_trial(model,pool,work,'fa2_paged')
                emit(type='legacy',seed=seed,case=case,repeat=repeat,context=a.context,batch=a.batch,**row)
        del pool,req
    emit(type='end',wall_s=time.perf_counter()-started,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--commit',required=True);p.add_argument('--context',type=int,default=8192);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--seeds',type=int,nargs='+',default=[20120,20140,20160]);p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--smoke',action='store_true');p.add_argument('--profile',action='store_true');p.add_argument('--trace-dir',type=Path)
    a=p.parse_args()
    with a.output.open('x') as f:
        def emit(**row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        run(a,emit)
