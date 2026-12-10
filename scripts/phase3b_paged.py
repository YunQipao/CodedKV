"""Controlled Qwen3 replay comparison with packed queries and COW pages."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import resource
from statistics import median
import time

import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from scripts.phase25_drift import rel_error, tensor_snapshot
from scripts.phase3a_replay_bench import aligned_decode, matched_groups, matched_trial, sync
from src.kv_cache.phase3b_paged import PagePool, ReplayBatch, forward_packed
from src.kv_cache.replay import CacheIdentity, cache_pairs, replay


def timeval(start):
    return (time.perf_counter()-start)*1000


def profiler(device):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    return torch.profiler.profile(activities=activities, record_shapes=False)


def packed_trial(model, pool, updates, backend, inspect=None, *, nvtx=False):
    device = pool.device
    sync(device)
    start = time.perf_counter()
    result = {}
    with pool.borrow(updates) as (tables,count):
        batch = ReplayBatch(pool, updates, tables, gather=backend == "fa2_gather")
        sync(device)
        prepared = time.perf_counter()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if device.type=="cuda" else None
        if events:
            events[0].record()
        with torch.cuda.nvtx.range(f"phase3b_{backend}") if nvtx else nullcontext():
            forward_packed(model, pool, batch, backend)
        if events:
            events[1].record()
        sync(device)
        end = time.perf_counter()
        if inspect:
            result = inspect(tables)
    return dict(elapsed_ms=(end-start)*1000,setup_ms=(prepared-start)*1000,
                forward_ms=(end-prepared)*1000,
                forward_cuda_event_ms=events[0].elapsed_time(events[1]) if events else None,
                cow_pages=count, effective_q=batch.ids.numel(), issued_q=batch.ids.numel(),
                segments=len(batch.rows), causal_qk_pairs=sum(
                    q*k-q*(q-1)//2 for q,k in zip(batch.q_lengths,batch.k_lengths,strict=True)),**result)


def correctness(model, pool, requests, inputs, updates, decode):
    worst, intact, outputs = 0., True, 0
    for key, (_,original,selected,_), all_ids in zip(range(len(requests)),requests,inputs,strict=True):
        repaired = pool.materialize(key, updates[key])
        reference = replay(model,*requests[key],requests[key][-1])
        keep = sorted(set(range(all_ids.shape[1]-1))-set(selected))
        for old, ref, candidate in zip(original,reference,repaired,strict=True):
            for src,x,y in zip(old,ref,candidate,strict=True):
                worst = max(worst,rel_error(x[...,selected,:], y[...,selected,:]))
                intact &= torch.equal(src[...,keep,:], y[...,keep,:])
        tokens,_ = aligned_decode(model,all_ids,repaired,decode)
        expected,_ = aligned_decode(model,all_ids,reference,decode)
        outputs += tokens == expected
    return dict(worst_layer_relative_l2=worst, untouched_exact=intact, greedy_matches=outputs,
                compared=len(inputs), accepted=intact and worst < .05 and outputs == len(inputs))


def widths_at(length, sizes, placement, condition):
    base = {"early":length//8,"middle":length//2,"late":3*length//4}[placement]
    rows = []
    for i,size in enumerate(sizes):
        count = size//2
        indexes = [*range(base+i,base+i+count), *range(base+length//8+i,base+length//8+i+size-count)]
        if condition == "short":
            indexes = indexes[-max(1,size//4):]
        rows.append(indexes)
    return rows


@torch.inference_mode()
def run(args,emit):
    started=time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device=torch.device(args.device)
    dtype = torch.bfloat16 if device.type=="cuda" else torch.float32
    if args.model:
        identity,_ = tensor_snapshot(args.model)
        net = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=dtype,
                                                  attn_implementation="sdpa").eval().to(device)
    else:
        identity = "random-fixture"
        config = Qwen3Config(vocab_size=128,hidden_size=96,intermediate_size=160,num_hidden_layers=3,
                             num_attention_heads=4,num_key_value_heads=2,head_dim=24)
        config._attn_implementation="sdpa"
        net=Qwen3ForCausalLM(config).eval().to(device=device,dtype=dtype)
    emit(type="meta",commit=args.commit,model=args.model.name if args.model else identity,manifest=identity,
         seed=args.seed,device=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",
         dtype=str(dtype),torch=torch.__version__)
    for length in args.context:
        inputs, base = [], []
        sizes = (16,32,64,32) if args.model else (4,6,10,6)
        for i in range(len(sizes)):
            ids = torch.randint(0,min(32000,net.config.vocab_size),(1,length),
                                generator=torch.Generator().manual_seed(args.seed+length+17*i)).to(device)
            prefix = ids[:,:-1]
            pairs = cache_pairs(net.model(prefix,use_cache=True).past_key_values)
            inputs.append(ids)
            base.append((prefix,pairs,CacheIdentity.of(identity,prefix,net.dtype)))
        def requests(positions):
            return [(tokens,pairs,idx,label) for (tokens,pairs,label),idx in zip(base,positions,strict=True)]

        start=time.perf_counter()
        pool = PagePool(net,requests(widths_at(length,sizes,"middle","wide")),spare_pages=32,
                        page_size=256 if device.type=="cuda" else 32)
        sync(device)
        emit(type="pool",context=length,page_size=pool.page_size,
             resident_creation_ms=timeval(start),allocated_bytes=sum(t.nbytes for pair in pool.layers for t in pair))
        for case, placement, mode, shape in [
                ("wide","middle","wide",sizes),("equal","middle","wide",(16,16,16,16) if args.model else (4,)*4),
                ("shrunk","middle","short",sizes),("early","early","wide",sizes),("late","late","wide",sizes)]:
            if args.case and case not in args.case:
                continue
            selected=widths_at(length,shape,placement,mode)
            active = requests(selected)
            updates=[(i,row[2],row[3]) for i,row in enumerate(active)]
            widths=[len(r[2]) for r in active]
            methods = matched_groups(widths) if case in ("wide","equal","shrunk") else {}
            backends = ("torch",) if device.type=="cpu" else ("fa2_paged","fa2_gather")
            accepted=[]
            for backend in backends:
                diag = packed_trial(net,pool,updates,backend,
                                    lambda tables: correctness(net,pool,active,inputs,tables,args.decode), nvtx=args.nvtx)
                emit(type="gate",context=length,case=case,backend=backend,**diag)
                if diag["accepted"]:
                    accepted.append(backend)
            order=list(methods)+accepted
            for repeat in range(-1,args.repeats):
                shift=repeat%len(order) if order else 0
                for method in order[shift:]+order[:shift]:
                    if method in methods:
                        groups=methods[method]
                        timing=matched_trial(net,active,groups,device)
                        timing.update(effective_q=sum(widths),issued_q=sum(
                            max(widths[i] for i in g)*len(g) for g in groups))
                    else:
                        timing=packed_trial(net,pool,updates,method,nvtx=args.nvtx)
                    emit(type="timing",context=length,case=case,backend=method,warm=repeat<0,
                         repeat=repeat,widths=widths,**timing)
            if args.profile and case=="wide" and accepted:
                with profiler(device) as prof:
                    packed_trial(net,pool,updates,accepted[0])
                events=prof.events()
                emit(type="profile", context=length,backend=accepted[0],
                     cuda_device_events=sum(str(e.device_type).endswith("CUDA") for e in events),
                     device_total_kernel_us=sum(e.device_time_total for e in events
                                                if str(e.device_type).endswith("CUDA")),
                     regions={e.key:dict(cpu_us=e.cpu_time_total,device_us=e.device_time_total)
                              for e in prof.key_averages() if e.key.startswith("packed.")})
    emit(type="end",wall_s=time.perf_counter()-started,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         gpu_allocated=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--context",action="append",type=int)
    parser.add_argument("--case",action="append",choices=("wide","equal","shrunk","early","late"))
    parser.add_argument("--decode",type=int,default=4)
    parser.add_argument("--seed",type=int,default=4096)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--profile",action="store_true")
    parser.add_argument("--nvtx",action="store_true",help="mark packed forward for external CUDA profiling")
    args=parser.parse_args()
    if args.nvtx and args.device != "cuda":
        parser.error("NVTX instrumentation requires CUDA")
    args.context=args.context or [8192 if args.model else 192]
    with args.output.open("x") as file:
        def emit(**row):
            file.write(json.dumps(row,allow_nan=False)+"\n")
            file.flush()
        run(args,emit)
