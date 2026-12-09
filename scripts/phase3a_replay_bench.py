"""Paired serial, equal and ragged replay; fixed-shape numerical controls."""
import argparse
import json
from pathlib import Path
import resource
import time

import torch
from transformers import AutoModelForCausalLM

from scripts.phase25_drift import comparison, tensor_snapshot, rel_error
from src.kv_cache.batch_replay import prepare, run_prepared
from src.kv_cache.replay import CacheIdentity, cache_pairs, dynamic_cache, replay


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def ms(start):
    return (time.perf_counter()-start)*1e3


def select_row(pairs, index):
    return tuple(tuple(t[index:index+1] for t in pair) for pair in pairs)


def maximum_kv_error(reference, candidate, positions):
    worst = max(rel_error(a[...,positions,:],b[...,positions,:])
                for ap,bp in zip(reference,candidate) for a,b in zip(ap,bp))
    return worst


def matched_groups(widths):
    """Keep request order within each exact-width bucket."""
    buckets = {}
    for row, width in enumerate(widths):
        buckets.setdefault(width, []).append(row)
    methods = {
        "singleton": [(row,) for row in range(len(widths))],
        "padded": [tuple(range(len(widths)))],
    }
    if len(buckets) > 1:
        methods["bucketed"] = list(buckets.values())
    return methods


def matched_gate(model, requests, methods):
    # Keep only replayed entries from the reference, not another full set of caches.
    expected = []
    retained = []
    for ids, source, positions, identity in requests:
        result = replay(model, ids, source, positions, identity, identity)
        expected.append(tuple(tuple(t[..., positions, :] for t in pair) for pair in result))
        retained.append(sorted(set(range(ids.shape[-1])) - set(positions)))
        del result
    for kind, groups in methods.items():
        error = 0.
        intact = True
        for group in groups:
            cache, inputs = prepare(model, [requests[row] for row in group])
            result = run_prepared(model, cache, inputs)
            for local, row in enumerate(group):
                _, source, positions, _ = requests[row]
                candidate = select_row(result, local)
                for original, reference, after in zip(source, expected[row], candidate):
                    for a, b, c in zip(original, reference, after):
                        error = max(error, rel_error(b, c[..., positions, :]))
                        intact &= torch.equal(a[..., retained[row], :], c[..., retained[row], :])
            del cache, result, candidate
        yield kind, error, intact


def matched_trial(model, requests, groups, device):
    events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2)) if device.type == "cuda" else ()
    setup_ms = forward_ms = 0.
    forward_cuda_event_ms = 0. if events else None
    sync(device)
    started = time.perf_counter()
    for group in groups:
        start = time.perf_counter()
        cache, inputs = prepare(model, [requests[row] for row in group])
        sync(device)
        setup_ms += ms(start)

        start = time.perf_counter()
        if events:
            events[0].record()
        run_prepared(model, cache, inputs)
        if events:
            events[1].record()
        sync(device)
        forward_ms += ms(start)
        if events:
            forward_cuda_event_ms += events[0].elapsed_time(events[1])
        del cache, inputs
    return dict(elapsed_ms=ms(started), setup_ms=setup_ms, forward_ms=forward_ms,
                forward_cuda_event_ms=forward_cuda_event_ms)


def run_matched(model, requests, widths, metadata, args, device, emit):
    methods = matched_groups(widths)
    valid = True
    for kind, error, intact in matched_gate(model, requests, methods):
        passed = intact and error < .05
        emit(type="gate", kind=kind, max_layer_relative_l2=error,
             intact=intact, pass_gate=passed, **metadata)
        valid &= passed
    if not valid:
        return
    order = list(methods)
    for repeat in range(-2, args.repeats):
        shift = repeat % len(order)
        for kind in order[shift:] + order[:shift]:
            groups = methods[kind]
            measured = matched_trial(model, requests, groups, device)
            emit(type="timing", kind=kind, warm=repeat < 0, repeat=repeat,
                 group_query_counts=[len(group) * max(widths[i] for i in group)
                                     for group in groups],
                 **metadata, **measured)


def aligned_decode(model, ids, pairs, generated, history=None):
    cache = dynamic_cache(pairs)
    outputs, logits = [], []
    query = ids[:, -1:]
    for step in range(generated):
        result = model(input_ids=query, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        row = result.logits[0,-1,:].float()
        logits.append(row)
        outputs.append(row.argmax().item())
        if step+1 < generated:
            next_id = outputs[-1] if history is None else history[step]
            query = torch.tensor([[next_id]],device=ids.device)
    return outputs,torch.stack(logits)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    started=time.perf_counter()
    manifest,_=tensor_snapshot(args.model)
    dtype=torch.bfloat16 if args.dtype=="bf16" else torch.float32
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=dtype,
                attn_implementation="sdpa").eval().to(device)
    with args.output.open("x") as out:
        def emit(**row):
            out.write(json.dumps(row,allow_nan=False)+"\n")
            out.flush()
        emit(type="meta",commit=args.commit,model=args.model.name,manifest=manifest,
             dtype=args.dtype,device=torch.cuda.get_device_name() if device.type=="cuda" else "cpu",
             seed=4096, replay_mode="matched" if args.matched else "legacy")
        for length in args.context:
            prompt=[]
            for i in range(1 if args.numerical else 4):
                ids=torch.randint(100,32000,(1,length),
                                  generator=torch.Generator().manual_seed(4096+length+17*i)).to(device)
                original=cache_pairs(model.model(input_ids=ids[:,:-1],use_cache=True).past_key_values)
                identity=CacheIdentity.of(manifest,ids[:,:-1],dtype)
                prompt.append((ids, original, identity))
            if args.numerical:
                ids,source,identity=prompt[0]
                selected=list(range(length//2,length//2+16))
                baseline,baseline_aligned=aligned_decode(model,ids,source,8)
                for pad in (16,32,64,128):
                    measurements=[]
                    for _ in range(5):
                        sync(device)
                        start=time.perf_counter()
                        cache,inputs=prepare(model,[(ids[:,:-1],source,selected,identity)],pad)
                        actual=run_prepared(model,cache,inputs)
                        sync(device)
                        measurements.append(ms(start))
                    free,_=aligned_decode(model,ids,actual,8)
                    _,aligned=aligned_decode(model,ids,actual,8,history=baseline)
                    cmp=comparison(baseline,baseline_aligned,baseline,aligned,free)
                    emit(type="numerical",context=length,pad=pad,recovery_ms=measurements,
                         maximum_layer_relative_l2=maximum_kv_error(source,actual,selected),**cmp)
                del prompt, source, actual, cache
                continue
            for batch,widths,style in ((2,(16,16),"equal"),(4,(16,16,16,16),"equal"),
                                       (4,(16,32,64,32),"ragged")):
                if args.style and style != args.style:
                    continue
                selecteds=[list(range(length//2+i*16,length//2+i*16+w)) for i,w in enumerate(widths)]
                requests=[(ids[:,:-1],source,positions,identity) for (ids,source,identity),positions
                          in zip(prompt[:batch],selecteds)]
                if args.matched:
                    metadata = dict(context=length, batch=batch, style=style, widths=widths)
                    run_matched(model, requests, widths, metadata, args, device, emit)
                    continue
                ref=[replay(model,ids,source,positions,identity,identity)
                     for ids,source,positions,identity in requests]
                buffer,x=prepare(model,requests)
                batch_output=run_prepared(model,buffer,x)
                errors=[maximum_kv_error(ref[i],select_row(batch_output,i),selecteds[i])
                        for i in range(batch)]
                rest=[]
                for i in range(batch):
                    src=prompt[i][1]
                    after=select_row(batch_output,i)
                    intact=list(sorted(set(range(length-1))-set(selecteds[i])))
                    rest.append(all(torch.equal(a[...,intact,:],b[...,intact,:])
                                     for ap,bp in zip(src,after) for a,b in zip(ap,bp)))
                valid=all(rest) and max(errors)<.05
                emit(type="gate",context=length,batch=batch,style=style,
                     widths=widths,max_layer_relative_l2=max(errors),intact=all(rest),pass_gate=valid)
                del ref,batch_output,buffer
                if not valid:
                    continue
                for i in range(-2,args.repeats):
                    for kind in (("serial","batched") if i%2==0 else ("batched","serial")):
                        sync(device)
                        start=time.perf_counter()
                        if kind=="serial":
                            for ids,source,positions,identity in requests:
                                replay(model,ids,source,positions,identity,identity)
                            prep=None
                        else:
                            buffer,x=prepare(model,requests)
                            sync(device)
                            prep=ms(start)
                            run_prepared(model,buffer,x)
                        sync(device)
                        emit(type="timing",context=length,batch=batch,style=style,kind=kind,
                             widths=widths,warm=i<0,repeat=i,elapsed_ms=ms(start),setup_ms=prep)
                        if kind=="batched":
                            del buffer
            del prompt,requests
        emit(type="end",wall_seconds=time.perf_counter()-started,
             max_allocated=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--context",type=int,action="append",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--numerical",action="store_true")
    p.add_argument("--matched",action="store_true",
                   help="compare singleton, max-width padding and exact-width buckets on the same replay path")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--style",choices=("equal","ragged"))
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--dtype",choices=("bf16","fp32"),default="bf16")
    args = p.parse_args()
    if args.numerical and args.matched:
        p.error("--matched compares batch paths and cannot be used with --numerical")
    run(args)
