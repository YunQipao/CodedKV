"""Causal, offline operator interventions on the Phase 3A 2K numerical fixture."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from scripts.phase25_drift import comparison, tensor_snapshot
from scripts.phase3a_replay_bench import aligned_decode, sync
from src.kv_cache.batch_replay import prepare, run_prepared
from src.kv_cache.replay import CacheIdentity, cache_pairs


def discrepancy(a,b):
    a,b=a.float(),b.float()
    error=(a-b).abs()
    peak,offset=error.flatten().max(dim=0)
    return dict(relative_l2=(error.norm()/a.norm().clamp_min(1e-12)).item(),
                max_abs=peak.item(), flat_index=offset.item(),
                reference_peak=a.abs().max().item(), observed_peak=b.abs().max().item())


def active(t):
    return t[:, :16].detach().clone()


@contextmanager
def instrumentation(model, observed, patch=None):
    handles=[]
    def wire(module,name):
        def output(_module,_args,value):
            tensor=value[0] if isinstance(value,tuple) else value
            observed[name]=active(tensor)
        handles.append(module.register_forward_hook(output))

    def layer_input(module,name):
        def before(_module,args,kwargs):
            hidden=args[0] if args else kwargs["hidden_states"]
            selected = None if patch is None else patch.get(name)
            if selected is not None:
                hidden=torch.cat((selected,hidden[:,16:]),dim=1)
            observed[name]=active(hidden)
            if selected is not None:
                if args:
                    return (hidden,*args[1:]),kwargs
                return args,{**kwargs,"hidden_states":hidden}
        handles.append(module.register_forward_pre_hook(before,with_kwargs=True))

    for idx, layer in enumerate(model.model.layers):
        layer_input(layer,f"{idx}/layer_input")
        wire(layer.input_layernorm,f"{idx}/input_rms")
        for name in ("q_proj","k_proj","v_proj","o_proj"):
            wire(getattr(layer.self_attn,name),f"{idx}/{name}")
        wire(layer.post_attention_layernorm,f"{idx}/post_attn_rms")
        for name in ("gate_proj","up_proj","down_proj"):
            wire(getattr(layer.mlp,name),f"{idx}/{name}")
        wire(layer,f"{idx}/layer_output")
    try:
        yield
    finally:
        for hook in handles:
            hook.remove()


def run_capture(model,request,width, **kwargs):
    observed={}
    with instrumentation(model,observed,**kwargs):
        cache,ids=prepare(model,[request],width)
        pairs=run_prepared(model,cache,ids)
    return pairs, observed


def kv_delta(ref,after,positions):
    return [{"layer":idx,"component":name,
             **discrepancy(x[...,positions,:],y[...,positions,:])}
            for idx,(a,b) in enumerate(zip(ref,after,strict=True))
            for name,x,y in zip(("K","V"),a,b,strict=True)]


def projection_controls(model,reference,observed,width):
    """Use the reference input for valid rows and compare local operation shapes."""
    controls=[]
    for idx,layer in enumerate(model.model.layers):
        regular=reference[f"{idx}/input_rms"]
        padded=torch.cat((regular,regular[:,:1].expand(-1,width-16,-1)),dim=1)
        for name in ("q_proj","k_proj","v_proj"):
            module=getattr(layer.self_attn,name)
            a=module(regular)
            same=module(padded)[:,:16]
            fp=F.linear(regular.float(),module.weight.float(),
                        module.bias.float() if module.bias is not None else None).to(a.dtype)
            controls.append(dict(layer=idx,operation=name,shape_only=discrepancy(a,same),
                                 actual=discrepancy(a,observed[f"{idx}/{name}"]),
                                 fp32_cast_reference=discrepancy(fp,a)))
    return controls


@torch.inference_mode()
def run(args,emit):
    start=time.perf_counter()
    torch.set_num_threads(2)
    dev=torch.device(args.device)
    dtype=torch.bfloat16
    revision,_=tensor_snapshot(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=dtype,
                                             attn_implementation="sdpa").eval().to(dev)
    emit(type="meta",commit=args.commit,manifest=revision,model=args.model.name,device=args.device,
         cuda=torch.version.cuda,torch=torch.__version__,context=args.context,seeds=args.seed)
    selected=list(range(args.context//2,args.context//2+16))
    for seed in args.seed:
        ids=torch.randint(100,32000,(1,args.context),
                           generator=torch.Generator().manual_seed(seed)).to(dev)
        source=cache_pairs(model.model(ids[:,:-1],use_cache=True).past_key_values)
        request=(ids[:,:-1],source,selected,CacheIdentity.of(revision,ids[:,:-1],dtype))
        refs,reference=run_capture(model,request,16)
        oracle,ref_logits=aligned_decode(model,ids,refs,args.decode)
        for width in args.width:
            result, observed=run_capture(model,request,width)
            before=kv_delta(refs,result,selected)
            full=kv_delta(source,result,selected)
            after_accuracy=aligned_decode(model,ids,result,args.decode)[0]
            _,candidate=aligned_decode(model,ids,result,args.decode,history=oracle)
            emit(type="observed",seed=seed,width=width,kv_vs_width16=before,kv_vs_full=full,
                 operators=[dict(operator=k,**discrepancy(v,observed[k])) for k,v in reference.items()],
                 local_projection=projection_controls(model,reference,observed,width),
                 decode=comparison(oracle,ref_logits,oracle,candidate,after_accuracy))
            drop = sorted({i for i in args.intervene if 0 <= i < len(model.model.layers)})
            for layer in drop:
                name=f"{layer}/layer_input"
                fixed, _=run_capture(model,request,width,patch={name:reference[name]})
                emit(type="offline_activation_patch",seed=seed,width=width,layer=layer,
                     kv_vs_width16=kv_delta(refs,fixed,selected))
                del fixed
            del result
        del refs,source
    sync(dev)
    emit(type="end",wall_s=time.perf_counter()-start,
         gpu_peak=torch.cuda.max_memory_allocated(dev) if dev.type=="cuda" else None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--context",type=int,default=2048)
    p.add_argument("--seed",type=int,action="append")
    p.add_argument("--width",type=int,action="append")
    p.add_argument("--intervene",type=int,action="append")
    p.add_argument("--decode",type=int,default=8)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=p.parse_args()
    args.seed=args.seed or [6144]
    args.width=args.width or [32,128]
    args.intervene=args.intervene or [5,8,10]
    if min(args.width)<16:
        p.error("probe widths must be at least 16")
    with args.output.open("x") as f:
        def emit(**row):
            f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
        run(args,emit)
