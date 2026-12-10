"""Offline comparison of attention kernels with fixed Q, K, V and causal support."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
import warnings

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention
from transformers import AutoModelForCausalLM
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from scripts.phase25_drift import tensor_snapshot
from scripts.phase3b_mechanism import discrepancy,run_capture
from src.kv_cache.replay import CacheIdentity,cache_pairs


def qkv(model,source,active,position,index):
    attention=model.model.layers[index].self_attn
    shape=(1,position.numel(),-1,attention.head_dim)
    q=attention.q_norm(attention.q_proj(active).view(shape)).transpose(1,2)
    k=attention.k_norm(attention.k_proj(active).view(shape)).transpose(1,2)
    v=attention.v_proj(active).view(shape).transpose(1,2)
    cos,sin=model.model.rotary_emb(active,position[None])
    q,k=apply_rotary_pos_emb(q,k,cos,sin)
    key,value=(item.clone() for item in source[index])
    key.index_copy_(2,position,k)
    value.index_copy_(2,position,v)
    multiple=q.shape[1]//key.shape[1]
    return q,key.repeat_interleave(multiple,dim=1),value.repeat_interleave(multiple,dim=1),attention.scaling


def expand(q,position,width):
    extra=width-position.numel()
    if extra:
        q=torch.cat((q,q[:,:,:1,:].expand(-1,-1,extra,-1)),dim=2)
        position=torch.cat((position,position.new_zeros(extra)))
    return q,position


@torch.inference_mode()
def run(args,emit):
    started=time.perf_counter()
    torch.set_num_threads(2)
    device=torch.device("cuda")
    revision,_=tensor_snapshot(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
        local_files_only=True,attn_implementation="sdpa").eval().to(device)
    emit(type="meta",commit=args.commit,revision=revision,model=args.model.name,device=torch.cuda.get_device_name(),
         context=2048,seeds=(6144,6151),layers=(0,7,9),same_qkv=True)
    absolute=torch.arange(2047,device=device)
    holes=list(range(1024,1040))
    position=torch.tensor(holes,device=device)
    routes=(("auto",None),("math",SDPBackend.MATH),("efficient",SDPBackend.EFFICIENT_ATTENTION),
            ("flash",SDPBackend.FLASH_ATTENTION))
    for seed in (6144,6151):
        ids=torch.randint(100,32000,(1,2048),generator=torch.Generator().manual_seed(seed)).to(device)
        prefix=ids[:,:-1]
        source=cache_pairs(model.model(prefix,use_cache=True).past_key_values)
        rq=(prefix,source,holes,CacheIdentity.of(revision,prefix,model.dtype))
        returned,reference=run_capture(model,rq,16)
        del returned
        for layer in (0,7,9):
            q,k,v,scale=qkv(model,source,reference[f"{layer}/input_rms"],position,layer)
            allow=absolute[None,:]<=position[:,None]
            ref=(q.double() @ k.double().transpose(-1,-2))*scale
            oracle=(ref.masked_fill(~allow,float("-inf")).softmax(-1)@v.double()).float()
            base={}
            for width in (16,32,128):
                inp,pos=expand(q,position,width)
                mask=absolute[None,:]<=pos[:,None]
                for name,route in routes:
                    try:
                        with warnings.catch_warnings(record=True) as errors:
                            warnings.simplefilter("always")
                            with sdpa_kernel(route) if route is not None else nullcontext():
                                after=scaled_dot_product_attention(inp,k,v,attn_mask=mask,scale=scale)[...,:16,:]
                        if width==16:
                            base[name]=after
                        emit(type="probe",seed=seed,layer=layer,width=width,route=name,
                             vs_fp64=discrepancy(oracle,after),
                             vs_width16=discrepancy(base[name],after) if name in base else None)
                    except RuntimeError as error:
                        emit(type="unavailable_route",seed=seed,layer=layer,width=width,route=name,
                             message=str(error),warnings=[str(w.message) for w in errors])
    emit(type="end",wall_s=time.perf_counter()-started,peak_allocated=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with args.output.open("x") as f:
        def emit(**row):
            f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
        run(args,emit)
