"""Bounded recovery-history diagnosis with real CPU snapshot persistence/reload.

Each restoration gets a distinct physical generation. No recomputed snapshot is
passed to an old parity decoder. This models a versioned STORE/GET lifecycle,
not the frequency of such events in a production trace.
"""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from scripts.phase25_drift import prefill,tensor_snapshot,comparison
from scripts.phase3a_replay_bench import aligned_decode
from scripts.phase3d_numerical import difference,recover,new_documents
from src.kv_cache.replay import CacheIdentity

@torch.inference_mode()
def run(a,emit):
    started=time.perf_counter();torch.set_num_threads(2)
    documents,sealed,excluded=new_documents(a)
    emit(type='protocol',commit=a.commit,documents=[k for k,_ in documents],
         iterations=[1,2,4,8,16],scope='same-context versioned persistence prototype; no observed production frequency',
         physical_generation='new per iteration; no old parity accepted',teacher_history='same Full Hit history')
    rev,_=tensor_snapshot(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    emit(type='meta',model=a.model.name,revision=rev,torch=torch.__version__,device=torch.cuda.get_device_name())
    cases=[('seed-'+str(seed),torch.randint(100,32000,(1,2048),generator=torch.Generator().manual_seed(seed)).cuda()) for seed in (6144,20120)]
    cases += [(key,tokenizer(text,return_tensors='pt',max_length=4096,truncation=True).input_ids.cuda()) for key,text in documents]
    for case,ids in cases:
        prefix=ids[:,:-1];n=prefix.shape[1];identity=CacheIdentity.of(rev,prefix,model.dtype)
        root=prefill(model,prefix);history,logref=aligned_decode(model,ids,root,8)
        starts=[ids.shape[1]//4,ids.shape[1]//2,ids.shape[1]*5//8,ids.shape[1]*3//4]
        blocks=[list(range(s,s+16)) for s in starts];union=sorted({p for b in blocks for p in b})
        terminal={}
        for name,order in [('repeat_mid',[1]*16),('forward',[0,1,2,3]*4),('reverse',[3,2,1,0]*4)]:
            state=root;first=None;parent='original';covered=set();bytes_written=0
            for step,which in enumerate(order,1):
                selected=blocks[which];covered.update(selected)
                updated=recover(model,prefix,state,selected,identity,32)
                # STORE creates independent host buffers; GET reads that exact generation.
                host=tuple(tuple(t.cpu() for t in pair) for pair in updated)
                digest=hashlib.sha256();written=0
                for pair in host:
                    for t in pair:
                        data=t.contiguous().view(torch.uint8).numpy().tobytes();digest.update(data);written+=len(data)
                generation=f'{name}-{step}-{digest.hexdigest()}'
                state=tuple(tuple(t.cuda() for t in pair) for pair in host);bytes_written+=written
                if first is None:first=tuple(tuple(t.clone() for t in pair) for pair in state)
                if step in (1,2,4,8,16):
                    free,_=aligned_decode(model,ids,state,8);_,forced=aligned_decode(model,ids,state,8,history=history)
                    emit(type='history',case=case,schedule=name,step=step,generation=generation,parent=parent,
                         covered=sorted(covered),stored_bytes_cumulative=bytes_written,
                         kv_vs_original=difference(root,state,sorted(covered)),
                         kv_vs_first=difference(first,state,union),
                         logits=comparison(history,logref,history,forced,free))
                parent=generation
            terminal[name]=tuple(tuple(t.clone() for t in pair) for pair in state)
        emit(type='order_comparison',case=case,same_final_coverage=union,
             forward_vs_reverse=difference(terminal['forward'],terminal['reverse'],union))
        # Chunked recomputation is rebuilt from tokens, with no mixed persisted state.
        c1=prefill(model,prefix,chunk=32);c2=prefill(model,prefix,chunk=32)
        emit(type='chunk_repeat',case=case,kv_difference=difference(c1,c2,union))
        del root,state,host,updated,terminal,first,c1,c2
    emit(type='end',wall_s=time.perf_counter()-started,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','output','source','history'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--commit',required=True);p.add_argument('--texts',type=int,default=2);a=p.parse_args()
    with a.output.open('x') as f:
        def emit(**row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        run(a,emit)
