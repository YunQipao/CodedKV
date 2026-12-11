"""Qualify native AsymCache recovery using its author-provided no-cache hook.

One isolated engine, same immutable prompt identity, real paged lifecycle. This
is a bounded functional/matched-decode pilot, not a quality or Goodput claim.
"""
import argparse,json,os,time,resource
from pathlib import Path
import torch

def run(a,emit):
    from vllm import LLM,SamplingParams
    from vllm.attention.backends import flash_attn as backend
    calls=[];original=backend.flash_attn_varlen_2seg_func
    def observed(*args,**kw):
        calls.append(dict(q_shape=list(kw['q'].shape),first=kw['seqlens_q_firstseg'],second=kw['seqlens_q_secondseg']))
        return original(*args,**kw)
    backend.flash_attn_varlen_2seg_func=observed
    started=time.perf_counter();torch.set_num_threads(2)
    llm=LLM(model=str(a.model),dtype='bfloat16',tensor_parallel_size=1,gpu_memory_utilization=a.memory_fraction,
            max_model_len=16384,max_num_seqs=4,max_num_batched_tokens=512,enable_chunked_prefill=True,
            enable_prefix_caching=True,swap_space=0,disable_log_stats=True,enforce_eager=False)
    manager=llm.llm_engine.scheduler[0].block_manager
    prompts=[dict(prompt_token_ids=torch.randint(100,32000,(8192,),generator=torch.Generator().manual_seed(21117+i)).tolist()) for i in range(4)]
    params=SamplingParams(temperature=0,max_tokens=32,ignore_eos=True)
    full=llm.generate(prompts,params,use_tqdm=False)
    hit=llm.generate(prompts,params,use_tqdm=False)
    reference=[list(x.outputs[0].token_ids) for x in hit]
    emit(type='meta',commit=a.commit,model=a.model.name,context=8192,output_tokens=32,
         mechanism='author test_set_force_nocache hook creates legal uncached allocations',
         runtime_adaptation='int32 segment metadata; POD disabled',full_vs_hit=[list(x.outputs[0].token_ids)==ref for x,ref in zip(full,reference)],
         scope='native functional pilot; no formal non-inferiority or performance claim')
    for batch in (1,4):
        for width in (64,128):
            manager.test_set_force_nocache(4096,4096+width);calls.clear();start=time.perf_counter()
            outputs=llm.generate(prompts[:batch],params,use_tqdm=False);elapsed=time.perf_counter()-start
            for i,x in enumerate(outputs):
                m=x.metrics
                emit(type='request',batch=batch,width=width,index=i,complete=x.finished,
                     generated=len(x.outputs[0].token_ids),free_same=list(x.outputs[0].token_ids)==reference[i],
                     ttft_ms=(m.first_token_time-m.arrival_time)*1000,
                     tpot_ms=(m.last_token_time-m.first_token_time)*1000/31,
                     first_compute_start=m.first_compute_start,cache_segments=m.suffix_computed_block_locs)
            emit(type='kernel_calls',batch=batch,width=width,wall_s=elapsed,count=len(calls),
                 first=[dict(q_shape=x['q_shape'],first=x['first'].cpu().tolist(),second=x['second'].cpu().tolist(),dtype=str(x['first'].dtype)) for x in calls[:1]])
            if not calls:raise RuntimeError('no actual MSA recovery forward observed')
            if not all(x.finished and len(x.outputs[0].token_ids)==32 for x in outputs):raise RuntimeError('incomplete native recovery')
    emit(type='end',wall_s=time.perf_counter()-started,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if torch.distributed.is_initialized():torch.distributed.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--commit',required=True);p.add_argument('--memory-fraction',type=float,default=.70);a=p.parse_args()
    os.environ.update(VLLM_USE_V1='0',VLLM_ATTENTION_BACKEND='FLASH_ATTN',VLLM_FLASH_ATTN_VERSION='2',VLLM_USE_POD_ATTN='0',DO_NOT_TRACK='1',VLLM_NO_USAGE_STATS='1',VLLM_LOGGING_LEVEL='ERROR')
    with a.output.open('x') as f:
        def emit(**row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        run(a,emit)
