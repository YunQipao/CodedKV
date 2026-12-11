"""Functional co-forward proof: existing decode requests plus native MSA repair.

Two paired batches are a pilot, not open-loop recovery Goodput or a tail study.
"""
import argparse,json,os,time,resource
from pathlib import Path
import torch

def run(a,emit):
    from vllm import LLM,SamplingParams
    from vllm.worker.model_runner import ModelRunner
    frames=[];execute=ModelRunner.execute_model
    def observed(self,model_input,*args,**kwargs):
        md=model_input.attn_metadata
        frames.append(dict(prefill=md.num_prefill_tokens,decode=md.num_decode_tokens))
        return execute(self,model_input,*args,**kwargs)
    ModelRunner.execute_model=observed
    started=time.perf_counter();torch.set_num_threads(2)
    llm=LLM(model=str(a.model),dtype='bfloat16',tensor_parallel_size=1,gpu_memory_utilization=a.memory_fraction,
         max_model_len=16384,max_num_seqs=8,max_num_batched_tokens=512,enable_chunked_prefill=True,
         enable_prefix_caching=True,swap_space=0,disable_log_stats=True,enforce_eager=False)
    engine=llm.llm_engine;manager=engine.scheduler[0].block_manager
    prompts=[dict(prompt_token_ids=torch.randint(100,32000,(2048 if i<2 else 8192,),generator=torch.Generator().manual_seed(21217+i)).tolist()) for i in range(6)]
    params=[SamplingParams(temperature=0,max_tokens=128 if i<2 else 32,ignore_eos=True) for i in range(6)]
    full=llm.generate(prompts,params,use_tqdm=False);refs=[list(x.outputs[0].token_ids) for x in llm.generate(prompts,params,use_tqdm=False)]
    from vllm.sampling_params import RequestOutputKind
    params=[SamplingParams(temperature=0,max_tokens=128 if i<2 else 32,ignore_eos=True,output_kind=RequestOutputKind.CUMULATIVE) for i in range(6)]
    emit(type='meta',commit=a.commit,model=a.model.name,normal_requests=2,recovery_requests=4,normal_context=2048,recovery_context=8192,
         normal_output=128,recovery_output=32,scope='one paired functional pilot; no formal latency/quality claims',
         full_vs_hit=[list(x.outputs[0].token_ids)==y for x,y in zip(full,refs)])
    for width in (0,64):
        manager.test_set_force_nocache(4096,4096+width) if width else manager.test_set_force_nocache(-1,-1)
        states={};counter=len(frames)
        def add(i):
            key=f'{width}-{i}';states[key]=dict(index=i,offered=time.perf_counter(),marks=[],seen=0)
            engine.add_request(key,prompts[i],params[i])
        def consume(outputs):
            now=time.perf_counter()
            for x in outputs:
                s=states[x.request_id];n=len(x.outputs[0].token_ids);s['marks'].extend([now]*(n-s['seen']));s['seen']=n
                if x.finished:
                    i=s['index'];marks=s['marks']
                    if len(set(marks))<2:raise RuntimeError('streaming timing unavailable; do not report TTFT/ITL from final-only output')
                    emit(type='request',width=width,group='normal' if i<2 else 'candidate_repair',index=i,generated=n,
                         free_same=list(x.outputs[0].token_ids)==refs[i],cache_segments=x.metrics.suffix_computed_block_locs,first_compute_start=x.metrics.first_compute_start,ttft_ms=(marks[0]-s['offered'])*1000,
                         tpot_ms=(marks[-1]-marks[0])*1000/(n-1),engine_ttft_ms=(x.metrics.first_token_time-x.metrics.arrival_time)*1000,engine_tpot_ms=(x.metrics.last_token_time-x.metrics.first_token_time)*1000/(n-1),itl_ms=[(y-z)*1000 for z,y in zip(marks,marks[1:])])
        for i in range(2):add(i)
        consume(engine.step())  # Ordinary requests have entered decode before repair arrival.
        for i in range(2,6):add(i)
        deadline=time.perf_counter()+120
        while engine.has_unfinished_requests():
            if time.perf_counter()>deadline:raise TimeoutError('native mixed batch drain')
            consume(engine.step())
        selected=frames[counter:];mixed=[x for x in selected if x['prefill']>0 and x['decode']>0]
        emit(type='forward_proof',width=width,steps=len(selected),mixed_forward_count=len(mixed),mixed_frames=mixed)
        if width and not mixed:raise RuntimeError('no true prefill/replay plus decode forward observed')
    emit(type='end',wall_s=time.perf_counter()-started,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if torch.distributed.is_initialized():torch.distributed.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--commit',required=True);p.add_argument('--memory-fraction',type=float,default=.70);a=p.parse_args()
    os.environ.update(VLLM_USE_V1='0',VLLM_ATTENTION_BACKEND='FLASH_ATTN',VLLM_FLASH_ATTN_VERSION='2',VLLM_USE_POD_ATTN='0',DO_NOT_TRACK='1',VLLM_NO_USAGE_STATS='1',VLLM_LOGGING_LEVEL='ERROR')
    with a.output.open('x') as f:
        def emit(**row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        run(a,emit)
