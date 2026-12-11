"""Open-loop no-recovery capacity reference on the pinned AsymCache v0 engine.

Synthetic unique prompts and Poisson arrivals, not a production trace. Engine
steps genuinely co-schedule chunked prefill and decode; no HF alternation.
"""
import argparse,json,math,os,random,resource,time
from pathlib import Path
import torch

def run(a,emit):
    from vllm import LLM,SamplingParams
    started=time.perf_counter();torch.set_num_threads(2)
    llm=LLM(model=str(a.model),dtype='bfloat16',tensor_parallel_size=1,gpu_memory_utilization=.70,
            max_model_len=16384,max_num_seqs=16,max_num_batched_tokens=512,enable_chunked_prefill=True,
            enable_prefix_caching=True,swap_space=0,disable_log_stats=True,enforce_eager=False)
    engine=llm.llm_engine
    for _ in range(2):llm.generate([dict(prompt_token_ids=list(range(100,1124)))],SamplingParams(temperature=0,max_tokens=32,ignore_eos=True),use_tqdm=False)
    emit(type='meta',commit=a.commit,engine='AsymCache pinned v0 A100 adaptation',model=a.model.name,
         workload='unique synthetic 4K/8K prompts; Poisson open loop; output 32/128',
         offered_per_cell=a.offers,chunk=512,max_sequences=16,precision='bf16',recovery_fraction=0,
         slo=dict(ttft_ms=500,mean_tpot_ms=50),scope='no-recovery capacity; no new recovery-system claim')
    for seed in (20971,20987,21001):
        rng=random.Random(seed)
        lengths=[rng.choice((4096,8192)) for _ in range(a.offers)]
        outputs=[rng.choice((32,128)) for _ in range(a.offers)]
        # Identical request IDs, token contents and unit-rate gaps across paired rates.
        gaps=[rng.expovariate(1) for _ in range(a.offers)]
        prompts=[torch.randint(100,32000,(n,),generator=torch.Generator().manual_seed(seed+i)).tolist() for i,n in enumerate(lengths)]
        rates=list(a.rates);rng.shuffle(rates)
        for rate in rates:
            if not engine.reset_prefix_cache():raise RuntimeError('cache reset failed between capacity cells')
            offsets=[];t=0.
            for gap in gaps:t+=gap/rate;offsets.append(t)
            epoch=time.perf_counter();pending=0;states={};finished=0;iterations=0
            while finished<a.offers:
                now=time.perf_counter()
                if now-epoch>180:raise TimeoutError('capacity cell exceeded bounded drain')
                while pending<a.offers and epoch+offsets[pending]<=now:
                    key=f'{seed}-{rate}-{pending}';offered=epoch+offsets[pending]
                    engine.add_request(key,dict(prompt_token_ids=prompts[pending]),SamplingParams(temperature=0,max_tokens=outputs[pending],ignore_eos=True))
                    states[key]=dict(index=pending,offered=offered,dispatch=time.perf_counter(),marks=[],seen=0)
                    pending+=1
                if engine.has_unfinished_requests():
                    batch=engine.step();iterations+=1;observed=time.perf_counter()
                    for response in batch:
                        s=states[response.request_id];count=len(response.outputs[0].token_ids)
                        s['marks'].extend([observed]*(count-s['seen']));s['seen']=count
                        if response.finished:
                            marks=s['marks'];ttft=(marks[0]-s['offered'])*1000
                            tpot=(marks[-1]-marks[0])*1000/(len(marks)-1)
                            emit(type='request',seed=seed,rate=rate,index=s['index'],context=lengths[s['index']],
                                 expected_output=outputs[s['index']],output_tokens=count,success=count==outputs[s['index']],
                                 ttft_ms=ttft,tpot_ms=tpot,itl_ms=[(y-x)*1000 for x,y in zip(marks,marks[1:])],
                                 client_queue_ms=(s['dispatch']-s['offered'])*1000,slo=ttft<=500 and tpot<=50,
                                 e2e_ms=(observed-s['offered'])*1000,offered_offset_s=s['offered']-epoch,completed_offset_s=observed-epoch)
                            finished+=1
                elif pending<a.offers:time.sleep(min(.001,max(0,epoch+offsets[pending]-time.perf_counter())))
            emit(type='cell',seed=seed,rate=rate,offered=a.offers,completed=finished,wall_s=time.perf_counter()-epoch,engine_steps=iterations)
    emit(type='end',wall_s=time.perf_counter()-started,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--commit',required=True);p.add_argument('--offers',type=int,default=96);p.add_argument('--rates',type=float,nargs='+',default=[4,8,16]);a=p.parse_args()
    os.environ.update(VLLM_USE_V1='0',VLLM_ATTENTION_BACKEND='FLASH_ATTN',VLLM_FLASH_ATTN_VERSION='2',VLLM_USE_POD_ATTN='0',DO_NOT_TRACK='1',VLLM_NO_USAGE_STATS='1',VLLM_LOGGING_LEVEL='ERROR')
    with a.output.open('x') as f:
        def emit(**row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        run(a,emit)
