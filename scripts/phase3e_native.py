"""Native private-page async load qualification; no dense KV materialization.

This is an adapted research fixture, not official AsymCache/Holemiss. Actual
immutable BF16 page bytes traverse TCP and SHA validation before private writes.
The author forced-miss hook only creates private ownership; it is never evidence
that data arrived. Sources remain retained by the allocator's usual lifecycle.
"""
import argparse,hashlib,json,os,resource,sys,time,types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.storage.verified_loading import LoadFixture

def run(a,emit):
    from vllm import LLM,SamplingParams
    from vllm.utils import Device
    from vllm.core import scheduler as sch
    started=time.monotonic_ns();torch.set_num_threads(2)
    # Skip the entire payload/JSON construction, not merely the FileHandler.
    if not a.detailed_log:sch.log_all_sequence_groups_json=lambda *args,**kw:None
    llm=LLM(model=str(a.model),dtype='bfloat16',tensor_parallel_size=1,
        gpu_memory_utilization=a.memory_fraction,max_model_len=16384,max_num_seqs=4,
        max_num_batched_tokens=512,enable_chunked_prefill=True,enable_prefix_caching=True,
        swap_space=0,disable_log_stats=True,enforce_eager=False)
    engine=llm.llm_engine;manager=engine.scheduler[0].block_manager
    allocator=manager.block_allocator._allocators[Device.GPU]
    worker=engine.model_executor.driver_worker.worker
    caches=worker.gpu_cache[0]
    frames=[];execute=worker.model_runner.execute_model
    def observed_forward(model_input,*args,**kw):
        md=model_input.attn_metadata
        frames.append(dict(prefill=int(md.num_prefill_tokens),decode=int(md.num_decode_tokens)))
        return execute(model_input,*args,**kw)
    worker.model_runner.execute_model=observed_forward
    if any(t.ndim!=5 or t.shape[0]!=2 or t.shape[2]!=16 for t in caches):raise RuntimeError('unqualified KV layout')
    ids=torch.randint(100,32000,(a.context,),generator=torch.Generator().manual_seed(31217)).tolist()
    prompt=dict(prompt_token_ids=ids);params=lambda:SamplingParams(temperature=0,max_tokens=32,ignore_eos=True)
    original_allocate=manager._allocate_sequence;captured={};current={};active={};events=[]
    def allocate_sequence(seq):
        current['seq']=seq
        current['is_target']=tuple(seq.prompt_token_ids)==tuple(ids)
        if active and current['is_target']:
            # Freeze readiness ONCE at native admission. Do not let H2D or
            # per-page checking create accidental waiting for later pages.
            # The pinned MSA kernel requires 64-query segment boundaries: an
            # incomplete 64-token tile remains entirely in the replay plan.
            active['ready']=set()
            active['admission_ns']=time.monotonic_ns()
            if active['policy']!='fixed':
                for lo,hi in hole_ranges:
                    for begin in range(lo,hi,64):
                        tile=list(range(begin//16,(begin+64)//16))
                        if all(active['futures'][i].done() for i in tile):
                            for i in tile:active['futures'][i].result()
                            active['ready'].update(tile)
        try:
            table=original_allocate(seq)
            if current['is_target']:captured['blocks']=[(b.content_hash,b.block_id) for b in table._blocks._blocks]
            return table
        finally:current.clear()
    manager._allocate_sequence=allocate_sequence
    llm.generate([prompt],params(),use_tqdm=False)
    ref=llm.generate([prompt],params(),use_tqdm=False)[0].outputs[0].token_ids
    normal_prompt=dict(prompt_token_ids=torch.randint(100,32000,(2048,),generator=torch.Generator().manual_seed(31219)).tolist())
    normal_ref=None
    if a.mixed:
        normal_ref=list(llm.generate([normal_prompt],SamplingParams(temperature=0,max_tokens=128,ignore_eos=True),use_tqdm=False)[0].outputs[0].token_ids)
    source=list(captured['blocks']);objects={};logical_holes=[(a.context//2,a.context//2+a.hole_width)]
    if a.two_holes:logical_holes.append((a.context*3//4,a.context*3//4+a.hole_width))
    hole_ranges=[(lo//64*64,((hi+63)//64)*64) for lo,hi in logical_holes]
    positions=[i for lo,hi in hole_ranges for i in range(lo//16,hi//16)]
    identity=hashlib.sha256(json.dumps([a.revision,ids,hole_ranges,'bf16']).encode()).hexdigest()
    for i in positions:
        _,block=source[i]
        payload=torch.stack([t[:,block].detach().cpu() for t in caches]).contiguous().view(torch.uint8).numpy().tobytes()
        objects[i]=(identity+':'+str(i),payload)
    original_block=allocator.allocate_immutable_block
    def block_allocate(prev_block,token_ids,extra_hash=None,device=None):
        pos=(prev_block.num_tokens_total if prev_block is not None else 0)//16
        target=bool(active) and current.get('is_target',False) and pos in positions
        old=(allocator.test_force_nocache_begin,allocator.test_force_nocache_end)
        if target:allocator.test_force_nocache_begin,allocator.test_force_nocache_end=pos*16,(pos+1)*16
        try:b=original_block(prev_block,token_ids,extra_hash,device)
        finally:allocator.test_force_nocache_begin,allocator.test_force_nocache_end=old
        if target:
            fut=active['futures'][pos];bind=time.monotonic_ns();ready=pos in active['ready']
            row=dict(type='binding',policy=active['policy'],repeat=active['repeat'],position=pos*16,bind_ns=bind,verified_before_bind=ready,private_block=b.block_id)
            if allocator._refcounter.get(b.block_id)!=1:raise RuntimeError('load/replay destination is shared')
            if ready:
                r=fut.result()
                if r.identity!=objects[pos][0]:raise ValueError('stale ownership/identity')
                host=torch.frombuffer(bytearray(r.payload),dtype=torch.bfloat16).reshape(len(caches),2,16,caches[0].shape[3],caches[0].shape[4])
                start=time.monotonic_ns()
                for layer,t in enumerate(caches):t[:,b.block_id].copy_(host[layer])
                torch.cuda.synchronize()
                if not all(torch.equal(t[:,b.block_id].cpu(),host[j]) for j,t in enumerate(caches)):raise RuntimeError('non-exact received page installation')
                # Mark only this completed writer. The allocator's stock method
                # ignores its argument and marks all touched pages: never use it.
                allocator._block_tracker[b.block_id].computed=True;b.computed=True
                allocator._touched_blocks.discard(b.block_id)
                row.update(h2d_and_exact_check_ms=(time.monotonic_ns()-start)/1e6,received_ns=r.received_ns,verified_ns=r.verified_ns,received_bytes=len(r.payload))
            else:
                # A stale original must not make the replay appear correct.
                for t in caches:t[:,b.block_id].fill_(float('nan'))
            events.append(row)
        return b
    allocator.allocate_immutable_block=block_allocate
    emit(type='meta',commit=a.commit,model=a.model.name,revision=a.revision,identity=identity,
        context=a.context,logical_holes=logical_holes,physical_replay_windows=hole_ranges,
        extra_query_positions=sum(hi-lo for lo,hi in hole_ranges)-sum(hi-lo for lo,hi in logical_holes),
        seed=31217,caches=[list(t.shape) for t in caches[:1]],
        scope='functional qualification; concurrent GPU work invalidates performance comparisons',detailed_log=a.detailed_log,
        second_hole_delay_ms=a.split_delay_ms,
        mixed_normal_decode=a.mixed,
        mechanism='verified TCP BF16 bytes installed into newly owned native pages before scheduler binds segments',
        native=True,dense_materialization=False,post_bind_late_write=False)
    with LoadFixture(objects,nodes=4) as network:
        for repeat in range(a.repeats):
            cases=[('fixed',20),('late',0),('late',20),('wait',20)]
            if a.split_delay_ms is not None:cases.append(('qualification_first_tile_ready',0))
            for case_index,(policy,queue_ms) in enumerate(cases):
                # Rebuild the legal baseline using the same native model path.
                active.clear();llm.generate([prompt],params(),use_tqdm=False)
                futures={i:network.submit(i,a.split_delay_ms if a.split_delay_ms is not None and len(hole_ranges)>1 and i>=hole_ranges[1][0]//16 else a.delay_ms) for i in positions};epoch=time.monotonic_ns()
                if queue_ms:time.sleep(queue_ms/1000)
                if policy=='wait':
                    for f in futures.values():f.result(timeout=5)
                if policy=='qualification_first_tile_ready':
                    for i in positions[:4]:futures[i].result(timeout=5)
                if a.mixed:
                    engine.add_request(str(1000000+repeat*100+case_index),normal_prompt,SamplingParams(temperature=0,max_tokens=128,ignore_eos=True))
                    engine.step()
                events.clear();frames.clear();active.update(policy=policy,futures=futures,repeat=repeat)
                begin=time.monotonic_ns();responses=llm.generate([prompt],params(),use_tqdm=False);end=time.monotonic_ns()
                out=next(x for x in responses if list(x.prompt_token_ids)==ids)
                normal=[x for x in responses if list(x.prompt_token_ids)!=ids]
                finite=all(bool(torch.isfinite(t[:,row['private_block']]).all()) for row in events for t in caches)
                if not finite:raise RuntimeError('poisoned replay page survived native forward')
                admission_ns=active.get('admission_ns',begin);active.clear()
                # Drain into request-private CPU receipts. Never overwrite pages
                # after computation has been admitted/committed.
                receipts=[f.result(timeout=5) for f in futures.values()]
                emit(type='request',repeat=repeat,policy=policy,queue_ms=queue_ms,delay_ms=a.delay_ms,
                    offered_ns=epoch,dispatch_ns=begin,completed_ns=end,
                    e2e_including_queue_ms=(end-epoch)/1e6,complete=out.finished,
                    generated=list(out.outputs[0].token_ids),free_same=list(out.outputs[0].token_ids)==list(ref),
                    actual_segments=out.metrics.suffix_computed_block_locs,
                    forwards=frames.copy(),
                    private_pages_finite=finite,unloaded_private_pages_poisoned=True,
                    normal_results=[dict(complete=x.finished,output=len(x.outputs[0].token_ids),free_same=list(x.outputs[0].token_ids)==normal_ref) for x in normal],
                    adopted_pages=sum(r['verified_before_bind'] for r in events),planned_pages=len(positions),
                    received_bytes=sum(len(r.payload) for r in receipts),
                    admission_ns=admission_ns,
                    after_dispatch_bytes=sum(len(r.payload) for r in receipts if r.verified_ns>begin),
                    binding=events.copy(),drained=True)
    manager._allocate_sequence=original_allocate;allocator.allocate_immutable_block=original_block
    emit(type='end',wall_s=(time.monotonic_ns()-started)/1e9,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if torch.distributed.is_initialized():torch.distributed.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--commit',required=True)
    p.add_argument('--context',type=int,default=4096);p.add_argument('--hole-width',type=int,choices=[16,32,64,128],default=64);p.add_argument('--repeats',type=int,default=1);p.add_argument('--memory-fraction',type=float,default=.30);p.add_argument('--delay-ms',type=int,default=5);p.add_argument('--split-delay-ms',type=int);p.add_argument('--two-holes',action='store_true');p.add_argument('--mixed',action='store_true');p.add_argument('--detailed-log',action='store_true');a=p.parse_args()
    os.environ.update(VLLM_USE_V1='0',VLLM_ATTENTION_BACKEND='FLASH_ATTN',VLLM_FLASH_ATTN_VERSION='2',VLLM_USE_POD_ATTN='0',DO_NOT_TRACK='1',VLLM_NO_USAGE_STATS='1',VLLM_LOGGING_LEVEL='ERROR')
    with a.output.open('x') as f:
        def emit(**r):f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
        run(a,emit)
