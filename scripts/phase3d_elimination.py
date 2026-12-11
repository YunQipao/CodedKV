"""Physical last-fragment ablation: two independent legal RS stripes, real KV.

Fixed-plan paired mechanism experiment, not a continuous-batching service or a
production failure-frequency estimate. All methods use the same paged executor;
dense conversion and ordinary HF generation are included in service time.
"""
import argparse,asyncio,hashlib,json,random,time,resource
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache
from scripts.phase25_drift import prefill,tensor_snapshot
from src.coding.isal import Codec,VerifiedStripe
from src.storage.persistent import persistent_nodes
from src.kv_cache.phase3b_paged import PagePool
from src.kv_cache.static_replay import StaticReplay
from src.kv_cache.replay import CacheIdentity

def clock():return time.perf_counter_ns()

def serialized(pairs,positions):
    return torch.stack([torch.stack([t[...,positions,:] for t in pair]) for pair in pairs]).contiguous().cpu().view(torch.uint8).numpy().tobytes()

@torch.inference_mode()
def generation(model,ids,pairs,count):
    cache=DynamicCache.from_legacy_cache(pairs);tokens=[];marks=[]
    x=ids[:,-1:]
    for _ in range(count):
        out=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=out.past_key_values;x=out.logits[:,-1].argmax(-1,keepdim=True)
        torch.cuda.synchronize();marks.append(clock());tokens.append(x.item())
    return tokens,marks

async def run(a,emit):
    started=clock();torch.set_num_threads(2)
    with torch.inference_mode():
        rev,_=tensor_snapshot(a.model)
        model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
        ids=[torch.randint(100,32000,(1,a.context),generator=torch.Generator().manual_seed(a.input_seed+i)).cuda() for i in range(max(a.batches))]
        pairs=[prefill(model,x[:,:-1]) for x in ids]
        positions=[list(range((a.context//4)+(s*4+j)*32,(a.context//4)+(s*4+j)*32+16)) for s in range(2) for j in range(4)]
        all_positions=sorted(p for block in positions for p in block)
        identities=[CacheIdentity.of(rev,x[:,:-1],model.dtype) for x in ids]
        codec=Codec(a.library,6,4);storage=[{} for _ in range(6)];manifests={};originals={}
        t=clock();encode_cpu=time.process_time_ns()
        for request in range(max(a.batches)):
            for stripe in range(2):
                data=[serialized(pairs[request],positions[stripe*4+j]) for j in range(4)]
                manifest,shards=codec.encode(f'{rev}:request{request}:stripe{stripe}',data)
                manifests[request,stripe]=manifest;originals[request,stripe]=data
                for shard in shards:storage[shard.index][request*100+stripe]=bytes(shard.payload)
        encode_cpu=time.process_time_ns()-encode_cpu;encode_ns=clock()-t
        encoded_bytes=sum(len(v) for d in storage for v in d.values())
        # Three distinct placements per original; only the needed backup is read.
        for r in range(max(a.batches)):
            for s in range(2):
                for j in range(4):
                    for node in (j,(j+1)%6,(j+2)%6):storage[node][1000+r*100+s*4+j]=originals[r,s][j]
        refs=[generation(model,x,cache,a.output_tokens)[0] for x,cache in zip(ids,pairs)]
        emit(type='meta',commit=a.commit,model=a.model.name,revision=rev,context=a.context,output_tokens=a.output_tokens,
             input_seed=a.input_seed,layout='two independent RS(6,4) stripes; each original is 16-token all-layer BF16 KV',
             bytes_per_shard=len(originals[0,0][0]),original_bytes=sum(map(len,originals[0,0]))*2,
             encoded_storage_bytes=encoded_bytes,storage_factors={'originals':1,'hot_replica':1.5,'triple_replica':3,'ec':1.5},encoding_wall_ms=encode_ns/1e6,
             encoding_cpu_ms=encode_cpu/1e6,failure='injected transient node-0 unavailability, healed per trial',
             runtime='paged FA2 replay + included dense conversion + HF ordinary generation; no production Goodput claim')
        pool=PagePool(model,[(x[:,:-1],cache,all_positions,i) for x,cache,i in zip(ids,pairs,identities)],spare_pages=16)
        async with persistent_nodes(storage) as lanes:
            for batch in a.batches:
                methods=list(a.methods);random.Random(a.input_seed+batch).shuffle(methods)
                for mode in methods:
                    # partial_ec restores stripe 0; last_ec restores both only for request 0.
                    repaired=lambda r,s: mode in ('all_ec','hedge','all_six') or (mode=='partial_ec' and s==0) or (mode=='last_ec' and r==0)
                    missing={r:[] for r in range(batch)}
                    if mode not in ('normal','hot_replica','triple_replica'):
                        for r in range(batch):
                            for s in range(2):
                                if not repaired(r,s):missing[r]+=positions[s*4]
                    work=[(r,sorted(missing[r]),identities[r]) for r in range(batch) if missing[r]]
                    writes=[(r,all_positions,identities[r]) for r in range(batch)]
                    static=StaticReplay(model,pool,work,write_updates=writes) if work else None
                    borrow=None
                    if static:tables=static.tables
                    else:
                        borrow=pool.borrow(writes);tables,_=borrow.__enter__()
                    try:
                        capture=None
                        if static:capture=static.capture(include_restore=False)
                        emit(type='plan',batch=batch,method=mode,remaining_queries=sum(map(len,missing.values())),
                             replay_requests=sum(bool(v) for v in missing.values()),capture=capture)
                        # Repeat labels; these are NOT independent layout or workload seeds.
                        for seed in a.seeds:
                            for repeat in range(a.repeats+1):
                                # Private source preparation is charged to the request; graph capture is separate.
                                begin=clock();cpu_start=time.process_time_ns();received=[]
                                cancel=asyncio.Event()
                                async def get(r,s,index,node=None):
                                    node=index if node is None else node
                                    receipt=(await lanes[node][0].batch([(r*100+s,0,int(node==0 and mode!='normal'))],cancel))[0]
                                    received.append((r,s,index,receipt))
                                    return receipt.payload
                                async def stripe_read(r,s):
                                    all_data=await asyncio.gather(*(get(r,s,j) for j in range(6 if mode=='all_six' else 4)))
                                    data=all_data[:4]
                                    if mode in ('hot_replica','triple_replica') and data[0] is None:
                                        # Replica is on a distinct physical node; payload stored under a distinct key below.
                                        receipt=(await lanes[1][1].batch([(1000+r*100+s*4,0,0)],cancel))[0]
                                        received.append((r,s,0,receipt));data[0]=receipt.payload
                                    extras=[]
                                    if mode=='all_six':extras=all_data[4:]
                                    elif repaired(r,s):
                                        if mode=='hedge':await asyncio.sleep(.003)
                                        extras=[await get(r,s,4)]
                                    def validate():
                                        v=VerifiedStripe(codec,manifests[r,s],manifests[r,s].identity)
                                        for j,payload in enumerate(data):
                                            if payload is not None and not v.accept(j,payload):raise ValueError('original checksum failed')
                                        for j,payload in enumerate(extras,4):
                                            if payload is not None and not v.accept(j,payload):raise ValueError('parity checksum failed')
                                        before=len(v.originals());out=v.recover() if len(v)>=4 else v.originals()
                                        if any(bytes(p)!=originals[r,s][j] for j,p in out.items()):raise ValueError('non-exact EC recovery')
                                        return out,len(out)-before,v.time_ns
                                    return r,s,await asyncio.to_thread(validate)
                                reads=await asyncio.gather(*(stripe_read(r,s) for r in range(batch) for s in range(2)))
                                verified=clock();net_bytes=sum(len(x.payload or b'') for *_,x in received)
                                # COW restore; poison every remotely stored block before installing real receipts.
                                if static:static.restore()
                                else:
                                    for r in range(batch):
                                        src=torch.tensor(pool.sources[r].pages,device='cuda');dst=torch.tensor(tables[r],device='cuda')
                                        changed=[j for j,(x,y) in enumerate(zip(pool.sources[r].pages,tables[r])) if x!=y]
                                        src=src[changed];dst=dst[changed]
                                        for pair in pool.layers:
                                            for t in pair:t.index_copy_(0,dst,t.index_select(0,src))
                                for r in range(batch):
                                    slots=torch.tensor([tables[r][p//256]*256+p%256 for p in all_positions],device='cuda')
                                    for pair in pool.layers:
                                        for t in pair:t.flatten(0,1).index_fill_(0,slots,float('nan'))
                                repaired_count=0;validation_ns={}
                                for r,s,(data,nrepair,cost) in reads:
                                    repaired_count+=nrepair
                                    for key,value in cost.items():validation_ns[key]=validation_ns.get(key,0)+value
                                    for j,payload in data.items():
                                        host=torch.frombuffer(bytearray(payload),dtype=torch.bfloat16).reshape(len(pool.layers),2,1,model.config.num_key_value_heads,16,model.config.head_dim)
                                        tensor=host.pin_memory().to('cuda',non_blocking=True)
                                        pos=positions[s*4+j];slots=torch.tensor([tables[r][p//256]*256+p%256 for p in pos],device='cuda')
                                        for layer,pair in enumerate(pool.layers):
                                            for kv,t in enumerate(pair):t.flatten(0,1).index_copy_(0,slots,tensor[layer,kv,0].transpose(0,1))
                                torch.cuda.synchronize();ready=clock()
                                ea,eb=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                                ea.record()
                                if static:static.replay()
                                eb.record();eb.synchronize();replay_end=clock()
                                caches=[pool.materialize(r,tables[r]) for r in range(batch)];torch.cuda.synchronize();dense_end=clock()
                                if any(not torch.isfinite(t).all() for c in caches for pair in c for t in pair):raise RuntimeError('unfilled private KV')
                                outputs=[generation(model,ids[r],caches[r],a.output_tokens) for r in range(batch)]
                                end=clock()
                                emit(type='request',warmup=repeat==0,seed=seed,repeat=repeat,batch=batch,method=mode,
                                     exact_received_bytes=True,parity_recovered=repaired_count,
                                     replay_queries=sum(map(len,missing.values())),replay_requests=len(work),received_bytes=net_bytes,
                                     receive_verify_ms=(verified-begin)/1e6,private_h2d_ms=(ready-verified)/1e6,
                                     replay_wall_ms=(replay_end-ready)/1e6,replay_event_ms=ea.elapsed_time(eb),
                                     dense_conversion_ms=(dense_end-replay_end)/1e6,service_ms=(end-begin)/1e6,
                                     ttft_ms=[(marks[0]-begin)/1e6 for _,marks in outputs],
                                     tpot_ms=[(marks[-1]-marks[0])/(len(marks)-1)/1e6 for _,marks in outputs],
                                     first_token_same=[tokens[0]==refs[r][0] for r,(tokens,_) in enumerate(outputs)],
                                     free_sequence_same=[tokens==refs[r] for r,(tokens,_) in enumerate(outputs)],
                                     process_cpu_ms=(time.process_time_ns()-cpu_start)/1e6,validation_ns=validation_ns,
                                     receipts=[dict(request=r,stripe=s,index=j,bytes=len(x.payload or b''),disposition=x.disposition,
                                                    submitted=x.requested_ns,received=x.received_ns,node_ready=x.node_ready_ns) for r,s,j,x in received])
                                del caches,outputs
                    finally:
                        if static:static.close()
                        elif borrow:borrow.__exit__(None,None,None)
        emit(type='end',wall_s=(clock()-started)/1e9,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','library','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--commit',required=True);p.add_argument('--context',type=int,default=8192)
    p.add_argument('--input-seed',type=int,default=20617);p.add_argument('--batches',type=int,nargs='+',default=[1,2])
    p.add_argument('--methods',nargs='+',default=['originals','partial_ec','last_ec','all_ec','hedge','all_six','normal','hot_replica','triple_replica'])
    p.add_argument('--output-tokens',type=int,default=32);p.add_argument('--seeds',nargs='+',type=int,default=[417]);p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args()
    with a.output.open('x') as f:
        def emit(**row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        asyncio.run(run(a,emit))
