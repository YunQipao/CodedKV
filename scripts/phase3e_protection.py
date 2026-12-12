"""Full hash-chain byte-accounting policy screen, not a latency simulator.

GDS and heat*cost use an explicit analytical token/causal-pair proxy. Proxy
savings are never named measured GPU milliseconds. Session lifecycle is unknown.
"""
import argparse,collections,hashlib,heapq,json,random,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.phase3d_capacity import load

def simulate(rows,budget,kvbytes,policy,protection,seed,frequency,heat):
    split=len(rows)//5;unit=kvbytes*512;resident={};queue=[];used=0;clock=0;inflation=0.;serial=0
    accesses=collections.Counter();totals=collections.Counter();placements={}
    def physical(key):return unit*(1.5 if protection=='rs64' else 3 if protection=='replica3' else 2 if protection=='hot_full' and heat[key]>=2 else 1.5 if protection=='hot' and heat[key]>=2 else 1)
    def push(key,pos):
        nonlocal clock,serial
        clock+=1;serial+=1;accesses[key]+=1
        # Token positions are zero-based 512-token objects under a full chain.
        cost=512+(512*pos*512+512*513/2)/8192
        if policy=='lru':value=clock
        elif policy=='lfu':value=accesses[key]
        elif policy=='gds':value=inflation+cost/(physical(key)/unit)
        elif policy=='heat_cost':value=max(1,heat[key])*cost/(physical(key)/unit)
        else:raise ValueError(policy)
        resident[key]=(value,serial,physical(key));heapq.heappush(queue,(value,serial,key))
    def pop():
        nonlocal used,inflation
        while queue:
            value,version,key=heapq.heappop(queue)
            if key in resident and resident[key][1]==version:
                _,_,size=resident.pop(key);used-=size;inflation=value;return
        raise RuntimeError('budget bookkeeping')
    for index,(length,output,stamp,keys) in enumerate(rows):
        rng=random.Random(seed*1000000+index);bad=set(rng.sample(range(6),2)) if index>=split and rng.random()<frequency else set()
        missing=0;pending=[];full=True;analytical=0.
        for pos,key in enumerate(keys):
            if key not in placements:
                nodes=list(range(6));random.Random(int.from_bytes(key,'little')+seed).shuffle(nodes);placements[key]=nodes
            nodes=placements[key];available=0
            if key in resident:
                if protection=='rs64':available=4 if 6-len(bad)>=4 else sum(n not in bad for n in nodes[:4])
                elif protection=='replica3':available=sum(any(nodes[(i+j)%6] not in bad for j in range(3)) for i in range(4))
                elif protection=='hot_full' and heat[key]>=2:available=sum(any(nodes[(i+j)%6] not in bad for j in range(2)) for i in range(4))
                elif protection=='hot' and heat[key]>=2:available=sum(any(nodes[(i+j)%6] not in bad for j in range(2 if i<2 else 1)) for i in range(4))
                else:available=sum(n not in bad for n in nodes[:4])
                push(key,pos)
            else:pending.append((key,pos))
            lost=4-available;missing+=lost*128;full &= not lost
            analytical+=lost/4*(512+(512*pos*512+512*513/2)/8192)
        # Every request reads the resident snapshot first. Immediate serial fill
        # is deliberate accounting, not actual request-completion scheduling.
        for key,pos in pending:
            size=physical(key)
            if size<=budget:
                while used+size>budget:pop();totals['evictions']+=int(index>=split)
                used+=size;push(key,pos)
                if index>=split:totals['write_bytes']+=int(size);totals['maintenance_source_bytes']+=unit if protection=='rs64' else 0
        if index>=split:
            totals.update(offered=1,input_tokens=length,output_tokens=output,cacheable_tokens=len(keys)*512,
                missing_cacheable_tokens=missing,uncacheable_tail=length%512,complete_cacheable_prefix_hits=int(full and bool(keys)),
                analytic_recompute_work_proxy=analytical,affected=int(bool(bad)))
        if len(queue)>max(4096,4*len(resident)):
            queue=[(v,version,k) for k,(v,version,_) in resident.items()];heapq.heapify(queue)
    return dict(totals,resident_bytes=used,resident_blocks=len(resident))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--protections',nargs='+',choices=['direct','hot','hot_full','replica3','rs64'],default=['direct','hot_full','replica3','rs64']);p.add_argument('--gib',type=float,nargs='+',default=[4,16,64]);p.add_argument('--seeds',type=int,nargs='+',default=[417,613,829]);p.add_argument('--frequency',type=float,nargs='+',default=[0,.01,.1]);p.add_argument('--kv-bytes',type=int,default=114688);a=p.parse_args();start=time.perf_counter()
    with a.output.open('x') as f:
        def emit(**r):f.write(json.dumps(r)+'\n');f.flush()
        emit(type='protocol',scope='CPU byte accounting; analytic work proxy, NOT GPU latency/Goodput',kv_bytes=a.kv_bytes,missing_fields=['session_id','session_end','observed_failure_rate'],fill='instant arrival-order; no timing simulation',cost_proxy='512 + causal pairs/8192 per full block')
        for path in a.trace:
            rows,digest=load(path);heat=collections.Counter(k for *_,keys in rows[:len(rows)//5] for k in keys)
            emit(type='trace',name=path.name,sha256=digest,requests=len(rows),keys='full chained hashes')
            for seed in a.seeds:
                for gib in a.gib:
                    for frequency in a.frequency:
                        for protection in a.protections:
                            for policy in ('lru','lfu','gds','heat_cost'):
                                t=time.perf_counter();r=simulate(rows,int(gib*2**30),a.kv_bytes,policy,protection,seed,frequency,heat)
                                emit(type='policy',trace=path.name,seed=seed,gib=gib,frequency=frequency,protection=protection,policy=policy,cpu_wall_s=time.perf_counter()-t,**r)
        emit(type='end',wall_s=time.perf_counter()-start)
