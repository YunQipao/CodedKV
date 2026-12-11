"""Trace-order byte-budget screening; no network/GPU latency or production failure claim.

All complete 512-token prefix blocks are modeled. Shared identity is the complete
hash chain, not its first four entries. Each block has four 128-token data pieces.
Transient node unavailability affects only a request's read; intact resident data
return afterwards. Persistent data loss and refill-time queueing are not simulated.
"""
import argparse,hashlib,json,random,time
from pathlib import Path
from collections import Counter,OrderedDict

POPCOUNT=[bin(i).count("1") for i in range(16)]

def load(path):
    rows=[];lengths={};identities={}
    raw=path.read_bytes()
    for n,line in enumerate(raw.splitlines()):
        row=json.loads(line);full=row['input_length']//512
        if len(row['hash_ids'])<full:raise ValueError('trace lacks hashes for complete input blocks')
        previous=b'';keys=[]
        for index,value in enumerate(row['hash_ids'][:full]):
            previous=hashlib.blake2b(previous+str(value).encode()+b'/',digest_size=16).digest()
            keys.append(previous)
        rows.append((row['input_length'],row['output_length'],row['timestamp'],keys))
    return rows,hashlib.sha256(raw).hexdigest()

def run(rows,budget,kvbytes,method,seed,frequency,hot,placement):
    lru=OrderedDict();used=0;units=kvbytes*128
    split=len(rows)//5
    totals=Counter({k:0 for k in ('offered','input_tokens','output_tokens','cached_tokens',
        'selective_recompute_tokens_proxy','prefix_only_recompute_tokens_proxy','complete_cacheable_prefix_hits',
        'affected_by_node_unavailability','uncacheable_tail_tokens','resident_block_lookups','read_unavailable_pieces',
        'evicted_or_never_admitted_pieces','block_evictions','write_admitted_bytes','encoded_original_bytes','parity_recovered_128_token_pieces')})
    for index,(length,output,timestamp,keys) in enumerate(rows):
        rng=random.Random(991+index+seed)
        unavailable=(sum(1<<i for i in rng.sample(range(6),2)) if rng.random()<frequency else 0) if index>=split else 0
        cached=0;prefix=0;prefix_open=True;full_hits=bool(keys);pending=[]
        for key in keys:
            copies=3 if method=='replica3' else 2 if method=='hot_replica' and key in hot else 1
            cost_units=6 if method=='rs64' else 4*copies
            available=0;resident=key in lru
            if resident:
                lru.move_to_end(key)
                places=placement[key]
                if method=='rs64':
                    surviving=[i for i,node in enumerate(places[:6]) if not (unavailable>>node)&1]
                    if len(surviving)>=4:
                        available=15
                        if index>=split:totals['parity_recovered_128_token_pieces']+=sum(i not in surviving for i in range(4))
                    else:available=sum(1<<i for i in surviving if i<4)
                else:
                    for piece in range(4):
                        nodes=places[piece:piece+copies]
                        if any(not (unavailable>>node)&1 for node in nodes):available|=1<<piece
                if index>=split:
                    totals['resident_block_lookups']+=1
                    totals['read_unavailable_pieces']+=4-POPCOUNT[available]
            elif index>=split:totals['evicted_or_never_admitted_pieces']+=4
            cached+=POPCOUNT[available]*128
            full_hits &= available==15
            if prefix_open:
                for piece in range(4):
                    if (available>>piece)&1:prefix+=128
                    else:prefix_open=False;break
            if not resident:pending.append((key,cost_units*units))
        # Read the complete resident snapshot before any completion-time fill.
        for key,cost in pending:
            if cost<=budget:
                while used+cost>budget:
                    _,old=lru.popitem(last=False);used-=old
                    if index>=split:totals['block_evictions']+=1
                lru[key]=cost;used+=cost
                if index>=split:
                    totals['write_admitted_bytes']+=cost
                    if method=='rs64':totals['encoded_original_bytes']+=4*units
        if index>=split:
            totals['offered']+=1;totals['input_tokens']+=length;totals['output_tokens']+=output
            totals['cached_tokens']+=cached
            totals['selective_recompute_tokens_proxy']+=length-cached
            totals['prefix_only_recompute_tokens_proxy']+=length-prefix
            totals['complete_cacheable_prefix_hits']+=int(full_hits)
            totals['affected_by_node_unavailability']+=int(bool(unavailable))
            totals['uncacheable_tail_tokens']+=length%512
    return dict(**totals,resident_bytes=used,resident_blocks=len(lru),budget_bytes=budget,
                model_kv_bytes_per_token=kvbytes,policy=method,seed=seed,unavailability_frequency=frequency)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--commit',required=True)
    p.add_argument('--gib',type=float,nargs='+',default=[1,4,16,64]);p.add_argument('--seeds',type=int,nargs='+',default=[417,613,829])
    p.add_argument('--frequency',type=float,nargs='+',default=[0,.01,.1,1]);p.add_argument('--kv-bytes',type=int,default=114688)
    a=p.parse_args();started=time.perf_counter()
    with a.output.open('x') as f:
        def emit(**r):f.write(json.dumps(r)+'\n');f.flush()
        emit(type='protocol',commit=a.commit,kv_bytes_per_token=a.kv_bytes,
             storage='byte accounting only; known-availability legal lower bound; no latency',
             fill='serial arrival-order immediate fill; not a timed serving model',
             unavailable='two-node read unavailability, healed before fill; not persistent loss',
             block_tokens=512,systematic_piece_tokens=128,heldout='first fifth heat calibration; chronological remainder')
        for path in a.trace:
            rows,digest=load(path);counts=Counter(k for *_,keys in rows[:len(rows)//5] for k in keys);hot={k for k,n in counts.items() if n>=2}
            unique=set(k for *_,keys in rows for k in keys)
            emit(type='trace',name=path.name,sha256=digest,requests=len(rows),unique_blocks=len(unique),
                 represented_unique_kv_bytes=len(unique)*512*a.kv_bytes,hot_blocks=len(hot),
                 max_input=max(r[0] for r in rows),total_output_tokens=sum(r[1] for r in rows))
            for seed in a.seeds:
                placement={}
                for key in unique:
                    nodes=list(range(6));random.Random(int.from_bytes(key,'little')+seed).shuffle(nodes)
                    placement[key]=nodes+nodes[:2]
                for gib in a.gib:
                    for freq in a.frequency:
                        for method in ('direct','hot_replica','replica3','rs64'):
                            t=time.perf_counter()
                            row=run(rows,int(gib*2**30),a.kv_bytes,method,seed,freq,hot,placement)
                            emit(type='capacity',trace=path.name,gib=gib,cpu_wall_s=time.perf_counter()-t,**row)
        emit(type='end',wall_s=time.perf_counter()-started)
