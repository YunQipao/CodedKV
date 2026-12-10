"""Capacity curves and stack reuse distances for the inherited prefix object key."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from scripts.phase3b_capacity import trial,POLICIES
from src.coding.isal import Codec
p=argparse.ArgumentParser()
p.add_argument("--trace",type=Path,required=True);p.add_argument("--library",type=Path,required=True)
p.add_argument("--output",type=Path,required=True);p.add_argument("--commit",required=True)
a=p.parse_args()
raw=a.trace.read_bytes()
sequence=[tuple(r["hash_ids"][:4]) for r in map(json.loads,raw.splitlines()) if len(r["hash_ids"])>=4]
training,offers=sequence[:1200],sequence[1200:3600]
counts=Counter(training);hot={k for k,n in counts.items() if n>=2}
stack=[];distances=[]
for key in offers:
    if key in stack:
        index=stack.index(key);distances.append(index);stack.pop(index)
    stack.insert(0,key)
codec=Codec(a.library,6,4)
with a.output.open("x") as f:
    def emit(**r):f.write(json.dumps(r)+"\n");f.flush()
    emit(type="meta",commit=a.commit,trace_sha256=hashlib.sha256(raw).hexdigest(),offered=len(offers),
         objects=len(set(offers)),reused=len(distances),reuse_distances=distances,
         top10_share=sum(v for _,v in Counter(offers).most_common(10))/len(offers))
    for budget in (.25,.5,1,2,4,8):
        for seed in (417,613,829):
            faults=frozenset(random.Random(seed).sample(range(6),2))
            for method in POLICIES:
                emit(type="trial",mib=budget,seed=seed,method=method,
                     **trial(codec,offers,faults,method,seed,hot,int(budget*2**20),4096))
    emit(type="end")
