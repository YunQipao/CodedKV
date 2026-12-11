"""Same-selected-token, dual-reference and offline trajectory-mixing diagnosis."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,PreTrainedTokenizerFast
from scripts.phase25_drift import prefill,tensor_snapshot,comparison
from scripts.phase3a_replay_bench import aligned_decode
from scripts.phase3b_paged import packed_trial
from src.kv_cache.replay import CacheIdentity
from src.kv_cache.batch_replay import prepare,run_prepared
from src.kv_cache.phase3b_paged import PagePool

def difference(ref,value,selected):
    layers=[];sq=den=0.;absolute=0.
    for i,(a,b) in enumerate(zip(ref,value,strict=True)):
        for name,x,y in zip(('K','V'),a,b,strict=True):
            x=x[...,selected,:].float();y=y[...,selected,:].float();e=y-x
            n=x.square().sum().item();s=e.square().sum().item();sq+=s;den+=n
            maximum=e.abs().max().item();absolute=max(absolute,maximum)
            per=e.square().sum((0,1,3)).sqrt()/x.square().sum((0,1,3)).sqrt().clamp_min(1e-12)
            layers.append(dict(layer=i,component=name,relative_l2=(s/max(n,1e-24))**.5,max_abs=maximum,
                               per_token_relative_l2=(per.cpu().tolist() if len(selected)<=64 else None),
                               per_token_quantiles=torch.quantile(per,torch.tensor([0.,.5,.95,1.],device=per.device)).cpu().tolist()))
    return dict(pooled_l2=(sq/max(den,1e-24))**.5,max_layer_l2=max(r['relative_l2'] for r in layers),max_abs=absolute,layers=layers)

def splice(base,patch,selected):
    result=tuple(tuple(t.clone() for t in pair) for pair in base)
    for pair,other in zip(result,patch,strict=True):
        for x,y in zip(pair,other,strict=True):x[...,selected,:]=y[...,selected,:]
    return result

def recover(model,ids,source,selected,identity,width=16):
    cache,x=prepare(model,[(ids,source,selected,identity)],width)
    return run_prepared(model,cache,x)

def new_documents(a):
    excluded=set()
    for p in a.history.rglob('*.jsonl'):
        if not any(t in str(p) for t in ('quality','phase3c-runs/text','family')):continue
        try:
            for line in p.read_text().splitlines():
                row=json.loads(line)
                for name in ('document','document_group','_id','sample_id'):
                    if isinstance(row.get(name),str):excluded.add(row[name])
                excluded.update(row.get('documents',[]) if isinstance(row.get('documents'),list) else [])
        except (ValueError,UnicodeError):continue
    docs={}
    for line in a.source.read_text().splitlines():
        row=json.loads(line);key=hashlib.sha256(row['context'].encode()).hexdigest()
        if key not in excluded and row['_id'] not in excluded:docs[key]=row
    ordered=sorted(docs,key=lambda k:hashlib.sha256(('phase3d-dev-621:'+k).encode()).hexdigest())
    if len(ordered)<a.texts+20:raise ValueError('insufficient unused documents for development and a reserved set')
    return [(k,docs[k]['context']) for k in ordered[:a.texts]],ordered[a.texts:a.texts+20],len(excluded)

@torch.inference_mode()
def run(a,emit):
    started=time.perf_counter();torch.set_num_threads(2)
    documents,sealed,excluded=new_documents(a)
    emit(type='protocol',commit=a.commit,dev_documents=[k for k,_ in documents],reserved_documents=sealed,
         source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),excluded=excluded,
         random_seeds=[6144,20120,20123,20124],decode=a.decode,teacher_history='Full Hit A free-greedy history, shared by both references',
         scope='offline interventions; no reference tensors available to an online method; no EC input')
    revision,_=tensor_snapshot(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
                                             attn_implementation='sdpa').eval().cuda()
    tokenizer=(AutoTokenizer.from_pretrained(a.model,local_files_only=True) if a.tokenizer_impl=='auto' else
               PreTrainedTokenizerFast(tokenizer_file=str(a.model/'tokenizer.json')))
    emit(type='meta',model=a.model.name,revision=revision,torch=torch.__version__,cuda=torch.version.cuda,
         dtype=str(model.dtype),device=torch.cuda.get_device_name(),tokenizer_impl=a.tokenizer_impl)
    cases=[('random-'+str(seed),torch.randint(100,32000,(1,2048),generator=torch.Generator().manual_seed(seed)).cuda()) for seed in (6144,20120,20123,20124)]
    cases += [(key,tokenizer(text,return_tensors='pt',max_length=4096,truncation=True).input_ids.cuda()) for key,text in documents]
    for label,ids in cases:
        if a.only_case and label not in a.only_case:continue
        tokens=ids[:,:-1];length=tokens.shape[1]
        start=1024 if label=='random-6144' and length==2047 else length//2
        selected=list(range(start,start+16))
        ident=CacheIdentity.of(revision,tokens,model.dtype)
        A=prefill(model,tokens);B=prefill(model,tokens,chunk=256)
        S=recover(model,tokens,A,selected,ident)
        history,logA=aligned_decode(model,ids,A,a.decode)
        freeS,_=aligned_decode(model,ids,S,a.decode);_,logS=aligned_decode(model,ids,S,a.decode,history=history)
        references=[('full',A,history,logA),('singleton',S,freeS,logS)]
        def record(method,value,kind='paired'):
            free,_=aligned_decode(model,ids,value,a.decode)
            _,logits=aligned_decode(model,ids,value,a.decode,history=history)
            refs={}
            for name,cache,freeref,logref in references:
                refs[name]=dict(kv=difference(cache,value,selected),logits=comparison(history,logref,freeref,logits,free))
            retained=None
            if method in ('singleton_A','replay_A_width32','packed_A','AB_static','replay_B_width16','packed_B','BA_static'):
                base=B if method in ('replay_B_width16','packed_B','BA_static') else A
                keep=[i for i in range(length) if i not in selected]
                retained=all(torch.equal(x[...,keep,:],y[...,keep,:]) for a,b in zip(base,value) for x,y in zip(a,b))
                if not retained:raise RuntimeError('retained cache state changed outside the authorized holes')
            emit(type=kind,case=label,context=length+1,selected=selected,method=method,references=refs,retained_exact=retained)
        for method,value in [('AA_full',A),('BB_chunk256',B),('singleton_A',S),
                             ('full_repeat',prefill(model,tokens)),
                             ('chunk16',prefill(model,tokens,chunk=16)),('chunk32',prefill(model,tokens,chunk=32)),
                             ('replay_A_width32',recover(model,tokens,A,selected,ident,32)),
                             ('replay_B_width16',recover(model,tokens,B,selected,ident)),
                             ('AB_static',splice(A,B,selected)),('BA_static',splice(B,A,selected))]:
            record(method,value)
        if model.config.model_type=='qwen3':
            requests=[(tokens,source,selected,ident) for source in (A,B)]
            pool=PagePool(model,requests,spare_pages=4)
            result={}
            def capture(tables):
                for i in range(2):result[i]=pool.materialize(i,tables[i])
                return {}
            packed_trial(model,pool,[(i,selected,ident) for i in range(2)],'fa2_paged',capture)
            record('packed_A',result[0]);record('packed_B',result[1]);del pool,result
        if label in ('random-6144',documents[0][0]):
            for region,positions in [('hole_only',selected),('future',list(range(selected[-1]+1,length))),
                                     ('causal_past',[i for i in range(selected[-1]+1) if i not in selected])]:
                for scale in ((1.,) if region!='causal_past' else (.5,1.)):
                    modified=tuple(tuple(t.clone() for t in pair) for pair in A)
                    for pair,base,other in zip(modified,A,B,strict=True):
                        for dest,x,y in zip(pair,base,other,strict=True):
                            dest[...,positions,:]=(x[...,positions,:].float()+scale*(y[...,positions,:].float()-x[...,positions,:].float())).to(x.dtype)
                    recovered=recover(model,tokens,modified,selected,ident)
                    delta=difference(S,recovered,selected)
                    emit(type='intervention',case=label,region=region,scale=scale,selected=selected,
                         input_change=difference(A,modified,positions),recovered_vs_singleton=delta,
                         unchanged_expected=region in ('hole_only','future'))
                    if region in ('hole_only','future') and delta['max_abs']!=0:
                        raise RuntimeError('a poisoned or future-only intervention illegally changed recovered KV')
                    del modified,recovered
        del A,B,S,references,history,logA,logS
    emit(type='end',wall_s=time.perf_counter()-started,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','output','source','history'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--commit',required=True);p.add_argument('--decode',type=int,default=8);p.add_argument('--texts',type=int,default=4)
    p.add_argument('--only-case',nargs='+');p.add_argument('--tokenizer-impl',choices=['auto','native-json'],default='auto');a=p.parse_args()
    with a.output.open('x') as f:
        def emit(**row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        run(a,emit)
