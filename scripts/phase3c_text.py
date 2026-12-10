"""New document-group diagnostic; never modifies the sealed Phase 3B gate."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,PreTrainedTokenizerFast
from scripts.phase25_drift import tensor_snapshot,prefill,comparison
from scripts.phase3a_replay_bench import aligned_decode
from scripts.phase3b_mechanism import kv_delta
from scripts.phase3c_probe import geometry
from src.kv_cache.batch_replay import prepare,run_prepared
from src.kv_cache.replay import CacheIdentity

@torch.inference_mode()
def run(a,emit):
    started=time.perf_counter();torch.set_num_threads(2)
    excluded=set()
    for path in a.history.rglob('*.jsonl'):
        if 'quality' not in str(path):continue
        try:
            for line in path.read_text().splitlines():
                row=json.loads(line)
                for key in ('document','document_group','_id','sample_id'):
                    if isinstance(row.get(key),str):excluded.add(row[key])
        except (UnicodeError,json.JSONDecodeError):continue
    documents={}
    for line in a.source.read_text().splitlines():
        row=json.loads(line);key=hashlib.sha256(row['context'].encode()).hexdigest()
        if key not in excluded and row.get('_id') not in excluded:documents[key]=row
    keys=sorted(documents,key=lambda k:hashlib.sha256(('phase3c-newdev-892:'+k).encode()).hexdigest())[:2]
    emit(type='protocol',source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
         documents=keys,excluded_keys=len(excluded),selection='new development diagnostic; no threshold tuning',
         context=4096,decode=16,controls=['width16','width32','first8','last8'],commit=a.commit)
    revision,_=tensor_snapshot(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,dtype=torch.bfloat16,
                                             attn_implementation='sdpa').eval().cuda()
    tokenizer=(AutoTokenizer.from_pretrained(a.model,local_files_only=True) if a.tokenizer_impl=='auto' else
               PreTrainedTokenizerFast(tokenizer_file=str(a.model/'tokenizer.json')))
    emit(type='meta',model=a.model.name,revision=revision,torch=torch.__version__,
         cuda=torch.version.cuda,device=torch.cuda.get_device_name(),tokenizer_impl=a.tokenizer_impl)
    for key in keys:
        text=documents[key]['context']
        ids=tokenizer(text,return_tensors='pt',truncation=True,max_length=4096).input_ids.cuda()
        n=ids.shape[1]-1
        if n<128:raise ValueError('document unexpectedly short')
        source=prefill(model,ids[:,:-1]);ident=CacheIdentity.of(revision,ids[:,:-1],model.dtype)
        expected,logits=aligned_decode(model,ids,source,16)
        chunk=prefill(model,ids[:,:-1],chunk=256)
        emit(type='text_chunk',document=key,context=n+1,
             worst=max(kv_delta(source,chunk,list(range(n))),key=lambda d:d['relative_l2']))
        del chunk
        for hole,selected in [('single',list(range(n//2,n//2+16))),
                              ('two',list(range(n//4,n//4+8))+list(range(n*3//4,n*3//4+8)))]:
            for control,layers in [('width16',[]),('width32',[]),('first8',list(range(8))),
                                    ('last8',list(range(len(model.model.layers)-8,len(model.model.layers))))]:
                width=16 if control=='width16' else 32
                with geometry(model,16,width,set(layers)):
                    cache,x=prepare(model,[(ids[:,:-1],source,selected,ident)],width)
                    result=run_prepared(model,cache,x)
                free,_=aligned_decode(model,ids,result,16)
                _,forced=aligned_decode(model,ids,result,16,history=expected)
                emit(type='text',document=key,hole=hole,control=control,
                     worst=max(kv_delta(source,result,selected),key=lambda d:d['relative_l2']),
                     metrics=comparison(expected,logits,expected,forced,free))
                del result,cache
        del source
    emit(type='end',wall_s=time.perf_counter()-started,allocated=torch.cuda.max_memory_allocated(),
         reserved=torch.cuda.max_memory_reserved())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','source','history','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--commit',required=True);p.add_argument('--tokenizer-impl',choices=['auto','native-json'],default='auto');a=p.parse_args()
    with a.output.open('x') as f:
        def emit(**r):f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
        run(a,emit)
