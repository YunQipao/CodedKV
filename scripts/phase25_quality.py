"""Held-out long QA, retrieval, and multi-turn summarization with matched histories."""
import argparse
import json
from pathlib import Path
import resource
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.check_longbench import cases, normalized, score
from scripts.phase25_drift import comparison, rel_error, tensor_snapshot
from scripts.run_model import file_sha
from src.kv_cache.replay import CacheIdentity, cache_pairs, dynamic_cache, replay


def rouge_l(prediction, answer):
    predicted, target = normalized(prediction), normalized(answer)
    if not predicted or not target:
        return 0.
    previous = [0]*(len(target)+1)
    for x in predicted:
        current=[0]
        for j,y in enumerate(target,1):
            current.append(previous[j-1]+1 if x==y else max(previous[j],current[j-1]))
        previous=current
    return 2*previous[-1]/(len(predicted)+len(target))


def generate(model, query, pairs, maximum, eos, forced=None):
    output, logits = [], []
    cache = dynamic_cache(pairs) if pairs is not None else None
    for step in range(maximum if forced is None else len(forced)):
        answer=model(input_ids=query,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=answer.past_key_values
        values=answer.logits[0,-1,:].float()
        current=values.argmax().item()
        output.append(current)
        logits.append(values.cpu())
        if forced is None and current in eos:
            break
        query=torch.tensor([[current if forced is None else forced[step]]],device=query.device)
    return output,torch.stack(logits)


@torch.inference_mode()
def run(args):
    start=time.perf_counter()
    torch.set_num_threads(2)
    manifest,_=tensor_snapshot(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    templates=json.loads(args.templates.read_text())
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos or [])
    with args.output.open("x") as result:
        def emit(**row):
            result.write(json.dumps(row,allow_nan=False)+"\n")
            result.flush()
        emit(type="metadata",model=args.model.name,manifest=manifest,commit=args.commit,seed=args.seed,
             inputs={path.name:file_sha(path) for path in args.dataset},template=file_sha(args.templates),
             tokens=args.tokens,context=args.context)
        for dataset in args.dataset:
            task=dataset.stem
            for _,document,row in cases(dataset,args.samples,args.seed):
                text=templates[task].format(**row)
                tokens=tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=True,
                    add_generation_prompt=True,enable_thinking=False)
                raw_tokens=len(tokens)
                if len(tokens)>args.context:
                    half=args.context//2
                    tokens=tokens[:half]+tokens[-(args.context-half):]
                ids=torch.tensor([tokens],device="cuda")
                prefix=ids[:,:-1]
                identity=CacheIdentity.of(manifest,prefix,model.dtype)
                first=ids.shape[-1]//2
                selected=list(range(first,min(first+16,prefix.shape[-1])))
                original=cache_pairs(model.model(input_ids=prefix,use_cache=True).past_key_values)
                repaired=replay(model,prefix,original,selected,identity,identity)
                trace=[rel_error(a[...,selected,:],b[...,selected,:])
                       for before,after in zip(original,repaired) for a,b in zip(before,after)]
                reference,aligned=generate(model,ids,None,args.tokens,eos)
                matched,_=generate(model,ids[:,-1:],original,args.tokens,eos)
                _,matched_aligned=generate(model,ids[:,-1:],original,args.tokens,eos,forced=reference)
                for method,pairs in (("no_cache",None),("full_hit",original),("query_hole",repaired)):
                    if pairs is None:
                        free,forced=reference,aligned
                    elif method=="full_hit":
                        free,forced=matched,matched_aligned
                    else:
                        free,_=generate(model,ids[:,-1:],pairs,args.tokens,eos)
                        _,forced=generate(model,ids[:,-1:],pairs,args.tokens,eos,forced=reference)
                    cmp_full=comparison(reference,aligned,reference,forced,free)
                    cmp_matched=comparison(reference,matched_aligned,matched,forced,free)
                    response=tokenizer.decode(free,skip_special_tokens=True).strip().splitlines()
                    prediction=response[0] if response else ""
                    evaluator=rouge_l if task in {"samsum","qmsum"} else lambda a,b:score(task,a,b)
                    points=max(evaluator(prediction,answer) for answer in row["answers"])
                    emit(type="sample",dataset=task,document=document,record_id=row["_id"],method=method,
                         context=len(tokens),original_context=raw_tokens,score=points,
                         complete_matches=reference==free,complete_matches_matched=matched==free,
                         first_fork=cmp_full["first_free_fork"],first_fork_matched=cmp_matched["first_free_fork"],
                         teacher_agreement=cmp_full["forced_agreement"],teacher_matched=cmp_matched["forced_agreement"],
                         kl=cmp_full["kl"],kl_matched=cmp_matched["kl"],delta_nll=cmp_full["delta_nll"],
                         delta_nll_matched=cmp_matched["delta_nll"],
                         kv_key_value_l2=trace if method=="query_hole" else None)
        emit(type="end",wall_seconds=time.perf_counter()-start,
             allocated_peak=torch.cuda.max_memory_allocated(),
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--dataset",type=Path,action="append",required=True)
    p.add_argument("--templates",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--samples",type=int,default=12)
    p.add_argument("--seed",type=int,default=4096)
    p.add_argument("--context",type=int,default=4096)
    p.add_argument("--tokens",type=int,default=16)
    run(p.parse_args())
