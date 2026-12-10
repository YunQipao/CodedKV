"""Paired sealed quality gate using the same model and evaluation paths as Phase 3A."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import time

from scripts.phase3a_quality_dev import evaluate, history_sets, read_rows, sha256, task_score
from scripts.phase3b_quality_split import group_records


def select(args):
    excluded_groups, excluded_records, history=history_sets(args.history)
    first,end=(20,60) if args.split=="test" else (0,20)
    cases=[]
    plan={}
    for task,path in (("qasper",args.qasper),("passage_retrieval_en",args.passage)):
        representatives={}
        found=set()
        for row in read_rows(path):
            key=hashlib.sha256(row["context"].encode()).hexdigest()
            if row["_id"] in excluded_records[task]:
                found.add(row["_id"])
                excluded_groups[task].add(key)
            old=representatives.get(key)
            if old is None or row["_id"]<old["_id"]:
                representatives[key]=row
        if found!=excluded_records[task]:
            raise ValueError(f"historical IDs absent in {task}")
        keys=sorted(representatives.keys()-excluded_groups[task],key=lambda key:(
            hashlib.sha256(f"phase3a-quality-417:{task}:{key}".encode()).digest(),key))
        if len(keys)<60:
            raise ValueError(f"insufficient eligible groups in {task}")
        cases.extend((task,key,representatives[key]) for key in keys[first:end])
        plan[task]=dict(source_sha256=sha256(path),eligible=len(keys),selected=end-first)
    source=args.news_source.read_text().rstrip("\n").split("\n")
    target=args.news_target.read_text().rstrip("\n").split("\n")
    ordered,_,invalid=group_records(source,target)
    if len(ordered)<60:
        raise ValueError("insufficient news article groups")
    for _,group,idx,_ in ordered[first:end]:
        cases.append(("multi_news",group,{"_id":str(idx),"context":source[idx],"answers":[target[idx]]}))
    plan["multi_news"]=dict(source_sha256=sha256(args.news_source),target_sha256=sha256(args.news_target),
                            eligible=len(ordered),invalid_rows=invalid,selected=end-first)
    if args.task:
        cases = [row for row in cases if row[0] in args.task]
        plan = {name: data for name,data in plan.items() if name in args.task}
    return cases,plan,history


def score(task,prediction,answers,rouge):
    return task_score("qmsum" if task=="multi_news" else task,prediction,answers,rouge)


def paired_ci(values,seed=417,resamples=10000):
    rng=random.Random(seed)
    estimates=sorted(mean(rng.choices(values,k=len(values))) for _ in range(resamples))
    return estimates[int(.025*resamples)],estimates[int(.975*resamples)-1]


def analyze(records,plans,split):
    results=[]
    for task,details in plans.items():
        methods={}
        for row in records:
            if row["dataset"]==task and row["type"]=="sample" and row["status"]=="ok":
                methods.setdefault(row["method"],{})[row["document"]]=row["score"]
        replay=methods.get("query_hole",{})
        for reference in ("matched_full_hit","full_prefill"):
            control=methods.get(reference,{})
            groups=sorted(replay.keys()&control.keys())
            deltas=[replay[g]-control[g] for g in groups]
            ci=paired_ci(deltas) if deltas else None
            results.append(dict(task=task,reference=reference,n=len(groups),planned=details["selected"],
                                mean_delta=mean(deltas) if deltas else None,ci95=ci,
                                noninferiority_pass=bool(split=="test" and len(groups)==40 and ci and ci[0]>=-.02)))
    return results


def completed_groups(path,plans,split,manifest,backend):
    """Reuse only complete four-arm groups from the same sealed run identity."""
    data=path.read_bytes()
    prior=[]
    lines=data.splitlines()
    for index,line in enumerate(lines):
        try:
            prior.append(json.loads(line))
        except json.JSONDecodeError:
            if index+1!=len(lines) or data.endswith(b"\n"):
                raise
    if not prior or prior[0]["split"]!=split or prior[0]["plans"]!=plans:
        raise ValueError("resume selection differs from the current sealed protocol")
    runtime=next(row for row in prior if row["type"]=="runtime")
    if runtime["manifest"]!=manifest or runtime["replay_backend"]!=backend:
        raise ValueError("resume model or replay backend changed")
    grouped={}
    for row in prior:
        if row["type"]=="sample" and row["status"]=="ok":
            grouped.setdefault((row["dataset"],row["document"]),{})[row["method"]]=row
    expected={"full_prefill","matched_full_hit","chunked_prefill_256","query_hole"}
    return {key:tuple(samples.values()) for key,samples in grouped.items() if set(samples)==expected}


def recover_paged(model, prefix, original, positions, expected, actual):
    from src.kv_cache.phase3b_paged import PagePool, ReplayBatch, forward_packed

    if expected != actual:
        raise ValueError("page revision mismatch")
    pool=PagePool(model,[(prefix,original,positions,actual)],spare_pages=2)
    work=[(0,positions,actual)]
    with pool.borrow(work) as (tables,_):
        forward_packed(model,pool,ReplayBatch(pool,work,tables),"fa2_paged")
        return pool.materialize(0,tables[0])


def run(args,emit):
    cases,plans,history=select(args)
    emit(type="selection",split=args.split,plans=plans,history=history,commit=args.commit,
         templates_sha256=sha256(args.templates),threshold=-.02,bootstrap_draws=10000,bootstrap_seed=417)
    if args.plan_only:
        return 0
    import torch
    from rouge import Rouge
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.phase25_drift import tensor_snapshot

    started=time.perf_counter()
    torch.set_num_threads(2)
    device=torch.device("cuda")
    revision,_=tensor_snapshot(args.model)
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,
        attn_implementation="sdpa",local_files_only=True).eval().to(device)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    templates=json.loads(args.templates.read_text())
    if not all(task in templates for task in plans):
        raise ValueError("pinned LongBench templates must cover each task")
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos or [])
    emit(type="runtime",manifest=revision,model=args.model.name,gpu=torch.cuda.get_device_name(),
         replay_backend=args.backend,
         torch=torch.__version__,cuda=torch.version.cuda)
    records=[]
    def capture(**row):
        records.append(row)
        emit(**row)
    if args.resume:
        finished=completed_groups(args.resume,plans,args.split,revision,args.backend)
        case_ids={(task,group) for task,group,_ in cases}
        if not set(finished).issubset(case_ids):
            raise ValueError("resume contains unknown evaluation groups")
        emit(type="resume",source_sha256=sha256(args.resume),reused_groups=len(finished))
        for samples in finished.values():
            for row in samples:
                capture(**row)
        cases=[r for r in cases if (r[0],r[1]) not in finished]
    with torch.inference_mode():
        failed=evaluate(model,tokenizer,templates,revision,device,eos,Rouge(),cases,capture,
                        split=args.split,scorer=score,
                        recover=recover_paged if args.backend=="fa2_paged" else None)
    emit(type="end",split=args.split,failed=failed,measures=analyze(records,plans,args.split),
         peak_allocated=torch.cuda.max_memory_allocated(),wall_s=time.perf_counter()-started)
    return int(failed>0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("qasper","passage","news-source","news-target","templates","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--history",required=True,type=Path,action="append")
    p.add_argument("--model",type=Path)
    p.add_argument("--task",choices=("qasper","passage_retrieval_en","multi_news"),action="append")
    p.add_argument("--backend",choices=("dense","fa2_paged"),default="dense")
    p.add_argument("--commit",required=True)
    p.add_argument("--split",choices=("development","test"),required=True)
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--resume",type=Path)
    args=p.parse_args()
    if not args.plan_only and not args.model:
        p.error("a pinned model is required for scoring")
    with args.output.open("x") as file:
        def emit(**row):
            file.write(json.dumps(row,allow_nan=False)+"\n")
            file.flush()
        raise SystemExit(run(args,emit))
