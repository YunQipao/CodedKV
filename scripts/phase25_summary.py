"""Produce Phase 2.5 result tables and figures from immutable JSONL runs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import re
from statistics import mean, median

from scripts.run_simulator import q


def load(raw, filename):
    path=raw/filename
    if not path.exists():
        return []
    with path.open() as f:
        return list(map(json.loads,f))


def save(path, rows):
    if not rows:
        return
    fields=dict.fromkeys(key for row in rows for key in row)
    with path.open("w",newline="",encoding="utf8") as file:
        writer=csv.DictWriter(file,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def groups(rows, *fields):
    result=defaultdict(list)
    for row in rows:
        result[tuple(row[field] for field in fields)].append(row)
    for key, same in sorted(result.items()):
        yield dict(zip(fields,key)),same


def paired_interval(changes, seed=20261209):
    if len(changes)<3:
        return None,None
    rng=random.Random(seed)
    stats=[median(rng.choices(changes,k=len(changes))) for _ in range(1500)]
    return q(stats,.025),q(stats,.975)


def drift(raw,out):
    checks,layers=[],[]
    for path in sorted(raw.glob("drift-*.jsonl")):
        lines=load(raw,path.name)
        if not lines:
            continue
        meta=lines[0]
        for row in lines:
            if row["type"]=="comparison":
                checks.append(dict(run=path.stem,model=meta["model"],backend=meta["backend"],
                    dtype=meta["dtype"],variant=row["variant"],reference=row["reference"],
                    first_fork=row["first_free_fork"],teacher=row["forced_agreement"],
                    free=row["free_agreement"],logits_exact=row["bitwise_logits"],margin0=row["margin_by_step"][0],
                    eps0=row["eps_by_step"][0],reference_token0=row["reference_free_tokens"][0],
                    observed_token0=row["free_tokens"][0],kl=row["kl"],delta_nll=row["delta_nll"],
                    historical_thresholds_satisfied=row["historical_thresholds_satisfied"]))
            elif row["type"]=="layer":
                layers.append(dict(run=path.stem,**row))
    save(out/"drift.csv",checks)
    save(out/"layers.csv",layers)


def gpu_perf(raw,out):
    rows=load(raw,"gpu.jsonl")
    perf=[r for r in rows if r["type"]=="timing" and not r["warmup"]]
    save(out/"workspace-init.csv",[r for r in rows if r["type"]=="init"])
    save(out/"gpu-profiling.csv",[r for r in rows if r["type"]=="profile"])
    save(out/"gpu-gates.csv",[r for r in rows if r["type"]=="gate"])
    summary=[]
    for desc,samples in groups(perf,"context","case","method","hole_tokens"):
        summary.append(dict(**desc,n=len(samples),ttft_p50=median(r["ttft_ms"] for r in samples),
                            recovery_p50=median(r["recovery_ms"] for r in samples),
                            cleanup_p50=median(r["cleanup_ms"] for r in samples),
                            cake_compute_p50=median(r["compute_prefix_tokens"] for r in samples),
                            median_transferred=median(r["transferred_bytes"] for r in samples)))
    save(out/"gpu.csv",summary)
    deltas=[]
    for desc,samples in groups(perf,"context","case","hole_tokens"):
        methods=defaultdict(dict)
        for row in samples:
            methods[row["method"]][row["repeat"]]=row
        for current,baseline in (("v1","v0"),("cake_v1","cake_v0"),("v1","prefix_only")):
            matched=methods[current].keys() & methods[baseline].keys()
            if not matched:
                continue
            changes=[methods[baseline][i]["ttft_ms"]-methods[current][i]["ttft_ms"] for i in sorted(matched)]
            lo,hi=paired_interval(changes)
            deltas.append(dict(**desc,current=current,baseline=baseline,median_saved_ms=median(changes),
                               percentile_ci95_low=lo,percentile_ci95_high=hi,n=len(changes)))
    save(out/"gpu-paired.csv",deltas)
    return summary


def read_perf(raw,out):
    lines=load(raw,"storage.jsonl")
    info=[r for r in lines if r["type"]=="layout"]
    demands=[r for r in lines if r["type"]=="request" and not r["warmup"]]
    summarize=[]
    for group_key, rows in groups(demands,"partition","case","method"):
        good=[r for r in rows if r["success"]]
        per_trial=defaultdict(list)
        for row in rows:
            per_trial[row["seed"]].append(row)
        elapsed=sum(max(r["offered_ms"]+r["latency_ms"] for r in v)-min(r["offered_ms"] for r in v)
                    for v in per_trial.values())/1000.
        summarize.append(dict(**group_key,n=len(rows),success=len(good),success_rps=len(good)/elapsed,
              successful_p50=q([r["latency_ms"] for r in good],.5),
              successful_p95=q([r["latency_ms"] for r in good],.95) if len(good)>=20 else None,
              successful_p99=q([r["latency_ms"] for r in good],.99) if len(good)>=300 else None,
              all_mean_bytes=mean(sum(t["bytes"] for t in r["transfers"]) for r in rows),
              mean_late_bytes=mean(sum(t["bytes"] for t in r["transfers"] if t["late"]) for r in rows),
              mean_accepted_bytes=mean(sum(t["bytes"] for t in r["transfers"] if t["chosen"]) for r in rows),
              mean_initial=mean(r["initial"] for r in rows),
              before_send_cancel=sum(t["disposition"]=="cancelled_before_send" for r in rows for t in r["transfers"])))
    save(out/"storage.csv",summarize)
    comparisons=[]
    test=[r for r in demands if r["partition"]=="test"]
    for label, rows in groups(test,"case"):
        keyed={(r["method"],r["seed"],r["index"]):r for r in rows}
        trials=sorted({r["seed"] for r in rows})
        p95s,qbytes={},{}
        for current,reference in (("delayed","any_k"),("load_aware","any_k"),("delayed","replica")):
            both=0
            success_diffs=[]
            for trial in trials:
                pairs=[(r,keyed.get((reference,trial,r["index"]))) for r in rows
                       if r["seed"]==trial and r["method"]==current]
                pairs=[(left,right) for left,right in pairs if right is not None]
                if not pairs:
                    continue
                success_diffs.append(mean(float(a["success"])-float(b["success"]) for a,b in pairs))
                qbytes[trial]=mean(sum(t["bytes"] for t in a["transfers"])-sum(t["bytes"] for t in b["transfers"])
                                   for a,b in pairs)
                successful=[(a["latency_ms"],b["latency_ms"]) for a,b in pairs if a["success"] and b["success"]]
                both+=len(successful)
                if len(successful)>=20:
                    p95s[trial]=q([a for a,_ in successful],.95)-q([b for _,b in successful],.95)
            if not success_diffs:
                continue
            latency=list(p95s.values())
            byte_diff=list(qbytes.values())
            interval=paired_interval(latency)
            b_interval=paired_interval(byte_diff)
            comparisons.append(dict(**label,method=current,reference=reference,layout_trials=len(trials),
                both_success=both,success_share_difference=mean(success_diffs),
                median_p95_difference_ms=median(latency) if latency else None,
                p95_diff_cluster_ci_low=interval[0],p95_diff_cluster_ci_high=interval[1],
                median_bytes_difference=median(byte_diff),
                bytes_diff_cluster_ci_low=b_interval[0],bytes_diff_cluster_ci_high=b_interval[1]))
            p95s.clear()
            qbytes.clear()
    save(out/"storage-paired.csv",comparisons)
    save(out/"storage-layout.csv",[{k:v for k,v in row.items() if k!="placements"} for row in info])
    stats=[]
    for key, rows in groups([r for r in lines if r["type"]=="codec"],"mode","n","k","size","method"):
        info=dict(**key,repetitions=len(rows))
        if "wall_ns" in rows[0]:
            info["total_p50_us"]=median(r["wall_ns"] for r in rows)/1000
        for field in rows[0]["phase_ns"]:
            info[field+"_p50_us"]=median(r["phase_ns"][field] for r in rows)/1000
        stats.append(info)
    save(out/"codec.csv",stats)
    save(out/"connect.csv",[
        dict(**key,n=len(rows)-2,p50_ms=median(r["latency_ms"] for r in rows[2:]))
        for key,rows in groups([r for r in lines if r["type"]=="transport"],"batch","reuse")])
    return summarize


def gpu_queue(r):
    first_offered = r["first_ns"]/1e6-r["ttft_ms"]
    if r["read_ready_ms"] is not None and r["method"]!="cake":
        eligible=first_offered-r["offered_ms"]+r["read_ready_ms"]
    else:
        eligible=first_offered+r["event_loop_ms"]
    return max(0.,r["gpu_started_ns"]/1e6-eligible)


def e2e_perf(raw,out):
    lines=load(raw,"e2e-assembled.jsonl") or load(raw,"e2e.jsonl")
    requests=[r for r in lines if r["type"]=="request" and not r["warmup"]]
    table=[]
    for desc,rows in groups(requests,"partition","case","method"):
        success=[r for r in rows if r["success"]]
        completed=[r for r in rows if r["ttft_ms"] is not None]
        elapsed=max((r["offered_ms"]+(r["end_to_end_ms"] or 0) for r in rows))-min(r["offered_ms"] for r in rows)
        table.append(dict(**desc,n=len(rows),success=len(success),completed=len(completed),
              slo=sum(r["good"] for r in rows),goodput_rps=1000*sum(r["good"] for r in rows)/elapsed,
              completed_p50=q([r["ttft_ms"] for r in completed],.5),
              completed_p95=q([r["ttft_ms"] for r in completed],.95) if len(completed)>=20 else None,
              success_p95=q([r["ttft_ms"] for r in success],.95) if len(success)>=20 else None,
              mean_bytes=mean(r["received_bytes"] for r in rows),
              received_after_decision_mean_bytes=mean(
                  sum(t["bytes"] for t in r["transfers"] if t["late"]) for r in rows),
              read_p50_ms=median(r["read_ms"] for r in rows),
              gpu_queue_p50_ms=median(gpu_queue(r) for r in completed) if completed else None,
              h2d_p50_ms=median(r["h2d_ms"] for r in completed) if completed else None,
              replay_p50_ms=q([r["replay_ms"] for r in completed if r["path"]=="replay"],.5),
              mean_decode_shards=mean(r["decoded_shards"] for r in rows),
              replay_count=sum(r["path"]=="replay" for r in rows),
              fallback_count=sum(r["path"]=="prefix_fallback" for r in rows),
              quality_mismatch=len(completed)-len(success),failed=len(rows)-len(completed)))
    save(out/"e2e.csv",table)
    return table


def text_quality(raw,out):
    samples=[]
    for path in raw.glob("quality-*.jsonl"):
        samples.extend(dict(model=path.stem.split("quality-",1)[1],**row) for row in load(raw,path.name)
                       if row["type"]=="sample")
    save(out/"quality.csv",[dict(**key,n=len(rows),exact_full=sum(r["complete_matches"] for r in rows),
              exact_matched=sum(r["complete_matches_matched"] for r in rows),score=mean(r["score"] for r in rows),
              mean_teacher_top1=mean(r["teacher_agreement"] for r in rows),
              mean_teacher_matched=mean(r["teacher_matched"] for r in rows),
              mean_kl=mean(r["kl"] for r in rows),mean_delta_nll=mean(r["delta_nll"] for r in rows))
              for key,rows in groups(samples,"model","dataset","method")])


def resources(raw,out):
    logs=raw.parent/"logs"
    entries=[]
    for usage in sorted(logs.glob("*.time")):
        wall=re.search(r"^real\s+(?:(\d+)m)?([\d.]+)s",usage.read_text(),re.MULTILINE)
        if not wall:
            continue
        tag=usage.stem
        status=logs/(tag+".exit")
        same=raw/(tag+".jsonl")
        if not same.exists() and tag in ("14-sdpa","14-eager","17-sdpa","17-fp32"):
            same=raw/("drift-"+tag+".jsonl")
        end={}
        if same.exists():
            with same.open() as file:
                for line in file:
                    if '"type": "end"' in line:
                        end=json.loads(line)
        entries.append(dict(run=tag,exit=status.read_text().strip() if status.exists() else "",
                            wall_seconds=60*int(wall[1] or 0)+float(wall[2]),
                            peak_gpu_bytes=end.get("gpu_peak_allocated_bytes",
                                end.get("gpu_peak_allocated",end.get("gpu_allocated_peak",end.get("allocated_peak")))),
                            peak_cpu_rss_kib=end.get("process_peak_rss_kib",
                                end.get("peak_rss_kib",end.get("cpu_rss_peak_kib")))))
    save(out/"run-resources.csv",entries)


def make_plot(output,gpu,storage):
    if not (gpu or storage):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(1,2,figsize=(12.2,4.4))
    for name,color in (("v0","C1"),("v1","C0"),("prefix_only","C2"),("prefill","C3")):
        chosen=[r for r in gpu if r["case"]==0 and r["method"]==name]
        if chosen:
            axes[0].plot([r["context"]/1024 for r in chosen],[r["ttft_p50"] for r in chosen],
                         label=name,marker="o",color=color)
    axes[0].set(xlabel="Context length (Ki tokens)",ylabel="Median TTFT (ms)",
                title="A100 · Qwen3-1.7B · 16-token middle hole")
    if gpu:
        axes[0].set_xticks(sorted({r["context"]/1024 for r in gpu if r["case"]==0}))
        axes[0].legend()
    selected=[r for r in storage if r["partition"]=="test" and r["case"] in ("normal","slow_zipf")
              and r["method"] in ("any_k","delayed","replica","load_aware")]
    names=sorted({r["method"] for r in selected})
    for i,case in enumerate(("normal","slow_zipf")):
        rows={r["method"]:r for r in selected if r["case"]==case}
        if rows:
            axes[1].bar([j+.35*i for j in range(len(names))],
                [rows[name]["all_mean_bytes"]/1024 for name in names],width=.33,label=case.replace("_"," "))
    axes[1].set_xticks([i+.175 for i in range(len(names))],names)
    axes[1].set(title="Held-out persistent TCP runs",ylabel="Received payload (KiB / offered request)")
    if selected:
        axes[1].legend()
    figure.tight_layout()
    figure.savefig(output,dpi=160)
    plt.close(figure)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=Path("results/phase2_5/raw"))
    p.add_argument("--out",type=Path,default=Path("results/phase2_5/processed"))
    p.add_argument("--figure",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    drift(args.raw,args.out)
    perf=gpu_perf(args.raw,args.out)
    storage=read_perf(args.raw,args.out)
    e2e_perf(args.raw,args.out)
    text_quality(args.raw,args.out)
    resources(args.raw,args.out)
    sim=load(args.raw,"sim.jsonl")
    save(args.out/"sim.csv",[r for r in sim if r["type"]=="summary"])
    save(args.out/"sim-ranking.csv",[r for r in sim if r["type"]=="ranking"])
    gpu_sim=load(args.raw,"gpu-sim.jsonl")
    save(args.out/"gpu-sim.csv",[r for r in gpu_sim if r["type"] in ("summary","unsupported")])
    if args.figure:
        args.figure.parent.mkdir(parents=True,exist_ok=True)
        make_plot(args.figure,perf,storage)
