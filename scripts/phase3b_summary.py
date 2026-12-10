"""Auditable aggregates from Phase 3B JSONL runs, with an optional comparison figure."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def percentile(values,p):
    values=sorted(values)
    index=(len(values)-1)*p
    low=int(index)
    return values[low]+(index-low)*(values[min(low+1,len(values)-1)]-values[low])


def bins(rows,keys):
    acc=defaultdict(list)
    for row in rows:
        acc[tuple(row[k] for k in keys)].append(row)
    return acc


def requests(rows):
    return [r for r in rows if r["type"]=="request"]


def mix(rows):
    config=rows[0]
    counts={r["method"]:r["offers"] for r in rows if r["type"]=="trial_end"}
    tests=bins(requests(rows),("method",))
    fixed={(r["seed"],r["index"]):r["output_sha"] for r in tests.get(("fixed_batch",),[])}
    def hits(r):
        return r["ttft_ms"]<=config["ttft_slo_ms"] and r["tpot_ms"]<=config["tpot_slo_ms"]
    result=[]
    for (m,),records in sorted(tests.items()):
        per_seed=bins(records,("seed",))
        flows={x["seed"]:x["elapsed_ms"] for x in rows
               if x["type"]=="trial_end" and x["method"]==m}
        if not all(len(group)==counts[m] for group in per_seed.values()):
            raise ValueError("incomplete trial")
        result.append(dict(method=m,offered=len(records),
                           successful=sum(r["output_tokens"]==config["per_request_output"] for r in records),
                           slo_passing=sum(map(hits,records)),
                           goodput_rps=1000*sum(map(hits,records))/sum(flows.values()),
                           output_tokens_per_s=sum(r["output_tokens"] for r in records)*1000/sum(flows.values()),
                           matches_fixed=sum(r["output_sha"]==fixed.get((r["seed"],r["index"])) for r in records) if fixed else None,
                           classes=[
                               dict(affected=affected,n=len(group),q_before=sum(r["initial_q"] for r in group),
                                    q_issued=sum(r["issued_q"] for r in group),slo_passing=sum(map(hits,group)),
                                    ttft_median_ms=median(r["ttft_ms"] for r in group),
                                    ttft_p95_ms=percentile([r["ttft_ms"] for r in group],.95),
                                    tpot_median_ms=median(r["tpot_ms"] for r in group),
                                    tpot_p95_ms=percentile([r["tpot_ms"] for r in group],.95),
                                    max_itl_of_request_median_ms=median(r["max_itl_ms"] for r in group),
                                    max_itl_of_request_p95_ms=percentile([r["max_itl_ms"] for r in group],.95))
                               for (affected,),group in sorted(bins(records,("affected",)).items())]))
    return result


def normal_pairs(zero_path,mixed_path):
    z_rows=[json.loads(l) for l in zero_path.read_bytes().splitlines()]
    completed_seeds={r["seed"] for r in z_rows if r["type"]=="trial_end"}
    zero=requests(z_rows)
    mixed=requests([json.loads(l) for l in mixed_path.read_bytes().splitlines()])
    lookup={(r["seed"],r["index"],r["key"]):r for r in zero if r["seed"] in completed_seeds}
    result=[]
    for (method,), group in sorted(bins([r for r in mixed if not r["affected"]],("method",)).items()):
        pairs=[(lookup[r["seed"],r["index"],r["key"]],r) for r in group if r["seed"] in completed_seeds]
        if not pairs:
            continue
        result.append(dict(method=method,paired=len(pairs),zero_complete_seeds=sorted(completed_seeds),
           **{metric:{"zero_median":median(a[metric] for a,b in pairs),
                      "mixed_median":median(b[metric] for a,b in pairs),
                      "paired_delta_median":median(b[metric]-a[metric] for a,b in pairs)}
              for metric in ("ttft_ms","tpot_ms","max_itl_ms")}))
    return result


def quality(rows):
    groups=bins([r for r in rows if r["type"]=="sample" and r["status"]=="ok"],("dataset","method"))
    return dict(runtime=[r for r in rows if r["type"]=="runtime"], selection=rows[0]["plans"],
                measures=rows[-1]["measures"],
                comparisons=[dict(dataset=dataset,method=method,n=len(group),mean_score=mean(r["score"] for r in group),
                    exact_vs_full=sum(r["vs_full"]["whole_match"] for r in group),
                    exact_vs_hit=sum(r["vs_matched"]["whole_match"] for r in group),
                    matched_mean_kl=mean(r["vs_matched"]["kl"] for r in group),
                    matched_mean_delta_nll=mean(r["vs_matched"]["delta_nll"] for r in group))
                  for (dataset,method),group in sorted(groups.items())])


def parity(rows):
    return [dict(scenario=s,method=m,offered=len(group),exact_bytes=all(r["exact"] for r in group),
                 fully_recovered=sum(r["available"]==4 for r in group),
                 parity_independent_shards=sum(r["independent_recovered"] for r in group),
                 parity_used=sum(r["parity_used"] for r in group),
                 parity_requested=sum(r["parity_requested"] for r in group),
                 bind_us_median=median(r["bind_ns"] for r in group)/1e3,
                 bind_us_p95=percentile([r["bind_ns"] for r in group],.95)/1e3,
                 worker_cpu_total_ms=sum(r["worker_cpu_ns"] or 0 for r in group)/1e6,
                 bytes=sum(r["received_bytes"] for r in group))
            for (s,m),group in sorted(bins(requests(rows),("scenario","method")).items())]


def coded_e2e(rows):
    results=[]
    for (scenario,method), group in sorted(bins(requests(rows),("scenario","method")).items()):
        intervals=bins(group,("seed",))
        length=sum(max(r["finished_ms"] for r in g) for g in intervals.values())
        passing=sum(r["ttft_ms"]<=400 and r["tpot_ms"]<=75 for r in group)
        results.append(dict(scenario=scenario,method=method,offered=len(group),slo_passing=passing,
                            goodput_rps=passing*1000/length,exact_bytes=all(r["exact_bytes"] for r in group),
                            top1_matches=sum(r["top1"] for r in group),
                            repaired_shards=sum(r["repaired_by_parity"] for r in group),
                            replay_tokens=sum(r["replay_tokens"] for r in group),
                            received_bytes=sum(r["received_bytes"] for r in group),
                            ttft_median_ms=median(r["ttft_ms"] for r in group),
                            tpot_median_ms=median(r["tpot_ms"] for r in group),
                                    tpot_p95_ms=percentile([r["tpot_ms"] for r in group],.95),
                            gpu_admission_queue_median_ms=median(r["queue_ms"] for r in group),
                            bind_us_median=median(r["bind_us"] for r in group),
                            worker_cpu_ns_total=sum(r["worker_cpu_ns"] or 0 for r in group)))
    return results


def capacity(rows):
    return [dict(loss=loss,method=method,layouts=len(group),
                 **{key:mean(r[key] for r in group) for key in ("offered","evictions","resident_hits",
                    "exact_hits","resident_objects","available_original_shards","parity_recovered_shards")})
            for (loss,method),group in sorted(bins([r for r in rows if r["type"]=="trial"],("loss","method")).items())]


def binned_replay(rows):
    timings=[r for r in rows if r["type"]=="timing" and not r["warm"]]
    return dict(gates=[r for r in rows if r["type"]=="gate"],
                profiles=[r for r in rows if r["type"]=="profile"],
                timings=[dict(case=case,backend=backend,context=context,n=len(group),
                              issued_q=group[0]["issued_q"],effective_q=group[0]["effective_q"],
                              medians_ms={m:median(r[m] for r in group) for m in ("elapsed_ms","setup_ms","forward_ms")})
                         for (case,backend,context),group in sorted(
                             bins(timings,("case","backend","context")).items())])


def attention_probe(rows):
    groups=bins([row for row in rows if row["type"]=="probe"],("route","width"))
    return dict(
        route_summary=[
            dict(route=route,width=width,n=len(group),
                 largest_relative_vs_fp64=max(row["vs_fp64"]["relative_l2"] for row in group),
                 largest_relative_vs_width16=max(
                     (row["vs_width16"]["relative_l2"] for row in group if row["vs_width16"] is not None),
                     default=None))
            for (route,width),group in sorted(groups.items())
        ],
        unsupported=[
            dict(route=route,width=width,n=len(group))
            for (route,width),group in sorted(bins(
                [row for row in rows if row["type"]=="unavailable_route"],("route","width")).items())
        ],
    )


def mechanism(rows):
    def maximum(r,key):
        return max(r[key],key=lambda d:d["relative_l2"])
    return [dict(type=r["type"],seed=r["seed"],width=r["width"],layer_patched=r.get("layer"),
                 worst_vs_width16=maximum(r,"kv_vs_width16"),
                 **({} if "local_projection" not in r else
                    dict(worst_vs_full=maximum(r,"kv_vs_full"),
                         worst_shape_only_local=max(c["shape_only"]["relative_l2"] for c in r["local_projection"]),
                         worst_observed_operator=maximum(r,"operators"),
                         first_fork=r["decode"]["first_free_fork"],
                         kl=r["decode"]["kl"],delta_nll=r["decode"]["delta_nll"])))
            for r in rows if "kv_vs_width16" in r]


def summarize(tag,path):
    raw=path.read_bytes()
    rows=[json.loads(line) for line in raw.splitlines()]
    complete=rows[-1]["type"]=="end"
    if not complete:
        if not tag.startswith("gpu-mixed-zero"):
            raise ValueError(f"{tag} did not finish")
        closed={(r["method"],r["seed"]) for r in rows if r["type"]=="trial_end"}
        rows=[r for r in rows if r["type"]!="request" or (r["method"],r["seed"]) in closed]
    if "mixed" in tag:
        reduce=mix
    elif "mechanism" in tag:
        reduce=mechanism
    elif "attention-probe" in tag:
        reduce=attention_probe
    elif "shape-control" in tag:
        reduce=lambda data:[r for r in data if r["type"] in ("gate","shape_timing")]
    elif tag.startswith("quality"):
        reduce=quality
    elif tag=="coded-e2e":
        reduce=coded_e2e
    elif tag=="capacity":
        reduce=capacity
    elif tag=="parity":
        reduce=parity
    else:
        reduce=binned_replay
    return dict(sha256=hashlib.sha256(raw).hexdigest(),meta=rows[0],
                end=rows[-1] if complete else None,complete=complete,measurements=reduce(rows))


def plot(summary,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result=summary["parity"]["measurements"]
    scenarios=("normal","one_absent","two_slow","three_absent")
    methods=("originals","legacy_lock","background_all","conditional")
    palette=("#9e7375","#a16a36","#2b817a","#627ba7")
    index={(d["scenario"],d["method"]):d for d in result}
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    for i,(m,color) in enumerate(zip(methods,palette)):
        positions=[j+(i-1.5)*.18 for j in range(len(scenarios))]
        group=[index[s,m] for s in scenarios]
        axes[0].bar(positions,[d["fully_recovered"] for d in group],width=.17,color=color,
                    label=m.replace("_"," "))
        axes[1].bar(positions,[d["bind_us_median"] for d in group],width=.17,color=color)
    axes[0].legend(frameon=False,fontsize=8)
    axes[0].set_ylabel("Complete stripes / 72 offers")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Median binding time (μs, log scale)")
    for ax in axes:
        ax.set_xticks(range(len(scenarios)),[s.replace("_","\n") for s in scenarios])
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("TCP / ISA-L pilot · 12 ms binding cutoff")
    fig.savefig(path,dpi=160)


def plot_replay(summary,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells=summary["gpu-paged"]["measurements"]["timings"]
    chosen={("wide",8192):"8K wide",("wide",16384):"16K wide",("shrunk",16384):"16K shrunk"}
    methods={"padded":("Dense padding","#876c87"),"bucketed":("Width buckets","#a99167"),
             "fa2_gather":("FA2 gather","#6082a2"),"fa2_paged":("FA2 paged","#307c73")}
    lookup={(r["case"],r["context"],r["backend"]):r for r in cells}
    fig,ax=plt.subplots(figsize=(9,4.3),layout="constrained")
    for i,(method,(label,color)) in enumerate(methods.items()):
        for j,(case,context) in enumerate(chosen):
            record=lookup.get((case,context,method))
            if record is None:
                continue
            ax.bar(j+(i-1.5)*.19,record["medians_ms"]["elapsed_ms"],width=.18,
                   color=color,label=label)
            label=None
    ax.margins(y=.16)
    ax.set_ylabel("Median replay wall time (ms)")
    ax.set_xticks(range(len(chosen)),chosen.values())
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.23)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("Qwen3-1.7B BF16 replay on A100")
    ax.text(.01,.97,"Three repetitions per admitted cell. Missing bar failed the gate.",
            transform=ax.transAxes,va="top",fontsize=8)
    fig.savefig(path,dpi=160)


def plot_mechanism(path,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows=[json.loads(line) for line in path.read_bytes().splitlines()]
    fig,axes=plt.subplots(1,2,figsize=(9.4,4),layout="constrained",sharey=True)
    for ax,width in zip(axes,(32,128)):
        controls=[r for r in rows if r.get("seed")==6144 and r.get("width")==width and
                  (r["type"]=="observed" or r.get("layer")==8)]
        for row,color in zip(controls,("#a24a56","#287b70")):
            data=[r for r in row["kv_vs_width16"] if r["component"]=="V"]
            name="Unmodified run" if row["type"]=="observed" else "Offline layer-8 input replacement"
            ax.plot([r["layer"] for r in data],[max(r["relative_l2"],1e-5) for r in data],
                    color=color,label=name)
        ax.axhline(.05,color="#777777",alpha=.5,ls="--")
        ax.set_xlabel("Layer index (zero-based)")
        ax.set_title(f"Query tile {width}")
        ax.set_yscale("log")
        ax.grid(axis="y",alpha=.20)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Value relative L2 vs width 16")
    axes[1].legend(frameon=False,fontsize=8,loc="lower right")
    fig.suptitle("Qwen3-1.7B BF16, seed 6144 · A100")
    fig.savefig(output,dpi=160)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=str,action="append",required=True,metavar="TAG=JSONL")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--figure",type=Path)
    p.add_argument("--replay-figure",type=Path)
    p.add_argument("--mechanism-figure",type=Path)
    args=p.parse_args()
    sources={tag:Path(path) for tag,path in (s.split("=",1) for s in args.input)}
    result={tag:summarize(tag,path) for tag,path in sources.items()}
    if "gpu-mixed-zero-high" in sources and "gpu-mixed" in sources:
        result["paired_normal_high"]=normal_pairs(sources["gpu-mixed-zero-high"],sources["gpu-mixed"])
    if "gpu-mixed-zero-low" in sources and "gpu-mixed-low" in sources:
        result["paired_normal_low"]=normal_pairs(sources["gpu-mixed-zero-low"],sources["gpu-mixed-low"])
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    if args.figure:
        plot(result,args.figure)
    if args.replay_figure:
        plot_replay(result,args.replay_figure)
    if args.mechanism_figure:
        plot_mechanism(sources["gpu-mechanism"],args.mechanism_figure)
