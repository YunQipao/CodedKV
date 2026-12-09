"""Validate measured-shape GPU queue estimates against persistent real-KV trials."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from scripts.phase25_sim import evaluate, file_rows, fit
from src.simulator.physical import Observations, Request, Simulator


def empirical(e2e):
    known=defaultdict(list)
    dispatch=defaultdict(list)
    wire=[]
    for r in e2e:
        if r["type"]!="request" or r["partition"]!="calibration":
            continue
        dispatch[r["case"]].append(r["event_loop_ms"])
        for receipt in r["transfers"]:
            if receipt["disposition"]=="received":
                wire.append(max(.001, receipt["wire_ms"]-receipt["node_queue_ms"]-receipt["node_prepare_ms"]))
        if r["ttft_ms"] is None or r["path"]=="cake":
            continue
        missing=0
        if r["path"]=="replay":
            missing=4-sum(t["chosen"] and t["shard"]<4 for t in r["transfers"])
        gpu_ms=(r["first_ns"]-r["gpu_started_ns"])/1e6
        known[r["context"],r["path"],missing].append((gpu_ms,r["tpot_ms"],r["success"]))
    return known,dispatch,wire


def simulate(rows,meta,placement,physical,profiles,dispatch,seed,bytes_per_shard):
    case=next(x for x in meta["cases"] if x["name"]==rows[0]["case"])
    rng=random.Random(seed)
    nodes=rng.sample(range(6),6)
    delays={h:8 for h in nodes[:case["slow"]]}
    absent=set(nodes[:case["absent"]])
    method=rows[0]["method"]
    observations=Observations({case["burst"]:dispatch[case["name"]]},
                             physical.wire,physical.sha,physical.repair)
    simulator=Simulator(observations,seed)
    by_index={}
    if method!="no_cache":
        for row in rows:
            timeout=(meta["local_replay_deadline_ms"] if method in ("query_hole","hybrid_any")
                     else meta["timeout_ms"])
            request=Request(row["index"],row["offered_ms"],placement[row["key"]],method,
                            delays,absent,timeout,meta["hedge_ms"],bytes_per_shard,case["burst"])
            simulator.submit(request)
            by_index[row["index"]]=request
        simulator.e.run()
    plans=[]
    for row in rows:
        request=by_index.get(row["index"])
        if request is None:
            ready=row["offered_ms"]+rng.choice(dispatch[case["name"]])
            path,missing="no_cache",0
        else:
            ready=request.result["ready_ms"]
            if request.result["pred_ok"]:
                path,missing="exact",0
            elif method in ("query_hole","hybrid_any"):
                path,missing="replay",4-request.result["original_count"]
            else:
                path,missing="prefix_fallback",0
        samples=profiles.get((row["context"],path,missing))
        if not samples:
            # No extrapolation for paths absent in the calibration run.
            plans.append((ready,row,None))
        else:
            plans.append((ready,row,rng.choice(samples)))
    if any(cost is None for _, _, cost in plans):
        # Dropping an unsupported request would also drop its GPU occupancy.
        yield from ((row,None) for _,row,_ in plans)
        return
    available=0.
    for ready,row,cost in sorted(plans,key=lambda item:(item[0],item[1]["index"])):
        first,tpot,ok=cost
        first_at=max(available,ready)+first
        available=first_at+(row["generated"]-1)*tpot
        ttft=first_at-row["offered_ms"]
        yield row,dict(obs_ok=row["success"],obs_ms=(row["ttft_ms"] if row["ttft_ms"] is not None
                                             else row["event_loop_ms"]+row["read_ms"]),
                       pred_ok=ok,pred_ms=ttft,pred_good=ok and ttft<=meta["ttft_slo_ms"]
                       and tpot<=meta["tpot_slo_ms"],obs_good=row["good"],
                       seed=seed,offered=row["offered_ms"])


def run(args):
    storage=file_rows(args.storage)
    physical=fit(storage,{r["name"]:r for r in storage[0]["config"]["scenarios"]})
    e2e=file_rows(args.e2e)
    if not e2e or "config" not in e2e[0]:
        raise ValueError("integrated run did not produce usable records")
    meta=e2e[0]["config"]
    profiles,dispatch,wire=empirical(e2e)
    if not profiles or not wire:
        raise ValueError("no GPU calibration paths measured")
    direct=next(r for r in e2e if r["type"]=="layout" and r["method"]=="direct")
    bytes_per_shard=direct["bytes"]//(4*len(direct["placements"]))
    ratio=bytes_per_shard/storage[0]["config"]["shard_bytes"]
    physical=Observations({},tuple(wire),tuple(value*ratio for value in physical.sha),
                         tuple(value*ratio for value in physical.repair))
    layouts={(r["seed"],r["method"]):r["placements"] for r in e2e if r["type"]=="layout"}
    workloads=defaultdict(list)
    for row in e2e:
        if row.get("partition") in ("validation","test") and row["type"]=="request" and row["method"]!="cake":
            workloads[row["partition"],row["case"],row["method"],row["seed"]].append(row)
    with args.output.open("x") as f:
        def emit(**row):
            f.write(json.dumps(row,allow_nan=False)+"\n")
        emit(type="metadata",commit=args.commit,model_manifest=e2e[0]["manifest"],
             measured_cells=[[*cell,len(values)] for cell,values in sorted(profiles.items())],
             limitations=["single non-preemptive GPU", "preloaded fixtures", "Cake overlap excluded",
                          "64-token actual uncached suffix", "observed generation lengths"])
        for (partition,case,method,seed),rows in workloads.items():
            predicted,unsupported=[],0
            for source,result in simulate(rows,meta,layouts[seed,method],physical,profiles,dispatch,seed,bytes_per_shard):
                if source["warmup"]:
                    continue
                if result is None:
                    unsupported+=1
                else:
                    predicted.append(result)
            if predicted:
                emit(type="summary",partition=partition,case=case,method=method,
                     unsupported=unsupported,obs_good=sum(x["obs_good"] for x in predicted),
                     pred_good=sum(x["pred_good"] for x in predicted),**evaluate(predicted))
            else:
                emit(type="unsupported",partition=partition,case=case,method=method,n=unsupported)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage",type=Path,required=True)
    p.add_argument("--e2e",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True)
    run(p.parse_args())
