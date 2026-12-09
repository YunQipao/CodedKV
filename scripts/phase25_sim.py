"""Separate calibration and held-out validation for the persistent read harness."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from scripts.run_simulator import q
from src.simulator.physical import Observations, Request, Simulator


def file_rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def fit(rows, cases):
    dispatch=defaultdict(list)
    wire, sha, repaired = [],[],[]
    for row in rows:
        if row.get("partition")!="calibration" or row["type"]!="request":
            continue
        dispatch[cases[row["case"]]["burst"]].append(row["jitter_ms"])
        arrivals=[r for r in row["transfers"] if r["disposition"]=="received"]
        for r in arrivals:
            residual=max(.001,r["wire_ms"]-r["node_queue_ms"]-r["node_prepare_ms"])
            wire.append(residual)
        costs=row["recovery_ns"]
        chosen=sum(r["chosen"] for r in arrivals)
        if chosen and costs.get("input_sha"):
            sha.append(costs["input_sha"]/1e6/chosen)
        if row["decoded"]:
            repaired.append(sum(v for key,v in costs.items() if key!="input_sha")/1e6)
    if not (wire and sha and repaired):
        raise ValueError("incomplete calibration components")
    return Observations(dict(dispatch),tuple(wire),tuple(sha),tuple(repaired))


def ranking(summaries):
    pairs=ties=agreed=0
    useful=[r for r in summaries if r["obs_p95"] is not None and r["pred_p95"] is not None]
    for i, left in enumerate(useful):
        for right in useful[i+1:]:
            observed=(left["obs_p95"]-right["obs_p95"])
            modeled=(left["pred_p95"]-right["pred_p95"])
            if observed==0 or modeled==0:
                ties+=1
            else:
                pairs+=1
                agreed+=int(observed*modeled>0)
    return {"pairs":pairs,"agreed":agreed,"ties":ties}


def evaluate(rows):
    success_fmt = lambda p: p["pred_ok"]
    result = dict(n=len(rows),measured_ok=sum(r["obs_ok"] for r in rows),
                  predicted_ok=sum(success_fmt(r) for r in rows))
    good=[r for r in rows if r["obs_ok"]]
    pred=[r for r in rows if r["pred_ok"]]
    for p in ((50,.5),(95,.95),(99,.99)):
        threshold=1 if p[0]==50 else 20 if p[0]==95 else 300
        for label,values in (("obs",[r["obs_ms"] for r in good]),("pred",[r["pred_ms"] for r in pred])):
            result[f"{label}_p{p[0]}"]=q(values,p[1]) if len(values)>=threshold else None
    trials = defaultdict(list)
    for row in rows:
        trials[row["seed"]].append(row)
    for name in ("obs","pred"):
        summed = 0.
        for trial in trials.values():
            horizon = max(r["offered"]+r[name+"_ms"] for r in trial)-min(r["offered"] for r in trial)
            summed += horizon/1000
        result[f"{name}_success_rps"] = sum(r[name+"_ok"] for r in rows)/max(summed,.001)
    for p in (50,95,99):
        actual, predicted = result[f"obs_p{p}"], result[f"pred_p{p}"]
        result[f"abs_rel_p{p}"] = abs(actual-predicted)/actual if actual and predicted is not None else None
    return result


def predict(rows, split, case, method, seed, placement, cfg, cases, fitted, share):
    model=Simulator(fitted,seed,node_share=share)
    pairs=[]
    for row in rows:
        req=Request(row["index"],row["offered_ms"],placement[seed,method][row["key"]],
                    method,{int(i):v for i,v in row["slow"].items()},set(row["absent"]),
                    cfg["timeout_ms"],cfg["hedge_ms"],cfg["shard_bytes"],cases[case]["burst"])
        model.submit(req)
        pairs.append((row,req))
    model.e.run()
    return [dict(type="pair",partition=split,case=case,method=method,seed=seed,
                 index=row["index"],offered=row["offered_ms"],obs_ok=row["success"],
                 obs_ms=row["latency_ms"],pred_payload_bytes=req.bytes,**req.result)
            for row,req in pairs if not row["warmup"]]


def main(args):
    raw=file_rows(args.storage)
    cfg=raw[0]["config"]
    cases={c["name"]:c for c in cfg["scenarios"]}
    fitted=fit(raw,cases)
    placement={(r["seed"],r["method"]):r["placements"] for r in raw if r["type"]=="layout"}
    batches=defaultdict(list)
    for row in raw:
        if row["type"]=="request":
            batches[(row["partition"],row["case"],row["method"],row["seed"])].append(row)

    scores=[]
    for share in (.20,.45,.70,.90):
        errors=[]
        for (split,case,method,seed),rows in batches.items():
            if split=="calibration":
                score=evaluate(predict(rows,split,case,method,seed,placement,cfg,cases,fitted,share))
                ratio=abs(score["measured_ok"]-score["predicted_ok"])/score["n"]
                errors.append(ratio+(score["abs_rel_p95"] or 0.))
        scores.append((median(errors),share))
    share=min(scores)[1]
    with args.output.open("x") as source:
        def emit(**r):
            source.write(json.dumps(r,allow_nan=False)+"\n")

        emit(type="metadata",commit=args.commit,
             model="node queue + persistent lanes + deadline + client hash and matrix work",
             node_service_share=share,calibration_scores=scores,
             calibration_sizes=dict(wire=len(fitted.wire),sha=len(fitted.sha),repair=len(fitted.repair)),
             calibration_medians_ms=dict(wire=median(fitted.wire),sha=median(fitted.sha),
                                         repair=median(fitted.repair)))
        summaries=defaultdict(list)
        for (split,case,method,seed), rows in batches.items():
            if split=="calibration":
                continue
            for result in predict(rows,split,case,method,seed,placement,cfg,cases,fitted,share):
                emit(**result)
                summaries[split,case,method].append(result)
        rankings=defaultdict(list)
        for (split,case,method), rows in summaries.items():
            evaluated=evaluate(rows)
            emit(type="summary",partition=split,case=case,method=method,**evaluated)
            rankings[split,case].append(evaluated)
        for (split,case),rows in rankings.items():
            emit(type="ranking",partition=split,case=case,**ranking(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True)
    main(p.parse_args())
