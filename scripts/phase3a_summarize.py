"""Regenerate shareable Phase 3A tables from local experiment records."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def clean_reference(rows):
    return [{key:value for key,value in row.items() if key not in {"transfers","bind"}}
            for row in rows]


def clean_numeric(rows):
    result = []
    for row in rows:
        if row["type"]=="numerical":
            clean={key:row[key] for key in ("context","pad","maximum_layer_relative_l2","kl","delta_nll",
                                            "free_agreement","forced_agreement","first_free_fork")}
            clean.update(type="numerical", repeats=len(row["recovery_ms"]),
                         median_recovery_ms=median(row["recovery_ms"]))
            result.append(clean)
        else:
            result.append(row)
    return result


def clean_batch(rows):
    summary = [row for row in rows if row["type"] != "timing"]
    groups = {}
    for row in rows:
        if row["type"]!="timing" or row["warm"]:
            continue
        fields = ("context","batch","style","kind")
        key = tuple(row[name] for name in fields)
        groups.setdefault(key,[]).append(row["elapsed_ms"])
    summary.extend(dict(context=context,batch=batch,style=style,kind=kind,n=len(times),
                        median_ms=median(times),minimum_ms=min(times),maximum_ms=max(times))
                   for (context,batch,style,kind),times in groups.items())
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("history","reference","numeric","cascade","trace","batch","ragged","output"):
        p.add_argument("--"+name,type=Path,required=name not in {"batch","ragged"})
    args=p.parse_args()
    inputs = {name:path for name,path in vars(args).items() if name!="output" and path is not None}
    report=dict(inputs={name:dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                        for name,path in inputs.items()},
                historical_test=[r for r in read_lines(args.history)
                                 if r["kind"]=="summary" and r["phase"]=="test"],
                cpu_loopback=clean_reference(read_lines(args.reference)),
                cpu_qwen3_numerical=clean_numeric(read_lines(args.numeric)),
                cpu_cascade=json.loads(args.cascade.read_text()),
                prefix_trace=json.loads(args.trace.read_text()))
    if args.batch is not None:
        report["cpu_qwen3_batch"]=clean_batch(read_lines(args.batch))
    if args.ragged is not None:
        report["cpu_qwen3_ragged"]=clean_batch(read_lines(args.ragged))
    args.output.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
