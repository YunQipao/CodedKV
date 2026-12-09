"""Assemble uniquely keyed, matched E2E trial segments without editing originals."""
import argparse
from collections import Counter
from pathlib import Path
import json


def assemble(sources):
    base=None
    layout={}
    entries={}
    terminal=[]
    declared=set()
    for path in sources:
        with path.open() as stream:
            records=map(json.loads,stream)
            header=next(records)
            if header["type"]!="metadata":
                raise ValueError("missing run metadata")
            if base is None:
                base=header
            compare={k:v for k,v in header["config"].items()
                     if k not in {"layout_seeds","partitions","methods"}}
            initial={k:v for k,v in base["config"].items()
                     if k not in {"layout_seeds","partitions","methods"}}
            if header["manifest"]!=base["manifest"] or header["commit"]!=base["commit"] or compare!=initial:
                raise ValueError("run segments must have matched model, code and workload")
            declared.update((seed,method) for seed in header["config"]["layout_seeds"]
                            for method in header["config"]["methods"])
            ended=False
            for row in records:
                if row["type"]=="layout":
                    key=row["seed"],row["method"]
                    if key in layout and layout[key]!=row:
                        raise ValueError(f"layout mismatch {key}")
                    layout[key]=row
                elif row["type"]=="request":
                    key=row["seed"],row["method"],row["case"],row["index"]
                    if key in entries:
                        raise ValueError(f"duplicate observation {key}")
                    entries[key]=row
                elif row["type"]=="end":
                    ended=True
            terminal.append(dict(path=path.name,ended=ended))
    config=base["config"]
    goal=config["warm"]+config["requests"]
    counts=Counter(key[:3] for key in entries)
    missing=[(seed,method,case["name"],counts[seed,method,case["name"]])
             for seed,method in sorted(declared) for case in config["cases"]
             if counts[seed,method,case["name"]]!=goal]
    if missing:
        raise ValueError(f"incomplete assembled cases {missing}")
    return [{**base,"run_segments":terminal},*layout.values(),*entries.values(),
            dict(type="assembled",request_rows=len(entries),layout_rows=len(layout))]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,action="append",required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    rows=assemble(args.input)
    with args.output.open("x") as file:
        for row in rows:
            file.write(json.dumps(row,allow_nan=False)+"\n")
