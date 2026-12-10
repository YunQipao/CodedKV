"""Freeze MultiNews development/test groups without exporting source text."""
import argparse
import hashlib
from collections import defaultdict
import json
from pathlib import Path


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def group_records(source, target):
    lookup, parent = {}, []
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if len(source) != len(target):
        raise ValueError("source and references differ in line count")
    groups = defaultdict(set)
    article_sets = {}
    invalid = []
    for i,(text,summary) in enumerate(zip(source,target)):
        parent.append(i)
        if not text.strip() or not summary.strip():
            invalid.append(i)
            continue
        articles = {sha(" ".join(doc.split())) for doc in text.split("|||||") if doc.strip()}
        if not articles:
            raise ValueError(f"no article at row {i}")
        article_sets[i] = articles
        for article in articles:
            previous = lookup.setdefault(article,i)
            a,b = root(i),root(previous)
            parent[max(a,b)] = min(a,b)

    articles_by_group = defaultdict(set)
    for i,articles in article_sets.items():
        r=root(i)
        groups[r].add(i)
        articles_by_group[r].update(articles)
    ordered=[]
    for group, article_ids in articles_by_group.items():
        identity=sha(":".join(sorted(article_ids)))
        ordered.append((sha("phase3b-quality-417:multi_news:"+identity),identity,min(groups[group]),len(groups[group])))
    return sorted(ordered),len(source),invalid


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--target",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    raw_source,raw_target=args.source.read_bytes(),args.target.read_bytes()
    ordered,n,invalid=group_records(raw_source.decode().rstrip("\n").split("\n"),
                            raw_target.decode().rstrip("\n").split("\n"))
    if len(ordered)<60:
        raise ValueError("insufficient independent article groups")
    report=dict(rows=n,invalid_source_or_reference_rows=invalid,groups=len(ordered),source_sha256=hashlib.sha256(raw_source).hexdigest(),
                target_sha256=hashlib.sha256(raw_target).hexdigest(),test_groups=40,
                development_groups=20,selection_sha256=sha(repr(ordered[:60])),
                development=[dict(group=c,representative=i,group_size=n) for _,c,i,n in ordered[:20]],
                sealed_split_sha256=sha(repr(ordered[20:60])))
    with args.output.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
