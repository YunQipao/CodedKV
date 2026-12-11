"""Derive public metrics from private raw experiment records; never insert values."""
import argparse,collections,csv,hashlib,json,statistics
from pathlib import Path

def rows(path):return [json.loads(x) for x in path.read_text().splitlines()]
def median(values):return statistics.median(values)

def main(a):
    a.output.mkdir(parents=True,exist_ok=True);summary={};hashes={}
    for p in a.input.rglob('*.jsonl'):
        hashes[str(p.relative_to(a.input))]=hashlib.sha256(p.read_bytes()).hexdigest()
    graph=[]
    for tag in ('graph17','graph14'):
        p=a.input/tag/'result.jsonl'
        if not p.exists():continue
        raw=rows(p);groups=collections.defaultdict(list)
        for r in raw:
            if r['type']=='timing':groups[r['case'],r['method']].append(r)
        for (case,method),items in groups.items():
            by_seed=[median([r['wall_ms'] for r in items if r['seed']==s]) for s in sorted({r['seed'] for r in items})]
            graph.append(dict(run=tag,case=case,method=method,n=len(items),seeds=len(by_seed),wall_ms=median([r['wall_ms'] for r in items]),event_ms=median([r['cuda_event_ms'] for r in items]),seed_medians=by_seed))
        summary[tag]=dict(gates=[{k:r[k] for k in ('seed','case','kv_vs_static_eager_exact','untouched_exact','hidden_l2','capture_wall_ms','setup_ms')} for r in raw if r['type']=='gate'],
                          activity_union=[r for r in raw if r['type']=='activity_union'],resource=[r for r in raw if r['type']=='end'])
    numerical=[]
    for tag in ('numerical17','numerical17-historical','numerical14','numerical-mistral'):
        p=a.input/tag/'result.jsonl'
        if not p.exists():continue
        raw=rows(p);alias={}
        for r in raw:
            if r['type']=='paired':
                case=r['case'];alias.setdefault(case,'random-'+case.split('-')[-1] if case.startswith('random-') else 'new-text-'+str(len(alias)))
                row=dict(run=tag,case=alias[case],method=r['method'],context=r['context'],selected=r['selected'])
                for ref in ('full','singleton'):
                    x=r['references'][ref]
                    row[ref]={k:x['kv'][k] for k in ('pooled_l2','max_layer_l2','max_abs')}
                    row[ref].update({k:x['logits'][k] for k in ('kl','delta_nll','forced_agreement','free_agreement','first_free_fork')})
                numerical.append(row)
        summary[tag]=dict(resource=[r for r in raw if r['type']=='end'],interventions=[])
        for r in raw:
            if r['type']=='intervention':
                # No input text, selected logits, or source paths are published.
                summary[tag]['interventions'].append(dict(region=r['region'],scale=r['scale'],unchanged_expected=r['unchanged_expected'],
                    **{label:{k:r[label][k] for k in ('pooled_l2','max_layer_l2','max_abs')} for label in ('input_change','recovered_vs_singleton')}))
    history=[]
    p=a.input/'history17/result.jsonl'
    if p.exists():
        raw=rows(p);aliases={}
        for r in raw:
            case=r.get('case')
            if case is not None:aliases.setdefault(case,'case-'+str(len(aliases)))
            if r['type']=='history':history.append(dict(case=aliases[case],schedule=r['schedule'],step=r['step'],covered=len(r['covered']),
                vs_original={k:r['kv_vs_original'][k] for k in ('max_layer_l2','pooled_l2')},vs_first={k:r['kv_vs_first'][k] for k in ('max_layer_l2','pooled_l2')},
                kl=r['logits']['kl'],free_agreement=r['logits']['free_agreement'],stored_bytes=r['stored_bytes_cumulative']))
        summary['history17']=dict(final_order=[dict(case=aliases[r['case']],max_layer_l2=r['forward_vs_reverse']['max_layer_l2']) for r in raw if r['type']=='order_comparison'],resource=[r for r in raw if r['type']=='end'])
    capacity=[]
    for p in a.input.glob('capacity*/result.jsonl'):
        raw=rows(p)
        for r in raw:
            if r['type']=='capacity':capacity.append(r)
    summary.update(graph=graph,numerical=numerical,history=history,capacity=capacity)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (a.output/'raw-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    if graph:
        with (a.output/'graph.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(graph[0]),lineterminator='\n');w.writeheader();w.writerows(graph)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for ax,tag in zip(axes,('graph17','graph14')):
        data=[r for r in graph if r['run']==tag and r['method'] in ('static_eager','cuda_graph')]
        cases=list(dict.fromkeys(r['case'] for r in data))
        for i,method in enumerate(('static_eager','cuda_graph')):
            ys=[next(r['wall_ms'] for r in data if r['case']==c and r['method']==method) for c in cases]
            ax.bar([j+(i-.5)*.37 for j in range(len(cases))],ys,width=.36,label=method)
        ax.set_xticks(range(len(cases)));ax.set_xticklabels(cases,rotation=40,ha='right',fontsize=8);ax.set_ylabel('Median host wall (ms)');ax.set_title(tag);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(a.output/'graph-cost.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
