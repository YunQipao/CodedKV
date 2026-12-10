from pathlib import Path
import hashlib,json
from statistics import median
from collections import defaultdict
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import argparse
p=argparse.ArgumentParser()
p.add_argument('--input',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
out=a.output
for name in ('raw','logs','processed','figures'):(out/name).mkdir(parents=True,exist_ok=True)
summary={}
for p in sorted(a.input.rglob('*.jsonl')):
    if p.name.endswith('resource.jsonl'):continue
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    if not rows:continue
    tag=p.parent.name+'-'+p.stem
    (out/'raw'/f'{tag}.jsonl').write_bytes(p.read_bytes())
    summary[tag]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),complete=rows[-1].get('type')=='end',rows=rows)
geometry=[r for d in summary.values() for r in d['rows'] if r['type']=='geometry']
cost=[r for d in summary.values() for r in d['rows'] if r['type']=='cost']
# A no-shape model fitted only on 4K/8K q=1/16; held-out 16K.
fit=median(x['elapsed_ms'] for r in cost if r['context']<16384 and r['queries_per_request'] in (1,16) for x in r['measurements'])
test=[r for r in cost if r['context']==16384 and r['queries_per_request']>0]
summary['heldout_model']=dict(calibration='4K and 8K, q=1/16, both batch counts',test='16K, all nonzero Q',
 constant_ms=fit,mean_absolute_percentage_error=sum(abs(fit-median(x['elapsed_ms'] for x in r['measurements']))/median(x['elapsed_ms'] for x in r['measurements']) for r in test)/len(test))
(out/'processed/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
for batch in (1,4):
    rs=sorted([r for r in cost if r['context']==16384 and r['batch']==batch and r['queries_per_request']],key=lambda r:r['queries_per_request'])
    ax.plot([r['queries_per_request'] for r in rs],[median(x['elapsed_ms'] for x in r['measurements']) for r in rs],marker='o',label=f'Batch {batch}')
ax.set(xlabel='Queries per request (fixed 16K context)',ylabel='Replay wall time (ms)',title='Fixed-pool FA2 paged replay on A100')
ax.set_xscale('log',base=2);ax.legend();ax.grid(alpha=.2);fig.savefig(out/'figures/cost.png',dpi=160)
hashes=[]
for p in sorted((out/'raw').glob('*.jsonl')):hashes.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  raw/'+p.name)
(out/'raw.sha256').write_text('\n'.join(hashes)+'\n')
print(summary['heldout_model'])

# Geometry plot reflects per-seed measures, not error bars across repeated jobs.
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
controls=['none','first2','first4','first8','first10','last8','random8']
for tag,data in list(summary.items()):
    if not isinstance(data,dict) or 'rows' not in data:continue
    rows=data['rows']
    if not any(r.get('type')=='geometry' for r in rows):continue
    ax.plot(controls,[max(r['max_vs_single']['relative_l2'] for r in rows if r.get('control')==c) for c in controls],marker='o',label=next(r['model'] for r in rows if r.get('type')=='meta'))
ax.set(ylabel='Worst selected-KV relative L2 over 4 seeds',title='Geometry control: model-dependent response',yscale='log')
ax.legend();ax.grid(alpha=.2);fig.savefig(out/'figures/geometry.png',dpi=160)

profile=[]
for data in list(summary.values()):
    if not isinstance(data,dict) or 'rows' not in data:continue
    for row in data['rows']:
        if row.get('type')!='profile':continue
        activities={k:v for k,v in row['kernels'].items() if not k.startswith('packed.')}
        profile.append(dict(queries_per_request=row['queries_per_request'],
            cuda_activity_count=sum(v['count'] for v in activities.values()),
            cuda_activity_sum_ms=sum(v['cuda_us'] for v in activities.values())/1000,
            gemm_gemv_sum_ms=sum(v['cuda_us'] for k,v in activities.items() if any(n in k.lower() for n in ('gemm','gemv')))/1000,
            flash_sum_ms=sum(v['cuda_us'] for k,v in activities.items() if 'flash' in k.lower())/1000,
            note='packed annotation ranges excluded; instrumented sums are not active GPU time or benchmark latency'))
summary['profile_analysis']=profile
(out/'processed/summary.json').write_text(json.dumps(summary,indent=2)+'\n')

from statistics import mean
capacity=summary['capacity-result']['rows']
fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
trials=[r for r in capacity if r.get('type')=='trial']
budgets=sorted({r['mib'] for r in trials})
for method in sorted({r['method'] for r in trials}):
    ax.plot(budgets,[mean(r['exact_hits']/r['offered'] for r in trials if r['method']==method and r['mib']==m) for m in budgets],marker='o',label=method)
ax.set(xlabel='Physical cache budget (MiB)',ylabel='Exact hit fraction (all offers)',xscale='log',title='Trace order, synthetic objects, injected 2-node loss')
ax.grid(alpha=.2);ax.legend();fig.savefig(out/'figures/capacity.png',dpi=160)

original_test=[r for r in test if r['queries_per_request']<=128]
summary['heldout_model']['original_low_query_mape']=sum(abs(fit-median(x['elapsed_ms'] for x in r['measurements']))/median(x['elapsed_ms'] for x in r['measurements']) for r in original_test)/len(original_test)
summary['heldout_model']['test']='16K, all nonzero Q including 256/512/1024 extension'
(out/'processed/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Extended test MAPE:',summary['heldout_model']['mean_absolute_percentage_error'])

lines=['| Model | Control | Max selected-KV L2 vs singleton | Max selected-KV L2 vs full prefill | Greedy equal to singleton |','|---|---|---:|---:|---:|']
for data in summary.values():
    if not isinstance(data,dict) or 'rows' not in data:continue
    rs=[x for x in data['rows'] if x.get('type')=='geometry']
    if not rs:continue
    model=next(x['model'] for x in data['rows'] if x.get('type')=='meta')
    for control in ('none','first8','last8','random8'):
        chosen=[x for x in rs if x['control']==control]
        lines.append(f"| {model} | {control} | {max(x['max_vs_single']['relative_l2'] for x in chosen):.6f} | {max(x['max_vs_full']['relative_l2'] for x in chosen):.6f} | {sum(x['greedy'] for x in chosen)}/{len(chosen)} |")
(out/'processed/reference_errors.md').write_text('\n'.join(lines)+'\n')
