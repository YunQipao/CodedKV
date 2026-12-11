import argparse,csv,itertools,json,statistics
from pathlib import Path
import numpy as np

def main(root):
    records=[];raw=root/'results/phase3d/raw';out=root/'results/phase3d/processed'
    for tag in ('asym-capacity-2','asym-capacity-low'):
        rows=[json.loads(l) for l in (raw/tag/'result.jsonl').read_text().splitlines()]
        if rows[-1]['type']!='end':raise ValueError('incomplete capacity run, retain failure instead of successful-only statistics')
        for rate in sorted({r['rate'] for r in rows if r['type']=='cell'}):
            items=[r for r in rows if r['type']=='request' and r['rate']==rate]
            cells=[r for r in rows if r['type']=='cell' and r['rate']==rate]
            if len(items)!=sum(c['offered'] for c in cells):raise ValueError('offered request accounting failed')
            goodputs=[sum(r['slo'] and r['success'] for r in items if r['seed']==c['seed'])/c['wall_s'] for c in cells]
            boots=[statistics.mean(sample) for sample in itertools.product(goodputs,repeat=len(goodputs))]
            records.append(dict(run=tag,rate=rate,n=len(items),seeds=len(cells),successes=sum(r['success'] for r in items),
                ttft_p50_ms=float(np.quantile([r['ttft_ms'] for r in items],.5)),ttft_p95_ms=float(np.quantile([r['ttft_ms'] for r in items],.95)),
                tpot_p50_ms=float(np.quantile([r['tpot_ms'] for r in items],.5)),tpot_p95_ms=float(np.quantile([r['tpot_ms'] for r in items],.95)),
                slo_fraction=statistics.mean(r['slo'] and r['success'] for r in items),
                goodput=sum(r['slo'] and r['success'] for r in items)/sum(c['wall_s'] for c in cells),
                seed_mean_goodput=statistics.mean(goodputs),seed_bootstrap95_lo=float(np.quantile(boots,.025)),seed_bootstrap95_hi=float(np.quantile(boots,.975)),
                throughput=len(items)/sum(c['wall_s'] for c in cells),tokens_per_second=sum(r['output_tokens'] for r in items)/sum(c['wall_s'] for c in cells)))
    records.sort(key=lambda r:r['rate'])
    with (out/'serving.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(8,3))
    axes[0].plot([r['rate'] for r in records],[r['ttft_p95_ms'] for r in records],marker='o');axes[0].set_ylabel('P95 offered-to-token TTFT (ms)');axes[0].set_yscale('log')
    axes[1].plot([r['rate'] for r in records],[r['goodput'] for r in records],marker='o');axes[1].set_ylabel('Joint-SLO goodput (requests/s)')
    for ax in axes:ax.set_xlabel('Offered requests/s');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'serving.png',dpi=180)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
