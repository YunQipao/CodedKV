import argparse,csv,json
from pathlib import Path

def main(root):
    ledger=[]
    for p in sorted((root/'results/phase3d/raw').glob('*/result.jsonl')):
        try:rows=[json.loads(l) for l in p.read_text().splitlines()]
        except ValueError:continue  # Failure and its raw SHA remain archived, no fabricated end resource.
        ends=[r for r in rows if r['type']=='end']
        if not ends:continue
        x=ends[-1];tag=p.parent.name
        if tag.startswith('capacity'):continue  # CPU-only accounting is recorded separately.
        ledger.append(dict(run=tag,launcher_wall_s=x.get('wall_s'),peak_allocated_bytes=x.get('allocated',x.get('peak_allocated')),
             peak_reserved_bytes=x.get('reserved'),peak_cpu_rss_kib=x.get('rss_kib'),gpu_active_seconds='not_measured',
             performance_use='excluded diagnostic' if tag in ('graph-smoke','native-mixed-fixed17','native-mixed-fixed14') else 'see experiment protocol'))
    with (root/'results/phase3d/processed/resources.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(ledger[0]),lineterminator='\n');w.writeheader();w.writerows(ledger)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
