import argparse,csv,json,statistics
from pathlib import Path

def main(root):
    data=[];evidence={};raw=root/'results/phase3d/raw'
    for tag in ('native17','native14','native-mixed-stream17','native-mixed-stream14'):
        rows=[json.loads(x) for x in (raw/tag/'result.jsonl').read_text().splitlines()]
        if rows[-1]['type']!='end':raise ValueError('incomplete native qualification')
        evidence[tag]=dict(meta=rows[0],proof=[r for r in rows if r['type'] in ('forward_proof','kernel_calls')],resource=rows[-1])
        groups={}
        for r in rows:
            if r['type']=='request':groups.setdefault((r.get('batch',6),r['width'],r.get('group','repair')),[]).append(r)
        for (batch,width,group),rs in groups.items():
            data.append(dict(run=tag,batch=batch,width=width,group=group,n=len(rs),
                ttft_ms=statistics.median(r['ttft_ms'] for r in rs),tpot_ms=statistics.median(r['tpot_ms'] for r in rs),
                max_itl_ms=max(max(r['itl_ms']) for r in rs) if 'itl_ms' in rs[0] else '',
                free_matches=sum(r['free_same'] for r in rs),scope='functional pilot; no population or Goodput inference'))
    out=root/'results/phase3d/processed'
    with (out/'native.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
    (out/'native-evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
