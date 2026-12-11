"""Derive an append-only correction without modifying Phase 3C raw records."""
import argparse,json,hashlib
from pathlib import Path
from statistics import mean
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();raw=a.source.read_bytes();data=json.loads(raw)['capacity-result']['rows']
trials=[r for r in data if r['type']=='trial'];rows=[]
for capacity in sorted({r['mib'] for r in trials}):
 by={method:{r['seed']:r for r in trials if r['mib']==capacity and r['method']==method} for method in ('rs64','replica3')}
 assert by['rs64'].keys()==by['replica3'].keys()
 differences=[by['rs64'][s]['exact_hits']-by['replica3'][s]['exact_hits'] for s in by['rs64']]
 rows.append(dict(mib=capacity,seeds=sorted(by['rs64']),offered=by['rs64'][next(iter(by['rs64']))]['offered'],
                  rs_hits=mean(r['exact_hits'] for r in by['rs64'].values()),replica_hits=mean(r['exact_hits'] for r in by['replica3'].values()),
                  paired_difference=mean(differences)))
out=dict(type='capacity_summary_correction',source_sha256=hashlib.sha256(raw).hexdigest(),rows=rows,
         minimum=min(r['paired_difference'] for r in rows),maximum=max(r['paired_difference'] for r in rows),
         error='The old summary range used endpoint budgets instead of all six configurations.')
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
