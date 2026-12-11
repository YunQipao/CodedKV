from pathlib import Path
import json,csv,statistics,collections
import argparse
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);root=p.parse_args().root;out=root/'results/phase3d/processed';table=[]
for tag in ('capacity17','capacity14'):
 rows=[json.loads(l) for l in (root/'results/phase3d/raw'/tag/'result.jsonl').read_text().splitlines()];g=collections.defaultdict(list)
 for r in rows:
  if r['type']=='capacity':g[r['trace'],r['gib'],r['unavailability_frequency'],r['policy']].append(r)
 for (trace,cap,freq,pol),rs in g.items():table.append(dict(model=tag,trace=trace,gib=cap,frequency=freq,policy=pol,seeds=len(rs),cached_token_fraction=statistics.mean(r['cached_tokens']/r['input_tokens'] for r in rs),complete_prefix_hits_mean=statistics.mean(r['complete_cacheable_prefix_hits'] for r in rs),offered=rs[0]['offered']))
with (out/'capacity.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');w.writeheader();w.writerows(table)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
for ax,trace in zip(axes,('conversation_trace.jsonl','toolagent_trace.jsonl')):
 for pol in ('direct','hot_replica','replica3','rs64'):
  rs=[r for r in table if r['model']=='capacity17' and r['trace']==trace and r['policy']==pol and r['frequency']==0]
  ax.plot([r['gib'] for r in rs],[r['cached_token_fraction'] for r in rs],marker='o',label=pol)
 ax.set_xscale('log',base=2);ax.set_xlabel('Physical budget (GiB)');ax.set_ylabel('Cached input-token fraction');ax.set_title(trace.split('_')[0]);ax.legend(fontsize=7)
fig.tight_layout();fig.savefig(out/'capacity.png',dpi=180)
