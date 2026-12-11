from pathlib import Path
import argparse,json,csv,collections,statistics
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);root=p.parse_args().root;out=root/'results/phase3d/processed';records=[]
for tag in ('elimination-pilot','elimination14','elimination17-long'):
 rows=[json.loads(x) for x in (root/'results/phase3d/raw'/tag/'result.jsonl').read_text().splitlines()];group=collections.defaultdict(list)
 for r in rows:
  if r['type']=='request' and not r['warmup']:group[r['batch'],r['method']].append(r)
 for (batch,method),rs in group.items():
  if method=='any_k':method='historical_sequential_all_six_not_any_k'
  records.append(dict(run=tag,batch=batch,method=method,n=len(rs),queries=rs[0]['replay_queries'],ttft_first_request_ms=statistics.median(r['ttft_ms'][0] for r in rs),service_ms=statistics.median(r['service_ms'] for r in rs),replay_event_ms=statistics.median(r['replay_event_ms'] for r in rs),receive_verify_ms=statistics.median(r['receive_verify_ms'] for r in rs),private_h2d_ms=statistics.median(r['private_h2d_ms'] for r in rs),received_bytes=rs[0]['received_bytes'],all_free_sequences_equal=all(all(r['free_sequence_same']) for r in rs)))
with (out/'physical.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
msa=[];rows=[json.loads(x) for x in (root/'results/phase3d/raw/msa-component-tile/result.jsonl').read_text().splitlines()]
for r in rows:
 if r['type']=='timing':msa.append({k:r[k] for k in ('seed','context','batch','width','queries','computed_positions','method')}|dict(event_us=statistics.median(x['event_ms'] for x in r['samples'])*1000,graph_event_us=statistics.median(x['event_ms'] for x in r['graph_samples'])*1000,capture_ms=r['capture_ms']))
with (out/'msa.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(msa[0]),lineterminator='\n');w.writeheader();w.writerows(msa)
