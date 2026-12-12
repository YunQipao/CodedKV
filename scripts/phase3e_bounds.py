"""Audit bounds within the historical physical fixture, never compose executors.

Times are conditional sensitivity analyses of sequential request stages, not
new system measurements. Validation CPU times overlap and are not added to wall.
"""
import argparse,csv,hashlib,json,statistics
from pathlib import Path

def audit(root):
    result=[];hashes={}
    for name in ('elimination-pilot','elimination17-long','elimination14'):
        path=root/name/'result.jsonl'
        hashes[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
        data=[json.loads(x) for x in path.read_text().splitlines()]
        meta=next(x for x in data if x['type']=='meta')
        rows=[x for x in data if x['type']=='request' and not x.get('warmup')]
        indexed={(x['batch'],x['seed'],x['repeat'],x['method']):x for x in rows}
        for r in rows:
            if r['method'] not in ('all_ec','partial_ec','last_ec','hedge'):continue
            base=indexed.get((r['batch'],r['seed'],r['repeat'],'originals'))
            rep=indexed.get((r['batch'],r['seed'],r['repeat'],'hot_replica'))
            if base is None:continue
            dt=r['ttft_ms'][0]-base['ttft_ms'][0]
            stages=lambda x:x['receive_verify_ms']+x['private_h2d_ms']+x['replay_wall_ms']
            # Optimistic counterfactual: incremental I/O/H2D costs vanish, and
            # matched ordinary generation is identical. No negative I/O credit.
            save=base['replay_wall_ms']-r['replay_wall_ms']
            increment_io=(r['receive_verify_ms']+r['private_h2d_ms']-
                          base['receive_verify_ms']-base['private_h2d_ms'])
            result.append(dict(run=name,model=meta['model'],context=meta['context'],batch=r['batch'],
                seed=r['seed'],repeat=r['repeat'],method=r['method'],queries=r['replay_queries'],
                actual_ttft_delta_ms=dt,matched_replay_saving_ms=save,
                incremental_receive_verify_h2d_ms=increment_io,
                measured_sequential_stage_delta_ms=stages(r)-stages(base),
                unassigned_ttft_delta_ms=dt-(stages(r)-stages(base)),
                optimistic_zero_incremental_io_saving_ms=save,
                excess_io_optimization_needed_ms=max(0,increment_io-save),
                extra_received_bytes=r['received_bytes']-base['received_bytes'],
                replica_ttft_delta_ms=r['ttft_ms'][0]-rep['ttft_ms'][0] if rep else None,
                original_ttft_ms=base['ttft_ms'][0],ec_ttft_ms=r['ttft_ms'][0],
                exact=bool(r['exact_received_bytes']),
                encoding_setup_ms=meta['encoding_wall_ms'],
                input_sha_cpu_ms=r.get('validation_ns',{}).get('input_sha',0)/1e6,
                decode_cpu_ms=sum(v for k,v in r.get('validation_ns',{}).items() if 'kernel' in k)/1e6))
    return result,hashes

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows,hashes=audit(a.raw);a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'physical-bounds.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (a.out/'bounds-input-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    groups={}
    for r in rows:groups.setdefault((r['run'],r['batch'],r['method']),[]).append(r)
    summary=[]
    for (run,batch,method),rs in groups.items():
        s=dict(run=run,batch=batch,method=method,n=len(rs))
        for key in ('actual_ttft_delta_ms','matched_replay_saving_ms','incremental_receive_verify_h2d_ms','extra_received_bytes','replica_ttft_delta_ms'):
            vals=[r[key] for r in rs if r[key] is not None];s[key]=statistics.median(vals) if vals else None
        summary.append(s)
    (a.out/'bounds-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
