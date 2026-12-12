"""Generate derived tables/figures exclusively from accepted raw records."""
import argparse,csv,hashlib,json,statistics,collections
from pathlib import Path

def table(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def analyze(root):
    raw=root/'raw';out=root/'processed';out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for path in sorted(raw.rglob('*.jsonl')):
        # A partial file is never silently treated as a successful complete run.
        data=[json.loads(x) for x in path.read_text().splitlines()]
        ended=any(x.get('type')=='end' for x in data)
        for r in data:
            if r.get('type')=='policy':rows.append(dict(source=str(path.relative_to(raw)),complete_run=ended,**{k:v for k,v in r.items() if k!='type'}))
    for r in rows:
        r['cached_complete_block_fraction']=1-r['missing_cacheable_tokens']/r['cacheable_tokens']
        r['cached_input_token_fraction']=(r['cacheable_tokens']-r['missing_cacheable_tokens'])/r['input_tokens']
    table(out/'protection.csv',rows)
    summary=[]
    groups=collections.defaultdict(list)
    for r in rows:
        if r['complete_run']:groups[(r['trace'],r['gib'],r['frequency'],r['protection'],r['policy'])].append(r)
    for (trace,gib,freq,protect,policy),values in groups.items():
        summary.append(dict(trace=trace,gib=gib,frequency=freq,protection=protect,policy=policy,
            layouts=len({r['seed'] for r in values}),offered_per_layout=values[0]['offered'],
            cached_block_fraction=statistics.mean(r['cached_complete_block_fraction'] for r in values),
            cached_input_fraction=statistics.mean(r['cached_input_token_fraction'] for r in values),
            full_prefix_hits=statistics.mean(r['complete_cacheable_prefix_hits'] for r in values),
            analytic_work_proxy=statistics.mean(r['analytic_recompute_work_proxy'] for r in values)))
    table(out/'protection-summary.csv',summary)
    # Conditional expectation under an explicit uniform two-node read outage.
    # One uncopied original survives with probability 4/6. RS(6,4) always
    # survives these two unavailable nodes. Cache filling remains unchanged.
    # This is a token-coverage crossing, never a GPU/latency/Goodput crossing.
    crossing=[]
    normals={(r['trace'],r['gib'],r['policy'],r['protection']):r for r in summary if r['frequency']==0}
    for key,r in normals.items():
        trace,gib,policy,protect=key
        if protect!='direct':continue
        rs=normals.get((trace,gib,policy,'rs64'))
        if rs and r['cached_block_fraction']:
            f=3*(1-rs['cached_block_fraction']/r['cached_block_fraction'])
            crossing.append(dict(trace=trace,gib=gib,policy=policy,direct_normal_coverage=r['cached_block_fraction'],
                rs_normal_coverage=rs['cached_block_fraction'],two_node_unavailability_probability_crossing=f,
                scope='conditional expectation of covered tokens; uniform 2/6 unavailable, immediate fill; not service'))
    table(out/'coverage-break-even.csv',crossing)
    logs=[];actual_logs=[];native=[];resources=[]
    for path in sorted(raw.rglob('result.jsonl')):
        data=[json.loads(x) for x in path.read_text().splitlines()]
        if not any(x.get('type')=='end' for x in data):continue
        meta=next((r for r in data if r.get('type')=='meta'),{})
        for r in data:
            if r['type']=='logging':logs.append({**r,'source':str(path.relative_to(raw))})
            elif r['type']=='actual_log_replay':actual_logs.append({**r,'source':str(path.relative_to(raw))})
            elif r['type']=='request' and 'adopted_pages' in r:
                frame=r.get('forwards',[])
                native.append(dict(run=path.parent.name,context=meta['context'],policy=r['policy'],queue_ms=r['queue_ms'],
                    logical_queries=sum(y-x for x,y in meta.get('logical_holes',meta.get('holes',[]))),
                    planned_pages=r['planned_pages'],adopted_pages=r['adopted_pages'],
                    remaining_replay_positions=(r['planned_pages']-r['adopted_pages'])*16,
                    free_same=r['free_same'],private_pages_finite=r.get('private_pages_finite','not_tested'),
                    prefill_frames=sum(f['prefill']>0 for f in frame) if frame else 'not_observed',
                    first_prefill_positions=next((f['prefill'] for f in frame if f['prefill']>0),'not_observed'),
                    coforward_prefill_decode=any(f['prefill']>0 and f['decode']>0 for f in frame),
                    received_bytes=r['received_bytes'],drained=r['drained'],
                    performance_eligible=False,scope='functional, shared GPU; not a quality NI test'))
            elif r['type']=='end' and 'reserved' in r:
                resources.append(dict(run=path.parent.name,runner_wall_s=r['wall_s'],peak_allocated_gib=r['allocated']/2**30,peak_reserved_gib=r['reserved']/2**30,main_rss_gib=r['rss_kib']/2**20))
    table(out/'logging.csv',logs);table(out/'actual-logging.csv',actual_logs);table(out/'native-loading.csv',native);table(out/'resources.csv',resources)
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raw.rglob('*')) if p.is_file()}
    (out/'raw-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    counts=dict(policy_cells=len(rows),complete_policy_cells=sum(r['complete_run'] for r in rows),
                native_requests=len(native),native_matched=sum(r['free_same'] for r in native),
                logging_cells=len(logs),raw_files=len(hashes),
                gpu_runner_wall_s=sum(r['runner_wall_s'] for r in resources),
                gpu_active_compute_s=None,formal_new_goodput_measured=False)
    calibration=out/'serving-audit.json'
    if calibration.exists():
        accepted=json.loads(calibration.read_text())
        counts.update(normal_service_calibration_measured=True,
                      normal_service_requests=accepted['requests'],
                      normal_service_cells=accepted['cells'],
                      formal_new_goodput_field_scope='new recovery policy only, not normal-service calibration')
    (out/'summary.json').write_text(json.dumps(counts,indent=2)+'\n');print(json.dumps(counts))
    return rows,native,logs,summary

def figures(root,rows,native,logs,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/'processed'
    plt.rcParams.update({'figure.dpi':130,'font.size':9})
    fig,ax=plt.subplots(figsize=(6,3.2))
    for mode in ('on','level_only','skip_call'):
        values=[statistics.median(r['ns_per_call'] for r in logs if r['groups']==n and r['mode']==mode)/1000 for n in (1,4,16)]
        ax.plot([1,4,16],values,marker='o',label=mode)
    ax.set(xlabel='Scheduled groups (synthetic CPU fixture)',ylabel='Measured microseconds / logging call',title='Exact scheduler logging function; not serving throughput')
    ax.legend();fig.tight_layout();fig.savefig(out/'logging-cost.png');plt.close(fig)
    path=out/'bounds-summary.json'
    if path.exists():
        values=[r for r in json.loads(path.read_text()) if r['method']=='all_ec']
        fig,ax=plt.subplots(figsize=(7,3.4));x=list(range(len(values)))
        ax.bar([i-.18 for i in x],[r['matched_replay_saving_ms'] for r in values],.36,label='Measured replay saving')
        ax.bar([i+.18 for i in x],[r['incremental_receive_verify_h2d_ms'] for r in values],.36,label='Extra receive/verify + H2D')
        ax.set_xticks(x,[r['run']+' B'+str(r['batch']) for r in values],rotation=15,ha='right')
        ax.set(ylabel='Paired median ms',title='Same historical fixture: opportunity budget, not native service')
        ax.legend();fig.tight_layout();fig.savefig(out/'conditional-bounds.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),sharey=False)
    for ax,trace in zip(axes,('conversation_trace.jsonl','toolagent_trace.jsonl')):
        for method in ('direct','hot_full','replica3','rs64'):
            selected=sorted([r for r in summary if r['trace']==trace and r['frequency']==0 and r['protection']==method and r['policy']=='lfu'],key=lambda r:r['gib'])
            if selected:ax.plot([r['gib'] for r in selected],[r['cached_block_fraction'] for r in selected],marker='o',label=method)
        ax.set(xscale='log',xlabel='Physical capacity GiB',title=trace.split('_')[0]);ax.grid(alpha=.2)
    axes[0].set_ylabel('Cached complete-block token fraction');axes[1].legend(fontsize=7)
    fig.suptitle('Full-prefix byte accounting, LFU, no injected unavailability; not Goodput')
    fig.tight_layout();fig.savefig(out/'capacity-policy.png');plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--figures',action='store_true');a=p.parse_args()
    result=analyze(a.root)
    if a.figures:figures(a.root,*result)
