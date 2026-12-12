"""Paired seed-level log controls; no recovery-policy or quality inference."""
import argparse
import collections
import csv
import hashlib
import itertools
import json
import statistics
from pathlib import Path


def quantile(values, q):
    data = sorted(values)
    index = (len(data)-1)*q
    lo = int(index)
    return data[lo]+(data[min(lo+1, len(data)-1)]-data[lo])*(index-lo)


def table(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(source, out, resource_path=None):
    records = [json.loads(line) for line in source.read_text().splitlines()]
    if records[-1].get('type') != 'end':
        raise ValueError('incomplete run retained; not accepted as complete calibration')
    meta = next(r for r in records if r['type'] == 'meta')
    requests = [r for r in records if r['type'] == 'request']
    cells = [r for r in records if r['type'] == 'cell']
    keyed = {}
    for row in requests:
        key = row['seed'], row['rate'], row['mode'], row['index']
        if key in keyed:
            raise ValueError('duplicate request')
        keyed[key] = row
    if len(requests) != sum(r['offered'] for r in cells):
        raise ValueError('offered outcomes missing')
    aggregated, paired = [], []
    for rate in sorted(set(r['rate'] for r in cells)):
        for mode in ('on', 'off'):
            rows = [r for r in requests if (r['rate'], r['mode']) == (rate, mode)]
            selected = [c for c in cells if (c['rate'], c['mode']) == (rate, mode)]
            elapsed = sum(c['wall_s'] for c in selected)
            aggregated.append(dict(rate=rate, mode=mode, n=len(rows), seeds=len(selected),
                successes=sum(r['success'] for r in rows),
                ttft_p50_ms=quantile([r['ttft_ms'] for r in rows], .5),
                ttft_p95_ms=quantile([r['ttft_ms'] for r in rows], .95),
                tpot_p50_ms=quantile([r['tpot_ms'] for r in rows], .5),
                tpot_p95_ms=quantile([r['tpot_ms'] for r in rows], .95),
                itl_p95_ms=quantile([v for r in rows for v in r['itl_ms']], .95),
                slo_fraction=statistics.mean(r['success'] and r['slo'] for r in rows),
                goodput=sum(r['success'] and r['slo'] for r in rows)/elapsed,
                throughput=len(rows)/elapsed,
                output_tokens_per_s=sum(r['output_tokens'] for r in rows)/elapsed,
                cpu_s=sum(c['process_cpu_s'] for c in selected),
                mixed_forward_calls=sum(s['calls'] for c in selected for s in c['shapes']
                                        if s['prefill'] > 0 and s['decode'] > 0)))
        values = collections.defaultdict(list)
        for seed in meta['seeds']:
            cs = {c['mode']: c for c in cells if (c['seed'], c['rate']) == (seed, rate)}
            rs = {m: [r for r in requests if (r['seed'], r['rate'], r['mode']) == (seed, rate, m)]
                  for m in ('on', 'off')}
            if set(cs) != {'on', 'off'}:
                raise ValueError('unpaired cell')
            for a, b in zip(sorted(rs['on'], key=lambda r:r['index']), sorted(rs['off'], key=lambda r:r['index'])):
                if (a['index'], a['context'], a['expected_output'], a['offered_offset_s']) != (b['index'], b['context'], b['expected_output'], b['offered_offset_s']):
                    # Floating epoch addition can change last-place offset bits.
                    if (a['index'], a['context'], a['expected_output']) != (b['index'], b['context'], b['expected_output']) or abs(a['offered_offset_s']-b['offered_offset_s']) > 1e-8:
                        raise ValueError('request schedule differs across pair')
            for field in ('goodput', 'ttft_p95_ms', 'cpu_s'):
                if field == 'goodput':
                    measure = {m: sum(r['success'] and r['slo'] for r in rs[m])/cs[m]['wall_s'] for m in cs}
                elif field == 'ttft_p95_ms':
                    measure = {m: quantile([r['ttft_ms'] for r in rs[m]], .95) for m in cs}
                else:
                    measure = {m: cs[m]['process_cpu_s'] for m in cs}
                values[field].append(measure['off']-measure['on'])
        item = dict(rate=rate, paired_seeds=len(meta['seeds']), difference='off_minus_on')
        for field, data in values.items():
            boots = [statistics.mean(sample) for sample in itertools.product(data, repeat=len(data))]
            item.update({field+'_mean_delta': statistics.mean(data),
                         field+'_bootstrap95_lo': quantile(boots, .025),
                         field+'_bootstrap95_hi': quantile(boots, .975)})
        item['same_greedy_sequences'] = sum(
            keyed[seed, rate, 'on', i]['token_sha256'] == keyed[seed, rate, 'off', i]['token_sha256']
            for seed in meta['seeds'] for i in range(meta['offered_per_cell']))
        paired.append(item)
    out.mkdir(parents=True, exist_ok=True)
    table(out/'serving-calibration.csv', aggregated)
    table(out/'serving-log-paired.csv', paired)
    interference = []
    if resource_path:
        for row in map(json.loads, resource_path.read_text().splitlines()):
            if row['type'] != 'sample':
                continue
            # A single-GPU TP1 run has one measured CUDA-owning process.
            if len(row.get('processes', '').splitlines()) > 1:
                interference.append(row)
    result = dict(scope='normal-service capacity and diagnostic logging control only',
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_commit=meta['commit'], requests=len(requests), cells=len(cells),
        successes=sum(r['success'] for r in requests),
        samples_with_multiple_gpu_processes=len(interference),
        runner_wall_s=records[-1]['wall_s'], peak_reserved_gib=records[-1]['reserved']/2**30,
        gpu_active_s=None, paired_seed_bootstrap='all 3^3 resamples, percentile 95%, small-n calibration',
        no_p99_claim=True, recovery_policy_goodput_measured=False, quality_noninferiority_test=False)
    (out/'serving-audit.json').write_text(json.dumps(result, indent=2)+'\n')
    return aggregated, paired, result


def figures(out, aggregated, paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for mode in ('on', 'off'):
        values = [r for r in aggregated if r['mode'] == mode]
        axes[0].plot([r['rate'] for r in values], [r['ttft_p95_ms'] for r in values],
                     marker='o', label='Log '+mode)
        axes[1].plot([r['rate'] for r in values], [r['goodput'] for r in values],
                     marker='o', label='Log '+mode)
    axes[0].set(ylabel='P95 TTFT (ms)', xlabel='Offered requests/s')
    axes[1].set(ylabel='Joint-SLO goodput (requests/s)', xlabel='Offered requests/s')
    axes[0].legend(fontsize=8)
    for row in paired:
        mean = row['goodput_mean_delta']
        axes[2].errorbar(row['rate'], mean,
            yerr=[[mean-row['goodput_bootstrap95_lo']], [row['goodput_bootstrap95_hi']-mean]],
            marker='o', capsize=3, color='tab:blue')
    axes[2].axhline(0, color='gray', linewidth=.6)
    axes[2].set(ylabel='Paired goodput difference: off - on', xlabel='Offered requests/s')
    for ax in axes:
        ax.set_xticks([1, 2, 3])
        ax.grid(alpha=.2)
    fig.suptitle('Ordinary native service only; 3 paired seeds; exploratory 95% intervals', fontsize=10)
    fig.tight_layout()
    fig.savefig(out/'serving-log-control.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resources', type=Path)
    p.add_argument('--figures', action='store_true')
    args = p.parse_args()
    aggregated, paired, audit = summarize(args.source, args.out, args.resources)
    if args.figures:
        figures(args.out, aggregated, paired)
    print(json.dumps(audit))
