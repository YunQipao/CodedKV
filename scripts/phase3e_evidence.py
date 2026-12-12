"""Paired coverage and native readiness audit; never infer serving latency.

The layout range describes the three tested placements, not population CI.
Each complete policy cell is unique; incomplete runs are retained but excluded.
"""
import argparse
import collections
import csv
import hashlib
import json
import statistics
from pathlib import Path


def write_table(path, rows):
    if rows:
        with path.open('w') as handle:
            writer = csv.DictWriter(handle, list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def audit(root):
    raw, out = root / 'raw', root / 'processed'
    out.mkdir(exist_ok=True, parents=True)
    cells, inventory, native = {}, [], []
    for path in sorted(raw.rglob('*.jsonl')):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        ended = any(r.get('type') == 'end' for r in records)
        protocol = next((r for r in records if r.get('type') == 'protocol'), {})
        meta = next((r for r in records if r.get('type') == 'meta'), {})
        inventory.append(dict(source=str(path.relative_to(raw)), complete=ended,
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              records=len(records)))
        if not ended:
            continue
        for row in records:
            if row.get('type') == 'policy':
                key = (protocol['kv_bytes'], row['trace'], row['gib'],
                       row['frequency'], row['policy'], row['seed'], row['protection'])
                if key in cells:
                    raise ValueError('Duplicate policy cell: ' + repr(key))
                cells[key] = row
            if row.get('type') != 'request' or 'adopted_pages' not in row:
                continue
            bound = [b for b in row['binding'] if b['verified_before_bind']]
            stamp = row.get('admission_ns')
            violations = (sum(b['verified_ns'] > stamp for b in bound)
                          if stamp is not None else None)
            frames = row.get('forwards', [])
            native.append(dict(run=path.parent.name, commit=meta.get('commit', 'unknown'),
                context=meta['context'], policy=row['policy'], queue_ms=row['queue_ms'],
                planned_pages=row['planned_pages'], adopted_pages=row['adopted_pages'],
                verified_bytes_adopted=sum(b['received_bytes'] for b in bound),
                received_bytes=row['received_bytes'],
                received_but_not_adopted_bytes=row['received_bytes']-sum(b['received_bytes'] for b in bound),
                readiness_timestamp_available=stamp is not None,
                adopted_verified_after_snapshot_start=violations,
                all_arrival_timestamps_recorded=False,
                coforward_prefill_decode=any(f['prefill'] > 0 and f['decode'] > 0 for f in frames),
                private_pages_poisoned_and_finite=row.get('unloaded_private_pages_poisoned', False) and row.get('private_pages_finite', False),
                full_hit_short_output_match=row['free_same'], drain_complete=row['drained'],
                performance_eligible=False))
    groups = collections.defaultdict(list)
    for key, row in cells.items():
        kv, trace, gib, freq, policy, seed, protection = key
        if protection not in ('hot_full', 'replica3', 'rs64'):
            continue
        base = cells.get((kv, trace, gib, freq, policy, seed, 'direct'))
        if base is None:
            continue
        groups[(kv, trace, gib, freq, policy, protection)].append(dict(
            seed=seed,
            coverage_delta=(base['missing_cacheable_tokens']-row['missing_cacheable_tokens'])/row['cacheable_tokens'],
            complete_hits_delta=row['complete_cacheable_prefix_hits']-base['complete_cacheable_prefix_hits'],
            analytic_work_saved=base['analytic_recompute_work_proxy']-row['analytic_recompute_work_proxy'],
            extra_write_bytes=row.get('write_bytes', 0)-base.get('write_bytes', 0)))
    paired = []
    for (kv, trace, gib, freq, policy, protection), values in sorted(groups.items()):
        item = dict(kv_bytes_per_token=kv, trace=trace, gib=gib,
                    injected_two_node_unavailability=freq, policy=policy,
                    protection=protection, matched_layouts=len(values),
                    seeds=' '.join(str(r['seed']) for r in sorted(values, key=lambda r:r['seed'])))
        for field in ('coverage_delta', 'complete_hits_delta', 'analytic_work_saved', 'extra_write_bytes'):
            numbers = [r[field] for r in values]
            item[field+'_mean'] = statistics.mean(numbers)
            item[field+'_min'] = min(numbers)
            item[field+'_max'] = max(numbers)
        paired.append(item)
    write_table(out / 'protection-paired.csv', paired)
    write_table(out / 'native-readiness-audit.csv', native)
    result = dict(scope='CPU coverage and functional native audit; not service performance',
        unique_complete_policy_cells=len(cells), paired_groups=len(paired),
        groups_with_three_matched_layouts=sum(r['matched_layouts'] == 3 for r in paired),
        native_requests=len(native), native_observed_true_mixed_forward_requests=sum(r['coforward_prefill_decode'] for r in native),
        full_hit_short_output_matches=sum(r['full_hit_short_output_match'] for r in native),
        strict_poison_finite_checks=sum(r['private_pages_poisoned_and_finite'] for r in native),
        adopted_bytes=sum(r['verified_bytes_adopted'] for r in native),
        received_bytes=sum(r['received_bytes'] for r in native),
        adopted_after_recorded_snapshot_start=sum(r['adopted_verified_after_snapshot_start'] or 0 for r in native),
        missing_all_arrival_timestamps=True,
        limitations=['Three-placement min/max is not a population confidence interval.',
                    'No measured GPU cost for capacity policy proxy.',
                    'Native timings excluded due to co-located compute.',
                    'Unadopted receipt timestamps were not logged; no invented timeline.',
                    'The 144/80/16 prefill includes a required ordinary suffix.'],
        raw_inventory=inventory)
    (out / 'evidence-audit.json').write_text(json.dumps(result, indent=2)+'\n')
    return paired, native, result


def figures(root, paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, trace in zip(axes, ('conversation_trace.jsonl', 'toolagent_trace.jsonl')):
        for method in ('hot_full', 'replica3', 'rs64'):
            rows = sorted([r for r in paired if r['trace'] == trace and r['policy'] == 'lfu'
                           and r['protection'] == method and r['injected_two_node_unavailability'] == 0
                           and r['matched_layouts'] == 3], key=lambda r:r['gib'])
            ax.plot([r['gib'] for r in rows], [100*r['coverage_delta_mean'] for r in rows],
                    marker='o', label={'hot_full':'Hot 2-copy', 'replica3':'3-copy', 'rs64':'RS(6,4)'}[method])
        ax.axhline(0, color='gray', linewidth=.6)
        ax.set(xscale='log', xlabel='Physical capacity GiB', title=trace.split('_')[0])
        ax.set_xticks([4, 16, 64], ['4', '16', '64'])
    axes[0].set_ylabel('Coverage change vs direct (pp)')
    axes[1].legend(fontsize=8)
    fig.suptitle('Matched layouts: LFU, no read outage (CPU only)')
    fig.tight_layout()
    fig.savefig(root/'processed'/'matched-capacity.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--figures', action='store_true')
    args = parser.parse_args()
    paired, native, result = audit(args.root)
    if args.figures:
        figures(args.root, paired)
    print(json.dumps({k:v for k,v in result.items() if k != 'raw_inventory'}))
