"""CPU serialization/I/O audit of preserved real scheduler log payloads.

Excluded: scheduling, model execution and raw-file JSON parsing. No production
throughput is inferred. Outputs contain aggregate statistics, not request text.
"""
import argparse,hashlib,json,logging,random,statistics,time
from pathlib import Path

def run(a):
    raw=a.input.read_bytes();payloads=[]
    for line in raw.splitlines():
        index=line.find(b'{')
        if index<0:continue
        try:payloads.append(json.loads(line[index:]))
        except ValueError:continue
    if not payloads:raise ValueError('no historical schedule payloads')
    rng=random.Random(31337);selected=[payloads[rng.randrange(len(payloads))] for _ in range(a.calls)]
    logger=logging.getLogger('historical_replay');logger.setLevel(25);logger.propagate=False
    handler=logging.FileHandler(a.detail);handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'));logger.addHandler(handler)
    with a.output.open('x') as f:
        def emit(**r):f.write(json.dumps(r)+'\n');f.flush()
        sizes=sorted(len(json.dumps(x)) for x in payloads)
        emit(type='meta',input_sha256=hashlib.sha256(raw).hexdigest(),historical_bytes=len(raw),events=len(payloads),
            payload_bytes_p50=statistics.median(sizes),payload_bytes_max=max(sizes),
            payload_bytes_p95=sizes[int(.95*(len(sizes)-1))],prefill_debug_events=sum('prefill_debug' in x for x in payloads),
            scope='CPU actual-payload serialization+log I/O only; not engine capacity')
        for seed in (31011,31029,31043):
            modes=['on','level_only','skip_call'];random.Random(seed).shuffle(modes)
            for mode in modes:
                logger.disabled=mode=='level_only';before=Path(a.detail).stat().st_size;start=time.perf_counter_ns();cpu=time.process_time_ns()
                if mode=='skip_call':
                    for value in selected:pass
                else:
                    for value in selected:logger.log(25,json.dumps(value,ensure_ascii=False))
                emit(type='actual_log_replay',seed=seed,mode=mode,calls=a.calls,ns_per_call=(time.perf_counter_ns()-start)/a.calls,cpu_ns_per_call=(time.process_time_ns()-cpu)/a.calls,bytes_written=Path(a.detail).stat().st_size-before)
        emit(type='end',success=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--detail',type=Path,required=True);p.add_argument('--calls',type=int,default=5000);run(p.parse_args())
