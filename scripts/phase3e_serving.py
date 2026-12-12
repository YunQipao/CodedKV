"""Paired log-call control and ordinary-service recalibration, native engine.

Frozen Phase 3E logging protocol: no recovery-policy or quality claim. Synthetic
unique prompts, all offered arrivals, one unchanged native scheduler. Only the
read-only diagnostic function is toggled; logger-level-only is not the control.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import resource
import time
from pathlib import Path

import torch


def run(a, emit):
    from vllm import LLM, SamplingParams
    from vllm.core import scheduler

    started = time.perf_counter()
    torch.set_num_threads(2)
    original_log = scheduler.log_all_sequence_groups_json
    scheduler.log_all_sequence_groups_json = lambda *args, **kw: None
    llm = LLM(model=str(a.model), dtype='bfloat16', tensor_parallel_size=1,
              gpu_memory_utilization=.70, max_model_len=16384, max_num_seqs=16,
              max_num_batched_tokens=512, enable_chunked_prefill=True,
              enable_prefix_caching=True, swap_space=0, disable_log_stats=True,
              enforce_eager=False)
    engine = llm.llm_engine
    worker = engine.model_executor.driver_worker.worker
    execute = worker.model_runner.execute_model
    shapes = collections.Counter()

    def observed(model_input, *args, **kw):
        md = model_input.attn_metadata
        shapes[(int(md.num_prefill_tokens), int(md.num_decode_tokens))] += 1
        return execute(model_input, *args, **kw)

    worker.model_runner.execute_model = observed
    for _ in range(2):
        llm.generate([dict(prompt_token_ids=list(range(100, 1124)))],
                     SamplingParams(temperature=0, max_tokens=32, ignore_eos=True),
                     use_tqdm=False)
    emit(type='meta', commit=a.commit, protocol='configs/phase3e.json:S.logging_pair',
         seeds=a.seeds, rates=a.rates, offered_per_cell=a.offers,
         workload='unique synthetic 4K/8K prompts, Poisson open loop, 32/128 outputs',
         model=a.model.name, revision=a.revision, recovery_fraction=0,
         slo=dict(ttft_ms=500, mean_tpot_ms=50),
         scheduler_sha256=hashlib.sha256(Path(scheduler.__file__).read_bytes()).hexdigest(),
         log_control='original complete call versus no-op complete call',
         scope='normal-service recalibration; not recovery-policy goodput')
    for si, seed in enumerate(a.seeds):
        rng = random.Random(seed)
        lengths = [rng.choice((4096, 8192)) for _ in range(a.offers)]
        outputs = [rng.choice((32, 128)) for _ in range(a.offers)]
        gaps = [rng.expovariate(1) for _ in range(a.offers)]
        prompts = [torch.randint(100, 32000, (n,), generator=torch.Generator().manual_seed(seed+i)).tolist()
                   for i, n in enumerate(lengths)]
        rates = list(a.rates)
        rng.shuffle(rates)
        for rate in rates:
            for mode in (('on', 'off') if si % 2 == 0 else ('off', 'on')):
                if not engine.reset_prefix_cache():
                    raise RuntimeError('cache reset failed; do not compare unequal initial states')
                scheduler.log_all_sequence_groups_json = original_log if mode == 'on' else lambda *args, **kw: None
                offsets, offset = [], 0.
                for gap in gaps:
                    offset += gap / rate
                    offsets.append(offset)
                shapes.clear()
                cpu_start = time.process_time()
                epoch = time.perf_counter()
                pending, finished, iterations = 0, 0, 0
                states = {}
                while finished < a.offers:
                    now = time.perf_counter()
                    if now-epoch > 180:
                        emit(type='failure', seed=seed, rate=rate, mode=mode,
                             offered=a.offers, submitted=pending, completed=finished,
                             reason='bounded drain exceeded')
                        raise TimeoutError('cell drain exceeded')
                    while pending < a.offers and epoch+offsets[pending] <= now:
                        key = f'{seed}-{rate}-{mode}-{pending}'
                        engine.add_request(key, dict(prompt_token_ids=prompts[pending]),
                                           SamplingParams(temperature=0, max_tokens=outputs[pending], ignore_eos=True))
                        states[key] = dict(index=pending, offered=epoch+offsets[pending],
                                           dispatch=time.perf_counter(), marks=[], seen=0)
                        pending += 1
                    if engine.has_unfinished_requests():
                        batch = engine.step()
                        iterations += 1
                        observed_at = time.perf_counter()
                        for response in batch:
                            state = states[response.request_id]
                            tokens = response.outputs[0].token_ids
                            count = len(tokens)
                            state['marks'].extend([observed_at]*(count-state['seen']))
                            state['seen'] = count
                            if response.finished:
                                marks = state['marks']
                                if len(set(marks)) < 2:
                                    raise RuntimeError('streaming timing is invalid')
                                ttft = (marks[0]-state['offered'])*1000
                                tpot = (marks[-1]-marks[0])*1000/(len(marks)-1)
                                emit(type='request', seed=seed, rate=rate, mode=mode, index=state['index'],
                                     context=lengths[state['index']], expected_output=outputs[state['index']],
                                     output_tokens=count, success=count == outputs[state['index']],
                                     token_sha256=hashlib.sha256(json.dumps(list(tokens)).encode()).hexdigest(),
                                     ttft_ms=ttft, tpot_ms=tpot,
                                     itl_ms=[(y-x)*1000 for x, y in zip(marks, marks[1:])],
                                     client_queue_ms=(state['dispatch']-state['offered'])*1000,
                                     e2e_ms=(observed_at-state['offered'])*1000,
                                     slo=ttft <= 500 and tpot <= 50,
                                     offered_offset_s=state['offered']-epoch,
                                     completed_offset_s=observed_at-epoch)
                                finished += 1
                    elif pending < a.offers:
                        time.sleep(min(.001, max(0., epoch+offsets[pending]-time.perf_counter())))
                emit(type='cell', seed=seed, rate=rate, mode=mode, offered=a.offers,
                     completed=finished, wall_s=time.perf_counter()-epoch,
                     process_cpu_s=time.process_time()-cpu_start, engine_steps=iterations,
                     shapes=[dict(prefill=p, decode=d, calls=n) for (p, d), n in sorted(shapes.items())])
    scheduler.log_all_sequence_groups_json = original_log
    emit(type='end', wall_s=time.perf_counter()-started,
         allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
         rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--commit', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--offers', type=int, default=48)
    p.add_argument('--seeds', type=int, nargs='+', default=[31011, 31029, 31043])
    p.add_argument('--rates', type=float, nargs='+', default=[1, 2, 3])
    a = p.parse_args()
    os.environ.update(VLLM_USE_V1='0', VLLM_ATTENTION_BACKEND='FLASH_ATTN',
                      VLLM_FLASH_ATTN_VERSION='2', VLLM_USE_POD_ATTN='0',
                      DO_NOT_TRACK='1', VLLM_NO_USAGE_STATS='1', VLLM_LOGGING_LEVEL='ERROR')
    with a.output.open('x') as f:
        def emit(**row):
            f.write(json.dumps(row, allow_nan=False)+'\n')
            f.flush()
        run(a, emit)
