"""CPU-only isolated benchmark of exact artifact scheduler logging functions.

Extract definitions using AST; importing vLLM/CUDA is deliberately unnecessary.
This measures logging overhead per call, never serving performance.
"""
import argparse,ast,datetime,hashlib,json,logging,os,random,time
from pathlib import Path
from types import SimpleNamespace as NS

def run(a):
    source=a.source.read_text();tree=ast.parse(source)
    names={'detailed_info','init_schedule_logger','_seq_to_dict','_scheduled_group_to_dict','_seq_groups_to_list','log_all_sequence_groups_json'}
    body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names]
    ns=dict(logging=logging,DETAILED_INFO=25,Dict=dict,Any=object,List=list,datetime=datetime.datetime)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(a.source),'exec'),ns)
    logging.Logger.detailed_info=ns['detailed_info']
    logger=ns['init_schedule_logger'](str(a.log));ns['schedule_logger']=logger
    original=ns['log_all_sequence_groups_json'];noop=lambda *args:None
    with a.output.open('x') as f:
        def emit(**r):f.write(json.dumps(r)+'\n');f.flush()
        emit(type='meta',source_sha256=hashlib.sha256(source.encode()).hexdigest(),scope='CPU logging calls only; not engine capacity',calls=a.calls)
        for seed in (31011,31029,31043):
            for count in (1,4,16):
                groups=[NS(seq_group=NS(request_id=str(i),seqs=[NS(seq_id=i,prompt_token_ids=list(range(64)),get_output_len=lambda:32)]),token_chunk_size=512) for i in range(count)]
                args=(NS(seq_groups=groups),NS(prefill_seq_groups=[],decode_seq_groups=groups),NS(prefill_seq_groups=[],decode_seq_groups=[]))
                modes=['on','level_only','skip_call'];random.Random(seed+count).shuffle(modes)
                for mode in modes:
                    logger.disabled=mode=='level_only';fn=noop if mode=='skip_call' else original
                    for _ in range(50):fn(*args)
                    wall=time.perf_counter_ns();cpu=time.process_time_ns();before=a.log.stat().st_size
                    for _ in range(a.calls):fn(*args)
                    emit(type='logging',seed=seed,groups=count,mode=mode,ns_per_call=(time.perf_counter_ns()-wall)/a.calls,cpu_ns_per_call=(time.process_time_ns()-cpu)/a.calls,bytes_written=a.log.stat().st_size-before)
        emit(type='end',success=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--log',type=Path,required=True);p.add_argument('--calls',type=int,default=5000);run(p.parse_args())
