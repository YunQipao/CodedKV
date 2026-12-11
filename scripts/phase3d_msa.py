"""Official AsymCache FA2/MSA component on sm80, matched absolute causal math."""
import argparse,importlib,json,sys,time,types,resource
from pathlib import Path
import torch
from flash_attn import flash_attn_varlen_func

def load(source,build):
    package=types.ModuleType('phase3d_official_msa')
    package.__path__=[str(source/'vllm_flash_attn'),str(build/'vllm-flash-attn')]
    sys.modules[package.__name__]=package
    return importlib.import_module(package.__name__+'.flash_attn_interface')

def timed(fn,repeats=30):
    values=[]
    for _ in range(5):fn()
    torch.cuda.synchronize()
    for _ in range(repeats):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        t=time.perf_counter();a.record();fn();b.record();b.synchronize()
        values.append(dict(wall_ms=(time.perf_counter()-t)*1000,event_ms=a.elapsed_time(b)))
    return values

@torch.inference_mode()
def run(a,emit):
    start=time.perf_counter();torch.set_num_threads(2);official=load(a.source,a.build)
    emit(type='meta',commit=a.commit,official_fa_commit='699ab0c98e058f40ab46cc148c046bd8f356657e',
         vllm_commit='eb1f068d5fd78fb68a861a751caa5d9dc3e71904',fa_available=official.FA2_AVAILABLE,
         gpu=torch.cuda.get_device_name(),torch=torch.__version__,scope='official component; no full-system reproduction claim')
    for seed in (20717,20731):
        torch.manual_seed(seed)
        for context in (4096,16384):
            for batch in (1,4):
                for width in (16,64,128):
                    q=torch.randn(batch*width*2,16,128,device='cuda',dtype=torch.bfloat16)
                    k=torch.randn(batch*(context//256),256,8,128,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
                    table=torch.arange(batch*(context//256),device='cuda',dtype=torch.int32).reshape(batch,-1)
                    cu=torch.arange(0,(batch+1)*width*2,width*2,device='cuda',dtype=torch.int32)
                    qs=torch.full((batch,),width,device='cuda',dtype=torch.int32)
                    tile=((width+63)//64)*64
                    kernelq=q if tile==width else q.new_zeros((batch,2,tile,16,128))
                    if tile!=width:kernelq[:,:,-width:].copy_(q.view(batch,2,width,16,128));kernelq=kernelq.flatten(0,2)
                    kernel_cu=torch.arange(0,(batch+1)*tile*2,tile*2,device='cuda',dtype=torch.int32)
                    kernel_qs=torch.full_like(qs,tile)
                    real_indices=torch.tensor([r*2*tile+seg*tile+p for r in range(batch) for seg in range(2) for p in range(tile-width,tile)],device='cuda')
                    k_lengths=torch.full_like(qs,context)
                    hi1=context//4+width;hi2=context*3//4+width
                    used1=torch.full_like(qs,hi1);used2=torch.full_like(qs,hi2)
                    def msa(segment_dtype=torch.int32):
                        result=official.flash_attn_varlen_2seg_func(kernelq,k,v,2*tile,kernel_cu,context,seqused_k=used1,cu_seqlens_k=k_lengths,block_table=table,
                            causal=True,seqlens_q_firstseg=kernel_qs.to(segment_dtype),seqlens_q_secondseg=kernel_qs.to(segment_dtype),seqused_k_2=used2,force_kBlockM=64)
                        return result if tile==width else result.index_select(0,real_indices)
                    flat_cu=torch.arange(0,(2*batch+1)*width,width,device='cuda',dtype=torch.int32)
                    lengths=torch.tensor([hi1,hi2]*batch,device='cuda',dtype=torch.int32)
                    flat_cuk=torch.cat((lengths.new_zeros(1),lengths.cumsum(0).int()))
                    def segmented():
                        return flash_attn_varlen_func(q,k,v,flat_cu,flat_cuk,width,context,causal=True,block_table=table.repeat_interleave(2,0))
                    observed=msa();reference=segmented();torch.cuda.synchronize()
                    mathematical=[]
                    for r in range(batch):
                        densek=k[table[r].long()].flatten(0,1);densev=v[table[r].long()].flatten(0,1)
                        for seg,hi in enumerate((hi1,hi2)):
                            query=q[(r*2+seg)*width:(r*2+seg+1)*width].float().transpose(0,1)
                            key=densek[:hi].repeat_interleave(2,1).float().transpose(0,1)
                            val=densev[:hi].repeat_interleave(2,1).float().transpose(0,1)
                            scores=query@key.transpose(1,2)/(128**.5)
                            mask=torch.arange(hi,device='cuda')[None,:]>torch.arange(hi-width,hi,device='cuda')[:,None]
                            out=scores.masked_fill(mask,float('-inf')).softmax(-1)@val
                            mathematical.append(out.transpose(0,1))
                    math=torch.cat(mathematical)
                    relative=((observed.float()-math).norm()/math.norm()).item()
                    emit(type='gate',seed=seed,context=context,batch=batch,width=width,relative_l2_vs_fp32_math=relative,
                         max_abs_vs_fp32_math=(observed.float()-math).abs().max().item(),
                         max_abs_vs_segmented=(observed-reference).abs().max().item())
                    if not torch.isfinite(observed).all() or relative>.02:
                        emit(type='unsupported_shape',seed=seed,context=context,batch=batch,width=width,reason='component failed absolute-causal gate; excluded from timing')
                        continue
                    if seed==20717 and context==4096 and batch==4 and width==64:
                        wrong=msa(torch.int64);finite=bool(torch.isfinite(wrong).all())
                        emit(type='negative_metadata_dtype',finite=finite,expected_dtype='int32',supplied_dtype='int64',
                             relative_l2_vs_fp32_math=((wrong.float()-math).norm()/math.norm()).item() if finite else None)
                    for name,fn in [('official_msa' if tile==width else 'official_msa_tile_adapter',msa),('segmented_fa2',segmented)]:
                        samples=timed(fn)
                        graph=torch.cuda.CUDAGraph();t=time.perf_counter()
                        with torch.cuda.graph(graph):out=fn()
                        torch.cuda.synchronize();capture=(time.perf_counter()-t)*1000
                        graph_samples=timed(graph.replay)
                        emit(type='timing',seed=seed,context=context,batch=batch,width=width,queries=2*batch*width,
                             computed_positions=2*batch*(tile if fn==msa else width),method=name,samples=samples,graph_samples=graph_samples,capture_ms=capture)
                        del graph
    emit(type='end',wall_s=time.perf_counter()-start,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','build','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--commit',required=True);a=p.parse_args()
    with a.output.open('x') as f:
        def emit(**row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        run(a,emit)
