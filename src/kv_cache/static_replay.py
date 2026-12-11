"""Fixed-identity COW workspace for eager / CUDA-graph mechanism comparisons.

Not a serving scheduler: one immutable plan owns this workspace until close().
No graph accepts a new page table, version, or shape without reconstruction.
"""
import time
import torch
from src.kv_cache.phase3b_paged import ReplayBatch,forward_packed

class StaticReplay:
    def __init__(self,model,pool,updates,backend='fa2_paged'):
        self.model,self.pool,self.backend=model,pool,backend
        self.plan=tuple((key,tuple(selected),identity) for key,selected,identity in updates)
        self.borrow=pool.borrow(updates)
        self.tables,self.cow_pages=self.borrow.__enter__()
        self.closed=False
        try:
            self.batch=ReplayBatch(pool,updates,self.tables)
            src,dst=[],[]
            for key,selected,_ in self.plan:
                for block in sorted({p//pool.page_size for p in selected}):
                    src.append(pool.sources[key].pages[block]);dst.append(self.tables[key][block])
            src=torch.tensor(src,device=pool.device)
            self.dst=torch.tensor(dst,device=pool.device)
            self.originals=tuple(tuple(t.index_select(0,src) for t in pair) for pair in pool.layers)
            self.graph=None
        except BaseException:
            self.close();raise

    def validate(self,updates):
        if self.closed or tuple((k,tuple(p),v) for k,p,v in updates)!=self.plan:
            raise ValueError('static workspace identity / shape / ownership changed')

    def restore(self):
        if self.closed:raise RuntimeError('closed static workspace')
        for pair,original in zip(self.pool.layers,self.originals,strict=True):
            for dest,source in zip(pair,original,strict=True):dest.index_copy_(0,self.dst,source)

    def forward(self):
        if self.closed:raise RuntimeError('closed static workspace')
        return forward_packed(self.model,self.pool,self.batch,self.backend)

    def step(self):
        self.restore();return self.forward()

    def capture(self):
        if self.pool.device.type!='cuda':raise ValueError('CUDA required for capture')
        stream=torch.cuda.Stream(device=self.pool.device)
        stream.wait_stream(torch.cuda.current_stream(self.pool.device))
        with torch.cuda.stream(stream):
            for _ in range(3):self.output=self.step()
        torch.cuda.current_stream(self.pool.device).wait_stream(stream)
        torch.cuda.synchronize(self.pool.device)
        before=torch.cuda.memory_allocated(self.pool.device);start=time.perf_counter()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):self.output=self.step()
        torch.cuda.synchronize(self.pool.device)
        self.graph=graph
        return dict(capture_wall_ms=(time.perf_counter()-start)*1000,
                    capture_allocated_delta=torch.cuda.memory_allocated(self.pool.device)-before)

    def replay(self):
        if self.closed or self.graph is None:raise RuntimeError('graph is not live')
        self.graph.replay();return self.output

    def close(self):
        if not self.closed:
            if self.pool.device.type=='cuda':torch.cuda.synchronize(self.pool.device)
            self.graph=None;self.closed=True;self.borrow.__exit__(None,None,None)
