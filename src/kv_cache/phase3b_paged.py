"""Same-context Qwen3 replay through a real page table and FA2 variable-length Q."""
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate
import threading

import torch
from torch.nn import functional as F
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from src.kv_cache.replay import validate_replay

PAGE_SIZE = 256  # FlashAttention 2.7.3 paged KV API constraint


def segments(indices):
    """Split into contiguous runs so FA2's bottom-right mask is absolute causal."""
    if not indices or list(indices) != sorted(set(indices)) or indices[0] < 0:
        raise ValueError("positions must be nonempty, increasing and nonnegative")
    start = previous = indices[0]
    for pos in indices[1:]:
        if pos != previous + 1:
            yield start, previous + 1
            start = pos
        previous = pos
    yield start, previous + 1


@dataclass(frozen=True)
class Source:
    identity: object
    tokens: torch.Tensor
    pages: tuple


class PagePool:
    """Immutable source pages plus a shared, exclusively borrowed COW arena.

    This reference is single-stream. CUDA callers must use the borrowing stream.
    """
    def __init__(self, model, requests, spare_pages, page_size=PAGE_SIZE):
        self.page_size = page_size
        self.sources = []
        offset = 0
        for tokens, pairs, selected, identity in requests:
            validate_replay(model, tokens, pairs, selected, identity, identity)
            count = (tokens.shape[-1] + page_size - 1) // page_size
            pages = tuple(range(offset, offset + count))
            self.sources.append(Source(identity, tokens, pages))
            offset += count
        shape = (offset + spare_pages, page_size, *requests[0][1][0][0].shape[1::2])
        self.layers = tuple(tuple(pairs[0][0].new_zeros(shape) for _ in range(2))
                            for pairs in requests[0][1])
        self.spare = tuple(range(offset, offset + spare_pages))
        for request, source in zip(requests, self.sources, strict=True):
            tokens, pairs, _, _ = request
            for originals, destinations in zip(pairs, self.layers, strict=True):
                for original, dest in zip(originals, destinations, strict=True):
                    flat = dest[source.pages[0]:source.pages[-1]+1].flatten(0,1)
                    flat[:tokens.shape[-1]].copy_(original[0].transpose(0,1))
        self.lock = threading.Lock()
        self.device = self.sources[0].tokens.device
        self.last = torch.cuda.current_stream(self.device).record_event() if self.device.type == "cuda" else None

    @contextmanager
    def borrow(self, updates):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("page workspace already borrowed")
        try:
            if self.last is not None:
                torch.cuda.current_stream(self.device).wait_event(self.last)
            if not updates or len({key for key,_,_ in updates}) != len(updates):
                raise ValueError("a batch must contain unique object IDs")
            tables, originals, replacements = {}, [], []
            available = iter(self.spare)
            for key, selected, identity in updates:
                if not 0 <= key < len(self.sources):
                    raise ValueError("unknown page source")
                source = self.sources[key]
                if identity != source.identity:
                    raise ValueError("page identity mismatch")
                list(segments(selected))
                if selected[-1] >= source.tokens.shape[-1]:
                    raise ValueError("position outside immutable source")
                table = list(source.pages)
                for block in sorted({pos // self.page_size for pos in selected}):
                    replacement = next(available, None)
                    if replacement is None:
                        raise ValueError("insufficient private pages")
                    originals.append(table[block])
                    replacements.append(replacement)
                    table[block] = replacement
                tables[key] = tuple(table)
            src = torch.tensor(originals, device=self.device)
            dst = torch.tensor(replacements, device=self.device)
            for pair in self.layers:
                for component in pair:
                    component.index_copy_(0, dst, component.index_select(0, src))
            yield tables, len(originals)
        finally:
            try:
                if self.last is not None:
                    self.last = torch.cuda.current_stream(self.device).record_event()
            finally:
                self.lock.release()

    def materialize(self, key, table):
        ids = torch.tensor(table, device=self.device)
        length = self.sources[key].tokens.shape[-1]
        return tuple(tuple(t.index_select(0, ids).flatten(0,1)[:length].transpose(0,1)[None]
                           for t in pair) for pair in self.layers)


class ReplayBatch:
    def __init__(self, pool, updates, tables, *, gather=False):
        self.device = pool.device
        self.page_size = pool.page_size
        position_ids, slots, rows, q_lengths, k_lengths, ids = [], [], [], [], [], []
        dense_slots = []
        for key, selected, _ in updates:
            table = tables[key]
            source = pool.sources[key]
            for lo, hi in segments(selected):
                rows.append(table[:(hi + self.page_size - 1)//self.page_size])
                q_lengths.append(hi-lo)
                k_lengths.append(hi)
                ids.append(source.tokens[0, lo:hi])
                position_ids.extend(range(lo,hi))
                slots.extend(table[pos//self.page_size]*self.page_size + pos%self.page_size
                             for pos in range(lo,hi))
                if gather:
                    dense_slots.extend(table[pos//self.page_size]*self.page_size + pos%self.page_size
                                       for pos in range(hi))
        width = max(map(len,rows))
        self.ids = torch.cat(ids)
        self.positions = torch.tensor(position_ids,device=self.device)[None]
        self.slots = torch.tensor(slots,device=self.device)
        self.dense_slots = torch.tensor(dense_slots,device=self.device) if gather else None
        self.table = torch.tensor([row + (-1,)*(width-len(row)) for row in rows],
                                  device=self.device,dtype=torch.int32)
        self.cu_q = torch.tensor([0,*accumulate(q_lengths)],device=self.device,dtype=torch.int32)
        self.cu_k = torch.tensor([0,*accumulate(k_lengths)],device=self.device,dtype=torch.int32)
        self.max_q, self.max_k = max(q_lengths), max(k_lengths)
        self.rows = rows
        self.q_lengths, self.k_lengths = q_lengths, k_lengths

    def attention(self, q, k, v, scale, backend):
        if backend == "torch":
            chunks = []
            for query, table, size, limit in zip(q.split(self.q_lengths), self.rows,
                                                 self.q_lengths,self.k_lengths,strict=True):
                page_ids = torch.tensor(table,device=q.device)
                key = k.index_select(0,page_ids).flatten(0,1)[:limit].transpose(0,1)[None]
                value = v.index_select(0,page_ids).flatten(0,1)[:limit].transpose(0,1)[None]
                groups = q.shape[1]//key.shape[1]
                indexes = torch.arange(limit,device=q.device)
                allowed = indexes[None] <= indexes[limit-size:,None]
                out = F.scaled_dot_product_attention(query.transpose(0,1)[None],
                      key.repeat_interleave(groups,dim=1), value.repeat_interleave(groups,dim=1),
                      attn_mask=allowed,scale=scale)
                chunks.append(out[0].transpose(0,1))
            return torch.cat(chunks)
        from flash_attn import flash_attn_varlen_func

        if backend == "fa2_paged":
            table = self.table
        elif backend == "fa2_gather":
            table = None
            k = k.flatten(0,1).index_select(0,self.dense_slots)
            v = v.flatten(0,1).index_select(0,self.dense_slots)
        else:
            raise ValueError(f"unknown attention backend {backend}")
        return flash_attn_varlen_func(q,k,v,self.cu_q,self.cu_k,self.max_q,self.max_k,
                                     causal=True,softmax_scale=scale,block_table=table)


def forward_packed(model, pool, batch, backend):
    """Forward all packed Queries through every causal layer; publish only private KV."""
    if model.config.model_type != "qwen3":
        raise ValueError("packed forward is pinned to full-attention Qwen3")
    model_body = model.model
    hidden = model_body.embed_tokens(batch.ids)[None]
    cos,sin = model_body.rotary_emb(hidden,batch.positions)
    for layer,(k,v) in zip(model_body.layers,pool.layers,strict=True):
        with torch.profiler.record_function("packed.qkv_norm_rope"):
            residual = hidden
            normalized = layer.input_layernorm(hidden)
            attn = layer.self_attn
            shape = (1,batch.ids.numel(),-1,attn.head_dim)
            q = attn.q_norm(attn.q_proj(normalized).view(shape)).transpose(1,2)
            new_k = attn.k_norm(attn.k_proj(normalized).view(shape)).transpose(1,2)
            new_v = attn.v_proj(normalized).view(shape)[0]
            q,new_k = apply_rotary_pos_emb(q,new_k,cos,sin)
        with torch.profiler.record_function("packed.write_private"):
            k.flatten(0,1).index_copy_(0,batch.slots,new_k[0].transpose(0,1))
            v.flatten(0,1).index_copy_(0,batch.slots,new_v)
        with torch.profiler.record_function("packed.attention"):
            out = batch.attention(q[0].transpose(0,1).contiguous(),k,v,attn.scaling,backend)
        with torch.profiler.record_function("packed.ffn"):
            hidden = residual + attn.o_proj(out.reshape(1,batch.ids.numel(),-1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return model_body.norm(hidden)
