"""Loopback and CPU correctness checks for admission and causal replay."""
import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
import time

from src.coding.isal import Codec
from src.storage.persistent import persistent_nodes
from src.storage.read_policy import layout, retrieve


async def socket_checks(codec, payloads, decode, emit):
    for case, absent_ids, delays, corrupt in (
        ("original_before_admission", (), {0: 65}, None),
        ("parity_before_admission", (0, 1), {4: 65, 5: 75}, None),
        ("insufficient", (0, 1, 2), {}, None),
        ("corrupt_parity", (0, 1), {4: 65, 5: 75}, 4),
        ("original_after_admission", (), {0: 220}, None),
    ):
        for method in ("query_hole", "delayed"):
            nodes, (obj,), _ = layout(codec, [payloads], method, 917, "cpu-fixture")
            hosts = [part[0] for part in obj.placements]
            slow = {hosts[i]: delay for i, delay in delays.items() if i < len(hosts)}
            absent = {hosts[i] for i in absent_ids}
            if corrupt is not None and corrupt < len(hosts):
                node = hosts[corrupt]
                payload = nodes[node][corrupt]
                nodes[node][corrupt] = payload[:-1] + bytes((payload[-1] ^ 255,))
            async with persistent_nodes(nodes) as lanes:
                for retain in (False, True):
                    read = await retrieve(lanes, codec, obj, method, slow, absent, timeout_ms=35,
                                          hedge_ms=4, retain_until_admission=retain)
                    provisional = len(read.originals)
                    await asyncio.sleep(.100)
                    bind = read.bind_at_admission() if retain else {}
                    snapshot = read.originals.copy()
                    receipts = await read.drain()
                    assert snapshot == read.originals and all(v == payloads[i] for i,v in snapshot.items())
                    try:
                        read.bind_at_admission()
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("request permitted a second bind")
                    expected = {
                        "original_before_admission": 4,
                        "parity_before_admission": 4 if method == "delayed" else 2,
                        "insufficient": 1,
                        "corrupt_parity": 2,
                        "original_after_admission": 4 if method == "delayed" else 3,
                    }[case]
                    emit(type="transport_gate",case=case,method=method,retain=retain,
                         provisional=provisional,final=len(snapshot),expected_if_late=expected,
                         **decode(snapshot),
                         parity_decoded=read.decoded,bind=bind,transfers=receipts)
                    if retain:
                        assert len(snapshot) == expected, (case, method, len(snapshot), expected)
                        if case == "original_before_admission":
                            assert read.decoded == 0, "late raw should supersede provisional parity"


def model_checks(emit):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from scripts.phase25_drift import rel_error
    from src.kv_cache.batch_replay import prepare, run_prepared
    from src.kv_cache.progressive import LayerReplayCache
    from src.kv_cache.replay import (CacheIdentity, cache_pairs, dynamic_cache, replay,
                                     replay_forward, validate_replay)

    torch.set_num_threads(1)
    torch.manual_seed(30583)
    cfg = Qwen3Config(vocab_size=512, hidden_size=128, intermediate_size=192,
                      num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32)
    cfg._attn_implementation = "sdpa"
    positions = ([20,21,22,55,56], [7,8,21,45,51,58,59,60])
    with torch.inference_mode():
        for dtype in (torch.float32,torch.bfloat16):
            model = Qwen3ForCausalLM(cfg).eval().to(dtype)
            ids = torch.randint(0, cfg.vocab_size, (2,96))
            cases = []
            pristine = []
            for row, pos in zip(ids,positions):
                prompt = row.unsqueeze(0)
                cache = cache_pairs(model.model(input_ids=prompt, use_cache=True).past_key_values)
                source = tuple(tuple(t.clone().index_fill_(-2,torch.tensor(pos),0)
                                     for t in pair) for pair in cache)
                cases.append((prompt, source, pos, CacheIdentity.of("fixture-30583", prompt, dtype)))
                pristine.append(cache)
            serial = [replay(model,t,p,s,i,i) for t,p,s,i in cases]
            timings = []
            for width in (8,16,32):
                for _ in range(4):
                    start = time.perf_counter()
                    workspace, query = prepare(model,cases,width)
                    batch = run_prepared(model,workspace,query)
                    timings.append((width,(time.perf_counter()-start)*1000))
                for i,(_,src,pos,_) in enumerate(cases):
                    retained = list(sorted(set(range(ids.shape[1]))-set(pos)))
                    restored = tuple(tuple(t[i:i+1] for t in pair) for pair in batch)
                    assert all(torch.equal(a[...,retained,:],b[...,retained,:]) for ap,bp
                               in zip(src,restored) for a,b in zip(ap,bp))
                    error = max(rel_error(a[...,pos,:],b[...,pos,:]) for ap,bp
                                in zip(serial[i],restored) for a,b in zip(ap,bp))
                    full_error = max(rel_error(a[...,pos,:],b[...,pos,:]) for ap,bp
                                     in zip(pristine[i],restored) for a,b in zip(ap,bp))
                    emit(type="batch_gate",dtype=str(dtype), pad=width,row=i,serial_relative_l2=error,
                         full_relative_l2=full_error, untargeted_exact=True,
                         median_ms=median(ms for pad,ms in timings if pad==width))
                    assert error < (.025 if dtype==torch.bfloat16 else 1e-5)
            for item,reference in zip(cases,serial):
                prompt, src, pos, identity = item
                indices = validate_replay(model,prompt,src,pos,identity,identity)
                for group in (1,2,4):
                    loaded = {}
                    load_order = []
                    def loader(index):
                        if index not in loaded:
                            batch_layers = list(range(index,min(index+group,len(src))))
                            loaded.update((j,tuple(t.clone() for t in src[j])) for j in batch_layers)
                            load_order.extend(batch_layers)
                        return loaded.pop(index)
                    restored = replay_forward(model,prompt,indices,LayerReplayCache(loader,indices))
                    exact = all(torch.equal(a,b) for ap,bp in zip(reference,restored) for a,b in zip(ap,bp))
                    emit(type="progressive_gate",dtype=str(dtype),layer_group=group,load_order=load_order,
                         matches_serial_byte_exactly=exact)
                    assert exact and load_order == list(range(4))
        payload = pristine[0]
        starts = (4,20,36,56)
        shards = [torch.stack([torch.stack([t[...,lo:lo+4,:] for t in layer]) for layer in payload])
                  .view(torch.uint8).numpy().tobytes() for lo in starts]
        prompt = ids[:1]
        suffix = torch.tensor([[109,401]])
        identity = CacheIdentity.of("fixture-30583",prompt,torch.bfloat16)
        expected = model(input_ids=suffix,past_key_values=dynamic_cache(payload),use_cache=True).logits
        dirty = [i for start in starts for i in range(start,start+4)]
        blank = tuple(tuple(t.clone().index_fill_(-2,torch.tensor(dirty),0)
                            for t in pair) for pair in payload)

        @torch.inference_mode()
        def decode(selected):
            buffers = tuple(tuple(t.clone() for t in pair) for pair in blank)
            holes = []
            for i,lo in enumerate(starts):
                if i not in selected:
                    holes.extend(range(lo,lo+4))
                    continue
                shape = (len(buffers),2,1,2,4,cfg.head_dim)
                recovered = torch.frombuffer(bytearray(selected[i]), dtype=torch.bfloat16).reshape(shape)
                for layer,pair in enumerate(buffers):
                    for j,tensor in enumerate(pair):
                        tensor[...,lo:lo+4,:].copy_(recovered[layer,j])
            if holes:
                buffers = replay(model,prompt,buffers,holes,identity,identity)
            logits = model(input_ids=suffix,past_key_values=dynamic_cache(buffers),use_cache=True).logits
            exact = torch.equal(expected,logits)
            if not holes:
                assert exact, "exact install changed matched decode"
            return dict(replayed_tokens=len(holes),matched_decode_exact=exact,
                        matched_top1=torch.equal(expected.argmax(-1),logits.argmax(-1)),
                        logit_inf=float((expected.float()-logits.float()).abs().max()))

        return shards,decode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--commit",required=True)
    args = p.parse_args()
    start = time.perf_counter()
    with args.output.open("x") as raw:
        def emit(**row):
            raw.write(json.dumps(row,allow_nan=False)+"\n")
            raw.flush()
        emit(type="meta",commit=args.commit,resource="CPU",seed=30583,check="synthetic tiny Qwen3")
        payloads,decode = model_checks(emit)
        asyncio.run(socket_checks(Codec(args.library,6,4),payloads,decode,emit))
        emit(type="end",wall_s=time.perf_counter()-start)


if __name__ == "__main__":
    main()
