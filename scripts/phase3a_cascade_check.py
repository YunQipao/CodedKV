"""Check split softmax on a complete shared prefix plus private causal tails."""
import argparse
import json
from pathlib import Path

import torch


def part(q, k, v, allowed=None):
    scores = (q.float() @ k.float().transpose(-2,-1))/q.shape[-1]**.5
    if allowed is not None:
        scores.masked_fill_(~allowed, float("-inf"))
    finite = torch.isfinite(scores).any(-1, keepdim=True)
    lse = scores.logsumexp(-1, keepdim=True)
    weights = (scores-torch.where(finite,lse,0.)).exp()
    return weights @ v.float(), lse


def run():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(63811)
    batch, heads, width, prefix, tail = 4, 4, 32, 512, 64
    records = []
    for dtype in (torch.float32,torch.bfloat16):
        def rand(*shape):
            return torch.randn(shape,generator=generator).to(dtype)
        q = rand(batch,heads,4,width)
        ks, vs = (rand(1,heads,prefix,width) for _ in range(2))
        kt, vt = (rand(batch,heads,tail,width) for _ in range(2))
        # The first Query of each row is the last shared-prefix token.
        positions = torch.tensor([[-1,7,31,48],[-1,12,21,60],[-1,2,16,53],[-1,6,44,62]])
        allowed = torch.arange(tail)[None,None,None,:] <= positions[:,None,:,None]
        reference,_ = part(q, torch.cat((ks.expand(batch,-1,-1,-1), kt),-2),
                           torch.cat((vs.expand(batch,-1,-1,-1), vt),-2),
                           torch.cat((torch.ones(batch,1,4,prefix,dtype=torch.bool),allowed),-1))
        left, la = part(q,ks,vs)
        right, ra = part(q,kt,vt,allowed)
        weights = torch.stack((la,ra)).softmax(0)
        merged = weights[0]*left+weights[1]*right
        error = (reference-merged).abs().max().item()
        records.append(dict(input_dtype=str(dtype),max_abs_error=error,
                            reference_is_fp32_accumulation=True,
                            duplicate_prefix_storage_bytes=(batch-1)*(ks.nbytes+vs.nbytes)))
        assert error < 1e-5
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    with args.output.open("x") as out:
        json.dump(dict(commit=args.commit,seed=63811,records=run()),out,indent=2)
        out.write("\n")
