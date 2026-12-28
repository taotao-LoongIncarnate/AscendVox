"""Paired CPU-only LM projection measurements. Never use these to select an NPU path."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter,process_time

import torch

p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument("--width",type=int,default=384,choices=(384,512,768,1024,1280))
p.add_argument("--vocab",type=int,default=51865,choices=(51864,51865,51866))
p.add_argument("--tokens",type=int,default=8)
p.add_argument("--threads",type=int,default=1)
a=p.parse_args()
if not 1<=a.tokens<=256 or not 1<=a.threads<=64:
    p.error("invalid profile length or thread count")
sys.path.insert(0,str(a.stage/"app"))
from eager_backend import cpu_linear_class

torch.manual_seed(236)
torch.set_num_threads(a.threads)
layer=cpu_linear_class()(a.width,a.vocab,bias=False,dtype=torch.float16).eval()
inputs=torch.randn(a.tokens,a.width,dtype=torch.float16)


@torch.inference_mode()
def measure(cached):
    layer._float_cache=None
    layer._keep_float=cached
    cpu,wall=process_time(),perf_counter()
    rows=[layer(x[None]) for x in inputs]
    elapsed=dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall)
    return torch.cat(rows),elapsed


reference,_=measure(False)
cases=[]
for order in ("AB","BA","BA","AB"):
    pair={}
    for arm in order:
        actual,pair[arm]=measure(arm=="B")
        if not torch.equal(actual,reference):
            raise ValueError("projection differs")
    cases.append(pair)
print(json.dumps(dict(width=a.width,vocab=a.vocab,tokens=a.tokens,threads=a.threads,
  compared_elements=reference.numel()*len(cases)*2,added_bytes=4*layer.weight.numel(),cases=cases,
  median_cpu_s={k:median(x[k]["cpu_s"] for x in cases) for k in "AB"},
  median_wall_s={k:median(x[k]["wall_s"] for x in cases) for k in "AB"}),sort_keys=True))
