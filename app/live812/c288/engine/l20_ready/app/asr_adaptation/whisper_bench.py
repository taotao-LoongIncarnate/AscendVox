"""Shared decoder settings and mandatory owner callback."""
import argparse, math
from pathlib import Path
from whisper_backend import FAMILIES, CARDS, backend_for

def bench(*_):
    raise RuntimeError("missing online owner callback")

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=FAMILIES,required=True)
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--private-lock',type=Path)
    p.add_argument('--ct2-dir',type=Path)
    p.add_argument('--ct-compute',choices=('int8','int8_float16','float16','float32'))
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--card',choices=CARDS,required=True)
    p.add_argument('--dtype',choices=('float16','float32'))
    p.add_argument('--mode',choices=('whole','stream'),required=True)
    p.add_argument('--attention',choices=['eager','sdpa'],default='eager')
    p.add_argument('--short',action='store_true')
    p.add_argument('--no-cache',action='store_true')
    p.add_argument('--graph',action='store_true')
    p.add_argument('--graph-limit',type=int,default=4)
    p.add_argument('--fp32-norm',action='store_true')
    p.add_argument('--sync-stages',action='store_true')
    p.add_argument('--stable-only',action='store_true')
    p.add_argument('--vad-db',type=float)
    p.add_argument('--trace',action='store_true')
    p.add_argument('--id',dest='ids',action='append',default=[])
    for name,d in [('threads',3),('max-tokens',256),('check-every',1),('concurrency',8),
           ('batch-size',4),('wait-ms',5),('refresh-ms',1000),('warmup',50),('requests',1000),
           ('min-seconds',0),('seed',1217)]:
        p.add_argument('--'+name,type=int,default=d)
    p.add_argument('--rate',type=float,default=0,help='arrivals/s, 0=closed loop')
    return p

def validate(a):
    a.dtype=a.dtype or ('float32' if a.card=='CPU' else 'float16')
    if min(a.threads,a.requests,a.batch_size,a.concurrency,a.refresh_ms,a.check_every,a.graph_limit)<1 or \
        min(a.rate,a.wait_ms,a.warmup,a.min_seconds)<0 or not math.isfinite(a.rate) or \
        not 1<=a.max_tokens<=444 or a.refresh_ms%200:
        raise ValueError('invalid settings; use a positive 200 ms refresh multiple')
    if a.graph and a.card=='CPU': raise ValueError('graph requires a card')
    if a.ct2_dir and (a.short or a.no_cache or a.graph or a.fp32_norm or
                    backend_for(a.card)=='npu' or a.check_every!=1 or a.attention!='eager'):
        raise ValueError('invalid CT2/device options')
    if a.ct_compute and not a.ct2_dir:raise ValueError('--ct-compute requires --ct2-dir')
    if a.mode=='whole' and (a.stable_only or a.vad_db is not None):raise ValueError('stream-only option')
