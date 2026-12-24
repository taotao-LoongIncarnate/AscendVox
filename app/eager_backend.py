"""Explicit full-window, single-owner compatibility mode using the existing Whisper backend."""
from concurrent.futures import Future
from types import SimpleNamespace
from pathlib import Path
import os, signal, sys, threading, time
from model_runtime import ROOT
from model_shape import require, emit

from functools import lru_cache

@lru_cache(maxsize=1)
def cpu_linear_class():
    """FP16 storage with float32 GEMM on hosts without native FP16 support."""
    import torch
    class PortableLinear(torch.nn.Linear):
        def forward(self, x):
            return torch.nn.functional.linear(
                x.float(), self.weight.float(), None if self.bias is None else self.bias.float()
            ).to(x.dtype)
    return PortableLinear

def backend(ctx):
    sys.path.insert(0,str(ROOT/'kit/app/fullserve157'))
    from _full157.whisper_backend import Backend
    cpu=ctx.plan['device']=='cpu'
    model=Backend(SimpleNamespace(card='CPU' if cpu else '910B3',model_dir=ctx.snap,model=ctx.key,
                       threads=getattr(ctx,'threads',4),dtype=ctx.plan["dtype"],
                       attention=getattr(ctx,'attention','sdpa' if cpu else 'eager'),no_cache=False,short=False,
                       ct2_dir=None,fp32_norm=False,graph=False,sync_stages=True,check_every=1,max_tokens=ctx.geom.steps))
    if cpu:
        # Portable reference on AVX2 hosts. No persistent second float32 model or customer code.
        if getattr(ctx,'attention','sdpa')=='eager':
            # The timestamp decoder needs actual attention matrices. The encoder does not.
            from copy import copy
            for layer in model.enc.layers:
                attn=layer.self_attn
                attn.config=copy(attn.config)
                attn.config._attn_implementation='sdpa'
        t=model.torch
        linear=cpu_linear_class()
        for m in model.model.modules():
            if type(m) is t.nn.Linear:
                # Keep the same tied Parameters. Per-instance calibration overrides
                # are removed by the tuner, restoring this class's forward.
                m.__class__=linear
    return model

class One:
    def __init__(self,ctx,owner):
        self.ctx=ctx
        self._engine=owner
        owner.host_stages184=()
        self.calls=0
    def transcribe(self,pcm,lang):
        require(lang in self.ctx.spec["prompts"] and 0<len(pcm)<=960000 and not len(pcm)%2,"invalid request")
        rows,_=self._engine.infer([SimpleNamespace(pcm=pcm,lang=lang,duration=len(pcm)/32000)])
        row=rows[0]
        require(row['prompt']==self.ctx.spec['prompts'][lang] and not row['auto_language'] and
                all(0<=i<self.ctx.spec['vocab'] and i not in self.ctx.spec['suppress'] and i!=self._engine.eos
                    for i in row['tokens']),"output or prompt contract failed")
        self.calls+=1
        return {k:row[k] for k in ('text','eos','tokens')}
    def submit(self,pcm,lang,rid):
        f=Future()
        t=time.monotonic_ns()
        result=self.transcribe(pcm,lang)
        ok=result['eos']
        f.set_result((200 if ok else 422,None if ok else 'no_eos',result,t,t,time.monotonic_ns()))
        return 0,f

def offline(ctx,owner,orders,start):
    import offline752
    out=ctx.run/'outputs'
    out.mkdir()
    broker=SimpleNamespace(owners=[owner],prep=SimpleNamespace(count=0))
    cfg=dict(languages=ctx.plan['languages'])
    result=dict(**ctx.evidence(),engine='eager',orders=[],start_ns=start,stopped_cleanly=False,ready_ns=time.monotonic_ns())
    halt=threading.Event()
    try:
        for i,path in enumerate(orders):
            result["orders"].append(offline752.process(broker,cfg,path,"serial",out,i,halt,start))
        result["stopped_cleanly"]=True
        return 2 if any(r['failed'] for r in result['orders']) else 0
    finally:
        result.update(calls=owner.calls,exit_ns=time.monotonic_ns())
        emit(ctx.run/'summary.json',result)

def online(ctx,owner,ports,start):
    sys.path.insert(0,str(ROOT/'kit/app'))
    import serve142 as web
    server=web.Owner(dict(mode='eager',languages=ctx.plan['languages'],max_samples=480000,queue_capacity=20,
                        max_connections=64,queue_timeout_ms=30000,idle_timeout_s=120))
    server.lane='shared'
    server.retain_stamps=False
    sockets=[]
    listeners=[]
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_:setattr(server,'requested',True))
    meta=dict(**ctx.evidence(),pid=os.getpid(),mode='eager',languages=ctx.plan['languages'],
              first_word642=False,protocol='POST /v1/transcribe',stopped_cleanly=False)
    try:
        for port in ports: sockets.append(web.HTTP(server,port))
        server.accepting=True
        for socket in sockets:
            t=threading.Thread(target=socket.serve_forever,args=(.05,))
            t.start()
            listeners.append(t)
        meta.update(ports=[s.server_port for s in sockets],ready_ms=(time.monotonic_ns()-start)/1e6)
        web.save(ctx.run/'ready.json',meta)
        print("ASR_READY",meta["ports"],ctx.key,flush=True)
        server.work(owner,ctx.run/'STOP')
        meta["stopped_cleanly"]=not server.failed
        return int(bool(server.failed))
    finally:
        server.accepting=False
        for i,s in enumerate(sockets):
            if i<len(listeners):
                s.drain()
                listeners[i].join()
            else: s.server_close()
        web.save(ctx.run/'exit.json',dict(meta,calls=owner.calls,counts=server.stats(),failure=server.failed))

def execute(ctx,task,orders,ports,start):
    ctx.run.mkdir(parents=True,mode=0o700,exist_ok=False)
    ctx.begin(ctx.run)
    loaded=backend(ctx)
    tuned=False
    try:
        if getattr(ctx,'tuning',{}):
            from calibration import apply
            apply(ctx,loaded,**ctx.tuning)
            tuned=True
        if task=='calibrate': return 0
        owner=One(ctx,loaded)
        if task=='offline': return offline(ctx,owner,orders,start)
        return online(ctx,owner,ports,start)
    finally:
        if tuned:
            import calib813
            emit(ctx.run/'calibration-final.json',calib813.status(loaded))
