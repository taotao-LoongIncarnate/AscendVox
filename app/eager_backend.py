"""Explicit full-window, single-owner compatibility mode using the existing Whisper backend."""
from concurrent.futures import Future
from contextlib import contextmanager
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import os, sys, threading, time
from model_runtime import ROOT
from model_shape import require, emit

from functools import lru_cache

from models.whisper.spectral import MODES as SPECTRAL
from models.whisper.short_window import DFT_FRAMES, uses_short_dft

CPU_TRIALS = ("full", "compact", "prefetch", "compact-prefetch")
FRONTENDS = CPU_TRIALS + SPECTRAL


def frontend_mode():
    mode = os.environ.get("ASCENDVOX_EAGER_FRONTEND", "full")
    require(mode in FRONTENDS, "ASCENDVOX_EAGER_FRONTEND must be one of " + ", ".join(FRONTENDS))
    return mode


def check_frontend(evidence, *, online=False):
    """Verify actual feature work separately from the fixed 3000-frame encoder input."""
    mode, calls = evidence["execution_plan"]["eager_frontend"], evidence["calls"]
    actual = evidence["frontend"]
    frames, compact = actual["computed_frames"], actual["compact_rows"]
    require(mode in FRONTENDS and actual["mode"] == mode
            and (mode != "npu-dft" or evidence["execution_plan"].get("device") == "910B3")
            and type(calls) is int and type(actual["rows"]) is int and calls == actual["rows"] >= 0
            and type(compact) is int and 0 <= compact <= calls and type(frames) is int,
            "eager feature counts or mode differ")
    if uses_short_dft(evidence["execution_plan"]):
        require(frames == calls*DFT_FRAMES and compact == calls, "short DFT work differs")
    else:
        require((mode.startswith("compact") or compact == 0)
                and 64*compact <= calls*3000-frames <= (3000-120)*compact
                and (calls*3000-frames) % 64 == 0, "eager feature counts or mode differ")
    prepared = actual["prepared_rows"]
    require(type(prepared) is int and 0 <= prepared <= calls, "invalid prepared CPU row count")
    if not online or not mode.endswith("prefetch"):
        require(prepared == 0, "unexpected CPU prefetch")
    if online:
        done = evidence["counts"].get("backend_rows", 0)
        require(type(done) is int and done == calls, "CPU features differ from online assignments")
        from serving.prefetch import check_counts
        check_counts(evidence["counts"], mode.endswith("prefetch"), evidence["batch_size"], prepared)
    else:
        sizes = [order["count"] for order in evidence["orders"]]
        require(all(type(n) is int and n > 0 for n in sizes) and sum(sizes) == calls,
                "CPU features differ from offline orders")
    return actual


def cpu_cache_limit():
    """Limit private FP32 copies kept by this CPU model owner. Zero disables reuse."""
    raw=os.environ.get("ASCENDVOX_CPU_CACHE_MIB","128")
    require(raw.isascii() and raw.isdecimal() and len(raw)<=4 and int(raw)<=1024,
            "ASCENDVOX_CPU_CACHE_MIB must be an integer between 0 and 1024")
    return int(raw)<<20

@lru_cache(maxsize=1)
def cpu_linear_class():
    """FP16 storage with float32 GEMM on hosts without native FP16 support."""
    import torch
    import weakref
    class PortableLinear(torch.nn.Linear):
        _keep_float=False
        _float_cache=None

        def _apply(self, fn, recurse=True):
            self._float_cache=None
            return super()._apply(fn,recurse=recurse)

        def _weights(self):
            w,b=self.weight,self.bias
            if (not self._keep_float or self.training or not torch.is_inference_mode_enabled()
                    or w.device.type!="cpu" or w.dtype!=torch.float16
                    or w.is_inference() or (b is not None and b.is_inference())):
                self._float_cache=None
                return w.float(),None if b is None else b.float()
            # In-place updates bump _version. Parameter replacement or a storage
            # change must also invalidate even when the new version starts at zero.
            key=(w._version,w.data_ptr(),None if b is None else (b._version,b.data_ptr()))
            saved=self._float_cache
            if (saved is None or saved[0]!=key or saved[3]() is not w
                    or (b is not None and saved[4]() is not b)):
                self._float_cache=saved=None
                saved=(key,w.detach().float(),None if b is None else b.detach().float(),
                       weakref.ref(w),None if b is None else weakref.ref(b))
                self._float_cache=saved
            return saved[1],saved[2]

        def forward(self, x):
            weight,bias=self._weights()
            return torch.nn.functional.linear(x.float(),weight,bias).to(x.dtype)
    return PortableLinear

def prepare_cpu_linear(model,limit):
    """Keep tied FP16 parameters. Prefer the per-token head, then decoder layers."""
    import torch
    linear=cpu_linear_class()
    for m in model.modules():
        if type(m) is torch.nn.Linear:
            m.__class__=linear
    used=0
    for m in (model.proj_out,*model.model.decoder.modules()):
        if type(m) is not linear: continue
        m._float_cache=None
        need=4*(m.weight.numel()+(0 if m.bias is None else m.bias.numel()))
        m._keep_float=used+need<=limit
        if m._keep_float: used+=need
    return used

def backend(ctx):
    sys.path.insert(0,str(ROOT/'kit/app/fullserve157'))
    from _full157.whisper_backend import Backend
    cpu=ctx.plan['device']=='cpu'
    model=Backend(SimpleNamespace(card='CPU' if cpu else '910B3',model_dir=ctx.snap,model=ctx.key,
                       threads=getattr(ctx,'threads',4),dtype=ctx.plan["dtype"],
                       attention=getattr(ctx,'attention','sdpa' if cpu else 'eager'),no_cache=False,short=False,
                       ct2_dir=None,fp32_norm=False,graph=False,sync_stages=True,
                       check_every=ctx.plan.get("eos_interval",1),record_eos_work="eos_interval" in ctx.plan,
                       max_tokens=ctx.plan["max_tokens"]))
    if cpu:
        # Portable CPU reference. The cache is local to inference-only decoder modules.
        if getattr(ctx,'attention','sdpa')=='eager':
            # The timestamp decoder needs actual attention matrices. The encoder does not.
            from copy import copy
            for layer in model.enc.layers:
                attn=layer.self_attn
                attn.config=copy(attn.config)
                attn.config._attn_implementation='sdpa'
        model.cpu_cache_bytes=(0 if ctx.plan["dtype"]=="float32" else
                               prepare_cpu_linear(model.model,ctx.plan.get("cpu_cache_limit_bytes",0)))
    if ctx.plan.get("eager_frontend") in SPECTRAL:
        from models.whisper.spectral import install
        install(model, ctx.plan["eager_frontend"], short_dft=uses_short_dft(ctx.plan))
    return model

class One:
    def __init__(self,ctx,owner):
        self.ctx=ctx
        self._engine=owner
        owner.host_stages184=()
        self.calls=0
        self.widths=Counter()
        self.stage_ms=Counter()
        self.encoder_work=None
        self.fixed_decoder=None
        from models.whisper.greedy import DecoderWork
        self.decoder_work=DecoderWork(ctx.plan) if "eos_interval" in ctx.plan else None
        self.eager_frontend=ctx.plan.get("eager_frontend","full")
        require(self.eager_frontend in FRONTENDS
                and self.eager_frontend==getattr(owner,"eager_frontend","full"),"wrong eager CPU frontend")
        self.computed_frames=self.compact_rows=self.prepared_rows=0
        self._suppressed=frozenset(self.ctx.spec['suppress'])

    def frontend_evidence(self):
        return dict(mode=self.eager_frontend,rows=self.calls,
                    computed_frames=self.computed_frames,compact_rows=self.compact_rows,
                    prepared_rows=self.prepared_rows)

    def _validate_row(self,row,lang):
        require(row['prompt']==self.ctx.spec['prompts'][lang] and row['auto_language'] is False
                and type(row['eos']) is bool and type(row['text']) is str and type(row['tokens']) is list
                and len(row['tokens'])<=self.ctx.plan['max_tokens']
                and all(type(i) is int and 0<=i<self.ctx.spec['vocab']
                        and i not in self._suppressed and i!=self._engine.eos for i in row['tokens']),
                "output or prompt contract failed")
        return {k:row[k] for k in ('text','eos','tokens')}

    def observed_batch(self,requests,indices,consume):
        """One synchronous callback on the same owner. Never retained between invocations."""
        vector=self.fixed_decoder.vector
        require(vector is not None and vector.observe is None and not self.fixed_decoder.active
                and self.ctx.plan.get("early_eos") in ("shadow","dispatch"),"invalid early EOS owner")
        def observe(rows,prompts,eos):
            require(eos==self._engine.eos and len(rows)==len(prompts)==len(requests),
                    "unexpected decoder row geometry")
            found={}
            for i in indices:
                seq=rows[i]
                if eos not in seq or seq[0]==eos:
                    continue
                tokens=list(seq[:seq.index(eos)])
                text=self._engine.tok.decode(tokens,skip_special_tokens=True).strip()
                if text:
                    row=dict(tokens=tokens,eos=True,text=text,prompt=prompts[i],auto_language=False)
                    found[i]=self._validate_row(row,requests[i][1])
            consume(found)
        vector.observe=observe
        try:
            return self.transcribe_batch(requests)
        finally:
            vector.observe=None

    def transcribe_batch(self,requests):
        """A single model invocation with one full, independent prompt per row."""
        return self._batch(requests,None)

    def warmup(self, stop, now):
        """Reuse this engine, with separate accounting and no live or persistent KV."""
        from serving.warmup import POLICY, samples
        plan=self.ctx.plan
        require(plan.get("online_warmup")==POLICY and not getattr(self.ctx,"tuning",{})
                and not self.calls and not self.widths and not self.computed_frames,
                "warmup requires an unused plain online owner")
        begin=now()
        preview=One(self.ctx,self._engine)
        # The patched attention records into the same tracker throughout the
        # lifetime of this owner. Retire warmup counters before opening either port.
        preview.encoder_work=self.encoder_work
        language=plan["languages"][0]
        request=(bytes(samples(plan)*2),language)
        terminated=0
        for width in range(1,plan.get("batch_size",1)+1):
            if stop():
                raise RuntimeError("startup cancelled during online warmup")
            rows=preview.transcribe_batch([request]*width)
            terminated+=sum(r["eos"] for r in rows)
        self._engine.sync()
        if self.fixed_decoder is not None:
            self.fixed_decoder.mark_warm()
        proof={"encoder_work":self.encoder_work.mark_warm()} if self.encoder_work is not None else {}
        return dict(**proof,begin_ns=begin,end_ns=now(),language=language,samples_per_row=samples(plan),
                    calls=preview.calls,physical_widths={str(k):v for k,v in preview.widths.items()},
                    eos_rows=terminated)

    def make_cpu_preparer(self):
        require(self.eager_frontend.endswith("prefetch"),"CPU feature prefetch was not selected")
        return self._engine.make_cpu_preparer()

    def transcribe_prepared(self,requests,prepared):
        require(self.eager_frontend.endswith("prefetch") and prepared is not None,
                "invalid prepared CPU batch")
        return self._batch(requests,prepared)

    def _batch(self,requests,prepared):
        require(0<len(requests)<=self.ctx.plan.get("batch_size",1),"invalid physical batch width")
        inputs=[]
        for pcm,lang in requests:
            require(isinstance(pcm,bytes) and lang in self.ctx.spec["prompts"]
                    and 0<len(pcm)<=960000 and not len(pcm)%2,"invalid request")
            if "short_window" in self.ctx.plan:
                from models.whisper.short_window import check_samples
                check_samples(len(pcm)//2)
            inputs.append(SimpleNamespace(pcm=pcm,lang=lang,duration=len(pcm)/32000))
        if self.encoder_work is not None:
            self.encoder_work.start(len(inputs))
        special = self.eager_frontend in SPECTRAL
        if special:
            from models.whisper.spectral import Spectral
            extractor = self._engine.fe
            require(isinstance(extractor, Spectral) and extractor.mode == self.eager_frontend
                    and prepared is None, "wrong spectral owner or unexpected prepared features")
            previous = extractor.completed
        rows,stats=(self._engine.infer(inputs) if prepared is None else
                    self._engine.infer_prepared(inputs,prepared))
        if self.encoder_work is not None:
            self.encoder_work.finish()
        if special:
            require(self._engine.fe is extractor and extractor.completed == previous + 1,
                    "spectral feature extraction was bypassed or repeated")
            stats["computed_frames"] = extractor.last_frames
        frames=stats.get("computed_frames",3000)
        if uses_short_dft(self.ctx.plan):
            require(type(frames) is int and frames == DFT_FRAMES, "unexpected short DFT frame count")
        elif self.eager_frontend.startswith("compact"):
            require("computed_frames" in stats and type(frames) is int
                    and frames==self._engine.fe.frames(max(len(i.pcm)//2 for i in inputs)),
                    "compact CPU extraction missing or inconsistent")
        else:
            require(type(frames) is int and frames==3000,"unexpected compact CPU extraction")
        if getattr(self.ctx,"require_tuned",False):
            from calibration import all_hits
            from calib813 import status
            require(len(inputs)==1 and all_hits(status(self._engine),self.ctx.tuning["pin"],self.calls+1),
                    "selected calibration bypassed or reverted during inference")
        require(len(rows)==len(inputs) and type(stats.get("batch_size")) is int
                and stats['batch_size']==len(inputs),"wrong number of batch outputs")
        results=[]
        for row,query in zip(rows,inputs,strict=True):
            results.append(self._validate_row(row,query.lang))
        if self.decoder_work is not None:
            self.decoder_work.add(results,observed=stats.get("eos_work"))
        self.calls+=len(results)
        if prepared is not None:
            self.prepared_rows+=len(results)
        self.computed_frames+=frames*len(results)
        if frames<3000:
            self.compact_rows+=len(results)
        self.widths[len(inputs)]+=1
        self.stage_ms.update({key:stats[key] for key in ("features_ms","transfer_ms","encoder_ms","decoder_ms",
                                                       "output_ms","batch_ms") if key in stats})
        return results
    def transcribe(self,pcm,lang):
        return self.transcribe_batch([(pcm,lang)])[0]
    def submit(self,pcm,lang,rid):
        import hashlib
        f=Future()
        t=time.monotonic_ns()
        result=self.transcribe(pcm,lang)
        # Bind the offline native reference to the bytes actually decoded.
        result['pcm_sha256']=hashlib.sha256(pcm).hexdigest()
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
    result["plain_eager"]=not bool(getattr(ctx,"tuning",{}))
    halt=threading.Event()
    width=ctx.plan.get("batch_size",1)
    try:
        for i,path in enumerate(orders):
            result["orders"].append(offline752.process(broker,cfg,path,"duration" if width>1 else "serial",
                                                       out,i,halt,start,batch_size=width))
        result["stopped_cleanly"]=True
        return 2 if any(r['failed'] for r in result['orders']) else 0
    finally:
        result.update(calls=owner.calls,physical_widths={str(k):v for k,v in owner.widths.items()},stage_ms=dict(owner.stage_ms),
                      frontend=owner.frontend_evidence(),exit_ns=time.monotonic_ns())
        if owner.decoder_work is not None:
            result["decoder_work"]=owner.decoder_work.summary()
        if owner.encoder_work is not None:
            result["encoder_work"]=owner.encoder_work.evidence()
        if owner.fixed_decoder is not None:
            result["fixed_decoder"]=owner.fixed_decoder.evidence()
        # Validate the canonical JSON-shaped counters before publishing a
        # clean close. A failed check still leaves an unambiguous failure record.
        try:
            if result["stopped_cleanly"] and owner.encoder_work is not None:
                from models.whisper.encoder_attention import validate_work as check_encoder
                check_encoder(ctx.plan,result)
            if result["stopped_cleanly"] and owner.fixed_decoder is not None:
                from models.whisper.fixed_decoder import validate_work
                validate_work(ctx.plan,result)
        except BaseException:
            result["stopped_cleanly"]=False
            raise
        finally:
            emit(ctx.run/'summary.json',result)

def online(ctx,owner,ports,start):
    sys.path.insert(0,str(ROOT/'kit/app'))
    import serve142 as web
    from serving.eager import online as serve_eager
    return serve_eager(web,ctx,owner,ports,start,batch_size=ctx.plan.get("batch_size",1))

@contextmanager
def open_owner(ctx,task):
    """Keep calibration and any graph/attention contexts active only while this owner is used."""
    ctx.run.mkdir(parents=True,mode=0o700,exist_ok=False)
    ctx.begin(ctx.run)
    loaded=backend(ctx)
    tuned=False
    try:
        if getattr(ctx,'tuning',{}):
            from calibration import apply,all_hits
            installed=apply(ctx,loaded,**ctx.tuning)
            tuned=True
            if getattr(ctx,"require_tuned",False):
                require(all_hits(installed,ctx.tuning["pin"],0),"selected calibration unavailable at load")
        if task=='calibrate':
            yield None
            return
        owner=One(ctx,loaded)
        from contextlib import ExitStack
        with ExitStack() as stack:
            if "decoder_trial" in ctx.plan:
                from models.whisper.fixed_decoder import install as bind_decoder
                require(not tuned,"fixed decoder requires plain eager")
                owner.fixed_decoder=stack.enter_context(bind_decoder(ctx,loaded))
            if "encoder_trial" in ctx.plan:
                from models.whisper.encoder_attention import install
                require(task in ("online","offline") and not tuned, "encoder trials require plain eager")
                owner.encoder_work=stack.enter_context(install(ctx.plan,loaded,ctx.geom))
            yield owner
    finally:
        if tuned:
            import calib813
            emit(ctx.run/'calibration-final.json',calib813.status(loaded))


def execute(ctx,task,orders,ports,start):
    with open_owner(ctx,task) as owner:
        if task=='calibrate':
            return 0
        if task=='offline':
            return offline(ctx,owner,orders,start)
        return online(ctx,owner,ports,start)
