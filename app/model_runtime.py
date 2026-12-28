"""Trusted per-process owner binding. No hot weight swaps or cross-model caches."""
from types import SimpleNamespace
from pathlib import Path
import os,sys,hashlib,json,platform,threading
from model_shape import ABI,PROMPT,SLOTS,Shape,identity,digest,require,emit,load,execution_plan
from model_registry import WEIGHTS,verify,regfile,tensor_header

from core.graph import Slots, runtime_key
from core.hardware import default_threads,host_resources
from core.memory import verify_planes

ROOT=Path(__file__).resolve().parent
_active=None
_load_lock=threading.RLock()
def is_registered(key):
    return _active is not None and _active.key==key
def get(key):
    require(is_registered(key),"no verified binding for requested model")
    return _active
def model_list(public):
    return list(public)+([] if _active is None else [_active.key])
def install(plans):
    if _active is not None:
        require(_active.key not in plans or plans[_active.key]==_active.legacy, "model name collision")
        plans[_active.key]=_active.legacy
    return plans

def activate(registry,run,device,engine,expected=None):
    global _active
    with _load_lock:
        require(_active is None, "one service model per process, drain and restart before switching")
        card,snap=verify(registry,expected)
        _active=Binding(card,snap,run,device,engine)
        return _active

def sdk_owner(ctx):
    """Bind only for the duration of loading an independent eager Python owner."""
    global _active
    from eager_backend import backend
    with _load_lock:
        require(_active is None and ctx.plan['engine']=='eager','live service in this process')
        previous=sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode=True
            _active=ctx
            return backend(ctx)
        finally:
            sys.dont_write_bytecode=previous
            _active=None

def stamp(p):
    s=regfile(p).stat()
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


def parameter_probe(source, actual, dtype, count, name):
    """Prove the live parameter retains the *exact* registered FP16 values."""
    require(len(source)==2*count and dtype in ("float16","float32"),"invalid parameter probe: "+name)
    expected=source
    if dtype=="float32":
        import numpy as np
        # Widen the reference instead of rounding live values back to FP16.
        expected=np.frombuffer(source,dtype="<f2").astype("<f4").tobytes()
    require(actual==expected,"parameter readback failed: "+name)
    return source


def bind_eager_options(plan, *, host=None, threads=None, attention=None, sdk=False):
    """Apply the same CPU and attention choices in file checks and the actual process."""
    if plan["engine"] != "eager":
        return plan
    from eager_backend import cpu_cache_limit, frontend_mode
    cpu = plan["device"] == "cpu"
    plan["eager_frontend"] = "sdk_windows" if sdk else frontend_mode()
    require(plan["eager_frontend"] != "npu-dft" or
            (plan["device"] == "910B3" and plan["dtype"] == "float16"),
            "npu-dft requires an FP16 910B3 eager owner")
    if attention is None:
        attention = "sdpa" if cpu else "eager"
    if threads is None:
        if cpu:
            default = default_threads(host if host is not None else host_resources())
            raw = os.environ.get("ASCENDVOX_CPU_THREADS", str(default))
            require(raw.isascii() and raw.isdecimal() and len(raw) <= 3 and 1 <= int(raw) <= 256,
                    "ASCENDVOX_CPU_THREADS must be an integer between 1 and 256")
            threads = int(raw)
        else:
            threads = 4
    if cpu:
        plan["cpu_cache_limit_bytes"] = 0 if plan["dtype"] == "float32" else cpu_cache_limit()
    encoder="sdpa" if cpu else attention
    if "encoder_trial" in plan:
        require(not sdk and plan["encoder_trial"]["eligible"],"unsupported eager encoder trial")
        encoder=plan["encoder_trial"]["kernel"]
    plan.update(encoder_attention=encoder, decoder_attention=attention, threads=threads)
    plan["graph_key"] = identity({k: v for k, v in plan.items() if k != "graph_key"})
    return plan


class Binding:
    def __init__(self,card,snap,run,device,engine,*,compute_type="float16"):
        self.card,self.snap,self.key,self.run=card,snap,card["model_id"],run
        self.files={snap/k:stamp(snap/k) for k in card["files"]}
        self.weight=snap/WEIGHTS
        self.plan=execution_plan(card,device,engine,compute_type=compute_type)
        self.spec=s=card["spec"]
        self.geom=g=Shape.parse(dict(s['geometry'],model_type='whisper'))
        self.legacy=dict(repo="local/merged-whisper",revision=self.key[4:],weights_sha256=card["files"][WEIGHTS],
                         layers=g.decoder_layers,full_frames=g.max_source_positions,max_positions=g.max_target_positions,
                         vocab=s['vocab'],eos=s['eos'],first=s['first'],prompts=s['prompts'],
                         suppress_count=len(s['suppress']),suppress_sha256=identity(s['suppress']))
        self.snapshot={k:self.legacy[k] for k in ('repo','revision','weights_sha256')}
        self.snapshot.update(model=self.key,tensor_count={"F16":card["tensor_count"]},stored_elements=card["elements"],
                             vocab_size=s['vocab'],file_count=len(self.files),encoder_layers=g.encoder_layers,
                             decoder_layers=g.decoder_layers,mel_bins=g.num_mel_bins)
        self.loaded=None
        self._graph_owners=Slots()
    def evidence(self):
        result=dict(model=self.key,execution_plan=self.plan,bound_model=self.loaded)
        if hasattr(self,'batch_decision'):
            result["batch_decision"]=self.batch_decision
        return result
    def configure_batch(self,task,request):
        from models.whisper.batches import choose_width, bind_width
        from core.memory import available_host_bytes, check_reserve
        from eager_backend import cpu_cache_limit
        require(not hasattr(self,"cache_key") and self.loaded is None,"owner already prepared")
        available=None
        cpu=self.plan["device"]=="cpu"
        if request=="auto":
            if cpu:
                available=available_host_bytes()
            else:
                import torch
                import torch_npu
                require(torch.npu.is_available() and torch.npu.device_count()==1,
                        "auto batch selection requires one visible NPU")
                torch.npu.set_device(0)
                available=check_reserve(torch.npu,1,0)
        width,self.batch_decision=choose_width(self.geom,self.card["elements"],self.plan,task,request,
                                                available,cpu_cache_limit() if cpu else 0)
        bind_width(self.plan,request,width)
        return width
    def same(self,folder):
        require(Path(folder).resolve(strict=True)==self.snap and
                all(stamp(k)==v for k,v in self.files.items()),"registered snapshot changed while in use")
        return self.snap,self.snapshot.copy()
    def check_weight(self,w):
        require(Path(w)==self.weight and stamp(self.weight)==self.files[self.weight],"weights outside the selected registration")
        return self.snap
    def prepare_inputs(self,*,sdk=False,npu_layout=None):
        # Keys take account of the compiled installation. Nothing is cached under a display name.
        from importlib.metadata import version
        plan=self.plan
        require(npu_layout is None or (sdk and plan["device"] == "910B3"),"unexpected SDK layout policy")
        host=host_resources()
        if plan['engine']=='eager':
            bind_eager_options(plan,host=host,sdk=sdk,threads=getattr(self,"threads",None),
                               attention=getattr(self,"attention",None))
            self.threads,self.attention=plan["threads"],plan["decoder_attention"]
        runtime=dict(host=host,python=platform.python_version(),torch=version('torch'),transformers=version('transformers'),
                     tokenizers=version('tokenizers'),safetensors=version('safetensors'),
                     code_sha256=digest(ROOT/'SHA256SUMS'))
        if plan["device"]=='910B3':
            require(sys.version_info[:2]==(3,11) and sys.platform=='linux','910B3 requires Linux Python 3.11')
            runtime['torch_npu']=version('torch-npu')
            require(runtime['torch_npu'].split('+')[0]=='2.9.0' and runtime['torch'].split('+')[0]=='2.9.0' and
                    runtime['transformers']=='4.57.6','unsupported B3 software stack')
            if sdk:
                from models.whisper.encoder_attention import claim_sdk_layout
                with _load_lock:
                    claim_sdk_layout(plan,npu_layout)
            from device_runtime import npu_resources
            runtime["npu"]=npu_resources()
            if plan["dtype"]=="float32":
                from device_runtime import accelerator
                npu,_=accelerator()
                # Read process policy without changing other users of this SDK.
                flags={k:getattr(npu,k).allow_hf32 for k in ("matmul","conv")}
                require(all(type(v) is bool for v in flags.values()),"unknown NPU HF32 policy")
                runtime["npu_hf32"]=flags
        if plan['engine']=='direct':
            require((ROOT/'result/built.ok').is_file(), 'build with bash prepare.sh --with-direct')
            files={p.relative_to(ROOT).as_posix():digest(regfile(p)) for p in sorted(ROOT.rglob('*.so'))
                   if not p.is_relative_to(ROOT/'live812') and not p.is_symlink()}
            require({'result/libff692.so','build/libself174.so','tiles253.so'}<=files.keys(),
                    'direct kernels unavailable')
            proof=ROOT/'result/compiled.json'
            if proof.exists():
                proof=load(regfile(proof))
                require(proof['sources']==runtime['code_sha256'] and proof['binaries']==files,
                        'native build differs from the installed release')
            runtime['libraries']=files
        self.runtime=runtime
        self.cache_key=runtime_key('whisper', plan, runtime)
        return self

    def begin(self,root):
        require(Path(root).resolve()==self.run,"different execution root")
        emit(self.run/'metadata.json',dict(**self.evidence(),runtime=self.runtime,cache_key=self.cache_key))
    def claim_slot(self,slot):
        if "decoder_trial" in self.plan:
            from models.whisper.fixed_decoder import claim
            return claim(self,slot)
        require(self.plan["engine"]=="direct" and slot.engine.snapshot["model"]==self.key,"wrong graph owner")
        require(slot.length==self.geom.cache_len and slot.p==PROMPT and slot.b==1 and
                len(slot.cache.self_attention_cache.layers)==self.geom.decoder_layers and
                len(slot.cache.cross_attention_cache.layers)==self.geom.decoder_layers,"wrong graph capacity")
        slot.model_key=self._graph_owners.claim(self.cache_key, slot.cache)

    def audit_slots(self,holders):
        planes=[]
        for h in holders:
            s=h._slot
            self._graph_owners.verify(self.cache_key, s.cache, s.model_key)
            for kind,p in [('self',s.cache.self_attention_cache),('cross',s.cache.cross_attention_cache)]:
                expected=self.plan['cache'][kind]
                require(len(p.layers)==expected[0],"wrong number of KV layers")
                for layer in p.layers:
                    for a in (layer.keys,layer.values):
                        require(list(a.shape)==expected[2:] and a.dtype==s.engine.dtype,"physical KV mismatch")
                        planes.append(a.data_ptr())
        require(len(holders)==self.plan["slots"], "wrong number of slots")
        verify_planes(planes, self.geom.kv_planes, len(holders))
        emit(self.run/'capture.json',dict(cache_key=self.cache_key,model_id=self.key,slots=len(holders),
             kv_planes=len(planes),dimensions=self.plan['cache'],graphs=self.plan['graphs'],operators=self.plan['operators']))

    def load_model(self,root,model_type,owner):
        require(self.loaded is None, "model owner already initialized")
        self.same(root)
        require(self.spec['vocab']==len(owner.vocab) and owner.eos==self.spec['eos'],"changed tokenizer")
        owner.registered_prompts={}
        for lang,values in self.spec["prompts"].items():
            controls=["<|startoftranscript|>"]
            if self.spec.get("multilingual",True):
                controls.extend(("<|"+lang+"|>","<|transcribe|>"))
            controls.append("<|notimestamps|>")
            prompt=[owner.vocab[k] for k in controls]
            require(prompt==values, "actual prompt differs from approved prompt")
            owner.registered_prompts[lang]=prompt
        owner.suppress=self.spec['suppress'][:]
        owner.first=self.spec['first'][:]
        require(owner.dtype==getattr(owner.torch,self.plan["dtype"]) and
                owner.device==("cpu" if self.plan["device"]=="cpu" else "npu"), "device policy mismatch")
        # Explicit class plus sanitized data-only model directory. Never execute customer Python.
        model,info=model_type.from_pretrained(str(root),dtype=owner.dtype,attn_implementation=owner.args.attention,
            use_safetensors=True,local_files_only=True,output_loading_info=True)
        for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
            require(not info.get(k),"weight load is not exact: "+k)
        model=model.eval().to(owner.device)
        size=self.geom.check_model(model,self.spec,owner.torch,owner.dtype,owner.device)
        # Compare real loaded tensor bytes at the input, both stacks and the output.
        # Whole-file identity has already been checked; these probes also detect stale owners.
        names=['model.encoder.conv1.weight',f'model.encoder.layers.{self.geom.encoder_layers-1}.fc2.bias',
               'model.decoder.embed_tokens.weight',f'model.decoder.layers.{self.geom.decoder_layers-1}.fc1.bias',
               'model.decoder.layer_norm.bias']
        if not self.spec['tied']: names.append("proj_out.weight")
        h,start=tensor_header(self.weight)
        fingerprint=hashlib.sha256()
        with self.weight.open("rb") as src:
            for k in names:
                arr=model.state_dict()[k].detach().reshape(-1)
                base=h[k]['data_offsets'][0]
                count=min(128,arr.numel())
                for pos in sorted({0,(arr.numel()-count)//2,arr.numel()-count}):
                    src.seek(start+base+2*pos)
                    data=arr[pos:pos+count].cpu().contiguous().numpy().tobytes()
                    fingerprint.update(parameter_probe(src.read(2*count),data,self.plan["dtype"],count,k))
        self.same(root)
        self.loaded=dict(model_id=self.key,cache_key=self.cache_key,parameters_checked=size,
                         probes=len(names),probe_sha256=fingerprint.hexdigest(),dtype=self.plan["dtype"],
                         device=owner.device,encoder_layers=len(model.model.encoder.layers),
                         decoder_layers=len(model.model.decoder.layers),projection=model.proj_out.out_features)
        emit(self.run/'loaded.json',self.loaded)
        return model

def registered_options(ctx,ports):
    require(ctx.plan['engine']=='direct' and ctx.plan['device']=='910B3' and ctx.geom==ABI,
            "no matching native plan")
    return SimpleNamespace(model=ctx.key,weights=ctx.weight,run=ctx.run,mode='joint',profile='ready',
        encoder_fc1='direct',encoder_scratch='reuse',active=ctx.plan['slots'],prime_workers=True,
        prepare_queued=True,reserve_next=True,startup='slim',pipeline=None,reduction=None,encoder=None,
        late_nd=False,ports=list(ports))

def execute(ctx, task, orders, ports, start):
    if task == "calibrate":
        return _execute(ctx, task, orders, ports, start)
    from sdk.whisper import general
    return general(ctx, task, orders, ports, start)


def _execute(ctx,task,orders,ports,start):
    for name in ('ASR_ENC751','ASR_STREAM753','ASR_STREAM762','ASR_FIRST769','ASR_REVISE766'):
        os.environ[name]='off'
    os.environ['ASR_SCOPE751']='all'
    if ctx.plan['engine']=='eager':
        from eager_backend import execute as eager
        return eager(ctx,task,orders,ports,start)
    # This general profile never shares a captured graph with the calibrated batch worker.
    args=registered_options(ctx,ports)
    if task=='offline':
        import offline752
        return offline752.run_orders([(p,'ranked')for p in orders],ctx.key,ctx.weight,ctx.run,start)
    import serve275
    return serve275.main(args)
