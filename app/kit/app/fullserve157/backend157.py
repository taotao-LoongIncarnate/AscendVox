"""Serial 910B2 FP16 full-window backend. No registration of audio or decoding references."""
from pathlib import Path
from importlib import metadata
from threading import get_ident,Lock
import hashlib,sys,tempfile,time,os,json,gc,types
ROOT=Path(__file__).resolve().parent
INNER='54c9d3a9093d514ca861c5c0d64e17fb0f91e90a86a1df9bbe831cbf223ef5a7'
_active=Lock()
def require(ok,message):
    if not ok:raise ValueError(message)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as stream:
        for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def verify():
    manifest=ROOT/'private.sha256'
    require(sha(manifest)==INNER,'runtime manifest')
    members=set()
    for line in manifest.read_text('utf-8').splitlines():
        pin,name=line.split('  ',1)
        p=ROOT/name
        require(p.resolve()==p and p.is_relative_to(ROOT) and p not in members and sha(p)==pin,'source or auxiliary mismatch')
        members.add(p)
    for p in (ROOT/'_full157').rglob('*'):
        if p.is_file() and '__pycache__'not in p.parts:require(p in members,'extra runtime file')
    for name,m in tuple(sys.modules.items()):
        if name=='_full157' or name.startswith('_full157.'):
            require(Path(m.__file__).resolve() in members,'conflicting backend modules')
def file(value,expected):
    require(type(value)is str,'path must be a string')
    p=Path(value)
    require(p.is_absolute() and p.resolve()==p and p.name==expected and p.is_file(),'canonical file required '+expected)
    return p
def validate_options(c):
    require(type(c)is dict and c.get('mode')in ('reference','B0','F0','FG')and c.get('model') in ('naijavox','turbo','large-v3'),'explicit mode and model')
    require(c['model']!='large-v3' or c['mode']=='reference','large-v3 uses reference or registered DEXQ only')
    require(c['mode']!='FG' or c['model']=='naijavox','FG restricted to verified 32-layer snapshot')
    fused=c['mode']in ('F0','FG')
    require(set(c)=={'mode','model','weights'}|({'library'}if fused else set()),'invalid options')
    weight=file(c['weights'],'model.safetensors')
    lib=None;binary=None
    if fused:
        lib=file(c['library'],'libkvemit57.so')
        sums=lib.parent/'built57.sha256'
        source=ROOT/'kernel/kvemit57.asc'
        binary=sha(lib)
        require(sums.is_file()and not sums.is_symlink()and sums.read_text('ascii').splitlines()==
                [sha(source)+'  kvemit57.asc',binary+'  libkvemit57.so'],'K57 locally built manifest mismatch')
    return weight,lib,binary
class Monitor:
    def __init__(self,acc):
        from _full157.memory52 import Limits,memory
        self.acc=acc;self.memory=memory;self.lim=Limits()
        self.prep=0.;self.start=None;self.levels=0;self.probes=0;self.actual=None
    def emit(self,event,**kwargs):
        if event=='level':self.levels+=1
        if event=='probe'and kwargs['observed']is not None:self.probes+=1
        if event=='enqueue108':self.actual=dict(calls=sum(kwargs['calls']),emits=kwargs['emits'])
    def mark(self,stage,*,flush=False):
        self.acc.synchronize()
        raw=self.memory(self.acc)
        if self.start is not None:self.prep=time.perf_counter()-self.start
        outcome=self.lim.add(stage,raw,self.prep,self.start is not None)
        if outcome['hard']:raise RuntimeError('memory/time limit '+stage+' '+str(outcome['hard']))
        return raw
def prepare(e,mode,model,lib,q):
    from _full157 import capture108 as c,order108,order121
    from _full157.zero108 import LaterZero
    role=mode[0]
    order={32:order108,4:order121}[model['layers']]
    fg=mode=='FG'
    cls=LaterZero
    if fg:
        from _full157.attach137 import slot_class,Guard
        require(role=='F' and model['layers']==32 and model['vocab']==51868,'FG geometry')
        cls=slot_class(LaterZero)
    build=types.FunctionType(c.build.__code__,dict(vars(c),InspectSlot=cls))
    e._op108=order.emit_operator(role,lib)
    q.start=time.perf_counter()
    h=e.torch.zeros((1,1500,1280),device=e.device,dtype=e.dtype)
    with order.witness(e,role,q):
        s,binding=build(e,h,model['prompts']['en'],role,q,fg)
    if fg:
        g=Guard(s,'G',binding)
        prompt=model['prompts']['en']
        alt=next(x for x in model['prompts'].values() if x!=prompt)
        g.setup(h,prompt,alt)
        e.sync()
        require(g.proof==g.oracle and g.count==1 and g.generation==0 and
                g.prefix.count==256 and not g.p4['simulated'] and s.stats['prefill_calls']==2,'P4 proof')
        q.bank_s=q.prep
        q.mark('frozen')
        q.start=None
        q.p4_cost=dict(g.prefix.cost)
        del h
    require(not e.enc_calls and s.sealed and not s.recording and len(s.bank)==q.levels==128
            and q.probes==23 and binding==c.layout(s,role,128),'graph registration')
    require(q.actual==dict(calls=131*model['layers'],emits=131*model['layers']if role=='F'else 0),'writer check')
    require(not any(m._forward_hooks or m._forward_pre_hooks for m in e.model.modules()),'unexpected hook')
    q.mark('ready')
    if fg:
        ticket=types.SimpleNamespace(guard=g,finished=True,bank=binding)
        g.ticket=ticket
        g.publish(ticket)
        g.check('open')
        require(g.pending is None and g.generation==e.enc_calls==0 and not s.recording,'early publication')
    return binding
class Resident:
    def __init__(self,engine,mode,key,model,metadata,monitor,binding):
        self._engine=engine
        self._owner=(os.getpid(),get_ident())
        self._state='ready'
        self._mode=mode
        self._binding=binding
        self._monitor=monitor
        self._prompts={k:list(v)for k,v in model['prompts'].items()}
        self._suppress=frozenset(engine.suppress)
        self._slot=engine.current
        self._stream=engine.acc.current_stream() if engine.acc else None
        self._metadata=dict(metadata,mode=mode,model=key,languages=list(self._prompts),max_samples=480000,
            sample_rate=16000,max_new_tokens=256,full_frames=1500,research_only=True,production=False,
            no_eos_policy='partial',weights_sha256=model['weights_sha256'],revision=model['revision'],
            graphs=0 if mode=='reference' else 128,precision='float16',p4='graph' if mode=='FG' else 'eager',version='157',
            prefill_graphs=int(mode=='FG'),total_graphs=(0 if mode=='reference' else 128+int(mode=='FG')),
            bank_setup_s=getattr(monitor,'bank_s',metadata.get('prepare_s')),
            p4_setup_s=monitor.prep-monitor.bank_s if mode=='FG' else None,
            p4_record_ns=monitor.p4_cost if mode=='FG' else None,
            default_change=False,explicit_mode_only=True)
    @property
    def metadata(self):return json.loads(json.dumps(self._metadata,allow_nan=False))
    def _thread(self):
        if self._owner!=(os.getpid(),get_ident()):raise RuntimeError('wrong owner process or thread')
    def close(self):
        self._thread()
        if self._state=='closed':return
        if self._state=='busy':raise RuntimeError('in-flight request')
        self._state='closed'
        e=self._engine
        try:
            e.sync()
            if self._slot:
                if self._mode=='FG':self._slot.guard137.close()
                self._slot.bank.clear();self._slot.raw_graph.clear()
            e.slots.clear();e.current=None
            e.sync()
        finally:
            self._engine=self._slot=self._monitor=self._binding=None
            del e
            gc.collect()
            _active.release()
    def transcribe(self,pcm16,language):
        self._thread()
        if self._state!='ready':raise RuntimeError('backend '+self._state)
        require(type(pcm16)is bytes and 0<len(pcm16)<=960000 and len(pcm16)%2==0,'PCM16LE mono at 16 kHz, (0,30] seconds')
        require(type(language)is str and language in self._prompts,'unsupported language code')
        e=self._engine;s=self._slot
        self._state='busy'
        try:
            require(not e.busy and not e.scores and e.current is s and (not e.acc or e.acc.current_stream()==self._stream),'slot ownership')
            if s:
                require(s.sealed and len(s.bank)==128 and s.kv_ptrs==s.addresses() and not s.recording,'slot binding')
                prior=s.stats['prefill_calls']
                require(hasattr(s,'capture126')==(self._mode=='FG'),'mode binding')
            with e.torch.inference_mode():answer,_=e.transcribe(pcm16,language)
            r=answer['row'];ids=r['tokens'];stop=r['eos'];n=answer['steps']
            require(type(ids)is list and type(stop)is bool and type(r['text'])is str and r['prompt']==self._prompts[language]
               and not r['auto_language'] and r['language_token']=='<|'+language+'|>' and len(ids)+int(stop)==n
               and 2<=n<=256 and (stop or n==256) and ids[0]not in e.first and e.eos not in ids
               and all(type(x)is int and 0<=x<len(e.vocab) and x not in self._suppress for x in ids),'invalid decode result')
            if s:
                require(e.current is s and s.live==n+3 and s.stats['captures']==128 and s.stats['prefill_calls']==prior+1
                        and s.addresses()==s.kv_ptrs and not s.recording,'unexpected replay or state')
                if self._mode=='FG':
                    g=s.guard137
                    require(g.route=='G' and g.prefix is s.capture126 and
                            g.prefix.n==g.count==e.enc_calls+1 and g.generation==e.enc_calls and
                            g.pending is None and g.phase=='open','P4 replay count')
            if self._monitor:self._monitor.mark('request')
            self._state='ready'
            return dict(text=r['text'],tokens=list(ids),eos=stop)
        except BaseException as exc:
            self._state='failed'
            if isinstance(exc,Exception):raise RuntimeError('inference failed, close this owner')from exc
            raise
def build(config:dict):
    if not _active.acquire(blocking=False):raise RuntimeError('one live backend per process')
    start=time.perf_counter()
    try:
        verify()
        weight,lib,binary=validate_options(config)
        require(__debug__ and sys.platform=='linux'and sys.version_info[:2]==(3,11),'requires Linux Python 3.11')
        versions={k:metadata.version(k)for k in ('torch','torch-npu','transformers')}
        require([v.split('+')[0]for v in versions.values()]==['2.9.0','2.9.0','4.57.6'],'unsupported stack')
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        from _full157.engine33 import Engine,PLAN,load
        import torch,torch_npu
        require(torch.npu.is_available()and torch.npu.device_count()==1,'expected one visible 910B2')
        torch.npu.set_device(0)
        require(torch.npu.get_device_name(0)=='Ascend910B2','unsupported device')
        key=config['model'];mode=config['mode'];model=PLAN[key]
        with tempfile.TemporaryDirectory(prefix='full157-') as root:
            source=load(key,weight,Path(root))
        require(source.model.config.decoder_attention_heads==20 and source.model.config.d_model==1280
                and source.model.config.max_source_positions==1500,'unsupported geometry')
        ref=mode=='reference'
        engine_type=Engine
        if mode=='FG':
            from _full157.attach137 import RequestEngine
            engine_type=RequestEngine
        e=engine_type(source,'native' if ref else 'position_graphs',budget=0 if ref else 128)
        bench=None;binding=None
        if not ref:
            e.acc.reset_peak_memory_stats()
            bench=Monitor(e.acc);bench.mark('loaded')
            with torch.inference_mode():binding=prepare(e,mode,model,lib,bench)
        info=dict(stack=versions,card=source.host['name'],build_s=time.perf_counter()-start,kernel_sha256=binary,
            prepare_s=bench.prep if bench else None,setup_growth_mib=bench.lim.high if bench else None,
            setup_legacy_crossings=bench.lim.first if bench else None,warm=[3,0] if bench else None,
            capability='diagnostic_only' if key=='turbo'else 'research')
        return Resident(e,mode,key,model,info,bench,binding)
    except BaseException:
        _active.release()
        raise
