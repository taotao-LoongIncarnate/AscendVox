"""NaijaVox FG-lean. Shares the FG owner, lock, model checks and capture code."""
from importlib import metadata
from pathlib import Path
from statistics import median
import os
import sys
import tempfile
import time
import types

import backend157 as base
from backend157 import Resident, _active, require, verify
from feature165 import Front165

MODE = 'FG-lean'


def _options(config):
    require(type(config) is dict and config.get('mode') == MODE and
            config.get('model') == 'naijavox', 'FG-lean requires NaijaVox')
    return dict(config, mode='FG')


def validate_options(config):
    return base.validate_options(_options(config))


class Monitor(base.Monitor):
    def __init__(self, acc):
        super().__init__(acc)
        self.observed = []

    def emit(self, event, **kw):
        super().emit(event, **kw)
        if event == 'probe' and kw['observed'] is not None:
            rep = kw['observed']['repetitions']
            self.observed.append((kw['level'], len(rep['live']), len(rep['graph'])))

    def checked_counts(self):
        levels = [*range(1, 9), *range(16, 129, 8)]
        require(self.levels == 128 and self.probes == len(self.observed) and
                self.observed == [(i, 1, 5) for i in levels], 'lean probe coverage')
        return dict(levels=self.levels, checkpoints=self.probes,
                    live=sum(x[1] for x in self.observed), graph=sum(x[2] for x in self.observed))


def lean(slot,length,direct,fn,ref):
    from _full157.ladder34 import trial,Drift
    obs={'live':[],'graph':[]}
    # Stock probes run L G G L L G G L L G. Keep L and all five replays.
    for name,op in [('live',direct)]+[('graph',fn)]*5:
        state,duration=trial(slot,op,length)
        if state!=ref:raise Drift('probe score/token/EOS mismatch length '+str(length))
        obs[name].append(duration)
    med={k:{f:median(r[f]for r in v)for f in v[0]}for k,v in obs.items()}
    return dict(median=med,repetitions=obs)


# Local capture namespace only. The shared capture108.probe is unchanged.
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
    build=types.FunctionType(c.build.__code__,dict(vars(c),InspectSlot=cls,probe=lean))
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


def build(config:dict):
    config = _options(config)
    if not _active.acquire(blocking=False):raise RuntimeError('one live backend per process')
    start=time.perf_counter()
    try:
        verify()
        weight,lib,binary=base.validate_options(config)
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
        counts = bench.checked_counts()
        e.fe = Front165(e.fe)
        info=dict(stack=versions,card=source.host['name'],build_s=time.perf_counter()-start,kernel_sha256=binary,
            prepare_s=bench.prep if bench else None,setup_growth_mib=bench.lim.high if bench else None,
            setup_legacy_crossings=bench.lim.first if bench else None,warm=[3,0] if bench else None,
            capability='diagnostic_only' if key=='turbo'else 'research')
        owner = Resident(e,mode,key,model,info,bench,binding)
        # Keep the internal FG state machine and report the public opt-in mode.
        owner._metadata.update(mode=MODE, base_mode=mode, frontend='fft4_full_mel',
                               startup_probe='lean', probe_counts=counts)
        return owner
    except BaseException:
        _active.release()
        raise
