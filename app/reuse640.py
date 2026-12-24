"""Optional X20 capture only. The caller owns exclusion, model, graphs and stream lifetime.
Modes: 'release' ends Python references early, 'reuse' also recycles MIX buffers on the same stream.
Build on the same B3 stack as E640. No model edits and no selection at replay.
"""
def need(value,reason):
    if not value:raise RuntimeError('E640 '+reason)

from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
ONE=ABI.ring_elements
def separate(*xs):
    intervals=sorted((x.data_ptr(),x.data_ptr()+x.numel()*x.element_size())for x in xs)
    need(all(end<=start for (_,end),(start,_)in zip(intervals,intervals[1:])),'live operands overlap')

def norm640(t,ops,fn,x,a,wb,pool):
    # The previous attention has consumed all P, and the new r,z die before the next attention.
    work=pool.view(-1)[:2*ONE]
    r=work[:ONE].view_as(x)
    z=work[ONE:].view_as(x)
    values=(x,a,wb,r,z)
    separate(*values)
    for i,v in enumerate(values):
        need(v.shape==((2,TILE.hidden)if i==2 else (1,TILE.rows,TILE.hidden))and v.dtype==t.float16
             and v.device==x.device and v.is_contiguous()and not v.data_ptr()%32
             and ops.get_npu_format(v)in (0,2),'res204 layout')
    rc=fn(t.npu.current_stream().npu_stream,*[v.data_ptr()for v in values],0)
    need(rc==0,'res204 launch')
    return r,z

def build(base,Graph,enc,bank=None,mode='reuse'):
    """Accepts an existing X398 factory and optional frozen Q568 Bank. No global patch or second bank."""
    from factory253 import Ring253
    from adapter398 import X398,BINARY
    from attention175 import implementation
    t=base.t
    need(mode in ('release','reuse'),'mode')
    need(type(base)is X398 and BINARY=='67117953b8c8ceaf155e92345ef8d1392ad3f3b732f5e0ba1283962dd7bceb49'
         and t.npu.get_device_name(0)=='Ascend910B3','validated X398 B3 only')
    need(t.is_inference_mode_enabled() and not enc.training and len(enc.layers)==len(base.layers)==len(base.params)==TILE.enc_depth
         and all(x is y for x,y in zip(enc.layers,base.layers))and enc.layer_norm is base.last,'encoder')
    if bank is not None:
        from bank556 import linear
        need(bank.base is base and len(bank.banks)==TILE.enc_depth and bank.note['matches556']
             and 'fp16_fc1_596' not in bank.note,'unaltered Q568 only')
    reuse=mode=='reuse'
    if reuse:
        need(getattr(enc.config,'activation_function',None)=='gelu','requires original GELU')
        from base640 import Direct
        direct=Direct(t)
    ring=Ring253(t,base.ops,base.launch,enc.conv1.weight.device)
    attend=implementation('B',ring,t)
    def body(owner,x):
        need(owner is enc,'encoder ownership')
        h=enc.layers[0].self_attn_layer_norm(x)
        for i,(l,p)in enumerate(zip(enc.layers,base.params)):
            a=attend(l.self_attn,hidden_states=h)[0]
            del h
            if reuse:r,z=norm640(t,base.ops,base.op.call,x,a,p[0][1],ring.p)
            else:r,z=base.op(x,a,p[0][1],0)
            del x,a
            if bank is None:u=l.fc1(z)
            else:u=linear(t,base.ops,z.view(TILE.rows,TILE.hidden),bank.banks[i]).view(1,TILE.rows,TILE.ff)
            del z
            if reuse:
                v=ring.s.view(-1)[:4*ONE].view_as(u)
                separate(r,u,v)
                direct(u,v)
            else:v=l.activation_fn(u)
            del u
            b=l.fc2(v)
            del v
            x,h=base.op(r,b,p[1][1],1)
            if reuse:separate(x,h,ring.s,ring.p,b)
            del r,b
        return h
    g=Graph(enc,t,body=body)
    need(ring.calls==2*TILE.enc_depth,'capture count')
    g.fused_owner207=base
    g.workspace253=ring
    if bank is not None:g.bank568=bank
    g.alias640=dict(mode=mode,precision='Q568'if bank is not None else 'FP16',
        per_lane_scratch_bytes=2*ring.s.numel()*2,
        max_gelu_workspace=max(direct.sizes)if reuse else None)
    return g

def install(factory,enc,mode='reuse'):
    """Call once after optional Q568 installation; before attaching the factory to lanes."""
    need(mode in ('release','reuse')and enc.layer_norm is factory.last,'install')
    bank=None
    if 'build'in vars(factory):
        from adapter568 import Bank
        current=vars(factory)['build']
        bank=getattr(current,'__self__',None)
        need(type(bank)is Bank and current.__func__ is Bank.build,'unexpected previous hook')
    def capture(Graph,owner):
        need(owner is enc,'swapped owner')
        return build(factory,Graph,enc,bank,mode)
    factory.build=capture
    return dict(mode=mode,precision='Q568' if bank is not None else 'FP16',attention='X20')
