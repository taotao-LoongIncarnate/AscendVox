"""Capture consecutive decoder steps in one child graph. No second graph per slot.
Fixed graph replays after shrink keep the same checks, placements, logits and KV.
Python 3.10+. Apply before allocating the service's warm roots.
"""
from __future__ import annotations
import hashlib,os
from pathlib import Path
from types import MethodType

class Block:
    __slots__=('graph','stats','size','left')
    def __init__(self,graph,stats,size):
        self.graph=graph
        self.stats=stats
        self.size=size
        self.left=0
        stats.update(block_size=size,block_submits=0)
    def replay(self):
        # The host loop calls replay once per logical token and never touches
        # device results until its unchanged 4-token boundary. Launch upfront.
        if not self.left:
            self.graph.replay()
            self.stats['block_submits']+=1
            self.left=self.size
        self.left-=1

def check(slot):
    g=slot.graph
    if isinstance(g,Block):
        if g.left or slot.stats['replays']!=g.size*slot.stats['block_submits']:
            raise RuntimeError('attempt to observe an unfinished block')

def capture_block(slot):
    # The original capture resets input, done, pos=P. It can overwrite [P,P+B)
    # during warmup because all child graphs are recorded *before* root decode.
    del slot.capture
    original=slot.step
    size=slot._capture_block
    if slot.graph is not None or slot.length<slot.p+size:
        raise RuntimeError('unsafe multi-step graph state')
    def chain():
        for _ in range(size):
            result=original()
        return result
    slot.step=chain
    try:slot.capture()
    finally:del slot.step
    if slot.graph is None:raise RuntimeError('capture not installed')
    slot.graph=Block(slot.graph,slot.stats,size)

def install(adaptive,size=None,limit=None):
    """Enable once for a single fixed 8-lane graph service. No side effects in size=1 mode."""
    size=int(os.getenv('WHISPER_BLOCK','1')) if size is None else size
    limit=int(os.getenv('WHISPER_BLOCK_MAX','7')) if limit is None else limit
    if size not in (1,2,4) or not 1<=limit<=7:raise ValueError('invalid block configuration')
    cls=adaptive.AdaptiveStep
    prev=getattr(cls,'_decode_block',None)
    meta=dict(size=size,limit=limit,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if prev is not None:
        if prev!=meta:raise RuntimeError('change graph policy only in a new process')
        return meta
    if size==1:return meta
    child_original=cls.child
    transition_original=cls.transition
    def child(root,hs,width):
        # A child is first entered after a check, and observes integer multiples
        # of the interval until the next transition. A root's first interval
        # begins with a prefilled token and is intentionally never unrolled.
        a=root.a
        if (a.decoder_mode!='graph' or a.check_every!=4 or a.max_tokens%4 or
            a.max_tokens<4 or root.b>8 or root.p!=4 or getattr(a,'kv_bins','off')!='off'):
            raise ValueError('requires fixed 8-or-smaller FP16 setup, 4-token prompt/check, no KV banks')
        slot=child_original(root,hs,width)
        if width>limit or a.max_tokens==4:return slot
        if not hasattr(slot,'_capture_block'):
            if slot.graph is not None or 'step' in vars(slot) or 'capture' in vars(slot):
                raise RuntimeError('must install before warmup, no other step/capture patches')
            slot._capture_block=size
            slot.capture=MethodType(capture_block,slot)
        return slot
    def transition(root,old,new,src,dst,active):
        check(old)
        check(new)
        return transition_original(root,old,new,src,dst,active)
    cls.child=child
    cls.transition=transition
    cls._decode_block=meta
    return meta

def overview(roots):
    stats=dict(child_graphs=0,logical=0,submits=0,saved=0,capture_ms=0.)
    for root in roots:
        for slot in (root,*root.children.values()):
            check(slot)
            s=slot.stats
            stats['capture_ms']+=s.get('capture_ms',0)
            stats['child_graphs']+=int(isinstance(slot.graph,Block))
            stats['logical']+=s['replays']
            stats['submits']+=s.get('block_submits',s['replays'])
    stats['saved']=stats['logical']-stats['submits']
    stats['capture_ms']=round(stats['capture_ms'],2)
    return stats
