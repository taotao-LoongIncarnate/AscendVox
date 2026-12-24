"""Keep original startup as default and preserve each worker's own shallow encoder."""
import os
def configure(args):
    mode=args.encoder_scratch
    if mode not in ('original','release','reuse') or (mode!='original'and (args.profile!='ready' or args.mode!='joint' or args.reduction!='x20')):
        raise ValueError('scratch choices require joint ready X20')
    os.environ['ASR_SCRATCH670']=mode

def mode():
    return os.environ.get('ASR_SCRATCH670','original')

class Private:
    def __init__(self,factory,enc,choice):
        import fp640
        self.base=factory
        self.choice=choice
        self.plan=fp640.prepare(factory,enc,choice)
    def build(self,Graph,owner):
        import fp640
        if owner.layer_norm is not self.base.last or self.choice!=mode():
            raise RuntimeError('inconsistent encoder or startup option')
        return fp640.graph(self.base,Graph,owner,self.choice)

def bind(factory,enc):
    if mode()=='original':return factory
    return Private(factory,enc,mode())

def evidence(lanes):
    m=mode()
    if m=='original':return dict(mode=m)
    scratch=[l.graph.alias640 for l in lanes]
    if len(scratch)!=5 or not all(g['mode']==m and g['precision']=='FP16' for g in scratch):
        raise RuntimeError('bad scratch selection')
    # Original graph pools, weights and cross-prompt storage are checked by lanes308.
    if len({w.data_ptr() for l in lanes for w in (l.graph.workspace253.s,l.graph.workspace253.p)})!=10:
        raise RuntimeError('shared attention scratch')
    return dict(mode=m,lanes=scratch)
