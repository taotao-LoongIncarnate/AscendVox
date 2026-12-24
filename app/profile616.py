"""Deployment profile chosen once at cold start. No calibration or request-dependent policy."""
from collections import Counter
import os

def resolve(args):
    chosen=args.profile=='ready'
    if chosen:
        if args.mode!='joint':raise ValueError('ready profile requires joint mode')
        for key,required in (('active',5),('encoder','MIX'),('reduction','x20'),('pipeline','buffered')):
            if getattr(args,key)not in (None,required):raise ValueError('incompatible option for ready: '+key)
            setattr(args,key,required)
        if args.startup is None:args.startup='slim'
    elif args.active is None:args.active=4
    os.environ['ASR_MODE616']='ready' if chosen else 'classic'
    return args

def active():
    return os.environ.get('ASR_MODE616')=='ready'

def setup_worker(engine):
    if not active():return
    from window561 import Window
    if isinstance(engine.fe,Window):raise RuntimeError('front end installed twice')
    engine.fe=Window(engine.fe)

class Totals:
    """Called under the original queue condition or from the sole owner. No request IDs retained."""
    __slots__=('reasons','withdrawn','first','pairs','existing')
    def __init__(self):
        self.reasons=Counter()
        self.withdrawn=0
        self.first=0
        self.pairs=0
        self.existing=0
    def snapshot(self):
        if self.first+2*self.pairs+self.withdrawn!=self.reasons['first']+self.reasons['pair']+self.reasons['next']:
            raise RuntimeError('prompt lifetime mismatch')
        return dict(reasons=dict(self.reasons),withdrawn=self.withdrawn,single=self.first,
                    twins=self.pairs,advanced=self.existing)
