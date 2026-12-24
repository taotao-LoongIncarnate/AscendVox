"""Fixed per-process encoder policy. No input-dependent choice or silent fallback."""
from pathlib import Path
import os,json,hashlib
HOME=Path(__file__).resolve().parent

from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
def configure730(args):
    active=args.encoder_fc1=='direct'
    if active:
        if args.mode!='joint' or args.profile!='ready' or args.encoder_scratch!='reuse' or args.reduction!='x20':
            raise ValueError('direct requires joint, ready, X20, scratch reuse')
        check_library()
    os.environ['ASR_FC1_730']='direct' if active else 'original'

def check_library():
    so=HOME/'result/libff692.so'
    report=json.loads((HOME/'result/proof692.json').read_bytes())
    from kernel_layout import installed
    if report.get('kernel_abi')!=installed(HOME): raise ValueError('wrong compiled ABI, use a new build')
    if hashlib.sha256(so.read_bytes()).hexdigest()!=report['library']:
        raise ValueError('bad direct kernel file')
    if not {'mlp692_launch','ln692_launch'}<=set(report['evidence']['exports']):
        raise ValueError('missing direct kernel exports')
    return so

def bind(factory,enc):
    if os.environ['ASR_FC1_730']=='direct':
        from policy692 import bind as build
        return build(factory,enc,check_library())
    from policy670 import bind as build
    return build(factory,enc)

def evidence730(lanes):
    policy=os.environ['ASR_FC1_730']
    if policy=='original':
        return dict(policy=policy)
    notes=[l.graph.alias640 for l in lanes]
    if len(notes)!=SLOTS or not all(n['arm']=='F' and n['attention']=='X20'and n['fc1_ring_bytes']==2*TILE.fc1_elements
                               and n['added_weight_bytes']==0 and n['precision']=='FP16' for n in notes):
        raise ValueError('unexpected direct graphs')
    return dict(policy=policy,library=hashlib.sha256(check_library().read_bytes()).hexdigest())
