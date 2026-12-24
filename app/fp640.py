"""I651: no weight bank, no calibration, no stream handling. This is NOT the A/B router."""
from reuse640 import build,need
def prepare(base,enc,mode='reuse'):
    need(mode in ('release','reuse')and base.last is enc.layer_norm and len(base.layers)==32,'FP16 setup')
    need('build'not in vars(base),'start from unpatched FP16 factory')
    need(base.t.is_inference_mode_enabled()and not enc.training,'need eval')
    return dict(precision='FP16',mode=mode,attention='X20',calibration=False,added_weight_bytes=0)
def graph(base,Graph,enc,mode='reuse'):
    need('build'not in vars(base),'unmodified FP16 base')
    return build(base,Graph,enc,bank=None,mode=mode)
