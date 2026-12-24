import hashlib
import numpy as np
from .memory52 import check,digest
from .engine33 import blob
from .capture108 import allkv
def check_value(s,z,raw,first=False,terminal=False):
    t=s.t
    a=raw.detach().cpu().numpy()
    b=z.detach().cpu().numpy()
    check(a.dtype==b.dtype==np.float16 and a.shape==b.shape==(1,len(s.engine.vocab)) and
          np.isfinite(a).all(),'raw FP16')
    want=a.copy()
    want[:,s.engine.suppress]=-np.inf
    if first:want[:,s.engine.first]=-np.inf
    check(want.tobytes()==b.tobytes(),'score mask')
    chosen=s.engine.eos if terminal else int(want.argmax(1)[0])
    check(chosen==int(s.input.item())==int(s.tokens[s.live-1].item()) and
          bool(s.done.item())==(chosen==s.engine.eos) and int(s.pos.item())==s.live,'selected token/EOS/position')
    return dict(raw=digest(a.tobytes()),post=digest(b.tobytes()),token=chosen,eos=bool(s.done.item()),pos=s.live)
def cross(s):
    return digest(b''.join(hashlib.sha256(blob(v)).digest() for v in allkv(s,True)))
def audit_cache(s,live):
    check(s.addresses()==s.kv_ptrs,'cache moved')
    used=hashlib.sha256();empty=hashlib.sha256()
    for v in allkv(s):
        a=v.detach().cpu().numpy()
        front=a[:,:,:live,:].copy()
        back=a[:,:,live:,:].copy()
        check(np.isfinite(front).all() and not back.view('uint8').any(),'stale or nonfinite cache')
        used.update(front.tobytes());empty.update(back.tobytes())
    return dict(active=used.hexdigest(),tail=empty.hexdigest(),length=live)
