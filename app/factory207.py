"""One setup per immutable model, shared read-only affine, separate graph, input and output per lane.
The service already owns E175 B and inference_mode, and already fences the shared weights before work.
No patches, stream selection, device sync, or fallback here.
"""
from fuse204 import Kernel,pack,fused
from trunk182 import check

class Factory207:
    def __init__(self,enc,t,ops,proof):
        check(t.is_inference_mode_enabled() and not enc.training,'prepare in eval before opening the lanes')
        self.t=t
        self.layers=tuple(enc.layers)
        self.last=enc.layer_norm
        self.op=Kernel(t,ops,proof)
        self.params=pack(t,enc)
        self.bytes=sum(w.numel()*w.element_size()for row in self.params for m,w in row)
        check(self.bytes==327680,'affine')
    def __call__(self,enc,x):
        return fused(self.t,enc,x,self.op,self.params)
    def build(self,Graph,enc):
        check(len(enc.layers)==32 and all(a is b for a,b in zip(enc.layers,self.layers))
              and enc.layer_norm is self.last,'model mismatch')
        check(self.t.is_inference_mode_enabled() and not enc.training,'capture in eval')
        graph=Graph(enc,self.t,body=self)
        graph.fused_owner207=self
        return graph
