"""Pack three independent affine projections for one immutable inference owner."""
from __future__ import annotations

import weakref


def _stamp(w):
    return w._version, w.data_ptr(), w.device, w.dtype, tuple(w.shape)


def _parameters(module):
    return tuple(t for proj in (module.q_proj, module.k_proj, module.v_proj)
                 for t in (proj.weight, proj.bias) if t is not None)


class PackedQKV:
    """One FP16 weight and bias. Keep the original order of query scaling."""

    def __init__(self, module, torch, width, device):
        q,k,v = module.q_proj, module.k_proj, module.v_proj
        values = _parameters(module)
        if (k.bias is not None or q.bias is None or v.bias is None
                or tuple(t.shape for t in values) != ((width,width),(width,),(width,width),(width,width),(width,))
                or any(t.dtype != torch.float16 or t.device.type != device or t.is_inference()
                       or t.device != q.weight.device for t in values)):
            raise ValueError("invalid affine weights for packed attention")
        self.torch = torch
        self.width = width
        self.sources = tuple((weakref.ref(t),_stamp(t)) for t in values)
        with torch.inference_mode():
            self.weight = torch.cat([q.weight,k.weight,v.weight]).contiguous()
            self.bias = torch.cat([q.bias,torch.zeros_like(q.bias),v.bias]).contiguous()
        self.nbytes = sum(x.numel()*x.element_size() for x in (self.weight,self.bias))

    def affine(self, module, x):
        torch = self.torch
        values = _parameters(module)
        if (not torch.is_inference_mode_enabled() or module.training
                or x.device != self.weight.device or x.dtype != torch.float16
                or module.k_proj.bias is not None or len(values) != len(self.sources)
                or any(ref() is not t or _stamp(t) != sig
                       for t,(ref,sig) in zip(values,self.sources,strict=True))):
            raise ValueError("changed attention owner or projection parameters")
        if x.device.type == "cpu":
            # Same accumulation precision as the portable CPU reference.
            y = torch.nn.functional.linear(x.float(),self.weight.float(),self.bias.float()).to(x.dtype)
        else:
            y = torch.nn.functional.linear(x,self.weight,self.bias)
        return y

    def __call__(self, module, x):
        y = self.affine(module,x)
        q,k,v = y.split(self.width,dim=-1)
        return (q*module.scaling).contiguous(), k.contiguous(), v.contiguous()
