import torch as t
F=t.nn.functional
NAMES=('up','down','qkv','out')
tile={'up':224,'down':64,'qkv':160,'out':64}
geom={'up':(5120,1280),'down':(1280,5120),'qkv':(3840,1280),'out':(1280,1280)}

def stripes(w,c):
    n,k=w.shape
    lanes=32//w.element_size()
    assert k%lanes==0 and c%16==0
    p=(-n)%c
    if p:w=F.pad(w,(0,0,0,p))
    z=w.view(-1,c,k//lanes,lanes).transpose(1,2).contiguous()
    assert z.numel()==k*(p+n)
    return z
