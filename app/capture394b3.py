"""Optional I385-B3 C394-D. Only wrap the physical incremental captures.
Lifetime follows the shared bank. Never switch kernel functions during live service.
"""
from contextlib import contextmanager
from pathlib import Path
import ctypes as ct,hashlib,threading

PIN='b9335660ee248aa75191f85241f98fad3472272c82edc0ed684e772633de4df0'
def require(ok,msg):
    if not ok:raise RuntimeError('C394 '+msg)

class Capture394:
    def __init__(self,path,bank,fc,pin=PIN):
        path=Path(path).resolve(strict=True)
        require(hashlib.sha256(path.read_bytes()).hexdigest()==pin,'library')
        self.owner=threading.get_ident()
        require(self.owner==fc.owner and fc.mode==1 and bank.decoder is fc.decoder and
                bank.acc.get_device_name(0)=='Ascend910B3'and len(bank.weights)==32,
                'requires 32-layer FP16 I385-B3 owner')
        self.lib=ct.CDLL(str(path))
        self.bank,self.fc=bank,fc
        self.log=dict(library=pin,widths=[],arm='D',stage='increment only')
        self.active=False
        require(not hasattr(bank,'_keep394'),'duplicate')
        bank._keep394=self
    @contextmanager
    def select(self,rows,width):
        require(self.owner==threading.get_ident()and not self.active and width in range(1,6),'capture owner')
        if width>3:
            yield
            return
        require(self.bank.kernel==self.bank.select335 and self.bank.kernel.__self__ is self.bank,
                'requires the original 20-stripe selector')
        require(width==1 or rows.index==2,'requires Rows324 F')
        ops=[(self.bank,'original335','cube19',10),(self.bank,'project327','cols325',10),
             (self.fc,'kernel','fc287',7),
             (rows,'fn','rows225' if width==1 else 'rows324',8 if width==1 else 9)]
        saved=[]
        self.active=True
        try:
            for obj,key,symbol,argc in ops:
                prev=getattr(obj,key)
                require(prev.__name__==symbol+'_launch'and len(prev.argtypes)==argc and prev.restype is ct.c_int,
                        'wrong parent ABI '+symbol)
                after=getattr(self.lib,symbol+'b394_launch')
                after.argtypes=prev.argtypes
                after.restype=prev.restype
                saved.append((obj,key,prev))
                setattr(obj,key,after)
            yield
            self.log['widths'].append(width)
        finally:
            for obj,key,prev in reversed(saved):setattr(obj,key,prev)
            self.active=False

def wire(source):
    """Apply once to the staged B3 setup308.py text. The source application stays unmodified."""
    changes=[
        ("        single=Rows225(folder/'rows225.so')",
         "        single=Rows225(folder/'rows225.so')\n        from capture394b3 import Capture394\n"
         "        bind394=Capture394(folder/'libbypass394.so',bank,fc)\n        log['bypass394']=bind394.log"),
        ('            with route.select(True),single_scope(s.decoder,rn249),fc.bind(s.decoder,1):',
         '            with bind394.select(single,1),route.select(True),single_scope(s.decoder,rn249),fc.bind(s.decoder,1):'),
        ('            with fc.bind(w.decoder,len(w.ids)):capture(w)',
         '            with bind394.select(rows,len(w.ids)),fc.bind(w.decoder,len(w.ids)):capture(w)')]
    require("rows=Rows324(folder/'rows324.so','F')" in source,'B3 only')
    for old,new in changes:
        require(source.count(old)==1,'unknown setup308 capture')
        source=source.replace(old,new)
    require(source.count('bind394.select(')==2,'capture injection')
    compile(source,'setup308.py','exec')
    return source
