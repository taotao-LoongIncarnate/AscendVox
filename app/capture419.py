"""Optional C419r1. Wrap capture of physical incremental graphs only, before the relay starts."""
from contextlib import contextmanager
from pathlib import Path
import ctypes as ct,hashlib,threading
CARD='Ascend910B3'
PARENT='b9335660ee248aa75191f85241f98fad3472272c82edc0ed684e772633de4df0'
PIN='e4ed8034a6c3e59c731c2b247c030f2047ddd74fc247a08aabab2194af1af7ab'

def require(value,text):
    if not value:raise RuntimeError('C419 '+text)

def load(path,pin):
    path=Path(path).resolve(strict=True)
    require(hashlib.sha256(path.read_bytes()).hexdigest()==pin,'kernel identity '+path.name)
    return ct.CDLL(str(path))

class Capture419:
    """path is app/build/libmove419.so. Use one fixed variant for all rows in the candidate branch."""
    def __init__(self,path,bank,fc,arm):
        require(arm in ('Q','T','A','D'),'unknown arm')
        self.owner=threading.get_ident()
        require(fc.owner==self.owner and fc.mode==1 and bank.decoder is fc.decoder and
                bank.acc.get_device_name(0)==CARD and len(bank.weights)==32,'parent owner or shape')
        self.bank,self.fc,self.arm=bank,fc,arm
        self.active=False
        self.parent=load(Path(path).with_name('libbypass394.so'),PARENT)
        self.extra=load(path,PIN) if arm in ('Q','T')else None
        self.log=dict(arm=arm,widths=[],library=PIN if self.extra else None,
                      parent=PARENT,card=CARD,stage='increment only')
        if not hasattr(bank,'_keep419'):bank._keep419={}
        require(arm not in bank._keep419,'duplicate '+arm)
        bank._keep419[arm]=self

    @contextmanager
    def select(self,rows,width):
        b=self.bank
        require(self.owner==threading.get_ident() and type(width)is int and 1<=width<=5 and
                not any(x.active for x in b._keep419.values()),'capture context')
        if self.arm=='D'and width>3:
            yield
            return
        b3=CARD=='Ascend910B3'
        if b3:
            require(b.kernel==b.select335 and b.kernel.__self__ is b and (width==1 or rows.index==2),
                    'requires 20-stripe route and Rows324 F')
        changes=[]
        def replace(obj,key,was,nargs,export=None):
            old=getattr(obj,key)
            require(old.__name__==was+'_launch'and len(old.argtypes)==nargs and old.restype is ct.c_int,
                    'parent ABI mismatch '+was)
            fn=getattr(self.extra,export+'_launch') if export else getattr(self.parent,was+'b394_launch')
            fn.argtypes=old.argtypes
            fn.restype=old.restype
            changes.append((obj,key,old))
            setattr(obj,key,fn)
        self.active=True
        try:
            proj='q419'+self.arm if self.extra else None
            replace(b,'original335'if b3 else 'kernel','cube19',10,proj)
            if b3:replace(b,'project327','cols325',10,proj)
            replace(self.fc,'kernel','fc287',7,'down419' if self.extra else None)
            if width==1:replace(rows,'fn','rows225',8)
            elif b3:replace(rows,'fn','rows324',9)
            else:replace(rows,'fn','rows230',7)
            yield
            self.log['widths'].append(width)
        finally:
            for obj,key,old in reversed(changes):setattr(obj,key,old)
            self.active=False

def wire(source,arm):
    """Single branch overlay for a fresh setup308.py. Use select() directly for side-by-side captures."""
    require(arm in ('Q','T','A','D') and 'Capture419'not in source and 'Capture394'not in source,'staged source')
    marker="rows=Rows324(folder/'rows324.so','F')" if CARD=='Ascend910B3'else "rows=Rows230(folder/'rows230.so')"
    require(marker in source,'device module')
    single="        single=Rows225(folder/'rows225.so')"
    for a,b in [(single,single+"\n        from capture419 import Capture419\n"
                   f"        bind419=Capture419(folder/'libmove419.so',bank,fc,'{arm}')\n"
                   "        log['queue419']=bind419.log"),
         ('            with route.select(True),single_scope(s.decoder,rn249),fc.bind(s.decoder,1):',
          '            with bind419.select(single,1),route.select(True),single_scope(s.decoder,rn249),fc.bind(s.decoder,1):'),
         ('            with fc.bind(w.decoder,len(w.ids)):capture(w)',
          '            with bind419.select(rows,len(w.ids)),fc.bind(w.decoder,len(w.ids)):capture(w)')]:
        require(source.count(a)==1,'unknown setup308.py')
        source=source.replace(a,b)
    compile(source,'setup308.py','exec')
    return source
