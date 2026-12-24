"""Optional X branch for a fresh copy of I385 910B3 M. No import-time side effect on the original factory."""
from pathlib import Path
import hashlib,ctypes as ct
import factory253 as parent
BINARY='67117953b8c8ceaf155e92345ef8d1392ad3f3b732f5e0ba1283962dd7bceb49'
class X398(parent.Mixed253):
    def __init__(self,enc,t,ops,proof):
        super().__init__(enc,t,ops,proof)
        parent.check(t.npu.get_device_name(0)=='Ascend910B3','requires tested I385 B3 M')
        so=Path(__file__).resolve().with_name('mix398.so')
        parent.check(hashlib.sha256(so.read_bytes()).hexdigest()==BINARY,'E398 B3 executable')
        self.dll398=ct.CDLL(str(so))
        fn=self.dll398.mix398_launch
        fn.argtypes=[ct.c_void_p]*7+[ct.c_int]
        fn.restype=ct.c_int
        def x_only(*args):
            parent.check(len(args)==8 and args[-1]==5,'E398 MIX signature')
            return fn(*args[:-1],3)
        self.launch=x_only
    def audit253(self,graphs):
        report=super().audit253(graphs)
        report.update(parent_library=report['library'],library=BINARY,arm398='X',blocks=20)
        return report
def choose253():
    return X398 if parent.choose253()is parent.Mixed253 else parent.Original253
