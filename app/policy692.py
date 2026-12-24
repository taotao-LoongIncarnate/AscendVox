"""Optional per-model factory for a service already using the pure FP16 J path.
Only instantiate in the chosen candidate process, after the same-stream X20 base is constructed.
"""
from direct692 import Direct
from reuse640 import need

class Private692:
    def __init__(self,factory,enc,library):
        self.base=factory
        self.op=Direct(factory,library)
        self.plan=self.op.prepare(enc,'F')
    def build(self,Graph,owner):
        # Pass the actual worker's shallow encoder. The graph captures its own workspace.
        need(owner.layer_norm is self.base.last,'worker norm mismatch')
        return self.op.graph('F',Graph,owner)

def bind(factory,enc,library):
    from policy670 import mode
    need(mode()=='reuse','E692 requires the existing J startup mode')
    return Private692(factory,enc,library)
