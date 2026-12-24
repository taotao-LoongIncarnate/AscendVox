"""Owner-only static wiring. No control path depending on language, input or output."""
from threading import get_ident
import inspect
from . import mask40 as mm
from . import selfwrite40 as sw
from . import joint57 as ff

def require(value,why):
    if not value:raise ValueError(why)
def install(slot,arm,*,op=None):
    require(arm in ('B','F')and slot.budget==128 and slot.p==4 and slot.b==1 and
            not slot.bank and not slot.sealed and not hasattr(slot,'_arm108')and
            not any(hasattr(slot,k)for k in ('mask40','_selfwrite40','_key55','_plan57')),'fresh 128 bank')
    require((arm=='F')==(op is not None),'operator identity')
    mm.install(slot,enabled=True)
    if arm=='B':sw.install(slot,mode='column',graph=True,live=False)
    if arm=='F':ff.install(slot,op)
    slot._arm108=(arm,op,get_ident())
    return slot
def check(slot,arm):
    require(arm in ('B','F') and slot._arm108[0]==arm and slot._arm108[2]==get_ident(),'wrong owner/arm')
    require(hasattr(slot,'_key55')==(arm=='X')and hasattr(slot,'_plan57')==(arm=='F'),'mixed arm')
    sw.verify(slot)
    if arm=='F':
        ff.verify(slot)
        require(slot._plan57.op is slot._arm108[1],'operator drift')
    require(slot._selfwrite40.graph and slot._selfwrite40.mode=='column','wrong KV write')
    mm.verify(slot)
    if arm=='F':
        tables={x.untyped_storage().data_ptr() for x in mm.tables(slot)}
        require(not tables.intersection(slot._plan57.ptr),'scratch/table alias')
def inner(slot,arm,p):
    """Return the graph body closure. Unwrap exactly the registered layers, fail on extra ones."""
    require(slot._arm108[0]==arm and 5<=p<=132 and p in slot.bank,'position')
    outer=inspect.getclosurevars(slot.bank[p]).nonlocals
    require(outer['slot'] is slot and outer['length']==p,'position ownership')
    replay=outer['replay']
    if arm=='F':
        fold=inspect.getclosurevars(replay).nonlocals
        require(set(fold)=={'cfg','replay'} and fold['cfg'] is slot._plan57 and
                fold['cfg'].owner==get_ident(),'joint57 replay binding')
        replay=fold['replay']
    return inspect.getclosurevars(replay).nonlocals
def graph(slot,arm,p):
    """Requires a real recorded graph. CPU replay closures cannot qualify."""
    data=inner(slot,arm,p)
    require(set(data)=={'graph','output'} and callable(getattr(data['graph'],'pool',None)) and
            callable(getattr(data['graph'],'replay',None)),'unregistered real graph')
    return data['graph'],data['output']
