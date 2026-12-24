from time import perf_counter as clock
from .engine33 import require,blob
def trial(slot,fn,length):
    # A purely synthetic, independent one-step call. Its EOS flag is always checked before reset.
    slot.pos.fill_(length-1)
    slot.input.fill_(0)
    slot.done.zero_()
    slot.engine.sync()
    t0=clock()
    z=fn()
    a=clock()
    stop=bool(slot.done.all().item())
    slot.engine.sync()
    end=clock()
    require(slot.pos.item()==length,"bad synthetic index")
    val=int(slot.input.item())
    require(stop==(val==slot.engine.eos) and int(slot.tokens[length-1].item())==val,"synthetic EOS or history")
    return (blob(z),val,stop),dict(submit_ms=(a-t0)*1000,wait_eos_sync_ms=(end-a)*1000,total_ms=(end-t0)*1000)

