"""Single-variable length check. Same persistent cache and same native HF attention.
Only slice the two self-cache outputs to the populated prefix. HF slices the additive mask to K.
This class must not be attached to a single replay graph: its effective shape changes each step.
"""
from .shared32 import old

class LiveSlot(old.FixedStep):
    def __init__(self,engine,hs,prefix_len):
        super().__init__(engine,hs,prefix_len)
        if self.a.decoder_mode!="fixed":raise ValueError("live length needs a distinct graph for each position")
        self.live=self.p
        self.seen=[]
        def bind(update):
            def view(key,value,cache_kwargs=None):
                k,v=update(key,value,cache_kwargs)
                if key.shape[2]==1:
                    return k[:,:,:self.live,:],v[:,:,:self.live,:]
                return k,v
            return view
        for layer in self.cache.self_attention_cache.layers:
            layer.update=bind(layer.update)

    def prefill(self,hs,prompts):
        self.live=self.p
        self.seen=[]
        return super().prefill(hs,prompts)

    def step(self):
        self.live+=1
        if not self.p<self.live<=self.length:raise RuntimeError("live length overflow")
        self.seen.append(self.live)
        return super().step()

    def capture(self):
        raise RuntimeError("a single graph would freeze the first self-attention length")
