from types import SimpleNamespace
from pathlib import Path
from importlib.metadata import version
from .shared32 import D,hf,old,sha,read
from .full32 import B1,require
from .position32 import PositionSlot
import numpy as np
import os,shutil,sys,math
P=dict(models=['turbo','naijavox','large-v3'],graph_min_cost_mib=64,graph_growth_mib=2048,graph_reserve_mib=3072,graph_warm_seconds=30,probe_repeats=5)
import model_runtime
from model_shape import ABI, PROMPT
PLAN=model_runtime.install(read(D/"plan.json"))
P["models"]=model_runtime.model_list(P["models"])
def blob(x):return x.detach().cpu().contiguous().numpy().tobytes()

def load(key,weight,work):
    require(key in P["models"] and sys.platform=="linux","Linux 910B3 only")
    require(weight.is_absolute() and weight.name=="model.safetensors" and weight.is_file(),"missing checkpoint")
    require(version("transformers")=="4.57.6" and version("torch-npu").split("+")[0]=="2.9.0","library drift")
    require(version("torch").split("+")[0]=="2.9.0","torch drift")
    if model_runtime.is_registered(key):
        root=model_runtime.get(key).check_weight(weight)
    else:
        root=work/"snapshot"
        shutil.copytree(D/"aux"/key,root)
        (root/"model.safetensors").symlink_to(weight.resolve())
    a=SimpleNamespace(card="910B3",model_dir=root,model=key,threads=4,dtype="float16",attention="eager",
        no_cache=False,short=False,ct2_dir=None,fp32_norm=False,graph=False,sync_stages=True,
        check_every=1,max_tokens=ABI.steps)
    src=hf.Backend(a)
    z=PLAN[key]
    require(src.device=="npu" and "910B3" in src.host["name"],"wrong device")
    require(src.snapshot["weights_sha256"]==z["weights_sha256"] and src.snapshot["revision"]==z["revision"],"wrong model")
    require(src.snapshot["decoder_layers"]==z["layers"] and len(src.vocab)==z["vocab"],"layer or head drift")
    require(src.eos==z["eos"] and src.first==z["first"] and len(src.suppress)==z["suppress_count"],"mask drift")
    import json
    require(sha(json.dumps(src.suppress,separators=(",",":")).encode())==z["suppress_sha256"],"wrong suppression")
    require(all(hf.prefix(src.vocab,l)==v for l,v in z["prompts"].items()),"prompt drift")
    require(src.model.config.max_target_positions==z["max_positions"],"position capacity drift")
    return src

class InspectSlot(PositionSlot):
    def __init__(self,*args):
        super().__init__(*args)
        self.raw_graph={}
        self.recording=False
        self.sealed=False

    def forward(self,*args):
        y=super().forward(*args)
        # Retained captured tensor is stable at replay. One clone remains charged on graph steps.
        if self.recording or self.engine.scores is not None:self.unmasked=y.detach().clone()
        return y

    def compile_current(self):
        require(not self.sealed,"late graph capture")
        self.recording=True
        try:
            super().compile_current()
            self.raw_graph[self.live]=self.unmasked
        finally:self.recording=False

    def observe(self,y):
        if self.engine.scores is not None:
            x=self.raw_graph[self.live] if self.live in self.raw_graph else self.unmasked
            self.engine.raw.append(x.detach().clone())
        super().observe(y)

    def prefill(self,hs,prompts):
        y=super().prefill(hs,prompts)
        if self.engine.scores is not None:
            self.engine.cache=dict(
                addresses=sha(str(self.addresses()).encode()),position=int(self.pos.item()),
                tail_nonzero=sum(int(np.count_nonzero(x[:,:,self.p:,:].contiguous().cpu().numpy()))
                    for layer in self.cache.self_attention_cache.layers for x in (layer.keys,layer.values)),
                cross=[sha(blob(x)) for layer in self.cache.cross_attention_cache.layers for x in (layer.keys,layer.values)],
                cleared=not bool(self.done.any().item()),prefills=self.stats["prefill_calls"])
        return y

class Engine(B1):
    def prepare_slot(self,hs):
        require(not self.slots and not self.original,"wrong slot initialization")
        slot=InspectSlot(self,hs,PROMPT,self.budget)
        self.slots[(tuple(hs.shape),4)]=slot
        self.current=slot
        return slot

    def _infer(self,batch):
        rows,stats=super()._infer(batch)
        self.stages=stats
        return rows,stats

    def decode(self,hs,prompts):
        if not self.original and not self.slots:self.prepare_slot(hs)
        return super().decode(hs,prompts)

