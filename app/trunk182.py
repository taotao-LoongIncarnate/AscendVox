"""One non-concurrent FP16 encoder. Convolutions stay eager, graph starts at layer 0.
Use within the lifetime of the chosen attention implementation. No decoder operations.
"""
from time import perf_counter_ns as tick
from threading import get_ident
import os

def check(ok,why):
    if not ok:raise ValueError(why)

def front(t,enc,x):
    gelu=t.nn.functional.gelu
    z=gelu(enc.conv1(x))
    z=gelu(enc.conv2(z)).permute(0,2,1)
    pos=t.arange(enc.embed_positions.num_embeddings,device=z.device)
    return z+enc.embed_positions(pos)

def body(enc,z):
    for layer in enc.layers:
        z=layer(z,None,layer_head_mask=None,output_attentions=False)[0]
    return enc.layer_norm(z)

class BodyGraph:
    def __init__(self,enc,torch,body=body):
        t=torch
        weight=enc.conv1.weight
        check(t.is_inference_mode_enabled() and not any(m.training for m in enc.modules())
              and len(enc.layers)==32 and weight.dtype==t.float16 and weight.device.type=='npu'
              and enc.conv1.in_channels==128 and enc.embed_positions.weight.shape==(1500,1280)
              and not enc.config.output_attentions and not enc.config.output_hidden_states,'full eval encoder')
        a=t.npu
        start=tick()
        self.t,self.enc=t,enc
        self.stream=a.current_stream()
        self.owner=(os.getpid(),get_ident())
        self.graph=a.NPUGraph()
        self.capture_stream=a.Stream()
        self.x=t.zeros((1,1500,1280),device=weight.device,dtype=weight.dtype)
        a.synchronize()
        warm=tick()
        self.capture_stream.wait_stream(self.stream)
        with a.stream(self.capture_stream):
            y=body(enc,self.x)
        self.stream.wait_stream(self.capture_stream)
        a.synchronize()
        record=tick()
        with a.graph(self.graph,stream=self.capture_stream):
            self.y=body(enc,self.x)
        a.synchronize()
        recorded=tick()
        self.graph.replay()
        a.synchronize()
        first=tick()
        self.ptr=(self.x.data_ptr(),self.y.data_ptr())
        check(self.ptr[0]!=self.ptr[1] and self.y.shape==self.x.shape and self.y.dtype==t.float16,'static buffers')
        check(y.cpu().contiguous().numpy().tobytes()==self.y.cpu().contiguous().numpy().tobytes(),
              'zero hidden graph differs')
        self.cost_ns=dict(init=warm-start,warm=record-warm,capture=recorded-record,replay=first-recorded,total=tick()-start)
        self.ready=True

    def __call__(self,x):
        t=self.t
        check(self.ready and self.owner==(os.getpid(),get_ident()) and self.stream==t.npu.current_stream()
              and t.is_inference_mode_enabled() and self.ptr==(self.x.data_ptr(),self.y.data_ptr())
              and x.device==self.x.device and x.dtype==t.float16 and x.shape==(1,128,3000)
              and not self.enc.training,'owner/input')
        self.ready=False
        self.x.copy_(front(t,self.enc,x))
        self.graph.replay()
        y=self.y.clone()
        self.ready=True
        return y
