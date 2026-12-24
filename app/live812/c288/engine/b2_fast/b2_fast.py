"""Whisper 910B3 single-token specialization. Offline, separate result files.
Place beside decoder_opt.py and asr_adaptation/. No changes to the HF model,
original scheduler, tokenization, frontend, prefill, scoring or reference code.
"""
from __future__ import annotations

import copy
import gc
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE=Path(__file__).resolve().parent
if not (HERE/"decoder_opt.py").is_file():
    sys.path.insert(0,str(HERE.parent/"decoder_opt"))
from decoder_opt import (FixedStep, OptimizedBackend, Backend, SRC, sha, make_cache,
                         parity, parser, validate, bench, require)
import decoder_opt

def pack_qkv(t,decoder):
    # Frozen weights, kept separate so reference/prefill use original modules.
    result=[]
    for layer in decoder.layers:
        sa=layer.self_attn
        q,k,v=sa.q_proj,sa.k_proj,sa.v_proj
        require(q.bias is not None and k.bias is None and v.bias is not None,
                "Expected standard Whisper Q, K and V biases")
        w=t.cat((q.weight,k.weight,v.weight),dim=0).contiguous()
        b=t.cat((q.bias,t.zeros_like(q.bias),v.bias),dim=0).contiguous()
        result.append((w,b))
    return result

class FastStep(FixedStep):
    """The four-token prefill stays in Transformers. Specialize only length 1."""
    def __init__(self,engine,hs,prefix_len):
        super().__init__(engine,hs,prefix_len)
        a=self.a
        t=self.t
        # Round the attention axis, never the output token budget.
        length=((self.length+a.kv_align-1)//a.kv_align)*a.kv_align
        if length!=self.length:
            self.length=length
            self.mask=hs.new_full((length,length), t.finfo(hs.dtype).min).triu_(1)
            self.cache=make_cache(t,len(self.decoder.layers),length,hs.shape[1],a.kv_write)
        self.stats.update(capacity=length,
            kv_bytes=2*self.b*hs.shape[-1]*len(self.decoder.layers)*(hs.shape[1]+length)*hs.element_size(),
            cross_kernel=a.cross_kernel,projection=a.projection)
        # One stable pair of buffers for this root/child before any graph captures.
        assert self.b<=16
        self.ctrl19=t.zeros(36,device=self.device,dtype=t.long)
        self.fin19=t.zeros(32,device=self.device,dtype=t.bool)
        self.offset9=self.ctrl19[:self.b]
        self.input=self.ctrl19[16:16+self.b,None]
        self.pos=self.ctrl19[32:33]
        self.pos.fill_(self.p)
        self.done=self.fin19[:self.b]
        self.host19=t.empty(32,dtype=t.long,device='cpu').pin_memory('npu')
        self.host1=self.host19[:self.b]
        self.id1=self.ctrl19[16:16+self.b]
        self.host2=self.host19[:16+self.b]
        self.id2=self.ctrl19[:16+self.b]
        self.rowpos9=t.empty_like(self.offset9)
        self.rowmax9=min(self.length,self.decoder.max_target_positions,272)-1
        self.dim=hs.shape[-1]
        self.heads=self.decoder.layers[0].self_attn.num_heads
        self.width=self.dim//self.heads
        self.f=t.nn.functional
        # Precompute a dense mask on the host once. The graphed loop performs
        # no index_fill_ with a variable set of ids and no host index reads.
        mask=t.zeros(engine.model.config.vocab_size,dtype=t.bool,device='cpu')
        mask[engine.suppress]=True
        self.deny=mask.to(self.device).view(1,-1)
        self.packed=engine.packed
        self.fusion=None
        if a.cross_kernel=='npu-sync':
            require(hs.device.type=='npu',"npu-sync needs Ascend")
            import torch_npu
            self.fusion=torch_npu.npu_fusion_attention
        self.slots=tuple(zip(self.decoder.layers,self.cache.self_attention_cache.layers,
                             self.cache.cross_attention_cache.layers,strict=True))

    def bnsd(self,x):
        return x.reshape(self.b,self.heads,1,self.width).contiguous()

    def attend(self,q,k,v,mask=None):
        # Whisper scales Q before QK. Do not introduce an extra sqrt(d).
        s=self.t.matmul(q,k.transpose(2,3))
        if mask is not None:
            s=s+mask
        return self.t.matmul(self.f.softmax(s,dim=-1),v)

    def forward(self,inp,encoder,positions,additive_mask):
        if inp.shape[1]!=1:
            return super().forward(inp,encoder,positions,additive_mask)
        d=self.decoder
        # One-token embedding and one position per batch. Avoid advanced
        # indexing and Python-side causal-mask inference under NPUGraph.
        z=d.embed_tokens.weight.index_select(0,inp.reshape(self.b)).view(self.b,1,self.dim)
        z=z+d.embed_positions.weight.index_select(0,positions).view(1,1,self.dim)
        for i,(layer,state,cross) in enumerate(self.slots):
            sa=layer.self_attn
            x=layer.self_attn_layer_norm(z)
            if self.packed is not None:
                q,k,v=self.f.linear(x,*self.packed[i]).split(self.dim,dim=-1)
            else:
                q,k,v=sa.q_proj(x),sa.k_proj(x),sa.v_proj(x)
            q=self.bnsd(q*sa.scaling)
            k,v=state.update(self.bnsd(k),self.bnsd(v),{"cache_position":positions})
            h=self.attend(q,k,v,additive_mask)
            z=z+sa.out_proj(h.reshape(self.b,1,self.dim))
            ca=layer.encoder_attn
            q=self.bnsd(ca.q_proj(layer.encoder_attn_layer_norm(z))*ca.scaling)
            if self.fusion is not None:
                out=self.fusion(q,cross.keys,cross.values,self.heads,'BNSD',scale=1.0,
                                keep_prob=1.0,gen_mask_parallel=False,sync=True)[0]
            else:
                out=self.attend(q,cross.keys,cross.values)
            z=z+ca.out_proj(out.reshape(self.b,1,self.dim))
            z=z+layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(z))))
        return self.proj(d.layer_norm(z)[:,0,:])

    def choose(self,scores,first=False):
        if first:
            return super().choose(scores,first=True)
        scores.masked_fill_(self.deny,float("-inf"))
        nxt=self.t.where(self.done,self.eos,scores.argmax(1))
        self.done.logical_or_(nxt==self.eos)
        self.input.copy_(nxt[:,None])
        return nxt

class FastBackend(OptimizedBackend):
    def __init__(self,a):
        super().__init__(a)
        require(self.device=='cpu' or (self.device=='npu' and self.host['card']=='910B3'),
                "Only CPU self-test or physical 910B3")
        d=self.model.model.decoder
        require(all(layer.self_attn.config._attn_implementation=='eager' and
                    layer.encoder_attn.config._attn_implementation=='eager' for layer in d.layers),
                "Eager decoder reference required")
        with self.torch.inference_mode():
            self.packed=pack_qkv(self.torch,d) if a.projection=='packed' else None
        self.packed_bytes=sum(w.numel()*w.element_size() for pair in (self.packed or []) for w in pair)

    def decode(self,hs,prompts):
        if self.original:
            return Backend.decode(self,hs,prompts)
        key=(tuple(hs.shape),len(prompts[0]))
        if key not in self.slots:
            require(len(self.slots)<self.args.decoder_slots,"Decoder slot cap reached")
            self.slots[key]=FastStep(self,hs,key[1])
        return super().decode(hs,prompts)
