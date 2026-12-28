"""Whisper 910B2 single-token specialization. Offline, separate result files.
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
            physical=112 if self.b==200 else length
            self.cache=make_cache(t,len(self.decoder.layers),physical,hs.shape[1],a.kv_write)
        physical=self.cache.self_attention_cache.layers[0].max_cache_len
        if self.b==200:assert length==272 and physical==112 and a.max_tokens==256
        self.stats.update(capacity=physical,logical_capacity=length,
            kv_bytes=2*self.b*hs.shape[-1]*len(self.decoder.layers)*(hs.shape[1]+physical)*hs.element_size(),
            cross_kernel=a.cross_kernel,projection=a.projection)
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
        require(self.device=='cpu' or (self.device=='npu' and self.host['card']=='910B2'),
                "Only CPU self-test or physical 910B2")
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

def main():
    p=parser()
    p.description=__doc__
    p.add_argument('--projection',choices=('packed','split'),default='packed')
    p.add_argument('--decoder-mode',choices=('graph','fixed'),default='fixed')
    p.add_argument('--encoder-sdpa',action='store_true')
    p.add_argument('--decoder-slots',type=int,default=4)
    p.add_argument('--kv-align',type=int,choices=(1,16,32),default=16)
    p.add_argument('--kv-write',choices=('index_copy','scatter'),default='scatter')
    p.add_argument('--cross-kernel',choices=('eager','npu-sync'),default='eager')
    p.add_argument('--format-policy',choices=('native','nd'),default='nd',
                   help='nd disables torch.npu.config.allow_internal_format before load')
    p.add_argument('--decoder-check',type=int,default=2,
                   help='Verify exact prompts, tokens, text, EOS on full utterances outside timing')
    p.add_argument('--parity-only',action='store_true')
    a=p.parse_args()
    validate(a)
    require(a.card in ('910B2','CPU') and (a.card=='CPU' or a.dtype=='float16'),"910B2 FP16 or CPU only")
    require(a.card!='CPU' or (a.decoder_mode=='fixed' and a.cross_kernel=='eager'),
            "CPU does not emulate NPU kernels or graphs")
    require(a.attention=='eager' and not any((a.short,a.no_cache,a.graph,a.trace,a.ct2_dir,
            a.ct_compute,a.private_lock,a.fp32_norm)), "Use standard cached Whisper with eager decoder")
    require(a.model_dir and a.model_dir.is_dir() and a.manifest.is_file(),"Local locked model and manifest required")
    require(a.decoder_check>0 and a.decoder_slots>0 and a.max_tokens>=2 and a.sync_stages,
            "Require positive check and slots, >=2 tokens, --sync-stages")
    a.experiment="b2-fast-"+a.decoder_mode
    a.experiment_hash=sha(Path(__file__))
    a.fixed_decoder_hash=sha(Path(decoder_opt.__file__))
    require(not a.out.exists(),"Choose a new output path")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    side=a.out.with_name(a.out.name+'.decoder.json')
    meta=dict(state='starting',sha256=a.experiment_hash,fixed_decoder_sha256=a.fixed_decoder_hash,
              config=vars(a),backend_sha256=sha(SRC/'whisper_backend.py'),bench_sha256=sha(SRC/'whisper_bench.py'))
    def save(mode='w'):
        with side.open(mode,encoding='utf8') as f:
            json.dump(meta,f,indent=2,default=str,ensure_ascii=False)
            f.write('\n')
    save('x')
    eng=None
    try:
        from importlib.metadata import version
        require(version("transformers")=="4.57.6","Requires Transformers 4.57.6")
        if a.card=='910B2':
            import torch,torch_npu
            if a.format_policy=='nd':
                torch.npu.config.allow_internal_format=False
            meta['format_request']='allow_internal_format=False' if a.format_policy=='nd' else 'keep default'
            meta['torch_npu']=version('torch-npu')
        eng=FastBackend(a)
        meta.update(state='checking',torch=eng.host['torch'],device=eng.host['name'],
                    weights_sha256=eng.snapshot['weights_sha256'],packed_bytes=eng.packed_bytes)
        save()
        print("Checking",a.decoder_check,"recordings",flush=True)
        meta["parity"]=parity(eng,a)
        ok=meta["parity"]["matched"]
        print("Token and EOS parity",ok,"/",a.decoder_check,flush=True)
        save()
        require(ok==a.decoder_check,"Strict parity failed. Inspect *.decoder.json; no scores changed")
        require(a.decoder_mode!='graph' or any(s["replays"] for s in meta["parity"]["shapes"]),
                "No actual graph replay in parity check")
        eng.current=None
        eng.slots.clear()
        gc.collect()
        eng.sync()
        if not a.parity_only:
            meta["state"]="benchmarking"
            save()
            result=bench(a,eng)
            meta['run_id']=result['run_id']
            meta['summary_sha256']=sha(a.out/'summary.json')
        meta["state"]="checked" if a.parity_only else "complete"
    except Exception:
        meta.update(state="failed",traceback=traceback.format_exc())
        if eng is not None and eng.current is not None:
            meta["phase"]=eng.current.phase
        raise
    finally:
        if eng is not None:
            meta["shapes"]=[s.stats for s in eng.slots.values()]
        save()
    return 0

if __name__=='__main__':
    sys.exit(main())
