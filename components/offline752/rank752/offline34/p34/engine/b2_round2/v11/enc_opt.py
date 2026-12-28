"""Per-instance, inference-only Whisper encoder experiments.

    from enc_opt import install
    encoder_metadata = install(engine)
    # engine.original=True still runs the pre-install reference.

No network, loading, global patching or device initialization on import.
See ENCODER.md for the ENC_* environment switches.
"""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import time
import types

def _check(condition,message):
    if not condition:
        raise ValueError(message)

_PRESETS={
    'flat': ('fusion',0,'native','addln',0),
    'flatgraph': ('fusion',0,'native','addln',1),
    # Attention, QKV, frontend, residual + normalization, graph.
    'off':   ('sdpa',0,'native','native',0),
    'sdpa':  ('sdpa',0,'native','native',0),
    'packed':('sdpa',1,'native','native',0),
    'fusion':('fusion',1,'native','native',0),
    'gemm2': ('fusion',1,'gemm2','native',0),
    'addln': ('fusion',1,'native','addln',0),
    'graph': ('fusion',1,'native','native',1),
}

def options(env=None):
    env=os.environ if env is None else env
    def read(name,default,allowed):
        val=env.get("ENC_"+name,str(default)).lower().strip()
        _check(val in allowed,f"ENC_{name}={val!r}, expected one of {allowed}")
        return val
    stage=read("STAGE","packed",tuple(_PRESETS))
    att,qkv,conv,norm,graph=_PRESETS[stage]
    cfg=dict(stage=stage,attn=read("ATTN",att,("eager","sdpa","fusion")),
             qkv=bool(int(read("QKV",qkv,("0","1")))),
             conv=read("CONV",conv,("native","gemm2","gemm","conv2d")),
             norm=read("NORM",norm,("native","inplace","addln")),
             layout=read("LAYOUT","bsh" if stage.startswith("flat") else "bnsd",("bnsd","bsh")).upper(),
             graph=bool(int(read("GRAPH",graph,("0","1")))),
             graph_limit=int(env.get("ENC_GRAPH_LIMIT","4")))
    _check(1<=cfg["graph_limit"]<=64,"Invalid ENC_GRAPH_LIMIT")
    _check(cfg["layout"]=="BNSD" or cfg["attn"]=="fusion","BSH needs ENC_ATTN=fusion")
    _check(not cfg["graph"] or cfg["attn"]=="fusion","NPUGraph needs ENC_ATTN=fusion for stream safety")
    return cfg

def _pack_attention(t,sa):
    q,k,v=sa.q_proj,sa.k_proj,sa.v_proj
    _check(k.bias is None and q.bias is not None and v.bias is not None,"Whisper QKV projection expected")
    return (t.cat((q.weight,k.weight,v.weight),dim=0).contiguous(),
            t.cat((q.bias,t.zeros_like(q.bias),v.bias),dim=0).contiguous())

def _pack_conv(conv):
    _check(conv.kernel_size==(3,) and conv.padding==(1,) and conv.dilation==(1,) and
           conv.groups==1 and conv.stride in ((1,),(2,)), "Need standard Whisper convolution")
    # Flatten each window in time-major order, matching cat() in conv_gemm.
    return (conv.weight.permute(0,2,1).contiguous().view(conv.out_channels,-1),conv.bias,conv.stride[0])

def conv_gemm(t,x,packed):
    """Input and output are B,T,C. Preserve kernel width, stride and zero padding."""
    w,b,s=packed
    frames=x.shape[1]
    padded=t.nn.functional.pad(x,(0,0,1,1))
    win=t.cat((padded[:,0:frames:s],padded[:,1:frames+1:s],padded[:,2:frames+2:s]),dim=-1)
    return t.nn.functional.linear(win,w,b)

def _conv2d(f,conv,x):
    return f.conv2d(x.unsqueeze(2),conv.weight.unsqueeze(2),conv.bias,
                    stride=(1,conv.stride[0]),padding=(0,1)).squeeze(2)

"""R8 FP16 encoder kernels. Nothing here alters the decoder or attention mask."""
ATTENTION8=('fia0','fia1','pfa','bsnd0','bsnd1','fa_tnd','fia_tnd0','fia_tnd1','fa_bsh','bnsd0','bnsd1')
FFN8=('plain','vec2','vec3','vec4','vec6','parallel2','parallel4','serial2')

def attend8(tn,q,k,v,mode,scale):
    b,s,h=q.shape
    n,d=20,64
    kv=k.size(1)
    assert k.shape==v.shape==(b,kv,h) and h==n*d and scale==0.125
    assert mode in ATTENTION8
    if mode=='pfa':
        return tn.npu_prompt_flash_attention(q,k,v,num_heads=n,input_layout='BSH',scale_value=scale)
    if mode=='fa_bsh':
        return tn.npu_fusion_attention(q,k,v,n,'BSH',scale=scale,keep_prob=1.,
                                      gen_mask_parallel=False,sync=True)[0]
    if 'tnd' in mode:
        cq=tuple(range(s,s*(b+1),s))
        ck=tuple(range(kv,kv*(b+1),kv))
        flat=tuple(a.view(-1,n,d) for a in (q,k,v))
        if mode=='fa_tnd':
            z=tn.npu_fusion_attention(*flat,n,'TND',scale=scale,keep_prob=1.,
                   gen_mask_parallel=False,sync=True,actual_seq_qlen=cq,actual_seq_kvlen=ck)[0]
        else:
            z=tn.npu_fused_infer_attention_score(*flat,num_heads=n,scale=scale,input_layout='TND',
                   actual_seq_lengths=cq,actual_seq_lengths_kv=ck,inner_precise=int(mode[-1]))[0]
        return z.view(b,s,h)
    if mode.startswith('bnsd'):
        # Charge layout transformations to this variant.
        args=[x.view(b,-1,n,d).transpose(1,2).contiguous() for x in (q,k,v)]
        z=tn.npu_fused_infer_attention_score(*args,num_heads=n,scale=scale,
                                            input_layout='BNSD_BSND',inner_precise=int(mode[-1]))[0]
        return z.view(b,s,h)
    if mode.startswith('bsnd'):
        args=[x.view(b,-1,n,d) for x in (q,k,v)]
        z=tn.npu_fused_infer_attention_score(*args,num_heads=n,scale=scale,
                                            input_layout='BSND',inner_precise=int(mode[-1]))[0]
        return z.view(b,s,h)
    return tn.npu_fused_infer_attention_score(q,k,v,num_heads=n,scale=scale,
                                            input_layout='BSH',inner_precise=int(mode[-1]))[0]

def feed8(t,h,layer,mode,aux):
    """Run FFN. The main stream owns every tensor that crosses streams."""
    if mode=='plain':
        return layer.fc2(layer.activation_fn(layer.fc1(h)))
    assert mode in FFN8 and not t.is_grad_enabled()
    m=h.view(-1,h.size(-1))
    chunks=m.chunk(int(mode[-1]),0)
    out=t.empty_like(m)
    def finish(i,act):
        t.addmm(layer.fc2.bias,act,layer.fc2.weight.t(),out=out.narrow(0,i,act.size(0)))
    if mode=='serial2':
        off=0
        for x in chunks:
            finish(off,layer.activation_fn(layer.fc1(x)))
            off+=x.size(0)
        return out.view_as(h)

    dev=t.npu
    main=dev.current_stream()
    if mode.startswith('parallel'):
        # Independent alternating FFNs on two streams, disjoint slices in out.
        aux.wait_stream(main)
        off=0
        for j,x in enumerate(chunks):
            if j%2:
                with dev.stream(aux):
                    finish(off,layer.activation_fn(layer.fc1(x)))
            else:
                finish(off,layer.activation_fn(layer.fc1(x)))
            off+=x.size(0)
        main.wait_stream(aux)
        return out.view_as(h)

    # Stage FC1(i+1) while vector units evaluate GELU(i). No concat/copy.
    # Keep both source and destination alive until the main stream has enqueued
    # its wait and GEMM, so reuse by the main-stream allocator is ordered.
    def consume(item):
        i,src,act,event=item
        main.wait_event(event)
        finish(i,act)
    last=None
    off=0
    for x in chunks:
        src=layer.fc1(x)
        act=t.empty_like(src)
        aux.wait_stream(main)
        done=dev.Event()
        with dev.stream(aux):
            t.ops.aten.gelu.out(src,approximate='none',out=act)
            done.record(aux)
        if last is not None:
            consume(last)
        last=(off,src,act,done)
        off+=x.size(0)
    consume(last)
    return out.view_as(h)

"""Multiplicity-preserving attention on compressed encoder frames.
FIA adds bias after scaling. FA legacy pse adds it before scaling.
For aligned shapes 900:1024 are masked on EVERY layer and stripped before decoding.
"""
import math
LAYOUT14={672: (580, 69, 13, 23), 900: (760, 100, 7, 40), 1056: (980, 37, 13, 39)}
SHAPE14={row[0]:s for s,row in LAYOUT14.items()}
class Mass:
    def __init__(self,t,tn,like,mode):
        self.mode=mode
        self.tn=tn
        algo,form,size=mode.split('_')
        self.algo=algo
        self.s=s=like.shape[1]
        split,num,stride,last=LAYOUT14[s]
        b=like.size(0)
        assert algo=='fa' and form=='batch' and size=='900'
        shape={'full':(1,20,s,s),'row':(1,20,1,s),'batch':(b,20,1,s),'one':(1,1,s,s)}[form]
        self.bias=like.new_zeros(shape)
        self.bias[:,:,:,split:split+num]=math.log(stride)*(8 if algo=='fa' else 1)
        self.mask=None
    def __call__(self,q,k,v):
        assert q.shape==k.shape==v.shape and q.shape[1]==self.s
        if self.algo=='fa':
            return self.tn.npu_fusion_attention(q,k,v,20,'BSH',pse=self.bias,atten_mask=self.mask,
              scale=0.125,keep_prob=1.,gen_mask_parallel=False,sync=True)[0]
        return self.tn.npu_fused_infer_attention_score(q,k,v,num_heads=20,scale=.125,input_layout='BSH',
                 pse_shift=self.bias,atten_mask=self.mask,inner_precise=int(self.algo[-1]))[0]

class Encoder:
    def __init__(self,engine,config):
        self.engine=engine
        self.cfg=config
        self.t=engine.torch
        self.f=self.t.nn.functional
        self.enc=engine.enc
        self.reference=engine.run_encoder
        self.graphs={}
        self.fused=None
        self.add_norm=None
        self.phase="initialize"
        self.variant=os.environ.get('FUSE7','clip')
        assert self.variant in ('clip','skip','pair','tanh','fast')
        assert self.variant=='pair' and config['stage']=='flat' and not config['graph']
        self.R8=os.environ.get('MASS8') or 'expand'
        self.at=[os.environ.get(m+'_ATTN','fa_tnd') for m in ['F','S']]
        self.ff=[os.environ.get('F_FFN','serial2'),os.environ.get('S_FFN','plain')]
        self.mass=None
        self.aux8=None
        self.meta=dict(mass8=self.R8,attention8=self.at,feed8=self.ff,fuse7=self.variant,config=config,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       packed_bytes=0,calls=0,graph_buckets=[],replays=0)
        _check(not self.enc.training,"Use an evaluation model")
        _check(not getattr(engine,"ct",None) and not getattr(engine.args,"short",False),
               "Full-window PyTorch Whisper required")
        _check(not getattr(engine.args,"graph",False),"Disable the original encoder graph")
        _check(not getattr(engine.args,"fp32_norm",False),"Use original Whisper normalization")
        self.frames=self.enc.embed_positions.weight.size(0)
        self.channels=self.enc.conv1.in_channels
        self.dim=self.enc.conv2.out_channels
        self.qkv=[]
        self.c1=self.c2=None
        if config['stage']=='off':
            return
        if config["attn"]=="fusion" or config["norm"]=="addln" or config["graph"]:
            _check(engine.device=="npu","Selected encoder kernel needs a real NPU")
            _check(self.enc.conv1.weight.dtype==self.t.float16,"NPU experiment expects FP16")
            import torch_npu
            if config["attn"]=="fusion":
                self.fused=torch_npu.npu_fusion_attention
            if config["norm"]=="addln":
                self.add_norm=torch_npu.npu_add_layer_norm
        with self.t.inference_mode():
            if config["conv"]=="gemm":
                self.c1=_pack_conv(self.enc.conv1)
            if config["conv"] in ("gemm","gemm2"):
                self.c2=_pack_conv(self.enc.conv2)
            self.qkv=[_pack_attention(self.t,layer.self_attn) if config["qkv"] else None
                      for layer in self.enc.layers]
            self.meta["packed_bytes"]=sum(x.numel()*x.element_size() for pair in self.qkv if pair for x in pair)
            self.meta["packed_bytes"]+=sum(p[0].numel()*p[0].element_size() for p in (self.c1,self.c2) if p)
            if self.add_norm is not None:
                self._probe_addln()

    def _residual_norm(self,resid,value,ln):
        # additional_output requests the residual sum in output 4. Validate
        # with a small synthetic tensor on this exact torch_npu installation.
        z=self.add_norm(resid,value,ln.weight,ln.bias,epsilon=ln.eps,additional_output=True)
        _check(len(z)==4 and z[0].shape==resid.shape and z[3].shape==resid.shape,
               "Unexpected npu_add_layer_norm schema")
        return z[3],z[0]

    def _probe_addln(self):
        t=self.t
        ln=self.enc.layers[0].final_layer_norm
        idx=t.arange(2*8*self.dim,device=ln.weight.device,dtype=t.float32).view(2,8,self.dim)
        x=(idx.sin()*.25).to(ln.weight.dtype)
        y=(idx.cos()*.125).to(ln.weight.dtype)
        residual,z=self._residual_norm(x,y,ln)
        ref=x+y
        target=ln(ref)
        err=float((residual-ref).abs().max().item())
        rel=float((z-target).abs().max().item())/max(1.,float(target.abs().max().item()))
        _check(err<=1.e-3 and rel<=.005 and residual.dtype==ref.dtype and z.dtype==target.dtype,
               f"npu_add_layer_norm probe failed: residual={err}, normalized={rel}")
        self.meta["addln_probe"]=dict(residual_abs=err,normalized_max_relative=rel)

    def frontend(self,x):
        f,enc=self.f,self.enc
        mode=self.cfg["conv"]
        if mode=="gemm":
            x=f.gelu(conv_gemm(self.t,x.transpose(1,2),self.c1))
            x=f.gelu(conv_gemm(self.t,x,self.c2))
        elif mode=="gemm2":
            x=f.gelu(enc.conv1(x)).transpose(1,2)
            x=f.gelu(conv_gemm(self.t,x,self.c2))
        elif mode=="conv2d":
            x=f.gelu(_conv2d(f,enc.conv1,x))
            x=f.gelu(_conv2d(f,enc.conv2,x)).transpose(1,2)
        else:
            x=f.gelu(enc.conv1(x))
            x=f.gelu(enc.conv2(x)).transpose(1,2)
        if x.shape[1] in getattr(self,'restore17',{}):
            x=x.index_select(1,self.restore17[x.shape[1]])
            assert x.shape[1]==1500
        # All positions are present in the standard 30 s window.
        z=(x+enc.embed_positions.weight[:x.shape[1]]).contiguous()
        split=getattr(self,'skip_silence_after',0)
        if split:
            assert z.shape[1]==1500 and split<=1450
            z=self.t.cat((z[:,:split],z[:,-50:]),dim=1).contiguous()
        return z

    def attention(self,x,sa,packed,i=None):
        b,s,d=x.shape
        stat=getattr(self,'quant10',None)
        if stat is not None and i is not None and stat.selected(i,'qkv',x):
            q,k,v=stat.project(i,'qkv',x).split(d,dim=-1)
        elif b==10 and i is not None and getattr(self,'group18',None) is not None:
            q,k,v=self.group18.project(i,x,sa)
        elif packed is not None:
            q,k,v=self.f.linear(x,*packed).split(d,dim=-1)
        else:
            q,k,v=sa.q_proj(x),sa.k_proj(x),sa.v_proj(x)
        # Preserve HF's multiply order. SDPA and FA must not scale twice.
        flat=self.cfg['stage'].startswith('flat')
        if flat:assert self.cfg['attn']=='fusion'
        else:q=q*sa.scaling
        bnsd=self.cfg["layout"]=="BNSD"
        if bnsd:
            def layout(y):
                return y.view(b,s,sa.num_heads,sa.head_dim).transpose(1,2).contiguous()
            q,k,v=layout(q),layout(k),layout(v)
        else:
            q,k,v=q.contiguous(),k.contiguous(),v.contiguous()
        if self.expand_kv is not None and self.R8!='expand':
            import torch_npu as tn
            if self.mass is None or self.mass.s!=s:self.mass=Mass(self.t,tn,q,self.R8)
            return sa.out_proj(self.mass(q,k,v))
        if self.expand_kv is not None:
            # Queries and FFN are compact. Restore the multiplicity of each
            # source group in K/V so the softmax mass of padding is preserved.
            assert not bnsd and flat and s==self.compact_len
            k=k.index_select(1,self.expand_kv)
            v=v.index_select(1,self.expand_kv)
        if self.cfg["attn"]=="fusion":
            import torch_npu as tn
            assert flat and not bnsd and sa.num_heads==20
            z=attend8(tn,q,k,v,self.at[int(self.expand_kv is not None)],sa.scaling)
        elif self.cfg["attn"]=="sdpa":
            z=self.f.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=False,scale=1.)
        else:
            z=self.t.matmul(self.f.softmax(self.t.matmul(q,k.transpose(2,3)),dim=-1),v)
        if bnsd:
            z=z.transpose(1,2).contiguous().view(b,s,d)
        return sa.out_proj(z)

    def block(self,x,i):
        layer=self.enc.layers[i]
        h=self.attention(layer.self_attn_layer_norm(x),layer.self_attn,self.qkv[i])
        if self.add_norm is not None:
            r,h=self._residual_norm(x,h,layer.final_layer_norm)
        else:
            r=x+h
            h=layer.final_layer_norm(r)
        h=layer.fc2(layer.activation_fn(layer.fc1(h)))
        # r is a fresh sum, never the graph input or a model parameter.
        if self.cfg["norm"]=="native":
            out=r+h
        else:
            out=r.add_(h)
        # Preserve the Transformers 4.57.6 post-FFN clamp on every FP16 layer.
        if out.dtype==self.t.float16 and self.variant=='clip':
            out.clamp_(min=-64504.,max=64504.)
        return out

    def body(self,x):
        start=getattr(self,'compress_from',0)
        split=getattr(self,'keep_to',0)
        self.expand_kv=None
        if split:
            # Preserve speech, convolution look-ahead and the last 40 position embeddings.
            assert x.shape[1]==1500 and split in SHAPE14
            size14=SHAPE14[split]
            _,groups14,stride14,last14=LAYOUT14[size14]
            assert self.pool_stride==stride14
            key=(split,self.pool_stride)
            if getattr(self,'compression_key',None)!=key:
                tail=1500-last14
                indices=list(range(split))
                reverse=list(indices)
                for j in range(split,tail,self.pool_stride):
                    n=min(self.pool_stride,tail-j)
                    reverse.extend([len(indices)]*n)
                    indices.append(j+n//2)
                reverse.extend(range(len(indices),len(indices)+last14))
                indices.extend(range(tail,1500))
                assert len(reverse)==1500 and len(indices)==len(set(reverse))
                assert len(indices)==size14 and start==0
                assert indices[split:-last14]==list(range(split+stride14//2,tail,stride14))
                assert indices[-last14:]==list(range(tail,1500))
                aligned=indices+([1499]*(1024-len(indices)) if self.R8.endswith('_1024') else [])
                self.reduce_index=self.t.tensor(aligned,device=x.device,dtype=self.t.long)
                self.full_index=self.t.tensor(reverse,device=x.device,dtype=self.t.long)
                self.compact_len=len(indices)
                self.compression_key=key
        for i in range(len(self.enc.layers)):
            if split and i==start:
                x=x.index_select(1,self.reduce_index)
                self.expand_kv=self.full_index
            if self.variant in ('skip','clip'):
                x=self.block(x,i)
                continue
            # No clamp in fused mode. Both residual and normalized outputs
            # come from AddLayerNorm. At a subsampling boundary, select
            # the same time positions from the two pointwise representations.
            layer=self.enc.layers[i]
            if not i:
                h=layer.self_attn_layer_norm(x)
            elif split and i==start:
                h=h.index_select(1,self.reduce_index)
            att=self.attention(h,layer.self_attn,self.qkv[i],i)
            r,h=self._residual_norm(x,att,layer.final_layer_norm)
            stat=getattr(self,'quant10',None)
            if stat is not None and h.shape[0]>1 and i in stat.layers and ('fc1' in stat.ops or 'fc2' in stat.ops):
                h=stat.feed(i,layer,h)
            else:
                h=feed8(self.t,h,layer,self.ff[int(self.expand_kv is not None)],self.aux8)
            norm=self.enc.layers[i+1].self_attn_layer_norm if i+1<len(self.enc.layers) else self.enc.layer_norm
            x,h=self._residual_norm(r,h,norm)
        y=self.enc.layer_norm(x) if self.variant in ('skip','clip') else h
        if split and not getattr(self,'use_mass',False):
            y=y.index_select(1,self.full_index)
        elif split:
            assert self.compact_len==SHAPE14[split]
            if self.R8.endswith('_1024'):
                assert y.shape[1]==1024
                y=y[:,:900,:].contiguous()
        return y

    def graph_body(self,x):
        key=(*tuple(x.shape),int(getattr(self,'keep_to',0)),int(getattr(self,'pool_stride',0) if getattr(self,'keep_to',0) else 0))
        dev=self.engine.acc
        if key not in self.graphs:
            _check(len(self.graphs)<self.cfg["graph_limit"],"ENC_GRAPH_LIMIT reached")
            self.phase='capture-warmup'
            self.engine.sync()
            start=time.perf_counter()
            buf=x.clone()
            stream=dev.Stream()
            stream.wait_stream(dev.current_stream())
            with dev.stream(stream):
                for _ in range(3):
                    ref=self.body(buf)
            dev.current_stream().wait_stream(stream)
            self.engine.sync()
            self.phase='capture-transformer-only'
            g=dev.NPUGraph()
            with dev.graph(g,stream=stream):
                output=self.body(buf)
            self.engine.sync()
            # Compare two distinct inputs before enabling this graph bucket.
            self.phase='verify-capture'
            errors=[]
            for source,expected in ((x,ref),(-x,self.body(-x))):
                buf.copy_(source)
                g.replay()
                self.engine.sync()
                delta=(output-expected).abs().max().item()
                _check(delta<=.001,f"Encoder graph mismatch: max_abs={delta}")
                errors.append(delta)
            self.graphs[key]=(g,stream,buf,output)
            self.meta['graph_buckets'].append(dict(shape=key,verify_abs=errors,
                                                 setup_ms=1000*(time.perf_counter()-start)))
        self.phase='replay'
        graph,stream,buf,output=self.graphs[key]
        buf.copy_(x)
        graph.replay()
        self.meta['replays']+=1
        return output

    def run(self,x):
        if self.cfg['stage']=='off' or getattr(self.engine,'original',False):
            return self.reference(x)
        _check(self.t.is_inference_mode_enabled() or not self.t.is_grad_enabled(),
               "Use torch.inference_mode for frozen encoder")
        _check(x.ndim==3 and x.shape[1]==self.channels and x.shape[-1] in (1200,1600,2000,2400,3000),"Unknown frame bucket")
        _check(x.dtype==self.enc.conv1.weight.dtype and x.device==self.enc.conv1.weight.device,
               "Unexpected encoder device or dtype")
        try:
            self.phase='conv-and-position'
            z=self.frontend(x)
            self.phase='transformer'
            y=self.graph_body(z) if self.cfg["graph"] else self.body(z)
            self.meta["calls"]+=1
            return y
        except Exception as exc:
            raise RuntimeError(f"encoder {self.phase} shape={tuple(x.shape)}, policy={self.cfg}: {exc}") from exc

def install(engine):
    """Patch this object only, leaving reference path, decoder and model untouched."""
    _check(not hasattr(engine,'_encoder_opt'),"Encoder already installed")
    enc=Encoder(engine,options())
    engine._encoder_opt=enc
    engine.host['encoder_opt']=enc.meta
    def patched(self,x):
        return self._encoder_opt.run(x)
    engine.run_encoder=types.MethodType(patched,engine)
    return enc.meta

def uninstall(engine):
    enc=engine._encoder_opt
    engine.run_encoder=enc.reference
    engine.host.pop('encoder_opt',None)
    del engine._encoder_opt
    return enc.meta


"""Static W8A8 Whisper projections. Preparation is never in the inference graph.

Each input channel has a fixed FP16 multiplier g. We pack W/g, so a runtime
matrix product uses a single INT8 conversion, INT32 accumulation + bias and
a per-output-channel dequantization. No dynamic range reduction or per-token
rescale. Caller must calibrate on examples disjoint from evaluation.
"""
from types import SimpleNamespace
def prepare(t,tn,weight,bias,calibration,layout='nt',alpha=.5,headroom=1.08):
    n,k=weight.shape
    assert weight.dtype==bias.dtype==calibration.dtype==t.float16
    assert calibration.ndim==2 and calibration.shape[-1]==k and calibration.shape[0]>0
    assert bias.shape==(n,) and layout in ('nt','nd','nz') and headroom>=1 and 0<=alpha<=1
    dev=weight.device
    # Offline calibration on the host, even for a device-resident checkpoint.
    w=weight.detach().cpu().float()
    a=calibration.detach().cpu().float().abs().amax(dim=0).clamp_min(1.e-5)
    b=bias.detach().cpu().double()
    smooth=a.pow(alpha)/w.abs().amax(dim=0).clamp_min(1.e-6).pow(1.-alpha)
    sx=(a/smooth).max()*headroom/127.
    g=(smooth*sx).reciprocal().clamp(1.e-4,60000.).half().contiguous()
    assert t.isfinite(g).all() and g.min()>0
    effective=w/g.float().unsqueeze(0)
    step=(effective.abs().amax(dim=1)/127.).clamp_min(1.e-10)
    # Include both the bias and the largest admissible dot product.
    lim=(1<<31)-1-k*127*128
    assert lim>1
    step=t.maximum(step,(b.abs()/(lim-1)).float()*1.00001)
    q=(effective/step[:,None]).round().clamp(-127,127).to(t.int8)
    qb=(b/step.double()).round()
    assert t.isfinite(step).all() and qb.abs().max()<=lim
    qb=qb.to(t.int32).contiguous()
    unit=step.to(dev)
    if tn is None:
        assert dev.type=='cpu'
        encoded=unit
    else:
        encoded=tn.npu_trans_quant_param(unit.contiguous())
        assert encoded.numel()==n and encoded.dtype==t.int64
    mat=q.to(dev).t() if layout=='nt' else q.t().contiguous().to(dev)
    if layout=='nz' and tn is not None:mat=tn.npu_format_cast(mat,29)
    return SimpleNamespace(w=mat,b=qb.to(dev),gain=g.to(dev),unit=unit,encoded=encoded,
                           rows=n,cols=k,layout=layout,alpha=alpha,headroom=headroom)

def linear(t,tn,x,bank):
    assert x.ndim==2 and x.shape[1]==bank.cols and x.dtype==t.float16
    if tn is None:
        q=(x.float()*bank.gain.float()).round().clamp(-128,127).to(t.int32)
        return ((q@bank.w.int()+bank.b).float()*bank.unit).half()
    q=tn.npu_quantize(x,bank.gain,None,t.qint8,-1,False)
    return tn.npu_quant_matmul(q,bank.w,bank.encoded,bias=bank.b,output_dtype=t.float16)

"""Encoded into enc_opt.py on 910B2. Uses pre-measurement activations only."""
class StaticEncoder10:
    def __init__(self,opt):
        import torch_npu as tn
        self.tn=tn
        self.opt=opt
        self.t=opt.t
        self.ops=tuple(os.environ.get('INT10_OPS','fc1,qkv,fc2').split(','))
        self.first=int(os.environ.get('INT10_FIRST','1'))
        self.end=int(os.environ.get('INT10_END','31'))
        self.alpha=float(os.environ.get('INT10_ALPHA','.5'))
        self.headroom=float(os.environ.get('INT10_HEAD','1.08'))
        assert set(self.ops)<=set(('fc1','fc2','qkv'))
        assert 0<=self.first<self.end<=len(opt.enc.layers)
        self.layers=range(self.first,self.end)
        self.amax={}
        self.bank={}
        self.calibrating=True
        self.stats=opt.meta['static10']=dict(ops=self.ops,first=self.first,end=self.end,
            alpha=self.alpha,headroom=self.headroom,scheme='static W8A8, integer bias, dequant FP16, FP16 decoder',
            calibration='first 50 unlabelled warm-up inputs; included in development split',calls={},banks={})

    def selected(self,i,op,x):
        if i not in self.layers or op not in self.ops or x.shape[0]==1:return False
        assert x.shape[1] in (672, 900, 1056, 1500)
        key=1500,i,op
        if self.calibrating:
            # One channel-wise max vector per layer, no raw audio or target text.
            z=x.view(-1,x.shape[-1]).abs().amax(dim=0)
            self.amax[key]=self.t.maximum(self.amax[key],z) if key in self.amax else z
            return False
        if key not in self.bank:raise ValueError(f'uncalibrated static projection {key}')
        return True

    def project(self,i,op,x):
        b,s,k=x.shape
        bank=self.bank[1500,i,op]
        counts=self.stats['calls']
        name=f'{s}:{op}'
        counts[name]=counts.get(name,0)+1
        return linear(self.t,self.tn,x.contiguous().view(b*s,k),bank).view(b,s,bank.rows)

    def feed(self,i,layer,x):
        z=self.project(i,'fc1',x) if self.selected(i,'fc1',x) else layer.fc1(x)
        z=layer.activation_fn(z)
        if self.selected(i,'fc2',z):return self.project(i,'fc2',z)
        return layer.fc2(z)

    def freeze(self):
        opt=self.opt
        assert self.calibrating
        lengths=sorted(set(x[0] for x in self.amax))
        assert 1500 in lengths
        import hashlib
        for s in lengths:
            sig=hashlib.sha256()
            logical=0
            for i in self.layers:
                layer=opt.enc.layers[i]
                for op in self.ops:
                    a=self.amax[s,i,op].unsqueeze(0)
                    if op=='qkv':
                        w,b=_pack_attention(self.t,layer.self_attn)
                    else:
                        mod=getattr(layer,op)
                        w,b=mod.weight,mod.bias
                    q=prepare(self.t,self.tn,w,b,a,layout='nt',alpha=self.alpha,headroom=self.headroom)
                    self.bank[s,i,op]=q
                    logical+=q.w.numel()
                    sig.update(a.cpu().numpy().tobytes())
                    del w,b,a
            self.stats['banks'][str(s)]=dict(calibration_sha256=sig.hexdigest(),parameters=logical)
        assert len(self.bank)==len(lengths)*len(self.layers)*len(self.ops)
        self.calibrating=False
        self.amax.clear()
        print('STATIC10 prepared',self.stats,flush=True)

def calibrate10(eng,items,combo):
    if getattr(eng._encoder_opt,'quant10',None) is not None:raise RuntimeError('repeated calibration')
    opt,t=eng._encoder_opt,eng.torch
    import os,numpy as np
    with t.inference_mode():
        opt.quant10=StaticEncoder10(opt)
        widths=[False]+([True] if combo=='early15' else [])
        assert len(items)>=50
        sample=items[:50]
        opt.quant10.stats['calibration_ids']=[x.id for x in sample]
        for short in widths:
            opt.compress_from=0
            opt.pool_stride=7
            opt.keep_to=760 if short else 0
            opt.use_mass=short
            if short:
                # Use only short waveforms and do not truncate speech.
                sample=[r for r in items if len(r.pcm)<=480000][:50]
                assert len(sample)==50
                opt.quant10.stats['short_calibration_ids']=[x.id for x in sample]
            for j in range(0,50,10):
                audio=[np.frombuffer(x.pcm,dtype='<i2').astype('float32')/32768 for x in sample[j:j+10]]
                mel=eng.fe(audio,sampling_rate=16000,return_tensors='pt',padding='max_length',truncation=False)
                u=mel.input_features.contiguous().to(device=eng.device,dtype=eng.dtype)
                assert tuple(u.shape)==(10,128,3000)
                y=eng.run_encoder(u)
                assert y.shape[1]==(900 if short else 1500)
                del y,u,mel
                eng.sync()
        opt.keep_to=0
        opt.use_mass=False
        opt.quant10.freeze()
        opt.quant10.stats['shared_calibration_lengths']=[1500,900] if len(widths)==2 else [1500]
        assert len(opt.quant10.stats['banks'])==1
        eng.host['static10']=opt.quant10.stats
        eng.sync()
        eng.acc.empty_cache()

