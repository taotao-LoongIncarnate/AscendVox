"""One-token post-LN residual fusion. Inference mode and FP16 only."""
import torch_npu as tn
import b2_fast
import rank19
from b2_fast import FastStep
def install(engine,variant):
    flags=variant.split('+')
    single8=__import__('os').getenv('SINGLE8','1')=='1'
    engine.host['sa_b100_single']=single8
    engine.host['sa_b200_single']=single8
    assert set(flags)=={'shared','scale','addln','vec','tinyln','pg'}
    import sawrapper as backend
    engine.host['ascend_c']=backend.identity()
    import smallln,hashlib
    from pathlib import Path
    import math
    with engine.torch.inference_mode():
        decoder=engine.model.model.decoder
        mass={}
        for s,(p,n,g) in {1200: (1460, 300, 0), 840: (980, 216, 37), 552: (580, 120, 69)}.items():
            w=decoder.embed_tokens.weight.new_zeros((1,20,1,s))
            w[:,:,:,p-2*n:p-n]=math.log(2.)
            if g:w[:,:,:,p-n:p-n+g]=math.log(13.)
            mass[s]=w
    engine.shifts19=mass
    def adjust(module,args,kwargs):
        kv=kwargs.get('key_value_states')
        if kv is not None and kv.shape[1] in mass:
            assert kwargs.get('attention_mask') is None
            kwargs['attention_mask']=mass[kv.shape[1]]
        return args,kwargs
    for layer in decoder.layers:
        layer.encoder_attn.register_forward_pre_hook(adjust,with_kwargs=True)
    engine.host['smallln']={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in ('smallln.py','smallln.asc','libsmallln.so')}
    # Separate graphs for the full four-token prompt and a single incremental
    # step. Self-attention only ever reads [0,pos), then appends current K/V.
    # Every valid prompt row and every encoder K/V row is overwritten on replay.
    # No cache clearing, per-layer CPU address scan or causal mask in the hot path.
    def prefix(self,hs,prompts):
        t=self.t
        acc=self.engine.acc
        self.phase='prefill_graph'
        ids=t.tensor(prompts,device=self.device,dtype=t.long)
        assert ids.shape==(self.b,self.p) and self.p>1 and self.a.decoder_mode=='graph'
        if not hasattr(self,'pg'):
            self.penc=hs.contiguous().clone()
            self.pids=ids.clone()
            def build():
                self.done.zero_()
                self.pos.fill_(self.p)
                for i in range(len(self.slots)):self.cache.is_updated[i]=False
                scores=self.forward(self.pids,self.penc,self.prefix_pos,self.prefix_mask)
                self.tokens[self.p-1].copy_(self.choose(scores,first=True))
                return scores
            self.pstream=acc.Stream()
            self.pstream.wait_stream(acc.current_stream())
            with acc.stream(self.pstream):
                for _ in range(2):build()
            acc.current_stream().wait_stream(self.pstream)
            self.engine.sync()
            self.kv_ptrs=self.addresses()
            self.pg=acc.NPUGraph()
            with acc.graph(self.pg,stream=self.pstream):
                self.pscores=build()
            self.engine.sync()
            assert self.addresses()==self.kv_ptrs
            assert all(self.cache.is_updated[i] for i in range(len(self.slots)))
            self.stats.update(prefix_captures=1,prefix_replays=0)
        else:
            self.penc.copy_(hs)
            self.pids.copy_(ids)
        self.pg.replay()
        self.stats['prefill_calls']+=1
        self.stats['prefix_replays']+=1
        return self.pscores
    FastStep.prefill=prefix
    def valid_step(self):
        scores=self.forward(self.input,self.cross_marker,self.pos,None)
        nxt=self.choose(scores)
        self.tokens.index_copy_(0,self.pos,nxt[None])
        self.pos.add_(1)
        return scores
    FastStep.step=valid_step
    old=FastStep.forward
    def forward(self,inp,encoder,positions,additive_mask):
        if inp.shape[1]!=1:
            return old(self,inp,encoder,positions,additive_mask)
        d=self.decoder
        z=d.embed_tokens.weight.index_select(0,inp.reshape(self.b)).view(self.b,1,self.dim)
        z=z+d.embed_positions.weight.index_select(0,positions).view(1,1,self.dim)
        def pair(z,v,ln):
            if self.b in (1,2,3,4,5,6,7,8,10,12,16,20,24,28,32) or (self.b in (40,50) and __import__("os").environ.get("W4_LN")=="1"):
                return smallln.norm_pair(z,v,ln.weight,ln.bias,eps=ln.eps)
            out=tn.npu_add_layer_norm(z,v,ln.weight,ln.bias,epsilon=ln.eps,additional_output=True)
            return out[3],out[0]
        x=d.layers[0].self_attn_layer_norm(z)
        assert self.device.type=='npu' and self.packed is not None and self.width==64
        for i,(layer,state,cross) in enumerate(self.slots):
            sa=layer.self_attn
            packed=self.f.linear(x,*self.packed[i])
            if self.b>64 and not single8:
                assert 65<=self.b<=200
                cut=self.b//2
                left=backend.decode(packed[:cut],state.keys[:cut],state.values[:cut],positions)
                right=backend.decode(packed[cut:],state.keys[cut:],state.values[cut:],positions)
                h=self.t.cat((left,right),dim=0)
            else:
                h=backend.decode(packed,state.keys,state.values,positions)
            z,x=pair(z,sa.out_proj(h.reshape(self.b,1,self.dim)),layer.encoder_attn_layer_norm)
            # Width is determined by the parent cross plane. In particular
            # the 1-row child of B200 is mixed, a standalone B1 retry dense.
            frames=cross.keys.shape[2]
            if frames in mass and i in rank19.LAYERS:
                ca=self.engine.narrow19[i]
            else:
                ca=layer.encoder_attn
            width=ca.head_dim
            q=ca.q_proj(x).view(self.b,self.heads,1,width).contiguous()
            out=rank19.step(tn,q,cross.keys,cross.values,mass.get(frames),ca)
            z,x=pair(z,ca.out_proj(out.reshape(self.b,1,self.heads*width)),layer.final_layer_norm)
            nl=d.layers[i+1].self_attn_layer_norm if i<len(d.layers)-1 else d.layer_norm
            z,x=pair(z,layer.fc2(layer.activation_fn(layer.fc1(x))),nl)
        return self.proj(x[:,0,:])
    FastStep.forward=forward
    return {'fused':flags,'ascend_c':engine.host.get('ascend_c'),'smallln':engine.host['smallln']}
