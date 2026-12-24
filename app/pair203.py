"""Fuse only two ready one-token steps. Private positions and tokens, two slices per KV plane."""
import torch as t
from torch.nn.functional import linear,embedding
from bind2 import verify,need

class Pair:
    def __init__(self,a,b,roots,params,attend,cross):
        verify(roots,a,b)
        need(a.decoder is b.decoder and a.proj is b.proj and a is not b,'models')
        self.ss=(a,b)
        self.roots=roots
        self.params=params
        self.attend=attend
        self.cross=cross
        self.decoder=a.decoder
        self.project=a.proj
        self.mask=a.mask40.later.expand(2,-1).contiguous()
        self.eos=a.eos
        need(t.equal(a.mask40.later,b.mask40.later)and t.equal(a.eos,b.eos),'token rules')
        need(len(params)==len(self.decoder.layers),'layer count')
        self.nh=self.decoder.layers[0].self_attn.num_heads
        self.d=self.decoder.layers[0].self_attn.head_dim

    def step(self):
        # Caller issues a step only for two live slots. A finished slot must leave before re-entry.
        a,b=self.ss
        pos=t.cat((a.pos,b.pos))
        ids=t.cat((a.input,b.input),0)
        done=t.cat((a.done,b.done))
        d=self.decoder
        x=d.embed_tokens(ids)+embedding(pos,d.embed_positions.weight).unsqueeze(1)
        for i,l in enumerate(d.layers):
            m=l.self_attn
            qkv=linear(l.self_attn_layer_norm(x),*self.params[i])
            x=x+m.out_proj(self.attend(qkv,*self.roots[0][i],pos,done))
            m=l.encoder_attn
            q=(m.q_proj(l.encoder_attn_layer_norm(x))*m.scaling).view(2,self.nh,1,self.d)
            y=self.cross(q,*self.roots[1][i])
            x=x+m.out_proj(y.reshape(2,1,-1))
            x=x+l.fc2(l.activation_fn(l.fc1(l.final_layer_norm(x))))
        raw=self.project(d.layer_norm(x)[:,0,:])
        post=raw.clone()
        post.masked_fill_(self.mask,float('-inf'))
        pick=post.argmax(1)
        stopped=pick.eq(self.eos)
        for j,s in enumerate(self.ss):
            # Use original per-request history. Single and dual graphs require no state copy.
            p=pick[j:j+1]
            s.tokens.index_copy_(0,s.pos,p.view(1,1))
            s.input.copy_(p.view(1,1))
            s.done.copy_(stopped[j:j+1])
            s.pos.add_(1)
        return raw,post,stopped

    def capture(self):
        a=self.ss[0].engine.acc
        stream=self.ss[0].stream
        self.graph=a.NPUGraph()
        def reset():
            for j,s in enumerate(self.ss):
                s.pos.fill_(4+j)
                s.done.zero_()
                s.input.copy_(s.tokens[3:4])
        a.synchronize()
        with a.stream(stream):
            for _ in range(3):
                reset()
                self.step()
            reset()
        a.synchronize()
        with a.graph(self.graph,stream=stream):
            self.raw,self.post,self.stop=self.step()
        a.synchronize()
        self.replay=self.graph.replay

class Row:
    """The same B1 self174 launch with an exact pointer check for the selected row."""
    def __init__(self,orig,params,roots,index,slot):
        self.orig,self.params=orig,params
        self.valid={tuple(v[index].data_ptr() for v in pair) for pair in roots[0]}
        self.slot=slot

    def __call__(self,qkv,k,v,pos,done):
        from projection185 import regions
        need((k.data_ptr(),v.data_ptr()) in self.valid and
             pos is self.slot.pos and done is self.slot.done,'row mismatch')
        need(all(tensor.is_contiguous() and tensor.shape==(1,20,260,64)
            and tensor.dtype==t.half and tensor.data_ptr()%32==0 and
            int(self.orig.format(tensor)) in (0,2)for tensor in (k,v)),'row layout')
        need(int(self.orig.format(qkv)) in (0,2),'QKV format')
        y=t.empty((1,1,1280),dtype=qkv.dtype,device=qkv.device)
        need(int(self.orig.format(y)) in (0,2),'output format')
        ptr=[*regions(qkv),y.data_ptr(),k.data_ptr(),v.data_ptr(),pos.data_ptr(),done.data_ptr()]
        need(len(set(ptr))==8 and self.orig.call(t.npu.current_stream().npu_stream,*ptr)==0,'B1 submission')
        return y

class DualOp:
    def __init__(self,lib):
        import ctypes as ct,torch_npu
        self.format=torch_npu.get_npu_format
        self.lib=ct.CDLL(str(lib))
        self.call=self.lib.self203_launch
        self.call.argtypes=[ct.c_void_p]*7
        self.call.restype=ct.c_int
        self.ifa=torch_npu.npu_incre_flash_attention

    def cross(self,q,k,v):
        need(q.shape==(2,20,1,64)and k.shape==v.shape==(2,20,1500,64) and
             all(x.is_contiguous() and x.dtype==t.half for x in (q,k,v)),'cross input')
        return self.ifa(q,k,v,atten_mask=None,num_heads=20,scale_value=1.0,input_layout='BNSD',inner_precise=0)

    def __call__(self,qkv,k,v,pos,done):
        y=t.empty((2,1,1280),dtype=t.half,device=qkv.device)
        need(qkv.shape==(2,1,3840)and k.shape==v.shape==(2,20,260,64) and pos.shape==done.shape==(2,)
             and pos.dtype==t.long and done.dtype==t.bool,'self input')
        tensors=(qkv,y,k,v,pos,done)
        need(all(x.device==y.device and x.is_contiguous() and x.data_ptr()%32==0 and
                 x.storage_offset()==0 for x in tensors),'self buffers')
        need(all(x.dtype==t.half and int(self.format(x))in (0,2)for x in tensors[:4]),'format')
        ptr=[x.data_ptr() for x in tensors]
        need(len(set(ptr))==6 and self.call(t.npu.current_stream().npu_stream,*ptr)==0,'B2 submission')
        return y
