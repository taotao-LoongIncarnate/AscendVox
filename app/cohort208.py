"""Select decoder rows by their live tokens, with each cache fixed for the request lifetime."""
from itertools import combinations
import torch as t
from torch.nn.functional import linear,embedding
from bind2 import need,groups
from pair203 import Pair

def masks():
    return tuple(ids for b in (2,3,4,5)for ids in combinations(range(5),b))

def bind_five(a,b,c,d,last):
    ss=(a,b,c,d,last)
    need(len({id(s.cache)for s in ss})==5 and all(s.decoder is a.decoder and s.proj is a.proj and
         s.device==a.device and s.b==1 and s.p==4 and s.length==260 and s.stats['frames']==1500
         and not s.sealed and s.kv_ptrs is None and s.engine.dtype==s.cross_marker.dtype==t.half for s in ss),'owners')
    roots=([],[])
    for cross,blocks in enumerate(roots):
        for module,*layers in zip(a.decoder.layers,*(groups(s)[cross]for s in ss),strict=True):
            attn=module.encoder_attn if cross else module.self_attn
            size=1500 if cross else 260
            need(len(set(map(id,layers)))==5 and all(x.max_cache_len==size and not x.is_initialized for x in layers),'fresh layers')
            shape=(5,attn.num_heads,size,attn.head_dim)
            kv=tuple(a.cross_marker.new_empty(shape)for _ in range(2))
            blocks.append(kv)
            for row,x in enumerate(layers):
                x.max_batch_size,x.num_heads,x.head_dim=1,shape[1],shape[-1]
                x.dtype,x.device=kv[0].dtype,kv[0].device
                x.keys,x.values=(plane.narrow(0,row,1)for plane in kv)
                x.is_initialized=True
    verify(roots,*ss)
    return roots

def verify(roots,*ss):
    bases=set()
    need(len(ss)==5 and len(roots)==2,'row count')
    for c,blocks in enumerate(roots):
        for kv,*layers in zip(blocks,*(groups(s)[c]for s in ss),strict=True):
            for plane,key in zip(kv,('keys','values'),strict=True):
                ptr=plane.untyped_storage().data_ptr()
                need(ptr not in bases and plane.is_contiguous() and plane.shape[0]==5 and
                     ptr==plane.data_ptr() and plane.storage_offset()==0,'root')
                bases.add(ptr)
                for j,x in enumerate(layers):
                    u=getattr(x,key)
                    off=j*plane.stride(0)
                    need(u.untyped_storage().data_ptr()==ptr and u.storage_offset()==off and
                         u.is_contiguous() and u.stride()==plane.stride() and u.dtype==plane.dtype
                         and u.shape==(1,*plane.shape[1:]) and u.device==plane.device
                         and u.data_ptr()==ptr+off*plane.element_size(),'stale view')
    for s in ss:
        if s.kv_ptrs is not None:need(s.addresses()==s.kv_ptrs,'stale KV')

class Op:
    def __init__(self,path):
        import ctypes as ct,torch_npu
        self.lib=ct.CDLL(str(path))
        self.call=self.lib.self227_launch
        self.call.argtypes=[ct.c_void_p]*7+[ct.c_uint32]*2
        self.call.restype=ct.c_int
        self.format=torch_npu.get_npu_format


    def attend(self,ids,qkv,k,v,pos,done):
        width=len(ids)
        index=sum(r<<(3*i) for i,r in enumerate(ids))
        y=t.empty((width,1,1280),dtype=t.half,device=qkv.device)
        need(qkv.shape==(width,1,3840)and k.shape==v.shape==(5,20,260,64) and
             pos.shape==done.shape==(width,)and pos.dtype==t.long and done.dtype==t.bool,'self input')
        tensors=(qkv,y,k,v,pos,done)
        need(all(x.device==y.device and x.is_contiguous() and x.data_ptr()%32==0 and
                 x.storage_offset()==0 for x in tensors),'buffers')
        need(all(x.dtype==t.half and int(self.format(x))in(0,2)for x in tensors[:4]),'self format')
        ptr=[qkv.data_ptr(),y.data_ptr(),k.data_ptr(),v.data_ptr(),pos.data_ptr(),done.data_ptr()]
        need(len(set(ptr))==6 and self.call(t.npu.current_stream().npu_stream,*ptr,width,index)==0,'submit')
        return y

class Cohort(Pair):
    def __init__(self,slots,ids,roots,params,op):
        verify(roots,*slots)
        need(ids in masks(),'bad group')
        self.ids,self.roots,self.params,self.op=ids,roots,params,op
        self.ss=tuple(slots[j]for j in ids)
        a=self.ss[0]
        self.decoder=a.decoder
        self.project=a.proj
        self.mask=a.mask40.later.expand(len(ids),-1).contiguous()
        self.eos=a.eos
        need(all(t.equal(a.mask40.later,s.mask40.later) and t.equal(a.eos,s.eos)for s in self.ss),'token rules')
        need(len(params)==len(self.decoder.layers),'layer count')
        self.nh=self.decoder.layers[0].self_attn.num_heads
        self.d=self.decoder.layers[0].self_attn.head_dim

    def step(self):
        ids,ss=self.ids,self.ss
        width=len(ids)
        pos=t.cat([s.pos for s in ss])
        tok=t.cat([s.input for s in ss],0)
        done=t.cat([s.done for s in ss])
        d=self.decoder
        x=d.embed_tokens(tok)+embedding(pos,d.embed_positions.weight).unsqueeze(1)
        for i,l in enumerate(d.layers):
            m=l.self_attn
            qkv=linear(l.self_attn_layer_norm(x),*self.params[i])
            x=x+m.out_proj(self.op.attend(ids,qkv,*self.roots[0][i],pos,done))
            m=l.encoder_attn
            q=(m.q_proj(l.encoder_attn_layer_norm(x))*m.scaling).view(width,self.nh,1,self.d)
            y=self.op.cross(ids,q,*self.roots[1][i])
            x=x+m.out_proj(y.reshape(width,1,-1))
            x=x+l.fc2(l.activation_fn(l.fc1(l.final_layer_norm(x))))
        raw=self.project(d.layer_norm(x)[:,0,:])
        post=raw.clone()
        post.masked_fill_(self.mask,float('-inf'))
        pick=self.live309=post.argmax(1)
        stopped=pick.eq(self.eos)
        for j,s in enumerate(ss):
            p=pick[j:j+1]
            s.tokens.index_copy_(0,s.pos,p.view(1,1))
            s.input.copy_(p.view(1,1))
            s.done.copy_(stopped[j:j+1])
            s.pos.add_(1)
        return raw,post,stopped

from dynamic231 import Table
from rows_op324 import Rows324

class Mapped(Cohort):
    def __init__(self,slots,width,roots,params,tab,rows):
        ids=tuple(range(width))
        super().__init__(slots,ids,roots,params,None)
        self.tab=tab
        self.rows=rows
        self.route=tab.refs[ids].clone()
        self.bound=None
    def apply(self,ids):
        if self.bound!=ids:
            self.route.copy_(self.tab.refs[ids])
            self.bound=ids
        self.replay()

    def step(self):
        ids,ss=self.ids,self.ss
        width=len(ids)
        pos,tok,done=self.tab.read(self.route,width)
        d=self.decoder
        x=d.embed_tokens(tok)+embedding(pos,d.embed_positions.weight).unsqueeze(1)
        for i,l in enumerate(d.layers):
            m=l.self_attn
            qkv=linear(l.self_attn_layer_norm(x),*self.params[i])
            x=x+m.out_proj(self.tab.attend(self.route,qkv,*self.roots[0][i],pos,done))
            m=l.encoder_attn
            if self.d!=64 or m.scaling!=0.125:raise ValueError('cross head shape')
            q=m.q_proj(l.encoder_attn_layer_norm(x)).view(width,self.nh,1,self.d)
            y=self.rows.projected(self.route,q,*self.roots[1][i])
            x=x+m.out_proj(y.reshape(width,1,-1))
            x=x+l.fc2(l.activation_fn(l.fc1(l.final_layer_norm(x))))
        raw=self.project(d.layer_norm(x)[:,0,:])
        post=raw.clone()
        post.masked_fill_(self.mask,float('-inf'))
        pick=self.live309=post.argmax(1)
        stopped=pick.eq(self.eos)
        self.tab.move(self.route,pos,pick,stopped,width,1)
        return raw,post,stopped

class Pointer:
    def __init__(self,parent,ids):
        need(len(parent.ids)==len(ids) and ids in parent.tab.refs,'dynamic key')
        self.g=parent
        self.ids=ids
        self.raw,self.post,self.stop=parent.raw,parent.post,parent.stop
    def replay(self):self.g.apply(self.ids)


from fusion249 import first249
class Normalized249(Mapped):
    def step(self):
        ids,ss=self.ids,self.ss
        width=len(ids)
        pos,tok,done=self.tab.read(self.route,width)
        d=self.decoder
        x=d.embed_tokens(tok)+embedding(pos,d.embed_positions.weight).unsqueeze(1)
        h=first249(x,d.layers[0].self_attn_layer_norm,width)
        for i,l in enumerate(d.layers):
            m=l.self_attn
            qkv=linear(h,*self.params[i])
            x,h=self.fuse249(x,m.out_proj(self.tab.attend(self.route,qkv,*self.roots[0][i],pos,done)),3*i)
            m=l.encoder_attn
            if self.d!=64 or m.scaling!=0.125:raise ValueError('cross head shape')
            q=m.q_proj(h).view(width,self.nh,1,self.d)
            y=self.rows.projected(self.route,q,*self.roots[1][i])
            x,h=self.fuse249(x,m.out_proj(y.reshape(width,1,-1)),3*i+1)
            x,h=self.fuse249(x,l.fc2(l.activation_fn(l.fc1(h))),3*i+2)
        raw=self.project(h[:,0,:])
        post=raw.clone()
        post.masked_fill_(self.mask,float('-inf'))
        pick=self.live309=post.argmax(1)
        stopped=pick.eq(self.eos)
        self.tab.move(self.route,pos,pick,stopped,width,1)
        return raw,post,stopped

