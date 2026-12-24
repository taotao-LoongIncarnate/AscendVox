"""Bound control plane for a single decode stream, immutable slot pointers and resident IDs."""
import ctypes as ct
from itertools import combinations
import torch as t

def need(value,why):
    if not value:raise RuntimeError(why)
def word(ids):
    need(type(ids)==tuple and 2<=len(ids)<=5 and all(type(i)==int and 0<=i<5 for i in ids)
         and tuple(sorted(set(ids)))==ids,'invalid physical rows')
    return sum(x<<(3*j)for j,x in enumerate(ids))

def groups():
    return tuple(ids for n in range(2,6)for ids in combinations(range(5),n))

def controls(ss):
    need(len(ss)==5,'expected five control blocks')
    result=[]
    for s in ss:
        for x,d,shape in ((s.pos,t.long,(1,)),(s.input,t.long,(1,1)),(s.done,t.bool,(1,)),(s.tokens,t.long,(260,1))):
            need(x.shape==shape and x.dtype==d and x.device==ss[0].pos.device and x.is_contiguous()
                 and x.storage_offset()==0 and x.data_ptr()%32==0,'private slot layout')
            result.append(x)
    need(len(set(x.data_ptr()for x in result))==20,'shared controls')
    return tuple(result)

class Table:
    def __init__(self,path,ss):
        self.ss=tuple(ss)
        self.views=controls(ss)
        self.device=self.views[0].device
        self.pointers=[x.data_ptr()for x in self.views]
        self.table=t.tensor(self.pointers,dtype=t.int64).to(self.device)
        need(self.table.cpu().tolist()==self.pointers,'unrepresentable address')
        self.lib=ct.CDLL(str(path))
        self.call=self.lib.control231_launch
        self.call.argtypes=[ct.c_void_p]*6+[ct.c_uint32]*2
        self.call.restype=ct.c_int
        self.refs={ids:t.tensor([word(ids)],dtype=t.int32,device=self.device)for ids in groups()}
        self.dispatch=self.lib.self231_launch
        self.dispatch.argtypes=[ct.c_void_p]*8+[ct.c_uint32]
        self.dispatch.restype=ct.c_int
    def verify(self):
        need([x.data_ptr()for x in controls(self.ss)]==self.pointers==self.table.cpu().tolist(),'control address changed')
        need(all(x.item()==word(k)for k,x in self.refs.items()),'routing constant corrupted')
    def move(self,route,pos,tok,done,width,mode):
        data=(self.table,route,pos,tok,done)
        need(2<=width<=5 and pos.shape==done.shape==(width,)and tok.numel()==width and
             pos.dtype==tok.dtype==t.int64 and done.dtype==t.bool and route.dtype==t.int32 and route.shape==(1,)
             and all(x.is_contiguous() and x.device==self.device and x.storage_offset()==0 and x.data_ptr()%32==0 for x in data),'staging geometry')
        ptr=[x.data_ptr()for x in data]
        need(len(set(ptr))==5 and self.call(t.npu.current_stream().npu_stream,*ptr,width,mode)==0,'row control')
    def read(self,route,w):
        pos=t.empty((w,),device=self.device,dtype=t.int64)
        tok=t.empty((w,1),device=self.device,dtype=t.int64)
        done=t.empty((w,),device=self.device,dtype=t.bool)
        self.move(route,pos,tok,done,w,0)
        return pos,tok,done
    def attend(self,route,qkv,k,v,pos,done):
        import torch_npu
        width=pos.numel()
        y=t.empty((width,1,1280),device=self.device,dtype=t.half)
        data=(qkv,y,k,v,pos,done,route)
        need(2<=width<=5 and qkv.shape==(width,1,3840) and k.shape==v.shape==(5,20,260,64) and
             pos.shape==done.shape==(width,)and pos.dtype==t.long and done.dtype==t.bool and
             route.shape==(1,)and route.dtype==t.int32,'self shape')
        need(all(x.device==self.device and x.is_contiguous() and x.storage_offset()==0 and
                 x.data_ptr()%32==0 for x in data) and all(x.dtype==t.half and int(torch_npu.get_npu_format(x))in(0,2)
                 for x in data[:4]),'self buffers')
        ptr=[x.data_ptr()for x in data]
        need(len(set(ptr))==7 and self.dispatch(t.npu.current_stream().npu_stream,*ptr,width)==0,'self replay')
        return y

