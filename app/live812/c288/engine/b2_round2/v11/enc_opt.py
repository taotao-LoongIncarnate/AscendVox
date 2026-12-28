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

"""Multiplicity-preserving attention on compressed encoder frames.
FIA adds bias after scaling. FA legacy pse adds it before scaling.
For aligned shapes 288 integral positions require no padding.
"""
import math
class Mass:
    def __init__(self,t,tn,like,mode,mass=None):
        self.mode=mode
        self.tn=tn
        algo,form,size=mode.split('_')
        self.algo=algo
        self.s=s=int(size)
        b=like.size(0)
        assert s in (288,)
        shape={'full':(1,20,s,s),'row':(1,20,1,s),'batch':(b,20,1,s),'one':(1,1,s,s)}[form]
        self.bias=like.new_zeros(shape)
        if mass is not None:
            import math
            require(mode=='fa_batch_288' and len(mass)==288,'invalid attention calibration')
            self.bias.copy_(self.bias.new_tensor([8*math.log(w) for w in mass])
                            .view(1,1,1,288).expand_as(self.bias))
            self.mask=None
            return
        self.bias.copy_(self.bias.new_tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 14.515625, 13.0546875, 18.515625, 17.5625, 19.4375, 21.4375, 23.359375, 19.171875, 25.25, 25.265625, 27.46875, 21.1875, 26.75, 18.234375, 27.609375, 26.890625, 26.40625, 28.390625, 23.203125, 26.5625, 27.921875, 27.390625, 25.09375, 27.359375, 23.09375, 29.140625, 28.53125, 28.796875, 27.15625, 27.59375, 28.640625, 27.484375, 27.6875, 27.0, 29.125, 28.796875, 27.875, 28.203125, 26.390625, 26.875, 25.140625, 21.4375, 24.375, 23.25, 23.09375, 22.3125, 22.640625, 26.84375, 17.28125, 7.94140625, 5.1328125, 14.625, 19.078125, 11.0625, 15.0234375, 14.6015625, 7.9296875, 7.71875, 7.03515625, 14.8515625, 6.44140625, 8.359375, 8.1796875, 8.9453125, 11.2890625, 6.33984375, 10.2890625, 14.0, 13.5625, 11.734375, 13.4375, 8.8359375, 8.1640625, 6.34765625, 5.75390625, 6.91796875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).view(1,1,1,288).expand_as(self.bias))
        self.mask=None
        if s>288:
            self.mask=t.zeros(s,s,device=like.device,dtype=t.bool)
            self.mask[:,288:]=True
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
        self.live8=False
        self.fused=None
        self.add_norm=None
        self.phase="initialize"
        self.variant='clip' 
        self.meta=dict(config=config,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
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

    def enable_live8(self,widths):
        assert not self.live8 and self.cfg['graph'] and self.cfg['layout']=='BSH'
        assert self.frames==1500 and self.dim==1280 and self.cfg['stage']=='flat'
        assert not self.engine.slots and not self.engine.original
        self.engine.sync()
        # Discard only encoder graphs left by the 1500-frame parity run.
        self.graphs.clear()
        import torch_npu as tn
        idx=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 209, 214, 221, 231, 242, 256, 277, 281, 320, 347, 357, 393, 406, 423, 426, 461, 484, 525, 548, 580, 602, 636, 663, 676, 713, 735, 763, 817, 853, 897, 921, 936, 977, 1000, 1037, 1087, 1105, 1145, 1168, 1210, 1228, 1251, 1275, 1292, 1308, 1326, 1350, 1361, 1387, 1393, 1395, 1398, 1402, 1409, 1418, 1423, 1428, 1431, 1434, 1437, 1442, 1445, 1446, 1449, 1453, 1455, 1459, 1463, 1468, 1474, 1479, 1483, 1486, 1488, 1490, 1492, 1494, 1495, 1496, 1497, 1498, 1499]
        registration=getattr(self.engine,'registration',None)
        mass=None
        if registration is not None:
            values=registration.values(self.engine,'short144')
            idx=values['positions'].tolist()
            mass=values['mass'].tolist()
        assert len(idx)==288 and idx[:206]==list(range(206)) and idx[-6:]==list(range(1494,1500))
        with self.t.inference_mode():
            w=self.enc.embed_positions.weight
            self.index8=self.t.tensor(idx,device=w.device,dtype=self.t.long)
            # Conv2 uses [2i-2,2i+2] in mel coordinates. All i>=202 except the
            # final boundary are constant after 64000 PCM samples plus 200 context.
            remap=[255 if i==1499 else min(i,250) for i in self.index8.cpu().tolist()]
            self.reindex8=self.t.tensor(remap,device=w.device,dtype=self.t.long)
            self.embed8=w.index_select(0,self.index8)
            self.checked8=set()
            self.qk9=os.getenv('QK9','off')
            if self.qk9=='packed':
                self.qkv=[_pack_attention(self.t,layer.self_attn) for layer in self.enc.layers]
                self.meta['packed_bytes']=sum(t.numel()*t.element_size() for pair in self.qkv for t in pair)
                print('QK9 packed',self.meta['packed_bytes'],flush=True)
            else:assert self.qk9=='off'

            self.g18_banks={}
            for i,layer in enumerate(self.enc.layers):
                sa=layer.self_attn
                wg18=[m.weight.t() for m in (sa.q_proj,sa.k_proj,sa.v_proj)]
                biases=[sa.q_proj.bias,self.t.zeros_like(sa.q_proj.bias),sa.v_proj.bias]
                self.g18_banks[id(sa)]=(wg18,biases)
            self.g18=False
            # Keep each graph's exact B,H,1,S bias and strict padding mask alive.
            self.mass8={b:Mass(self.t,tn,w.new_empty((b,1)),'fa_batch_288',mass) for b in widths}
        self.engine.sync()
        self.live8=True
        self.meta['live8']=dict(method='fa_batch_288',encoder_frames=288,
            decoder_frames=288,positions=[206,76,6],stride=None,method22='cfd22x288',positions22=idx,weights22=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 6.138265855522343, 5.11098996584328, 10.113412877834959, 8.988935333911158, 11.354385271428216, 14.574833967515094, 18.535377763996006, 10.980687912789907, 23.46854975324984, 23.524153195379068, 30.986663100874882, 14.136812166092914, 28.334705114788008, 9.77875219859231, 31.525655205158376, 28.8434514495599, 27.15152011103416, 34.75282203417551, 18.182240023270175, 27.64985576455941, 32.79564553258061, 30.69098700001097, 23.03819367476227, 30.57077213752693, 17.943282574000182, 38.18172627446425, 35.41321220339893, 36.57444236359801, 29.825794876980382, 31.4466692960723, 35.85802897529458, 31.040910212212214, 31.82334961308422, 29.24605412037672, 38.12758544823707, 36.603356920353015, 32.5896452698497, 33.999239502639675, 27.07872510686332, 28.772771193496958, 23.15754552942733, 14.570360957938282, 21.062171120532373, 18.277767424817746, 17.940877499517004, 16.252215849269767, 16.959184707065358, 28.63570619807443, 8.673498868801824, 2.697921524811203, 1.8993767417416145, 6.223074781933743, 10.848494931903009, 3.986149431413529, 6.543044233269951, 6.201857867936654, 2.6950460824283136, 2.623805889636466, 2.409670863178517, 6.4035371598174, 2.2368962522000215, 2.84253484739476, 2.779765353022025, 3.059542939559135, 4.1018247124009335, 2.2093825552034443, 3.6174983721952523, 5.757007539833925, 5.448975119199338, 4.33566074272938, 5.365349611987667, 3.0181136380096913, 2.7755222481531248, 2.2107644310903707, 2.052595040954182, 2.374797571174361, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],mask_last=0,
            compact_layer=0,retry=False,graph=True,widths=widths)
        if mass is not None:
            self.meta['live8'].update(method22='registered-weighted-288',weights22=mass)
        return self.meta['live8']

    def compact_front8(self,x):
        y=self.f.gelu(self.enc.conv1(x))
        y=self.f.gelu(self.enc.conv2(y)).transpose(1,2)
        return (y.index_select(1,self.reindex8)+self.embed8).contiguous()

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
        # All positions are present in the standard 30 s window.
        return (x+enc.embed_positions.weight).contiguous()

    def attention(self,x,sa,packed):
        b,s,d=x.shape
        if self.live8 and self.g18:
            assert packed is not None and s==288 and d==1280
            import torch_npu as tn
            weights,biases=self.g18_banks[id(sa)]
            h=x.view(-1,d)
            parts=tn.npu_grouped_matmul([h]*3,weights,bias=biases,split_item=0,group_type=-1)
            q,k,v=(y.view(b,s,d) for y in parts)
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
        if self.live8:
            assert flat and not bnsd and s==288 and sa.scaling==.125
            return sa.out_proj(self.mass8[b](q,k,v))
        if os.environ.get('W4_ATTENTION','fa') in ('pfa','fia'):
            import torch_npu as tn
            assert flat and not bnsd
            if os.environ['W4_ATTENTION']=='fia':
                z=tn.npu_fused_infer_attention_score(q,k,v,num_heads=20,scale=sa.scaling,input_layout='BSH',inner_precise=0)[0]
            else:
                z=tn.npu_prompt_flash_attention(q,k,v,num_heads=20,scale_value=sa.scaling,input_layout='BSH')
        elif self.cfg["attn"]=="fusion":
            z=self.fused(q,k,v,sa.num_heads,self.cfg["layout"],scale=sa.scaling if flat else 1.,
                         keep_prob=1.,gen_mask_parallel=False,sync=True)[0]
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
        assert self.variant in ('clip','skip','pair')
        for i in range(len(self.enc.layers)):
            if self.variant in ('skip','clip'):
                x=self.block(x,i)
                continue
            layer=self.enc.layers[i]
            if not i:
                h=layer.self_attn_layer_norm(x)
            att=self.attention(h,layer.self_attn,self.qkv[i])
            r,h=self._residual_norm(x,att,layer.final_layer_norm)
            h=self.ctl11.up(i,layer.fc1,h) if self.live8 else layer.fc1(h)
            h=layer.activation_fn(h)
            norm=self.enc.layers[i+1].self_attn_layer_norm if i+1<len(self.enc.layers) else self.enc.layer_norm
            x,h=self._residual_norm(r,layer.fc2(h),norm)
        y=self.enc.layer_norm(x) if self.variant in ('skip','clip') else h
        if self.live8:
            assert y.shape[1]==288
            y=y[:,:288,:].contiguous()
        return y

    def graph_body(self,x):
        return self.ctl11.replay(x) if self.live8 else self.orig11(x)
    def orig11(self,x):
        key=(self.variant,)+tuple(x.shape)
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
        _check(x.ndim==3 and x.shape[1:] in ((self.channels,self.frames*2),(self.channels,512)),"Full Whisper input required")
        _check(x.dtype==self.enc.conv1.weight.dtype and x.device==self.enc.conv1.weight.device,
               "Unexpected encoder device or dtype")
        try:
            self.phase='conv-and-position'
            if self.live8 and x.size(2)==512:
                assert self.variant=='pair' and 1<=x.size(0)<=16
                z=self.compact_front8(x)
                if x.size(0) not in self.checked8:
                    expanded=self.t.cat((x,x[:,:,-1:].expand(-1,-1,2488)),dim=2)
                    reference=self.frontend(expanded).index_select(1,self.index8)
                    err=(z-reference).abs().max().item()
                    assert err<=.01,err
                    print('front8 check',x.size(0),err,flush=True)
                    self.checked8.add(x.size(0))
            else:
                z=self.frontend(x)
                if self.live8:z=z.index_select(1,self.index8)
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


RECIPE11={1: (0.65, 0.82), 10: (0.8, 1.0), 11: (0.8, 1.0), 12: (0.8, 1.0), 13: (0.8, 1.0), 14: (0.8, 1.0), 15: (0.65, 0.82), 16: (0.8, 1.0), 17: (0.8, 1.0), 18: (0.8, 1.0), 19: (0.65, 0.82), 2: (0.65, 0.82), 20: (0.8, 0.82), 21: (0.65, 0.82), 22: (0.8, 0.82), 23: (0.65, 0.82), 24: (0.65, 0.82), 25: (0.65, 0.82), 26: (0.8, 0.82), 27: (0.65, 0.82), 28: (0.8, 0.82), 29: (0.65, 0.82), 3: (0.35, 0.82), 30: (0.65, 0.82), 4: (0.65, 0.82), 5: (0.5, 0.82), 6: (0.8, 1.0), 7: (0.65, 0.82), 8: (0.65, 1.0), 9: (0.8, 1.0)}
POLICY11='9c376f5ca3b7ac24034d3b1a73d1afc9ed93b45bb85db9eb01332b223389a82c'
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
    assert bias.shape==(n,) and layout in ('nt','nd','nz') and headroom>=.8 and 0<=alpha<=1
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

"""Whisper short input FC1-only W8A8 graph capture and calibrated graph selection."""
def registered_recipe():
    # Symmetric per-channel activation/weight smoothing. Do not inherit the
    # public checkpoint's layer-specific clipping table. Keep 8% headroom.
    return {i:(.5, 1.08) for i in range(1, 31)}

class Policy11:
    def __init__(self,enc,items):
        import torch_npu as tn
        import hashlib,numpy as np
        t=enc.t
        self.t,self.tn,self.enc=t,tn,enc
        self.quant={};self.alt={};self.choice={}
        self.alt18={}
        self.ask18=self.ran18=False
        self.calibrating=True;self.use=False;self.request=False;self.active=False
        self.peaks={}
        self.meta=dict(layers=sorted(RECIPE11),policy=POLICY11,activation='static per channel',
            ops=['fc1'],bypass=['qkv','fc2','decoder'],widths={},warm_ids=[x.id for x in items],
            prefixes_s=[1,2,3,4],selection='pinned 16-width FC1/G18 table')
        self.registered=hasattr(enc.engine,'registration')
        self.recipe=registered_recipe() if self.registered else RECIPE11
        if self.registered:
            self.meta.update(selection='measured per width on this registration',
                             layers=sorted(self.recipe),policy='per-channel-symmetric-1.08')
        assert len(items)==20 and all(len(i.pcm)>128000 for i in items)
        with t.inference_mode():
            e=enc.engine
            # Twenty recordings from the approved startup manifest. Prefixes only.
            for n in [1,2,3,4]:
                for j in [0,10]:
                    audio=[np.frombuffer(i.pcm[:32000*n],dtype='<i2').astype('float32')/32768 for i in items[j:j+10]]
                    feat=e.fe(audio,sampling_rate=16000,return_tensors='pt',padding='max_length',truncation=False)
                    x=feat.input_features.contiguous().to(device=e.device,dtype=e.dtype)
                    assert tuple(x.shape)==(10,128,512)
                    z=enc.compact_front8(x)
                    self.body11(enc,z)
                    e.sync()
            signature=hashlib.sha256()
            assert set(self.peaks)==set(self.recipe)
            for i,(alpha,h) in self.recipe.items():
                v=self.peaks[i].reshape(1,-1)
                signature.update(v.cpu().numpy().tobytes())
                fc=enc.enc.layers[i].fc1
                self.quant[i]=prepare(t,tn,fc.weight,fc.bias,v,alpha=alpha,headroom=h)
            self.meta['calibration_sha256']=signature.hexdigest()
            enc.engine.sync()
        self.peaks.clear()
        self.calibrating=False
        print('CAL11 prepared',self.meta['calibration_sha256'],flush=True)

    def body11(self,enc,x):
        # Assign before the constructor returns, for activation collection.
        enc.ctl11=self
        return enc.body(x)

    def up(self,i,proj,x):
        if i not in self.recipe:return proj(x)
        w=x.reshape(-1,x.shape[-1])
        if self.calibrating:
            m=w.abs().amax(dim=0)
            self.peaks[i]=self.t.maximum(self.peaks[i],m) if i in self.peaks else m
        if not self.use:return proj(x)
        return linear(self.t,self.tn,w,self.quant[i]).view(x.size(0),x.size(1),-1)

    def probe(self,key,x):
        import statistics as st
        enc=self.enc
        t=self.t
        dev=enc.engine.acc
        self.use=False
        a=enc.orig11(x).clone()
        graph0=enc.graphs.pop(key)
        self.use=True
        b=enc.orig11(x).clone()
        self.use=False
        graph1=enc.graphs.pop(key)
        enc.graphs[key]=graph0
        rel=((b.float()-a.float()).norm()/a.float().norm()).item()
        assert math.isfinite(rel),rel
        # Compare full encoder graph replays including the static activation quantizers.
        times=[[],[]]
        for round11 in range(5):
            for k in ((0,1) if round11%2==0 else (1,0)):
                g,stream,buf,out=(graph0,graph1)[k]
                buf.copy_(x)
                g.replay()
                enc.engine.sync()
                start=dev.Event(enable_timing=True);stop=dev.Event(enable_timing=True)
                start.record()
                for _ in range(3):g.replay()
                stop.record();stop.synchronize()
                times[k].append(float(start.elapsed_time(stop))/3)
        fp,quant=map(st.median,times)
        wins=sum(b<a for a,b in zip(*times))
        w=x.size(0)
        ok=quant<fp*.99 and wins>=3 and rel<.15
        auto783=ok
        ok,pin18={1: (False, False), 2: (True, False), 3: (False, True), 4: (False, True), 5: (True, False), 6: (True, True), 7: (True, True), 8: (True, True), 9: (True, True), 10: (True, True), 11: (True, True), 12: (True, True), 13: (True, True), 14: (True, True), 15: (True, True), 16: (True, True)}[w]
        if self.registered:ok=auto783
        if ok and not rel<.15:raise RuntimeError("FC1 numeric drift")
        if ok:self.alt[key]=graph1
        self.choice[w]=ok
        s=self.meta['widths'][str(w)]=dict(width=w,fp16_ms=fp,int8_ms=quant,wins=wins,rel_rms=rel,
            use_int8=ok,raw=times,auto783=auto783)
        print('CAL11 profile',s,flush=True)

        # Both arms use the same selected FC1 mode. GMM only replaces Q/K/V.
        self.use=ok
        original=enc.graphs.pop(key)
        enc.g18=True
        try:
            c=enc.orig11(x).clone()
            trial=enc.graphs.pop(key)
        finally:
            enc.g18=False
            enc.graphs[key]=original
            self.use=False
        gold=b if ok else a
        diff=(c.float()-gold.float())
        rel18=float((diff.norm()/gold.float().norm().clamp_min(1.e-8)).item())
        mx18=float(diff.abs().max().item())
        assert math.isfinite(rel18) and math.isfinite(mx18)
        times18=[[],[]]
        for rep in range(5):
            for i in ([1,0] if rep%2 else [0,1]):
                g,stream,buf,out=((graph1 if ok else graph0),trial)[i]
                buf.copy_(x)
                g.replay()
                enc.engine.sync()
                left=dev.Event(enable_timing=True);right=dev.Event(enable_timing=True)
                left.record()
                for j in range(3):g.replay()
                right.record();right.synchronize()
                times18[i].append(float(left.elapsed_time(right))/3)
        ref18,cand18=map(st.median,times18)
        wins18=sum(a1<b1 for a1,b1 in zip(times18[1],times18[0]))
        use18=bool(cand18<ref18*.995 and wins18>=3 and rel18<=.01)
        auto18=use18
        use18=auto18 if self.registered else pin18
        if use18 and not rel18<=.01:raise RuntimeError("GMM numeric drift")
        if use18:self.alt18[key]=trial
        s['group18']=dict(original_ms=ref18,trial_ms=cand18,wins=wins18,chosen=use18,auto783=auto18,
                       max_abs=mx18,rel_rms=rel18,fc1=ok,replays=0,raw=times18)
        print('G18 profile',w,s['group18'],flush=True)
        install778p(self,key,x)

    def replay(self,x):
        enc=self.enc
        key=(enc.variant,)+tuple(x.shape)
        if x.size(0) not in self.choice:self.probe(key,x)
        self.active=self.request and self.choice[x.size(0)]
        self.ran18=self.ask18 and self.request and key in self.alt18
        if key in getattr(self,'banks793',{}) and self.request and self.ask18:
            sub=self.sub795[key]
            assert selected_bank(self,key)[key] is self.banks793[key][sub]
            self.meta['widths'][str(x.size(0))]['count793'][sub]+=1
        if self.ran18:
            g,stream,buf,out=self.alt18[key]
            self.meta['widths'][str(x.size(0))]['group18']['replays']+=1
        else:
            if not self.active:return enc.orig11(x)
            g,stream,buf,out=self.alt[key]
        buf.copy_(x);g.replay()
        enc.meta['replays']+=1
        return out

"""An experiment-only callable at enc.mass8[batch]. Native Mass remains selectable."""
import os
import ctypes as C
import hashlib,json
from pathlib import Path

TILES={288:96,320:80}
def require(ok,msg):
    if not ok:raise ValueError('778: '+msg)
def check_library(folder):
    so=Path(folder)/'lib778.so'
    proof=json.loads((so.parent/'gate778.json').read_bytes())
    require(hashlib.sha256(so.read_bytes()).hexdigest()==proof['library'],'library has changed')
    require(proof['source']=='20589438006a6abb30a440bc456a556a55ef7bb1a8e401fcfab43b6437bf59bf', 'expected checked d1 source')
    return so.resolve()

class Mass778:
    """Exclusive to one graph stream at a time. Never share the scratch across overlapped requests."""
    def __init__(self,t,ref,batch,folder):
        self.mode=3
        require(ref.s==288,"profile")
        self.t=t
        self.b=batch
        self.s=s=ref.s
        self.ref=ref
        self.bias=ref.bias
        self.device=self.bias.device
        require(type(batch)==int and 1<=batch<=16 and s in TILES,'batch or length')
        require(t.npu.get_device_name(0)=='Ascend910B3' and t.npu.device_count()==1,'single 910B3')
        require(ref.algo=='fa' and ref.mask is None and self.bias.dtype==t.float16 and
                tuple(self.bias.shape)==(batch,20,1,s) and self.bias.is_contiguous(),'FA layout')
        require(bool(t.isfinite(self.bias).all().item()) and
                bool((self.bias==self.bias[:1,:1]).all().item()),'PSE must be identical on every head and sample')
        self.entries=20*3*96*s
        self.raw=[t.full((self.entries+512,),-17.,dtype=t.float16,device=self.device) for _ in range(2)]
        self.score,self.prob=[a[256:-256] for a in self.raw]
        self.dll=C.CDLL(str(check_library(folder)))
        self.launch=self.dll.launch778
        self.launch.argtypes=[C.c_void_p]*8+[C.c_int,C.c_int,C.c_int]
        self.launch.restype=C.c_int
    def guarded(self):
        return all(bool((x==-17.).all().item()) for b in self.raw for x in (b[:256],b[-256:]))
    def write(self,q,k,v,dst):
        for x in (q,k,v,dst):
            require(x.dtype==self.t.float16 and x.device==self.device and x.is_contiguous() and
                    tuple(x.shape)==(self.b,self.s,1280),'expected contiguous BSH')
        tensors=(q,k,v,self.bias,self.score,self.prob,dst)
        ptrs=[x.data_ptr() for x in tensors]
        require(all(p>0 and p%32==0 for p in ptrs),'alignment')
        ranges=sorted((p,p+2*x.numel()) for p,x in zip(ptrs,tensors))
        require(all(x[1]<=y[0] for x,y in zip(ranges,ranges[1:])),'alias')
        st=self.t.npu.current_stream().npu_stream
        rc=self.launch(st,*ptrs,self.b,self.s,self.mode)
        if rc:raise RuntimeError(f'launch778 rc={rc}')
        return dst
    def __call__(self,q,k,v):
        return self.write(q,k,v,self.t.empty_like(q))

def recapture(enc,key,z,operator,*,packed804=False):
    """Repeat the already selected FC1/G18 route. Restore all base graph references on return."""
    b=key[1]
    policy=enc.ctl11
    require(enc.variant=='pair' and enc.live8 and not policy.calibrating,'not in compact mode')
    require(key==('pair',)+tuple(z.shape) and key in enc.graphs and b in policy.choice,'profile first')
    ref=enc.mass8[b]
    previous=policy.use,enc.g18
    parent=enc.graphs.pop(key)
    enc.mass8[b]=operator
    try:
        if packed804 and policy.registered:
            require(3<=b<=5 and b in policy.choice,'missing measured packed route')
            packed804=False
        if packed804:require(3<=b<=5 and policy.choice[6] and ('pair',6,288,1280) in policy.alt18,'mixed packing provenance')
        policy.use=packed804 or policy.choice[b]
        enc.g18=packed804 or key in policy.alt18
        enc.orig11(z)
        return enc.graphs.pop(key)
    finally:
        enc.graphs[key]=parent
        enc.mass8[b]=ref
        policy.use,enc.g18=previous


def selected_bank(policy,key):
    if key in policy.alt18:return policy.alt18
    if policy.choice[key[1]]:return policy.alt
    return policy.enc.graphs


def install778p(policy,key,x):
    # A registered model keeps its measured FC1/G18 choices under W and D.
    setting=os.getenv('ASR_ATTENTION778','off')
    require(setting in ('on','off'),'ASR_ATTENTION778 must be off or on')
    if setting=='off':
        return
    w=key[1]
    if key!=('pair',w,288,1280) or not 6<=w<=16:
        return
    if not policy.registered and (not policy.choice[w] or key not in policy.alt18):
        return
    path=Path(os.environ['ASR_LIB778'])
    require(path.is_absolute(),'use an absolute directory for ASR_LIB778')
    enc=policy.enc
    bank=selected_bank(policy,key)
    require(enc.ctl11 is policy and key in enc.graphs and key in bank,'incomplete original graph')
    if not hasattr(policy,'keep778'):
        policy.keep778={}
    require(key not in policy.keep778,'duplicate graph attachment')
    op=Mass778(enc.t,enc.mass8[w],w,path)
    graph=recapture(enc,key,x,op)
    require(op.guarded(),'scratch overrun')
    policy.keep778[key]=op
    if not hasattr(policy,'banks793'):
        policy.banks793={}
        policy.switch793="A"
        policy.sub795={}
    assert key not in policy.banks793
    assert bank[key][3].data_ptr()!=graph[3].data_ptr()
    policy.banks793[key]={'A':bank[key],'P':graph}
    policy.sub795[key]='A'
    policy.meta['widths'][str(w)]['count793']={'A':0,'P':0}
    policy.meta['widths'][str(w)]['drift793']=[]
    policy.meta['widths'][str(w)]['attention778']=dict(
        kernel='d778P',frames=288,scratch_bytes=op.entries*4,
        measured_width=w in (10,12,16),prior_group18_times_are_native=True)
