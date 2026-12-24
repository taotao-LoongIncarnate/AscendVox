"""Explicit opt-in adapters on top of unchanged b2_fast or adaptive. Python 3.11."""
import argparse,sys,os,json,hashlib,inspect
from pathlib import Path
import b2_fast as raw
from b2_fast import FastStep, FastBackend
p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
p.add_argument('--ia',choices=('off','ifa','fia'),default='off')
p.add_argument('--ia-self',action='store_true')
p.add_argument('--ia-prec',type=int,choices=(0,1),default=0)
p.add_argument('--update',choices=('base','npu'),default='base')
p.add_argument('--compact',action='store_true')
p.add_argument('--mel',action='store_true')
p.add_argument('--enc',default='off')
p.add_argument('--nz',action='store_true')
p.add_argument('--kv-bins',default='off')
p.add_argument('--frames-fe',type=int,default=8192)
p.add_argument('--xkv',default='off')
p.add_argument('--extra',default='off')
p.add_argument('--dft',default='off',choices=['off','framed','view','gather'])
a,remaining=p.parse_known_args()
sys.argv[1:]=remaining
if a.compact: import adaptive as launcher
else: launcher=raw
def digest(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()
target=Path(sys.argv[sys.argv.index('--out')+1])
target.parent.mkdir(exist_ok=True,parents=True)
spec={'opts':vars(a),'base':remaining,'hash':{f:digest(f) for f in [Path(__file__).name,'b2_fast.py','decoder_opt.py','adaptive.py']}}
for f in ['enc_opt.py','fast_mel.py','extra.py','kv_bucket.py','cross8.py','npu_mel.py']:
    if Path(f).exists(): spec['hash'][f]=digest(f)
meta=target.with_name(target.name+'.opts.json')
meta.write_text(json.dumps(spec,indent=2))
def init(self,args):
    original_init(self,args)
    import torch_npu as tn
    if a.nz:
        if args.format_policy!='native': raise ValueError('NZ needs native allow_internal_format')
        t=self.torch
        t.npu.config.allow_internal_format=True
        def nz(x):
            return tn.npu_format_cast(x.contiguous(),29)
        with t.inference_mode():
            self.packed=[(nz(w),b) for w,b in self.packed]
            for layer in self.model.model.decoder.layers:
                for op in [layer.self_attn.out_proj,layer.encoder_attn.q_proj,layer.encoder_attn.out_proj,layer.fc1,layer.fc2]:
                    op.weight.data=nz(op.weight.data)
    if a.dft!='off':
        if a.mel:raise ValueError("choose one frontend")
        import npu_mel
        npu_mel.install(self,a.dft)
        spec['dft']=self.host['dft']
    if a.mel:
        import fast_mel
        spec['mel']=fast_mel.install(self,max_frames=a.frames_fe)
    if a.enc!='off':
        import enc_opt
        os.environ['ENC_STAGE']=a.enc
        spec['encoder']=enc_opt.install(self)
    if a.kv_bins!='off':
        import kv_bucket
        spec['kv_bucket']=kv_bucket.install(self,a.kv_bins)
    if a.extra!='off':
        import extra
        spec['extra']=extra.install(self,a.extra)
    if a.xkv!='off':
        import cross8
        spec['cross8']=cross8.install(self,a.xkv,inner_precise=a.ia_prec)
    meta.write_text(json.dumps(spec,default=str,indent=2))
def attend(self,q,k,v,mask=None):
    if a.ia=='off' or (mask is not None and not a.ia_self):
        return original_attend(self,q,k,v,mask)
    import torch_npu as tn
    deny=None if mask is None else (mask.reshape(1,-1)<0).expand(self.b,-1).contiguous()
    if a.ia=='ifa':
        return tn.npu_incre_flash_attention(q,k,v,atten_mask=deny,num_heads=self.heads,scale_value=1.0,input_layout='BNSD',inner_precise=a.ia_prec)
    return tn.npu_fused_infer_attention_score(q,k,v,atten_mask=deny,num_heads=self.heads,scale=1.0,input_layout='BNSD',inner_precise=a.ia_prec)[0]
original_attend=FastStep.attend
original_init=FastBackend.__init__
FastBackend.__init__=init
FastStep.attend=attend
if a.update=='npu':
    original_make=raw.make_cache
    def make(*args,**kw):
        cache=original_make(*args,**kw)
        import torch_npu as tn
        cls=type(cache.self_attention_cache.layers[0])
        original=cls.update
        def update(self,k,v,options=None,**more):
            if self.cross or k.shape[2]!=1:
                return original(self,k,v,options,**more)
            pos=options['cache_position']
            ix=pos.expand(k.shape[0]).contiguous()
            tn.scatter_update_(self.keys,ix,k,2)
            tn.scatter_update_(self.values,ix,v,2)
            return self.keys,self.values
        cls.update=update
        return cache
    raw.make_cache=make
    raw.decoder_opt.make_cache=make
sys.exit(launcher.main())
