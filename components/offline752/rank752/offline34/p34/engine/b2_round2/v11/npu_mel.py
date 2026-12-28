"""Whisper 30-second feature extraction via batched DFT. No PCM or feature caching.
The matrix constants represent the periodic Hann window and an unnormalized,
one-sided complex DFT. Reference calls go through Transformers on the CPU."""
from pathlib import Path
import hashlib, time
from types import SimpleNamespace
import torch, numpy as np
from fast_mel import EXPECTED
class DeviceMel:
    def __init__(self,ref,device,variant='framed',engine=None):
        self.ref=ref;self.engine=engine;self.device=device
        assert variant in ('framed','gather','view')
        self.variant=variant
        self._host=None
        self._staging=None
        if not all(getattr(ref,k,None)==v for k,v in EXPECTED.items()): raise ValueError('Whisper input definition changed')
        if tuple(ref.mel_filters.shape)!=(201,128):raise ValueError('Need 128 bins')
        # Phase angles generated in double precision. The window rounds exactly as in Whisper.
        phase=(2*np.pi/400)*np.arange(400)[:,None]*np.arange(201)[None,:]
        mat=np.concatenate((np.cos(phase),-np.sin(phase)),axis=1)
        win=torch.hann_window(400,periodic=True,device='cpu',dtype=torch.float32)
        self.weights=(torch.tensor(mat,dtype=torch.float32)*win[:,None]).to(device)
        self.mel=torch.tensor(ref.mel_filters,dtype=torch.float32,device=device)
        if variant=='gather':
            fi=160*torch.arange(3000)[:,None]+torch.arange(400)[None,:]
            self.idx=fi.flatten().to(device)
    def __getattr__(self,k):
        return getattr(object.__getattribute__(self,'ref'),k)
    @torch.inference_mode()
    def __call__(self,pcm,*a,**kw):
        if self.engine is not None and self.engine.original:return self.ref(pcm,*a,**kw)
        if a or kw!=dict(sampling_rate=16000,return_tensors="pt",padding="max_length",truncation=False):
            raise ValueError('unexpected preprocessing options')
        b=len(pcm)
        # One owner per inference worker. Only storage is reused. New inputs
        # overwrite the full live region before every copy, including padding.
        if self.device=='npu' and self.variant=='view':
            if self._host is None or self._host.shape[0]<b:
                self._host=torch.empty((b,480400),dtype=torch.float32,device='cpu').pin_memory('npu')
                self._staging=torch.empty_like(self._host,device=self.device)
            x=self._host[:b].numpy()
        else:x=np.empty((b,480400),dtype=np.float32)
        for i,p in enumerate(pcm):
            if p.ndim!=1 or p.dtype!=np.float32 or not 0<len(p)<=480000:raise ValueError('bad samples')
            x[i,200:200+len(p)]=p
            x[i,200+len(p):480200]=0
        x[:,:200]=x[:,400:200:-1]
        x[:,480200:]=x[:,480198:479998:-1]
        raw=torch.from_numpy(x)
        if self.variant=='framed':
            # Pack on CPU. Output [B,3000,400], dropping the final STFT frame.
            frames=raw.unfold(1,400,160)[:,:3000].contiguous().to(self.device)
        elif self.variant=='gather':
            frames=raw.to(self.device).index_select(1,self.idx)
        else:
            if self.device=='npu':
                raw=self._staging[:b].copy_(self._host[:b],non_blocking=True)
            frames=raw.unfold(1,400,160)[:,:3000].contiguous()
        c=frames.view(-1,400) @ self.weights
        re,im=c.split(201,dim=-1)
        power=torch.addcmul(re.square(),im,im)
        log=(power @ self.mel).view(b,3000,128)
        log.clamp_min_(1.0e-10).log10_()
        floor=log.view(b,-1).amax(dim=1).view(b,1,1)-8.0
        log=torch.maximum(log,floor)
        y=log.add_(4.).mul_(.25).transpose(1,2).contiguous()
        if self.device=='npu':torch.npu.synchronize()
        if self._host is not None:
            # Never retain a previous utterance in the staging area.
            x.fill(0)
            self._staging[:b].zero_()
            torch.npu.synchronize()
        return SimpleNamespace(input_features=y)
def install(engine,variant):
    if engine.device!='npu':raise ValueError('requires NPU')
    torch.npu.matmul.allow_hf32=False
    engine.fe=DeviceMel(engine.fe,'npu',variant,engine)
    engine.host['dft']=dict(variant=variant,algorithm='400-point-dense-DFT',hf32=False,
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
if __name__=='__main__':
    import argparse, json, wave, statistics, random
    from transformers import WhisperFeatureExtractor
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','npu'],required=True)
    p.add_argument('--model',type=Path,default=Path('../naijavox'))
    p.add_argument('--manifest',type=Path,default=Path('../public1000/manifest.jsonl'))
    p.add_argument('--audio',type=Path)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--count',type=int,default=32)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    if a.device=='npu':
        import torch_npu
        assert torch.npu.device_count()==1 and '910B2' in torch.npu.get_device_name(0)
        torch.npu.matmul.allow_hf32=False
    ref=WhisperFeatureExtractor.from_pretrained(str(a.model),local_files_only=True)
    kw=dict(sampling_rate=16000,return_tensors="pt",padding="max_length",truncation=False)
    rows=[json.loads(x) for x in a.manifest.read_text('utf8').splitlines()]
    random.Random(1217).shuffle(rows)
    pcm=[]
    for r in rows[:a.count]:
        path=(a.audio/r['language'] if a.audio else a.manifest.parent)/r['audio']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        with wave.open(str(path),'rb') as f:
            pcm.append(np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('float32')/32768)
    # Include both reflect boundaries, silence and an impulse at the right edge.
    pcm.extend([np.zeros(128,dtype='f'),np.zeros(480000,dtype='f'),np.ones(480000,dtype='f')*.25])
    pcm[-2][-1]=1
    base=ref(pcm,**kw).input_features
    for name in ('framed','gather','view'):
        try:
            mod=DeviceMel(ref,a.device,name)
            y=mod(pcm,**kw).input_features.cpu()
            dif=(y-base).abs()
            rt=[]
            for _ in range(4):
                start=time.perf_counter()
                z=mod(pcm[:a.count],**kw)
                rt.append((time.perf_counter()-start)*1e3)
            print(json.dumps(dict(device=a.device,backend=name,steps=a.count,max_error=float(dif.max()),
                mean_error=float(dif.mean()),finite=bool(torch.isfinite(y).all()),ms=statistics.median(rt),
                half_diff_fraction=float((base.half()!=y.half()).float().mean()))),flush=True)
        except Exception as e:
            print(json.dumps(dict(device=a.device,backend=name,failed=str(e)[:220])),flush=True)

