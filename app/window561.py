"""Shorten only the CPU Mel product and normalization. No reuse of any utterance."""
from types import SimpleNamespace
from stream753 import current as tx753
from threading import get_ident

class Window:
    def __init__(self, front):
        self.orig=front
        t=front.t
        if tuple(front.filters.shape)!=(128,201) or front.filters.dtype!=t.float32:
            raise TypeError('expected 128-bin FP32 filters')
        self.floor=t.tensor(1.e-10,dtype=t.float32,device='cpu').log10_()
    def __call__(self, raw_speech, *, sampling_rate, return_tensors, padding, truncation):
        tx=tx753.get()
        if tx is None:
            return self._plain753(raw_speech,sampling_rate=sampling_rate,return_tensors=return_tensors,padding=padding,truncation=truncation)
        if (sampling_rate,return_tensors,padding,truncation)!=(16000,'pt','max_length',False)or len(raw_speech)!=1:
            raise ValueError('full-window B1 required')
        x=raw_speech[0]
        if x.ndim!=1 or x.dtype!=self.orig.np.float32 or not 1<=x.size<=480000:raise ValueError('PCM')
        return tx.feature(self,x,Window._plain753)

    def _plain753(self, raw_speech, *, sampling_rate, return_tensors, padding, truncation):
        if (sampling_rate!=16000 or return_tensors!='pt' or padding!='max_length' or truncation is not False
                or len(raw_speech)!=1):
            raise ValueError('expected full-window B1')
        f=self.orig;t=f.t;x=raw_speech[0]
        if not (isinstance(x,f.np.ndarray) and x.dtype==f.np.float32 and x.ndim==1 and 1<=x.size<=480000):
            raise ValueError('expected normalized FP32 PCM')
        k=min(3000,((x.size+200+639)//640)*4)
        wave=t.zeros((1,k*160),dtype=t.float32,device='cpu')
        wave[0,:x.size].copy_(t.from_numpy(x))
        z=t.stft(wave,400,160,window=f.win,center=True,pad_mode='reflect',return_complex=True)[...,:-1]
        mel=f.filters@z.abs().square_()
        mel.clamp_min_(1.e-10).log10_()
        limit=mel.amax()-8.
        t.maximum(mel,limit,out=mel)
        mel.add_(4.).div_(4.)
        if k<3000:
            padded=t.empty((1,128,3000),device='cpu',dtype=t.float32)
            padded[...,:k].copy_(mel)
            padded[...,k:].copy_(t.maximum(self.floor,limit).add_(4.).div_(4.))
            mel=padded
        return SimpleNamespace(input_features=mel)

