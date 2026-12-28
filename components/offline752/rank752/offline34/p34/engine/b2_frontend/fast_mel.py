"""Whisper 16-kHz CPU log-Mel, standard 30-s reference window. No recording caches."""
from __future__ import annotations
from types import SimpleNamespace
import hashlib
from pathlib import Path
import numpy as np
import torch

WINDOW, HOP, SAMPLE_LIMIT, FRAMES, BINS = 400, 160, 480000, 3000, 128
HALF = WINDOW // 2
EXPECTED = dict(sampling_rate=16000, n_fft=WINDOW, hop_length=HOP, n_samples=SAMPLE_LIMIT,
                nb_max_frames=FRAMES, feature_size=BINS, chunk_length=30, padding_value=0,
                padding_side="right", dither=0)

def active_frames(n: int) -> int:
    """Frame j starts at j*160-200. Beyond the input only exact padding remains."""
    if not 0 <= n <= SAMPLE_LIMIT:
        raise ValueError("Whisper accepts 0 to 480000 samples per window")
    return min(FRAMES, (n + HALF + HOP - 1) // HOP)

class FastMel:
    def __init__(self, reference, max_frames: int):
        if type(max_frames) is not int or not FRAMES <= max_frames <= 32768:
            raise ValueError("max_frames must be in [3000,32768]")
        if any(getattr(reference, k, None) != v for k,v in EXPECTED.items()):
            raise ValueError("Expected an undithered, right-padded 16 kHz Whisper extractor")
        if reference.return_attention_mask or tuple(reference.mel_filters.shape) != (201, BINS):
            raise ValueError("Only the native 128-bin Whisper projection without mask is supported")
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("Expected a FP32 torch default dtype for the Hann window")
        self.reference = reference
        self.max_frames = max_frames
        # Only two model constants survive a call. No waveform, FFT, feature, ID, or handle is kept.
        self.window = torch.hann_window(WINDOW,periodic=True,dtype=torch.float32,device='cpu')
        self.filters = torch.from_numpy(reference.mel_filters).to(dtype=torch.float32,copy=True).T

    def __getattr__(self,key):
        return getattr(object.__getattribute__(self,'reference'),key)

    def _window_pcm(self, sample, raw):
        # Work in the coordinates of the explicitly center-padded waveform.
        n = len(sample)
        k = raw.size(0)
        length = (k-1)*HOP + WINDOW
        x = torch.zeros(length, dtype=torch.float32, device='cpu')
        x[HALF:HALF+n].copy_(torch.from_numpy(sample))
        # stft center=True reflect acts AFTER padding the recording to 480000 samples.
        x[:HALF].copy_(x[HALF+1:WINDOW+1].flip(0))
        end = HALF + SAMPLE_LIMIT
        if length > end:
            x[end:].copy_(x[end-1-(length-end):end-1].flip(0))
        torch.mul(x.unfold(0,WINDOW,HOP),self.window,out=raw)

    def _block(self, pcm, counts, output):
        # Use a bounded work block, keeping consecutive frames of each signal together.
        total=sum(counts)
        # Keep matrix tails on CPU vector boundaries. Extra rows never enter any clip's max.
        tile=48*min(torch.get_num_threads(),21)
        aligned=total+(-total)%tile
        raw=torch.empty((aligned,WINDOW),dtype=torch.float32,device='cpu')
        raw[total:].zero_()
        offset=0
        for sample,count in zip(pcm,counts):
            stop=offset+count
            self._window_pcm(sample,raw[offset:stop])
            offset=stop
        complex_fft=torch.fft.rfft(raw, n=WINDOW,dim=1,norm='backward')
        del raw
        power=complex_fft.abs().square_()
        del complex_fft
        mel=torch.mm(self.filters,power.T)
        del power
        mel.clamp_min_(1e-10).log10_()
        offset=0
        for row,count in enumerate(counts):
            log=mel[:,offset:offset+count]
            # Clipped zero energy has log10(1e-10) = -10; zero PCM does NOT imply zero features.
            floor=(log.amax()-8.0).clamp_min_(-10.0)
            torch.maximum(log,floor,out=log)
            log.add_(4.0).div_(4.0)
            output[row,:,:count].copy_(log)
            if count < FRAMES:
                output[row,:,count:].fill_((floor+4.0)/4.0)
            offset+=count

    @torch.inference_mode()
    def __call__(self,raw_speech,*args,**kwargs):
        if args or kwargs != dict(sampling_rate=16000,return_tensors="pt",padding="max_length",truncation=False):
            return self.reference(raw_speech,*args,**kwargs)
        if not isinstance(raw_speech,(list,tuple)) or not raw_speech or not all(
            isinstance(x,np.ndarray) and x.ndim==1 and x.dtype==np.float32 and x.flags.c_contiguous
            and 0<len(x)<=SAMPLE_LIMIT for x in raw_speech):
            return self.reference(raw_speech,*args,**kwargs)
        counts=[active_frames(len(a)) for a in raw_speech]
        out=torch.empty((len(raw_speech),BINS,FRAMES),dtype=torch.float32,device='cpu')
        start=current=0
        for end,k in enumerate(counts):
            if current+k>self.max_frames:
                self._block(raw_speech[start:end],counts[start:end],out[start:end])
                start=end
                current=0
            current+=k
        self._block(raw_speech[start:],counts[start:],out[start:])
        return SimpleNamespace(input_features=out)

def install(engine,enabled=True,*,max_frames=8192):
    """Wrap engine.fe, leaving engine.infer, PCM conversion, transfer and timing intact."""
    current=engine.fe
    reference=current.reference if isinstance(current,FastMel) else current
    if enabled:
        engine.fe=FastMel(reference,max_frames)
    else:
        engine.fe=reference
    if isinstance(getattr(engine,'host',None),dict):
        engine.host['mel_frontend']=dict(
            algorithm='packed_rfft' if enabled else 'transformers_original',
            max_frames=max_frames if enabled else None,
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return engine

def uninstall(engine):
    return install(engine,enabled=False)
