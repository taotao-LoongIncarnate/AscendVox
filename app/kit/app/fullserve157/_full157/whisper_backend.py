"""Single-device Whisper backends. All weights, tokenizers and configs are local.
Device features (short window, graph capture, mixed layer norm) are opt-in.
"""
from __future__ import annotations
import os, re, json, platform, subprocess, time, sys
from pathlib import Path
from importlib.metadata import version
from types import SimpleNamespace
from .snapshot import verify_snapshot
import model_runtime
def read_json(p):return json.loads(p.read_bytes())
clock = time.perf_counter
CARDS = ("CPU","L20","L2","910A","910B3","910C")
FAMILIES = ("turbo", "large-v3", "naijavox")

def backend_for(card):
    if card not in CARDS: raise ValueError(card)
    return 'cpu' if card == 'CPU' else 'cuda' if card.startswith('L') else 'npu'

def check_card(card, name):
    # Do not match L2 in L20. Reject ambiguous old '910B' labels.
    token = {'910A':r'910(?:[\s_-]*(?:premium|pro))?[\s_-]*A',
             '910C':r'910(?:[\s_-]*C\d*|_93\d{2})'}.get(card, re.escape(card))
    if card != 'CPU' and not re.search(r'(?<!\d)'+token+r'(?![a-zA-Z0-9])', name, re.I):
        raise ValueError(f"{name!r} does not unambiguously identify {card}. Check actual SoC and allocation.")

def check_host(card):
    import torch
    dev=backend_for(card)
    info=dict(card=card,device=dev,platform=platform.platform(),python=sys.version.split()[0],
              torch=str(torch.__version__),transformers=version("transformers"))
    if dev == 'cpu':
        info['name']=platform.processor()
        return info
    if dev == 'npu':
        import torch_npu
        info['torch_npu']=version('torch-npu')
    acc=getattr(torch,dev)
    if not acc.is_available() or acc.device_count()!=1:
        raise RuntimeError('Expose exactly one device to this process, and check the driver.')
    acc.set_device(0)
    name=acc.get_device_name(0)
    info.update(name=name)
    check_card(card,name)
    from deployment.field.probe import fp16_matmul
    if not fp16_matmul(torch,dev): raise RuntimeError('device FP16 matmul failed')
    if hasattr(acc,"mem_get_info"):
        free,total=acc.mem_get_info()
        info.update(total_bytes=int(total),free_bytes=int(free))
    else:
        info.update(total_bytes=int(acc.get_device_properties(0).total_memory),free_bytes=None)
    return info

def resolve(model,root,private_lock=None):
    if private_lock is not None:raise ValueError("unsupported model registration")
    if model_runtime.is_registered(model): return model_runtime.get(model).same(root)
    return Path(root),verify_snapshot(model,root)

def prefix(vocab,lang):
    return [vocab['<|startoftranscript|>'],vocab.get('<|'+lang+'|>'),
            vocab['<|transcribe|>'],vocab['<|notimestamps|>']]

def seconds_bucket(length,short):
    if not 0 < length <= 30: raise ValueError('Only 0..30 s single utterances')
    if not short: return 30
    return next(s for s in (4,8,16,30) if s>=min(30,length+0.25))


class CompactWhisper:
    """HF CPU extraction with one complete zero-energy frame after the longest clip."""

    def __init__(self, reference, torch):
        config = dict(sampling_rate=16000, n_fft=400, hop_length=160, n_samples=480000,
                      chunk_length=30, nb_max_frames=3000, padding_side="right",
                      padding_value=0, dither=0, return_attention_mask=False)
        if (any(getattr(reference, k, None) != value for k, value in config.items())
                or getattr(reference, "feature_size", None) not in (80, 128)
                or tuple(reference.mel_filters.shape) != (201, reference.feature_size)
                or torch.get_default_dtype() != torch.float32):
            raise ValueError("compact needs undithered 16 kHz Whisper with right zero padding and FP32 features")
        self.reference = reference
        self.torch = torch

    def __getattr__(self, name):
        # Calibration fingerprints the original HF extractor settings.
        return getattr(object.__getattribute__(self, "reference"), name)

    @staticmethod
    def frames(samples):
        # Centered STFT frame k-1 starts at (k-1)*160-200. It must start
        # after every real sample, including in the reflected right padding.
        # Leave a 56-frame margin, preserving the 3000 % 64 projection tail.
        return min(3000, ((samples+360+10239)//10240)*64+56)

    def __call__(self, pcm, **kwargs):
        if (kwargs != dict(sampling_rate=16000, return_tensors="pt", padding="max_length", truncation=False)
                or not pcm or any(not 0 < len(wav) <= 480000 for wav in pcm)):
            raise ValueError("invalid compact feature request")
        k = self.frames(max(map(len, pcm)))
        inputs = self.reference(pcm, max_length=k*160, **kwargs).input_features
        if (tuple(inputs.shape) != (len(pcm), self.feature_size, k)
                or inputs.dtype != self.torch.float32 or inputs.device.type != "cpu"):
            raise ValueError("unexpected compact CPU features")
        if k < 3000:
            # The normalized silence floor depends on each recording's own
            # maximum, so a literal zero suffix would change the encoder input.
            padding = inputs[..., -1:].expand(-1, -1, 3000-k)
            inputs = self.torch.cat((inputs, padding), dim=2)
        return SimpleNamespace(input_features=inputs, computed_frames=k)


def cpu_features(extractor, np, pcm):
    waves=[np.frombuffer(row,dtype='<i2').astype('float32')/32768 for row in pcm]
    return extractor(waves,sampling_rate=16000,return_tensors="pt",padding="max_length",truncation=False)


class CPUPreparer:
    """Separate extractor instance. Never retain an engine or invoke a device operation."""

    def __init__(self, extractor, torch, np):
        from copy import deepcopy
        self.extractor = (CompactWhisper(deepcopy(extractor.reference), torch)
                          if isinstance(extractor, CompactWhisper) else deepcopy(extractor))
        self.torch = torch
        self.np = np

    def __call__(self, pcm):
        if type(pcm) is not tuple or not pcm or any(
                type(row) is not bytes or not 0 < len(row) <= 960000 or len(row) % 2 for row in pcm):
            raise ValueError("invalid CPU preparation input")
        with self.torch.inference_mode():
            return self, pcm, cpu_features(self.extractor, self.np, pcm)


class Backend:
    def __init__(self,args):
        os.environ.setdefault("HF_HUB_OFFLINE","1")
        import torch, numpy as np
        from tokenizers import Tokenizer
        from transformers import WhisperFeatureExtractor,WhisperForConditionalGeneration
        self.args=args
        self.torch,self.np=torch,np
        torch.set_num_threads(args.threads)
        torch.manual_seed(0)
        self.host=check_host(args.card)
        self.device=self.host['device']
        self.acc=getattr(torch,self.device,None) if self.device!='cpu' else None
        self.dtype=getattr(torch,args.dtype)
        root,self.snapshot=resolve(args.model,args.model_dir,getattr(args,'private_lock',None))
        self.tok=Tokenizer.from_file(str(root/'tokenizer.json'))
        self.vocab=self.tok.get_vocab()
        self.eos=self.vocab['<|endoftext|>']
        self.gen=read_json(root/'generation_config.json')
        self.lang_ids=list((self.gen.get("lang_to_id") or {}).values())
        self.fe=WhisperFeatureExtractor.from_pretrained(str(root),local_files_only=True)
        self.eager_frontend="full"
        if model_runtime.is_registered(args.model):
            plan=model_runtime.get(args.model).plan
            if plan["engine"]=="eager":
                self.eager_frontend=plan["eager_frontend"]
                if self.eager_frontend in ("compact","compact-prefetch"):
                    self.fe=CompactWhisper(self.fe,torch)
        self.graphs={}
        self.ct=None
        self.suppress=sorted(set(self.gen.get("suppress_tokens") or [])|
                             set(range(self.eos+1,self.snapshot['vocab_size'])))
        self.first=sorted(set(self.gen.get('begin_suppress_tokens') or [])|{self.eos,220})
        if model_runtime.is_registered(args.model):
            self.model=model_runtime.get(args.model).load_model(root,WhisperForConditionalGeneration,self)
        else:
            self.model=WhisperForConditionalGeneration.from_pretrained(
                str(root), torch_dtype=self.dtype, attn_implementation=args.attention,
                use_safetensors=True,local_files_only=True).eval().to(self.device)
        if any(p.device.type!=self.device for p in self.model.parameters()):
            raise RuntimeError("unexpected parameter placement")
        if self.model.config.vocab_size!=len(self.vocab):
            raise ValueError("tokenizer and embedding vocabulary sizes differ")
        self.enc=self.model.get_encoder()
        self.sync()

    def sync(self):
        if self.acc: self.acc.synchronize()

    def run_encoder(self,x):
        return self.enc(x,return_dict=True).last_hidden_state

    def decode(self,hs,prompts):
        # No host token lookup in the greedy loop. Check the whole batch every K steps.
        t=self.torch
        inp=t.tensor(prompts,device=self.device,dtype=t.long)
        stop=t.tensor(self.eos,device=self.device)
        done=t.zeros(inp.shape[0],device=self.device,dtype=t.bool)
        suppress=t.tensor(self.suppress,device=self.device,dtype=t.long)
        first=t.tensor(self.first,device=self.device,dtype=t.long)
        past=None
        steps=[]
        checks=0
        for step in range(self.args.max_tokens):
            out=self.model.model.decoder(input_ids=inp,encoder_hidden_states=hs,
                           past_key_values=past,use_cache=not self.args.no_cache,return_dict=True)
            scores=self.model.proj_out(out.last_hidden_state[:,-1,:])
            scores.index_fill_(1,suppress,float('-inf'))
            if not step: scores.index_fill_(1,first,float('-inf'))
            nxt=t.where(done,stop,scores.argmax(-1))
            steps.append(nxt)
            done=done|(nxt==stop)
            if (step+1)%self.args.check_every==0:
                checks+=1
                if bool(done.all().item()): break
            if not self.args.no_cache:
                past=out.past_key_values
                inp=nxt[:,None]
            else: inp=t.cat((inp,nxt[:,None]),dim=1)
        self._eos_work=(self.args.check_every,len(steps),checks)
        result=t.stack(steps,dim=1).cpu().tolist()
        return [(row[:row.index(self.eos)],True) if self.eos in row else (row,False) for row in result]

    def infer(self,batch):
        t=self.torch
        with t.inference_mode(): return self._infer(batch)

    def make_cpu_preparer(self):
        if (self.args.short or self.eager_frontend not in ("prefetch","compact-prefetch")
                or hasattr(self,"_cpu_preparer")):
            raise ValueError("CPU feature prefetch requires a fresh eager owner")
        self._cpu_preparer=CPUPreparer(self.fe,self.torch,self.np)
        return self._cpu_preparer

    def infer_prepared(self,batch,prepared):
        origin,pcm,ft=prepared
        x=ft.input_features
        if (origin is not self._cpu_preparer or len(batch)!=len(pcm)
                or not all(item.pcm is row for item,row in zip(batch,pcm,strict=True))
                or x.device.type!="cpu" or x.dtype!=self.torch.float32
                or tuple(x.shape)!=(len(batch),self.model.config.num_mel_bins,3000)):
            raise ValueError("CPU features belong to a different owner or batch")
        with self.torch.inference_mode():
            return self._infer(batch,prepared=ft)

    def _infer(self,batch,*,prepared=None):
        t,np=self.torch,self.np
        ts=[clock()]
        bucket=seconds_bucket(max(i.duration for i in batch),self.args.short)
        ft=cpu_features(self.fe,np,(i.pcm for i in batch)) if prepared is None else prepared
        x=ft.input_features[:,:,:100*bucket].contiguous()
        if x.size(1)!=self.model.config.num_mel_bins or x.size(-1)!=bucket*100: raise ValueError("unexpected log-Mel shape")
        # A registered English-only model has the two-token SOT + no-time
        # prefix. Do not infer multilingual capability from tokenizer size.
        allowed=getattr(self,"registered_prompts",None)
        ps=[allowed[i.lang][:] if allowed is not None else prefix(self.vocab,i.lang) for i in batch]
        auto=[n for n,p in enumerate(ps) if p[1] is None]
        ts.append(clock())
        if auto:raise ValueError("explicit supported language required")
        x=x.to(device=self.device,dtype=self.dtype)
        if self.args.sync_stages:self.sync()
        ts.append(clock())
        hs=self.run_encoder(x)
        if self.args.sync_stages:self.sync()
        ts.append(clock())
        self._eos_work=None
        rows=self.decode(hs,ps)
        self.sync()
        ts.append(clock())
        results=[]
        for n,(ids,eos) in enumerate(rows):
            text=self.tok.decode(ids,skip_special_tokens=True).strip()
            results.append(dict(text=text,tokens=ids,prompt=ps[n],auto_language=n in auto,
                                language_token=self.tok.id_to_token(ps[n][1]) if len(ps[n])>2 else None,eos=eos))
        ts.append(clock())
        stats={field+'_ms':round((end-start)*1000,3) for field,start,end in
               zip(('features','transfer','encoder','decoder','output'),ts,ts[1:])}
        stats.update(batch_size=len(batch),encoder_window_s=bucket,batch_ms=1000*(ts[-1]-ts[0]))
        if getattr(self.args,"record_eos_work",False):
            stats["eos_work"]=self._eos_work
        if self.eager_frontend in ("compact","compact-prefetch"):
            stats["computed_frames"]=ft.computed_frames
        return results,stats
