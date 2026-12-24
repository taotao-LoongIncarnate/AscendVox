"""Single-device Whisper backends. All weights, tokenizers and configs are local.
Device features (short window, graph capture, mixed layer norm) are opt-in.
"""
from __future__ import annotations
import os, re, json, platform, subprocess, time, sys
from pathlib import Path
from importlib.metadata import version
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
    v=torch.ones((32,32),dtype=torch.float16,device=dev)
    z=v@v
    if z.device.type!=dev or z[0,0].item()!=32: raise RuntimeError('device FP16 matmul failed')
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
        for step in range(self.args.max_tokens):
            out=self.model.model.decoder(input_ids=inp,encoder_hidden_states=hs,
                           past_key_values=past,use_cache=not self.args.no_cache,return_dict=True)
            scores=self.model.proj_out(out.last_hidden_state[:,-1,:])
            scores.index_fill_(1,suppress,float('-inf'))
            if not step: scores.index_fill_(1,first,float('-inf'))
            nxt=t.where(done,stop,scores.argmax(-1))
            steps.append(nxt)
            done=done|(nxt==stop)
            if (step+1)%self.args.check_every==0 and bool(done.all().item()): break
            if not self.args.no_cache:
                past=out.past_key_values
                inp=nxt[:,None]
            else: inp=t.cat((inp,nxt[:,None]),dim=1)
        result=t.stack(steps,dim=1).cpu().tolist()
        return [(row[:row.index(self.eos)],True) if self.eos in row else (row,False) for row in result]

    def infer(self,batch):
        t=self.torch
        with t.inference_mode(): return self._infer(batch)

    def _infer(self,batch):
        t,np=self.torch,self.np
        ts=[clock()]
        pcm=[np.frombuffer(i.pcm,dtype='<i2').astype('float32')/32768 for i in batch]
        bucket=seconds_bucket(max(i.duration for i in batch),self.args.short)
        ft=self.fe(pcm,sampling_rate=16000,return_tensors="pt",padding="max_length",truncation=False)
        x=ft.input_features[:,:,:100*bucket].contiguous()
        if x.size(1)!=self.model.config.num_mel_bins or x.size(-1)!=bucket*100: raise ValueError("unexpected log-Mel shape")
        ps=[prefix(self.vocab,i.lang) for i in batch]
        auto=[n for n,p in enumerate(ps) if p[1] is None]
        ts.append(clock())
        if auto:raise ValueError("explicit supported language required")
        x=x.to(device=self.device,dtype=self.dtype)
        if self.args.sync_stages:self.sync()
        ts.append(clock())
        hs=self.run_encoder(x)
        if self.args.sync_stages:self.sync()
        ts.append(clock())
        rows=self.decode(hs,ps)
        self.sync()
        ts.append(clock())
        results=[]
        for n,(ids,eos) in enumerate(rows):
            text=self.tok.decode(ids,skip_special_tokens=True).strip()
            results.append(dict(text=text,tokens=ids,prompt=ps[n],auto_language=n in auto,
                                language_token=self.tok.id_to_token(ps[n][1]),eos=eos))
        ts.append(clock())
        stats={field+'_ms':round((end-start)*1000,3) for field,start,end in
               zip(('features','transfer','encoder','decoder','output'),ts,ts[1:])}
        stats.update(batch_size=len(batch),encoder_window_s=bucket,batch_ms=1000*(ts[-1]-ts[0]))
        return results,stats
