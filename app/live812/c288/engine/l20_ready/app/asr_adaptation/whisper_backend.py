"""Single-device Whisper backends. All weights, tokenizers and configs are local.
Device features (short window, graph capture, mixed layer norm) are opt-in.
"""
from __future__ import annotations
import os, re, json, platform, subprocess, time, sys
from pathlib import Path
from importlib.metadata import version
from runner import sha, read_json
from whisper_models.snapshots import DEFAULTS, verify_snapshot

clock = time.perf_counter
CARDS = ("910B3",)
from performance import active
FAMILIES = (active().key,) if active() else ("naijavox",)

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
    cmd=['npu-smi','info'] if dev=='npu' else ['nvidia-smi','--query-gpu=name,uuid,memory.total,driver_version','--format=csv']
    info.update(name=name, inventory=subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=25).stdout,
                cuda=torch.version.cuda)
    check_card(card,name)
    from deployment.field.probe import fp16_matmul
    if not fp16_matmul(torch,dev): raise RuntimeError('device FP16 matmul failed')
    if hasattr(acc,"mem_get_info"):
        free,total=acc.mem_get_info()
        info.update(total_bytes=int(total),free_bytes=int(free))
    else:
        info.update(total_bytes=int(acc.get_device_properties(0).total_memory),free_bytes=None)
    return info

def resolve(model, root=None, private_lock=None):
    if private_lock or not root or model != 'naijavox':
        raise ValueError('requires locked local NaijaVox')
    path=Path(root) if root else DEFAULTS[model]
    return path,verify_snapshot(model,path)

def prefix(vocab,lang):
    return [vocab['<|startoftranscript|>'],vocab.get('<|'+lang+'|>'),
            vocab['<|transcribe|>'],vocab['<|notimestamps|>']]

def seconds_bucket(length,short):
    if not 0 < length <= 30: raise ValueError('Only 0..30 s single utterances')
    if not short: return 30
    return next(s for s in (4,8,16,30) if s>=min(30,length+0.25))

def small_encoder(enc,x):
    # Deliberate ablation: changing padding can alter recognition; must re-score WER.
    import torch.nn.functional as F
    y=F.gelu(enc.conv2(F.gelu(enc.conv1(x)))).transpose(1,2)
    y=y+enc.embed_positions.weight[:y.size(1)]
    for layer in enc.layers:
        y=layer(y,None,layer_head_mask=None,output_attentions=False)[0]
    return enc.layer_norm(y)

class Backend:
    def __init__(self,args):
        if active() is not None:
            if args.model != active().key or active().profile != "short144":
                raise ValueError("unexpected short-service registration")
            return active().initialize(self, args, check_host)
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
        self.model=WhisperForConditionalGeneration.from_pretrained(
            str(root), torch_dtype=self.dtype, attn_implementation=args.attention,
            use_safetensors=True,local_files_only=True).eval().to(self.device)
        if any(p.device.type!=self.device for p in self.model.parameters()):
            raise RuntimeError("unexpected parameter placement")
        if self.model.config.vocab_size!=len(self.vocab):
            raise ValueError("tokenizer and embedding vocabulary sizes differ")
        if args.fp32_norm:
            class SafeNorm(torch.nn.LayerNorm):
                def forward(self, x):
                    return torch.nn.functional.layer_norm(x.float(), self.normalized_shape,
                                 self.weight.float(),self.bias.float(),self.eps).to(x.dtype)
            for m in self.model.modules():
                if type(m) is torch.nn.LayerNorm: m.__class__=SafeNorm
        self.enc=self.model.get_encoder()
        self.sync()

    def sync(self):
        if self.acc: self.acc.synchronize()

    def encoder(self,x):
        if x.size(-1)==3000: return self.enc(x,return_dict=True).last_hidden_state
        return small_encoder(self.enc,x)

    def run_encoder(self,x):
        if not self.args.graph: return self.encoder(x)
        key=tuple(x.shape)
        if key not in self.graphs:
            dev=self.acc
            if len(self.graphs)>=self.args.graph_limit:
                return self.encoder(x)
            gcls=getattr(dev,'NPUGraph' if self.device=='npu' else 'CUDAGraph')
            g=gcls()
            buf=x.clone()
            stream=dev.Stream()
            stream.wait_stream(dev.current_stream())
            with dev.stream(stream):
                for _ in range(3): self.encoder(buf)
            dev.current_stream().wait_stream(stream)
            with dev.graph(g,stream=stream): y=self.encoder(buf)
            self.graphs[key]=(g,buf,y)
        g,buf,y=self.graphs[key]
        buf.copy_(x)
        g.replay()
        return y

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
        pipe18=getattr(self,'pipe18',None)
        if pipe18 is not None and pipe18.mode!='plain':
            bucket=seconds_bucket(max(i.duration for i in batch),self.args.short)
            ps=[prefix(self.vocab,i.lang) for i in batch]
            auto=[n for n,p in enumerate(ps) if p[1] is None]
            assert not auto and pipe18.front.ready(batch)
            ts.append(clock())
            ts.append(ts[-1])
            hs=pipe18.front.consume(batch)
            ts.append(clock())
        else:
            pcm=[np.frombuffer(i.pcm,dtype='<i2').astype('float32')/32768 for i in batch]
            bucket=seconds_bucket(max(i.duration for i in batch),self.args.short)
            ft=self.fe(pcm,sampling_rate=16000,return_tensors="pt",padding="max_length",truncation=False)
            x=ft.input_features[:,:,:100*bucket].contiguous()
            if x.size(1)!=128 or x.size(-1)!=(512 if getattr(ft,'short8',False) else bucket*100): raise ValueError("unexpected log-Mel shape")
            ps=[prefix(self.vocab,i.lang) for i in batch]
            auto=[n for n,p in enumerate(ps) if p[1] is None]
            ts.append(clock())
            if self.ct:
                x=self.ct.StorageView.from_array(x.numpy())
            else:
                x=x.to(device=self.device,dtype=self.dtype)
            if self.args.sync_stages: self.sync()
            ts.append(clock())
            hs=self.cmodel.encode(x) if self.ct else self.run_encoder(x)
            if self.args.sync_stages: self.sync()
            ts.append(clock())
        if auto:
            if self.ct:
                det=self.cmodel.detect_language(hs)
                for i in auto: ps[i][1]=self.vocab[det[i][0][0]]
            else:
                if not self.lang_ids: raise ValueError('No language token or language classifier')
                init=t.full((len(auto),1),ps[0][0],device=self.device,dtype=t.long)
                part=hs.index_select(0,t.tensor(auto,dtype=t.long,device=self.device))
                state=self.model.model.decoder(input_ids=init,encoder_hidden_states=part,
                                                use_cache=False,return_dict=True)
                scores=self.model.proj_out(state.last_hidden_state[:,-1])
                ix=t.tensor(self.lang_ids,dtype=t.long,device=self.device)
                best=ix[scores.index_select(1,ix).argmax(1)].cpu().tolist()
                for i,pick in zip(auto,best): ps[i][1]=pick
        if self.ct:
            response=self.cmodel.generate(hs,ps,beam_size=1,patience=1,max_length=4+self.args.max_tokens,
                                suppress_blank=True,suppress_tokens=self.suppress,sampling_topk=1)
            rows=[(r.sequences_ids[0],len(r.sequences_ids[0])<self.args.max_tokens) for r in response]
        else: rows=self.decode(hs,ps)
        if pipe18 is None or pipe18.front.pending is None:
            self.sync()
            if pipe18 is not None and pipe18.mode!='plain':pipe18.front.scrub()
        # In-flight work belongs to the successor; EOS1 has completed the
        # decoder on the current stream. Avoid a device-wide barrier here.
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
