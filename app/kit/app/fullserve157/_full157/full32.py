from types import SimpleNamespace
from copy import copy
from time import perf_counter_ns
from .shared32 import hf,old
from .position32 import PositionSlot

SINGLE=("step_graph","both_graphs")
POSITION=("position_graphs","position_both")
ENCODER=("encoder_graph","both_graphs","position_both")
MODES=("native","fixed",*SINGLE,"live","encoder_graph",*POSITION)

def require(ok,msg):
    if not ok:raise ValueError(msg)


class Replay:
    """Expose the captured output buffer to the auditor *after* the original replay."""
    def __init__(self,g,slot):
        self.g=g
        self.slot=slot
    def replay(self):
        self.g.replay()
        self.slot.observe(self.slot.scores)


class Slot(old.FixedStep):
    def observe(self,x):
        if self.engine.scores is not None:self.engine.scores.append(x.detach().clone())

    def prefill(self,hs,prompts):
        x=super().prefill(hs,prompts)
        self.observe(x)
        return x

    def step(self):
        x=super().step()
        # Keep capture output alive at the same address. No host reads during recording.
        self.scores=x
        if self.phase=="fixed_step":self.observe(x)
        return x

    def capture(self):
        super().capture()
        self.graph=Replay(self.graph,self)


from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
class B1(old.OptimizedBackend):
    """A separate single-request instance per mode. The model itself is read-only and shared."""
    def __init__(self,source,mode="native",*,budget=0):
        require(type(source) is hf.Backend,"expected an unmodified native Backend")
        require(mode in MODES,"unsupported mode")
        for k in ("infer","_infer","encoder","run_encoder","decode","sync"):
            require(k not in vars(source),"unexpected entry override")
        require(not source.ct and not source.model.training and not source.enc.training,"expected eager eval")
        a=source.args
        require(not a.no_cache and not a.short and not a.fp32_norm and not a.graph and not a.ct2_dir,
                "requires unmodified full-window eager source")
        require(a.attention=="eager" and a.check_every==1 and a.max_tokens==ABI.steps and a.sync_stages,
                "do not change the reference protocol")
        require(source.dtype==source.torch.float16,"FP16 only")
        dec=source.model.model.decoder
        c=dec.config
        require(len(dec.layers)==c.decoder_layers and len(source.enc.layers)==c.encoder_layers,"layer count drift")
        require(source.model.config.vocab_size==len(source.vocab)==source.model.proj_out.out_features,
                "vocabulary mismatch")
        require(source.enc.config._attn_implementation==c._attn_implementation=="eager","attention drift")
        require(c.max_source_positions==TILE.rows and c.num_mel_bins==ABI.num_mel_bins and c.max_target_positions>=TILE.cache_length,
                "full model context required")
        require(source.eos==c.eos_token_id==source.vocab["<|endoftext|>"],"EOS drift")
        global_ids=sorted(set(source.gen.get("suppress_tokens") or [])|set(range(source.eos+1,len(source.vocab))))
        initial_ids=sorted(set(source.gen.get("begin_suppress_tokens") or [])|{source.eos,220})
        require(source.suppress==global_ids and source.first==initial_ids and source.eos not in global_ids,
                "native per-model suppression drift")
        require(all(p.device.type==source.device and p.dtype==source.dtype for p in source.model.parameters()),
                "model dtype/device drift")
        require(mode not in (*SINGLE,*POSITION,*ENCODER) or source.device in ("cuda","npu"),"device graphs not available on CPU")
        require(type(budget) is int and (1<=budget<a.max_tokens if mode in POSITION else budget==0),
                "explicit position graph budget required")
        self.__dict__.update(vars(source))
        self.args=copy(a)
        self.mode=mode
        self.budget=budget
        self.original=mode in ("native","encoder_graph")
        self.args.decoder_mode="graph" if mode in SINGLE else ("reference" if self.original else "fixed")
        self.args.decoder_slots=1
        self.args.kv_write="index_copy"
        self.args.graph=mode in ENCODER
        self.args.graph_limit=1
        self.slots={}
        self.graphs={}
        self.current=None
        self.scores=self.hidden=None
        self.enc_calls=0
        self.busy=False

    def run_encoder(self,x):
        require(tuple(x.shape)==(1,ABI.num_mel_bins,ABI.frames) and x.device.type==self.device and x.dtype==self.dtype,
                "expected B1 full mel")
        hs=super().run_encoder(x)
        require(hs.shape==(1,TILE.rows,self.model.config.d_model) and hs.dtype==self.dtype and hs.device==x.device,
                "unexpected encoder output")
        require(len(self.graphs)==int(self.args.graph),"unexpected encoder fallback")
        if self.scores is not None:self.hidden=hs.detach().clone()
        self.enc_calls+=1
        return hs

    def decode(self,hs,prompts):
        require(len(prompts)==1 and len(prompts[0])==4 and None not in prompts[0],"native known prompt only")
        require(hs.shape==(1,TILE.rows,self.model.config.d_model),"expected full cross-attention")
        if not self.original and not self.slots:
            slot=PositionSlot(self,hs,4,self.budget) if self.mode in ("live",*POSITION) else Slot(self,hs,4)
            self.slots[(tuple(hs.shape),4)]=slot
        hook=None
        if self.original and self.scores is not None:
            # The pinned original masks the projection tensor in place. Keep a reference until masked.
            def hold(m,x,y):self.scores.append(y.detach())
            hook=self.model.proj_out.register_forward_hook(hold)
        try:
            return super().decode(hs,prompts)
        finally:
            if hook is not None:hook.remove()

    def transcribe(self,pcm,language,*,audit=False):
        require(not self.busy,"one request at a time")
        require(type(pcm) is bytes and 0<len(pcm)<=960000 and len(pcm)%2==0,"16 kHz PCM16LE, <=30 s")
        expected=hf.prefix(self.vocab,language)
        require(None not in expected and len(expected)==4,"missing language prompt")
        self.busy=True
        try:
            self.scores=[] if audit else None
            before=self.enc_calls
            prior=dict(self.current.stats) if self.current else {}
            job=SimpleNamespace(lang=language,pcm=pcm,duration=len(pcm)/32000)
            self.sync()
            t0=perf_counter_ns()
            rows,stages=super().infer([job])
            self.sync()
            wall_ms=(perf_counter_ns()-t0)/1e6
            z,=rows
            require(z["prompt"]==expected and not z["auto_language"],"unexpected prompt")
            require(before+1==self.enc_calls and stages["encoder_window_s"]==30,"encoder skipped")
            n=len(z["tokens"])+int(z["eos"])
            require(1<=n<=self.args.max_tokens and (z["eos"] or n==self.args.max_tokens),"stop rule")
            if self.current:
                st=self.current.stats
                require(st["steps"]-prior.get("steps",0)==n-1 and st["frames"]==1500 and
                        st["capacity"]==len(expected)+self.args.max_tokens,"decoder progress")
                expected=n-1 if self.mode in SINGLE else min(n-1,self.budget)
                require(st["replays"]-prior.get("replays",0)==expected,"unexpected decoder fallback")
                if self.mode in ("live",*POSITION):
                    require(st["direct_steps"]-prior.get("direct_steps",0)==n-1-expected,"wrong direct steps")
                    require(st["captures"]==max(prior.get("captures",0),expected),"position graph count")
                    require(self.current.seen==list(range(5,n+4)),"effective length drift")
                else:require(st["captures"]==int(self.mode in SINGLE and st["steps"]>0),"capture count")
            if audit:
                require(len(self.scores)==n,"missing post-mask scores")
                record=(self.hidden.cpu(),self.torch.cat(self.scores).cpu())
            else:record=None
            cold=before==0 or bool(self.current and self.current.stats["captures"]!=prior.get("captures",0))
            return dict(mode=self.mode,row=z,steps=n,wall_ms=None if audit else wall_ms,cold=cold,
                        slot=dict(self.current.stats) if self.current else {},encoder_graphs=len(self.graphs)),record
        finally:
            self.scores=self.hidden=None
            self.busy=False


